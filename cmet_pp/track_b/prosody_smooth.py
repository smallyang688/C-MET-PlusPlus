"""
Track B1: Prosody-Guided Frame-Level Dynamic Modulation + Warm-Start Overlap-Add Smoothing.

Addresses Hardship 3 of C-MET:
  1. Static "mask" effect: extracts driving audio RMS energy + pitch/voiced activity
     at 25 fps to dynamically modulate emotion intensity frame-by-frame so expressions
     breathe naturally with speech emphasis and relax on pauses.
  2. Zero cold-start & 5-frame hard-chunking jitter: replaces zero-initialized
     non-overlapping 5-frame blocks with 2-pass warm-start + stride-1 raised-cosine
     overlap-add + zero-phase Gaussian delta smoothing.
"""

import numpy as np
import torch
import librosa
from scipy.ndimage import gaussian_filter1d


def extract_prosody_envelope(wav_path: str, num_frames: int, fps: float = 25.0,
                             sr: int = 16000, smooth_sigma: float = 1.5):
    """
    Extract frame-aligned acoustic prosody features from driving audio:
      - rms_norm: normalized RMS energy envelope in [0, 1]
      - f0_norm:  normalized pitch/voiced excitation envelope in [0, 1]
      - prosody_centered: combined smooth prosody signal in [-1, 1]
    """
    y, _ = librosa.load(wav_path, sr=sr, mono=True)
    hop_length = max(1, int(round(sr / fps)))  # 640 samples @ 16kHz, 25fps

    rms = librosa.feature.rms(y=y, frame_length=hop_length * 2, hop_length=hop_length, center=True)[0]
    # Fast spectral-flux / voice-band excitation proxy (<2ms/clip vs 1.5s for YIN)
    S = np.abs(librosa.stft(y, n_fft=512, hop_length=hop_length))
    # Human speech pitch + formant band (100Hz - 2500Hz -> bins 3..80 at 16kHz/512)
    voice_band = S[3:80, :].mean(axis=0)
    f0 = voice_band

    # Resample/align to exact num_frames
    def align(arr):
        if len(arr) == num_frames:
            return arr.astype(np.float32)
        x_old = np.linspace(0.0, 1.0, max(1, len(arr)))
        x_new = np.linspace(0.0, 1.0, num_frames)
        return np.interp(x_new, x_old, arr).astype(np.float32)

    rms_a = align(rms)
    f0_a = align(f0)

    # Robust percentile normalization
    def robust_norm(v):
        lo, hi = np.percentile(v, 10), np.percentile(v, 95)
        if hi - lo < 1e-6:
            return np.zeros_like(v)
        return np.clip((v - lo) / (hi - lo), 0.0, 1.0)

    rms_n = gaussian_filter1d(robust_norm(rms_a), sigma=smooth_sigma)
    # Voiced-weighted pitch emphasis (only count pitch variation during active speech)
    voiced = (rms_n > 0.12).astype(np.float32)
    f0_dev = np.abs(f0_a - np.median(f0_a[voiced > 0.5])) if voiced.sum() > 2 else np.zeros_like(f0_a)
    f0_n = gaussian_filter1d(robust_norm(f0_dev) * voiced, sigma=smooth_sigma)

    # Combined prosody curve in [0, 1], then centered to [-1, 1] around active mean
    pros = 0.72 * rms_n + 0.28 * f0_n
    pros_smooth = gaussian_filter1d(pros, sigma=smooth_sigma)
    # Center around 0.45 so stressed syllables are >0 and silences are <0
    pros_centered = np.clip((pros_smooth - 0.45) / 0.45, -1.0, 1.0)

    return {
        "rms_norm": rms_n.astype(np.float32),
        "f0_norm": f0_n.astype(np.float32),
        "prosody": pros_smooth.astype(np.float32),
        "prosody_centered": pros_centered.astype(np.float32),
    }


def _cosine_window(T_win: int, device) -> torch.Tensor:
    """Raised-cosine blending weights for overlap-add over T_win frames."""
    if T_win == 1:
        return torch.ones(1, 1, device=device)
    t = torch.linspace(0.0, np.pi, T_win, device=device)
    # Avoid exact 0 at endpoints so boundary frames retain full coverage
    w = 0.25 + 0.75 * torch.sin(t)
    return w.unsqueeze(-1)  # (T_win, 1)


@torch.no_grad()
def predict_cmet_exp_smooth(
    ED_neu: torch.Tensor,
    e2v_seq: torch.Tensor,
    conn,
    T_win: int,
    device,
    stride: int = 1,
    smooth_sigma: float = 1.2,
    prosody_centered: np.ndarray = None,
    prosody_beta: float = 0.25,
    alpha: float = 1.0,
    warm_start: bool = True,
):
    """
    Smooth, warm-started, prosody-modulated C-MET expression trajectory predictor.

    Args:
        ED_neu: (L, 10) neutral EDTalk expression sequence
        e2v_seq: either (1024,) static vector OR (L, 1024) time-varying emotion trajectory!
        conn: Connector_exp model
        T_win: transformer window size (5)
        stride: sliding stride (1 = max smoothness, 2 = fast & smooth)
        smooth_sigma: Gaussian smoothing sigma on predicted delta (in frames)
        prosody_centered: optional (L,) prosody signal in [-1, 1]
        prosody_beta: modulation depth (e.g. 0.25 -> gate in [0.75, 1.25])
        alpha: overall emotion intensity multiplier
        warm_start: 2-pass warm start to eliminate frame 0..4 cold-start jump

    Returns:
        pred_exp: (L, 10) predicted expression sequence
        pred_delta: (L, 10) smooth & prosody-modulated emotion delta
        gate: (L,) applied frame-wise prosody gate
    """
    L, D = ED_neu.shape
    ED_neu_d = ED_neu.float().to(device)

    if e2v_seq.ndim == 1:
        e2v_per_frame = e2v_seq.float().to(device).unsqueeze(0).expand(L, -1)
    else:
        e2v_per_frame = e2v_seq.float().to(device)

    # Pad tail if shorter than T_win
    if L < T_win:
        pad = T_win - L
        ED_pad = torch.cat([ED_neu_d, ED_neu_d[-1:].repeat(pad, 1)], dim=0)
        e2v_pad = torch.cat([e2v_per_frame, e2v_per_frame[-1:].repeat(pad, 1)], dim=0)
    else:
        ED_pad = ED_neu_d
        e2v_pad = e2v_per_frame
    L_pad = ED_pad.size(0)

    # Pass 0: Warm-start reference estimate (eliminates zero-init cold-start transient!)
    if warm_start:
        zero_ref = torch.zeros((1, T_win, D), device=device)
        e0 = e2v_pad[:T_win].mean(dim=0).view(1, 1, -1)
        d0, _ = conn(zero_ref, e0, ED_pad[:T_win].unsqueeze(0))
        # Second refinement step to reach steady-state direction
        d0_steady, _ = conn(d0.unsqueeze(0), e0, ED_pad[:T_win].unsqueeze(0))
        init_ref = d0_steady.mean(dim=0, keepdim=True).repeat(T_win, 1).unsqueeze(0)  # (1, T_win, D)
    else:
        init_ref = torch.zeros((1, T_win, D), device=device)

    # Sliding overlap-add with raised-cosine weights
    w_win = _cosine_window(T_win, device)  # (T_win, 1)
    delta_accum = torch.zeros((L_pad, D), device=device)
    weight_accum = torch.zeros((L_pad, 1), device=device)

    starts = list(range(0, L_pad - T_win + 1, stride))
    if starts[-1] != L_pad - T_win:
        starts.append(L_pad - T_win)

    running_ref = init_ref
    for s in starts:
        e_win = e2v_pad[s:s + T_win].mean(dim=0).view(1, 1, -1)
        neu_win = ED_pad[s:s + T_win].unsqueeze(0)
        pred_dir, _ = conn(running_ref, e_win, neu_win)  # (T_win, D)
        delta_accum[s:s + T_win] += pred_dir * w_win
        weight_accum[s:s + T_win] += w_win
        # Update autoregressive reference smoothly
        running_ref = 0.65 * pred_dir.unsqueeze(0) + 0.35 * running_ref

    delta_smooth = (delta_accum / weight_accum.clamp(min=1e-6))[:L]  # (L, D)

    # Zero-phase Gaussian temporal smoothing on delta (preserves neutral lip/pose dynamics!)
    if smooth_sigma > 0 and L >= 5:
        d_np = delta_smooth.cpu().numpy()
        d_np = gaussian_filter1d(d_np, sigma=smooth_sigma, axis=0, mode="nearest")
        delta_smooth = torch.from_numpy(d_np).to(device=device, dtype=torch.float32)

    # Prosody-guided dynamic modulation
    if prosody_centered is not None and prosody_beta > 0:
        p_t = torch.from_numpy(np.asarray(prosody_centered[:L], dtype=np.float32)).to(device)
        if p_t.size(0) < L:
            p_t = torch.cat([p_t, p_t[-1:].repeat(L - p_t.size(0))], dim=0)
        gate = torch.clamp(1.0 + prosody_beta * p_t, 1.0 - prosody_beta, 1.0 + prosody_beta)
    else:
        gate = torch.ones(L, device=device)

    delta_dyn = (alpha * gate.unsqueeze(-1)) * delta_smooth
    pred_exp = ED_neu_d + delta_dyn
    return pred_exp, delta_dyn, gate
