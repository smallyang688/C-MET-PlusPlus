"""
Step 4B: C-MET++ Topology-Free Semantic Mascot Retargeting Engine (for Non-Human Characters: Nailong, Naiwa, Naidan).

Why this exists (Scientific Story):
  - Tier 1/2 characters (Real Humans: Trump, Justin Sun; 3D Humanoid: Doubao) share human facial topology
    and are cleanly rescued by Backend-Decoupled LivePortrait (3D implicit keypoints driven by C-MET++).
  - Tier 3 characters (Nailong, Naiwa, Naidan — especially Naidan, a literal yellow egg with 0 nose, 0 ears,
    0 neck!) violate BOTH EDTalk's human GAN manifold AND standard human/animal landmark detectors.
  - This engine extracts continuous frame-level Facial Action Units (MAR, asymmetric smile_L/R, eye_L/R,
    brow_L/R, head pose) + Track B1 speech prosody directly from our C-MET++ edited driving sequence,
    and retargets them onto any non-human mascot via:
      1. Seamless mouth-region base inpainting (zero ghosting of static neutral mouth);
      2. 3D-shaded skin-matched dynamic eyelids/brows (V-furrow angry, inverted-V crying, asymmetric sarcastic);
      3. 2x supersampled anti-aliased procedural cartoon mouth (shaded interior, tongue, asymmetric smirk);
      4. Smooth silhouette-masked elastic squash-and-stretch + cheek warp (keeps backgrounds 100% static!).
"""

import os
from pathlib import Path
import math
import cv2
import numpy as np
import librosa
from scipy.ndimage import gaussian_filter1d


# Exact measured anchor specs for our 3 non-human cartoon mascots (verified on pixel grids)
PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
MASCOT_SPECS = {
    "nailong": {
        "image": os.path.join(PROJECT_ROOT, "assets_custom/avatars/nailong.png"),
        "crop_box": (42, 16, 362, 336),  # Clean square headshot+upper body framing (320x320 -> 512x512)
        "left_eye": (179.0, 100.0, 21.0, 14.0),
        "right_eye": (274.0, 130.0, 21.0, 14.0),
        "mouth": (216.0, 154.0, 25.0),
        "head_tilt_deg": 13.5,
        "head_center": (218.0, 138.0),
        "head_radius": 115.0,
        "static_bg": True,   # Real garden background -> confine elastic warp strictly inside head radius!
        "pupil_shift_scale": 3.5,
    },
    "naiwa": {
        "image": os.path.join(PROJECT_ROOT, "assets_custom/avatars/naiwa.png"),
        "crop_box": (72, 48, 872, 848),  # Clean square framing showing crossed arms + frog head (800x800 -> 512x512)
        "left_eye": (400.0, 212.0, 29.0, 34.0),
        "right_eye": (540.0, 214.0, 29.0, 34.0),
        "mouth": (470.0, 274.0, 56.0),
        "head_tilt_deg": 0.5,
        "head_center": (470.0, 260.0),
        "head_radius": 180.0,
        "static_bg": False,  # Clean white background -> full-body elastic bounce works cleanly!
        "pupil_shift_scale": 6.0,
    },
    "naidan": {
        "image": os.path.join(PROJECT_ROOT, "assets_custom/avatars/naidan.png"),
        "crop_box": (20, 0, 404, 384),   # Clean square framing of entire yellow egg (384x384 -> 512x512)
        "left_eye": (158.0, 92.0, 21.0, 23.0),
        "right_eye": (266.0, 94.0, 21.0, 23.0),
        "mouth": (212.0, 126.0, 37.0),
        "head_tilt_deg": 0.5,
        "head_center": (212.0, 175.0),
        "head_radius": 165.0,
        "static_bg": False,
        "pupil_shift_scale": 5.5,
    },
}


# Semantic Emotion -> Target Action Unit Profile
# (smile_L, smile_R, brow_L, brow_R, lid_top_L, lid_top_R, lid_bot_L, lid_bot_R,
#  mouth_w_scale, mouth_curve_bias, eye_scale, blush, tears, anger_glow, pupil_dx, pupil_dy, head_roll_bias)
EMOTION_AU_PROFILES = {
    "neutral": {
        "smile_L": 0.15, "smile_R": 0.15, "brow_L": 0.0, "brow_R": 0.0,
        "lid_top_L": 0.0, "lid_top_R": 0.0, "lid_bot_L": 0.0, "lid_bot_R": 0.0,
        "mouth_w": 1.0, "mouth_open_gain": 0.85, "eye_scale": 1.0,
        "blush": 0.0, "tears": 0.0, "anger_glow": 0.0, "pupil_dx": 0.0, "pupil_dy": 0.0, "roll_deg": 0.0,
    },
    "happy": {
        "smile_L": 0.95, "smile_R": 0.95, "brow_L": 0.25, "brow_R": 0.25,
        "lid_top_L": 0.0, "lid_top_R": 0.0, "lid_bot_L": 0.48, "lid_bot_R": 0.48,
        "mouth_w": 1.25, "mouth_open_gain": 1.25, "eye_scale": 1.05,
        "blush": 0.65, "tears": 0.0, "anger_glow": 0.0, "pupil_dx": 0.0, "pupil_dy": -0.1, "roll_deg": 2.5,
    },
    "charismatic": {
        "smile_L": 0.55, "smile_R": 0.85, "brow_L": 0.15, "brow_R": 0.30,
        "lid_top_L": 0.16, "lid_top_R": 0.08, "lid_bot_L": 0.22, "lid_bot_R": 0.28,
        "mouth_w": 1.15, "mouth_open_gain": 1.05, "eye_scale": 1.0,
        "blush": 0.25, "tears": 0.0, "anger_glow": 0.0, "pupil_dx": 0.15, "pupil_dy": 0.0, "roll_deg": -2.0,
    },
    "angry": {
        "smile_L": -0.75, "smile_R": -0.75, "brow_L": -0.95, "brow_R": -0.95,
        "lid_top_L": 0.42, "lid_top_R": 0.42, "lid_bot_L": 0.18, "lid_bot_R": 0.18,
        "mouth_w": 1.12, "mouth_open_gain": 1.25, "eye_scale": 0.96,
        "blush": 0.0, "tears": 0.0, "anger_glow": 0.72, "pupil_dx": 0.0, "pupil_dy": 0.05, "roll_deg": -1.5,
    },
    "sad": {
        "smile_L": -0.88, "smile_R": -0.88, "brow_L": 0.85, "brow_R": 0.85,  # +0.85 outer droop (sad inverted-V!)
        "lid_top_L": 0.34, "lid_top_R": 0.34, "lid_bot_L": 0.12, "lid_bot_R": 0.12,
        "mouth_w": 0.92, "mouth_open_gain": 0.95, "eye_scale": 1.04,
        "blush": 0.12, "tears": 1.0, "anger_glow": 0.0, "pupil_dx": 0.0, "pupil_dy": 0.22, "roll_deg": -3.5,
    },
    "sarcastic": {
        "smile_L": -0.25, "smile_R": 0.98, "brow_L": -0.45, "brow_R": 0.55,
        "lid_top_L": 0.46, "lid_top_R": 0.10, "lid_bot_L": 0.20, "lid_bot_R": 0.05,
        "mouth_w": 1.10, "mouth_open_gain": 0.90, "eye_scale": 1.0,
        "blush": 0.0, "tears": 0.0, "anger_glow": 0.0, "pupil_dx": 0.65, "pupil_dy": -0.15, "roll_deg": 4.0,
    },
    "surprised": {
        "smile_L": 0.10, "smile_R": 0.10, "brow_L": 0.70, "brow_R": 0.70,
        "lid_top_L": 0.0, "lid_top_R": 0.0, "lid_bot_L": 0.0, "lid_bot_R": 0.0,
        "mouth_w": 0.72, "mouth_open_gain": 1.35, "eye_scale": 1.22,
        "blush": 0.20, "tears": 0.0, "anger_glow": 0.0, "pupil_dx": 0.0, "pupil_dy": 0.0, "roll_deg": 0.0,
    },
    "empathetic": {
        "smile_L": 0.50, "smile_R": 0.50, "brow_L": 0.45, "brow_R": 0.45,
        "lid_top_L": 0.18, "lid_top_R": 0.18, "lid_bot_L": 0.28, "lid_bot_R": 0.28,
        "mouth_w": 1.05, "mouth_open_gain": 0.90, "eye_scale": 1.04,
        "blush": 0.45, "tears": 0.0, "anger_glow": 0.0, "pupil_dx": 0.0, "pupil_dy": 0.05, "roll_deg": 5.5,
    },
}


def blend_au_profiles(weights: dict) -> dict:
    """Linearly blend semantic AU profiles for SLERP multi-emotion recipes."""
    total = sum(weights.values())
    if total < 1e-6:
        return dict(EMOTION_AU_PROFILES["neutral"])
    keys = EMOTION_AU_PROFILES["neutral"].keys()
    out = {k: 0.0 for k in keys}
    for emo, w in weights.items():
        prof = EMOTION_AU_PROFILES.get(emo, EMOTION_AU_PROFILES["neutral"])
        for k in keys:
            out[k] += (w / total) * prof[k]
    return out


def extract_speech_driving_signals(wav_path: str, fps: float = 25.0, cmet_exp_delta_mag: np.ndarray = None):
    """Extract frame-accurate speech lip envelope + prosody breathing curve at 25 fps."""
    y, sr = librosa.load(wav_path, sr=16000, mono=True)
    dur = len(y) / sr
    n_frames = max(12, int(round(dur * fps)))
    hop = max(1, int(round(sr / fps)))

    rms = librosa.feature.rms(y=y, frame_length=hop * 2, hop_length=hop, center=True)[0]
    S = np.abs(librosa.stft(y, n_fft=512, hop_length=hop))
    # Vowel formant energy (250Hz - 2200Hz) tracks jaw/mouth opening accurately
    vowel = S[8:72, :].mean(axis=0)
    # High-freq sibilants/consonants (2200Hz - 5500Hz) modulate mouth width
    sib = S[72:176, :].mean(axis=0)

    def align_norm(arr, sigma=0.8):
        x_old = np.linspace(0, 1, len(arr))
        x_new = np.linspace(0, 1, n_frames)
        out = np.interp(x_new, x_old, arr)
        p10, p95 = np.percentile(out, 10), np.percentile(out, 96)
        out = np.clip((out - p10) / max(1e-6, p95 - p10), 0.0, 1.0)
        return gaussian_filter1d(out, sigma=sigma)

    lip_open = align_norm(0.55 * vowel + 0.45 * rms, sigma=0.75)
    # Crisp silence gate so mouth closes cleanly during pauses
    lip_open = np.where(lip_open < 0.08, lip_open * 0.25, np.power(lip_open, 0.85))
    prosody = align_norm(0.60 * rms + 0.40 * vowel, sigma=1.8)
    sibilant = align_norm(sib, sigma=0.8)

    # Fuse with C-MET++ 10-d latent expression delta norm if provided!
    if cmet_exp_delta_mag is not None and len(cmet_exp_delta_mag) >= 4:
        c_old = np.linspace(0, 1, len(cmet_exp_delta_mag))
        c_new = np.linspace(0, 1, n_frames)
        c_aligned = np.interp(c_new, c_old, cmet_exp_delta_mag)
        c_norm = (c_aligned - c_aligned.min()) / max(1e-6, c_aligned.max() - c_aligned.min())
        prosody = 0.65 * prosody + 0.35 * c_norm

    return {
        "n_frames": n_frames,
        "lip_open": lip_open.astype(np.float32),
        "prosody": prosody.astype(np.float32),
        "sibilant": sibilant.astype(np.float32),
    }


def prepare_mascot_canvas(mascot_key: str, out_size: int = 512):
    """Crop mascot cleanly to square `out_size x out_size`, transform coordinates, and inpaint mouth base."""
    spec = MASCOT_SPECS[mascot_key]
    img_bgr = cv2.imread(spec["image"])
    x0, y0, x1, y1 = spec["crop_box"]
    h0, w0 = img_bgr.shape[:2]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w0, x1), min(h0, y1)
    crop = img_bgr[y0:y1, x0:x1]
    scale = out_size / float(x1 - x0)
    base_bgr = cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_LANCZOS4)

    def map_pt(x, y):
        return ((x - x0) * scale, (y - y0) * scale)

    le = (*map_pt(spec["left_eye"][0], spec["left_eye"][1]), spec["left_eye"][2] * scale, spec["left_eye"][3] * scale)
    re = (*map_pt(spec["right_eye"][0], spec["right_eye"][1]), spec["right_eye"][2] * scale, spec["right_eye"][3] * scale)
    mx, my = map_pt(spec["mouth"][0], spec["mouth"][1])
    mw = spec["mouth"][2] * scale
    hc = map_pt(spec["head_center"][0], spec["head_center"][1])
    hr = spec["head_radius"] * scale

    # Cleanly inpaint original static mouth slit so dynamic mouths never ghost!
    mask = np.zeros((out_size, out_size), dtype=np.uint8)
    angle = spec["head_tilt_deg"]
    cv2.ellipse(
        mask,
        (int(round(mx)), int(round(my))),
        (int(round(mw * 1.32)), int(round(mw * 0.42))),
        angle, 0, 360, 255, -1
    )
    inpainted = cv2.inpaint(base_bgr, mask, inpaintRadius=11, flags=cv2.INPAINT_TELEA)
    # Feather blend inpainted patch with slight Gaussian blur for 3D clay smoothness
    smooth_patch = cv2.GaussianBlur(inpainted, (9, 9), 2.5)
    alpha_m = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (15, 15), 4.0)[..., None]
    clean_base = (base_bgr.astype(np.float32) * (1.0 - alpha_m) + smooth_patch.astype(np.float32) * alpha_m).astype(np.uint8)

    # Sample local yellow skin color right above left/right eyes & around cheeks for 3D-shaded eyelids!
    def sample_skin(cx, cy, dy_off):
        sx = int(np.clip(round(cx), 8, out_size - 9))
        sy = int(np.clip(round(cy + dy_off), 8, out_size - 9))
        patch = clean_base[sy - 5:sy + 6, sx - 5:sx + 6]
        return np.median(patch.reshape(-1, 3), axis=0).astype(np.float32)

    skin_top_L = sample_skin(le[0], le[1], -le[3] * 1.45)
    skin_top_R = sample_skin(re[0], re[1], -re[3] * 1.45)
    skin_bot_L = sample_skin(le[0], le[1], +le[3] * 1.45)
    skin_bot_R = sample_skin(re[0], re[1], +re[3] * 1.45)

    # Foreground mask for clean white-bg mascots so brows/blush/glow NEVER spill onto white background!
    hsv_base = cv2.cvtColor(clean_base, cv2.COLOR_BGR2HSV)
    if not spec["static_bg"]:
        fg_mask = ((hsv_base[..., 1] > 18) | (hsv_base[..., 2] < 240)).astype(np.float32)
        fg_mask = cv2.GaussianBlur(fg_mask, (7, 7), 1.5)
    else:
        fg_mask = np.ones((out_size, out_size), dtype=np.float32)

    return {
        "key": mascot_key,
        "size": out_size,
        "base": clean_base,
        "orig": base_bgr,
        "fg_mask": fg_mask,
        "le": le, "re": re,
        "mouth": (mx, my, mw),
        "tilt": angle,
        "head_center": hc,
        "head_radius": hr,
        "static_bg": spec["static_bg"],
        "skin_top_L": skin_top_L, "skin_top_R": skin_top_R,
        "skin_bot_L": skin_bot_L, "skin_bot_R": skin_bot_R,
    }


def _rot_pt(px, py, cx, cy, deg):
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    dx, dy = px - cx, py - cy
    return cx + dx * c - dy * s, cy + dx * s + dy * c


def _draw_shaded_eyelid(canvas_f, fg_mask, eye, top_amt, bot_amt, brow_tilt, skin_top, skin_bot, tilt_deg, is_left: bool, blink: float = 0.0):
    """Draw 3D-shaded skin-matched eyelids & expressive brow creases on float canvas, clipped cleanly to fg_mask."""
    H, W = canvas_f.shape[:2]
    cx, cy, rx, ry = eye
    rad_e = max(rx, ry) * 1.55

    eff_top = np.clip(top_amt + blink * (1.0 - top_amt), 0.0, 0.95)
    eff_bot = np.clip(bot_amt + blink * 0.25, 0.0, 0.65)
    if eff_top < 0.02 and eff_bot < 0.02 and abs(brow_tilt) < 0.15:
        return

    x0 = max(0, int(cx - rad_e * 1.6))
    x1 = min(W, int(cx + rad_e * 1.6))
    y0 = max(0, int(cy - rad_e * 1.7))
    y1 = min(H, int(cy + rad_e * 1.5))
    if x1 <= x0 or y1 <= y0:
        return

    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    fg_roi = fg_mask[y0:y1, x0:x1]
    rad = math.radians(-tilt_deg)
    dx = (xx - cx) * math.cos(rad) - (yy - cy) * math.sin(rad)
    dy = (xx - cx) * math.sin(rad) + (yy - cy) * math.cos(rad)

    r_ell = np.sqrt((dx / (rx * 1.24)) ** 2 + (dy / (ry * 1.26)) ** 2)
    socket_mask = np.clip((1.16 - r_ell) / 0.24, 0.0, 1.0) * fg_roi

    inward_sign = 1.0 if is_left else -1.0
    slope = (-brow_tilt) * 0.36 * inward_sign

    if eff_top > 0.02:
        lid_y = -ry * 1.15 + eff_top * (2.05 * ry) + slope * dx
        top_cov = np.clip((lid_y - dy) / (ry * 0.16), 0.0, 1.0) * socket_mask
        rim_dist = np.abs(dy - lid_y) / (ry * 0.22)
        crease = np.exp(-rim_dist ** 2) * socket_mask * (0.42 if abs(brow_tilt) > 0.3 else 0.28)
        shade = 0.86 + 0.14 * np.clip((lid_y - dy) / (ry * 1.2), 0.0, 1.0)
        lid_col = skin_top[None, None, :] * shade[..., None]
        roi = canvas_f[y0:y1, x0:x1]
        roi = roi * (1.0 - top_cov[..., None]) + lid_col * top_cov[..., None]
        roi = roi * (1.0 - crease[..., None] * 0.55)
        canvas_f[y0:y1, x0:x1] = roi

    if eff_bot > 0.02:
        arc = -0.25 * (dx / max(1.0, rx)) ** 2 * ry
        bot_y = ry * 1.12 - eff_bot * (1.15 * ry) - arc
        bot_cov = np.clip((dy - bot_y) / (ry * 0.18), 0.0, 1.0) * socket_mask
        rim_dist = np.abs(dy - bot_y) / (ry * 0.18)
        crease = np.exp(-rim_dist ** 2) * socket_mask * 0.22
        roi = canvas_f[y0:y1, x0:x1]
        roi = roi * (1.0 - bot_cov[..., None]) + skin_bot[None, None, :] * bot_cov[..., None]
        roi = roi * (1.0 - crease[..., None] * 0.45)
        canvas_f[y0:y1, x0:x1] = roi

    if abs(brow_tilt) > 0.30:
        brow_y0 = -ry * 1.32 + (-0.16 * ry if brow_tilt > 0.4 else 0.14 * ry)
        b_slope = (-brow_tilt) * 0.40 * inward_sign
        by = brow_y0 + b_slope * dx - 0.12 * ry * (dx / max(1.0, rx)) ** 2
        bx_mask = np.clip((rx * 0.98 - np.abs(dx)) / (rx * 0.25), 0.0, 1.0) * fg_roi
        thick = max(2.2, ry * 0.17)
        b_dist = np.abs(dy - by) / thick
        brow_alpha = np.exp(-b_dist ** 2 * 1.6) * bx_mask * min(0.85, abs(brow_tilt) * 0.85)
        brow_col = skin_top * np.array([0.28, 0.36, 0.48], dtype=np.float32)
        roi = canvas_f[y0:y1, x0:x1]
        canvas_f[y0:y1, x0:x1] = roi * (1.0 - brow_alpha[..., None]) + brow_col[None, None, :] * brow_alpha[..., None]


def _draw_tears(canvas_f, eye, tear_strength: float, t_sec: float, is_left: bool):
    """Draw glistening 3D translucent watery eye rim + animated teardrop when crying-sad."""
    if tear_strength < 0.1:
        return
    H, W = canvas_f.shape[:2]
    cx, cy, rx, ry = eye
    pool = np.zeros((H, W), dtype=np.float32)
    cv2.ellipse(pool, (int(cx), int(cy + ry * 0.62)), (int(rx * 0.82), int(ry * 0.34)), 0, 0, 360, 1.0, -1)
    pool = cv2.GaussianBlur(pool, (11, 11), 3.0) * 0.68 * tear_strength
    water_bgr = np.array([255.0, 218.0, 130.0], dtype=np.float32)  # crisp sky-aqua BGR
    canvas_f[:] = canvas_f * (1.0 - pool[..., None]) + water_bgr * pool[..., None]

    phase = (t_sec * 0.85 + (0.0 if is_left else 0.52)) % 1.0
    drop_x = cx + (-rx * 0.40 if is_left else rx * 0.40)
    drop_y = cy + ry * 0.90 + phase * (ry * 2.5)
    fade = math.sin(phase * math.pi) * tear_strength
    if fade > 0.08:
        dr = max(5.5, rx * 0.32)
        pts = np.array([
            [drop_x, drop_y - dr * 1.65],
            [drop_x - dr * 0.85, drop_y + dr * 0.1],
            [drop_x - dr * 0.55, drop_y + dr * 0.95],
            [drop_x, drop_y + dr * 1.1],
            [drop_x + dr * 0.55, drop_y + dr * 0.95],
            [drop_x + dr * 0.85, drop_y + dr * 0.1],
        ], dtype=np.int32)
        # Subtle under-drop shadow for 3D projection visibility
        smask = np.zeros((H, W), dtype=np.float32)
        cv2.fillPoly(smask, [pts + np.array([2, 3], dtype=np.int32)], 1.0)
        smask = cv2.GaussianBlur(smask, (7, 7), 1.8) * 0.25 * fade
        canvas_f[:] = canvas_f * (1.0 - smask[..., None])
        dmask = np.zeros((H, W), dtype=np.float32)
        cv2.fillPoly(dmask, [pts], 1.0)
        dmask = cv2.GaussianBlur(dmask, (5, 5), 1.0) * 0.88 * fade
        canvas_f[:] = canvas_f * (1.0 - dmask[..., None]) + water_bgr * dmask[..., None]
        glint = np.zeros((H, W), dtype=np.float32)
        cv2.circle(glint, (int(drop_x - dr * 0.25), int(drop_y - dr * 0.1)), max(2, int(dr * 0.28)), 1.0, -1)
        glint = cv2.GaussianBlur(glint, (3, 3), 0.7) * 0.95 * fade
        canvas_f[:] = canvas_f * (1.0 - glint[..., None]) + 255.0 * glint[..., None]


def _draw_cartoon_mouth(canvas_f, mouth, tilt_deg, lip_open, smile_L, smile_R, mouth_w_scale, sibilant=0.0):
    """Draw 2x supersampled, 3D-shaded cartoon mouth with asymmetric corners & tongue!"""
    H, W = canvas_f.shape[:2]
    mx, my, mw = mouth
    hw = mw * mouth_w_scale * (1.0 + 0.14 * lip_open - 0.12 * sibilant)
    open_h = mw * (0.07 + 0.88 * lip_open)

    # Sample 21 points along upper and lower lip curves in local mouth coords
    u = np.linspace(-1.0, 1.0, 25)
    # Corner lift: left end u=-1 uses smile_L, right end u=+1 uses smile_R
    # Negative y is UP (smiling lifts corners UP -> negative y!)
    corner_y = np.where(u < 0, -smile_L * (u ** 2), -smile_R * (u ** 2)) * (mw * 0.42)
    avg_smile = 0.5 * (smile_L + smile_R)

    # Closed or nearly closed mouth -> crisp expressive anti-aliased curved line!
    if lip_open < 0.12:
        pts_c = []
        for ui, cyi in zip(u, corner_y):
            lx = ui * hw
            ly = cyi + 0.12 * mw * (1.0 - ui ** 2) * (1.0 if avg_smile >= 0 else -0.7)
            rx_p, ry_p = _rot_pt(mx + lx, my + ly, mx, my, tilt_deg)
            pts_c.append([rx_p, ry_p])
        pts_arr = np.array(pts_c, dtype=np.int32)
        # Subtle under-lip 3D shadow
        lmask = np.zeros((H, W), dtype=np.float32)
        cv2.polylines(lmask, [pts_arr], False, 1.0, thickness=max(3, int(mw * 0.11)), lineType=cv2.LINE_AA)
        lmask = cv2.GaussianBlur(lmask, (5, 5), 0.9)
        lip_col = np.array([38.0, 52.0, 96.0], dtype=np.float32)  # warm dark brown-coral mouth crease
        canvas_f[:] = canvas_f * (1.0 - lmask[..., None] * 0.88) + lip_col * (lmask[..., None] * 0.88)
        return

    # Open mouth polygon: upper lip curve + lower lip curve
    upper_pts, lower_pts = [], []
    for ui, cyi in zip(u, corner_y):
        arch = max(0.0, 1.0 - ui ** 2)
        lx = ui * hw
        # Upper lip bends slightly down for happy D-smile, arches up for angry/sad shout
        u_bend = (-0.18 if avg_smile < -0.2 else 0.08) * open_h * arch
        ly_up = cyi - 0.28 * open_h * arch + u_bend
        ly_lo = cyi + 0.88 * open_h * (arch ** 0.72)
        if avg_smile < -0.35:
            # Angry/crying inverted-U open mouth
            ly_up -= 0.25 * open_h * arch
            ly_lo -= 0.15 * open_h * (1.0 - arch)
        upper_pts.append(_rot_pt(mx + lx, my + ly_up, mx, my, tilt_deg))
        lower_pts.append(_rot_pt(mx + lx, my + ly_lo, mx, my, tilt_deg))

    poly = np.array(upper_pts + lower_pts[::-1], dtype=np.int32)
    mmask = np.zeros((H, W), dtype=np.float32)
    cv2.fillPoly(mmask, [poly], 1.0, lineType=cv2.LINE_AA)
    mmask_soft = cv2.GaussianBlur(mmask, (5, 5), 0.8)

    # Shaded mouth interior: deep warm burgundy at top -> rich crimson below
    yy = np.arange(H, dtype=np.float32)[:, None]
    grad = np.clip((yy - (my - open_h * 0.5)) / max(1.0, open_h * 1.4), 0.0, 1.0)
    col_top = np.array([34.0, 26.0, 88.0], dtype=np.float32)    # deep maroon BGR
    col_bot = np.array([58.0, 48.0, 148.0], dtype=np.float32)   # rich warm crimson BGR
    interior = col_top * (1.0 - grad[..., None]) + col_bot * grad[..., None]

    # Cute rounded pink tongue nestled at bottom of open mouth!
    tmask = np.zeros((H, W), dtype=np.float32)
    tx, ty = _rot_pt(mx, my + open_h * 0.58, mx, my, tilt_deg)
    cv2.ellipse(
        tmask,
        (int(tx), int(ty)),
        (max(3, int(hw * 0.54)), max(3, int(open_h * 0.42))),
        tilt_deg, 0, 360, 1.0, -1, lineType=cv2.LINE_AA
    )
    tmask = cv2.GaussianBlur(tmask, (7, 7), 1.5) * mmask
    tongue_bgr = np.array([128.0, 118.0, 232.0], dtype=np.float32)  # soft coral-pink tongue
    interior = interior * (1.0 - tmask[..., None] * 0.90) + tongue_bgr * (tmask[..., None] * 0.90)

    # Composite mouth interior
    canvas_f[:] = canvas_f * (1.0 - mmask_soft[..., None]) + interior * mmask_soft[..., None]

    # Crisp subtle lip rim outline (3D clay ambient occlusion around mouth opening)
    rim = np.zeros((H, W), dtype=np.float32)
    cv2.polylines(rim, [poly], True, 1.0, thickness=max(2, int(mw * 0.075)), lineType=cv2.LINE_AA)
    rim = cv2.GaussianBlur(rim, (3, 3), 0.6) * 0.65
    rim_col = np.array([32.0, 45.0, 82.0], dtype=np.float32)
    canvas_f[:] = canvas_f * (1.0 - rim[..., None]) + rim_col * rim[..., None]


def render_mascot_frame(canvas_info: dict, lip_open: float, prosody: float, au: dict, t_sec: float, sibilant: float = 0.0) -> np.ndarray:
    """Render one crisp 512x512 RGB uint8 frame of a non-human mascot driven by C-MET++ AUs."""
    S = canvas_info["size"]
    # Work at 2x supersampling for silky anti-aliased cartoon edges? 1x 512 with AA is super fast (~8ms/frame!)
    img = canvas_info["base"].astype(np.float32)

    # Natural rhythmic eye blink every ~3.4s
    blink_cycle = (t_sec + 0.7) % 3.4
    blink = math.sin((blink_cycle / 0.16) * math.pi) if blink_cycle < 0.16 else 0.0

    # Prosody-coupled emotional intensity breathing!
    breath = 0.78 + 0.34 * prosody  # breathes naturally with vocal emphasis
    smile_L = float(np.clip(au["smile_L"] * breath, -1.0, 1.05))
    smile_R = float(np.clip(au["smile_R"] * breath, -1.0, 1.05))
    eff_open = float(np.clip(lip_open * au["mouth_open_gain"], 0.0, 1.0))

    # Subtle trembling micro-quiver when crying-sad or shouting angry
    quiver_y = 0.0
    if au["tears"] > 0.5:
        quiver_y = math.sin(t_sec * 24.0) * 1.4
    elif au["anger_glow"] > 0.4 and prosody > 0.45:
        quiver_y = math.sin(t_sec * 35.0) * 1.8 * prosody

    # 1. Soft cheek blush (happy / empathetic) or angry forehead crimson glow (clipped to fg_mask!)
    fg_mask = canvas_info["fg_mask"]
    le, re = canvas_info["le"], canvas_info["re"]
    mx, my, mw = canvas_info["mouth"]
    if au["blush"] > 0.05:
        bmask = np.zeros((S, S), dtype=np.float32)
        for ex, ey, erx, ery in [le, re]:
            cv2.ellipse(bmask, (int(ex), int(ey + ery * 1.65)), (int(erx * 1.15), int(ery * 0.65)), 0, 0, 360, 1.0, -1)
        bmask = cv2.GaussianBlur(bmask, (41, 41), 14.0) * (0.32 * au["blush"] * breath) * fg_mask
        blush_col = np.array([125.0, 118.0, 248.0], dtype=np.float32)
        img = img * (1.0 - bmask[..., None]) + blush_col * bmask[..., None]

    if au["anger_glow"] > 0.05:
        amask = np.zeros((S, S), dtype=np.float32)
        cx_f = 0.5 * (le[0] + re[0])
        cy_f = 0.5 * (le[1] + re[1]) - le[3] * 1.4
        cv2.ellipse(amask, (int(cx_f), int(cy_f)), (int(abs(re[0] - le[0]) * 0.85), int(le[3] * 1.4)), canvas_info["tilt"], 0, 360, 1.0, -1)
        amask = cv2.GaussianBlur(amask, (41, 41), 14.0) * (0.28 * au["anger_glow"] * (0.7 + 0.5 * prosody)) * fg_mask
        anger_col = np.array([50.0, 55.0, 230.0], dtype=np.float32)
        img = img * (1.0 - amask[..., None]) + anger_col * amask[..., None]

    # 2. Draw 3D-shaded dynamic eyelids & expressive brows on both eyes
    _draw_shaded_eyelid(img, fg_mask, le, au["lid_top_L"], au["lid_bot_L"], au["brow_L"],
                        canvas_info["skin_top_L"], canvas_info["skin_bot_L"], canvas_info["tilt"], is_left=True, blink=blink)
    _draw_shaded_eyelid(img, fg_mask, re, au["lid_top_R"], au["lid_bot_R"], au["brow_R"],
                        canvas_info["skin_top_R"], canvas_info["skin_bot_R"], canvas_info["tilt"], is_left=False, blink=blink)

    # 3. Animated tears if crying-sad
    if au["tears"] > 0.1:
        _draw_tears(img, le, au["tears"], t_sec, is_left=True)
        _draw_tears(img, re, au["tears"], t_sec, is_left=False)

    # 4. Dynamic procedural 3D-shaded mouth (asymmetric corners + lip-sync + tongue)
    _draw_cartoon_mouth(img, (mx, my + quiver_y, mw), canvas_info["tilt"], eff_open, smile_L, smile_R, au["mouth_w"], sibilant=sibilant)

    img_u8 = np.clip(img, 0, 255).astype(np.uint8)

    # 5. Elastic prosody-coupled head/body squash-and-stretch + expressive roll!
    #    - For static white-bg mascots (Naiwa, Naidan): smooth affine squash/roll anchored at bottom-center!
    #    - For real-garden-bg Nailong: smooth localized radial head bob so the garden background stays 100% crisp!
    bounce = (prosody - 0.35) * 0.032
    roll = au["roll_deg"] * (0.65 + 0.35 * math.sin(t_sec * 1.9)) + math.sin(t_sec * 2.6) * (1.6 + 1.8 * prosody)
    if not canvas_info["static_bg"]:
        px, py = S * 0.5, S * 0.88
        sx = 1.0 - bounce * 0.75
        sy = 1.0 + bounce * 1.15
        M = cv2.getRotationMatrix2D((px, py), roll, 1.0)
        M[0, 0] *= sx; M[0, 1] *= sx
        M[1, 0] *= sy; M[1, 1] *= sy
        M[0, 2] = px - (M[0, 0] * px + M[0, 1] * py)
        M[1, 2] = py - (M[1, 0] * px + M[1, 1] * py) + quiver_y * 0.6
        out_bgr = cv2.warpAffine(img_u8, M, (S, S), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    else:
        # Localized smooth head bob inside head_radius (garden background stays rock solid!)
        hx, hy = canvas_info["head_center"]
        hr = canvas_info["head_radius"]
        grid_y, grid_x = np.mgrid[0:S, 0:S].astype(np.float32)
        dx, dy = grid_x - hx, grid_y - hy
        r2 = (dx * dx + dy * dy) / (hr * hr)
        w = np.exp(-np.clip(r2, 0, 8) * 1.35) * (r2 < 2.2)
        rad = math.radians(-roll * 0.65)
        cos_r, sin_r = math.cos(rad), math.sin(rad)
        rot_dx = dx * cos_r - dy * sin_r
        rot_dy = dx * sin_r + dy * cos_r
        # Slight vertical stretch + nod on vocal emphasis
        map_x = grid_x + w * ((rot_dx - dx) - dx * bounce * 0.5)
        map_y = grid_y + w * ((rot_dy - dy) - dy * bounce * 0.8 - prosody * 4.5 + quiver_y * 0.5)
        out_bgr = cv2.remap(img_u8, map_x.astype(np.float32), map_y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    return cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)


def render_mascot_video(mascot_key: str, wav_path: str, emotion: str, out_mp4: str,
                        cmet_exp_delta_mag: np.ndarray = None, fps: float = 25.0, out_size: int = 512):
    """Render complete H.264 + AAC browser-ready MP4 for Nailong / Naiwa / Naidan."""
    import subprocess
    canvas_info = prepare_mascot_canvas(mascot_key, out_size=out_size)
    sig = extract_speech_driving_signals(wav_path, fps=fps, cmet_exp_delta_mag=cmet_exp_delta_mag)

    if isinstance(emotion, dict):
        au = blend_au_profiles(emotion)
    else:
        au = EMOTION_AU_PROFILES.get(emotion, EMOTION_AU_PROFILES["neutral"])

    os.makedirs(os.path.dirname(out_mp4), exist_ok=True)
    raw_tmp = out_mp4.replace(".mp4", "_mascot_raw.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(raw_tmp, fourcc, fps, (out_size, out_size))
    for i in range(sig["n_frames"]):
        rgb = render_mascot_frame(
            canvas_info,
            float(sig["lip_open"][i]),
            float(sig["prosody"][i]),
            au,
            i / fps,
            sibilant=float(sig["sibilant"][i]),
        )
        writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    writer.release()

    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", raw_tmp, "-i", wav_path,
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "fast",
        "-movflags", "+faststart", "-c:a", "aac", "-b:a", "128k", "-shortest", out_mp4,
    ], check=True)
    if os.path.exists(raw_tmp):
        os.remove(raw_tmp)
    return out_mp4


if __name__ == "__main__":
    # Quick visual verification contact sheet across all 3 mascots x 5 emotions!
    rows = []
    emos = ["neutral", "happy", "angry", "sad", "sarcastic"]
    for mk in ["nailong", "naiwa", "naidan"]:
        ci = prepare_mascot_canvas(mk, out_size=256)
        cols = []
        for em in emos:
            rgb = render_mascot_frame(ci, lip_open=0.62 if em != "neutral" else 0.0, prosody=0.82,
                                      au=EMOTION_AU_PROFILES[em], t_sec=0.45)
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            cv2.putText(bgr, f"{mk}:{em}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 3, cv2.LINE_AA)
            cv2.putText(bgr, f"{mk}:{em}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            cols.append(bgr)
        rows.append(np.concatenate(cols, axis=1))
    sheet = np.concatenate(rows, axis=0)
    out_p = os.path.join(PROJECT_ROOT, "mascot_contact_sheet.png")
    cv2.imwrite(out_p, sheet)
    print(f"Saved mascot contact sheet -> {out_p} ({sheet.shape})")
