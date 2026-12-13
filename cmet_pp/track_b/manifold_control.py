"""
Track B2: Manifold Trust-Region Projection + Safe Continuous Intensity & SLERP Emotion Blending.

Addresses Hardship 4 of C-MET (Table 1 & Table 6):
  1. Off-manifold drift: C-MET's L_dir constrains direction without norm, causing predicted
     10-dim EDTalk expression vectors to drift out of EDTalk's valid manifold, degrading FID/FVD
     by +11 to +14 points.
  2. Trust-Region Projection: Uses empirical 10-dim EDTalk expression covariance Sigma_v and
     mean mu_v (129,530 real frames) to apply smooth radial tanh compression in whitened
     Mahalanobis space + per-frame edit-norm guard, pulling off-manifold frames back onto
     EDTalk's high-density support while preserving emotion direction.
  3. Safe Continuous Control: alpha in [0.0, 1.5] without face collapse, plus SLERP
     multi-emotion blending & keyframe temporal emotion trajectories.
"""

import os
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
CACHE_DIR = os.path.join(PROJECT_ROOT, "cmet_pp/cache")


class ManifoldTrustRegion:
    def __init__(self, mean: torch.Tensor, eigvals: torch.Tensor, eigvecs: torch.Tensor,
                 tau_soft: float = 3.2, tau_max: float = 4.4, max_delta_norm: float = 4.2):
        self.mean = mean.float()                  # (10,)
        self.eigvals = eigvals.float().clamp(min=1e-5)
        self.eigvecs = eigvecs.float()            # (10, 10)
        # Whitening & unwhitening matrices
        self.W_whiten = self.eigvecs @ torch.diag(1.0 / torch.sqrt(self.eigvals)) @ self.eigvecs.T
        self.W_unwhiten = self.eigvecs @ torch.diag(torch.sqrt(self.eigvals)) @ self.eigvecs.T
        self.tau_soft = float(tau_soft)
        self.tau_max = float(tau_max)
        self.max_delta_norm = float(max_delta_norm)

    @classmethod
    def from_cache(cls, cache_path: str = None, tau_soft: float = 3.2,
                   tau_max: float = 4.4, max_delta_norm: float = 4.2):
        if cache_path is None:
            cache_path = os.path.join(CACHE_DIR, "cremad_edtalk_2069.pt")
        stats = torch.load(cache_path, map_location="cpu")["manifold_stats"]
        return cls(
            mean=stats["mean"],
            eigvals=stats["eigvals"],
            eigvecs=stats["eigvecs"],
            tau_soft=tau_soft,
            tau_max=tau_max,
            max_delta_norm=max_delta_norm,
        )

    def mahalanobis_dist(self, x: torch.Tensor) -> torch.Tensor:
        dev = x.device
        mu = self.mean.to(dev)
        W = self.W_whiten.to(dev)
        z = (x.float() - mu) @ W
        return z.norm(dim=-1)

    def project(self, pred_exp: torch.Tensor, ED_neu: torch.Tensor = None,
                tau_soft: float = None, tau_max: float = None,
                max_delta_norm: float = None) -> torch.Tensor:
        """
        Smoothly project predicted 10-dim EDTalk expression trajectory onto the
        valid EDTalk trust region:
          Step 1: Soft-cap edit step ||pred_exp - ED_neu||_2 via smooth tanh
          Step 2: Soft-cap Mahalanobis radius in whitened EDTalk expression space
        """
        dev = pred_exp.device
        x = pred_exp.float()
        ts = self.tau_soft if tau_soft is None else tau_soft
        tm = self.tau_max if tau_max is None else tau_max
        md = self.max_delta_norm if max_delta_norm is None else max_delta_norm

        # Step 1: Soft edit-step guard (prevents alpha > 1.0 from blowing up lips/jaw)
        if ED_neu is not None and md > 0:
            neu = ED_neu.float().to(dev)
            delta = x - neu
            d_norm = delta.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            d_soft = md * 0.72
            excess = (d_norm - d_soft).clamp(min=0.0)
            span = max(1e-4, md - d_soft)
            new_norm = torch.where(
                d_norm > d_soft,
                d_soft + span * torch.tanh(excess / span),
                d_norm,
            )
            x = neu + delta * (new_norm / d_norm)

        # Step 2: Speaker-adaptive Mahalanobis trust-region soft radial compression
        # Never crush a speaker's own neutral radius r_neu (works seamlessly across CREMA-D, MEAD, wild portraits!)
        mu = self.mean.to(dev)
        W = self.W_whiten.to(dev)
        W_inv = self.W_unwhiten.to(dev)

        z = (x - mu) @ W  # (..., 10) whitened coordinates
        r = z.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        if ED_neu is not None:
            z_neu = (ED_neu.float().to(dev) - mu) @ W
            r_neu = z_neu.norm(dim=-1, keepdim=True)
            ts_eff = torch.clamp(r_neu + 0.25, min=ts)
            tm_eff = torch.clamp(r_neu + 1.15, min=tm)
        else:
            ts_eff = torch.full_like(r, ts)
            tm_eff = torch.full_like(r, tm)

        span_r = (tm_eff - ts_eff).clamp(min=1e-4)
        r_new = torch.where(
            r > ts_eff,
            ts_eff + span_r * torch.tanh((r - ts_eff) / span_r),
            r,
        )
        z_proj = z * (r_new / r)
        x_proj = mu + z_proj @ W_inv
        return x_proj


def slerp_vectors(v0: torch.Tensor, v1: torch.Tensor, t: float, preserve_norm: bool = True) -> torch.Tensor:
    """
    Spherical Linear Interpolation (SLERP) between two emotion semantic vectors in R^1024.
    Preserves semantic norm along the hypersphere so blended emotions (e.g. 60% Charisma + 40% Happy)
    stay vivid instead of collapsing toward neutral.
    """
    v0 = v0.float()
    v1 = v1.float()
    n0 = v0.norm().clamp(min=1e-6)
    n1 = v1.norm().clamp(min=1e-6)
    u0 = v0 / n0
    u1 = v1 / n1

    dot = torch.clamp(torch.dot(u0, u1), -0.9995, 0.9995)
    omega = torch.acos(dot)
    if omega.item() < 1e-3:
        u = F.normalize((1.0 - t) * u0 + t * u1, dim=0)
    else:
        sin_o = torch.sin(omega)
        u = (torch.sin((1.0 - t) * omega) / sin_o) * u0 + (torch.sin(t * omega) / sin_o) * u1

    if preserve_norm:
        target_n = (1.0 - t) * n0 + t * n1
        return u * target_n
    return u


def blend_emotions_slerp(vec_list: list, weights: list, target_norm: float = None) -> torch.Tensor:
    """
    Blend 2+ emotion semantic vectors using progressive SLERP with normalized weights.
    """
    w = np.asarray(weights, dtype=np.float64)
    w = np.maximum(w, 0.0)
    if w.sum() < 1e-8:
        return torch.zeros_like(vec_list[0]).float()
    w = w / w.sum()

    acc = vec_list[0].float()
    acc_w = float(w[0])
    for i in range(1, len(vec_list)):
        wi = float(w[i])
        if wi <= 1e-6:
            continue
        t = wi / (acc_w + wi)
        acc = slerp_vectors(acc, vec_list[i].float(), t, preserve_norm=True)
        acc_w += wi

    if target_norm is not None and acc.norm() > 1e-6:
        acc = acc * (target_norm / acc.norm())
    return acc


def build_temporal_emotion_trajectory(keyframes: list, num_frames: int) -> torch.Tensor:
    """
    Build a smooth (num_frames, 1024) emotion semantic trajectory across keyframes!
    keyframes: list of (frac_time in [0, 1], emotion_vector (1024,)) sorted by frac_time.
    Uses cosine easing + SLERP between consecutive keyframes so transitions
    (e.g. Neutral -> Happy -> Surprised -> Sarcastic) are silky smooth.
    """
    keyframes = sorted(keyframes, key=lambda kv: kv[0])
    traj = []
    for f in range(num_frames):
        u = f / max(1, num_frames - 1)
        if u <= keyframes[0][0]:
            traj.append(keyframes[0][1].float())
            continue
        if u >= keyframes[-1][0]:
            traj.append(keyframes[-1][1].float())
            continue
        for k in range(len(keyframes) - 1):
            t0, v0 = keyframes[k]
            t1, v1 = keyframes[k + 1]
            if t0 <= u <= t1:
                local_t = (u - t0) / max(1e-6, t1 - t0)
                # Cosine easing for natural acceleration/deceleration
                eased_t = 0.5 * (1.0 - np.cos(np.pi * local_t))
                # If either keyframe is near-zero (neutral), linear-fade smoothly
                if v0.norm() < 1e-3 or v1.norm() < 1e-3:
                    vec = (1.0 - eased_t) * v0.float() + eased_t * v1.float()
                else:
                    vec = slerp_vectors(v0, v1, float(eased_t), preserve_norm=True)
                traj.append(vec)
                break
    return torch.stack(traj, dim=0)  # (num_frames, 1024)
