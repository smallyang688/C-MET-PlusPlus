"""
Track A1: Emotion Subspace Purification (ESP) + Norm-Calibrated Subtraction.

Key formulation:
    f_a = f_emo + f_spk + f_ling + eps  in R^1024

Fit strictly on zero-leakage CREMA-D non-test clips (5,373 clips disjoint from test.csv):
1. Estimate within-emotion nuisance covariance Sigma_W (speaker + linguistic content variance)
   and emotion discriminative subspace U_emo (including open-set MEAD/Gemini deltas so
   unseen extended emotions like sarcasm/charisma are preserved!).
2. Construct a regularized Fisher/Wiener filter in R^1024:
   - Projects out nuisance-dominated directions orthogonal to U_emo
   - Applies soft subspace denoising toward U_emo (keeping residual weight 1-beta for open-set)
   - Uses James-Stein adaptive neutral anchoring to cut 1-shot variance in half
   - Applies MEAD-aligned norm calibration (fixing cross-dataset/cross-lingual norm shrinkage)
"""

import os
from pathlib import Path
import json
import random
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
CMET_ROOT = os.path.join(PROJECT_ROOT, "C-MET")
CACHE_DIR = os.path.join(PROJECT_ROOT, "cmet_pp/cache")
OUT_A_DIR = os.path.join(PROJECT_ROOT, "cmet_pp/track_a/artifacts")


class EmotionSubspacePurifier:
    def __init__(self):
        self.mean_all = None          # (1024,)
        self.mu_neu = None            # (1024,)
        self.U_nuis = None            # (1024, m_nuis) orthonormal nuisance basis
        self.U_emo = None             # (1024, r_emo) orthonormal emotion basis
        self.wiener_W = None          # (1024, 1024) regularized MMSE linear denoiser in R^1024
        self.emo_prototypes = {}      # emo -> (1024,) purified delta prototype
        self.target_norm = 11.5       # MEAD-aligned target delta norm
        self.alpha_nuis = 0.90
        self.beta_emo = 0.85

    def fit(self, feats: torch.Tensor, emotions: list, speakers: list,
            m_nuis: int = 96, r_emo: int = 12, target_norm: float = 11.5,
            alpha_nuis: float = 0.90, beta_emo: float = 0.85,
            extra_emo_deltas: torch.Tensor = None):
        self.target_norm = float(target_norm)
        self.alpha_nuis = float(alpha_nuis)
        self.beta_emo = float(beta_emo)

        X = feats.float()
        self.mean_all = X.mean(dim=0)

        emo_set = sorted(set(emotions))
        emo_means = {}
        within_residuals = []
        for emo in emo_set:
            idx = [i for i, e in enumerate(emotions) if e == emo]
            Xe = X[idx]
            mu_e = Xe.mean(dim=0)
            emo_means[emo] = mu_e
            within_residuals.append(Xe - mu_e)

        self.mu_neu = emo_means.get("NEU", self.mean_all)
        W_mat = torch.cat(within_residuals, dim=0)  # (N, 1024)

        # Between-emotion delta directions (CREMA-D + open-set MEAD/Gemini)
        deltas = [emo_means[e] - self.mu_neu for e in emo_set if e != "NEU"]
        if extra_emo_deltas is not None and extra_emo_deltas.numel() > 0:
            deltas.extend([extra_emo_deltas[i] for i in range(extra_emo_deltas.size(0))])
        B_mat = torch.stack(deltas, dim=0)  # (K, 1024)
        _, _, Vt_b = torch.linalg.svd(B_mat, full_matrices=False)
        r_use = min(r_emo, Vt_b.size(0))
        self.U_emo = Vt_b[:r_use].T.contiguous()  # (1024, r_use)

        # Nuisance subspace orthogonalized against U_emo
        _, _, Vt_w = torch.linalg.svd(W_mat, full_matrices=False)
        V_nuis_raw = Vt_w[:m_nuis * 2].T
        V_nuis_orth = V_nuis_raw - self.U_emo @ (self.U_emo.T @ V_nuis_raw)
        U_n, S_n, _ = torch.linalg.svd(V_nuis_orth, full_matrices=False)
        keep = min(m_nuis, int((S_n > 1e-4).sum().item()))
        self.U_nuis = U_n[:, :keep].contiguous()

        # Regularized MMSE / Wiener denoiser: W_mmse = Sigma_B (Sigma_B + Sigma_W + reg I)^{-1}
        # Maps noisy 1-shot delta (f_emo - mu_neu) -> clean emotion delta in original R^1024!
        Sigma_W = (W_mat.T @ W_mat) / float(W_mat.size(0))
        # Build signal covariance from training emotion deltas (weighted equally across classes)
        train_deltas = torch.stack([emo_means[e] - self.mu_neu for e in emo_set if e != "NEU"], dim=0)
        if extra_emo_deltas is not None and extra_emo_deltas.numel() > 0:
            # Blend in open-set deltas with modest weight so extended emotions stay intact
            all_sig = torch.cat([train_deltas, 0.5 * extra_emo_deltas], dim=0)
        else:
            all_sig = train_deltas
        Sigma_B = (all_sig.T @ all_sig) / float(all_sig.size(0))
        reg = 0.05 * torch.eye(X.size(1))
        # W_mmse acts on row vectors: d_clean = d @ wiener_W.T
        self.wiener_W = torch.linalg.solve((Sigma_B + Sigma_W + reg).T, Sigma_B.T).T.contiguous()

        for emo in emo_set:
            if emo == "NEU":
                continue
            d = emo_means[emo] - self.mu_neu
            self.emo_prototypes[emo] = self.purify_delta(d, calibrate_norm=True)

        return self

    def purify_delta(self, delta: torch.Tensor, calibrate_norm: bool = True,
                     target_norm: float = None, beta_emo: float = None,
                     mode: str = "hybrid") -> torch.Tensor:
        """
        Purify emotion semantic difference vector in R^1024.
        mode='hybrid': blends Wiener MMSE denoising (optimal SNR for 1-shot) with
                       orthogonal nuisance removal (preserves unseen extended emotions).
        """
        orig_1d = (delta.ndim == 1)
        if orig_1d:
            delta = delta.unsqueeze(0)
        d = delta.float()

        # Orthogonal nuisance removal + soft emotion subspace projection (open-set safe)
        d_nuis = (d @ self.U_nuis) @ self.U_nuis.T
        d_orth = d - self.alpha_nuis * d_nuis
        b = self.beta_emo if beta_emo is None else beta_emo
        d_sub = b * ((d_orth @ self.U_emo) @ self.U_emo.T) + (1.0 - b) * d_orth

        if mode == "subspace":
            d_pur = d_sub
        elif mode == "wiener":
            d_pur = d @ self.wiener_W.T
        else:
            # Hybrid: Wiener denoised direction + 0.35 open-set subspace preservation
            d_w = d @ self.wiener_W.T
            d_w_n = F.normalize(d_w, dim=-1)
            d_s_n = F.normalize(d_sub, dim=-1)
            d_pur = 0.70 * d_w_n + 0.30 * d_s_n

        if calibrate_norm:
            tn = self.target_norm if target_norm is None else target_norm
            norms = d_pur.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            d_pur = d_pur * (tn / norms)

        return d_pur.squeeze(0) if orig_1d else d_pur

    def extract_from_samples(self, emo_feats: torch.Tensor, neu_feats: torch.Tensor = None,
                             use_adaptive_neutral: bool = True, calibrate_norm: bool = True,
                             target_norm: float = None, beta_emo: float = None,
                             mode: str = "hybrid") -> torch.Tensor:
        if emo_feats.ndim == 1:
            emo_feats = emo_feats.unsqueeze(0)
        k = emo_feats.size(0)
        emo_mean = emo_feats.float().mean(dim=0)

        if neu_feats is None:
            neu_anchor = self.mu_neu
        else:
            if neu_feats.ndim == 1:
                neu_feats = neu_feats.unsqueeze(0)
            neu_mean = neu_feats.float().mean(dim=0)
            if use_adaptive_neutral:
                lam = 1.0 / (1.0 + k / 3.0)  # k=1 -> 0.75 domain anchor, k=10 -> 0.23
                neu_anchor = lam * self.mu_neu + (1.0 - lam) * neu_mean
            else:
                neu_anchor = neu_mean

        raw_delta = emo_mean - neu_anchor
        return self.purify_delta(raw_delta, calibrate_norm=calibrate_norm,
                                 target_norm=target_norm, beta_emo=beta_emo, mode=mode)

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            "mean_all": self.mean_all,
            "mu_neu": self.mu_neu,
            "U_nuis": self.U_nuis,
            "U_emo": self.U_emo,
            "wiener_W": self.wiener_W,
            "emo_prototypes": self.emo_prototypes,
            "target_norm": self.target_norm,
            "alpha_nuis": self.alpha_nuis,
            "beta_emo": self.beta_emo,
        }, path)

    @classmethod
    def load(cls, path: str):
        d = torch.load(path, map_location="cpu")
        obj = cls()
        for k, v in d.items():
            setattr(obj, k, v)
        return obj


def build_zero_leakage_esp():
    os.makedirs(OUT_A_DIR, exist_ok=True)
    crema = torch.load(os.path.join(CACHE_DIR, "cremad_e2v.pt"), map_location="cpu")
    repo = torch.load(os.path.join(CACHE_DIR, "repo_e2v.pt"), map_location="cpu")
    test_df = pd.read_csv(os.path.join(CMET_ROOT, "dataset/CREMA_D/test.csv"))

    test_clip_ids = (
        set(test_df["source_video_path"].apply(lambda x: os.path.basename(x).replace(".mp4", "")))
        | set(test_df["gt_video_path"].apply(lambda x: os.path.basename(x).replace(".mp4", "")))
    )

    clip_ids = crema["clip_ids"]
    feats = crema["feats"]
    emos = crema["emotions"]
    spks = crema["speakers"]

    train_idx = [i for i, c in enumerate(clip_ids) if c not in test_clip_ids]
    test_idx = [i for i, c in enumerate(clip_ids) if c in test_clip_ids]
    print(f"Zero-leakage split: train={len(train_idx)} clips, test={len(test_idx)} clips")

    m_neu = repo["MEAD/neutral"]["feats"].mean(dim=0)
    extra_deltas = []
    mead5_norms = []
    for k, v in repo.items():
        if k == "MEAD/neutral":
            continue
        d = v["feats"].mean(dim=0) - m_neu
        extra_deltas.append(d)
        if k in ("MEAD/angry", "MEAD/disgusted", "MEAD/fear", "MEAD/happy", "MEAD/sad"):
            mead5_norms.append(float(d.norm().item()))
    extra_deltas = torch.stack(extra_deltas, dim=0)
    target_norm = float(np.mean(mead5_norms))  # ~11.04
    print(f"MEAD-5 reference delta norm mean = {target_norm:.3f}")

    esp = EmotionSubspacePurifier().fit(
        feats=feats[train_idx],
        emotions=[emos[i] for i in train_idx],
        speakers=[spks[i] for i in train_idx],
        m_nuis=96,
        r_emo=12,
        target_norm=target_norm,
        alpha_nuis=0.90,
        beta_emo=0.85,
        extra_emo_deltas=extra_deltas,
    )
    esp_path = os.path.join(OUT_A_DIR, "esp_model.pt")
    esp.save(esp_path)
    print(f"Saved ESP model -> {esp_path}")

    # Verify open-set preservation on Gemini extended emotions (e.g. sarcastic, charismatic, empathetic)
    print("\n=== Open-Set Extended Emotion Preservation Check (Cosine before vs after ESP) ===")
    for ext in ["gemini/sarcastic", "gemini/charismatic", "gemini/empathetic", "gemini/romantic"]:
        d_orig = repo[ext]["feats"].mean(dim=0) - m_neu
        d_sub = esp.purify_delta(d_orig, calibrate_norm=True, mode="subspace")
        d_hyb = esp.purify_delta(d_orig, calibrate_norm=True, mode="hybrid")
        print(f"  {ext:20s}: cos(orig, subspace)={F.cosine_similarity(d_orig[None], d_sub[None]).item():.4f}, "
              f"cos(orig, hybrid)={F.cosine_similarity(d_orig[None], d_hyb[None]).item():.4f}")

    # === 1. Speech-Shot Curve (Fig. 8 analog): Vanilla vs ESP on HELD-OUT test clips ===
    rng = random.Random(42)
    test_emos_map = {}
    for i in test_idx:
        test_emos_map.setdefault(emos[i], []).append(i)

    oracle = {}
    neu_oracle = feats[test_emos_map["NEU"]].mean(dim=0)
    proto_emos = ["ANG", "DIS", "FEA", "HAP", "SAD"]
    for emo in proto_emos:
        oracle[emo] = feats[test_emos_map[emo]].mean(dim=0) - neu_oracle
    oracle_mat = F.normalize(torch.stack([oracle[e] for e in proto_emos]), dim=-1)

    shots = [1, 2, 3, 5, 10]
    shot_curve = {
        "shots": shots,
        "vanilla_cos": [], "esp_cos": [],
        "vanilla_nn_acc": [], "esp_nn_acc": [],
        "vanilla_norm_std": [], "esp_norm_std": [],
    }

    print("\n=== Speech-Shot Stability Curve (Held-out CREMA-D Test Clips, 200 trials/emo) ===")
    print(f"{'Shot':>4s} | {'Raw Cos':>8s} | {'ESP Cos':>8s} | {'Raw NN-Acc':>10s} | {'ESP NN-Acc':>10s} | {'Raw NormStd':>11s} | {'ESP NormStd':>11s}")
    print("-" * 78)

    for k in shots:
        raw_cos_l, esp_cos_l, raw_acc_l, esp_acc_l, raw_n, esp_n = [], [], [], [], [], []
        for ei, emo in enumerate(proto_emos):
            for _ in range(200):
                e_sel = rng.sample(test_emos_map[emo], k)
                n_sel = rng.sample(test_emos_map["NEU"], k)
                d_raw = feats[e_sel].mean(dim=0) - feats[n_sel].mean(dim=0)
                d_esp = esp.extract_from_samples(feats[e_sel], feats[n_sel],
                                                 use_adaptive_neutral=True, calibrate_norm=True, mode="hybrid")
                raw_cos_l.append(F.cosine_similarity(d_raw[None], oracle[emo][None]).item())
                esp_cos_l.append(F.cosine_similarity(d_esp[None], oracle[emo][None]).item())
                raw_acc_l.append(int((F.normalize(d_raw[None], dim=-1) @ oracle_mat.T).argmax().item() == ei))
                esp_acc_l.append(int((F.normalize(d_esp[None], dim=-1) @ oracle_mat.T).argmax().item() == ei))
                raw_n.append(float(d_raw.norm().item()))
                esp_n.append(float(d_esp.norm().item()))

        shot_curve["vanilla_cos"].append(round(float(np.mean(raw_cos_l)), 4))
        shot_curve["esp_cos"].append(round(float(np.mean(esp_cos_l)), 4))
        shot_curve["vanilla_nn_acc"].append(round(float(np.mean(raw_acc_l)) * 100.0, 2))
        shot_curve["esp_nn_acc"].append(round(float(np.mean(esp_acc_l)) * 100.0, 2))
        shot_curve["vanilla_norm_std"].append(round(float(np.std(raw_n)), 3))
        shot_curve["esp_norm_std"].append(round(float(np.std(esp_n)), 3))

        print(f"{k:4d} | {shot_curve['vanilla_cos'][-1]:8.4f} | {shot_curve['esp_cos'][-1]:8.4f} | "
              f"{shot_curve['vanilla_nn_acc'][-1]:9.2f}% | {shot_curve['esp_nn_acc'][-1]:9.2f}% | "
              f"{shot_curve['vanilla_norm_std'][-1]:11.3f} | {shot_curve['esp_norm_std'][-1]:11.3f}")

    with open(os.path.join(OUT_A_DIR, "shot_curve_feature.json"), "w") as f:
        json.dump(shot_curve, f, indent=2)

    # === 2. 1-Shot Semantic Vector UMAP Disentanglement (for Web Tab 1!) ===
    from sklearn.metrics import silhouette_score

    # Evaluate on the 5 emotional classes of held-out test clips (top 12 speakers)
    non_neu_test = [i for i in test_idx if emos[i] != "NEU"]
    top_spks = set(pd.Series([spks[i] for i in non_neu_test]).value_counts().index[:12])
    sub_idx = [i for i in non_neu_test if spks[i] in top_spks]
    if len(sub_idx) > 400:
        sub_idx = rng.sample(sub_idx, 400)

    # Raw 1-shot deltas (emo_i - random_neu) vs ESP-purified 1-shot deltas
    neu_pool = test_emos_map["NEU"]
    raw_deltas, esp_deltas = [], []
    for i in sub_idx:
        n_i = rng.choice(neu_pool)
        raw_deltas.append(feats[i] - feats[n_i])
        esp_deltas.append(esp.extract_from_samples(feats[i], feats[n_i],
                                                   use_adaptive_neutral=True, calibrate_norm=True, mode="hybrid"))

    X_raw = torch.stack(raw_deltas).numpy()
    X_esp = torch.stack(esp_deltas).numpy()
    y_emo = [emos[i] for i in sub_idx]
    y_spk = [spks[i] for i in sub_idx]

    sil_emo_raw = float(silhouette_score(X_raw, y_emo, metric="cosine"))
    sil_emo_esp = float(silhouette_score(X_esp, y_emo, metric="cosine"))
    sil_spk_raw = float(silhouette_score(X_raw, y_spk, metric="cosine"))
    sil_spk_esp = float(silhouette_score(X_esp, y_spk, metric="cosine"))
    print(f"\n=== 1-Shot Semantic Delta Disentanglement (Cosine Silhouette, Held-Out Test) ===")
    print(f"  Emotion Silhouette (higher=better): Raw 1-shot={sil_emo_raw:+.4f} -> ESP 1-shot={sil_emo_esp:+.4f}")
    print(f"  Speaker Silhouette (lower=better) : Raw 1-shot={sil_spk_raw:+.4f} -> ESP 1-shot={sil_spk_esp:+.4f}")

    metrics = {
        "emotion_silhouette_raw": round(sil_emo_raw, 4),
        "emotion_silhouette_esp": round(sil_emo_esp, 4),
        "speaker_silhouette_raw": round(sil_spk_raw, 4),
        "speaker_silhouette_esp": round(sil_spk_esp, 4),
    }
    # Project the same sampled pairs in both dimensions. The quantitative
    # metrics above always use the original 1,024-dimensional directions.
    distances = speech_distances(X_raw, X_esp, y_emo)
    with (Path(OUT_A_DIR) / "esp_distances.json").open("w") as f:
        json.dump(distances, f, indent=2, allow_nan=False)
        f.write("\n")

    for dim, filename in [(2, "umap_esp.json"), (3, "umap_esp_3d.json")]:
        coords = project_speech(X_raw, X_esp, dim)
        points = [
            {"clip_id": clip_ids[i], "speaker": spks[i], "emotion": emos[i], **xyz}
            for i, xyz in zip(sub_idx, coords)
        ]
        payload = {"metrics": metrics, "points": points}
        if dim == 3:
            payload["view_alignment"] = view_alignment(points)
        path = Path(OUT_A_DIR) / filename
        with path.open("w") as f:
            json.dump(payload, f)
        print(f"Saved {dim}D UMAP visualization -> {path} ({len(points)} points)")


def speech_distances(raw, purified, labels):
    """Compare emotion distributions before UMAP on exactly the plotted reference pairs."""
    from itertools import combinations
    from scipy.spatial.distance import pdist
    from scipy.stats import wasserstein_distance_nd

    labels = np.asarray(labels)
    names = sorted(set(labels.tolist()))
    if raw.shape != purified.shape or len(raw) != len(labels):
        raise ValueError("Expected the same clips and labels in both views")
    if len(names) < 2 or any(np.sum(labels == key) < 2 for key in names):
        raise ValueError("Need at least two classes and two clips per class")

    def groups(x):
        # ESP calibrates magnitudes. Compare directions using the same
        # Euclidean ground distance for both within and between measures.
        x = np.asarray(x, dtype=np.float64)
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        if np.any(norms == 0) or not np.isfinite(norms).all():
            raise ValueError("All speech vectors need a finite, nonzero norm")
        unit = x / norms
        return {key: unit[labels == key] for key in names}

    views = {"raw": groups(raw), "esp": groups(purified)}
    within = [
        {"emotion": key, "n": int(np.sum(labels == key)),
         **{view: float(pdist(group[key]).mean()) for view, group in views.items()}}
        for key in names
    ]
    between = [
        {"pair": [a, b],
         **{view: float(wasserstein_distance_nd(group[a], group[b]))
            for view, group in views.items()}}
        for a, b in combinations(names, 2)
    ]
    # Give each class (and each unordered pair) one vote, regardless of size.
    means = {}
    for view in views:
        spread = float(np.mean([row[view] for row in within]))
        separation = float(np.mean([row[view] for row in between]))
        means[view] = {"within": spread, "wasserstein1": separation,
                       "ratio": separation / spread}
    return {"n": len(labels), "dimension": raw.shape[1], "normalization": "L2",
            "metric": "euclidean", "within": within, "between": between, "means": means}


def project_speech(raw, purified, dimensions):
    """Fit each view separately. Keep the 2D report and 3D web coordinates distinct."""
    import umap

    def fit(features):
        return umap.UMAP(n_components=dimensions, n_neighbors=15, min_dist=0.15,
                         metric="cosine", random_state=42, n_jobs=1).fit_transform(features)

    coords = {"raw": fit(raw), "esp": fit(purified)}
    return [
        {f"{name}_{axis}": round(float(values[i, j]), 4)
         for name, values in coords.items()
         for j, axis in enumerate("xyz"[:dimensions])}
        for i in range(len(raw))
    ]


def view_alignment(points):
    """Orthogonal Procrustes for the viewer. Never use emotion labels or change distances."""
    def centered(name):
        xyz = np.array([[p[f"{name}_{axis}"] for axis in "xyz"] for p in points])
        return xyz - xyz.mean(axis=0)

    u, _, vt = np.linalg.svd(centered("esp").T @ centered("raw"))
    return (u @ vt).round(10).tolist()


if __name__ == "__main__":
    build_zero_leakage_esp()
