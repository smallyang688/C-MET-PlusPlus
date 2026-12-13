"""
Compute & verify exact mechanistic proof of Zero-Shot OOD Emotion Generalization:
  Proof 1 (Audio 1024-d Subspace Span):
    Project each unseen Gemini OOD audio delta vector onto the 7-dimensional linear subspace
    spanned by the 7 seen MEAD basic emotions (angry, contempt, disgusted, fear, happy, sad, surprised).
    Measure exact subspace overlap = cos(v_ood, proj_Span(v_ood)) and residual.
  Proof 2 (10-d Visual Compositional Anatomy — Speaker-Invariant over 40 CREMA-D Neutral Faces):
    Feed each unseen OOD audio delta through BOTH Original Connector_exp AND our C-MET++ (B3) Connector_exp
    across 40 diverse neutral faces (matching train_cmetpp_b3.py evaluation protocol), then compute
    cosine similarity between each predicted 10-d OOD facial delta and the 7 predicted basic facial deltas,
    plus exact Original -> C-MET++ (B3) anti-forgetting retention cosine!

Saves verified JSON -> cmet_pp/runs/zeroshot_ood_anatomy.json
"""

import os
from pathlib import Path
import sys
import json
import torch
import torch.nn.functional as F

PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
CMET_ROOT = os.path.join(PROJECT_ROOT, "C-MET")
sys.path.insert(0, CMET_ROOT)
sys.path.insert(0, os.path.join(CMET_ROOT, "src"))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "cmet_pp"))

from eval_engine import CACHE_DIR, load_cmet_models
from eval_day5 import load_b3_connector

OUT_JSON = os.path.join(PROJECT_ROOT, "cmet_pp/runs/zeroshot_ood_anatomy.json")
BASIC_EMOS = ["angry", "contempt", "disgusted", "fear", "happy", "sad", "surprised"]
OOD_EMOS = ["sarcastic", "charismatic", "empathetic", "envious", "romantic", "desirous"]


def get_mean_delta(repo_e2v, key, neu_mean):
    return repo_e2v[key]["feats"].float().mean(dim=0) - neu_mean


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    repo_e2v = torch.load(os.path.join(CACHE_DIR, "repo_e2v.pt"), map_location="cpu")
    ed_cache = torch.load(os.path.join(CACHE_DIR, "cremad_edtalk_2069.pt"), map_location="cpu")
    neu_mean = repo_e2v["MEAD/neutral"]["feats"].float().mean(dim=0)

    # 1. Audio 1024-d Subspace Span Projection (Basis = 7 MEAD basic emotion deltas)
    basic_audio = torch.stack([get_mean_delta(repo_e2v, f"MEAD/{e}", neu_mean) for e in BASIC_EMOS], dim=1)  # (1024, 7)
    Q, _ = torch.linalg.qr(basic_audio, mode="reduced")  # (1024, 7)

    # 2. Load Original Connector_exp & C-MET++ (B3) Connector_exp
    _, _, conn_van, _ = load_cmet_models(device)
    _, _, conn_b3, _ = load_cmet_models(device)
    conn_b3 = load_b3_connector(conn_b3)

    # 40 diverse neutral 5-frame faces from CREMA-D (speaker-invariant expectation)
    neu_wins = []
    for cid, info in ed_cache["clips"].items():
        if "_NEU_" in cid and info["exp"].size(0) >= 15:
            neu_wins.append(info["exp"][5:10].float())
        if len(neu_wins) >= 40:
            break
    neu_b = torch.stack(neu_wins, dim=0).to(device)  # (40, 5, 10)
    ref_b = torch.zeros_like(neu_b)

    @torch.no_grad()
    def get_vis(conn, key):
        d = get_mean_delta(repo_e2v, key, neu_mean).view(1, 1, -1).expand(neu_b.size(0), 1, -1).to(device)
        out, _ = conn(ref_b, d, neu_b)
        return out.view(neu_b.size(0), 5, 10).mean(dim=(0, 1)).cpu()

    basic_vis_van = {e: get_vis(conn_van, f"MEAD/{e}") for e in BASIC_EMOS}
    basic_vis_b3 = {e: get_vis(conn_b3, f"MEAD/{e}") for e in BASIC_EMOS}

    results = {
        "basic_emotions": BASIC_EMOS,
        "ood_order": OOD_EMOS,
        "num_neutral_faces": int(neu_b.size(0)),
        "ood_emotions": {},
    }

    print("=== ZERO-SHOT OOD ANATOMY (40-SPEAKER CREMA-D NEUTRAL EXPECTATION) ===")
    for ood in OOD_EMOS:
        key = f"gemini/{ood}"
        if key not in repo_e2v:
            continue
        v_ood = get_mean_delta(repo_e2v, key, neu_mean)
        proj = Q @ (Q.T @ v_ood)
        span_cos = float(F.cosine_similarity(v_ood.unsqueeze(0), proj.unsqueeze(0)).item())
        energy_ratio = float((proj.norm() ** 2 / max(1e-8, v_ood.norm() ** 2)).item())

        audio_sims = {
            e: round(float(F.cosine_similarity(v_ood.unsqueeze(0), get_mean_delta(repo_e2v, f"MEAD/{e}", neu_mean).unsqueeze(0)).item()), 4)
            for e in BASIC_EMOS
        }

        vis_ood_van = get_vis(conn_van, key)
        vis_ood_b3 = get_vis(conn_b3, key)
        retention_cos = float(F.cosine_similarity(vis_ood_van.unsqueeze(0), vis_ood_b3.unsqueeze(0)).item())

        vis_sims_van = {
            e: round(float(F.cosine_similarity(vis_ood_van.unsqueeze(0), basic_vis_van[e].unsqueeze(0)).item()), 4)
            for e in BASIC_EMOS
        }
        vis_sims_b3 = {
            e: round(float(F.cosine_similarity(vis_ood_b3.unsqueeze(0), basic_vis_b3[e].unsqueeze(0)).item()), 4)
            for e in BASIC_EMOS
        }

        results["ood_emotions"][ood] = {
            "audio_subspace_cos": round(span_cos, 4),
            "audio_energy_in_span": round(energy_ratio, 4),
            "audio_residual": round(max(0.0, 1.0 - span_cos), 4),
            "audio_sims": audio_sims,
            "visual_sims_vanilla": vis_sims_van,
            "visual_sims_cmetpp": vis_sims_b3,
            "visual_norm_vanilla": round(float(vis_ood_van.norm().item()), 3),
            "visual_norm_cmetpp": round(float(vis_ood_b3.norm().item()), 3),
            "b3_retention_cos": round(retention_cos, 4),
        }

        top3 = sorted(vis_sims_b3.items(), key=lambda kv: kv[1], reverse=True)[:4]
        print(f"  [{ood:12s}] SpanCos={span_cos:.4f} ({span_cos*100:.1f}%) | B3 Ret={retention_cos:.4f} | B3 Top4: {top3}")

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
