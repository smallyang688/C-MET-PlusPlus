"""
Day 5 Comprehensive Evaluation & Visualization Export for C-MET++ (B3 + A1/A2 + B1/B2).

Evaluates our B3+A3 fine-tuned Connector_exp checkpoint on the exact same dev300.csv
(seed=42, inner_crop=0.75) against Day 2 baselines:
  1. trackB_b3_10shot : Raw 10-shot + B3 ckpt + Track B1+B2 (isolates Track B full gain!)
  2. cmetpp_1shot     : Track A1 ESP 1-shot + B3 ckpt + Track B1+B2 (Full C-MET++ 1-shot!)
  3. cmetpp_10shot    : Track A1 ESP 10-shot + B3 ckpt + Track B1+B2 (Full C-MET++ 10-shot!)
  4. Upgraded Acc_emo vs FID Pareto Frontier (alpha=0.5..1.5) -> pareto_cmetpp_final.json
  5. Video-level Speech-Shot Curve (1/2/3/5/10-shot, Vanilla vs C-MET++) -> shot_curve_video.json
"""

import os
from pathlib import Path
import sys
import json
import time
import random
import argparse
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, os.path.join(PROJECT_ROOT, "C-MET"))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "C-MET/src"))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "cmet_pp"))

from eval_engine import (
    CMET_ROOT, CACHE_DIR, OUT_ROOT, CREMA_FPS25, CREMA_WAV,
    load_cmet_models, load_emotion_fan, predict_emotion_frames,
    extract_inception_feats, compute_fid_from_feats, compute_temporal_jitter,
    predict_cmet_exp_vanilla, render_video_edtalk, save_mp4_with_audio,
)
from eval_cmetpp import run_benchmark
from pytorch_fid.inception import InceptionV3
from track_a.esp import EmotionSubspacePurifier
from track_b.manifold_control import ManifoldTrustRegion

B3_CKPT = os.path.join(PROJECT_ROOT, "cmet_pp/checkpoints/connector_exp_cmetpp_b3.pth")
OUT_B_DIR = os.path.join(PROJECT_ROOT, "cmet_pp/track_b/artifacts")
OUT_A_DIR = os.path.join(PROJECT_ROOT, "cmet_pp/track_a/artifacts")


def load_b3_connector(conn, ckpt_path=B3_CKPT):
    state = torch.load(ckpt_path, map_location="cpu")["state_dict"]
    conn.load_state_dict(state)
    conn.eval()
    return conn


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["main", "pareto", "shots", "all"], default="all")
    parser.add_argument("--alpha", type=float, default=1.15)
    args = parser.parse_args()

    device = torch.device("cuda")
    df_300 = pd.read_csv(os.path.join(CMET_ROOT, "dataset/CREMA_D/dev300.csv"))
    cremad_e2v = torch.load(os.path.join(CACHE_DIR, "cremad_e2v.pt"), map_location="cpu")
    edtalk_cache = torch.load(os.path.join(CACHE_DIR, "cremad_edtalk_2069.pt"), map_location="cpu")
    esp = EmotionSubspacePurifier.load(os.path.join(OUT_A_DIR, "esp_model.pt"))
    mtr = ManifoldTrustRegion.from_cache(tau_soft=4.2, tau_max=5.2, max_delta_norm=6.0)
    gt_inc_dict = dict(np.load(os.path.join(CACHE_DIR, "gt_inception_dev300.npz")))

    audio2lip, gen, conn_van, T_win = load_cmet_models(device)
    fan_model, fan_tfm = load_emotion_fan(device)
    inception = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(device).eval()

    # Load a second connector instance with B3+A3 fine-tuned weights
    _, _, conn_b3, _ = load_cmet_models(device)
    conn_b3 = load_b3_connector(conn_b3)

    bundle_van = (audio2lip, gen, conn_van, T_win, fan_model, fan_tfm, inception)
    bundle_b3 = (audio2lip, gen, conn_b3, T_win, fan_model, fan_tfm, inception)

    if args.mode in ("main", "all"):
        print(f"\n=== PART 1: Full C-MET++ (B3+A+B) Evaluation on dev300 (alpha={args.alpha}) ===")
        # 1. Track B full (B1+B2+B3) with raw 10-shot (no Track A ESP)
        run_benchmark(
            "trackB_b3_10shot", df_300, cremad_e2v, edtalk_cache, esp, mtr, gt_inc_dict, bundle_b3, device,
            use_esp=False, shots=10, use_track_b=True, alpha=args.alpha, prosody_beta=0.20,
            tau_soft=4.2, tau_max=5.2, max_delta_norm=6.0, save_videos=True
        )
        # 2. Full C-MET++ 1-shot (Track A1 ESP + Track B1+B2+B3)
        run_benchmark(
            "cmetpp_final_1shot", df_300, cremad_e2v, edtalk_cache, esp, mtr, gt_inc_dict, bundle_b3, device,
            use_esp=True, shots=1, use_track_b=True, alpha=args.alpha, prosody_beta=0.20,
            tau_soft=4.2, tau_max=5.2, max_delta_norm=6.0, save_videos=True
        )
        # 3. Full C-MET++ 10-shot (Track A1 ESP + Track B1+B2+B3)
        run_benchmark(
            "cmetpp_final_10shot", df_300, cremad_e2v, edtalk_cache, esp, mtr, gt_inc_dict, bundle_b3, device,
            use_esp=True, shots=10, use_track_b=True, alpha=args.alpha, prosody_beta=0.20,
            tau_soft=4.2, tau_max=5.2, max_delta_norm=6.0, save_videos=True
        )

    parts = [df_300[df_300["gt_emotion"] == e].iloc[:20] for e in ["ANG", "DIS", "FEA", "HAP", "SAD"]]
    df_100 = pd.concat(parts, ignore_index=True)

    if args.mode in ("pareto", "all"):
        print("\n=== PART 2: Final Pareto Frontier (Vanilla vs C-MET++ B3+A+B, alpha=0.5..1.5, 100 clips) ===")
        prev_pareto_path = os.path.join(OUT_B_DIR, "pareto_alpha_sweep.json")
        prev_pareto = json.load(open(prev_pareto_path)) if os.path.exists(prev_pareto_path) else {}
        alphas = [0.5, 0.8, 1.0, 1.3, 1.5]
        cmetpp_pts = []
        for a in alphas:
            sb = run_benchmark(
                f"pareto_cmetpp_a{a:.1f}", df_100, cremad_e2v, edtalk_cache, esp, mtr, gt_inc_dict, bundle_b3, device,
                use_esp=True, shots=10, use_track_b=True, alpha=a, prosody_beta=0.20,
                tau_soft=4.2, tau_max=5.2, max_delta_norm=6.0, save_videos=False
            )
            cmetpp_pts.append({
                "alpha": a, "Acc_emo": sb["Acc_emo_overall"], "FID": sb["FID"],
                "Jitter": sb["Temporal_Jitter_Acc"], "MaxMaha": sb["Mean_Max_Mahalanobis"],
                "per_class": sb["Acc_emo_per_class"],
            })
        out_pareto = {
            "alphas": alphas,
            "vanilla": prev_pareto.get("vanilla", []),
            "track_b_nofinetune": prev_pareto.get("track_b", []),
            "cmetpp_final": cmetpp_pts,
        }
        p_out = os.path.join(OUT_B_DIR, "pareto_cmetpp_final.json")
        with open(p_out, "w") as f:
            json.dump(out_pareto, f, indent=2)
        print(f"Saved Final Pareto JSON -> {p_out}")

    if args.mode in ("shots", "all"):
        print("\n=== PART 3: Video-Level Speech-Shot Curve (Fig. 8: 1/2/3/5/10-shot, 100 clips) ===")
        shots_list = [1, 2, 3, 5, 10]
        shot_res = {"shots": shots_list, "vanilla_acc": [], "cmetpp_acc": [], "vanilla_fid": [], "cmetpp_fid": []}
        for k in shots_list:
            sv = run_benchmark(
                f"shot_van_k{k}", df_100, cremad_e2v, edtalk_cache, esp, mtr, gt_inc_dict, bundle_van, device,
                use_esp=False, shots=k, use_track_b=False, alpha=1.0, save_videos=False
            )
            sp = run_benchmark(
                f"shot_cmetpp_k{k}", df_100, cremad_e2v, edtalk_cache, esp, mtr, gt_inc_dict, bundle_b3, device,
                use_esp=True, shots=k, use_track_b=True, alpha=args.alpha, prosody_beta=0.20,
                tau_soft=4.2, tau_max=5.2, max_delta_norm=6.0, save_videos=False
            )
            shot_res["vanilla_acc"].append(sv["Acc_emo_overall"])
            shot_res["cmetpp_acc"].append(sp["Acc_emo_overall"])
            shot_res["vanilla_fid"].append(sv["FID"])
            shot_res["cmetpp_fid"].append(sp["FID"])
        s_out = os.path.join(OUT_A_DIR, "shot_curve_video.json")
        with open(s_out, "w") as f:
            json.dump(shot_res, f, indent=2)
        print(f"Saved Video Speech-Shot Curve JSON -> {s_out}")
        print(json.dumps(shot_res, indent=2))


if __name__ == "__main__":
    main()
