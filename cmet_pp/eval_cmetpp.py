"""
Unified Day 3-4 Quantitative Benchmark for Track A1, Track B1+B2, A+B (C-MET++ v1),
and Acc_emo vs FID Pareto Frontier across intensity alpha in [0.5, 0.8, 1.0, 1.3, 1.5].

Uses the EXACT same dev300.csv, seed=42, inner_crop=0.75, Emotion-FAN, and GT InceptionV3 cache
as eval_engine.py for 100% apples-to-apples comparison against Day 2 baselines.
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
from pytorch_fid.inception import InceptionV3
from track_a.esp import EmotionSubspacePurifier
from track_b.prosody_smooth import extract_prosody_envelope, predict_cmet_exp_smooth
from track_b.manifold_control import ManifoldTrustRegion

OUT_B_DIR = os.path.join(PROJECT_ROOT, "cmet_pp/track_b/artifacts")


def run_benchmark(
    method_name: str,
    df: pd.DataFrame,
    cremad_e2v: dict,
    edtalk_cache: dict,
    esp: EmotionSubspacePurifier,
    mtr: ManifoldTrustRegion,
    gt_inc_dict: dict,
    models_bundle: tuple,
    device: torch.device,
    use_esp: bool = False,
    shots: int = 1,
    use_track_b: bool = False,
    alpha: float = 1.0,
    prosody_beta: float = 0.22,
    tau_soft: float = 2.8,
    tau_max: float = 3.9,
    max_delta_norm: float = 3.8,
    save_videos: bool = False,
    seed: int = 42,
    inner_crop: float = 0.75,
):
    audio2lip, gen, conn, T_win, fan_model, fan_tfm, inception = models_bundle
    rng = random.Random(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)

    feats = cremad_e2v["feats"]
    emotions = cremad_e2v["emotions"]
    emo_pools = {}
    for i, e in enumerate(emotions):
        emo_pools.setdefault(e, []).append(i)

    run_dir = os.path.join(OUT_ROOT, method_name)
    vid_dir = os.path.join(run_dir, "videos")
    os.makedirs(run_dir, exist_ok=True)
    if save_videos:
        os.makedirs(vid_dir, exist_ok=True)

    all_gen_inc, all_gt_inc = [], []
    correct_by_emo = {e: 0 for e in ["ANG", "DIS", "FEA", "HAP", "SAD"]}
    total_by_emo = {e: 0 for e in ["ANG", "DIS", "FEA", "HAP", "SAD"]}
    pred_counts = {e: 0 for e in ["ANG", "DIS", "FEA", "HAP", "SAD"]}
    jitters_acc, exp_norms, maha_maxs, pros_corrs = [], [], [], []
    row_records = []

    t0 = time.time()
    for idx, row in tqdm(df.iterrows(), total=len(df), desc=f"Bench {method_name}"):
        src_id = os.path.basename(row["source_video_path"]).replace(".mp4", "")
        gt_id = os.path.basename(row["gt_video_path"]).replace(".mp4", "")
        gt_emo = row["gt_emotion"].strip()
        src_mp4 = os.path.join(CREMA_FPS25, f"{src_id}.mp4")
        src_wav = os.path.join(CREMA_WAV, f"{src_id}.wav")

        ED_neu = edtalk_cache["clips"][src_id]["exp"].float()

        # Sample k-shot audio clips (same RNG sequence as eval_engine.py!)
        if shots == 1:
            e_sel = [rng.choice(emo_pools[gt_emo])]
            n_sel = [rng.choice(emo_pools["NEU"])]
        else:
            e_sel = rng.sample(emo_pools[gt_emo], shots)
            n_sel = rng.sample(emo_pools["NEU"], shots)

        if use_esp:
            e2v = esp.extract_from_samples(
                feats[e_sel], feats[n_sel],
                use_adaptive_neutral=True, calibrate_norm=True,
                target_norm=11.037, mode="hybrid"
            )
        else:
            e2v = feats[e_sel].mean(dim=0) - feats[n_sel].mean(dim=0)

        pros = extract_prosody_envelope(src_wav, ED_neu.size(0))

        if use_track_b:
            # 1. Warm-start + sliding overlap-add (stride=2, 60% overlap) + Gaussian delta smoothing
            exp_base, _, _ = predict_cmet_exp_smooth(
                ED_neu, e2v, conn, T_win, device,
                stride=2, smooth_sigma=1.0, prosody_centered=None, prosody_beta=0.0, alpha=alpha
            )
            # 2. GT-calibrated Speaker-adaptive Mahalanobis Trust-Region projection (p90..p98)
            exp_safe = mtr.project(
                exp_base.cpu(), ED_neu,
                tau_soft=tau_soft, tau_max=tau_max, max_delta_norm=max_delta_norm
            )
            # 3. Convex-ray prosody modulation (stays on-manifold while breathing with speech!)
            if prosody_beta > 0:
                gate = torch.from_numpy(
                    np.clip(1.0 + prosody_beta * pros["prosody_centered"], 1.0 - prosody_beta, 1.0 + prosody_beta)
                ).float()
                exp_seq = ED_neu + gate.unsqueeze(-1) * (exp_safe - ED_neu)
            else:
                exp_seq = exp_safe
        else:
            exp_v = predict_cmet_exp_vanilla(ED_neu, e2v, conn, T_win, device).cpu()
            exp_seq = ED_neu + alpha * (exp_v - ED_neu)

        j_acc, _ = compute_temporal_jitter(exp_seq)
        jitters_acc.append(j_acc)
        exp_norms.append(float(exp_seq.norm(dim=-1).mean().item()))
        maha_maxs.append(float(mtr.mahalanobis_dist(exp_seq).max().item()))

        d_mag = (exp_seq - ED_neu).norm(dim=-1).numpy()
        p_sig = pros["prosody"]
        if np.std(d_mag) > 1e-5 and np.std(p_sig) > 1e-5:
            pros_corrs.append(float(np.corrcoef(d_mag, p_sig)[0, 1]))

        gen_frames, vid_tensor, fps = render_video_edtalk(gen, audio2lip, src_mp4, src_wav, exp_seq, device)
        pred_emo, pred_conf = predict_emotion_frames(gen_frames, fan_model, fan_tfm, device, inner_crop=inner_crop)

        total_by_emo[gt_emo] += 1
        pred_counts[pred_emo] += 1
        is_correct = int(pred_emo == gt_emo)
        correct_by_emo[gt_emo] += is_correct

        step = max(1, len(gen_frames) // 16)
        all_gen_inc.append(extract_inception_feats(gen_frames[::step][:16], inception, device))
        all_gt_inc.append(gt_inc_dict[gt_id])

        out_mp4 = ""
        if save_videos:
            out_mp4 = os.path.join(vid_dir, f"{idx:04d}_{src_id}_to_{gt_emo}.mp4")
            save_mp4_with_audio(vid_tensor, src_wav, out_mp4, fps=fps)

        row_records.append({
            "idx": idx, "src_id": src_id, "gt_id": gt_id,
            "gt_emotion": gt_emo, "pred_emotion": pred_emo,
            "pred_conf": round(pred_conf, 4), "correct": is_correct,
            "jitter_acc": round(j_acc, 4), "exp_norm": round(exp_norms[-1], 4),
            "video_path": out_mp4,
        })

    elapsed = time.time() - t0
    fid_score = compute_fid_from_feats(np.concatenate(all_gen_inc, axis=0), np.concatenate(all_gt_inc, axis=0))
    overall_acc = sum(correct_by_emo.values()) / max(1, sum(total_by_emo.values())) * 100.0
    per_emo_acc = {e: round(correct_by_emo[e] / max(1, total_by_emo[e]) * 100.0, 2) for e in total_by_emo}

    summary = {
        "method": method_name,
        "num_samples": len(df),
        "shots": shots,
        "use_esp": use_esp,
        "use_track_b": use_track_b,
        "alpha": alpha,
        "Acc_emo_overall": round(overall_acc, 2),
        "Acc_emo_per_class": per_emo_acc,
        "pred_distribution": pred_counts,
        "FID": round(fid_score, 3),
        "Temporal_Jitter_Acc": round(float(np.mean(jitters_acc)), 4),
        "Mean_Prosody_Corr": round(float(np.mean(pros_corrs)) if pros_corrs else 0.0, 4),
        "Mean_Max_Mahalanobis": round(float(np.mean(maha_maxs)), 3),
        "Mean_Exp_Norm": round(float(np.mean(exp_norms)), 4),
        "elapsed_sec": round(elapsed, 1),
    }

    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    pd.DataFrame(row_records).to_csv(os.path.join(run_dir, "details.csv"), index=False)

    pc = per_emo_acc
    print(f"[{method_name:18s}] Acc={overall_acc:5.2f}% (ANG={pc['ANG']:4.1f} DIS={pc['DIS']:4.1f} "
          f"FEA={pc['FEA']:4.1f} HAP={pc['HAP']:4.1f} SAD={pc['SAD']:4.1f}) | "
          f"FID={fid_score:6.2f} | Jitter={summary['Temporal_Jitter_Acc']:.4f} | "
          f"Pros_r={summary['Mean_Prosody_Corr']:+.3f} | MaxMaha={summary['Mean_Max_Mahalanobis']:.2f}")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["ablation", "pareto", "all"], default="all")
    args = parser.parse_args()

    device = torch.device("cuda")
    df_300 = pd.read_csv(os.path.join(CMET_ROOT, "dataset/CREMA_D/dev300.csv"))
    cremad_e2v = torch.load(os.path.join(CACHE_DIR, "cremad_e2v.pt"), map_location="cpu")
    edtalk_cache = torch.load(os.path.join(CACHE_DIR, "cremad_edtalk_2069.pt"), map_location="cpu")
    esp = EmotionSubspacePurifier.load(os.path.join(PROJECT_ROOT, "cmet_pp/track_a/artifacts/esp_model.pt"))
    # GT-calibrated manifold trust region: tau_soft=4.2 (GT p90), tau_max=5.2 (GT p98)
    mtr = ManifoldTrustRegion.from_cache(tau_soft=4.2, tau_max=5.2, max_delta_norm=6.0)
    gt_inc_dict = dict(np.load(os.path.join(CACHE_DIR, "gt_inception_dev300.npz")))

    audio2lip, gen, conn, T_win = load_cmet_models(device)
    fan_model, fan_tfm = load_emotion_fan(device)
    inception = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(device).eval()
    bundle = (audio2lip, gen, conn, T_win, fan_model, fan_tfm, inception)

    if args.mode in ("ablation", "all"):
        print("\n=== PART 1: GT-Calibrated Track A1, Track B1+B2, and A+B Ablation on dev300 (300 clips) ===")
        # 1. Track A1 alone (1-shot Wiener-ESP + norm=12.2 + vanilla backend)
        run_benchmark(
            "trackA_1shot_opt", df_300, cremad_e2v, edtalk_cache, esp, mtr, gt_inc_dict, bundle, device,
            use_esp=True, shots=1, use_track_b=False, alpha=1.0, save_videos=True
        )
        # 2. Track B1+B2 alone (10-shot vanilla e2v + smooth/prosody/GT-calibrated manifold)
        run_benchmark(
            "trackB_10shot_opt", df_300, cremad_e2v, edtalk_cache, esp, mtr, gt_inc_dict, bundle, device,
            use_esp=False, shots=10, use_track_b=True, alpha=1.0, prosody_beta=0.20,
            tau_soft=4.2, tau_max=5.2, max_delta_norm=6.0, save_videos=True
        )
        # 3. Track A1 + Track B1+B2 combined (1-shot C-MET++ v1, training-free!)
        run_benchmark(
            "cmetpp_1shot_v1", df_300, cremad_e2v, edtalk_cache, esp, mtr, gt_inc_dict, bundle, device,
            use_esp=True, shots=1, use_track_b=True, alpha=1.0, prosody_beta=0.20,
            tau_soft=4.2, tau_max=5.2, max_delta_norm=6.0, save_videos=True
        )

    if args.mode in ("pareto", "all"):
        print("\n=== PART 2: Acc_emo vs FID Pareto Sweep (alpha = 0.5..1.5, stratified 100 clips) ===")
        parts = [df_300[df_300["gt_emotion"] == e].iloc[:20] for e in ["ANG", "DIS", "FEA", "HAP", "SAD"]]
        df_100 = pd.concat(parts, ignore_index=True)

        alphas = [0.5, 0.8, 1.0, 1.3, 1.5]
        pareto = {"alphas": alphas, "vanilla": [], "track_b": []}
        for a in alphas:
            sv = run_benchmark(
                f"pareto_van_a{a:.1f}", df_100, cremad_e2v, edtalk_cache, esp, mtr, gt_inc_dict, bundle, device,
                use_esp=False, shots=10, use_track_b=False, alpha=a, save_videos=False
            )
            sb = run_benchmark(
                f"pareto_trb_a{a:.1f}", df_100, cremad_e2v, edtalk_cache, esp, mtr, gt_inc_dict, bundle, device,
                use_esp=True, shots=10, use_track_b=True, alpha=a, prosody_beta=0.20,
                tau_soft=4.2, tau_max=5.2, max_delta_norm=6.0, save_videos=False
            )
            pareto["vanilla"].append({
                "alpha": a, "Acc_emo": sv["Acc_emo_overall"], "FID": sv["FID"],
                "Jitter": sv["Temporal_Jitter_Acc"], "MaxMaha": sv["Mean_Max_Mahalanobis"],
            })
            pareto["track_b"].append({
                "alpha": a, "Acc_emo": sb["Acc_emo_overall"], "FID": sb["FID"],
                "Jitter": sb["Temporal_Jitter_Acc"], "MaxMaha": sb["Mean_Max_Mahalanobis"],
            })

        os.makedirs(OUT_B_DIR, exist_ok=True)
        p_path = os.path.join(OUT_B_DIR, "pareto_alpha_sweep.json")
        with open(p_path, "w") as f:
            json.dump(pareto, f, indent=2)
        print(f"Saved Pareto Frontier JSON -> {p_path}")


if __name__ == "__main__":
    main()
