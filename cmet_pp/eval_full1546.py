"""
Full-Scale CREMA-D Benchmark (ALL 1,546 pairs from C-MET/dataset/CREMA_D/test.csv).
Exact CVPR 2026 Table 8 scale (N=1,546) with ZERO approximation:
  - Encodes each of the 523 unique neutral source videos ONCE (img_source, wa, feats, pose, Audio2Lip).
  - Decodes the EXACT union of frame indices needed by Emotion-FAN (16 frames), Inception FID (16 frames),
    and Kinetics-400 R3D-18 FVD (16 frames) in batched FP32 (max pixel diff < 0.003 vs loop).
  - Computes full-trajectory Temporal Jitter, Prosody Pearson r, and Max Mahalanobis on ALL frames.
  - Evaluates GT Upper Bound + 6 methods:
      1. edtalk_neu
      2. cmet_1shot           (Vanilla C-MET 1-shot)
      3. cmet_10shot          (Vanilla C-MET 10-shot — CVPR 2026 Table 8 baseline)
      4. trackB_10shot_noft   (Training-free Track B collision point!)
      5. cmetpp_final_1shot   (Full C-MET++ 1-shot!)
      6. cmetpp_final_10shot  (Full C-MET++ 10-shot!)
"""

import os
from pathlib import Path
import sys
import json
import time
import random
import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from torchvision.models.video import r3d_18, R3D_18_Weights

PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
CMET_ROOT = os.path.join(PROJECT_ROOT, "C-MET")
sys.path.insert(0, CMET_ROOT)
sys.path.insert(0, os.path.join(CMET_ROOT, "src"))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "cmet_pp"))

from eval_engine import (
    CACHE_DIR, OUT_ROOT, CREMA_FPS25, CREMA_WAV, LABEL_TO_EMO,
    load_cmet_models, load_emotion_fan, predict_emotion_frames,
    extract_inception_feats, frechet_distance, compute_temporal_jitter,
    predict_cmet_exp_vanilla, read_mp4_rgb_frames,
)
from eval_day5 import load_b3_connector
from src.util import vid_preprocessing, audio_preprocessing, conv_feat
from pytorch_fid.inception import InceptionV3
from track_a.esp import EmotionSubspacePurifier
from track_b.prosody_smooth import extract_prosody_envelope, predict_cmet_exp_smooth
from track_b.manifold_control import ManifoldTrustRegion

OUT_JSON = os.path.join(OUT_ROOT, "full1546_benchmark.json")
GT_CACHE_1546 = os.path.join(CACHE_DIR, "gt_stats_1546.npz")
EMOS = ["ANG", "DIS", "FEA", "HAP", "SAD"]


def get_frame_indices(total: int):
    """Exact indices used by Emotion-FAN, FID (16 frames), and R3D-18 FVD (16 frames)."""
    if total >= 16:
        idx_fan = [int(total / 16 * i) for i in range(16)]
    else:
        idx_fan = list(range(total)) + [total - 1] * (16 - total)
    step = max(1, total // 16)
    idx_fid = list(range(0, total, step))[:16]
    idx_r3d = [int(x) for x in np.linspace(0, max(0, total - 1), 16, dtype=int)]
    union = sorted(set(idx_fan) | set(idx_fid) | set(idx_r3d))
    return idx_fan, idx_fid, idx_r3d, union


@torch.no_grad()
def extract_r3d_single(frames_16_rgb: list, r3d_model: nn.Module, device: torch.device):
    """Extract 512-d R3D-18 feature from 16 RGB uint8 frames."""
    resized = [cv2.resize(f, (112, 112), interpolation=cv2.INTER_AREA) for f in frames_16_rgb]
    clip = np.stack(resized, axis=0)  # (16, 112, 112, 3)
    t = torch.from_numpy(clip).permute(3, 0, 1, 2).float() / 255.0
    mean = torch.tensor([0.43216, 0.394666, 0.37645]).view(3, 1, 1, 1)
    std = torch.tensor([0.22803, 0.22145, 0.216989]).view(3, 1, 1, 1)
    x = ((t - mean) / std).unsqueeze(0).to(device)
    return r3d_model(x)[0].cpu().numpy()  # (512,)


@torch.no_grad()
def decode_selected_frames(gen, wa, feats, lip_all, pose_all, exp_seq, union_idxs, device):
    """Decode only union_idxs frames in mini-batches of 16 -> dict[idx] = RGB uint8 (256,256,3)."""
    idx_t = torch.tensor(union_idxs, dtype=torch.long, device=device)
    lip_u = lip_all[idx_t]
    pose_u = pose_all[idx_t]
    exp_u = exp_seq.to(device)[idx_t]
    N = idx_t.size(0)
    out_list = []
    for i in range(0, N, 16):
        bs = min(16, N - i)
        alpha_D = torch.cat([lip_u[i:i + bs], pose_u[i:i + bs], exp_u[i:i + bs]], dim=-1)
        a = gen.direction_exp.get_shared_out(alpha_D, gen.direction_lipnonlip.weight)
        e = gen.direction_exp.get_exp_latent(a)
        dirs = gen.direction_exp(alpha_D, gen.direction_lipnonlip.weight)
        latent = wa.expand(bs, -1) + dirs
        feats_b = [f.expand(bs, -1, -1, -1) for f in feats]
        recon = gen.dec(latent, feats_b, e)  # (bs, 3, 256, 256)
        arr = ((recon.clamp(-1, 1) + 1.0) * 127.5).permute(0, 2, 3, 1).cpu().numpy().astype(np.uint8)
        out_list.append(arr)
    all_arr = np.concatenate(out_list, axis=0)
    return {u: all_arr[k] for k, u in enumerate(union_idxs)}


def compute_gt_stats_1546(df, fan_model, fan_tfm, inception, r3d_model, device, inner_crop=0.75):
    if os.path.exists(GT_CACHE_1546):
        d = np.load(GT_CACHE_1546, allow_pickle=True)
        print(f"Loaded cached 1,546 GT stats from {GT_CACHE_1546}")
        return (
            d["mu_inc"], d["sig_inc"],
            d["mu_r3d"], d["sig_r3d"],
            json.loads(str(d["gt_summary_json"])),
        )

    print(f"Computing GT Upper Bound + Inception FID + R3D-18 FVD stats on all {len(df)} CREMA-D test clips...")
    correct_by_emo = {e: 0 for e in EMOS}
    total_by_emo = {e: 0 for e in EMOS}
    inc_list, r3d_list = [], []

    for _, row in tqdm(df.iterrows(), total=len(df), desc="GT 1546"):
        gt_id = os.path.basename(row["gt_video_path"]).replace(".mp4", "")
        gt_emo = row["gt_emotion"].strip()
        frames = read_mp4_rgb_frames(os.path.join(CREMA_FPS25, f"{gt_id}.mp4"))
        idx_fan, idx_fid, idx_r3d, _ = get_frame_indices(len(frames))

        pred_emo, _ = predict_emotion_frames([frames[i] for i in idx_fan], fan_model, fan_tfm, device, num_frames=16, inner_crop=inner_crop)
        total_by_emo[gt_emo] += 1
        correct_by_emo[gt_emo] += int(pred_emo == gt_emo)

        inc_list.append(extract_inception_feats([frames[i] for i in idx_fid], inception, device))
        r3d_list.append(extract_r3d_single([frames[i] for i in idx_r3d], r3d_model, device))

    all_inc = np.concatenate(inc_list, axis=0)
    all_r3d = np.stack(r3d_list, axis=0)
    mu_inc, sig_inc = np.mean(all_inc, axis=0), np.cov(all_inc, rowvar=False)
    mu_r3d, sig_r3d = np.mean(all_r3d, axis=0), np.cov(all_r3d, rowvar=False)

    overall = sum(correct_by_emo.values()) / sum(total_by_emo.values()) * 100.0
    per_emo = {e: round(correct_by_emo[e] / max(1, total_by_emo[e]) * 100.0, 2) for e in EMOS}
    gt_summary = {
        "method": "gt_upper_bound",
        "num_samples": len(df),
        "Acc_emo_overall": round(overall, 2),
        "Acc_emo_per_class": per_emo,
        "FID": 0.0,
        "FVD_R3D18": 0.0,
    }
    np.savez(
        GT_CACHE_1546,
        mu_inc=mu_inc, sig_inc=sig_inc,
        mu_r3d=mu_r3d, sig_r3d=sig_r3d,
        gt_summary_json=json.dumps(gt_summary),
    )
    print(f"GT 1546 Acc_emo = {overall:.2f}% | {per_emo}")
    return mu_inc, sig_inc, mu_r3d, sig_r3d, gt_summary


def main():
    t_global = time.time()
    device = torch.device("cuda")
    df = pd.read_csv(os.path.join(CMET_ROOT, "dataset/CREMA_D/test.csv")).reset_index(drop=True)
    cremad_e2v = torch.load(os.path.join(CACHE_DIR, "cremad_e2v.pt"), map_location="cpu")
    edtalk_cache = torch.load(os.path.join(CACHE_DIR, "cremad_edtalk_2069.pt"), map_location="cpu")
    esp = EmotionSubspacePurifier.load(os.path.join(PROJECT_ROOT, "cmet_pp/track_a/artifacts/esp_model.pt"))
    mtr = ManifoldTrustRegion.from_cache(tau_soft=4.2, tau_max=5.2, max_delta_norm=6.0)

    audio2lip, gen, conn_van, T_win = load_cmet_models(device)
    _, _, conn_b3, _ = load_cmet_models(device)
    conn_b3 = load_b3_connector(conn_b3)
    fan_model, fan_tfm = load_emotion_fan(device)
    inception = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(device).eval()
    r3d_model = r3d_18(weights=R3D_18_Weights.DEFAULT)
    r3d_model.fc = nn.Identity()
    r3d_model = r3d_model.to(device).eval()

    mu_inc_gt, sig_inc_gt, mu_r3d_gt, sig_r3d_gt, gt_summary = compute_gt_stats_1546(
        df, fan_model, fan_tfm, inception, r3d_model, device, inner_crop=0.75
    )

    feats = cremad_e2v["feats"]
    emotions = cremad_e2v["emotions"]
    emo_pools = {}
    for i, e in enumerate(emotions):
        emo_pools.setdefault(e, []).append(i)

    # Pre-sample k-shot indices deterministically for every row (independent of grouping order!)
    row_samples = {}
    rng1 = random.Random(42)
    rng10 = random.Random(42)
    for row_idx, row in df.iterrows():
        gt_emo = row["gt_emotion"].strip()
        e1 = [rng1.choice(emo_pools[gt_emo])]
        n1 = [rng1.choice(emo_pools["NEU"])]
        e10 = rng10.sample(emo_pools[gt_emo], 10)
        n10 = rng10.sample(emo_pools["NEU"], 10)
        row_samples[row_idx] = (e1, n1, e10, n10)

    methods = [
        "edtalk_neu",
        "cmet_1shot",
        "cmet_10shot",
        "trackB_10shot_noft",
        "cmetpp_final_1shot",
        "cmetpp_final_10shot",
    ]
    acc = {
        m: {
            "correct": {e: 0 for e in EMOS},
            "total": {e: 0 for e in EMOS},
            "inc": [],
            "r3d": [],
            "jitter": [],
            "pros_r": [],
            "maha": [],
        }
        for m in methods
    }

    # Group rows by unique source_video_path -> encode each of the 523 neutral videos ONCE!
    grouped = {}
    for row_idx, row in df.iterrows():
        src_id = os.path.basename(row["source_video_path"]).replace(".mp4", "")
        grouped.setdefault(src_id, []).append((row_idx, row))

    print(f"\nEvaluating {len(methods)} methods across ALL {len(df)} pairs ({len(grouped)} unique sources)...")
    for src_id, items in tqdm(grouped.items(), total=len(grouped), desc="Full 1546 Sweep"):
        src_mp4 = os.path.join(CREMA_FPS25, f"{src_id}.mp4")
        src_wav = os.path.join(CREMA_WAV, f"{src_id}.wav")
        ED_neu = edtalk_cache["clips"][src_id]["exp"].float()

        src_vid, _ = vid_preprocessing(src_mp4)
        src_vid = src_vid.to(device)
        img_source = src_vid[:, 0]
        audio, audio_bs, audio_T = audio_preprocessing(src_wav, device=str(device))
        with torch.no_grad():
            lip_all = conv_feat(audio2lip(audio, audio_bs, audio_T)[0], k_size=3, sigma=1).to(device)
            T_out = min(lip_all.size(0), src_vid.size(1), ED_neu.size(0))
            wa, _, enc_feats, _ = gen.enc(img_source, src_vid[:, 0], None)
            poses = []
            for i in range(0, T_out, 16):
                b = src_vid[0, i:i + 16]
                wa_p, _, _, _ = gen.enc(b, None)
                poses.append(gen.pose_fc(gen.fc(wa_p)))
            pose_all = torch.cat(poses, dim=0)

        idx_fan, idx_fid, idx_r3d, union_idxs = get_frame_indices(T_out)
        pros = extract_prosody_envelope(src_wav, ED_neu.size(0))
        gate = torch.from_numpy(
            np.clip(1.0 + 0.20 * pros["prosody_centered"], 0.80, 1.20)
        ).float()

        # Decode edtalk_neu ONCE per unique src_id!
        neu_frames_map = decode_selected_frames(gen, wa, enc_feats, lip_all, pose_all, ED_neu[:T_out], union_idxs, device)
        neu_pred, _ = predict_emotion_frames([neu_frames_map[i] for i in idx_fan], fan_model, fan_tfm, device, num_frames=16, inner_crop=0.75)
        neu_inc = extract_inception_feats([neu_frames_map[i] for i in idx_fid], inception, device)
        neu_r3d = extract_r3d_single([neu_frames_map[i] for i in idx_r3d], r3d_model, device)
        neu_jit, _ = compute_temporal_jitter(ED_neu[:T_out])
        neu_maha = float(mtr.mahalanobis_dist(ED_neu[:T_out]).max().item())

        for row_idx, row in items:
            gt_emo = row["gt_emotion"].strip()
            e1, n1, e10, n10 = row_samples[row_idx]

            # Record edtalk_neu
            acc["edtalk_neu"]["total"][gt_emo] += 1
            acc["edtalk_neu"]["correct"][gt_emo] += int(neu_pred == gt_emo)
            acc["edtalk_neu"]["inc"].append(neu_inc)
            acc["edtalk_neu"]["r3d"].append(neu_r3d)
            acc["edtalk_neu"]["jitter"].append(neu_jit)
            acc["edtalk_neu"]["maha"].append(neu_maha)

            # Build semantic vectors
            e2v_raw1 = feats[e1].mean(dim=0) - feats[n1].mean(dim=0)
            e2v_raw10 = feats[e10].mean(dim=0) - feats[n10].mean(dim=0)
            e2v_esp1 = esp.extract_from_samples(feats[e1], feats[n1], use_adaptive_neutral=True, calibrate_norm=True, target_norm=11.037, mode="hybrid")
            e2v_esp10 = esp.extract_from_samples(feats[e10], feats[n10], use_adaptive_neutral=True, calibrate_norm=True, target_norm=11.037, mode="hybrid")

            # Compute 5 active method trajectories
            exp_seqs = {}
            exp_seqs["cmet_1shot"] = predict_cmet_exp_vanilla(ED_neu, e2v_raw1, conn_van, T_win, device).cpu()
            exp_seqs["cmet_10shot"] = predict_cmet_exp_vanilla(ED_neu, e2v_raw10, conn_van, T_win, device).cpu()

            # Track B (no finetune) — the famous collision point
            eb_noft, _, _ = predict_cmet_exp_smooth(ED_neu, e2v_raw10, conn_van, T_win, device, stride=2, smooth_sigma=1.0, prosody_centered=None, prosody_beta=0.0, alpha=1.0)
            es_noft = mtr.project(eb_noft.cpu(), ED_neu, tau_soft=4.2, tau_max=5.2, max_delta_norm=6.0)
            exp_seqs["trackB_10shot_noft"] = ED_neu + gate.unsqueeze(-1) * (es_noft - ED_neu)

            # C-MET++ Final 1-shot (B3 + A1 + B1/B2)
            eb_pp1, _, _ = predict_cmet_exp_smooth(ED_neu, e2v_esp1, conn_b3, T_win, device, stride=2, smooth_sigma=1.0, prosody_centered=None, prosody_beta=0.0, alpha=1.15)
            es_pp1 = mtr.project(eb_pp1.cpu(), ED_neu, tau_soft=4.2, tau_max=5.2, max_delta_norm=6.0)
            exp_seqs["cmetpp_final_1shot"] = ED_neu + gate.unsqueeze(-1) * (es_pp1 - ED_neu)

            # C-MET++ Final 10-shot (B3 + A1 + B1/B2)
            eb_pp10, _, _ = predict_cmet_exp_smooth(ED_neu, e2v_esp10, conn_b3, T_win, device, stride=2, smooth_sigma=1.0, prosody_centered=None, prosody_beta=0.0, alpha=1.15)
            es_pp10 = mtr.project(eb_pp10.cpu(), ED_neu, tau_soft=4.2, tau_max=5.2, max_delta_norm=6.0)
            exp_seqs["cmetpp_final_10shot"] = ED_neu + gate.unsqueeze(-1) * (es_pp10 - ED_neu)

            for m_name, exp_seq in exp_seqs.items():
                fmap = decode_selected_frames(gen, wa, enc_feats, lip_all, pose_all, exp_seq[:T_out], union_idxs, device)
                pred_emo, _ = predict_emotion_frames([fmap[i] for i in idx_fan], fan_model, fan_tfm, device, num_frames=16, inner_crop=0.75)
                acc[m_name]["total"][gt_emo] += 1
                acc[m_name]["correct"][gt_emo] += int(pred_emo == gt_emo)
                acc[m_name]["inc"].append(extract_inception_feats([fmap[i] for i in idx_fid], inception, device))
                acc[m_name]["r3d"].append(extract_r3d_single([fmap[i] for i in idx_r3d], r3d_model, device))
                j_acc, _ = compute_temporal_jitter(exp_seq[:T_out])
                acc[m_name]["jitter"].append(j_acc)
                acc[m_name]["maha"].append(float(mtr.mahalanobis_dist(exp_seq[:T_out]).max().item()))
                d_mag = (exp_seq - ED_neu).norm(dim=-1).numpy()
                p_sig = pros["prosody"]
                if np.std(d_mag) > 1e-5 and np.std(p_sig) > 1e-5:
                    acc[m_name]["pros_r"].append(float(np.corrcoef(d_mag, p_sig)[0, 1]))

    results = {"num_samples": len(df), "gt_upper_bound": gt_summary, "methods": {}, "elapsed_sec": round(time.time() - t_global, 1)}
    print("\n================ FULL CREMA-D 1,546 BENCHMARK (CVPR 2026 TABLE 8 SCALE) ================")
    for m_name in methods:
        d = acc[m_name]
        overall = sum(d["correct"].values()) / max(1, sum(d["total"].values())) * 100.0
        per_emo = {e: round(d["correct"][e] / max(1, d["total"][e]) * 100.0, 2) for e in EMOS}
        all_inc = np.concatenate(d["inc"], axis=0)
        all_r3d = np.stack(d["r3d"], axis=0)
        fid = frechet_distance(np.mean(all_inc, axis=0), np.cov(all_inc, rowvar=False), mu_inc_gt, sig_inc_gt)
        fvd = frechet_distance(np.mean(all_r3d, axis=0), np.cov(all_r3d, rowvar=False), mu_r3d_gt, sig_r3d_gt)
        entry = {
            "method": m_name,
            "num_samples": len(df),
            "Acc_emo_overall": round(overall, 2),
            "Acc_emo_per_class": per_emo,
            "FID": round(fid, 2),
            "FVD_R3D18": round(fvd, 2),
            "Temporal_Jitter_Acc": round(float(np.mean(d["jitter"])), 4),
            "Mean_Prosody_Corr": round(float(np.mean(d["pros_r"])) if d["pros_r"] else 0.0, 4),
            "Mean_Max_Mahalanobis": round(float(np.mean(d["maha"])), 3),
        }
        results["methods"][m_name] = entry
        print(f"  {m_name:22s} | Acc={overall:5.2f}% (ANG={per_emo['ANG']:4.1f} DIS={per_emo['DIS']:4.1f} FEA={per_emo['FEA']:4.1f} HAP={per_emo['HAP']:4.1f} SAD={per_emo['SAD']:4.1f}) | FID={fid:5.2f} | FVD={fvd:5.2f} | Jit={entry['Temporal_Jitter_Acc']:.4f} | Pros_r={entry['Mean_Prosody_Corr']:+.3f}")

    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved full 1,546 benchmark -> {OUT_JSON} in {results['elapsed_sec']}s")


if __name__ == "__main__":
    main()
