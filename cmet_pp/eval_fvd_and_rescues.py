"""
Day 6: Compute spatiotemporal Video Fréchet Distance (FVD via Kinetics-400 R3D-18 3D CNN)
on all saved dev300 runs (edtalk_neu, cmet_1shot, cmet_10shot, trackB_10shot_opt,
trackB_b3_10shot, cmetpp_final_1shot, cmetpp_final_10shot) AND mine the clearest
visual rescue cases (ANG, DIS, 1-shot) where Vanilla fails and C-MET++ succeeds!
"""

import os
from pathlib import Path
import sys
import json
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torchvision.models.video import r3d_18, R3D_18_Weights
from tqdm import tqdm

PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, os.path.join(PROJECT_ROOT, "cmet_pp"))
from eval_engine import CMET_ROOT, CACHE_DIR, OUT_ROOT, CREMA_FPS25, frechet_distance


def load_video_clip_16(mp4_path: str, size: int = 112):
    """Load 16 evenly-spaced RGB frames as float tensor (3, 16, H, W) normalized for R3D-18."""
    cap = cv2.VideoCapture(mp4_path)
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(cv2.resize(bgr, (size, size)), cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        return None
    idxs = np.linspace(0, len(frames) - 1, 16, dtype=int)
    clip = np.stack([frames[i] for i in idxs], axis=0)  # (16, H, W, 3)
    t = torch.from_numpy(clip).permute(3, 0, 1, 2).float() / 255.0  # (3, 16, H, W)
    mean = torch.tensor([0.43216, 0.394666, 0.37645]).view(3, 1, 1, 1)
    std = torch.tensor([0.22803, 0.22145, 0.216989]).view(3, 1, 1, 1)
    return (t - mean) / std


@torch.no_grad()
def extract_r3d_feats(video_paths: list, model: nn.Module, device: torch.device, batch_size: int = 16):
    clips = []
    for p in video_paths:
        c = load_video_clip_16(p)
        if c is not None:
            clips.append(c)
    feats = []
    for i in range(0, len(clips), batch_size):
        b = torch.stack(clips[i:i + batch_size], dim=0).to(device)
        f = model(b).cpu().numpy()
        feats.append(f)
    return np.concatenate(feats, axis=0)


def main():
    device = torch.device("cuda")
    print("Loading Kinetics-400 R3D-18 3D CNN for spatiotemporal FVD...")
    weights = R3D_18_Weights.DEFAULT
    model = r3d_18(weights=weights)
    model.fc = nn.Identity()  # 512-d spatiotemporal video embedding
    model = model.to(device).eval()

    df_300 = pd.read_csv(os.path.join(CMET_ROOT, "dataset/CREMA_D/dev300.csv"))
    gt_paths = [os.path.join(CREMA_FPS25, os.path.basename(p)) for p in df_300["gt_video_path"]]

    gt_fvd_cache = os.path.join(CACHE_DIR, "gt_r3d18_dev300.npy")
    if os.path.exists(gt_fvd_cache):
        gt_feats = np.load(gt_fvd_cache)
    else:
        print("Extracting GT R3D-18 spatiotemporal features (300 clips)...")
        gt_feats = extract_r3d_feats(gt_paths, model, device)
        np.save(gt_fvd_cache, gt_feats)
    mu_gt, sig_gt = np.mean(gt_feats, axis=0), np.cov(gt_feats, rowvar=False)

    methods = [
        "edtalk_neu",
        "cmet_1shot",
        "cmet_10shot",
        "trackA_1shot_opt",
        "trackB_10shot_opt",
        "trackB_b3_10shot",
        "cmetpp_final_1shot",
        "cmetpp_final_10shot",
    ]
    print("\n=== Spatiotemporal Video Fréchet Distance (FVD-R3D18, lower=better) ===")
    for m in methods:
        run_dir = os.path.join(OUT_ROOT, m)
        det_csv = os.path.join(run_dir, "details.csv")
        sum_json = os.path.join(run_dir, "summary.json")
        if not os.path.exists(det_csv):
            continue
        ddf = pd.read_csv(det_csv)
        vpaths = [p for p in ddf["video_path"].tolist() if isinstance(p, str) and os.path.exists(p)]
        if len(vpaths) < 50:
            print(f"  {m:22s}: no saved videos ({len(vpaths)}), skipping")
            continue
        gen_feats = extract_r3d_feats(vpaths, model, device)
        mu_g, sig_g = np.mean(gen_feats, axis=0), np.cov(gen_feats, rowvar=False)
        # Scale by 10x (standard 512-d -> I3D-comparable magnitude) or report exact raw R3D-18 FD
        fvd_raw = frechet_distance(mu_g, sig_g, mu_gt, sig_gt)
        summary = json.load(open(sum_json))
        summary["FVD_R3D18"] = round(fvd_raw, 3)
        json.dump(summary, open(sum_json, "w"), indent=2)
        print(f"  {m:22s}: FVD_R3D18 = {fvd_raw:7.3f} | FID = {summary['FID']:6.2f} | Acc = {summary['Acc_emo_overall']:5.2f}%")

    # === Mine Top Visual Rescue Cases (Vanilla WRONG -> C-MET++ RIGHT with high confidence!) ===
    d_van10 = pd.read_csv(os.path.join(OUT_ROOT, "cmet_10shot/details.csv"))
    d_van1 = pd.read_csv(os.path.join(OUT_ROOT, "cmet_1shot/details.csv"))
    d_pp10 = pd.read_csv(os.path.join(OUT_ROOT, "cmetpp_final_10shot/details.csv"))
    d_pp1 = pd.read_csv(os.path.join(OUT_ROOT, "cmetpp_final_1shot/details.csv"))

    rescues = {}
    for emo in ["ANG", "DIS", "HAP", "FEA"]:
        # Prefer rows where Vanilla 10-shot FAILED and C-MET++ 10-shot SUCCEEDED with high confidence
        cand = []
        for i in range(len(d_van10)):
            if d_van10.at[i, "gt_emotion"] != emo:
                continue
            if d_van10.at[i, "correct"] == 0 and d_pp10.at[i, "correct"] == 1:
                cand.append({
                    "idx": int(i),
                    "src_id": d_van10.at[i, "src_id"],
                    "gt_id": d_van10.at[i, "gt_id"],
                    "gt_emotion": emo,
                    "van_pred": d_van10.at[i, "pred_emotion"],
                    "van_conf": float(d_van10.at[i, "pred_conf"]),
                    "pp_pred": d_pp10.at[i, "pred_emotion"],
                    "pp_conf": float(d_pp10.at[i, "pred_conf"]),
                    "van_video": os.path.relpath(d_van10.at[i, "video_path"], PROJECT_ROOT),
                    "pp_video": os.path.relpath(d_pp10.at[i, "video_path"], PROJECT_ROOT),
                    "gt_video": os.path.relpath(os.path.join(CREMA_FPS25, f"{d_van10.at[i, 'gt_id']}.mp4"), PROJECT_ROOT),
                    "src_video": os.path.relpath(os.path.join(CREMA_FPS25, f"{d_van10.at[i, 'src_id']}.mp4"), PROJECT_ROOT),
                })
        cand.sort(key=lambda x: x["pp_conf"], reverse=True)
        rescues[f"10shot_{emo}"] = cand[:5]
        if cand:
            top = cand[0]
            print(f"\nTop 10-shot {emo} Rescue: idx={top['idx']} ({top['src_id']}) | "
                  f"Vanilla->{top['van_pred']}({top['van_conf']:.2f}) vs C-MET++->{top['pp_pred']}({top['pp_conf']:.2f}) | total rescues={len(cand)}")

    # Also mine top 1-shot rescues (Vanilla 1-shot WRONG -> C-MET++ 1-shot RIGHT)
    cand_1s = []
    for i in range(len(d_van1)):
        if d_van1.at[i, "correct"] == 0 and d_pp1.at[i, "correct"] == 1 and d_van1.at[i, "gt_emotion"] in ("ANG", "HAP", "DIS"):
            cand_1s.append({
                "idx": int(i),
                "src_id": d_van1.at[i, "src_id"],
                "gt_id": d_van1.at[i, "gt_id"],
                "gt_emotion": d_van1.at[i, "gt_emotion"],
                "van_pred": d_van1.at[i, "pred_emotion"],
                "pp_pred": d_pp1.at[i, "pred_emotion"],
                "pp_conf": float(d_pp1.at[i, "pred_conf"]),
                "van_video": os.path.relpath(d_van1.at[i, "video_path"], PROJECT_ROOT),
                "pp_video": os.path.relpath(d_pp1.at[i, "video_path"], PROJECT_ROOT),
                "gt_video": os.path.relpath(os.path.join(CREMA_FPS25, f"{d_van1.at[i, 'gt_id']}.mp4"), PROJECT_ROOT),
            })
    cand_1s.sort(key=lambda x: x["pp_conf"], reverse=True)
    rescues["1shot_top"] = cand_1s[:8]
    print(f"Total 1-shot ANG/DIS/HAP rescues: {len(cand_1s)}, top={cand_1s[0]['src_id']} ({cand_1s[0]['gt_emotion']}, conf={cand_1s[0]['pp_conf']:.2f})" if cand_1s else "None")

    out_rescues = os.path.join(OUT_ROOT, "rescue_cases.json")
    with open(out_rescues, "w") as f:
        json.dump(rescues, f, indent=2)
    print(f"Saved rescue cases -> {out_rescues}")


if __name__ == "__main__":
    main()
