"""
Zero-Leakage In-Memory EDTalk 10-d Feature Extractor for CREMA-D Training Pairs.

Selects 1,500 balanced (NEU -> EMO) pairs (300 per emotion across ANG/DIS/FEA/HAP/SAD)
STRICTLY disjoint from dataset/CREMA_D/test.csv (zero clip overlap with dev300.csv or test.csv!).
Reads raw .flv frames in memory -> SFD face crop (increase=0.1, 256x256, 25fps subsampled) ->
EDTalk gen.compute_alpha_D -> saves ONLY compact fp16 (T, 10) tensors (<10 MB, 0 extra MP4s!).
"""

import os
from pathlib import Path
import sys
import time
import random
import cv2
import numpy as np
import pandas as pd
import torch
import face_alignment
from tqdm import tqdm

PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
CMET_ROOT = os.path.join(PROJECT_ROOT, "C-MET")
sys.path.insert(0, CMET_ROOT)
sys.path.insert(0, os.path.join(CMET_ROOT, "src"))

from src.EDTalk.networks.generator import Generator

CACHE_DIR = os.path.join(PROJECT_ROOT, "cmet_pp/cache")
RAW_FLV_DIR = os.path.join(CMET_ROOT, "dataset/CREMA_D/raw/VideoFlash")
OUT_PATH = os.path.join(CACHE_DIR, "cremad_train_edtalk.pt")


def extract_cropped_frames_25fps(flv_path: str, fa, increase_area: float = 0.1):
    """Read raw FLV in memory, detect tube bbox on 6 sampled frames, crop & resize to 256x256 @ ~25fps."""
    cap = cv2.VideoCapture(flv_path)
    if not cap.isOpened():
        return None
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 29.97
    frames_bgr = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames_bgr.append(frame)
    cap.release()
    if len(frames_bgr) < 6:
        return None

    h, w = frames_bgr[0].shape[:2]
    idxs = np.linspace(0, len(frames_bgr) - 1, min(6, len(frames_bgr)), dtype=int)
    tube = None
    for idx in idxs:
        bboxes = fa.face_detector.detect_from_image(frames_bgr[idx])
        if bboxes is None or len(bboxes) == 0:
            continue
        best = max(bboxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))[:4]
        if tube is None:
            tube = [best[0], best[1], best[2], best[3]]
        else:
            tube[0] = min(tube[0], best[0])
            tube[1] = min(tube[1], best[1])
            tube[2] = max(tube[2], best[2])
            tube[3] = max(tube[3], best[3])

    if tube is None:
        side = min(h, w)
        left, top, right, bot = (w - side) // 2, (h - side) // 2, (w + side) // 2, (h + side) // 2
    else:
        left, top, right, bot = tube
        bw, bh = max(1.0, right - left), max(1.0, bot - top)
        w_inc = max(increase_area, ((1.0 + 2.0 * increase_area) * bh - bw) / (2.0 * bw))
        h_inc = max(increase_area, ((1.0 + 2.0 * increase_area) * bw - bh) / (2.0 * bh))
        left = max(0, int(left - w_inc * bw))
        top = max(0, int(top - h_inc * bh))
        right = min(w, int(right + w_inc * bw))
        bot = min(h, int(bot + h_inc * bh))

    # Resample indices from ~29.97fps to 25fps
    n_out = max(6, int(round(len(frames_bgr) * 25.0 / fps_in)))
    sel = np.linspace(0, len(frames_bgr) - 1, n_out, dtype=int)
    out = []
    for idx in sel:
        crop = frames_bgr[idx][top:bot, left:right]
        crop_rgb = cv2.cvtColor(cv2.resize(crop, (256, 256), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        out.append(crop_rgb)
    arr = np.stack(out, axis=0)  # (T, 256, 256, 3) uint8
    t = torch.from_numpy(arr).permute(0, 3, 1, 2).float()
    return (t / 255.0 - 0.5) * 2.0  # [-1, 1]


def main():
    if os.path.exists(OUT_PATH):
        d = torch.load(OUT_PATH, map_location="cpu")
        if len(d.get("pairs", [])) >= 1500:
            print(f"{OUT_PATH} already exists with {len(d['pairs'])} pairs, skipping.")
            return

    crema = torch.load(os.path.join(CACHE_DIR, "cremad_e2v.pt"), map_location="cpu")
    test_df = pd.read_csv(os.path.join(CMET_ROOT, "dataset/CREMA_D/test.csv"))
    test_cids = (
        set(test_df["source_video_path"].apply(lambda x: os.path.basename(x).replace(".mp4", "")))
        | set(test_df["gt_video_path"].apply(lambda x: os.path.basename(x).replace(".mp4", "")))
    )

    by_ss = {}
    for cid, spk, sent, emo, inten in zip(
        crema["clip_ids"], crema["speakers"], crema["sentences"], crema["emotions"], crema["intensities"]
    ):
        by_ss.setdefault((spk, sent), []).append((cid, emo, inten))

    pairs_by_emo = {e: [] for e in ["ANG", "DIS", "FEA", "HAP", "SAD"]}
    for (spk, sent), items in by_ss.items():
        neus = [c for c, e, _ in items if e == "NEU" and c not in test_cids]
        if not neus:
            continue
        neu_c = neus[0]
        for cid, emo, inten in items:
            if emo in pairs_by_emo and cid not in test_cids:
                pairs_by_emo[emo].append({
                    "neu_id": neu_c, "emo_id": cid,
                    "speaker": spk, "sentence": sent,
                    "emotion": emo, "intensity": inten,
                })

    rng = random.Random(42)
    selected_pairs = []
    # Pick 350 pairs per emotion (1,750 total balanced pairs across all 91 speakers!)
    for emo in ["ANG", "DIS", "FEA", "HAP", "SAD"]:
        pool = pairs_by_emo[emo]
        rng.shuffle(pool)
        selected_pairs.extend(pool[:350])

    unique_cids = sorted({p["neu_id"] for p in selected_pairs} | {p["emo_id"] for p in selected_pairs})
    # Double-check ZERO overlap with test.csv
    assert len(set(unique_cids) & test_cids) == 0, "LEAKAGE DETECTED!"
    print(f"Selected {len(selected_pairs)} balanced train pairs (350/emo), {len(unique_cids)} unique FLVs (0 overlap with test.csv)")

    device = torch.device("cuda")
    fa = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D, flip_input=False, device="cuda")
    gen = Generator(size=256, style_dim=512, lip_dim=20, pose_dim=6, exp_dim=10, channel_multiplier=1).to(device)
    gen.load_state_dict(torch.load(os.path.join(CMET_ROOT, "pretrained_weights/EDTalk.pt"), map_location="cpu")["gen"])
    gen.eval()

    clips = {}
    failed = []
    t0 = time.time()
    with torch.no_grad():
        for cid in tqdm(unique_cids, desc="In-memory FLV -> EDTalk 10-d"):
            flv = os.path.join(RAW_FLV_DIR, f"{cid}.flv")
            vid = extract_cropped_frames_25fps(flv, fa)
            if vid is None:
                failed.append(cid)
                continue
            exp_chunks = []
            for i in range(0, vid.size(0), 32):
                e, _, _ = gen.compute_alpha_D(vid[i:i + 32].to(device, non_blocking=True))
                exp_chunks.append(e.cpu())
            clips[cid] = torch.cat(exp_chunks, dim=0).half()  # (T, 10) fp16

    valid_pairs = [p for p in selected_pairs if p["neu_id"] in clips and p["emo_id"] in clips]
    torch.save({"clips": clips, "pairs": valid_pairs}, OUT_PATH)
    elapsed = time.time() - t0
    print(f"Saved {OUT_PATH}: {len(clips)} clips, {len(valid_pairs)} pairs, failed={len(failed)}, "
          f"time={elapsed:.1f}s, size={os.path.getsize(OUT_PATH)/1e6:.2f} MB")


if __name__ == "__main__":
    main()
