import os
from pathlib import Path
import sys
import json
import math
import argparse
import numpy as np
import pandas as pd
import cv2
import torch
from scipy.io import wavfile
from tqdm import tqdm
import python_speech_features

PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
SYNCNET_DIR = os.path.join(PROJECT_ROOT, "C-MET/evaluation/syncnet_python")
sys.path.insert(0, SYNCNET_DIR)
from SyncNetModel import S

CREMA_WAV = os.path.join(PROJECT_ROOT, "C-MET/dataset/CREMA_D/raw/AudioWAV")
SYNCNET_MODEL = os.path.join(SYNCNET_DIR, "data/syncnet_v2.model")


def calc_pdist(feat1, feat2, vshift=15):
    win_size = vshift * 2 + 1
    feat2p = torch.nn.functional.pad(feat2, (0, 0, vshift, vshift))
    dists = []
    for i in range(len(feat1)):
        dists.append(
            torch.nn.functional.pairwise_distance(
                feat1[[i], :].repeat(win_size, 1), feat2p[i : i + win_size, :]
            )
        )
    return dists


@torch.no_grad()
def eval_one_video(model, mp4_path, wav_path, device, batch_size=32, vshift=15):
    cap = cv2.VideoCapture(mp4_path)
    images = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        images.append(cv2.resize(frame, (224, 224)))
    cap.release()
    if len(images) < 10:
        return None, None

    sr, audio = wavfile.read(wav_path)
    if audio.ndim > 1:
        audio = audio[:, 0]
    mfcc = np.stack([np.array(i) for i in zip(*python_speech_features.mfcc(audio, sr))])

    min_length = min(len(images), math.floor(len(audio) / 640))
    lastframe = min_length - 5
    if lastframe <= 1:
        return None, None

    im = np.stack(images, axis=3)  # (224, 224, 3, T)
    im = np.transpose(im[None], (0, 3, 4, 1, 2))  # (1, 3, T, 224, 224)
    imtv = torch.from_numpy(im.astype(np.float32))
    cct = torch.from_numpy(mfcc[None, None].astype(np.float32))  # (1, 1, 13, 4*T)

    im_feats, cc_feats = [], []
    for i in range(0, lastframe, batch_size):
        end = min(lastframe, i + batch_size)
        im_in = torch.cat([imtv[:, :, v : v + 5, :, :] for v in range(i, end)], dim=0).to(device)
        cc_in = torch.cat([cct[:, :, :, v * 4 : v * 4 + 20] for v in range(i, end)], dim=0).to(device)
        im_feats.append(model.forward_lip(im_in).cpu())
        cc_feats.append(model.forward_aud(cc_in).cpu())

    im_feat = torch.cat(im_feats, dim=0)
    cc_feat = torch.cat(cc_feats, dim=0)

    dists = calc_pdist(im_feat, cc_feat, vshift=vshift)
    mdist = torch.mean(torch.stack(dists, dim=1), dim=1)
    minval, minidx = torch.min(mdist, dim=0)
    offset = int(vshift - minidx.item())
    conf = float((torch.median(mdist) - minval).item())
    return conf, offset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", type=str, required=True, help="e.g. cmet_pp/runs/cmet_10shot")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = S(num_layers_in_fc_layers=1024).to(device).eval()
    state = torch.load(SYNCNET_MODEL, map_location="cpu")
    model.load_state_dict(state)

    details_csv = os.path.join(args.run_dir, "details.csv")
    df = pd.read_csv(details_csv)
    confs, offsets = [], []
    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"SyncNet {os.path.basename(args.run_dir)}"):
        mp4 = row["video_path"]
        wav = os.path.join(CREMA_WAV, f"{row['src_id']}.wav")
        if not isinstance(mp4, str) or not os.path.exists(mp4):
            confs.append(np.nan)
            offsets.append(np.nan)
            continue
        conf, off = eval_one_video(model, mp4, wav, device)
        confs.append(conf if conf is not None else np.nan)
        offsets.append(off if off is not None else np.nan)

    df["Sync_conf"] = confs
    df["Sync_offset"] = offsets
    df.to_csv(details_csv, index=False)

    valid_c = [c for c in confs if not np.isnan(c)]
    mean_conf = float(np.mean(valid_c)) if valid_c else float("nan")
    summary_path = os.path.join(args.run_dir, "summary.json")
    if os.path.exists(summary_path):
        summary = json.load(open(summary_path))
        summary["Sync_conf"] = round(mean_conf, 3)
        json.dump(summary, open(summary_path, "w"), indent=2)
    print(f"[{os.path.basename(args.run_dir)}] Mean Sync_conf = {mean_conf:.3f} (n={len(valid_c)})")


if __name__ == "__main__":
    main()
