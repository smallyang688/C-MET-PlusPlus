import os
from pathlib import Path
import sys
import glob
import time
import argparse
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
CMET_ROOT = os.path.join(PROJECT_ROOT, "C-MET")
sys.path.insert(0, CMET_ROOT)
sys.path.insert(0, os.path.join(CMET_ROOT, "src"))

CACHE_DIR = os.path.join(PROJECT_ROOT, "cmet_pp/cache")
CREMA_RAW_WAV = os.path.join(CMET_ROOT, "dataset/CREMA_D/raw/AudioWAV")
CREMA_FPS25 = os.path.join(CMET_ROOT, "dataset/CREMA_D/FPS25")
CREMA_TEST_CSV = os.path.join(CMET_ROOT, "dataset/CREMA_D/test.csv")


def cache_repo_e2v():
    """Bundle all pre-extracted emotion2vec+large .npy features in C-MET/audios/."""
    out_path = os.path.join(CACHE_DIR, "repo_e2v.pt")
    records = {}
    for domain in ["MEAD", "gemini", "MELD"]:
        domain_dir = os.path.join(CMET_ROOT, "audios", domain)
        if not os.path.isdir(domain_dir):
            continue
        for emo in sorted(os.listdir(domain_dir)):
            feat_dir = os.path.join(domain_dir, emo, "emotion2vec+large_features")
            if not os.path.isdir(feat_dir):
                continue
            npy_files = sorted(glob.glob(os.path.join(feat_dir, "*.npy")))
            if not npy_files:
                continue
            feats = torch.stack([torch.from_numpy(np.load(f)).float() for f in npy_files])
            names = [os.path.basename(f).replace(".npy", "") for f in npy_files]
            records[f"{domain}/{emo}"] = {"feats": feats, "names": names}
            print(f"  repo {domain}/{emo:12s}: {tuple(feats.shape)}, mean_norm={feats.norm(dim=-1).mean():.3f}")
    torch.save(records, out_path)
    print(f"Saved repo_e2v cache -> {out_path} ({os.path.getsize(out_path)/1e6:.2f} MB)")


def cache_cremad_e2v():
    """Extract emotion2vec+large utterance embeddings for all 7,442 CREMA-D wav clips."""
    out_path = os.path.join(CACHE_DIR, "cremad_e2v.pt")
    if os.path.exists(out_path):
        d = torch.load(out_path, map_location="cpu")
        if len(d.get("clip_ids", [])) >= 7442:
            print(f"cremad_e2v.pt already complete ({len(d['clip_ids'])} clips), skipping.")
            return

    from funasr import AutoModel

    print("Loading iic/emotion2vec_plus_large via funasr...")
    try:
        model = AutoModel(model="iic/emotion2vec_plus_large", hub="hf", disable_update=True, disable_pbar=True)
    except Exception as e:
        print(f"HF hub failed ({e}), falling back to ModelScope...")
        model = AutoModel(model="iic/emotion2vec_plus_large", hub="ms", disable_update=True, disable_pbar=True)

    # Sanity check against repo's pre-extracted .npy
    sample_wavs = sorted(glob.glob(os.path.join(CMET_ROOT, "audios/MEAD/happy/*.wav")))
    if sample_wavs:
        sw = sample_wavs[0]
        sn = os.path.join(os.path.dirname(sw), "emotion2vec+large_features", os.path.basename(sw).replace(".wav", ".npy"))
        if os.path.exists(sn):
            ref = torch.from_numpy(np.load(sn)).float()
            res = model.generate(sw, granularity="utterance", extract_embedding=True)
            got = torch.from_numpy(np.asarray(res[0]["feats"])).float()
            cos = torch.nn.functional.cosine_similarity(ref.unsqueeze(0), got.unsqueeze(0)).item()
            print(f"Sanity check vs repo .npy: cos={cos:.6f}, ref_norm={ref.norm():.4f}, got_norm={got.norm():.4f}")
            assert cos > 0.999, f"Feature mismatch! cos={cos}"

    wav_files = sorted(glob.glob(os.path.join(CREMA_RAW_WAV, "*.wav")))
    print(f"Extracting emotion2vec+large for {len(wav_files)} CREMA-D wavs...")
    t0 = time.time()

    clip_ids, speakers, sentences, emotions, intensities = [], [], [], [], []
    feats_list = []
    failed = []

    for wf in tqdm(wav_files, desc="emotion2vec+large CREMA-D"):
        cid = os.path.basename(wf).replace(".wav", "")
        parts = cid.split("_")
        if len(parts) != 4:
            continue
        try:
            res = model.generate(wf, granularity="utterance", extract_embedding=True)
            feat = np.asarray(res[0]["feats"], dtype=np.float32)
            feats_list.append(torch.from_numpy(feat))
            clip_ids.append(cid)
            speakers.append(parts[0])
            sentences.append(parts[1])
            emotions.append(parts[2])
            intensities.append(parts[3])
        except Exception as e:
            failed.append((cid, str(e)))

    feats_tensor = torch.stack(feats_list, dim=0)  # (N, 1024)
    payload = {
        "clip_ids": clip_ids,
        "id2idx": {c: i for i, c in enumerate(clip_ids)},
        "speakers": speakers,
        "sentences": sentences,
        "emotions": emotions,
        "intensities": intensities,
        "feats": feats_tensor,
    }
    torch.save(payload, out_path)
    elapsed = time.time() - t0
    print(f"Saved cremad_e2v.pt: {tuple(feats_tensor.shape)}, failed={len(failed)}, "
          f"time={elapsed:.1f}s, size={os.path.getsize(out_path)/1e6:.2f} MB")
    # Quick norm stats by emotion
    for emo in sorted(set(emotions)):
        mask = torch.tensor([e == emo for e in emotions])
        norms = feats_tensor[mask].norm(dim=-1)
        print(f"  CREMA-D {emo}: n={mask.sum().item():4d}, mean_norm={norms.mean():.3f}, std_norm={norms.std():.3f}")


def cache_cremad_edtalk():
    """Extract EDTalk (exp[10], pose[6], lip[20]) for all 2,069 preprocessed CREMA-D test clips."""
    out_path = os.path.join(CACHE_DIR, "cremad_edtalk_2069.pt")
    if os.path.exists(out_path):
        d = torch.load(out_path, map_location="cpu")
        if len(d.get("clips", {})) >= 2069:
            print(f"cremad_edtalk_2069.pt already complete ({len(d['clips'])} clips), skipping.")
            return

    from src.EDTalk.networks.generator import Generator
    from src.util import vid_preprocessing

    device = torch.device("cuda")
    gen = Generator(size=256, style_dim=512, lip_dim=20, pose_dim=6, exp_dim=10, channel_multiplier=1).to(device)
    ckpt = torch.load(os.path.join(CMET_ROOT, "pretrained_weights/EDTalk.pt"), map_location="cpu")["gen"]
    gen.load_state_dict(ckpt)
    gen.eval()

    df = pd.read_csv(CREMA_TEST_CSV)
    src_ids = set(df["source_video_path"].apply(lambda x: os.path.basename(x).replace(".mp4", "")))
    gt_ids = set(df["gt_video_path"].apply(lambda x: os.path.basename(x).replace(".mp4", "")))
    all_ids = sorted(src_ids | gt_ids)

    print(f"Extracting EDTalk visual features for {len(all_ids)} CREMA-D clips...")
    t0 = time.time()
    clips = {}
    all_exps = []
    failed = []

    with torch.no_grad():
        for cid in tqdm(all_ids, desc="EDTalk encode CREMA-D"):
            mp4 = os.path.join(CREMA_FPS25, f"{cid}.mp4")
            if not os.path.exists(mp4):
                failed.append((cid, "missing mp4"))
                continue
            try:
                vid, fps = vid_preprocessing(mp4)  # (1, T, 3, 256, 256)
                frames = vid[0]  # (T, 3, 256, 256)
                exp_chunks, pose_chunks, lip_chunks = [], [], []
                bs = 32
                for i in range(0, frames.size(0), bs):
                    batch = frames[i:i + bs].to(device, non_blocking=True)
                    e, p, l = gen.compute_alpha_D(batch)
                    exp_chunks.append(e.cpu())
                    pose_chunks.append(p.cpu())
                    lip_chunks.append(l.cpu())
                exp_t = torch.cat(exp_chunks, dim=0)
                pose_t = torch.cat(pose_chunks, dim=0)
                lip_t = torch.cat(lip_chunks, dim=0)
                clips[cid] = {
                    "exp": exp_t.half(),
                    "pose": pose_t.half(),
                    "lip": lip_t.half(),
                    "fps": float(fps),
                }
                all_exps.append(exp_t)
            except Exception as e:
                failed.append((cid, str(e)))

    # Compute 10-dim EDTalk expression manifold statistics for Member B
    all_exp_cat = torch.cat(all_exps, dim=0).float()  # (TotalFrames, 10)
    mean = all_exp_cat.mean(dim=0)
    centered = all_exp_cat - mean
    cov = (centered.T @ centered) / (centered.size(0) - 1)
    eigvals, eigvecs = torch.linalg.eigh(cov)
    inv_sqrt = eigvecs @ torch.diag(1.0 / torch.sqrt(eigvals.clamp(min=1e-6))) @ eigvecs.T
    maha_dist = torch.norm(centered @ inv_sqrt, dim=-1)
    manifold_stats = {
        "total_frames": int(all_exp_cat.size(0)),
        "mean": mean,
        "std": all_exp_cat.std(dim=0),
        "cov": cov,
        "eigvals": eigvals,
        "eigvecs": eigvecs,
        "maha_p90": float(torch.quantile(maha_dist, 0.90).item()),
        "maha_p95": float(torch.quantile(maha_dist, 0.95).item()),
        "maha_p99": float(torch.quantile(maha_dist, 0.99).item()),
        "l2_p95": float(torch.quantile(all_exp_cat.norm(dim=-1), 0.95).item()),
        "l2_p99": float(torch.quantile(all_exp_cat.norm(dim=-1), 0.99).item()),
    }

    payload = {"clips": clips, "manifold_stats": manifold_stats}
    torch.save(payload, out_path)
    elapsed = time.time() - t0
    print(f"Saved cremad_edtalk_2069.pt: {len(clips)} clips, failed={len(failed)}, "
          f"time={elapsed:.1f}s, size={os.path.getsize(out_path)/1e6:.2f} MB")
    print("EDTalk 10-dim manifold stats:",
          {k: round(v, 3) if isinstance(v, float) else v
           for k, v in manifold_stats.items() if isinstance(v, (int, float))})


def main():
    os.makedirs(CACHE_DIR, exist_ok=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["all", "repo", "e2v", "edtalk"], default="all")
    args = parser.parse_args()
    if args.part in ("all", "repo"):
        cache_repo_e2v()
    if args.part in ("all", "e2v"):
        cache_cremad_e2v()
    if args.part in ("all", "edtalk"):
        cache_cremad_edtalk()


if __name__ == "__main__":
    main()
