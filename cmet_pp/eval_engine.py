import os
from pathlib import Path
import sys
import json
import time
import argparse
import random
import subprocess
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as transforms
from omegaconf import OmegaConf
from scipy import linalg

PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
CMET_ROOT = os.path.join(PROJECT_ROOT, "C-MET")
sys.path.insert(0, CMET_ROOT)
sys.path.insert(0, os.path.join(CMET_ROOT, "src"))

from src.EDTalk.networks.generator import Generator
from src.EDTalk.networks.audio_encoder import Audio2Lip
from src.connector import Connector_exp
from src.util import audio_preprocessing, conv_feat, vid_preprocessing, save_video
from pytorch_fid.inception import InceptionV3

CACHE_DIR = os.path.join(PROJECT_ROOT, "cmet_pp/cache")
OUT_ROOT = os.path.join(PROJECT_ROOT, "cmet_pp/runs")
CREMA_FPS25 = os.path.join(CMET_ROOT, "dataset/CREMA_D/FPS25")
CREMA_WAV = os.path.join(CMET_ROOT, "dataset/CREMA_D/raw/AudioWAV")
FAN_CKPT = os.path.join(CMET_ROOT, "evaluation/Emotion-FAN/checkpoints/Emotion-FAN_CREMA_D.pth")

# Exact CREMA-D label mapping from evaluation/Emotion-FAN/emotion-fan_crema.py
LABEL_TO_EMO = {0: "HAP", 1: "ANG", 2: "DIS", 3: "FEA", 4: "SAD"}
CREMA_TO_MEAD = {
    "HAP": "happy",
    "ANG": "angry",
    "DIS": "disgusted",
    "FEA": "fear",
    "SAD": "sad",
    "NEU": "neutral",
}


class VideoClassifierWrapper(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.base_model = base_model

    def forward(self, x):
        # x: [B, T, C, H, W]
        B, T, C, H, W = x.size()
        logits = self.base_model(x.view(B * T, C, H, W)).view(B, T, -1)
        return logits.mean(dim=1), logits


def load_emotion_fan(device):
    base_model = models.resnet18(num_classes=5)
    model = VideoClassifierWrapper(base_model).to(device)
    ckpt = torch.load(FAN_CKPT, map_location=device)
    state = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    # handle optional DataParallel "module." prefix
    clean_state = {k.replace("module.", ""): v for k, v in state.items()}
    model.load_state_dict(clean_state)
    model.eval()
    tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return model, tfm


def read_mp4_rgb_frames(mp4_path: str):
    cap = cv2.VideoCapture(mp4_path)
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


@torch.no_grad()
def predict_emotion_frames(frames_rgb, fan_model, fan_tfm, device, num_frames=16, inner_crop=1.0):
    if not frames_rgb:
        return None
    total = len(frames_rgb)
    if total >= num_frames:
        idxs = [int(total / num_frames * i) for i in range(num_frames)]
    else:
        idxs = list(range(total)) + [total - 1] * (num_frames - total)
    tensors = []
    for idx in idxs:
        img = frames_rgb[idx]
        if inner_crop < 1.0:
            h, w = img.shape[:2]
            ch, cw = int(h * inner_crop), int(w * inner_crop)
            y0, x0 = (h - ch) // 2, (w - cw) // 2
            img = img[y0:y0 + ch, x0:x0 + cw]
        tensors.append(fan_tfm(Image.fromarray(img)))
    x = torch.stack(tensors, dim=0).unsqueeze(0).to(device)  # [1, 16, 3, 224, 224]
    logits, _ = fan_model(x)
    probs = F.softmax(logits, dim=-1)[0]
    pred_idx = int(probs.argmax().item())
    return LABEL_TO_EMO[pred_idx], float(probs[pred_idx].item())


@torch.no_grad()
def extract_inception_feats(frames_rgb, inception, device, batch_size=64):
    if not frames_rgb:
        return np.zeros((0, 2048), dtype=np.float32)
    arr = np.stack(frames_rgb, axis=0)  # (T, H, W, 3) uint8
    t = torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 255.0
    feats = []
    for i in range(0, t.size(0), batch_size):
        b = t[i:i + batch_size].to(device)
        out = inception(b)[0]
        if out.size(2) != 1 or out.size(3) != 1:
            out = F.adaptive_avg_pool2d(out, output_size=(1, 1))
        feats.append(out.squeeze(-1).squeeze(-1).cpu().numpy())
    return np.concatenate(feats, axis=0)


def frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-6):
    mu1 = np.atleast_1d(mu1)
    mu2 = np.atleast_1d(mu2)
    sigma1 = np.atleast_2d(sigma1)
    sigma2 = np.atleast_2d(sigma2)
    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2.0 * np.trace(covmean))


def compute_fid_from_feats(feats_gen, feats_gt):
    mu1, sig1 = np.mean(feats_gen, axis=0), np.cov(feats_gen, rowvar=False)
    mu2, sig2 = np.mean(feats_gt, axis=0), np.cov(feats_gt, rowvar=False)
    return frechet_distance(mu1, sig1, mu2, sig2)


def compute_temporal_jitter(exp_seq: torch.Tensor):
    """Mean L2 acceleration (2nd derivative) and velocity std of 10-dim expression trajectory."""
    if exp_seq.size(0) < 3:
        return 0.0, 0.0
    vel = exp_seq[1:] - exp_seq[:-1]
    acc = vel[1:] - vel[:-1]
    return float(acc.norm(dim=-1).mean().item()), float(vel.norm(dim=-1).std().item())


def load_cmet_models(device):
    cfg = OmegaConf.load(os.path.join(CMET_ROOT, "configs/inference.yaml"))
    ed_cfg = OmegaConf.to_container(cfg.pretrained_EDTalk, resolve=True)
    proj_kw = OmegaConf.to_container(cfg.projector_kwargs, resolve=True)
    trans_kw = OmegaConf.to_container(cfg.transformer_kwargs, resolve=True)

    audio2lip = Audio2Lip().to(device)
    audio2lip.load_state_dict(
        torch.load(os.path.join(CMET_ROOT, "pretrained_weights/Audio2Lip.pt"), map_location="cpu")["audio2lip"]
    )
    audio2lip.eval()

    gen = Generator(
        ed_cfg["size"],
        style_dim=ed_cfg["latent_dim_style"],
        lip_dim=ed_cfg["latent_dim_lip"],
        pose_dim=ed_cfg["latent_dim_pose"],
        exp_dim=ed_cfg["latent_dim_exp"],
        channel_multiplier=ed_cfg["channel_multiplier"],
    ).to(device)
    gen.load_state_dict(
        torch.load(os.path.join(CMET_ROOT, "pretrained_weights/EDTalk.pt"), map_location="cpu")["gen"]
    )
    gen.eval()

    conn = Connector_exp(proj_kw, trans_kw, str(device)).to(device)
    conn.load_state_dict(
        torch.load(os.path.join(CMET_ROOT, "checkpoints/_epoch_2105_checkpoint_step000200000.pth"), map_location="cpu")["state_dict"]
    )
    conn.eval()
    return audio2lip, gen, conn, trans_kw["T"]


def get_semantic_e2v(method, emo_code, src_id, gt_id, cremad_e2v, repo_e2v, rng):
    """Return 1024-d emotion semantic vector f_a^{neu -> emo}."""
    if method == "cmet_1shot":
        # True 1-shot CREMA-D: 1 random emo clip - 1 random neutral clip (from other speakers/clips)
        id2idx = cremad_e2v["id2idx"]
        feats = cremad_e2v["feats"]
        emotions = cremad_e2v["emotions"]
        emo_idxs = [i for i, e in enumerate(emotions) if e == emo_code]
        neu_idxs = [i for i, e in enumerate(emotions) if e == "NEU"]
        return feats[rng.choice(emo_idxs)] - feats[rng.choice(neu_idxs)]
    elif method == "cmet_1shot_paired":
        # Paired same-clip 1-shot (gt_audio - src_audio)
        id2idx = cremad_e2v["id2idx"]
        feats = cremad_e2v["feats"]
        return feats[id2idx[gt_id]] - feats[id2idx[src_id]]
    elif method == "cmet_10shot":
        # Standard C-MET 10-shot on CREMA-D: mean of 10 random emo - mean of 10 random neu
        feats = cremad_e2v["feats"]
        emotions = cremad_e2v["emotions"]
        emo_idxs = [i for i, e in enumerate(emotions) if e == emo_code]
        neu_idxs = [i for i, e in enumerate(emotions) if e == "NEU"]
        e_sel = rng.sample(emo_idxs, 10)
        n_sel = rng.sample(neu_idxs, 10)
        return feats[e_sel].mean(dim=0) - feats[n_sel].mean(dim=0)
    elif method == "cmet_mead10":
        # Cross-dataset MEAD 10-shot audio driving CREMA-D face
        mead_emo = CREMA_TO_MEAD[emo_code]
        e_pool = repo_e2v[f"MEAD/{mead_emo}"]["feats"]
        n_pool = repo_e2v["MEAD/neutral"]["feats"]
        e_idx = rng.sample(range(e_pool.size(0)), min(10, e_pool.size(0)))
        n_idx = rng.sample(range(n_pool.size(0)), min(10, n_pool.size(0)))
        return e_pool[e_idx].mean(dim=0) - n_pool[n_idx].mean(dim=0)
    else:
        raise ValueError(f"Unknown method: {method}")


@torch.no_grad()
def predict_cmet_exp_vanilla(ED_neu: torch.Tensor, e2v: torch.Tensor, conn, T_win: int, device):
    """Exact vanilla C-MET inference loop (from inference.py lines 228-238)."""
    src_len = ED_neu.size(0)
    # Pad to multiple of T_win (avoid dropping last frames)
    pad = (T_win - (src_len % T_win)) % T_win
    if pad > 0:
        ED_neu_pad = torch.cat([ED_neu, ED_neu[-1:].repeat(pad, 1)], dim=0)
    else:
        ED_neu_pad = ED_neu
    ED_neu_b = ED_neu_pad.unsqueeze(0).to(device)  # (1, L, 10)
    e2v_b = e2v.view(1, 1, -1).to(device)
    ED_ref_T = torch.zeros((1, T_win, ED_neu.size(1)), device=device)
    preds = []
    for i in range(0, ED_neu_b.size(1), T_win):
        ED_neu_T = ED_neu_b[:, i:i + T_win, :]
        pred_dir, _ = conn(ED_ref_T, e2v_b, ED_neu_T)
        pred_exp = ED_neu_T.squeeze(0) + pred_dir
        ED_ref_T = pred_dir.unsqueeze(0)
        preds.append(pred_exp)
    return torch.cat(preds, dim=0)[:src_len]  # (src_len, 10)


@torch.no_grad()
def render_video_edtalk(gen, audio2lip, src_mp4, src_wav, exp_seq, device):
    """Render 256x256 video frames (list of RGB uint8) using EDTalk Generator + Audio2Lip."""
    src_vid, fps = vid_preprocessing(src_mp4)  # (1, T_vid, 3, 256, 256)
    src_vid = src_vid.to(device)
    img_source = src_vid[:, 0, :, :, :]  # frame 0 as identity source

    audio, audio_bs, audio_T = audio_preprocessing(src_wav, device=str(device))
    lip_vid_target = audio2lip(audio, audio_bs, audio_T)[0]
    lip_vid_target = conv_feat(lip_vid_target, k_size=3, sigma=1).to(device)

    T_pose = src_vid.size(1)
    T_lip = lip_vid_target.size(0)
    T_exp = exp_seq.size(0)
    T_out = min(T_lip, T_pose)

    out_frames = []
    vid_recon = []
    for i in range(T_out):
        lip_i = lip_vid_target[i:i + 1]
        pose_i = src_vid[:, min(i, T_pose - 1), :, :, :]
        exp_i = exp_seq[min(i, T_exp - 1):min(i, T_exp - 1) + 1].to(device)
        img_recon = gen.test_EDTalk_AV_use_exp_weight(img_source, lip_i, pose_i, exp_i, h_start=None)
        vid_recon.append(img_recon.unsqueeze(2))
        frame_np = ((img_recon[0].clamp(-1, 1) + 1.0) * 127.5).permute(1, 2, 0).cpu().numpy().astype(np.uint8)
        out_frames.append(frame_np)

    vid_tensor = torch.cat(vid_recon, dim=2)  # (1, 3, T, 256, 256)
    return out_frames, vid_tensor, float(fps)


def save_mp4_with_audio(vid_tensor, wav_path, out_mp4, fps=25.0):
    os.makedirs(os.path.dirname(out_mp4), exist_ok=True)
    tmp = out_mp4.replace(".mp4", "_tmp.mp4")
    save_video(vid_tensor, tmp, fps)
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-i", wav_path, "-vcodec", "copy", "-c:a", "aac", "-shortest", out_mp4],
        check=True,
    )
    if os.path.exists(tmp):
        os.remove(tmp)


def run_gt_check(df, device, inner_crops=(1.0, 0.85, 0.75)):
    """Verify Emotion-FAN accuracy on Ground Truth CREMA-D videos."""
    fan_model, fan_tfm = load_emotion_fan(device)
    print(f"Checking Emotion-FAN_CREMA_D on {len(df)} GT videos for inner_crops={inner_crops}...")
    gt_frames_cache = {}
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Loading GT frames"):
        gt_id = os.path.basename(row["gt_video_path"]).replace(".mp4", "")
        if gt_id not in gt_frames_cache:
            gt_frames_cache[gt_id] = read_mp4_rgb_frames(os.path.join(CREMA_FPS25, f"{gt_id}.mp4"))

    results = {}
    for crop in inner_crops:
        correct_by_emo = {e: 0 for e in ["ANG", "DIS", "FEA", "HAP", "SAD"]}
        total_by_emo = {e: 0 for e in ["ANG", "DIS", "FEA", "HAP", "SAD"]}
        for _, row in df.iterrows():
            gt_id = os.path.basename(row["gt_video_path"]).replace(".mp4", "")
            gt_emo = row["gt_emotion"].strip()
            pred_emo, _ = predict_emotion_frames(gt_frames_cache[gt_id], fan_model, fan_tfm, device, inner_crop=crop)
            total_by_emo[gt_emo] += 1
            if pred_emo == gt_emo:
                correct_by_emo[gt_emo] += 1
        overall = sum(correct_by_emo.values()) / sum(total_by_emo.values()) * 100.0
        per_emo = {e: round(correct_by_emo[e] / max(1, total_by_emo[e]) * 100.0, 2) for e in total_by_emo}
        results[str(crop)] = {"overall": round(overall, 2), "per_emotion": per_emo}
        print(f"  GT Acc_emo (crop={crop:.2f}): Overall={overall:.2f}% | {per_emo}")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default=os.path.join(CMET_ROOT, "dataset/CREMA_D/dev300.csv"))
    parser.add_argument("--method", type=str, required=True,
                        choices=["gt_check", "edtalk_neu", "cmet_1shot", "cmet_1shot_paired", "cmet_10shot", "cmet_mead10"])
    parser.add_argument("--save_videos", action="store_true")
    parser.add_argument("--inner_crop", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_rows", type=int, default=0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(args.csv)
    if args.max_rows > 0:
        df = df.iloc[:args.max_rows].copy()

    os.makedirs(OUT_ROOT, exist_ok=True)

    if args.method == "gt_check":
        res = run_gt_check(df, device)
        with open(os.path.join(OUT_ROOT, "gt_check_dev300.json"), "w") as f:
            json.dump(res, f, indent=2)
        return

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print(f"=== Running method: {args.method} on {len(df)} rows (inner_crop={args.inner_crop}) ===")
    cremad_e2v = torch.load(os.path.join(CACHE_DIR, "cremad_e2v.pt"), map_location="cpu")
    repo_e2v = torch.load(os.path.join(CACHE_DIR, "repo_e2v.pt"), map_location="cpu")
    edtalk_cache = torch.load(os.path.join(CACHE_DIR, "cremad_edtalk_2069.pt"), map_location="cpu")

    audio2lip, gen, conn, T_win = load_cmet_models(device)
    fan_model, fan_tfm = load_emotion_fan(device)
    inception = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(device).eval()

    run_dir = os.path.join(OUT_ROOT, args.method)
    vid_dir = os.path.join(run_dir, "videos")
    os.makedirs(run_dir, exist_ok=True)
    if args.save_videos:
        os.makedirs(vid_dir, exist_ok=True)

    # Cache GT inception features once across runs
    gt_inc_cache_path = os.path.join(CACHE_DIR, f"gt_inception_{os.path.basename(args.csv).replace('.csv', '')}.npz")
    if os.path.exists(gt_inc_cache_path):
        gt_inc_dict = dict(np.load(gt_inc_cache_path))
    else:
        gt_inc_dict = {}
        unique_gts = sorted(set(df["gt_video_path"].apply(lambda x: os.path.basename(x).replace(".mp4", ""))))
        for gt_id in tqdm(unique_gts, desc="Caching GT InceptionV3 feats"):
            gt_frames = read_mp4_rgb_frames(os.path.join(CREMA_FPS25, f"{gt_id}.mp4"))
            # Sample up to 16 frames per video for fast & consistent dataset FID
            step = max(1, len(gt_frames) // 16)
            gt_inc_dict[gt_id] = extract_inception_feats(gt_frames[::step][:16], inception, device)
        np.savez_compressed(gt_inc_cache_path, **gt_inc_dict)
        print(f"Saved GT InceptionV3 cache -> {gt_inc_cache_path}")

    all_gen_inc = []
    all_gt_inc = []
    correct_by_emo = {e: 0 for e in ["ANG", "DIS", "FEA", "HAP", "SAD"]}
    total_by_emo = {e: 0 for e in ["ANG", "DIS", "FEA", "HAP", "SAD"]}
    pred_counts = {e: 0 for e in ["ANG", "DIS", "FEA", "HAP", "SAD"]}
    jitters_acc, jitters_vel = [], []
    exp_norms = []
    row_records = []

    t0 = time.time()
    for idx, row in tqdm(df.iterrows(), total=len(df), desc=f"Eval {args.method}"):
        src_id = os.path.basename(row["source_video_path"]).replace(".mp4", "")
        gt_id = os.path.basename(row["gt_video_path"]).replace(".mp4", "")
        gt_emo = row["gt_emotion"].strip()
        src_mp4 = os.path.join(CREMA_FPS25, f"{src_id}.mp4")
        src_wav = os.path.join(CREMA_WAV, f"{src_id}.wav")

        ED_neu = edtalk_cache["clips"][src_id]["exp"].float()  # (T, 10)
        if args.method == "edtalk_neu":
            exp_seq = ED_neu
        else:
            e2v = get_semantic_e2v(args.method, gt_emo, src_id, gt_id, cremad_e2v, repo_e2v, rng)
            exp_seq = predict_cmet_exp_vanilla(ED_neu, e2v, conn, T_win, device).cpu()

        j_acc, j_vel = compute_temporal_jitter(exp_seq)
        jitters_acc.append(j_acc)
        jitters_vel.append(j_vel)
        exp_norms.append(float(exp_seq.norm(dim=-1).mean().item()))

        gen_frames, vid_tensor, fps = render_video_edtalk(gen, audio2lip, src_mp4, src_wav, exp_seq, device)
        pred_emo, pred_conf = predict_emotion_frames(gen_frames, fan_model, fan_tfm, device, inner_crop=args.inner_crop)

        total_by_emo[gt_emo] += 1
        pred_counts[pred_emo] += 1
        is_correct = int(pred_emo == gt_emo)
        correct_by_emo[gt_emo] += is_correct

        step = max(1, len(gen_frames) // 16)
        gen_inc = extract_inception_feats(gen_frames[::step][:16], inception, device)
        all_gen_inc.append(gen_inc)
        all_gt_inc.append(gt_inc_dict[gt_id])

        out_mp4 = ""
        if args.save_videos:
            out_mp4 = os.path.join(vid_dir, f"{idx:04d}_{src_id}_to_{gt_emo}.mp4")
            save_mp4_with_audio(vid_tensor, src_wav, out_mp4, fps=fps)

        row_records.append({
            "idx": idx,
            "src_id": src_id,
            "gt_id": gt_id,
            "gt_emotion": gt_emo,
            "pred_emotion": pred_emo,
            "pred_conf": round(pred_conf, 4),
            "correct": is_correct,
            "jitter_acc": round(j_acc, 4),
            "exp_norm": round(exp_norms[-1], 4),
            "video_path": out_mp4,
        })

    elapsed = time.time() - t0
    gen_inc_mat = np.concatenate(all_gen_inc, axis=0)
    gt_inc_mat = np.concatenate(all_gt_inc, axis=0)
    fid_score = compute_fid_from_feats(gen_inc_mat, gt_inc_mat)

    overall_acc = sum(correct_by_emo.values()) / max(1, sum(total_by_emo.values())) * 100.0
    per_emo_acc = {e: round(correct_by_emo[e] / max(1, total_by_emo[e]) * 100.0, 2) for e in total_by_emo}

    summary = {
        "method": args.method,
        "num_samples": len(df),
        "inner_crop": args.inner_crop,
        "Acc_emo_overall": round(overall_acc, 2),
        "Acc_emo_per_class": per_emo_acc,
        "pred_distribution": pred_counts,
        "FID": round(fid_score, 3),
        "Temporal_Jitter_Acc": round(float(np.mean(jitters_acc)), 4),
        "Temporal_Vel_Std": round(float(np.mean(jitters_vel)), 4),
        "Mean_Exp_Norm": round(float(np.mean(exp_norms)), 4),
        "elapsed_sec": round(elapsed, 1),
    }

    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    pd.DataFrame(row_records).to_csv(os.path.join(run_dir, "details.csv"), index=False)

    print("\n================ SUMMARY ================")
    print(json.dumps(summary, indent=2))
    print("=========================================")


if __name__ == "__main__":
    main()
