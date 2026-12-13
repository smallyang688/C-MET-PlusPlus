import os
from pathlib import Path
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
import cv2
import numpy as np
import pandas as pd
import face_alignment
from tqdm import tqdm

PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
CMET_ROOT = os.path.join(PROJECT_ROOT, "C-MET")
CREMA_DIR = os.path.join(CMET_ROOT, "dataset/CREMA_D")
RAW_VID_DIR = os.path.join(CREMA_DIR, "raw/VideoFlash")
RAW_WAV_DIR = os.path.join(CREMA_DIR, "raw/AudioWAV")
OUT_FPS25_DIR = os.path.join(CREMA_DIR, "FPS25")
TEST_CSV = os.path.join(CREMA_DIR, "test.csv")
DEV300_CSV = os.path.join(CREMA_DIR, "dev300.csv")


def get_tube_bbox(flv_path: str, fa, n_samples: int = 8, increase_area: float = 0.1):
    cap = cv2.VideoCapture(flv_path)
    if not cap.isOpened():
        return None
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        return None

    h, w = frames[0].shape[:2]
    idxs = np.linspace(0, len(frames) - 1, min(n_samples, len(frames)), dtype=int)
    tube = None
    for idx in idxs:
        bboxes = fa.face_detector.detect_from_image(frames[idx])
        if bboxes is None or len(bboxes) == 0:
            continue
        # pick highest-confidence / largest face
        best = max(bboxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))[:4]
        if tube is None:
            tube = [best[0], best[1], best[2], best[3]]
        else:
            tube[0] = min(tube[0], best[0])
            tube[1] = min(tube[1], best[1])
            tube[2] = max(tube[2], best[2])
            tube[3] = max(tube[3], best[3])

    if tube is None:
        # fallback center square crop
        side = min(h, w)
        left = (w - side) // 2
        top = (h - side) // 2
        return left, top, side, side

    left, top, right, bot = tube
    bw, bh = max(1.0, right - left), max(1.0, bot - top)
    w_inc = max(increase_area, ((1.0 + 2.0 * increase_area) * bh - bw) / (2.0 * bw))
    h_inc = max(increase_area, ((1.0 + 2.0 * increase_area) * bw - bh) / (2.0 * bh))
    left = max(0, int(left - w_inc * bw))
    top = max(0, int(top - h_inc * bh))
    right = min(w, int(right + w_inc * bw))
    bot = min(h, int(bot + h_inc * bh))
    cw, ch = max(2, right - left), max(2, bot - top)
    # ensure even dimensions for libx264
    cw -= cw % 2
    ch -= ch % 2
    return left, top, cw, ch


def run_ffmpeg(job):
    clip_id, flv_path, wav_path, out_mp4, crop_box = job
    left, top, cw, ch = crop_box
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", flv_path,
        "-i", wav_path,
        "-map", "0:v:0", "-map", "1:a:0",
        "-vf", f"crop={cw}:{ch}:{left}:{top},scale=256:256",
        "-r", "25",
        "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-ar", "16000", "-ac", "1",
        "-shortest",
        out_mp4,
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if res.returncode != 0:
        return clip_id, res.stderr.decode("utf-8", errors="ignore")
    return clip_id, None


def create_dev300(df: pd.DataFrame):
    parts = []
    for emo in ["ANG", "DIS", "FEA", "HAP", "SAD"]:
        sub = df[df["gt_emotion"] == emo]
        parts.append(sub.sample(n=min(60, len(sub)), random_state=42))
    dev_df = pd.concat(parts, ignore_index=True)
    dev_df = dev_df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    dev_df.to_csv(DEV300_CSV, index=False)
    print(f"Saved stratified dev300.csv ({len(dev_df)} rows) -> {DEV300_CSV}")
    print(dev_df["gt_emotion"].value_counts().to_dict())


def main():
    os.makedirs(OUT_FPS25_DIR, exist_ok=True)
    df = pd.read_csv(TEST_CSV)
    create_dev300(df)

    src_ids = set(df["source_video_path"].apply(lambda x: os.path.basename(x).replace(".mp4", "")))
    gt_ids = set(df["gt_video_path"].apply(lambda x: os.path.basename(x).replace(".mp4", "")))
    all_ids = sorted(src_ids | gt_ids)

    todo = []
    for cid in all_ids:
        out_mp4 = os.path.join(OUT_FPS25_DIR, f"{cid}.mp4")
        if os.path.exists(out_mp4) and os.path.getsize(out_mp4) > 5000:
            continue
        todo.append(cid)

    print(f"Total unique clips in test.csv: {len(all_ids)}, to process: {len(todo)}")
    if not todo:
        print("All clips already preprocessed!")
        return

    print("Loading SFD face detector on CUDA...")
    fa = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D, flip_input=False, device="cuda")

    jobs = []
    failed_detect = []
    for cid in tqdm(todo, desc="Detecting face crops"):
        flv_path = os.path.join(RAW_VID_DIR, f"{cid}.flv")
        wav_path = os.path.join(RAW_WAV_DIR, f"{cid}.wav")
        out_mp4 = os.path.join(OUT_FPS25_DIR, f"{cid}.mp4")
        box = get_tube_bbox(flv_path, fa)
        if box is None:
            failed_detect.append(cid)
            continue
        jobs.append((cid, flv_path, wav_path, out_mp4, box))

    print(f"Face detection done. Jobs: {len(jobs)}, failed detect: {len(failed_detect)}")

    errors = []
    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(run_ffmpeg, j) for j in jobs]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="Cropping & encoding 25fps MP4"):
            cid, err = fut.result()
            if err is not None:
                errors.append((cid, err))

    print(f"Done! Encoded: {len(jobs) - len(errors)}, errors: {len(errors)}")
    if errors:
        print("Sample errors:", errors[:5])


if __name__ == "__main__":
    main()
