"""
Stage 2 (liveportrait env): Retarget the 5 new Doubao C-MET++ canonical driving videos
to crisp 512x512 LivePortrait outputs, compose the Grand Payoff Side-by-Side comparison video,
copy all new media into cmetpp_keynote/assets/{video,audio}/ with JPG posters, and export QC grid!
"""

import os
from pathlib import Path
import sys
import shutil
import subprocess
import cv2
import numpy as np

PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
LP_ROOT = os.path.join(PROJECT_ROOT, "LivePortrait")
sys.path.insert(0, LP_ROOT)

from src.config.argument_config import ArgumentConfig
from src.config.inference_config import InferenceConfig
from src.config.crop_config import CropConfig
from src.live_portrait_pipeline import LivePortraitPipeline

DRV_DIR = os.path.join(PROJECT_ROOT, "assets_custom/canonical_driving")
DEMO_DIR = os.path.join(PROJECT_ROOT, "assets_custom/demos_v2")
SHOW_AUDIO = os.path.join(PROJECT_ROOT, "assets_custom/show_audio")
VOICES_DIR = os.path.join(PROJECT_ROOT, "assets_custom/voices")
DOUBAO_IMG = os.path.join(PROJECT_ROOT, "assets_custom/avatars_512/doubao.png")
KEYNOTE_VID = os.path.join(PROJECT_ROOT, "cmetpp_keynote/assets/video")
KEYNOTE_AUD = os.path.join(PROJECT_ROOT, "cmetpp_keynote/assets/audio")


def partial_fields(target_class, kwargs):
    return target_class(**{k: v for k, v in kwargs.items() if hasattr(target_class, k)})


def make_poster(mp4_path: str, poster_path: str, sec: float = 1.2):
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error", "-ss", f"{sec:.2f}", "-i", mp4_path,
        "-frames:v", "1", "-q:v", "3", poster_path,
    ], check=True)


def compose_side_by_side(left_mp4: str, right_mp4: str, audio_wav: str, out_mp4: str):
    """Frame-synced 1024x512 side-by-side comparison with crisp top-bar pills."""
    cap_l = cv2.VideoCapture(left_mp4)
    cap_r = cv2.VideoCapture(right_mp4)
    fps = cap_r.get(cv2.CAP_PROP_FPS) or 25.0
    n_l = int(cap_l.get(cv2.CAP_PROP_FRAME_COUNT))
    n_r = int(cap_r.get(cv2.CAP_PROP_FRAME_COUNT))
    n_frames = min(n_l, n_r)

    tmp_raw = out_mp4.replace(".mp4", "_sbs_raw.mp4")
    writer = cv2.VideoWriter(tmp_raw, cv2.VideoWriter_fourcc(*"mp4v"), fps, (1024, 512))

    def draw_pill(img, text, bg_bgr):
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.56
        thick = 2
        (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
        x0, y0 = 14, 14
        overlay = img.copy()
        cv2.rectangle(overlay, (x0, y0), (x0 + tw + 22, y0 + th + 16), bg_bgr, -1)
        cv2.addWeighted(overlay, 0.84, img, 0.16, 0, img)
        cv2.putText(img, text, (x0 + 11, y0 + th + 7), font, scale, (255, 255, 255), thick, cv2.LINE_AA)

    for _ in range(n_frames):
        ok_l, fl = cap_l.read()
        ok_r, fr = cap_r.read()
        if not ok_l or not ok_r:
            break
        fl = cv2.resize(fl, (512, 512), interpolation=cv2.INTER_AREA)
        fr = cv2.resize(fr, (512, 512), interpolation=cv2.INTER_AREA)
        draw_pill(fl, "Vanilla C-MET (1-Shot Raw EDTalk)", (48, 52, 198))
        draw_pill(fr, "C-MET++ (ESP 1-Shot + B1/B3 + LP512)", (130, 82, 22))
        canvas = np.concatenate([fl, fr], axis=1)
        cv2.line(canvas, (512, 0), (512, 512), (215, 215, 215), 2)
        writer.write(canvas)

    cap_l.release()
    cap_r.release()
    writer.release()

    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error", "-i", tmp_raw, "-i", audio_wav,
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "fast",
        "-movflags", "+faststart", "-c:a", "aac", "-b:a", "192k", "-shortest", out_mp4,
    ], check=True)
    os.remove(tmp_raw)
    print(f"  [SBS OK] {out_mp4} ({n_frames} frames)")


def main():
    os.makedirs(DEMO_DIR, exist_ok=True)
    os.makedirs(KEYNOTE_VID, exist_ok=True)
    os.makedirs(KEYNOTE_AUD, exist_ok=True)
    tmp_lp_out = os.path.join(DEMO_DIR, "_lp_tmp")
    os.makedirs(tmp_lp_out, exist_ok=True)

    # Golden Doubao LivePortrait settings (pure white bg, zero border line, vivid expressions)
    args = ArgumentConfig(
        source=DOUBAO_IMG,
        driving=os.path.join(DRV_DIR, "demo_justin1shot_doubao_cmetpp_driving.mp4"),
        output_dir=tmp_lp_out,
        flag_relative_motion=True,
        flag_pasteback=True,
        flag_do_crop=True,
        flag_stitching=True,
        flag_do_rot=False,
        driving_option="expression-friendly",
        driving_multiplier=1.25,
    )
    inf_cfg = partial_fields(InferenceConfig, args.__dict__)
    crop_cfg = partial_fields(CropConfig, args.__dict__)
    lp = LivePortraitPipeline(inference_cfg=inf_cfg, crop_cfg=crop_cfg)

    jobs = [
        ("demo_justin1shot_doubao_cmetpp", os.path.join(SHOW_AUDIO, "doubao_manji_neutral.wav")),
        ("slerp_doubao_charisma_happy",    os.path.join(SHOW_AUDIO, "doubao_slerp_eval.wav")),
        ("slerp_doubao_justin_1shot",      os.path.join(SHOW_AUDIO, "doubao_slerp_eval.wav")),
        ("slerp_doubao_sarcastic",         os.path.join(SHOW_AUDIO, "doubao_slerp_eval.wav")),
        ("slerp_doubao_empathy_happy",     os.path.join(SHOW_AUDIO, "doubao_slerp_eval.wav")),
    ]

    for key, wav_p in jobs:
        drv_p = os.path.join(DRV_DIR, f"{key}_driving.mp4")
        print(f"\n[LP 512px] Retargeting {key}...")
        lp_args = ArgumentConfig(
            source=DOUBAO_IMG,
            driving=drv_p,
            output_dir=tmp_lp_out,
            flag_relative_motion=True,
            flag_pasteback=True,
            flag_do_crop=True,
            flag_stitching=True,
            flag_do_rot=False,
            driving_option="expression-friendly",
            driving_multiplier=1.25,
        )
        wfp, _ = lp.execute(lp_args)
        out_mp4 = os.path.join(DEMO_DIR, f"{key}.mp4")
        # Strip Frame 0 (neutral anchor) and mux clean 24kHz audio!
        subprocess.run([
            "ffmpeg", "-y", "-loglevel", "error", "-i", wfp, "-i", wav_p,
            "-vf", "select='gte(n,1)',setpts=PTS-STARTPTS",
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "fast",
            "-movflags", "+faststart", "-c:a", "aac", "-b:a", "192k", "-shortest", out_mp4,
        ], check=True)
        print(f"  [OK] {out_mp4}")

    # Compose Grand Payoff Side-by-Side video
    compose_side_by_side(
        os.path.join(DEMO_DIR, "demo_justin1shot_doubao_vanilla_fail.mp4"),
        os.path.join(DEMO_DIR, "demo_justin1shot_doubao_cmetpp.mp4"),
        os.path.join(SHOW_AUDIO, "doubao_manji_neutral.wav"),
        os.path.join(DEMO_DIR, "compare_justin1shot_doubao_sidebyside.mp4"),
    )

    # Copy all new demos + audio into cmetpp_keynote/assets/ and build posters!
    deploy_mp4s = [
        "act0_right_doubao.mp4",
        "act0_wrong_nailong.mp4",
        "demo_justin1shot_doubao_vanilla_fail.mp4",
        "demo_justin1shot_doubao_cmetpp.mp4",
        "compare_justin1shot_doubao_sidebyside.mp4",
        "slerp_doubao_charisma_happy.mp4",
        "slerp_doubao_justin_1shot.mp4",
        "slerp_doubao_sarcastic.mp4",
        "slerp_doubao_empathy_happy.mp4",
    ]
    for fn in deploy_mp4s:
        src = os.path.join(DEMO_DIR, fn)
        dst = os.path.join(KEYNOTE_VID, fn)
        shutil.copy2(src, dst)
        poster = dst.replace(".mp4", "_poster.jpg")
        make_poster(dst, poster, sec=1.5)

    # Copy audio assets for inline Keynote playback!
    shutil.copy2(os.path.join(SHOW_AUDIO, "act0_exam_teacher_cosyvoice2.wav"), os.path.join(KEYNOTE_AUD, "act0_exam_teacher_cosyvoice2.wav"))
    shutil.copy2(os.path.join(VOICES_DIR, "justin_duile_1shot.wav"), os.path.join(KEYNOTE_AUD, "justin_duile_1shot.wav"))

    # Build Visual QC Contact Sheet (middle frame of every new demo!)
    tiles = []
    for fn in deploy_mp4s:
        p = os.path.join(KEYNOTE_VID, fn)
        cap = cv2.VideoCapture(p)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, n // 2))
        ok, fr = cap.read()
        cap.release()
        if not ok:
            continue
        if fr.shape[1] > fr.shape[0]:
            fr = cv2.resize(fr, (512, 256))
            pad = np.full((512, 512, 3), 245, dtype=np.uint8)
            pad[128:384, :, :] = fr
            fr = pad
        else:
            fr = cv2.resize(fr, (512, 512))
        cv2.rectangle(fr, (0, 0), (512, 32), (24, 24, 28), -1)
        cv2.putText(fr, fn.replace(".mp4", ""), (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(fr)

    rows = []
    for i in range(0, len(tiles), 3):
        chunk = tiles[i:i + 3]
        while len(chunk) < 3:
            chunk.append(np.full((512, 512, 3), 240, dtype=np.uint8))
        rows.append(np.concatenate(chunk, axis=1))
    grid = np.concatenate(rows, axis=0)
    qc_path = os.path.join(PROJECT_ROOT, "qc_all_new_demos.png")
    cv2.imwrite(qc_path, grid)
    print(f"\nSaved visual QC sheet -> {qc_path} ({grid.shape})")

    # Cleanup temp folder
    shutil.rmtree(tmp_lp_out, ignore_errors=True)
    print("Stage 2 complete!")


if __name__ == "__main__":
    main()
