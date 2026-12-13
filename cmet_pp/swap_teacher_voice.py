"""
One-Command Teacher Voice Swapper for 《2026年全国多模态学习统一考试 · 听力部分》.

When you return with a 10-20s reference clip from a consenting speaker (e.g. assets_custom/voices/teacher.wav),
run this single command to clone their voice into the 4 Gaokao Listening exam prompts (`exam_intro`,
`exam_q1_prompt`, `exam_q2_prompt`, `exam_q3_prompt`), re-mix the classic piano/bell chime, and re-render
the 4 exam videos directly into `cmetpp_keynote/assets/video/`!

Usage:
  # Option A: Zero-shot voice cloning via F5-TTS (install once: pip install f5-tts)
  python cmet_pp/swap_teacher_voice.py \
      --teacher_wav assets_custom/voices/teacher.wav \
      --teacher_text "这里填你截取的老师那10秒原声里说的一句话文字"

  # Option B: Direct pre-recorded / externally cloned WAV override directory
  python cmet_pp/swap_teacher_voice.py --override_dir assets_custom/voices/exam_overrides/
"""

import os
from pathlib import Path
import sys
import json
import shutil
import argparse
import subprocess
import numpy as np
import soundfile as sf

PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, os.path.join(PROJECT_ROOT, "cmet_pp"))
from build_show_audios import make_gaokao_chime, MANIFEST_PATH, OUT_DIR as AUDIO_DIR, SR

TARGET_KEYS = ["exam_intro", "exam_q1_prompt", "exam_q2_prompt", "exam_q3_prompt"]


def mix_chime_and_normalize(raw_wav: str, out_wav: str, chime_kind: str = None):
    norm_tmp = out_wav.replace(".wav", "_normtmp.wav")
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", raw_wav,
        "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
        "-ar", str(SR), "-ac", "1", norm_tmp,
    ], check=True)
    data, _ = sf.read(norm_tmp, dtype="float32")
    os.remove(norm_tmp)
    if chime_kind:
        data = np.concatenate([make_gaokao_chime(chime_kind), data])
    peak = float(np.max(np.abs(data))) if len(data) else 1.0
    if peak > 0.92:
        data = data * (0.92 / peak)
    sf.write(out_wav, data, SR)
    return round(len(data) / SR, 2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher_wav", type=str, default="", help="10-20s reference audio from a consenting speaker")
    parser.add_argument("--teacher_text", type=str, default="", help="Exact transcript of --teacher_wav")
    parser.add_argument("--override_dir", type=str, default="", help="Optional folder containing {key}.wav files")
    parser.add_argument("--skip_render", action="store_true", help="Only update WAVs, skip video re-render")
    args = parser.parse_args()

    scripts = json.load(open(MANIFEST_PATH, "r", encoding="utf-8"))

    if args.override_dir:
        print(f"Applying direct WAV overrides from {args.override_dir}...")
        for key in TARGET_KEYS:
            cand = os.path.join(args.override_dir, f"{key}.wav")
            if os.path.exists(cand):
                out_wav = os.path.join(AUDIO_DIR, f"{key}.wav")
                dur = mix_chime_and_normalize(cand, out_wav, scripts[key].get("chime"))
                scripts[key]["duration_sec"] = dur
                print(f"  [Override OK] {key} -> {dur}s")
    elif args.teacher_wav:
        if not os.path.exists(args.teacher_wav):
            raise FileNotFoundError(args.teacher_wav)
        print(f"Cloning professor voice from {args.teacher_wav} using F5-TTS...")
        f5_cli = os.environ.get("F5_TTS_CLI", "f5-tts_infer-cli")
        for key in TARGET_KEYS:
            raw_out = os.path.join(AUDIO_DIR, f"{key}_cloned_raw.wav")
            subprocess.run([
                f5_cli,
                "--model", "F5TTS_v1_Base",
                "--ref_audio", args.teacher_wav,
                "--ref_text", args.teacher_text,
                "--gen_text", scripts[key]["text"],
                "--output_dir", AUDIO_DIR,
                "--output_file", f"{key}_cloned_raw.wav",
            ], check=True)
            out_wav = os.path.join(AUDIO_DIR, f"{key}.wav")
            dur = mix_chime_and_normalize(raw_out, out_wav, scripts[key].get("chime"))
            if os.path.exists(raw_out):
                os.remove(raw_out)
            scripts[key]["duration_sec"] = dur
            print(f"  [Cloned OK] {key} -> {dur}s")
    else:
        print("Provide either --teacher_wav or --override_dir. No changes made.")
        return

    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(scripts, f, indent=2, ensure_ascii=False)

    if not args.skip_render:
        # Remove old driving MP4s for the 4 updated exam prompts so they re-render with exact new lip-sync!
        drv_dir = os.path.join(PROJECT_ROOT, "assets_custom/canonical_driving")
        for key in TARGET_KEYS:
            p = os.path.join(drv_dir, f"{key}_driving.mp4")
            if os.path.exists(p):
                os.remove(p)
        print("\nRe-rendering C-MET++ canonical driving videos + LivePortrait 512px outputs for the 4 exam prompts...")
        for env, script in (
            ("C_MET", "render_canonical_driving.py"),
            ("liveportrait", "run_liveportrait_batch.py"),
            ("C_MET", "build_keynote_data.py"),
        ):
            subprocess.run(
                ["conda", "run", "-n", env, "python", os.path.join("cmet_pp", script)],
                cwd=PROJECT_ROOT, check=True,
            )
        shutil.make_archive(
            os.path.join(PROJECT_ROOT, "cmetpp_keynote_offline"), "zip",
            root_dir=PROJECT_ROOT, base_dir="cmetpp_keynote",
        )
        print("\nDone! Teacher voice is now live inside cmetpp_keynote/assets/video/ AND cmetpp_keynote_offline.zip!")


if __name__ == "__main__":
    main()
