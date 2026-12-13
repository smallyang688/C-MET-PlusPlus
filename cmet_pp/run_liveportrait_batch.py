"""
Step 4B: Run Backend-Decoupled LivePortrait (512x512 3D Implicit Keypoints) driven by
C-MET++ Neutral-Anchor Canonical Driving Videos!

1. Empirically probes LivePortrait Human face/landmark detection on ALL 6 characters
   (trump, justin_sun, doubao, nailong, naiwa, naidan) — recording exact failure boundary!
2. Renders ALL Tier 1 & Tier 2 (trump, justin_sun, doubao) showcase + Classroom Quiz videos
   with crisp 512x512 identity preservation (`flag_pasteback=True`), strips Frame 0 neutral anchor,
   and muxes the exact LUFS-normalized audio track!
3. Also renders empirical LivePortrait outputs on any Tier 3 mascot if detector triggers (for honest audit!).
"""

import os
from pathlib import Path
import sys
import json
import time
import shutil
import subprocess
import traceback

PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
LP_ROOT = os.path.join(PROJECT_ROOT, "LivePortrait")
sys.path.insert(0, LP_ROOT)
os.chdir(LP_ROOT)

from src.config.argument_config import ArgumentConfig
from src.config.inference_config import InferenceConfig
from src.config.crop_config import CropConfig
from src.live_portrait_pipeline import LivePortraitPipeline
def partial_fields(target_class, kwargs):
    return target_class(**{k: v for k, v in kwargs.items() if hasattr(target_class, k)})

AV_DIR = os.path.join(PROJECT_ROOT, "assets_custom/avatars_512")
MANIFEST_PATH = os.path.join(PROJECT_ROOT, "assets_custom/show_scripts.json")
DRIVING_DIR = os.path.join(PROJECT_ROOT, "assets_custom/canonical_driving")
OUT_VID_DIR = os.path.join(PROJECT_ROOT, "cmetpp_keynote/assets/video")
TMP_OUT_DIR = os.path.join(PROJECT_ROOT, "assets_custom/lp_tmp")
AUDIT_JSON = os.path.join(PROJECT_ROOT, "cmet_pp/runs/cross_domain_audit/liveportrait_probe.json")


def trim_anchor_and_mux(lp_mp4: str, wav_path: str, final_mp4: str):
    """Strip Frame 0 (neutral anchor) and mux exact audio into browser-ready H.264 + AAC."""
    os.makedirs(os.path.dirname(final_mp4), exist_ok=True)
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", lp_mp4, "-i", wav_path,
        "-vf", "select=gte(n\\,1),setpts=PTS-STARTPTS,scale=512:512:flags=lanczos",
        "-r", "25",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "fast",
        "-movflags", "+faststart",
        "-c:a", "aac", "-b:a", "128k",
        "-map", "0:v:0", "-map", "1:a:0",
        "-shortest", final_mp4,
    ], check=True)


def main():
    os.makedirs(OUT_VID_DIR, exist_ok=True)
    os.makedirs(TMP_OUT_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(AUDIT_JSON), exist_ok=True)

    scripts = json.load(open(MANIFEST_PATH, "r", encoding="utf-8"))

    # Initialize LivePortrait pipeline ONCE!
    base_args = ArgumentConfig(
        output_dir=TMP_OUT_DIR,
        flag_relative_motion=True,
        flag_pasteback=True,
        flag_do_crop=True,
        flag_crop_driving_video=False,
        flag_stitching=True,
        driving_multiplier=1.18,
    )
    inf_cfg = partial_fields(InferenceConfig, base_args.__dict__)
    crop_cfg = partial_fields(CropConfig, base_args.__dict__)
    pipe = LivePortraitPipeline(inference_cfg=inf_cfg, crop_cfg=crop_cfg)

    probe_log = {}

    # 1. Process all LivePortrait targets (trump, justin_sun, doubao) + 3 mascot empirical probes!
    for key, cfg in scripts.items():
        char_key = cfg["character"]
        wav_path = os.path.join(PROJECT_ROOT, cfg["wav_path"])
        driving_mp4 = os.path.join(DRIVING_DIR, f"{key}_driving.mp4")
        if not os.path.exists(driving_mp4):
            continue

        av_path = os.path.join(AV_DIR, f"{char_key}.png")
        is_mascot_probe = char_key in ("nailong", "naiwa", "naidan")
        final_mp4 = (
            os.path.join(PROJECT_ROOT, "cmet_pp/runs/cross_domain_audit", f"lp_probe_{char_key}.mp4")
            if is_mascot_probe
            else os.path.join(OUT_VID_DIR, f"{key}.mp4")
        )

        # Tune multiplier slightly higher for strong emotions, calmer for neutral/charismatic
        emo = cfg["emotion"]
        mult = 1.25 if emo in ("angry", "happy", "sarcastic", "sad", "mix_sarcastic_surprised") else 1.12
        # For Justin Sun (slightly zoomed out with gesturing hand), ensure scale is natural
        pipe.live_portrait_wrapper.inference_cfg.driving_multiplier = mult

        run_args = ArgumentConfig(
            source=av_path,
            driving=driving_mp4,
            output_dir=TMP_OUT_DIR,
            flag_relative_motion=True,
            flag_pasteback=True,
            flag_do_crop=True,
            flag_crop_driving_video=False,
            flag_stitching=True,
            driving_multiplier=mult,
        )

        t0 = time.time()
        try:
            wfp, wfp_concat = pipe.execute(run_args)
            trim_anchor_and_mux(wfp, wav_path, final_mp4)
            dt = round(time.time() - t0, 1)
            print(f"  [LP OK  ] {key:26s} ({char_key:10s} | {emo:20s}) -> {final_mp4} ({dt}s)")
            probe_log[key] = {"character": char_key, "status": "ok", "mp4": os.path.relpath(final_mp4, PROJECT_ROOT), "elapsed_sec": dt}
            # Clean tmp concat files to save disk
            for p in (wfp, wfp_concat):
                if p and os.path.exists(p):
                    os.remove(p)
        except Exception as e:
            dt = round(time.time() - t0, 1)
            err_msg = str(e).splitlines()[0] if str(e) else repr(e)
            print(f"  [LP FAIL] {key:26s} ({char_key:10s} | {emo:20s}) -> {err_msg} ({dt}s)")
            probe_log[key] = {"character": char_key, "status": "failed", "error": err_msg, "elapsed_sec": dt}

    with open(AUDIT_JSON, "w") as f:
        json.dump(probe_log, f, indent=2)
    print(f"\nSaved LivePortrait batch probe log -> {AUDIT_JSON}")


if __name__ == "__main__":
    main()
