"""
Step 4C / Step 6: Render Tier-3 Mascot videos (driven by C-MET++ 10-d delta curves),
build crisp 1024x548 side-by-side comparison videos (EDTalk Direct vs C-MET++ Decoupled Engine)
for all 6 characters, and compute unified CLIP-I Identity Preservation scores across all 6 characters!
"""

import os
from pathlib import Path
import sys
import json
import subprocess
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPProcessor, CLIPModel

PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, os.path.join(PROJECT_ROOT, "cmet_pp"))
from mascot_rig_engine import render_mascot_video

AV_DIR = os.path.join(PROJECT_ROOT, "assets_custom/avatars_512")
MANIFEST_PATH = os.path.join(PROJECT_ROOT, "assets_custom/show_scripts.json")
DRIVING_DIR = os.path.join(PROJECT_ROOT, "assets_custom/canonical_driving")
AUDIT_DIR = os.path.join(PROJECT_ROOT, "cmet_pp/runs/cross_domain_audit")
OUT_VID_DIR = os.path.join(PROJECT_ROOT, "cmetpp_keynote/assets/video")

SHOWCASE_MAP = [
    ("trump",      "demo_trump_phd_angry",  "LivePortrait 512 (3D KP)"),
    ("justin_sun", "demo_justin_charisma",  "LivePortrait 512 (3D KP)"),
    ("doubao",     "demo_doubao_sarcastic", "LivePortrait 512 (3D KP)"),
    ("nailong",    "demo_nailong_happy",    "Mascot AU Rig (Topology-Free)"),
    ("naiwa",      "demo_naiwa_angry",      "Mascot AU Rig (Topology-Free)"),
    ("naidan",     "demo_naidan_cry",       "Mascot AU Rig (Topology-Free)"),
]


def sample_video_pils(mp4_path: str, n: int = 12):
    cap = cv2.VideoCapture(mp4_path)
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        return []
    idxs = np.linspace(0, len(frames) - 1, min(n, len(frames)), dtype=int)
    return [Image.fromarray(frames[i]) for i in idxs]


@torch.no_grad()
def clip_image_sim(src_pil: Image.Image, frames_pil: list, clip_model, clip_proc, device) -> float:
    if not frames_pil:
        return 0.0
    inp_s = clip_proc(images=[src_pil], return_tensors="pt").to(device)
    f_s = F.normalize(clip_model.get_image_features(**inp_s), dim=-1)
    inp_g = clip_proc(images=frames_pil, return_tensors="pt").to(device)
    f_g = F.normalize(clip_model.get_image_features(**inp_g), dim=-1)
    return float((f_g @ f_s.T).mean().item())


def make_side_by_side_video(left_mp4: str, right_mp4: str, wav_path: str, out_mp4: str,
                            left_label: str, right_label: str, max_sec: float = 6.0):
    """Compose crisp 1024x548 editorial side-by-side comparison video (Left=EDTalk Direct, Right=C-MET++)."""
    cap_l = cv2.VideoCapture(left_mp4)
    cap_r = cv2.VideoCapture(right_mp4)
    fps = 25.0
    max_frames = int(round(max_sec * fps))

    os.makedirs(os.path.dirname(out_mp4), exist_ok=True)
    raw_tmp = out_mp4.replace(".mp4", "_sbs_raw.mp4")
    W, H = 1024, 548  # 36px clean top header bar + 512px video panels
    writer = cv2.VideoWriter(raw_tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    n_written = 0
    while n_written < max_frames:
        ok_l, fl = cap_l.read()
        ok_r, fr = cap_r.read()
        if not ok_l or not ok_r:
            break
        fl = cv2.resize(fl, (512, 512), interpolation=cv2.INTER_CUBIC)
        fr = cv2.resize(fr, (512, 512), interpolation=cv2.INTER_LANCZOS4)

        canvas = np.full((H, W, 3), 25, dtype=np.uint8)  # #191919 editorial dark bar
        canvas[36:, 0:512] = fl
        canvas[36:, 512:1024] = fr
        # Subtle 2px divider
        canvas[36:, 511:513] = 58

        # Crisp minimal labels
        cv2.circle(canvas, (20, 18), 5, (99, 98, 235), -1, cv2.LINE_AA)   # coral-red dot
        cv2.putText(canvas, left_label, (34, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (220, 218, 214), 1, cv2.LINE_AA)
        cv2.circle(canvas, (532, 18), 5, (140, 210, 60), -1, cv2.LINE_AA) # emerald dot
        cv2.putText(canvas, right_label, (546, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (238, 236, 232), 1, cv2.LINE_AA)
        writer.write(canvas)
        n_written += 1

    cap_l.release()
    cap_r.release()
    writer.release()

    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", raw_tmp, "-i", wav_path,
        "-t", f"{n_written / fps:.2f}",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "fast",
        "-movflags", "+faststart", "-c:a", "aac", "-b:a", "128k", "-shortest", out_mp4,
    ], check=True)
    if os.path.exists(raw_tmp):
        os.remove(raw_tmp)

    # Also save crisp mid-frame poster JPG for instant zero-lag loading!
    cap = cv2.VideoCapture(out_mp4)
    cap.set(cv2.CAP_PROP_POS_FRAMES, n_written // 2)
    ok, frame = cap.read()
    cap.release()
    if ok:
        cv2.imwrite(out_mp4.replace(".mp4", "_poster.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])


def main():
    os.makedirs(OUT_VID_DIR, exist_ok=True)
    scripts = json.load(open(MANIFEST_PATH, "r", encoding="utf-8"))

    # 1. Render ALL Tier-3 Mascot videos (driven by C-MET++ 10-d delta curves!)
    print("=== Rendering Tier-3 Mascot Videos (Nailong / Naiwa / Naidan) ===")
    for key, cfg in scripts.items():
        char_key = cfg["character"]
        if char_key not in ("nailong", "naiwa", "naidan"):
            continue
        wav_path = os.path.join(PROJECT_ROOT, cfg["wav_path"])
        emo = cfg["emotion"]
        npy_path = os.path.join(DRIVING_DIR, f"{key}_delta_mag.npy")
        delta_mag = np.load(npy_path) if os.path.exists(npy_path) else None
        out_mp4 = os.path.join(OUT_VID_DIR, f"{key}.mp4")
        render_mascot_video(char_key, wav_path, emo, out_mp4, cmet_exp_delta_mag=delta_mag, fps=25.0, out_size=512)
        print(f"  [Mascot OK] {key:26s} ({char_key:8s} | {emo:14s}) -> {out_mp4}")

    # 2. Load EDTalk audit + LivePortrait probe + compute unified CLIP-I scores
    ed_audit = json.load(open(os.path.join(AUDIT_DIR, "edtalk_6chars_audit.json")))
    lp_probe = json.load(open(os.path.join(AUDIT_DIR, "liveportrait_probe.json"))) if os.path.exists(os.path.join(AUDIT_DIR, "liveportrait_probe.json")) else {}

    device = torch.device("cuda")
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", use_safetensors=True).to(device).eval()
    clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    print("\n=== Computing Final 6-Character Cross-Domain CLIP-I & Building Side-by-Side Videos ===")
    final_audit = {}
    sbs_strip = []

    for char_key, demo_key, routed_backend in SHOWCASE_MAP:
        av_path = os.path.join(AV_DIR, f"{char_key}.png")
        src_pil = Image.open(av_path).convert("RGB")
        ed_info = ed_audit[char_key]
        ed_mp4 = os.path.join(PROJECT_ROOT, ed_info["edtalk_direct_mp4"])
        ours_mp4 = os.path.join(OUT_VID_DIR, f"{demo_key}.mp4")
        wav_path = os.path.join(PROJECT_ROOT, scripts[demo_key]["wav_path"])

        # Check LivePortrait probe result for this character
        lp_info = lp_probe.get(demo_key, {})
        lp_ok = lp_info.get("status") == "ok"
        lp_mp4 = os.path.join(PROJECT_ROOT, lp_info.get("mp4", "")) if lp_ok else ""
        lp_clip = round(clip_image_sim(src_pil, sample_video_pils(lp_mp4, 12), clip_model, clip_proc, device), 4) if (lp_ok and os.path.exists(lp_mp4)) else None

        ours_frames = sample_video_pils(ours_mp4, 12)
        ours_clip = round(clip_image_sim(src_pil, ours_frames, clip_model, clip_proc, device), 4)

        # Build crisp side-by-side comparison MP4 (EDTalk Direct vs C-MET++ Decoupled Engine)
        sbs_mp4 = os.path.join(OUT_VID_DIR, f"compare_6char_{char_key}.mp4")
        make_side_by_side_video(
            ed_mp4, ours_mp4, wav_path, sbs_mp4,
            left_label=f"EDTalk Direct (CLIP-I {ed_info['edtalk_direct_clip_i']:.2f})",
            right_label=f"C-MET++ {routed_backend} (CLIP-I {ours_clip:.2f})",
            max_sec=6.0,
        )
        # Also save a poster for individual interactive quiz videos!
        for k, c in scripts.items():
            if c["character"] == char_key:
                vpath = os.path.join(OUT_VID_DIR, f"{k}.mp4")
                if os.path.exists(vpath):
                    cap = cv2.VideoCapture(vpath)
                    nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    cap.set(cv2.CAP_PROP_POS_FRAMES, max(1, nf // 3))
                    ok, fr = cap.read()
                    cap.release()
                    if ok:
                        cv2.imwrite(vpath.replace(".mp4", "_poster.jpg"), fr, [cv2.IMWRITE_JPEG_QUALITY, 88])

        final_audit[char_key] = {
            **ed_info,
            "liveportrait_detected": lp_ok,
            "liveportrait_clip_i": lp_clip,
            "liveportrait_error": lp_info.get("error", ""),
            "cmetpp_backend": routed_backend,
            "cmetpp_clip_i": ours_clip,
            "clip_i_gain": round(ours_clip - ed_info["edtalk_direct_clip_i"], 4),
            "compare_mp4": f"assets/video/compare_6char_{char_key}.mp4",
            "compare_poster": f"assets/video/compare_6char_{char_key}_poster.jpg",
            "demo_mp4": f"assets/video/{demo_key}.mp4",
        }
        print(f"  [{char_key:10s}] SFD={str(ed_info['sfd_detected']):5s} | LP_ok={str(lp_ok):5s} | "
              f"EDTalk CLIP-I={ed_info['edtalk_direct_clip_i']:.4f} -> C-MET++ CLIP-I={ours_clip:.4f} "
              f"(+{ours_clip - ed_info['edtalk_direct_clip_i']:.4f}) [{routed_backend}]")

        # Save mid-frame for visual contact sheet verification
        p_img = cv2.imread(sbs_mp4.replace(".mp4", "_poster.jpg"))
        if p_img is not None:
            sbs_strip.append(cv2.resize(p_img, (640, 342)))

    if sbs_strip:
        # 3 rows x 2 cols grid of all 6 side-by-side comparisons!
        r1 = np.concatenate(sbs_strip[0:2], axis=1)
        r2 = np.concatenate(sbs_strip[2:4], axis=1)
        r3 = np.concatenate(sbs_strip[4:6], axis=1)
        cv2.imwrite(os.path.join(AUDIT_DIR, "compare_6chars_grid.png"), np.concatenate([r1, r2, r3], axis=0))

    out_json = os.path.join(AUDIT_DIR, "cross_domain_6chars_final.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(final_audit, f, indent=2, ensure_ascii=False)
    print(f"\nSaved unified 6-character cross-domain evaluation -> {out_json}")


if __name__ == "__main__":
    main()
