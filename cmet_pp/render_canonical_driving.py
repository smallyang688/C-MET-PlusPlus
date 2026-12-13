"""
Step 4A: Generate C-MET++ (B3 + A1/A2 + B1/B2) Canonical Driving Videos + 10-d Delta Curves
for all 21 classroom show scripts + extra multi-emotion showcases.

CRITICAL ARCHITECTURAL DETAIL (Neutral-Anchor Frame-0 Protocol for LivePortrait):
  LivePortrait with relative motion computes: kp_target[t] = kp_source + (kp_driving[t] - kp_driving[0]).
  If frame 0 of the driving video already carries the target emotion, LivePortrait cancels the emotion delta!
  Therefore we prepend Frame 0 = pure neutral EDTalk reconstruction (ED_neu[0], neutral lip) before the
  actual C-MET++ edited frames [1..T], and strip Frame 0 after LivePortrait retargeting so:
    1. 100% of C-MET++'s static + prosody-breathing emotion delta transfers cleanly onto Trump / Justin Sun / Doubao!
    2. Audio-video lip sync stays millisecond-exact!

Also saves exact C-MET++ 10-d delta norm curves (.npy) to drive our Tier-3 Mascot Rig Engine (Nailong/Naiwa/Naidan).
"""

import os
from pathlib import Path
import sys
import json
import subprocess
import numpy as np
import torch

PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
CMET_ROOT = os.path.join(PROJECT_ROOT, "C-MET")
sys.path.insert(0, CMET_ROOT)
sys.path.insert(0, os.path.join(CMET_ROOT, "src"))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "cmet_pp"))

from eval_engine import CACHE_DIR, load_cmet_models
from eval_day5 import load_b3_connector
from src.util import vid_preprocessing, audio_preprocessing, conv_feat, save_video
from track_b.prosody_smooth import extract_prosody_envelope, predict_cmet_exp_smooth
from track_b.manifold_control import ManifoldTrustRegion, blend_emotions_slerp

MANIFEST_PATH = os.path.join(PROJECT_ROOT, "assets_custom/show_scripts.json")
OUT_DIR = os.path.join(PROJECT_ROOT, "assets_custom/canonical_driving")
POSE_VID = os.path.join(CMET_ROOT, "asset/video/W009_038.mp4")


def get_emotion_e2v(emotion_name: str, repo_e2v: dict) -> torch.Tensor:
    neu = repo_e2v["MEAD/neutral"]["feats"].mean(dim=0)

    def d(key):
        return repo_e2v[key]["feats"].mean(dim=0) - neu

    if emotion_name == "neutral":
        return torch.zeros_like(neu)
    if emotion_name == "happy":
        return d("MEAD/happy")
    if emotion_name == "angry":
        return d("MEAD/angry")
    if emotion_name == "sad":
        return d("MEAD/sad")
    if emotion_name == "surprised":
        return d("MEAD/surprised")
    if emotion_name == "sarcastic":
        return d("gemini/sarcastic")
    if emotion_name == "charismatic":
        return d("gemini/charismatic")
    if emotion_name == "empathetic":
        return d("gemini/empathetic")
    if emotion_name == "mix_charisma_happy":
        return blend_emotions_slerp([d("gemini/charismatic"), d("MEAD/happy")], [0.6, 0.4], target_norm=11.037)
    if emotion_name == "mix_sarcastic_surprised":
        return blend_emotions_slerp([d("gemini/sarcastic"), d("MEAD/surprised")], [0.7, 0.3], target_norm=11.037)
    return d("MEAD/happy")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda")
    scripts = json.load(open(MANIFEST_PATH, "r", encoding="utf-8"))

    print("Loading C-MET++ (B3+A+B) models...")
    audio2lip, gen, conn_b3, T_win = load_cmet_models(device)
    conn_b3 = load_b3_connector(conn_b3)
    repo_e2v = torch.load(os.path.join(CACHE_DIR, "repo_e2v.pt"), map_location="cpu")
    mtr = ManifoldTrustRegion.from_cache(tau_soft=4.2, tau_max=5.2, max_delta_norm=6.0)

    pose_vid, fps = vid_preprocessing(POSE_VID)
    pose_vid = pose_vid.to(device)
    img_source = pose_vid[:, 0]
    with torch.no_grad():
        ed_list = []
        for i in range(0, pose_vid.size(1), 16):
            ed_list.append(gen.compute_alpha_D(pose_vid[0, i:i + 16])[0].cpu())
        ED_neu_pose = torch.cat(ed_list, dim=0)
        # Extract pure neutral exp & lip for anchor Frame 0 (closed neutral mouth!)
        exp_anchor0, _, lip_anchor0 = gen.compute_alpha_D(img_source)
        lip_anchor0 = lip_anchor0.to(device)
        exp_anchor0 = exp_anchor0.to(device)
        anchor_frame0 = gen.test_EDTalk_AV_use_exp_weight(img_source, lip_anchor0, img_source, exp_anchor0, h_start=None)

    for key, cfg in scripts.items():
        wav_path = os.path.join(PROJECT_ROOT, cfg["wav_path"])
        char_key = cfg["character"]
        emo_name = cfg["emotion"]

        out_mp4 = os.path.join(OUT_DIR, f"{key}_driving.mp4")
        out_npy = os.path.join(OUT_DIR, f"{key}_delta_mag.npy")

        audio, audio_bs, audio_T = audio_preprocessing(wav_path, device=str(device))
        with torch.no_grad():
            lip_all = conv_feat(audio2lip(audio, audio_bs, audio_T)[0], k_size=3, sigma=1).to(device)
        T_out = lip_all.size(0)

        # Ping-pong loop pose video cleanly so there is zero pose jump on >7s clips!
        P = pose_vid.size(1)
        cycle = list(range(P)) + list(range(P - 2, 0, -1))
        idx_pose = [cycle[i % len(cycle)] for i in range(T_out)]
        ED_neu_t = ED_neu_pose[idx_pose]

        e2v_delta = get_emotion_e2v(emo_name, repo_e2v)
        pros = extract_prosody_envelope(wav_path, T_out)
        gate = torch.from_numpy(np.clip(1.0 + 0.24 * pros["prosody_centered"], 0.76, 1.24)).float()

        if emo_name == "neutral":
            exp_seq = ED_neu_t.clone()
        else:
            alpha_val = 1.25 if emo_name in ("angry", "sarcastic", "sad", "mix_sarcastic_surprised") else 1.18
            exp_base, _, _ = predict_cmet_exp_smooth(
                ED_neu_t, e2v_delta, conn_b3, T_win, device, stride=2, smooth_sigma=1.0, alpha=alpha_val
            )
            exp_safe = mtr.project(exp_base.cpu(), ED_neu_t, tau_soft=4.2, tau_max=5.2, max_delta_norm=6.0)
            exp_seq = ED_neu_t + gate.unsqueeze(-1) * (exp_safe - ED_neu_t)

        # Save C-MET++ 10-d delta norm curve (drives Mascot Rig prosody coupling too!)
        delta_mag = (exp_seq - ED_neu_t).norm(dim=-1).numpy().astype(np.float32)
        np.save(out_npy, delta_mag)

        # Only need to render canonical driving MP4 for LivePortrait targets (trump, justin_sun, doubao)
        # PLUS 3 mascot probe clips (demo_nailong_happy, demo_naiwa_angry, demo_naidan_cry) to empirically test LivePortrait on them!
        need_video = (char_key in ("trump", "justin_sun", "doubao")) or (key in ("demo_nailong_happy", "demo_naiwa_angry", "demo_naidan_cry"))
        if need_video and not os.path.exists(out_mp4):
            vid_recon = [anchor_frame0.unsqueeze(2)]  # Frame 0 = PURE NEUTRAL ANCHOR!
            with torch.no_grad():
                for i in range(T_out):
                    p_i = pose_vid[:, idx_pose[i]]
                    l_i = lip_all[i:i + 1]
                    e_i = exp_seq[i:i + 1].to(device)
                    img_r = gen.test_EDTalk_AV_use_exp_weight(img_source, l_i, p_i, e_i, h_start=None)
                    vid_recon.append(img_r.unsqueeze(2))
            vid_tensor = torch.cat(vid_recon, dim=2)  # (1, 3, T_out+1, 256, 256)
            tmp = out_mp4.replace(".mp4", "_tmp.mp4")
            save_video(vid_tensor, tmp, 25.0)
            subprocess.run([
                "ffmpeg", "-y", "-loglevel", "error", "-i", tmp,
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", "-preset", "fast", out_mp4,
            ], check=True)
            os.remove(tmp)
            print(f"  [Driving MP4] {key:26s} ({char_key:10s} | {emo_name:22s}) -> {T_out+1} frames")
        else:
            print(f"  [Delta  NPY] {key:26s} ({char_key:10s} | {emo_name:22s}) -> {T_out} frames")

    print("\nAll C-MET++ canonical driving assets ready!")


if __name__ == "__main__":
    main()
