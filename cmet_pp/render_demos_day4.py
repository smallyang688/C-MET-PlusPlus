"""
Day 4 Qualitative Demo & Comparison Video Renderer.
Generates lightweight H.264 MP4s showcasing Track A1, Track A2 (Chinese 0-shot text),
Track B1 (prosody & smoothing), and Track B2 (intensity slider alpha=0..1.4, SLERP blend,
and smooth temporal emotion trajectory).
"""

import os
from pathlib import Path
import sys
import subprocess
import numpy as np
import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, os.path.join(PROJECT_ROOT, "C-MET"))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "C-MET/src"))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "cmet_pp"))

from eval_engine import CMET_ROOT, CACHE_DIR, load_cmet_models, predict_cmet_exp_vanilla, save_mp4_with_audio
from src.util import img_preprocessing, vid_preprocessing, audio_preprocessing, conv_feat
from track_a.esp import EmotionSubspacePurifier
from track_a.text_bridge import TextToEmotionBridge
from track_b.prosody_smooth import extract_prosody_envelope, predict_cmet_exp_smooth
from track_b.manifold_control import ManifoldTrustRegion, blend_emotions_slerp, build_temporal_emotion_trajectory

DEMO_OUT = os.path.join(PROJECT_ROOT, "cmet_pp/demos_day4")


@torch.no_grad()
def render_from_exp(gen, img_source, lip_vid, pose_vid, exp_seq, device):
    T_out = min(lip_vid.size(0), pose_vid.size(1), exp_seq.size(0))
    frames = []
    for i in range(T_out):
        img = gen.test_EDTalk_AV_use_exp_weight(
            img_source,
            lip_vid[i:i + 1],
            pose_vid[:, i, :, :, :],
            exp_seq[i:i + 1].to(device),
            h_start=None,
        )
        frames.append(img.unsqueeze(2))
    return torch.cat(frames, dim=2)  # (1, 3, T, 256, 256)


def make_side_by_side(left_mp4, right_mp4, out_mp4, left_label="Vanilla C-MET", right_label="C-MET++"):
    """Concatenate two 256x256 videos side-by-side (512x256) for instant visual comparison."""
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", left_mp4, "-i", right_mp4,
        "-filter_complex", "[0:v][1:v]hstack=inputs=2[v]",
        "-map", "[v]", "-map", "0:a?",
        "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-shortest", out_mp4,
    ]
    subprocess.run(cmd, check=True)


def main():
    os.makedirs(DEMO_OUT, exist_ok=True)
    device = torch.device("cuda")
    audio2lip, gen, conn, T_win = load_cmet_models(device)

    repo_e2v = torch.load(os.path.join(CACHE_DIR, "repo_e2v.pt"), map_location="cpu")
    m_neu = repo_e2v["MEAD/neutral"]["feats"].mean(dim=0)
    mtr = ManifoldTrustRegion.from_cache(tau_soft=3.0, tau_max=4.2, max_delta_norm=4.2)

    # Load Track A2 Bilingual Text Bridge
    tb_ckpt = torch.load(os.path.join(PROJECT_ROOT, "cmet_pp/track_a/artifacts/text_bridge.pt"), map_location="cpu")
    bridge = TextToEmotionBridge()
    bridge.load_state_dict(tb_ckpt["state_dict"])
    bridge.target_norm = tb_ckpt["target_norm"]
    bridge.eval()
    st_model = SentenceTransformer(tb_ckpt["encoder_name"], device="cpu")

    def encode_text(prompt: str) -> torch.Tensor:
        emb = torch.from_numpy(st_model.encode([prompt], normalize_embeddings=True)).float()
        return bridge.predict_delta(emb)[0]

    # Prepare base avatar + driving audio/pose (ChatGPT_man3 + W009_038)
    src_img_path = os.path.join(CMET_ROOT, "asset/identity/ChatGPT_man3_crop.png")
    drv_wav_path = os.path.join(CMET_ROOT, "asset/audio/W009_038.wav")
    drv_mp4_path = os.path.join(CMET_ROOT, "asset/video/W009_038.mp4")

    img_source = img_preprocessing(src_img_path, 256).to(device)
    pose_vid, fps = vid_preprocessing(drv_mp4_path)
    pose_vid = pose_vid.to(device)
    audio, audio_bs, audio_T = audio_preprocessing(drv_wav_path, device=str(device))
    lip_vid = conv_feat(audio2lip(audio, audio_bs, audio_T)[0], k_size=3, sigma=1).to(device)

    with torch.no_grad():
        ed_chunks = []
        for i in range(0, pose_vid.size(1), 16):
            ec, _, _ = gen.compute_alpha_D(pose_vid[0, i:i + 16])
            ed_chunks.append(ec.cpu())
        ED_neu = torch.cat(ed_chunks, dim=0)

    pros = extract_prosody_envelope(drv_wav_path, ED_neu.size(0), fps=float(fps))

    def cmetpp_exp(e2v_or_traj, alpha=1.0, prosody_beta=0.25):
        base, _, _ = predict_cmet_exp_smooth(
            ED_neu, e2v_or_traj, conn, T_win, device,
            stride=1, smooth_sigma=1.2, prosody_centered=None, prosody_beta=0.0, alpha=alpha
        )
        safe = mtr.project(base.cpu(), ED_neu)
        gate = torch.from_numpy(
            np.clip(1.0 + prosody_beta * pros["prosody_centered"], 1.0 - prosody_beta, 1.0 + prosody_beta)
        ).float()
        return ED_neu + gate.unsqueeze(-1) * (safe - ED_neu)

    # 1. Track A2: Zero-Shot Chinese Text Control (5 prompts!)
    zh_prompts = [
        ("text_zh_happy", "特别开心，笑得合不拢嘴"),
        ("text_zh_angry", "非常生气愤怒，严厉批评"),
        ("text_zh_charismatic", "充满魅力、自信从容地赞赏同学"),
        ("text_zh_sarcastic", "阴阳怪气的调侃表情，单侧挑嘴角冷笑"),
        ("text_zh_empathetic", "温柔安慰、有点心疼的共情神情"),
    ]
    for name, prompt in zh_prompts:
        e2v_txt = encode_text(prompt)
        exp_seq = cmetpp_exp(e2v_txt, alpha=1.0, prosody_beta=0.25)
        vid = render_from_exp(gen, img_source, lip_vid, pose_vid, exp_seq, device)
        out = os.path.join(DEMO_OUT, f"{name}.mp4")
        save_mp4_with_audio(vid, drv_wav_path, out, fps=fps)
        print(f"Rendered {out} (prompt='{prompt}')")

    # 2. Track B2: Intensity Slider alpha = [0.0, 0.5, 1.0, 1.4] Vanilla vs C-MET++
    e2v_hap = repo_e2v["MEAD/happy"]["feats"].mean(dim=0) - m_neu
    exp_van_base = predict_cmet_exp_vanilla(ED_neu, e2v_hap, conn, T_win, device).cpu()
    for a in [0.0, 0.5, 1.0, 1.4]:
        exp_v = ED_neu + a * (exp_van_base - ED_neu)
        exp_b = cmetpp_exp(e2v_hap, alpha=a, prosody_beta=0.25)
        v_mp4 = os.path.join(DEMO_OUT, f"slider_vanilla_a{a:.1f}.mp4")
        b_mp4 = os.path.join(DEMO_OUT, f"slider_cmetpp_a{a:.1f}.mp4")
        save_mp4_with_audio(render_from_exp(gen, img_source, lip_vid, pose_vid, exp_v, device), drv_wav_path, v_mp4, fps=fps)
        save_mp4_with_audio(render_from_exp(gen, img_source, lip_vid, pose_vid, exp_b, device), drv_wav_path, b_mp4, fps=fps)
        if a in (1.0, 1.4):
            sbs = os.path.join(DEMO_OUT, f"compare_sbs_a{a:.1f}.mp4")
            make_side_by_side(v_mp4, b_mp4, sbs)
            print(f"Rendered side-by-side comparison -> {sbs}")

    # 3. Track B2: SLERP Multi-Emotion Blending & Temporal Trajectory
    e2v_cha = repo_e2v["gemini/charismatic"]["feats"].mean(dim=0) - m_neu
    e2v_sar = repo_e2v["gemini/sarcastic"]["feats"].mean(dim=0) - m_neu
    e2v_sur = repo_e2v["MEAD/surprised"]["feats"].mean(dim=0) - m_neu

    blend1 = blend_emotions_slerp([e2v_cha, e2v_hap], [0.6, 0.4], target_norm=11.037)
    out_b1 = os.path.join(DEMO_OUT, "slerp_charisma60_happy40.mp4")
    save_mp4_with_audio(render_from_exp(gen, img_source, lip_vid, pose_vid, cmetpp_exp(blend1, alpha=1.0), device),
                        drv_wav_path, out_b1, fps=fps)
    print(f"Rendered {out_b1}")

    blend2 = blend_emotions_slerp([e2v_sar, e2v_sur], [0.7, 0.3], target_norm=11.037)
    out_b2 = os.path.join(DEMO_OUT, "slerp_sarcastic70_surprised30.mp4")
    save_mp4_with_audio(render_from_exp(gen, img_source, lip_vid, pose_vid, cmetpp_exp(blend2, alpha=1.0), device),
                        drv_wav_path, out_b2, fps=fps)
    print(f"Rendered {out_b2}")

    # Temporal Emotion Trajectory: Neutral -> Happy -> Surprised -> Sarcastic in one continuous clip!
    traj = build_temporal_emotion_trajectory(
        [(0.0, torch.zeros_like(m_neu)), (0.30, e2v_hap), (0.65, e2v_sur), (1.0, e2v_sar)],
        num_frames=ED_neu.size(0),
    )
    out_tr = os.path.join(DEMO_OUT, "trajectory_neu_hap_sur_sar.mp4")
    save_mp4_with_audio(render_from_exp(gen, img_source, lip_vid, pose_vid, cmetpp_exp(traj, alpha=1.0), device),
                        drv_wav_path, out_tr, fps=fps)
    print(f"Rendered {out_tr}")


if __name__ == "__main__":
    main()
