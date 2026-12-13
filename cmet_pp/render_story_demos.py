"""
Stage 1 (C_MET env): Render all new Story Demo assets:
  1. act0_wrong_nailong.mp4          (Real cloned Nailong voice + C-MET++ Sad 10-d delta -> Mascot AU crying!)
  2. demo_justin1shot_doubao_vanilla_fail.mp4  (Act 2.1 Honest Cliffhanger: Vanilla 1-shot raw EDTalk on Doubao!)
  3. 5 Canonical Driving MP4s (Neutral-Silence Frame-0 Anchor) for LivePortrait 512px Doubao:
     - demo_justin1shot_doubao_cmetpp  (doubao_manji_neutral + ESP 1-shot Justin Sun "哦~你讲得太对了!")
     - slerp_doubao_charisma_happy     (doubao_slerp_eval + 60% charismatic + 40% happy)
     - slerp_doubao_justin_1shot       (doubao_slerp_eval + ESP 1-shot Justin Sun)
     - slerp_doubao_sarcastic          (doubao_slerp_eval + 100% sarcastic)
     - slerp_doubao_empathy_happy      (doubao_slerp_eval + 70% empathetic + 30% happy)
  4. Export verified justin_duile_1shot_anatomy.json for Keynote data hydration.
"""

import os
from pathlib import Path
import sys
import json
import subprocess
import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
CMET_ROOT = os.path.join(PROJECT_ROOT, "C-MET")
sys.path.insert(0, CMET_ROOT)
sys.path.insert(0, os.path.join(CMET_ROOT, "src"))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "cmet_pp"))

from eval_engine import CACHE_DIR, load_cmet_models
from eval_day5 import load_b3_connector
from track_a.esp import EmotionSubspacePurifier
from track_b.prosody_smooth import extract_prosody_envelope, predict_cmet_exp_smooth
from track_b.manifold_control import ManifoldTrustRegion, blend_emotions_slerp
from src.util import vid_preprocessing, img_preprocessing, audio_preprocessing, conv_feat, save_video
from mascot_rig_engine import render_mascot_video

POSE_VID = os.path.join(CMET_ROOT, "asset/video/W009_038.mp4")
DOUBAO_IMG = os.path.join(PROJECT_ROOT, "assets_custom/avatars_512/doubao.png")
DRV_DIR = os.path.join(PROJECT_ROOT, "assets_custom/canonical_driving")
DEMO_DIR = os.path.join(PROJECT_ROOT, "assets_custom/demos_v2")
SHOW_AUDIO = os.path.join(PROJECT_ROOT, "assets_custom/show_audio")
VOICES_DIR = os.path.join(PROJECT_ROOT, "assets_custom/voices")


def ensure_16k(in_wav: str, out_16k: str) -> str:
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error", "-i", in_wav,
        "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", out_16k,
    ], check=True)
    return out_16k


@torch.no_grad()
def predict_vanilla_chunked(ED_neu: torch.Tensor, e2v_delta: torch.Tensor, conn_van, T_win: int, device):
    """Exact original C-MET inference loop: zero cold-start + non-overlapping 5-frame chunks."""
    N = ED_neu.size(0)
    pad = (T_win - (N % T_win)) % T_win
    if pad > 0:
        ED_pad = torch.cat([ED_neu, ED_neu[-1:].repeat(pad, 1)], dim=0)
    else:
        ED_pad = ED_neu
    ED_in = ED_pad.unsqueeze(0).to(device)
    e2v = e2v_delta.view(1, 1, -1).to(device)
    ref = torch.zeros((1, T_win, ED_neu.size(1)), device=device)
    preds = []
    for i in range(0, ED_pad.size(0), T_win):
        neu_T = ED_in[:, i:i + T_win, :]
        delta_T, _ = conn_van(ref, e2v, neu_T)
        preds.append(neu_T.squeeze(0) + delta_T)
        ref = delta_T.unsqueeze(0)
    return torch.cat(preds, dim=0)[:N].cpu()


def main():
    os.makedirs(DRV_DIR, exist_ok=True)
    os.makedirs(DEMO_DIR, exist_ok=True)
    device = torch.device("cuda")

    print("Loading models & caches...")
    audio2lip, gen, conn_van, T_win = load_cmet_models(device)
    _, _, conn_b3, _ = load_cmet_models(device)
    conn_b3 = load_b3_connector(conn_b3)
    repo_e2v = torch.load(os.path.join(CACHE_DIR, "repo_e2v.pt"), map_location="cpu")
    esp = EmotionSubspacePurifier.load(os.path.join(PROJECT_ROOT, "cmet_pp/track_a/artifacts/esp_model.pt"))
    mtr = ManifoldTrustRegion.from_cache(tau_soft=4.2, tau_max=5.2, max_delta_norm=6.0)

    # Load extracted Justin Sun 5-clip features
    justin_feats = torch.load(os.path.join(VOICES_DIR, "justin_duile_e2v.pt"), map_location="cpu")
    f_last = justin_feats["c5_last_o_nijiangdetaiduile"].float()
    f_all5 = torch.stack([v.float() for v in justin_feats.values()], dim=0)

    neu_mead = repo_e2v["MEAD/neutral"]["feats"].float().mean(dim=0)
    neu_1_mead = repo_e2v["MEAD/neutral"]["feats"][0].float()

    d_justin_van_1shot = f_last - neu_1_mead
    d_justin_esp_1shot = esp.extract_from_samples(f_last)
    d_justin_esp_5shot = esp.extract_from_samples(f_all5)

    # Save verified Justin Sun 1-Shot Anatomy JSON for Web Keynote
    BASIC = ["angry", "contempt", "disgusted", "fear", "happy", "sad", "surprised"]
    OOD = ["sarcastic", "charismatic", "empathetic", "envious", "romantic", "desirous"]
    ed_cache = torch.load(os.path.join(CACHE_DIR, "cremad_edtalk_2069.pt"), map_location="cpu")
    neu_wins = [info["exp"][5:10].float() for cid, info in ed_cache["clips"].items() if "_NEU_" in cid and info["exp"].size(0) >= 15][:40]
    neu_b = torch.stack(neu_wins, dim=0).to(device)
    ref_b = torch.zeros_like(neu_b)

    @torch.no_grad()
    def get_vis(conn, d_vec):
        d = d_vec.view(1, 1, -1).expand(neu_b.size(0), 1, -1).to(device)
        out, _ = conn(ref_b, d, neu_b)
        return out.view(neu_b.size(0), 5, 10).mean(dim=(0, 1)).cpu()

    b_vis_van = {e: get_vis(conn_van, repo_e2v[f"MEAD/{e}"]["feats"].float().mean(0) - neu_mead) for e in BASIC}
    b_vis_b3 = {e: get_vis(conn_b3, esp.purify_delta(repo_e2v[f"MEAD/{e}"]["feats"].float().mean(0) - neu_mead)) for e in BASIC}
    o_vis_b3 = {e: get_vis(conn_b3, esp.purify_delta(repo_e2v[f"gemini/{e}"]["feats"].float().mean(0) - neu_mead)) for e in OOD}
    v_van_1 = get_vis(conn_van, d_justin_van_1shot)
    v_esp_b3 = get_vis(conn_b3, d_justin_esp_1shot)

    justin_json = {
        "clip_text": "哦~ 你讲得太对了！",
        "clip_duration_sec": 1.50,
        "vanilla_1shot": {
            "norm": round(float(d_justin_van_1shot.norm().item()), 3),
            "consistency_vs_5clip": round(float(F.cosine_similarity(d_justin_van_1shot.unsqueeze(0), (f_all5.mean(0) - neu_mead).unsqueeze(0)).item()), 4),
            "audio_ood_sims": {e: round(float(F.cosine_similarity(d_justin_van_1shot.unsqueeze(0), (repo_e2v[f"gemini/{e}"]["feats"].float().mean(0) - neu_mead).unsqueeze(0)).item()), 4) for e in OOD},
            "visual_norm": round(float(v_van_1.norm().item()), 3),
            "visual_basic_sims": {e: round(float(F.cosine_similarity(v_van_1.unsqueeze(0), b_vis_van[e].unsqueeze(0)).item()), 4) for e in BASIC},
        },
        "esp_1shot": {
            "norm": round(float(d_justin_esp_1shot.norm().item()), 3),
            "consistency_vs_5clip": round(float(F.cosine_similarity(d_justin_esp_1shot.unsqueeze(0), d_justin_esp_5shot.unsqueeze(0)).item()), 4),
            "audio_ood_sims": {e: round(float(F.cosine_similarity(d_justin_esp_1shot.unsqueeze(0), (repo_e2v[f"gemini/{e}"]["feats"].float().mean(0) - neu_mead).unsqueeze(0)).item()), 4) for e in OOD},
            "visual_norm": round(float(v_esp_b3.norm().item()), 3),
            "visual_basic_sims": {e: round(float(F.cosine_similarity(v_esp_b3.unsqueeze(0), b_vis_b3[e].unsqueeze(0)).item()), 4) for e in BASIC},
            "visual_ood_sims": {e: round(float(F.cosine_similarity(v_esp_b3.unsqueeze(0), o_vis_b3[e].unsqueeze(0)).item()), 4) for e in OOD},
        },
    }
    anatomy_out = os.path.join(PROJECT_ROOT, "cmet_pp/runs/justin_duile_1shot_anatomy.json")
    with open(anatomy_out, "w", encoding="utf-8") as f:
        json.dump(justin_json, f, indent=2, ensure_ascii=False)
    print(f"[Saved] {anatomy_out}")

    # Precompute studio canonical actor pose + neutral expression
    pose_vid, _ = vid_preprocessing(POSE_VID)
    pose_vid = pose_vid.to(device)
    img_actor = pose_vid[:, 0]
    with torch.no_grad():
        ed_list = [gen.compute_alpha_D(pose_vid[0, i:i + 16])[0].cpu() for i in range(0, pose_vid.size(1), 16)]
        ED_neu_pose = torch.cat(ed_list, dim=0)
        exp_anchor0, _, _ = gen.compute_alpha_D(img_actor)
        exp_anchor0 = exp_anchor0.to(device)

    def get_lip_and_pose(wav_24k: str, tag: str):
        w16 = ensure_16k(wav_24k, os.path.join(VOICES_DIR, f"{tag}_16k.wav"))
        audio, audio_bs, audio_T = audio_preprocessing(w16, device=str(device))
        with torch.no_grad():
            lip_all = conv_feat(audio2lip(audio, audio_bs, audio_T)[0], k_size=3, sigma=1).to(device)
        T_out = lip_all.size(0)
        P = pose_vid.size(1)
        cycle = list(range(P)) + list(range(P - 2, 0, -1))
        idx_pose = [cycle[i % len(cycle)] for i in range(T_out)]
        return w16, lip_all, T_out, idx_pose, ED_neu_pose[idx_pose]

    def mead_d(key):
        return repo_e2v[key]["feats"].float().mean(dim=0) - neu_mead

    # =========================================================================
    # 1. Act 0 Wrong: Real Cloned Nailong Crying (Mascot AU driven by C-MET++ Sad)
    # =========================================================================
    print("\n[1/7] Rendering Act 0 Wrong — Real Cloned Nailong Crying...")
    wav_nl_wrong = os.path.join(SHOW_AUDIO, "act0_wrong_nailong.wav")
    w16_nl, _, T_nl, _, ED_nl = get_lip_and_pose(wav_nl_wrong, "act0_wrong_nailong")
    pros_nl = extract_prosody_envelope(w16_nl, T_nl)
    gate_nl = torch.from_numpy(np.clip(1.0 + 0.24 * pros_nl["prosody_centered"], 0.76, 1.24)).float()
    exp_nl_base, _, _ = predict_cmet_exp_smooth(ED_nl, esp.purify_delta(mead_d("MEAD/sad")), conn_b3, T_win, device, stride=1, smooth_sigma=1.0, alpha=1.22)
    exp_nl_safe = mtr.project(exp_nl_base.cpu(), ED_nl, tau_soft=4.2, tau_max=5.2, max_delta_norm=6.0)
    exp_nl = ED_nl + gate_nl.unsqueeze(-1) * (exp_nl_safe - ED_nl)
    delta_nl = (exp_nl - ED_nl).norm(dim=-1).numpy().astype(np.float32)
    out_nl_wrong = os.path.join(DEMO_DIR, "act0_wrong_nailong.mp4")
    render_mascot_video("nailong", wav_nl_wrong, "sad", out_nl_wrong, cmet_exp_delta_mag=delta_nl, fps=25.0, out_size=512)
    print(f"  [OK] {out_nl_wrong}")

    # =========================================================================
    # 2. Act 2.1 Honest Cliffhanger: Vanilla C-MET 1-Shot Raw EDTalk on Doubao!
    # =========================================================================
    print("\n[2/7] Rendering Act 2.1 Fail — Vanilla C-MET 1-Shot Raw EDTalk on Doubao...")
    wav_manji = os.path.join(SHOW_AUDIO, "doubao_manji_neutral.wav")
    w16_manji, lip_manji, T_manji, idx_manji, ED_manji = get_lip_and_pose(wav_manji, "doubao_manji_neutral")
    exp_van_manji = predict_vanilla_chunked(ED_manji, d_justin_van_1shot, conn_van, T_win, device)

    img_doubao_256 = img_preprocessing(DOUBAO_IMG, 256).to(device)
    vid_van_frames = []
    with torch.no_grad():
        for i in range(T_manji):
            p_i = pose_vid[:, idx_manji[i]]
            l_i = lip_manji[i:i + 1]
            e_i = exp_van_manji[i:i + 1].to(device)
            img_r = gen.test_EDTalk_AV_use_exp_weight(img_doubao_256, l_i, p_i, e_i, h_start=None)
            vid_van_frames.append(img_r.unsqueeze(2))
    vid_van_t = torch.cat(vid_van_frames, dim=2)
    tmp_van = os.path.join(DEMO_DIR, "demo_justin1shot_doubao_vanilla_fail_raw.mp4")
    out_van_fail = os.path.join(DEMO_DIR, "demo_justin1shot_doubao_vanilla_fail.mp4")
    save_video(vid_van_t, tmp_van, 25.0)
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error", "-i", tmp_van, "-i", wav_manji,
        "-vf", "scale=512:512:flags=bicubic",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "fast",
        "-movflags", "+faststart", "-c:a", "aac", "-b:a", "192k", "-shortest", out_van_fail,
    ], check=True)
    os.remove(tmp_van)
    print(f"  [OK] {out_van_fail}")

    # =========================================================================
    # 3-7. Canonical Driving Videos for LivePortrait 512px Doubao (5 Targets)
    # =========================================================================
    wav_slerp = os.path.join(SHOW_AUDIO, "doubao_slerp_eval.wav")
    w16_slerp, lip_slerp, T_slerp, idx_slerp, ED_slerp = get_lip_and_pose(wav_slerp, "doubao_slerp_eval")

    d_char_hap = blend_emotions_slerp([esp.purify_delta(mead_d("gemini/charismatic")), esp.purify_delta(mead_d("MEAD/happy"))], [0.6, 0.4], target_norm=11.037)
    d_sarc = esp.purify_delta(mead_d("gemini/sarcastic"))
    d_emp_hap = blend_emotions_slerp([esp.purify_delta(mead_d("gemini/empathetic")), esp.purify_delta(mead_d("MEAD/happy"))], [0.7, 0.3], target_norm=11.037)

    driving_jobs = [
        ("demo_justin1shot_doubao_cmetpp", wav_manji, w16_manji, lip_manji, T_manji, idx_manji, ED_manji, d_justin_esp_1shot, 1.24),
        ("slerp_doubao_charisma_happy",    wav_slerp, w16_slerp, lip_slerp, T_slerp, idx_slerp, ED_slerp, d_char_hap,         1.20),
        ("slerp_doubao_justin_1shot",      wav_slerp, w16_slerp, lip_slerp, T_slerp, idx_slerp, ED_slerp, d_justin_esp_1shot, 1.24),
        ("slerp_doubao_sarcastic",         wav_slerp, w16_slerp, lip_slerp, T_slerp, idx_slerp, ED_slerp, d_sarc,             1.28),
        ("slerp_doubao_empathy_happy",     wav_slerp, w16_slerp, lip_slerp, T_slerp, idx_slerp, ED_slerp, d_emp_hap,          1.22),
    ]

    for j_idx, (key, wav24, w16, lip_all, T_out, idx_pose, ED_t, e2v_d, alpha_v) in enumerate(driving_jobs, 3):
        print(f"\n[{j_idx}/7] Rendering canonical driving -> {key} ({T_out} frames)...")
        pros = extract_prosody_envelope(w16, T_out)
        gate = torch.from_numpy(np.clip(1.0 + 0.24 * pros["prosody_centered"], 0.76, 1.24)).float()
        exp_base, _, _ = predict_cmet_exp_smooth(ED_t, e2v_d, conn_b3, T_win, device, stride=1, smooth_sigma=1.0, alpha=alpha_v)
        exp_safe = mtr.project(exp_base.cpu(), ED_t, tau_soft=4.2, tau_max=5.2, max_delta_norm=6.0)
        exp_seq = ED_t + gate.unsqueeze(-1) * (exp_safe - ED_t)

        # Neutral-Silence Frame-0 Anchor! (closed neutral mouth from lip_all[0:1])
        with torch.no_grad():
            anchor_f0 = gen.test_EDTalk_AV_use_exp_weight(img_actor, lip_all[0:1], img_actor, exp_anchor0, h_start=None)
            frames = [anchor_f0.unsqueeze(2)]
            for i in range(T_out):
                p_i = pose_vid[:, idx_pose[i]]
                l_i = lip_all[i:i + 1]
                e_i = exp_seq[i:i + 1].to(device)
                img_r = gen.test_EDTalk_AV_use_exp_weight(img_actor, l_i, p_i, e_i, h_start=None)
                frames.append(img_r.unsqueeze(2))
        vid_t = torch.cat(frames, dim=2)
        out_drv = os.path.join(DRV_DIR, f"{key}_driving.mp4")
        tmp_drv = out_drv.replace(".mp4", "_tmp.mp4")
        save_video(vid_t, tmp_drv, 25.0)
        subprocess.run([
            "ffmpeg", "-y", "-loglevel", "error", "-i", tmp_drv,
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", "-preset", "fast", out_drv,
        ], check=True)
        os.remove(tmp_drv)
        print(f"  [OK] {out_drv} ({T_out + 1} frames)")

    print("\nStage 1 complete!")


if __name__ == "__main__":
    main()
