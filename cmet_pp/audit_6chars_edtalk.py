"""
Step 3: Quantitative & Visual Audit of EDTalk + C-MET Direct on the 6-Character Visual Topology Spectrum.
Characters (Realism -> Extreme Non-Human):
  Tier 1A: trump      (Real Western older male, dark studio portrait)
  Tier 1B: justin_sun (Real East Asian male, bright webcam interview)
  Tier 2 : doubao     (3D Stylized Humanoid AI Avatar)
  Tier 3A: nailong    (3D Non-Human Yellow Cartoon Dragon)
  Tier 3B: naiwa      (3D Hybrid Frog-Dragon Meme, crossed arms)
  Tier 3C: naidan     (Extreme Minimalist Egg: 2 eyes, 1 mouth, 0 nose/ears/neck)

Measures & exports:
  1. SFD Face Detector survival & confidence on all 6 portraits.
  2. Direct EDTalk + C-MET++ rendered 256x256 MP4s & keyframe PNGs (exposing Uncanny Valley / collapse!).
  3. CLIP ViT-B/32 Identity/Style Preservation (CLIP-I) between source avatar and edited frames.
  4. Single-Image EDTalk Decoder PTI probe on Doubao vs Nailong (proving decoder vs topology boundary!).
"""

import os
from pathlib import Path
import sys
import json
import time
import subprocess
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import face_alignment
from transformers import CLIPProcessor, CLIPModel

PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
CMET_ROOT = os.path.join(PROJECT_ROOT, "C-MET")
sys.path.insert(0, CMET_ROOT)
sys.path.insert(0, os.path.join(CMET_ROOT, "src"))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "cmet_pp"))

from eval_engine import CACHE_DIR, load_cmet_models, predict_cmet_exp_vanilla
from eval_day5 import load_b3_connector
from src.util import img_preprocessing, vid_preprocessing, audio_preprocessing, conv_feat, save_video
from track_a.esp import EmotionSubspacePurifier
from track_b.prosody_smooth import extract_prosody_envelope, predict_cmet_exp_smooth
from track_b.manifold_control import ManifoldTrustRegion

AV_DIR = os.path.join(PROJECT_ROOT, "assets_custom/avatars_512")
AUDIO_DIR = os.path.join(PROJECT_ROOT, "assets_custom/show_audio")
OUT_DIR = os.path.join(PROJECT_ROOT, "cmet_pp/runs/cross_domain_audit")
POSE_VID = os.path.join(CMET_ROOT, "asset/video/W009_038.mp4")

CHAR_DEMO_MAP = [
    ("trump",      "Tier 1A · Real Human (Western)",  "demo_trump_phd_angry",  "MEAD/angry"),
    ("justin_sun", "Tier 1B · Real Human (East Asian)", "demo_justin_charisma", "gemini/charismatic"),
    ("doubao",     "Tier 2 · 3D Stylized Humanoid",   "demo_doubao_sarcastic", "gemini/sarcastic"),
    ("nailong",    "Tier 3A · 3D Non-Human Mascot",   "demo_nailong_happy",    "MEAD/happy"),
    ("naiwa",      "Tier 3B · Hybrid Frog-Dragon",    "demo_naiwa_angry",      "MEAD/angry"),
    ("naidan",     "Tier 3C · Pure Egg Topology",     "demo_naidan_cry",       "MEAD/sad"),
]


def web_encode_mp4(vid_tensor, wav_path, out_mp4, fps=25.0):
    os.makedirs(os.path.dirname(out_mp4), exist_ok=True)
    tmp = out_mp4.replace(".mp4", "_tmp.mp4")
    save_video(vid_tensor, tmp, fps)
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", tmp, "-i", wav_path,
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "21", "-preset", "fast",
        "-movflags", "+faststart", "-c:a", "aac", "-b:a", "128k", "-shortest", out_mp4,
    ], check=True)
    if os.path.exists(tmp):
        os.remove(tmp)


@torch.no_grad()
def clip_image_sim(src_pil: Image.Image, frames_pil: list, clip_model, clip_proc, device) -> float:
    inp_s = clip_proc(images=[src_pil], return_tensors="pt").to(device)
    f_s = F.normalize(clip_model.get_image_features(**inp_s), dim=-1)
    inp_g = clip_proc(images=frames_pil, return_tensors="pt").to(device)
    f_g = F.normalize(clip_model.get_image_features(**inp_g), dim=-1)
    return float((f_g @ f_s.T).mean().item())


def run_single_image_pti(gen, img_source, steps=45, lr=1.5e-4, device="cuda"):
    """Lightweight Test-Time Decoder Identity Adaptation (PTI) on 1 source avatar image."""
    import copy
    dec_copy = copy.deepcopy(gen.dec).to(device).train()
    for p in dec_copy.parameters():
        p.requires_grad = True
    opt = torch.optim.Adam(dec_copy.parameters(), lr=lr)
    with torch.no_grad():
        wa, wa_t, feats, _ = gen.enc(img_source, img_source, None)
        shared = gen.fc(wa_t)
        alpha_D = torch.cat([gen.lip_fc(shared), gen.pose_fc(shared), gen.exp_fc(shared)], dim=-1)
        a = gen.direction_exp.get_shared_out(alpha_D, gen.direction_lipnonlip.weight)
        e = gen.direction_exp.get_exp_latent(a)
        dirs = gen.direction_exp(alpha_D, gen.direction_lipnonlip.weight)
        latent = wa + dirs
    for _ in range(steps):
        recon = dec_copy(latent, feats, e)
        loss = F.l1_loss(recon, img_source) + 0.5 * F.mse_loss(recon, img_source)
        opt.zero_grad()
        loss.backward()
        opt.step()
    dec_copy.eval()
    return dec_copy


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda")

    print("Loading C-MET++ (B3), SFD Face Detector, and CLIP ViT-B/32...")
    audio2lip, gen, conn_b3, T_win = load_cmet_models(device)
    conn_b3 = load_b3_connector(conn_b3)
    repo_e2v = torch.load(os.path.join(CACHE_DIR, "repo_e2v.pt"), map_location="cpu")
    mtr = ManifoldTrustRegion.from_cache(tau_soft=4.2, tau_max=5.2, max_delta_norm=6.0)

    fa = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D, flip_input=False, device="cuda")
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", use_safetensors=True).to(device).eval()
    clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    # Preload canonical pose video W009_038
    pose_vid, fps = vid_preprocessing(POSE_VID)
    pose_vid = pose_vid.to(device)
    with torch.no_grad():
        # Extract neutral 10-d exp for pose video
        ed_list = []
        for i in range(0, pose_vid.size(1), 16):
            ed_list.append(gen.compute_alpha_D(pose_vid[0, i:i + 16])[0].cpu())
        ED_neu_pose = torch.cat(ed_list, dim=0)

    neu_e2v = repo_e2v["MEAD/neutral"]["feats"].mean(dim=0)

    audit_results = {}
    contact_edtalk = []

    for char_key, tier_label, audio_key, emo_key in CHAR_DEMO_MAP:
        av_path = os.path.join(AV_DIR, f"{char_key}.png")
        wav_path = os.path.join(AUDIO_DIR, f"{audio_key}.wav")
        src_bgr = cv2.imread(av_path)
        src_rgb = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2RGB)
        src_pil = Image.fromarray(src_rgb)

        # 1. SFD Auto Face Detection Audit
        dets = fa.face_detector.detect_from_image(src_bgr)
        if dets and len(dets) > 0:
            best = max(dets, key=lambda b: b[4])
            sfd_ok = bool(best[4] >= 0.5)
            sfd_conf = round(float(best[4]), 4)
            sfd_box = [round(float(x), 1) for x in best[:4]]
        else:
            sfd_ok, sfd_conf, sfd_box = False, 0.0, []

        # 2. Direct EDTalk + C-MET++ (forced square input so even SFD-failed mascots get tested!)
        img_source = img_preprocessing(av_path, size=256).to(device)
        audio, audio_bs, audio_T = audio_preprocessing(wav_path, device=str(device))
        with torch.no_grad():
            lip_all = conv_feat(audio2lip(audio, audio_bs, audio_T)[0], k_size=3, sigma=1).to(device)
        # Render up to 150 frames (6.0s) for crisp showcase audit
        T_out = min(150, lip_all.size(0))

        # Loop pose_vid & ED_neu_pose seamlessly if audio > pose_vid
        idx_pose = [i % pose_vid.size(1) for i in range(T_out)]
        ED_neu_t = ED_neu_pose[idx_pose]

        e2v_delta = repo_e2v[emo_key]["feats"].mean(dim=0) - neu_e2v
        pros = extract_prosody_envelope(wav_path, T_out)
        gate = torch.from_numpy(np.clip(1.0 + 0.22 * pros["prosody_centered"], 0.78, 1.22)).float()
        exp_base, _, _ = predict_cmet_exp_smooth(ED_neu_t, e2v_delta, conn_b3, T_win, device, stride=2, smooth_sigma=1.0, alpha=1.15)
        exp_safe = mtr.project(exp_base.cpu(), ED_neu_t, tau_soft=4.2, tau_max=5.2, max_delta_norm=6.0)
        exp_seq = ED_neu_t + gate.unsqueeze(-1) * (exp_safe - ED_neu_t)

        out_frames_pil = []
        vid_recon = []
        with torch.no_grad():
            for i in range(T_out):
                p_i = pose_vid[:, idx_pose[i]]
                l_i = lip_all[i:i + 1]
                e_i = exp_seq[i:i + 1].to(device)
                img_r = gen.test_EDTalk_AV_use_exp_weight(img_source, l_i, p_i, e_i, h_start=None)
                vid_recon.append(img_r.unsqueeze(2))
                if i % max(1, T_out // 12) == 0:
                    f_np = ((img_r[0].clamp(-1, 1) + 1.0) * 127.5).permute(1, 2, 0).cpu().numpy().astype(np.uint8)
                    out_frames_pil.append(Image.fromarray(f_np))

        vid_tensor = torch.cat(vid_recon, dim=2)
        out_mp4 = os.path.join(OUT_DIR, f"edtalk_direct_{char_key}.mp4")
        web_encode_mp4(vid_tensor, wav_path, out_mp4, fps=25.0)

        # Save mid-frame snapshot
        mid_f = ((vid_tensor[0, :, T_out // 2].clamp(-1, 1) + 1.0) * 127.5).permute(1, 2, 0).cpu().numpy().astype(np.uint8)
        mid_png = os.path.join(OUT_DIR, f"edtalk_direct_{char_key}_frame.png")
        Image.fromarray(mid_f).save(mid_png)
        contact_edtalk.append((char_key, cv2.cvtColor(mid_f, cv2.COLOR_RGB2BGR)))

        clip_sim_direct = clip_image_sim(src_pil, out_frames_pil[:12], clip_model, clip_proc, device)

        # 3. Single-image EDTalk Decoder PTI probe on Doubao & Nailong!
        pti_clip = None
        if char_key in ("doubao", "nailong"):
            dec_pti = run_single_image_pti(gen, img_source, steps=45, lr=1.5e-4, device=device)
            pti_frames = []
            with torch.no_grad():
                for i in range(0, T_out, max(1, T_out // 12)):
                    p_i = pose_vid[:, idx_pose[i]]
                    l_i = lip_all[i:i + 1]
                    e_i = exp_seq[i:i + 1].to(device)
                    wa, wa_t_p, feats, _ = gen.enc(img_source, p_i, None)
                    alpha_D_pose = gen.pose_fc(gen.fc(wa_t_p))
                    alpha_D = torch.cat([l_i, alpha_D_pose, e_i], dim=-1)
                    a = gen.direction_exp.get_shared_out(alpha_D, gen.direction_lipnonlip.weight)
                    e_lat = gen.direction_exp.get_exp_latent(a)
                    dirs = gen.direction_exp(alpha_D, gen.direction_lipnonlip.weight)
                    img_p = dec_pti(wa + dirs, feats, e_lat)
                    f_np = ((img_p[0].clamp(-1, 1) + 1.0) * 127.5).permute(1, 2, 0).cpu().numpy().astype(np.uint8)
                    pti_frames.append(Image.fromarray(f_np))
            pti_clip = round(clip_image_sim(src_pil, pti_frames[:12], clip_model, clip_proc, device), 4)
            pti_frames[len(pti_frames) // 2].save(os.path.join(OUT_DIR, f"edtalk_pti_{char_key}_frame.png"))
            del dec_pti

        audit_results[char_key] = {
            "tier": tier_label,
            "audio_key": audio_key,
            "emo_key": emo_key,
            "sfd_detected": sfd_ok,
            "sfd_conf": sfd_conf,
            "sfd_box": sfd_box,
            "edtalk_direct_clip_i": round(clip_sim_direct, 4),
            "edtalk_pti_clip_i": pti_clip,
            "edtalk_direct_mp4": os.path.relpath(out_mp4, PROJECT_ROOT),
            "edtalk_direct_frame": os.path.relpath(mid_png, PROJECT_ROOT),
        }
        print(f"  [{char_key:10s}] SFD={sfd_ok} (conf={sfd_conf:.3f}) | EDTalk Direct CLIP-I={clip_sim_direct:.4f} | PTI CLIP-I={pti_clip}")

    # Save visual contact sheet of EDTalk Direct across all 6 characters!
    strip = []
    for char_key, bgr in contact_edtalk:
        cv2.putText(bgr, f"EDTalk:{char_key}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(bgr, f"EDTalk:{char_key}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        strip.append(bgr)
    cv2.imwrite(os.path.join(OUT_DIR, "edtalk_direct_6chars_strip.png"), np.concatenate(strip, axis=1))

    out_json = os.path.join(OUT_DIR, "edtalk_6chars_audit.json")
    with open(out_json, "w") as f:
        json.dump(audit_results, f, indent=2)
    print(f"\nSaved 6-character EDTalk audit -> {out_json}")


if __name__ == "__main__":
    main()
