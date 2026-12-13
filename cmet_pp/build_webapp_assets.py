"""
Day 7 Master Asset Builder for C-MET++ Offline Interactive Presentation Web App.

1. Synthesizes 12 crisp Chinese voice lines via edge-tts for Opening Teaser + Tab 3 Live Quiz.
2. Renders all ~45 web-optimized H.264 (+faststart) videos using our FINAL C-MET++ (B3+A+B) model:
   - Opening Teaser (Chinese AI TA with dynamic Happy -> Surprised -> Sarcastic trajectory)
   - Tab 2 CREMA-D ANG / DIS / 1-Shot Rescue pairs (Vanilla vs C-MET++ vs GT)
   - Tab 2 Chinese 0-Shot Text Control presets (6 emotions)
   - Tab 2 Intensity Slider alpha in [0.0, 0.5, 0.8, 1.0, 1.3, 1.5] (Vanilla vs C-MET++ Final)
   - Tab 2 2D Emotion Mixer & 4-Stage Continuous Trajectory
   - Tab 3 Classroom Live Quiz (Q1-Q3 right/wrong + Q4 5 custom-order closing reviews!)
3. Bundles ALL real experiment metrics & curves into cmetpp_webapp/assets/data/dashboard_data.js
   so the web app runs 100% OFFLINE with zero backend or internet required!
"""

import os
from pathlib import Path
import sys
import json
import asyncio
import subprocess
import numpy as np
import torch
import edge_tts
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, os.path.join(PROJECT_ROOT, "C-MET"))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "C-MET/src"))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "cmet_pp"))

from eval_engine import CMET_ROOT, CACHE_DIR, OUT_ROOT, load_cmet_models, predict_cmet_exp_vanilla
from eval_day5 import load_b3_connector
from src.util import img_preprocessing, vid_preprocessing, audio_preprocessing, conv_feat, save_video
from track_a.text_bridge import TextToEmotionBridge
from track_b.prosody_smooth import extract_prosody_envelope, predict_cmet_exp_smooth
from track_b.manifold_control import ManifoldTrustRegion, blend_emotions_slerp, build_temporal_emotion_trajectory

WEB_ROOT = os.path.join(PROJECT_ROOT, "cmetpp_webapp")
VID_OUT = os.path.join(WEB_ROOT, "assets/videos")
AUD_OUT = os.path.join(PROJECT_ROOT, "cmet_pp/quiz_audio")
DATA_OUT = os.path.join(WEB_ROOT, "assets/data")

# Chinese voice script for AI Teaching Assistant ("小颜" / XiaoxiaoNeural)
AI_TA_SCRIPTS = {
    "teaser_ai_ta_intro": (
        "zh-CN-XiaoxiaoNeural", "+6%", "+4Hz",
        "大家好！我是今天的AI助教！你们现在看到的表情，正随着我的语气起伏，从灿烂微笑丝滑过渡到震惊和调侃。这背后就是我们升级的CVPR二零二六最新模型，C-MET++！一会儿还要请老师和助教亲自出题考考我哦！"
    ),
    "quiz_q1_right": (
        "zh-CN-XiaoxiaoNeural", "+8%", "+10Hz",
        "哇，不愧是老师！一眼就看穿了原版在跨数据集愤怒情绪上的崩塌！左边那段原版其实模长过冲了两倍多、方向几乎正交，右边才是我们修复后的C-MET++！"
    ),
    "quiz_q1_wrong": (
        "zh-CN-XiaoxiaoNeural", "-6%", "-4Hz",
        "哎呀，差一点点哦，不过完全没关系！原版在跨数据集上很容易出现面具感和偏色，右边这段眼神更自然、流形更稳定的，才是我们C-MET++生成的结果呢。"
    ),
    "quiz_q2_right": (
        "zh-CN-XiaoxiaoNeural", "+5%", "+4Hz",
        "完全正确，太专业啦！原论文确实至少需要三到十对音频求平均才稳定；而在我们的C-MET++里，借助情感子空间提纯，现在只要一句话就够用了！"
    ),
    "quiz_q2_wrong": (
        "zh-CN-XiaoxiaoNeural", "+2%", "+4Hz",
        "呜呜有点小遗憾呢……咦等等！原论文其实真的要三到十对配对音频才稳定，是不是完全没想到它这么吃样本呀？"
    ),
    "quiz_q3_right": (
        "zh-CN-XiaoxiaoNeural", "+10%", "+12Hz",
        "太精准了！正是因为方向损失只管夹角不管模长，导致预测向量漂离流形、FID暴涨。我们加入模长正则与马氏流形约束后，直接实现了精度和画质双赢！"
    ),
    "quiz_q3_wrong": (
        "zh-CN-XiaoxiaoNeural", "+2%", "+2Hz",
        "哦，是这样吗？看来这道题确实有点坑呢。不过没关系，今年多模态学习的期末复习重点，可以悄悄加上一条流形模长约束啦！"
    ),
    "quiz_q4_charisma_happy": (
        "zh-CN-XiaoxiaoNeural", "+6%", "+6Hz",
        "以百分之六十魅力叠加上百分之四十开心为您点评：今天这组展示从底层痛点诊断到双主线破局环环相扣，既有硬核定量支撑，又有丝滑互动体验，绝对值得一个高分！"
    ),
    "quiz_q4_sarcastic": (
        "zh-CN-XiaoxiaoNeural", "+2%", "+2Hz",
        "哦哟，现场点菜百分百阴阳怪气？行吧，那我勉为其难夸一句：能把CVPR二零二六的新模型挑出四个硬伤还全修好了，两位同学确实稍微有那么一点点厉害呢~"
    ),
    "quiz_q4_sarcastic_surprised": (
        "zh-CN-XiaoxiaoNeural", "+6%", "+8Hz",
        "哇塞！百分之七十调侃配百分之三十震惊！原版一拉强度就崩脸，咱们拉到一点五倍居然还稳如泰山，这波跨模态操作真是让我大吃一惊呀！"
    ),
    "quiz_q4_empathy": (
        "zh-CN-XiaoxiaoNeural", "-5%", "-4Hz",
        "切换温柔共情模式：知道大家期末赶大作业、调模型熬夜都很辛苦，希望我们今天这套扎实又有趣的C-MET++展示，能给老师和同学们带来一点轻松和启发！"
    ),
    "quiz_q4_excited_happy": (
        "zh-CN-XiaoxiaoNeural", "+10%", "+12Hz",
        "拉满热烈开心模式！感谢老师、助教和各位同学的倾听与热情互动！我们的C-MET++展示圆满成功，祝大家期末全部高分通过，谢谢大家！"
    ),
}


async def synth_quiz_audios():
    os.makedirs(AUD_OUT, exist_ok=True)
    wav_map = {}
    for key, (voice, rate, pitch, text) in AI_TA_SCRIPTS.items():
        wav_path = os.path.join(AUD_OUT, f"{key}.wav")
        mp3_path = os.path.join(AUD_OUT, f"{key}.mp3")
        if not os.path.exists(wav_path):
            comm = edge_tts.Communicate(text=text, voice=voice, rate=rate, pitch=pitch)
            await comm.save(mp3_path)
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-i", mp3_path, "-ar", "16000", "-ac", "1", wav_path],
                check=True,
            )
            os.remove(mp3_path)
        wav_map[key] = wav_path
    return wav_map


def web_encode_mp4(vid_tensor, wav_path, out_mp4, fps=25.0):
    """Save browser-ready H.264 yuv420p + AAC + faststart MP4."""
    os.makedirs(os.path.dirname(out_mp4), exist_ok=True)
    tmp = out_mp4.replace(".mp4", "_rawtmp.mp4")
    save_video(vid_tensor, tmp, fps)
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", tmp, "-i", wav_path,
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        "-c:a", "aac", "-b:a", "96k", "-ar", "16000",
        "-shortest", out_mp4,
    ], check=True)
    if os.path.exists(tmp):
        os.remove(tmp)


def web_transcode_existing(in_mp4, out_mp4):
    os.makedirs(os.path.dirname(out_mp4), exist_ok=True)
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", in_mp4,
        "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        "-c:a", "aac", "-b:a", "96k",
        out_mp4,
    ], check=True)


def pingpong_extend(tensor_t: torch.Tensor, target_len: int, dim: int = 0) -> torch.Tensor:
    """Smoothly mirror-extend pose/neutral sequences when Chinese audio > 7s (no jump cut!)."""
    out = tensor_t
    while out.size(dim) < target_len:
        rev = torch.flip(out, dims=[dim])
        # avoid duplicating boundary frame
        if rev.size(dim) > 2:
            rev = rev.narrow(dim, 1, rev.size(dim) - 1)
        out = torch.cat([out, rev], dim=dim)
    return out.narrow(dim, 0, target_len)


@torch.no_grad()
def render_frames(gen, img_source, lip_vid, pose_vid, exp_seq, device):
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
    return torch.cat(frames, dim=2)


def build_dashboard_data_js(rescue_meta: dict):
    os.makedirs(DATA_OUT, exist_ok=True)
    # 1. Load complete 8-row progression table from runs/*/summary.json
    rows_spec = [
        ("edtalk_neu",         "EDTalk (无情绪编辑)",       "Baseline", "无"),
        ("cmet_1shot",         "C-MET 原版 (1-shot)",       "Original", "1-shot"),
        ("cmet_10shot",        "C-MET 原版 (10-shot)",      "Original", "10-shot"),
        ("trackA_1shot",       "+ Track A1 ESP (1-shot)",   "Track A",  "1-shot"),
        ("trackB_10shot_opt",  "+ Track B1+B2 (无微调)",    "Track B",  "10-shot"),
        ("trackB_b3_10shot",   "+ Track B1+B2+B3 (10-shot)","Track B",  "10-shot"),
        ("cmetpp_final_1shot", "C-MET++ 完整版 (1-shot)",   "C-MET++",  "1-shot"),
        ("cmetpp_final_10shot","C-MET++ 完整版 (10-shot)",  "C-MET++",  "10-shot"),
    ]
    ablation_table = []
    for key, label, group, shots in rows_spec:
        p = os.path.join(OUT_ROOT, key, "summary.json")
        if not os.path.exists(p):
            continue
        d = json.load(open(p))
        # Use trackA_1shot_opt Sync/FVD if trackA_1shot had videos deleted
        sync_v = d.get("Sync_conf")
        fvd_v = d.get("FVD_R3D18")
        if key == "trackA_1shot":
            opt_p = os.path.join(OUT_ROOT, "trackA_1shot_opt/summary.json")
            if os.path.exists(opt_p):
                opt_d = json.load(open(opt_p))
                sync_v = sync_v or opt_d.get("Sync_conf")
                fvd_v = fvd_v or opt_d.get("FVD_R3D18")
        ablation_table.append({
            "key": key, "label": label, "group": group, "shots": shots,
            "Acc_emo": d["Acc_emo_overall"],
            "per_class": d["Acc_emo_per_class"],
            "FID": d["FID"],
            "FVD": fvd_v,
            "Sync_conf": sync_v,
            "Jitter": d["Temporal_Jitter_Acc"],
            "Pros_r": d.get("Mean_Prosody_Corr"),
            "MaxMaha": d.get("Mean_Max_Mahalanobis"),
        })

    gt_check = json.load(open(os.path.join(OUT_ROOT, "gt_check_dev300.json"))).get("0.75", {})
    umap_esp = json.load(open(os.path.join(PROJECT_ROOT, "cmet_pp/track_a/artifacts/umap_esp.json")))
    shot_feat = json.load(open(os.path.join(PROJECT_ROOT, "cmet_pp/track_a/artifacts/shot_curve_feature.json")))
    shot_vid = json.load(open(os.path.join(PROJECT_ROOT, "cmet_pp/track_a/artifacts/shot_curve_video.json")))
    cn_eval = json.load(open(os.path.join(PROJECT_ROOT, "cmet_pp/track_a/artifacts/chinese_crosslingual.json")))
    tb_metrics = torch.load(os.path.join(PROJECT_ROOT, "cmet_pp/track_a/artifacts/text_bridge.pt"), map_location="cpu")["metrics"]
    pareto_final = json.load(open(os.path.join(PROJECT_ROOT, "cmet_pp/track_b/artifacts/pareto_cmetpp_final.json")))
    prosody_curve = json.load(open(os.path.join(PROJECT_ROOT, "cmet_pp/track_b/artifacts/prosody_sync_curve.json")))
    b3_history = json.load(open(os.path.join(PROJECT_ROOT, "cmet_pp/checkpoints/train_b3_history.json")))

    # Root-cause visual diagnostic table we discovered on Day 5
    root_cause_diag = [
        {"emotion": "ANG", "gt_norm": 2.119, "vanilla_norm": 4.578, "overshoot": 2.16, "vanilla_cos": 0.0584, "b3_val_cos": 0.4252},
        {"emotion": "DIS", "gt_norm": 2.412, "vanilla_norm": 5.090, "overshoot": 2.11, "vanilla_cos": 0.3357, "b3_val_cos": 0.5132},
        {"emotion": "FEA", "gt_norm": 1.859, "vanilla_norm": 4.361, "overshoot": 2.35, "vanilla_cos": 0.2154, "b3_val_cos": 0.2487},
        {"emotion": "HAP", "gt_norm": 2.983, "vanilla_norm": 5.021, "overshoot": 1.68, "vanilla_cos": 0.5475, "b3_val_cos": 0.7417},
        {"emotion": "SAD", "gt_norm": 1.577, "vanilla_norm": 3.733, "overshoot": 2.37, "vanilla_cos": 0.1627, "b3_val_cos": 0.2012},
    ]

    bundle = {
        "gt_upper_bound": gt_check,
        "ablation_table": ablation_table,
        "root_cause_diag": root_cause_diag,
        "umap_esp": umap_esp,
        "shot_curve_feature": shot_feat,
        "shot_curve_video": shot_vid,
        "chinese_crosslingual": cn_eval,
        "text_bridge_metrics": tb_metrics,
        "pareto_final": pareto_final,
        "prosody_curve": prosody_curve,
        "b3_history": b3_history,
        "rescue_meta": rescue_meta,
    }

    js_path = os.path.join(DATA_OUT, "dashboard_data.js")
    with open(js_path, "w", encoding="utf-8") as f:
        f.write("// Auto-generated real C-MET++ experimental data bundle (100% offline)\n")
        f.write("window.CMETPP_DATA = ")
        json.dump(bundle, f, ensure_ascii=False)
        f.write(";\n")
    print(f"Bundled all real experiment data -> {js_path} ({os.path.getsize(js_path)/1e3:.1f} KB)")


def main():
    os.makedirs(VID_OUT, exist_ok=True)
    print("=== STEP 1: Synthesizing 12 Chinese AI TA Voice Clips ===")
    wav_map = asyncio.run(synth_quiz_audios())
    print(f"Synthesized {len(wav_map)} Chinese wavs.")

    device = torch.device("cuda")
    audio2lip, gen, conn_van, T_win = load_cmet_models(device)
    _, _, conn_b3, _ = load_cmet_models(device)
    conn_b3 = load_b3_connector(conn_b3)

    repo_e2v = torch.load(os.path.join(CACHE_DIR, "repo_e2v.pt"), map_location="cpu")
    m_neu = repo_e2v["MEAD/neutral"]["feats"].mean(dim=0)
    mtr = ManifoldTrustRegion.from_cache(tau_soft=4.2, tau_max=5.2, max_delta_norm=6.0)

    # Emotion semantic vectors (clean MEAD + Gemini)
    def emo_vec(key):
        return repo_e2v[key]["feats"].mean(dim=0) - m_neu

    v_neu = torch.zeros_like(m_neu)
    v_hap = emo_vec("MEAD/happy")
    v_ang = emo_vec("MEAD/angry")
    v_sad = emo_vec("MEAD/sad")
    v_sur = emo_vec("MEAD/surprised")
    v_cha = emo_vec("gemini/charismatic")
    v_emp = emo_vec("gemini/empathetic")
    v_sar = emo_vec("gemini/sarcastic")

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

    # Pre-load neutral driving pose base (W009_038.mp4) and extract its ED_neu once
    drv_mp4_base = os.path.join(CMET_ROOT, "asset/video/W009_038.mp4")
    drv_wav_base = os.path.join(CMET_ROOT, "asset/audio/W009_038.wav")
    pose_base, fps = vid_preprocessing(drv_mp4_base)  # (1, 175, 3, 256, 256)
    with torch.no_grad():
        ed_chunks = []
        for i in range(0, pose_base.size(1), 16):
            ec, _, _ = gen.compute_alpha_D(pose_base[0, i:i + 16].to(device))
            ed_chunks.append(ec.cpu())
        ED_neu_base = torch.cat(ed_chunks, dim=0)  # (175, 10)

    img_man = img_preprocessing(os.path.join(CMET_ROOT, "asset/identity/ChatGPT_man3_crop.png"), 256).to(device)
    img_ta = img_preprocessing(os.path.join(CMET_ROOT, "asset/identity/ChatGPT_woman2_crop.png"), 256).to(device)

    def render_cmetpp_clip(img_src, wav_path, e2v_or_traj, out_name, alpha=1.20, prosody_beta=0.25,
                           use_b3=True, use_track_b=True):
        out_mp4 = os.path.join(VID_OUT, out_name)
        if os.path.exists(out_mp4) and os.path.getsize(out_mp4) > 20000:
            print(f"  [skip existing] {out_name}")
            return
        audio, audio_bs, audio_T = audio_preprocessing(wav_path, device=str(device))
        lip_vid = conv_feat(audio2lip(audio, audio_bs, audio_T)[0], k_size=3, sigma=1).to(device)
        T_len = lip_vid.size(0)

        pose_ext = pingpong_extend(pose_base, T_len, dim=1).to(device)
        ed_neu_ext = pingpong_extend(ED_neu_base, T_len, dim=0)
        pros = extract_prosody_envelope(wav_path, T_len, fps=float(fps))
        conn_use = conn_b3 if use_b3 else conn_van

        # If e2v_or_traj is a list of keyframes, build frame-level trajectory!
        if isinstance(e2v_or_traj, list):
            e2v_in = build_temporal_emotion_trajectory(e2v_or_traj, num_frames=T_len)
        else:
            e2v_in = e2v_or_traj

        if use_track_b:
            exp_base, _, _ = predict_cmet_exp_smooth(
                ed_neu_ext, e2v_in, conn_use, T_win, device,
                stride=2, smooth_sigma=1.0, prosody_centered=None, prosody_beta=0.0, alpha=alpha
            )
            exp_safe = mtr.project(exp_base.cpu(), ed_neu_ext)
            gate = torch.from_numpy(
                np.clip(1.0 + prosody_beta * pros["prosody_centered"], 1.0 - prosody_beta, 1.0 + prosody_beta)
            ).float()
            exp_seq = ed_neu_ext + gate.unsqueeze(-1) * (exp_safe - ed_neu_ext)
        else:
            exp_v = predict_cmet_exp_vanilla(ed_neu_ext, e2v_in, conn_use, T_win, device).cpu()
            exp_seq = ed_neu_ext + alpha * (exp_v - ed_neu_ext)

        vid_t = render_frames(gen, img_src, lip_vid, pose_ext, exp_seq, device)
        web_encode_mp4(vid_t, wav_path, out_mp4, fps=float(fps))
        print(f"  Rendered {out_name} ({T_len} frames, {os.path.getsize(out_mp4)/1e3:.0f} KB)")

    print("\n=== STEP 2: Copying & Web-Encoding Top CREMA-D Rescue Cases ===")
    rescues = json.load(open(os.path.join(OUT_ROOT, "rescue_cases.json")))
    rescue_meta = {}
    for key, out_prefix in [("10shot_ANG", "lab_ang"), ("10shot_DIS", "lab_dis"), ("1shot_top", "lab_1shot")]:
        items = rescues.get(key, [])
        if not items:
            continue
        top = items[0]
        web_transcode_existing(os.path.join(PROJECT_ROOT, top["van_video"]), os.path.join(VID_OUT, f"{out_prefix}_van.mp4"))
        web_transcode_existing(os.path.join(PROJECT_ROOT, top["pp_video"]), os.path.join(VID_OUT, f"{out_prefix}_pp.mp4"))
        web_transcode_existing(os.path.join(PROJECT_ROOT, top["gt_video"]), os.path.join(VID_OUT, f"{out_prefix}_gt.mp4"))
        rescue_meta[out_prefix] = {
            "src_id": top["src_id"],
            "gt_emotion": top["gt_emotion"],
            "van_pred": top["van_pred"],
            "pp_pred": top["pp_pred"],
            "pp_conf": round(top["pp_conf"], 3),
        }
        print(f"  Packaged rescue {out_prefix}: {top['src_id']} ({top['gt_emotion']}) Van->{top['van_pred']} vs C-MET++->{top['pp_pred']}")

    print("\n=== STEP 3: Rendering Tab 2 Intensity Slider (alpha=0.0..1.5, Vanilla vs C-MET++ Final) ===")
    for a in [0.0, 0.5, 0.8, 1.0, 1.3, 1.5]:
        render_cmetpp_clip(img_man, drv_wav_base, v_hap, f"slider_van_{a:.1f}.mp4",
                           alpha=a, use_b3=False, use_track_b=False)
        render_cmetpp_clip(img_man, drv_wav_base, v_hap, f"slider_pp_{a:.1f}.mp4",
                           alpha=a, prosody_beta=0.22, use_b3=True, use_track_b=True)

    print("\n=== STEP 4: Rendering Tab 2 Zero-Shot Chinese Text Presets (6 emotions) ===")
    zh_presets = [
        ("lab_txt_happy.mp4",       "特别开心，笑得合不拢嘴",             1.20),
        ("lab_txt_angry.mp4",       "非常生气愤怒，严厉批评",             1.25),
        ("lab_txt_surprised.mp4",   "又惊讶又震惊，完全没想到",           1.15),
        ("lab_txt_charismatic.mp4", "充满魅力、自信从容地赞赏同学",       1.15),
        ("lab_txt_empathetic.mp4",  "温柔安慰、有点心疼的共情神情",       1.15),
        ("lab_txt_sarcastic.mp4",   "阴阳怪气的调侃表情，单侧挑嘴角冷笑", 1.20),
    ]
    for fname, prompt, a in zh_presets:
        render_cmetpp_clip(img_man, drv_wav_base, encode_text(prompt), fname, alpha=a, prosody_beta=0.25)

    print("\n=== STEP 5: Rendering Tab 2 Emotion Mixer & 4-Stage Trajectory ===")
    render_cmetpp_clip(img_man, drv_wav_base, blend_emotions_slerp([v_cha, v_hap], [0.6, 0.4], 11.037),
                       "mix_charisma60_happy40.mp4", alpha=1.20)
    render_cmetpp_clip(img_man, drv_wav_base, blend_emotions_slerp([v_sar, v_sur], [0.7, 0.3], 11.037),
                       "mix_sarcastic70_surprised30.mp4", alpha=1.20)
    render_cmetpp_clip(img_man, drv_wav_base, blend_emotions_slerp([v_emp, v_hap], [0.5, 0.5], 11.037),
                       "mix_empathy50_happy50.mp4", alpha=1.15)
    render_cmetpp_clip(img_man, drv_wav_base,
                       [(0.0, v_neu), (0.32, v_hap), (0.66, v_sur), (1.0, v_sar)],
                       "mix_trajectory_4stage.mp4", alpha=1.20)

    print("\n=== STEP 6: Rendering Opening Teaser + All 11 Classroom AI TA Quiz Videos (Chinese!) ===")
    # Opening Teaser: Happy -> Surprised -> Sarcastic dynamic trajectory
    render_cmetpp_clip(img_ta, wav_map["teaser_ai_ta_intro"],
                       [(0.0, v_hap), (0.50, v_sur), (1.0, v_sar)],
                       "teaser_ai_ta_intro.mp4", alpha=1.20, prosody_beta=0.28)

    # Quiz Q1-Q3 right / wrong
    render_cmetpp_clip(img_ta, wav_map["quiz_q1_right"], v_hap, "quiz_q1_right.mp4", alpha=1.20, prosody_beta=0.28)
    render_cmetpp_clip(img_ta, wav_map["quiz_q1_wrong"], v_emp, "quiz_q1_wrong.mp4", alpha=1.15, prosody_beta=0.25)
    render_cmetpp_clip(img_ta, wav_map["quiz_q2_right"], v_cha, "quiz_q2_right.mp4", alpha=1.20, prosody_beta=0.25)
    render_cmetpp_clip(img_ta, wav_map["quiz_q2_wrong"],
                       [(0.0, v_sad), (0.42, v_sad), (0.65, v_sur), (1.0, v_sur)],
                       "quiz_q2_wrong.mp4", alpha=1.20, prosody_beta=0.28)
    render_cmetpp_clip(img_ta, wav_map["quiz_q3_right"], v_hap, "quiz_q3_right.mp4", alpha=1.35, prosody_beta=0.30)
    render_cmetpp_clip(img_ta, wav_map["quiz_q3_wrong"], v_sar, "quiz_q3_wrong.mp4", alpha=1.25, prosody_beta=0.25)

    # Quiz Q4 custom order finale (5 recipes!)
    render_cmetpp_clip(img_ta, wav_map["quiz_q4_charisma_happy"],
                       blend_emotions_slerp([v_cha, v_hap], [0.6, 0.4], 11.037),
                       "quiz_q4_charisma_happy.mp4", alpha=1.20, prosody_beta=0.26)
    render_cmetpp_clip(img_ta, wav_map["quiz_q4_sarcastic"], v_sar,
                       "quiz_q4_sarcastic.mp4", alpha=1.25, prosody_beta=0.26)
    render_cmetpp_clip(img_ta, wav_map["quiz_q4_sarcastic_surprised"],
                       blend_emotions_slerp([v_sar, v_sur], [0.7, 0.3], 11.037),
                       "quiz_q4_sarcastic_surprised.mp4", alpha=1.22, prosody_beta=0.28)
    render_cmetpp_clip(img_ta, wav_map["quiz_q4_empathy"], v_emp,
                       "quiz_q4_empathy.mp4", alpha=1.15, prosody_beta=0.25)
    render_cmetpp_clip(img_ta, wav_map["quiz_q4_excited_happy"], v_hap,
                       "quiz_q4_excited_happy.mp4", alpha=1.35, prosody_beta=0.30)

    print("\n=== STEP 7: Building Offline dashboard_data.js ===")
    build_dashboard_data_js(rescue_meta)
    print("ALL WEB APP VIDEO & DATA ASSETS READY!")


if __name__ == "__main__":
    main()
