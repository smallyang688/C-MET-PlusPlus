"""
Step 5: Build all classroom interactive show & 6-character cross-domain audio tracks.
- Generates synthesized classic Gaokao-listening style piano motif + exam chime (pure numpy, zero copyright issues).
- Synthesizes clean, LUFS-normalized 16kHz mono WAVs for:
    * 6-character cross-domain showcase (Trump, Justin Sun, Doubao, Nailong, Naiwa, Naidan)
    * 《2026年全国多模态学习统一考试 · 听力部分》 (Intro + Q1/Q2/Q3 + Right/Wrong reactions + Bonus SLERP mixer)
- Saves editable manifest at assets_custom/show_scripts.json so the user can swap in the professor's
  real voice clip (or edit any line) with a single command!
"""

import os
from pathlib import Path
import json
import math
import asyncio
import subprocess
import numpy as np
import soundfile as sf
import edge_tts

PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
OUT_DIR = os.path.join(PROJECT_ROOT, "assets_custom/show_audio")
MANIFEST_PATH = os.path.join(PROJECT_ROOT, "assets_custom/show_scripts.json")
SR = 16000


def synth_piano_note(freq: float, dur: float, sr: int = SR, amp: float = 0.25):
    t = np.linspace(0, dur, int(sr * dur), endpoint=False)
    # Warm electric-piano harmonic blend + exponential decay
    sig = (
        1.0 * np.sin(2 * np.pi * freq * t)
        + 0.45 * np.sin(2 * np.pi * 2 * freq * t) * np.exp(-3.5 * t)
        + 0.18 * np.sin(2 * np.pi * 3 * freq * t) * np.exp(-6.0 * t)
    )
    attack = np.minimum(1.0, t / 0.012)
    decay = np.exp(-2.8 * t)
    fade_out = np.minimum(1.0, (dur - t) / 0.03)
    return (amp * sig * attack * decay * fade_out).astype(np.float32)


def make_gaokao_chime(kind: str = "intro") -> np.ndarray:
    """Classic Gaokao listening test style opening melody (Für Elise opening motif) or 2-tone exam bell."""
    if kind == "intro":
        # E5 D#5 E5 D#5 E5 B4 D5 C5 A4
        notes = [
            (659.25, 0.22), (622.25, 0.22), (659.25, 0.22), (622.25, 0.22),
            (659.25, 0.22), (493.88, 0.22), (587.33, 0.22), (523.25, 0.22),
            (440.00, 0.65),
        ]
        chunks = [synth_piano_note(f, d, amp=0.22) for f, d in notes]
        # Follow with crisp ding-dong bell
        chunks.append(np.zeros(int(SR * 0.15), dtype=np.float32))
        chunks.append(synth_piano_note(783.99, 0.28, amp=0.28))  # G5
        chunks.append(synth_piano_note(659.25, 0.45, amp=0.28))  # E5
        chunks.append(np.zeros(int(SR * 0.20), dtype=np.float32))
        return np.concatenate(chunks)
    else:
        # Short exam question ding-dong
        return np.concatenate([
            synth_piano_note(880.0, 0.20, amp=0.26),   # A5
            synth_piano_note(659.25, 0.38, amp=0.26),  # E5
            np.zeros(int(SR * 0.15), dtype=np.float32),
        ])


# Master script dictionary: key -> metadata
SHOW_SCRIPTS = {
    # === 6-Character Cross-Domain Showcase ===
    "demo_trump_phd_angry": {
        "character": "trump", "emotion": "angry", "lang": "en",
        "voice": "en-US-ChristopherNeural", "rate": "-4%", "pitch": "-8Hz", "chime": None,
        "text": "Listen folks, new rule: PhD students in America, NO internships! Zero! Everybody says it is a total disaster. Only C-MET plus plus can fix their faces right now!",
        "subtitle_zh": "听好了各位，新规出台：赴美读博禁止实习！零实习！大家都说简直灾难，现在只有 C-MET++ 能救救他们的表情了！",
    },
    "demo_trump_happy": {
        "character": "trump", "emotion": "happy", "lang": "en",
        "voice": "en-US-ChristopherNeural", "rate": "-2%", "pitch": "-4Hz", "chime": None,
        "text": "Tremendous! Truly historic multimodal research, the best emotion transfer anyone has ever seen. Believe me, you get an A plus!",
        "subtitle_zh": "太棒了！真正历史性的多模态研究，史上最强的情绪迁移，相信我，直接给 A+！",
    },
    "demo_justin_charisma": {
        "character": "justin_sun", "emotion": "charismatic", "lang": "zh",
        "voice": "zh-CN-YunxiNeural", "rate": "+8%", "pitch": "+2Hz", "chime": None,
        "text": "格局打开！做多模态情绪迁移，别人要十条棚拍音频，我们C-MET加加只需要一条音频甚至一句中文，直接把画质和准确率全拉满！",
        "subtitle_zh": "格局打开！别人要 10 条棚拍音频，我们 C-MET++ 只需 1 条音频甚至一句中文，画质与准确率全拉满！",
    },
    "demo_doubao_sarcastic": {
        "character": "doubao", "emotion": "sarcastic", "lang": "zh",
        "voice": "zh-CN-XiaoxiaoNeural", "rate": "+2%", "pitch": "+4Hz", "chime": None,
        "text": "哟，真厉害呢，原版模型一拉强度脸都崩了，居然还敢说自己跨数据集泛化好？让我单侧挑嘴角给你演个经典讽刺吧！",
        "subtitle_zh": "哟，真厉害呢，原版一拉强度脸就崩，还敢说跨数据集泛化好？让我单侧挑嘴角演个经典讽刺吧！",
    },
    "demo_nailong_happy": {
        "character": "nailong", "emotion": "happy", "lang": "zh",
        "voice": "zh-CN-YunxiaNeural", "rate": "+5%", "pitch": "+8Hz", "chime": None,
        "text": "哈哈哈哈！我是奶龙，我才是奶龙！连我这么圆的龙脸，C-MET加加都能让我开心大笑，是不是超级可爱呀！",
        "subtitle_zh": "哈哈哈哈！我是奶龙！连我这么圆的龙脸，C-MET++ 都能让我开心大笑，是不是超可爱呀！",
    },
    "demo_naiwa_angry": {
        "character": "naiwa", "emotion": "angry", "lang": "zh",
        "voice": "zh-CN-XiaoyiNeural", "rate": "+4%", "pitch": "-4Hz", "chime": None,
        "text": "我就这样抱起胳膊看着你！原版模型居然连我的脸都检测不到，现在有了C-MET加加，我可要严肃发火了啊！",
        "subtitle_zh": "我就这样抱起胳膊看着你！原版连我的脸都检测不到，现在有了 C-MET++，我可要严肃发火了啊！",
    },
    "demo_naidan_cry": {
        "character": "naidan", "emotion": "sad", "lang": "zh",
        "voice": "zh-CN-YunxiaNeural", "rate": "-6%", "pitch": "+12Hz", "chime": None,
        "text": "呜呜呜，我只是一颗没有鼻子、没有脖子、还被禁止实习的弱小奶蛋，别再卷啦，我快委屈哭出来了！",
        "subtitle_zh": "呜呜呜……我只是一颗没有鼻子、没有脖子、还被禁止实习的弱小奶蛋，快委屈哭出来了！",
    },

    # === Classroom Interactive Quiz: 《2026年全国多模态学习统一考试 · 听力部分》 ===
    "exam_intro": {
        "character": "doubao", "emotion": "charismatic", "lang": "zh", "slot": "teacher_voice",
        "voice": "zh-CN-YunyangNeural", "rate": "-4%", "pitch": "-2Hz", "chime": "intro",
        "text": "2026年全国多模态学习统一考试，听力部分现在开始。请助教和各位同学做好准备，接下来请听题，并现场作答。",
        "subtitle_zh": "【全国《多模态学习》统一考试 · 听力试音】请助教与各位同学做好准备，接下来请听题！",
    },
    "exam_q1_prompt": {
        "character": "trump", "emotion": "angry", "lang": "zh", "slot": "teacher_voice",
        "voice": "zh-CN-YunyangNeural", "rate": "-2%", "pitch": "-2Hz", "chime": "bell",
        "text": "第一题：刚刚特朗普先生宣布了赴美读博禁止实习的新规。请问，如果我们只输入一句中文描述，不提供任何英文参考音频，C-MET加加能否直接驱动他做出对应情绪？请助教作答！",
        "subtitle_zh": "第一题：只输入一句中文描述、不给英文参考音频，C-MET++ 能否直接驱动特朗普做出对应情绪？请助教作答！",
    },
    "exam_q1_right": {
        "character": "trump", "emotion": "happy", "lang": "en",
        "voice": "en-US-ChristopherNeural", "rate": "-2%", "pitch": "-4Hz", "chime": None,
        "text": "Fantastic answer, TA! Honestly, much smarter than my advisors! You definitely get an internship exemption and full marks today!",
        "subtitle_zh": "答得太棒了助教！比我的顾问聪明多了！特批你一份实习豁免权，今天展示直接满分！",
    },
    "exam_q1_wrong": {
        "character": "naidan", "emotion": "sad", "lang": "zh",
        "voice": "zh-CN-YunxiaNeural", "rate": "-6%", "pitch": "+12Hz", "chime": None,
        "text": "呜呜呜助教答错啦！连一颗没有鼻子的奶蛋都知道我们支持中英文零样本文本控情绪，英训中测余弦高达零点八九呢，我都要哭出来了！",
        "subtitle_zh": "呜呜呜助教答错啦！连没有鼻子的奶蛋都知道我们支持中英文零样本文本控情绪（余弦 0.89），快哭出来了！",
    },

    "exam_q2_prompt": {
        "character": "justin_sun", "emotion": "charismatic", "lang": "zh", "slot": "teacher_voice",
        "voice": "zh-CN-YunyangNeural", "rate": "-2%", "pitch": "-2Hz", "chime": "bell",
        "text": "第二题：当我们把成员A的特征提纯与成员B的舒适区围栏合体时，准确率反而从百分之四十四跌到了百分之三十七点三。请问，十维空间解剖出的真正元凶是什么？请助教作答！",
        "subtitle_zh": "第二题：A 与 B 免训练合体后准确率意外从 44% 跌到 37.3%，10 维几何解剖挖出的真正元凶是什么？",
    },
    "exam_q2_right": {
        "character": "justin_sun", "emotion": "happy", "lang": "zh",
        "voice": "zh-CN-YunxiNeural", "rate": "+8%", "pitch": "+4Hz", "chime": None,
        "text": "太专业了！一眼看穿原版模长过冲两倍多、愤怒方向偏了近九十度，加上没适配清洗特征的深层病灶！助教格局直接拉满，满分！",
        "subtitle_zh": "太专业了！一眼看穿原版 2.2× 过冲 + 87° 愤怒方向偏转 + 分布断层！助教格局直接拉满，满分！",
    },
    "exam_q2_wrong": {
        "character": "naiwa", "emotion": "angry", "lang": "zh",
        "voice": "zh-CN-XiaoyiNeural", "rate": "+5%", "pitch": "-4Hz", "chime": None,
        "text": "怎么能答错呢！我都抱起胳膊生气了！围栏只能拉住别崩脸，掰不直原版指歪的愤怒方向，必须做两分钟几何对齐微调才能彻底翻盘！",
        "subtitle_zh": "怎么能答错呢！我都抱起胳膊生气了！围栏只能拉住别崩脸，必须做 2 分钟几何对齐微调才能掰正方向！",
    },

    "exam_q3_prompt": {
        "character": "doubao", "emotion": "neutral", "lang": "zh", "slot": "teacher_voice",
        "voice": "zh-CN-YunyangNeural", "rate": "-2%", "pitch": "-2Hz", "chime": "bell",
        "text": "第三题，压轴思考题：既然现在的视频生成大模型很逼真，为什么不直接生成讽刺、共情等长尾情绪视频来监督训练，而要坚持跨模态语音迁移呢？请助教作答！",
        "subtitle_zh": "第三题（压轴科普）：为什么不直接用视频生成大模型生成讽刺/共情 OOD 视频来训练，而要坚持跨模态语音迁移？",
    },
    "exam_q3_right": {
        "character": "nailong", "emotion": "happy", "lang": "zh",
        "voice": "zh-CN-YunxiaNeural", "rate": "+5%", "pitch": "+8Hz", "chime": None,
        "text": "答对啦答对啦！因为模型需要同人同光照的严格成对差分，而声音情绪空间连续又便宜，加上防遗忘蒸馏就能零样本演活新情绪，助教太强啦！",
        "subtitle_zh": "答对啦！模型要严格成对干净差分，而声音情绪空间连续又便宜，加防遗忘蒸馏即可零样本泛化！助教太强啦！",
    },
    "exam_q3_wrong": {
        "character": "doubao", "emotion": "sarcastic", "lang": "zh",
        "voice": "zh-CN-XiaoxiaoNeural", "rate": "+2%", "pitch": "+4Hz", "chime": None,
        "text": "哎呀，压轴题有点超纲呢！没关系，我正好用论文里最经典的单侧挑嘴角讽刺表情，给您科普一下为什么合成视频会有微表情和视角漂移！",
        "subtitle_zh": "哎呀压轴题有点超纲呢~ 我正好用经典单侧挑嘴角讽刺表情，为您科普为什么合成视频易漂移！",
    },

    # === Bonus Live Custom Emotion Recipes (SLERP Mixer) ===
    "bonus_doubao_charisma": {
        "character": "doubao", "emotion": "mix_charisma_happy", "lang": "zh",
        "voice": "zh-CN-XiaoxiaoNeural", "rate": "+3%", "pitch": "+3Hz", "chime": None,
        "text": "已为您调配百分之六十自信魅力加百分之四十明媚开心！非常感谢老师和助教的精彩互动，祝《多模态学习》全体同学期末全拿满绩！",
        "subtitle_zh": "【现场点菜：60% 魅力 + 40% 开心】感谢老师和助教的精彩互动，祝大家《多模态学习》全拿满绩！",
    },
    "bonus_trump_sarcastic": {
        "character": "trump", "emotion": "mix_sarcastic_surprised", "lang": "en",
        "voice": "en-US-ChristopherNeural", "rate": "-3%", "pitch": "-6Hz", "chime": None,
        "text": "Whoa, seventy percent sarcasm plus thirty percent surprise! Vanilla C-MET collapses at one point five intensity, but C-MET plus plus stays rock solid. Unbelievable!",
        "subtitle_zh": "【现场点菜：70% 讽刺 + 30% 惊讶】原版拉到 1.5× 就崩脸，C-MET++ 居然稳如泰山，难以置信！",
    },
    "bonus_nailong_empathy": {
        "character": "nailong", "emotion": "empathetic", "lang": "zh",
        "voice": "zh-CN-YunxiaNeural", "rate": "-4%", "pitch": "+4Hz", "chime": None,
        "text": "切换温柔共情模式，知道大家期末赶大作业、调模型熬夜都很辛苦，奶龙给你一个大大的拥抱，后面一个月我们会继续冲出更酷的成果！",
        "subtitle_zh": "【现场点菜：100% 温柔共情】知道大家期末调模型很辛苦，奶龙给你大大的拥抱，后一个月继续冲！",
    },
    "bonus_justin_excited": {
        "character": "justin_sun", "emotion": "happy", "lang": "zh",
        "voice": "zh-CN-YunxiNeural", "rate": "+10%", "pitch": "+6Hz", "chime": None,
        "text": "拉满热烈开心模式！从全量一千五百四十六条测评到跨物种奶蛋驱动，我们把跨模态情绪迁移玩出了新高度！谢谢老师和各位同学！",
        "subtitle_zh": "【现场点菜：100% 热烈开心】从全量 1,546 评测到跨物种奶蛋驱动，把跨模态玩出新高度！谢谢大家！",
    },
}


async def synth_all():
    os.makedirs(OUT_DIR, exist_ok=True)
    for key, cfg in SHOW_SCRIPTS.items():
        wav_path = os.path.join(OUT_DIR, f"{key}.wav")
        mp3_tmp = os.path.join(OUT_DIR, f"{key}_raw.mp3")
        wav_tmp = os.path.join(OUT_DIR, f"{key}_raw.wav")
        comm = edge_tts.Communicate(
            text=cfg["text"],
            voice=cfg["voice"],
            rate=cfg["rate"],
            pitch=cfg["pitch"],
        )
        await comm.save(mp3_tmp)
        subprocess.run([
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", mp3_tmp,
            "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
            "-ar", str(SR), "-ac", "1", wav_tmp,
        ], check=True)
        os.remove(mp3_tmp)

        data, sr = sf.read(wav_tmp, dtype="float32")
        os.remove(wav_tmp)
        if cfg.get("chime"):
            chime = make_gaokao_chime(cfg["chime"])
            data = np.concatenate([chime, data])
        # Peak normalize gently to -1dB
        peak = float(np.max(np.abs(data))) if len(data) else 1.0
        if peak > 0.92:
            data = data * (0.92 / peak)
        sf.write(wav_path, data, SR)
        cfg["wav_path"] = os.path.relpath(wav_path, PROJECT_ROOT)
        cfg["duration_sec"] = round(len(data) / SR, 2)
        print(f"  [OK] {key:26s} ({cfg['character']:10s} | {cfg['emotion']:20s}) -> {cfg['duration_sec']:4.2f}s")

    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(SHOW_SCRIPTS, f, indent=2, ensure_ascii=False)
    print(f"\nSaved {len(SHOW_SCRIPTS)} show audios + manifest -> {MANIFEST_PATH}")


if __name__ == "__main__":
    asyncio.run(synth_all())
