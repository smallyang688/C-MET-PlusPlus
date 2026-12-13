"""
Generate a clean 24-clip Chinese emotional speech test set via edge-tts,
extract emotion2vec+large embeddings, and evaluate Zero-Shot Chinese -> English
emotion transfer (Raw 1-shot Chinese vs Track A1 ESP-purified Chinese).
"""

import os
from pathlib import Path
import asyncio
import json
import subprocess
import numpy as np
import torch
import torch.nn.functional as F
import edge_tts

import sys
PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, os.path.join(PROJECT_ROOT, "cmet_pp/track_a"))
from esp import EmotionSubspacePurifier

CN_DIR = os.path.join(PROJECT_ROOT, "cmet_pp/chinese_test")
CACHE_DIR = os.path.join(PROJECT_ROOT, "cmet_pp/cache")
OUT_A_DIR = os.path.join(PROJECT_ROOT, "cmet_pp/track_a/artifacts")

# Expressive Chinese test utterances across 6 emotions (4 clips each = 24 clips)
CN_ITEMS = [
    # Neutral (baseline anchor for Chinese speaker)
    ("neutral", "zh-CN-XiaoxiaoNeural", "今天下午两点我们在教学楼三楼讨论多模态大作业的实验进展。", "+0%", "+0Hz"),
    ("neutral", "zh-CN-XiaoxiaoNeural", "这份实验报告包含了数据集预处理和模型对比两个主要部分。", "+0%", "+0Hz"),
    ("neutral", "zh-CN-YunxiNeural", "请问这台服务器的显卡驱动和环境配置都已经准备好了吗？", "+0%", "+0Hz"),
    ("neutral", "zh-CN-YunxiNeural", "明天上午我们将按计划测试新模型的推理速度和准确率。", "+0%", "+0Hz"),
    # Happy
    ("happy", "zh-CN-XiaoxiaoNeural", "太棒啦！我们的实验指标一次就超过了基线，真是太开心了！", "+12%", "+18Hz"),
    ("happy", "zh-CN-XiaoxiaoNeural", "哈哈，不愧是老师，一眼就看穿了跨数据集域偏移的问题，太厉害了！", "+15%", "+22Hz"),
    ("happy", "zh-CN-YunxiNeural", "好消息！所有模型都顺利跑通，生成的视频效果简直惊艳全场！", "+12%", "+15Hz"),
    ("happy", "zh-CN-YunxiNeural", "太让人高兴了，今天这个演示绝对能拿到最高分！", "+15%", "+18Hz"),
    # Angry
    ("angry", "zh-CN-XiaoxiaoNeural", "太过分了！我都强调过多少遍了，为什么还是把参数改错了！", "+18%", "+10Hz"),
    ("angry", "zh-CN-XiaoxiaoNeural", "简直不可理喻！这么简单的错误怎么能一犯再犯！", "+20%", "+12Hz"),
    ("angry", "zh-CN-YunxiNeural", "够了！不要再找借口了，立刻把这个问题彻底解决掉！", "+18%", "+8Hz"),
    ("angry", "zh-CN-YunxiNeural", "这结果完全不能接受！你们到底有没有认真检查过数据！", "+16%", "+10Hz"),
    # Sad
    ("sad", "zh-CN-XiaoxiaoNeural", "唉，熬了整整两个通宵跑出来的结果，怎么还是这么不理想啊……", "-18%", "-15Hz"),
    ("sad", "zh-CN-XiaoxiaoNeural", "真的好难过，我觉得自己已经很努力了，可还是没能做好。", "-20%", "-18Hz"),
    ("sad", "zh-CN-YunxiNeural", "太遗憾了，明明只差最后一步，数据却全丢了……", "-16%", "-12Hz"),
    ("sad", "zh-CN-YunxiNeural", "算了吧，看来这次真的没希望了，心里空落落的。", "-18%", "-15Hz"),
    # Fear
    ("fear", "zh-CN-XiaoxiaoNeural", "天哪，刚才服务器突然断电了，我好害怕显卡和硬盘全烧坏了！", "+10%", "+20Hz"),
    ("fear", "zh-CN-XiaoxiaoNeural", "别过来，外面天这么黑，那个声音听起来太吓人了……", "+5%", "+18Hz"),
    ("fear", "zh-CN-YunxiNeural", "完了完了，离答辩只剩一小时，代码怎么突然报错了，我好慌！", "+15%", "+16Hz"),
    ("fear", "zh-CN-YunxiNeural", "快跑，前面好像塌方了，千万不要回头！", "+18%", "+18Hz"),
    # Surprised
    ("surprised", "zh-CN-XiaoxiaoNeural", "哇塞！真的假的？！仅用一句话就能让数字人做出这么逼真的表情？！", "+15%", "+25Hz"),
    ("surprised", "zh-CN-XiaoxiaoNeural", "天呐，完全没想到准确率竟然直接飙升了这么多！", "+12%", "+22Hz"),
    ("surprised", "zh-CN-YunxiNeural", "什么？！原论文居然需要十对音频才能稳定，这也太离谱了吧！", "+14%", "+20Hz"),
    ("surprised", "zh-CN-YunxiNeural", "哇！你看那个对比视频，变化竟然这么明显！", "+15%", "+22Hz"),
]


async def synth_all():
    os.makedirs(CN_DIR, exist_ok=True)
    paths = []
    for idx, (emo, voice, text, rate, pitch) in enumerate(CN_ITEMS):
        mp3_path = os.path.join(CN_DIR, f"{idx:02d}_{emo}.mp3")
        wav_path = os.path.join(CN_DIR, f"{idx:02d}_{emo}.wav")
        if not os.path.exists(wav_path):
            comm = edge_tts.Communicate(text=text, voice=voice, rate=rate, pitch=pitch)
            await comm.save(mp3_path)
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-i", mp3_path, "-ar", "16000", "-ac", "1", wav_path],
                check=True,
            )
            os.remove(mp3_path)
        paths.append((idx, emo, voice, text, wav_path))
    return paths


def main():
    items = asyncio.run(synth_all())
    print(f"Synthesized {len(items)} Chinese emotional speech clips in {CN_DIR}")

    from funasr import AutoModel
    model = AutoModel(model="iic/emotion2vec_plus_large", hub="hf", disable_update=True, disable_pbar=True)

    feats = []
    emos = []
    voices = []
    texts = []
    wav_paths = []
    for idx, emo, voice, text, wav_path in items:
        res = model.generate(wav_path, granularity="utterance", extract_embedding=True)
        feats.append(torch.from_numpy(np.asarray(res[0]["feats"], dtype=np.float32)))
        emos.append(emo)
        voices.append(voice)
        texts.append(text)
        wav_paths.append(wav_path)

    feats = torch.stack(feats, dim=0)  # (24, 1024)
    torch.save({
        "feats": feats, "emotions": emos, "voices": voices, "texts": texts, "wav_paths": wav_paths
    }, os.path.join(CACHE_DIR, "chinese_e2v.pt"))

    # Evaluate Cross-Lingual Zero-Shot Chinese -> English MEAD alignment (Raw 1-shot vs ESP 1-shot)
    repo = torch.load(os.path.join(CACHE_DIR, "repo_e2v.pt"), map_location="cpu")
    esp = EmotionSubspacePurifier.load(os.path.join(OUT_A_DIR, "esp_model.pt"))
    m_neu = repo["MEAD/neutral"]["feats"].mean(dim=0)

    target_emos = ["happy", "angry", "sad", "fear", "surprised"]
    mead_protos = torch.stack([repo[f"MEAD/{e}"]["feats"].mean(dim=0) - m_neu for e in target_emos])
    mead_protos_n = F.normalize(mead_protos, dim=-1)

    cn_neu_idx = [i for i, e in enumerate(emos) if e == "neutral"]
    cn_neu_mean = feats[cn_neu_idx].mean(dim=0)

    raw_cos, esp_cos, raw_acc, esp_acc = [], [], [], []
    per_emo_res = {}
    print("\n=== Cross-Lingual Zero-Shot Chinese -> English MEAD Semantic Alignment (1-Shot) ===")
    for ei, emo in enumerate(target_emos):
        idxs = [i for i, e in enumerate(emos) if e == emo]
        rc_e, ec_e, ra_e, ea_e = [], [], [], []
        for i in idxs:
            # 1-shot Chinese: clip i minus a same-voice or first Chinese neutral clip
            same_v_neu = [ni for ni in cn_neu_idx if voices[ni] == voices[i]][0]
            d_raw = feats[i] - feats[same_v_neu]
            # ESP cross-lingual purification: subtract Chinese neutral anchor, remove nuisance + align norm!
            d_esp = esp.purify_delta(feats[i] - cn_neu_mean, calibrate_norm=True, mode="subspace")

            c_r = F.cosine_similarity(d_raw[None], mead_protos[ei:ei+1]).item()
            c_e = F.cosine_similarity(d_esp[None], mead_protos[ei:ei+1]).item()
            p_r = int((F.normalize(d_raw[None], dim=-1) @ mead_protos_n.T).argmax().item() == ei)
            p_e = int((F.normalize(d_esp[None], dim=-1) @ mead_protos_n.T).argmax().item() == ei)
            rc_e.append(c_r); ec_e.append(c_e); ra_e.append(p_r); ea_e.append(p_e)
            raw_cos.append(c_r); esp_cos.append(c_e); raw_acc.append(p_r); esp_acc.append(p_e)
        per_emo_res[emo] = {
            "raw_cos": round(float(np.mean(rc_e)), 4),
            "esp_cos": round(float(np.mean(ec_e)), 4),
            "raw_acc": round(float(np.mean(ra_e)) * 100.0, 1),
            "esp_acc": round(float(np.mean(ea_e)) * 100.0, 1),
        }
        print(f"  CN {emo:10s}: Raw cos={np.mean(rc_e):.4f} (acc={np.mean(ra_e)*100:5.1f}%) -> "
              f"ESP cos={np.mean(ec_e):.4f} (acc={np.mean(ea_e)*100:5.1f}%)")

    summary = {
        "raw_mean_cos": round(float(np.mean(raw_cos)), 4),
        "esp_mean_cos": round(float(np.mean(esp_cos)), 4),
        "raw_top1_acc": round(float(np.mean(raw_acc)) * 100.0, 2),
        "esp_top1_acc": round(float(np.mean(esp_acc)) * 100.0, 2),
        "per_emotion": per_emo_res,
    }
    print("  OVERALL CN->EN:", summary)
    with open(os.path.join(OUT_A_DIR, "chinese_crosslingual.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
