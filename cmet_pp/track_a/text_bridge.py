"""
Track A2: Zero-Shot Multilingual Text-to-Emotion Bridge (Chinese + English -> emotion2vec R^1024).

Maps arbitrary Chinese or English emotion descriptions (basic, extended, or composite)
into the 1024-d purified emotion2vec semantic vector space via:
  1. Frozen multilingual encoder: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 (384-d)
  2. Regularized Ridge + Cosine-Aligned MLP adapter (384 -> 1024) trained on bilingual prompts
     paired with MEAD (8 basic) + Gemini (6 extended) purified emotion semantic vectors.
  3. Supports pure 0-shot text control AND gated Audio + Text fusion.
"""

import os
from pathlib import Path
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
CACHE_DIR = os.path.join(PROJECT_ROOT, "cmet_pp/cache")
OUT_A_DIR = os.path.join(PROJECT_ROOT, "cmet_pp/track_a/artifacts")
ENCODER_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# Rich bilingual (EN + ZH) prompt bank covering all 14 MEAD + Gemini emotions
BILINGUAL_PROMPTS = {
    "MEAD/happy": [
        "happy and joyful smile", "cheerful excited happiness", "warm bright happy expression",
        "laughing with delight and joy", "very happy, smiling broadly", "pleased and upbeat",
        "开心愉悦的笑容", "非常高兴，满脸灿烂的笑", "欣喜雀跃、开心兴奋的表情",
        "温暖阳光的微笑", "心情大好，眉开眼笑", "喜悦欢快地说话",
    ],
    "MEAD/angry": [
        "angry and furious", "mad, shouting in anger", "intense rage and frustration",
        "frowning deeply with anger", "hostile furious expression", "annoyed and angry tone",
        "愤怒生气的表情", "非常生气，眉头紧锁发火", "暴怒严厉地斥责",
        "气愤恼火、充满怒意", "怒气冲冲地说话", "强烈不满和愤怒",
    ],
    "MEAD/sad": [
        "sad and sorrowful", "melancholy and depressed", "grief, downcast and tearful",
        "heartbroken, feeling very sad", "gloomy and disappointed", "lonely sorrowful expression",
        "悲伤难过的表情", "低落沮丧，快要哭出来", "伤心失落、满脸愁容",
        "郁闷委屈地诉说", "痛苦悲哀的语气", "很难过、垂头丧气",
    ],
    "MEAD/fear": [
        "fearful and scared", "terrified, wide-eyed panic", "anxious, nervous and afraid",
        "frightened by sudden danger", "worried and fearful expression", "trembling with fear",
        "害怕恐惧的表情", "惊恐万分，瞪大眼睛紧张", "非常害怕、焦虑不安",
        "担惊受怕、慌张恐惧", "心里发毛、畏惧害怕", "吓坏了的惊慌神情",
    ],
    "MEAD/disgusted": [
        "disgusted and repulsed", "grossed out, wrinkling nose in disgust", "strong revulsion and distaste",
        "sickened and revolted", "unpleasant disgust expression", "eww, totally disgusted",
        "厌恶恶心的表情", "嫌弃反胃，皱眉撇嘴", "非常讨厌、极度厌恶",
        "露出鄙夷和恶心的神情", "令人作呕的嫌弃感", "满脸厌烦和排斥",
    ],
    "MEAD/surprised": [
        "surprised and astonished", "shocked, raised eyebrows wide open eyes", "amazed by unexpected news",
        "startled and stunned", "wow, totally surprised expression", "disbelief and sudden surprise",
        "惊讶震惊的表情", "大吃一惊，挑眉张嘴", "非常意外、目瞪口呆",
        "惊喜又震惊的神态", "难以置信的惊愕表情", "突然被吓一跳的惊讶",
    ],
    "MEAD/contempt": [
        "contemptuous and disdainful", "scornful superiority, looking down on someone",
        "smug arrogance and condescension", "dismissive sneer of contempt", "cold scorn",
        "轻蔑不屑的表情", "傲慢鄙视，看不起人", "冷笑轻视、充满优越感",
        "满脸不屑一顾的傲慢", "高高在上的鄙夷神情", "嫌弃轻蔑地瞥一眼",
    ],
    "MEAD/neutral": [
        "neutral and calm", "plain emotionless expression", "objective matter-of-fact tone",
        "relaxed normal everyday face", "calm composed neutral", "no strong emotion",
        "平静中性的表情", "正常自然、没有情绪波动", "冷静客观地陈述事实",
        "面无表情的日常状态", "平和淡定的普通神态", "不喜不悲的中性语气",
    ],
    "gemini/sarcastic": [
        "sarcastic and mocking", "ironic teasing smirk on one side", "dry witty sarcasm",
        "playfully cynical and snarky", "sarcastic eyebrow raise with half smile", "oh really, how ironic",
        "阴阳怪气的调侃表情", "讽刺挖苦，单侧挑嘴角冷笑", "带着戏谑和反讽的语气",
        "半笑不笑地吐槽调侃", "意味深长地反话正说", "有点欠揍的讽刺微笑",
    ],
    "gemini/charismatic": [
        "charismatic and confident", "charming inspiring leader smile", "magnetic self-assured presence",
        "persuasive warm confident energy", "poised charismatic speaker", "confident admiring approval",
        "充满魅力与自信的表情", "从容大气、极具感染力的微笑", "自信赞赏、游刃有余的演讲者气质",
        "迷人而坚定的鼓励眼神", "极具亲和力和领导魅力的神情", "笃定自信地赞许点头",
    ],
    "gemini/empathetic": [
        "empathetic and compassionate", "gentle understanding and caring", "warm comforting sympathy",
        "soft concerned supportive expression", "kindly listening with empathy", "tender consolation",
        "温柔共情与安慰的表情", "体贴关切、微微皱眉地理解对方", "温暖善解人意的同情神态",
        "柔和包容地鼓励安抚", "充满同理心的关怀语气", "轻声安慰、满眼理解",
    ],
    "gemini/romantic": [
        "romantic and affectionate", "loving tender gaze with soft smile", "intimate sweet fondness",
        "warm adoration and romance", "gentle dreamy loving expression", "sweet heartfelt affection",
        "浪漫深情的表情", "含情脉脉、温柔爱慕的微笑", "甜蜜宠溺地注视着对方",
        "充满爱意和心动的感觉", "柔情似水的浪漫神态", "深情款款地轻声细语",
    ],
    "gemini/envious": [
        "envious and jealous", "bitter jealousy watching others succeed", "resentful envy",
        "covetous sidelong glance", "jealous sour expression", "grudging envy",
        "嫉妒眼红的表情", "酸溜溜地羡慕嫉妒", "心里不平衡的怨怼与嫉妒",
        "眼神发酸、充满妒意", "羡慕到发酸的微妙神情", "暗暗嫉妒别人",
    ],
    "gemini/desirous": [
        "desirous and longing", "eager yearning and craving", "passionate intense desire",
        "fascinated, wanting something badly", "hungry anticipation and longing", "deeply tempted",
        "渴望向往的表情", "充满期待与强烈渴望", "跃跃欲试、垂涎向往的神态",
        "满眼憧憬和迫切想要", "热烈期盼的渴望眼神", "按捺不住的向往与心动",
    ],
}


class TextToEmotionBridge(nn.Module):
    def __init__(self, in_dim: int = 384, out_dim: int = 1024, hidden_dim: int = 512):
        super().__init__()
        self.ridge_W = nn.Parameter(torch.zeros(in_dim, out_dim), requires_grad=False)
        self.ridge_b = nn.Parameter(torch.zeros(out_dim), requires_grad=False)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hidden_dim, out_dim),
        )
        self.alpha_mlp = nn.Parameter(torch.tensor(0.35))
        self.target_norm = 11.037

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_n = F.normalize(x, dim=-1)
        base = x_n @ self.ridge_W + self.ridge_b
        out = base + self.alpha_mlp * self.mlp(x_n)
        return out

    @torch.no_grad()
    def predict_delta(self, text_emb: torch.Tensor, calibrate_norm: bool = True,
                      neutral_threshold: float = 1.5) -> torch.Tensor:
        out = self.forward(text_emb)
        if calibrate_norm:
            norms = out.norm(dim=-1, keepdim=True)
            # Keep near-zero neutral vectors small; calibrate emotional vectors to MEAD norm
            scale = torch.where(norms > neutral_threshold, self.target_norm / norms.clamp(min=1e-6), torch.ones_like(norms))
            out = out * scale
        return out


def fit_bridge(X_text: torch.Tensor, Y_e2v: torch.Tensor, ridge_lambda: float = 2.0,
               epochs: int = 350, lr: float = 2e-3, target_norm: float = 11.037) -> TextToEmotionBridge:
    X_n = F.normalize(X_text.float(), dim=-1)
    Y = Y_e2v.float()
    N, D_in = X_n.shape
    D_out = Y.shape[1]

    # Closed-form Ridge anchor (strong zero-shot linear generalization!)
    X_aug = torch.cat([X_n, torch.ones(N, 1)], dim=1)
    reg = ridge_lambda * torch.eye(D_in + 1)
    reg[-1, -1] = 1e-4
    W_aug = torch.linalg.solve(X_aug.T @ X_aug + reg, X_aug.T @ Y)  # (D_in+1, D_out)

    model = TextToEmotionBridge(D_in, D_out, hidden_dim=512)
    model.ridge_W.copy_(W_aug[:-1])
    model.ridge_b.copy_(W_aug[-1])
    model.target_norm = float(target_norm)

    # Lightweight residual MLP refinement with MSE + Cosine alignment loss
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    non_zero = (Y.norm(dim=-1) > 1.0)
    model.train()
    for _ in range(epochs):
        pred = model(X_n)
        loss_mse = F.mse_loss(pred, Y)
        loss_cos = (1.0 - F.cosine_similarity(pred[non_zero], Y[non_zero], dim=-1)).mean()
        loss = loss_mse + 5.0 * loss_cos
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    return model


def train_and_evaluate_bridge():
    os.makedirs(OUT_A_DIR, exist_ok=True)
    from sentence_transformers import SentenceTransformer

    repo = torch.load(os.path.join(CACHE_DIR, "repo_e2v.pt"), map_location="cpu")
    m_neu = repo["MEAD/neutral"]["feats"].mean(dim=0)

    # Compute clean target semantic delta for each of the 14 emotions
    emo_targets = {}
    for key in BILINGUAL_PROMPTS:
        if key == "MEAD/neutral":
            emo_targets[key] = torch.zeros_like(m_neu)
        else:
            emo_targets[key] = repo[key]["feats"].mean(dim=0) - m_neu

    print(f"Loading multilingual text encoder: {ENCODER_NAME}")
    st_model = SentenceTransformer(ENCODER_NAME, device="cpu")

    # Encode all prompts
    all_texts, all_keys, all_langs = [], [], []
    for key, prompts in BILINGUAL_PROMPTS.items():
        for i, p in enumerate(prompts):
            all_texts.append(p)
            all_keys.append(key)
            all_langs.append("en" if i < 6 else "zh")

    X_all = torch.from_numpy(st_model.encode(all_texts, normalize_embeddings=True)).float()
    Y_all = torch.stack([emo_targets[k] for k in all_keys], dim=0)

    # === 1. Cross-Lingual Zero-Shot Test (Train EN only -> Test ZH only!) ===
    en_idx = [i for i, l in enumerate(all_langs) if l == "en"]
    zh_idx = [i for i, l in enumerate(all_langs) if l == "zh"]
    en_bridge = fit_bridge(X_all[en_idx], Y_all[en_idx], ridge_lambda=2.0, epochs=250)

    non_neu_keys = [k for k in BILINGUAL_PROMPTS if k != "MEAD/neutral"]
    proto_mat = F.normalize(torch.stack([emo_targets[k] for k in non_neu_keys]), dim=-1)
    key2idx = {k: i for i, k in enumerate(non_neu_keys)}

    with torch.no_grad():
        pred_zh = en_bridge(X_all[zh_idx])
    zh_cos, zh_top1, zh_top3 = [], [], []
    for j, orig_i in enumerate(zh_idx):
        k = all_keys[orig_i]
        if k == "MEAD/neutral":
            continue
        p = pred_zh[j]
        t = Y_all[orig_i]
        zh_cos.append(F.cosine_similarity(p[None], t[None]).item())
        sims = (F.normalize(p[None], dim=-1) @ proto_mat.T)[0]
        ranked = torch.argsort(sims, descending=True).tolist()
        zh_top1.append(int(ranked[0] == key2idx[k]))
        zh_top3.append(int(key2idx[k] in ranked[:3]))

    print("\n=== Cross-Lingual Zero-Shot Transfer (Trained on EN prompts ONLY -> Tested on ZH prompts) ===")
    print(f"  ZH Mean Cosine: {np.mean(zh_cos):.4f} | Top-1 Retrieval (13-class): {np.mean(zh_top1)*100:.1f}% | Top-3: {np.mean(zh_top3)*100:.1f}%")

    # === 2. Leave-One-Emotion-Out Zero-Shot Test (Unseen Extended Emotions!) ===
    held_out_emos = ["gemini/sarcastic", "gemini/charismatic", "gemini/empathetic", "MEAD/happy", "MEAD/angry"]
    loeo_results = {}
    print("\n=== Leave-One-Emotion-Out Zero-Shot Generalization ===")
    for hold_k in held_out_emos:
        tr_idx = [i for i, k in enumerate(all_keys) if k != hold_k]
        te_idx = [i for i, k in enumerate(all_keys) if k == hold_k]
        b_loeo = fit_bridge(X_all[tr_idx], Y_all[tr_idx], ridge_lambda=3.0, epochs=150)
        with torch.no_grad():
            p_te = b_loeo(X_all[te_idx])
        cos_val = F.cosine_similarity(p_te, Y_all[te_idx], dim=-1).mean().item()
        loeo_results[hold_k] = round(cos_val, 4)
        print(f"  Held-out {hold_k:20s}: Zero-Shot Cosine = {cos_val:.4f}")

    # === 3. Fit Full Production Bilingual Bridge (All 14 emotions, EN + ZH) ===
    full_bridge = fit_bridge(X_all, Y_all, ridge_lambda=1.5, epochs=350, target_norm=11.037)
    # Test on unseen free-form bilingual descriptions (like live classroom prompts!)
    novel_prompts = [
        ("带点调侃和阴阳怪气的微笑", "gemini/sarcastic"),
        ("充满魅力、自信从容地赞赏同学", "gemini/charismatic"),
        ("温柔安慰、有点心疼的共情神情", "gemini/empathetic"),
        ("特别开心，笑得合不拢嘴", "MEAD/happy"),
        ("非常生气愤怒，严厉批评", "MEAD/angry"),
        ("又惊讶又震惊，完全没想到", "MEAD/surprised"),
        ("sad and disappointed", "MEAD/sad"),
        ("sarcastic and playfully mocking", "gemini/sarcastic"),
    ]
    X_nov = torch.from_numpy(st_model.encode([t for t, _ in novel_prompts], normalize_embeddings=True)).float()
    with torch.no_grad():
        P_nov = full_bridge.predict_delta(X_nov)

    print("\n=== Novel Free-Form Bilingual Prompts -> Nearest Emotion Prototype ===")
    novel_log = []
    for j, (txt, expected) in enumerate(novel_prompts):
        sims = (F.normalize(P_nov[j:j+1], dim=-1) @ proto_mat.T)[0]
        top_idx = int(sims.argmax().item())
        top_emo = non_neu_keys[top_idx]
        exp_cos = float(sims[key2idx[expected]].item())
        print(f"  '{txt}' -> Top1={top_emo} (cos={sims[top_idx]:.3f}, expected={expected} cos={exp_cos:.3f})")
        novel_log.append({"prompt": txt, "expected": expected, "top1": top_emo,
                          "top1_cos": round(float(sims[top_idx]), 4), "expected_cos": round(exp_cos, 4)})

    bridge_path = os.path.join(OUT_A_DIR, "text_bridge.pt")
    torch.save({
        "encoder_name": ENCODER_NAME,
        "state_dict": full_bridge.state_dict(),
        "target_norm": full_bridge.target_norm,
        "emo_targets": emo_targets,
        "metrics": {
            "en2zh_zero_shot_cos": round(float(np.mean(zh_cos)), 4),
            "en2zh_top1_acc": round(float(np.mean(zh_top1)) * 100.0, 2),
            "en2zh_top3_acc": round(float(np.mean(zh_top3)) * 100.0, 2),
            "loeo_zero_shot_cos": loeo_results,
            "novel_prompts": novel_log,
        },
    }, bridge_path)
    print(f"\nSaved Text-to-Emotion Bridge -> {bridge_path}")


if __name__ == "__main__":
    train_and_evaluate_bridge()
