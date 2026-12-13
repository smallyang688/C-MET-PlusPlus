#!/usr/bin/env python3
"""
Reusable CosyVoice2-0.5B zero-shot & instruct2 voice cloning utility.
Designed to run inside the isolated `cosyvoice` conda environment:
  conda run -n cosyvoice python cmet_pp/cosyvoice2_tts.py ...

Examples:
  # Single utterance (zero-shot)
  python cosyvoice2_tts.py \
      --mode zero_shot \
      --ref_wav /path/to/ref.wav \
      --ref_text "Exact transcript of reference audio." \
      --text "要合成的目标句子。" \
      --out /path/to/out.wav --seed 42

  # Single utterance (instruct2)
  python cosyvoice2_tts.py \
      --mode instruct2 \
      --ref_wav /path/to/ref.wav \
      --instruct "用自然、清晰、娓娓道来的大学课堂讲课语气朗读" \
      --text "要合成的目标句子。" \
      --out /path/to/out.wav --seed 42

  # Batch JSON manifest: [{"out": "...", "text": "...", "seed": 42, "speed": 1.0, "mode": "...", "instruct": "..."}]
  python cosyvoice2_tts.py \
      --ref_wav /path/to/ref.wav \
      --ref_text "Exact transcript." \
      --manifest /path/to/jobs.json
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Optional

PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
COSYVOICE_ROOT = os.path.join(PROJECT_ROOT, "CosyVoice")
DEFAULT_MODEL_DIR = os.path.join(COSYVOICE_ROOT, "pretrained_models", "CosyVoice2-0.5B")

if COSYVOICE_ROOT not in sys.path:
    sys.path.insert(0, COSYVOICE_ROOT)
matcha_path = os.path.join(COSYVOICE_ROOT, "third_party", "Matcha-TTS")
if matcha_path not in sys.path:
    sys.path.insert(0, matcha_path)

import numpy as np
import soundfile as sf
import torch


def set_seed(seed: int):
    from cosyvoice.utils.common import set_all_random_seed
    set_all_random_seed(seed)


def trim_silence(wav: np.ndarray, sr: int, top_db: float = 40.0, pad_sec: float = 0.04) -> np.ndarray:
    """Gently trim leading/trailing dead silence while preserving natural breath tail."""
    if len(wav) == 0:
        return wav
    peak = float(np.max(np.abs(wav)))
    if peak < 1e-6:
        return wav
    thresh = peak * (10.0 ** (-top_db / 20.0))
    idx = np.where(np.abs(wav) > thresh)[0]
    if len(idx) == 0:
        return wav
    pad = int(sr * pad_sec)
    start = max(0, int(idx[0]) - pad)
    end = min(len(wav), int(idx[-1]) + pad)
    out = wav[start:end].copy()
    # Short 8ms micro-fade to prevent clicks
    fade = min(int(sr * 0.008), len(out) // 4)
    if fade > 1:
        out[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        out[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return out


def loudnorm_wav(in_wav: str, out_wav: str, sr: int = 24000, target_lufs: float = -16.0):
    """Apply EBU R128 loudness normalization via ffmpeg."""
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", in_wav,
        "-af", f"loudnorm=I={target_lufs}:TP=-1.5:LRA=11",
        "-ac", "1", "-ar", str(sr),
        out_wav,
    ]
    subprocess.run(cmd, check=True)


class CosyVoice2Engine:
    def __init__(self, model_dir: str = DEFAULT_MODEL_DIR, fp16: bool = False, skip_wetext_download: bool = True):
        if skip_wetext_download:
            # Avoid 30s+ ModelScope HTTP 403 retry loop if wetext cache is incomplete
            wetext_cache = os.path.expanduser("~/.cache/modelscope/hub/pengzhendong/wetext/en/itn/verbalizer.fst")
            if not os.path.exists(wetext_cache):
                sys.modules["wetext"] = None
        from cosyvoice.cli.cosyvoice import CosyVoice2
        self.model_dir = model_dir
        self.model = CosyVoice2(model_dir, load_jit=False, load_trt=False, load_vllm=False, fp16=fp16)
        self.sample_rate = self.model.sample_rate

    def synthesize(
        self,
        text: str,
        ref_wav: str,
        ref_text: str = "",
        mode: str = "zero_shot",
        instruct: str = "",
        speed: float = 1.0,
        seed: int = 42,
        text_frontend: bool = True,
        trim: bool = True,
        stream: bool = False,
    ) -> np.ndarray:
        set_seed(seed)
        chunks = []
        if mode == "zero_shot":
            assert ref_text, "ref_text is required for zero_shot mode"
            gen = self.model.inference_zero_shot(
                tts_text=text,
                prompt_text=ref_text,
                prompt_wav=ref_wav,
                stream=stream,
                speed=speed,
                text_frontend=text_frontend,
            )
        elif mode == "instruct2":
            assert instruct, "instruct is required for instruct2 mode"
            inst = instruct if "<|endofprompt|>" in instruct else (instruct.rstrip() + "<|endofprompt|>")
            gen = self.model.inference_instruct2(
                tts_text=text,
                instruct_text=inst,
                prompt_wav=ref_wav,
                stream=stream,
                speed=speed,
                text_frontend=text_frontend,
            )
        elif mode == "cross_lingual":
            gen = self.model.inference_cross_lingual(
                tts_text=text,
                prompt_wav=ref_wav,
                stream=stream,
                speed=speed,
                text_frontend=text_frontend,
            )
        else:
            raise ValueError(f"Unsupported mode: {mode}")

        for out in gen:
            wav = out["tts_speech"].squeeze(0).detach().cpu().numpy().astype(np.float32)
            chunks.append(wav)

        if not chunks:
            raise RuntimeError(f"CosyVoice2 returned empty audio for text: {text}")
        audio = np.concatenate(chunks, axis=0)
        if trim:
            audio = trim_silence(audio, self.sample_rate)
        return audio

    def synthesize_to_file(
        self,
        out_wav: str,
        text: str,
        ref_wav: str,
        ref_text: str = "",
        mode: str = "zero_shot",
        instruct: str = "",
        speed: float = 1.0,
        seed: int = 42,
        text_frontend: bool = True,
        trim: bool = True,
        normalize_lufs: Optional[float] = None,
    ) -> float:
        audio = self.synthesize(
            text=text,
            ref_wav=ref_wav,
            ref_text=ref_text,
            mode=mode,
            instruct=instruct,
            speed=speed,
            seed=seed,
            text_frontend=text_frontend,
            trim=trim,
        )
        os.makedirs(os.path.dirname(os.path.abspath(out_wav)), exist_ok=True)
        if normalize_lufs is not None:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                tmp_path = tf.name
            try:
                sf.write(tmp_path, audio, self.sample_rate)
                loudnorm_wav(tmp_path, out_wav, sr=self.sample_rate, target_lufs=normalize_lufs)
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
        else:
            sf.write(out_wav, audio, self.sample_rate)
        return len(audio) / self.sample_rate


def main():
    parser = argparse.ArgumentParser(description="CosyVoice2-0.5B voice cloning CLI")
    parser.add_argument("--model_dir", default=DEFAULT_MODEL_DIR)
    parser.add_argument("--fp16", action="store_true", default=False)
    parser.add_argument("--no_fp16", action="store_false", dest="fp16")
    parser.add_argument("--mode", default="zero_shot", choices=["zero_shot", "instruct2", "cross_lingual"])
    parser.add_argument("--ref_wav", required=True)
    parser.add_argument("--ref_text", default="")
    parser.add_argument("--instruct", default="")
    parser.add_argument("--text", default="")
    parser.add_argument("--out", default="")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_frontend", action="store_true")
    parser.add_argument("--no_trim", action="store_true")
    parser.add_argument("--lufs", type=float, default=None, help="Optional LUFS target (e.g., -16)")
    parser.add_argument("--manifest", default="", help="JSON file of batch synthesis jobs")
    args = parser.parse_args()

    engine = CosyVoice2Engine(model_dir=args.model_dir, fp16=args.fp16)

    if args.manifest:
        with open(args.manifest, "r", encoding="utf-8") as f:
            jobs = json.load(f)
        for idx, job in enumerate(jobs):
            dur = engine.synthesize_to_file(
                out_wav=job["out"],
                text=job["text"],
                ref_wav=job.get("ref_wav", args.ref_wav),
                ref_text=job.get("ref_text", args.ref_text),
                mode=job.get("mode", args.mode),
                instruct=job.get("instruct", args.instruct),
                speed=float(job.get("speed", args.speed)),
                seed=int(job.get("seed", args.seed)),
                text_frontend=bool(job.get("text_frontend", not args.no_frontend)),
                trim=bool(job.get("trim", not args.no_trim)),
                normalize_lufs=job.get("lufs", args.lufs),
            )
            print(f"[{idx+1}/{len(jobs)}] {dur:5.2f}s -> {job['out']}")
    else:
        assert args.text and args.out, "Provide --text and --out, or --manifest"
        dur = engine.synthesize_to_file(
            out_wav=args.out,
            text=args.text,
            ref_wav=args.ref_wav,
            ref_text=args.ref_text,
            mode=args.mode,
            instruct=args.instruct,
            speed=args.speed,
            seed=args.seed,
            text_frontend=not args.no_frontend,
            trim=not args.no_trim,
            normalize_lufs=args.lufs,
        )
        print(f"[OK] {dur:.2f}s -> {args.out}")


if __name__ == "__main__":
    main()
