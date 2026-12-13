"""Reproduce the 40-window check with the original Connector_exp, on CPU.
Run from the project root with caches and the original C-MET weights.
Default output is a JSON report. Pass --web for the browser animation
(rounded class means only). Both modes write to stdout.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
from scipy.optimize import minimize
import torch

sys.path[:0] = ["C-MET/src", "C-MET"]
from src.connector import Connector_exp

BASICS = ["angry", "contempt", "disgusted", "fear", "happy", "sad", "surprised"]
CHECKPOINT = "C-MET/checkpoints/_epoch_2105_checkpoint_step000200000.pth"


def cosine(a, b):
    return (np.sum(a * b, axis=-1) /
            (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)))


def compare(raw, other):
    # Each source window contributes one cosine over all 50 output entries.
    a, b = raw.reshape(len(raw), -1), other.reshape(len(other), -1)
    scores = cosine(a, b)
    assert np.isfinite(scores).all()
    return {
        "mean": scores.mean(),
        "median": np.median(scores),
        "min": scores.min(),
        "max": scores.max(),
        "p10": np.percentile(scores, 10),
        "cosine_of_mean_residuals_10d": cosine(raw.mean((0, 1)), other.mean((0, 1))),
        "cosine_of_mean_residuals_50d": cosine(a.mean(0), b.mean(0)),
        "mean_norm_ratio": (np.linalg.norm(b, axis=-1) / np.linalg.norm(a, axis=-1)).mean(),
        "relative_l2_error": np.linalg.norm(a - b) / np.linalg.norm(a),
    }, scores


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--web", action="store_true", help="Print the web data script")
    args = parser.parse_args()
    cache = Path("cmet_pp/cache")
    audio = load(cache / "repo_e2v.pt")
    clips = load(cache / "cremad_edtalk_2069.pt")["clips"]
    # Match compute_zeroshot_anatomy.py, including iteration order.
    ids = [cid for cid, info in clips.items()
           if "_NEU_" in cid and info["exp"].size(0) >= 15][:40]
    speakers = Counter(cid.split("_", 1)[0] for cid in ids)
    source = torch.stack([clips[cid]["exp"][5:10].float() for cid in ids])
    assert source.shape == (40, 5, 10)
    history = torch.zeros_like(source)

    # Compute class means in float32 before converting to float64 for fitting.
    neutral = audio["MEAD/neutral"]["feats"].float().mean(0)
    def delta(k):
        return (audio[k]["feats"].float().mean(0) - neutral).double().numpy()

    A = np.stack([delta("MEAD/" + e) for e in BASICS], axis=1)
    y = delta("gemini/sarcastic")
    fit = minimize(lambda z: np.sum((A @ z - y) ** 2) / np.dot(y, y),
                   np.ones(7) / 7, method="SLSQP", bounds=[(0, 1)] * 7,
                   constraints=[dict(type="eq", fun=lambda z: z.sum() - 1)], tol=1e-12)
    assert fit.success and abs(sum(fit.x) - 1) < 1e-9
    # A convex fit makes the direction weights readable as percentages.
    # No normalization of columns, no class probabilities or test labels.
    weights = np.maximum(fit.x, 0)
    weights[weights < 1e-10] = 0
    weights /= weights.sum()
    blend = A @ weights
    happy = A[:, BASICS.index("happy")]

    cfg = OmegaConf.load("C-MET/configs/inference.yaml")
    net = Connector_exp(OmegaConf.to_container(cfg.projector_kwargs, resolve=True),
                        OmegaConf.to_container(cfg.transformer_kwargs, resolve=True), "cpu")
    net.load_state_dict(load(CHECKPOINT)["state_dict"], strict=True)
    net.eval()

    def predict(x):
        voice = torch.from_numpy(x).float().view(1, 1, -1).expand(len(ids), 1, -1)
        assert voice.shape == (40, 1, 1024)
        out, _ = net(history, voice, source)
        return out.reshape_as(source).double().numpy()

    predicted = predict(y)
    projection, score_fit = compare(predicted, predict(blend))
    baseline, score_happy = compare(predicted, predict(happy))
    # The original analysis reports the cosine between the two mean 10D vectors.
    assert abs(baseline["cosine_of_mean_residuals_10d"] - 0.9522) < 0.0001
    result = {
        "checkpoint": CHECKPOINT,
        "sarcastic_clips": len(audio["gemini/sarcastic"]["feats"]),
        "neutral_reference_clips": len(audio["MEAD/neutral"]["feats"]),
        "neutral_windows": len(ids),
        "unique_speakers": len(speakers),
        "windows_per_speaker": sorted(speakers.values()),
        "simplex_weights": dict(zip(BASICS, weights)),
        "unconstrained_audio_cosine": cosine(y, A @ np.linalg.lstsq(A, y, rcond=None)[0]),
        "audio_cosine_simplex": cosine(y, blend),
        "audio_cosine_happy": cosine(y, happy),
        "per_window_output_cosines_vs_sarcastic": {
            "simplex_fit": projection,
            "happy_only": baseline,
        },
        "windows_higher_cosine_for_simplex": int((score_fit > score_happy).sum()),
    }
    if args.web:
        # Retain aggregates only. The frontend builds the fitted shift
        # term by term. All reported cosines use full precision.
        terms = [{"key": BASICS[j], "weight": weights[j],
                  "delta": A[:, j].round(6).tolist()}
                 for j in np.argsort(-weights) if weights[j] > 0]
        data = {"target": y.round(6).tolist(), "terms": terms,
                "voice": [result["audio_cosine_happy"], result["audio_cosine_simplex"]],
                "face": [baseline["mean"], projection["mean"]]}
        print("/* Generated by cmet_pp/fit_sarcasm.py --web */")
        print("window.CMET_FIT = " + json.dumps(data, separators=(",", ":"), allow_nan=False) + ";")
    else:
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
