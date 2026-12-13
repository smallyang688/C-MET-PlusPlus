"""Print two anonymized traces for the motion and training figures.

Run python cmet_pp/export_motion.py > motion.json after caching CREMA-D.
The clips illustrate individual operations, not average performance. Indices
for expression coordinates, frames and windows start at zero.
"""
import csv
import json
from pathlib import Path
import random

import numpy as np
from scipy.ndimage import gaussian_filter1d
import torch

from train_cmetpp_b3 import CACHE_DIR, CMET_ROOT, build_connector, compute_peak_core_delta
from track_b.manifold_control import ManifoldTrustRegion
from track_b.prosody_smooth import (
    _cosine_window, extract_prosody_envelope, predict_cmet_exp_smooth,
)

DATA = Path(CMET_ROOT) / "dataset/CREMA_D"


def cached(name):
    return torch.load(Path(CACHE_DIR) / name, map_location="cpu")


def values(x):
    return np.asarray(x, dtype=np.float64).round(6).tolist()


def benchmark_input():
    """Repeat the ten-shot draws in eval_full1546.py through test row 15."""
    audio = cached("cremad_e2v.pt")
    pools = {}
    for i, key in enumerate(audio["emotions"]):
        pools.setdefault(key, []).append(i)
    rng = random.Random(42)
    with (DATA / "test.csv").open() as stream:
        for i, row in enumerate(csv.DictReader(stream)):
            emotion = row["gt_emotion"].strip()
            a = rng.sample(pools[emotion], 10)
            b = rng.sample(pools["NEU"], 10)
            if i == 15:  # A short example with visible compression and speech stress.
                src = Path(row["source_video_path"]).stem
                neutral = cached("cremad_edtalk_2069.pt")["clips"][src]["exp"].float()
                shift = audio["feats"][a].mean(0) - audio["feats"][b].mean(0)
                return emotion, neutral, shift, DATA / "raw/AudioWAV" / (src + ".wav")
    raise ValueError("Expected the original CREMA-D test table")


@torch.no_grad()
def motion():
    """Replay trackB_10shot_noft and retain one signed residual coordinate."""
    emotion, neutral, shift, wav = benchmark_input()
    conn, width = build_connector("cpu")
    conn.eval()
    predictions = []
    hook = conn.register_forward_hook(lambda m, args, out: predictions.append(out[0]))
    base, smooth, _ = predict_cmet_exp_smooth(
        neutral, shift, conn, width, "cpu", stride=2, smooth_sigma=1.0,
        warm_start=True, alpha=1.0, prosody_centered=None, prosody_beta=0.0,
    )
    hook.remove()

    # Discard the two warm-up passes and reconstruct the intermediate overlap-add.
    windows = torch.stack(predictions[2:])
    starts = list(range(0, len(neutral) - width + 1, 2))
    if starts[-1] != len(neutral) - width:
        starts.append(len(neutral) - width)
    assert len(starts) == len(windows)
    w = _cosine_window(width, "cpu")
    total = torch.zeros_like(neutral)
    mass = torch.zeros_like(neutral[:, :1])
    for start, window in zip(starts, windows):
        total[start:start + width] += window * w
        mass[start:start + width] += w
    joined = total / mass
    np.testing.assert_allclose(gaussian_filter1d(joined, 1, axis=0, mode="nearest"), smooth)
    channel = int(smooth.std(dim=0).argmax())

    region = ManifoldTrustRegion.from_cache(tau_soft=4.2, tau_max=5.2, max_delta_norm=6.0)
    safe = region.project(base, neutral)
    pros = extract_prosody_envelope(str(wav), len(neutral))
    gate = torch.from_numpy(np.clip(1 + 0.20 * pros["prosody_centered"], 0.8, 1.2))
    final = neutral + gate[:, None] * (safe - neutral)

    def magnitude(x):
        return values((x - neutral).norm(dim=-1))

    return {
        "emotion": emotion, "fps": 25, "coordinate": channel,
        "starts": starts, "weights": values(w[:, 0]), "rows": values(windows[:, :, channel]),
        "joined": values(joined[:, channel]), "smooth": values(smooth[:, channel]),
        "base": magnitude(base), "safe": magnitude(safe), "final": magnitude(final),
        "gate": values(gate), "rms": values(pros["rms_norm"]),
        "band": values(pros["f0_norm"]),  # Speech-band deviation, not measured pitch.
    }


def training():
    """Build a different example from the training speakers in train_cmetpp_b3.py."""
    data = cached("cremad_train_edtalk.pt")
    clips = data["clips"]
    speakers = sorted({p["speaker"] for p in data["pairs"]})
    random.Random(42).shuffle(speakers)
    validation = set(speakers[:13])
    pairs = [p for p in data["pairs"] if p["emotion"] == "ANG" and p["speaker"] not in validation]
    deltas = torch.stack([
        compute_peak_core_delta(clips[p["neu_id"]], clips[p["emo_id"]]) for p in pairs
    ])
    strong = deltas.norm(dim=-1).topk(max(10, len(deltas) // 2)).indices
    prototype = deltas[strong].mean(0)

    # A 60-frame training example makes 35% exactly 21 frames.
    for p, clip in zip(pairs, deltas):
        emo = clips[p["emo_id"]].float()
        neutral = clips[p["neu_id"]].float().mean(0)
        scores = (emo - neutral).norm(dim=-1)
        if len(scores) == 60 and scores.max() > 3.5:
            selected = scores.topk(21).indices
            torch.testing.assert_close(emo[selected].mean(0) - neutral, clip)
            target = 1.25 * (0.65 * clip + 0.35 * prototype)
            return {
                "emotion": "ANG", "scores": values(scores),
                "topk": selected.sort().values.tolist(), "clip": values(clip),
                "prototype": values(prototype), "train_target": values(target),
            }
    raise ValueError("No matching training example in this cache")


if __name__ == "__main__":
    torch.set_num_threads(4)
    print(json.dumps({"motion": motion(), "training": training()}, allow_nan=False))
