"""Figure 3 method animation. Run with python -m cmet_pp.export_speech > speech.json."""
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cmet_pp.track_a.esp import EmotionSubspacePurifier


def export(root):
    base = root / "cmet_pp/track_a/artifacts"
    esp = EmotionSubspacePurifier.load(str(base / "esp_model.pt"))
    d = torch.load(root / "cmet_pp/cache/cremad_e2v.pt", map_location="cpu")
    feats = d["feats"].float()
    labels = np.array(d["emotions"])
    df = pd.read_csv(root / "C-MET/dataset/CREMA_D/test.csv")
    test = {Path(v).stem for col in ("source_video_path", "gt_video_path") for v in df[col]}
    held = np.array([x in test for x in d["clip_ids"]])
    names = ["NEU", "ANG", "DIS", "FEA", "HAP", "SAD"]
    groups = [feats[(~held) & (labels == name)] for name in names]
    centers = torch.stack([g.mean(0) for g in groups])
    origin = esp.mu_neu
    torch.testing.assert_close(centers[0], origin)
    # Two principal axes of the six centroids. Resolve the arbitrary signs
    # with the anger centroid. This projection is only for drawing.
    axes = torch.linalg.svd(centers - centers.mean(0), full_matrices=False).Vh[:2].T
    axes *= torch.sign((centers[1] - origin) @ axes)

    def xy(x):
        return np.round(((x - origin) @ axes).double().numpy(), 3).tolist()

    # Repeat the stability experiment's random draws to recover the neutral
    # paired with each reference in the 341-point map.
    rng = random.Random(42)
    pool = {n: np.where(held & (labels == n))[0].tolist() for n in names}
    for k in [1, 2, 3, 5, 10]:
        for name in names[1:]:
            for _ in range(200):
                rng.sample(pool[name], k)
                rng.sample(pool["NEU"], k)
    points = json.loads((base / "umap_esp.json").read_text())["points"]
    pairs = [(d["clip_ids"].index(p["clip_id"]), rng.choice(pool["NEU"])) for p in points]
    # One anger pair with a visible difference between the two neutral
    # references in the drawing plane. This illustrates the operation only.
    a, n = pairs[63]
    target, neutral = feats[a], feats[n]
    anchor = 0.75 * origin + 0.25 * neutral
    delta = target - anchor
    w = esp.purify_delta(delta, mode="wiener", target_norm=1.0)
    s = esp.purify_delta(delta, mode="subspace", target_norm=1.0)
    out = esp.extract_from_samples(target, neutral)
    torch.testing.assert_close(torch.nn.functional.normalize(0.7*w + 0.3*s, dim=0) * esp.target_norm, out)

    def cells(x):
        # Signed intensities for a 32 by 32 display. Clip to ±3 RMS
        # and quantize to eight bits. Never used as model inputs.
        v = x / (3 * torch.mean(x**2).sqrt())
        return (v.clamp(-1, 1) * 127).round().int().tolist()

    return dict(names=names, count=sum(map(len, groups)), centers=xy(centers),
                clouds=[xy(g) for g in groups], emotion=labels[a],
                target=xy(target), neutral=xy(neutral), anchor=xy(anchor),
                norm=round(esp.target_norm, 3), input=cells(delta),
                wiener=cells(w), subspace=cells(s), output=cells(out))


if __name__ == "__main__":
    print(json.dumps(export(Path.cwd()), separators=(",", ":")))
