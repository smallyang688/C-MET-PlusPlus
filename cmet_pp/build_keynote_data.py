"""
Bundle ALL real experimental metrics (Full 1,546 CREMA-D benchmark, UMAP, Prosody sync,
Pareto Frontier, Video Shot Curve, and 6-Character Cross-Domain CLIP-I Audit)
into a single 100% offline JS data file: cmetpp_keynote/js/data.js!
"""

import os
from pathlib import Path
import json

PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
OUT_JS = os.path.join(PROJECT_ROOT, "cmetpp_keynote/js/data.js")


def load_json_safe(path):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def main():
    payload = {
        "full1546": load_json_safe(os.path.join(PROJECT_ROOT, "cmet_pp/runs/full1546_benchmark.json")),
        "umap": load_json_safe(os.path.join(PROJECT_ROOT, "cmet_pp/track_a/artifacts/umap_esp_3d.json")),
        "esp_distances": load_json_safe(os.path.join(PROJECT_ROOT, "cmet_pp/track_a/artifacts/esp_distances.json")),
        "prosody": load_json_safe(os.path.join(PROJECT_ROOT, "cmet_pp/track_b/artifacts/prosody_sync_curve.json")),
        "pareto": load_json_safe(os.path.join(PROJECT_ROOT, "cmet_pp/track_b/artifacts/pareto_cmetpp_final.json")),
        "shots": load_json_safe(os.path.join(PROJECT_ROOT, "cmet_pp/track_a/artifacts/shot_curve_video.json")),
        "cross_domain": load_json_safe(os.path.join(PROJECT_ROOT, "cmet_pp/runs/cross_domain_audit/cross_domain_6chars_final.json")),
        "zeroshot_anatomy": load_json_safe(os.path.join(PROJECT_ROOT, "cmet_pp/runs/zeroshot_ood_anatomy.json")),
        "justin_1shot": load_json_safe(os.path.join(PROJECT_ROOT, "cmet_pp/runs/justin_duile_1shot_anatomy.json")),
    }

    # Keep private scripts, local file paths and runtime errors out of the public site.
    for row in (payload["cross_domain"] or {}).values():
        for key in ("edtalk_direct_mp4", "edtalk_direct_frame", "liveportrait_error"):
            row.pop(key, None)
    os.makedirs(os.path.dirname(OUT_JS), exist_ok=True)
    with open(OUT_JS, "w", encoding="utf-8") as f:
        f.write("window.KEYNOTE_DATA = ")
        json.dump(payload, f, ensure_ascii=False)
        f.write(";\n")

    sz_kb = os.path.getsize(OUT_JS) / 1024.0
    print(f"Bundled Keynote Data -> {OUT_JS} ({sz_kb:.1f} KB)")
    for k, v in payload.items():
        print(f"  {k:16s}: {'OK' if v else 'MISSING'}")


if __name__ == "__main__":
    main()
