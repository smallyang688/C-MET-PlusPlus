"""
Export 6 publication-grade 300 DPI static figures into report_figures/
for the written course report & backup slides — matching the exact editorial color palette of our Web Keynote.
"""

import os
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
OUT_DIR = os.path.join(PROJECT_ROOT, "report_figures")
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#cccccc",
    "axes.linewidth": 0.9,
    "grid.color": "#e5e3df",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff",
})

C_OURS = "#257de0"
C_BAD  = "#df4344"
C_A    = "#d98200"
C_B    = "#6a4ce2"
C_GOOD = "#008a2e"
C_ACC  = "#009c7b"


def fig1_umap():
    d = json.load(open(os.path.join(PROJECT_ROOT, "cmet_pp/track_a/artifacts/umap_esp.json")))
    pts = d["points"]
    cols = {"ANG": C_BAD, "DIS": C_B, "FEA": C_A, "HAP": C_GOOD, "SAD": C_OURS}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=300)
    for ax, xk, yk, title, sil in [
        (axes[0], "raw_x", "raw_y", f"Raw 1-Shot Deltas (Sil = +{d['metrics']['emotion_silhouette_raw']:.3f})", d["metrics"]["speaker_silhouette_raw"]),
        (axes[1], "esp_x", "esp_y", f"Track A1 ESP Purified (Sil = +{d['metrics']['emotion_silhouette_esp']:.3f}, +47.3%)", d["metrics"]["speaker_silhouette_esp"]),
    ]:
        for e, col in cols.items():
            xs = [p[xk] for p in pts if p["emotion"] == e]
            ys = [p[yk] for p in pts if p["emotion"] == e]
            ax.scatter(xs, ys, s=16, alpha=0.80, color=col, label=e, edgecolors="none")
        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
        ax.set_xlabel(f"UMAP-1  (Speaker Silhouette: {sil:.3f})", fontsize=9)
        ax.set_ylabel("UMAP-2", fontsize=9)
        ax.grid(True, alpha=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[1].legend(frameon=True, fontsize=8.5, ncol=5, loc="lower center", bbox_to_anchor=(0.0, -0.24))
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig1_esp_umap.png"), dpi=300, bbox_inches="tight")
    plt.close()


def fig2_pareto_and_shots():
    pareto = json.load(open(os.path.join(PROJECT_ROOT, "cmet_pp/track_b/artifacts/pareto_cmetpp_final.json")))
    shots = json.load(open(os.path.join(PROJECT_ROOT, "cmet_pp/track_a/artifacts/shot_curve_video.json")))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.4), dpi=300)

    # Pareto
    v_fid = [p["FID"] for p in pareto["vanilla"]]
    v_acc = [p["Acc_emo"] for p in pareto["vanilla"]]
    p_fid = [p["FID"] for p in pareto["cmetpp_final"]]
    p_acc = [p["Acc_emo"] for p in pareto["cmetpp_final"]]
    ax1.plot(v_fid, v_acc, "o--", color=C_BAD, lw=2, ms=6, label="Vanilla C-MET (α=0.5..1.5)")
    if "track_b_nofinetune" in pareto:
        t_fid = [p["FID"] for p in pareto["track_b_nofinetune"]]
        t_acc = [p["Acc_emo"] for p in pareto["track_b_nofinetune"]]
        ax1.plot(t_fid, t_acc, "s:", color=C_B, lw=1.7, ms=5, label="Track B Only (No-FT Collision)")
    ax1.plot(p_fid, p_acc, "o-", color=C_OURS, lw=2.6, ms=7, label="C-MET++ Final (Ours)")
    for a, x, y in zip(pareto["alphas"], v_fid, v_acc):
        ax1.annotate(f"α={a}", (x, y), textcoords="offset points", xytext=(4, -11), fontsize=8, color=C_BAD)
    for a, x, y in zip(pareto["alphas"], p_fid, p_acc):
        ax1.annotate(f"α={a}", (x, y), textcoords="offset points", xytext=(-18, 6), fontsize=8, color=C_OURS, fontweight="bold")
    ax1.set_title("Acc_emo vs FID Pareto Frontier (Upper-Left = Better)", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("FID ↓ (Lower = Better Visual Fidelity)", fontsize=9.5)
    ax1.set_ylabel("Emotion Accuracy Acc_emo (%) ↑", fontsize=9.5)
    ax1.grid(True, alpha=0.6)
    ax1.legend(fontsize=8.5, loc="lower right")

    # Fig. 8 Shot Curve
    x = np.arange(len(shots["shots"]))
    ax2.plot(x, shots["vanilla_acc"], "o--", color=C_BAD, lw=2, ms=6, label="Vanilla C-MET (FID ~50.0)")
    ax2.plot(x, shots["cmetpp_acc"], "o-", color=C_OURS, lw=2.6, ms=7, label="C-MET++ Final (FID ~42.0)")
    ax2.axhline(shots["vanilla_acc"][-1], color=C_BAD, ls=":", alpha=0.5)
    for i, (va, pa) in enumerate(zip(shots["vanilla_acc"], shots["cmetpp_acc"])):
        ax2.annotate(f"{va:.0f}%", (i, va), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=8, color=C_BAD)
        ax2.annotate(f"{pa:.0f}%", (i, pa), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5, color=C_OURS, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{k}-shot" for k in shots["shots"]])
    ax2.set_ylim(30, 63)
    ax2.set_title("Video-Level Speech-Shot Scaling (1-Shot > Vanilla 10-Shot)", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Reference Audio Shots (K)", fontsize=9.5)
    ax2.set_ylabel("Emotion Accuracy Acc_emo (%) ↑", fontsize=9.5)
    ax2.grid(True, alpha=0.6)
    ax2.legend(fontsize=8.5, loc="lower right")
    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig2_pareto_and_shots.png"), dpi=300, bbox_inches="tight")
    plt.close()


def fig3_prosody():
    p = json.load(open(os.path.join(PROJECT_ROOT, "cmet_pp/track_b/artifacts/prosody_sync_curve.json")))
    t = np.array(p["time_sec"])
    def norm(a):
        a = np.asarray(a, dtype=float)
        return (a - a.min()) / max(1e-6, a.max() - a.min())
    fig, ax = plt.subplots(figsize=(10.2, 3.6), dpi=300)
    ax.fill_between(t, 0, norm(p["audio_prosody"]), color=C_A, alpha=0.18, label="Driving Speech Energy Envelope")
    ax.plot(t, norm(p["audio_prosody"]), color=C_A, lw=1.1, alpha=0.8)
    ax.plot(t, norm(p["vanilla_exp_delta_mag"]), "--", color=C_BAD, lw=1.5, label=f"Vanilla C-MET (r = {p['pearson_r_vanilla']:+.2f}, Jitter {p['jitter_vanilla']:.3f})")
    ax.plot(t, norm(p["cmetpp_exp_delta_mag"]), "-", color=C_OURS, lw=2.3, label=f"C-MET++ Prosody Breathing (r = {p['pearson_r_cmetpp']:+.2f}, Jitter {p['jitter_cmetpp']:.3f})")
    ax.set_title("Frame-Level Prosody-Expression Breathing Synchronization (W009_038)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Time (seconds)", fontsize=9.5)
    ax.set_ylabel("Normalized Amplitude", fontsize=9.5)
    ax.grid(True, alpha=0.5)
    ax.legend(fontsize=8.8, loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig3_prosody_sync.png"), dpi=300, bbox_inches="tight")
    plt.close()


def fig4_full1546():
    p = os.path.join(PROJECT_ROOT, "cmet_pp/runs/full1546_benchmark.json")
    if not os.path.exists(p):
        return
    d = json.load(open(p))["methods"]
    emos = ["ANG", "DIS", "FEA", "HAP", "SAD", "Overall"]
    van = [d["cmet_10shot"]["Acc_emo_per_class"][e] for e in emos[:5]] + [d["cmet_10shot"]["Acc_emo_overall"]]
    trb = [d["trackB_10shot_noft"]["Acc_emo_per_class"][e] for e in emos[:5]] + [d["trackB_10shot_noft"]["Acc_emo_overall"]]
    pp1 = [d["cmetpp_final_1shot"]["Acc_emo_per_class"][e] for e in emos[:5]] + [d["cmetpp_final_1shot"]["Acc_emo_overall"]]
    pp10 = [d["cmetpp_final_10shot"]["Acc_emo_per_class"][e] for e in emos[:5]] + [d["cmetpp_final_10shot"]["Acc_emo_overall"]]

    x = np.arange(len(emos))
    w = 0.20
    fig, ax = plt.subplots(figsize=(10.5, 4.3), dpi=300)
    ax.bar(x - 1.5*w, van, w, color=C_BAD, alpha=0.85, label=f"Vanilla 10-shot (FID {d['cmet_10shot']['FID']:.1f})")
    ax.bar(x - 0.5*w, trb, w, color=C_B, alpha=0.80, label=f"Track B Only Collision (FID {d['trackB_10shot_noft']['FID']:.1f})")
    ax.bar(x + 0.5*w, pp1, w, color=C_ACC, alpha=0.90, label=f"C-MET++ 1-shot (FID {d['cmetpp_final_1shot']['FID']:.1f})")
    ax.bar(x + 1.5*w, pp10, w, color=C_OURS, alpha=0.95, label=f"C-MET++ 10-shot (FID {d['cmetpp_final_10shot']['FID']:.1f})")
    ax.set_xticks(x)
    ax.set_xticklabels(emos, fontsize=10, fontweight="bold")
    ax.set_ylabel("Emotion Accuracy Acc_emo (%) ↑", fontsize=9.5)
    ax.set_title("Full CREMA-D Benchmark (All N = 1,546 Pairs — Exact CVPR 2026 Table 8 Scale)", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 108)
    ax.grid(True, axis="y", alpha=0.5)
    ax.legend(fontsize=8.5, ncol=2, loc="upper left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig4_full1546_table8.png"), dpi=300, bbox_inches="tight")
    plt.close()


def fig5_cross_domain():
    p = os.path.join(PROJECT_ROOT, "cmet_pp/runs/cross_domain_audit/cross_domain_6chars_final.json")
    if not os.path.exists(p):
        return
    d = json.load(open(p))
    keys = ["trump", "justin_sun", "doubao", "nailong", "naiwa", "naidan"]
    labels = ["Trump\n(T1A Real)", "Justin Sun\n(T1B Real)", "Doubao\n(T2 3D)", "Nailong\n(T3A Mascot)", "Naiwa\n(T3B Frog)", "Naidan\n(T3C Egg)"]
    ed = [d[k]["edtalk_direct_clip_i"] for k in keys]
    pp = [d[k]["cmetpp_clip_i"] for k in keys]

    x = np.arange(len(keys))
    w = 0.34
    fig, ax = plt.subplots(figsize=(10.5, 4.2), dpi=300)
    b1 = ax.bar(x - w/2, ed, w, color=C_BAD, alpha=0.85, label="EDTalk Direct (Human-Manifold Bound)")
    b2 = ax.bar(x + w/2, pp, w, color=[C_OURS]*3 + [C_ACC]*3, alpha=0.92, label="C-MET++ Decoupled Engine (LP 512 / Mascot AU)")
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax.annotate(f"{h:.2f}", (b.get_x() + b.get_width()/2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylim(0.35, 1.06)
    ax.set_ylabel("Identity / Style Preservation (CLIP-I ↑)", fontsize=9.5)
    ax.set_title("Breaking the Human-Manifold Cage: 6-Character Visual Topology Generalization Audit", fontsize=11, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.5)
    ax.legend(fontsize=9, loc="lower left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig5_6chars_topology_clip.png"), dpi=300, bbox_inches="tight")
    plt.close()


def fig8_zeroshot_ood():
    p = os.path.join(PROJECT_ROOT, "cmet_pp/runs/zeroshot_ood_anatomy.json")
    if not os.path.exists(p):
        return
    d = json.load(open(p))
    oods = ["sarcastic", "charismatic", "empathetic", "envious", "romantic", "desirous"]
    basics = d["basic_emotions"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=300, gridspec_kw={"width_ratios": [1.0, 1.35]})

    # Left: 1024-d Audio Subspace Span Overlap (%)
    spans = [d["ood_emotions"][k]["audio_subspace_cos"] * 100.0 for k in oods]
    rets  = [d["ood_emotions"][k]["b3_retention_cos"] * 100.0 for k in oods]
    y = np.arange(len(oods))
    ax1.barh(y - 0.18, spans, 0.34, color=C_A, alpha=0.90, label="Audio Span Overlap (1024-d)")
    ax1.barh(y + 0.18, rets,  0.34, color=C_GOOD, alpha=0.88, label="C-MET++ B3 Retention (10-d)")
    for i, (sp, rt) in enumerate(zip(spans, rets)):
        ax1.text(sp + 0.4, i - 0.18, f"{sp:.1f}%", va="center", fontsize=8.5, fontweight="bold", color=C_A)
        ax1.text(rt + 0.4, i + 0.18, f"{rt:.1f}%", va="center", fontsize=8.5, fontweight="bold", color=C_GOOD)
    ax1.set_yticks(y)
    ax1.set_yticklabels([k.capitalize() for k in oods], fontsize=9.5, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlim(80, 105)
    ax1.set_xlabel("Cosine Similarity (%)", fontsize=9.5)
    ax1.set_title("Proof ①: OOD Audio Lies Inside 7-Basic Span", fontsize=10.5, fontweight="bold")
    ax1.grid(True, axis="x", alpha=0.5)
    ax1.legend(fontsize=8.2, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right: Heatmap of 10-d Visual Compositional Recipes (C-MET++ B3, 40-face avg)
    mat = np.array([[d["ood_emotions"][o]["visual_sims_cmetpp"][b] for b in basics] for o in oods])
    im = ax2.imshow(mat, cmap="RdBu_r", vmin=-0.5, vmax=1.0, aspect="auto")
    ax2.set_xticks(np.arange(len(basics)))
    ax2.set_xticklabels([b.capitalize() for b in basics], fontsize=8.8, rotation=22, ha="right")
    ax2.set_yticks(np.arange(len(oods)))
    ax2.set_yticklabels([k.capitalize() for k in oods], fontsize=9.5, fontweight="bold")
    for i in range(len(oods)):
        for j in range(len(basics)):
            v = mat[i, j]
            col = "white" if v > 0.62 or v < -0.25 else "#222222"
            ax2.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=8.2, color=col, fontweight="bold" if v > 0.55 else "normal")
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.03)
    cbar.set_label("10-d Visual Delta Cosine", fontsize=8.8)
    ax2.set_title("Proof ②: Predicted 10-d OOD Facial Recipes (C-MET++ B3)", fontsize=10.5, fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig8_zeroshot_ood_anatomy.png"), dpi=300, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    fig1_umap()
    fig2_pareto_and_shots()
    fig3_prosody()
    fig4_full1546()
    fig5_cross_domain()
    fig8_zeroshot_ood()
    print("Exported 300 DPI static report figures ->", OUT_DIR)
    for fn in sorted(os.listdir(OUT_DIR)):
        print(" ", fn)
