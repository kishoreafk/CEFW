"""Generate publication-grade CEFW-Act v4 figures from 15-seed T2D and AD JSONs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "legend.fontsize": 7.8,
    "figure.dpi": 180,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

COLORS = {
    "cefw_v4_ecsc_cal": "#0b6e4f",
    "cefw_v4_ecsc": "#2a9d8f",
    "cefw_v4_ecsc_nodiv": "#52b788",
    "cefw_v4_ecsc_det": "#8ab17d",
    "cefw_v4_disc_amb": "#9c6644",
    "entropy": "#e76f51",
    "bald": "#f4a261",
    "jepa": "#457b9d",
    "go_cbed": "#7b2cbf",
    "random": "#6c757d",
}
LABELS = {
    "cefw_v4_ecsc_cal": "CEFW-Act v4 (E-CSC*)",
    "cefw_v4_ecsc": "E-CSC (+margin)",
    "cefw_v4_ecsc_nodiv": "E-CSC (no div)",
    "cefw_v4_ecsc_det": "E-CSC (det σ)",
    "cefw_v4_disc_amb": "v4 disc Amb",
    "entropy": "Entropy",
    "bald": "BALD",
    "jepa": "EMA Graph-JEPA",
    "go_cbed": "GO-CBED",
    "random": "Random",
}


def make_ablation_figure(t2d: dict, ad: dict, g1: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))
    curve_pols = ["cefw_v4_ecsc_cal", "entropy", "cefw_v4_disc_amb", "jepa", "go_cbed", "bald", "random"]

    for col, (title, d) in enumerate([("T2D (MONDO_0005148, 15 seeds)", t2d), ("Alzheimer's (MONDO_0004975, 15 seeds)", ad)]):
        ax = axes[0, col]
        for pol in curve_pols:
            rc = d["aggregate_by_policy"][pol]["round_curves"]
            xs = [r["cum_queried"] for r in rc]
            ys = [r["top50_jaccard_mean"] for r in rc]
            lw = 2.4 if pol == "cefw_v4_ecsc_cal" else (1.8 if pol == "entropy" else 1.25)
            ls = "-" if pol in ("cefw_v4_ecsc_cal", "entropy", "cefw_v4_disc_amb") else "--"
            ax.plot(xs, ys, label=LABELS[pol], color=COLORS[pol], linewidth=lw, linestyle=ls, marker="o", markersize=3.2)
        ax.set_title(f"{title}: Top-50 Jaccard vs. Assays")
        ax.set_xlabel("Acquired Missing (Gene, Tissue/Ancestry) Edges")
        ax.set_ylabel("Top-50 Jaccard vs. Full Reference")
        ax.grid(alpha=0.25)
        if col == 0:
            ax.legend(loc="upper left", frameon=True, framealpha=0.92, ncol=1, fontsize=7.2)

    # Panel (c): Stepwise ablation AUSSC_J50
    ax = axes[1, 0]
    abl_keys = ["random", "entropy", "cefw_v4_disc_amb", "cefw_v4_ecsc_det", "cefw_v4_ecsc_nodiv", "cefw_v4_ecsc", "cefw_v4_ecsc_cal"]
    abl_lbls = ["Random", "Entropy", "v4\ndisc Amb", "E-CSC\n(det σ)", "E-CSC\n(no div)", "E-CSC\n(+margin)", "E-CSC*\n(ours)"]
    x = np.arange(len(abl_keys))
    w = 0.36
    t_vals = [t2d["aggregate_by_policy"][k]["aussc_jaccard50_mean"] for k in abl_keys]
    a_vals = [ad["aggregate_by_policy"][k]["aussc_jaccard50_mean"] for k in abl_keys]
    ax.bar(x - w / 2, t_vals, width=w, color="#1d7874", label="T2D (15 seeds)", edgecolor="white")
    ax.bar(x + w / 2, a_vals, width=w, color="#264653", label="AD (15 seeds)", edgecolor="white")
    for xi, tv, av in zip(x, t_vals, a_vals):
        ax.text(xi - w / 2, tv + 0.008, f"{tv:.3f}", ha="center", va="bottom", fontsize=6.4, rotation=90)
        ax.text(xi + w / 2, av + 0.008, f"{av:.3f}", ha="center", va="bottom", fontsize=6.4, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(abl_lbls, fontsize=8)
    ax.set_ylim(0.50, min(1.06, max(a_vals) + 0.10))
    ax.set_ylabel("AUSSC Top-50 Jaccard")
    ax.set_title("Stepwise 3-Pillar Ablation (AUSSC_J50)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left", frameon=True)

    # Panel (d): Anti-collapse ΔR@10 + G1 uncertainty calibration r(|err|, σ)
    ax = axes[1, 1]
    cats = ["T2D\nΔR@10", "AD\nΔR@10", "T2D\nρ(Δη)", "AD\nρ(Δη)", "T2D\nr(|err|,σ)", "AD\nr(|err|,σ)"]
    t_wa = t2d["world_model_audit"]
    a_wa = ad["world_model_audit"]
    cefw_vals = [
        float(np.mean([w["ens_val"]["recall_at_10"] for w in t_wa])),
        float(np.mean([w["ens_val"]["recall_at_10"] for w in a_wa])),
        float(np.mean([w["ens_val"]["spearman_rho"] for w in t_wa])),
        float(np.mean([w["ens_val"]["spearman_rho"] for w in a_wa])),
        float(np.mean([w["ens_val"]["err_sigma_pearson"] for w in t_wa])),
        float(np.mean([w["ens_val"]["err_sigma_pearson"] for w in a_wa])),
    ]
    jepa_vals = [
        float(np.mean([w["jepa_val"]["recall_at_10"] for w in t_wa])),
        float(np.mean([w["jepa_val"]["recall_at_10"] for w in a_wa])),
        float(np.mean([w["jepa_val"]["spearman_rho"] for w in t_wa])),
        float(np.mean([w["jepa_val"]["spearman_rho"] for w in a_wa])),
        0.0,
        0.0,
    ]
    xc = np.arange(len(cats))
    ax.bar(xc - w / 2, cefw_vals, width=w, color="#0b6e4f", label="CEFW-Act v4 (M=5 β-NLL)")
    ax.bar(xc[:4] + w / 2, jepa_vals[:4], width=w, color="#457b9d", label="EMA Graph-JEPA")
    ax.axhline(0.28, xmin=0.66, xmax=1.0, color="#c1121f", linestyle=":", linewidth=1.3, label="G1 target r ≥ 0.28")
    for xi, cv in zip(xc, cefw_vals):
        ax.text(xi - w / 2, cv + 0.02, f"{cv:.2f}", ha="center", va="bottom", fontsize=7.0)
    for xi, jv in zip(xc[:4], jepa_vals[:4]):
        ax.text(xi + w / 2, jv + 0.02, f"{jv:.2f}", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(xc)
    ax.set_xticklabels(cats, fontsize=8)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Metric Value")
    ax.set_title("Anti-Collapse & β-NLL Calibration (15 seeds)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", frameon=True, fontsize=7.2)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_coverage_clinical_figure(t2d: dict, ad: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.1))
    sc_colors = ["#0b6e4f", "#d62828", "#2a9d8f", "#f77f00"]

    for idx, (title, d) in enumerate([("T2D Mondrian+TV Coverage (15s)", t2d), ("AD Mondrian+TV Coverage (15s)", ad)]):
        ax = axes[idx]
        rc = d["aggregate_by_policy"]["cefw_v4_ecsc_cal"]["round_curves"]
        rounds = [r["round"] for r in rc]
        marg = [r["coverage_mean"] for r in rc]
        naive = [r["naive_coverage_mean"] for r in rc]
        g_names = list(rc[0]["group_coverages_mean"].keys())
        for gi, gn in enumerate(g_names):
            ax.plot(rounds, [r["group_coverages_mean"][gn] for r in rc], label=gn, color=sc_colors[gi], linewidth=1.3, alpha=0.85, marker=".")
        ax.plot(rounds, marg, label="Marginal (E-CSC*)", color="#111111", linewidth=2.2, marker="o", markersize=3.5)
        ax.plot(rounds, naive, label="Naive Split CP", color="#6c757d", linewidth=1.4, linestyle="--")
        ax.axhline(0.90, color="#c1121f", linestyle=":", linewidth=1.2, label="Target 1−α = 0.90")
        ax.set_ylim(0.84, 0.96)
        ax.set_xticks(rounds)
        ax.set_xlabel("Acquisition Round t")
        ax.set_ylabel("Empirical Coverage (15-seed mean)")
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.legend(loc="lower right", fontsize=6.6, frameon=True, framealpha=0.92, ncol=2)

    ax = axes[2]
    pols = ["cefw_v4_ecsc_cal", "entropy", "bald", "jepa", "go_cbed", "random"]
    lbls = ["E-CSC*", "Entropy", "BALD", "JEPA", "GO-CBED", "Random"]
    x = np.arange(len(pols))
    w = 0.36
    t_tw = [t2d["aggregate_by_policy"][p]["final_top50_witness_precision_mean"] for p in pols]
    a_tw = [ad["aggregate_by_policy"][p]["final_top50_witness_precision_mean"] for p in pols]
    ax.bar(x - w / 2, t_tw, width=w, color="#1d7874", label="T2D Top-50 Wit Prec")
    ax.bar(x + w / 2, a_tw, width=w, color="#264653", label="AD Top-50 Wit Prec")
    for xi, tv, av in zip(x, t_tw, a_tw):
        ax.text(xi - w / 2, tv + 0.002, f"{tv:.3f}", ha="center", va="bottom", fontsize=6.3, rotation=90)
        ax.text(xi + w / 2, av + 0.002, f"{av:.3f}", ha="center", va="bottom", fontsize=6.3, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=8, rotation=20)
    ax.set_ylim(0.0, max(max(t_tw), max(a_tw)) * 1.32)
    ax.set_ylabel("Top-50 Flip-Witness Precision")
    ax.set_title("Boundary Witness Efficiency (150 Assays)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", fontsize=7.4, frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    t2d = json.loads((REPORTS / "v4_t2d_15seed_results.json").read_text())
    ad = json.loads((REPORTS / "v4_ad_15seed_results.json").read_text())
    g1 = json.loads((REPORTS / "g1_verdict.json").read_text())
    p1 = REPORTS / "v4_pillar_ablation_curves.png"
    p2 = REPORTS / "v4_coverage_and_clinical.png"
    make_ablation_figure(t2d, ad, g1, p1)
    make_coverage_clinical_figure(t2d, ad, p2)
    print(f"Saved {p1} and {p2}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
