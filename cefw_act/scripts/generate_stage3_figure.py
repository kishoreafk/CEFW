"""Generate publication-ready matplotlib figures for Stage 2 and Stage 3."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"

PALETTE = {
    "cefw_act": "#0B6E4F",
    "random": "#6C757D",
    "entropy": "#D97706",
    "bald": "#2563EB",
    "jepa": "#DC2626",
    "go_cbed": "#7C3AED",
}
LABELS = {
    "cefw_act": "CEFW-Act (ours)",
    "random": "Random",
    "entropy": "Entropy",
    "bald": "BALD (MC-Drop)",
    "jepa": "EMA Graph-JEPA",
    "go_cbed": "GO-CBED (Var-EIG)",
}


def make_stage3_figure() -> None:
    p = REPORTS / "stage3_results.json"
    if not p.exists():
        return
    res = json.loads(p.read_text())
    agg = res["aggregate_by_policy"]
    wm_rows = res["world_model_audit"]
    order = ["cefw_act", "entropy", "jepa", "bald", "random", "go_cbed"]

    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=180)
    rounds = np.arange(0, len(agg["cefw_act"]["round_curves"]))
    edges_q = [x["cum_queried"] for x in agg["cefw_act"]["round_curves"]]

    # Panel 1: Real T2D zero-leakage J@50 curve
    for pol in order:
        rc = agg[pol]["round_curves"]
        jm = np.array([x["top50_jaccard_mean"] for x in rc])
        js = np.array([x["top50_jaccard_std"] for x in rc])
        lw = 2.5 if pol == "cefw_act" else 1.6
        ls = "-" if pol in ("cefw_act", "entropy", "random") else "--"
        axes[0].plot(edges_q, jm, label=LABELS[pol], color=PALETTE[pol], lw=lw, ls=ls, zorder=5 if pol == "cefw_act" else 2)
        if pol == "cefw_act":
            axes[0].fill_between(edges_q, jm - js, jm + js, color=PALETTE[pol], alpha=0.12, zorder=1)
    axes[0].set_title("Real T2D J@50 Stability (Zero-Leakage v2)")
    axes[0].set_xlabel("Acquired eQTL r8 / Pan-UKBB CSA Edges")
    axes[0].set_ylabel("Jaccard@50 vs. Full-Pool Scorer")
    axes[0].set_ylim(0.35, 0.72)

    # Panel 2: One-sided conformal coverage & naive under-coverage
    rc_c = agg["cefw_act"]["round_curves"]
    cov_m = np.array([x["coverage_mean"] for x in rc_c])
    cov_n = np.array([x["naive_coverage_mean"] for x in rc_c])
    axes[1].axhspan(0.86, 0.96, color="#10B981", alpha=0.10, label="Valid Band [0.86, 0.96]")
    axes[1].axhline(0.90, color="#111827", ls=":", lw=1.1, label="Nominal 1-α = 0.90")
    axes[1].plot(rounds, cov_m, color="#0B6E4F", lw=2.5, marker="o", ms=4, label="MVCP+IW+TV (mean)")
    axes[1].plot(rounds, cov_n, color="#DC2626", lw=2.0, marker="x", ms=4, label="Naive Split CP (mean)")
    axes[1].set_title("Closed-Loop Coverage (26.09 → 26.12 Shift)")
    axes[1].set_xlabel("Replay Round t (B=30 edges/round)")
    axes[1].set_ylabel("Empirical Coverage (α = 0.10)")
    axes[1].set_ylim(0.84, 0.95)
    axes[1].legend(fontsize=8, loc="lower right")

    # Panel 3: Real-data anti-collapse CEFW vs EMA Graph-JEPA
    cefw_r10 = float(np.mean([w["cefw_val"]["recall_at_10"] for w in wm_rows]))
    jepa_r10 = float(np.mean([w["jepa_val"]["recall_at_10"] for w in wm_rows]))
    cefw_rho = float(np.mean([w["cefw_val"]["spearman_rho"] for w in wm_rows]))
    jepa_rho = float(np.mean([w["jepa_val"]["spearman_rho"] for w in wm_rows]))
    cefw_acc = float(np.mean([w["cefw_val"]["outcome_acc"] for w in wm_rows]))
    jepa_acc = float(np.mean([w["jepa_val"]["outcome_acc"] for w in wm_rows]))

    cats = ["Delta R@10", "Spearman ρ", "Outcome Acc"]
    xc = np.arange(len(cats))
    bw = 0.34
    b1 = axes[2].bar(xc - bw / 2, [cefw_r10, cefw_rho, cefw_acc], bw, color="#0B6E4F", label="CEFW-Act")
    b2 = axes[2].bar(xc + bw / 2, [jepa_r10, jepa_rho, jepa_acc], bw, color="#DC2626", label="EMA Graph-JEPA")
    for bars in (b1, b2):
        for bar in bars:
            axes[2].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02, f"{bar.get_height():.3f}", ha="center", fontsize=8.5)
    axes[2].set_xticks(xc); axes[2].set_xticklabels(cats)
    axes[2].set_ylim(0, 1.05); axes[2].set_ylabel("Validation Score (Observed G₀)")
    axes[2].set_title("Real T2D Anti-Collapse Audit (eQTL r8)")
    axes[2].legend(fontsize=8)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.03))
    fig.suptitle(
        "CEFW-Act Stage 3 Open T2D Proxy Replay (3 Seeds, Tesla T4, 0.090 GB VRAM, Zero-Leakage v2)",
        y=1.09, fontsize=12, fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(REPORTS / "stage3_proxy_replay.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("Generated stage3_proxy_replay.png")


if __name__ == "__main__":
    make_stage3_figure()
