"""Generate publication-ready matplotlib figures from verified Stage 2 JSON results."""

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


def main() -> None:
    res = json.loads((REPORTS / "stage2_results.json").read_text())
    agg = res["aggregate_by_policy"]
    wm_rows = res["world_model_audit"]
    order = ["cefw_act", "bald", "entropy", "go_cbed", "jepa", "random"]

    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    # 1. acquisition_curves.png
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=180)
    rounds = np.arange(0, len(agg["cefw_act"]["round_curves"]))
    edges_q = rounds * 20

    for pol in order:
        rc = agg[pol]["round_curves"]
        j_m = np.array([x["top50_jaccard_mean"] for x in rc])
        j_s = np.array([x["top50_jaccard_std"] for x in rc])
        kt_m = np.array([x["top50_kendall_mean"] for x in rc])
        wr_m = np.array([x["witness_recall_mean"] for x in rc])
        lw = 2.6 if pol == "cefw_act" else 1.6
        zo = 5 if pol == "cefw_act" else 2
        ls = "-" if pol in ("cefw_act", "entropy", "random") else "--"
        axes[0].plot(edges_q, j_m, label=LABELS[pol], color=PALETTE[pol], lw=lw, ls=ls, zorder=zo)
        if pol == "cefw_act":
            axes[0].fill_between(edges_q, j_m - j_s, j_m + j_s, color=PALETTE[pol], alpha=0.14, zorder=1)
        axes[1].plot(edges_q, kt_m, label=LABELS[pol], color=PALETTE[pol], lw=lw, ls=ls, zorder=zo)
        axes[2].plot(edges_q, wr_m, label=LABELS[pol], color=PALETTE[pol], lw=lw, ls=ls, zorder=zo)

    axes[0].axhline(0.90, color="#111827", ls=":", lw=1.1, label="Gate-3 target (0.90)")
    axes[0].set_title("Top-50 Shortlist Stability (Jaccard@50)")
    axes[0].set_xlabel("Acquired Edges (Round × B=20)")
    axes[0].set_ylabel("Jaccard@50 vs. Full-Graph Scorer")
    axes[0].set_ylim(0.50, 0.96)

    axes[1].set_title("Top-50 Ranking Correlation (Kendall-τ)")
    axes[1].set_xlabel("Acquired Edges (Round × B=20)")
    axes[1].set_ylabel("Kendall-τ (Top-50 Full-Graph Pool)")
    axes[1].set_ylim(0.32, 0.65)

    axes[2].set_title("True Flip-Witness Discovery Recall")
    axes[2].set_xlabel("Acquired Edges (Round × B=20)")
    axes[2].set_ylabel("Cumulative Witness Recall")
    axes[2].set_ylim(0.0, 0.42)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=7, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.03))
    fig.suptitle(
        "CEFW-Act Stage 2 Closed-Loop Acquisition Curves (3 Seeds, Tesla T4, |V|=4k, |E|=40k, 200 Candidates)",
        y=1.09, fontsize=12, fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(REPORTS / "acquisition_curves.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 2. coverage_drift.png
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=180)
    rc_c = agg["cefw_act"]["round_curves"]
    cov_mvcp = np.array([x["coverage_mean"] for x in rc_c])
    cov_naive = np.array([x["naive_coverage_mean"] for x in rc_c])
    cov_tv = np.array([x["tv_coverage_mean"] for x in rc_c])
    cov_iw = np.array([x["iw_coverage_mean"] for x in rc_c])
    cov_min = np.array([x["coverage_min"] for x in rc_c])

    axes[0].axhspan(0.87, 0.95, color="#10B981", alpha=0.10, label="Valid Band [0.87, 0.95]")
    axes[0].axhline(0.90, color="#111827", ls=":", lw=1.1, label="Nominal 1-α = 0.90")
    axes[0].plot(rounds, cov_mvcp, color="#0B6E4F", lw=2.5, marker="o", ms=4, label="MVCP + Policy-IW + TV (mean)")
    axes[0].plot(rounds, cov_min, color="#0B6E4F", lw=1.3, ls="--", alpha=0.75, label="MVCP + IW + TV (min seed)")
    axes[0].plot(rounds, cov_iw, color="#2563EB", lw=1.6, ls="-.", label="Policy-IW only (mean)")
    axes[0].plot(rounds, cov_tv, color="#D97706", lw=1.6, ls="--", label="Barber et al. TV-decay (mean)")
    axes[0].plot(rounds, cov_naive, color="#DC2626", lw=2.0, marker="x", ms=4, label="Naive Split CP (fixed t=0)")
    axes[0].set_title("Empirical Coverage Across Acquisition Rounds")
    axes[0].set_xlabel("Acquisition Round t")
    axes[0].set_ylabel("Empirical Coverage (α = 0.10)")
    axes[0].set_ylim(0.83, 0.96)
    axes[0].legend(fontsize=7.8, loc="lower left")

    pol_names = [LABELS[p] for p in order]
    w_gaps = [agg[p]["mean_worst_group_gap"] for p in order]
    naive_mins = [agg[p]["min_naive_coverage_all_rounds_seeds"] for p in order]
    mvcp_mins = [agg[p]["min_coverage_all_rounds_seeds"] for p in order]
    x = np.arange(len(order))
    w = 0.36
    axes[1].bar(x - w / 2, w_gaps, width=w, color=[PALETTE[p] for p in order], alpha=0.9, label="Mean Worst-Group Gap")
    for xi, mm, nm in zip(x, mvcp_mins, naive_mins):
        axes[1].text(xi - w / 2, w_gaps[xi] + 0.002, f"{w_gaps[xi]:.3f}", ha="center", va="bottom", fontsize=7.5)
        axes[1].text(xi, -0.008, f"min:{mm:.2f}\n(n:{nm:.2f})", ha="center", va="top", fontsize=6.4, color="#374151")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([p.replace(" ", "\n") for p in pol_names], fontsize=8)
    axes[1].set_ylabel("Worst-Group |Coverage − 0.90|")
    axes[1].set_title("Multivalid Worst-Group Gap & Min-Seed Coverage")
    axes[1].set_ylim(-0.022, 0.105)
    axes[1].axhline(0.0, color="#111827", lw=0.8)

    fig.suptitle(
        "Closed-Loop Conformal Calibration Audit (Non-Exchangeable MVCP + IW + TV vs. Naive Split CP)",
        y=1.02, fontsize=12, fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(REPORTS / "coverage_drift.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 3. jepa_collapse_audit.png
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.5), dpi=180)
    cefw_val_r10 = np.mean([r["cefw_val"]["recall_at_10"] for r in wm_rows])
    cefw_ora_r10 = np.mean([r["oracle_posthoc"]["cefw_oracle_recall10"] for r in wm_rows])
    jepa_val_r10 = np.mean([r["jepa_val"]["recall_at_10"] for r in wm_rows])
    jepa_ora_r10 = np.mean([r["oracle_posthoc"]["jepa_oracle_recall10"] for r in wm_rows])

    cefw_val_rho = np.mean([r["cefw_val"]["spearman_rho"] for r in wm_rows])
    cefw_ora_rho = np.mean([r["oracle_posthoc"]["cefw_oracle_rho"] for r in wm_rows])
    jepa_val_rho = np.mean([r["jepa_val"]["spearman_rho"] for r in wm_rows])
    jepa_ora_rho = np.mean([r["oracle_posthoc"]["jepa_oracle_rho"] for r in wm_rows])

    cats = ["Val (G₀ masked)", "Oracle U₀ (post-hoc)"]
    xc = np.arange(len(cats))
    bw = 0.34
    b1 = axes[0].bar(xc - bw / 2, [cefw_val_r10, cefw_ora_r10], bw, color="#0B6E4F", label="CEFW-Act")
    b2 = axes[0].bar(xc + bw / 2, [jepa_val_r10, jepa_ora_r10], bw, color="#DC2626", label="EMA Graph-JEPA")
    axes[0].axhline(0.50, color="#111827", ls=":", lw=1.1, label="Gate-1 floor (0.50)")
    for bars in (b1, b2):
        for bar in bars:
            axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015, f"{bar.get_height():.3f}", ha="center", fontsize=8.5)
    axes[0].set_xticks(xc); axes[0].set_xticklabels(cats)
    axes[0].set_ylim(0, 0.78); axes[0].set_ylabel("Delta-State Recall@10")
    axes[0].set_title("Anti-Collapse: Delta-State Retrieval")
    axes[0].legend(fontsize=8)

    b3 = axes[1].bar(xc - bw / 2, [cefw_val_rho, cefw_ora_rho], bw, color="#0B6E4F", label="CEFW-Act")
    b4 = axes[1].bar(xc + bw / 2, [jepa_val_rho, jepa_ora_rho], bw, color="#DC2626", label="EMA Graph-JEPA")
    axes[1].axhline(0.65, color="#111827", ls=":", lw=1.1, label="Gate-2 floor (0.65)")
    for bars in (b3, b4):
        for bar in bars:
            y = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, max(y, 0) + 0.02, f"{y:.3f}", ha="center", fontsize=8.5)
    axes[1].set_xticks(xc); axes[1].set_xticklabels(cats)
    axes[1].set_ylim(-0.08, 1.08); axes[1].set_ylabel("Spearman ρ vs. Exact Δ η")
    axes[1].set_title("Counterfactual Logit-Shift Accuracy")
    axes[1].legend(fontsize=8)

    # Panel 3: Surrogate-gaming audit (selected-batch score vs actual |Δη_true|)
    surr_pols = ["cefw_act", "go_cbed", "entropy", "jepa"]
    surr_vals = []
    for p in surr_pols:
        per_s = []
        for s in ["42", "123", "2026"]:
            cs = [x["surrogate_shift_corr"] for x in res["per_seed_results"][s]["policies"][p]["rounds"][1:] if x["surrogate_shift_corr"] is not None]
            if cs:
                per_s.append(np.mean(cs))
        surr_vals.append(float(np.mean(per_s)) if per_s else 0.0)
    xs = np.arange(len(surr_pols))
    b5 = axes[2].bar(xs, surr_vals, width=0.52, color=[PALETTE[p] for p in surr_pols])
    axes[2].axhline(0.0, color="#111827", lw=0.9)
    for bar in b5:
        y = bar.get_height()
        off = 0.012 if y >= 0 else -0.022
        axes[2].text(bar.get_x() + bar.get_width() / 2, y + off, f"{y:+.3f}", ha="center", fontsize=8.5)
    axes[2].set_xticks(xs)
    axes[2].set_xticklabels([LABELS[p].replace(" ", "\n") for p in surr_pols], fontsize=8)
    axes[2].set_ylim(-0.12, 0.25)
    axes[2].set_ylabel("Mean Spearman ρ(Score, |Δη_true|)")
    axes[2].set_title("Surrogate-Gaming Check (Selected Batch)")

    fig.suptitle(
        "CEFW-Act vs. EMA Graph-JEPA (Collapse) & GO-CBED (Surrogate Drift) Audit — 3-Seed Tesla T4",
        y=1.03, fontsize=12, fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(REPORTS / "jepa_collapse_audit.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("Generated all 3 figures in", REPORTS)


if __name__ == "__main__":
    main()
