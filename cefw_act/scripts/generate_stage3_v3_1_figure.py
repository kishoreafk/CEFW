"""Generate publication-ready 2x3 figure for 5-seed Stage 3 v3.1 (Mondrian + TV-decay)."""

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
    "jepa": "#DC2626",
    "entropy": "#D97706",
    "random": "#6C757D",
    "bald": "#2563EB",
    "go_cbed": "#7C3AED",
}
LABELS = {
    "cefw_act": "CEFW-Act (ours)",
    "jepa": "EMA Graph-JEPA",
    "entropy": "Entropy",
    "random": "Random",
    "bald": "BALD (MC-Drop)",
    "go_cbed": "GO-CBED (Var-EIG)",
}
SHORT_LABELS = {
    "cefw_act": "CEFW-Act",
    "jepa": "EMA-JEPA",
    "entropy": "Entropy",
    "random": "Random",
    "bald": "BALD",
    "go_cbed": "GO-CBED",
}


def make_stage3_v3_1_figure() -> Path:
    r31 = json.loads((REPORTS / "stage3_v3_1_results.json").read_text())
    r3 = json.loads((REPORTS / "stage3_v3_results.json").read_text())
    r2 = json.loads((REPORTS / "stage3_v2_blind_ablation" / "stage3_results.json").read_text())

    agg31 = r31["aggregate_by_policy"]
    agg3 = r3["aggregate_by_policy"]
    agg2 = r2["aggregate_by_policy"]
    wm31 = r31["world_model_audit"]
    ps31 = r31["per_seed_results"]
    seeds = [str(s) for s in r31["seeds"]]
    order = ["cefw_act", "jepa", "entropy", "random", "bald", "go_cbed"]
    order_b = ["cefw_act", "entropy", "bald", "go_cbed", "random", "jepa"]

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.8,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    fig, axes = plt.subplots(2, 3, figsize=(16.8, 9.4), dpi=180)
    edges_q = [x["cum_queried"] for x in agg31["cefw_act"]["round_curves"]]
    rounds = np.arange(0, len(edges_q))

    # A: 5-seed J@50 stability curves + Seeds 42 & 99 reaching J@50 = 0.818
    ax = axes[0, 0]
    for pol in order:
        rc = agg31[pol]["round_curves"]
        jm = np.array([x["top50_jaccard_mean"] for x in rc])
        js = np.array([x["top50_jaccard_std"] for x in rc])
        lw = 2.6 if pol == "cefw_act" else 1.45
        ls = "-" if pol in ("cefw_act", "entropy", "random") else "--"
        ax.plot(edges_q, jm, label=LABELS[pol], color=PALETTE[pol], lw=lw, ls=ls, zorder=6 if pol == "cefw_act" else 2)
        if pol == "cefw_act":
            ax.fill_between(edges_q, jm - js, jm + js, color=PALETTE[pol], alpha=0.11, zorder=1)
    for sk, mk, col in [("42", "^", "#064E3B"), ("99", "s", "#047857")]:
        sj = [x["top50_jaccard"] for x in ps31[sk]["policies"]["cefw_act"]["rounds"]]
        ax.plot(edges_q, sj, color=col, lw=1.1, ls=":", marker=mk, ms=3.5, alpha=0.85, label=f"CEFW (Seed {sk})")
    ax.axhline(0.80, color="#111827", ls="-.", lw=0.9, alpha=0.6)
    ax.text(2, 0.807, "J@50 = 0.80 (Seeds 42 & 99 hit 0.818 at 150)", fontsize=7.2, color="#111827", alpha=0.82)
    ax.set_title("A. 5-Seed Shortlist Stability (v3.1 J@50)")
    ax.set_xlabel("Acquired eQTL r8 / Pan-UKBB CSA Edges")
    ax.set_ylabel("Jaccard@50 vs. Full-Pool Scorer")
    ax.set_ylim(0.50, 0.86)
    ax.legend(fontsize=6.6, loc="lower right", ncol=2, frameon=True, framealpha=0.92)

    # B: v2 (blind, 3s) vs v3.1 (PrimeKG+GTEx+Mondrian, 5s) AUSSC_J50
    ax = axes[0, 1]
    x = np.arange(len(order_b))
    bw = 0.36
    v2_vals = [agg2[p]["aussc_jaccard50_mean"] for p in order_b]
    v31_vals = [agg31[p]["aussc_jaccard50_mean"] for p in order_b]
    v2_err = [agg2[p]["aussc_jaccard50_std"] for p in order_b]
    v31_err = [agg31[p]["aussc_jaccard50_std"] for p in order_b]
    ax.bar(x - bw / 2, v2_vals, bw, yerr=v2_err, capsize=2.3, color="#94A3B8", label="v2: 352 edges + blind tissue (3 seeds)")
    ax.bar(x + bw / 2, v31_vals, bw, yerr=v31_err, capsize=2.3, color=[PALETTE[p] for p in order_b], label="v3.1: PrimeKG + GTEx + Mondrian (5 seeds)")
    for i, val in enumerate(v2_vals):
        ax.text(x[i] - bw / 2, 0.331, f"{val:.3f}", ha="center", va="bottom", fontsize=6.3, color="#0F172A", fontweight="bold")
    for i, (val, err) in enumerate(zip(v31_vals, v31_err)):
        ax.text(x[i] + bw / 2, val + err + 0.008, f"{val:.4f}", ha="center", va="bottom", fontsize=6.2, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_LABELS[p] for p in order_b], rotation=18, ha="right")
    ax.set_ylabel("AUSSC Jaccard@50 (mean ± std)")
    ax.set_title("B. Regime Shift: v2 (Blind) → v3.1 (5 Seeds)")
    ax.set_ylim(0.32, 0.80)
    ax.legend(fontsize=7.3, loc="upper right", frameon=True, framealpha=0.88)

    # C: v3.1 Top-50 vs Global Witness Precision (5 seeds)
    ax = axes[0, 2]
    t50_vals = [agg31[p]["final_top50_witness_precision_mean"] for p in order_b]
    glob_vals = [agg31[p]["final_witness_precision_mean"] for p in order_b]
    b1 = ax.bar(x - bw / 2, t50_vals, bw, color=[PALETTE[p] for p in order_b], label="Top-50 Witness Prec (actionable)")
    b2 = ax.bar(x + bw / 2, glob_vals, bw, color="#CBD5E1", edgecolor="#475569", lw=0.7, label="Global Witness Prec (all 350 genes)")
    for bar, val in zip(b1, t50_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.008, f"{val:.3f}", ha="center", fontsize=6.7, fontweight="bold")
    for bar, val in zip(b2, glob_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.008, f"{val:.3f}", ha="center", fontsize=6.5, color="#334155")
    ax.annotate(
        "2.32× Random\n1.89× Entropy\n4.63× GO-CBED",
        xy=(0 - bw / 2, t50_vals[0] + 0.025),
        xytext=(0.72, 0.28),
        arrowprops=dict(arrowstyle="->", color="#0B6E4F", lw=1.0),
        fontsize=7.3, color="#0B6E4F", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec="#0B6E4F", lw=0.7),
    )
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_LABELS[p] for p in order_b], rotation=18, ha="right")
    ax.set_ylabel("Precision (Witnesses / 150 Queries)")
    ax.set_title("C. v3.1 Witness Precision: Top-50 vs. Global")
    ax.set_ylim(0, 0.43)
    ax.legend(fontsize=7.3, loc="upper left", frameon=True, framealpha=0.88)

    # D: Calibration Fix: v3 (MVCP+IW+TV, 3s) vs v3.1 (Mondrian+TV, 5s) vs Naive (5s)
    ax = axes[1, 0]
    v3_cov_m = np.array([c["coverage_mean"] for c in agg3["cefw_act"]["round_curves"]])
    v31_cov = np.array([[x["empirical_coverage"] for x in ps31[s]["policies"]["cefw_act"]["rounds"]] for s in seeds])
    v31_nai = np.array([[x["naive_coverage"] for x in ps31[s]["policies"]["cefw_act"]["rounds"]] for s in seeds])
    ax.axhspan(0.86, 0.96, color="#10B981", alpha=0.10, label="Target band [0.86, 0.96]")
    ax.axhline(0.90, color="#111827", ls=":", lw=1.1, label="Nominal 1 − α = 0.90")
    ax.plot(rounds, v31_cov.mean(0), color="#0B6E4F", lw=2.6, marker="o", ms=4.5, label="v3.1 Mondrian+TV (5s mean)")
    ax.fill_between(rounds, v31_cov.min(0), v31_cov.max(0), color="#0B6E4F", alpha=0.13, label="v3.1 seed range [0.866, 0.931]")
    ax.plot(rounds, v31_nai.mean(0), color="#2563EB", lw=1.8, ls="-.", marker="x", ms=4.2, label="Naive split CP (5s mean)")
    ax.plot(rounds, v3_cov_m, color="#DC2626", lw=2.0, ls="--", marker="s", ms=3.8, label="v3 MVCP+IW+TV (3s mean, bug)")
    ax.set_title("D. Coverage Fix: v3 → v3.1 Mondrian+TV")
    ax.set_xlabel("Replay Round t (B = 30 edges / round)")
    ax.set_ylabel("Empirical Coverage (α = 0.10)")
    ax.set_ylim(0.84, 0.95)
    ax.legend(fontsize=6.9, loc="upper right", frameon=True, framealpha=0.90)

    # E: 5-seed anti-collapse audit (v3.1)
    ax = axes[1, 1]
    cefw_m = [
        np.mean([w["cefw_val"]["recall_at_10"] for w in wm31]),
        np.mean([w["cefw_val"]["spearman_rho"] for w in wm31]),
        np.mean([w["cefw_val"]["outcome_acc"] for w in wm31]),
        np.mean([w["cefw_val"]["effective_rank"] for w in wm31]) / 64.0,
    ]
    jepa_m = [
        np.mean([w["jepa_val"]["recall_at_10"] for w in wm31]),
        np.mean([w["jepa_val"]["spearman_rho"] for w in wm31]),
        np.mean([w["jepa_val"]["outcome_acc"] for w in wm31]),
        np.mean([w["jepa_val"]["effective_rank"] for w in wm31]) / 64.0,
    ]
    cefw_lbl = [f"{cefw_m[0]:.3f}", f"{cefw_m[1]:.3f}", f"{cefw_m[2]:.3f}", f"{cefw_m[3]*64:.1f}/64"]
    jepa_lbl = [f"{jepa_m[0]:.3f}", f"{jepa_m[1]:.3f}", f"{jepa_m[2]:.3f}", f"{jepa_m[3]*64:.1f}/64"]
    cats = ["Delta R@10\n(2.96×)", "Spearman ρ\n(2.71×)", "Outcome Acc", "eRank / 64\n(Spectral)"]
    xc = np.arange(len(cats))
    b1 = ax.bar(xc - bw / 2, cefw_m, bw, color="#0B6E4F", label="CEFW-Act (5s)")
    b2 = ax.bar(xc + bw / 2, jepa_m, bw, color="#DC2626", label="EMA Graph-JEPA (5s)")
    for bar, lbl in zip(b1, cefw_lbl):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02, lbl, ha="center", fontsize=7.4, fontweight="bold")
    for bar, lbl in zip(b2, jepa_lbl):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02, lbl, ha="center", fontsize=7.4)
    ax.set_xticks(xc)
    ax.set_xticklabels(cats)
    ax.set_ylim(0, 0.96)
    ax.set_ylabel("Validation Metric (5-seed mean)")
    ax.set_title("E. 5-Seed Anti-Collapse Audit (PrimeKG + eQTL r8)")
    ax.legend(fontsize=7.6, loc="upper left", frameon=True, framealpha=0.88)

    # F: Low-degree CSA stratum rescue: v3 (MVCP+IW+TV) vs v3.1 (Mondrian+TV, matched 3s & 5s)
    ax = axes[1, 2]
    strata = [
        ("CSA_depleted_high_deg", "Depl. / High-Deg"),
        ("CSA_depleted_low_deg", "Depl. / Low-Deg"),
        ("CSA_covered_high_deg", "Cov. / High-Deg"),
        ("CSA_covered_low_deg", "Cov. / Low-Deg"),
    ]
    xs = np.arange(len(strata))
    bw3 = 0.25
    s3 = ["42", "123", "2026"]
    v3_g = [np.mean([r3["per_seed_results"][s]["policies"]["cefw_act"]["rounds"][-1]["group_coverages"][k] for s in s3]) for k, _ in strata]
    v31_3s = [np.mean([ps31[s]["policies"]["cefw_act"]["rounds"][-1]["group_coverages"][k] for s in s3]) for k, _ in strata]
    v31_5s = [agg31["cefw_act"]["final_group_coverages_mean"][k] for k, _ in strata]
    for idx, (vals, col, lbl) in enumerate([
        (v3_g, "#DC2626", "v3 MVCP+IW+TV (3s)"),
        (v31_3s, "#047857", "v3.1 Mondrian+TV (same 3s)"),
        (v31_5s, "#0B6E4F", "v3.1 Mondrian+TV (all 5s)"),
    ]):
        bars = ax.bar(xs + (idx - 1) * bw3, vals, bw3, color=col, alpha=0.85 if idx == 1 else 1.0, label=lbl)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.004, f"{v:.3f}", ha="center", fontsize=6.1, rotation=90, va="bottom")
    ax.axhline(0.90, color="#111827", ls=":", lw=1.0, label="Nominal 0.90")
    ax.axhline(0.86, color="#DC2626", ls="--", lw=0.9, alpha=0.6)
    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl in strata], rotation=12, ha="right")
    ax.set_ylim(0.76, 0.995)
    ax.set_ylabel("Final-Round Coverage (CEFW-Act)")
    ax.set_title("F. Stratum Coverage Rescue: v3 → v3.1")
    ax.legend(fontsize=6.9, loc="lower left", ncol=2, frameon=True, framealpha=0.90)

    fig.suptitle(
        "CEFW-Act Stage 3 v3.1: Finite-Sample Mondrian (deg × CSA) + TV-Decay Calibration (5 Seeds, Tesla T4, 0.286 GB VRAM)",
        y=1.01, fontsize=12.4, fontweight="bold",
    )
    fig.text(
        0.5, -0.015,
        "5/6 v3.1 checks PASS (all 30/30 CEFW cells >= 0.8657, rank #1 AUSSC/KT@50/Top-50 Witness, 2.96× anti-collapse, 244.2 s, 0.286 GB VRAM). "
        "Mean under-cov cut 42.5% (0.0280 → 0.0161; max 0.0343 < naive 0.0400; 5s mean vs naive 0.0132 due to Jensen variance on Seeds 123/2026).",
        ha="center", fontsize=8.3, color="#334155", style="italic",
    )
    plt.tight_layout()
    out = REPORTS / "stage3_v3_1_comparison.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Generated {out}")
    return out


if __name__ == "__main__":
    make_stage3_v3_1_figure()
