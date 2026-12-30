"""Generate publication-grade 2x3 cross-disease rigor figure (T2D 15s + AD 15s + witness flips)."""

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
    "entropy": "#D97706",
    "bald": "#2563EB",
    "go_cbed": "#7C3AED",
    "random": "#6C757D",
    "jepa": "#DC2626",
}
SHORT = {
    "cefw_act": "CEFW-Act",
    "entropy": "Entropy",
    "bald": "BALD",
    "go_cbed": "GO-CBED",
    "random": "Random",
    "jepa": "EMA-JEPA",
}


def make_figure() -> Path:
    stats = json.loads((REPORTS / "rigor_stats_summary.json").read_text())
    t2d = json.loads((REPORTS / "stage3_v3_2_t2d_results.json").read_text())
    ad = json.loads((REPORTS / "stage3_ad_15seed_results.json").read_text())
    v3 = json.loads((REPORTS / "stage3_v3_results.json").read_text())

    plt.rcParams.update({
        "font.size": 9.2,
        "axes.titlesize": 10.6,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    fig, axes = plt.subplots(2, 3, figsize=(17.2, 9.6), dpi=180)
    bls = ["entropy", "random", "bald", "jepa", "go_cbed"]

    # Panel A: T2D 15-seed paired forest plot (AUSSC_J50: CEFW - Baseline)
    ax = axes[0, 0]
    ys = np.arange(len(bls))[::-1]
    for y, bl in zip(ys, bls):
        st = stats["t2d_15seed"]["comparisons"]["AUSSC_J50"][bl]
        col = "#0B6E4F" if st["ci95_lo"] > 0 else ("#DC2626" if st["ci95_hi"] < 0 else "#475569")
        ax.errorbar(st["diff_mean"], y, xerr=[[st["diff_mean"] - st["ci95_lo"]], [st["ci95_hi"] - st["diff_mean"]]],
                    fmt="o", color=col, ecolor=col, elinewidth=2.1, capsize=4, ms=6.5, zorder=4)
        p_txt = f"p={st['wilcoxon_p_two_sided']:.4f}" if st["wilcoxon_p_two_sided"] >= 0.0001 else "p<0.0001"
        ax.text(0.092, y, f"{p_txt}  ({st['wtl']})", va="center", ha="left", fontsize=7.6, color=col, fontweight="bold")
    ax.axvline(0.0, color="#111827", ls="--", lw=1.1)
    ax.set_yticks(ys); ax.set_yticklabels([f"vs. {SHORT[b]}" for b in bls])
    ax.set_xlim(-0.035, 0.165)
    ax.set_xlabel("Δ AUSSC J@50 (CEFW-Act − Baseline, 95% Boot CI)")
    ax.set_title("A. T2D 15-Seed Paired AUSSC (p & W/T/L)")

    # Panel B: AD 15-seed paired forest plot (AUSSC_J50: CEFW - Baseline)
    ax = axes[0, 1]
    for y, bl in zip(ys, bls):
        st = stats["ad_15seed"]["comparisons"]["AUSSC_J50"][bl]
        col = "#0B6E4F" if st["ci95_lo"] > 0 else ("#DC2626" if st["ci95_hi"] < 0 else "#475569")
        ax.errorbar(st["diff_mean"], y, xerr=[[st["diff_mean"] - st["ci95_lo"]], [st["ci95_hi"] - st["diff_mean"]]],
                    fmt="o", color=col, ecolor=col, elinewidth=2.1, capsize=4, ms=6.5, zorder=4)
        p_txt = f"p={st['wilcoxon_p_two_sided']:.4f}"
        ax.text(0.048, y, f"{p_txt}  ({st['wtl']})", va="center", ha="left", fontsize=7.6, color=col, fontweight="bold")
    ax.axvline(0.0, color="#111827", ls="--", lw=1.1)
    ax.set_yticks(ys); ax.set_yticklabels([f"vs. {SHORT[b]}" for b in bls])
    ax.set_xlim(-0.095, 0.125)
    ax.set_xlabel("Δ AUSSC J@50 (CEFW-Act − Baseline, 95% Boot CI)")
    ax.set_title("B. AD 15-Seed Paired AUSSC (p & W/T/L)")

    # Panel C: Universal Anti-Collapse across 30 real-data seeds (T2D + AD)
    ax = axes[0, 2]
    cats = ["T2D ΔR@10\n(3.27×, 15/0/0)", "T2D ρ\n(2.49×, 15/0/0)", "AD ΔR@10\n(6.35×, 15/0/0)", "AD ρ\n(2.84×, 15/0/0)", "T2D eRank/64\n(0/0/15)", "AD eRank/64\n(0/0/15)"]
    cefw_v = [
        stats["t2d_15seed"]["wm_audit"]["delta_R@10"]["mean_a"],
        stats["t2d_15seed"]["wm_audit"]["spearman_rho"]["mean_a"],
        stats["ad_15seed"]["wm_audit"]["delta_R@10"]["mean_a"],
        stats["ad_15seed"]["wm_audit"]["spearman_rho"]["mean_a"],
        stats["t2d_15seed"]["wm_audit"]["effective_rank"]["mean_a"] / 64.0,
        stats["ad_15seed"]["wm_audit"]["effective_rank"]["mean_a"] / 64.0,
    ]
    jepa_v = [
        stats["t2d_15seed"]["wm_audit"]["delta_R@10"]["mean_b"],
        stats["t2d_15seed"]["wm_audit"]["spearman_rho"]["mean_b"],
        stats["ad_15seed"]["wm_audit"]["delta_R@10"]["mean_b"],
        stats["ad_15seed"]["wm_audit"]["spearman_rho"]["mean_b"],
        stats["t2d_15seed"]["wm_audit"]["effective_rank"]["mean_b"] / 64.0,
        stats["ad_15seed"]["wm_audit"]["effective_rank"]["mean_b"] / 64.0,
    ]
    xc = np.arange(len(cats))
    bw = 0.36
    b1 = ax.bar(xc - bw / 2, cefw_v, bw, color="#0B6E4F", label="CEFW-Act (30/30 wins)")
    b2 = ax.bar(xc + bw / 2, jepa_v, bw, color="#DC2626", label="EMA Graph-JEPA")
    for i, (bar, v) in enumerate(zip(b1, cefw_v)):
        lbl = f"{v*64:.1f}" if i >= 4 else f"{v:.3f}"
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.018, lbl, ha="center", fontsize=6.4, fontweight="bold")
    for i, (bar, v) in enumerate(zip(b2, jepa_v)):
        lbl = f"{v*64:.1f}" if i >= 4 else f"{v:.3f}"
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.018, lbl, ha="center", fontsize=6.3)
    ax.set_xticks(xc); ax.set_xticklabels(cats, fontsize=6.9, rotation=22, ha="right")
    ax.set_ylim(0, 1.09); ax.set_ylabel("Validation Metric (15-seed mean)")
    ax.set_title("C. Anti-Collapse Across 30 Real-Data Seeds")
    ax.legend(fontsize=7.6, loc="upper right", frameon=True, framealpha=0.90)

    # Panel D: T2D 15-seed Top-50 vs Global Witness Precision (off-shortlist waste ratio)
    ax = axes[1, 0]
    order_d = ["cefw_act", "entropy", "bald", "random", "jepa", "go_cbed"]
    xd = np.arange(len(order_d))
    tw = [t2d["aggregate_by_policy"][p]["final_top50_witness_precision_mean"] for p in order_d]
    gw = [t2d["aggregate_by_policy"][p]["final_witness_precision_mean"] for p in order_d]
    ratios = [stats["t2d_15seed"]["off_shortlist_ratio"][p]["global_over_top50"] for p in order_d]
    b1 = ax.bar(xd - bw / 2, tw, bw, color=[PALETTE[p] for p in order_d], label="Top-50 Witness Prec")
    b2 = ax.bar(xd + bw / 2, gw, bw, color="#CBD5E1", edgecolor="#475569", lw=0.7, label="Global Witness Prec (all 350)")
    for i, (bar, v) in enumerate(zip(b1, tw)):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.007, f"{v:.3f}", ha="center", fontsize=6.5, fontweight="bold")
    for i, (bar, v, r) in enumerate(zip(b2, gw, ratios)):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.007, f"{v:.2f}\n({r:.1f}×)", ha="center", fontsize=6.1, color="#334155")
    ax.set_xticks(xd); ax.set_xticklabels([SHORT[p] for p in order_d], rotation=16, ha="right")
    ax.set_ylim(0, 0.42); ax.set_ylabel("Precision (Witnesses / 150 Queries)")
    ax.set_title("D. T2D 15s Off-Shortlist Waste (Global / Top-50)")
    ax.legend(fontsize=7.5, loc="upper left", frameon=True, framealpha=0.90)

    # Panel E: Per-stratum Mondrian+TV coverage (15s T2D vs 15s AD vs buggy v3 MVCP+IW+TV)
    ax = axes[1, 1]
    t2d_keys = ["CSA_depleted_high_deg", "CSA_depleted_low_deg", "CSA_covered_high_deg", "CSA_covered_low_deg"]
    ad_keys = ["cov_high_deg", "cov_low_deg", "scarce_high_deg", "scarce_low_deg"]
    labels_e = ["High-Deg\n(S0)", "Low-Deg\n(S1*)", "High-Deg\n(S2)", "Low-Deg\n(S3)"]
    xe = np.arange(4)
    bw3 = 0.25
    v3_g = [np.mean([v3["per_seed_results"][str(s)]["policies"]["cefw_act"]["rounds"][-1]["group_coverages"][k] for s in [42, 123, 2026]]) for k in t2d_keys]
    t2d_g = [t2d["aggregate_by_policy"]["cefw_act"]["final_group_coverages_mean"][k] for k in t2d_keys]
    ad_g = [ad["aggregate_by_policy"]["cefw_act"]["final_group_coverages_mean"][k] for k in ad_keys]
    for idx, (vals, col, lbl) in enumerate([
        (v3_g, "#DC2626", "T2D v3 MVCP+IW+TV (3s bug)"),
        (t2d_g, "#0B6E4F", "T2D Mondrian+TV (15s, r=5)"),
        (ad_g, "#2563EB", "AD Mondrian+TV (15s, r=5)"),
    ]):
        bars = ax.bar(xe + (idx - 1) * bw3, vals, bw3, color=col, label=lbl)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.004, f"{v:.3f}", ha="center", fontsize=6.0, rotation=90, va="bottom")
    ax.axhline(0.90, color="#111827", ls=":", lw=1.1, label="Nominal 0.90")
    ax.axhline(0.86, color="#DC2626", ls="--", lw=0.8, alpha=0.6)
    ax.set_xticks(xe); ax.set_xticklabels(labels_e, fontsize=8.0)
    ax.set_ylim(0.77, 0.985); ax.set_ylabel("Final-Round Stratum Coverage")
    ax.set_title("E. Per-Stratum Coverage (S1* = Depl./Low-Deg)")
    ax.legend(fontsize=6.8, loc="lower right", frameon=True, framealpha=0.90)

    # Panel F: Concrete literature-verified T2D flipped-gene witness dumbbell chart
    ax = axes[1, 2]
    cases = [
        ("PCSK1  (CSA, gw)", 51, 26, "#0B6E4F"),
        ("C2CD4A (Pancreas, gw)", 61, 39, "#0B6E4F"),
        ("STXBP6 (CSA, gw)", 61, 48, "#0B6E4F"),
        ("ERN1   (CSA, gw)", 37, 56, "#D97706"),
        ("KCNK17 (AdipVisc, gw)", 36, 76, "#D97706"),
        ("HTR2A  (CSA, ChEMBL)", 46, 148, "#DC2626"),
    ]
    yc = np.arange(len(cases))[::-1]
    for y, (lbl, rb, ra, col) in zip(yc, cases):
        ax.plot([rb, ra], [y, y], color=col, lw=2.3, alpha=0.85, zorder=2)
        ax.scatter([rb], [y], color="#FFFFFF", edgecolor=col, s=55, lw=1.8, zorder=3, label="Rank before" if y == 5 else None)
        ax.scatter([ra], [y], color=col, s=62, zorder=4, label="Rank after" if y == 5 else None)
        tx = max(rb, ra) + 3
        ax.text(tx, y, f"{rb} → {ra}", va="center", fontsize=7.5, color=col, fontweight="bold")
    ax.axvline(50, color="#111827", ls="-.", lw=1.1, label="Top-50 cutoff")
    ax.set_yticks(yc); ax.set_yticklabels([c[0] for c in cases], fontsize=8.0)
    ax.set_xlim(12, 192)
    ax.set_xlabel("Candidate Rank (lower = higher priority)")
    ax.set_title("F. T2D Literature-Verified Flipped Witnesses")
    ax.legend(fontsize=7.2, loc="upper right", frameon=True, framealpha=0.92)

    fig.suptitle(
        "CEFW-Act Cross-Disease Rigor Audit: T2D (MONDO_0005148, 15 Seeds) & Alzheimer's (MONDO_0004975, 15 Seeds) on Tesla T4 (<0.29 GB VRAM)",
        y=1.01, fontsize=12.4, fontweight="bold",
    )
    fig.text(
        0.5, -0.015,
        "Universal 30/30 anti-collapse win (p<=0.00065) & nominal 0.8997 mean coverage on both diseases. "
        "T2D: CEFW-Act beats Random/BALD/JEPA/GO-CBED (p<=0.009 AUSSC, p<=0.033 Top-50 Wit; ties Entropy). "
        "AD (32.6 witnesses, no ancestry conflict): beats Random/JEPA on AUSSC & Entropy on P@50 (p=0.031); Entropy leads AUSSC (p=0.004).",
        ha="center", fontsize=8.1, color="#334155", style="italic",
    )
    plt.tight_layout()
    out = REPORTS / "cefw_cross_disease_rigor.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Generated {out}")
    return out


if __name__ == "__main__":
    make_figure()
