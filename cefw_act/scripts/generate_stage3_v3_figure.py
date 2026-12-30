"""Generate publication-ready 2x3 comparison figure for Stage 3 v3 (PrimeKG + GTEx v10)."""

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
    "entropy": "Entropy",
    "bald": "BALD (MC-Drop)",
    "go_cbed": "GO-CBED (Var-EIG)",
    "random": "Random",
    "jepa": "EMA Graph-JEPA",
}
SHORT_LABELS = {
    "cefw_act": "CEFW-Act",
    "entropy": "Entropy",
    "bald": "BALD",
    "go_cbed": "GO-CBED",
    "random": "Random",
    "jepa": "EMA-JEPA",
}


def make_stage3_v3_figure() -> Path:
    r3 = json.loads((REPORTS / "stage3_v3_results.json").read_text())
    r2 = json.loads((REPORTS / "stage3_v2_blind_ablation" / "stage3_results.json").read_text())
    agg3 = r3["aggregate_by_policy"]
    agg2 = r2["aggregate_by_policy"]
    wm3 = r3["world_model_audit"]
    ps3 = r3["per_seed_results"]
    order = ["cefw_act", "entropy", "bald", "go_cbed", "random", "jepa"]

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    fig, axes = plt.subplots(2, 3, figsize=(16.8, 9.4), dpi=180)
    edges_q = [x["cum_queried"] for x in agg3["cefw_act"]["round_curves"]]
    rounds = np.arange(0, len(edges_q))

    # (0, 0) Stage 3 v3 J@50 stability curves + Seed 42 peak highlight
    ax = axes[0, 0]
    for pol in order:
        rc = agg3[pol]["round_curves"]
        jm = np.array([x["top50_jaccard_mean"] for x in rc])
        js = np.array([x["top50_jaccard_std"] for x in rc])
        lw = 2.6 if pol == "cefw_act" else 1.5
        ls = "-" if pol in ("cefw_act", "entropy", "random") else "--"
        ax.plot(edges_q, jm, label=LABELS[pol], color=PALETTE[pol], lw=lw, ls=ls, zorder=6 if pol == "cefw_act" else 2)
        if pol == "cefw_act":
            ax.fill_between(edges_q, jm - js, jm + js, color=PALETTE[pol], alpha=0.12, zorder=1)

    s42_j = [x["top50_jaccard"] for x in ps3["42"]["policies"]["cefw_act"]["rounds"]]
    ax.plot(edges_q, s42_j, color="#064E3B", lw=1.3, ls=":", marker="^", ms=4, zorder=7, label="CEFW-Act (Seed 42)")
    ax.axhline(0.80, color="#111827", ls="-.", lw=0.9, alpha=0.65)
    ax.text(3, 0.806, "J@50 = 0.80 (Seed 42 hit at 120 assays)", fontsize=7.6, color="#111827", alpha=0.8)
    ax.set_title("A. Stage 3 v3 Shortlist Stability (J@50)")
    ax.set_xlabel("Acquired eQTL r8 / Pan-UKBB CSA Edges")
    ax.set_ylabel("Jaccard@50 vs. Full-Pool Scorer")
    ax.set_ylim(0.51, 0.86)
    ax.legend(fontsize=6.9, loc="lower right", ncol=2, frameon=True, framealpha=0.92)

    # (0, 1) Regime-boundary shift: v2 (blind tissues) vs v3 (PrimeKG + GTEx v10)
    ax = axes[0, 1]
    x = np.arange(len(order))
    bw = 0.36
    v2_vals = [agg2[p]["aussc_jaccard50_mean"] for p in order]
    v3_vals = [agg3[p]["aussc_jaccard50_mean"] for p in order]
    v2_err = [agg2[p]["aussc_jaccard50_std"] for p in order]
    v3_err = [agg3[p]["aussc_jaccard50_std"] for p in order]
    b_v2 = ax.bar(x - bw / 2, v2_vals, bw, yerr=v2_err, capsize=2.5, color="#94A3B8", label="v2: 352 edges + random tissue")
    b_v3 = ax.bar(x + bw / 2, v3_vals, bw, yerr=v3_err, capsize=2.5, color=[PALETTE[p] for p in order], label="v3: PrimeKG + GTEx v10 PCA-16")
    for bar, val in zip(b_v2, v2_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, 0.331, f"{val:.3f}", ha="center", va="bottom", fontsize=6.4, color="#0F172A", fontweight="bold")
    for bar, val, err in zip(b_v3, v3_vals, v3_err):
        ax.text(bar.get_x() + bar.get_width() / 2, val + err + 0.008, f"{val:.4f}", ha="center", va="bottom", fontsize=6.3, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_LABELS[p] for p in order], rotation=18, ha="right")
    ax.set_ylabel("AUSSC Jaccard@50 (3-seed mean ± std)")
    ax.set_title("B. Regime Shift: v2 (Blind) → v3 (PrimeKG + GTEx)")
    ax.set_ylim(0.32, 0.81)
    ax.legend(fontsize=7.6, loc="upper right", frameon=True, framealpha=0.88)

    # (0, 2) v3 Witness precision: Top-50 vs Global (exposing off-shortlist hub inflation)
    ax = axes[0, 2]
    t50_vals = [agg3[p]["final_top50_witness_precision_mean"] for p in order]
    glob_vals = [agg3[p]["final_witness_precision_mean"] for p in order]
    b1 = ax.bar(x - bw / 2, t50_vals, bw, color=[PALETTE[p] for p in order], label="Top-50 Witness Prec (actionable)")
    b2 = ax.bar(x + bw / 2, glob_vals, bw, color="#CBD5E1", edgecolor="#475569", lw=0.7, label="Global Witness Prec (all 350 genes)")
    for bar, val in zip(b1, t50_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.008, f"{val:.3f}", ha="center", fontsize=6.8, fontweight="bold")
    for bar, val in zip(b2, glob_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.008, f"{val:.3f}", ha="center", fontsize=6.6, color="#334155")
    ax.annotate(
        "2.41× Entropy\n1.32× Random\n7.2× GO-CBED",
        xy=(0 - bw / 2, t50_vals[0] + 0.025),
        xytext=(0.72, 0.29),
        arrowprops=dict(arrowstyle="->", color="#0B6E4F", lw=1.0),
        fontsize=7.4, color="#0B6E4F", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec="#0B6E4F", lw=0.7),
    )
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_LABELS[p] for p in order], rotation=18, ha="right")
    ax.set_ylabel("Precision (Witnesses / 150 Queries)")
    ax.set_title("C. v3 Witness Precision: Top-50 vs. Global")
    ax.set_ylim(0, 0.44)
    ax.legend(fontsize=7.5, loc="upper left", frameon=True, framealpha=0.88)

    # (1, 0) v3 Closed-loop coverage drift (CEFW-Act MVCP+IW+TV vs TV-only vs Naive)
    ax = axes[1, 0]
    seeds = ["42", "123", "2026"]
    cefw_cov = np.array([[x["empirical_coverage"] for x in ps3[s]["policies"]["cefw_act"]["rounds"]] for s in seeds])
    cefw_nai = np.array([[x["naive_coverage"] for x in ps3[s]["policies"]["cefw_act"]["rounds"]] for s in seeds])
    cefw_tv = np.array([[x["tv_coverage"] for x in ps3[s]["policies"]["cefw_act"]["rounds"]] for s in seeds])
    ax.axhspan(0.86, 0.96, color="#10B981", alpha=0.10, label="Target band [0.86, 0.96]")
    ax.axhline(0.90, color="#111827", ls=":", lw=1.1, label="Nominal 1 − α = 0.90")
    ax.plot(rounds, cefw_cov.mean(0), color="#0B6E4F", lw=2.5, marker="o", ms=4.5, label="MVCP+IW+TV (mean)")
    ax.fill_between(rounds, cefw_cov.min(0), cefw_cov.max(0), color="#0B6E4F", alpha=0.14, label="MVCP+IW+TV (seed range)")
    ax.plot(rounds, cefw_tv.mean(0), color="#2563EB", lw=1.8, ls="--", marker="s", ms=3.5, label="TV-decay only (mean)")
    ax.plot(rounds, cefw_nai.mean(0), color="#DC2626", lw=1.8, ls="-.", marker="x", ms=4.5, label="Naive split CP (mean)")
    ax.set_title("D. v3 Coverage Drift (26.09 → 26.12 Shift)")
    ax.set_xlabel("Replay Round t (B = 30 edges / round)")
    ax.set_ylabel("Empirical Coverage (α = 0.10)")
    ax.set_ylim(0.84, 0.93)
    ax.legend(fontsize=7.3, loc="upper right", frameon=True, framealpha=0.88)

    # (1, 1) Real-data anti-collapse audit (v3 PrimeKG + eQTL r8)
    ax = axes[1, 1]
    cefw_m = [
        np.mean([w["cefw_val"]["recall_at_10"] for w in wm3]),
        np.mean([w["cefw_val"]["spearman_rho"] for w in wm3]),
        np.mean([w["cefw_val"]["outcome_acc"] for w in wm3]),
        np.mean([w["cefw_val"]["effective_rank"] for w in wm3]) / 64.0,
    ]
    jepa_m = [
        np.mean([w["jepa_val"]["recall_at_10"] for w in wm3]),
        np.mean([w["jepa_val"]["spearman_rho"] for w in wm3]),
        np.mean([w["jepa_val"]["outcome_acc"] for w in wm3]),
        np.mean([w["jepa_val"]["effective_rank"] for w in wm3]) / 64.0,
    ]
    cefw_raw_lbl = [f"{cefw_m[0]:.3f}", f"{cefw_m[1]:.3f}", f"{cefw_m[2]:.3f}", f"{cefw_m[3]*64:.1f}/64"]
    jepa_raw_lbl = [f"{jepa_m[0]:.3f}", f"{jepa_m[1]:.3f}", f"{jepa_m[2]:.3f}", f"{jepa_m[3]*64:.1f}/64"]
    cats = ["Delta R@10\n(3.25×)", "Spearman ρ\n(2.32×)", "Outcome Acc", "eRank / 64\n(Spectral)"]
    xc = np.arange(len(cats))
    b1 = ax.bar(xc - bw / 2, cefw_m, bw, color="#0B6E4F", label="CEFW-Act")
    b2 = ax.bar(xc + bw / 2, jepa_m, bw, color="#DC2626", label="EMA Graph-JEPA")
    for bar, lbl in zip(b1, cefw_raw_lbl):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02, lbl, ha="center", fontsize=7.5, fontweight="bold")
    for bar, lbl in zip(b2, jepa_raw_lbl):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02, lbl, ha="center", fontsize=7.5)
    ax.set_xticks(xc)
    ax.set_xticklabels(cats)
    ax.set_ylim(0, 0.96)
    ax.set_ylabel("Validation Metric (3-seed mean)")
    ax.set_title("E. v3 Anti-Collapse Audit (PrimeKG + eQTL r8)")
    ax.legend(fontsize=7.8, loc="upper left", frameon=True, framealpha=0.88)

    # (1, 2) Final-round CSA-strata group coverages (diagnosing wGap = 0.0813)
    ax = axes[1, 2]
    strata = [
        ("CSA_depleted_high_deg", "Depl. / High-Deg"),
        ("CSA_depleted_low_deg", "Depl. / Low-Deg"),
        ("CSA_covered_high_deg", "Cov. / High-Deg"),
        ("CSA_covered_low_deg", "Cov. / Low-Deg"),
    ]
    xs = np.arange(len(strata))
    bw3 = 0.25
    for idx, pol in enumerate(["cefw_act", "entropy", "random"]):
        vals = [np.mean([ps3[s]["policies"][pol]["rounds"][-1]["group_coverages"][k] for s in seeds]) for k, _ in strata]
        bars = ax.bar(xs + (idx - 1) * bw3, vals, bw3, color=PALETTE[pol], label=SHORT_LABELS[pol])
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.005, f"{v:.3f}", ha="center", fontsize=6.4, rotation=90, va="bottom")
    ax.axhline(0.90, color="#111827", ls=":", lw=1.0, label="Nominal 0.90")
    ax.axhline(0.86, color="#DC2626", ls="--", lw=0.9, alpha=0.6)
    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl in strata], rotation=12, ha="right")
    ax.set_ylim(0.76, 0.995)
    ax.set_ylabel("Final-Round Coverage (3-seed mean)")
    ax.set_title("F. v3 Final Group Coverage (CSA Strata)")
    ax.legend(fontsize=7.3, loc="lower left", ncol=2, frameon=True, framealpha=0.88)

    fig.suptitle(
        "CEFW-Act Stage 3 v3: PrimeKG (T2D-Stripped) + GTEx v10 PCA-16 vs. Archived Blind-Tissue v2 (3 Seeds, Tesla T4, 0.286 GB VRAM)",
        y=1.01, fontsize=12.6, fontweight="bold",
    )
    fig.text(
        0.5, -0.015,
        "Strict v3 verdict: FAIL (+7.01%/+5.29% AUSSC vs Random/Entropy; global wit −14.05%/+1.09% vs top-50 lift 1.32×/2.41×; "
        "CEFW mean under-cov 0.0280 vs naive 0.0201; compute PASS: 154.4 s, 0.286 GB VRAM).",
        ha="center", fontsize=8.4, color="#334155", style="italic",
    )
    plt.tight_layout()
    out = REPORTS / "stage3_v3_comparison.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Generated {out}")
    return out


if __name__ == "__main__":
    make_stage3_v3_figure()
