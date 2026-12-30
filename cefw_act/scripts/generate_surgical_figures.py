"""Generate publication-ready 2x2 surgical figure: reports/v4_surgical_g2_g3.png."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPORTS = Path(__file__).resolve().parents[1] / "reports"


def main() -> int:
    g2 = json.loads((REPORTS / "g2_ad_surgical_audit.json").read_text())
    g3 = json.loads((REPORTS / "g3_conformal_sweep.json").read_text())
    ad_ns_path = REPORTS / "ad_ns_15seed.json"
    ad_ns = json.loads(ad_ns_path.read_text()) if ad_ns_path.exists() else None

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.4), dpi=180)
    fig.subplots_adjust(hspace=0.36, wspace=0.24, left=0.07, right=0.97, top=0.92, bottom=0.08)
    fig.suptitle(r"CEFW-Act v4 Surgical Audit: AD $h_\psi$ Self-Count Shortcut Fix & G3 Mondrian+TV Recovery ($n = 15$ Seeds/Disease)", fontsize=12.4, fontweight="bold", y=0.97)

    # --- Panel (a): AD Per-Study p_nn Calibration ---
    ax = axes[0, 0]
    studies = [
        ("QTD000434_ROSMAP_DLPFC", "ROSMAP\nDLPFC"),
        ("QTD000181_GTEx_brain_hippocampus", "GTEx\nHippocampus"),
        ("QTD000146_GTEx_brain_amygdala", "GTEx\nAmygdala"),
        ("QTD000609_OneK1K_CD14_Mono", "OneK1K\nCD14+ Mono"),
    ]
    ps = g2["ad"]["u0_calibration_audit"]["per_study"]
    emp_v = [ps[k]["raw"]["emp_nonnull_rate"] for k, _ in studies]
    sc_raw = [ps[k]["raw"]["mean_pred_pnn"] for k, _ in studies]
    sc_cal = [ps[k]["Tout_cal"]["mean_pred_pnn"] for k, _ in studies]
    x = np.arange(len(studies))
    if ad_ns is not None:
        ns_seeds = [str(s) for s in ad_ns["seeds"]]
        ns_raw = [float(np.mean([ad_ns["per_seed"][s]["u0_audit"]["per_study"][k]["raw"]["mean_pred_pnn"] for s in ns_seeds])) for k, _ in studies]
        ns_cal = [float(np.mean([ad_ns["per_seed"][s]["u0_audit"]["per_study"][k]["Tout_cal"]["mean_pred_pnn"] for s in ns_seeds])) for k, _ in studies]
        ns_ece_r = float(np.mean([ad_ns["per_seed"][s]["u0_audit"]["u0_all_raw"]["ece_nn"] for s in ns_seeds]))
        ns_ece_c = float(np.mean([ad_ns["per_seed"][s]["u0_audit"]["u0_all_Tout"]["ece_nn"] for s in ns_seeds]))
        w = 0.165
        ax.bar(x - 2 * w, emp_v, w, label="Empirical rate", color="#2c3e50")
        ax.bar(x - 1 * w, sc_raw, w, label=f"Shortcut raw (ECE {g2['ad']['u0_calibration_audit']['u0_all_raw']['ece_nn']:.2f})", color="#d9534f")
        ax.bar(x + 0 * w, sc_cal, w, label=f"Shortcut+Tout (ECE {g2['ad']['u0_calibration_audit']['u0_all_Tout']['ece_nn']:.2f})", color="#f0ad4e")
        ax.bar(x + 1 * w, ns_raw, w, label=f"AD-NS raw (ECE {ns_ece_r:.2f})", color="#5bc0de")
        ax.bar(x + 2 * w, ns_cal, w, label=f"AD-NS+Tout (ECE {ns_ece_c:.2f})", color="#1f77b4")
    else:
        w = 0.25
        ax.bar(x - w, emp_v, w, label="Empirical rate", color="#2c3e50")
        ax.bar(x, sc_raw, w, label="Shortcut raw", color="#d9534f")
        ax.bar(x + w, sc_cal, w, label="Shortcut+Tout", color="#f0ad4e")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in studies])
    ax.set_ylim(0, 1.09)
    ax.set_ylabel(r"Mean Predicted vs. Empirical $p(\tilde{o} \neq 0)$")
    ax.set_title(r"(a) AD Unseen-Study Outcome Calibration ($\mathcal{U}_0$, $t=0$)")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(loc="upper right", frameon=True, fontsize=7.2)

    # --- Panel (b): AD Queried-Edge Rank Histogram ---
    ax = axes[0, 1]
    bins = ["1-25", "26-40", "41-50", "51-60", "61-75", "76-100", "101-150", "151+"]
    bx = np.arange(len(bins))
    pa_ad = g2["ad"]["policy_aggregate"]
    ent_h = [pa_ad["entropy"]["rank_hist_cur_mean"][b] for b in bins]
    raw_h = [pa_ad["ecsc_raw_taucal"]["rank_hist_cur_mean"][b] for b in bins]
    tou_h = [pa_ad["ecsc_Tout_taucal"]["rank_hist_cur_mean"][b] for b in bins]
    if ad_ns is not None:
        ns_seeds = [str(s) for s in ad_ns["seeds"]]
        ns_h = [float(np.mean([ad_ns["per_seed"][s]["policies"]["ecsc_ns_Tout_remvar_notau"]["rank_hist_cur"][b] for s in ns_seeds])) for b in bins]
        wb = 0.20
        ax.bar(bx - 1.5 * wb, ent_h, wb, label="Entropy", color="#7f8c8d")
        ax.bar(bx - 0.5 * wb, raw_h, wb, label="E-CSC* (shortcut raw)", color="#d9534f")
        ax.bar(bx + 0.5 * wb, tou_h, wb, label="E-CSC* + LOTO Tout", color="#f0ad4e")
        ax.bar(bx + 1.5 * wb, ns_h, wb, label="AD-NS + Tout + remV", color="#1f77b4")
    else:
        wb = 0.26
        ax.bar(bx - wb, ent_h, wb, label="Entropy", color="#7f8c8d")
        ax.bar(bx, raw_h, wb, label="E-CSC* (shortcut raw)", color="#d9534f")
        ax.bar(bx + wb, tou_h, wb, label="E-CSC* + LOTO Tout", color="#f0ad4e")
    ax.axvspan(1.5, 3.5, color="#2ecc71", alpha=0.09, label="Rank 41–60 boundary")
    ax.set_xticks(bx)
    ax.set_xticklabels(bins, rotation=20)
    ax.set_ylabel("Mean Queries / Seed (Total = 150)")
    ax.set_title("(b) AD Queried-Edge Rank Distribution (Observed Rank)")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(loc="upper left", frameon=True, fontsize=7.2)

    # --- Panel (c): Surgical G2 AUSSC_J50 Resolution (Paired Sub-groups!) ---
    ax = axes[1, 0]
    pa_t2d = g2["t2d"]["policy_aggregate"]
    if ad_ns is not None:
        ns_seeds = [str(s) for s in ad_ns["seeds"]]
        ns_pol = lambda k: float(np.mean([ad_ns["per_seed"][s]["policies"][k]["aussc_jaccard50"] for s in ns_seeds]))
        g1 = [
            ("Ent", pa_ad["entropy"]["aussc_jaccard50_mean"], "#7f8c8d"),
            ("Raw", pa_ad["ecsc_raw_taucal"]["aussc_jaccard50_mean"], "#d9534f"),
            ("+Tout", pa_ad["ecsc_Tout_taucal"]["aussc_jaccard50_mean"], "#f0ad4e"),
            ("+pF*", pa_ad["ecsc_pflat_taucal"]["aussc_jaccard50_mean"], "#a5b1b2"),
        ]
        g2_b = [
            ("Ent", ns_pol("entropy"), "#7f8c8d"),
            ("+Tout", ns_pol("ecsc_ns_Tout_taucal"), "#5bc0de"),
            ("T+rV", ns_pol("ecsc_ns_Tout_remvar_notau"), "#1f77b4"),
        ]
        g3_b = [
            ("Ent", pa_t2d["entropy"]["aussc_jaccard50_mean"], "#7f8c8d"),
            ("E-CSC*", pa_t2d["ecsc_raw_taucal"]["aussc_jaccard50_mean"], "#1f77b4"),
            ("+Tout", pa_t2d["ecsc_Tout_taucal"]["aussc_jaccard50_mean"], "#f0ad4e"),
            ("+pF*", pa_t2d["ecsc_pflat_taucal"]["aussc_jaccard50_mean"], "#a5b1b2"),
        ]
        pos1 = np.arange(len(g1))
        pos2 = np.arange(len(g2_b)) + len(g1) + 0.65
        pos3 = np.arange(len(g3_b)) + len(g1) + len(g2_b) + 1.30
        all_bars = g1 + g2_b + g3_b
        positions = np.concatenate([pos1, pos2, pos3])
        ax.axvline(pos1[-1] + 0.825, color="#bbb", linestyle=":", linewidth=1.2)
        ax.axvline(pos2[-1] + 0.825, color="#bbb", linestyle=":", linewidth=1.2)
        ax.text(pos1.mean(), 0.903, "AD (shortcut run)", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#444")
        ax.text(pos2.mean(), 0.903, "AD-NS (paired)", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#1f4e79")
        ax.text(pos3.mean(), 0.903, "T2D (no leak)", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#444")
    else:
        all_bars = [
            ("Ent", pa_ad["entropy"]["aussc_jaccard50_mean"], "#7f8c8d"),
            ("Raw", pa_ad["ecsc_raw_taucal"]["aussc_jaccard50_mean"], "#d9534f"),
            ("+Tout", pa_ad["ecsc_Tout_taucal"]["aussc_jaccard50_mean"], "#f0ad4e"),
            ("+pF*", pa_ad["ecsc_pflat_taucal"]["aussc_jaccard50_mean"], "#a5b1b2"),
            ("Ent", pa_t2d["entropy"]["aussc_jaccard50_mean"], "#7f8c8d"),
            ("E-CSC*", pa_t2d["ecsc_raw_taucal"]["aussc_jaccard50_mean"], "#1f77b4"),
            ("+Tout", pa_t2d["ecsc_Tout_taucal"]["aussc_jaccard50_mean"], "#f0ad4e"),
            ("+pF*", pa_t2d["ecsc_pflat_taucal"]["aussc_jaccard50_mean"], "#a5b1b2"),
        ]
        positions = np.concatenate([np.arange(4), np.arange(4) + 4.6])
    vals = [v for _, v, _ in all_bars]
    cols = [c for _, _, c in all_bars]
    bars = ax.bar(positions, vals, width=0.72, color=cols, edgecolor="white", linewidth=0.6)
    for b_rect, v in zip(bars, vals):
        ax.text(b_rect.get_x() + b_rect.get_width() / 2, v + 0.006, f"{v:.3f}", ha="center", va="bottom", fontsize=6.7, fontweight="bold")
    ax.set_xticks(positions)
    ax.set_xticklabels([lbl for lbl, _, _ in all_bars], fontsize=7.5)
    ax.set_ylim(0.45, 0.935)
    ax.set_ylabel("Mean AUSSC_J50 (15 Paired Seeds/Group)")
    ax.set_title("(c) Surgical G2 AUSSC_J50 Recovery (* = diagnostic)")
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # --- Panel (d): G3 Worst-Stratum Final-Round Coverage Recovery ---
    ax = axes[1, 1]
    cfgs = [
        ((False, 0.95, 0.10), "γ=0.95\nα=0.10\n(base)"),
        ((False, 0.85, 0.10), "γ=0.85\nα=0.10"),
        ((False, 0.80, 0.10), "γ=0.80\nα=0.10"),
        ((False, 0.80, 0.09), "γ=0.80\nα=0.09"),
        ((False, 0.85, 0.085), "γ=0.85\nα=0.085"),
        ((False, 0.80, 0.085), "γ=0.80\nα=0.085"),
    ]
    t_map = {(r["T_scorer_on"], r["gamma"], r["alpha_eff"]): r for r in g3["diseases"]["t2d"]["grid_by_policy"]["ecsc_raw_taucal"]}
    a_map = {(r["T_scorer_on"], r["gamma"], r["alpha_eff"]): r for r in g3["diseases"]["ad"]["grid_by_policy"]["ecsc_raw_taucal"]}
    dx = np.arange(len(cfgs))
    t_ws = [t_map[k]["worst_stratum_final_cov"] for k, _ in cfgs]
    a_ws = [a_map[k]["worst_stratum_final_cov"] for k, _ in cfgs]
    t_sl = [t_map[k]["mean_shortlist_size"] for k, _ in cfgs]
    a_sl = [a_map[k]["mean_shortlist_size"] for k, _ in cfgs]
    ax.plot(dx, t_ws, marker="o", linewidth=2.2, color="#1f77b4", label="T2D worst-stratum (CSA_covered_low_deg)", zorder=4)
    ax.plot(dx, a_ws, marker="s", linewidth=2.2, color="#e67e22", label="AD worst-stratum (cov/scarce_high_deg)", zorder=4)
    ax.axhline(0.90, color="#2c3e50", linestyle="--", linewidth=1.1, label="Nominal 1 − α = 0.90", zorder=2)
    ax.axhline(0.895, color="#27ae60", linestyle=":", linewidth=1.2, label="Surgical target 0.895", zorder=2)
    bbox_w = dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.88)
    for i in range(len(cfgs)):
        ax.text(i, t_ws[i] + 0.0042, f"{t_ws[i]:.3f}\n({t_sl[i]:.0f})", ha="center", va="bottom", fontsize=6.4, color="#1f77b4", bbox=bbox_w, zorder=5)
        ax.text(i, a_ws[i] - 0.0042, f"{a_ws[i]:.3f}\n({a_sl[i]:.0f})", ha="center", va="top", fontsize=6.4, color="#c05800", bbox=bbox_w, zorder=5)
    ax.set_xticks(dx)
    ax.set_xticklabels([lbl for _, lbl in cfgs], fontsize=8.0)
    ax.set_ylim(0.860, 0.945)
    ax.set_ylabel("Final-Round Worst-Stratum Mean Coverage")
    ax.set_title("(d) G3 Mondrian+TV Coverage Recovery (labels = cov, mean SL size)")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(loc="lower right", frameon=True, fontsize=7.2)

    out_p = REPORTS / "v4_surgical_g2_g3.png"
    fig.savefig(out_p, dpi=180)
    plt.close(fig)
    print(f"Saved {out_p} ({out_p.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
