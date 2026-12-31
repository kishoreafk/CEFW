"""Unified Analysis & Publication Figure Script for Locked Canonical 15-Seed Artifacts.

Reads reports/canon_t2d_15seed.json and reports/canon_ad_15seed.json, verifies exact
conformal replay fidelity & T_scorer LAC monotonicity, computes paired Wilcoxon + 10k
bootstrap 95% CIs across all 10 policies, runs the appendix Coverage-Shortlist Pareto
sweep over (gamma, alpha_eff), and generates reports/v4_canonical_locked_summary.png.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm, wilcoxon

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cefw_act.provenance import build_provenance, check_provenance_files
from cefw_act.scripts.eval_g3_conformal_sweep import replay_trace_config, verify_ranking_invariance
from cefw_act.scripts.run_v4_gates import strata_names_for


def _safe_std(arr: np.ndarray, axis=None, ddof: int = 1):
    a = np.asarray(arr, dtype=np.float64)
    if axis is None:
        if a.size <= ddof:
            return 0.0
        return float(np.std(a, ddof=ddof))
    if a.shape[axis] <= ddof:
        shape = list(a.shape)
        del shape[axis]
        return np.zeros(shape, dtype=np.float64)
    return np.std(a, axis=axis, ddof=ddof)


def _bca_bootstrap_ci(
    diff: np.ndarray,
    n_boot: int = 10000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Efron (1987) bias-corrected and accelerated (BCa) bootstrap confidence interval."""
    x = np.asarray(diff, dtype=np.float64)
    n = len(x)
    theta_hat = float(x.mean()) if n > 0 else 0.0
    if n < 2 or np.all(np.abs(x - x[0]) <= 1e-12):
        return theta_hat, theta_hat
    rng = np.random.default_rng(seed)
    bm = x[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
    if np.all(np.abs(bm - bm[0]) <= 1e-12):
        return float(bm[0]), float(bm[0])
    prop_less = float(np.mean(bm < theta_hat))
    prop_less = min(max(prop_less, 1.0 / (n_boot + 1)), n_boot / (n_boot + 1))
    z0 = float(norm.ppf(prop_less))

    jack = (x.sum() - x) / float(n - 1)
    d_jack = jack.mean() - jack
    denom = 6.0 * (float(np.sum(d_jack ** 2)) ** 1.5)
    acc = float(np.sum(d_jack ** 3)) / denom if denom > 1e-15 else 0.0

    adj_probs = []
    for q in (alpha / 2.0, 1.0 - alpha / 2.0):
        z_q = float(norm.ppf(q))
        adj_denom = 1.0 - acc * (z0 + z_q)
        if abs(adj_denom) < 1e-12:
            adj_p = q
        else:
            adj_p = float(norm.cdf(z0 + (z0 + z_q) / adj_denom))
        adj_probs.append(min(max(adj_p, 0.0), 1.0))
    lo, hi = np.quantile(bm, adj_probs)
    return float(lo), float(hi)


def holm_bonferroni_adjust(p_values: np.ndarray) -> np.ndarray:
    """Holm (1979) sequentially rejective FWER p-value adjustment."""
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    if m == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(p, kind="mergesort")
    p_sorted = p[order]
    adj_sorted = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * p_sorted))
    adj = np.empty(m, dtype=np.float64)
    adj[order] = adj_sorted
    return adj


def bh_fdr_adjust(p_values: np.ndarray) -> np.ndarray:
    """Benjamini & Hochberg (1995) FDR p-value adjustment."""
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    if m == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(p, kind="mergesort")
    p_sorted = p[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    raw_bh = p_sorted * (m / ranks)
    adj_sorted = np.minimum(1.0, np.minimum.accumulate(raw_bh[::-1])[::-1])
    adj = np.empty(m, dtype=np.float64)
    adj[order] = adj_sorted
    return adj


def apply_multiple_testing_correction(summary_by_disease: dict) -> int:
    """Apply Holm-Bonferroni (FWER) and BH-FDR across all paired Wilcoxon tests."""
    test_dicts = []
    for s in summary_by_disease.values():
        wm = s.get("wm_summary", {})
        for k in ("delta_r10_vs_jepa", "rho_vs_jepa"):
            if isinstance(wm.get(k), dict) and "wilcoxon_p" in wm[k]:
                test_dicts.append(wm[k])
        for comp in s.get("paired_cefw_canonical_vs", {}).values():
            for m_dict in comp.values():
                if isinstance(m_dict, dict) and "wilcoxon_p" in m_dict:
                    test_dicts.append(m_dict)
    if not test_dicts:
        return 0
    raw_p = np.array([float(d["wilcoxon_p"]) for d in test_dicts], dtype=np.float64)
    p_holm = holm_bonferroni_adjust(raw_p)
    p_bh = bh_fdr_adjust(raw_p)
    for d, ph, pb in zip(test_dicts, p_holm, p_bh):
        d["wilcoxon_p_holm"] = round(float(ph), 6)
        d["wilcoxon_p_bh"] = round(float(pb), 6)
    return len(test_dicts)


def paired_stats(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 42) -> dict:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    w = int((diff > 1e-12).sum())
    l = int((diff < -1e-12).sum())
    t = int(len(diff) - w - l)
    if np.any(np.abs(diff) > 1e-12):
        diff_clean = np.where(np.abs(diff) <= 1e-12, 0.0, diff)
        p_val = float(wilcoxon(diff_clean, alternative="two-sided").pvalue)
    else:
        p_val = 1.0
    lo, hi = _bca_bootstrap_ci(diff, n_boot=n_boot, seed=seed)
    return {
        "mean_diff": round(float(diff.mean()), 4),
        "ci95_lo": round(float(lo), 4),
        "ci95_hi": round(float(hi), 4),
        "ci_method": "BCa",
        "wtl": f"{w}/{t}/{l}",
        "wilcoxon_p": round(p_val, 6),
    }


def summarize_locked(disease: str, data: dict) -> dict:
    seeds = [str(s) for s in data["seeds"]]
    pols = data["policies"]
    strata_names = strata_names_for(disease)
    g_names = list(strata_names.values())
    n_rounds = len(data["per_seed"][seeds[0]]["policies"]["cefw_canonical"]["rounds"])

    # World-model anti-collapse audit
    ens_dr10 = np.array([data["per_seed"][s]["wm_audit"]["ens_val"]["recall_at_10"] for s in seeds])
    jepa_dr10 = np.array([data["per_seed"][s]["wm_audit"]["jepa_val"]["recall_at_10"] for s in seeds])
    ens_rho = np.array([data["per_seed"][s]["wm_audit"]["ens_val"]["spearman_rho"] for s in seeds])
    jepa_rho = np.array([data["per_seed"][s]["wm_audit"]["jepa_val"]["spearman_rho"] for s in seeds])
    ens_rho_exp_vals = [
        data["per_seed"][s]["wm_audit"]["ens_val"].get("spearman_rho_expected")
        for s in seeds
    ]
    jepa_rho_exp_vals = [
        data["per_seed"][s]["wm_audit"]["jepa_val"].get("spearman_rho_expected")
        for s in seeds
    ]
    has_ens_rho_exp = all(v is not None for v in ens_rho_exp_vals)
    has_jepa_rho_exp = all(v is not None for v in jepa_rho_exp_vals)
    ens_rho_exp = np.array(ens_rho_exp_vals, dtype=np.float64) if has_ens_rho_exp else None
    jepa_rho_exp = np.array(jepa_rho_exp_vals, dtype=np.float64) if has_jepa_rho_exp else None
    ens_rmse = np.array([data["per_seed"][s]["wm_audit"]["ens_val"]["delta_rmse"] for s in seeds])
    det_rmse = np.array([data["per_seed"][s]["wm_audit"]["det_val"]["delta_rmse"] for s in seeds])
    ens_rsig = np.array([data["per_seed"][s]["wm_audit"]["ens_val"]["err_sigma_pearson"] for s in seeds])
    ens_er = np.array([data["per_seed"][s]["wm_audit"]["ens_val"]["effective_rank"] for s in seeds])
    jepa_er = np.array([data["per_seed"][s]["wm_audit"]["jepa_val"]["effective_rank"] for s in seeds])
    t_outs = np.array([data["per_seed"][s]["loto_audit"]["T_out_loto"] for s in seeds])
    loto_nn = [data["per_seed"][s]["loto_audit"]["before"]["nonnull_auc"] for s in seeds if data["per_seed"][s]["loto_audit"]["before"].get("nonnull_auc") is not None]
    u0_ece_r = np.array([data["per_seed"][s]["u0_audit"]["u0_all_raw"]["ece_nn"] for s in seeds])
    u0_ece_c = np.array([data["per_seed"][s]["u0_audit"]["u0_all_Tout"]["ece_nn"] for s in seeds])
    u0_nll_r = np.array([data["per_seed"][s]["u0_audit"]["u0_all_raw"]["nll_3c"] for s in seeds])
    u0_nll_c = np.array([data["per_seed"][s]["u0_audit"]["u0_all_Tout"]["nll_3c"] for s in seeds])
    obs_nn = [data["per_seed"][s]["u0_audit"]["obs_val_raw"]["nonnull_auc"] for s in seeds if data["per_seed"][s]["u0_audit"]["obs_val_raw"].get("nonnull_auc") is not None]
    val_auc = np.array([data["per_seed"][s]["scorer_metrics"]["val_auroc"] for s in seeds])

    delta_r10_vs_jepa = paired_stats(ens_dr10, jepa_dr10)
    rho_vs_jepa = paired_stats(ens_rho, jepa_rho)
    rho_expected_vs_jepa = (
        paired_stats(ens_rho_exp, jepa_rho_exp)
        if (has_ens_rho_exp and has_jepa_rho_exp)
        else None
    )
    ens_rho_exp_mean = round(float(ens_rho_exp.mean()), 4) if has_ens_rho_exp else None
    jepa_rho_exp_mean = round(float(jepa_rho_exp.mean()), 4) if has_jepa_rho_exp else None

    wm_summary = {
        "val_auroc_mean": round(float(val_auc.mean()), 4),
        "obs_val_nn_auc_mean": round(float(np.mean(obs_nn)), 4) if obs_nn else None,
        "T_out_loto_mean": round(float(t_outs.mean()), 4),
        "T_out_loto_std": round(float(_safe_std(t_outs, ddof=1)), 4),
        "loto_nn_auc_mean": round(float(np.mean(loto_nn)), 4) if loto_nn else None,
        "u0_ece_nn_raw_mean": round(float(u0_ece_r.mean()), 4),
        "u0_ece_nn_Tout_mean": round(float(u0_ece_c.mean()), 4),
        "u0_nll_3c_raw_mean": round(float(u0_nll_r.mean()), 4),
        "u0_nll_3c_Tout_mean": round(float(u0_nll_c.mean()), 4),
        "ens_delta_r10_mean": round(float(ens_dr10.mean()), 4),
        "jepa_delta_r10_mean": round(float(jepa_dr10.mean()), 4),
        "delta_r10_ratio": round(float(ens_dr10.mean() / max(jepa_dr10.mean(), 1e-6)), 2),
        "delta_r10_vs_jepa": delta_r10_vs_jepa,
        "ens_rho_mean": round(float(ens_rho.mean()), 4),
        "jepa_rho_mean": round(float(jepa_rho.mean()), 4),
        "rho_vs_jepa": rho_vs_jepa,
        "ens_rho_expected_mean": ens_rho_exp_mean,
        "jepa_rho_expected_mean": jepa_rho_exp_mean,
        "rho_expected_vs_jepa": rho_expected_vs_jepa,
        "oracle_conditioned": {
            "ens_delta_r10_mean": round(float(ens_dr10.mean()), 4),
            "jepa_delta_r10_mean": round(float(jepa_dr10.mean()), 4),
            "delta_r10_ratio": round(float(ens_dr10.mean() / max(jepa_dr10.mean(), 1e-6)), 2),
            "delta_r10_vs_jepa": delta_r10_vs_jepa,
            "ens_rho_mean": round(float(ens_rho.mean()), 4),
            "jepa_rho_mean": round(float(jepa_rho.mean()), 4),
            "rho_vs_jepa": rho_vs_jepa,
        },
        "outcome_blind": {
            "ens_rho_expected_mean": ens_rho_exp_mean,
            "jepa_rho_expected_mean": jepa_rho_exp_mean,
            "rho_expected_vs_jepa": rho_expected_vs_jepa,
        },
        "ens_rmse_mean": round(float(ens_rmse.mean()), 4),
        "det_rmse_mean": round(float(det_rmse.mean()), 4),
        "rmse_rel_change_pct": round(float((ens_rmse.mean() - det_rmse.mean()) / det_rmse.mean() * 100.0), 2),
        "ens_r_err_sigma_mean": round(float(ens_rsig.mean()), 4),
        "ens_erank_mean": round(float(ens_er.mean()), 2),
        "jepa_erank_mean": round(float(jepa_er.mean()), 2),
    }

    # Per-policy aggregate + paired vs cefw_canonical
    can_j = np.array([data["per_seed"][s]["policies"]["cefw_canonical"]["aussc_jaccard50"] for s in seeds])
    can_kt = np.array([data["per_seed"][s]["policies"]["cefw_canonical"]["aussc_kendall50"] for s in seeds])
    can_fj = np.array([data["per_seed"][s]["policies"]["cefw_canonical"]["final_jaccard50"] for s in seeds])
    can_t50 = np.array([data["per_seed"][s]["policies"]["cefw_canonical"]["final_top50_witness_precision"] for s in seeds])

    pol_agg, paired_can_vs = {}, {}
    for p in pols:
        eps = [data["per_seed"][s]["policies"][p] for s in seeds]
        j_mat = np.array([[e["rounds"][r]["top50_jaccard"] for r in range(n_rounds)] for e in eps])
        fin_st = {
            gn: round(float(np.mean([e["final_group_coverages"][gn] for e in eps if gn in e["final_group_coverages"]])), 4)
            for gn in g_names
        }
        per_seed_ws = np.array(
            [
                min(e["final_group_coverages"][gn] for gn in g_names if gn in e["final_group_coverages"])
                if any(gn in e["final_group_coverages"] for gn in g_names)
                else float(e["final_coverage"])
                for e in eps
            ],
            dtype=np.float64,
        )
        pol_agg[p] = {
            "aussc_j50_mean": round(float(np.mean([e["aussc_jaccard50"] for e in eps])), 4),
            "aussc_j50_std": round(float(_safe_std(np.array([e["aussc_jaccard50"] for e in eps], dtype=np.float64), ddof=1)), 4),
            "aussc_kt50_mean": round(float(np.mean([e["aussc_kendall50"] for e in eps])), 4),
            "final_j50_mean": round(float(np.mean([e["final_jaccard50"] for e in eps])), 4),
            "final_p50_2612_mean": round(float(np.mean([e["final_precision50_2612"] for e in eps])), 4),
            "final_ndcg50_2612_mean": round(float(np.mean([e["final_ndcg50_2612"] for e in eps])), 4),
            "final_new2612_at50_mean": round(float(np.mean([e["final_new_2612_hits_at_50"] for e in eps])), 2),
            "final_clin_at50_mean": round(float(np.mean([e["final_clinical_hits_at_50"] for e in eps])), 2),
            "final_wit_prec_mean": round(float(np.mean([e["final_witness_precision"] for e in eps])), 4),
            "final_t50W_mean": round(float(np.mean([e["final_top50_witness_precision"] for e in eps])), 4),
            "mean_cov": round(float(np.mean([e["mean_coverage"] for e in eps])), 4),
            "final_cov": round(float(np.mean([e["final_coverage"] for e in eps])), 4),
            "min_cell_cov": round(float(min(e["min_coverage"] for e in eps)), 4),
            "min_naive_cov": round(float(min(e["min_naive_coverage"] for e in eps)), 4),
            "final_group_coverages_mean": fin_st,
            "worst_stratum_final_cov": round(min(fin_st.values()), 4),
            "worst_stratum_final_name": min(fin_st, key=fin_st.get),
            "mean_per_seed_worst_stratum_cov": round(float(np.mean(per_seed_ws)), 4),
            "std_per_seed_worst_stratum_cov": round(float(_safe_std(per_seed_ws, ddof=1)), 4),
            "frac_seeds_below_0895": round(float(np.mean(per_seed_ws < 0.895)), 4),
            "mean_shortlist_size": round(float(np.mean([e["mean_shortlist_size"] for e in eps])), 2),
            "j50_curve_mean": [round(float(x), 4) for x in j_mat.mean(axis=0)],
            "j50_curve_se": [round(float(x), 4) for x in (_safe_std(j_mat, axis=0, ddof=1) / np.sqrt(len(seeds)))],
            "cum_queried": [int(eps[0]["rounds"][r]["cum_queried"]) for r in range(n_rounds)],
        }
        if p != "cefw_canonical":
            pj = np.array([e["aussc_jaccard50"] for e in eps])
            pkt = np.array([e["aussc_kendall50"] for e in eps])
            pfj = np.array([e["final_jaccard50"] for e in eps])
            pt50 = np.array([e["final_top50_witness_precision"] for e in eps])
            paired_can_vs[p] = {
                "aussc_j50": paired_stats(can_j, pj),
                "aussc_kt50": paired_stats(can_kt, pkt),
                "final_j50": paired_stats(can_fj, pfj),
                "t50w": paired_stats(can_t50, pt50),
            }

    # Exact replay fidelity check at primary (gamma=primary_gamma, alpha=0.10) & Pareto sweep
    prim_g = float(data.get("primary_gamma", 0.80))
    max_rep_err = 0.0
    max_t_diff = 0.0
    all_age_t = True
    for s in seeds:
        tr = data["per_seed"][s]["conformal_traces"]["cefw_canonical"]
        rep_off = replay_trace_config(tr, strata_names, False, prim_g, 0.10)
        rep_on = replay_trace_config(tr, strata_names, True, prim_g, 0.10)
        all_age_t = all_age_t and rep_off["all_cal_age_eq_t"]
        online = data["per_seed"][s]["policies"]["cefw_canonical"]["rounds"]
        for r0, r1, oo in zip(rep_off["rounds"], rep_on["rounds"], online):
            max_rep_err = max(max_rep_err, abs(r0["cov"] - oo["empirical_coverage"]))
            max_t_diff = max(max_t_diff, abs(r0["cov"] - r1["cov"]))
    inv = verify_ranking_invariance(data, "cefw_canonical")

    # Appendix Pareto sensitivity grid (gamma x alpha_eff) directly from locked canonical traces
    gammas = [1.00, 0.95, 0.90, 0.85, 0.80, 0.75]
    alphas = [0.10, 0.09, 0.085, 0.08]
    pareto = []
    for a_eff in alphas:
        for g in gammas:
            all_c, fin_c, all_sl, per_seed_ws = [], [], [], []
            fin_st_l = {gn: [] for gn in g_names}
            for s in seeds:
                rep = replay_trace_config(data["per_seed"][s]["conformal_traces"]["cefw_canonical"], strata_names, False, g, a_eff)
                for rr in rep["rounds"]:
                    all_c.append(rr["cov"])
                    all_sl.append(rr["shortlist_size"])
                fin_c.append(rep["rounds"][-1]["cov"])
                gcov = rep["rounds"][-1]["group_coverages"]
                seed_gvals = []
                for gn in g_names:
                    if gn in gcov:
                        fin_st_l[gn].append(gcov[gn])
                        seed_gvals.append(gcov[gn])
                per_seed_ws.append(min(seed_gvals) if seed_gvals else rep["rounds"][-1]["cov"])
            per_seed_ws_arr = np.array(per_seed_ws, dtype=np.float64)
            fsm = {gn: round(float(np.mean(fin_st_l[gn])), 4) for gn in g_names}
            pareto.append({
                "gamma": g,
                "alpha_eff": a_eff,
                "marginal_cov": round(float(np.mean(all_c)), 4),
                "final_cov": round(float(np.mean(fin_c)), 4),
                "worst_stratum_final_cov": round(min(fsm.values()), 4),
                "mean_per_seed_worst_stratum_cov": round(float(np.mean(per_seed_ws_arr)), 4),
                "std_per_seed_worst_stratum_cov": round(float(_safe_std(per_seed_ws_arr, ddof=1)), 4),
                "frac_seeds_below_0895": round(float(np.mean(per_seed_ws_arr < 0.895)), 4),
                "mean_shortlist_size": round(float(np.mean(all_sl)), 2),
                "final_strata_mean": fsm,
            })

    summary = {
        "disease": disease,
        "num_seeds": len(seeds),
        "primary_alpha": 0.10,
        "primary_gamma": prim_g,
        "masked_cols": data.get("masked_cols"),
        "tissue_matched_neg": data.get("tissue_matched_neg"),
        "elapsed_sec": data.get("elapsed_sec"),
        "peak_vram_gb": data.get("peak_vram_gb"),
        "wm_summary": wm_summary,
        "policy_aggregate": pol_agg,
        "paired_cefw_canonical_vs": paired_can_vs,
        "conformal_checks": {
            "max_replay_err": round(float(max_rep_err), 6),
            "max_t_scorer_lac_cov_diff": round(float(max_t_diff), 6),
            "all_cal_age_eq_t": all_age_t,
            "ranking_invariance": inv,
        },
        "pareto_grid": pareto,
    }
    apply_multiple_testing_correction({disease: summary})
    return summary


def make_figure(summary: dict, out_path: Path) -> None:
    plt.rcParams.update({
        "font.size": 9.3,
        "axes.titlesize": 10.3,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "legend.fontsize": 7.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.4), dpi=180)
    fig.subplots_adjust(hspace=0.36, wspace=0.24, left=0.07, right=0.97, top=0.915, bottom=0.08)
    fig.suptitle(
        r"CEFW-Act v4 Canonical Locked Benchmark: Unified Variant, Nominal $\alpha = 0.10$, & Same-Loop Baselines ($n = 15$ Seeds/Disease)",
        fontsize=12.0, fontweight="bold", y=0.968,
    )

    core_specs = [
        ("cefw_canonical", "CEFW-Act (canonical)", "#1f77b4", "-", "o", 2.4),
        ("entropy", "Entropy", "#2ca02c", "--", "s", 1.9),
        ("go_cbed", "GO-CBED proxy", "#9467bd", "-.", "^", 1.6),
        ("random", "Random", "#7f8c8d", ":", "d", 1.6),
        ("jepa", "EMA Graph-JEPA", "#d62728", "--", "v", 1.6),
        ("bald", "BALD", "#e67e22", "-.", "P", 1.5),
    ]

    # Panels (a) and (b): T2D and AD-NS locked acquisition curves
    for ax_idx, (dn, title) in enumerate([
        ("t2d", "(a) T2D Locked 15-Seed Acquisition Curve (Top-50 Jaccard)"),
        ("ad", "(b) AD-NS Locked 15-Seed Acquisition Curve (Top-50 Jaccard)"),
    ]):
        ax = axes[0, ax_idx]
        pa = summary[dn]["policy_aggregate"]
        for key, lbl, col, ls, mk, lw in core_specs:
            xs = pa[key]["cum_queried"]
            ys = np.array(pa[key]["j50_curve_mean"])
            se = np.array(pa[key]["j50_curve_se"])
            ax.plot(xs, ys, linestyle=ls, marker=mk, markersize=4.5, linewidth=lw, color=col, label=lbl, zorder=4 if key == "cefw_canonical" else 3)
            if key in ("cefw_canonical", "entropy", "random"):
                ax.fill_between(xs, ys - se, ys + se, color=col, alpha=0.11, zorder=1)
        ax.set_xlabel("Cumulative Acquired Edges")
        ax.set_ylabel("Top-50 Shortlist Jaccard vs. Full Graph")
        ax.set_title(title)
        ax.grid(alpha=0.25, linestyle="--")
        ax.legend(loc="upper left" if dn == "t2d" else "lower right", frameon=True, fontsize=7.3)

    # Panel (c): Paired AUSSC_J50 Gain of CEFW-Act (canonical) vs. Baselines & Ablations
    ax = axes[1, 0]
    comps = [
        ("entropy", "vs Entropy"),
        ("random", "vs Random"),
        ("bald", "vs BALD"),
        ("jepa", "vs EMA-JEPA"),
        ("go_cbed", "vs GO-CBED"),
        ("cefw_disc_amb", "vs Disc. Amb"),
        ("cefw_ecsc_det", "vs Det. σ"),
        ("cefw_ecsc_nodiv", "vs No-Div"),
    ]
    y_pos = np.arange(len(comps))[::-1]
    h = 0.36
    t_diffs = [summary["t2d"]["paired_cefw_canonical_vs"][k]["aussc_j50"]["mean_diff"] for k, _ in comps]
    t_err_lo = [t_diffs[i] - summary["t2d"]["paired_cefw_canonical_vs"][comps[i][0]]["aussc_j50"]["ci95_lo"] for i in range(len(comps))]
    t_err_hi = [summary["t2d"]["paired_cefw_canonical_vs"][comps[i][0]]["aussc_j50"]["ci95_hi"] - t_diffs[i] for i in range(len(comps))]
    a_diffs = [summary["ad"]["paired_cefw_canonical_vs"][k]["aussc_j50"]["mean_diff"] for k, _ in comps]
    a_err_lo = [a_diffs[i] - summary["ad"]["paired_cefw_canonical_vs"][comps[i][0]]["aussc_j50"]["ci95_lo"] for i in range(len(comps))]
    a_err_hi = [summary["ad"]["paired_cefw_canonical_vs"][comps[i][0]]["aussc_j50"]["ci95_hi"] - a_diffs[i] for i in range(len(comps))]
    ax.barh(y_pos + h / 2, t_diffs, h, xerr=[t_err_lo, t_err_hi], capsize=2.5, color="#1f77b4", label="T2D (95% BCa CI)", error_kw=dict(lw=1.0, ecolor="#104060"))
    ax.barh(y_pos - h / 2, a_diffs, h, xerr=[a_err_lo, a_err_hi], capsize=2.5, color="#e67e22", label="AD-NS (95% BCa CI)", error_kw=dict(lw=1.0, ecolor="#804000"))
    ax.axvline(0.0, color="#2c3e50", linestyle="--", linewidth=1.1)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([lbl for _, lbl in comps], fontsize=8.3)
    ax.set_xlabel(r"Paired $\Delta$AUSSC_J50 (CEFW-Act Canonical $-$ Comparator)")
    ax.set_title("(c) Paired Advantage Across All Locked Baselines & Ablations")
    ax.grid(axis="x", alpha=0.25, linestyle="--")
    ax.legend(loc="lower right", frameon=True, fontsize=7.4)

    # Panel (d): Appendix Coverage-Shortlist Pareto Trade-off Curve
    ax = axes[1, 1]
    a_styles = [(0.10, "-", "o", "Nominal α=0.10 (γ: 1.0→0.75)"), (0.09, "--", "s", "α_eff=0.09 (appendix)"), (0.085, ":", "^", "α_eff=0.085 (appendix)")]
    for dn, base_col, d_lbl in [("t2d", "#1f77b4", "T2D"), ("ad", "#e67e22", "AD-NS")]:
        grid = summary[dn]["pareto_grid"]
        for a_val, ls, mk, a_lbl in a_styles:
            pts = sorted([r for r in grid if r["alpha_eff"] == a_val], key=lambda r: r["mean_shortlist_size"])
            xs = [r["mean_shortlist_size"] for r in pts]
            ys = [r["mean_per_seed_worst_stratum_cov"] for r in pts]
            ax.plot(xs, ys, linestyle=ls, marker=mk, markersize=4.0 if a_val == 0.10 else 3.2, linewidth=2.0 if a_val == 0.10 else 1.2,
                    color=base_col, alpha=0.95 if a_val == 0.10 else 0.55,
                    label=f"{d_lbl}: {a_lbl}" if a_val in (0.10, 0.085) else None)
            if a_val == 0.10:
                p80 = [r for r in pts if r["gamma"] == 0.80][0]
                ax.scatter([p80["mean_shortlist_size"]], [p80["mean_per_seed_worst_stratum_cov"]], s=135, marker="*",
                           color="#27ae60", edgecolor="#1a5e35", linewidth=0.8, zorder=6)
                ax.annotate(
                    f"{d_lbl} primary\n(γ=0.80, α=0.10)\nws={p80['mean_per_seed_worst_stratum_cov']:.3f}",
                    xy=(p80["mean_shortlist_size"], p80["mean_per_seed_worst_stratum_cov"]),
                    xytext=(p80["mean_shortlist_size"] - 8.5 if dn == "t2d" else p80["mean_shortlist_size"] + 0.5,
                            p80["mean_per_seed_worst_stratum_cov"] + 0.011 if dn == "t2d" else p80["mean_per_seed_worst_stratum_cov"] - 0.013),
                    fontsize=6.5, fontweight="bold", color="#1b5e36",
                    arrowprops=dict(arrowstyle="->", color="#27ae60", lw=0.9),
                    bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#27ae60", lw=0.6, alpha=0.92),
                    zorder=7,
                )
    ax.axhline(0.90, color="#2c3e50", linestyle="--", linewidth=1.0, label="Nominal target 1 − α = 0.90")
    ax.set_xlabel("Mean Conformal Shortlist Size (out of 350 Candidates)")
    ax.set_ylabel("Mean Per-Seed Worst-Stratum Coverage")
    ax.set_title(r"(d) Coverage–Shortlist Pareto Trade-off ($\alpha = 0.10$ Primary vs. Appendix $\alpha_{\mathrm{eff}}$)")
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(loc="lower right", frameon=True, fontsize=6.9)

    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


def main() -> int:
    default_reports_dir = Path(__file__).resolve().parents[1] / "reports"
    ap = argparse.ArgumentParser()
    ap.add_argument("--t2d-json", default=str(default_reports_dir / "canon_t2d_15seed.json"))
    ap.add_argument("--ad-json", default=str(default_reports_dir / "canon_ad_15seed.json"))
    ap.add_argument("--out-json", default=str(default_reports_dir / "canonical_locked_summary.json"))
    ap.add_argument("--out-fig", default=str(default_reports_dir / "v4_canonical_locked_summary.png"))
    ap.add_argument(
        "--check-provenance",
        nargs="?",
        const="",
        default=None,
        help="Validate provenance and statistical schema on --out-json (or an explicit JSON path) and exit.",
    )
    args = ap.parse_args()

    if args.check_provenance is not None:
        target_path = Path(args.check_provenance) if args.check_provenance else Path(args.out_json)
        ok, errs_map = check_provenance_files([target_path])
        errs = errs_map.get(str(target_path), [])
        if ok:
            print(f"[PASS] Provenance and statistical schema valid: {target_path}")
            return 0
        print(f"[FAIL] Provenance/schema check failed for {target_path}:", file=sys.stderr)
        for msg in errs[:10]:
            print(f"  - {msg}", file=sys.stderr)
        if len(errs) > 10:
            print(f"  ... and {len(errs) - 10} more error(s)", file=sys.stderr)
        return 1

    out = {}
    input_paths = [Path(args.t2d_json), Path(args.ad_json)]
    for dn, p in [("t2d", input_paths[0]), ("ad", input_paths[1])]:
        data = json.loads(p.read_text())
        out[dn] = summarize_locked(dn, data)

    n_mtc = apply_multiple_testing_correction(out)
    print(f"Applied Holm-Bonferroni & BH-FDR across full family of {n_mtc} paired Wilcoxon tests.")

    for dn, s in out.items():
        if dn == "provenance" or not isinstance(s, dict):
            continue
        wm = s["wm_summary"]
        print(f"\n=== LOCKED CANONICAL SUMMARY: {dn.upper()} (n={s['num_seeds']}, {s['elapsed_sec']}s, VRAM={s['peak_vram_gb']} GB) ===")
        print(f"  valAUC={wm['val_auroc_mean']:.4f} | obs_nnAUC={wm['obs_val_nn_auc_mean']} | T_out_loto={wm['T_out_loto_mean']:.3f}±{wm['T_out_loto_std']:.3f} (LOTO nnAUC={wm['loto_nn_auc_mean']})")
        print(f"  U_0 ECE_nn: {wm['u0_ece_nn_raw_mean']:.4f}->{wm['u0_ece_nn_Tout_mean']:.4f} | NLL_3c: {wm['u0_nll_3c_raw_mean']:.4f}->{wm['u0_nll_3c_Tout_mean']:.4f}")
        print(
            f"  dR@10: {wm['ens_delta_r10_mean']:.4f} vs JEPA {wm['jepa_delta_r10_mean']:.4f} ({wm['delta_r10_ratio']}x, "
            f"p={wm['delta_r10_vs_jepa']['wilcoxon_p']:.5f}, p_holm={wm['delta_r10_vs_jepa']['wilcoxon_p_holm']:.5f}, p_bh={wm['delta_r10_vs_jepa']['wilcoxon_p_bh']:.5f}) | "
            f"rho: {wm['ens_rho_mean']:.4f} vs {wm['jepa_rho_mean']:.4f} | RMSE: {wm['det_rmse_mean']:.4f}->{wm['ens_rmse_mean']:.4f} ({wm['rmse_rel_change_pct']}%) | r(|e|,σ)={wm['ens_r_err_sigma_mean']:.4f}"
        )
        print(f"  conformal checks: {s['conformal_checks']}")
        print(f"  {'Policy':<22} {'AUSSC':>7} {'KT50':>6} {'FinJ':>6} {'t50W':>6} {'P@50':>6} {'Clin':>5} {'Cov':>6} {'WS_ps':>6} {'WS_f':>6} {'SL':>5} | CAN vs p (diff, WTL, p / p_bh)")
        for p_name, pa in s["policy_aggregate"].items():
            vp = s["paired_cefw_canonical_vs"].get(p_name)
            vs = (
                f"{vp['aussc_j50']['mean_diff']:+.4f} {vp['aussc_j50']['wtl']} "
                f"p={vp['aussc_j50']['wilcoxon_p']:.5f} (bh={vp['aussc_j50']['wilcoxon_p_bh']:.5f})"
                if vp else "(canonical)"
            )
            print(
                f"  {p_name:<22} {pa['aussc_j50_mean']:7.4f} {pa['aussc_kt50_mean']:6.4f} {pa['final_j50_mean']:6.4f} "
                f"{pa['final_t50W_mean']:6.4f} {pa['final_p50_2612_mean']:6.4f} {pa['final_clin_at50_mean']:5.2f} "
                f"{pa['mean_cov']:6.4f} {pa['mean_per_seed_worst_stratum_cov']:6.4f} {pa['worst_stratum_final_cov']:6.4f} {pa['mean_shortlist_size']:5.1f} | {vs}"
            )

    out["provenance"] = build_provenance(
        script_name="cefw_act/scripts/analyze_canonical_locked.py",
        input_files=input_paths,
    )
    Path(args.out_json).write_text(json.dumps(out, indent=2))
    print(f"\nSaved {args.out_json}")
    make_figure(out, Path(args.out_fig))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
