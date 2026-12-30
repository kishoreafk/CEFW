"""Analyze merged 15-seed AD & T2D surgical G2 audit JSONs with paired Wilcoxon + bootstrap CIs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy.stats import wilcoxon

RANK_BIN_LABELS = ["1-25", "26-40", "41-50", "51-60", "61-75", "76-100", "101-150", "151+"]


def paired_stats(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 42) -> dict:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    w = int((diff > 1e-12).sum())
    l = int((diff < -1e-12).sum())
    t = int(len(diff) - w - l)
    mean_d = float(diff.mean())
    try:
        p_val = float(wilcoxon(diff, alternative="two-sided").pvalue) if np.any(diff != 0) else 1.0
    except Exception:
        p_val = 1.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    b_means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(b_means, [0.025, 0.975])
    return {
        "mean_diff": round(mean_d, 4),
        "ci95_lo": round(float(lo), 4),
        "ci95_hi": round(float(hi), 4),
        "wtl": f"{w}/{t}/{l}",
        "wilcoxon_p": round(p_val, 6),
    }


def _mean_dict_field(dicts: List[dict], keys: List[str]) -> dict:
    out = {}
    for k in keys:
        vals = [d[k] for d in dicts if d and d.get(k) is not None]
        if vals:
            out[k] = round(float(np.mean(vals)), 4)
    return out


def summarize_disease(data: dict) -> dict:
    seeds = [str(s) for s in data["seeds"]]
    pols = list(data["per_seed"][seeds[0]]["policies"].keys())
    cal_keys = ["n", "n_nonnull", "emp_nonnull_rate", "mean_pred_pnn", "mean_pred_pmax",
                "acc_3c", "nll_3c", "brier_nn", "ece_nn", "ece_3c", "nonnull_auc", "sign_auc"]

    # LOTO summary
    lotos = [data["per_seed"][s]["loto_audit"] for s in seeds]
    t_outs = [float(x["T_out_loto"]) for x in lotos]
    t_outs_m16 = [float(x["T_out_loto_masked16"]) for x in lotos]
    loto_summary = {
        "T_out_loto_mean": round(float(np.mean(t_outs)), 4),
        "T_out_loto_std": round(float(np.std(t_outs)), 4),
        "T_out_loto_min": round(float(min(t_outs)), 4),
        "T_out_loto_max": round(float(max(t_outs)), 4),
        "T_out_masked16_mean": round(float(np.mean(t_outs_m16)), 4),
        "plain_before": _mean_dict_field([x["plain_before"] for x in lotos], cal_keys),
        "plain_after": _mean_dict_field([x["plain_after"] for x in lotos], cal_keys),
        "masked16_before": _mean_dict_field([x["masked16_before"] for x in lotos], cal_keys),
        "masked16_after": _mean_dict_field([x["masked16_after"] for x in lotos], cal_keys),
        "obs_tissue_names": list(lotos[0]["per_obs_tissue"].keys()),
        "per_obs_tissue_plain_raw": {
            tn: _mean_dict_field([x["per_obs_tissue"][tn]["plain_raw"] for x in lotos if tn in x["per_obs_tissue"]], cal_keys)
            for tn in lotos[0]["per_obs_tissue"].keys()
        },
        "shortcut_diag": {
            "xv_pos_neg_mean_l2_mean": round(float(np.mean([x["shortcut_diag"]["xv_pos_neg_mean_l2"] for x in lotos])), 4),
            "xv_mask_effect_l2_mean": round(float(np.mean([x["shortcut_diag"]["xv_mask_effect_l2"] for x in lotos])), 4),
            "pos_t_dist_mean": {
                tn: round(float(np.mean([x["shortcut_diag"]["pos_t_dist"][tn] for x in lotos])), 1)
                for tn in lotos[0]["shortcut_diag"]["pos_t_dist"].keys()
            },
            "neg_t_dist_mean": {
                tn: round(float(np.mean([x["shortcut_diag"]["neg_t_dist"][tn] for x in lotos])), 1)
                for tn in lotos[0]["shortcut_diag"]["neg_t_dist"].keys()
            },
            "sample_s42_top_xv_nn_corrs": lotos[0]["shortcut_diag"]["top_xv_nn_corrs"],
        },
    }

    # Step 1a: U_0 per-study calibration
    u0s = [data["per_seed"][s]["u0_audit"] for s in seeds]
    study_names = list(u0s[0]["per_study"].keys())
    per_study_sum = {}
    for sn in study_names:
        rows = [u["per_study"][sn] for u in u0s if sn in u["per_study"]]
        d = {
            "raw": _mean_dict_field([r["raw"] for r in rows], cal_keys),
            "Tout_cal": _mean_dict_field([r["Tout_cal"] for r in rows], cal_keys),
        }
        if "diag_anc0_raw" in rows[0]:
            d["diag_anc0_raw"] = _mean_dict_field([r["diag_anc0_raw"] for r in rows], cal_keys)
            d["is_anc_sas"] = rows[0]["is_anc_sas"]
            d["spearman_emu_raw_vs_true"] = round(float(np.mean([r["spearman_emu_raw_vs_true"] for r in rows])), 4)
            d["spearman_mu_given_o_nn"] = round(float(np.mean([r["spearman_mu_given_o_nn"] for r in rows])), 4)
            d["mean_abs_mu_pred_nn"] = round(float(np.mean([r["mean_abs_mu_pred_nn"] for r in rows])), 4)
            d["mean_abs_delta_true_nn"] = round(float(np.mean([r["mean_abs_delta_true_nn"] for r in rows])), 4)
        per_study_sum[sn] = d

    u0_summary = {
        "obs_val_raw": _mean_dict_field([u["obs_val_raw"] for u in u0s], cal_keys),
        "obs_val_Tout": _mean_dict_field([u["obs_val_Tout"] for u in u0s], cal_keys),
        "u0_all_raw": _mean_dict_field([u["u0_all_raw"] for u in u0s], cal_keys),
        "u0_all_Tout": _mean_dict_field([u["u0_all_Tout"] for u in u0s], cal_keys),
        "u0_all_diag_anc0_raw": _mean_dict_field([u["u0_all_diag_anc0_raw"] for u in u0s], cal_keys),
        "u0_spearman_emu_raw_vs_true_mean": round(float(np.mean([u["u0_spearman_emu_raw_vs_true"] for u in u0s])), 4),
        "per_study": per_study_sum,
    }

    # Policy aggregate + Step 1b threshold audit + Step 1c rank hist & multi-edge summary
    pol_agg = {}
    paired_vs_ent, paired_vs_raw = {}, {}
    ent_j = np.array([data["per_seed"][s]["policies"]["entropy"]["aussc_jaccard50"] for s in seeds])
    ent_fj = np.array([data["per_seed"][s]["policies"]["entropy"]["final_jaccard50"] for s in seeds])
    ent_t50 = np.array([data["per_seed"][s]["policies"]["entropy"]["final_top50_witness_precision"] for s in seeds])
    raw_j = np.array([data["per_seed"][s]["policies"]["ecsc_raw_taucal"]["aussc_jaccard50"] for s in seeds])
    raw_fj = np.array([data["per_seed"][s]["policies"]["ecsc_raw_taucal"]["final_jaccard50"] for s in seeds])
    raw_t50 = np.array([data["per_seed"][s]["policies"]["ecsc_raw_taucal"]["final_top50_witness_precision"] for s in seeds])

    for p in pols:
        eps = [data["per_seed"][s]["policies"][p] for s in seeds]
        # Per-round threshold audit
        tau_by_r = []
        for r_idx in range(len(eps[0]["tau_audit"])):
            rr = [e["tau_audit"][r_idx] for e in eps]
            tau_by_r.append({
                "round": r_idx + 1,
                "tau_50_star_mean": round(float(np.mean([x["tau_50_star"] for x in rr])), 4),
                "tau_k_0_mean": round(float(np.mean([x["tau_k_0"] for x in rr])), 4),
                "mu_tau_cal_mean": round(float(np.mean([x["mu_tau_cal"] for x in rr])), 4),
                "signed_bias_cal_mean": round(float(np.mean([x["signed_bias_cal"] for x in rr])), 4),
                "abs_err_cal_mean": round(float(np.mean([x["abs_err_cal"] for x in rr])), 4),
                "abs_err_cur_mean": round(float(np.mean([x["abs_err_cur"] for x in rr])), 4),
            })
        t_keys = sorted({k for e in eps for k in e["queries_by_tissue"].keys()})
        pnn_vals = [e["mean_p_nn_queried"] for e in eps if e["mean_p_nn_queried"] is not None]
        pol_agg[p] = {
            "aussc_jaccard50_mean": round(float(np.mean([e["aussc_jaccard50"] for e in eps])), 4),
            "aussc_jaccard50_std": round(float(np.std([e["aussc_jaccard50"] for e in eps])), 4),
            "aussc_kendall50_mean": round(float(np.mean([e["aussc_kendall50"] for e in eps])), 4),
            "final_jaccard50_mean": round(float(np.mean([e["final_jaccard50"] for e in eps])), 4),
            "final_precision50_2612_mean": round(float(np.mean([e["final_precision50_2612"] for e in eps])), 4),
            "final_clinical_hits_at_50_mean": round(float(np.mean([e["final_clinical_hits_at_50"] for e in eps])), 2),
            "final_witness_precision_mean": round(float(np.mean([e["final_witness_precision"] for e in eps])), 4),
            "final_top50_witness_precision_mean": round(float(np.mean([e["final_top50_witness_precision"] for e in eps])), 4),
            "cum_non_null_mean": round(float(np.mean([e["rounds"][-1]["cum_non_null"] for e in eps])), 2),
            "mean_p_nn_queried": round(float(np.mean(pnn_vals)), 4) if pnn_vals else None,
            "mean_abs_true_shift_queried": round(float(np.mean([e["mean_abs_true_shift_queried"] for e in eps])), 4),
            "rank_hist_cur_mean": {lbl: round(float(np.mean([e["rank_hist_cur"][lbl] for e in eps])), 2) for lbl in RANK_BIN_LABELS},
            "rank_hist_full_mean": {lbl: round(float(np.mean([e["rank_hist_full"][lbl] for e in eps])), 2) for lbl in RANK_BIN_LABELS},
            "queries_by_tissue_mean": {tk: round(float(np.mean([e["queries_by_tissue"].get(tk, 0) for e in eps])), 2) for tk in t_keys},
            "multi_edge_mean": {
                k: round(float(np.mean([e["multi_edge_summary"][k] for e in eps])), 4)
                for k in ["touched_genes", "genes_1_edge", "genes_2_edges", "genes_3plus_edges",
                          "mean_edges_per_touched_gene", "mean_u_deg_queried",
                          "boundary_35_65_touched", "boundary_35_65_multi_edge_frac"]
            },
            "tau_audit_by_round": tau_by_r,
            "round_jaccard_mean": [round(float(np.mean([e["rounds"][r]["top50_jaccard"] for e in eps])), 4) for r in range(len(eps[0]["rounds"]))],
        }
        pj = np.array([e["aussc_jaccard50"] for e in eps])
        pfj = np.array([e["final_jaccard50"] for e in eps])
        pt50 = np.array([e["final_top50_witness_precision"] for e in eps])
        if p != "entropy":
            paired_vs_ent[p] = {
                "aussc_j50": paired_stats(pj, ent_j),
                "final_j50": paired_stats(pfj, ent_fj),
                "t50w": paired_stats(pt50, ent_t50),
            }
        if p != "ecsc_raw_taucal":
            paired_vs_raw[p] = {
                "aussc_j50": paired_stats(pj, raw_j),
                "final_j50": paired_stats(pfj, raw_fj),
                "t50w": paired_stats(pt50, raw_t50),
            }

    return {
        "disease": data["disease"],
        "num_seeds": len(seeds),
        "elapsed_sec": data.get("elapsed_sec"),
        "peak_vram_gb": data.get("peak_vram_gb"),
        "loto_summary": loto_summary,
        "u0_calibration_audit": u0_summary,
        "policy_aggregate": pol_agg,
        "paired_vs_entropy": paired_vs_ent,
        "paired_vs_ecsc_raw_taucal": paired_vs_raw,
    }


def main() -> int:
    default_reports_dir = Path(__file__).resolve().parents[1] / "reports"
    ap = argparse.ArgumentParser()
    ap.add_argument("--ad-json", default=str(default_reports_dir / "surg_ad_15seed.json"))
    ap.add_argument("--t2d-json", default=str(default_reports_dir / "surg_t2d_15seed.json"))
    ap.add_argument("--out-audit", default=str(default_reports_dir / "g2_ad_surgical_audit.json"))
    ap.add_argument("--out-verdict", default=str(default_reports_dir / "g2_surgical_verdict.json"))
    args = ap.parse_args()

    out = {}
    for dname, p in [("ad", Path(args.ad_json)), ("t2d", Path(args.t2d_json))]:
        if not p.exists():
            continue
        data = json.loads(p.read_text())
        s = summarize_disease(data)
        out[dname] = s
        print(f"\n=== G2 SURGICAL SUMMARY: {dname.upper()} (n={s['num_seeds']}) ===")
        print(f"  LOTO T_out={s['loto_summary']['T_out_loto_mean']:.3f} (std {s['loto_summary']['T_out_loto_std']:.3f}) | "
              f"LOTO m16 T_out={s['loto_summary']['T_out_masked16_mean']:.3f} | "
              f"plain ECE_nn {s['loto_summary']['plain_before']['ece_nn']:.3f}->{s['loto_summary']['plain_after']['ece_nn']:.3f} | "
              f"plain nn_auc={s['loto_summary']['plain_before'].get('nonnull_auc')}")
        print(f"  U_0 all raw: pnn={s['u0_calibration_audit']['u0_all_raw']['mean_pred_pnn']:.3f} vs emp={s['u0_calibration_audit']['u0_all_raw']['emp_nonnull_rate']:.3f} | "
              f"ECE_nn={s['u0_calibration_audit']['u0_all_raw']['ece_nn']:.3f} -> Tout={s['u0_calibration_audit']['u0_all_Tout']['ece_nn']:.3f} | "
              f"anc0_diag ECE_nn={s['u0_calibration_audit']['u0_all_diag_anc0_raw']['ece_nn']:.3f} pnn={s['u0_calibration_audit']['u0_all_diag_anc0_raw']['mean_pred_pnn']:.3f} nnAUC={s['u0_calibration_audit']['u0_all_diag_anc0_raw'].get('nonnull_auc')}")
        print(f"  obs_val raw: nnAUC={s['u0_calibration_audit']['obs_val_raw'].get('nonnull_auc')} ECE_nn={s['u0_calibration_audit']['obs_val_raw']['ece_nn']:.3f} | "
              f"shortcut xv_pos_neg_l2={s['loto_summary']['shortcut_diag']['xv_pos_neg_mean_l2_mean']:.3f} mask_l2={s['loto_summary']['shortcut_diag']['xv_mask_effect_l2_mean']:.3f}")
        print(f"  {'Policy':<25} {'AUSSC':>7} {'KT50':>6} {'FinJ':>6} {'t50W':>6} {'nn':>6} {'|dEta|':>6} | vs Ent (diff, WTL, p)")
        for pn, pa in s["policy_aggregate"].items():
            ve = s["paired_vs_entropy"].get(pn)
            ve_s = f"{ve['aussc_j50']['mean_diff']:+.4f} {ve['aussc_j50']['wtl']} p={ve['aussc_j50']['wilcoxon_p']:.4f}" if ve else "(ref)"
            print(f"  {pn:<25} {pa['aussc_jaccard50_mean']:7.4f} {pa['aussc_kendall50_mean']:6.4f} {pa['final_jaccard50_mean']:6.4f} "
                  f"{pa['final_top50_witness_precision_mean']:6.4f} {pa['cum_non_null_mean']:6.1f} {pa['mean_abs_true_shift_queried']:6.4f} | {ve_s}")

    Path(args.out_audit).write_text(json.dumps(out, indent=2))
    # Build concise verdict JSON
    verdict = {"status": "COMPLETED"}
    if "ad" in out:
        ad_pa = out["ad"]["policy_aggregate"]
        best_ecsc_ad = max((k for k in ad_pa if k != "entropy"), key=lambda k: ad_pa[k]["aussc_jaccard50_mean"])
        verdict["ad_best_ecsc"] = best_ecsc_ad
        verdict["ad_best_ecsc_aussc"] = ad_pa[best_ecsc_ad]["aussc_jaccard50_mean"]
        verdict["ad_entropy_aussc"] = ad_pa["entropy"]["aussc_jaccard50_mean"]
        verdict["ad_best_vs_entropy"] = out["ad"]["paired_vs_entropy"][best_ecsc_ad]
        verdict["ad_best_vs_raw"] = out["ad"]["paired_vs_ecsc_raw_taucal"].get(best_ecsc_ad)
        verdict["ad_beats_entropy"] = bool(ad_pa[best_ecsc_ad]["aussc_jaccard50_mean"] > ad_pa["entropy"]["aussc_jaccard50_mean"])
    if "t2d" in out:
        t_pa = out["t2d"]["policy_aggregate"]
        best_ecsc_t2d = max((k for k in t_pa if k != "entropy"), key=lambda k: t_pa[k]["aussc_jaccard50_mean"])
        verdict["t2d_best_ecsc"] = best_ecsc_t2d
        verdict["t2d_best_ecsc_aussc"] = t_pa[best_ecsc_t2d]["aussc_jaccard50_mean"]
        verdict["t2d_entropy_aussc"] = t_pa["entropy"]["aussc_jaccard50_mean"]
        verdict["t2d_best_vs_entropy"] = out["t2d"]["paired_vs_entropy"][best_ecsc_t2d]
        verdict["t2d_beats_entropy"] = bool(t_pa[best_ecsc_t2d]["aussc_jaccard50_mean"] > t_pa["entropy"]["aussc_jaccard50_mean"])
    Path(args.out_verdict).write_text(json.dumps(verdict, indent=2))
    print(f"\n[G2 SURGICAL VERDICT] {json.dumps(verdict, indent=2)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
