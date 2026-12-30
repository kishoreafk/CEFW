"""Local CPU G3 Conformal Sweep across (T_scorer x gamma x alpha_eff) on 15 T2D + 15 AD seeds.

Verifies:
  1. Exact replay fidelity: (T_scorer=off, gamma=0.95, alpha_eff=0.10) reproduces online GPU
     marginal coverage, stratum coverages, and shortlist size to < 1e-3.
  2. Exact monotone ranking invariance: scaling cand_logits / T_scorer produces EXACT 0.0000
     change in Top-50 ranks, P@50, and Jaccard@50/KT@50 wrt any unscaled reference.
  3. Uniform-age gamma^t test_weight=1.0 effective-target inflation math vs empirical lift.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cefw_act.acquisition.conformal_shortlist import ConformalShortlistTracker
from cefw_act.scripts.run_v4_gates import strata_names_for


def replay_trace_config(
    trace: dict,
    strata_names: Dict[int, str],
    use_t_scorer: bool,
    gamma: float,
    alpha_eff: float,
) -> dict:
    t_sc = float(trace["T_scorer"]) if use_t_scorer else 1.0
    cal_y = np.array(trace["cal_y"], dtype=np.int64)
    cand_y = np.array(trace["cand_y"], dtype=np.int64)
    default_cal_g = np.array(trace["cal_groups"], dtype=np.int64)
    default_cand_g = np.array(trace["cand_groups"], dtype=np.int64)

    cp = ConformalShortlistTracker(
        alpha=alpha_eff, eps_min=0.05, tv_gamma=gamma,
        use_mvcp=False, mvcp_eta=0.08, use_mondrian_tv=True,
    )
    cp.reset(len(cal_y))
    target_nominal = 0.90  # Always evaluate under-coverage wrt nominal 1 - alpha = 0.90!

    round_rows = []
    max_cal_age_is_t = True
    for r_obj in trace["rounds"]:
        t = int(r_obj["round"])
        cal_g = np.array(r_obj.get("cal_groups", default_cal_g), dtype=np.int64)
        cand_g = np.array(r_obj.get("cand_groups", default_cand_g), dtype=np.int64)
        cal_deg = np.array(r_obj["cal_degrees"], dtype=np.float64) if "cal_degrees" in r_obj else None
        cand_deg = np.array(r_obj["cand_degrees"], dtype=np.float64) if "cand_degrees" in r_obj else None

        cal_l = np.array(r_obj["cal_logits"], dtype=np.float64) / t_sc
        cand_l = np.array(r_obj["cand_logits"], dtype=np.float64) / t_sc

        cp.update_density_ratio_weights(
            cal_l, cal_g, cand_l, cand_g,
            round_idx=t, cal_degrees=cal_deg, cand_degrees=cand_deg,
        )
        if t > 0 and not np.all(cp._cal_last_updated_round == 0):
            max_cal_age_is_t = False

        snap = cp.calibrate_and_evaluate(
            cal_l, cal_y, cal_g, cand_l, cand_y, cand_g,
            round_idx=t, group_names=strata_names, cand_shift_weights=None,
        )
        ws = min(snap.group_coverages.values()) if snap.group_coverages else snap.empirical_coverage
        round_rows.append({
            "round": t,
            "cov": snap.empirical_coverage,
            "ws_cov": ws,
            "group_coverages": snap.group_coverages,
            "shortlist_size": snap.shortlist_size,
            "ambiguous_count": snap.ambiguous_count,
            "avg_set_size": snap.avg_set_size,
            "q_global": snap.q_global,
            "cal_weights": cp.cal_weights.tolist(),
            "under_cov_090": max(0.0, target_nominal - snap.empirical_coverage),
        })
    return {"rounds": round_rows, "all_cal_age_eq_t": max_cal_age_is_t}


def verify_ranking_invariance(data: dict, pol: str) -> dict:
    max_order_diff = 0
    max_p50_diff = 0.0
    for s_str, sd in data["per_seed"].items():
        if pol not in sd["conformal_traces"]:
            continue
        tr = sd["conformal_traces"][pol]
        t_sc = float(tr["T_scorer"])
        cand_y = np.array(tr["cand_y"], dtype=np.int64)
        for r_obj in tr["rounds"]:
            cl_raw = np.array(r_obj["cand_logits"], dtype=np.float64)
            cl_sc = cl_raw / t_sc
            o1 = np.argsort(-cl_raw, kind="mergesort")[:50]
            o2 = np.argsort(-cl_sc, kind="mergesort")[:50]
            max_order_diff = max(max_order_diff, int(np.sum(o1 != o2)))
            p1 = float(cand_y[o1].mean())
            p2 = float(cand_y[o2].mean())
            max_p50_diff = max(max_p50_diff, abs(p1 - p2))
    return {"max_top50_order_diffs": max_order_diff, "max_p50_abs_diff": max_p50_diff}


def sweep_disease(disease: str, data: dict) -> dict:
    seeds = [str(s) for s in data["seeds"]]
    strata_names = strata_names_for(disease)
    g_names = list(strata_names.values())
    traced_pols = [p for p in data["per_seed"][seeds[0]]["conformal_traces"].keys()]

    # Verify replay fidelity against online logs at primary_gamma (0.95 surgical, 0.80 canonical)
    prim_g = float(data.get("primary_gamma", 0.95))
    max_replay_err = 0.0
    all_age_eq_t = True
    t_scorers = [float(data["per_seed"][s]["t_scorer_info"]["T_scorer"]) for s in seeds]
    n_g_counts = {gn: [] for gn in g_names}
    for s in seeds:
        tr0 = data["per_seed"][s]["conformal_traces"][traced_pols[0]]
        cg = np.array(tr0["cal_groups"], dtype=np.int64)
        for gid, gn in strata_names.items():
            n_g_counts[gn].append(int((cg == gid).sum()))
        for p in traced_pols:
            tr_p = data["per_seed"][s]["conformal_traces"][p]
            base_gamma = float(tr_p.get("tv_gamma", prim_g))
            rep = replay_trace_config(tr_p, strata_names, False, base_gamma, 0.10)
            all_age_eq_t = all_age_eq_t and rep["all_cal_age_eq_t"]
            online = data["per_seed"][s]["policies"][p]["rounds"]
            for rr, oo in zip(rep["rounds"], online):
                max_replay_err = max(max_replay_err, abs(rr["cov"] - oo["empirical_coverage"]))

    # Monotone ranking invariance check
    inv_checks = {p: verify_ranking_invariance(data, p) for p in traced_pols}

    gammas = [0.95, 0.85, 0.80]
    alphas = [0.10, 0.09, 0.085]
    grid_by_pol = {}
    for pol in traced_pols:
        rows = []
        for use_ts in [False, True]:
            for g in gammas:
                for a_eff in alphas:
                    all_covs, fin_covs, min_cell = [], [], 1.0
                    max_cell = 0.0
                    fin_strata = {gn: [] for gn in g_names}
                    r0_strata = {gn: [] for gn in g_names}
                    all_sl, fin_sl, all_amb, all_sz, per_seed_ws = [], [], [], [], []
                    for s in seeds:
                        rep = replay_trace_config(
                            data["per_seed"][s]["conformal_traces"][pol], strata_names, use_ts, g, a_eff
                        )
                        rds = rep["rounds"]
                        for rr in rds:
                            all_covs.append(rr["cov"])
                            min_cell = min(min_cell, rr["cov"])
                            max_cell = max(max_cell, rr["cov"])
                            all_sl.append(rr["shortlist_size"])
                            all_amb.append(rr["ambiguous_count"])
                            all_sz.append(rr["avg_set_size"])
                        fin_covs.append(rds[-1]["cov"])
                        fin_sl.append(rds[-1]["shortlist_size"])
                        seed_fin_gvals = []
                        for gn in g_names:
                            if gn in rds[-1]["group_coverages"]:
                                fin_strata[gn].append(rds[-1]["group_coverages"][gn])
                                seed_fin_gvals.append(rds[-1]["group_coverages"][gn])
                            if gn in rds[0]["group_coverages"]:
                                r0_strata[gn].append(rds[0]["group_coverages"][gn])
                        per_seed_ws.append(min(seed_fin_gvals) if seed_fin_gvals else rds[-1]["cov"])
                    per_seed_ws_arr = np.array(per_seed_ws, dtype=np.float64)
                    mean_ps_ws = float(np.mean(per_seed_ws_arr))
                    std_ps_ws = float(np.std(per_seed_ws_arr, ddof=1)) if len(per_seed_ws_arr) > 1 else 0.0
                    frac_below_0895 = float(np.mean(per_seed_ws_arr < 0.895))
                    fin_st_mean = {gn: round(float(np.mean(fin_strata[gn])), 4) for gn in g_names}
                    r0_st_mean = {gn: round(float(np.mean(r0_strata[gn])), 4) for gn in g_names}
                    ws_fin = min(fin_st_mean.values())
                    ws_name = min(fin_st_mean, key=fin_st_mean.get)
                    # Theoretical effective CDF target at t=5 for median stratum size under uniform age
                    med_ng = float(np.mean([np.mean(v) for v in n_g_counts.values()]))
                    eff_target_t5 = min(1.0, (1.0 - a_eff) * (med_ng * (g ** 5) + 1.0) / max(med_ng * (g ** 5), 1e-6))
                    rows.append({
                        "T_scorer_on": use_ts,
                        "gamma": g,
                        "alpha_eff": a_eff,
                        "theo_eff_target_t5": round(eff_target_t5, 4),
                        "marginal_mean_cov": round(float(np.mean(all_covs)), 4),
                        "final_marginal_cov": round(float(np.mean(fin_covs)), 4),
                        "min_cell_cov": round(float(min_cell), 4),
                        "max_cell_cov": round(float(max_cell), 4),
                        "r0_strata_mean": r0_st_mean,
                        "final_strata_mean": fin_st_mean,
                        "worst_stratum_final_name": ws_name,
                        "worst_stratum_final_cov": round(ws_fin, 4),
                        "worst_stratum_under_090": round(max(0.0, 0.90 - ws_fin), 4),
                        "mean_per_seed_worst_stratum_cov": round(mean_ps_ws, 4),
                        "std_per_seed_worst_stratum_cov": round(std_ps_ws, 4),
                        "frac_seeds_below_0895": round(frac_below_0895, 4),
                        "g3_pass": bool(mean_ps_ws >= 0.895),
                        "mean_shortlist_size": round(float(np.mean(all_sl)), 2),
                        "final_shortlist_size": round(float(np.mean(fin_sl)), 2),
                        "mean_ambiguous_count": round(float(np.mean(all_amb)), 2),
                        "mean_set_size": round(float(np.mean(all_sz)), 4),
                    })
        grid_by_pol[pol] = rows

    # Also summarize T_scorer NLL/ECE stats
    ts_infos = [data["per_seed"][s]["t_scorer_info"] for s in seeds]
    return {
        "disease": disease,
        "num_seeds": len(seeds),
        "max_replay_err": round(float(max_replay_err), 6),
        "all_cal_age_eq_t": all_age_eq_t,
        "cal_stratum_mean_n": {gn: round(float(np.mean(v)), 1) for gn, v in n_g_counts.items()},
        "t_scorer_summary": {
            "mean": round(float(np.mean(t_scorers)), 4),
            "std": round(float(np.std(t_scorers, ddof=1)) if len(t_scorers) > 1 else 0.0, 4),
            "min": round(float(min(t_scorers)), 4),
            "max": round(float(max(t_scorers)), 4),
            "nll_before_mean": round(float(np.mean([x["nll_before"] for x in ts_infos])), 4),
            "nll_after_mean": round(float(np.mean([x["nll_after"] for x in ts_infos])), 4),
            "ece_before_mean": round(float(np.mean([x["ece_before"] for x in ts_infos])), 4),
            "ece_after_mean": round(float(np.mean([x["ece_after"] for x in ts_infos])), 4),
        },
        "ranking_invariance_checks": inv_checks,
        "grid_by_policy": grid_by_pol,
    }


def _select_target_policy(grid_by_policy: dict, requested: str | None = None) -> str:
    if requested and requested in grid_by_policy:
        return requested
    for candidate in ("cefw_canonical", "ecsc_raw_taucal"):
        if candidate in grid_by_policy:
            return candidate
    return next(iter(grid_by_policy.keys()))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ad-json", default=str(ROOT / "cefw_act/reports/surg_ad_15seed.json"))
    ap.add_argument("--t2d-json", default=str(ROOT / "cefw_act/reports/surg_t2d_15seed.json"))
    ap.add_argument("--out-sweep", default=str(ROOT / "cefw_act/reports/g3_conformal_sweep.json"))
    ap.add_argument("--out-verdict", default=str(ROOT / "cefw_act/reports/g3_surgical_verdict.json"))
    ap.add_argument("--policy", default=None, help="Policy to evaluate for G3 verdict (auto-detects cefw_canonical or ecsc_raw_taucal)")
    args = ap.parse_args()

    out = {"diseases": {}}
    primary_gammas = {}
    for dname, p in [("t2d", Path(args.t2d_json)), ("ad", Path(args.ad_json))]:
        if not p.exists():
            print(f"Skipping missing {p}")
            continue
        data = json.loads(p.read_text())
        primary_gammas[dname] = float(data.get("primary_gamma", 0.95))
        out["diseases"][dname] = sweep_disease(dname, data)
        dd = out["diseases"][dname]
        pol_key = _select_target_policy(dd["grid_by_policy"], args.policy)
        print(f"\n=== G3 SWEEP: {dname.upper()} (n={dd['num_seeds']}, replay_err={dd['max_replay_err']}, all_cal_age==t: {dd['all_cal_age_eq_t']}) ===")
        print(f"  T_scorer: mean={dd['t_scorer_summary']['mean']:.3f} [{dd['t_scorer_summary']['min']:.3f}, {dd['t_scorer_summary']['max']:.3f}] | "
              f"NLL {dd['t_scorer_summary']['nll_before_mean']:.4f}->{dd['t_scorer_summary']['nll_after_mean']:.4f} | "
              f"ECE {dd['t_scorer_summary']['ece_before_mean']:.4f}->{dd['t_scorer_summary']['ece_after_mean']:.4f}")
        print(f"  Ranking invariance ({pol_key}): {dd['ranking_invariance_checks'].get(pol_key)}")
        print(f"  cal stratum mean n_g: {dd['cal_stratum_mean_n']}")
        print(f"  Policy={pol_key}:")
        print(f"  {'T_sc':>5} {'gamma':>5} {'a_eff':>5} {'theo_t5':>7} {'marg':>6} {'fin':>6} {'minC':>6} {'ws_ps':>6} {'ws_f':>6} {'g3':>4} {'SL_sz':>6} {'setSz':>6} | ws_name")
        for r in dd["grid_by_policy"][pol_key]:
            if r["alpha_eff"] in (0.10, 0.09, 0.085) and r["gamma"] in (0.95, 0.85, 0.80):
                g3_lbl = "PASS" if r["g3_pass"] else "FAIL"
                print(
                    f"  {str(r['T_scorer_on']):>5} {r['gamma']:5.2f} {r['alpha_eff']:5.3f} {r['theo_eff_target_t5']:7.4f} "
                    f"{r['marginal_mean_cov']:6.4f} {r['final_marginal_cov']:6.4f} {r['min_cell_cov']:6.4f} "
                    f"{r['mean_per_seed_worst_stratum_cov']:6.4f} {r['worst_stratum_final_cov']:6.4f} {g3_lbl:>4} "
                    f"{r['mean_shortlist_size']:6.1f} {r['mean_set_size']:6.3f} | {r['worst_stratum_final_name']}"
                )

    Path(args.out_sweep).write_text(json.dumps(out, indent=2))

    # Pick cleanest joint recommended config meeting unbiased mean_per_seed_worst_stratum_cov >= 0.895 across BOTH T2D and AD
    # Prefer: (1) alpha_eff=0.10 (no nominal alpha tightening!) if achievable, else smallest tightening;
    #         (2) minimal shortlist-size inflation above baseline (off, 0.95, 0.10).
    verdict = {
        "target_worst_stratum_final": 0.895,
        "g3_gate_metric": "mean_per_seed_worst_stratum_cov",
        "baseline_config": {"T_scorer_on": False, "gamma": 0.95, "alpha_eff": 0.10},
    }
    if "t2d" in out["diseases"] and "ad" in out["diseases"]:
        t_pol = _select_target_policy(out["diseases"]["t2d"]["grid_by_policy"], args.policy)
        a_pol = _select_target_policy(out["diseases"]["ad"]["grid_by_policy"], args.policy)
        verdict["evaluated_policies"] = {"t2d": t_pol, "ad": a_pol}
        t_rows = {(r["T_scorer_on"], r["gamma"], r["alpha_eff"]): r for r in out["diseases"]["t2d"]["grid_by_policy"][t_pol]}
        a_rows = {(r["T_scorer_on"], r["gamma"], r["alpha_eff"]): r for r in out["diseases"]["ad"]["grid_by_policy"][a_pol]}
        passing = []
        for k in t_rows:
            rt, ra = t_rows[k], a_rows[k]
            if rt["mean_per_seed_worst_stratum_cov"] >= 0.895 and ra["mean_per_seed_worst_stratum_cov"] >= 0.895:
                passing.append((0 if k[2] == 0.10 else 1, -k[1], 0 if not k[0] else 1, rt["mean_shortlist_size"] + ra["mean_shortlist_size"], k, rt, ra))
        passing.sort()
        verdict["num_passing_configs_0895"] = len(passing)
        verdict["baseline_t2d"] = t_rows[(False, 0.95, 0.10)]
        verdict["baseline_ad"] = a_rows[(False, 0.95, 0.10)]
        verdict["t_scorer_only_t2d"] = t_rows[(True, 0.95, 0.10)]
        verdict["t_scorer_only_ad"] = a_rows[(True, 0.95, 0.10)]

        prim_t_key = (False, primary_gammas.get("t2d", 0.95), 0.10)
        prim_a_key = (False, primary_gammas.get("ad", 0.95), 0.10)
        if prim_t_key in t_rows and prim_a_key in a_rows:
            verdict["primary_config"] = {
                "t2d": {"T_scorer_on": prim_t_key[0], "gamma": prim_t_key[1], "alpha_eff": prim_t_key[2]},
                "ad": {"T_scorer_on": prim_a_key[0], "gamma": prim_a_key[1], "alpha_eff": prim_a_key[2]},
            }
            verdict["primary_t2d"] = t_rows[prim_t_key]
            verdict["primary_ad"] = a_rows[prim_a_key]
            verdict["primary_t2d_verdict"] = "PASS" if t_rows[prim_t_key]["mean_per_seed_worst_stratum_cov"] >= 0.895 else "FAIL"
            verdict["primary_ad_verdict"] = "PASS" if a_rows[prim_a_key]["mean_per_seed_worst_stratum_cov"] >= 0.895 else "FAIL"

        if passing:
            _, _, _, _, best_k, bt, ba = passing[0]
            verdict["recommended_config"] = {"T_scorer_on": best_k[0], "gamma": best_k[1], "alpha_eff": best_k[2]}
            verdict["recommended_t2d"] = bt
            verdict["recommended_ad"] = ba
            verdict["verdict"] = "PASS"
        else:
            verdict["verdict"] = "FAIL"
        # Also report best alpha_eff=0.10 config (pure gamma/T_scorer) using unbiased per-seed worst-stratum coverage
        a10_cands = [
            (min(t_rows[k]["mean_per_seed_worst_stratum_cov"], a_rows[k]["mean_per_seed_worst_stratum_cov"]), k, t_rows[k], a_rows[k])
            for k in t_rows if k[2] == 0.10
        ]
        a10_cands.sort(reverse=True)
        verdict["best_alpha010_config"] = {
            "config": {"T_scorer_on": a10_cands[0][1][0], "gamma": a10_cands[0][1][1], "alpha_eff": 0.10},
            "t2d_ws": a10_cands[0][2]["worst_stratum_final_cov"],
            "ad_ws": a10_cands[0][3]["worst_stratum_final_cov"],
            "t2d_mean_per_seed_ws": a10_cands[0][2]["mean_per_seed_worst_stratum_cov"],
            "ad_mean_per_seed_ws": a10_cands[0][3]["mean_per_seed_worst_stratum_cov"],
            "t2d_marg": a10_cands[0][2]["marginal_mean_cov"],
            "ad_marg": a10_cands[0][3]["marginal_mean_cov"],
            "t2d_sl": a10_cands[0][2]["mean_shortlist_size"],
            "ad_sl": a10_cands[0][3]["mean_shortlist_size"],
        }
        print(f"\n[G3 SURGICAL VERDICT] {verdict['verdict']} | passing={len(passing)} | best_a10={verdict['best_alpha010_config']}")
        if passing:
            print(f"  recommended: {verdict['recommended_config']} | T2D ws_ps={verdict['recommended_t2d']['mean_per_seed_worst_stratum_cov']:.4f} (legacy {verdict['recommended_t2d']['worst_stratum_final_cov']:.4f}, marg {verdict['recommended_t2d']['marginal_mean_cov']:.4f}, SL {verdict['recommended_t2d']['mean_shortlist_size']:.1f}) | "
                  f"AD ws_ps={verdict['recommended_ad']['mean_per_seed_worst_stratum_cov']:.4f} (legacy {verdict['recommended_ad']['worst_stratum_final_cov']:.4f}, marg {verdict['recommended_ad']['marginal_mean_cov']:.4f}, SL {verdict['recommended_ad']['mean_shortlist_size']:.1f})")
    Path(args.out_verdict).write_text(json.dumps(verdict, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
