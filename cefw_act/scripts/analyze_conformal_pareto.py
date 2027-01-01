"""Read-Only CPU Conformal Efficiency–Coverage Pareto Replay & Witness Case-Study Extractor.

Phase 2 of Camera-Ready Scientific Closure (Anti-Goodhart Mode).
Strictly read-only analysis and replay over locked Phase 1 benchmark JSONs
(canon_t2d_15seed.json, canon_ad_15seed.json). Does not modify any model,
acquisition, or conformal hyperparameters.

Features:
  1. Zero-error replay verification (max_replay_err <= 1e-12) against stored
     per-round empirical_coverage, shortlist_size, and final_group_coverages
     using cefw_act.acquisition.conformal_shortlist.ConformalShortlistTracker.
  2. Read-only 8-point Pareto sweep over stored logits/groups/labels:
       - Nominal Mondrian+TV (pac_enabled=False, alpha=0.10):
           tv_gamma in [1.00, 0.95, 0.85, 0.80, 0.75]
       - PAC-Mondrian (pac_enabled=True, alpha=0.10, tv_gamma=0.80):
           pac_delta in [0.10, 0.05, 0.012]
     Computes Marginal Cov, Worst-Stratum Final Cov, Min Cell Cov, Mean SL Size,
     % Ambiguous (|C| == 2), and Singleton Rate (|C| == 1) for T2D, AD-NS, and
     Cross-Disease Mean.
  3. Publication-ready 2-panel matplotlib figure (fig3_conformal_pareto.png)
     with headless Agg backend.
  4. Top Flipped Top-50 Witness Gene Extractor from
     per_seed[seed]["policies"][policy]["rounds"][r]["flipped_top50_witnesses"].
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cefw_act.acquisition.conformal_shortlist import ConformalShortlistTracker
from cefw_act.provenance import build_provenance
from cefw_act.scripts.run_v4_gates import strata_names_for


NOMINAL_GAMMAS: Tuple[float, ...] = (1.00, 0.95, 0.85, 0.80, 0.75)
PAC_DELTAS: Tuple[float, ...] = (0.10, 0.05, 0.012)
PAC_TV_GAMMA: float = 0.80
NOMINAL_ALPHA: float = 0.10
REPLAY_ERR_TOL: float = 1e-12


def default_pareto_grid(alpha: float = NOMINAL_ALPHA) -> List[Dict[str, Any]]:
    """Return the 8-point read-only Pareto grid (5 Nominal Mondrian+TV + 3 PAC-Mondrian)."""
    grid: List[Dict[str, Any]] = []
    for gamma in NOMINAL_GAMMAS:
        grid.append({
            "label": f"Nominal (gamma={gamma:.2f})",
            "regime": "nominal_mondrian_tv",
            "pac_enabled": False,
            "alpha": float(alpha),
            "tv_gamma": float(gamma),
            "pac_delta": None,
        })
    for delta in PAC_DELTAS:
        delta_str = f"{delta:g}"
        grid.append({
            "label": f"PAC (delta={delta_str}, gamma={PAC_TV_GAMMA:.2f})",
            "regime": "pac_mondrian",
            "pac_enabled": True,
            "alpha": float(alpha),
            "tv_gamma": float(PAC_TV_GAMMA),
            "pac_delta": float(delta),
        })
    return grid


def load_locked_conformal_defaults(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load read-only conformal defaults from canonical_locked.yaml."""
    cfg_p = config_path if config_path is not None else (ROOT / "cefw_act/configs/canonical_locked.yaml")
    if cfg_p.is_file():
        cfg = yaml.safe_load(cfg_p.read_text(encoding="utf-8")) or {}
        c = cfg.get("conformal", {}) or {}
    else:
        c = {}
    pac_delta = c.get("pac_delta", 0.012)
    return {
        "alpha": float(c.get("alpha", NOMINAL_ALPHA)),
        "eps_min": float(c.get("eps_min", 0.05)),
        "tv_gamma": float(c.get("tv_gamma", 0.80)),
        "use_mvcp": bool(c.get("use_mvcp", False)),
        "use_mondrian_tv": bool(c.get("use_mondrian_tv", True)),
        "mvcp_eta": float(c.get("mvcp_eta", 0.08)),
        "adaptive_density_ratio": bool(c.get("adaptive_density_ratio", True)),
        "pac_delta": float(pac_delta) if pac_delta is not None else None,
        "pac_enabled": pac_delta is not None,
    }


def resolve_replay_config(
    data: Dict[str, Any],
    trace: Dict[str, Any],
    defaults: Dict[str, Any],
    *,
    alpha: Optional[float] = None,
    tv_gamma: Optional[float] = None,
    pac_enabled: Optional[bool] = None,
    pac_delta: Optional[float] = None,
    adaptive_density_ratio: Optional[bool] = None,
) -> Dict[str, Any]:
    """Resolve exact conformal operating point used to produce a locked trace."""
    eff_alpha = (
        float(alpha)
        if alpha is not None
        else float(trace.get("alpha", data.get("primary_alpha", defaults["alpha"])))
    )
    eff_gamma = (
        float(tv_gamma)
        if tv_gamma is not None
        else float(trace.get("tv_gamma", data.get("primary_gamma", defaults["tv_gamma"])))
    )
    if adaptive_density_ratio is not None:
        eff_adr = bool(adaptive_density_ratio)
    elif "adaptive_density_ratio" in trace:
        eff_adr = bool(trace["adaptive_density_ratio"])
    elif "adaptive_density_ratio" in data:
        eff_adr = bool(data["adaptive_density_ratio"])
    else:
        eff_adr = bool(defaults["adaptive_density_ratio"])

    if pac_enabled is False:
        eff_pac_delta: Optional[float] = None
    elif pac_delta is not None:
        eff_pac_delta = float(pac_delta)
    elif "pac_delta" in trace:
        eff_pac_delta = float(trace["pac_delta"]) if trace["pac_delta"] is not None else None
    elif "pac_delta" in data:
        eff_pac_delta = float(data["pac_delta"]) if data["pac_delta"] is not None else None
    elif "pac_enabled" in trace and not bool(trace["pac_enabled"]):
        eff_pac_delta = None
    elif "pac_enabled" in data and not bool(data["pac_enabled"]):
        eff_pac_delta = None
    else:
        eff_pac_delta = defaults["pac_delta"]

    if pac_enabled is True and eff_pac_delta is None:
        eff_pac_delta = float(defaults["pac_delta"] if defaults["pac_delta"] is not None else 0.05)

    return {
        "alpha": eff_alpha,
        "eps_min": float(trace.get("eps_min", defaults["eps_min"])),
        "tv_gamma": eff_gamma,
        "use_mvcp": bool(trace.get("use_mvcp", defaults["use_mvcp"])),
        "use_mondrian_tv": bool(trace.get("use_mondrian_tv", defaults["use_mondrian_tv"])),
        "mvcp_eta": float(trace.get("mvcp_eta", defaults["mvcp_eta"])),
        "adaptive_density_ratio": eff_adr,
        "pac_delta": eff_pac_delta,
        "pac_enabled": eff_pac_delta is not None,
    }


def replay_single_trace(
    trace: Dict[str, Any],
    strata_names: Dict[int, str],
    *,
    alpha: float,
    tv_gamma: float,
    pac_enabled: bool,
    pac_delta: Optional[float] = None,
    adaptive_density_ratio: bool = True,
    eps_min: float = 0.05,
    use_mvcp: bool = False,
    use_mondrian_tv: bool = True,
    mvcp_eta: float = 0.08,
) -> Dict[str, Any]:
    """Replay a single seed's conformal trace using ConformalShortlistTracker (read-only)."""
    eff_pac_delta = float(pac_delta) if (pac_enabled and pac_delta is not None) else None
    if pac_enabled and eff_pac_delta is None:
        raise ValueError("pac_delta must be provided when pac_enabled=True")

    cal_y = np.asarray(trace["cal_y"], dtype=np.int64)
    cand_y = np.asarray(trace["cand_y"], dtype=np.int64)
    default_cal_g = np.asarray(trace["cal_groups"], dtype=np.int64)
    default_cand_g = np.asarray(trace["cand_groups"], dtype=np.int64)
    n_cand = int(len(cand_y))

    cp = ConformalShortlistTracker(
        alpha=float(alpha),
        eps_min=float(eps_min),
        tv_gamma=float(tv_gamma),
        use_mvcp=bool(use_mvcp),
        mvcp_eta=float(mvcp_eta),
        use_mondrian_tv=bool(use_mondrian_tv),
        adaptive_density_ratio=bool(adaptive_density_ratio),
        pac_delta=eff_pac_delta,
    )
    cp.reset(len(cal_y))

    round_rows: List[Dict[str, Any]] = []
    for r_obj in trace["rounds"]:
        t = int(r_obj["round"])
        cal_g = np.asarray(r_obj.get("cal_groups", default_cal_g), dtype=np.int64)
        cand_g = np.asarray(r_obj.get("cand_groups", default_cand_g), dtype=np.int64)
        cal_deg = (
            np.asarray(r_obj["cal_degrees"], dtype=np.float64)
            if r_obj.get("cal_degrees") is not None
            else None
        )
        cand_deg = (
            np.asarray(r_obj["cand_degrees"], dtype=np.float64)
            if r_obj.get("cand_degrees") is not None
            else None
        )
        cal_l = np.asarray(r_obj["cal_logits"], dtype=np.float64)
        cand_l = np.asarray(r_obj["cand_logits"], dtype=np.float64)

        cp.update_density_ratio_weights(
            cal_l,
            cal_g,
            cand_l,
            cand_g,
            round_idx=t,
            cal_degrees=cal_deg,
            cand_degrees=cand_deg,
        )
        snap = cp.calibrate_and_evaluate(
            cal_l,
            cal_y,
            cal_g,
            cand_l,
            cand_y,
            cand_g,
            round_idx=t,
            group_names=strata_names,
            cand_shift_weights=None,
        )
        set_sizes = snap.in_set_0.astype(np.int64) + snap.in_set_1.astype(np.int64)
        ambiguous_count = int(snap.ambiguous_mask.sum())
        singleton_count = int((set_sizes == 1).sum())
        empty_count = int(snap.empty_mask.sum())
        denom = float(max(n_cand, 1))
        round_rows.append({
            "round": t,
            "empirical_coverage": float(snap.empirical_coverage),
            "shortlist_size": int(snap.shortlist_size),
            "group_coverages": {k: float(v) for k, v in snap.group_coverages.items()},
            "ambiguous_count": ambiguous_count,
            "singleton_count": singleton_count,
            "empty_count": empty_count,
            "pct_ambiguous": 100.0 * float(ambiguous_count) / denom,
            "singleton_rate": 100.0 * float(singleton_count) / denom,
            "empty_rate": 100.0 * float(empty_count) / denom,
            "avg_set_size": float(snap.avg_set_size),
            "q_global": float(snap.q_global),
            "n_cand": n_cand,
        })

    return {
        "n_cand": n_cand,
        "rounds": round_rows,
        "final_group_coverages": dict(round_rows[-1]["group_coverages"]) if round_rows else {},
    }


def verify_locked_replay(
    disease: str,
    data: Dict[str, Any],
    *,
    policy: str = "cefw_canonical",
    defaults: Optional[Dict[str, Any]] = None,
    alpha: Optional[float] = None,
    tv_gamma: Optional[float] = None,
    pac_enabled: Optional[bool] = None,
    pac_delta: Optional[float] = None,
    adaptive_density_ratio: Optional[bool] = None,
    tol: float = REPLAY_ERR_TOL,
    strict: bool = True,
) -> Dict[str, Any]:
    """Verify exact replay fidelity against stored per-round empirical_coverage,
    shortlist_size, and final_group_coverages across all seeds.

    Raises AssertionError if strict=True and max_replay_err > tol (active even under -O).
    """
    eff_defaults = defaults if defaults is not None else load_locked_conformal_defaults()
    seeds = [str(s) for s in data["seeds"]]
    strata_names = strata_names_for(disease)

    max_cov_err = 0.0
    max_shortlist_err = 0
    max_final_group_cov_err = 0.0
    resolved_cfg: Optional[Dict[str, Any]] = None

    for s in seeds:
        sd = data["per_seed"][s]
        trace = sd["conformal_traces"][policy]
        pol_ep = sd["policies"][policy]
        online_rounds = pol_ep["rounds"]

        cfg = resolve_replay_config(
            data,
            trace,
            eff_defaults,
            alpha=alpha,
            tv_gamma=tv_gamma,
            pac_enabled=pac_enabled,
            pac_delta=pac_delta,
            adaptive_density_ratio=adaptive_density_ratio,
        )
        if resolved_cfg is None:
            resolved_cfg = cfg

        rep = replay_single_trace(
            trace,
            strata_names,
            alpha=cfg["alpha"],
            tv_gamma=cfg["tv_gamma"],
            pac_enabled=cfg["pac_enabled"],
            pac_delta=cfg["pac_delta"],
            adaptive_density_ratio=cfg["adaptive_density_ratio"],
            eps_min=cfg["eps_min"],
            use_mvcp=cfg["use_mvcp"],
            use_mondrian_tv=cfg["use_mondrian_tv"],
            mvcp_eta=cfg["mvcp_eta"],
        )

        if len(rep["rounds"]) != len(online_rounds):
            raise AssertionError(
                f"[{disease} seed={s}] round count mismatch: replayed={len(rep['rounds'])}, stored={len(online_rounds)}"
            )

        for r_rep, r_stored in zip(rep["rounds"], online_rounds):
            cov_err = abs(float(r_rep["empirical_coverage"]) - float(r_stored["empirical_coverage"]))
            sl_err = abs(int(r_rep["shortlist_size"]) - int(r_stored["shortlist_size"]))
            max_cov_err = max(max_cov_err, cov_err)
            max_shortlist_err = max(max_shortlist_err, sl_err)

        stored_final_g = pol_ep.get("final_group_coverages")
        if stored_final_g is None and online_rounds:
            stored_final_g = online_rounds[-1].get("group_coverages", {})
        stored_final_g = stored_final_g or {}
        rep_final_g = rep["final_group_coverages"]
        all_g_keys = set(stored_final_g.keys()) | set(rep_final_g.keys())
        for gk in all_g_keys:
            if gk not in stored_final_g or gk not in rep_final_g:
                g_err = 1.0
            else:
                g_err = abs(float(rep_final_g[gk]) - float(stored_final_g[gk]))
            max_final_group_cov_err = max(max_final_group_cov_err, g_err)

    max_replay_err = float(max(max_cov_err, float(max_shortlist_err), max_final_group_cov_err))
    result = {
        "disease": disease,
        "policy": policy,
        "num_seeds": len(seeds),
        "locked_operating_point": resolved_cfg or eff_defaults,
        "max_cov_err": float(max_cov_err),
        "max_shortlist_err": int(max_shortlist_err),
        "max_final_group_cov_err": float(max_final_group_cov_err),
        "max_replay_err": max_replay_err,
        "tol": float(tol),
        "passed": bool(max_replay_err <= tol),
    }
    if strict and max_replay_err > tol:
        raise AssertionError(
            f"[Zero-Error Replay Verification FAILED for {disease}] "
            f"max_replay_err={max_replay_err:.6e} > tol={tol:.1e} "
            f"(cov_err={max_cov_err:.6e}, shortlist_err={max_shortlist_err}, "
            f"final_group_cov_err={max_final_group_cov_err:.6e}, "
            f"cfg={result['locked_operating_point']})"
        )
    return result


def run_pareto_sweep(
    disease: str,
    data: Dict[str, Any],
    *,
    policy: str = "cefw_canonical",
    adaptive_density_ratio: bool = True,
    eps_min: float = 0.05,
    use_mvcp: bool = False,
    use_mondrian_tv: bool = True,
    mvcp_eta: float = 0.08,
    alpha: float = NOMINAL_ALPHA,
    grid: Optional[Sequence[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Run the 8-point read-only conformal efficiency–coverage Pareto sweep for one disease."""
    seeds = [str(s) for s in data["seeds"]]
    strata_names = strata_names_for(disease)
    g_names = list(strata_names.values())
    points = list(grid) if grid is not None else default_pareto_grid(alpha=alpha)

    rows: List[Dict[str, Any]] = []
    for pt in points:
        all_cov: List[float] = []
        fin_cov: List[float] = []
        all_sl: List[float] = []
        all_pct_amb: List[float] = []
        all_sing_rate: List[float] = []
        all_empty_rate: List[float] = []
        all_set_sz: List[float] = []
        per_seed_ws: List[float] = []
        fin_strata: Dict[str, List[float]] = {gn: [] for gn in g_names}
        min_cell_cov = 1.0
        min_stratum_cell_cov = 1.0
        n_cand_ref = 0

        for s in seeds:
            trace = data["per_seed"][s]["conformal_traces"][policy]
            rep = replay_single_trace(
                trace,
                strata_names,
                alpha=float(pt["alpha"]),
                tv_gamma=float(pt["tv_gamma"]),
                pac_enabled=bool(pt["pac_enabled"]),
                pac_delta=pt["pac_delta"],
                adaptive_density_ratio=adaptive_density_ratio,
                eps_min=eps_min,
                use_mvcp=use_mvcp,
                use_mondrian_tv=use_mondrian_tv,
                mvcp_eta=mvcp_eta,
            )
            n_cand_ref = rep["n_cand"]
            for rr in rep["rounds"]:
                all_cov.append(rr["empirical_coverage"])
                min_cell_cov = min(min_cell_cov, rr["empirical_coverage"])
                all_sl.append(float(rr["shortlist_size"]))
                all_pct_amb.append(rr["pct_ambiguous"])
                all_sing_rate.append(rr["singleton_rate"])
                all_empty_rate.append(rr["empty_rate"])
                all_set_sz.append(rr["avg_set_size"])
                for gv in rr["group_coverages"].values():
                    min_stratum_cell_cov = min(min_stratum_cell_cov, float(gv))

            fin_r = rep["rounds"][-1]
            fin_cov.append(fin_r["empirical_coverage"])
            seed_gvals: List[float] = []
            for gn in g_names:
                if gn in fin_r["group_coverages"]:
                    val = float(fin_r["group_coverages"][gn])
                    fin_strata[gn].append(val)
                    seed_gvals.append(val)
            per_seed_ws.append(min(seed_gvals) if seed_gvals else fin_r["empirical_coverage"])

        fin_strata_mean = {
            gn: round(float(np.mean(fin_strata[gn])), 4)
            for gn in g_names
            if fin_strata[gn]
        }
        worst_stratum_final_cov = (
            min(fin_strata_mean.values())
            if fin_strata_mean
            else float(np.mean(fin_cov))
        )
        worst_stratum_name = (
            min(fin_strata_mean, key=fin_strata_mean.get)
            if fin_strata_mean
            else "marginal"
        )
        per_seed_ws_arr = np.asarray(per_seed_ws, dtype=np.float64)
        mean_sl = float(np.mean(all_sl))

        rows.append({
            "label": pt["label"],
            "regime": pt["regime"],
            "pac_enabled": bool(pt["pac_enabled"]),
            "alpha": float(pt["alpha"]),
            "tv_gamma": float(pt["tv_gamma"]),
            "pac_delta": float(pt["pac_delta"]) if pt["pac_delta"] is not None else None,
            "marginal_cov": round(float(np.mean(all_cov)), 4),
            "final_cov": round(float(np.mean(fin_cov)), 4),
            "worst_stratum_final_cov": round(float(worst_stratum_final_cov), 4),
            "worst_stratum_final_name": worst_stratum_name,
            "mean_per_seed_worst_stratum_cov": round(float(np.mean(per_seed_ws_arr)), 4),
            "min_cell_cov": round(float(min_cell_cov), 4),
            "min_stratum_cell_cov": round(float(min_stratum_cell_cov), 4),
            "mean_shortlist_size": round(mean_sl, 2),
            "n_cand": int(n_cand_ref),
            "mean_shortlist_frac": round(mean_sl / float(max(n_cand_ref, 1)), 4),
            "pct_ambiguous": round(float(np.mean(all_pct_amb)), 2),
            "singleton_rate": round(float(np.mean(all_sing_rate)), 2),
            "empty_rate": round(float(np.mean(all_empty_rate)), 2),
            "avg_set_size": round(float(np.mean(all_set_sz)), 4),
            "final_strata_mean": fin_strata_mean,
        })
    return rows


def compute_cross_disease_mean(
    disease_grids: Dict[str, List[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    """Aggregate Pareto sweep rows across diseases (e.g., T2D and AD-NS)."""
    disease_keys = list(disease_grids.keys())
    if not disease_keys:
        return []
    n_pts = len(disease_grids[disease_keys[0]])
    out: List[Dict[str, Any]] = []
    for idx in range(n_pts):
        refs = [disease_grids[dk][idx] for dk in disease_keys]
        base = refs[0]
        out.append({
            "label": base["label"],
            "regime": base["regime"],
            "pac_enabled": base["pac_enabled"],
            "alpha": base["alpha"],
            "tv_gamma": base["tv_gamma"],
            "pac_delta": base["pac_delta"],
            "marginal_cov": round(float(np.mean([r["marginal_cov"] for r in refs])), 4),
            "final_cov": round(float(np.mean([r["final_cov"] for r in refs])), 4),
            "worst_stratum_final_cov": round(float(np.mean([r["worst_stratum_final_cov"] for r in refs])), 4),
            "mean_per_seed_worst_stratum_cov": round(
                float(np.mean([r["mean_per_seed_worst_stratum_cov"] for r in refs])), 4
            ),
            "min_cell_cov": round(float(min(r["min_cell_cov"] for r in refs)), 4),
            "min_stratum_cell_cov": round(float(min(r["min_stratum_cell_cov"] for r in refs)), 4),
            "mean_shortlist_size": round(float(np.mean([r["mean_shortlist_size"] for r in refs])), 2),
            "mean_shortlist_frac": round(float(np.mean([r["mean_shortlist_frac"] for r in refs])), 4),
            "pct_ambiguous": round(float(np.mean([r["pct_ambiguous"] for r in refs])), 2),
            "singleton_rate": round(float(np.mean([r["singleton_rate"] for r in refs])), 2),
            "empty_rate": round(float(np.mean([r["empty_rate"] for r in refs])), 2),
            "avg_set_size": round(float(np.mean([r["avg_set_size"] for r in refs])), 4),
        })
    return out


def extract_flipped_witnesses(
    disease: str,
    data: Dict[str, Any],
    *,
    policy: str = "cefw_canonical",
    top_k: int = 25,
) -> Dict[str, Any]:
    """Extract and rank Top Flipped Top-50 Witness Genes across all seeds and rounds."""
    seeds = [str(s) for s in data["seeds"]]
    num_seeds = len(seeds)

    raw_events: List[Dict[str, Any]] = []
    gene_seeds: Dict[str, set] = defaultdict(set)
    gene_events: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for s_str in seeds:
        seed_int = int(s_str)
        pol_ep = data["per_seed"][s_str]["policies"].get(policy, {})
        for r_obj in pol_ep.get("rounds", []):
            r_num = int(r_obj.get("round", 0))
            flips = r_obj.get("flipped_top50_witnesses") or []
            for item in flips:
                gene_id = str(item.get("gene_id", item.get("gene_idx", "")))
                gene_name = item.get("gene_name")
                rank_before = item.get("rank_before")
                rank_after = item.get("rank_after")
                score_before = item.get("score_before")
                score_after = item.get("score_after")
                delta_score = item.get("delta_score")
                if delta_score is None and score_before is not None and score_after is not None:
                    delta_score = round(float(score_after) - float(score_before), 5)
                rank_imp = (
                    int(rank_before) - int(rank_after)
                    if (rank_before is not None and rank_after is not None)
                    else None
                )
                ev = {
                    "gene_id": gene_id,
                    "gene_name": str(gene_name) if gene_name is not None else None,
                    "seed": seed_int,
                    "round": int(item.get("round", r_num)),
                    "acquired_tissue": str(item.get("acquired_tissue", "unknown")),
                    "acquired_ancestry": int(item.get("acquired_ancestry", 0)),
                    "rank_before": int(rank_before) if rank_before is not None else None,
                    "rank_after": int(rank_after) if rank_after is not None else None,
                    "rank_improvement": rank_imp,
                    "score_before": float(score_before) if score_before is not None else None,
                    "score_after": float(score_after) if score_after is not None else None,
                    "delta_score": float(delta_score) if delta_score is not None else None,
                }
                raw_events.append(ev)
                gene_seeds[gene_id].add(seed_int)
                gene_events[gene_id].append(ev)

    for ev in raw_events:
        freq = len(gene_seeds[ev["gene_id"]])
        ev["frequency_across_seeds"] = int(freq)
        ev["seed_frequency_frac"] = round(float(freq) / float(max(num_seeds, 1)), 4)

    raw_events.sort(
        key=lambda e: (
            -int(e["frequency_across_seeds"]),
            -(float(e["delta_score"]) if e["delta_score"] is not None else -1e9),
            -(int(e["rank_improvement"]) if e["rank_improvement"] is not None else -10**9),
            int(e["seed"]),
            int(e["round"]),
            e["gene_id"],
        )
    )

    by_gene: List[Dict[str, Any]] = []
    for gid, evs in gene_events.items():
        freq = len(gene_seeds[gid])
        deltas = [float(e["delta_score"]) for e in evs if e["delta_score"] is not None]
        ranks_after = [int(e["rank_after"]) for e in evs if e["rank_after"] is not None]
        ranks_before = [int(e["rank_before"]) for e in evs if e["rank_before"] is not None]
        best_ev = max(
            evs,
            key=lambda e: (
                float(e["delta_score"]) if e["delta_score"] is not None else -1e9,
                int(e["rank_improvement"]) if e["rank_improvement"] is not None else -10**9,
                -int(e["seed"]),
            ),
        )
        tissues = sorted({e["acquired_tissue"] for e in evs})
        ancestries = sorted({int(e["acquired_ancestry"]) for e in evs})
        gname = next((e["gene_name"] for e in evs if e["gene_name"] is not None), None)
        by_gene.append({
            "gene_id": gid,
            "gene_name": gname,
            "frequency_across_seeds": int(freq),
            "seed_frequency_frac": round(float(freq) / float(max(num_seeds, 1)), 4),
            "total_events": int(len(evs)),
            "mean_delta_score": round(float(np.mean(deltas)), 5) if deltas else None,
            "max_delta_score": round(float(np.max(deltas)), 5) if deltas else None,
            "mean_rank_before": round(float(np.mean(ranks_before)), 2) if ranks_before else None,
            "mean_rank_after": round(float(np.mean(ranks_after)), 2) if ranks_after else None,
            "best_rank_after": int(min(ranks_after)) if ranks_after else None,
            "tissues": tissues,
            "ancestries": ancestries,
            "representative_event": {
                "seed": best_ev["seed"],
                "round": best_ev["round"],
                "acquired_tissue": best_ev["acquired_tissue"],
                "acquired_ancestry": best_ev["acquired_ancestry"],
                "rank_before": best_ev["rank_before"],
                "rank_after": best_ev["rank_after"],
                "score_before": best_ev["score_before"],
                "score_after": best_ev["score_after"],
                "delta_score": best_ev["delta_score"],
            },
        })

    by_gene.sort(
        key=lambda g: (
            -int(g["frequency_across_seeds"]),
            -(float(g["mean_delta_score"]) if g["mean_delta_score"] is not None else -1e9),
            -(float(g["max_delta_score"]) if g["max_delta_score"] is not None else -1e9),
            g["gene_id"],
        )
    )

    return {
        "disease": disease,
        "policy": policy,
        "num_seeds": num_seeds,
        "total_events": len(raw_events),
        "unique_genes": len(by_gene),
        "top_genes": by_gene[:top_k],
        "top_events": raw_events[:top_k],
    }


def make_pareto_figure(
    pareto_by_disease: Dict[str, List[Dict[str, Any]]],
    out_path: Path,
) -> None:
    """Generate clean, publication-ready 2-panel conformal efficiency–coverage Pareto figure."""
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "legend.fontsize": 7.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    panel_specs = [
        ("t2d", "(a) Type 2 Diabetes (T2D)"),
        ("ad", "(b) Alzheimer's Disease (AD-NS)"),
    ]
    present_panels = [(k, t) for k, t in panel_specs if k in pareto_by_disease]
    if not present_panels:
        present_panels = [(k, k.upper()) for k in pareto_by_disease.keys()]

    n_panels = len(present_panels)
    fig, axes = plt.subplots(1, n_panels, figsize=(6.8 * n_panels, 5.2), dpi=200, squeeze=False)
    fig.subplots_adjust(wspace=0.25, left=0.075, right=0.975, top=0.84, bottom=0.13)
    fig.suptitle(
        r"Conformal Efficiency–Coverage Pareto Trade-off ($\alpha = 0.10$, Read-Only Replay)",
        fontsize=12.2,
        fontweight="bold",
        y=0.955,
    )

    for idx, (dn, title) in enumerate(present_panels):
        ax = axes[0, idx]
        rows = pareto_by_disease[dn]
        nom_rows = sorted(
            [r for r in rows if not r["pac_enabled"]],
            key=lambda r: -float(r["tv_gamma"]),
        )
        pac_rows = sorted(
            [r for r in rows if r["pac_enabled"]],
            key=lambda r: -float(r["pac_delta"]),
        )

        # Nominal Mondrian+TV curves
        nom_x = [r["mean_shortlist_size"] for r in nom_rows]
        nom_ws = [r["worst_stratum_final_cov"] for r in nom_rows]
        nom_mg = [r["marginal_cov"] for r in nom_rows]

        ax.plot(
            nom_x,
            nom_ws,
            color="#1f77b4",
            linestyle="-",
            marker="o",
            markersize=6.0,
            linewidth=2.2,
            label="Nominal Mondrian+TV (Worst-Stratum Final Cov)",
            zorder=4,
        )
        ax.plot(
            nom_x,
            nom_mg,
            color="#1f77b4",
            linestyle="--",
            marker="o",
            markersize=4.5,
            linewidth=1.4,
            alpha=0.65,
            label="Nominal Mondrian+TV (Marginal Cov)",
            zorder=3,
        )

        # Annotate gamma endpoints and tight nominal operating point cleanly without overlap
        nom_label_offsets = {
            1.00: (-4, -14, "center"),
            0.75: (-18, 10, "right"),
        }
        for r in nom_rows:
            g_round = round(float(r["tv_gamma"]), 2)
            if g_round in nom_label_offsets:
                dx, dy, ha = nom_label_offsets[g_round]
                ax.annotate(
                    f"γ={r['tv_gamma']:.2f}",
                    xy=(r["mean_shortlist_size"], r["worst_stratum_final_cov"]),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    ha=ha,
                    fontsize=7.3,
                    color="#124a73",
                    zorder=5,
                )

        # PAC-Mondrian points
        pac_x = [r["mean_shortlist_size"] for r in pac_rows]
        pac_ws = [r["worst_stratum_final_cov"] for r in pac_rows]
        pac_mg = [r["marginal_cov"] for r in pac_rows]

        ax.plot(
            pac_x,
            pac_ws,
            color="#d62728",
            linestyle="-",
            marker="D",
            markersize=6.2,
            linewidth=2.0,
            label=r"PAC-Mondrian ($\gamma=0.80$, Worst-Stratum Final Cov)",
            zorder=5,
        )
        ax.plot(
            pac_x,
            pac_mg,
            color="#d62728",
            linestyle=":",
            marker="D",
            markersize=4.5,
            linewidth=1.4,
            alpha=0.65,
            label=r"PAC-Mondrian ($\gamma=0.80$, Marginal Cov)",
            zorder=3,
        )

        pac_label_offsets = [(-10, 4, "right"), (0, 10, "center"), (0, -16, "center")]
        for i_pt, r in enumerate(pac_rows):
            dx, dy, ha = pac_label_offsets[min(i_pt, len(pac_label_offsets) - 1)]
            ax.annotate(
                f"δ={r['pac_delta']:g}",
                xy=(r["mean_shortlist_size"], r["worst_stratum_final_cov"]),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                fontsize=7.3,
                color="#8c1919",
                zorder=5,
            )

        # Highlight tight nominal point (gamma=0.80) and conservative PAC point (delta=0.012)
        tight_nom = next((r for r in nom_rows if abs(r["tv_gamma"] - 0.80) < 1e-6), None)
        cons_pac = next((r for r in pac_rows if abs(r["pac_delta"] - 0.012) < 1e-6), None)

        if tight_nom is not None:
            ax.scatter(
                [tight_nom["mean_shortlist_size"]],
                [tight_nom["worst_stratum_final_cov"]],
                s=170,
                marker="*",
                color="#27ae60",
                edgecolor="#145a32",
                linewidth=0.9,
                zorder=7,
                label=r"Tight Nominal ($\gamma=0.80$, $\alpha=0.10$)",
            )
            ax.annotate(
                f"Tight Nominal (γ=0.80)\nSL={tight_nom['mean_shortlist_size']:.1f}, WS={tight_nom['worst_stratum_final_cov']:.3f}",
                xy=(tight_nom["mean_shortlist_size"], tight_nom["worst_stratum_final_cov"]),
                xytext=(16, -30),
                textcoords="offset points",
                fontsize=7.2,
                fontweight="bold",
                color="#145a32",
                arrowprops=dict(arrowstyle="->", color="#27ae60", lw=1.0),
                bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#27ae60", lw=0.7, alpha=0.94),
                zorder=8,
            )

        if cons_pac is not None:
            ax.scatter(
                [cons_pac["mean_shortlist_size"]],
                [cons_pac["worst_stratum_final_cov"]],
                s=170,
                marker="*",
                color="#f39c12",
                edgecolor="#7e5109",
                linewidth=0.9,
                zorder=7,
                label=r"Conservative PAC ($\delta=0.012$, $\gamma=0.80$)",
            )
            ax.annotate(
                f"Conservative PAC (δ=0.012)\nSL={cons_pac['mean_shortlist_size']:.1f}, WS={cons_pac['worst_stratum_final_cov']:.3f}",
                xy=(cons_pac["mean_shortlist_size"], cons_pac["worst_stratum_final_cov"]),
                xytext=(-115, -82),
                textcoords="offset points",
                fontsize=7.2,
                fontweight="bold",
                color="#7e5109",
                arrowprops=dict(arrowstyle="->", color="#d68910", lw=1.0),
                bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#d68910", lw=0.7, alpha=0.94),
                zorder=8,
            )

        ax.axhline(
            0.90,
            color="#2c3e50",
            linestyle="--",
            linewidth=1.15,
            label=r"Nominal target $1 - \alpha = 0.90$",
            zorder=2,
        )

        all_x = nom_x + pac_x
        all_y = nom_ws + nom_mg + pac_ws + pac_mg + [0.90]
        x_span = max(max(all_x) - min(all_x), 10.0)
        y_lo = min(all_y)
        y_hi = max(all_y)
        ax.set_xlim(min(all_x) - 0.12 * x_span, max(all_x) + 0.14 * x_span)
        ax.set_ylim(max(0.0, y_lo - 0.035), min(1.015, y_hi + 0.025))

        n_cand = rows[0].get("n_cand", 350) if rows else 350
        ax.set_xlabel(f"Mean Conformal Shortlist Size (out of {n_cand})")
        ax.set_ylabel("Empirical Coverage")
        ax.set_title(title)
        ax.grid(alpha=0.25, linestyle="--")
        ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.9)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def render_markdown_report(result: Dict[str, Any]) -> str:
    """Render structured Markdown report with replay verification, Pareto tables, and witness tables."""
    lines: List[str] = []
    lines.append("# Phase 2 Conformal Efficiency–Coverage Pareto Replay & Witness Case Studies")
    lines.append("")
    lines.append("## 1. Zero-Error Replay Verification")
    lines.append("")
    lines.append(f"- **Overall `max_replay_err`**: `{result['max_replay_err']:.6e}` (threshold `<= {REPLAY_ERR_TOL:.1e}`)")
    lines.append("")
    lines.append("| Disease | Seeds | Locked Operating Point | `max_cov_err` | `max_shortlist_err` | `max_final_group_cov_err` | `max_replay_err` | Status |")
    lines.append("|---|---:|---|---:|---:|---:|---:|---|")
    for dn, rv in result["replay_verification"].items():
        cfg = rv["locked_operating_point"]
        op_str = (
            f"PAC={cfg['pac_enabled']}, α={cfg['alpha']:.2f}, "
            f"γ={cfg['tv_gamma']:.2f}, δ={cfg['pac_delta']}, ADR={cfg['adaptive_density_ratio']}"
        )
        status = "PASS" if rv["passed"] else "FAIL"
        lines.append(
            f"| {dn.upper()} | {rv['num_seeds']} | {op_str} | "
            f"{rv['max_cov_err']:.6e} | {rv['max_shortlist_err']} | "
            f"{rv['max_final_group_cov_err']:.6e} | {rv['max_replay_err']:.6e} | {status} |"
        )
    lines.append("")

    lines.append("## 2. Conformal Efficiency–Coverage Pareto Sweep (Read-Only Replay)")
    lines.append("")
    sections: List[Tuple[str, List[Dict[str, Any]]]] = []
    for dn in ("t2d", "ad"):
        if dn in result["pareto"]:
            title = "T2D" if dn == "t2d" else "AD-NS"
            sections.append((title, result["pareto"][dn]))
    if result.get("cross_disease_mean"):
        sections.append(("Cross-Disease Mean", result["cross_disease_mean"]))

    for title, rows in sections:
        lines.append(f"### {title}")
        lines.append("")
        lines.append(
            "| Operating Point | PAC | γ | δ | Marginal Cov | Worst-Stratum Final Cov | Min Cell Cov | Mean SL Size | % Ambiguous | Singleton Rate |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in rows:
            pac_str = "Yes" if r["pac_enabled"] else "No"
            d_str = f"{r['pac_delta']:g}" if r["pac_delta"] is not None else "—"
            lines.append(
                f"| {r['label']} | {pac_str} | {r['tv_gamma']:.2f} | {d_str} | "
                f"{r['marginal_cov']:.4f} | {r['worst_stratum_final_cov']:.4f} | "
                f"{r['min_cell_cov']:.4f} | {r['mean_shortlist_size']:.2f} | "
                f"{r['pct_ambiguous']:.2f}% | {r['singleton_rate']:.2f}% |"
            )
        lines.append("")

    lines.append("## 3. Top Flipped Top-50 Witness Genes")
    lines.append("")
    for dn in ("t2d", "ad"):
        if dn not in result["witnesses"]:
            continue
        w = result["witnesses"][dn]
        title = "T2D" if dn == "t2d" else "AD-NS"
        lines.append(f"### {title} (Events: {w['total_events']}, Unique Genes: {w['unique_genes']})")
        lines.append("")
        if not w["top_events"]:
            lines.append("_No `flipped_top50_witnesses` events present in input artifact._")
            lines.append("")
            continue
        lines.append(
            "| Gene ID | Gene Name | Freq (Seeds) | Seed | Round | Acquired Tissue | Acquired Ancestry | Rank Before | Rank After | Score Before | Score After | ΔScore |"
        )
        lines.append("|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|")
        for ev in w["top_events"]:
            gname = ev["gene_name"] if ev["gene_name"] is not None else "—"
            rb = str(ev["rank_before"]) if ev["rank_before"] is not None else "—"
            ra = str(ev["rank_after"]) if ev["rank_after"] is not None else "—"
            sb = f"{ev['score_before']:.5f}" if ev["score_before"] is not None else "—"
            sa = f"{ev['score_after']:.5f}" if ev["score_after"] is not None else "—"
            ds = f"{ev['delta_score']:+.5f}" if ev["delta_score"] is not None else "—"
            lines.append(
                f"| `{ev['gene_id']}` | {gname} | {ev['frequency_across_seeds']}/{w['num_seeds']} | "
                f"{ev['seed']} | {ev['round']} | {ev['acquired_tissue']} | "
                f"{ev['acquired_ancestry']} | {rb} | {ra} | {sb} | {sa} | {ds} |"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def analyze_conformal_pareto(
    datasets: Dict[str, Dict[str, Any]],
    *,
    policy: str = "cefw_canonical",
    config_path: Optional[Path] = None,
    alpha: Optional[float] = None,
    tv_gamma: Optional[float] = None,
    pac_enabled: Optional[bool] = None,
    pac_delta: Optional[float] = None,
    adaptive_density_ratio: Optional[bool] = None,
    top_k_witnesses: int = 25,
    strict_replay: bool = True,
    input_files: Sequence[Path] = (),
) -> Dict[str, Any]:
    """Run full Phase 2 read-only conformal Pareto replay and witness extraction."""
    defaults = load_locked_conformal_defaults(config_path=config_path)
    replay_verification: Dict[str, Dict[str, Any]] = {}
    pareto_by_disease: Dict[str, List[Dict[str, Any]]] = {}
    witnesses_by_disease: Dict[str, Dict[str, Any]] = {}

    for dn, data in datasets.items():
        rv = verify_locked_replay(
            dn,
            data,
            policy=policy,
            defaults=defaults,
            alpha=alpha,
            tv_gamma=tv_gamma,
            pac_enabled=pac_enabled,
            pac_delta=pac_delta,
            adaptive_density_ratio=adaptive_density_ratio,
            strict=strict_replay,
        )
        replay_verification[dn] = rv
        op = rv["locked_operating_point"]
        pareto_by_disease[dn] = run_pareto_sweep(
            dn,
            data,
            policy=policy,
            adaptive_density_ratio=bool(op["adaptive_density_ratio"]),
            eps_min=float(op["eps_min"]),
            use_mvcp=bool(op["use_mvcp"]),
            use_mondrian_tv=bool(op["use_mondrian_tv"]),
            mvcp_eta=float(op["mvcp_eta"]),
            alpha=float(op["alpha"]),
        )
        witnesses_by_disease[dn] = extract_flipped_witnesses(
            dn,
            data,
            policy=policy,
            top_k=top_k_witnesses,
        )

    cross_disease_mean = compute_cross_disease_mean(pareto_by_disease)
    max_replay_err = (
        max(float(rv["max_replay_err"]) for rv in replay_verification.values())
        if replay_verification
        else 0.0
    )

    return {
        "policy": policy,
        "max_replay_err": max_replay_err,
        "replay_verification": replay_verification,
        "pareto": pareto_by_disease,
        "cross_disease_mean": cross_disease_mean,
        "witnesses": witnesses_by_disease,
        "provenance": build_provenance(
            script_name="cefw_act/scripts/analyze_conformal_pareto.py",
            input_files=list(input_files),
        ),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    default_reports = Path(__file__).resolve().parents[1] / "reports"
    ap = argparse.ArgumentParser(
        description="Read-only CPU Conformal Efficiency–Coverage Pareto Replay & Witness Extractor"
    )
    ap.add_argument("--t2d-json", default=str(default_reports / "canon_t2d_15seed.json"))
    ap.add_argument("--ad-json", default=str(default_reports / "canon_ad_15seed.json"))
    ap.add_argument("--out-json", default=str(default_reports / "conformal_pareto_replay.json"))
    ap.add_argument("--out-md", default=str(default_reports / "conformal_pareto_replay.md"))
    ap.add_argument("--out-fig", default=str(default_reports / "fig3_conformal_pareto.png"))
    ap.add_argument("--config", default=str(ROOT / "cefw_act/configs/canonical_locked.yaml"))
    ap.add_argument("--policy", default="cefw_canonical")
    ap.add_argument("--alpha", type=float, default=None)
    ap.add_argument("--tv-gamma", type=float, default=None)
    ap.add_argument("--pac-delta", type=float, default=None)
    ap.add_argument("--pac-enabled", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--adaptive-density-ratio", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--top-k-witnesses", type=int, default=25)
    args = ap.parse_args(argv)

    datasets: Dict[str, Dict[str, Any]] = {}
    input_files: List[Path] = []
    for dn, path_str in (("t2d", args.t2d_json), ("ad", args.ad_json)):
        if not path_str:
            continue
        p = Path(path_str)
        datasets[dn] = json.loads(p.read_text(encoding="utf-8"))
        input_files.append(p)

    result = analyze_conformal_pareto(
        datasets,
        policy=args.policy,
        config_path=Path(args.config) if args.config else None,
        alpha=args.alpha,
        tv_gamma=args.tv_gamma,
        pac_enabled=args.pac_enabled,
        pac_delta=args.pac_delta,
        adaptive_density_ratio=args.adaptive_density_ratio,
        top_k_witnesses=args.top_k_witnesses,
        strict_replay=True,
        input_files=input_files,
    )

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")

    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(render_markdown_report(result), encoding="utf-8")

    out_fig = Path(args.out_fig)
    make_pareto_figure(result["pareto"], out_fig)

    print(
        f"[Phase 2 Conformal Pareto Replay] max_replay_err={result['max_replay_err']:.6e} | "
        f"saved JSON={out_json}, MD={out_md}, FIG={out_fig}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
