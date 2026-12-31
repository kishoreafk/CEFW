"""Surgical G2-AD Audit & G3 Coverage Calibration Runner for CEFW-Act v4.

Zero held-out leakage:
  - T_scorer: single scalar minimizing BCE NLL on train_val (tr_perm[n_fit:] inside train_genes).
  - T_out:    single scalar minimizing 3-class NLL under Leave-One-Observed-Tissue-Out (LOTO)
              strictly inside G_0 (never touches held-out studies, U_0, cal_genes, or cand_genes).

Outputs (per chunk JSON):
  - Step 1a: per-study calibration of p_hat(o != 0 | e) (ECE, Brier, NLL, AUC, mean pred vs emp)
             across held-out studies (raw vs T_out) + observed-tissue LOTO & val_data contrast +
             read-only anc=0 vs anc=1 diagnostic check (for untrained ANC_SAS embedding audit).
  - Step 1b: round-by-round threshold bias audit (|mu_tau_cal - tau_50*|, signed bias, |tau_k_0 - tau_50*|).
  - Step 1c: queried-edge rank histogram, per-tissue counts, mean p_nn, mean |delta_eta_true|,
             and multi-edge clearing stats per gene for Entropy vs E-CSC variants.
  - Step 2 & 3 ablations: T_out softening, uniform p_nn diagnostic, and rem_var_only denominator.
  - Compact G3 conformal traces (cal_logits, cand_logits, labels, groups, T_scorer) for fast local
    CPU sweeping of T_scorer x gamma in {0.95, 0.85, 0.80} x alpha_eff in {0.10, 0.09, 0.085}.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import psutil
import torch
import yaml
from scipy.optimize import minimize_scalar
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cefw_act.acquisition.conformal_shortlist import (
    ConformalShortlistTracker,
    fit_degree_threshold,
    make_group_ids,
)
from cefw_act.acquisition.witness_policy import (
    score_ecsc_queries,
    score_entropy_queries,
    select_batch_greedy_diverse,
    select_batch_with_eps_floor,
)
from cefw_act.multi_gpu import (
    add_num_gpus_arg,
    format_device_banner,
    gpu_telemetry_dict,
    resolve_worker_devices,
    run_multi_gpu_pool,
    seed_worker_rng,
)
from cefw_act.data.proxy_replay_v3 import load_gtex_v10_matrix
from cefw_act.data.proxy_replay_v4 import CAUSAL_REL_TYPES, load_esm2_lookup
from cefw_act.data.split_verifier import verify_oracle_integrity
from cefw_act.data.splits import assert_disjoint_splits, split_train_genes_three_way
from cefw_act.models.base_scorer import (
    ChannelDecoupledSignedHGT,
    exact_counterfactual_logit_shifts,
    filter_inductive_edges,
    predict_logits,
    train_base_scorer,
)
from cefw_act.models.edit_world_model import (
    CEFWProbabilisticEnsemble,
    outcome_val_to_idx,
    train_cefw_ensemble,
)
from cefw_act.models.loto_calibration import (
    _softmax_np,
    compute_3class_cal_metrics,
    compute_ece,
    ensemble_probs_from_member_logits_np,
    fit_loto_ensemble_outcome_temp,
)
from cefw_act.models.factorized import compute_observed_support
from cefw_act.models.replay_dataset import build_masked_edge_replay_data
from cefw_act.reproducibility import make_policy_rng
from cefw_act.seeding import derive_seed, seed_all
from cefw_act.scripts.run_v4_gates import (
    jaccard_topk,
    kendall_topk,
    make_ego_cache,
    make_oracle,
    ndcg_at_k,
    precision_at_k,
    strata_names_for,
)

RANK_BIN_EDGES = [(1, 25), (26, 40), (41, 50), (51, 60), (61, 75), (76, 100), (101, 150), (151, 10**6)]
RANK_BIN_LABELS = ["1-25", "26-40", "41-50", "51-60", "61-75", "76-100", "101-150", "151+"]


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


_ens_probs_from_member_logits = ensemble_probs_from_member_logits_np


def fit_scorer_temperature(
    scorer,
    oracle,
    tr_cal: np.ndarray,
    tr_eval_or_device,
    device: Optional[torch.device] = None,
) -> Tuple[float, dict]:
    """Fit single scalar T_scorer minimizing BCE NLL on tr_cal (strictly inside train_genes).

    Supports both:
      - 4-arg call: fit_scorer_temperature(scorer, oracle, tr_temp_cal, device)
      - 5-arg call: fit_scorer_temperature(scorer, oracle, tr_cal, tr_eval, device)
    """
    from cefw_act.models.base_scorer import filter_inductive_edges

    tr_cal_arr = np.asarray(tr_cal, dtype=np.int64)
    if device is None:
        # 4-arg form: (scorer, oracle, tr_temp_cal, device)
        eff_device = tr_eval_or_device
        tr_eval_arr = tr_cal_arr
        separate_eval = False
    else:
        eff_device = device
        tr_eval_arr = np.asarray(tr_eval_or_device, dtype=np.int64)
        separate_eval = True
        if not set(tr_cal_arr.tolist()).isdisjoint(set(tr_eval_arr.tolist())):
            raise ValueError("tr_cal and tr_eval must be disjoint for unbiased temperature evaluation.")

    allowed_train = np.asarray(oracle.train_genes, dtype=np.int64)
    cal_edges = filter_inductive_edges(oracle.obs_edges_0, oracle.node_type, allowed_train)

    cal_logits, _ = predict_logits(
        scorer, oracle.node_features, oracle.node_type, cal_edges, tr_cal_arr, eff_device
    )
    y_cal = oracle.label_2609[tr_cal_arr].astype(np.float64)

    def _bce(logits_arr: np.ndarray, y_arr: np.ndarray, t: float) -> float:
        p = np.clip(_sigmoid_np(logits_arr / t), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y_arr * np.log(p) + (1.0 - y_arr) * np.log(1.0 - p)))

    def cal_nll(log_t: float) -> float:
        return _bce(cal_logits, y_cal, float(np.exp(log_t)))

    res = minimize_scalar(cal_nll, bounds=(np.log(0.3), np.log(5.0)), method="bounded")
    t_opt = float(np.exp(res.x))

    if separate_eval:
        eval_logits, _ = predict_logits(
            scorer, oracle.node_features, oracle.node_type, cal_edges, tr_eval_arr, eff_device
        )
        y_eval = oracle.label_2609[tr_eval_arr].astype(np.float64)
    else:
        eval_logits = cal_logits
        y_eval = y_cal

    p_eval_bef = _sigmoid_np(eval_logits)
    p_eval_aft = _sigmoid_np(eval_logits / t_opt)
    auroc_eval = (
        round(float(roc_auc_score(y_eval, p_eval_bef)), 4)
        if len(np.unique(y_eval)) == 2
        else None
    )
    return t_opt, {
        "T_scorer": round(t_opt, 4),
        "n_train_val": int(len(tr_cal_arr)),
        "n_temp_cal": int(len(tr_cal_arr)),
        "n_cal_fit": int(len(tr_cal_arr)),
        "n_cal_eval": int(len(tr_eval_arr)),
        "cal_fit_nll_before": round(_bce(cal_logits, y_cal, 1.0), 4),
        "cal_fit_nll_after": round(_bce(cal_logits, y_cal, t_opt), 4),
        "nll_before": round(_bce(eval_logits, y_eval, 1.0), 4),
        "nll_after": round(_bce(eval_logits, y_eval, t_opt), 4),
        "ece_before": compute_ece(p_eval_bef, y_eval),
        "ece_after": compute_ece(p_eval_aft, y_eval),
        "auroc_check": auroc_eval,
    }


@torch.no_grad()
def audit_u0_per_study(
    ens_wm: CEFWProbabilisticEnsemble,
    ego_0,
    oracle,
    scorer,
    va_data: dict,
    t_out: float,
    device: torch.device,
) -> dict:
    """Read-only Step 1a calibration audit of p_hat(o != 0 | e) on observed val_data & full U_0."""
    ens_wm.eval()
    # Observed val_data calibration
    v_xv = torch.from_numpy(va_data["cls_xv"]).to(device)
    v_xu = torch.from_numpy(va_data["cls_xu"]).to(device)
    v_rel = torch.from_numpy(va_data["cls_rel"]).to(device)
    v_anc = torch.from_numpy(va_data["cls_anc"]).to(device)
    v_y = outcome_val_to_idx(va_data["cls_outcome"])
    v_lm = ens_wm.predict_outcome_logits_members(v_xv, v_xu, v_rel, v_anc).cpu().numpy()
    obs_val_raw = compute_3class_cal_metrics(_ens_probs_from_member_logits(v_lm, 1.0), v_y)
    obs_val_cal = compute_3class_cal_metrics(_ens_probs_from_member_logits(v_lm, t_out), v_y)

    # Full U_0 at t=0 (read-only audit!)
    queries = oracle.get_unmeasured_queries()
    m = len(queries)
    unique_nodes = np.unique(np.concatenate([queries.src, queries.dst]))
    n2u = {int(n): i for i, n in enumerate(unique_nodes)}
    ego_x_t = torch.from_numpy(ego_0.get_ego_summaries(unique_nodes)).to(device)
    ui = torch.from_numpy(np.array([n2u[int(n)] for n in queries.src], dtype=np.int64)).to(device)
    vi = torch.from_numpy(np.array([n2u[int(n)] for n in queries.dst], dtype=np.int64)).to(device)
    rt = torch.from_numpy(queries.rel_type).to(device)
    at = torch.from_numpy(queries.ancestry).to(device)

    lm_u0 = ens_wm.predict_outcome_logits_members(ego_x_t[vi], ego_x_t[ui], rt, at).cpu().numpy()
    # Diagnostic: what if ancestry were set to 0 (observed ANC_EUR) instead of heldout ANC_SAS=1?
    at_zero = torch.zeros_like(at)
    lm_u0_anc0 = ens_wm.predict_outcome_logits_members(ego_x_t[vi], ego_x_t[ui], rt, at_zero).cpu().numpy()

    p_raw, mu_pred, _, _, _ = ens_wm.predict_batch(ego_x_t[vi], ego_x_t[ui], rt, at, outcome_temp=1.0)
    mu_np = mu_pred.cpu().numpy()
    p_raw_np = _ens_probs_from_member_logits(lm_u0, 1.0)
    p_cal_np = _ens_probs_from_member_logits(lm_u0, t_out)
    p_anc0_np = _ens_probs_from_member_logits(lm_u0_anc0, 1.0)

    qids = queries.query_id
    y_out = oracle._oracle_outcome[qids]
    y_idx = outcome_val_to_idx(y_out)
    betas = oracle._oracle_beta[qids]
    extra = [
        (int(queries.src[i]), int(queries.rel_type[i]), int(queries.ancestry[i]), float(y_out[i]), float(betas[i]))
        if y_out[i] != 0 else None
        for i in range(m)
    ]
    d_true = exact_counterfactual_logit_shifts(
        scorer, ego_0, queries.dst.tolist(), extra_edges=extra, device=device, batch_size=512
    )
    e_mu_raw = (p_raw_np * mu_np).sum(axis=1)
    e_mu_cal = (p_cal_np * mu_np).sum(axis=1)

    t_lo = oracle.tissue_offset
    tid_to_name = {t_lo + i: name for i, name in enumerate(oracle.all_tissues)}
    per_study = {}
    for t_name in oracle.heldout_tissues:
        tid = t_lo + oracle.all_tissues.index(t_name)
        mask = queries.src == tid
        if mask.sum() == 0:
            continue
        nn_m = mask & (y_out != 0)
        rho_raw = float(spearmanr(e_mu_raw[mask], d_true[mask]).statistic) if mask.sum() >= 5 and np.std(e_mu_raw[mask]) > 1e-8 and np.std(d_true[mask]) > 1e-8 else 0.0
        rho_mu_nn = float(spearmanr(mu_np[nn_m, np.where(y_out[nn_m] > 0, 2, 0)], d_true[nn_m]).statistic) if nn_m.sum() >= 5 else 0.0
        per_study[t_name] = {
            "is_anc_sas": int(oracle.node_ancestry[tid]),
            "raw": compute_3class_cal_metrics(p_raw_np[mask], y_idx[mask]),
            "Tout_cal": compute_3class_cal_metrics(p_cal_np[mask], y_idx[mask]),
            "diag_anc0_raw": compute_3class_cal_metrics(p_anc0_np[mask], y_idx[mask]),
            "spearman_emu_raw_vs_true": round(0.0 if np.isnan(rho_raw) else rho_raw, 4),
            "spearman_mu_given_o_nn": round(0.0 if np.isnan(rho_mu_nn) else rho_mu_nn, 4),
            "mean_abs_mu_pred_nn": round(float(np.abs(mu_np[nn_m, np.where(y_out[nn_m] > 0, 2, 0)]).mean()), 4) if nn_m.sum() > 0 else 0.0,
            "mean_abs_delta_true_nn": round(float(np.abs(d_true[nn_m]).mean()), 4) if nn_m.sum() > 0 else 0.0,
            "mean_abs_emu_raw": round(float(np.abs(e_mu_raw[mask]).mean()), 4),
            "mean_abs_emu_cal": round(float(np.abs(e_mu_cal[mask]).mean()), 4),
        }

    # Also summarize any non-tissue heldout nodes (e.g., CSA_panel on T2D)
    other_mask = ~np.isin(queries.src, [t_lo + oracle.all_tissues.index(tn) for tn in oracle.heldout_tissues])
    if other_mask.sum() > 0:
        per_study["non_tissue_panel"] = {
            "raw": compute_3class_cal_metrics(p_raw_np[other_mask], y_idx[other_mask]),
            "Tout_cal": compute_3class_cal_metrics(p_cal_np[other_mask], y_idx[other_mask]),
        }

    rho_all = float(spearmanr(e_mu_raw, d_true).statistic) if np.std(e_mu_raw) > 1e-8 and np.std(d_true) > 1e-8 else 0.0
    return {
        "obs_val_raw": obs_val_raw,
        "obs_val_Tout": obs_val_cal,
        "u0_all_raw": compute_3class_cal_metrics(p_raw_np, y_idx),
        "u0_all_Tout": compute_3class_cal_metrics(p_cal_np, y_idx),
        "u0_all_diag_anc0_raw": compute_3class_cal_metrics(p_anc0_np, y_idx),
        "u0_spearman_emu_raw_vs_true": round(0.0 if np.isnan(rho_all) else rho_all, 4),
        "per_study": per_study,
    }


def _rank_bin_label(rank_1idx: int) -> str:
    for (lo, hi), lbl in zip(RANK_BIN_EDGES, RANK_BIN_LABELS):
        if lo <= rank_1idx <= hi:
            return lbl
    return "151+"


def _compute_ranks_1idx(logits: np.ndarray) -> np.ndarray:
    """1-indexed rank (1 = highest logit)."""
    order = np.argsort(-logits, kind="mergesort")
    ranks = np.empty_like(order)
    ranks[order] = np.arange(1, len(logits) + 1)
    return ranks


def run_surgical_episode(
    policy_name: str,
    pol_cfg: dict,
    oracle,
    scorer,
    ens_wm: CEFWProbabilisticEnsemble,
    delta_res_std: float,
    cand_logits_full: np.ndarray,
    cfg: dict,
    disease: str,
    device: torch.device,
    seed: int,
    t_scorer: float,
    save_trace: bool = False,
) -> Tuple[dict, Optional[dict]]:
    oracle.reset_closed_loop()
    rng = make_policy_rng(seed, policy_name)
    ego_cache = make_ego_cache(oracle, cfg)

    alpha = float(cfg["conformal"]["alpha"])
    cp = ConformalShortlistTracker(
        alpha=alpha, eps_min=cfg["conformal"]["eps_min"], tv_gamma=cfg["conformal"]["tv_gamma"],
        use_mvcp=False, mvcp_eta=cfg["conformal"]["mvcp_eta"], use_mondrian_tv=True,
    )
    cp.reset(len(oracle.cal_genes))
    strata_names = strata_names_for(disease)
    obs_deg_0 = np.bincount(oracle.obs_edges.dst, minlength=oracle.num_nodes)
    deg_thr = fit_degree_threshold(obs_deg_0[oracle.cal_genes])
    cal_groups, _ = make_group_ids(
        oracle.node_ancestry[oracle.cal_genes], obs_deg_0[oracle.cal_genes], deg_threshold=deg_thr
    )
    cand_groups, _ = make_group_ids(
        oracle.node_ancestry[oracle.cand_genes], obs_deg_0[oracle.cand_genes], deg_threshold=deg_thr
    )

    rounds = int(cfg["acquisition"]["rounds"])
    batch_size = int(cfg["acquisition"]["batch_size"])
    eps_g = float(cfg["acquisition"]["eps_greedy"])
    temp = float(cfg["acquisition"]["temperature"])
    stab_k = int(cfg["acquisition"]["stability_top_k"])
    div_rho = float(pol_cfg.get("diversity_rho", 0.5))
    tot_wit = int(oracle._oracle_is_witness.sum())
    top50_full_set = set(oracle.cand_genes[np.argsort(-cand_logits_full)[:stab_k]].tolist())
    gene_to_pos = {int(g): i for i, g in enumerate(oracle.cand_genes)}
    tau_50_star = float(np.sort(cand_logits_full)[-min(stab_k, len(cand_logits_full))])
    t_lo = oracle.tissue_offset
    tid_to_name = {t_lo + i: nm for i, nm in enumerate(oracle.all_tissues)}

    y_2612 = oracle.true_label[oracle.cand_genes]
    s_2612 = oracle.score_2612[oracle.cand_genes]
    new_m = oracle.is_new_2612[oracle.cand_genes]
    clin_m = oracle.has_clinical_2612[oracle.cand_genes]

    t_scale = max(float(t_scorer), 1e-6)
    cal_logits, _ = predict_logits(scorer, oracle.node_features, oracle.node_type, oracle.obs_edges, oracle.cal_genes, device)
    cand_logits, _ = predict_logits(scorer, oracle.node_features, oracle.node_type, oracle.obs_edges, oracle.cand_genes, device)
    init_ranks = _compute_ranks_1idx(cand_logits)

    cp.update_density_ratio_weights(
        cal_logits, cal_groups, cand_logits, cand_groups,
        round_idx=0,
        cal_degrees=obs_deg_0[oracle.cal_genes],
        cand_degrees=obs_deg_0[oracle.cand_genes],
    )
    snap = cp.calibrate_and_evaluate(
        cal_logits, oracle.label_2609[oracle.cal_genes], cal_groups,
        cand_logits, y_2612, cand_groups,
        round_idx=0, group_names=strata_names, cand_shift_weights=None,
    )

    trace = None
    if save_trace:
        trace = {
            "T_scorer": round(float(t_scorer), 5),
            "tv_gamma": round(float(cfg["conformal"]["tv_gamma"]), 5),
            "cal_gene_ids": oracle.cal_genes.astype(int).tolist(),
            "cal_y": oracle.label_2609[oracle.cal_genes].astype(int).tolist(),
            "cand_y": y_2612.astype(int).tolist(),
            "cal_groups": cal_groups.astype(int).tolist(),
            "cand_groups": cand_groups.astype(int).tolist(),
            "rounds": [
                {
                    "round": 0,
                    "cal_logits": [round(float(x), 5) for x in cal_logits],
                    "cand_logits": [round(float(x), 5) for x in cand_logits],
                    "cal_groups": cal_groups.astype(int).tolist(),
                    "cand_groups": cand_groups.astype(int).tolist(),
                    "cal_degrees": obs_deg_0[oracle.cal_genes].astype(int).tolist(),
                    "cand_degrees": obs_deg_0[oracle.cand_genes].astype(int).tolist(),
                    "cal_weights": [round(float(x), 6) for x in cp.cal_weights],
                    "queried_dst_genes": [],
                    "pi_sel": [],
                }
            ],
        }

    cum_q, cum_nn, cum_wit, cum_t50_wit = 0, 0, 0, 0
    logs = []
    tau_audit = []
    rank_hist_cur = {lbl: 0 for lbl in RANK_BIN_LABELS}
    rank_hist_full = {lbl: 0 for lbl in RANK_BIN_LABELS}
    q_by_tissue: Dict[str, int] = {}
    gene_hit_counts: Dict[int, int] = {}
    pnn_queried_list: List[float] = []
    abs_shift_queried_list: List[float] = []
    u_deg_queried_list: List[int] = []
    ranks_full = _compute_ranks_1idx(cand_logits_full)

    def log_r(r_i: int, snap_cur, cl: np.ndarray, surr_corr=None):
        j50 = jaccard_topk(cl, cand_logits_full, k=stab_k)
        kt50 = kendall_topk(cl, cand_logits_full, k=stab_k)
        p50 = precision_at_k(cl, y_2612, k=stab_k)
        ndcg50 = ndcg_at_k(cl, s_2612, k=stab_k)
        top_idx = np.argsort(-cl)[:stab_k]
        p_c = _sigmoid_np(cl)
        p_c_cal = _sigmoid_np(cl / t_scale)
        y_f = y_2612.astype(np.float64)
        p_raw_clip = np.clip(p_c, 1e-7, 1.0 - 1e-7)
        p_cal_clip = np.clip(p_c_cal, 1e-7, 1.0 - 1e-7)
        cand_nll_raw = float(-np.mean(y_f * np.log(p_raw_clip) + (1.0 - y_f) * np.log(1.0 - p_raw_clip)))
        cand_nll_cal = float(-np.mean(y_f * np.log(p_cal_clip) + (1.0 - y_f) * np.log(1.0 - p_cal_clip)))
        target = 1.0 - alpha
        ws_cov = min(snap_cur.group_coverages.values()) if snap_cur.group_coverages else snap_cur.empirical_coverage
        logs.append({
            "round": r_i,
            "cum_queried": cum_q,
            "cum_non_null": cum_nn,
            "cum_witnesses": cum_wit,
            "cum_top50_witnesses": cum_t50_wit,
            "witness_precision": round(cum_wit / max(cum_q, 1), 4),
            "top50_witness_precision": round(cum_t50_wit / max(cum_q, 1), 4),
            "witness_recall": round(cum_wit / max(tot_wit, 1), 4),
            "top50_jaccard": round(j50, 4),
            "top50_kendall_tau": round(kt50, 4),
            "precision_at_50_2612": round(p50, 4),
            "ndcg_at_50_2612": round(ndcg50, 4),
            "new_2612_hits_at_50": int(new_m[top_idx].sum()),
            "clinical_hits_at_50": int(clin_m[top_idx].sum()),
            "auprc_2612": round(float(average_precision_score(y_2612, p_c_cal)), 4),
            "auroc_2612": round(float(roc_auc_score(y_2612, p_c_cal)), 4),
            "cand_nll_raw": round(cand_nll_raw, 4),
            "cand_nll_cal": round(cand_nll_cal, 4),
            "cand_ece_raw": compute_ece(p_c, y_f),
            "cand_ece_cal": compute_ece(p_c_cal, y_f),
            "empirical_coverage": snap_cur.empirical_coverage,
            "under_coverage": round(max(0.0, target - snap_cur.empirical_coverage), 4),
            "worst_stratum_coverage": round(ws_cov, 4),
            "worst_stratum_under_coverage": round(max(0.0, target - ws_cov), 4),
            "naive_coverage": snap_cur.naive_coverage,
            "group_coverages": snap_cur.group_coverages,
            "shortlist_size": snap_cur.shortlist_size,
            "surrogate_shift_corr": surr_corr,
        })

    log_r(0, snap, cand_logits)

    for t in range(1, rounds + 1):
        queries = oracle.get_unmeasured_queries()
        if len(queries) == 0:
            break
        cur_ranks = _compute_ranks_1idx(cand_logits)
        # Count remaining unmeasured edges per gene
        u_deg_map: Dict[int, int] = {}
        for dg in queries.dst.tolist():
            u_deg_map[int(dg)] = u_deg_map.get(int(dg), 0) + 1

        aux = {}
        if pol_cfg["kind"] == "entropy":
            sc = score_entropy_queries(queries, oracle.cand_genes, cand_logits / t_scale)
            local_sel, pi_sel = select_batch_with_eps_floor(sc, batch_size, eps_g, temp, rng)
            tau_k_0 = float(np.sort(cand_logits)[-min(stab_k, len(cand_logits))])
            tau_audit.append({
                "round": t, "tau_50_star": round(tau_50_star, 4),
                "tau_k_0": round(tau_k_0, 4), "mu_tau_cal": round(tau_k_0, 4),
                "sd_tau_cal": 0.0, "signed_bias_cal": round(tau_k_0 - tau_50_star, 4),
                "abs_err_cal": round(abs(tau_k_0 - tau_50_star), 4),
                "abs_err_cur": round(abs(tau_k_0 - tau_50_star), 4),
            })
        elif pol_cfg["kind"] == "ecsc":
            sc, aux = score_ecsc_queries(
                ens_wm, ego_cache, queries, oracle.cand_genes, cand_logits,
                snap.q_per_node, stability_top_k=stab_k, device=device,
                fallback_sigma=delta_res_std,
                include_margin=bool(pol_cfg.get("include_margin", False)),
                use_tau_cal=bool(pol_cfg.get("use_tau_cal", True)),
                use_rem_rollout=bool(pol_cfg.get("use_rem_rollout", False)),
                outcome_temp=float(pol_cfg.get("outcome_temp", 1.0)),
                uniform_nonnull=bool(pol_cfg.get("uniform_nonnull", False)),
                use_rem_var_only=bool(pol_cfg.get("use_rem_var_only", False)),
                tau_seed=derive_seed(seed, policy_name, t),
            )
            local_sel, pi_sel = select_batch_greedy_diverse(
                sc, queries.dst, batch_size, eps_g, temp, rng, diversity_rho=div_rho
            )
            tau_audit.append({
                "round": t, "tau_50_star": round(tau_50_star, 4),
                "tau_k_0": round(float(aux["tau_k_0"]), 4),
                "mu_tau_cal": round(float(aux["mu_tau_cal"]), 4),
                "sd_tau_cal": round(float(aux["sd_tau_cal"]), 4),
                "signed_bias_cal": round(float(aux["mu_tau_cal"] - tau_50_star), 4),
                "abs_err_cal": round(float(abs(aux["mu_tau_cal"] - tau_50_star)), 4),
                "abs_err_cur": round(float(abs(aux["tau_k_0"] - tau_50_star)), 4),
                "p_nn_pool_mean": round(float(aux.get("p_nn_mean", 0.0)), 4),
                "rem_var_pool_mean": round(float(aux.get("rem_var_mean", 0.0)), 4),
            })
        else:
            raise ValueError(f"Unknown kind: {pol_cfg['kind']}")

        sel_scores = sc[local_sel]
        extra_sel = [
            (int(queries.src[i]), int(queries.rel_type[i]), int(queries.ancestry[i]),
             float(oracle._oracle_outcome[queries.query_id[i]]), float(oracle._oracle_beta[queries.query_id[i]]))
            if oracle._oracle_outcome[queries.query_id[i]] != 0 else None
            for i in local_sel
        ]
        true_shifts = exact_counterfactual_logit_shifts(
            scorer, ego_cache, queries.dst[local_sel].tolist(), extra_edges=extra_sel, device=device, batch_size=64
        )
        surr_corr = None
        if np.std(sel_scores) > 1e-8 and np.std(np.abs(true_shifts)) > 1e-8:
            sr = spearmanr(sel_scores, np.abs(true_shifts)).statistic
            surr_corr = round(0.0 if np.isnan(sr) else float(sr), 4)

        for k_i, idx_local in enumerate(local_sel):
            dg = int(queries.dst[idx_local])
            sg = int(queries.src[idx_local])
            pos = gene_to_pos.get(dg, -1)
            if pos >= 0:
                rank_hist_cur[_rank_bin_label(int(cur_ranks[pos]))] += 1
                rank_hist_full[_rank_bin_label(int(ranks_full[pos]))] += 1
            tnm = tid_to_name.get(sg, f"panel_{sg}")
            q_by_tissue[tnm] = q_by_tissue.get(tnm, 0) + 1
            gene_hit_counts[dg] = gene_hit_counts.get(dg, 0) + 1
            u_deg_queried_list.append(u_deg_map.get(dg, 1))
            abs_shift_queried_list.append(float(abs(true_shifts[k_i])))
            if "pred_probs" in aux:
                pp = aux["pred_probs"][idx_local]
                pnn_queried_list.append(float(pp[0] + pp[2]))

        sel_qids = queries.query_id[local_sel]
        new_edges, info = oracle.query(sel_qids)
        ego_cache.add_edges(new_edges)
        cum_q += info["num_queried"]
        cum_nn += info["num_revealed_non_null"]
        cum_wit += info["num_flip_witnesses"]
        cum_t50_wit += sum(
            1 for w, d in zip(info["is_witness"], info["dst_genes"])
            if w and int(d) in top50_full_set
        )

        obs_deg = np.bincount(oracle.obs_edges.dst, minlength=oracle.num_nodes)
        deg_thresh = float(np.median(obs_deg[oracle.cal_genes])) if len(oracle.cal_genes) > 0 else 0.0
        cal_groups, _ = make_group_ids(oracle.node_ancestry[oracle.cal_genes], obs_deg[oracle.cal_genes], deg_threshold=deg_thresh)
        cand_groups, _ = make_group_ids(oracle.node_ancestry[oracle.cand_genes], obs_deg[oracle.cand_genes], deg_threshold=deg_thresh)
        cal_logits, _ = predict_logits(scorer, oracle.node_features, oracle.node_type, oracle.obs_edges, oracle.cal_genes, device)
        cand_logits, _ = predict_logits(scorer, oracle.node_features, oracle.node_type, oracle.obs_edges, oracle.cand_genes, device)
        cp.update_density_ratio_weights(
            cal_logits, cal_groups, cand_logits, cand_groups,
            round_idx=t,
            cal_degrees=obs_deg[oracle.cal_genes],
            cand_degrees=obs_deg[oracle.cand_genes],
        )
        snap = cp.calibrate_and_evaluate(
            cal_logits, oracle.label_2609[oracle.cal_genes], cal_groups,
            cand_logits, y_2612, cand_groups,
            round_idx=t, group_names=strata_names, cand_shift_weights=None,
        )
        log_r(t, snap, cand_logits, surr_corr=surr_corr)

        if trace is not None:
            trace["rounds"].append({
                "round": t,
                "cal_logits": [round(float(x), 5) for x in cal_logits],
                "cand_logits": [round(float(x), 5) for x in cand_logits],
                "cal_groups": cal_groups.astype(int).tolist(),
                "cand_groups": cand_groups.astype(int).tolist(),
                "cal_degrees": obs_deg[oracle.cal_genes].astype(int).tolist(),
                "cand_degrees": obs_deg[oracle.cand_genes].astype(int).tolist(),
                "cal_weights": [round(float(x), 6) for x in cp.cal_weights],
                "queried_dst_genes": [int(x) for x in info["dst_genes"]],
                "pi_sel": [round(float(x), 6) for x in pi_sel],
            })

    # Multi-edge clearing summary per touched gene
    hc_vals = list(gene_hit_counts.values())
    b_touched = [
        cnt for g, cnt in gene_hit_counts.items()
        if g in gene_to_pos and 35 <= int(init_ranks[gene_to_pos[g]]) <= 65
    ]
    multi_edge_summary = {
        "touched_genes": len(hc_vals),
        "genes_1_edge": int(sum(1 for c in hc_vals if c == 1)),
        "genes_2_edges": int(sum(1 for c in hc_vals if c == 2)),
        "genes_3plus_edges": int(sum(1 for c in hc_vals if c >= 3)),
        "mean_edges_per_touched_gene": round(float(np.mean(hc_vals)), 3) if hc_vals else 0.0,
        "mean_u_deg_queried": round(float(np.mean(u_deg_queried_list)), 3) if u_deg_queried_list else 0.0,
        "boundary_35_65_touched": len(b_touched),
        "boundary_35_65_multi_edge_frac": round(float(np.mean([c >= 2 for c in b_touched])), 4) if b_touched else 0.0,
    }

    j_curve = [x["top50_jaccard"] for x in logs]
    kt_curve = [x["top50_kendall_tau"] for x in logs]
    p50_curve = [x["precision_at_50_2612"] for x in logs]
    ndcg_curve = [x["ndcg_at_50_2612"] for x in logs]
    cov_curve = [x["empirical_coverage"] for x in logs]
    ep = {
        "policy": policy_name,
        "rounds": logs,
        "tau_audit": tau_audit,
        "rank_hist_cur": rank_hist_cur,
        "rank_hist_full": rank_hist_full,
        "queries_by_tissue": q_by_tissue,
        "mean_p_nn_queried": round(float(np.mean(pnn_queried_list)), 4) if pnn_queried_list else None,
        "mean_abs_true_shift_queried": round(float(np.mean(abs_shift_queried_list)), 4) if abs_shift_queried_list else 0.0,
        "multi_edge_summary": multi_edge_summary,
        "aussc_jaccard50": round(float(np.mean(j_curve)), 4),
        "aussc_kendall50": round(float(np.mean(kt_curve)), 4),
        "aussc_precision50_2612": round(float(np.mean(p50_curve)), 4),
        "aussc_ndcg50_2612": round(float(np.mean(ndcg_curve)), 4),
        "final_jaccard50": j_curve[-1],
        "final_kendall50": kt_curve[-1],
        "final_precision50_2612": p50_curve[-1],
        "final_ndcg50_2612": ndcg_curve[-1],
        "final_new_2612_hits_at_50": logs[-1]["new_2612_hits_at_50"],
        "final_clinical_hits_at_50": logs[-1]["clinical_hits_at_50"],
        "final_witness_precision": logs[-1]["witness_precision"],
        "final_top50_witness_precision": logs[-1]["top50_witness_precision"],
        "final_witness_recall": logs[-1]["witness_recall"],
        "min_coverage": round(float(min(cov_curve)), 4),
        "mean_coverage": round(float(np.mean(cov_curve)), 4),
        "mean_worst_stratum_under_coverage": round(float(np.mean([x["worst_stratum_under_coverage"] for x in logs])), 4),
        "final_group_coverages": logs[-1]["group_coverages"],
    }
    return ep, trace


def _run_surgical_seed(
    seed: int,
    device: torch.device,
    shared_data: dict,
    worker_cfg: dict,
) -> dict:
    """Execute one surgical G2/G3 seed on ``device`` with isolated RNG state."""
    ts = time.perf_counter()
    seed_worker_rng(seed, device)

    disease = worker_cfg["disease"]
    cfg = worker_cfg["cfg"]
    esm2_pca_dim = worker_cfg["esm2_pca_dim"]
    beta_nll = worker_cfg["beta_nll"]
    diversity_rho = worker_cfg["diversity_rho"]
    loto_epochs = worker_cfg["loto_epochs"]

    esm2_map = shared_data["esm2_map"]
    pkg_c = shared_data["pkg_c"]
    gtex_c = shared_data["gtex_c"]

    oracle = make_oracle(disease, seed, esm2_map, esm2_pca_dim, pkg_c, gtex_c)
    ego_0 = make_ego_cache(oracle, cfg)

    scorer = ChannelDecoupledSignedHGT(
        in_dim=oracle.feature_dim, hidden_dim=cfg["base_scorer"]["hidden_dim"],
        num_heads=cfg["base_scorer"]["num_heads"], num_rel_types=4,
        causal_rel_types=CAUSAL_REL_TYPES, dropout=cfg["base_scorer"]["dropout"],
    )
    tr_fit, tr_val_select, tr_temp_cal = split_train_genes_three_way(
        oracle.train_genes, seed=seed, tr_fit=oracle.tr_fit, tr_val=oracle.tr_val
    )
    assert_disjoint_splits(
        train_fit=tr_fit, val_select=tr_val_select, temp_cal=tr_temp_cal
    )
    verify_oracle_integrity(
        oracle, train_fit_genes=oracle.tr_fit, val_genes=oracle.tr_val, context=f"run_g2_g3_surgical:worker:{disease}:seed={seed}"
    )
    scorer, sm = train_base_scorer(
        scorer, oracle.node_features, oracle.node_type, oracle.obs_edges_0,
        tr_fit, tr_val_select, oracle.label_2609, cfg["base_scorer"], device,
    )
    # Fix 1 (G3): post-hoc temperature scaling T_scorer strictly on disjoint tr_temp_cal NLL
    t_scorer, t_scorer_info = fit_scorer_temperature(scorer, oracle, tr_temp_cal, device)

    ref_edges = oracle.get_full_reference_edges()
    cand_logits_full, _ = predict_logits(scorer, oracle.node_features, oracle.node_type, ref_edges, oracle.cand_genes, device)
    cand_logits_0, _ = predict_logits(scorer, oracle.node_features, oracle.node_type, oracle.obs_edges_0, oracle.cand_genes, device)
    j50_0 = jaccard_topk(cand_logits_0, cand_logits_full, 50)

    allowed = oracle.tr_fit
    forbidden_genes = np.concatenate([oracle.cal_genes, oracle.cand_genes])
    tr_data, va_data = build_masked_edge_replay_data(
        oracle.obs_edges_0, ego_0, scorer, allowed,
        tissue_range=(oracle.tissue_offset, oracle.tissue_offset + len(oracle.obs_tissues)),
        node_ancestry=oracle.node_ancestry, device=device, seed=seed, max_pos_edges=4000, neg_null_ratio=0.30,
        forbidden_genes=forbidden_genes,
    )
    # Step 2 (G2): Leave-One-Observed-Tissue-Out temperature T_out strictly inside G_0
    t_out_loto, loto_audit = fit_loto_outcome_temp(
        oracle, ego_0, allowed, cfg["world_model"], device, seed=seed, loto_epochs=loto_epochs,
        forbidden_genes=forbidden_genes,
    )
    # Main M=5 beta-NLL probabilistic ensemble (identical setup to v4!)
    ens_wm = CEFWProbabilisticEnsemble(ego_dim=ego_0.ego_dim, num_members=5, embed_dim=64, hidden_dim=128, num_rel_types=4)
    ens_wm, ens_val = train_cefw_ensemble(ens_wm, tr_data, va_data, cfg["world_model"], device, base_seed=seed, beta_nll=beta_nll)

    # Step 1a: Read-only per-study calibration audit on full U_0 + obs val_data
    u0_audit = audit_u0_per_study(ens_wm, ego_0, oracle, scorer, va_data, t_out_loto, device)

    if disease == "ad":
        pol_specs = {
            "entropy": {"kind": "entropy"},
            "ecsc_raw_taucal": {"kind": "ecsc", "include_margin": False, "use_tau_cal": True, "outcome_temp": 1.0, "diversity_rho": diversity_rho},
            "ecsc_raw_notau": {"kind": "ecsc", "include_margin": False, "use_tau_cal": False, "outcome_temp": 1.0, "diversity_rho": diversity_rho},
            "ecsc_Tout_taucal": {"kind": "ecsc", "include_margin": False, "use_tau_cal": True, "outcome_temp": t_out_loto, "diversity_rho": diversity_rho},
            "ecsc_Tout_notau": {"kind": "ecsc", "include_margin": False, "use_tau_cal": False, "outcome_temp": t_out_loto, "diversity_rho": diversity_rho},
            "ecsc_pflat_taucal": {"kind": "ecsc", "include_margin": False, "use_tau_cal": True, "outcome_temp": 1.0, "uniform_nonnull": True, "diversity_rho": diversity_rho},
            "ecsc_remvar_taucal": {"kind": "ecsc", "include_margin": False, "use_tau_cal": True, "outcome_temp": 1.0, "use_rem_var_only": True, "diversity_rho": diversity_rho},
            "ecsc_Tout_remvar_taucal": {"kind": "ecsc", "include_margin": False, "use_tau_cal": True, "outcome_temp": t_out_loto, "use_rem_var_only": True, "diversity_rho": diversity_rho},
            "ecsc_Tout_remvar_notau": {"kind": "ecsc", "include_margin": False, "use_tau_cal": False, "outcome_temp": t_out_loto, "use_rem_var_only": True, "diversity_rho": diversity_rho},
        }
        trace_pols = {"entropy", "ecsc_raw_taucal", "ecsc_Tout_taucal", "ecsc_Tout_remvar_taucal"}
    else:
        pol_specs = {
            "entropy": {"kind": "entropy"},
            "ecsc_raw_taucal": {"kind": "ecsc", "include_margin": False, "use_tau_cal": True, "outcome_temp": 1.0, "diversity_rho": diversity_rho},
            "ecsc_Tout_taucal": {"kind": "ecsc", "include_margin": False, "use_tau_cal": True, "outcome_temp": t_out_loto, "diversity_rho": diversity_rho},
            "ecsc_pflat_taucal": {"kind": "ecsc", "include_margin": False, "use_tau_cal": True, "outcome_temp": 1.0, "uniform_nonnull": True, "diversity_rho": diversity_rho},
            "ecsc_remvar_taucal": {"kind": "ecsc", "include_margin": False, "use_tau_cal": True, "outcome_temp": 1.0, "use_rem_var_only": True, "diversity_rho": diversity_rho},
            "ecsc_Tout_remvar_taucal": {"kind": "ecsc", "include_margin": False, "use_tau_cal": True, "outcome_temp": t_out_loto, "use_rem_var_only": True, "diversity_rho": diversity_rho},
        }
        trace_pols = {"entropy", "ecsc_raw_taucal", "ecsc_Tout_taucal", "ecsc_Tout_remvar_taucal"}

    pol_res, traces = {}, {}
    for pn, pcfg in pol_specs.items():
        ep, tr = run_surgical_episode(
            pn, pcfg, oracle, scorer, ens_wm,
            delta_res_std=max(ens_val["delta_res_std"], 0.15),
            cand_logits_full=cand_logits_full, cfg=cfg, disease=disease,
            device=device, seed=seed, t_scorer=t_scorer,
            save_trace=(pn in trace_pols),
        )
        pol_res[pn] = ep
        if tr is not None:
            traces[pn] = tr

    summary_line = (
        f"s={seed:4d} {time.perf_counter()-ts:.1f}s dev={device}] "
        f"valAUC={sm['val_auroc']:.3f} T_sc={t_scorer:.3f} T_out={t_out_loto:.3f} "
        f"u0_ECE(raw/cal/anc0)={u0_audit['u0_all_raw']['ece_nn']:.3f}/{u0_audit['u0_all_Tout']['ece_nn']:.3f}/{u0_audit['u0_all_diag_anc0_raw']['ece_nn']:.3f} | "
        f"ent={pol_res['entropy']['aussc_jaccard50']:.3f} raw={pol_res['ecsc_raw_taucal']['aussc_jaccard50']:.3f} "
        f"Tout={pol_res['ecsc_Tout_taucal']['aussc_jaccard50']:.3f} remV={pol_res['ecsc_remvar_taucal']['aussc_jaccard50']:.3f} "
        f"T+rV={pol_res['ecsc_Tout_remvar_taucal']['aussc_jaccard50']:.3f} pF={pol_res['ecsc_pflat_taucal']['aussc_jaccard50']:.3f}"
    )
    return {
        "seed": seed,
        "summary_line": summary_line,
        "seed_result": {
            "scorer_metrics": sm,
            "t_scorer_info": t_scorer_info,
            "j50_0": round(float(j50_0), 4),
            "ens_val": ens_val,
            "loto_audit": loto_audit,
            "u0_audit": u0_audit,
            "policies": pol_res,
            "conformal_traces": traces,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--disease", choices=["ad", "t2d"], required=True)
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--out-name", required=True)
    ap.add_argument("--beta-nll", type=float, default=0.3)
    ap.add_argument("--diversity-rho", type=float, default=0.5)
    ap.add_argument("--esm2-pca-dim", type=int, default=0)
    ap.add_argument("--loto-num-members", type=int, default=5)
    ap.add_argument("--loto-epochs", type=int, default=60)
    ap.add_argument("--loto-nll-weighting", choices=["unweighted", "matched"], default="unweighted")
    ap.add_argument("--loto-class-prior-bias", action="store_true")
    add_num_gpus_arg(ap)
    args = ap.parse_args()

    cfg = yaml.safe_load((ROOT / "cefw_act/configs/proxy_replay.yaml").read_text())
    esm2_map = load_esm2_lookup(os.environ["CEFW_ESM2_DIR"]) if args.esm2_pca_dim > 0 else None
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    disease = args.disease
    devices = resolve_worker_devices(len(seeds), num_gpus=args.num_gpus)

    print(f"\n=== [SURGICAL G2/G3] disease={disease.upper()} seeds={seeds} {format_device_banner(devices)} ===", flush=True)
    t0 = time.perf_counter()

    seed_all(seeds[0])
    base_o = make_oracle(disease, seeds[0], esm2_map, args.esm2_pca_dim, None, None)
    pkg_c = base_o.primekg_meta
    gtex_c = base_o.gtex_cache
    ov_c = base_o.overlay_cache

    per_seed = {}
    for si, seed in enumerate(seeds):
        ts = time.perf_counter()
        seed_all(seed)
        oracle = base_o if seed == seeds[0] else make_oracle(disease, seed, esm2_map, args.esm2_pca_dim, pkg_c, gtex_c)
        ego_0 = make_ego_cache(oracle, cfg)

        scorer = ChannelDecoupledSignedHGT(
            in_dim=oracle.feature_dim, hidden_dim=cfg["base_scorer"]["hidden_dim"],
            num_heads=cfg["base_scorer"]["num_heads"], num_rel_types=4,
            causal_rel_types=CAUSAL_REL_TYPES, dropout=cfg["base_scorer"]["dropout"],
        )
        tr_fit, tr_val_select, tr_temp_cal = split_train_genes_three_way(
            oracle.train_genes, seed=seed, tr_fit=oracle.tr_fit, tr_val=oracle.tr_val
        )
        assert_disjoint_splits(
            train_fit=tr_fit, val_select=tr_val_select, temp_cal=tr_temp_cal
        )
        verify_oracle_integrity(
            oracle, train_fit_genes=oracle.tr_fit, val_genes=oracle.tr_val, context=f"run_g2_g3_surgical:{disease}:seed={seed}"
        )
        scorer, sm = train_base_scorer(
            scorer, oracle.node_features, oracle.node_type, oracle.obs_edges_0,
            tr_fit, tr_val_select, oracle.label_2609, cfg["base_scorer"], device,
        )
        # Fix 1 (G3): post-hoc temperature scaling T_scorer strictly on disjoint tr_temp_cal NLL
        t_scorer, t_scorer_info = fit_scorer_temperature(scorer, oracle, tr_temp_cal, device)

        ref_edges = oracle.get_full_reference_edges()
        cand_logits_full, _ = predict_logits(scorer, oracle.node_features, oracle.node_type, ref_edges, oracle.cand_genes, device)
        cand_logits_0, _ = predict_logits(scorer, oracle.node_features, oracle.node_type, oracle.obs_edges_0, oracle.cand_genes, device)
        j50_0 = jaccard_topk(cand_logits_0, cand_logits_full, 50)

        allowed = oracle.tr_fit
        forbidden_genes = np.concatenate([oracle.cal_genes, oracle.cand_genes])
        obs_rels, obs_ancs = compute_observed_support(oracle.obs_edges_0, num_rel_types=4, num_ancestries=2)
        tr_data, va_sel_data, va_cal_data = build_masked_edge_replay_data(
            oracle.obs_edges_0, ego_0, scorer, allowed,
            tissue_range=(oracle.tissue_offset, oracle.tissue_offset + len(oracle.obs_tissues)),
            node_ancestry=oracle.node_ancestry, device=device, seed=seed, max_pos_edges=4000, neg_null_ratio=0.30,
            val_frac=0.15, cal_frac=0.15,
            target_rel_types=CAUSAL_REL_TYPES,
            forbidden_genes=forbidden_genes,
            return_cal_split=True,
        )
        # Step 2 (G2): Matched multi-task ensemble LOTO temperature T_out strictly inside G_0
        t_out_loto, loto_audit = fit_loto_ensemble_outcome_temp(
            oracle, ego_0, scorer, allowed, cfg["world_model"], device,
            seed=seed,
            loto_num_members=args.loto_num_members,
            loto_epochs=args.loto_epochs,
            beta_nll=args.beta_nll,
            tissue_matched_neg=True,
            nll_weighting=args.loto_nll_weighting,
            class_prior_bias=args.loto_class_prior_bias,
            include_masked16_diag=True,
        )
        # Main M=5 beta-NLL probabilistic ensemble (identical setup to v4!)
        ens_wm = CEFWProbabilisticEnsemble(ego_dim=ego_0.ego_dim, num_members=5, embed_dim=64, hidden_dim=128, num_rel_types=4)
        ens_wm, ens_val = train_cefw_ensemble(
            ens_wm, tr_data, va_sel_data, cfg["world_model"], device,
            base_seed=seed, beta_nll=args.beta_nll, cal_data=va_cal_data,
        )

        # Step 1a: Read-only per-study calibration audit on full U_0 + obs val_cal_data
        u0_audit = audit_u0_per_study(ens_wm, ego_0, oracle, scorer, va_cal_data, t_out_loto, device)

        if disease == "ad":
            pol_specs = {
                "entropy": {"kind": "entropy"},
                "ecsc_raw_taucal": {"kind": "ecsc", "include_margin": False, "use_tau_cal": True, "outcome_temp": 1.0, "diversity_rho": args.diversity_rho},
                "ecsc_raw_notau": {"kind": "ecsc", "include_margin": False, "use_tau_cal": False, "outcome_temp": 1.0, "diversity_rho": args.diversity_rho},
                "ecsc_Tout_taucal": {"kind": "ecsc", "include_margin": False, "use_tau_cal": True, "outcome_temp": t_out_loto, "diversity_rho": args.diversity_rho},
                "ecsc_Tout_notau": {"kind": "ecsc", "include_margin": False, "use_tau_cal": False, "outcome_temp": t_out_loto, "diversity_rho": args.diversity_rho},
                "ecsc_pflat_taucal": {"kind": "ecsc", "include_margin": False, "use_tau_cal": True, "outcome_temp": 1.0, "uniform_nonnull": True, "diversity_rho": args.diversity_rho},
                "ecsc_remvar_taucal": {"kind": "ecsc", "include_margin": False, "use_tau_cal": True, "outcome_temp": 1.0, "use_rem_var_only": True, "diversity_rho": args.diversity_rho},
                "ecsc_Tout_remvar_taucal": {"kind": "ecsc", "include_margin": False, "use_tau_cal": True, "outcome_temp": t_out_loto, "use_rem_var_only": True, "diversity_rho": args.diversity_rho},
                "ecsc_Tout_remvar_notau": {"kind": "ecsc", "include_margin": False, "use_tau_cal": False, "outcome_temp": t_out_loto, "use_rem_var_only": True, "diversity_rho": args.diversity_rho},
            }
            trace_pols = {"entropy", "ecsc_raw_taucal", "ecsc_Tout_taucal", "ecsc_Tout_remvar_taucal"}
        else:
            pol_specs = {
                "entropy": {"kind": "entropy"},
                "ecsc_raw_taucal": {"kind": "ecsc", "include_margin": False, "use_tau_cal": True, "outcome_temp": 1.0, "diversity_rho": args.diversity_rho},
                "ecsc_Tout_taucal": {"kind": "ecsc", "include_margin": False, "use_tau_cal": True, "outcome_temp": t_out_loto, "diversity_rho": args.diversity_rho},
                "ecsc_pflat_taucal": {"kind": "ecsc", "include_margin": False, "use_tau_cal": True, "outcome_temp": 1.0, "uniform_nonnull": True, "diversity_rho": args.diversity_rho},
                "ecsc_remvar_taucal": {"kind": "ecsc", "include_margin": False, "use_tau_cal": True, "outcome_temp": 1.0, "use_rem_var_only": True, "diversity_rho": args.diversity_rho},
                "ecsc_Tout_remvar_taucal": {"kind": "ecsc", "include_margin": False, "use_tau_cal": True, "outcome_temp": t_out_loto, "use_rem_var_only": True, "diversity_rho": args.diversity_rho},
            }
            trace_pols = {"entropy", "ecsc_raw_taucal", "ecsc_Tout_taucal", "ecsc_Tout_remvar_taucal"}

        pol_res, traces = {}, {}
        for pn, pcfg in pol_specs.items():
            ep, tr = run_surgical_episode(
                pn, pcfg, oracle, scorer, ens_wm,
                delta_res_std=max(ens_val["delta_res_std"], 0.15),
                cand_logits_full=cand_logits_full, cfg=cfg, disease=disease,
                device=device, seed=seed, t_scorer=t_scorer,
                save_trace=(pn in trace_pols),
            )
            pol_res[pn] = ep
            if tr is not None:
                traces[pn] = tr

        print(
            f"  [{disease.upper()} {si+1}/{len(seeds)} s={seed:4d} {time.perf_counter()-ts:.1f}s] "
            f"valAUC={sm['val_auroc']:.3f} T_sc={t_scorer:.3f} T_out={t_out_loto:.3f} "
            f"u0_ECE(raw/cal/anc0)={u0_audit['u0_all_raw']['ece_nn']:.3f}/{u0_audit['u0_all_Tout']['ece_nn']:.3f}/{u0_audit['u0_all_diag_anc0_raw']['ece_nn']:.3f} | "
            f"ent={pol_res['entropy']['aussc_jaccard50']:.3f} raw={pol_res['ecsc_raw_taucal']['aussc_jaccard50']:.3f} "
            f"Tout={pol_res['ecsc_Tout_taucal']['aussc_jaccard50']:.3f} remV={pol_res['ecsc_remvar_taucal']['aussc_jaccard50']:.3f} "
            f"T+rV={pol_res['ecsc_Tout_remvar_taucal']['aussc_jaccard50']:.3f} pF={pol_res['ecsc_pflat_taucal']['aussc_jaccard50']:.3f}",
            flush=True,
        )
        per_seed[str(seed)] = {
            "split_summary": {
                "n_train_total": int(len(oracle.train_genes)),
                "n_tr_fit": int(len(tr_fit)),
                "n_tr_es": int(len(tr_es)),
                "n_tr_cal": int(len(tr_cal)),
                "n_tr_eval": int(len(tr_eval)),
            },
            "scorer_metrics": sm,
            "t_scorer_info": t_scorer_info,
            "j50_0": round(float(j50_0), 4),
            "ens_val": ens_val,
            "loto_audit": loto_audit,
            "u0_audit": u0_audit,
            "policies": pol_res,
            "conformal_traces": traces,
        }

    elapsed = time.perf_counter() - t0
    rss_gb = psutil.Process(os.getpid()).memory_info().rss / (1024 ** 3)
    telemetry = gpu_telemetry_dict(pool_res)
    out = {
        "experiment": "surgical_g2_g3",
        "disease": disease,
        "seeds": seeds,
        "beta_nll": args.beta_nll,
        "diversity_rho": args.diversity_rho,
        "loto_num_members": args.loto_num_members,
        "loto_epochs": args.loto_epochs,
        "loto_nll_weighting": args.loto_nll_weighting,
        "loto_class_prior_bias": args.loto_class_prior_bias,
        "elapsed_sec": round(elapsed, 2),
        "peak_rss_gb": round(rss_gb, 4),
        **telemetry,
        "per_seed": per_seed,
    }
    out_path = ROOT / "cefw_act/reports" / args.out_name
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out))
    print(
        f"Saved {out_path} ({out_path.stat().st_size / 1024:.1f} KB) in {elapsed:.1f}s | "
        f"VRAM={telemetry['peak_vram_gb']:.4f} GB | per_gpu={telemetry['per_gpu_peak_vram_gb']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
