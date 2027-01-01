"""Single Locked Canonical Benchmark Runner for CEFW-Act v4 (T2D and AD-NS).

Addresses all 3 camera-ready rigor traps in ONE self-contained, reproducible artifact per disease:
  Trap 1 (Single Canonical Variant):
    Runs ONE identical CEFW-Act canonical method on both T2D and AD:
      - Tissue-matched neg_null sampling in replay & LOTO (prevents van_de_Bunt_islet skew on T2D)
      - E-CSC + LOTO T_out + rem_var_only (notau, include_margin=False, rho=0.5, M=5, beta=0.3)
  Trap 2 (Zero Ex-Post alpha Tuning):
    Primary table uses STRICTLY nominal alpha=0.10 with pure TV-decay gamma=0.80.
    Compact per-round conformal traces are saved for ALL 15 seeds so the (gamma, alpha_eff)
    Coverage-Shortlist Pareto Trade-off figure is computed from the exact same locked artifact.
  Trap 3 (Zero Cross-Run Drift / Apples-to-Apples):
    ALL 6 main policies (random, entropy, bald, jepa, go_cbed, cefw_canonical) AND core ablations
    (cefw_disc_amb, cefw_ecsc_det, cefw_ecsc_nodiv, cefw_ecsc_raw_taucal) run inside the EXACT
    same RNG-seeded loop on the exact same frozen scorer and clean ego_x representation (intrinsic
    static oracle features + dynamic EgoSubgraphCache degree/tissue counts shared identically by
    CEFW-Act, det_wm, EMA-JEPA, and GO-CBED).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zlib
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import psutil
import torch
import yaml
from scipy.stats import spearmanr, ttest_rel, wilcoxon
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
    score_bald_queries,
    score_cefw_act_queries,
    score_ecsc_queries,
    score_entropy_queries,
    score_go_cbed_queries,
    score_jepa_queries,
    select_batch_greedy_diverse,
    select_batch_with_eps_floor,
)
from cefw_act.data.ego_cache import EgoSubgraphCache, compute_leak_mask_cols
from cefw_act.data.proxy_replay_v3 import load_gtex_v10_matrix
from cefw_act.data.proxy_replay_v4 import CAUSAL_REL_TYPES
from cefw_act.data.split_verifier import verify_oracle_integrity
from cefw_act.data.splits import assert_disjoint_splits, split_train_genes_three_way
from cefw_act.models.base_scorer import (
    ChannelDecoupledSignedHGT,
    compute_observed_support,
    exact_counterfactual_logit_shifts,
    partition_train_genes,
    predict_logits,
    predict_mc_dropout_probs,
    train_base_scorer,
)
from cefw_act.models.baselines_wm import (
    EMAGraphJEPA,
    VariationalEIGProxy,
    online_update_go_cbed,
    train_ema_jepa_baseline,
    train_go_cbed_proxy,
)
from cefw_act.models.calibration import compute_ece
from cefw_act.models.edit_world_model import (
    CEFWProbabilisticEnsemble,
    CEFWWorldModel,
    train_cefw_ensemble,
    train_cefw_world_model,
)
from cefw_act.models.loto_calibration import (
    fit_loto_ensemble_outcome_temp,
    mask_replay_dict,
)
from cefw_act.models.replay_dataset import build_masked_edge_replay_data
from cefw_act.multi_gpu import (
    add_num_gpus_arg,
    format_device_banner,
    gpu_telemetry_dict,
    resolve_worker_devices,
    run_multi_gpu_pool,
    seed_worker_rng,
)
from cefw_act.scripts.runner_utils import resolve_yaml_first_config
from cefw_act.reproducibility import make_policy_rng
from cefw_act.seeding import derive_seed, seed_all
from cefw_act.scripts.run_g2_g3_surgical import (
    _sigmoid_np,
    audit_u0_per_study,
    fit_scorer_temperature,
)
from cefw_act.scripts.run_v4_gates import (
    jaccard_topk,
    kendall_topk,
    make_ego_cache,
    make_oracle,
    ndcg_at_k,
    precision_at_k,
    strata_names_for,
)


def _resolve_witness_source_name(src_nid: int, oracle) -> str:
    """Resolve a query source node ID to a human-readable tissue/panel name (read-only)."""
    csa_id = getattr(oracle, "csa_panel_id", None)
    if csa_id is not None and src_nid == int(csa_id):
        return "Pan_UKBB_CSA"
    eur_id = getattr(oracle, "eur_panel_id", None)
    if eur_id is not None and src_nid == int(eur_id):
        return "Pan_UKBB_EUR"
    t_offset = getattr(oracle, "tissue_offset", None)
    all_tissues = getattr(oracle, "all_tissues", None)
    if t_offset is not None:
        t_idx = src_nid - int(t_offset)
        if all_tissues is not None and 0 <= t_idx < len(all_tissues):
            return str(all_tissues[t_idx])
        if t_idx >= 0:
            return f"tissue_{t_idx}"
    return f"node_{src_nid}"


def run_locked_episode(
    policy_name: str,
    oracle,
    scorer,
    det_wm: CEFWWorldModel,
    ens_wm: CEFWProbabilisticEnsemble,
    jepa: EMAGraphJEPA,
    go_init_state: dict,
    delta_res_std: float,
    t_out_loto: float,
    t_scorer: float,
    cand_logits_full: np.ndarray,
    cfg: dict,
    disease: str,
    device: torch.device,
    seed: int,
    zero_cols: Optional[List[int]] = None,
    diversity_rho: float = 0.5,
    primary_gamma: Optional[float] = None,
    use_mvcp: Optional[bool] = None,
    use_mondrian_tv: Optional[bool] = None,
    save_trace: bool = False,
    log_surr_corr: bool = False,
    ego_raw_0=None,
    outcome_logit_bias: Optional[Sequence[float]] = None,
    decoupled_cal: Optional[Dict[str, float]] = None,
) -> Tuple[dict, Optional[dict]]:
    oracle.reset_closed_loop()
    rng = make_policy_rng(seed, policy_name)
    t_scale = max(float(t_scorer), 1e-6)
    ego_raw = ego_raw_0.clone() if ego_raw_0 is not None else make_ego_cache(oracle, cfg)
    if zero_cols:
        ego_wm = EgoSubgraphCache(
            num_nodes=ego_raw.num_nodes,
            node_features=ego_raw.node_features,
            node_type=ego_raw.node_type,
            node_ancestry=ego_raw.node_ancestry,
            edges=oracle.obs_edges,
            num_rel_types=ego_raw.num_rel_types,
            max_neighbors_hop1=ego_raw.max_h1,
            max_neighbors_hop2=ego_raw.max_h2,
            causal_rel_types=(
                sorted(ego_raw.causal_rel_types) if ego_raw.causal_rel_types is not None else None
            ),
            device=ego_raw.device,
            allow_anc_delta=ego_raw.has_observed_anc1,
            summary_mask_feat_cols=list(zero_cols),
        )
    else:
        ego_wm = ego_raw

    go_model = VariationalEIGProxy(ego_dim=ego_wm.ego_dim, latent_dim=32, hidden_dim=96, num_rel_types=4).to(device)
    go_model.load_state_dict(go_init_state)

    alpha = float(cfg["conformal"]["alpha"])
    eff_gamma = float(cfg["conformal"]["tv_gamma"] if primary_gamma is None else primary_gamma)
    eff_use_mvcp = bool(cfg["conformal"].get("use_mvcp", False) if use_mvcp is None else use_mvcp)
    eff_use_mondrian_tv = bool(cfg["conformal"].get("use_mondrian_tv", True) if use_mondrian_tv is None else use_mondrian_tv)
    eff_adaptive_dr = bool(cfg["conformal"].get("adaptive_density_ratio", False))
    eff_pac_delta = cfg["conformal"].get("pac_delta", None)
    cp = ConformalShortlistTracker(
        alpha=alpha, eps_min=cfg["conformal"]["eps_min"], tv_gamma=eff_gamma,
        use_mvcp=eff_use_mvcp, mvcp_eta=cfg["conformal"]["mvcp_eta"], use_mondrian_tv=eff_use_mondrian_tv,
        adaptive_density_ratio=eff_adaptive_dr, pac_delta=eff_pac_delta,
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
    tot_wit = int(oracle._oracle_is_witness.sum())
    top50_full_set = set(oracle.cand_genes[np.argsort(-cand_logits_full)[:stab_k]].tolist())
    cand_gene_to_pos = {int(g): i for i, g in enumerate(oracle.cand_genes)}
    oracle_gene_ids = getattr(oracle, "gene_ids", None)
    oracle_gene_symbols = getattr(oracle, "gene_symbols", None)

    y_2612 = oracle.true_label[oracle.cand_genes]
    s_2612 = oracle.score_2612[oracle.cand_genes]
    new_m = oracle.is_new_2612[oracle.cand_genes]
    clin_m = oracle.has_clinical_2612[oracle.cand_genes]

    n_cal = len(oracle.cal_genes)
    cal_and_cand_genes = np.concatenate([oracle.cal_genes, oracle.cand_genes])
    all_logits, _ = predict_logits(scorer, oracle.node_features, oracle.node_type, oracle.obs_edges, cal_and_cand_genes, device)
    cal_logits = all_logits[:n_cal]
    cand_logits = all_logits[n_cal:]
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
            "tv_gamma": round(float(eff_gamma), 5),
            "cal_gene_ids": oracle.cal_genes.astype(int).tolist(),
            "cal_y": oracle.label_2609[oracle.cal_genes].astype(int).tolist(),
            "cand_y": y_2612.astype(int).tolist(),
            "cal_groups": cal_groups.astype(int).tolist(),
            "cand_groups": cand_groups.astype(int).tolist(),
            "rounds": [{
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
            }],
        }

    cum_q, cum_nn, cum_wit, cum_t50_wit = 0, 0, 0, 0
    logs = []

    def log_r(r_i: int, snap_cur, cl: np.ndarray, surr_corr=None, flipped_top50_witnesses=None):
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
            "tv_coverage": snap_cur.tv_coverage,
            "worst_group_gap": snap_cur.worst_group_gap,
            "group_coverages": snap_cur.group_coverages,
            "shortlist_size": snap_cur.shortlist_size,
            "surrogate_shift_corr": surr_corr,
            "flipped_top50_witnesses": list(flipped_top50_witnesses) if flipped_top50_witnesses is not None else [],
        })

    log_r(0, snap, cand_logits)

    for t in range(1, rounds + 1):
        queries = oracle.get_unmeasured_queries()
        if len(queries) == 0:
            break
        prev_order = np.argsort(-cand_logits)
        top_k_mask = np.zeros(len(cand_logits), dtype=bool)
        top_k_mask[prev_order[: min(int(cfg["conformal"]["top_k_pool"]), len(cand_logits))]] = True

        if policy_name == "random":
            sc = np.zeros(len(queries), dtype=np.float32)
            local_sel = rng.choice(len(queries), size=min(batch_size, len(queries)), replace=False)
            pi_sel = np.full(len(local_sel), 1.0 / len(queries), dtype=np.float64)
        elif policy_name == "entropy":
            sc = score_entropy_queries(queries, oracle.cand_genes, cand_logits / t_scale)
            local_sel, pi_sel = select_batch_with_eps_floor(sc, batch_size, eps_g, temp, rng)
        elif policy_name == "bald":
            mc_p = predict_mc_dropout_probs(
                scorer, oracle.node_features, oracle.node_type, oracle.obs_edges, oracle.cand_genes,
                device, mc_samples=8, seed=derive_seed(seed, policy_name, t), temperature=t_scale,
            )
            sc = score_bald_queries(queries, oracle.cand_genes, mc_p)
            local_sel, pi_sel = select_batch_with_eps_floor(sc, batch_size, eps_g, temp, rng)
        elif policy_name == "jepa":
            sc = score_jepa_queries(jepa, ego_wm, queries, device)
            local_sel, pi_sel = select_batch_with_eps_floor(sc, batch_size, eps_g, temp, rng)
        elif policy_name == "go_cbed":
            sc, _ = score_go_cbed_queries(go_model, ego_wm, queries, device)
            local_sel, pi_sel = select_batch_with_eps_floor(sc, batch_size, eps_g, temp, rng)
        elif policy_name == "cefw_disc_amb":
            sc, _ = score_cefw_act_queries(
                det_wm, ego_wm, queries, oracle.cand_genes, cand_logits,
                snap.q_per_node, top_k_mask, delta_res_std=delta_res_std, device=device,
            )
            local_sel, pi_sel = select_batch_with_eps_floor(sc, batch_size, eps_g, temp, rng)
        elif policy_name == "cefw_ecsc_det":
            sc, _ = score_ecsc_queries(
                det_wm, ego_wm, queries, oracle.cand_genes, cand_logits,
                snap.q_per_node, stability_top_k=stab_k, device=device, fallback_sigma=delta_res_std,
                include_margin=False, use_tau_cal=False, use_rem_var_only=True, outcome_temp=t_out_loto,
                tau_seed=derive_seed(seed, policy_name, t),
                outcome_logit_bias=outcome_logit_bias,
                decoupled_cal=decoupled_cal,
            )
            local_sel, pi_sel = select_batch_greedy_diverse(
                sc, queries.dst, batch_size, eps_g, temp, rng, diversity_rho=diversity_rho
            )
        elif policy_name == "cefw_ecsc_nodiv":
            sc, _ = score_ecsc_queries(
                ens_wm, ego_wm, queries, oracle.cand_genes, cand_logits,
                snap.q_per_node, stability_top_k=stab_k, device=device, fallback_sigma=delta_res_std,
                include_margin=False, use_tau_cal=False, use_rem_var_only=True, outcome_temp=t_out_loto,
                tau_seed=derive_seed(seed, policy_name, t),
                outcome_logit_bias=outcome_logit_bias,
                decoupled_cal=decoupled_cal,
            )
            local_sel, pi_sel = select_batch_with_eps_floor(sc, batch_size, eps_g, temp, rng)
        elif policy_name == "cefw_ecsc_raw_taucal":
            sc, _ = score_ecsc_queries(
                ens_wm, ego_wm, queries, oracle.cand_genes, cand_logits,
                snap.q_per_node, stability_top_k=stab_k, device=device, fallback_sigma=delta_res_std,
                include_margin=False, use_tau_cal=True, use_rem_var_only=False, outcome_temp=1.0,
                tau_seed=derive_seed(seed, policy_name, t),
            )
            local_sel, pi_sel = select_batch_greedy_diverse(
                sc, queries.dst, batch_size, eps_g, temp, rng, diversity_rho=diversity_rho
            )
        elif policy_name == "cefw_canonical":
            # SINGLE UNIFIED CANONICAL VARIANT across BOTH T2D and AD:
            # M=5 beta-NLL + E-CSC (conformal margin + unsigned_cross_gain + exp_shift_weight
            # + shortlist_agree_weight + tau_cal) + decoupled median LOTO cal
            canon_use_tau_cal = bool(cfg["acquisition"].get("canonical_use_tau_cal", False))
            canon_include_margin = bool(cfg["acquisition"].get("canonical_include_margin", True))
            canon_unsigned_cross_gain = bool(cfg["acquisition"].get("canonical_unsigned_cross_gain", False))
            canon_topk_var_reduction = bool(cfg["acquisition"].get("canonical_topk_var_reduction", False))
            canon_lucb_balance = bool(cfg["acquisition"].get("canonical_lucb_balance", False))
            canon_exp_shift_weight = float(cfg["acquisition"].get("canonical_exp_shift_weight", 0.0))
            canon_post_discrepancy_weight = float(
                cfg["acquisition"].get("canonical_post_discrepancy_weight", 0.0)
            )
            canon_shortlist_agree_weight = float(
                cfg["acquisition"].get("canonical_shortlist_agree_weight", 0.0)
            )
            canon_shortlist_agree_misclass_focus = bool(
                cfg["acquisition"].get("canonical_shortlist_agree_misclass_focus", False)
            )
            canon_shortlist_agree_only = bool(
                cfg["acquisition"].get("canonical_shortlist_agree_only", False)
            )
            canon_shortlist_agree_post_tau = bool(
                cfg["acquisition"].get("canonical_shortlist_agree_post_tau", False)
            )
            canon_shortlist_agree_post_tau_alpha = float(
                cfg["acquisition"].get("canonical_shortlist_agree_post_tau_alpha", 0.5)
            )
            canon_error_directed_weight = float(
                cfg["acquisition"].get("canonical_error_directed_weight", 0.0)
            )
            raw_canon_temp = cfg["acquisition"].get("canonical_temperature")
            canon_temp = temp if raw_canon_temp is None else float(raw_canon_temp)
            raw_canon_div_rho = cfg["acquisition"].get("canonical_diversity_rho")
            canon_div_rho = diversity_rho if raw_canon_div_rho is None else float(raw_canon_div_rho)
            sc, ecsc_diag = score_ecsc_queries(
                ens_wm, ego_wm, queries, oracle.cand_genes, cand_logits,
                snap.q_per_node, stability_top_k=stab_k, device=device, fallback_sigma=delta_res_std,
                include_margin=canon_include_margin, use_tau_cal=canon_use_tau_cal,
                use_rem_var_only=True, outcome_temp=t_out_loto,
                tau_seed=derive_seed(seed, policy_name, t),
                outcome_logit_bias=outcome_logit_bias,
                unsigned_cross_gain=canon_unsigned_cross_gain,
                topk_var_reduction=canon_topk_var_reduction,
                decoupled_cal=decoupled_cal,
                exp_shift_weight=canon_exp_shift_weight,
                post_discrepancy_weight=canon_post_discrepancy_weight,
                shortlist_agree_weight=canon_shortlist_agree_weight,
                error_directed_weight=canon_error_directed_weight,
                shortlist_agree_misclass_focus=canon_shortlist_agree_misclass_focus,
                shortlist_agree_only=canon_shortlist_agree_only,
                shortlist_agree_post_tau=canon_shortlist_agree_post_tau,
                shortlist_agree_post_tau_alpha=canon_shortlist_agree_post_tau_alpha,
            )
            above_tau_mask = None
            if canon_lucb_balance and len(cand_logits) > 0:
                tau_k_cur = float(ecsc_diag["tau_k_0"])
                gene_to_logit = {int(g): float(l) for g, l in zip(oracle.cand_genes, cand_logits)}
                above_tau_mask = np.array(
                    [gene_to_logit.get(int(d), -np.inf) >= tau_k_cur for d in queries.dst],
                    dtype=bool,
                )
            local_sel, pi_sel = select_batch_greedy_diverse(
                sc, queries.dst, batch_size, eps_g, canon_temp, rng, diversity_rho=canon_div_rho,
                lucb_boundary_balance=canon_lucb_balance,
                above_tau_mask=above_tau_mask,
            )
        else:
            raise ValueError(f"Unknown policy: {policy_name}")

        surr_corr = None
        if log_surr_corr:
            sel_scores = sc[local_sel]
            extra_sel = [
                (int(queries.src[i]), int(queries.rel_type[i]), int(queries.ancestry[i]),
                 float(oracle._oracle_outcome[queries.query_id[i]]), float(oracle._oracle_beta[queries.query_id[i]]))
                if oracle._oracle_outcome[queries.query_id[i]] != 0 else None
                for i in local_sel
            ]
            # True shift evaluated on UNMASKED frozen scorer (ego_raw)
            true_shifts = exact_counterfactual_logit_shifts(
                scorer, ego_raw, queries.dst[local_sel].tolist(), extra_edges=extra_sel, device=device, batch_size=64
            )
            if np.std(sel_scores) > 1e-8 and np.std(np.abs(true_shifts)) > 1e-8:
                sr = spearmanr(sel_scores, np.abs(true_shifts)).statistic
                surr_corr = round(0.0 if np.isnan(sr) else float(sr), 4)

        pre_xv = ego_wm.get_ego_summaries(queries.dst[local_sel].tolist()) if policy_name == "go_cbed" else None
        pre_xu = ego_wm.get_ego_summaries(queries.src[local_sel].tolist()) if policy_name == "go_cbed" else None

        sel_qids = queries.query_id[local_sel]
        sel_srcs = queries.src[local_sel]
        sel_ancs = queries.ancestry[local_sel]
        prev_cand_logits = cand_logits
        new_edges, info = oracle.query(sel_qids)
        ego_wm.add_edges(new_edges)
        cum_q += info["num_queried"]
        cum_nn += info["num_revealed_non_null"]
        cum_wit += info["num_flip_witnesses"]
        cum_t50_wit += sum(
            1 for w, d in zip(info["is_witness"], info["dst_genes"])
            if w and int(d) in top50_full_set
        )
        if policy_name == "go_cbed":
            post_xv = ego_wm.get_ego_summaries(queries.dst[local_sel].tolist())
            online_update_go_cbed(
                go_model, pre_xv, pre_xu,
                queries.rel_type[local_sel], queries.ancestry[local_sel], info["outcomes"],
                steps=8, device=device, post_xv=post_xv,
            )

        obs_deg = np.bincount(oracle.obs_edges.dst, minlength=oracle.num_nodes)
        deg_thresh = float(np.median(obs_deg[oracle.cal_genes])) if len(oracle.cal_genes) > 0 else 0.0
        cal_groups, _ = make_group_ids(oracle.node_ancestry[oracle.cal_genes], obs_deg[oracle.cal_genes], deg_threshold=deg_thresh)
        cand_groups, _ = make_group_ids(oracle.node_ancestry[oracle.cand_genes], obs_deg[oracle.cand_genes], deg_threshold=deg_thresh)
        all_logits, _ = predict_logits(scorer, oracle.node_features, oracle.node_type, oracle.obs_edges, cal_and_cand_genes, device)
        cal_logits = all_logits[:n_cal]
        cand_logits = all_logits[n_cal:]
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
        round_flipped_t50: List[dict] = []
        t50_wit_indices = [
            k for k, (w, d) in enumerate(zip(info["is_witness"], info["dst_genes"]))
            if bool(w) and int(d) in top50_full_set
        ]
        if t50_wit_indices:
            prev_ranks = np.empty(len(prev_cand_logits), dtype=np.int64)
            prev_ranks[prev_order] = np.arange(1, len(prev_cand_logits) + 1)
            curr_order = np.argsort(-cand_logits)
            curr_ranks = np.empty(len(cand_logits), dtype=np.int64)
            curr_ranks[curr_order] = np.arange(1, len(cand_logits) + 1)
            for k in t50_wit_indices:
                dst_gid = int(info["dst_genes"][k])
                cpos = cand_gene_to_pos.get(dst_gid)
                gene_id_val = (
                    str(oracle_gene_ids[dst_gid])
                    if (oracle_gene_ids is not None and 0 <= dst_gid < len(oracle_gene_ids))
                    else str(dst_gid)
                )
                gene_name_val = (
                    str(oracle_gene_symbols[dst_gid])
                    if (oracle_gene_symbols is not None and 0 <= dst_gid < len(oracle_gene_symbols))
                    else None
                )
                s_before = round(float(prev_cand_logits[cpos]), 5) if cpos is not None else None
                s_after = round(float(cand_logits[cpos]), 5) if cpos is not None else None
                d_score = (
                    round(float(cand_logits[cpos] - prev_cand_logits[cpos]), 5)
                    if cpos is not None
                    else None
                )
                round_flipped_t50.append({
                    "gene_idx": dst_gid,
                    "gene_id": gene_id_val,
                    "gene_name": gene_name_val,
                    "round": int(t),
                    "acquired_tissue": _resolve_witness_source_name(int(sel_srcs[k]), oracle),
                    "acquired_ancestry": int(sel_ancs[k]),
                    "rank_before": int(prev_ranks[cpos]) if cpos is not None else None,
                    "rank_after": int(curr_ranks[cpos]) if cpos is not None else None,
                    "score_before": s_before,
                    "score_after": s_after,
                    "delta_score": d_score,
                })
        log_r(t, snap, cand_logits, surr_corr=surr_corr, flipped_top50_witnesses=round_flipped_t50)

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

    j_curve = [x["top50_jaccard"] for x in logs]
    kt_curve = [x["top50_kendall_tau"] for x in logs]
    p50_curve = [x["precision_at_50_2612"] for x in logs]
    ndcg_curve = [x["ndcg_at_50_2612"] for x in logs]
    cov_curve = [x["empirical_coverage"] for x in logs]
    ep = {
        "policy": policy_name,
        "rounds": logs,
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
        "max_coverage": round(float(max(cov_curve)), 4),
        "mean_coverage": round(float(np.mean(cov_curve)), 4),
        "final_coverage": cov_curve[-1],
        "mean_under_coverage": round(float(np.mean([x["under_coverage"] for x in logs])), 4),
        "mean_worst_stratum_under_coverage": round(float(np.mean([x["worst_stratum_under_coverage"] for x in logs])), 4),
        "final_group_coverages": logs[-1]["group_coverages"],
        "mean_shortlist_size": round(float(np.mean([x["shortlist_size"] for x in logs])), 2),
        "min_naive_coverage": round(float(min(x["naive_coverage"] for x in logs)), 4),
    }
    return ep, trace


def resolve_canonical_config(cfg: dict, args: argparse.Namespace) -> Tuple[dict, dict]:
    """Resolve effective canonical parameters from YAML config with explicit CLI overrides."""
    eff, overrides = resolve_yaml_first_config(
        cfg,
        args,
        specs=[
            ("tv_gamma", ("conformal", "tv_gamma"), 0.80, float, "primary_gamma"),
            ("use_mvcp", ("conformal", "use_mvcp"), False, bool, "use_mvcp"),
            ("use_mondrian_tv", ("conformal", "use_mondrian_tv"), True, bool, "use_mondrian_tv"),
            ("loto_epochs", ("world_model", "loto_epochs"), 35, int, "loto_epochs"),
            ("loto_class_prior_bias", ("world_model", "loto_class_prior_bias"), True, bool, "loto_class_prior_bias"),
            ("go_lr", ("go_cbed_baseline", "lr"), 0.003, float, "go_lr"),
            ("go_epochs", ("go_cbed_baseline", "epochs"), 30, int, "go_epochs"),
            ("go_beta_kl", ("go_cbed_baseline", "beta_kl"), 0.05, float, "go_beta_kl"),
        ],
    )
    if bool(getattr(args, "disable_causal_caps", False)):
        bs = cfg.setdefault("base_scorer", {})
        bs["structural_gbdt_causal_residual_cap"] = 0.0
        bs["sign_mlp_causal_logit_cap"] = 0.0
        overrides["disable_causal_caps"] = True
        overrides["structural_gbdt_causal_residual_cap"] = 0.0
        overrides["sign_mlp_causal_logit_cap"] = 0.0
    return eff, overrides


def summarize_canonical_run(
    per_seed: Dict[str, dict],
    policies: Sequence[str],
    elapsed_sec: float,
) -> dict:
    """Aggregate per-seed metrics, 6-policy statistics, paired CEFW-Entropy tests, and timings."""
    seed_results = list(per_seed.values())

    j50_0_vals = [float(sr["j50_0"]) for sr in seed_results if "j50_0" in sr]
    round0_mean = round(float(np.mean(j50_0_vals)), 4) if j50_0_vals else 0.0
    round0_std = round(float(np.std(j50_0_vals)), 4) if j50_0_vals else 0.0

    ens_rmses: List[float] = []
    ens_stds: List[float] = []
    ens_nrmses: List[float] = []
    ens_r10s: List[float] = []
    jepa_r10s: List[float] = []
    for sr in seed_results:
        wm_audit = sr.get("wm_audit", {})
        ens_v = wm_audit.get("ens_val", {})
        jepa_v = wm_audit.get("jepa_val", {})
        if "delta_rmse" in ens_v:
            rmse_val = float(ens_v["delta_rmse"])
            ens_rmses.append(rmse_val)
            if "delta_true_std" in ens_v:
                std_val = float(ens_v["delta_true_std"])
                ens_stds.append(std_val)
                if "delta_nrmse" in ens_v:
                    ens_nrmses.append(float(ens_v["delta_nrmse"]))
                else:
                    ens_nrmses.append(float(rmse_val / max(std_val, 1e-8)))
        if "recall_at_10" in ens_v:
            ens_r10s.append(float(ens_v["recall_at_10"]))
        if "recall_at_10" in jepa_v:
            jepa_r10s.append(float(jepa_v["recall_at_10"]))

    mean_ens_r10 = float(np.mean(ens_r10s)) if ens_r10s else 0.0
    mean_jepa_r10 = float(np.mean(jepa_r10s)) if jepa_r10s else 0.0
    wm_audit_summary = {
        "ens_delta_rmse": round(float(np.mean(ens_rmses)), 4) if ens_rmses else 0.0,
        "ens_delta_true_std": round(float(np.mean(ens_stds)), 4) if ens_stds else 0.0,
        "ens_delta_nrmse": round(float(np.mean(ens_nrmses)), 4) if ens_nrmses else 0.0,
        "ens_recall_at_10": round(mean_ens_r10, 4),
        "jepa_recall_at_10": round(mean_jepa_r10, 4),
        "delta_r10_vs_jepa": round(mean_ens_r10 - mean_jepa_r10, 4),
    }

    policy_summary: Dict[str, dict] = {}
    for pol in policies:
        eps = [
            sr["policies"][pol]
            for sr in seed_results
            if "policies" in sr and pol in sr["policies"]
        ]
        if not eps:
            continue
        aussc = [float(ep["aussc_jaccard50"]) for ep in eps]
        final_j50 = [float(ep["final_jaccard50"]) for ep in eps]
        cum_t50w = [
            float(ep["rounds"][-1]["cum_top50_witnesses"])
            if ep.get("rounds")
            else float(ep.get("cum_top50_witnesses", 0.0))
            for ep in eps
        ]
        t50w_prec = [float(ep["final_top50_witness_precision"]) for ep in eps]
        sl_size = [float(ep["mean_shortlist_size"]) for ep in eps]
        mean_cov = [float(ep["mean_coverage"]) for ep in eps]
        min_cov = [float(ep["min_coverage"]) for ep in eps]
        policy_summary[pol] = {
            "aussc_jaccard50_mean": round(float(np.mean(aussc)), 4),
            "aussc_jaccard50_std": round(float(np.std(aussc)), 4),
            "final_jaccard50_mean": round(float(np.mean(final_j50)), 4),
            "final_jaccard50_std": round(float(np.std(final_j50)), 4),
            "cum_top50_witnesses_mean": round(float(np.mean(cum_t50w)), 4),
            "cum_top50_witnesses_std": round(float(np.std(cum_t50w)), 4),
            "final_top50_witness_precision_mean": round(float(np.mean(t50w_prec)), 4),
            "final_top50_witness_precision_std": round(float(np.std(t50w_prec)), 4),
            "mean_shortlist_size_mean": round(float(np.mean(sl_size)), 2),
            "mean_shortlist_size_std": round(float(np.std(sl_size)), 2),
            "mean_coverage_mean": round(float(np.mean(mean_cov)), 4),
            "mean_coverage_std": round(float(np.std(mean_cov)), 4),
            "min_coverage_mean": round(float(np.mean(min_cov)), 4),
            "min_coverage_std": round(float(np.std(min_cov)), 4),
        }

    cefw_vals: List[float] = []
    ent_vals: List[float] = []
    for sr in seed_results:
        pols = sr.get("policies", {})
        if "cefw_canonical" in pols and "entropy" in pols:
            cefw_vals.append(float(pols["cefw_canonical"]["aussc_jaccard50"]))
            ent_vals.append(float(pols["entropy"]["aussc_jaccard50"]))
    cefw_arr = np.asarray(cefw_vals, dtype=np.float64)
    ent_arr = np.asarray(ent_vals, dtype=np.float64)
    diffs = cefw_arr - ent_arr
    if len(diffs) == 0:
        paired_cefw_vs_entropy = {
            "n_seeds": 0,
            "mean_diff": 0.0,
            "t_pvalue": 1.0,
            "wilcoxon_pvalue": 1.0,
            "wins": 0,
            "ties": 0,
            "losses": 0,
        }
    else:
        mean_diff = float(np.mean(diffs))
        if len(diffs) < 2:
            t_pval = 1.0
        elif float(np.std(diffs, ddof=1)) < 1e-12:
            t_pval = 1.0 if abs(mean_diff) < 1e-12 else 0.0
        else:
            raw_tp = float(ttest_rel(cefw_arr, ent_arr).pvalue)
            t_pval = 1.0 if np.isnan(raw_tp) else raw_tp

        if np.any(np.abs(diffs) > 1e-12):
            try:
                raw_wp = float(wilcoxon(diffs, alternative="two-sided").pvalue)
                w_pval = 1.0 if np.isnan(raw_wp) else raw_wp
            except ValueError:
                w_pval = 1.0
        else:
            w_pval = 1.0

        paired_cefw_vs_entropy = {
            "n_seeds": int(len(diffs)),
            "mean_diff": round(mean_diff, 4),
            "t_pvalue": t_pval,
            "wilcoxon_pvalue": w_pval,
            "wins": int(np.sum(diffs > 1e-6)),
            "ties": int(np.sum(np.abs(diffs) <= 1e-6)),
            "losses": int(np.sum(diffs < -1e-6)),
        }

    timings = [sr["timing"] for sr in seed_results if isinstance(sr.get("timing"), dict)]
    def _mean_t(key: str) -> float:
        vals = [float(t[key]) for t in timings if key in t]
        return round(float(np.mean(vals)), 4) if vals else 0.0

    mean_policy_episode_sec: Dict[str, float] = {}
    for pol in policies:
        pvals = [
            float(t["policy_episode_sec"][pol])
            for t in timings
            if isinstance(t.get("policy_episode_sec"), dict) and pol in t["policy_episode_sec"]
        ]
        if pvals:
            mean_policy_episode_sec[pol] = round(float(np.mean(pvals)), 4)

    sum_cefw_standalone = sum(float(t.get("cefw_standalone_seed_sec", 0.0)) for t in timings)
    sum_total_seed = sum(float(t.get("total_seed_sec", 0.0)) for t in timings)
    cefw_frac = float(sum_cefw_standalone / max(sum_total_seed, 1e-8)) if timings else 0.0
    timing_breakdown = {
        "mean_base_scorer_sec": _mean_t("base_scorer_sec"),
        "mean_loto_sec": _mean_t("loto_sec"),
        "mean_cefw_wm_sec": _mean_t("cefw_wm_sec"),
        "mean_jepa_train_sec": _mean_t("jepa_train_sec"),
        "mean_go_cbed_train_sec": _mean_t("go_cbed_train_sec"),
        "mean_u0_audit_sec": _mean_t("u0_audit_sec"),
        "mean_policy_episode_sec": mean_policy_episode_sec,
        "mean_cefw_standalone_seed_sec": _mean_t("cefw_standalone_seed_sec"),
        "mean_total_seed_sec": _mean_t("total_seed_sec"),
        "cefw_standalone_fraction": round(cefw_frac, 4),
        "cefw_standalone_elapsed_sec": round(float(elapsed_sec) * cefw_frac, 2),
    }

    return {
        "round0_jaccard50_mean": round0_mean,
        "round0_jaccard50_std": round0_std,
        "wm_audit_summary": wm_audit_summary,
        "policy_summary": policy_summary,
        "paired_cefw_vs_entropy": paired_cefw_vs_entropy,
        "timing_breakdown": timing_breakdown,
    }


def _worker_canonical_seed(
    seed: int,
    device: torch.device,
    shared_data: dict,
    worker_cfg: dict,
) -> dict:
    ts = time.perf_counter()
    seed_worker_rng(seed, device)
    seed_all(seed)

    disease = worker_cfg["disease"]
    cfg = worker_cfg["cfg"]
    eff = worker_cfg["eff"]
    policies = worker_cfg["policies"]
    trace_pols = set(worker_cfg["trace_pols"])
    zero_cols = worker_cfg["zero_cols"]
    beta_nll = float(worker_cfg["beta_nll"])
    diversity_rho = float(worker_cfg["diversity_rho"])
    loto_num_members = int(worker_cfg["loto_num_members"])
    loto_nll_weighting = str(worker_cfg["loto_nll_weighting"])
    loto_class_prior_bias = bool(worker_cfg["loto_class_prior_bias"])
    log_surr_corr = bool(worker_cfg["log_surr_corr"])

    pkg_c = shared_data["pkg_c"]
    gtex_c = shared_data["gtex_c"]
    ov_c = shared_data["ov_c"]
    base_o = shared_data.get("base_o")
    base_seed = shared_data.get("base_seed")

    oracle = (
        base_o
        if (base_o is not None and seed == base_seed)
        else make_oracle(disease, seed, None, 0, pkg_c, gtex_c, overlay_cache=ov_c)
    )
    ego_raw_0 = make_ego_cache(oracle, cfg)
    ego_wm_0 = ego_raw_0

    t_base_0 = time.perf_counter()
    scorer = ChannelDecoupledSignedHGT(
        in_dim=oracle.feature_dim, hidden_dim=cfg["base_scorer"]["hidden_dim"],
        num_heads=cfg["base_scorer"]["num_heads"], num_rel_types=4,
        causal_rel_types=CAUSAL_REL_TYPES, dropout=cfg["base_scorer"]["dropout"],
        use_feature_skip=bool(cfg["base_scorer"].get("use_feature_skip", False)),
    )
    tr_fit, tr_val_select, tr_temp_cal = split_train_genes_three_way(
        oracle.train_genes, seed=seed, tr_fit=oracle.tr_fit, tr_val=oracle.tr_val
    )
    assert_disjoint_splits(
        train_fit=tr_fit, val_select=tr_val_select, temp_cal=tr_temp_cal
    )
    tr_es = tr_val_select
    tr_cal = tr_temp_cal
    tr_eval = oracle.tr_val
    verify_oracle_integrity(
        oracle, train_fit_genes=oracle.tr_fit, val_genes=oracle.tr_val, context=f"run_canonical_locked:{disease}:seed={seed}"
    )
    scorer, sm = train_base_scorer(
        scorer, oracle.node_features, oracle.node_type, oracle.obs_edges_0,
        tr_fit, tr_val_select, oracle.label_2609, cfg["base_scorer"], device,
    )
    t_scorer, t_scorer_info = fit_scorer_temperature(scorer, oracle, tr_temp_cal, device)
    base_scorer_sec = time.perf_counter() - t_base_0

    ref_edges = oracle.get_full_reference_edges()
    cand_logits_full, _ = predict_logits(scorer, oracle.node_features, oracle.node_type, ref_edges, oracle.cand_genes, device)
    cand_logits_0, _ = predict_logits(scorer, oracle.node_features, oracle.node_type, oracle.obs_edges_0, oracle.cand_genes, device)
    j50_0 = jaccard_topk(cand_logits_0, cand_logits_full, 50)

    allowed = oracle.tr_fit
    forbidden_genes = np.concatenate([oracle.cal_genes, oracle.cand_genes])
    obs_rels, obs_ancs = compute_observed_support(
        oracle.obs_edges_0.rel_type, oracle.obs_edges_0.ancestry, num_rel_types=4, num_ancestries=2
    )
    tr_raw, va_sel_raw, va_cal_raw = build_masked_edge_replay_data(
        oracle.obs_edges_0, ego_raw_0, scorer, allowed,
        tissue_range=(oracle.tissue_offset, oracle.tissue_offset + len(oracle.obs_tissues)),
        node_ancestry=oracle.node_ancestry, device=device, seed=seed,
        max_pos_edges=4000, neg_null_ratio=0.30, cal_frac=0.15,
        target_rel_types=CAUSAL_REL_TYPES, tissue_matched_neg=True,
        forbidden_genes=forbidden_genes, return_cal_split=True,
    )
    tr_wm = mask_replay_dict(tr_raw, zero_cols) if zero_cols else tr_raw
    va_sel_wm = mask_replay_dict(va_sel_raw, zero_cols) if zero_cols else va_sel_raw
    va_cal_wm = mask_replay_dict(va_cal_raw, zero_cols) if zero_cols else va_cal_raw

    loto_decoupled_cal = bool(
        cfg.get("calibration", {}).get(
            "loto_decoupled_calibration",
            cfg["world_model"].get("loto_decoupled_calibration", False),
        )
    )
    loto_decoupled_center_temp = bool(
        cfg["world_model"].get("loto_decoupled_center_temp", False)
    )
    loto_t_nn_min = cfg["world_model"].get("loto_t_nn_min", None)
    t_loto_0 = time.perf_counter()
    t_out_loto, loto_audit = fit_loto_ensemble_outcome_temp(
        oracle, ego_raw_0, scorer, allowed, cfg["world_model"], device,
        seed=seed,
        loto_num_members=loto_num_members,
        loto_epochs=eff["loto_epochs"],
        beta_nll=beta_nll,
        tissue_matched_neg=True,
        zero_cols=zero_cols,
        nll_weighting=loto_nll_weighting,
        class_prior_bias=loto_class_prior_bias,
        decoupled_calibration=loto_decoupled_cal,
        decoupled_center_temp=loto_decoupled_center_temp,
        decoupled_t_nn_min=float(loto_t_nn_min) if loto_t_nn_min is not None else None,
    )
    loto_sec = time.perf_counter() - t_loto_0

    use_cosine_head = bool(cfg["world_model"].get("use_cosine_outcome_head", False))
    wide_delta = bool(cfg["world_model"].get("wide_delta_head", False))
    delta_raw_skip = bool(cfg["world_model"].get("delta_raw_feature_skip", False))
    outcome_zu_drop = float(cfg["world_model"].get("outcome_zu_dropout", 0.0))
    outcome_zu_mix = float(cfg["world_model"].get("outcome_zu_mixup_alpha", 0.0))
    decoupled_nonnull = bool(cfg["world_model"].get("decoupled_nonnull_outcome_head", False))
    nonnull_tissue_free = bool(cfg["world_model"].get("nonnull_head_tissue_free", False))
    nonnull_zv_drop = float(cfg["world_model"].get("nonnull_zv_dropout", 0.0))
    nonnull_s_drop = float(cfg["world_model"].get("nonnull_s_dropout", 0.0))
    nonnull_intrinsic = bool(cfg["world_model"].get("nonnull_intrinsic_only", False))
    mask_unseen_tissue_ego = bool(cfg["world_model"].get("mask_unseen_tissue_ego", False))

    t_wm_0 = time.perf_counter()
    det_wm = CEFWWorldModel(
        ego_dim=ego_raw_0.ego_dim, embed_dim=64, hidden_dim=128, num_rel_types=4,
        use_cosine_outcome_head=use_cosine_head, wide_delta_head=wide_delta,
        delta_raw_feature_skip=delta_raw_skip,
        outcome_zu_dropout=outcome_zu_drop, outcome_zu_mixup_alpha=outcome_zu_mix,
        decoupled_nonnull_outcome_head=decoupled_nonnull,
        nonnull_head_tissue_free=nonnull_tissue_free,
        nonnull_zv_dropout=nonnull_zv_drop,
        nonnull_s_dropout=nonnull_s_drop,
        nonnull_intrinsic_only=nonnull_intrinsic,
        mask_unseen_tissue_ego=mask_unseen_tissue_ego,
    )
    det_wm, det_val = train_cefw_world_model(
        det_wm, tr_wm, va_sel_wm, cfg["world_model"], device, cal_data=va_cal_wm,
    )
    ens_wm = CEFWProbabilisticEnsemble(
        ego_dim=ego_raw_0.ego_dim, num_members=5, embed_dim=64, hidden_dim=128, num_rel_types=4,
        use_cosine_outcome_head=use_cosine_head, wide_delta_head=wide_delta,
        delta_raw_feature_skip=delta_raw_skip,
        outcome_zu_dropout=outcome_zu_drop, outcome_zu_mixup_alpha=outcome_zu_mix,
        decoupled_nonnull_outcome_head=decoupled_nonnull,
        nonnull_head_tissue_free=nonnull_tissue_free,
        nonnull_zv_dropout=nonnull_zv_drop,
        nonnull_s_dropout=nonnull_s_drop,
        nonnull_intrinsic_only=nonnull_intrinsic,
        mask_unseen_tissue_ego=mask_unseen_tissue_ego,
    )
    ens_wm, ens_val = train_cefw_ensemble(
        ens_wm, tr_wm, va_sel_wm, cfg["world_model"], device,
        base_seed=seed, beta_nll=beta_nll, cal_data=va_cal_wm,
    )
    cefw_wm_sec = time.perf_counter() - t_wm_0

    t_jepa_0 = time.perf_counter()
    jepa = EMAGraphJEPA(ego_dim=ego_raw_0.ego_dim, embed_dim=64, hidden_dim=128, num_rel_types=4)
    jepa, jepa_val = train_ema_jepa_baseline(jepa, tr_wm, va_sel_wm, cfg["jepa_baseline"], device)
    jepa_train_sec = time.perf_counter() - t_jepa_0

    t_go_0 = time.perf_counter()
    go_model = VariationalEIGProxy(ego_dim=ego_wm_0.ego_dim, latent_dim=32, hidden_dim=96, num_rel_types=4)
    go_model = train_go_cbed_proxy(
        go_model, tr_wm, ego_wm_0.get_ego_summaries(oracle.train_genes.tolist()),
        oracle.label_2609[oracle.train_genes],
        {"lr": eff["go_lr"], "epochs": eff["go_epochs"], "beta_kl": eff["go_beta_kl"]}, device,
        observed_rels=obs_rels, observed_ancestries=obs_ancs,
    )
    go_init = {k: v.detach().cpu().clone() for k, v in go_model.state_dict().items()}
    go_cbed_train_sec = time.perf_counter() - t_go_0

    outcome_logit_bias = loto_audit.get("logit_bias")
    decoupled_cal = loto_audit.get("decoupled_cal")
    t_u0_0 = time.perf_counter()
    u0_audit = audit_u0_per_study(
        ens_wm, ego_wm_0, oracle, scorer, va_cal_wm, t_out_loto, device,
        outcome_logit_bias=outcome_logit_bias,
        decoupled_cal=decoupled_cal,
    )
    u0_audit_sec = time.perf_counter() - t_u0_0

    pol_res, traces, policy_episode_sec = {}, {}, {}
    for pol in policies:
        t_pol_0 = time.perf_counter()
        ep, tr = run_locked_episode(
            pol, oracle, scorer, det_wm, ens_wm, jepa, go_init,
            delta_res_std=max(det_val["delta_res_std"], 0.15),
            t_out_loto=t_out_loto, t_scorer=t_scorer,
            cand_logits_full=cand_logits_full, cfg=cfg, disease=disease,
            device=device, seed=seed, zero_cols=zero_cols,
            diversity_rho=diversity_rho, primary_gamma=eff["tv_gamma"],
            use_mvcp=eff["use_mvcp"], use_mondrian_tv=eff["use_mondrian_tv"],
            save_trace=(pol in trace_pols),
            log_surr_corr=log_surr_corr,
            ego_raw_0=ego_raw_0,
            outcome_logit_bias=outcome_logit_bias,
            decoupled_cal=decoupled_cal,
        )
        policy_episode_sec[pol] = time.perf_counter() - t_pol_0
        pol_res[pol] = ep
        if tr is not None:
            traces[pol] = tr

    total_seed_sec = time.perf_counter() - ts
    cefw_standalone_seed_sec = (
        base_scorer_sec + loto_sec + cefw_wm_sec + policy_episode_sec.get("cefw_canonical", 0.0)
    )
    timing = {
        "base_scorer_sec": round(base_scorer_sec, 4),
        "loto_sec": round(loto_sec, 4),
        "cefw_wm_sec": round(cefw_wm_sec, 4),
        "jepa_train_sec": round(jepa_train_sec, 4),
        "go_cbed_train_sec": round(go_cbed_train_sec, 4),
        "u0_audit_sec": round(u0_audit_sec, 4),
        "policy_episode_sec": {pol: round(sec, 4) for pol, sec in policy_episode_sec.items()},
        "cefw_standalone_seed_sec": round(cefw_standalone_seed_sec, 4),
        "total_seed_sec": round(total_seed_sec, 4),
    }

    cc = pol_res["cefw_canonical"]
    ee = pol_res["entropy"]
    rr = pol_res["random"]
    rt = pol_res["cefw_ecsc_raw_taucal"]
    summary_line = (
        f"s={seed:4d} {time.perf_counter()-ts:.1f}s dev={device}] "
        f"esAUC={sm['val_auroc']:.3f} esBCE={sm['val_bce']:.4f} "
        f"evalNLL={t_scorer_info['nll_before']:.4f}->{t_scorer_info['nll_after']:.4f} "
        f"evalECE={t_scorer_info['ece_before']:.3f}->{t_scorer_info['ece_after']:.3f} "
        f"T_sc={t_scorer:.2f} T_out={t_out_loto:.2f} loto_nnAUC={loto_audit['before'].get('nonnull_auc')} "
        f"u0_ECE={u0_audit['u0_all_raw']['ece_nn']:.3f}->{u0_audit['u0_all_Tout']['ece_nn']:.3f} | "
        f"CAN={cc['aussc_jaccard50']:.3f} raw={rt['aussc_jaccard50']:.3f} ent={ee['aussc_jaccard50']:.3f} "
        f"rnd={rr['aussc_jaccard50']:.3f} jepa={pol_res['jepa']['aussc_jaccard50']:.3f} go={pol_res['go_cbed']['aussc_jaccard50']:.3f} | "
        f"t50W={cc['final_top50_witness_precision']:.3f}/{ee['final_top50_witness_precision']:.3f} "
        f"dR10={ens_val['recall_at_10']:.3f}/{jepa_val['recall_at_10']:.3f} cov={cc['mean_coverage']:.3f}"
    )
    return {
        "seed": seed,
        "summary_line": summary_line,
        "seed_result": {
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
            "oracle_summary": oracle.summary(),
            "wm_audit": {"det_val": det_val, "ens_val": ens_val, "jepa_val": jepa_val},
            "loto_audit": loto_audit,
            "u0_audit": u0_audit,
            "policies": pol_res,
            "conformal_traces": traces,
            "timing": timing,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "cefw_act/configs/canonical_locked.yaml"))
    ap.add_argument("--disease", choices=["t2d", "ad", "ibd"], required=True)
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--out-name", required=True)
    ap.add_argument("--beta-nll", type=float, default=None)
    ap.add_argument("--diversity-rho", type=float, default=0.5)
    ap.add_argument("--primary-gamma", type=float, default=None)
    ap.add_argument("--loto-num-members", type=int, default=5)
    ap.add_argument("--loto-epochs", type=int, default=None)
    ap.add_argument("--go-epochs", type=int, default=None)
    ap.add_argument("--loto-nll-weighting", choices=["unweighted", "matched"], default="unweighted")
    ap.add_argument("--loto-class-prior-bias", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--log-surr-corr", action="store_true", default=False)
    ap.add_argument("--disable-causal-caps", action="store_true", default=False)
    add_num_gpus_arg(ap)
    args = ap.parse_args()

    cfg_path = Path(args.config)
    cfg = yaml.safe_load(cfg_path.read_text())
    eff, overrides = resolve_canonical_config(cfg, args)
    disease = args.disease
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    devices = resolve_worker_devices(len(seeds), num_gpus=args.num_gpus)

    policies = [
        "random", "entropy", "bald", "jepa", "go_cbed",
        "cefw_disc_amb", "cefw_ecsc_det", "cefw_ecsc_nodiv",
        "cefw_ecsc_raw_taucal", "cefw_canonical",
    ]
    trace_pols = {"cefw_canonical", "entropy", "random"}

    t0 = time.perf_counter()

    seed_all(seeds[0])
    base_o = make_oracle(disease, seeds[0], None, 0, None, None)
    base_ego = make_ego_cache(base_o, cfg)
    masked_cols = list(base_ego.summary_mask_cols)
    zero_cols = None
    print(
        f"\n=== [LOCKED CANONICAL] disease={disease.upper()} seeds={seeds} mask_cols={masked_cols} "
        f"config={cfg_path} tissue_matched_neg=True primary_gamma={eff['tv_gamma']} "
        f"use_mvcp={eff['use_mvcp']} use_mondrian_tv={eff['use_mondrian_tv']} "
        f"loto_epochs={eff['loto_epochs']} go_epochs={eff['go_epochs']} "
        f"alpha={cfg['conformal']['alpha']} {format_device_banner(devices)} ===",
        flush=True,
    )
    if overrides:
        print(f"  [CLI OVERRIDES] {overrides}", flush=True)

    pkg_c = base_o.primekg_meta
    gtex_c = base_o.gtex_cache
    ov_c = base_o.overlay_cache
    shared_payload = {
        "pkg_c": pkg_c,
        "gtex_c": gtex_c,
        "ov_c": ov_c,
        "base_o": base_o if len(devices) <= 1 else None,
        "base_seed": seeds[0],
    }

    eff_beta_nll = float(cfg["world_model"].get("beta_nll", 0.3)) if args.beta_nll is None else float(args.beta_nll)
    pool_res = run_multi_gpu_pool(
        items=seeds,
        worker_fn=_worker_canonical_seed,
        shared_data=shared_payload,
        worker_cfg={
            "disease": disease,
            "cfg": cfg,
            "eff": eff,
            "policies": policies,
            "trace_pols": sorted(trace_pols),
            "zero_cols": zero_cols,
            "beta_nll": eff_beta_nll,
            "diversity_rho": args.diversity_rho,
            "loto_num_members": args.loto_num_members,
            "loto_nll_weighting": args.loto_nll_weighting,
            "loto_class_prior_bias": eff["loto_class_prior_bias"],
            "log_surr_corr": args.log_surr_corr,
        },
        num_gpus=args.num_gpus,
        on_result=lambda idx, _s, res, _d: print(
            f"  [{disease.upper()} {idx + 1}/{len(seeds)} {res['summary_line']}", flush=True
        ),
    )

    per_seed = {str(r["seed"]): r["seed_result"] for r in pool_res.results}

    elapsed = time.perf_counter() - t0
    rss_gb = psutil.Process(os.getpid()).memory_info().rss / (1024 ** 3)
    telemetry = gpu_telemetry_dict(pool_res)
    run_summary = summarize_canonical_run(per_seed, policies, elapsed)
    out = {
        "experiment": "canonical_locked_v4",
        "canonical_variant": "E-CSC (include_margin=False) + LOTO T_out (tissue_matched_neg=True) + rem_var_only (notau) + rho=0.5 + M=5 beta=0.3",
        "disease": disease,
        "masked_cols": masked_cols,
        "tissue_matched_neg": True,
        "causal_caps_disabled": bool(args.disable_causal_caps),
        "primary_alpha": 0.10,
        "primary_gamma": eff["tv_gamma"],
        "loto_num_members": args.loto_num_members,
        "loto_epochs": eff["loto_epochs"],
        "loto_nll_weighting": args.loto_nll_weighting,
        "loto_class_prior_bias": eff["loto_class_prior_bias"],
        "seeds": seeds,
        "policies": policies,
        "elapsed_sec": round(elapsed, 2),
        "peak_rss_gb": round(rss_gb, 4),
        **telemetry,
        "timing_breakdown": run_summary["timing_breakdown"],
        "summary": run_summary,
        "per_seed": per_seed,
    }
    out_p = ROOT / "cefw_act/reports" / args.out_name
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out))
    print(
        f"Saved {out_p} ({out_p.stat().st_size / 1024:.1f} KB) in {elapsed:.1f}s | "
        f"VRAM={telemetry['peak_vram_gb']:.4f} GB | per_gpu={telemetry['per_gpu_peak_vram_gb']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
