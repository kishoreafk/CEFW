"""Stage 3 v3.2 (T2D, 15 seeds): Top-50 P@50/NDCG@50, Worst-Stratum Coverage & Witness Trace.

Upgrades v3.1 with zero architectural change:
  1. Expands from 5 seeds to 15 seeds ([42, 123, 2026, 7, 99, 1, 2, 3, 5, 11, 13, 17, 19, 23, 29])
     for paired Wilcoxon p-values, paired bootstrap 95% CIs, and Win/Tie/Loss counts.
  2. Measures Precision@50, NDCG@50 (continuous score_2612 relevance), new-26.12@50, and
     ChEMBL@50 on real Open Targets 26.12 targets alongside AUSSC_J50 / KT@50 / Top-50 Witness Prec.
  3. Tracks exact worst-stratum under-coverage (max_g max(0, 1 - alpha - cov_g)) matching
     Mondrian CP's conditional validity guarantee, plus per-stratum coverages.
  4. Logs concrete T2D conflicted genes whose top-50 status flipped after CEFW-Act acquired
     a held-out pancreas / islet / liver / adipose_visceral / Pan-UKBB CSA edge.
  5. Writes reports/stage3_v3_2_t2d_results.json and reports/stage3_v3_2_t2d_verdict.json.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import torch
import yaml
from scipy.stats import kendalltau, spearmanr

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
    score_entropy_queries,
    score_go_cbed_queries,
    score_jepa_queries,
    select_batch_with_eps_floor,
)
from cefw_act.data.ego_cache import EgoSubgraphCache
from cefw_act.multi_gpu import add_num_gpus_arg
from cefw_act.reproducibility import make_policy_rng
from cefw_act.data.split_verifier import verify_oracle_integrity
from cefw_act.data.proxy_replay_v3 import (
    RealT2DPrimeKGReplayOracle,
    load_gtex_v10_matrix,
)
from cefw_act.models.base_scorer import (
    SignedHGTScorer,
    exact_counterfactual_logit_shifts,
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
from cefw_act.models.edit_world_model import (
    CEFWWorldModel,
    train_cefw_world_model,
)
from cefw_act.models.replay_dataset import build_masked_edge_replay_data
from cefw_act.seeding import derive_seed, seed_all


SEEDS_15 = [42, 123, 2026, 7, 99, 1, 2, 3, 5, 11, 13, 17, 19, 23, 29]
STRATA_NAMES = {
    0: "CSA_depleted_high_deg",
    1: "CSA_depleted_low_deg",
    2: "CSA_covered_high_deg",
    3: "CSA_covered_low_deg",
}


def jaccard_topk(a: np.ndarray, b: np.ndarray, k: int = 50) -> float:
    ta = set(np.argsort(-a)[:k].tolist())
    tb = set(np.argsort(-b)[:k].tolist())
    return float(len(ta & tb) / max(len(ta | tb), 1))


def kendall_topk(a: np.ndarray, b: np.ndarray, k: int = 50) -> float:
    idx = np.argsort(-b)[:k]
    tau = kendalltau(a[idx], b[idx]).statistic
    return 0.0 if (tau is None or np.isnan(tau)) else float(tau)


def precision_at_k(scores: np.ndarray, y_bin: np.ndarray, k: int = 50) -> float:
    top_idx = np.argsort(-scores)[:k]
    return float(y_bin[top_idx].mean())


def ndcg_at_k(scores: np.ndarray, rel: np.ndarray, k: int = 50) -> float:
    """Exact NDCG@k with continuous Open Targets 26.12 score relevance."""
    top_idx = np.argsort(-scores)[:k]
    ideal_idx = np.argsort(-rel)[:k]
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = float(np.sum((2.0 ** np.clip(rel[top_idx], 0.0, 1.0) - 1.0) * discounts))
    idcg = float(np.sum((2.0 ** np.clip(rel[ideal_idx], 0.0, 1.0) - 1.0) * discounts))
    return float(dcg / idcg) if idcg > 1e-12 else 0.0


def _source_name(src_nid: int, oracle: RealT2DPrimeKGReplayOracle) -> str:
    if src_nid == oracle.csa_panel_id:
        return "Pan_UKBB_CSA"
    if src_nid == oracle.eur_panel_id:
        return "Pan_UKBB_EUR"
    t_idx = src_nid - oracle.tissue_offset
    if 0 <= t_idx < len(oracle.all_tissues):
        return oracle.all_tissues[t_idx]
    return f"node_{src_nid}"


def run_episode(
    policy_name: str,
    oracle: RealT2DPrimeKGReplayOracle,
    scorer: SignedHGTScorer,
    wm: CEFWWorldModel,
    jepa: EMAGraphJEPA,
    go_init_state: dict,
    delta_res_std: float,
    cand_logits_full: np.ndarray,
    cfg: dict,
    device: torch.device,
    seed: int,
    record_flips: bool = False,
) -> dict:
    oracle.reset_closed_loop()
    rng = make_policy_rng(seed, policy_name)

    ego_cache = EgoSubgraphCache(
        num_nodes=oracle.num_nodes,
        node_features=oracle.node_features,
        node_type=oracle.node_type,
        node_ancestry=oracle.node_ancestry,
        edges=oracle.obs_edges,
        max_neighbors_hop1=cfg["ego_cache"]["max_neighbors_hop1"],
        max_neighbors_hop2=cfg["ego_cache"]["max_neighbors_hop2"],
    )
    go_model = VariationalEIGProxy(ego_dim=ego_cache.ego_dim, latent_dim=32, hidden_dim=96).to(device)
    go_model.load_state_dict(go_init_state)

    alpha = float(cfg["conformal"]["alpha"])
    cp = ConformalShortlistTracker(
        alpha=alpha,
        eps_min=cfg["conformal"]["eps_min"],
        tv_gamma=cfg["conformal"]["tv_gamma"],
        use_mvcp=False,
        mvcp_eta=cfg["conformal"]["mvcp_eta"],
        use_mondrian_tv=True,
    )
    cp.reset(len(oracle.cal_genes))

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
    cand_id_to_pos = {int(g): i for i, g in enumerate(oracle.cand_genes)}

    y_2612 = oracle.true_label[oracle.cand_genes]
    s_2612 = oracle.score_2612[oracle.cand_genes]
    new_m = oracle.is_new_2612[oracle.cand_genes]
    chembl_m = oracle.has_chembl_2612[oracle.cand_genes]

    cum_q, cum_nn, cum_wit, cum_t50_wit = 0, 0, 0, 0
    logs = []
    flip_events = []

    def log_r(r_i: int, snap, cand_logits: np.ndarray, surr_corr=None):
        j50 = jaccard_topk(cand_logits, cand_logits_full, k=stab_k)
        kt50 = kendall_topk(cand_logits, cand_logits_full, k=stab_k)
        p50 = precision_at_k(cand_logits, y_2612, k=stab_k)
        ndcg50 = ndcg_at_k(cand_logits, s_2612, k=stab_k)
        top_idx = np.argsort(-cand_logits)[:stab_k]
        new_at_50 = int(new_m[top_idx].sum())
        chembl_at_50 = int(chembl_m[top_idx].sum())

        from sklearn.metrics import average_precision_score, roc_auc_score
        p_c = 1.0 / (1.0 + np.exp(-np.clip(cand_logits, -30, 30)))
        auprc_2612 = float(average_precision_score(y_2612, p_c))
        auroc_2612 = float(roc_auc_score(y_2612, p_c))
        new_rec = float(snap.shortlist_mask[new_m].mean()) if new_m.sum() > 0 else None

        target = 1.0 - alpha
        worst_stratum_cov = min(snap.group_coverages.values()) if snap.group_coverages else snap.empirical_coverage
        worst_stratum_ucov = max(0.0, target - worst_stratum_cov)
        dep_low_cov = snap.group_coverages.get("CSA_depleted_low_deg", worst_stratum_cov)
        dep_low_ucov = max(0.0, target - dep_low_cov)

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
            "new_2612_hits_at_50": new_at_50,
            "chembl_hits_at_50": chembl_at_50,
            "auprc_2612": round(auprc_2612, 4),
            "auroc_2612": round(auroc_2612, 4),
            "new_2612_shortlist_recall": round(new_rec, 4) if new_rec is not None else None,
            "empirical_coverage": snap.empirical_coverage,
            "under_coverage": round(max(0.0, target - snap.empirical_coverage), 4),
            "worst_stratum_coverage": round(worst_stratum_cov, 4),
            "worst_stratum_under_coverage": round(worst_stratum_ucov, 4),
            "csa_dep_low_under_coverage": round(dep_low_ucov, 4),
            "naive_coverage": snap.naive_coverage,
            "naive_under_coverage": round(max(0.0, target - snap.naive_coverage), 4),
            "tv_coverage": snap.tv_coverage,
            "iw_coverage": snap.iw_coverage,
            "worst_group_gap": snap.worst_group_gap,
            "group_coverages": snap.group_coverages,
            "shortlist_size": snap.shortlist_size,
            "ambiguous_count": snap.ambiguous_count,
            "surrogate_shift_corr": surr_corr,
        })

    cal_logits, _ = predict_logits(scorer, oracle.node_features, oracle.node_type, oracle.obs_edges, oracle.cal_genes, device)
    cand_logits, _ = predict_logits(scorer, oracle.node_features, oracle.node_type, oracle.obs_edges, oracle.cand_genes, device)
    cp.update_density_ratio_weights(
        cal_logits, cal_groups, cand_logits, cand_groups,
        round_idx=0, cal_degrees=obs_deg_0[oracle.cal_genes], cand_degrees=obs_deg_0[oracle.cand_genes],
    )
    snap = cp.calibrate_and_evaluate(
        cal_logits, oracle.label_2609[oracle.cal_genes], cal_groups,
        cand_logits, oracle.true_label[oracle.cand_genes], cand_groups,
        round_idx=0, group_names=STRATA_NAMES, cand_shift_weights=None,
    )
    log_r(0, snap, cand_logits)

    for t in range(1, rounds + 1):
        queries = oracle.get_unmeasured_queries()
        if len(queries) == 0:
            break
        prev_cand_logits = cand_logits.copy()
        prev_order = np.argsort(-prev_cand_logits)
        prev_ranks = np.empty(len(prev_cand_logits), dtype=np.int64)
        prev_ranks[prev_order] = np.arange(1, len(prev_cand_logits) + 1)

        top_k_pool = prev_order[: min(int(cfg["conformal"]["top_k_pool"]), len(cand_logits))]
        top_k_mask = np.zeros(len(cand_logits), dtype=bool)
        top_k_mask[top_k_pool] = True

        if policy_name == "random":
            sc = np.zeros(len(queries), dtype=np.float32)
            local_sel = rng.choice(len(queries), size=min(batch_size, len(queries)), replace=False)
            pi_sel = np.full(len(local_sel), 1.0 / len(queries), dtype=np.float64)
        elif policy_name == "entropy":
            sc = score_entropy_queries(queries, oracle.cand_genes, cand_logits)
            local_sel, pi_sel = select_batch_with_eps_floor(sc, batch_size, eps_g, temp, rng)
        elif policy_name == "bald":
            mc_p = predict_mc_dropout_probs(
                scorer, oracle.node_features, oracle.node_type, oracle.obs_edges, oracle.cand_genes,
                device, mc_samples=8, seed=derive_seed(seed, policy_name, t),
            )
            sc = score_bald_queries(queries, oracle.cand_genes, mc_p)
            local_sel, pi_sel = select_batch_with_eps_floor(sc, batch_size, eps_g, temp, rng)
        elif policy_name == "jepa":
            sc = score_jepa_queries(jepa, ego_cache, queries, device)
            local_sel, pi_sel = select_batch_with_eps_floor(sc, batch_size, eps_g, temp, rng)
        elif policy_name == "go_cbed":
            sc, _ = score_go_cbed_queries(go_model, ego_cache, queries, device)
            local_sel, pi_sel = select_batch_with_eps_floor(sc, batch_size, eps_g, temp, rng)
        elif policy_name == "cefw_act":
            sc, _ = score_cefw_act_queries(
                wm, ego_cache, queries, oracle.cand_genes, cand_logits,
                snap.q_per_node, top_k_mask, delta_res_std=delta_res_std, device=device,
            )
            local_sel, pi_sel = select_batch_with_eps_floor(sc, batch_size, eps_g, temp, rng)
        else:
            raise ValueError(f"Unknown policy: {policy_name}")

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

        pre_xv = ego_cache.get_ego_summaries(queries.dst[local_sel].tolist()) if policy_name == "go_cbed" else None
        pre_xu = ego_cache.get_ego_summaries(queries.src[local_sel].tolist()) if policy_name == "go_cbed" else None

        sel_qids = queries.query_id[local_sel]
        sel_srcs = queries.src[local_sel]
        new_edges, info = oracle.query(sel_qids)
        ego_cache.add_edges(new_edges)
        cum_q += info["num_queried"]
        cum_nn += info["num_revealed_non_null"]
        cum_wit += info["num_flip_witnesses"]
        cum_t50_wit += sum(
            1 for w, d in zip(info["is_witness"], info["dst_genes"])
            if w and int(d) in top50_full_set
        )

        if policy_name == "go_cbed":
            post_xv = ego_cache.get_ego_summaries(queries.dst[local_sel].tolist())
            online_update_go_cbed(
                go_model, pre_xv, pre_xu,
                queries.rel_type[local_sel], queries.ancestry[local_sel], info["outcomes"],
                steps=8, device=device, post_xv=post_xv,
            )

        obs_deg = np.bincount(oracle.obs_edges.dst, minlength=oracle.num_nodes)
        deg_thresh = float(np.median(obs_deg[oracle.cal_genes])) if len(oracle.cal_genes) > 0 else 0.0
        cal_groups, _ = make_group_ids(oracle.node_ancestry[oracle.cal_genes], obs_deg[oracle.cal_genes], deg_threshold=deg_thresh)
        cand_groups, _ = make_group_ids(oracle.node_ancestry[oracle.cand_genes], obs_deg[oracle.cand_genes], deg_threshold=deg_thresh)
        cal_logits, _ = predict_logits(scorer, oracle.node_features, oracle.node_type, oracle.obs_edges, oracle.cal_genes, device)
        cand_logits, _ = predict_logits(scorer, oracle.node_features, oracle.node_type, oracle.obs_edges, oracle.cand_genes, device)
        cp.update_density_ratio_weights(
            cal_logits, cal_groups, cand_logits, cand_groups,
            round_idx=t, cal_degrees=obs_deg[oracle.cal_genes], cand_degrees=obs_deg[oracle.cand_genes],
        )

        if record_flips and policy_name == "cefw_act":
            new_order = np.argsort(-cand_logits)
            new_ranks = np.empty(len(cand_logits), dtype=np.int64)
            new_ranks[new_order] = np.arange(1, len(cand_logits) + 1)
            for idx_b in range(len(sel_qids)):
                gid = int(info["dst_genes"][idx_b])
                cpos = cand_id_to_pos.get(gid)
                if cpos is None or int(info["outcomes"][idx_b]) == 0:
                    continue
                rb, ra = int(prev_ranks[cpos]), int(new_ranks[cpos])
                in_b, in_a = (rb <= stab_k), (ra <= stab_k)
                if (in_b != in_a) or (bool(info["is_witness"][idx_b]) and min(rb, ra) <= 75 and abs(ra - rb) >= 3):
                    flip_events.append({
                        "seed": seed,
                        "round": t,
                        "gene_id": oracle.gene_ids[gid],
                        "gene_symbol": oracle.gene_symbols[gid],
                        "source": _source_name(int(sel_srcs[idx_b]), oracle),
                        "outcome": int(info["outcomes"][idx_b]),
                        "beta": round(float(info["betas"][idx_b]), 4),
                        "is_witness": bool(info["is_witness"][idx_b]),
                        "rank_before": rb,
                        "rank_after": ra,
                        "in_top50_before": in_b,
                        "in_top50_after": in_a,
                        "in_full_top50": gid in top50_full_set,
                        "logit_before": round(float(prev_cand_logits[cpos]), 4),
                        "logit_after": round(float(cand_logits[cpos]), 4),
                        "exact_single_edge_shift": round(float(true_shifts[idx_b]), 4),
                        "score_2609": round(float(oracle.score_2609[gid]), 4),
                        "score_2612": round(float(oracle.score_2612[gid]), 4),
                        "true_label_2612": int(oracle.true_label[gid]),
                        "is_new_2612": bool(oracle.is_new_2612[gid]),
                        "has_chembl_2612": bool(oracle.has_chembl_2612[gid]),
                        "has_gwas_cs_2612": bool(oracle.has_gwas_cs_2612[gid]),
                    })

        snap = cp.calibrate_and_evaluate(
            cal_logits, oracle.label_2609[oracle.cal_genes], cal_groups,
            cand_logits, oracle.true_label[oracle.cand_genes], cand_groups,
            round_idx=t, group_names=STRATA_NAMES, cand_shift_weights=None,
        )
        log_r(t, snap, cand_logits, surr_corr=surr_corr)

    j_curve = [x["top50_jaccard"] for x in logs]
    kt_curve = [x["top50_kendall_tau"] for x in logs]
    p50_curve = [x["precision_at_50_2612"] for x in logs]
    ndcg_curve = [x["ndcg_at_50_2612"] for x in logs]
    cov_curve = [x["empirical_coverage"] for x in logs]
    assays_j80 = next((x["cum_queried"] for x in logs if x["top50_jaccard"] >= 0.80), None)
    return {
        "policy": policy_name,
        "rounds": logs,
        "flip_events": flip_events,
        "aussc_jaccard50": round(float(np.mean(j_curve)), 4),
        "aussc_kendall50": round(float(np.mean(kt_curve)), 4),
        "aussc_precision50_2612": round(float(np.mean(p50_curve)), 4),
        "aussc_ndcg50_2612": round(float(np.mean(ndcg_curve)), 4),
        "final_jaccard50": j_curve[-1],
        "final_kendall50": kt_curve[-1],
        "final_precision50_2612": p50_curve[-1],
        "final_ndcg50_2612": ndcg_curve[-1],
        "final_new_2612_hits_at_50": logs[-1]["new_2612_hits_at_50"],
        "final_chembl_hits_at_50": logs[-1]["chembl_hits_at_50"],
        "assays_to_j80": assays_j80,
        "final_auprc_2612": logs[-1]["auprc_2612"],
        "final_auroc_2612": logs[-1]["auroc_2612"],
        "final_witness_precision": logs[-1]["witness_precision"],
        "final_top50_witness_precision": logs[-1]["top50_witness_precision"],
        "final_witness_recall": logs[-1]["witness_recall"],
        "min_coverage": round(float(min(cov_curve)), 4),
        "max_coverage": round(float(max(cov_curve)), 4),
        "mean_coverage": round(float(np.mean(cov_curve)), 4),
        "mean_under_coverage": round(float(np.mean([x["under_coverage"] for x in logs])), 4),
        "max_under_coverage": round(float(max(x["under_coverage"] for x in logs)), 4),
        "mean_worst_stratum_under_coverage": round(float(np.mean([x["worst_stratum_under_coverage"] for x in logs])), 4),
        "mean_csa_dep_low_under_coverage": round(float(np.mean([x["csa_dep_low_under_coverage"] for x in logs])), 4),
        "min_naive_coverage": round(float(min(x["naive_coverage"] for x in logs)), 4),
        "mean_naive_under_coverage": round(float(np.mean([x["naive_under_coverage"] for x in logs])), 4),
        "mean_worst_group_gap": round(float(np.mean([x["worst_group_gap"] for x in logs])), 4),
    }


def _run_stage3_t2d_seed(seed: int, device: torch.device, shared_data: dict, worker_cfg: dict) -> dict:
    seed_worker_rng(seed, device)
    cfg = worker_cfg["cfg"]
    policies = worker_cfg["policies"]
    overlay_dir = Path(worker_cfg["overlay_dir"])
    primekg_dir = Path(worker_cfg["primekg_dir"])
    gtex_path = Path(worker_cfg["gtex_path"])
    pkg_cache = shared_data["pkg_cache"]
    gtex_cache = shared_data["gtex_cache"]

    oracle = RealT2DPrimeKGReplayOracle(
        overlay_dir=overlay_dir, primekg_dir=primekg_dir, gtex_path=gtex_path,
        seed=seed, max_genes=3600, num_candidates=350, num_cal_genes=500,
        primekg_cache=pkg_cache, gtex_cache=gtex_cache,
    )
    ego_0 = EgoSubgraphCache(
        num_nodes=oracle.num_nodes,
        node_features=oracle.node_features,
        node_type=oracle.node_type,
        node_ancestry=oracle.node_ancestry,
        edges=oracle.obs_edges_0,
        max_neighbors_hop1=cfg["ego_cache"]["max_neighbors_hop1"],
        max_neighbors_hop2=cfg["ego_cache"]["max_neighbors_hop2"],
    )
    scorer = SignedHGTScorer(
        in_dim=oracle.feature_dim,
        hidden_dim=cfg["base_scorer"]["hidden_dim"],
        num_heads=cfg["base_scorer"]["num_heads"],
        dropout=cfg["base_scorer"]["dropout"],
    )
    tr_rng = np.random.default_rng(seed + 101)
    tr_perm = tr_rng.permutation(oracle.train_genes)
    n_fit = int(len(tr_perm) * 0.8)
    scorer, sm = train_base_scorer(
        scorer, oracle.node_features, oracle.node_type, oracle.obs_edges_0,
        tr_perm[:n_fit], tr_perm[n_fit:], oracle.label_2609,
        cfg["base_scorer"], device,
    )
    ref_edges = oracle.get_full_reference_edges()
    cand_logits_full, _ = predict_logits(scorer, oracle.node_features, oracle.node_type, ref_edges, oracle.cand_genes, device)
    cand_logits_0, _ = predict_logits(scorer, oracle.node_features, oracle.node_type, oracle.obs_edges_0, oracle.cand_genes, device)
    j50_0 = jaccard_topk(cand_logits_0, cand_logits_full, 50)

    allowed = oracle.train_genes
    forbidden_genes = np.concatenate([oracle.cal_genes, oracle.cand_genes])
    tr_data, va_data = build_masked_edge_replay_data(
        oracle.obs_edges_0, ego_0, scorer, allowed,
        tissue_range=(oracle.tissue_offset, oracle.tissue_offset + len(oracle.obs_tissues)),
        node_ancestry=oracle.node_ancestry,
        device=device, seed=seed, max_pos_edges=4000, neg_null_ratio=0.30,
        forbidden_genes=forbidden_genes,
    )
    wm = CEFWWorldModel(ego_dim=ego_0.ego_dim, embed_dim=64, hidden_dim=128)
    wm, wm_val = train_cefw_world_model(wm, tr_data, va_data, cfg["world_model"], device)
    jepa = EMAGraphJEPA(ego_dim=ego_0.ego_dim, embed_dim=64, hidden_dim=128)
    jepa, jepa_val = train_ema_jepa_baseline(jepa, tr_data, va_data, cfg["jepa_baseline"], device)
    go_model = VariationalEIGProxy(ego_dim=ego_0.ego_dim, latent_dim=32, hidden_dim=96)
    go_model = train_go_cbed_proxy(
        go_model, tr_data, ego_0.get_ego_summaries(oracle.train_genes.tolist()),
        oracle.label_2609[oracle.train_genes], {"lr": 0.003, "epochs": 30, "beta_kl": 0.05}, device,
    )
    go_init = {k: v.detach().cpu().clone() for k, v in go_model.state_dict().items()}
    wm_audit = {"seed": seed, "cefw_val": wm_val, "jepa_val": jepa_val}

    seed_pol = {}
    flips = []
    for pol in policies:
        ep = run_episode(
            pol, oracle, scorer, wm, jepa, go_init,
            delta_res_std=max(wm_val["delta_res_std"], 0.15),
            cand_logits_full=cand_logits_full, cfg=cfg, device=device, seed=seed,
            record_flips=(pol == "cefw_act"),
        )
        if ep["flip_events"]:
            flips.extend(ep["flip_events"])
        ep.pop("flip_events", None)
        seed_pol[pol] = ep

    c_ep, e_ep, r_ep = seed_pol["cefw_act"], seed_pol["entropy"], seed_pol["random"]
    summary_line = (
        f"seed={seed:4d} dev={device}] valAUC={sm['val_auroc']:.3f} J50_0={j50_0:.3f} | "
        f"AUSSC J={c_ep['aussc_jaccard50']:.3f} (ent={e_ep['aussc_jaccard50']:.3f}, rnd={r_ep['aussc_jaccard50']:.3f}) | "
        f"t50W={c_ep['final_top50_witness_precision']:.3f} | P@50={c_ep['final_precision50_2612']:.3f} NDCG={c_ep['final_ndcg50_2612']:.3f} | "
        f"dR10={wm_val['recall_at_10']:.3f}/{jepa_val['recall_at_10']:.3f} | cov=[{c_ep['min_coverage']:.3f},{c_ep['max_coverage']:.3f}]"
    )
    return {
        "wm_audit": wm_audit,
        "flips": flips,
        "summary_line": summary_line,
        "seed_result": {
            "scorer_metrics": sm,
            "j50_0": round(float(j50_0), 4),
            "oracle_summary": oracle.summary(),
            "policies": seed_pol,
        },
    }


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=str, default=",".join(str(s) for s in SEEDS_15))
    ap.add_argument("--out-name", type=str, default="stage3_v3_2_t2d_results.json")
    add_num_gpus_arg(ap)
    args = ap.parse_args()

    cfg_path = ROOT / "cefw_act" / "configs" / "proxy_replay.yaml"
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    overlay_dir = Path(os.environ["CEFW_OVERLAY_DIR"])
    primekg_dir = Path(os.environ["CEFW_PRIMEKG_DIR"])
    gtex_path = Path(os.environ["CEFW_GTEX_PATH"])
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    devices = resolve_worker_devices(len(seeds), num_gpus=args.num_gpus)
    policies = ["random", "entropy", "bald", "jepa", "go_cbed", "cefw_act"]

    print(f"[Stage 3 v3.2 T2D] seeds={seeds} ({len(seeds)} seeds) Mondrian+TV + P@50/NDCG@50 + Witness Trace | {format_device_banner(devices)}")
    t0 = time.perf_counter()

    base_probe = RealT2DPrimeKGReplayOracle(
        overlay_dir=overlay_dir, primekg_dir=primekg_dir, gtex_path=gtex_path,
        seed=seeds[0], max_genes=3600, num_candidates=350, num_cal_genes=500,
    )
    pkg_cache = base_probe.primekg_meta
    gtex_cache = load_gtex_v10_matrix(gtex_path, base_probe.gene_ids)

    all_seeds = {}
    wm_audits = []
    all_flip_events = []
    for si, seed in enumerate(seeds):
        seed_all(seed)
        oracle = base_probe if seed == seeds[0] else RealT2DPrimeKGReplayOracle(
            overlay_dir=overlay_dir, primekg_dir=primekg_dir, gtex_path=gtex_path,
            seed=seed, max_genes=3600, num_candidates=350, num_cal_genes=500,
            primekg_cache=pkg_cache, gtex_cache=gtex_cache,
        )
        ego_0 = EgoSubgraphCache(
            num_nodes=oracle.num_nodes,
            node_features=oracle.node_features,
            node_type=oracle.node_type,
            node_ancestry=oracle.node_ancestry,
            edges=oracle.obs_edges_0,
            max_neighbors_hop1=cfg["ego_cache"]["max_neighbors_hop1"],
            max_neighbors_hop2=cfg["ego_cache"]["max_neighbors_hop2"],
        )
        scorer = SignedHGTScorer(
            in_dim=oracle.feature_dim,
            hidden_dim=cfg["base_scorer"]["hidden_dim"],
            num_heads=cfg["base_scorer"]["num_heads"],
            dropout=cfg["base_scorer"]["dropout"],
        )
        tr_rng = np.random.default_rng(seed + 101)
        tr_perm = tr_rng.permutation(oracle.train_genes)
        n_fit = int(len(tr_perm) * 0.8)
        tr_fit, tr_val = tr_perm[:n_fit], tr_perm[n_fit:]
        verify_oracle_integrity(
            oracle, train_fit_genes=tr_fit, val_genes=tr_val, context=f"run_stage3_v3_2_t2d_15seed:seed={seed}"
        )
        scorer, sm = train_base_scorer(
            scorer, oracle.node_features, oracle.node_type, oracle.obs_edges_0,
            tr_fit, tr_val, oracle.label_2609,
            cfg["base_scorer"], device,
        )
        ref_edges = oracle.get_full_reference_edges()
        cand_logits_full, _ = predict_logits(scorer, oracle.node_features, oracle.node_type, ref_edges, oracle.cand_genes, device)
        cand_logits_0, _ = predict_logits(scorer, oracle.node_features, oracle.node_type, oracle.obs_edges_0, oracle.cand_genes, device)
        j50_0 = jaccard_topk(cand_logits_0, cand_logits_full, 50)

        validate_gene_splits(oracle.train_genes, oracle.cal_genes, oracle.cand_genes)
        allowed = oracle.train_genes
        forbidden_genes = np.concatenate([oracle.cal_genes, oracle.cand_genes])
        tr_data, va_data = build_masked_edge_replay_data(
            oracle.obs_edges_0, ego_0, scorer, allowed,
            tissue_range=(oracle.tissue_offset, oracle.tissue_offset + len(oracle.obs_tissues)),
            node_ancestry=oracle.node_ancestry,
            device=device, seed=seed, max_pos_edges=4000, neg_null_ratio=0.30,
            forbidden_genes=forbidden_genes,
        )
        wm = CEFWWorldModel(ego_dim=ego_0.ego_dim, embed_dim=64, hidden_dim=128)
        wm, wm_val = train_cefw_world_model(wm, tr_data, va_data, cfg["world_model"], device)
        jepa = EMAGraphJEPA(ego_dim=ego_0.ego_dim, embed_dim=64, hidden_dim=128)
        jepa, jepa_val = train_ema_jepa_baseline(jepa, tr_data, va_data, cfg["jepa_baseline"], device)
        go_model = VariationalEIGProxy(ego_dim=ego_0.ego_dim, latent_dim=32, hidden_dim=96)
        go_model = train_go_cbed_proxy(
            go_model, tr_data, ego_0.get_ego_summaries(oracle.train_genes.tolist()),
            oracle.label_2609[oracle.train_genes], {"lr": 0.003, "epochs": 30, "beta_kl": 0.05}, device,
        )
        go_init = {k: v.detach().cpu().clone() for k, v in go_model.state_dict().items()}
        wm_audits.append({"seed": seed, "cefw_val": wm_val, "jepa_val": jepa_val})

        seed_pol = {}
        for pol in policies:
            ep = run_episode(
                pol, oracle, scorer, wm, jepa, go_init,
                delta_res_std=max(wm_val["delta_res_std"], 0.15),
                cand_logits_full=cand_logits_full, cfg=cfg, device=device, seed=seed,
                record_flips=(pol == "cefw_act"),
            )
            if ep["flip_events"]:
                all_flip_events.extend(ep["flip_events"])
            ep.pop("flip_events", None)
            seed_pol[pol] = ep

    all_seeds = {str(seed): r["seed_result"] for seed, r in zip(seeds, pool_res.results)}
    wm_audits = [r["wm_audit"] for r in pool_res.results]
    all_flip_events = [fl for r in pool_res.results for fl in r["flips"]]

    T = int(cfg["acquisition"]["rounds"])
    g_names_list = list(STRATA_NAMES.values())
    agg = {}
    for pol in policies:
        eps = [all_seeds[str(s)]["policies"][pol] for s in seeds]
        rc = []
        for r_i in range(T + 1):
            rows = [e["rounds"][r_i] for e in eps]
            rc.append({
                "round": r_i,
                "cum_queried": rows[0]["cum_queried"],
                "top50_jaccard_mean": round(float(np.mean([x["top50_jaccard"] for x in rows])), 4),
                "top50_jaccard_std": round(float(np.std([x["top50_jaccard"] for x in rows])), 4),
                "top50_kendall_mean": round(float(np.mean([x["top50_kendall_tau"] for x in rows])), 4),
                "precision_at_50_2612_mean": round(float(np.mean([x["precision_at_50_2612"] for x in rows])), 4),
                "ndcg_at_50_2612_mean": round(float(np.mean([x["ndcg_at_50_2612"] for x in rows])), 4),
                "witness_precision_mean": round(float(np.mean([x["witness_precision"] for x in rows])), 4),
                "top50_witness_precision_mean": round(float(np.mean([x["top50_witness_precision"] for x in rows])), 4),
                "coverage_mean": round(float(np.mean([x["empirical_coverage"] for x in rows])), 4),
                "naive_coverage_mean": round(float(np.mean([x["naive_coverage"] for x in rows])), 4),
                "tv_coverage_mean": round(float(np.mean([x["tv_coverage"] for x in rows])), 4),
                "worst_stratum_under_coverage_mean": round(float(np.mean([x["worst_stratum_under_coverage"] for x in rows])), 4),
                "worst_group_gap_mean": round(float(np.mean([x["worst_group_gap"] for x in rows])), 4),
                "group_coverages_mean": {
                    gn: round(float(np.mean([x["group_coverages"][gn] for x in rows if gn in x["group_coverages"]])), 4)
                    for gn in g_names_list
                },
            })
        agg[pol] = {
            "aussc_jaccard50_mean": round(float(np.mean([e["aussc_jaccard50"] for e in eps])), 4),
            "aussc_jaccard50_std": round(float(np.std([e["aussc_jaccard50"] for e in eps])), 4),
            "aussc_kendall50_mean": round(float(np.mean([e["aussc_kendall50"] for e in eps])), 4),
            "aussc_kendall50_std": round(float(np.std([e["aussc_kendall50"] for e in eps])), 4),
            "final_jaccard50_mean": round(float(np.mean([e["final_jaccard50"] for e in eps])), 4),
            "final_jaccard50_std": round(float(np.std([e["final_jaccard50"] for e in eps])), 4),
            "final_kendall50_mean": round(float(np.mean([e["final_kendall50"] for e in eps])), 4),
            "final_kendall50_std": round(float(np.std([e["final_kendall50"] for e in eps])), 4),
            "aussc_precision50_2612_mean": round(float(np.mean([e["aussc_precision50_2612"] for e in eps])), 4),
            "aussc_ndcg50_2612_mean": round(float(np.mean([e["aussc_ndcg50_2612"] for e in eps])), 4),
            "final_precision50_2612_mean": round(float(np.mean([e["final_precision50_2612"] for e in eps])), 4),
            "final_ndcg50_2612_mean": round(float(np.mean([e["final_ndcg50_2612"] for e in eps])), 4),
            "final_new_2612_hits_at_50_mean": round(float(np.mean([e["final_new_2612_hits_at_50"] for e in eps])), 2),
            "final_chembl_hits_at_50_mean": round(float(np.mean([e["final_chembl_hits_at_50"] for e in eps])), 2),
            "final_auprc_2612_mean": round(float(np.mean([e["final_auprc_2612"] for e in eps])), 4),
            "final_auroc_2612_mean": round(float(np.mean([e["final_auroc_2612"] for e in eps])), 4),
            "assays_to_j80_per_seed": [e["assays_to_j80"] for e in eps],
            "final_witness_precision_mean": round(float(np.mean([e["final_witness_precision"] for e in eps])), 4),
            "final_top50_witness_precision_mean": round(float(np.mean([e["final_top50_witness_precision"] for e in eps])), 4),
            "final_top50_witness_precision_std": round(float(np.std([e["final_top50_witness_precision"] for e in eps])), 4),
            "min_coverage_all_seeds": round(float(min(e["min_coverage"] for e in eps)), 4),
            "max_coverage_all_seeds": round(float(max(e["max_coverage"] for e in eps)), 4),
            "mean_coverage_all_seeds": round(float(np.mean([e["mean_coverage"] for e in eps])), 4),
            "mean_under_coverage": round(float(np.mean([e["mean_under_coverage"] for e in eps])), 4),
            "max_under_coverage": round(float(max(e["max_under_coverage"] for e in eps)), 4),
            "mean_worst_stratum_under_coverage": round(float(np.mean([e["mean_worst_stratum_under_coverage"] for e in eps])), 4),
            "mean_csa_dep_low_under_coverage": round(float(np.mean([e["mean_csa_dep_low_under_coverage"] for e in eps])), 4),
            "min_naive_coverage_all_seeds": round(float(min(e["min_naive_coverage"] for e in eps)), 4),
            "mean_naive_under_coverage": round(float(np.mean([e["mean_naive_under_coverage"] for e in eps])), 4),
            "mean_worst_group_gap": round(float(np.mean([e["mean_worst_group_gap"] for e in eps])), 4),
            "round_0_group_coverages_mean": rc[0]["group_coverages_mean"],
            "final_group_coverages_mean": rc[-1]["group_coverages_mean"],
            "round_curves": rc,
        }

    elapsed = time.perf_counter() - t0
    rss_gb = psutil.Process(os.getpid()).memory_info().rss / (1024 ** 3)
    telemetry = gpu_telemetry_dict(pool_res)

    res = {
        "stage": "3_v3_2_t2d_15seed",
        "disease": "MONDO_0005148_type_2_diabetes",
        "calibrator": "finite_sample_mondrian_degree_x_csa_plus_tv_decay_gamma_0.95",
        "seeds": seeds,
        "elapsed_sec": round(elapsed, 2),
        "peak_rss_gb": round(rss_gb, 4),
        **telemetry,
        "world_model_audit": wm_audits,
        "aggregate_by_policy": agg,
        "per_seed_results": all_seeds,
        "cefw_flip_events": all_flip_events,
    }
    out_dir = ROOT / "cefw_act" / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / args.out_name).write_text(json.dumps(res, indent=2))
    print(f"\n[Stage 3 v3.2 T2D] DONE in {elapsed:.1f}s | VRAM={telemetry['peak_vram_gb']:.3f} GB | per_gpu={telemetry['per_gpu_peak_vram_gb']} | flips logged={len(all_flip_events)}")
    for pol in ["cefw_act", "entropy", "jepa", "random", "bald", "go_cbed"]:
        a = agg[pol]
        print(
            f"  [{pol:8s}] AUSSC_J={a['aussc_jaccard50_mean']:.4f}±{a['aussc_jaccard50_std']:.4f} "
            f"KT={a['aussc_kendall50_mean']:.4f} P@50={a['final_precision50_2612_mean']:.4f} "
            f"NDCG@50={a['final_ndcg50_2612_mean']:.4f} t50W={a['final_top50_witness_precision_mean']:.4f} "
            f"gW={a['final_witness_precision_mean']:.4f} cov=[{a['min_coverage_all_seeds']:.4f},{a['max_coverage_all_seeds']:.4f}] "
            f"wsUCov={a['mean_worst_stratum_under_coverage']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
