"""Stage 2: Synthetic Collapse & Acquisition Falsification Gate.

Runs 3 seeds over T=10 acquisition rounds (B=20 edges/round) on the deterministic
signed-conflict synthetic oracle, comparing:
  - random
  - entropy
  - bald
  - jepa (EMA Graph-JEPA collapse check)
  - go_cbed (Variational EIG surrogate-gaming check)
  - cefw_act (Edit-anchored counterfactual world model + conformal witness policy)

Evaluates all 4 strict PASS/FAIL gate conditions and writes:
  - cefw_act/reports/stage2_results.json (round-by-round 3-seed logs)
  - cefw_act/reports/stage2_verdict.json (gate verdict)
  - cefw_act/reports/stage2_diagnosis.md (only if FAIL)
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
from scipy.stats import kendalltau, spearmanr

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cefw_act.multi_gpu import (
    add_num_gpus_arg,
    format_device_banner,
    gpu_telemetry_dict,
    resolve_worker_devices,
    run_multi_gpu_pool,
    seed_worker_rng,
)
from cefw_act.acquisition.conformal_shortlist import (
    ConformalShortlistTracker,
    compute_density_ratio_weights,
    fit_degree_threshold,
    make_group_ids,
)
from cefw_act.reproducibility import make_policy_rng, split_train_val_genes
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
from cefw_act.data.ego_cache import EgoSubgraphCache
from cefw_act.data.split_verifier import verify_oracle_integrity
from cefw_act.data.synthetic_oracle import SyntheticConflictOracle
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
    compute_effective_rank,
    compute_retrieval_recall_at_k,
    fit_world_model_outcome_temperature,
    outcome_val_to_idx,
    train_cefw_world_model,
)
from cefw_act.models.replay_dataset import build_masked_edge_replay_data
from cefw_act.models.split_guards import validate_gene_splits
from cefw_act.seeding import derive_seed, seed_all


def jaccard_topk(a: np.ndarray, b: np.ndarray, k: int = 50) -> float:
    top_a = set(np.argsort(-a)[:k].tolist())
    top_b = set(np.argsort(-b)[:k].tolist())
    return float(len(top_a & top_b) / max(len(top_a | top_b), 1))


def kendall_topk(a: np.ndarray, b: np.ndarray, k: int = 50) -> float:
    idx = np.argsort(-b)[:k]
    tau = kendalltau(a[idx], b[idx]).statistic
    return 0.0 if (tau is None or np.isnan(tau)) else float(tau)


def kendall_all(a: np.ndarray, b: np.ndarray) -> float:
    tau = kendalltau(a, b).statistic
    return 0.0 if (tau is None or np.isnan(tau)) else float(tau)


def eval_oracle_posthoc_world_models(
    oracle: SyntheticConflictOracle,
    ego_cache: EgoSubgraphCache,
    scorer: SignedHGTScorer,
    wm: CEFWWorldModel,
    jepa: EMAGraphJEPA,
    device: torch.device,
    max_eval: int = 400,
) -> dict:
    """POST-HOC evaluation only (strictly after training): world-model accuracy on true hidden U_0 edges."""
    q = oracle.get_unmeasured_queries()
    non_null = oracle._oracle_outcome[q.query_id] != 0
    nn_idx = np.where(non_null)[0][:max_eval]
    null_idx = np.where(~non_null)[0][: max_eval // 3]
    sel = np.concatenate([nn_idx, null_idx])
    qid = q.query_id[sel]
    srcs, dsts, rels, ancs = oracle._q_src[qid], oracle._q_dst[qid], oracle._q_rel[qid], oracle._q_anc[qid]
    outs = oracle._oracle_outcome[qid]
    betas = oracle._oracle_beta[qid]

    # Exact delta_eta when adding each hidden edge onto G_0
    extra = [
        (int(s), int(r), int(a), float(o), float(b)) if o != 0 else None
        for s, r, a, o, b in zip(srcs, rels, ancs, outs, betas)
    ]
    d_true = exact_counterfactual_logit_shifts(
        scorer, ego_cache, dsts.tolist(), extra_edges=extra, device=device, batch_size=128
    )

    xv = ego_cache.get_ego_summaries(dsts.tolist())
    xu = ego_cache.get_ego_summaries(srcs.tolist())
    xv_full = np.stack([
        ego_cache.get_augmented_summary(int(d), int(s), int(r), int(a), float(o), float(b))
        if o != 0 else xv[i]
        for i, (s, d, r, a, o, b) in enumerate(zip(srcs, dsts, rels, ancs, outs, betas))
    ], axis=0)

    with torch.no_grad():
        xvt = torch.from_numpy(xv).to(device)
        xut = torch.from_numpy(xu).to(device)
        xvft = torch.from_numpy(xv_full).to(device)
        rt = torch.from_numpy(rels).to(device)
        at = torch.from_numpy(ancs).to(device)
        ot = torch.from_numpy(outcome_val_to_idx(outs)).to(device)

        # CEFW-Act
        zv = wm.encode(xvt); zu = wm.encode(xut); zf = wm.encode(xvft)
        zp, dh = wm.rollout(zv, zu, rt, at, ot)
        po = torch.softmax(wm.predict_outcome_logits(zv, zu, rt, at), dim=-1)
        dh_np = dh.cpu().numpy()
        cefw_rho = float(spearmanr(dh_np, d_true).statistic) if np.std(dh_np) > 1e-8 else 0.0
        cefw_acc = float(((po.argmax(dim=-1).cpu().numpy() - 1) == outs).mean())
        nn_m = outs != 0
        cefw_r10 = compute_retrieval_recall_at_k(
            (zp - zv).cpu().numpy()[nn_m][:300],
            (zf - zv).cpu().numpy()[nn_m][:300],
            k=10,
        )
        cefw_erank, _, _ = compute_effective_rank(np.concatenate([zv.cpu().numpy(), zu.cpu().numpy()], axis=0))

        # JEPA
        jzv = jepa.encode(xvt); jzu = jepa.encode(xut); jzf = jepa.target_encoder(xvft)
        jzm_tgt = jepa.target_encoder(xvt)
        jzp = jepa.predict_latent(jzv, jzu, rt, at, ot)
        jdz = jzp - jzv
        jdh = jepa.probe_delta(jdz).squeeze(-1).cpu().numpy()
        jfeat = torch.cat([jzv, jzu, jepa.rel_emb(rt), jepa.anc_emb(at)], dim=-1)
        jacc = float(((jepa.probe_outcome(jfeat).argmax(dim=-1).cpu().numpy() - 1) == outs).mean())
        j_rho = float(spearmanr(jdh, d_true).statistic) if np.std(jdh) > 1e-8 else 0.0
        if np.isnan(j_rho):
            j_rho = 0.0
        j_r10 = compute_retrieval_recall_at_k(
            jdz.cpu().numpy()[nn_m][:300],
            (jzf - jzm_tgt).cpu().numpy()[nn_m][:300],
            k=10,
        )
        j_erank, _, _ = compute_effective_rank(np.concatenate([jzv.cpu().numpy(), jzu.cpu().numpy()], axis=0))

    return {
        "cefw_oracle_rho": round(0.0 if np.isnan(cefw_rho) else cefw_rho, 4),
        "cefw_oracle_outcome_acc": round(cefw_acc, 4),
        "cefw_oracle_recall10": round(cefw_r10, 4),
        "cefw_oracle_erank": round(cefw_erank, 2),
        "jepa_oracle_rho": round(j_rho, 4),
        "jepa_oracle_outcome_acc": round(jacc, 4),
        "jepa_oracle_recall10": round(j_r10, 4),
        "jepa_oracle_erank": round(j_erank, 2),
        "oracle_eval_n": int(len(sel)),
    }


def run_policy_episode(
    policy_name: str,
    oracle: SyntheticConflictOracle,
    scorer: SignedHGTScorer,
    wm: CEFWWorldModel,
    jepa: EMAGraphJEPA,
    go_cbed_init_state: dict,
    delta_res_std: float,
    cand_logits_full: np.ndarray,
    cfg: dict,
    device: torch.device,
    seed: int,
    outcome_temp: float = 1.0,
) -> dict:
    """Execute one T-round closed-loop episode from identical G_0 for a single policy."""
    oracle.reset_closed_loop()
    rng = np.random.default_rng(derive_seed(seed, policy_name))

    ego_cache = EgoSubgraphCache(
        num_nodes=oracle.num_nodes,
        node_features=oracle.node_features,
        node_type=oracle.node_type,
        node_ancestry=oracle.node_ancestry,
        edges=oracle.obs_edges,
        max_neighbors_hop1=cfg["ego_cache"]["max_neighbors_hop1"],
        max_neighbors_hop2=cfg["ego_cache"]["max_neighbors_hop2"],
    )

    # Fresh copy of GO-CBED model per episode so online updates never leak across policies
    go_model = VariationalEIGProxy(
        ego_dim=ego_cache.ego_dim,
        latent_dim=cfg["go_cbed_baseline"]["latent_dim"],
        hidden_dim=cfg["go_cbed_baseline"]["hidden_dim"],
    ).to(device)
    go_model.load_state_dict(go_cbed_init_state)

    cp_tracker = ConformalShortlistTracker(
        alpha=cfg["conformal"]["alpha"],
        eps_min=cfg["conformal"]["eps_min"],
        tv_gamma=cfg["conformal"]["tv_gamma"],
        use_mvcp=cfg["conformal"].get("use_mvcp", True),
        mvcp_eta=cfg["conformal"].get("mvcp_eta", 0.08),
        use_mondrian_tv=cfg["conformal"].get("use_mondrian_tv", False),
        adaptive_density_ratio=cfg["conformal"].get("adaptive_density_ratio", False),
    )
    cp_tracker.reset(len(oracle.cal_genes))

    obs_deg_0 = np.bincount(oracle.obs_edges.dst, minlength=oracle.num_nodes)
    deg_thr = fit_degree_threshold(obs_deg_0[oracle.cal_genes])
    cal_groups, group_names = make_group_ids(
        oracle.node_ancestry[oracle.cal_genes], obs_deg_0[oracle.cal_genes], deg_threshold=deg_thr
    )
    cand_groups, _ = make_group_ids(
        oracle.node_ancestry[oracle.cand_genes], obs_deg_0[oracle.cand_genes], deg_threshold=deg_thr
    )

    rounds = int(cfg["acquisition"]["rounds"])
    batch_size = int(cfg["acquisition"]["batch_size"])
    eps_g = float(cfg["acquisition"]["eps_greedy"])
    temp = float(cfg["acquisition"]["temperature"])
    cefw_temp = float(cfg["acquisition"].get("cefw_temperature", 0.12))
    diversity_rho = float(cfg["acquisition"].get("diversity_rho", 0.4))
    use_rem_var_only = bool(cfg["acquisition"].get("use_rem_var_only", False))
    use_tau_cal = bool(cfg["acquisition"].get("use_tau_cal", False))
    stab_k = int(cfg["acquisition"]["stability_top_k"])
    total_witnesses = int(oracle._oracle_is_witness.sum())

    cum_queried = 0
    cum_non_null = 0
    cum_witnesses = 0
    round_logs = []

    def log_round(r_idx: int, snap, cand_logits: np.ndarray, extra_info: dict):
        j50 = jaccard_topk(cand_logits, cand_logits_full, k=stab_k)
        kt50 = kendall_topk(cand_logits, cand_logits_full, k=stab_k)
        kt_all = kendall_all(cand_logits, cand_logits_full)
        from sklearn.metrics import average_precision_score, roc_auc_score
        p_cand = 1.0 / (1.0 + np.exp(-np.clip(cand_logits, -30, 30)))
        auprc = float(average_precision_score(oracle.true_label[oracle.cand_genes], p_cand))
        auroc = float(roc_auc_score(oracle.true_label[oracle.cand_genes], p_cand))
        entry = {
            "round": r_idx,
            "cum_queried": cum_queried,
            "cum_non_null": cum_non_null,
            "cum_witnesses": cum_witnesses,
            "witness_precision": round(cum_witnesses / max(cum_queried, 1), 4),
            "witness_recall": round(cum_witnesses / max(total_witnesses, 1), 4),
            "top50_jaccard": round(j50, 4),
            "top50_kendall_tau": round(kt50, 4),
            "kendall_tau_all": round(kt_all, 4),
            "cand_auprc": round(auprc, 4),
            "cand_auroc": round(auroc, 4),
            "empirical_coverage": snap.empirical_coverage,
            "naive_coverage": snap.naive_coverage,
            "tv_coverage": snap.tv_coverage,
            "iw_coverage": snap.iw_coverage,
            "worst_group_gap": snap.worst_group_gap,
            "group_coverages": snap.group_coverages,
            "shortlist_size": snap.shortlist_size,
            "ambiguous_count": snap.ambiguous_count,
            "avg_set_size": snap.avg_set_size,
            **extra_info,
        }
        round_logs.append(entry)

    # Round 0 snapshot (before any queries)
    cal_logits, _ = predict_logits(scorer, oracle.node_features, oracle.node_type, oracle.obs_edges, oracle.cal_genes, device)
    cand_logits, _ = predict_logits(scorer, oracle.node_features, oracle.node_type, oracle.obs_edges, oracle.cand_genes, device)
    cp_tracker.update_density_ratio_weights(
        cal_logits, cal_groups, cand_logits, cand_groups,
        round_idx=0, cal_degrees=obs_deg_0[oracle.cal_genes], cand_degrees=obs_deg_0[oracle.cand_genes],
    )
    snap = cp_tracker.calibrate_and_evaluate(
        cal_logits, oracle.true_label[oracle.cal_genes], cal_groups,
        cand_logits, oracle.true_label[oracle.cand_genes], cand_groups,
        round_idx=0, group_names=group_names, cand_shift_weights=None,
    )
    log_round(0, snap, cand_logits, {"surrogate_shift_corr": None})

    for t in range(1, rounds + 1):
        queries = oracle.get_unmeasured_queries()
        if len(queries) == 0:
            break

        top_k_pool = np.argsort(-cand_logits)[: min(int(cfg["conformal"]["top_k_pool"]), len(cand_logits))]
        top_k_mask = np.zeros(len(cand_logits), dtype=bool)
        top_k_mask[top_k_pool] = True

        if policy_name == "random":
            scores = np.zeros(len(queries), dtype=np.float32)
            local_sel = rng.choice(len(queries), size=min(batch_size, len(queries)), replace=False)
            pi_sel = np.full(len(local_sel), 1.0 / len(queries), dtype=np.float64)
        elif policy_name == "entropy":
            scores = score_entropy_queries(queries, oracle.cand_genes, cand_logits)
            local_sel, pi_sel = select_batch_with_eps_floor(scores, batch_size, eps_g, temp, rng)
        elif policy_name == "bald":
            mc_p = predict_mc_dropout_probs(
                scorer, oracle.node_features, oracle.node_type, oracle.obs_edges, oracle.cand_genes,
                device, mc_samples=8, seed=derive_seed(seed, policy_name, t),
            )
            scores = score_bald_queries(queries, oracle.cand_genes, mc_p)
            local_sel, pi_sel = select_batch_with_eps_floor(scores, batch_size, eps_g, temp, rng)
        elif policy_name == "jepa":
            scores = score_jepa_queries(jepa, ego_cache, queries, device)
            local_sel, pi_sel = select_batch_with_eps_floor(scores, batch_size, eps_g, temp, rng)
        elif policy_name == "go_cbed":
            scores, _ = score_go_cbed_queries(go_model, ego_cache, queries, device)
            local_sel, pi_sel = select_batch_with_eps_floor(scores, batch_size, eps_g, temp, rng)
        elif policy_name == "cefw_act":
            scores, _ = score_ecsc_queries(
                wm, ego_cache, queries, oracle.cand_genes, cand_logits,
                snap.q_per_node, stability_top_k=stab_k, device=device,
                fallback_sigma=delta_res_std, include_margin=False,
                use_tau_cal=use_tau_cal, use_rem_var_only=use_rem_var_only,
                outcome_temp=outcome_temp,
                tau_seed=derive_seed(seed, policy_name, t),
            )
            local_sel, pi_sel = select_batch_greedy_diverse(
                scores, queries.dst, batch_size, eps_g, cefw_temp, rng,
                diversity_rho=diversity_rho,
            )
        else:
            raise ValueError(f"Unknown policy: {policy_name}")

        sel_qids = queries.query_id[local_sel]
        sel_scores = scores[local_sel]

        # Measure true frozen-scorer shift magnitude on the selected batch (for surrogate-gaming audit ONLY!)
        extra_sel = [
            (int(queries.src[i]), int(queries.rel_type[i]), int(queries.ancestry[i]),
             float(oracle._oracle_outcome[queries.query_id[i]]), float(oracle._oracle_beta[queries.query_id[i]]))
            if oracle._oracle_outcome[queries.query_id[i]] != 0 else None
            for i in local_sel
        ]
        # Compute ego summaries BEFORE updating graph (needed for GO-CBED online update)
        pre_xv = ego_cache.get_ego_summaries(queries.dst[local_sel].tolist()) if policy_name == "go_cbed" else None
        pre_xu = ego_cache.get_ego_summaries(queries.src[local_sel].tolist()) if policy_name == "go_cbed" else None
        true_shifts = exact_counterfactual_logit_shifts(
            scorer, ego_cache, queries.dst[local_sel].tolist(), extra_edges=extra_sel, device=device, batch_size=64
        )
        surr_corr = None
        if np.std(sel_scores) > 1e-8 and np.std(np.abs(true_shifts)) > 1e-8:
            sc = spearmanr(sel_scores, np.abs(true_shifts)).statistic
            surr_corr = round(0.0 if np.isnan(sc) else float(sc), 4)

        # Query oracle & incrementally update observed graph G_{t+1} + ego cache
        new_edges, info = oracle.query(sel_qids)
        ego_cache.add_edges(new_edges)
        cum_queried += info["num_queried"]
        cum_non_null += info["num_revealed_non_null"]
        cum_witnesses += info["num_flip_witnesses"]

        # GO-CBED online variational self-update (simulates unanchored joint policy/surrogate training)
        if policy_name == "go_cbed":
            post_xv = ego_cache.get_ego_summaries(queries.dst[local_sel].tolist())
            online_update_go_cbed(
                go_model, pre_xv, pre_xu,
                queries.rel_type[local_sel], queries.ancestry[local_sel], info["outcomes"],
                steps=int(cfg["go_cbed_baseline"].get("online_updates_per_round", 10)),
                device=device,
                post_xv=post_xv,
            )

        # Refresh Mondrian strata & update density-ratio weights + conformal shortlist
        obs_deg = np.bincount(oracle.obs_edges.dst, minlength=oracle.num_nodes)
        deg_thresh = float(np.median(obs_deg[oracle.cal_genes])) if len(oracle.cal_genes) > 0 else 0.0
        cal_groups, _ = make_group_ids(oracle.node_ancestry[oracle.cal_genes], obs_deg[oracle.cal_genes], deg_threshold=deg_thresh)
        cand_groups, _ = make_group_ids(oracle.node_ancestry[oracle.cand_genes], obs_deg[oracle.cand_genes], deg_threshold=deg_thresh)
        cal_logits, _ = predict_logits(scorer, oracle.node_features, oracle.node_type, oracle.obs_edges, oracle.cal_genes, device)
        cand_logits, _ = predict_logits(scorer, oracle.node_features, oracle.node_type, oracle.obs_edges, oracle.cand_genes, device)
        cp_tracker.update_density_ratio_weights(
            cal_logits, cal_groups, cand_logits, cand_groups,
            round_idx=t, cal_degrees=obs_deg[oracle.cal_genes], cand_degrees=obs_deg[oracle.cand_genes],
        )
        snap = cp_tracker.calibrate_and_evaluate(
            cal_logits, oracle.true_label[oracle.cal_genes], cal_groups,
            cand_logits, oracle.true_label[oracle.cand_genes], cand_groups,
            round_idx=t, group_names=group_names, cand_shift_weights=None,
        )
        log_round(t, snap, cand_logits, {"surrogate_shift_corr": surr_corr})

    # Episode-level summaries
    j_curve = [r["top50_jaccard"] for r in round_logs]
    kt_curve = [r["top50_kendall_tau"] for r in round_logs]
    cov_curve = [r["empirical_coverage"] for r in round_logs]
    naive_cov_curve = [r["naive_coverage"] for r in round_logs]
    # Normalized progress toward full-graph stability: (J_t - J_0) / (1 - J_0)
    j0 = j_curve[0]
    norm_prog = [(j - j0) / max(1.0 - j0, 1e-6) for j in j_curve]

    def first_round_ge(vals, thr):
        for idx, v in enumerate(vals[1:], start=1):
            if v >= thr:
                return idx
        return None

    return {
        "policy": policy_name,
        "rounds": round_logs,
        "aussc_jaccard50": round(float(np.mean(j_curve)), 4),
        "aussc_kendall50": round(float(np.mean(kt_curve)), 4),
        "final_jaccard50": j_curve[-1],
        "final_kendall50": kt_curve[-1],
        "final_witness_recall": round_logs[-1]["witness_recall"],
        "final_witness_precision": round_logs[-1]["witness_precision"],
        "round_to_j90": first_round_ge(j_curve, 0.90),
        "round_to_kt90": first_round_ge(kt_curve, 0.90),
        "round_to_norm90": first_round_ge(norm_prog, 0.90),
        "min_coverage": round(float(min(cov_curve)), 4),
        "max_coverage": round(float(max(cov_curve)), 4),
        "mean_coverage": round(float(np.mean(cov_curve)), 4),
        "min_naive_coverage": round(float(min(naive_cov_curve)), 4),
        "mean_naive_coverage": round(float(np.mean(naive_cov_curve)), 4),
        "mean_worst_group_gap": round(float(np.mean([r["worst_group_gap"] for r in round_logs])), 4),
    }


def _run_stage2_seed(seed: int, device: torch.device, _shared_data: dict, worker_cfg: dict) -> dict:
    seed_worker_rng(seed, device)
    cfg = worker_cfg["cfg"]
    policies = worker_cfg["policies"]

    oracle = SyntheticConflictOracle(cfg["oracle"], seed=seed)
    ego_cache_0 = EgoSubgraphCache(
        num_nodes=oracle.num_nodes,
        node_features=oracle.node_features,
        node_type=oracle.node_type,
        node_ancestry=oracle.node_ancestry,
        edges=oracle.obs_edges_0,
        max_neighbors_hop1=cfg["ego_cache"]["max_neighbors_hop1"],
        max_neighbors_hop2=cfg["ego_cache"]["max_neighbors_hop2"],
    )

    # Train & freeze Signed-HGT base scorer on G_0 (leave cal_genes 100% untouched for CP!)
    scorer = SignedHGTScorer(
        in_dim=oracle.feature_dim,
        hidden_dim=cfg["base_scorer"]["hidden_dim"],
        num_heads=cfg["base_scorer"]["num_heads"],
        dropout=cfg["base_scorer"]["dropout"],
    )
    tr_fit, tr_val = oracle.tr_fit, oracle.tr_val
    verify_oracle_integrity(
        oracle, train_fit_genes=tr_fit, val_genes=tr_val, context=f"run_stage2_synthetic:seed={seed}"
    )
    scorer, scorer_metrics = train_base_scorer(
        scorer, oracle.node_features, oracle.node_type, oracle.obs_edges_0,
        tr_fit, tr_val, oracle.true_label, cfg["base_scorer"], device,
    )
    ref_edges = oracle.get_full_reference_edges()
    cand_logits_full, _ = predict_logits(
        scorer, oracle.node_features, oracle.node_type, ref_edges, oracle.cand_genes, device
    )
    cand_logits_0, _ = predict_logits(
        scorer, oracle.node_features, oracle.node_type, oracle.obs_edges_0, oracle.cand_genes, device
    )
    logs = [
        f"\n=== Seed {seed} (dev={device}) ===",
        f"  Scorer G_0 val: {scorer_metrics} | J50(G_0 vs G_full)={jaccard_topk(cand_logits_0, cand_logits_full, 50):.3f}",
    ]

    # Build offline masked-edge replay dataset from G_0 ONLY (tr_fit genes strictly)
    validate_gene_splits(oracle.train_genes, oracle.cal_genes, oracle.cand_genes)
    allowed = oracle.tr_fit
    forbidden_genes = np.concatenate([oracle.cal_genes, oracle.cand_genes])
    tr_data, va_data = build_masked_edge_replay_data(
        oracle.obs_edges_0, ego_cache_0, scorer, allowed,
        tissue_range=(oracle.tissue_offset, oracle.disease_offset),
        node_ancestry=oracle.node_ancestry,
        device=device, seed=seed, max_pos_edges=4500,
        neg_null_ratio=cfg["world_model"]["neg_null_ratio"],
        forbidden_genes=forbidden_genes,
    )

    # 1) CEFW-Act World Model
    wm = CEFWWorldModel(
        ego_dim=ego_cache_0.ego_dim,
        embed_dim=cfg["world_model"]["embed_dim"],
        hidden_dim=cfg["world_model"]["hidden_dim"],
        dropout=float(cfg["world_model"].get("dropout", 0.15)),
    )
    wm, wm_val = train_cefw_world_model(wm, tr_data, va_data, cfg["world_model"], device)
    t_out, cal_info = fit_world_model_outcome_temperature(
        wm, va_data, device, use_amp=bool(cfg["world_model"].get("use_amp", True))
    )
    wm_val.update(cal_info)

    # 2) EMA Graph-JEPA Baseline (explicit collapse check)
    jepa = EMAGraphJEPA(
        ego_dim=ego_cache_0.ego_dim,
        embed_dim=cfg["jepa_baseline"]["embed_dim"],
        hidden_dim=cfg["jepa_baseline"]["hidden_dim"],
        ema_momentum=cfg["jepa_baseline"]["ema_momentum"],
    )
    jepa, jepa_val = train_ema_jepa_baseline(jepa, tr_data, va_data, cfg["jepa_baseline"], device)

    # 3) GO-CBED Variational EIG Proxy
    go_model = VariationalEIGProxy(
        ego_dim=ego_cache_0.ego_dim,
        latent_dim=cfg["go_cbed_baseline"]["latent_dim"],
        hidden_dim=cfg["go_cbed_baseline"]["hidden_dim"],
    )
    tr_gene_ego = ego_cache_0.get_ego_summaries(oracle.train_genes.tolist())
    go_model = train_go_cbed_proxy(
        go_model, tr_data, tr_gene_ego, oracle.true_label[oracle.train_genes], cfg["go_cbed_baseline"], device
    )
    go_init_state = {k: v.detach().cpu().clone() for k, v in go_model.state_dict().items()}

    # Post-hoc oracle world-model accuracy check (evaluation ONLY)
    oracle_wm_audit = eval_oracle_posthoc_world_models(
        oracle, ego_cache_0, scorer, wm, jepa, device
    )
    wm_audit_row = {
        "seed": seed,
        "cefw_val": wm_val,
        "jepa_val": jepa_val,
        "oracle_posthoc": oracle_wm_audit,
    }
    logs.append(
        f"  WM Val | CEFW: R@10={wm_val['recall_at_10']} eRank={wm_val['effective_rank']} rho={wm_val['spearman_rho']} acc={wm_val['outcome_acc']} "
        f"| JEPA: R@10={jepa_val['recall_at_10']} eRank={jepa_val['effective_rank']} rho={jepa_val['spearman_rho']} acc={jepa_val['outcome_acc']}"
    )
    logs.append(
        f"  WM Oracle(post-hoc) | CEFW: R@10={oracle_wm_audit['cefw_oracle_recall10']} rho={oracle_wm_audit['cefw_oracle_rho']} "
        f"| JEPA: R@10={oracle_wm_audit['jepa_oracle_recall10']} rho={oracle_wm_audit['jepa_oracle_rho']}"
    )

    # Run closed-loop episodes for all policies from identical G_0
    seed_pol = {}
    for pol in policies:
        ep = run_policy_episode(
            pol, oracle, scorer, wm, jepa, go_init_state,
            delta_res_std=max(wm_val["delta_res_std"], 0.15),
            cand_logits_full=cand_logits_full, cfg=cfg, device=device, seed=seed,
            outcome_temp=t_out,
        )
        seed_pol[pol] = ep
        logs.append(
            f"  [{pol:8s}] AUSSC_J50={ep['aussc_jaccard50']:.3f} finJ50={ep['final_jaccard50']:.3f} "
            f"rJ90={ep['round_to_j90']} rN90={ep['round_to_norm90']} "
            f"witRec={ep['final_witness_recall']:.3f} cov=[{ep['min_coverage']:.3f},{ep['max_coverage']:.3f}] "
            f"naiveMin={ep['min_naive_coverage']:.3f} wGap={ep['mean_worst_group_gap']:.3f}"
        )
    return {
        "wm_audit": wm_audit_row,
        "logs": logs,
        "seed_result": {
            "oracle_summary": oracle.summary(),
            "scorer_metrics": scorer_metrics,
            "policies": seed_pol,
        },
    }


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=str, default=None, help="Optional comma-separated seed override")
    add_num_gpus_arg(ap)
    args = ap.parse_args()

    cfg_path = ROOT / "cefw_act" / "configs" / "synthetic.yaml"
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    if args.seeds:
        seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    else:
        seeds = cfg.get("seeds", [42, 123, 2026])
    devices = resolve_worker_devices(len(seeds), num_gpus=args.num_gpus)
    policies = ["random", "entropy", "bald", "jepa", "go_cbed", "cefw_act"]

    print(f"[Stage 2] Running {len(seeds)}-seed falsification suite ({seeds}) | {format_device_banner(devices)}")
    t0 = time.perf_counter()

    pool_res = run_multi_gpu_pool(
        seeds,
        _run_stage2_seed,
        worker_cfg={"cfg": cfg, "policies": policies},
        num_gpus=args.num_gpus,
        on_result=lambda _i, _s, res, _d: print("\n".join(res["logs"]), flush=True),
    )

    all_seed_results = {str(seed): r["seed_result"] for seed, r in zip(seeds, pool_res.results)}
    wm_audit_rows = [r["wm_audit"] for r in pool_res.results]

    # Aggregate across 3 seeds
    agg = {}
    T = int(cfg["acquisition"]["rounds"])
    for pol in policies:
        eps = [all_seed_results[str(s)]["policies"][pol] for s in seeds]
        # Round-by-round mean/std curves
        r_curves = []
        for r_i in range(T + 1):
            rows = [e["rounds"][r_i] for e in eps]
            r_curves.append({
                "round": r_i,
                "top50_jaccard_mean": round(float(np.mean([x["top50_jaccard"] for x in rows])), 4),
                "top50_jaccard_std": round(float(np.std([x["top50_jaccard"] for x in rows])), 4),
                "top50_kendall_mean": round(float(np.mean([x["top50_kendall_tau"] for x in rows])), 4),
                "witness_recall_mean": round(float(np.mean([x["witness_recall"] for x in rows])), 4),
                "coverage_mean": round(float(np.mean([x["empirical_coverage"] for x in rows])), 4),
                "coverage_min": round(float(np.min([x["empirical_coverage"] for x in rows])), 4),
                "naive_coverage_mean": round(float(np.mean([x["naive_coverage"] for x in rows])), 4),
                "tv_coverage_mean": round(float(np.mean([x["tv_coverage"] for x in rows])), 4),
                "iw_coverage_mean": round(float(np.mean([x["iw_coverage"] for x in rows])), 4),
                "worst_group_gap_mean": round(float(np.mean([x["worst_group_gap"] for x in rows])), 4),
                "shortlist_size_mean": round(float(np.mean([x["shortlist_size"] for x in rows])), 2),
                "ambiguous_count_mean": round(float(np.mean([x["ambiguous_count"] for x in rows])), 2),
            })

        # First round where MEAN Jaccard@50 / Kendall@50 / Normalized stability >= 0.90
        mean_j = [c["top50_jaccard_mean"] for c in r_curves]
        mean_kt = [c["top50_kendall_mean"] for c in r_curves]
        j0 = mean_j[0]
        mean_norm = [(v - j0) / max(1.0 - j0, 1e-6) for v in mean_j]

        def first_ge(arr, thr):
            for idx, v in enumerate(arr[1:], start=1):
                if v >= thr:
                    return idx
            return None

        r_j90_vals = [e["round_to_j90"] if e["round_to_j90"] is not None else T + 1 for e in eps]
        r_kt90_vals = [e["round_to_kt90"] if e["round_to_kt90"] is not None else T + 1 for e in eps]

        agg[pol] = {
            "aussc_jaccard50_mean": round(float(np.mean([e["aussc_jaccard50"] for e in eps])), 4),
            "aussc_jaccard50_std": round(float(np.std([e["aussc_jaccard50"] for e in eps])), 4),
            "aussc_kendall50_mean": round(float(np.mean([e["aussc_kendall50"] for e in eps])), 4),
            "final_jaccard50_mean": round(float(np.mean([e["final_jaccard50"] for e in eps])), 4),
            "final_kendall50_mean": round(float(np.mean([e["final_kendall50"] for e in eps])), 4),
            "final_witness_recall_mean": round(float(np.mean([e["final_witness_recall"] for e in eps])), 4),
            "final_witness_precision_mean": round(float(np.mean([e["final_witness_precision"] for e in eps])), 4),
            "round_to_j90_mean_curve": first_ge(mean_j, 0.90),
            "round_to_kt90_mean_curve": first_ge(mean_kt, 0.90),
            "round_to_norm90_mean_curve": first_ge(mean_norm, 0.90),
            "round_to_j90_censored_avg": round(float(np.mean(r_j90_vals)), 2),
            "round_to_kt90_censored_avg": round(float(np.mean(r_kt90_vals)), 2),
            "min_coverage_all_rounds_seeds": round(float(min(e["min_coverage"] for e in eps)), 4),
            "max_coverage_all_rounds_seeds": round(float(max(e["max_coverage"] for e in eps)), 4),
            "mean_coverage_all_rounds_seeds": round(float(np.mean([e["mean_coverage"] for e in eps])), 4),
            "min_naive_coverage_all_rounds_seeds": round(float(min(e["min_naive_coverage"] for e in eps)), 4),
            "mean_worst_group_gap": round(float(np.mean([e["mean_worst_group_gap"] for e in eps])), 4),
            "round_curves": r_curves,
        }

    # Evaluate the 4 strict Stage 2 PASS/FAIL gates
    cefw_r10_mean = float(np.mean([x["cefw_val"]["recall_at_10"] for x in wm_audit_rows]))
    cefw_erank_mean = float(np.mean([x["cefw_val"]["effective_rank"] for x in wm_audit_rows]))
    jepa_r10_mean = float(np.mean([x["jepa_val"]["recall_at_10"] for x in wm_audit_rows]))
    jepa_erank_mean = float(np.mean([x["jepa_val"]["effective_rank"] for x in wm_audit_rows]))
    cefw_rho_mean = float(np.mean([x["cefw_val"]["spearman_rho"] for x in wm_audit_rows]))
    cefw_oracle_rho_mean = float(np.mean([x["oracle_posthoc"]["cefw_oracle_rho"] for x in wm_audit_rows]))

    gate1_anti_collapse = bool(
        cefw_r10_mean >= 0.50 and cefw_erank_mean > 16.0 and (jepa_r10_mean < cefw_r10_mean or jepa_erank_mean < cefw_erank_mean)
    )
    gate2_cf_accuracy = bool(cefw_rho_mean >= 0.65 and cefw_oracle_rho_mean >= 0.65)

    # Gate 3: Acquisition efficiency (check top-50 Jaccard or Kendall-tau 90% rounds ratio)
    def best_rounds(pol_name):
        c_j = agg[pol_name]["round_to_j90_censored_avg"]
        c_k = agg[pol_name]["round_to_kt90_censored_avg"]
        return c_j, c_k

    cefw_rj, cefw_rk = best_rounds("cefw_act")
    ent_rj, ent_rk = best_rounds("entropy")
    rnd_rj, rnd_rk = best_rounds("random")
    # Pass if CEFW reaches 90% stability inside T rounds AND <= 65% of Entropy rounds AND <= 50% of Random rounds
    # (on Jaccard@50 OR Kendall-tau@50)
    j_eff_ok = (agg["cefw_act"]["round_to_j90_mean_curve"] is not None) and (cefw_rj <= 0.65 * ent_rj) and (cefw_rj <= 0.50 * rnd_rj)
    kt_eff_ok = (agg["cefw_act"]["round_to_kt90_mean_curve"] is not None) and (cefw_rk <= 0.65 * ent_rk) and (cefw_rk <= 0.50 * rnd_rk)
    gate3_efficiency = bool(j_eff_ok or kt_eff_ok)

    # Gate 4: Closed-loop calibration validity in [0.87, 0.95] across all 10 rounds (alpha=0.10)
    cefw_cov_curve = [c["coverage_mean"] for c in agg["cefw_act"]["round_curves"]]
    naive_cov_curve = [c["naive_coverage_mean"] for c in agg["cefw_act"]["round_curves"]]
    alpha = float(cfg["conformal"]["alpha"])
    lo_thr, hi_thr = 1.0 - alpha - 0.03, 1.0 - alpha + 0.05
    gate4_cov_in_band = all(lo_thr <= c <= hi_thr for c in cefw_cov_curve)
    gate4_beats_naive = float(np.mean([abs(c - (1.0 - alpha)) for c in cefw_cov_curve])) <= float(
        np.mean([abs(c - (1.0 - alpha)) for c in naive_cov_curve])
    ) + 1e-4
    # Also note if min across all seeds >= lo_thr
    gate4_calibration = bool(gate4_cov_in_band and gate4_beats_naive)

    all_pass = bool(gate1_anti_collapse and gate2_cf_accuracy and gate3_efficiency and gate4_calibration)
    rss_gb = psutil.Process(os.getpid()).memory_info().rss / (1024 ** 3)
    telemetry = gpu_telemetry_dict(pool_res)
    vram_gb = telemetry["peak_vram_gb"]
    dev_name = telemetry["device"]
    elapsed = time.perf_counter() - t0

    results_payload = {
        "stage": 2,
        "seeds": seeds,
        "elapsed_sec": round(elapsed, 2),
        "peak_rss_gb": round(rss_gb, 4),
        **telemetry,
        "world_model_audit": wm_audit_rows,
        "aggregate_by_policy": agg,
        "per_seed_results": all_seed_results,
    }
    res_path = ROOT / "cefw_act" / "reports" / "stage2_results.json"
    with open(res_path, "w") as f:
        json.dump(results_payload, f, indent=2)

    verdict = {
        "stage": 2,
        "status": "PASS" if all_pass else "FAIL",
        "elapsed_sec": round(elapsed, 2),
        "checks": {
            "gate1_anti_collapse": gate1_anti_collapse,
            "gate2_counterfactual_accuracy": gate2_cf_accuracy,
            "gate3_acquisition_efficiency": gate3_efficiency,
            "gate4_closed_loop_calibration": gate4_calibration,
        },
        "summary_metrics": {
            "cefw_val_recall10_mean": round(cefw_r10_mean, 4),
            "cefw_oracle_recall10_mean": round(float(np.mean([x["oracle_posthoc"]["cefw_oracle_recall10"] for x in wm_audit_rows])), 4),
            "cefw_val_erank_mean": round(cefw_erank_mean, 2),
            "jepa_val_recall10_mean": round(jepa_r10_mean, 4),
            "jepa_oracle_recall10_mean": round(float(np.mean([x["oracle_posthoc"]["jepa_oracle_recall10"] for x in wm_audit_rows])), 4),
            "jepa_val_erank_mean": round(jepa_erank_mean, 2),
            "cefw_val_spearman_rho_mean": round(cefw_rho_mean, 4),
            "cefw_oracle_spearman_rho_mean": round(cefw_oracle_rho_mean, 4),
            "jepa_val_spearman_rho_mean": round(float(np.mean([x["jepa_val"]["spearman_rho"] for x in wm_audit_rows])), 4),
            "cefw_aussc_j50": agg["cefw_act"]["aussc_jaccard50_mean"],
            "entropy_aussc_j50": agg["entropy"]["aussc_jaccard50_mean"],
            "random_aussc_j50": agg["random"]["aussc_jaccard50_mean"],
            "cefw_final_j50": agg["cefw_act"]["final_jaccard50_mean"],
            "entropy_final_j50": agg["entropy"]["final_jaccard50_mean"],
            "random_final_j50": agg["random"]["final_jaccard50_mean"],
            "cefw_witness_recall": agg["cefw_act"]["final_witness_recall_mean"],
            "entropy_witness_recall": agg["entropy"]["final_witness_recall_mean"],
            "random_witness_recall": agg["random"]["final_witness_recall_mean"],
            "cefw_round_to_j90": cefw_rj,
            "entropy_round_to_j90": ent_rj,
            "random_round_to_j90": rnd_rj,
            "cefw_round_to_kt90": cefw_rk,
            "entropy_round_to_kt90": ent_rk,
            "random_round_to_kt90": rnd_rk,
            "ratio_j90_vs_entropy": round(cefw_rj / max(ent_rj, 1e-6), 3),
            "ratio_j90_vs_random": round(cefw_rj / max(rnd_rj, 1e-6), 3),
            "ratio_kt90_vs_entropy": round(cefw_rk / max(ent_rk, 1e-6), 3),
            "ratio_kt90_vs_random": round(cefw_rk / max(rnd_rk, 1e-6), 3),
            "cefw_cov_band_mean": [round(min(cefw_cov_curve), 4), round(max(cefw_cov_curve), 4)],
            "cefw_cov_band_all_seeds": [
                agg["cefw_act"]["min_coverage_all_rounds_seeds"],
                agg["cefw_act"]["max_coverage_all_rounds_seeds"],
            ],
            "naive_cov_band_mean": [round(min(naive_cov_curve), 4), round(max(naive_cov_curve), 4)],
        },
    }
    v_path = ROOT / "cefw_act" / "reports" / "stage2_verdict.json"
    with open(v_path, "w") as f:
        json.dump(verdict, f, indent=2)

    print(f"\n[Stage 2] VERDICT: {verdict['status']} (elapsed={elapsed:.1f}s)")
    print(json.dumps(verdict["checks"], indent=2))
    print(json.dumps(verdict["summary_metrics"], indent=2))

    if not all_pass:
        diag_lines = [
            "# Stage 2 Diagnosis (FAIL)",
            "",
            f"- Elapsed: {elapsed:.1f}s",
            f"- Failed checks: {[k for k, v in verdict['checks'].items() if not v]}",
            "",
            "## Summary Metrics",
            "```json",
            json.dumps(verdict["summary_metrics"], indent=2),
            "```",
            "",
            "## Policy Comparison (3-seed mean)",
            "| Policy | AUSSC J@50 | Final J@50 | Final KT@50 | rJ90 (cens) | rKT90 (cens) | Wit Recall | Cov [min, max] | Naive Min Cov | Worst-Grp Gap |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for pol in policies:
            a = agg[pol]
            diag_lines.append(
                f"| {pol} | {a['aussc_jaccard50_mean']:.4f} | {a['final_jaccard50_mean']:.4f} | "
                f"{a['final_kendall50_mean']:.4f} | {a['round_to_j90_censored_avg']:.2f} | "
                f"{a['round_to_kt90_censored_avg']:.2f} | {a['final_witness_recall_mean']:.4f} | "
                f"[{a['min_coverage_all_rounds_seeds']:.3f}, {a['max_coverage_all_rounds_seeds']:.3f}] | "
                f"{a['min_naive_coverage_all_rounds_seeds']:.3f} | {a['mean_worst_group_gap']:.4f} |"
            )
        diag_path = ROOT / "cefw_act" / "reports" / "stage2_diagnosis.md"
        diag_path.write_text("\n".join(diag_lines) + "\n")
        print(f"[Stage 2] Wrote diagnosis to {diag_path}")

    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
