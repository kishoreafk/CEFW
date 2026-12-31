"""Stage 3: Public Proxy Replay Benchmark (Open Targets 26.09->26.12 + eQTL r8 + Pan-UKBB EUR/CSA + gnomAD v4.1).

Strictly gated: refuses to execute unless reports/stage2_verdict.json has status == "PASS".
Runs a 5-round closed-loop tissue/ancestry replay (3 seeds) comparing:
  - random
  - entropy
  - bald
  - jepa (EMA Graph-JEPA collapse check)
  - go_cbed (Variational EIG proxy)
  - cefw_act (Edit-anchored counterfactual world model + MVCP non-exchangeable shortlist)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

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
    score_entropy_queries,
    score_go_cbed_queries,
    score_jepa_queries,
    select_batch_with_eps_floor,
)
from cefw_act.data.ego_cache import EgoSubgraphCache
from cefw_act.data.proxy_replay import RealT2DProxyReplayOracle
from cefw_act.data.split_verifier import verify_oracle_integrity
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
    outcome_val_to_idx,
    train_cefw_world_model,
)
from cefw_act.models.replay_dataset import build_masked_edge_replay_data
from cefw_act.seeding import derive_seed, seed_all


def jaccard_topk(a: np.ndarray, b: np.ndarray, k: int = 50) -> float:
    ta = set(np.argsort(-a)[:k].tolist())
    tb = set(np.argsort(-b)[:k].tolist())
    return float(len(ta & tb) / max(len(ta | tb), 1))


def kendall_topk(a: np.ndarray, b: np.ndarray, k: int = 50) -> float:
    idx = np.argsort(-b)[:k]
    tau = kendalltau(a[idx], b[idx]).statistic
    return 0.0 if (tau is None or np.isnan(tau)) else float(tau)


def find_overlay_dir() -> Path:
    candidates = [
        Path(os.environ.get("CEFW_OVERLAY_DIR", "")),
        Path("/kaggle/input/faim-t2d-open-overlays"),
        ROOT / "cefw_act" / "cache" / "faim_overlays",
    ]
    for c in candidates:
        if str(c) and c.exists() and (c / "eqtl_r8_highpip_edges.parquet").exists():
            return c
    raise FileNotFoundError(
        "Could not locate faim-t2d-open-overlays parquet bundle. "
        "Checked CEFW_OVERLAY_DIR, /kaggle/input/faim-t2d-open-overlays, and cache/faim_overlays."
    )


def run_stage3_episode(
    policy_name: str,
    oracle: RealT2DProxyReplayOracle,
    scorer: SignedHGTScorer,
    wm: CEFWWorldModel,
    jepa: EMAGraphJEPA,
    go_init_state: dict,
    delta_res_std: float,
    cand_logits_full: np.ndarray,
    cfg: dict,
    device: torch.device,
    seed: int,
) -> dict:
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
    go_model = VariationalEIGProxy(
        ego_dim=ego_cache.ego_dim, latent_dim=32, hidden_dim=96
    ).to(device)
    go_model.load_state_dict(go_init_state)

    cp = ConformalShortlistTracker(
        alpha=cfg["conformal"]["alpha"],
        eps_min=cfg["conformal"]["eps_min"],
        tv_gamma=cfg["conformal"]["tv_gamma"],
        use_mvcp=cfg["conformal"]["use_mvcp"],
        mvcp_eta=cfg["conformal"]["mvcp_eta"],
    )
    cp.reset(len(oracle.cal_genes))

    obs_deg_0 = np.bincount(oracle.obs_edges.dst, minlength=oracle.num_nodes)
    deg_thr = fit_degree_threshold(obs_deg_0[oracle.cal_genes])
    cal_groups, g_names = make_group_ids(
        oracle.node_ancestry[oracle.cal_genes], obs_deg_0[oracle.cal_genes], deg_threshold=deg_thr
    )
    cand_groups, _ = make_group_ids(
        oracle.node_ancestry[oracle.cand_genes], obs_deg_0[oracle.cand_genes], deg_threshold=deg_thr
    )
    # Rename groups clearly for Pan-UKBB CSA strata
    g_names = {
        0: "CSA_depleted_high_deg",
        1: "CSA_depleted_low_deg",
        2: "CSA_covered_high_deg",
        3: "CSA_covered_low_deg",
    }

    rounds = int(cfg["acquisition"]["rounds"])
    batch_size = int(cfg["acquisition"]["batch_size"])
    eps_g = float(cfg["acquisition"]["eps_greedy"])
    temp = float(cfg["acquisition"]["temperature"])
    stab_k = int(cfg["acquisition"]["stability_top_k"])
    tot_wit = int(oracle._oracle_is_witness.sum())

    cum_q, cum_nn, cum_wit, cum_top50_wit = 0, 0, 0, 0
    top50_full_set = set(oracle.cand_genes[np.argsort(-cand_logits_full)[:stab_k]].tolist())
    logs = []

    def log_r(r_i: int, snap, cand_logits: np.ndarray, surr_corr=None):
        j50 = jaccard_topk(cand_logits, cand_logits_full, k=stab_k)
        kt50 = kendall_topk(cand_logits, cand_logits_full, k=stab_k)
        from sklearn.metrics import average_precision_score
        p_c = 1.0 / (1.0 + np.exp(-np.clip(cand_logits, -30, 30)))
        auprc_2612 = float(average_precision_score(oracle.true_label[oracle.cand_genes], p_c))
        new_m = oracle.is_new_2612[oracle.cand_genes]
        new_recall = float(snap.shortlist_mask[new_m].mean()) if new_m.sum() > 0 else None
        logs.append({
            "round": r_i,
            "cum_queried": cum_q,
            "cum_non_null": cum_nn,
            "cum_witnesses": cum_wit,
            "cum_top50_witnesses": cum_top50_wit,
            "witness_precision": round(cum_wit / max(cum_q, 1), 4),
            "top50_witness_precision": round(cum_top50_wit / max(cum_q, 1), 4),
            "witness_recall": round(cum_wit / max(tot_wit, 1), 4),
            "top50_jaccard": round(j50, 4),
            "top50_kendall_tau": round(kt50, 4),
            "auprc_2612": round(auprc_2612, 4),
            "new_2612_shortlist_recall": round(new_recall, 4) if new_recall is not None else None,
            "empirical_coverage": snap.empirical_coverage,
            "under_coverage": round(max(0.0, (1.0 - float(cfg["conformal"]["alpha"])) - snap.empirical_coverage), 4),
            "naive_coverage": snap.naive_coverage,
            "naive_under_coverage": round(max(0.0, (1.0 - float(cfg["conformal"]["alpha"])) - snap.naive_coverage), 4),
            "tv_coverage": snap.tv_coverage,
            "iw_coverage": snap.iw_coverage,
            "worst_group_gap": snap.worst_group_gap,
            "group_coverages": snap.group_coverages,
            "shortlist_size": snap.shortlist_size,
            "ambiguous_count": snap.ambiguous_count,
            "avg_set_size": snap.avg_set_size,
            "surrogate_shift_corr": surr_corr,
        })

    cal_logits, _ = predict_logits(scorer, oracle.node_features, oracle.node_type, oracle.obs_edges, oracle.cal_genes, device)
    cand_logits, _ = predict_logits(scorer, oracle.node_features, oracle.node_type, oracle.obs_edges, oracle.cand_genes, device)
    cp.update_density_ratio_weights(
        cal_logits, cal_groups, cand_logits, cand_groups,
        round_idx=0, cal_degrees=obs_deg_0[oracle.cal_genes], cand_degrees=obs_deg_0[oracle.cand_genes],
    )
    # Calibrate on 26.09/26.12 shifted target labels cleanly: cal uses label_2609 (temporal!), cand evaluated on 26.12!
    snap = cp.calibrate_and_evaluate(
        cal_logits, oracle.label_2609[oracle.cal_genes], cal_groups,
        cand_logits, oracle.true_label[oracle.cand_genes], cand_groups,
        round_idx=0, group_names=g_names, cand_shift_weights=None,
    )
    log_r(0, snap, cand_logits)

    for t in range(1, rounds + 1):
        queries = oracle.get_unmeasured_queries()
        if len(queries) == 0:
            break
        top_k_pool = np.argsort(-cand_logits)[: min(int(cfg["conformal"]["top_k_pool"]), len(cand_logits))]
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

        new_edges, info = oracle.query(queries.query_id[local_sel])
        ego_cache.add_edges(new_edges)
        cum_q += info["num_queried"]
        cum_nn += info["num_revealed_non_null"]
        cum_wit += info["num_flip_witnesses"]
        cum_top50_wit += sum(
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
        snap = cp.calibrate_and_evaluate(
            cal_logits, oracle.label_2609[oracle.cal_genes], cal_groups,
            cand_logits, oracle.true_label[oracle.cand_genes], cand_groups,
            round_idx=t, group_names=g_names, cand_shift_weights=None,
        )
        log_r(t, snap, cand_logits, surr_corr=surr_corr)

    j_curve = [x["top50_jaccard"] for x in logs]
    kt_curve = [x["top50_kendall_tau"] for x in logs]
    cov_curve = [x["empirical_coverage"] for x in logs]
    # Assays (acquired edges) to reach 80% shortlist stability (J50 >= 0.80)
    assays_j80 = next((x["cum_queried"] for x in logs if x["top50_jaccard"] >= 0.80), None)
    return {
        "policy": policy_name,
        "rounds": logs,
        "aussc_jaccard50": round(float(np.mean(j_curve)), 4),
        "aussc_kendall50": round(float(np.mean(kt_curve)), 4),
        "final_jaccard50": j_curve[-1],
        "final_kendall50": kt_curve[-1],
        "assays_to_j80": assays_j80,
        "final_auprc_2612": logs[-1]["auprc_2612"],
        "final_witness_precision": logs[-1]["witness_precision"],
        "final_top50_witness_precision": logs[-1]["top50_witness_precision"],
        "final_witness_recall": logs[-1]["witness_recall"],
        "min_coverage": round(float(min(cov_curve)), 4),
        "max_coverage": round(float(max(cov_curve)), 4),
        "mean_coverage": round(float(np.mean(cov_curve)), 4),
        "mean_under_coverage": round(float(np.mean([x["under_coverage"] for x in logs])), 4),
        "max_under_coverage": round(float(max(x["under_coverage"] for x in logs)), 4),
        "min_naive_coverage": round(float(min(x["naive_coverage"] for x in logs)), 4),
        "mean_naive_under_coverage": round(float(np.mean([x["naive_under_coverage"] for x in logs])), 4),
        "mean_worst_group_gap": round(float(np.mean([x["worst_group_gap"] for x in logs])), 4),
    }


def _run_stage3_proxy_seed(seed: int, device: torch.device, shared: dict, worker_cfg: dict) -> dict:
    """Run a single Stage 3 proxy-replay seed on the assigned device."""
    cfg = worker_cfg["cfg"]
    overlay_dir = Path(worker_cfg["overlay_dir"])
    inter_pq = worker_cfg["inter_pq"]
    policies = worker_cfg["policies"]

    print(f"\n=== Seed {seed} ({device}) ===", flush=True)
    seed_worker_rng(seed, device)

    oracle = RealT2DProxyReplayOracle(
        overlay_dir=overlay_dir,
        seed=seed,
        max_genes=3200,
        num_candidates=350,
        num_cal_genes=500,
        interaction_parquet=inter_pq,
    )
    print("  Oracle:", oracle.summary(), flush=True)

    ego_0 = EgoSubgraphCache(
        num_nodes=oracle.num_nodes,
        node_features=oracle.node_features,
        node_type=oracle.node_type,
        node_ancestry=oracle.node_ancestry,
        edges=oracle.obs_edges_0,
        max_neighbors_hop1=cfg["ego_cache"]["max_neighbors_hop1"],
        max_neighbors_hop2=cfg["ego_cache"]["max_neighbors_hop2"],
    )

    # Train frozen Signed-HGT base scorer strictly on 26.09 labels of train_genes
    scorer = SignedHGTScorer(
        in_dim=oracle.feature_dim,
        hidden_dim=cfg["base_scorer"]["hidden_dim"],
        num_heads=cfg["base_scorer"]["num_heads"],
        dropout=cfg["base_scorer"]["dropout"],
    )
    tr_fit, tr_val = oracle.tr_fit, oracle.tr_val
    verify_oracle_integrity(
        oracle, train_fit_genes=tr_fit, val_genes=tr_val, context=f"run_stage3_proxy_replay:worker:seed={seed}"
    )
    scorer, sm = train_base_scorer(
        scorer, oracle.node_features, oracle.node_type, oracle.obs_edges_0,
        tr_fit, tr_val, oracle.label_2609,
        cfg["base_scorer"], device,
    )
    ref_edges = oracle.get_full_reference_edges()
    cand_logits_full, _ = predict_logits(scorer, oracle.node_features, oracle.node_type, ref_edges, oracle.cand_genes, device)
    cand_logits_0, _ = predict_logits(scorer, oracle.node_features, oracle.node_type, oracle.obs_edges_0, oracle.cand_genes, device)
    print(f"  Scorer 26.09 val: {sm} | J50(G_0 vs G_full)={jaccard_topk(cand_logits_0, cand_logits_full, 50):.3f}", flush=True)

    # Offline exact masked-edge replay strictly on G_0 OBSERVED tissues (NO heldout_tissue==null shortcut!)
    validate_gene_splits(oracle.train_genes, oracle.cal_genes, oracle.cand_genes)
    allowed = oracle.tr_fit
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
    print(f"  WM Val | CEFW: R@10={wm_val['recall_at_10']} eRank={wm_val['effective_rank']} rho={wm_val['spearman_rho']} acc={wm_val['outcome_acc']} | JEPA: R@10={jepa_val['recall_at_10']} rho={jepa_val['spearman_rho']}", flush=True)

    seed_pol = {}
    for pol in policies:
        ep = run_stage3_episode(
            pol, oracle, scorer, wm, jepa, go_init,
            delta_res_std=max(wm_val["delta_res_std"], 0.15),
            cand_logits_full=cand_logits_full, cfg=cfg, device=device, seed=seed,
        )
        seed_pol[pol] = ep
        print(
            f"  [{pol:8s}] AUSSC_J50={ep['aussc_jaccard50']:.3f} finJ50={ep['final_jaccard50']:.3f} "
            f"j80={ep['assays_to_j80']} auprc2612={ep['final_auprc_2612']:.3f} "
            f"witPrec={ep['final_witness_precision']:.3f} t50Wit={ep['final_top50_witness_precision']:.3f} "
            f"cov=[{ep['min_coverage']:.3f},{ep['max_coverage']:.3f}] naiveMin={ep['min_naive_coverage']:.3f} wGap={ep['mean_worst_group_gap']:.3f}",
            flush=True,
        )
    return {
        "wm_audit": wm_audit,
        "seed_result": {"oracle_summary": oracle.summary(), "scorer_metrics": sm, "policies": seed_pol},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 3 Public Proxy Replay Benchmark")
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    add_num_gpus_arg(ap)
    args = ap.parse_args()

    # Enforce strict stage-gate check
    v2_path = ROOT / "cefw_act" / "reports" / "stage2_verdict.json"
    if not os.environ.get("CEFW_ALLOW_STAGE3_OVERRIDE"):
        if not v2_path.exists():
            print("BLOCKED: reports/stage2_verdict.json not found. Run Stage 2 first.")
            return 2
        v2 = json.loads(v2_path.read_text())
        if v2.get("status") != "PASS":
            print(f"BLOCKED: Stage 2 verdict is {v2.get('status')}. Never advance past a failed gate.")
            return 2

    cfg_path = ROOT / "cefw_act" / "configs" / "proxy_replay.yaml"
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    overlay_dir = find_overlay_dir()
    inter_pq = os.environ.get("CEFW_INTERACTION_PARQUET") or None
    seeds = args.seeds if args.seeds else cfg.get("seeds", [42, 123, 2026])
    worker_devices = resolve_worker_devices(len(seeds), num_gpus=args.num_gpus)
    policies = ["random", "entropy", "bald", "jepa", "go_cbed", "cefw_act"]

    print(f"[Stage 3] Real T2D Proxy Replay | overlay={overlay_dir} | seeds={seeds} | {format_device_banner(worker_devices)}", flush=True)
    t0 = time.perf_counter()

    pool_res = run_multi_gpu_pool(
        items=seeds,
        worker_fn=_run_stage3_proxy_seed,
        worker_cfg={
            "cfg": cfg,
            "overlay_dir": str(overlay_dir),
            "inter_pq": inter_pq,
            "policies": policies,
        },
        num_gpus=args.num_gpus,
    )

    all_seeds = {}
    wm_audits = []
    for seed in seeds:
        print(f"\n=== Seed {seed} ===")
        seed_all(seed)

        oracle = RealT2DProxyReplayOracle(
            overlay_dir=overlay_dir,
            seed=seed,
            max_genes=3200,
            num_candidates=350,
            num_cal_genes=500,
            interaction_parquet=inter_pq,
        )
        print("  Oracle:", oracle.summary())

        ego_0 = EgoSubgraphCache(
            num_nodes=oracle.num_nodes,
            node_features=oracle.node_features,
            node_type=oracle.node_type,
            node_ancestry=oracle.node_ancestry,
            edges=oracle.obs_edges_0,
            max_neighbors_hop1=cfg["ego_cache"]["max_neighbors_hop1"],
            max_neighbors_hop2=cfg["ego_cache"]["max_neighbors_hop2"],
        )

        # Train frozen Signed-HGT base scorer strictly on 26.09 labels of train_genes
        scorer = SignedHGTScorer(
            in_dim=oracle.feature_dim,
            hidden_dim=cfg["base_scorer"]["hidden_dim"],
            num_heads=cfg["base_scorer"]["num_heads"],
            dropout=cfg["base_scorer"]["dropout"],
        )
        n_fit = int(len(oracle.train_genes) * 0.8)
        tr_fit, tr_val = oracle.tr_fit, oracle.tr_val
        verify_oracle_integrity(
            oracle, train_fit_genes=tr_fit, val_genes=tr_val, context=f"run_stage3_proxy_replay:seed={seed}"
        )
        scorer, sm = train_base_scorer(
            scorer, oracle.node_features, oracle.node_type, oracle.obs_edges_0,
            tr_fit, tr_val, oracle.label_2609,
            cfg["base_scorer"], device,
        )
        ref_edges = oracle.get_full_reference_edges()
        cand_logits_full, _ = predict_logits(scorer, oracle.node_features, oracle.node_type, ref_edges, oracle.cand_genes, device)
        cand_logits_0, _ = predict_logits(scorer, oracle.node_features, oracle.node_type, oracle.obs_edges_0, oracle.cand_genes, device)
        print(f"  Scorer 26.09 val: {sm} | J50(G_0 vs G_full)={jaccard_topk(cand_logits_0, cand_logits_full, 50):.3f}")

        # Offline exact masked-edge replay strictly on G_0 OBSERVED tissues (NO heldout_tissue==null shortcut!)
        validate_gene_splits(oracle.train_genes, oracle.cal_genes, oracle.cand_genes)
        allowed = oracle.tr_fit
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
        print(f"  WM Val | CEFW: R@10={wm_val['recall_at_10']} eRank={wm_val['effective_rank']} rho={wm_val['spearman_rho']} acc={wm_val['outcome_acc']} | JEPA: R@10={jepa_val['recall_at_10']} rho={jepa_val['spearman_rho']}")

        seed_pol = {}
        for pol in policies:
            ep = run_stage3_episode(
                pol, oracle, scorer, wm, jepa, go_init,
                delta_res_std=max(wm_val["delta_res_std"], 0.15),
                cand_logits_full=cand_logits_full, cfg=cfg, device=device, seed=seed,
            )
            seed_pol[pol] = ep
            print(
                f"  [{pol:8s}] AUSSC_J50={ep['aussc_jaccard50']:.3f} finJ50={ep['final_jaccard50']:.3f} "
                f"j80={ep['assays_to_j80']} auprc2612={ep['final_auprc_2612']:.3f} "
                f"witPrec={ep['final_witness_precision']:.3f} t50Wit={ep['final_top50_witness_precision']:.3f} "
                f"cov=[{ep['min_coverage']:.3f},{ep['max_coverage']:.3f}] naiveMin={ep['min_naive_coverage']:.3f} wGap={ep['mean_worst_group_gap']:.3f}"
            )
        all_seeds[str(seed)] = {"oracle_summary": oracle.summary(), "scorer_metrics": sm, "policies": seed_pol}

    T = int(cfg["acquisition"]["rounds"])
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
                "witness_precision_mean": round(float(np.mean([x["witness_precision"] for x in rows])), 4),
                "top50_witness_precision_mean": round(float(np.mean([x["top50_witness_precision"] for x in rows])), 4),
                "witness_recall_mean": round(float(np.mean([x["witness_recall"] for x in rows])), 4),
                "coverage_mean": round(float(np.mean([x["empirical_coverage"] for x in rows])), 4),
                "naive_coverage_mean": round(float(np.mean([x["naive_coverage"] for x in rows])), 4),
                "shortlist_size_mean": round(float(np.mean([x["shortlist_size"] for x in rows])), 2),
                "worst_group_gap_mean": round(float(np.mean([x["worst_group_gap"] for x in rows])), 4),
            })
        mean_j_curve = [x["top50_jaccard_mean"] for x in rc]
        assays_j80_mean_curve = next((rc[i]["cum_queried"] for i, v in enumerate(mean_j_curve) if v >= 0.80), None)
        agg[pol] = {
            "aussc_jaccard50_mean": round(float(np.mean([e["aussc_jaccard50"] for e in eps])), 4),
            "aussc_jaccard50_std": round(float(np.std([e["aussc_jaccard50"] for e in eps])), 4),
            "aussc_kendall50_mean": round(float(np.mean([e["aussc_kendall50"] for e in eps])), 4),
            "final_jaccard50_mean": round(float(np.mean([e["final_jaccard50"] for e in eps])), 4),
            "final_kendall50_mean": round(float(np.mean([e["final_kendall50"] for e in eps])), 4),
            "final_auprc_2612_mean": round(float(np.mean([e["final_auprc_2612"] for e in eps])), 4),
            "assays_to_j80_mean_curve": assays_j80_mean_curve,
            "assays_to_j80_per_seed": [e["assays_to_j80"] for e in eps],
            "final_witness_precision_mean": round(float(np.mean([e["final_witness_precision"] for e in eps])), 4),
            "final_top50_witness_precision_mean": round(float(np.mean([e["final_top50_witness_precision"] for e in eps])), 4),
            "final_witness_recall_mean": round(float(np.mean([e["final_witness_recall"] for e in eps])), 4),
            "min_coverage_all_seeds": round(float(min(e["min_coverage"] for e in eps)), 4),
            "max_coverage_all_seeds": round(float(max(e["max_coverage"] for e in eps)), 4),
            "mean_coverage_all_seeds": round(float(np.mean([e["mean_coverage"] for e in eps])), 4),
            "mean_under_coverage": round(float(np.mean([e["mean_under_coverage"] for e in eps])), 4),
            "max_under_coverage": round(float(max(e["max_under_coverage"] for e in eps)), 4),
            "min_naive_coverage_all_seeds": round(float(min(e["min_naive_coverage"] for e in eps)), 4),
            "mean_naive_under_coverage": round(float(np.mean([e["mean_naive_under_coverage"] for e in eps])), 4),
            "mean_worst_group_gap": round(float(np.mean([e["mean_worst_group_gap"] for e in eps])), 4),
            "mean_surrogate_shift_corr": round(
                float(np.mean([
                    np.mean([x["surrogate_shift_corr"] for x in e["rounds"][1:] if x["surrogate_shift_corr"] is not None])
                    for e in eps
                    if any(x["surrogate_shift_corr"] is not None for x in e["rounds"][1:])
                ])), 4
            ) if pol in ("cefw_act", "go_cbed", "jepa", "entropy", "bald") else None,
            "round_curves": rc,
        }

    elapsed = time.perf_counter() - t0
    rss_gb = psutil.Process(os.getpid()).memory_info().rss / (1024 ** 3)
    telemetry = gpu_telemetry_dict(pool_res)
    vram_gb = telemetry["peak_vram_gb"]
    dev_name = telemetry["device"]

    # Check Stage 3 gates (one-sided conformal under-coverage + [0.86, 0.96] band)
    c_aussc = agg["cefw_act"]["aussc_jaccard50_mean"]
    r_aussc = agg["random"]["aussc_jaccard50_mean"]
    e_aussc = agg["entropy"]["aussc_jaccard50_mean"]
    c_wit = agg["cefw_act"]["final_witness_precision_mean"]
    r_wit = agg["random"]["final_witness_precision_mean"]
    e_wit = agg["entropy"]["final_witness_precision_mean"]

    gain_aussc_vs_rnd = (c_aussc - r_aussc) / max(r_aussc, 1e-6)
    gain_aussc_vs_ent = (c_aussc - e_aussc) / max(e_aussc, 1e-6)
    gain_wit_vs_rnd = (c_wit - r_wit) / max(r_wit, 1e-6)
    gain_wit_vs_ent = (c_wit - e_wit) / max(e_wit, 1e-6)
    wit_lift_vs_rnd = c_wit / max(r_wit, 1e-6)
    wit_lift_vs_ent = c_wit / max(e_wit, 1e-6)

    max_q = int(cfg["acquisition"]["rounds"]) * int(cfg["acquisition"]["batch_size"])
    c_j80 = agg["cefw_act"]["assays_to_j80_mean_curve"]
    r_j80 = agg["random"]["assays_to_j80_mean_curve"]
    e_j80 = agg["entropy"]["assays_to_j80_mean_curve"]
    assays_saved_vs_rnd = (f">={max_q - c_j80}" if r_j80 is None else str(r_j80 - c_j80)) if c_j80 is not None else "N/A (not reached)"
    assays_saved_vs_ent = (f">={max_q - c_j80}" if e_j80 is None else str(e_j80 - c_j80)) if c_j80 is not None else "N/A (not reached)"

    cov_curve = [x["coverage_mean"] for x in agg["cefw_act"]["round_curves"]]
    cov_in_band = all(0.86 <= c <= 0.96 for c in cov_curve)
    one_sided_ok = (
        agg["cefw_act"]["mean_under_coverage"] <= agg["cefw_act"]["mean_naive_under_coverage"] + 1e-4
        and all(c >= 0.86 for c in cov_curve)
    )
    cov_ok = bool(cov_in_band and one_sided_ok)
    aussc_ok = (gain_aussc_vs_rnd >= 0.15) and (gain_aussc_vs_ent >= 0.15)
    wit_ok = (gain_wit_vs_rnd >= 0.15) and (gain_wit_vs_ent >= 0.15)
    budget_ok = (elapsed < 7200.0) and (vram_gb < 12.0) and (rss_gb < 12.0)
    passed = bool(aussc_ok and wit_ok and cov_ok and budget_ok)

    res = {
        "stage": 3,
        **telemetry,
        "elapsed_sec": round(elapsed, 2),
        "peak_rss_gb": round(rss_gb, 4),
        "stage2_override_used": bool(os.environ.get("CEFW_ALLOW_STAGE3_OVERRIDE")),
        "world_model_audit": wm_audits,
        "aggregate_by_policy": agg,
        "per_seed_results": all_seeds,
    }
    (ROOT / "cefw_act" / "reports" / "stage3_results.json").write_text(json.dumps(res, indent=2))

    verdict = {
        "stage": 3,
        "status": "PASS" if passed else "FAIL",
        **telemetry,
        "elapsed_sec": round(elapsed, 2),
        "peak_rss_gb": round(rss_gb, 4),
        "checks": {
            "aussc_gain_ge_15pct_vs_rnd_and_ent": aussc_ok,
            "witness_gain_ge_15pct_vs_rnd_and_ent": wit_ok,
            "coverage_ge_086_band_086_096_one_sided": cov_ok,
            "time_lt_2h_and_vram_lt_12gb": budget_ok,
        },
        "summary_metrics": {
            "cefw_aussc_j50": c_aussc,
            "random_aussc_j50": r_aussc,
            "entropy_aussc_j50": e_aussc,
            "jepa_aussc_j50": agg["jepa"]["aussc_jaccard50_mean"],
            "go_cbed_aussc_j50": agg["go_cbed"]["aussc_jaccard50_mean"],
            "bald_aussc_j50": agg["bald"]["aussc_jaccard50_mean"],
            "gain_aussc_vs_random_pct": round(gain_aussc_vs_rnd * 100, 2),
            "gain_aussc_vs_entropy_pct": round(gain_aussc_vs_ent * 100, 2),
            "cefw_witness_precision": c_wit,
            "random_witness_precision": r_wit,
            "entropy_witness_precision": e_wit,
            "gain_wit_vs_random_pct": round(gain_wit_vs_rnd * 100, 2),
            "gain_wit_vs_entropy_pct": round(gain_wit_vs_ent * 100, 2),
            "witness_lift_vs_random": round(wit_lift_vs_rnd, 3),
            "witness_lift_vs_entropy": round(wit_lift_vs_ent, 3),
            "cefw_top50_witness_precision": agg["cefw_act"]["final_top50_witness_precision_mean"],
            "random_top50_witness_precision": agg["random"]["final_top50_witness_precision_mean"],
            "entropy_top50_witness_precision": agg["entropy"]["final_top50_witness_precision_mean"],
            "top50_witness_lift_vs_random": round(agg["cefw_act"]["final_top50_witness_precision_mean"] / max(agg["random"]["final_top50_witness_precision_mean"], 1e-6), 3),
            "top50_witness_lift_vs_entropy": round(agg["cefw_act"]["final_top50_witness_precision_mean"] / max(agg["entropy"]["final_top50_witness_precision_mean"], 1e-6), 3),
            "cefw_final_auprc_2612": agg["cefw_act"]["final_auprc_2612_mean"],
            "assays_to_j80_cefw": c_j80,
            "assays_to_j80_random": r_j80,
            "assays_to_j80_entropy": e_j80,
            "assays_saved_to_j80_vs_random": assays_saved_vs_rnd,
            "assays_saved_to_j80_vs_entropy": assays_saved_vs_ent,
            "cefw_cov_band_mean": [round(min(cov_curve), 4), round(max(cov_curve), 4)],
            "cefw_cov_all_seeds": [agg["cefw_act"]["min_coverage_all_seeds"], agg["cefw_act"]["max_coverage_all_seeds"]],
            "cefw_mean_under_coverage": agg["cefw_act"]["mean_under_coverage"],
            "cefw_max_under_coverage": agg["cefw_act"]["max_under_coverage"],
            "naive_min_cov_all_seeds": agg["cefw_act"]["min_naive_coverage_all_seeds"],
            "naive_mean_under_coverage": agg["cefw_act"]["mean_naive_under_coverage"],
            "cefw_worst_group_gap": agg["cefw_act"]["mean_worst_group_gap"],
        },
    }
    (ROOT / "cefw_act" / "reports" / "stage3_verdict.json").write_text(json.dumps(verdict, indent=2))
    print(f"\n[Stage 3] VERDICT: {verdict['status']} (elapsed={elapsed:.1f}s, VRAM={vram_gb:.3f} GB)")
    print(json.dumps(verdict["checks"], indent=2))
    print(json.dumps(verdict["summary_metrics"], indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
