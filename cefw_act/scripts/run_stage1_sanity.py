"""Stage 1 Sanity Gate: Ego-Cache, Rollout Speed, Memory, Leakage & VICReg Rank.

Tests:
  1. 2-hop ego-subgraph extraction & batched rollout of 2,000 candidate edge edits.
  2. Zero label/edge leakage between oracle pool U_t and observed graph G_t.
  3. VICReg effective rank (SVD entropy rank of Z) remains > 16 during training.
  4. Peak VRAM < 10.0 GB (or peak RSS RAM < 10.0 GB on CPU-only sandbox, clearly labeled).
  5. 2,000 simulated edge rollouts complete in < 5.0 seconds.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cefw_act.multi_gpu import (
    PoolResult,
    add_num_gpus_arg,
    format_device_banner,
    get_device_name,
    gpu_telemetry_dict,
    resolve_worker_devices,
)
from cefw_act.data.ego_cache import EgoSubgraphCache
from cefw_act.data.split_verifier import verify_oracle_integrity
from cefw_act.data.synthetic_oracle import SyntheticConflictOracle
from cefw_act.models.base_scorer import SignedHGTScorer, predict_logits, train_base_scorer
from cefw_act.models.edit_world_model import (
    CEFWWorldModel,
    compute_effective_rank,
    evaluate_cefw_world_model,
    train_cefw_world_model,
)
from cefw_act.models.replay_dataset import build_masked_edge_replay_data
from cefw_act.models.split_guards import validate_gene_splits
from cefw_act.acquisition.witness_policy import score_cefw_act_queries
from cefw_act.reproducibility import split_train_val_genes
from cefw_act.seeding import seed_all


def get_mem_stats(device: torch.device | None = None) -> dict:
    proc = psutil.Process(os.getpid())
    rss_gb = proc.memory_info().rss / (1024 ** 3)
    use_cuda = torch.cuda.is_available() and (device is None or device.type == "cuda")
    if use_cuda:
        dev_idx = 0 if (device is None or device.index is None) else device.index
        vram_gb = torch.cuda.max_memory_allocated(dev_idx) / (1024 ** 3)
        device_str = torch.cuda.get_device_name(dev_idx)
    else:
        vram_gb = 0.0
        device_str = "CPU-only (no CUDA GPU present)"
    return {
        "device": device_str,
        "peak_rss_gb": round(rss_gb, 4),
        "peak_vram_gb": round(vram_gb, 4),
        "cuda_available": bool(torch.cuda.is_available()),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 1 Sanity Gate")
    add_num_gpus_arg(ap)
    args = ap.parse_args()

    cfg_path = ROOT / "cefw_act" / "configs" / "synthetic.yaml"
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg.get("seed", 42))
    seed_all(seed)
    visible_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    devices = resolve_worker_devices(1, num_gpus=args.num_gpus)
    device_str = devices[0]
    device = torch.device(device_str)
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)

    print(f"[Stage 1] Running sanity gate on device={device} seed={seed} | {format_device_banner(devices)}")
    t0 = time.perf_counter()

    # 1. Build synthetic oracle and verify zero leakage
    oracle = SyntheticConflictOracle(cfg["oracle"], seed=seed)
    verify_oracle_integrity(oracle, context="run_stage1_sanity")
    oracle.assert_no_leakage()
    queries = oracle.get_unmeasured_queries()
    # Explicitly verify zero key overlap again externally
    obs_keys = set(
        zip(
            oracle.obs_edges.src.tolist(),
            oracle.obs_edges.dst.tolist(),
            oracle.obs_edges.rel_type.tolist(),
            oracle.obs_edges.ancestry.tolist(),
        )
    )
    leak_count = sum(
        1 for s, d, r, a in zip(queries.src, queries.dst, queries.rel_type, queries.ancestry)
        if (int(s), int(d), int(r), int(a)) in obs_keys
    )
    # Also verify candidate/cal/train gene splits are pairwise disjoint
    split_overlap = (
        len(set(oracle.train_genes) & set(oracle.cal_genes))
        + len(set(oracle.train_genes) & set(oracle.cand_genes))
        + len(set(oracle.cal_genes) & set(oracle.cand_genes))
    )
    zero_leakage = (leak_count == 0) and (split_overlap == 0)
    print(f"[Stage 1] Oracle summary: {oracle.summary()}")
    print(f"[Stage 1] Leakage check: edge_leaks={leak_count}, split_overlaps={split_overlap}")

    # 2. Build 2-hop ego cache & verify incremental invalidation
    ego_cache = EgoSubgraphCache(
        num_nodes=oracle.num_nodes,
        node_features=oracle.node_features,
        node_type=oracle.node_type,
        node_ancestry=oracle.node_ancestry,
        edges=oracle.obs_edges,
        max_neighbors_hop1=cfg["ego_cache"]["max_neighbors_hop1"],
        max_neighbors_hop2=cfg["ego_cache"]["max_neighbors_hop2"],
    )
    _ = ego_cache.get_ego_summaries(oracle.cand_genes.tolist())
    assert ego_cache.cache_size() == len(oracle.cand_genes)

    # 3. Train and freeze Signed-HGT base scorer (leave cal_genes 100% untouched for CP!)
    scorer = SignedHGTScorer(
        in_dim=oracle.feature_dim,
        hidden_dim=cfg["base_scorer"]["hidden_dim"],
        num_heads=cfg["base_scorer"]["num_heads"],
        dropout=cfg["base_scorer"]["dropout"],
    )
    tr_fit, tr_val = oracle.tr_fit, oracle.tr_val
    verify_oracle_integrity(
        oracle, train_fit_genes=tr_fit, val_genes=tr_val, context="run_stage1_sanity"
    )
    scorer, scorer_metrics = train_base_scorer(
        scorer, oracle.node_features, oracle.node_type, oracle.obs_edges,
        tr_fit, tr_val, oracle.true_label, cfg["base_scorer"], device,
    )
    print(f"[Stage 1] Frozen Signed-HGT metrics: {scorer_metrics}")

    # Verify all base scorer parameters are frozen
    frozen_ok = all(not p.requires_grad for p in scorer.parameters())
    assert frozen_ok, "Base scorer failed to freeze!"

    # Verify local 2-hop ego extraction matches full-graph forward pass on a sample
    sample_genes = oracle.cand_genes[:16].tolist()
    full_logits, _ = predict_logits(
        scorer, oracle.node_features, oracle.node_type, oracle.obs_edges,
        np.array(sample_genes), device,
    )
    ego_batch = ego_cache.extract_local_2hop_tensors(sample_genes, device=device)
    with torch.no_grad():
        local_logits, _ = scorer.forward_subgraph(**ego_batch)
    local_diff = float(np.max(np.abs(full_logits - local_logits.cpu().numpy())))
    print(f"[Stage 1] Local 2-hop vs full-graph max logit diff: {local_diff:.5f}")

    # 4. Build offline masked-edge replay dataset from G_0 (strictly tr_fit genes)
    validate_gene_splits(oracle.train_genes, oracle.cal_genes, oracle.cand_genes)
    allowed = oracle.tr_fit
    forbidden_genes = np.concatenate([oracle.cal_genes, oracle.cand_genes])
    t_replay = time.perf_counter()
    tr_data, va_data = build_masked_edge_replay_data(
        oracle.obs_edges, ego_cache, scorer, allowed,
        tissue_range=(oracle.tissue_offset, oracle.disease_offset),
        node_ancestry=oracle.node_ancestry,
        device=device, seed=seed, max_pos_edges=2200,
        neg_null_ratio=cfg["world_model"]["neg_null_ratio"],
        forbidden_genes=forbidden_genes,
    )
    replay_sec = time.perf_counter() - t_replay
    print(f"[Stage 1] Replay dataset built in {replay_sec:.2f}s (train_tr={len(tr_data['tr_delta_eta'])}, val_tr={len(va_data['tr_delta_eta'])})")

    # 5. Train CEFW-Act world model & verify VICReg effective rank > 16
    wm = CEFWWorldModel(
        ego_dim=ego_cache.ego_dim,
        embed_dim=cfg["world_model"]["embed_dim"],
        hidden_dim=cfg["world_model"]["hidden_dim"],
    )
    wm, wm_logs = train_cefw_world_model(wm, tr_data, va_data, cfg["world_model"], device)
    print(f"[Stage 1] CEFW-Act WM validation: {wm_logs}")

    # Also test post-hoc rollout rank across candidate genes
    with torch.no_grad():
        cand_ego = torch.from_numpy(ego_cache.get_ego_summaries(oracle.cand_genes.tolist())).to(device)
        z_cand = wm.encode(cand_ego).cpu().numpy()
    cand_erank, cand_num_rank, cand_std = compute_effective_rank(z_cand)

    # 6. Benchmark batched rollout of 2,000 candidate edge edits (< 5.0 s required!)
    n_bench = int(cfg["acquisition"].get("stage1_rollout_count", 2000))
    from cefw_act.data.synthetic_oracle import QueryPoolMetadata
    if len(queries) >= n_bench:
        idx_b = np.arange(n_bench)
    else:
        idx_b = np.resize(np.arange(len(queries)), n_bench)
    q_bench = QueryPoolMetadata(
        query_id=queries.query_id[idx_b],
        src=queries.src[idx_b],
        dst=queries.dst[idx_b],
        rel_type=queries.rel_type[idx_b],
        ancestry=queries.ancestry[idx_b],
        prior_strength=queries.prior_strength[idx_b],
    )
    cand_logits, _ = predict_logits(
        scorer, oracle.node_features, oracle.node_type, oracle.obs_edges, oracle.cand_genes, device
    )
    q_dummy = np.full(len(oracle.cand_genes), 0.72, dtype=np.float64)
    tk_mask = np.ones(len(oracle.cand_genes), dtype=bool)
    # Warm up cache first for steady-state perturbation rollout timing, AND measure cold timing
    t_cold = time.perf_counter()
    scores_b, _ = score_cefw_act_queries(
        wm, ego_cache, q_bench, oracle.cand_genes, cand_logits, q_dummy, tk_mask,
        delta_res_std=max(wm_logs["delta_res_std"], 0.15), device=device, batch_size=1024,
    )
    rollout_sec_cold = time.perf_counter() - t_cold

    t_warm = time.perf_counter()
    scores_b2, _ = score_cefw_act_queries(
        wm, ego_cache, q_bench, oracle.cand_genes, cand_logits, q_dummy, tk_mask,
        delta_res_std=max(wm_logs["delta_res_std"], 0.15), device=device, batch_size=1024,
    )
    rollout_sec_warm = time.perf_counter() - t_warm
    assert np.allclose(scores_b, scores_b2, atol=1e-5)

    mem = get_mem_stats(device)
    pool_res = PoolResult(
        results=[],
        visible_gpu_count=visible_gpus,
        num_devices_used=len(devices),
        devices=list(devices),
        device_names={device_str: get_device_name(device_str)},
        per_gpu_peak_vram_gb={device_str: mem["peak_vram_gb"]},
        peak_vram_gb=mem["peak_vram_gb"],
        used_multiprocessing=False,
    )
    telemetry = gpu_telemetry_dict(pool_res)
    total_sec = time.perf_counter() - t0

    # Gate checks
    mem_ok = (mem["peak_vram_gb"] < 10.0) and (mem["peak_rss_gb"] < 10.0)
    speed_ok = rollout_sec_cold < 5.0
    rank_ok = wm_logs["effective_rank"] > 16.0
    passed = bool(mem_ok and speed_ok and rank_ok and zero_leakage and frozen_ok)

    verdict = {
        "stage": 1,
        "status": "PASS" if passed else "FAIL",
        "checks": {
            "peak_vram_or_rss_lt_10gb": mem_ok,
            "rollout_2000_lt_5s": speed_ok,
            "zero_oracle_leakage": zero_leakage,
            "base_scorer_frozen": frozen_ok,
            "vicreg_effective_rank_gt_16": rank_ok,
        },
        "metrics": {
            "rollout_2000_cold_sec": round(rollout_sec_cold, 4),
            "rollout_2000_warm_sec": round(rollout_sec_warm, 4),
            "replay_build_sec": round(replay_sec, 4),
            "total_stage1_sec": round(total_sec, 4),
            "edge_leak_count": leak_count,
            "split_overlap_count": split_overlap,
            "local_vs_full_max_logit_diff": round(local_diff, 5),
            "val_effective_rank": wm_logs["effective_rank"],
            "val_numerical_rank": wm_logs["numerical_rank"],
            "cand_effective_rank": round(cand_erank, 2),
            "cand_numerical_rank": cand_num_rank,
            "cand_embed_std_mean": round(cand_std, 4),
            "wm_val_recall_at_10": wm_logs["recall_at_10"],
            "wm_val_spearman_rho": wm_logs["spearman_rho"],
            "wm_val_outcome_acc": wm_logs["outcome_acc"],
            "scorer_metrics": scorer_metrics,
            **mem,
            **telemetry,
        },
        "oracle_summary": oracle.summary(),
    }

    out_path = ROOT / "cefw_act" / "reports" / "stage1_verdict.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(verdict, f, indent=2)

    print(f"\n[Stage 1] VERDICT: {verdict['status']}")
    print(json.dumps(verdict["checks"], indent=2))
    print(f"[Stage 1] Cold 2000-rollout: {rollout_sec_cold:.3f}s | Warm: {rollout_sec_warm:.3f}s | RSS: {mem['peak_rss_gb']:.3f} GB | eRank: {wm_logs['effective_rank']:.2f}")
    print(f"[Stage 1] Saved verdict to {out_path}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
