"""Sequential Gate Runner for CEFW-Act v4 (3-Pillar Upgrade: G0 -> G1 -> G2 -> G3).

Modes:
  - g0: ChannelDecoupledSignedHGT + train-only ESM-2 650M PCA-32 ceiling check
        (plus optional ablations: decoupled-only without ESM-2, ESM-2-only, HistGBT/LGB probe)
        Pass targets: valAUC >= 0.72, T2D delta_R@10 >= 0.75, VRAM < 0.8 GB.
  - g1: M=5 heteroscedastic beta-NLL ensemble (H=1) epistemic calibration & RMSE check
        vs deterministic CEFWWorldModel on the exact same frozen v4 scorer + replay tuples.
        Pass targets: r(|err|, sigma_tot) >= 0.28, beats deterministic delta_rmse,
        VRAM < 1.1 GB, rollout < 0.8 s/round.
  - g2: Full closed-loop benchmark (15 seeds, chunkable via --seeds) comparing
        random, entropy, bald, jepa, go_cbed, cefw_v4_disc_amb, cefw_v4_ecsc_nodiv,
        cefw_v4_ecsc_det, and cefw_v4_ecsc (M=5 + E-CSC + rho=0.5 batch diversity).
        Preserves exact frozen scorer + finite-sample Mondrian+TV calibrator.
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
from scipy.stats import kendalltau, spearmanr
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
from cefw_act.data.ego_cache import EgoSubgraphCache
from cefw_act.data.proxy_replay_ad import load_primekg_ad_stripped_context
from cefw_act.data.proxy_replay_v3 import load_gtex_v10_matrix, load_primekg_stripped_context
from cefw_act.data.split_verifier import verify_oracle_integrity
from cefw_act.data.proxy_replay_v4 import (
    CAUSAL_REL_TYPES,
    RealADv4Oracle,
    RealT2Dv4Oracle,
    load_esm2_lookup,
)
from cefw_act.models.base_scorer import (
    ChannelDecoupledSignedHGT,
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
    CEFWProbabilisticEnsemble,
    CEFWWorldModel,
    train_cefw_ensemble,
    train_cefw_world_model,
)
from cefw_act.seeding import derive_seed, seed_all
from cefw_act.models.replay_dataset import build_masked_edge_replay_data
from cefw_act.models.split_guards import validate_gene_splits

SEEDS_15 = [42, 123, 2026, 7, 99, 1, 2, 3, 5, 11, 13, 17, 19, 23, 29]


def jaccard_topk(a: np.ndarray, b: np.ndarray, k: int = 50) -> float:
    ta = set(np.argsort(-a)[:k].tolist())
    tb = set(np.argsort(-b)[:k].tolist())
    return float(len(ta & tb) / max(len(ta | tb), 1))


def kendall_topk(a: np.ndarray, b: np.ndarray, k: int = 50) -> float:
    idx = np.argsort(-b)[:k]
    tau = kendalltau(a[idx], b[idx]).statistic
    return 0.0 if (tau is None or np.isnan(tau)) else float(tau)


def precision_at_k(scores: np.ndarray, y_bin: np.ndarray, k: int = 50) -> float:
    return float(y_bin[np.argsort(-scores)[:k]].mean())


def ndcg_at_k(scores: np.ndarray, rel: np.ndarray, k: int = 50) -> float:
    top_idx = np.argsort(-scores)[:k]
    ideal_idx = np.argsort(-rel)[:k]
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = float(np.sum((2.0 ** np.clip(rel[top_idx], 0.0, 1.0) - 1.0) * discounts))
    idcg = float(np.sum((2.0 ** np.clip(rel[ideal_idx], 0.0, 1.0) - 1.0) * discounts))
    return float(dcg / idcg) if idcg > 1e-12 else 0.0


def strata_names_for(disease: str) -> dict:
    if disease == "t2d":
        return {
            0: "CSA_depleted_high_deg",
            1: "CSA_depleted_low_deg",
            2: "CSA_covered_high_deg",
            3: "CSA_covered_low_deg",
        }
    return {
        0: "cov_high_deg",
        1: "cov_low_deg",
        2: "scarce_high_deg",
        3: "scarce_low_deg",
    }


def make_oracle(
    disease: str,
    seed: int,
    esm2_map,
    esm2_pca_dim: int,
    pkg_cache,
    gtex_cache,
    overlay_cache=None,
):
    if disease == "t2d":
        return RealT2Dv4Oracle(
            overlay_dir=os.environ["CEFW_OVERLAY_DIR"],
            primekg_dir=os.environ["CEFW_PRIMEKG_DIR"],
            gtex_path=os.environ["CEFW_GTEX_PATH"],
            esm2_map=esm2_map,
            esm2_pca_dim=esm2_pca_dim,
            seed=seed,
            max_genes=3600,
            num_candidates=350,
            num_cal_genes=500,
            primekg_cache=pkg_cache,
            gtex_cache=gtex_cache,
            overlay_cache=overlay_cache,
        )
    return RealADv4Oracle(
        ad_overlay_dir=os.environ["CEFW_AD_OVERLAY_DIR"],
        gnomad_path=Path(os.environ["CEFW_OVERLAY_DIR"]) / "gnomad_v41_primekg_genes.parquet",
        primekg_dir=os.environ["CEFW_PRIMEKG_DIR"],
        gtex_path=os.environ["CEFW_GTEX_PATH"],
        esm2_map=esm2_map,
        esm2_pca_dim=esm2_pca_dim,
        seed=seed,
        max_genes=3600,
        num_candidates=350,
        num_cal_genes=500,
        primekg_cache=pkg_cache,
        gtex_cache=gtex_cache,
        overlay_cache=overlay_cache,
    )


def run_tabular_probe(oracle, tr_fit, tr_val) -> dict:
    """Fast tree probe (LightGBM if available else HistGBT) to test label-intrinsic valAUC ceiling."""
    X_tr = oracle.node_features[tr_fit]
    y_tr = oracle.label_2609[tr_fit]
    X_va = oracle.node_features[tr_val]
    y_va = oracle.label_2609[tr_val]
    try:
        import lightgbm as lgb
        clf = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31, random_state=oracle.seed, verbose=-1)
        clf.fit(X_tr, y_tr)
        p = clf.predict_proba(X_va)[:, 1]
        kind = "LightGBM"
    except Exception:
        from sklearn.ensemble import HistGradientBoostingClassifier
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=31, random_state=oracle.seed)
        clf.fit(X_tr, y_tr)
        p = clf.predict_proba(X_va)[:, 1]
        kind = "HistGradientBoosting"
    return {
        "probe_model": kind,
        "probe_val_auroc": round(float(roc_auc_score(y_va, p)), 4),
        "probe_val_auprc": round(float(average_precision_score(y_va, p)), 4),
    }


def make_ego_cache(oracle, cfg: dict, device: Optional[torch.device] = None) -> EgoSubgraphCache:
    return EgoSubgraphCache(
        num_nodes=oracle.num_nodes,
        node_features=oracle.node_features,
        node_type=oracle.node_type,
        node_ancestry=oracle.node_ancestry,
        edges=oracle.obs_edges,
        num_rel_types=getattr(oracle, "num_rel_types", 4),
        max_neighbors_hop1=cfg["ego_cache"]["max_neighbors_hop1"],
        max_neighbors_hop2=cfg["ego_cache"]["max_neighbors_hop2"],
        causal_rel_types=CAUSAL_REL_TYPES,
        summary_mask_feat_cols=getattr(oracle, "summary_mask_feat_cols", None),
    )
    return {"row": row, "summary_line": summary_line}


def run_g0(args, cfg: dict, device: Optional[torch.device] = None) -> dict:
    esm2_map = load_esm2_lookup(os.environ["CEFW_ESM2_DIR"])
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    num_gpus = getattr(args, "num_gpus", None)
    devices = resolve_worker_devices(len(seeds), num_gpus=num_gpus)
    out = {"gate": "G0", "seeds": seeds, "diseases": {}}
    pool_results = []

    for disease in ["t2d", "ad"]:
        print(f"\n=== [G0] Disease={disease.upper()} | seeds={seeds} ===", flush=True)
        seed_all(seeds[0])
        base_o = make_oracle(disease, seeds[0], esm2_map, args.esm2_pca_dim, None, None)
        pkg_c = base_o.primekg_meta
        gtex_c = base_o.gtex_cache
        ov_c = base_o.overlay_cache

        rows = []
        for si, seed in enumerate(seeds):
            seed_all(seed)
            oracle = base_o if seed == seeds[0] else make_oracle(disease, seed, esm2_map, args.esm2_pca_dim, pkg_c, gtex_c)
            tr_rng = np.random.default_rng(seed + 101)
            tr_perm = tr_rng.permutation(oracle.train_genes)
            n_fit = int(len(tr_perm) * 0.8)
            tr_fit, tr_val = tr_perm[:n_fit], tr_perm[n_fit:]
            verify_oracle_integrity(
                oracle, train_fit_genes=tr_fit, val_genes=tr_val, context=f"run_v4_gates.g0:{disease}:seed={seed}"
            )

            # Main G0 model: ChannelDecoupledSignedHGT + ESM-2 PCA-32
            scorer = ChannelDecoupledSignedHGT(
                in_dim=oracle.feature_dim,
                hidden_dim=cfg["base_scorer"]["hidden_dim"],
                num_heads=cfg["base_scorer"]["num_heads"],
                num_rel_types=4,
                causal_rel_types=CAUSAL_REL_TYPES,
                dropout=cfg["base_scorer"]["dropout"],
            )
            scorer, sm = train_base_scorer(
                scorer, oracle.node_features, oracle.node_type, oracle.obs_edges_0,
                tr_fit, tr_val, oracle.label_2609, cfg["base_scorer"], device,
            )

            # Check single-seed ESM-2 ablation (without ESM-2)
            if args.esm2_pca_dim > 0:
                oracle_no_esm = make_oracle(disease, seed, None, 0, pkg_c, gtex_c)
                verify_oracle_integrity(
                    oracle_no_esm, train_fit_genes=tr_fit, val_genes=tr_val,
                    context=f"run_v4_gates.g0_no_esm:{disease}:seed={seed}",
                )
                sc_no_esm = ChannelDecoupledSignedHGT(
                    in_dim=oracle_no_esm.feature_dim,
                    hidden_dim=cfg["base_scorer"]["hidden_dim"],
                    num_heads=cfg["base_scorer"]["num_heads"],
                    num_rel_types=4,
                    causal_rel_types=CAUSAL_REL_TYPES,
                    dropout=cfg["base_scorer"]["dropout"],
                )
                sc_no_esm, sm_no_esm = train_base_scorer(
                    sc_no_esm, oracle_no_esm.node_features, oracle_no_esm.node_type, oracle_no_esm.obs_edges_0,
                    tr_fit, tr_val, oracle_no_esm.label_2609, cfg["base_scorer"], device,
                )
            else:
                sm_no_esm = sm

            # Tabular probe on full v4 features (with ESM-2) to test label-intrinsic ceiling
            probe = run_tabular_probe(oracle, tr_fit, tr_val)

            # Measure delta_R@10 on masked-edge replay with ChannelDecoupledSignedHGT
            ego_0 = make_ego_cache(oracle, cfg)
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
            wm = CEFWWorldModel(ego_dim=ego_0.ego_dim, embed_dim=64, hidden_dim=128, num_rel_types=4)
            wm, wm_val = train_cefw_world_model(wm, tr_data, va_data, cfg["world_model"], device)

            # Exact single-edge shift magnitude audit (verifies un-diluted causal jumps)
            mean_abs_shift = float(np.mean(np.abs(va_data["tr_delta_eta"][va_data["tr_outcome"] != 0])))

            r = {
                "seed": seed,
                "esm2_cov": oracle.esm2_coverage,
                "decoupled_esm2": sm,
                "decoupled_no_esm2": sm_no_esm,
                "tabular_probe": probe,
                "wm_val": wm_val,
                "mean_abs_single_edge_shift": round(mean_abs_shift, 4),
            }
            rows.append(r)
            print(
                f"  [{disease} s={seed:4d}] valAUC={sm['val_auroc']:.4f} (noESM={sm_no_esm['val_auroc']:.4f}, {probe['probe_model']}={probe['probe_val_auroc']:.4f}) | "
                f"dR@10={wm_val['recall_at_10']:.4f} rho={wm_val['spearman_rho']:.4f} rmse={wm_val['delta_rmse']:.4f} | |dEta|={mean_abs_shift:.4f}",
                flush=True,
            )

        out["diseases"][disease] = {
            "rows": rows,
            "mean_val_auroc": round(float(np.mean([r["decoupled_esm2"]["val_auroc"] for r in rows])), 4),
            "mean_val_auprc": round(float(np.mean([r["decoupled_esm2"]["val_auprc"] for r in rows])), 4),
            "mean_no_esm_val_auroc": round(float(np.mean([r["decoupled_no_esm2"]["val_auroc"] for r in rows])), 4),
            "mean_probe_val_auroc": round(float(np.mean([r["tabular_probe"]["probe_val_auroc"] for r in rows])), 4),
            "mean_delta_r10": round(float(np.mean([r["wm_val"]["recall_at_10"] for r in rows])), 4),
            "mean_rho": round(float(np.mean([r["wm_val"]["spearman_rho"] for r in rows])), 4),
            "mean_delta_rmse": round(float(np.mean([r["wm_val"]["delta_rmse"] for r in rows])), 4),
            "mean_abs_shift": round(float(np.mean([r["mean_abs_single_edge_shift"] for r in rows])), 4),
            "esm2_coverage": rows[0]["esm2_cov"],
        }

    telemetry = merge_gpu_telemetry(pool_results)
    out.update(telemetry)
    vram_gb = telemetry["peak_vram_gb"]
    g0_t2d = out["diseases"]["t2d"]
    g0_ad = out["diseases"]["ad"]
    checks = {
        "t2d_val_auroc_ge_072": g0_t2d["mean_val_auroc"] >= 0.72,
        "ad_val_auroc_ge_072": g0_ad["mean_val_auroc"] >= 0.72,
        "t2d_delta_r10_ge_075": g0_t2d["mean_delta_r10"] >= 0.75,
        "vram_lt_08gb": vram_gb < 0.8,
    }
    out["checks"] = checks
    out["verdict"] = "PASS" if all(checks.values()) else "PARTIAL_OR_FAIL"
    print(f"\n[G0 VERDICT] {out['verdict']} | checks={checks} | VRAM={vram_gb:.3f} GB | per_gpu={telemetry['per_gpu_peak_vram_gb']}", flush=True)
    return out


def _run_g1_seed(seed: int, device: torch.device, shared_data: dict, worker_cfg: dict) -> dict:
    seed_worker_rng(seed, device)
    disease = worker_cfg["disease"]
    cfg = worker_cfg["cfg"]
    esm2_pca_dim = worker_cfg["esm2_pca_dim"]
    betas = worker_cfg["betas"]
    esm2_map = shared_data["esm2_map"]
    pkg_c = shared_data["pkg_c"]
    gtex_c = shared_data["gtex_c"]

    oracle = make_oracle(disease, seed, esm2_map, esm2_pca_dim, pkg_c, gtex_c)
    tr_rng = np.random.default_rng(seed + 101)
    tr_perm = tr_rng.permutation(oracle.train_genes)
    n_fit = int(len(tr_perm) * 0.8)
    scorer = ChannelDecoupledSignedHGT(
        in_dim=oracle.feature_dim, hidden_dim=cfg["base_scorer"]["hidden_dim"],
        num_heads=cfg["base_scorer"]["num_heads"], num_rel_types=4,
        causal_rel_types=CAUSAL_REL_TYPES, dropout=cfg["base_scorer"]["dropout"],
    )
    scorer, sm = train_base_scorer(
        scorer, oracle.node_features, oracle.node_type, oracle.obs_edges_0,
        tr_perm[:n_fit], tr_perm[n_fit:], oracle.label_2609, cfg["base_scorer"], device,
    )
    ego_0 = make_ego_cache(oracle, cfg)
    allowed = np.concatenate([oracle.train_genes, oracle.cal_genes])
    tr_data, va_data = build_masked_edge_replay_data(
        oracle.obs_edges_0, ego_0, scorer, allowed,
        tissue_range=(oracle.tissue_offset, oracle.tissue_offset + len(oracle.obs_tissues)),
        node_ancestry=oracle.node_ancestry, device=device, seed=seed, max_pos_edges=4000, neg_null_ratio=0.30,
    )

    det_wm = CEFWWorldModel(ego_dim=ego_0.ego_dim, embed_dim=64, hidden_dim=128, num_rel_types=4)
    det_wm, det_val = train_cefw_world_model(det_wm, tr_data, va_data, cfg["world_model"], device)

    ens_by_beta = {}
    lines = []
    for b in betas:
        ens = CEFWProbabilisticEnsemble(ego_dim=ego_0.ego_dim, num_members=5, embed_dim=64, hidden_dim=128, num_rel_types=4)
        ens, ens_val = train_cefw_ensemble(ens, tr_data, va_data, cfg["world_model"], device, base_seed=seed, beta_nll=b)
        q = oracle.get_unmeasured_queries()
        c_logits, _ = predict_logits(scorer, oracle.node_features, oracle.node_type, oracle.obs_edges_0, oracle.cand_genes, device)
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(device)
        t_r = time.perf_counter()
        _, _ = score_ecsc_queries(ens, ego_0, q, oracle.cand_genes, c_logits, np.full(len(oracle.cand_genes), 0.85), 50, device)
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(device)
        ens_val["rollout_sec"] = round(time.perf_counter() - t_r, 4)
        ens_val["num_queries_bench"] = len(q)
        ens_by_beta[str(b)] = ens_val
        lines.append(
            f"  [{disease} s={seed:4d} beta={b} dev={device}] det_rmse={det_val['delta_rmse']:.4f} -> ens_rmse={ens_val['delta_rmse']:.4f} | "
            f"r(|err|,sig)={ens_val['err_sigma_pearson']:.4f} (rho={ens_val['err_sigma_spearman']:.4f}, ep={ens_val['err_sigma_ep_pearson']:.4f}) | "
            f"dR@10={ens_val['recall_at_10']:.4f} | sig_al={ens_val['sigma_al_mean']:.3f} sig_ep={ens_val['sigma_ep_mean']:.3f} | rollout={ens_val['rollout_sec']:.3f}s"
        )
    return {
        "row": {"seed": seed, "scorer": sm, "det_val": det_val, "ens_by_beta": ens_by_beta},
        "summary_lines": lines,
    }


def run_g1(args, cfg: dict, device: Optional[torch.device] = None) -> dict:
    esm2_map = load_esm2_lookup(os.environ["CEFW_ESM2_DIR"])
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    betas = [float(x) for x in args.betas.split(",") if x.strip()]
    num_gpus = getattr(args, "num_gpus", None)
    devices = resolve_worker_devices(len(seeds), num_gpus=num_gpus)
    out = {"gate": "G1", "seeds": seeds, "betas": betas, "diseases": {}}
    pool_results = []

    diseases = [x.strip() for x in args.g1_diseases.split(",") if x.strip()]
    for disease in diseases:
        print(f"\n=== [G1] Disease={disease.upper()} | seeds={seeds} | betas={betas} ===", flush=True)
        seed_all(seeds[0])
        base_o = make_oracle(disease, seeds[0], esm2_map, args.esm2_pca_dim, None, None)
        pkg_c = base_o.primekg_meta
        gtex_c = base_o.gtex_cache
        ov_c = base_o.overlay_cache

        d_rows = []
        for seed in seeds:
            seed_all(seed)
            oracle = base_o if seed == seeds[0] else make_oracle(disease, seed, esm2_map, args.esm2_pca_dim, pkg_c, gtex_c)
            tr_rng = np.random.default_rng(seed + 101)
            tr_perm = tr_rng.permutation(oracle.train_genes)
            n_fit = int(len(tr_perm) * 0.8)
            tr_fit, tr_val = tr_perm[:n_fit], tr_perm[n_fit:]
            verify_oracle_integrity(
                oracle, train_fit_genes=tr_fit, val_genes=tr_val, context=f"run_v4_gates.g1:{disease}:seed={seed}"
            )
            scorer = ChannelDecoupledSignedHGT(
                in_dim=oracle.feature_dim, hidden_dim=cfg["base_scorer"]["hidden_dim"],
                num_heads=cfg["base_scorer"]["num_heads"], num_rel_types=4,
                causal_rel_types=CAUSAL_REL_TYPES, dropout=cfg["base_scorer"]["dropout"],
            )
            scorer, sm = train_base_scorer(
                scorer, oracle.node_features, oracle.node_type, oracle.obs_edges_0,
                tr_fit, tr_val, oracle.label_2609, cfg["base_scorer"], device,
            )
            ego_0 = make_ego_cache(oracle, cfg)
            validate_gene_splits(oracle.train_genes, oracle.cal_genes, oracle.cand_genes)
            allowed = oracle.train_genes
            forbidden_genes = np.concatenate([oracle.cal_genes, oracle.cand_genes])
            tr_data, va_data = build_masked_edge_replay_data(
                oracle.obs_edges_0, ego_0, scorer, allowed,
                tissue_range=(oracle.tissue_offset, oracle.tissue_offset + len(oracle.obs_tissues)),
                node_ancestry=oracle.node_ancestry, device=device, seed=seed, max_pos_edges=4000, neg_null_ratio=0.30,
                forbidden_genes=forbidden_genes,
            )

            det_wm = CEFWWorldModel(ego_dim=ego_0.ego_dim, embed_dim=64, hidden_dim=128, num_rel_types=4)
            det_wm, det_val = train_cefw_world_model(det_wm, tr_data, va_data, cfg["world_model"], device)

            ens_by_beta = {}
            for b in betas:
                ens = CEFWProbabilisticEnsemble(ego_dim=ego_0.ego_dim, num_members=5, embed_dim=64, hidden_dim=128, num_rel_types=4)
                ens, ens_val = train_cefw_ensemble(ens, tr_data, va_data, cfg["world_model"], device, base_seed=seed, beta_nll=b)
                # Benchmark single-round rollout latency over full U_0
                q = oracle.get_unmeasured_queries()
                c_logits, _ = predict_logits(scorer, oracle.node_features, oracle.node_type, oracle.obs_edges_0, oracle.cand_genes, device)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t_r = time.perf_counter()
                _, _ = score_ecsc_queries(
                    ens, ego_0, q, oracle.cand_genes, c_logits, np.full(len(oracle.cand_genes), 0.85), 50, device,
                    tau_seed=derive_seed(seed, "g1_bench", b),
                )
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                ens_val["rollout_sec"] = round(time.perf_counter() - t_r, 4)
                ens_val["num_queries_bench"] = len(q)
                ens_by_beta[str(b)] = ens_val
                print(
                    f"  [{disease} s={seed:4d} beta={b}] det_rmse={det_val['delta_rmse']:.4f} -> ens_rmse={ens_val['delta_rmse']:.4f} | "
                    f"r(|err|,sig)={ens_val['err_sigma_pearson']:.4f} (rho={ens_val['err_sigma_spearman']:.4f}, ep={ens_val['err_sigma_ep_pearson']:.4f}) | "
                    f"dR@10={ens_val['recall_at_10']:.4f} | sig_al={ens_val['sigma_al_mean']:.3f} sig_ep={ens_val['sigma_ep_mean']:.3f} | rollout={ens_val['rollout_sec']:.3f}s",
                    flush=True,
                )
            d_rows.append({"seed": seed, "scorer": sm, "det_val": det_val, "ens_by_beta": ens_by_beta})

        summary = {"det_rmse_mean": round(float(np.mean([r["det_val"]["delta_rmse"] for r in d_rows])), 4), "by_beta": {}}
        for b in betas:
            bk = str(b)
            vals = [r["ens_by_beta"][bk] for r in d_rows]
            summary["by_beta"][bk] = {
                "ens_rmse_mean": round(float(np.mean([v["delta_rmse"] for v in vals])), 4),
                "err_sigma_pearson_mean": round(float(np.mean([v["err_sigma_pearson"] for v in vals])), 4),
                "err_sigma_spearman_mean": round(float(np.mean([v["err_sigma_spearman"] for v in vals])), 4),
                "err_sigma_ep_pearson_mean": round(float(np.mean([v["err_sigma_ep_pearson"] for v in vals])), 4),
                "delta_r10_mean": round(float(np.mean([v["recall_at_10"] for v in vals])), 4),
                "rho_mean": round(float(np.mean([v["spearman_rho"] for v in vals])), 4),
                "rollout_sec_mean": round(float(np.mean([v["rollout_sec"] for v in vals])), 4),
            }
        out["diseases"][disease] = {"rows": d_rows, "summary": summary}

    telemetry = merge_gpu_telemetry(pool_results)
    out.update(telemetry)
    vram_gb = telemetry["peak_vram_gb"]
    d_keys = list(out["diseases"].keys())
    best_b = max(betas, key=lambda b: min(
        out["diseases"][dk]["summary"]["by_beta"][str(b)]["err_sigma_pearson_mean"] for dk in d_keys
    ))
    checks = {"vram_lt_11gb": vram_gb < 1.1}
    for dk in d_keys:
        bd = out["diseases"][dk]["summary"]
        bk = str(best_b)
        checks[f"{dk}_r_ge_028"] = bd["by_beta"][bk]["err_sigma_pearson_mean"] >= 0.28
        checks[f"{dk}_beats_det_rmse"] = bd["by_beta"][bk]["ens_rmse_mean"] < bd["det_rmse_mean"]
        checks[f"{dk}_rollout_lt_08s"] = bd["by_beta"][bk]["rollout_sec_mean"] < 0.8
    out["best_beta"] = best_b
    out["checks"] = checks
    out["verdict"] = "PASS" if all(checks.values()) else "PARTIAL_OR_FAIL"
    print(f"\n[G1 VERDICT] {out['verdict']} | best_beta={best_b} | checks={checks} | VRAM={vram_gb:.3f} GB | per_gpu={telemetry['per_gpu_peak_vram_gb']}", flush=True)
    return out


def run_g2_episode(
    policy_name: str,
    oracle,
    scorer,
    det_wm: CEFWWorldModel,
    ens_wm: CEFWProbabilisticEnsemble,
    jepa: EMAGraphJEPA,
    go_init_state: dict,
    delta_res_std: float,
    cand_logits_full: np.ndarray,
    cfg: dict,
    disease: str,
    device: torch.device,
    seed: int,
    diversity_rho: float = 0.5,
) -> dict:
    oracle.reset_closed_loop()
    rng = np.random.default_rng(derive_seed(seed, policy_name))
    ego_cache = make_ego_cache(oracle, cfg)
    go_model = VariationalEIGProxy(ego_dim=ego_cache.ego_dim, latent_dim=32, hidden_dim=96, num_rel_types=4).to(device)
    go_model.load_state_dict(go_init_state)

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
        oracle.node_ancestry[oracle.cal_genes], obs_deg_0[oracle.cal_genes], np.zeros(len(oracle.cal_genes)), deg_threshold=deg_thr
    )
    cand_groups, _ = make_group_ids(
        oracle.node_ancestry[oracle.cand_genes], obs_deg_0[oracle.cand_genes], np.zeros(len(oracle.cand_genes)), deg_threshold=deg_thr
    )

    rounds = int(cfg["acquisition"]["rounds"])
    batch_size = int(cfg["acquisition"]["batch_size"])
    eps_g = float(cfg["acquisition"]["eps_greedy"])
    temp = float(cfg["acquisition"]["temperature"])
    stab_k = int(cfg["acquisition"]["stability_top_k"])
    tot_wit = int(oracle._oracle_is_witness.sum())
    top50_full_set = set(oracle.cand_genes[np.argsort(-cand_logits_full)[:stab_k]].tolist())

    y_2612 = oracle.true_label[oracle.cand_genes]
    s_2612 = oracle.score_2612[oracle.cand_genes]
    new_m = oracle.is_new_2612[oracle.cand_genes]
    clin_m = oracle.has_clinical_2612[oracle.cand_genes]

    cum_q, cum_nn, cum_wit, cum_t50_wit = 0, 0, 0, 0
    logs = []

    def log_r(r_i: int, snap, cand_logits: np.ndarray, surr_corr=None):
        j50 = jaccard_topk(cand_logits, cand_logits_full, k=stab_k)
        kt50 = kendall_topk(cand_logits, cand_logits_full, k=stab_k)
        p50 = precision_at_k(cand_logits, y_2612, k=stab_k)
        ndcg50 = ndcg_at_k(cand_logits, s_2612, k=stab_k)
        top_idx = np.argsort(-cand_logits)[:stab_k]
        p_c = 1.0 / (1.0 + np.exp(-np.clip(cand_logits, -30, 30)))
        auprc_2612 = float(average_precision_score(y_2612, p_c))
        auroc_2612 = float(roc_auc_score(y_2612, p_c))
        target = 1.0 - alpha
        ws_cov = min(snap.group_coverages.values()) if snap.group_coverages else snap.empirical_coverage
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
            "auprc_2612": round(auprc_2612, 4),
            "auroc_2612": round(auroc_2612, 4),
            "empirical_coverage": snap.empirical_coverage,
            "under_coverage": round(max(0.0, target - snap.empirical_coverage), 4),
            "worst_stratum_coverage": round(ws_cov, 4),
            "worst_stratum_under_coverage": round(max(0.0, target - ws_cov), 4),
            "naive_coverage": snap.naive_coverage,
            "naive_under_coverage": round(max(0.0, target - snap.naive_coverage), 4),
            "tv_coverage": snap.tv_coverage,
            "worst_group_gap": snap.worst_group_gap,
            "group_coverages": snap.group_coverages,
            "shortlist_size": snap.shortlist_size,
            "surrogate_shift_corr": surr_corr,
        })

    cal_logits, _ = predict_logits(scorer, oracle.node_features, oracle.node_type, oracle.obs_edges, oracle.cal_genes, device)
    cand_logits, _ = predict_logits(scorer, oracle.node_features, oracle.node_type, oracle.obs_edges, oracle.cand_genes, device)
    cp.update_density_ratio_weights(
        cal_logits, cal_groups, cand_logits, cand_groups,
        round_idx=0,
        cal_degrees=obs_deg[oracle.cal_genes],
        cand_degrees=obs_deg[oracle.cand_genes],
    )
    snap = cp.calibrate_and_evaluate(
        cal_logits, oracle.label_2609[oracle.cal_genes], cal_groups,
        cand_logits, oracle.true_label[oracle.cand_genes], cand_groups,
        round_idx=0, group_names=strata_names, cand_shift_weights=None,
    )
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
        elif policy_name == "cefw_v4_disc_amb":
            sc, _ = score_cefw_act_queries(
                det_wm, ego_cache, queries, oracle.cand_genes, cand_logits,
                snap.q_per_node, top_k_mask, delta_res_std=delta_res_std, device=device,
            )
            local_sel, pi_sel = select_batch_with_eps_floor(sc, batch_size, eps_g, temp, rng)
        elif policy_name == "cefw_v4_ecsc_det":
            sc, _ = score_ecsc_queries(
                det_wm, ego_cache, queries, oracle.cand_genes, cand_logits,
                snap.q_per_node, stability_top_k=stab_k, device=device, fallback_sigma=delta_res_std,
                tau_seed=derive_seed(seed, policy_name, t),
            )
            local_sel, pi_sel = select_batch_greedy_diverse(
                sc, queries.dst, batch_size, eps_g, temp, rng, diversity_rho=diversity_rho
            )
        elif policy_name == "cefw_v4_ecsc_nodiv":
            sc, _ = score_ecsc_queries(
                ens_wm, ego_cache, queries, oracle.cand_genes, cand_logits,
                snap.q_per_node, stability_top_k=stab_k, device=device, fallback_sigma=delta_res_std,
                tau_seed=derive_seed(seed, policy_name, t),
            )
            local_sel, pi_sel = select_batch_with_eps_floor(sc, batch_size, eps_g, temp, rng)
        elif policy_name == "cefw_v4_ecsc":
            sc, _ = score_ecsc_queries(
                ens_wm, ego_cache, queries, oracle.cand_genes, cand_logits,
                snap.q_per_node, stability_top_k=stab_k, device=device, fallback_sigma=delta_res_std,
                tau_seed=derive_seed(seed, policy_name, t),
            )
            local_sel, pi_sel = select_batch_greedy_diverse(
                sc, queries.dst, batch_size, eps_g, temp, rng, diversity_rho=diversity_rho
            )
        elif policy_name == "cefw_v4_ecsc_cal":
            sc, _ = score_ecsc_queries(
                ens_wm, ego_cache, queries, oracle.cand_genes, cand_logits,
                snap.q_per_node, stability_top_k=stab_k, device=device, fallback_sigma=delta_res_std,
                include_margin=False, use_tau_cal=True, use_rem_rollout=False,
                tau_seed=derive_seed(seed, policy_name, t),
            )
            local_sel, pi_sel = select_batch_greedy_diverse(
                sc, queries.dst, batch_size, eps_g, temp, rng, diversity_rho=diversity_rho
            )
        elif policy_name == "entropy_div":
            sc = score_entropy_queries(queries, oracle.cand_genes, cand_logits)
            local_sel, pi_sel = select_batch_greedy_diverse(
                sc, queries.dst, batch_size, eps_g, temp, rng, diversity_rho=diversity_rho
            )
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
            round_idx=t,
            cal_degrees=obs_deg[oracle.cal_genes],
            cand_degrees=obs_deg[oracle.cand_genes],
        )
        snap = cp.calibrate_and_evaluate(
            cal_logits, oracle.label_2609[oracle.cal_genes], cal_groups,
            cand_logits, oracle.true_label[oracle.cand_genes], cand_groups,
            round_idx=t, group_names=strata_names, cand_shift_weights=None,
        )
        log_r(t, snap, cand_logits, surr_corr=surr_corr)

    j_curve = [x["top50_jaccard"] for x in logs]
    kt_curve = [x["top50_kendall_tau"] for x in logs]
    p50_curve = [x["precision_at_50_2612"] for x in logs]
    ndcg_curve = [x["ndcg_at_50_2612"] for x in logs]
    cov_curve = [x["empirical_coverage"] for x in logs]
    return {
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
        "final_auprc_2612": logs[-1]["auprc_2612"],
        "final_auroc_2612": logs[-1]["auroc_2612"],
        "final_witness_precision": logs[-1]["witness_precision"],
        "final_top50_witness_precision": logs[-1]["top50_witness_precision"],
        "final_witness_recall": logs[-1]["witness_recall"],
        "min_coverage": round(float(min(cov_curve)), 4),
        "max_coverage": round(float(max(cov_curve)), 4),
        "mean_coverage": round(float(np.mean(cov_curve)), 4),
        "mean_under_coverage": round(float(np.mean([x["under_coverage"] for x in logs])), 4),
        "mean_worst_stratum_under_coverage": round(float(np.mean([x["worst_stratum_under_coverage"] for x in logs])), 4),
        "min_naive_coverage": round(float(min(x["naive_coverage"] for x in logs)), 4),
        "mean_naive_under_coverage": round(float(np.mean([x["naive_under_coverage"] for x in logs])), 4),
        "mean_worst_group_gap": round(float(np.mean([x["worst_group_gap"] for x in logs])), 4),
    }


def _run_g2_seed(seed: int, device: torch.device, shared_data: dict, worker_cfg: dict) -> dict:
    seed_worker_rng(seed, device)
    disease = worker_cfg["disease"]
    cfg = worker_cfg["cfg"]
    esm2_pca_dim = worker_cfg["esm2_pca_dim"]
    beta_nll = worker_cfg["beta_nll"]
    div_rho = worker_cfg["div_rho"]
    policies = worker_cfg["policies"]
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
    tr_rng = np.random.default_rng(seed + 101)
    tr_perm = tr_rng.permutation(oracle.train_genes)
    n_fit = int(len(tr_perm) * 0.8)
    scorer, sm = train_base_scorer(
        scorer, oracle.node_features, oracle.node_type, oracle.obs_edges_0,
        tr_perm[:n_fit], tr_perm[n_fit:], oracle.label_2609, cfg["base_scorer"], device,
    )
    ref_edges = oracle.get_full_reference_edges()
    cand_logits_full, _ = predict_logits(scorer, oracle.node_features, oracle.node_type, ref_edges, oracle.cand_genes, device)
    cand_logits_0, _ = predict_logits(scorer, oracle.node_features, oracle.node_type, oracle.obs_edges_0, oracle.cand_genes, device)
    j50_0 = jaccard_topk(cand_logits_0, cand_logits_full, 50)

    allowed = np.concatenate([oracle.train_genes, oracle.cal_genes])
    tr_data, va_data = build_masked_edge_replay_data(
        oracle.obs_edges_0, ego_0, scorer, allowed,
        tissue_range=(oracle.tissue_offset, oracle.tissue_offset + len(oracle.obs_tissues)),
        node_ancestry=oracle.node_ancestry, device=device, seed=seed, max_pos_edges=4000, neg_null_ratio=0.30,
    )
    det_wm = CEFWWorldModel(ego_dim=ego_0.ego_dim, embed_dim=64, hidden_dim=128, num_rel_types=4)
    det_wm, det_val = train_cefw_world_model(det_wm, tr_data, va_data, cfg["world_model"], device)
    ens_wm = CEFWProbabilisticEnsemble(ego_dim=ego_0.ego_dim, num_members=5, embed_dim=64, hidden_dim=128, num_rel_types=4)
    ens_wm, ens_val = train_cefw_ensemble(ens_wm, tr_data, va_data, cfg["world_model"], device, base_seed=seed, beta_nll=beta_nll)
    jepa = EMAGraphJEPA(ego_dim=ego_0.ego_dim, embed_dim=64, hidden_dim=128, num_rel_types=4)
    jepa, jepa_val = train_ema_jepa_baseline(jepa, tr_data, va_data, cfg["jepa_baseline"], device)
    go_model = VariationalEIGProxy(ego_dim=ego_0.ego_dim, latent_dim=32, hidden_dim=96, num_rel_types=4)
    go_model = train_go_cbed_proxy(
        go_model, tr_data, ego_0.get_ego_summaries(oracle.train_genes.tolist()),
        oracle.label_2609[oracle.train_genes], {"lr": 0.003, "epochs": 30, "beta_kl": 0.05}, device,
    )
    go_init = {k: v.detach().cpu().clone() for k, v in go_model.state_dict().items()}
    wm_audit = {"seed": seed, "det_val": det_val, "ens_val": ens_val, "jepa_val": jepa_val}

    seed_pol = {}
    for pol in policies:
        seed_pol[pol] = run_g2_episode(
            pol, oracle, scorer, det_wm, ens_wm, jepa, go_init,
            delta_res_std=max(det_val["delta_res_std"], 0.15),
            cand_logits_full=cand_logits_full, cfg=cfg, disease=disease,
            device=device, seed=seed, diversity_rho=div_rho,
        )
    c_ep = seed_pol["cefw_v4_ecsc_cal"]
    m_ep = seed_pol["cefw_v4_ecsc"]
    e_ep = seed_pol["entropy"]
    r_ep = seed_pol["random"]
    summary_line = (
        f"s={seed:4d} dev={device}] valAUC={sm['val_auroc']:.3f} J50_0={j50_0:.3f} | "
        f"E-CSC*={c_ep['aussc_jaccard50']:.3f} (ecsc={m_ep['aussc_jaccard50']:.3f}, ent={e_ep['aussc_jaccard50']:.3f}, rnd={r_ep['aussc_jaccard50']:.3f}, "
        f"disc={seed_pol['cefw_v4_disc_amb']['aussc_jaccard50']:.3f}) | "
        f"t50W={c_ep['final_top50_witness_precision']:.3f} P@50={c_ep['final_precision50_2612']:.3f} | "
        f"dR10={ens_val['recall_at_10']:.3f}/{jepa_val['recall_at_10']:.3f} rSig={ens_val['err_sigma_pearson']:.3f} | cov={c_ep['mean_coverage']:.3f}"
    )
    return {
        "wm_audit": wm_audit,
        "summary_line": summary_line,
        "seed_result": {
            "scorer_metrics": sm,
            "j50_0": round(float(j50_0), 4),
            "oracle_summary": oracle.summary(),
            "policies": seed_pol,
        },
    }


def run_g2(args, cfg: dict, device: Optional[torch.device] = None) -> dict:
    esm2_map = load_esm2_lookup(os.environ["CEFW_ESM2_DIR"])
    disease = args.disease
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    beta_nll = float(args.beta_nll)
    div_rho = float(args.diversity_rho)
    num_gpus = getattr(args, "num_gpus", None)
    devices = resolve_worker_devices(len(seeds), num_gpus=num_gpus)
    policies = [
        "random", "entropy", "bald", "jepa", "go_cbed",
        "cefw_v4_disc_amb", "cefw_v4_ecsc_det", "cefw_v4_ecsc_nodiv",
        "cefw_v4_ecsc", "cefw_v4_ecsc_cal",
    ]
    print(f"\n=== [G2] Disease={disease.upper()} | seeds={seeds} | beta={beta_nll} | rho={div_rho} | {format_device_banner(devices)} ===", flush=True)
    t0 = time.perf_counter()

    seed_all(seeds[0])
    base_o = make_oracle(disease, seeds[0], esm2_map, args.esm2_pca_dim, None, None)
    pkg_c = base_o.primekg_meta
    gtex_c = base_o.gtex_cache
    ov_c = base_o.overlay_cache

    all_seeds = {}
    wm_audits = []
    for si, seed in enumerate(seeds):
        seed_all(seed)
        oracle = base_o if seed == seeds[0] else make_oracle(disease, seed, esm2_map, args.esm2_pca_dim, pkg_c, gtex_c)
        ego_0 = make_ego_cache(oracle, cfg)
        scorer = ChannelDecoupledSignedHGT(
            in_dim=oracle.feature_dim, hidden_dim=cfg["base_scorer"]["hidden_dim"],
            num_heads=cfg["base_scorer"]["num_heads"], num_rel_types=4,
            causal_rel_types=CAUSAL_REL_TYPES, dropout=cfg["base_scorer"]["dropout"],
        )
        tr_rng = np.random.default_rng(seed + 101)
        tr_perm = tr_rng.permutation(oracle.train_genes)
        n_fit = int(len(tr_perm) * 0.8)
        tr_fit, tr_val = tr_perm[:n_fit], tr_perm[n_fit:]
        verify_oracle_integrity(
            oracle, train_fit_genes=tr_fit, val_genes=tr_val, context=f"run_v4_gates.g2:{disease}:seed={seed}"
        )
        scorer, sm = train_base_scorer(
            scorer, oracle.node_features, oracle.node_type, oracle.obs_edges_0,
            tr_fit, tr_val, oracle.label_2609, cfg["base_scorer"], device,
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
            node_ancestry=oracle.node_ancestry, device=device, seed=seed, max_pos_edges=4000, neg_null_ratio=0.30,
            forbidden_genes=forbidden_genes,
        )
        det_wm = CEFWWorldModel(ego_dim=ego_0.ego_dim, embed_dim=64, hidden_dim=128, num_rel_types=4)
        det_wm, det_val = train_cefw_world_model(det_wm, tr_data, va_data, cfg["world_model"], device)
        ens_wm = CEFWProbabilisticEnsemble(ego_dim=ego_0.ego_dim, num_members=5, embed_dim=64, hidden_dim=128, num_rel_types=4)
        ens_wm, ens_val = train_cefw_ensemble(ens_wm, tr_data, va_data, cfg["world_model"], device, base_seed=seed, beta_nll=beta_nll)
        jepa = EMAGraphJEPA(ego_dim=ego_0.ego_dim, embed_dim=64, hidden_dim=128, num_rel_types=4)
        jepa, jepa_val = train_ema_jepa_baseline(jepa, tr_data, va_data, cfg["jepa_baseline"], device)
        go_model = VariationalEIGProxy(ego_dim=ego_0.ego_dim, latent_dim=32, hidden_dim=96, num_rel_types=4)
        go_model = train_go_cbed_proxy(
            go_model, tr_data, ego_0.get_ego_summaries(oracle.train_genes.tolist()),
            oracle.label_2609[oracle.train_genes], {"lr": 0.003, "epochs": 30, "beta_kl": 0.05}, device,
        )
        go_init = {k: v.detach().cpu().clone() for k, v in go_model.state_dict().items()}
        wm_audits.append({"seed": seed, "det_val": det_val, "ens_val": ens_val, "jepa_val": jepa_val})

        seed_pol = {}
        for pol in policies:
            seed_pol[pol] = run_g2_episode(
                pol, oracle, scorer, det_wm, ens_wm, jepa, go_init,
                delta_res_std=max(det_val["delta_res_std"], 0.15),
                cand_logits_full=cand_logits_full, cfg=cfg, disease=disease,
                device=device, seed=seed, diversity_rho=div_rho,
            )
        c_ep = seed_pol["cefw_v4_ecsc_cal"]
        m_ep = seed_pol["cefw_v4_ecsc"]
        e_ep = seed_pol["entropy"]
        r_ep = seed_pol["random"]
        print(
            f"  [{disease} {si+1:2d}/{len(seeds)} s={seed:4d}] valAUC={sm['val_auroc']:.3f} J50_0={j50_0:.3f} | "
            f"E-CSC*={c_ep['aussc_jaccard50']:.3f} (ecsc={m_ep['aussc_jaccard50']:.3f}, ent={e_ep['aussc_jaccard50']:.3f}, rnd={r_ep['aussc_jaccard50']:.3f}, "
            f"disc={seed_pol['cefw_v4_disc_amb']['aussc_jaccard50']:.3f}) | "
            f"t50W={c_ep['final_top50_witness_precision']:.3f} P@50={c_ep['final_precision50_2612']:.3f} | "
            f"dR10={ens_val['recall_at_10']:.3f}/{jepa_val['recall_at_10']:.3f} rSig={ens_val['err_sigma_pearson']:.3f} | cov={c_ep['mean_coverage']:.3f}",
            flush=True,
        )
        all_seeds[str(seed)] = {
            "scorer_metrics": sm,
            "j50_0": round(float(j50_0), 4),
            "oracle_summary": oracle.summary(),
            "policies": seed_pol,
        }

    T = int(cfg["acquisition"]["rounds"])
    g_names_list = list(strata_names_for(disease).values())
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
                "top50_kendall_mean": round(float(np.mean([x["top50_kendall_tau"] for x in rows])), 4),
                "precision_at_50_2612_mean": round(float(np.mean([x["precision_at_50_2612"] for x in rows])), 4),
                "top50_witness_precision_mean": round(float(np.mean([x["top50_witness_precision"] for x in rows])), 4),
                "coverage_mean": round(float(np.mean([x["empirical_coverage"] for x in rows])), 4),
                "naive_coverage_mean": round(float(np.mean([x["naive_coverage"] for x in rows])), 4),
                "group_coverages_mean": {
                    gn: round(float(np.mean([x["group_coverages"][gn] for x in rows if gn in x["group_coverages"]])), 4)
                    for gn in g_names_list
                },
            })
        agg[pol] = {
            "aussc_jaccard50_mean": round(float(np.mean([e["aussc_jaccard50"] for e in eps])), 4),
            "aussc_jaccard50_std": round(float(np.std([e["aussc_jaccard50"] for e in eps])), 4),
            "aussc_kendall50_mean": round(float(np.mean([e["aussc_kendall50"] for e in eps])), 4),
            "final_jaccard50_mean": round(float(np.mean([e["final_jaccard50"] for e in eps])), 4),
            "final_precision50_2612_mean": round(float(np.mean([e["final_precision50_2612"] for e in eps])), 4),
            "final_ndcg50_2612_mean": round(float(np.mean([e["final_ndcg50_2612"] for e in eps])), 4),
            "final_clinical_hits_at_50_mean": round(float(np.mean([e["final_clinical_hits_at_50"] for e in eps])), 2),
            "final_new_2612_hits_at_50_mean": round(float(np.mean([e["final_new_2612_hits_at_50"] for e in eps])), 2),
            "final_witness_precision_mean": round(float(np.mean([e["final_witness_precision"] for e in eps])), 4),
            "final_top50_witness_precision_mean": round(float(np.mean([e["final_top50_witness_precision"] for e in eps])), 4),
            "min_coverage_all_seeds": round(float(min(e["min_coverage"] for e in eps)), 4),
            "max_coverage_all_seeds": round(float(max(e["max_coverage"] for e in eps)), 4),
            "mean_coverage_all_seeds": round(float(np.mean([e["mean_coverage"] for e in eps])), 4),
            "mean_under_coverage": round(float(np.mean([e["mean_under_coverage"] for e in eps])), 4),
            "mean_worst_stratum_under_coverage": round(float(np.mean([e["mean_worst_stratum_under_coverage"] for e in eps])), 4),
            "mean_worst_group_gap": round(float(np.mean([e["mean_worst_group_gap"] for e in eps])), 4),
            "final_group_coverages_mean": rc[-1]["group_coverages_mean"],
            "round_curves": rc,
        }

    elapsed = time.perf_counter() - t0
    rss_gb = psutil.Process(os.getpid()).memory_info().rss / (1024 ** 3)
    telemetry = gpu_telemetry_dict(pool_res)
    return {
        "gate": "G2_v4",
        "disease": disease,
        "beta_nll": beta_nll,
        "diversity_rho": div_rho,
        "esm2_pca_dim": args.esm2_pca_dim,
        "seeds": seeds,
        "elapsed_sec": round(elapsed, 2),
        "peak_rss_gb": round(rss_gb, 4),
        **telemetry,
        "world_model_audit": wm_audits,
        "aggregate_by_policy": agg,
        "per_seed_results": all_seeds,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["g0", "g1", "g2"], required=True)
    ap.add_argument("--disease", choices=["t2d", "ad"], default="t2d")
    ap.add_argument("--g1-diseases", type=str, default="t2d,ad")
    ap.add_argument("--seeds", type=str, default="42,123,2026")
    ap.add_argument("--betas", type=str, default="0.5,0.3")
    ap.add_argument("--beta-nll", type=float, default=0.5)
    ap.add_argument("--diversity-rho", type=float, default=0.5)
    ap.add_argument("--esm2-pca-dim", type=int, default=32)
    ap.add_argument("--out-name", type=str, required=True)
    add_num_gpus_arg(ap)
    args = ap.parse_args()

    with open(ROOT / "cefw_act" / "configs" / "proxy_replay.yaml") as f:
        cfg = yaml.safe_load(f)
    if args.mode == "g0":
        res = run_g0(args, cfg)
    elif args.mode == "g1":
        res = run_g1(args, cfg)
    else:
        res = run_g2(args, cfg)

    out_dir = ROOT / "cefw_act" / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / args.out_name).write_text(json.dumps(res, indent=2))
    print(f"Saved {out_dir / args.out_name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
