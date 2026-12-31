"""Targeted 15-seed AD Follow-up: Verify clean intrinsic oracle features (without static
obs_deg, obs_t_counts, or graph-derived gene node_ancestry) and dynamic EgoSubgraphCache counts.

Tests whether removing graph-derived counts from static node_features resolves:
  1. obs_val nonnull_auc = 1.000 -> realistic (~0.70-0.85)
  2. ROSMAP_DLPFC U_0 p_nn collapse (0.140 vs 0.942, ECE_nn = 0.803)
  3. E-CSC* vs Entropy AUSSC_J50 / KT@50 / Final J@50 / t50W on AD (n=15)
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

from cefw_act.data.ego_cache import compute_leak_mask_cols
from cefw_act.data.proxy_replay_v3 import load_gtex_v10_matrix
from cefw_act.data.proxy_replay_v4 import CAUSAL_REL_TYPES
from cefw_act.data.split_verifier import verify_oracle_integrity
from cefw_act.data.splits import assert_disjoint_splits, split_train_genes_three_way
from cefw_act.models.base_scorer import ChannelDecoupledSignedHGT, predict_logits, train_base_scorer
from cefw_act.models.edit_world_model import CEFWProbabilisticEnsemble, train_cefw_ensemble
from cefw_act.models.loto_calibration import (
    fit_loto_ensemble_outcome_temp,
    mask_replay_dict,
)
from cefw_act.models.replay_dataset import build_masked_edge_replay_data
from cefw_act.models.split_guards import validate_gene_splits
from cefw_act.multi_gpu import (
    add_num_gpus_arg,
    format_device_banner,
    gpu_telemetry_dict,
    resolve_worker_devices,
    run_multi_gpu_pool,
    seed_worker_rng,
)
from cefw_act.scripts.run_g2_g3_surgical import (
    audit_u0_per_study,
    fit_scorer_temperature,
    run_surgical_episode,
)
from cefw_act.scripts.run_v4_gates import jaccard_topk, make_ego_cache, make_oracle


def _worker_ad_ns_seed(
    seed: int,
    device: torch.device,
    shared_data: dict,
    worker_cfg: dict,
) -> dict:
    ts = time.perf_counter()
    seed_worker_rng(seed, device)
    cfg = worker_cfg["cfg"]
    beta_nll = float(worker_cfg["beta_nll"])
    diversity_rho = float(worker_cfg["diversity_rho"])
    loto_num_members = int(worker_cfg["loto_num_members"])
    loto_epochs = int(worker_cfg["loto_epochs"])
    loto_nll_weighting = str(worker_cfg["loto_nll_weighting"])
    loto_class_prior_bias = bool(worker_cfg["loto_class_prior_bias"])

    pkg_c = shared_data["pkg_c"]
    gtex_c = shared_data["gtex_c"]
    ov_c = shared_data["ov_c"]
    base_o = shared_data.get("base_o")
    base_seed = shared_data.get("base_seed")

    oracle = (
        base_o
        if (base_o is not None and seed == base_seed)
        else make_oracle("ad", seed, None, 0, pkg_c, gtex_c, overlay_cache=ov_c)
    )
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
        oracle, train_fit_genes=oracle.tr_fit, val_genes=oracle.tr_val, context=f"run_ad_noshortcut_check:seed={seed}"
    )
    scorer, sm = train_base_scorer(
        scorer, oracle.node_features, oracle.node_type, oracle.obs_edges_0,
        tr_fit, tr_val_select, oracle.label_2609, cfg["base_scorer"], device,
    )
    t_scorer, t_scorer_info = fit_scorer_temperature(scorer, oracle, tr_temp_cal, device)
    ref_edges = oracle.get_full_reference_edges()
    cand_logits_full, _ = predict_logits(scorer, oracle.node_features, oracle.node_type, ref_edges, oracle.cand_genes, device)
    cand_logits_0, _ = predict_logits(scorer, oracle.node_features, oracle.node_type, oracle.obs_edges_0, oracle.cand_genes, device)
    j50_0 = jaccard_topk(cand_logits_0, cand_logits_full, 50)

    validate_gene_splits(oracle.train_genes, oracle.cal_genes, oracle.cand_genes)
    allowed = oracle.tr_fit
    forbidden_genes = np.concatenate([oracle.cal_genes, oracle.cand_genes])
    tr_raw, va_sel_raw, va_cal_raw = build_masked_edge_replay_data(
        oracle.obs_edges_0, ego_0, scorer, allowed,
        tissue_range=(oracle.tissue_offset, oracle.tissue_offset + len(oracle.obs_tissues)),
        node_ancestry=oracle.node_ancestry, device=device, seed=seed,
        max_pos_edges=4000, neg_null_ratio=0.30, val_frac=0.15, cal_frac=0.15,
        forbidden_genes=forbidden_genes, return_cal_split=True,
    )
    tr_m = tr_raw
    va_sel_m = va_sel_raw
    va_cal_m = va_cal_raw

    t_out_loto, loto_audit = fit_loto_ensemble_outcome_temp(
        oracle, ego_0, scorer, allowed, cfg["world_model"], device,
        seed=seed,
        loto_num_members=loto_num_members,
        loto_epochs=loto_epochs,
        beta_nll=beta_nll,
        tissue_matched_neg=True,
        nll_weighting=loto_nll_weighting,
        class_prior_bias=loto_class_prior_bias,
        include_masked16_diag=True,
    )
    ens_wm = CEFWProbabilisticEnsemble(ego_dim=ego_0.ego_dim, num_members=5, embed_dim=64, hidden_dim=128, num_rel_types=4)
    ens_wm, ens_val = train_cefw_ensemble(
        ens_wm, tr_m, va_sel_m, cfg["world_model"], device,
        base_seed=seed, beta_nll=beta_nll, cal_data=va_cal_m,
    )

    u0_audit = audit_u0_per_study(ens_wm, ego_0, oracle, scorer, va_cal_m, t_out_loto, device)

    pol_specs = {
        "entropy": {"kind": "entropy"},
        "ecsc_ns_raw_taucal": {"kind": "ecsc", "include_margin": False, "use_tau_cal": True, "outcome_temp": 1.0, "diversity_rho": diversity_rho},
        "ecsc_ns_Tout_taucal": {"kind": "ecsc", "include_margin": False, "use_tau_cal": True, "outcome_temp": t_out_loto, "diversity_rho": diversity_rho},
        "ecsc_ns_Tout_remvar_notau": {"kind": "ecsc", "include_margin": False, "use_tau_cal": False, "outcome_temp": t_out_loto, "use_rem_var_only": True, "diversity_rho": diversity_rho},
        "ecsc_ns_pflat_taucal": {"kind": "ecsc", "include_margin": False, "use_tau_cal": True, "outcome_temp": 1.0, "uniform_nonnull": True, "diversity_rho": diversity_rho},
    }
    pol_res = {}
    for pn, pcfg in pol_specs.items():
        ep, _ = run_surgical_episode(
            pn, pcfg, oracle, scorer, ens_wm,
            delta_res_std=max(ens_val["delta_res_std"], 0.15),
            cand_logits_full=cand_logits_full, cfg=cfg, disease="ad",
            device=device, seed=seed, t_scorer=t_scorer, save_trace=False,
        )
        pol_res[pn] = ep

    ros = u0_audit["per_study"].get("QTD000434_ROSMAP_DLPFC", {}).get("raw", {})
    summary_line = (
        f"s={seed:4d} {time.perf_counter()-ts:.1f}s dev={device}] "
        f"obs_nnAUC={u0_audit['obs_val_raw'].get('nonnull_auc')} u0_ECE(raw/cal)={u0_audit['u0_all_raw']['ece_nn']:.3f}/{u0_audit['u0_all_Tout']['ece_nn']:.3f} "
        f"ROSMAP={ros.get('mean_pred_pnn')}/{ros.get('emp_nonnull_rate')} T_out={t_out_loto:.2f} | "
        f"ent={pol_res['entropy']['aussc_jaccard50']:.3f} ns_raw={pol_res['ecsc_ns_raw_taucal']['aussc_jaccard50']:.3f} "
        f"ns_Tout={pol_res['ecsc_ns_Tout_taucal']['aussc_jaccard50']:.3f} ns_T+rV={pol_res['ecsc_ns_Tout_remvar_notau']['aussc_jaccard50']:.3f} "
        f"ns_pF={pol_res['ecsc_ns_pflat_taucal']['aussc_jaccard50']:.3f}"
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
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--out-name", required=True)
    ap.add_argument("--beta-nll", type=float, default=0.3)
    ap.add_argument("--diversity-rho", type=float, default=0.5)
    ap.add_argument("--loto-num-members", type=int, default=5)
    ap.add_argument("--loto-epochs", type=int, default=60)
    ap.add_argument("--loto-nll-weighting", choices=["unweighted", "matched"], default="unweighted")
    ap.add_argument("--loto-class-prior-bias", action="store_true")
    add_num_gpus_arg(ap)
    args = ap.parse_args()

    cfg = yaml.safe_load((ROOT / "cefw_act/configs/proxy_replay.yaml").read_text())
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    devices = resolve_worker_devices(len(seeds), num_gpus=args.num_gpus)
    t0 = time.perf_counter()

    base_o = make_oracle("ad", seeds[0], None, 0, None, None)
    base_ego = make_ego_cache(base_o, cfg)
    masked_cols = list(base_ego.summary_mask_cols)
    print(f"\n=== [AD NO-SHORTCUT CHECK] mask_cols={masked_cols} seeds={seeds} {format_device_banner(devices)} ===", flush=True)
    pkg_c = base_o.primekg_meta
    gtex_c = base_o.gtex_cache
    ov_c = base_o.overlay_cache

    pool_res = run_multi_gpu_pool(
        items=seeds,
        worker_fn=_worker_ad_ns_seed,
        shared_data={
            "pkg_c": pkg_c,
            "gtex_c": gtex_c,
            "ov_c": ov_c,
            "base_o": base_o if len(devices) <= 1 else None,
            "base_seed": seeds[0],
        },
        worker_cfg={
            "cfg": cfg,
            "beta_nll": args.beta_nll,
            "diversity_rho": args.diversity_rho,
            "loto_num_members": args.loto_num_members,
            "loto_epochs": args.loto_epochs,
            "loto_nll_weighting": args.loto_nll_weighting,
            "loto_class_prior_bias": args.loto_class_prior_bias,
        },
        num_gpus=args.num_gpus,
        on_result=lambda idx, _s, res, _d: print(
            f"  [AD-NS {idx + 1}/{len(seeds)} {res['summary_line']}", flush=True
        ),
    )

    per_seed = {str(r["seed"]): r["seed_result"] for r in pool_res.results}

    elapsed = time.perf_counter() - t0
    rss_gb = psutil.Process(os.getpid()).memory_info().rss / (1024 ** 3)
    telemetry = gpu_telemetry_dict(pool_res)
    out = {
        "experiment": "ad_noshortcut_check",
        "masked_cols": masked_cols,
        "loto_num_members": args.loto_num_members,
        "loto_epochs": args.loto_epochs,
        "loto_nll_weighting": args.loto_nll_weighting,
        "loto_class_prior_bias": args.loto_class_prior_bias,
        "seeds": seeds,
        "elapsed_sec": round(elapsed, 2),
        "peak_rss_gb": round(rss_gb, 4),
        **telemetry,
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
