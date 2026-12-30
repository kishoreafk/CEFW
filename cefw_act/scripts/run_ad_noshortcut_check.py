"""Targeted 15-seed AD Follow-up: Zero out the exact dim 9 (obs_t_counts) & dim 43 (node_ancestry)
self-count shortcut slots strictly inside the world-model ego_x input (leaving ChannelDecoupledSignedHGT
scorer, true delta_eta targets, and candidate/calibration sets 100% identical to v4).

Tests whether removing the AD replay self-count shortcut resolves:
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

from cefw_act.multi_gpu import (
    add_num_gpus_arg,
    format_device_banner,
    gpu_telemetry_dict,
    resolve_worker_devices,
    run_multi_gpu_pool,
    seed_worker_rng,
)
from cefw_act.data.proxy_replay_v3 import load_gtex_v10_matrix
from cefw_act.data.proxy_replay_v4 import CAUSAL_REL_TYPES
from cefw_act.models.base_scorer import ChannelDecoupledSignedHGT, predict_logits, train_base_scorer
from cefw_act.models.edit_world_model import CEFWProbabilisticEnsemble, train_cefw_ensemble
from cefw_act.models.replay_dataset import build_masked_edge_replay_data
from cefw_act.scripts.run_g2_g3_surgical import (
    audit_u0_per_study,
    fit_loto_outcome_temp,
    fit_scorer_temperature,
    run_surgical_episode,
)
from cefw_act.scripts.run_v4_gates import jaccard_topk, make_ego_cache, make_oracle

# AD (esm2_pca_dim=0): feat_dim=45, rel_stat_dim=40 -> nbr_mean starts at 85.
# Leaking self-count columns identified by surgical Step 1a:
#   dim 9 = obs_t_counts, dim 43 = node_ancestry (= obs_t_counts <= 1),
#   dim 94 (85+9) and dim 128 (85+43) = their neighbor means.
AD_LEAK_COLS = [9, 43, 94, 128]


class MaskedEgoCacheProxy:
    """Read-only proxy masking self-count shortcut columns strictly for world-model inputs."""

    def __init__(self, base_cache, zero_cols):
        self._base = base_cache
        self._zero_cols = list(zero_cols)

    def __getattr__(self, name):
        return getattr(self._base, name)

    def _mask(self, arr: np.ndarray) -> np.ndarray:
        out = arr.copy()
        out[..., self._zero_cols] = 0.0
        return out

    def get_ego_summaries(self, node_ids):
        return self._mask(self._base.get_ego_summaries(node_ids))

    def get_masked_summary(self, node_id, skip_src, skip_rel, skip_anc):
        return self._mask(self._base.get_masked_summary(node_id, skip_src, skip_rel, skip_anc))

    def add_edges(self, new_edges):
        return self._base.add_edges(new_edges)


def _mask_replay_dict(d: dict, zero_cols) -> dict:
    out = {}
    for k, v in d.items():
        if k in ("cls_xv", "cls_xu", "tr_xv", "tr_xv_full", "tr_xu"):
            a = v.copy()
            a[:, zero_cols] = 0.0
            out[k] = a
        else:
            out[k] = v
    return out


def _run_ad_ns_seed(
    seed: int,
    device: torch.device,
    shared_data: dict,
    worker_cfg: dict,
) -> dict:
    """Execute one AD no-shortcut check seed on ``device`` with isolated RNG state."""
    ts = time.perf_counter()
    seed_worker_rng(seed, device)

    cfg = worker_cfg["cfg"]
    beta_nll = worker_cfg["beta_nll"]
    diversity_rho = worker_cfg["diversity_rho"]
    loto_epochs = worker_cfg["loto_epochs"]
    pkg_c = shared_data["pkg_c"]
    gtex_c = shared_data["gtex_c"]

    oracle = make_oracle("ad", seed, None, 0, pkg_c, gtex_c)
    ego_0 = make_ego_cache(oracle, cfg)
    ego_0_m = MaskedEgoCacheProxy(ego_0, AD_LEAK_COLS)

    scorer = ChannelDecoupledSignedHGT(
        in_dim=oracle.feature_dim, hidden_dim=cfg["base_scorer"]["hidden_dim"],
        num_heads=cfg["base_scorer"]["num_heads"], num_rel_types=4,
        causal_rel_types=CAUSAL_REL_TYPES, dropout=cfg["base_scorer"]["dropout"],
    )
    tr_rng = np.random.default_rng(seed + 101)
    tr_perm = tr_rng.permutation(oracle.train_genes)
    n_fit = int(len(tr_perm) * 0.8)
    tr_fit, tr_val = tr_perm[:n_fit], tr_perm[n_fit:]
    scorer, sm = train_base_scorer(
        scorer, oracle.node_features, oracle.node_type, oracle.obs_edges_0,
        tr_fit, tr_val, oracle.label_2609, cfg["base_scorer"], device,
    )
    t_scorer, t_scorer_info = fit_scorer_temperature(scorer, oracle, tr_val, device)
    ref_edges = oracle.get_full_reference_edges()
    cand_logits_full, _ = predict_logits(scorer, oracle.node_features, oracle.node_type, ref_edges, oracle.cand_genes, device)
    cand_logits_0, _ = predict_logits(scorer, oracle.node_features, oracle.node_type, oracle.obs_edges_0, oracle.cand_genes, device)
    j50_0 = jaccard_topk(cand_logits_0, cand_logits_full, 50)

    allowed = np.concatenate([oracle.train_genes, oracle.cal_genes])
    # Build exact true delta_eta targets using UNMASKED scorer + ego_0, then mask shortcut cols for WM
    tr_raw, va_raw = build_masked_edge_replay_data(
        oracle.obs_edges_0, ego_0, scorer, allowed,
        tissue_range=(oracle.tissue_offset, oracle.tissue_offset + len(oracle.obs_tissues)),
        node_ancestry=oracle.node_ancestry, device=device, seed=seed, max_pos_edges=4000, neg_null_ratio=0.30,
    )
    tr_m = _mask_replay_dict(tr_raw, AD_LEAK_COLS)
    va_m = _mask_replay_dict(va_raw, AD_LEAK_COLS)

    t_out_loto, loto_audit = fit_loto_outcome_temp(
        oracle, ego_0_m, allowed, cfg["world_model"], device, seed=seed, loto_epochs=loto_epochs
    )
    ens_wm = CEFWProbabilisticEnsemble(ego_dim=ego_0.ego_dim, num_members=5, embed_dim=64, hidden_dim=128, num_rel_types=4)
    ens_wm, ens_val = train_cefw_ensemble(ens_wm, tr_m, va_m, cfg["world_model"], device, base_seed=seed, beta_nll=beta_nll)

    # Audit U_0 using MaskedEgoCacheProxy for WM inputs (scorer stays unmasked via ego_0)
    u0_audit = audit_u0_per_study(ens_wm, ego_0_m, oracle, scorer, va_m, t_out_loto, device)

    # Swap ego_cache inside run_surgical_episode by monkeypatching make_ego_cache locally
    import cefw_act.scripts.run_g2_g3_surgical as surg_mod
    orig_mk = surg_mod.make_ego_cache
    surg_mod.make_ego_cache = lambda o, c: MaskedEgoCacheProxy(orig_mk(o, c), AD_LEAK_COLS)
    try:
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
    finally:
        surg_mod.make_ego_cache = orig_mk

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
    ap.add_argument("--loto-epochs", type=int, default=35)
    add_num_gpus_arg(ap)
    args = ap.parse_args()

    cfg = yaml.safe_load((ROOT / "cefw_act/configs/proxy_replay.yaml").read_text())
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    devices = resolve_worker_devices(len(seeds), num_gpus=args.num_gpus)
    print(f"\n=== [AD NO-SHORTCUT CHECK] mask_cols={AD_LEAK_COLS} seeds={seeds} {format_device_banner(devices)} ===", flush=True)
    t0 = time.perf_counter()

    base_o = make_oracle("ad", seeds[0], None, 0, None, None)
    pkg_c = base_o.primekg_meta
    gtex_c = load_gtex_v10_matrix(Path(os.environ["CEFW_GTEX_PATH"]), base_o.gene_ids)

    completed = [0]

    def _on_seed_done(_idx: int, _seed: int, res: dict, _dev: str) -> None:
        completed[0] += 1
        print(f"  [AD-NS {completed[0]}/{len(seeds)} {res['summary_line']}", flush=True)

    pool_res = run_multi_gpu_pool(
        seeds,
        _run_ad_ns_seed,
        shared_data={"pkg_c": pkg_c, "gtex_c": gtex_c},
        worker_cfg={
            "cfg": cfg,
            "beta_nll": args.beta_nll,
            "diversity_rho": args.diversity_rho,
            "loto_epochs": args.loto_epochs,
        },
        num_gpus=args.num_gpus,
        on_result=_on_seed_done,
    )

    per_seed = {str(seed): res["seed_result"] for seed, res in zip(seeds, pool_res.results)}

    elapsed = time.perf_counter() - t0
    rss_gb = psutil.Process(os.getpid()).memory_info().rss / (1024 ** 3)
    telemetry = gpu_telemetry_dict(pool_res)
    out = {
        "experiment": "ad_noshortcut_check",
        "masked_cols": AD_LEAK_COLS,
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
