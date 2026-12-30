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
import torch.nn.functional as F
import yaml
from scipy.optimize import minimize_scalar
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cefw_act.acquisition.conformal_shortlist import ConformalShortlistTracker, make_group_ids
from cefw_act.reproducibility import make_policy_rng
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
from cefw_act.data.synthetic_oracle import REL_GENE_TISSUE
from cefw_act.models.base_scorer import (
    ChannelDecoupledSignedHGT,
    exact_counterfactual_logit_shifts,
    partition_train_genes,
    predict_logits,
    train_base_scorer,
)
from cefw_act.models.edit_world_model import (
    CEFWProbabilisticEnsemble,
    CEFWProbabilisticMember,
    compute_vicreg_reg,
    outcome_val_to_idx,
    train_cefw_ensemble,
)
from cefw_act.models.factorized import compute_observed_support
from cefw_act.models.replay_dataset import build_masked_edge_replay_data
from cefw_act.models.split_guards import validate_gene_splits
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


def _ens_probs_from_member_logits(logits_m: np.ndarray, temp: float = 1.0) -> np.ndarray:
    """Exact match to CEFWProbabilisticEnsemble.predict_batch: mean_m softmax(logits_m / T)."""
    return _softmax_np(logits_m, temp=temp).mean(axis=0)


def compute_ece(probs: np.ndarray, y_bin: np.ndarray, n_bins: int = 10) -> float:
    probs = np.asarray(probs, dtype=np.float64)
    y_bin = np.asarray(y_bin, dtype=np.float64)
    if len(probs) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        if m.sum() > 0:
            ece += (m.sum() / len(probs)) * abs(float(y_bin[m].mean()) - float(probs[m].mean()))
    return round(float(ece), 4)


def compute_3class_cal_metrics(probs3: np.ndarray, y_idx: np.ndarray) -> dict:
    """y_idx in {0, 1, 2} where 1=null, 0=-1, 2=+1."""
    if len(y_idx) == 0:
        return {"n": 0}
    p = np.clip(probs3.astype(np.float64), 1e-7, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    y_nn = (y_idx != 1).astype(np.int64)
    p_nn = np.clip(p[:, 0] + p[:, 2], 1e-7, 1.0 - 1e-7)
    nll_3c = float(-np.mean(np.log(p[np.arange(len(y_idx)), y_idx])))
    brier_nn = float(np.mean((p_nn - y_nn) ** 2))
    conf = p.max(axis=1)
    acc = (p.argmax(axis=1) == y_idx).astype(np.float64)
    ece_3c = compute_ece(conf, acc, n_bins=10)
    ece_nn = compute_ece(p_nn, y_nn, n_bins=10)
    nn_auc = float(roc_auc_score(y_nn, p_nn)) if len(np.unique(y_nn)) == 2 else None
    nn_mask = y_idx != 1
    sign_auc = None
    if nn_mask.sum() >= 4:
        ys = (y_idx[nn_mask] == 2).astype(np.int64)
        if len(np.unique(ys)) == 2:
            ps = p[nn_mask, 2] / np.maximum(p[nn_mask, 0] + p[nn_mask, 2], 1e-7)
            sign_auc = float(roc_auc_score(ys, ps))
    return {
        "n": int(len(y_idx)),
        "n_nonnull": int(y_nn.sum()),
        "emp_nonnull_rate": round(float(y_nn.mean()), 4),
        "mean_pred_pnn": round(float(p_nn.mean()), 4),
        "mean_pred_pmax": round(float(conf.mean()), 4),
        "acc_3c": round(float(acc.mean()), 4),
        "nll_3c": round(nll_3c, 4),
        "brier_nn": round(brier_nn, 4),
        "ece_nn": ece_nn,
        "ece_3c": ece_3c,
        "nonnull_auc": round(nn_auc, 4) if nn_auc is not None else None,
        "sign_auc": round(sign_auc, 4) if sign_auc is not None else None,
    }


def fit_scorer_temperature(
    scorer,
    oracle,
    tr_cal: np.ndarray,
    tr_eval: np.ndarray,
    device: torch.device,
) -> Tuple[float, dict]:
    """Fit single scalar T_scorer minimizing BCE NLL on tr_cal and audit strictly on disjoint tr_eval."""
    cal_set = set(int(g) for g in tr_cal)
    eval_set = set(int(g) for g in tr_eval)
    if len(cal_set) == 0 or len(eval_set) == 0:
        raise ValueError("tr_cal and tr_eval must both be non-empty")
    if cal_set & eval_set:
        raise ValueError("tr_cal and tr_eval must be pairwise disjoint")

    cal_logits, _ = predict_logits(
        scorer, oracle.node_features, oracle.node_type, oracle.obs_edges_0, tr_cal, device
    )
    y_cal = oracle.label_2609[tr_cal].astype(np.float64)

    def cal_nll(log_t: float) -> float:
        t = float(np.exp(log_t))
        p = np.clip(_sigmoid_np(cal_logits / t), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y_cal * np.log(p) + (1.0 - y_cal) * np.log(1.0 - p)))

    res = minimize_scalar(cal_nll, bounds=(np.log(0.3), np.log(5.0)), method="bounded")
    t_opt = float(np.exp(res.x))

    eval_logits, _ = predict_logits(
        scorer, oracle.node_features, oracle.node_type, oracle.obs_edges_0, tr_eval, device
    )
    y_eval = oracle.label_2609[tr_eval].astype(np.float64)

    def _bce(logits_arr: np.ndarray, y_arr: np.ndarray, t: float) -> float:
        p = np.clip(_sigmoid_np(logits_arr / t), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y_arr * np.log(p) + (1.0 - y_arr) * np.log(1.0 - p)))

    p_cal_bef = _sigmoid_np(cal_logits)
    p_cal_aft = _sigmoid_np(cal_logits / t_opt)
    p_eval_bef = _sigmoid_np(eval_logits)
    p_eval_aft = _sigmoid_np(eval_logits / t_opt)
    auroc_eval = (
        round(float(roc_auc_score(y_eval, p_eval_bef)), 4)
        if len(np.unique(y_eval)) == 2
        else None
    )
    return t_opt, {
        "T_scorer": round(t_opt, 4),
        "n_cal_fit": int(len(tr_cal)),
        "n_cal_eval": int(len(tr_eval)),
        "n_train_val": int(len(tr_eval)),
        "nll_before": round(_bce(eval_logits, y_eval, 1.0), 4),
        "nll_after": round(_bce(eval_logits, y_eval, t_opt), 4),
        "ece_before": compute_ece(p_eval_bef, y_eval),
        "ece_after": compute_ece(p_eval_aft, y_eval),
        "brier_before": round(float(np.mean((p_eval_bef - y_eval) ** 2)), 4),
        "brier_after": round(float(np.mean((p_eval_aft - y_eval) ** 2)), 4),
        "auroc_check": auroc_eval,
        "cal_fit_nll_before": round(cal_nll(0.0), 4),
        "cal_fit_nll_after": round(float(res.fun), 4),
        "cal_fit_ece_before": compute_ece(p_cal_bef, y_cal),
        "cal_fit_ece_after": compute_ece(p_cal_aft, y_cal),
    }


def fit_loto_outcome_temp(
    oracle,
    ego_0,
    allowed_genes: np.ndarray,
    wm_cfg: dict,
    device: torch.device,
    seed: int,
    max_pos_edges: int = 3200,
    neg_null_ratio: float = 0.30,
    loto_epochs: int = 35,
) -> Tuple[float, dict]:
    """Leave-One-Observed-Tissue-Out (LOTO) temperature calibration of h_psi strictly inside G_0.

    Never touches U_0, held-out tissues, or cand_genes. Also measures both plain observed-tissue
    holdout and masked-feature (x_u[:16] = train_mean_16) holdout to mirror unseen-study shifts.
    """
    rng = np.random.default_rng(seed + 777)
    allowed_set = set(int(g) for g in allowed_genes)
    obs = oracle.obs_edges_0
    t_lo = oracle.tissue_offset
    n_obs_t = len(oracle.obs_tissues)
    t_hi = t_lo + n_obs_t
    tid_to_name = {t_lo + i: t_name for i, t_name in enumerate(oracle.obs_tissues)}

    cand_idx = [
        i for i in range(len(obs))
        if int(obs.rel_type[i]) == REL_GENE_TISSUE
        and int(obs.dst[i]) in allowed_set
        and t_lo <= int(obs.src[i]) < t_hi
    ]
    rng.shuffle(cand_idx)
    if len(cand_idx) > max_pos_edges:
        cand_idx = cand_idx[:max_pos_edges]
    cand_idx = np.array(cand_idx, dtype=np.int64)

    srcs = obs.src[cand_idx]
    dsts = obs.dst[cand_idx]
    rels = obs.rel_type[cand_idx]
    ancs = obs.ancestry[cand_idx]
    o_pos = np.where(obs.sign[cand_idx] >= 0, 1, -1).astype(np.int64)

    xv_pos = np.stack(
        [ego_0.get_masked_summary(int(d), int(s), int(r), int(a))
         for s, d, r, a in zip(srcs, dsts, rels, ancs)],
        axis=0,
    )
    xv_unmasked_pos = ego_0.get_ego_summaries(dsts.tolist())
    xu_pos = ego_0.get_ego_summaries(srcs.tolist())

    obs_key_set = set(zip(obs.src.tolist(), obs.dst.tolist(), obs.rel_type.tolist(), obs.ancestry.tolist()))
    n_neg = int(round(len(cand_idx) * neg_null_ratio / max(1.0 - neg_null_ratio, 0.1)))
    ns, nd, na = [], [], []
    attempts = 0
    while len(ns) < n_neg and attempts < n_neg * 20:
        attempts += 1
        t_id = int(rng.integers(t_lo, t_hi))
        g_id = int(rng.choice(allowed_genes))
        a_id = int(oracle.node_ancestry[t_id])
        if (t_id, g_id, REL_GENE_TISSUE, a_id) in obs_key_set:
            continue
        obs_key_set.add((t_id, g_id, REL_GENE_TISSUE, a_id))
        ns.append(t_id); nd.append(g_id); na.append(a_id)
    ns = np.array(ns, dtype=np.int64)
    nd = np.array(nd, dtype=np.int64)
    nr = np.full(len(ns), REL_GENE_TISSUE, dtype=np.int64)
    na = np.array(na, dtype=np.int64)
    no = np.zeros(len(ns), dtype=np.int64)
    xv_neg = ego_0.get_ego_summaries(nd.tolist())
    xu_neg = ego_0.get_ego_summaries(ns.tolist())

    # Shortcut diagnostic: how strongly does x_v_masked differ from neg_xv? (checks AD 0.9999 nonnull_auc)
    xv_diff_l2 = float(np.linalg.norm(xv_pos.mean(axis=0) - xv_neg.mean(axis=0)))
    mask_effect_l2 = float(np.linalg.norm(xv_pos - xv_unmasked_pos, axis=1).mean())
    pos_t_dist = {tid_to_name[t_lo + i]: int((srcs == (t_lo + i)).sum()) for i in range(n_obs_t)}
    neg_t_dist = {tid_to_name[t_lo + i]: int((ns == (t_lo + i)).sum()) for i in range(n_obs_t)}

    all_src = np.concatenate([srcs, ns])
    all_xv = np.concatenate([xv_pos, xv_neg], axis=0)
    all_xu = np.concatenate([xu_pos, xu_neg], axis=0)
    all_rel = np.concatenate([rels, nr])
    all_anc = np.concatenate([ancs, na])
    all_y = outcome_val_to_idx(np.concatenate([o_pos, no]))

    # Mirror heldout feature masking (node_features[:16] = train_mean_16) strictly from train_genes
    train_mean_16 = oracle.node_features[oracle.train_genes, :16].mean(axis=0)
    all_xu_masked16 = all_xu.copy()
    if all_xu_masked16.shape[1] >= 16:
        all_xu_masked16[:, :16] = train_mean_16[None, :]

    # Quick pos vs neg separation check inside ego summaries (top-3 max abs corr dims)
    y_nn_all = (all_y != 1).astype(np.float64)
    corrs_xv = []
    for j in range(all_xv.shape[1]):
        sd = float(all_xv[:, j].std())
        if sd > 1e-6:
            corrs_xv.append((abs(float(np.corrcoef(all_xv[:, j], y_nn_all)[0, 1])), j,
                             float(np.corrcoef(all_xv[:, j], y_nn_all)[0, 1])))
    corrs_xv.sort(reverse=True)
    top_xv_corrs = [{"dim": int(j), "r": round(r, 4)} for _, j, r in corrs_xv[:5]]

    # 4-fold Leave-One-Observed-Tissue-Out
    bs = int(wm_cfg.get("ens_batch_size", 512))
    lr = float(wm_cfg.get("lr", 0.0025))
    wd = float(wm_cfg.get("weight_decay", 0.001))
    var_c = float(wm_cfg.get("vicreg_var_coeff", 2.0))
    cov_c = float(wm_cfg.get("vicreg_cov_coeff", 0.08))

    oof_logits_plain, oof_logits_m16, oof_y, oof_src = [], [], [], []
    per_tissue = {}
    for fi in range(n_obs_t):
        t_hold = t_lo + fi
        tr_m = all_src != t_hold
        va_m = all_src == t_hold
        if tr_m.sum() < 32 or va_m.sum() < 8:
            continue

        torch.manual_seed(seed + 3001 + fi)
        m = CEFWProbabilisticMember(
            ego_dim=ego_0.ego_dim, embed_dim=64, hidden_dim=128, num_rel_types=4
        ).to(device)
        loto_obs_r, loto_obs_a = compute_observed_support(all_rel[tr_m], all_anc[tr_m], num_rel_types=4, num_ancestries=2)
        m.set_observed_support(loto_obs_r, loto_obs_a)
        opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)

        xv_tr = torch.from_numpy(all_xv[tr_m]).to(device)
        xu_tr = torch.from_numpy(all_xu[tr_m]).to(device)
        rt_tr = torch.from_numpy(all_rel[tr_m]).to(device)
        at_tr = torch.from_numpy(all_anc[tr_m]).to(device)
        yy_tr = torch.from_numpy(all_y[tr_m]).to(device)
        counts = torch.bincount(yy_tr, minlength=3).float().clamp(min=1.0)
        ce_w = (counts.sum() / (3.0 * counts)).to(device)
        steps = max(1, len(xv_tr) // bs)
        for _ in range(loto_epochs):
            m.train()
            for _ in range(steps):
                opt.zero_grad()
                idx = torch.randint(0, len(xv_tr), (min(bs, len(xv_tr)),), device=device)
                zv = m.encode(xv_tr[idx])
                zu = m.encode(xu_tr[idx])
                logits = m.predict_outcome_logits(zv, zu, rt_tr[idx], at_tr[idx])
                loss_ce = F.cross_entropy(logits, yy_tr[idx], weight=ce_w)
                loss_vic, _, _ = compute_vicreg_reg(torch.cat([zv, zu], dim=0), var_coeff=var_c, cov_coeff=cov_c)
                (loss_ce + 0.5 * loss_vic).backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
                opt.step()
                m.zero_unobserved_residuals()

        m.eval()
        with torch.no_grad():
            xv_va = torch.from_numpy(all_xv[va_m]).to(device)
            xu_va = torch.from_numpy(all_xu[va_m]).to(device)
            xu_va_m = torch.from_numpy(all_xu_masked16[va_m]).to(device)
            rt_va = torch.from_numpy(all_rel[va_m]).to(device)
            at_va = torch.from_numpy(all_anc[va_m]).to(device)
            l_plain = m.predict_outcome_logits(m.encode(xv_va), m.encode(xu_va), rt_va, at_va).cpu().numpy()
            l_m16 = m.predict_outcome_logits(m.encode(xv_va), m.encode(xu_va_m), rt_va, at_va).cpu().numpy()

        y_va = all_y[va_m]
        oof_logits_plain.append(l_plain)
        oof_logits_m16.append(l_m16)
        oof_y.append(y_va)
        oof_src.append(all_src[va_m])
        per_tissue[tid_to_name[t_hold]] = {
            "plain_raw": compute_3class_cal_metrics(_softmax_np(l_plain, 1.0), y_va),
            "masked16_raw": compute_3class_cal_metrics(_softmax_np(l_m16, 1.0), y_va),
        }

    if not oof_logits_plain:
        return 1.0, {"T_out_loto": 1.0, "status": "insufficient_folds"}

    L_plain = np.concatenate(oof_logits_plain, axis=0)
    L_m16 = np.concatenate(oof_logits_m16, axis=0)
    Y_oof = np.concatenate(oof_y, axis=0)

    def fit_temp_logits(L: np.ndarray) -> float:
        def nll(log_t: float) -> float:
            p = np.clip(_softmax_np(L, float(np.exp(log_t))), 1e-7, 1.0)
            return float(-np.mean(np.log(p[np.arange(len(Y_oof)), Y_oof])))
        res = minimize_scalar(nll, bounds=(np.log(0.5), np.log(15.0)), method="bounded")
        return float(np.exp(res.x))

    t_plain = fit_temp_logits(L_plain)
    t_m16 = fit_temp_logits(L_m16)
    return t_plain, {
        "T_out_loto": round(t_plain, 4),
        "T_out_loto_masked16": round(t_m16, 4),
        "plain_before": compute_3class_cal_metrics(_softmax_np(L_plain, 1.0), Y_oof),
        "plain_after": compute_3class_cal_metrics(_softmax_np(L_plain, t_plain), Y_oof),
        "masked16_before": compute_3class_cal_metrics(_softmax_np(L_m16, 1.0), Y_oof),
        "masked16_after": compute_3class_cal_metrics(_softmax_np(L_m16, t_m16), Y_oof),
        "per_obs_tissue": per_tissue,
        "shortcut_diag": {
            "pos_t_dist": pos_t_dist,
            "neg_t_dist": neg_t_dist,
            "xv_pos_neg_mean_l2": round(xv_diff_l2, 4),
            "xv_mask_effect_l2": round(mask_effect_l2, 4),
            "top_xv_nn_corrs": top_xv_corrs,
        },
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
    obs_deg = np.bincount(oracle.obs_edges.dst, minlength=oracle.num_nodes)
    deg_thresh = float(np.median(obs_deg[oracle.cal_genes])) if len(oracle.cal_genes) > 0 else 0.0
    cal_groups, _ = make_group_ids(oracle.node_ancestry[oracle.cal_genes], obs_deg[oracle.cal_genes], deg_threshold=deg_thresh)
    cand_groups, _ = make_group_ids(oracle.node_ancestry[oracle.cand_genes], obs_deg[oracle.cand_genes], deg_threshold=deg_thresh)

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
        cal_degrees=obs_deg[oracle.cal_genes],
        cand_degrees=obs_deg[oracle.cand_genes],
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
                    "cal_degrees": obs_deg[oracle.cal_genes].astype(int).tolist(),
                    "cand_degrees": obs_deg[oracle.cand_genes].astype(int).tolist(),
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
    tr_rng = np.random.default_rng(seed + 101)
    tr_perm = tr_rng.permutation(oracle.train_genes)
    n_fit = int(len(tr_perm) * 0.8)
    tr_fit, tr_val = tr_perm[:n_fit], tr_perm[n_fit:]
    scorer, sm = train_base_scorer(
        scorer, oracle.node_features, oracle.node_type, oracle.obs_edges_0,
        tr_fit, tr_val, oracle.label_2609, cfg["base_scorer"], device,
    )
    # Fix 1 (G3): post-hoc temperature scaling T_scorer strictly on train_val NLL
    t_scorer, t_scorer_info = fit_scorer_temperature(scorer, oracle, tr_val, device)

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
    # Step 2 (G2): Leave-One-Observed-Tissue-Out temperature T_out strictly inside G_0
    t_out_loto, loto_audit = fit_loto_outcome_temp(
        oracle, ego_0, allowed, cfg["world_model"], device, seed=seed, loto_epochs=loto_epochs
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
    ap.add_argument("--loto-epochs", type=int, default=35)
    add_num_gpus_arg(ap)
    args = ap.parse_args()

    cfg = yaml.safe_load((ROOT / "cefw_act/configs/proxy_replay.yaml").read_text())
    esm2_map = load_esm2_lookup(os.environ["CEFW_ESM2_DIR"]) if args.esm2_pca_dim > 0 else None
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    disease = args.disease
    devices = resolve_worker_devices(len(seeds), num_gpus=args.num_gpus)

    print(f"\n=== [SURGICAL G2/G3] disease={disease.upper()} seeds={seeds} {format_device_banner(devices)} ===", flush=True)
    t0 = time.perf_counter()

    base_o = make_oracle(disease, seeds[0], esm2_map, args.esm2_pca_dim, None, None)
    pkg_c = base_o.primekg_meta
    gtex_c = base_o.gtex_cache
    ov_c = base_o.overlay_cache

    per_seed = {}
    for si, seed in enumerate(seeds):
        ts = time.perf_counter()
        np.random.seed(seed); torch.manual_seed(seed)
        oracle = base_o if seed == seeds[0] else make_oracle(disease, seed, esm2_map, args.esm2_pca_dim, pkg_c, gtex_c, ov_c)
        ego_0 = make_ego_cache(oracle, cfg)

        scorer = ChannelDecoupledSignedHGT(
            in_dim=oracle.feature_dim, hidden_dim=cfg["base_scorer"]["hidden_dim"],
            num_heads=cfg["base_scorer"]["num_heads"], num_rel_types=4,
            causal_rel_types=CAUSAL_REL_TYPES, dropout=cfg["base_scorer"]["dropout"],
        )
        tr_fit, tr_es, tr_cal, tr_eval = partition_train_genes(
            oracle.train_genes,
            oracle.label_2609,
            seed=seed,
            split_fractions=cfg["base_scorer"].get("split_fractions"),
        )
        scorer, sm = train_base_scorer(
            scorer, oracle.node_features, oracle.node_type, oracle.obs_edges_0,
            tr_fit, tr_es, oracle.label_2609, cfg["base_scorer"], device,
        )
        # Fix 1 (G3): post-hoc temperature scaling T_scorer fitted on tr_cal, audited strictly on tr_eval
        t_scorer, t_scorer_info = fit_scorer_temperature(scorer, oracle, tr_cal, tr_eval, device)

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
        # Step 2 (G2): Leave-One-Observed-Tissue-Out temperature T_out strictly inside G_0
        t_out_loto, loto_audit = fit_loto_outcome_temp(
            oracle, ego_0, allowed, cfg["world_model"], device, seed=seed, loto_epochs=args.loto_epochs,
            forbidden_genes=forbidden_genes,
        )
        # Main M=5 beta-NLL probabilistic ensemble (identical setup to v4!)
        ens_wm = CEFWProbabilisticEnsemble(ego_dim=ego_0.ego_dim, num_members=5, embed_dim=64, hidden_dim=128, num_rel_types=4)
        ens_wm, ens_val = train_cefw_ensemble(ens_wm, tr_data, va_data, cfg["world_model"], device, base_seed=seed, beta_nll=args.beta_nll)

        # Step 1a: Read-only per-study calibration audit on full U_0 + obs val_data
        u0_audit = audit_u0_per_study(ens_wm, ego_0, oracle, scorer, va_data, t_out_loto, device)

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
        "loto_epochs": args.loto_epochs,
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
