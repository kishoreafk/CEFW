"""Shared Leave-One-Observed-Tissue-Out (LOTO) temperature calibration utilities.

Enforces split-isolation guards so cal_genes and cand_genes can never leak into
outcome-probability temperature calibration.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score

from cefw_act.data.synthetic_oracle import REL_GENE_TISSUE
from cefw_act.models.edit_world_model import (
    outcome_val_to_idx,
    train_loto_outcome_folds,
)
from cefw_act.models.split_guards import validate_allowed_genes


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _softmax_np(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    """Softmax over last axis of logits ([..., 3])."""
    z = logits / max(float(temp), 1e-4)
    z = z - np.max(z, axis=-1, keepdims=True)
    ez = np.exp(np.clip(z, -40.0, 40.0))
    return ez / np.maximum(ez.sum(axis=-1, keepdims=True), 1e-12)


def _ens_probs_from_member_logits(logits_m: np.ndarray, temp: float = 1.0) -> np.ndarray:
    """logits_m: [M, N, 3] -> mean softmax probability [N, 3] at temperature `temp`."""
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
    forbidden_genes: Optional[np.ndarray] = None,
) -> Tuple[float, dict]:
    """Leave-One-Observed-Tissue-Out (LOTO) temperature calibration of h_psi strictly inside G_0.

    Never touches U_0, held-out tissues, cal_genes, or cand_genes. Also measures both plain
    observed-tissue holdout and masked-feature (x_u[:16] = train_mean_16) holdout to mirror
    unseen-study shifts.
    """
    allowed_genes = validate_allowed_genes(
        allowed_genes, forbidden_genes, context="fit_loto_outcome_temp"
    )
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

    if hasattr(ego_0, "get_masked_summaries"):
        xv_pos = ego_0.get_masked_summaries(dsts, srcs, rels, ancs)
    else:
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

    # Mirror heldout feature masking (node_features[:16] = train_mean_16) strictly from tr_fit (or train_genes fallback)
    fit_idx = getattr(oracle, "tr_fit", oracle.train_genes)
    train_mean_16 = oracle.node_features[fit_idx, :16].mean(axis=0)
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

    # 4-fold Leave-One-Observed-Tissue-Out (vectorized across valid folds via vmap)
    fold_specs = []
    fold_meta = []
    for fi in range(n_obs_t):
        t_hold = t_lo + fi
        tr_m = all_src != t_hold
        va_m = all_src == t_hold
        if tr_m.sum() < 32 or va_m.sum() < 8:
            continue
        tr_idx = np.where(tr_m)[0]
        va_idx = np.where(va_m)[0]
        fold_specs.append((fi, tr_idx, va_idx))
        fold_meta.append((t_hold, va_idx))

    if not fold_specs:
        return 1.0, {"T_out_loto": 1.0, "status": "insufficient_folds"}

    oof_logits_plain, oof_logits_m16 = train_loto_outcome_folds(
        all_xv=all_xv,
        all_xu=all_xu,
        all_rel=all_rel,
        all_anc=all_anc,
        all_y=all_y,
        fold_specs=fold_specs,
        ego_dim=ego_0.ego_dim,
        wm_cfg=wm_cfg,
        device=device,
        seed=seed,
        loto_epochs=loto_epochs,
        all_xu_masked16=all_xu_masked16,
    )
    assert oof_logits_m16 is not None

    oof_y, oof_src = [], []
    per_tissue = {}
    for l_plain, l_m16, (t_hold, va_idx) in zip(oof_logits_plain, oof_logits_m16, fold_meta):
        y_va = all_y[va_idx]
        oof_y.append(y_va)
        oof_src.append(all_src[va_idx])
        per_tissue[tid_to_name[t_hold]] = {
            "plain_raw": compute_3class_cal_metrics(_softmax_np(l_plain, 1.0), y_va),
            "masked16_raw": compute_3class_cal_metrics(_softmax_np(l_m16, 1.0), y_va),
        }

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


def fit_loto_outcome_temp_matched(
    oracle,
    ego_wm,
    allowed_genes: np.ndarray,
    wm_cfg: dict,
    device: torch.device,
    seed: int,
    max_pos_edges: int = 3200,
    neg_null_ratio: float = 0.30,
    loto_epochs: Optional[int] = None,
    tissue_matched_neg: bool = True,
    forbidden_genes: Optional[np.ndarray] = None,
    num_members: int = 5,
) -> Tuple[float, dict]:
    """4-fold Leave-One-Observed-Tissue-Out temperature calibration strictly inside G_0.

    Trains an M-member CEFWProbabilisticEnsemble (matching the deployed 5-member,
    90-epoch world model) with tissue-matched negative sampling (matching
    replay_dataset.py) and averages member softmax probabilities before fitting
    T_out (Guo et al. 2017).
    """
    allowed_genes = validate_allowed_genes(
        allowed_genes, forbidden_genes, context="fit_loto_outcome_temp_matched"
    )
    epochs = int(wm_cfg.get("epochs", 90)) if loto_epochs is None else int(loto_epochs)
    rng = np.random.default_rng(seed + 777)
    allowed_set = set(int(g) for g in allowed_genes)
    obs = oracle.obs_edges_0
    t_lo = oracle.tissue_offset
    n_obs_t = len(oracle.obs_tissues)
    t_hi = t_lo + n_obs_t
    tid_to_name = {t_lo + i: nm for i, nm in enumerate(oracle.obs_tissues)}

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

    if hasattr(ego_wm, "get_masked_summaries"):
        xv_pos = ego_wm.get_masked_summaries(dsts, srcs, rels, ancs)
    else:
        xv_pos = np.stack(
            [ego_wm.get_masked_summary(int(d), int(s), int(r), int(a))
             for s, d, r, a in zip(srcs, dsts, rels, ancs)],
            axis=0,
        )
    xu_pos = ego_wm.get_ego_summaries(srcs.tolist())

    obs_key_set = set(zip(obs.src.tolist(), obs.dst.tolist(), obs.rel_type.tolist(), obs.ancestry.tolist()))
    n_neg = int(round(len(cand_idx) * neg_null_ratio / max(1.0 - neg_null_ratio, 0.1)))
    t_choices = np.arange(t_lo, t_hi, dtype=np.int64)
    t_probs = None
    if tissue_matched_neg and len(t_choices) > 0 and len(srcs) > 0:
        t_counts = np.array([int(np.sum(srcs == t)) for t in t_choices], dtype=np.float64)
        if t_counts.sum() > 0:
            t_probs = t_counts / t_counts.sum()

    ns, nd, na = [], [], []
    attempts = 0
    while len(ns) < n_neg and attempts < n_neg * 20:
        attempts += 1
        t_id = int(rng.choice(t_choices, p=t_probs)) if t_probs is not None else int(rng.integers(t_lo, t_hi))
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
    xv_neg = ego_wm.get_ego_summaries(nd.tolist())
    xu_neg = ego_wm.get_ego_summaries(ns.tolist())

    all_src = np.concatenate([srcs, ns])
    all_xv = np.concatenate([xv_pos, xv_neg], axis=0)
    all_xu = np.concatenate([xu_pos, xu_neg], axis=0)
    all_rel = np.concatenate([rels, nr])
    all_anc = np.concatenate([ancs, na])
    all_y = outcome_val_to_idx(np.concatenate([o_pos, no]))

    fold_specs = []
    fold_meta = []
    for fi in range(n_obs_t):
        t_hold = t_lo + fi
        tr_m = all_src != t_hold
        va_m = all_src == t_hold
        if tr_m.sum() < 32 or va_m.sum() < 8:
            continue
        tr_idx = np.where(tr_m)[0]
        va_idx = np.where(va_m)[0]
        fold_specs.append((fi, tr_idx, va_idx))
        fold_meta.append((t_hold, va_idx))

    if not fold_specs:
        return 1.0, {"T_out_loto": 1.0, "status": "insufficient_folds"}

    eff_loto_epochs = int(wm_cfg.get("loto_epochs", 90)) if loto_epochs is None else int(loto_epochs)
    oof_logits, _ = train_loto_outcome_folds(
        all_xv=all_xv,
        all_xu=all_xu,
        all_rel=all_rel,
        all_anc=all_anc,
        all_y=all_y,
        fold_specs=fold_specs,
        ego_dim=ego_wm.ego_dim,
        wm_cfg=wm_cfg,
        device=device,
        seed=seed,
        loto_epochs=eff_loto_epochs,
    )

    oof_y = []
    per_tissue = {}
    for l_va, (t_hold, va_idx) in zip(oof_logits, fold_meta):
        y_va = all_y[va_idx]
        oof_y.append(y_va)
        per_tissue[tid_to_name[t_hold]] = compute_3class_cal_metrics(_softmax_np(l_va, 1.0), y_va)

    L = np.concatenate(oof_logits, axis=0)
    Y = np.concatenate(oof_y, axis=0)

    def nll(log_t: float) -> float:
        p = np.clip(_softmax_np(L, float(np.exp(log_t))), 1e-7, 1.0)
        return float(-np.mean(np.log(p[np.arange(len(Y)), Y])))

    res = minimize_scalar(nll, bounds=(np.log(0.5), np.log(15.0)), method="bounded")
    t_opt = float(np.exp(res.x))
    return t_opt, {
        "T_out_loto": round(t_opt, 4),
        "loto_epochs": loto_epochs,
        "tissue_matched_neg": tissue_matched_neg,
        "pos_t_dist": {tid_to_name[t_lo + i]: int((srcs == (t_lo + i)).sum()) for i in range(n_obs_t)},
        "neg_t_dist": {tid_to_name[t_lo + i]: int((ns == (t_lo + i)).sum()) for i in range(n_obs_t)},
        "before": compute_3class_cal_metrics(_softmax_np(L, 1.0), Y),
        "after": compute_3class_cal_metrics(_softmax_np(L, t_opt), Y),
        "per_obs_tissue": per_tissue,
    }
