"""Shared Leave-One-Tissue-Out (LOTO) multi-task ensemble temperature calibration.

Aligns LOTO outcome probability calibration with CEFWProbabilisticEnsemble serving:
  - Builds per-fold masked-edge replay data (factual positives, counterfactual
    sign-flipped transitions, and unobserved null negatives) strictly inside G_0.
  - Partitions strictly by observed tissue so the held-out tissue never enters
    fold training or inner validation.
  - Reuses `_train_prob_member` inside each LOTO fold so every fold member uses
    the exact same 6-term multi-task loss, CosineAnnealingLR, 85% bootstrap
    subsampling, and best-validation checkpointing as the serving ensemble.
  - Collects per-member OOF logits via `predict_outcome_logits_members` and
    optimizes `T_out` on ensemble-averaged probabilities matching
    `CEFWProbabilisticEnsemble.predict_batch`.
  - Aligns class weighting between inverse-frequency CE training and temperature
    fitting via matched NLL weighting (default) or optional class-prior logit
    bias correction.
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from torch.func import functional_call, stack_module_state, vmap

from cefw_act.data.synthetic_oracle import REL_GENE_TISSUE
from cefw_act.models.amp_utils import amp_autocast, create_grad_scaler
from cefw_act.models.base_scorer import exact_counterfactual_logit_shifts
from cefw_act.models.edit_world_model import (
    CEFWProbabilisticEnsemble,
    _clip_stacked_grad_norm_,
    _compute_tissue_sample_weights,
    _encode_tissue_ids,
    _iter_epoch_batches,
    _score_prob_member,
    _train_prob_member,
    beta_nll_loss,
    compute_multiclass_ece,
    compute_retrieval_recall_at_k,
    outcome_val_to_idx,
    prepare_val_tensors,
)
from cefw_act.models.factorized import compute_train_data_support

_ORIG_TRAIN_PROB_MEMBER = _train_prob_member


class MaskedEgoCacheProxy:
    """Masks shortcut columns strictly in world-model ego summary lookups.

    Frozen scorer calls `extract_local_2hop_tensors` and reads `node_features`
    directly on `_base`, keeping scorer targets unmasked.
    """

    def __init__(self, base_cache, zero_cols: Sequence[int]):
        self._base = base_cache
        self._zero_cols = [int(c) for c in zero_cols]

    def __getattr__(self, name):
        return getattr(self._base, name)

    def _mask(self, arr: np.ndarray) -> np.ndarray:
        out = arr.copy()
        if self._zero_cols:
            out[..., self._zero_cols] = 0.0
        return out

    def get_ego_summaries(self, node_ids):
        return self._mask(self._base.get_ego_summaries(node_ids))

    def get_masked_summary(self, node_id, skip_src, skip_rel, skip_anc):
        return self._mask(self._base.get_masked_summary(node_id, skip_src, skip_rel, skip_anc))

    def get_masked_summaries(self, dst_nodes, src_nodes, rel_types, ancestries):
        return self._mask(self._base.get_masked_summaries(dst_nodes, src_nodes, rel_types, ancestries))

    def get_augmented_summary(self, dst_node, src_node, rel_type, ancestry, sign, beta):
        return self._mask(
            self._base.get_augmented_summary(dst_node, src_node, rel_type, ancestry, sign, beta)
        )

    def get_augmented_summaries(self, dst_nodes, src_nodes, rel_types, ancestries, signs, betas):
        return self._mask(
            self._base.get_augmented_summaries(dst_nodes, src_nodes, rel_types, ancestries, signs, betas)
        )

    def clone(self) -> "MaskedEgoCacheProxy":
        return MaskedEgoCacheProxy(self._base.clone(), self._zero_cols)

    def add_edges(self, new_edges):
        return self._base.add_edges(new_edges)


def mask_replay_dict(d: Dict[str, np.ndarray], zero_cols: Optional[Sequence[int]]) -> Dict[str, np.ndarray]:
    """Zero out `zero_cols` on all world-model ego feature tensors in a replay dict."""
    if not zero_cols:
        return d
    cols = [int(c) for c in zero_cols]
    out: Dict[str, np.ndarray] = {}
    for k, v in d.items():
        if k in ("cls_xv", "cls_xu", "tr_xv", "tr_xv_full", "tr_xu") and len(v) > 0:
            a = v.copy()
            a[:, cols] = 0.0
            out[k] = a
        else:
            out[k] = v
    return out


def _softmax_np(logits: np.ndarray, temp: float = 1.0, logit_bias: Optional[np.ndarray] = None) -> np.ndarray:
    """Softmax over last axis of logits ([..., 3]) using (logits + logit_bias) / temp."""
    z = logits.astype(np.float64)
    if logit_bias is not None:
        z = z + np.asarray(logit_bias, dtype=np.float64)
    z = z / max(float(temp), 1e-4)
    z = z - np.max(z, axis=-1, keepdims=True)
    ez = np.exp(np.clip(z, -40.0, 40.0))
    return ez / np.maximum(ez.sum(axis=-1, keepdims=True), 1e-12)


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _decoupled_cal_probs_np(logits: np.ndarray, decoupled_cal: Dict[str, float]) -> np.ndarray:
    """Apply factorized (T_nn, b_nn, T_sign[, mu_nn]) calibration to 3-class logits [..., 3] -> valid simplex probs."""
    t_nn = max(float(decoupled_cal.get("T_nn", 1.0)), 1e-4)
    b_nn = float(decoupled_cal.get("b_nn", 0.0))
    t_sign = max(float(decoupled_cal.get("T_sign", 1.0)), 1e-4)
    mu_nn = decoupled_cal.get("mu_nn", None)
    z = logits.astype(np.float64)
    l_nn = np.logaddexp(z[..., 0], z[..., 2]) - z[..., 1]
    l_sign = z[..., 2] - z[..., 0]
    if mu_nn is not None:
        mu_val = float(mu_nn)
        l_cal = mu_val + (l_nn - mu_val) / t_nn + b_nn
    else:
        l_cal = (l_nn + b_nn) / t_nn
    p_nn = _sigmoid_np(l_cal)
    p_pos = _sigmoid_np(l_sign / t_sign)
    return np.stack([p_nn * (1.0 - p_pos), 1.0 - p_nn, p_nn * p_pos], axis=-1)


def ensemble_probs_from_member_logits_np(
    logits_m: np.ndarray,
    temp: float = 1.0,
    logit_bias: Optional[np.ndarray] = None,
    decoupled_cal: Optional[Dict[str, float]] = None,
) -> np.ndarray:
    """Exact NumPy match to CEFWProbabilisticEnsemble.predict_batch:
    mean_m softmax((logits_m [+ logit_bias]) / T), or mean_m decoupled_cal_probs(logits_m)
    when decoupled_cal is provided.

    Args:
        logits_m: Per-member raw 3-class logits of shape [M, N, 3].
        temp: Positive temperature scalar.
        logit_bias: Optional class logit bias of shape [3].
        decoupled_cal: Optional dict with keys ('T_nn', 'b_nn', 'T_sign').
    Returns:
        Ensemble-averaged probabilities of shape [N, 3].
    """
    if decoupled_cal is not None:
        return _decoupled_cal_probs_np(logits_m, decoupled_cal).mean(axis=0)
    return _softmax_np(logits_m, temp=temp, logit_bias=logit_bias).mean(axis=0)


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
    """Compute 3-class calibration & discrimination metrics.

    y_idx in {0, 1, 2} where 1=null, 0=-1, 2=+1.
    """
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


def _unwrap_ego_cache_and_cols(
    ego_cache,
    zero_cols: Optional[Sequence[int]] = None,
) -> Tuple[object, Optional[List[int]]]:
    """Unwrap MaskedEgoCacheProxy so scorer targets use unmasked ego_raw while merging zero_cols."""
    cols: List[int] = []
    cur = ego_cache
    while hasattr(cur, "_base") and hasattr(cur, "_zero_cols"):
        cols.extend(int(c) for c in cur._zero_cols)
        cur = cur._base
    if zero_cols is not None:
        cols.extend(int(c) for c in zero_cols)
    merged = sorted(set(cols)) if cols else None
    return cur, merged


def build_loto_replay_pool(
    oracle,
    ego_cache,
    scorer,
    allowed_genes: np.ndarray,
    device: torch.device,
    seed: int = 42,
    max_pos_edges: int = 3200,
    neg_null_ratio: float = 0.30,
    target_rel_type: int = REL_GENE_TISSUE,
    include_counterfactual_flips: bool = True,
    tissue_matched_neg: bool = True,
    zero_cols: Optional[Sequence[int]] = None,
) -> Dict[str, object]:
    """Build observed-graph G_0 replay pool with source tissue IDs for LOTO partitioning.

    Never touches U_0, held-out tissues, or candidate genes.
    Exact counterfactual delta_eta targets are computed on the UNMASKED ego cache +
    frozen scorer; `zero_cols` masking is then applied identically to all world-model
    ego feature arrays (matching serving replay construction).
    """
    ego_raw, eff_zero_cols = _unwrap_ego_cache_and_cols(ego_cache, zero_cols)
    rng = np.random.default_rng(seed + 777)
    allowed_set = set(int(g) for g in allowed_genes)
    obs = oracle.obs_edges_0
    t_lo = int(oracle.tissue_offset)
    n_obs_t = len(oracle.obs_tissues)
    t_hi = t_lo + n_obs_t
    tid_to_name = {t_lo + i: nm for i, nm in enumerate(oracle.obs_tissues)}

    cand_idx = [
        i for i in range(len(obs))
        if int(obs.rel_type[i]) == target_rel_type
        and int(obs.dst[i]) in allowed_set
        and t_lo <= int(obs.src[i]) < t_hi
    ]
    rng.shuffle(cand_idx)
    if len(cand_idx) > max_pos_edges:
        cand_idx = cand_idx[:max_pos_edges]
    cand_idx = np.array(cand_idx, dtype=np.int64)

    n_pos = len(cand_idx)
    srcs = obs.src[cand_idx]
    dsts = obs.dst[cand_idx]
    rels = obs.rel_type[cand_idx]
    ancs = obs.ancestry[cand_idx]
    signs = obs.sign[cand_idx]
    betas = obs.beta[cand_idx]
    o_pos = np.where(signs >= 0, 1, -1).astype(np.int64)

    if n_pos > 0:
        skip_list = [(int(s), int(r), int(a)) for s, r, a in zip(srcs, rels, ancs)]
        neg_deltas = exact_counterfactual_logit_shifts(
            scorer, ego_raw, dsts.tolist(), skip_edges=skip_list, device=device, batch_size=128
        )
        delta_true = (-neg_deltas).astype(np.float32)
        x_v_masked = np.stack(
            [ego_raw.get_masked_summary(int(d), int(s), int(r), int(a))
             for s, d, r, a in zip(srcs, dsts, rels, ancs)],
            axis=0,
        )
        x_v_full = ego_raw.get_ego_summaries(dsts.tolist())
        x_u = ego_raw.get_ego_summaries(srcs.tolist())
    else:
        neg_deltas = np.zeros(0, dtype=np.float32)
        delta_true = np.zeros(0, dtype=np.float32)
        x_v_masked = np.zeros((0, ego_raw.ego_dim), dtype=np.float32)
        x_v_full = np.zeros((0, ego_raw.ego_dim), dtype=np.float32)
        x_u = np.zeros((0, ego_raw.ego_dim), dtype=np.float32)

    if include_counterfactual_flips and n_pos > 0:
        flip_sub = np.arange(0, n_pos, 2)
        f_srcs = srcs[flip_sub]
        f_dsts = dsts[flip_sub]
        f_rels = rels[flip_sub]
        f_ancs = ancs[flip_sub]
        f_signs = -signs[flip_sub]
        f_betas = betas[flip_sub]

        f_skip = [(int(s), int(r), int(a)) for s, r, a in zip(f_srcs, f_rels, f_ancs)]
        f_extra = [
            (int(s), int(r), int(a), float(sg), float(bt))
            for s, r, a, sg, bt in zip(f_srcs, f_rels, f_ancs, f_signs, f_betas)
        ]
        d_swap = exact_counterfactual_logit_shifts(
            scorer, ego_raw, f_dsts.tolist(),
            extra_edges=f_extra, skip_edges=f_skip, device=device, batch_size=128
        )
        d_flip_true = (d_swap - neg_deltas[flip_sub]).astype(np.float32)
        f_xv_masked = x_v_masked[flip_sub].copy()
        f_xu = x_u[flip_sub].copy()
        f_xv_full = np.stack(
            [ego_raw._compute_node_summary(int(d), extra_edge=ex, skip_edge=sk)
             for d, ex, sk in zip(f_dsts, f_extra, f_skip)],
            axis=0,
        )
        f_o = np.where(f_signs >= 0, 1, -1).astype(np.int64)
    else:
        f_srcs = np.zeros(0, dtype=np.int64)
        f_dsts = np.zeros(0, dtype=np.int64)
        f_rels = np.zeros(0, dtype=np.int64)
        f_ancs = np.zeros(0, dtype=np.int64)
        f_o = np.zeros(0, dtype=np.int64)
        f_xv_masked = np.zeros((0, ego_raw.ego_dim), dtype=np.float32)
        f_xv_full = np.zeros((0, ego_raw.ego_dim), dtype=np.float32)
        f_xu = np.zeros((0, ego_raw.ego_dim), dtype=np.float32)
        d_flip_true = np.zeros(0, dtype=np.float32)

    obs_key_set = set(
        zip(obs.src.tolist(), obs.dst.tolist(), obs.rel_type.tolist(), obs.ancestry.tolist())
    )
    n_neg = int(round(n_pos * neg_null_ratio / max(1.0 - neg_null_ratio, 0.1)))
    t_choices = np.arange(t_lo, t_hi, dtype=np.int64)
    allowed_unique = np.unique(allowed_genes).astype(np.int64)

    ns, nd, na = [], [], []
    if tissue_matched_neg and len(t_choices) > 0 and n_pos > 0 and n_neg > 0:
        # Exact per-tissue sampling proportional to each tissue's observed positives,
        # avoiding rejection-sampling bias that floods sparse tissues with synthetic nulls.
        t_counts = np.array([int(np.sum(srcs == t)) for t in t_choices], dtype=np.float64)
        if t_counts.sum() > 0:
            t_probs = t_counts / t_counts.sum()
            for t_id, tp in zip(t_choices, t_probs):
                ti = int(t_id)
                a_id = int(oracle.node_ancestry[ti])
                target_t = int(round(n_neg * float(tp)))
                if target_t <= 0:
                    continue
                unobs_g = [
                    int(g) for g in allowed_unique
                    if (ti, int(g), target_rel_type, a_id) not in obs_key_set
                ]
                if not unobs_g:
                    continue
                k_take = min(target_t, len(unobs_g))
                picked = rng.choice(unobs_g, size=k_take, replace=False)
                for g_id in picked:
                    gi = int(g_id)
                    obs_key_set.add((ti, gi, target_rel_type, a_id))
                    ns.append(ti); nd.append(gi); na.append(a_id)
    else:
        attempts = 0
        while len(ns) < n_neg and attempts < n_neg * 20:
            attempts += 1
            t_id = int(rng.integers(t_lo, t_hi))
            g_id = int(rng.choice(allowed_genes))
            a_id = int(oracle.node_ancestry[t_id])
            if (t_id, g_id, target_rel_type, a_id) in obs_key_set:
                continue
            obs_key_set.add((t_id, g_id, target_rel_type, a_id))
            ns.append(t_id); nd.append(g_id); na.append(a_id)

    neg_srcs = np.array(ns, dtype=np.int64)
    neg_dsts = np.array(nd, dtype=np.int64)
    neg_rels = np.full(len(neg_srcs), target_rel_type, dtype=np.int64)
    neg_ancs = np.array(na, dtype=np.int64)
    neg_o = np.zeros(len(neg_srcs), dtype=np.int64)
    neg_xv = (
        ego_raw.get_ego_summaries(neg_dsts.tolist())
        if len(neg_dsts) > 0
        else np.zeros((0, ego_raw.ego_dim), dtype=np.float32)
    )
    neg_xu = (
        ego_raw.get_ego_summaries(neg_srcs.tolist())
        if len(neg_srcs) > 0
        else np.zeros((0, ego_raw.ego_dim), dtype=np.float32)
    )

    # Apply identical shortcut column masking to ALL world-model ego feature tensors
    if eff_zero_cols:
        for arr in (x_v_masked, x_v_full, x_u, f_xv_masked, f_xv_full, f_xu, neg_xv, neg_xu):
            if len(arr) > 0:
                arr[:, eff_zero_cols] = 0.0

    # Shortcut diagnostics on the (possibly masked) world-model inputs
    pos_t_dist = {tid_to_name[t_lo + i]: int((srcs == (t_lo + i)).sum()) for i in range(n_obs_t)}
    neg_t_dist = {tid_to_name[t_lo + i]: int((neg_srcs == (t_lo + i)).sum()) for i in range(n_obs_t)}
    xv_diff_l2 = (
        float(np.linalg.norm(x_v_masked.mean(axis=0) - neg_xv.mean(axis=0)))
        if len(x_v_masked) > 0 and len(neg_xv) > 0
        else 0.0
    )
    mask_effect_l2 = (
        float(np.linalg.norm(x_v_masked - x_v_full, axis=1).mean())
        if len(x_v_masked) > 0
        else 0.0
    )

    top_xv_corrs = []
    if len(x_v_masked) > 0 and len(neg_xv) > 0:
        all_xv_diag = np.concatenate([x_v_masked, neg_xv], axis=0)
        y_nn_diag = np.concatenate([np.ones(len(x_v_masked)), np.zeros(len(neg_xv))])
        corrs_xv = []
        for j in range(all_xv_diag.shape[1]):
            sd = float(all_xv_diag[:, j].std())
            if sd > 1e-6:
                r = float(np.corrcoef(all_xv_diag[:, j], y_nn_diag)[0, 1])
                if not np.isnan(r):
                    corrs_xv.append((abs(r), j, r))
        corrs_xv.sort(reverse=True)
        top_xv_corrs = [{"dim": int(j), "r": round(r, 4)} for _, j, r in corrs_xv[:5]]

    return {
        "ego_dim": int(ego_raw.ego_dim),
        "t_lo": t_lo,
        "t_hi": t_hi,
        "n_obs_t": n_obs_t,
        "tid_to_name": tid_to_name,
        "zero_cols": eff_zero_cols,
        # Positive factual edges
        "pos_src": srcs,
        "pos_dst": dsts,
        "pos_rel": rels,
        "pos_anc": ancs,
        "pos_o": o_pos,
        "pos_xv_masked": x_v_masked,
        "pos_xv_full": x_v_full,
        "pos_xu": x_u,
        "pos_delta": delta_true,
        # Counterfactual sign-flipped transition tuples
        "flip_src": f_srcs,
        "flip_dst": f_dsts,
        "flip_rel": f_rels,
        "flip_anc": f_ancs,
        "flip_o": f_o,
        "flip_xv_masked": f_xv_masked,
        "flip_xv_full": f_xv_full,
        "flip_xu": f_xu,
        "flip_delta": d_flip_true,
        # Null non-edge tuples
        "neg_src": neg_srcs,
        "neg_dst": neg_dsts,
        "neg_rel": neg_rels,
        "neg_anc": neg_ancs,
        "neg_o": neg_o,
        "neg_xv": neg_xv,
        "neg_xu": neg_xu,
        # Diagnostics
        "pos_t_dist": pos_t_dist,
        "neg_t_dist": neg_t_dist,
        "shortcut_diag": {
            "pos_t_dist": pos_t_dist,
            "neg_t_dist": neg_t_dist,
            "xv_pos_neg_mean_l2": round(xv_diff_l2, 4),
            "xv_mask_effect_l2": round(mask_effect_l2, 4),
            "top_xv_nn_corrs": top_xv_corrs,
        },
    }


def partition_loto_fold_replay(
    pool: Dict[str, object],
    holdout_tissue_id: int,
    rng: np.random.Generator,
    val_frac: float = 0.20,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Partition replay pool strictly by observed tissue for one LOTO fold.

    Returns:
        fold_train: Multi-task replay dict (cls_* and tr_*) strictly from src != holdout_tissue_id.
        fold_inner_val: Multi-task inner validation replay dict strictly from src != holdout_tissue_id.
        fold_eval: Held-out tissue classification dict strictly from src == holdout_tissue_id.
    """
    pos_src: np.ndarray = pool["pos_src"]  # type: ignore[assignment]
    pos_dst: np.ndarray = pool["pos_dst"]  # type: ignore[assignment]
    flip_src: np.ndarray = pool["flip_src"]  # type: ignore[assignment]
    flip_dst: np.ndarray = pool["flip_dst"]  # type: ignore[assignment]
    neg_src: np.ndarray = pool["neg_src"]  # type: ignore[assignment]

    pos_in_idx = np.where(pos_src != holdout_tissue_id)[0]
    pos_hold_idx = np.where(pos_src == holdout_tissue_id)[0]
    neg_in_idx = np.where(neg_src != holdout_tissue_id)[0]
    neg_hold_idx = np.where(neg_src == holdout_tissue_id)[0]
    flip_in_idx = np.where(flip_src != holdout_tissue_id)[0]

    def _split(idx_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        n_items = len(idx_arr)
        perm = rng.permutation(idx_arr)
        nv = max(1, int(round(n_items * val_frac))) if n_items > 4 else 0
        return perm[nv:], perm[:nv]

    pos_tr, pos_va = _split(pos_in_idx)
    neg_tr, neg_va = _split(neg_in_idx)

    # Keep counterfactual flips aligned with inner-val edges (zero edge leakage between train & inner-val)
    val_edge_keys = set(zip(pos_src[pos_va].tolist(), pos_dst[pos_va].tolist()))
    if len(flip_in_idx) > 0:
        flip_is_val = np.array(
            [(int(flip_src[i]), int(flip_dst[i])) in val_edge_keys for i in flip_in_idx],
            dtype=bool,
        )
        flip_tr = flip_in_idx[~flip_is_val]
        flip_va = flip_in_idx[flip_is_val]
    else:
        flip_tr = np.zeros(0, dtype=np.int64)
        flip_va = np.zeros(0, dtype=np.int64)

    def _pack(p_i: np.ndarray, n_i: np.ndarray, f_i: np.ndarray) -> Dict[str, np.ndarray]:
        cls_xv = np.concatenate([pool["pos_xv_masked"][p_i], pool["neg_xv"][n_i]], axis=0)
        cls_xu = np.concatenate([pool["pos_xu"][p_i], pool["neg_xu"][n_i]], axis=0)
        cls_rel = np.concatenate([pool["pos_rel"][p_i], pool["neg_rel"][n_i]], axis=0)
        cls_anc = np.concatenate([pool["pos_anc"][p_i], pool["neg_anc"][n_i]], axis=0)
        cls_o = np.concatenate([pool["pos_o"][p_i], pool["neg_o"][n_i]], axis=0)
        cls_src = np.concatenate([pos_src[p_i], neg_src[n_i]], axis=0)

        n_null_tr = min(len(n_i), max(1, len(p_i) // 3)) if len(n_i) > 0 else 0
        ni_sub = n_i[:n_null_tr]
        tr_xv = np.concatenate([pool["pos_xv_masked"][p_i], pool["flip_xv_masked"][f_i], pool["neg_xv"][ni_sub]], axis=0)
        tr_xv_full = np.concatenate([pool["pos_xv_full"][p_i], pool["flip_xv_full"][f_i], pool["neg_xv"][ni_sub]], axis=0)
        tr_xu = np.concatenate([pool["pos_xu"][p_i], pool["flip_xu"][f_i], pool["neg_xu"][ni_sub]], axis=0)
        tr_rel = np.concatenate([pool["pos_rel"][p_i], pool["flip_rel"][f_i], pool["neg_rel"][ni_sub]], axis=0)
        tr_anc = np.concatenate([pool["pos_anc"][p_i], pool["flip_anc"][f_i], pool["neg_anc"][ni_sub]], axis=0)
        tr_o = np.concatenate([pool["pos_o"][p_i], pool["flip_o"][f_i], np.zeros(n_null_tr, dtype=np.int64)], axis=0)
        tr_delta = np.concatenate([pool["pos_delta"][p_i], pool["flip_delta"][f_i], np.zeros(n_null_tr, dtype=np.float32)], axis=0)
        tr_src = np.concatenate([pos_src[p_i], flip_src[f_i], neg_src[ni_sub]], axis=0)

        return {
            "cls_xv": cls_xv,
            "cls_xu": cls_xu,
            "cls_rel": cls_rel,
            "cls_anc": cls_anc,
            "cls_outcome": cls_o,
            "cls_src": cls_src,
            "tr_xv": tr_xv,
            "tr_xv_full": tr_xv_full,
            "tr_xu": tr_xu,
            "tr_rel": tr_rel,
            "tr_anc": tr_anc,
            "tr_outcome": tr_o,
            "tr_delta_eta": tr_delta,
            "tr_src": tr_src,
        }

    fold_train = _pack(pos_tr, neg_tr, flip_tr)
    fold_inner_val = _pack(pos_va, neg_va, flip_va)
    fold_eval = {
        "cls_xv": np.concatenate([pool["pos_xv_masked"][pos_hold_idx], pool["neg_xv"][neg_hold_idx]], axis=0),
        "cls_xu": np.concatenate([pool["pos_xu"][pos_hold_idx], pool["neg_xu"][neg_hold_idx]], axis=0),
        "cls_rel": np.concatenate([pool["pos_rel"][pos_hold_idx], pool["neg_rel"][neg_hold_idx]], axis=0),
        "cls_anc": np.concatenate([pool["pos_anc"][pos_hold_idx], pool["neg_anc"][neg_hold_idx]], axis=0),
        "cls_outcome": np.concatenate([pool["pos_o"][pos_hold_idx], pool["neg_o"][neg_hold_idx]], axis=0),
        "cls_src": np.concatenate([pos_src[pos_hold_idx], neg_src[neg_hold_idx]], axis=0),
    }
    return fold_train, fold_inner_val, fold_eval


_SOFT_ECE_BIN_CENTERS = np.linspace(0.05, 0.95, 10, dtype=np.float64)


def _soft_binned_nonnull_ece(
    p_nn: np.ndarray,
    y_nn: np.ndarray,
    sample_w: Optional[np.ndarray] = None,
    centers: np.ndarray = _SOFT_ECE_BIN_CENTERS,
    bandwidth: float = 0.08,
) -> float:
    """Differentiable smooth Gaussian-kernel soft-binned non-null ECE over [0.05, 0.95]."""
    p = np.asarray(p_nn, dtype=np.float64)
    y = np.asarray(y_nn, dtype=np.float64)
    if len(p) == 0:
        return 0.0
    diff = (p[:, None] - centers[None, :]) / max(float(bandwidth), 1e-4)
    kern = np.exp(-0.5 * np.clip(diff * diff, 0.0, 80.0))
    assign = kern / np.maximum(kern.sum(axis=1, keepdims=True), 1e-12)  # [N, B]
    if sample_w is None:
        w = np.ones(len(p), dtype=np.float64)
    else:
        w = np.asarray(sample_w, dtype=np.float64)
    w_tot = float(np.maximum(w.sum(), 1e-12))
    wa = w[:, None] * assign  # [N, B]
    w_bin = wa.sum(axis=0)  # [B]
    err_bin = (wa * (p - y)[:, None]).sum(axis=0) / np.maximum(w_bin, 1e-12)
    eps = 1e-4
    smooth_abs = np.sqrt(err_bin * err_bin + eps * eps) - eps
    return float(np.sum((w_bin / w_tot) * smooth_abs))


def fit_ensemble_outcome_temperature(
    logits_members: np.ndarray,
    y_idx: np.ndarray,
    nll_weighting: str = "unweighted",
    class_prior_bias: bool = False,
    t_bounds: Tuple[float, float] = (0.5, 15.0),
    fold_ids: Optional[np.ndarray] = None,
    bias_l2: float = 1e-4,
    tissue_variance_shrinkage: bool = False,
    nonnull_brier_weight: float = 0.0,
    group_dro_eta: float = 0.0,
    nonnull_ece_weight: float = 0.0,
) -> Tuple[float, Optional[np.ndarray], dict]:
    """Fit scalar T_out on per-member OOF logits [M, N, 3] using exact ensemble aggregation.

    Supports aligning class weighting with `_train_prob_member`'s inverse-frequency `ce_weights`:
      - `nll_weighting="unweighted"` (default): minimizes standard unweighted 3-class NLL
        on ensemble-averaged probabilities (guarantees monotonic OOF NLL improvement).
      - `nll_weighting="matched"`: minimizes class-balanced NLL weighted by
        `w_c = N / (3 * N_c)` matching `_train_prob_member`'s `ce_weights`.
      - `class_prior_bias=True`: jointly optimizes `(T_out, logit_bias)` with zero-mean class
        bias regularized by `bias_l2` (Guo et al., ICML 2017; Menon et al., ICLR 2021).
      - `fold_ids`: optional per-sample observed-tissue fold IDs [N]. When supplied with >= 2
        distinct folds, macro-averages the NLL objective equally across observed tissue folds
        so a single large non-target tissue cannot dominate held-out tissue calibration.
      - `tissue_variance_shrinkage=True`: applies Empirical Bayes James-Stein shrinkage to
        `logit_bias` based on across-fold agreement strictly inside observed G_0 folds.
    """
    if nll_weighting not in ("matched", "unweighted"):
        raise ValueError(f"Unsupported nll_weighting={nll_weighting!r}; expected 'matched' or 'unweighted'")
    if len(y_idx) == 0:
        return 1.0, None, {"obj_before": None, "obj_after": None}

    y_arr = np.asarray(y_idx, dtype=np.int64)
    counts = np.bincount(y_arr, minlength=3).astype(np.float64)
    counts_safe = np.maximum(counts, 1.0)
    inv_freq_w = counts_safe.sum() / (3.0 * counts_safe)

    logit_bias: Optional[np.ndarray] = None
    if class_prior_bias:
        raw_bias = -np.log(inv_freq_w)
        logit_bias = (raw_bias - raw_bias.mean()).astype(np.float64)
        sample_w = np.ones(len(y_arr), dtype=np.float64)
    elif nll_weighting == "matched":
        sample_w = inv_freq_w[y_arr]
    else:
        sample_w = np.ones(len(y_arr), dtype=np.float64)

    tissue_balanced = False
    uniq_folds: Optional[np.ndarray] = None
    fold_arr: Optional[np.ndarray] = None
    if fold_ids is not None and len(fold_ids) == len(y_arr):
        fold_arr = np.asarray(fold_ids, dtype=np.int64)
        uniq_folds = np.unique(fold_arr)
        if len(uniq_folds) >= 2:
            tissue_balanced = True
            k_folds = float(len(uniq_folds))
            fold_w = np.ones(len(y_arr), dtype=np.float64)
            for fid in uniq_folds:
                mf = fold_arr == fid
                nf = float(mf.sum())
                if nf > 0.0:
                    fold_w[mf] = 1.0 / (k_folds * nf)
            sample_w = sample_w * fold_w

    w_sum = float(np.maximum(sample_w.sum(), 1e-12))
    row_idx = np.arange(len(y_arr))
    log_t_lo = float(np.log(max(t_bounds[0], 1e-4)))
    log_t_hi = float(np.log(max(t_bounds[1], t_bounds[0] + 1e-3)))
    eff_bias_l2 = max(float(bias_l2), 0.0)
    eff_nn_brier_w = max(float(nonnull_brier_weight), 0.0)
    eff_group_dro_eta = max(float(group_dro_eta), 0.0)
    eff_nn_ece_w = max(float(nonnull_ece_weight), 0.0)
    y_nn_arr = (y_arr != 1).astype(np.float64)
    fold_masks = (
        [fold_arr == fid for fid in uniq_folds]
        if (tissue_balanced and fold_arr is not None and uniq_folds is not None)
        else None
    )

    def _eval_nll(t: float, bias_vec: Optional[np.ndarray]) -> float:
        p = np.clip(
            ensemble_probs_from_member_logits_np(logits_members, temp=t, logit_bias=bias_vec),
            1e-7,
            1.0,
        )
        losses = -np.log(p[row_idx, y_arr])
        need_p_nn = eff_nn_brier_w > 0.0 or eff_nn_ece_w > 0.0
        if eff_group_dro_eta > 0.0 and fold_masks is not None and len(fold_masks) >= 2:
            # Smooth GroupDRO / worst-tissue LogSumExp objective (Sagawa et al., ICLR 2020)
            # strictly over observed G_0 LOTO folds so opposing tissue biases cannot cancel out.
            p_nn = np.clip(p[:, 0] + p[:, 2], 1e-7, 1.0 - 1e-7) if need_p_nn else None
            fold_losses = []
            for mf in fold_masks:
                if not np.any(mf):
                    continue
                sw_f = sample_w[mf]
                sw_f_sum = float(np.maximum(sw_f.sum(), 1e-12))
                lf = float(np.sum(sw_f * losses[mf]) / sw_f_sum)
                if eff_nn_brier_w > 0.0 and p_nn is not None:
                    diff_f = p_nn[mf] - y_nn_arr[mf]
                    brier_f = float(np.sum(sw_f * (diff_f ** 2)) / sw_f_sum)
                    mce_f = float(np.sum(sw_f * diff_f) / sw_f_sum) ** 2
                    lf += eff_nn_brier_w * (brier_f + 5.0 * mce_f)
                if eff_nn_ece_w > 0.0 and p_nn is not None:
                    lf += eff_nn_ece_w * _soft_binned_nonnull_ece(p_nn[mf], y_nn_arr[mf], sample_w=sw_f)
                fold_losses.append(lf)
            fl_arr = np.asarray(fold_losses, dtype=np.float64)
            m_fl = float(np.max(fl_arr))
            return float(
                m_fl
                + (1.0 / eff_group_dro_eta)
                * np.log(float(np.mean(np.exp(np.clip(eff_group_dro_eta * (fl_arr - m_fl), -60.0, 0.0)))))
            )
        nll = float(np.sum(sample_w * losses) / w_sum)
        if need_p_nn:
            p_nn = np.clip(p[:, 0] + p[:, 2], 1e-7, 1.0 - 1e-7)
            if eff_nn_brier_w > 0.0:
                brier_nn = float(np.sum(sample_w * ((p_nn - y_nn_arr) ** 2)) / w_sum)
                mean_cal_err_nn = float(np.sum(sample_w * (p_nn - y_nn_arr)) / w_sum) ** 2
                nll += eff_nn_brier_w * (brier_nn + 5.0 * mean_cal_err_nn)
            if eff_nn_ece_w > 0.0:
                nll += eff_nn_ece_w * _soft_binned_nonnull_ece(p_nn, y_nn_arr, sample_w=sample_w)
        return nll

    if class_prior_bias:
        # Joint optimization of (log_t, b_0, b_1) with zero-mean class bias b_2 = -(b_0 + b_1)
        # grounded in Menon et al. (ICLR 2021) + Guo et al. (ICML 2017).
        assert logit_bias is not None
        b_init = logit_bias.copy()
        obj_before = _eval_nll(1.0, None)

        def _joint_obj(params_3: np.ndarray) -> float:
            lt, b0, b1 = float(params_3[0]), float(params_3[1]), float(params_3[2])
            b_vec = np.array([b0, b1, -(b0 + b1)], dtype=np.float64)
            return _eval_nll(float(np.exp(lt)), b_vec) + eff_bias_l2 * float(np.sum(b_vec ** 2))

        best_obj = obj_before
        best_nll = obj_before
        best_t = 1.0
        best_b = np.zeros(3, dtype=np.float64)
        bounds_3 = [(log_t_lo, log_t_hi), (-4.0, 4.0), (-4.0, 4.0)]
        for x0 in (
            np.array([0.0, float(np.clip(b_init[0], -3.9, 3.9)), float(np.clip(b_init[1], -3.9, 3.9))], dtype=np.float64),
            np.array([0.0, 0.0, 0.0], dtype=np.float64),
        ):
            res_j = minimize(_joint_obj, x0=x0, method="L-BFGS-B", bounds=bounds_3)
            cand_t = float(np.exp(res_j.x[0]))
            cand_b = np.array([res_j.x[1], res_j.x[2], -(res_j.x[1] + res_j.x[2])], dtype=np.float64)
            cand_obj = float(res_j.fun)
            cand_nll = _eval_nll(cand_t, cand_b)
            if cand_obj < best_obj:
                best_obj = cand_obj
                best_nll = cand_nll
                best_t = cand_t
                best_b = cand_b

        bias_shrinkage: Optional[List[float]] = None
        if tissue_variance_shrinkage and tissue_balanced and fold_arr is not None and uniq_folds is not None:
            fold_biases = []
            fold_log_ts = []
            for fid in uniq_folds:
                mf = fold_arr == fid
                if int(mf.sum()) < 4:
                    continue
                lm_f = logits_members[:, mf, :]
                y_f = y_arr[mf]
                r_f = np.arange(len(y_f))
                y_nn_f = (y_f != 1).astype(np.float64)

                def _fold_joint_obj(p_3: np.ndarray) -> float:
                    t_f = float(np.exp(p_3[0]))
                    bv = np.array([float(p_3[1]), float(p_3[2]), -float(p_3[1] + p_3[2])], dtype=np.float64)
                    pf = np.clip(ensemble_probs_from_member_logits_np(lm_f, temp=t_f, logit_bias=bv), 1e-7, 1.0)
                    loss_f = float(-np.mean(np.log(pf[r_f, y_f])))
                    if eff_nn_brier_w > 0.0 or eff_nn_ece_w > 0.0:
                        p_nn_f = np.clip(pf[:, 0] + pf[:, 2], 1e-7, 1.0 - 1e-7)
                        if eff_nn_brier_w > 0.0:
                            loss_f += eff_nn_brier_w * (
                                float(np.mean((p_nn_f - y_nn_f) ** 2))
                                + 5.0 * (float(np.mean(p_nn_f - y_nn_f)) ** 2)
                            )
                        if eff_nn_ece_w > 0.0:
                            loss_f += eff_nn_ece_w * _soft_binned_nonnull_ece(p_nn_f, y_nn_f)
                    return loss_f + eff_bias_l2 * float(np.sum(bv ** 2))

                res_fb = minimize(
                    _fold_joint_obj,
                    x0=np.array([float(np.log(best_t)), 0.0, 0.0], dtype=np.float64),
                    method="L-BFGS-B",
                    bounds=bounds_3,
                )
                fold_log_ts.append(float(res_fb.x[0]))
                fold_biases.append(np.array([res_fb.x[1], res_fb.x[2], -(res_fb.x[1] + res_fb.x[2])], dtype=np.float64))

            if len(fold_biases) >= 2:
                fb_mat = np.stack(fold_biases, axis=0)
                k_fb = float(len(fold_biases))
                if len(fold_biases) >= 3:
                    # Robust median-of-folds (Huber/Minsker) prevents a single outlier observed tissue
                    # (e.g., blood vs brain folds in G_0) from distorting or zeroing cross-tissue (T, bias).
                    center_b = np.median(fb_mat, axis=0)
                    center_b = center_b - center_b.mean()
                    mad_b = np.median(np.abs(fb_mat - center_b[None, :]), axis=0) * 1.4826
                    se2_b = (mad_b ** 2) / k_fb
                    base_b = center_b
                    best_t = float(np.exp(np.clip(float(np.median(fold_log_ts)), log_t_lo, log_t_hi)))
                else:
                    center_b = fb_mat.mean(axis=0)
                    center_b = center_b - center_b.mean()
                    se2_b = fb_mat.var(axis=0, ddof=1) / k_fb
                    base_b = best_b
                # Direction-preserving scalar James-Stein/EB shrinkage preserves zero-mean & NULL-vs-nonnull ratio
                sig2 = float(np.sum(center_b ** 2))
                noise2 = float(np.sum(se2_b))
                shrink_scalar = float(np.clip(sig2 / max(sig2 + noise2, 1e-8), 0.35, 1.0))
                shrunk_b = base_b * shrink_scalar
                shrunk_b = shrunk_b - shrunk_b.mean()
                if len(fold_biases) < 3 or eff_group_dro_eta > 0.0:
                    res_t = minimize_scalar(
                        lambda lt: _eval_nll(float(np.exp(lt)), shrunk_b),
                        bounds=(log_t_lo, log_t_hi),
                        method="bounded",
                    )
                    best_t = float(np.exp(res_t.x))
                best_b = shrunk_b
                best_nll = _eval_nll(best_t, best_b)
                bias_shrinkage = [round(shrink_scalar, 4)] * 3

        return best_t, best_b, {
            "obj_before": round(obj_before, 4),
            "obj_after": round(best_nll, 4),
            "class_weights": [round(float(w), 4) for w in inv_freq_w],
            "tissue_balanced": tissue_balanced,
            "bias_l2": eff_bias_l2,
            "nonnull_brier_weight": eff_nn_brier_w,
            "nonnull_ece_weight": eff_nn_ece_w,
            "group_dro_eta": eff_group_dro_eta,
            "bias_shrinkage": bias_shrinkage,
        }

    def objective(log_t: float) -> float:
        return _eval_nll(float(np.exp(log_t)), logit_bias)

    res = minimize_scalar(
        objective,
        bounds=(log_t_lo, log_t_hi),
        method="bounded",
    )
    t_opt = float(np.exp(res.x))
    return t_opt, logit_bias, {
        "obj_before": round(objective(0.0), 4),
        "obj_after": round(float(res.fun), 4),
        "class_weights": [round(float(w), 4) for w in inv_freq_w],
        "tissue_balanced": tissue_balanced,
        "bias_l2": eff_bias_l2,
        "nonnull_ece_weight": eff_nn_ece_w,
        "bias_shrinkage": None,
    }


def fit_decoupled_loto_calibration(
    logits_members: np.ndarray,
    y_idx: np.ndarray,
    fold_ids: Optional[np.ndarray] = None,
    brier_weight: float = 1.0,
    ece_weight: float = 0.75,
    l2_reg: float = 0.01,
    t_nn_bounds: Tuple[float, float] = (1.0, 4.0),
    t_sign_bounds: Tuple[float, float] = (0.5, 4.0),
    b_bounds: Tuple[float, float] = (-1.5, 1.5),
    group_dro_eta: float = 2.0,
    fold_agg: str = "auto",
    eb_shrink_b: bool = False,
    center_temp: bool = False,
) -> Tuple[Dict[str, float], dict]:
    """Fit decoupled factorized LOTO calibration (T_nn, b_nn, T_sign) strictly on G_0 OOF logits.

    Extracts binary non-null log-odds l_nn = logsumexp(l_0, l_2) - l_1 and conditional sign
    log-odds l_sign = l_2 - l_0. Optimizes (T_nn, b_nn) under per-fold (BCE + Brier + soft ECE)
    with T_nn >= 1.0 by default and light L2 regularization around (T_nn=1.0, b_nn=0.0):
      - `fold_agg="auto"` (default): aggregates via smooth GroupDRO `(1/eta)*logsumexp(eta*loss_f)`
        when `group_dro_eta > 0`, else pooled tissue-balanced objective.
      - `fold_agg="median"`: independently fits `(log_T_nn^(f), b_nn^(f))` per held-out tissue
        fold `f` (when >= 2 folds) and aggregates via coordinate-wise median for outlier immunity.
      - `eb_shrink_b=True` (when `fold_agg="median"` and >= 2 folds): applies positive-part
        James-Stein / Empirical-Bayes shrinkage to both `b_nn` and `log_T_nn` toward `0.0`
        (`T_nn = 1.0`) using inter-fold variance (full variance on sign disagreement across
        tissues, standard error squared otherwise), followed by a strict G_0 LOTO OOF
        non-degradation gate reverting to identity if OOF objective does not improve.
    Optimizes T_sign independently on non-null LOTO OOF sign NLL within t_sign_bounds.
    """
    if fold_agg not in ("auto", "median"):
        raise ValueError(f"Unsupported fold_agg={fold_agg!r}; expected 'auto' or 'median'")
    default_cal = {"T_nn": 1.0, "b_nn": 0.0, "T_sign": 1.0}
    if len(y_idx) == 0:
        return default_cal, {
            "obj_before": None,
            "obj_after": None,
            "tissue_balanced": False,
            "fold_agg": fold_agg,
            "eb_shrink_b": bool(eb_shrink_b),
            "eb_shrink_b_factor": None,
            "eb_shrink_factor_lt": None,
            "oof_gate_reverted": False,
            "center_temp": bool(center_temp),
            "mu_nn": None,
        }

    lm = np.asarray(logits_members, dtype=np.float64)
    if lm.ndim == 2:
        lm = lm[None, :, :]
    y_arr = np.asarray(y_idx, dtype=np.int64)
    y_nn = (y_arr != 1).astype(np.float64)

    l_nn = np.logaddexp(lm[..., 0], lm[..., 2]) - lm[..., 1]  # [M, N]
    l_sign = lm[..., 2] - lm[..., 0]  # [M, N]

    sample_w = np.ones(len(y_arr), dtype=np.float64)
    tissue_balanced = False
    fold_masks: Optional[List[np.ndarray]] = None
    if fold_ids is not None and len(fold_ids) == len(y_arr):
        fold_arr = np.asarray(fold_ids, dtype=np.int64)
        uniq_folds = np.unique(fold_arr)
        if len(uniq_folds) >= 2:
            tissue_balanced = True
            k_folds = float(len(uniq_folds))
            fold_masks = []
            for fid in uniq_folds:
                mf = fold_arr == fid
                nf = float(mf.sum())
                if nf > 0.0:
                    sample_w[mf] = 1.0 / (k_folds * nf)
                    fold_masks.append(mf)
    w_sum = float(np.maximum(sample_w.sum(), 1e-12))
    mu_nn: Optional[float] = (
        float(np.average(l_nn.mean(axis=0), weights=sample_w))
        if center_temp
        else None
    )

    eff_brier_w = max(float(brier_weight), 0.0)
    eff_ece_w = max(float(ece_weight), 0.0)
    eff_l2 = max(float(l2_reg), 0.0)
    eff_group_dro_eta = max(float(group_dro_eta), 0.0)
    t_nn_lo = max(float(t_nn_bounds[0]), 1e-4)
    t_nn_hi = max(float(t_nn_bounds[1]), t_nn_lo + 1e-3)
    log_t_nn_lo = float(np.log(t_nn_lo))
    log_t_nn_hi = float(np.log(t_nn_hi))
    t_sign_lo = max(float(t_sign_bounds[0]), 1e-4)
    t_sign_hi = max(float(t_sign_bounds[1]), t_sign_lo + 1e-3)
    log_t_sign_lo = float(np.log(t_sign_lo))
    log_t_sign_hi = float(np.log(t_sign_hi))
    b_lo, b_hi = float(b_bounds[0]), float(b_bounds[1])

    def _eval_nn_obj(log_t: float, b_nn: float, include_reg: bool = True) -> float:
        t_nn = float(np.exp(log_t))
        if mu_nn is not None:
            l_cal = mu_nn + (l_nn - mu_nn) / t_nn + b_nn
        else:
            l_cal = (l_nn + b_nn) / t_nn
        p_nn = np.clip(_sigmoid_np(l_cal).mean(axis=0), 1e-7, 1.0 - 1e-7)
        if eff_group_dro_eta > 0.0 and fold_masks is not None and len(fold_masks) >= 2:
            fold_losses = []
            for mf in fold_masks:
                p_f = p_nn[mf]
                y_f = y_nn[mf]
                lf = float(-np.mean(y_f * np.log(p_f) + (1.0 - y_f) * np.log(1.0 - p_f)))
                if eff_brier_w > 0.0:
                    lf += eff_brier_w * float(np.mean((p_f - y_f) ** 2))
                if eff_ece_w > 0.0:
                    lf += eff_ece_w * _soft_binned_nonnull_ece(p_f, y_f)
                fold_losses.append(lf)
            fl_arr = np.asarray(fold_losses, dtype=np.float64)
            m_fl = float(np.max(fl_arr))
            obj = float(
                m_fl
                + (1.0 / eff_group_dro_eta)
                * np.log(float(np.mean(np.exp(np.clip(eff_group_dro_eta * (fl_arr - m_fl), -60.0, 0.0)))))
            )
        else:
            bce = float(
                -np.sum(sample_w * (y_nn * np.log(p_nn) + (1.0 - y_nn) * np.log(1.0 - p_nn))) / w_sum
            )
            obj = bce
            if eff_brier_w > 0.0:
                obj += eff_brier_w * float(np.sum(sample_w * ((p_nn - y_nn) ** 2)) / w_sum)
            if eff_ece_w > 0.0:
                obj += eff_ece_w * _soft_binned_nonnull_ece(p_nn, y_nn, sample_w=sample_w)
        if include_reg and eff_l2 > 0.0:
            obj += eff_l2 * (log_t * log_t + b_nn * b_nn)
        return obj

    init_lt_nn = float(np.clip(0.0, log_t_nn_lo, log_t_nn_hi))
    init_b_nn = float(np.clip(0.0, b_lo, b_hi))
    obj_before = _eval_nn_obj(init_lt_nn, init_b_nn, include_reg=False)
    best_obj = _eval_nn_obj(init_lt_nn, init_b_nn, include_reg=True)
    best_lt_nn = init_lt_nn
    best_b_nn = init_b_nn
    bounds_nn = [(log_t_nn_lo, log_t_nn_hi), (b_lo, b_hi)]
    init_starts = (
        np.array([init_lt_nn, init_b_nn], dtype=np.float64),
        np.array([float(np.clip(np.log(1.5), log_t_nn_lo, log_t_nn_hi)), init_b_nn], dtype=np.float64),
    )
    if t_nn_lo < 1.0:
        init_starts = init_starts + (
            np.array([float(np.clip(np.log(0.75), log_t_nn_lo, log_t_nn_hi)), init_b_nn], dtype=np.float64),
        )

    eb_shrink_b_factor: Optional[float] = None
    eb_shrink_factor_lt: Optional[float] = None
    oof_gate_reverted = False
    if fold_agg == "median" and fold_masks is not None and len(fold_masks) >= 2:
        fold_log_ts: List[float] = []
        fold_bs: List[float] = []
        for mf in fold_masks:
            l_nn_f = l_nn[:, mf]
            y_nn_f = y_nn[mf]

            def _eval_fold_nn_obj(log_t: float, b_nn: float, include_reg: bool = True) -> float:
                t_nn = float(np.exp(log_t))
                if mu_nn is not None:
                    l_cal_f = mu_nn + (l_nn_f - mu_nn) / t_nn + b_nn
                else:
                    l_cal_f = (l_nn_f + b_nn) / t_nn
                p_f = np.clip(_sigmoid_np(l_cal_f).mean(axis=0), 1e-7, 1.0 - 1e-7)
                lf = float(-np.mean(y_nn_f * np.log(p_f) + (1.0 - y_nn_f) * np.log(1.0 - p_f)))
                if eff_brier_w > 0.0:
                    lf += eff_brier_w * float(np.mean((p_f - y_nn_f) ** 2))
                if eff_ece_w > 0.0:
                    lf += eff_ece_w * _soft_binned_nonnull_ece(p_f, y_nn_f)
                if include_reg and eff_l2 > 0.0:
                    lf += eff_l2 * (log_t * log_t + b_nn * b_nn)
                return lf

            f_best_obj = _eval_fold_nn_obj(init_lt_nn, init_b_nn, include_reg=True)
            f_best_lt = init_lt_nn
            f_best_b = init_b_nn
            for x0 in init_starts:
                res_f = minimize(
                    lambda p: _eval_fold_nn_obj(float(p[0]), float(p[1]), include_reg=True),
                    x0=x0,
                    method="L-BFGS-B",
                    bounds=bounds_nn,
                )
                cand_f_obj = float(res_f.fun)
                if np.isfinite(cand_f_obj) and cand_f_obj < f_best_obj:
                    f_best_obj = cand_f_obj
                    f_best_lt = float(np.clip(res_f.x[0], log_t_nn_lo, log_t_nn_hi))
                    f_best_b = float(np.clip(res_f.x[1], b_lo, b_hi))
            fold_log_ts.append(f_best_lt)
            fold_bs.append(f_best_b)

        best_lt_nn = float(np.clip(float(np.median(fold_log_ts)), log_t_nn_lo, log_t_nn_hi))
        best_b_nn = float(np.clip(float(np.median(fold_bs)), b_lo, b_hi))
        if eb_shrink_b and len(fold_bs) >= 2:
            var_b = float(np.var(fold_bs, ddof=1))
            if min(fold_bs) < 0.0 < max(fold_bs):
                noise_b = var_b
            else:
                noise_b = var_b / float(len(fold_bs))
            shrink_b = max(0.0, 1.0 - noise_b / max(best_b_nn * best_b_nn + noise_b, 1e-8))
            eb_shrink_b_factor = round(float(shrink_b), 6)
            best_b_nn = float(np.clip(best_b_nn * shrink_b, b_lo, b_hi))
            if len(fold_log_ts) >= 2:
                var_lt = float(np.var(fold_log_ts, ddof=1))
                if min(fold_log_ts) < 0.0 < max(fold_log_ts):
                    noise_lt = var_lt
                else:
                    noise_lt = var_lt / float(len(fold_log_ts))
                shrink_lt = max(0.0, 1.0 - noise_lt / max(best_lt_nn * best_lt_nn + noise_lt, 1e-8))
                eb_shrink_factor_lt = round(float(shrink_lt), 6)
                best_lt_nn = float(np.clip(best_lt_nn * shrink_lt, log_t_nn_lo, log_t_nn_hi))
            if _eval_nn_obj(best_lt_nn, best_b_nn, include_reg=False) >= obj_before:
                best_lt_nn = init_lt_nn
                best_b_nn = init_b_nn
                oof_gate_reverted = True
    else:
        for x0 in init_starts:
            res_nn = minimize(
                lambda p: _eval_nn_obj(float(p[0]), float(p[1]), include_reg=True),
                x0=x0,
                method="L-BFGS-B",
                bounds=bounds_nn,
            )
            cand_obj = float(res_nn.fun)
            if np.isfinite(cand_obj) and cand_obj < best_obj:
                best_obj = cand_obj
                best_lt_nn = float(np.clip(res_nn.x[0], log_t_nn_lo, log_t_nn_hi))
                best_b_nn = float(np.clip(res_nn.x[1], b_lo, b_hi))

    t_nn_opt = float(np.clip(np.exp(best_lt_nn), t_nn_lo, t_nn_hi))
    b_nn_opt = float(np.clip(best_b_nn, b_lo, b_hi))
    obj_after = _eval_nn_obj(best_lt_nn, b_nn_opt, include_reg=False)

    # Optimize T_sign independently on non-null LOTO OOF sign NLL
    t_sign_opt = float(np.clip(1.0, t_sign_lo, t_sign_hi))
    sign_nll_before = None
    sign_nll_after = None
    nn_mask = y_arr != 1
    if int(nn_mask.sum()) >= 4:
        y_pos = (y_arr[nn_mask] == 2).astype(np.float64)
        if len(np.unique(y_pos)) == 2:
            l_sign_nn = l_sign[:, nn_mask]
            sw_sign = sample_w[nn_mask]
            sw_sign_sum = float(np.maximum(sw_sign.sum(), 1e-12))

            def _eval_sign_nll(log_ts: float, include_reg: bool = True) -> float:
                ts = float(np.exp(log_ts))
                p_pos = np.clip(_sigmoid_np(l_sign_nn / ts).mean(axis=0), 1e-7, 1.0 - 1e-7)
                nll = float(
                    -np.sum(sw_sign * (y_pos * np.log(p_pos) + (1.0 - y_pos) * np.log(1.0 - p_pos)))
                    / sw_sign_sum
                )
                if include_reg and eff_l2 > 0.0:
                    nll += eff_l2 * (log_ts * log_ts)
                return nll

            init_lt_s = float(np.clip(0.0, log_t_sign_lo, log_t_sign_hi))
            sign_nll_before = _eval_sign_nll(init_lt_s, include_reg=False)
            res_s = minimize_scalar(
                lambda lts: _eval_sign_nll(float(lts), include_reg=True),
                bounds=(log_t_sign_lo, log_t_sign_hi),
                method="bounded",
            )
            if np.isfinite(res_s.x):
                best_lt_s = float(np.clip(res_s.x, log_t_sign_lo, log_t_sign_hi))
                if _eval_sign_nll(best_lt_s, include_reg=True) <= _eval_sign_nll(init_lt_s, include_reg=True):
                    t_sign_opt = float(np.clip(np.exp(best_lt_s), t_sign_lo, t_sign_hi))
            sign_nll_after = _eval_sign_nll(float(np.log(t_sign_opt)), include_reg=False)

    decoupled_cal: Dict[str, float] = {
        "T_nn": round(t_nn_opt, 6),
        "b_nn": round(b_nn_opt, 6),
        "T_sign": round(t_sign_opt, 6),
    }
    if mu_nn is not None:
        decoupled_cal["mu_nn"] = round(mu_nn, 6)
    fit_info = {
        "mode": "decoupled_factorized",
        "obj_before": round(obj_before, 4),
        "obj_after": round(obj_after, 4),
        "sign_nll_before": round(sign_nll_before, 4) if sign_nll_before is not None else None,
        "sign_nll_after": round(sign_nll_after, 4) if sign_nll_after is not None else None,
        "tissue_balanced": tissue_balanced,
        "brier_weight": eff_brier_w,
        "ece_weight": eff_ece_w,
        "l2_reg": eff_l2,
        "group_dro_eta": eff_group_dro_eta,
        "fold_agg": fold_agg,
        "eb_shrink_b": bool(eb_shrink_b),
        "eb_shrink_b_factor": eb_shrink_b_factor,
        "eb_shrink_factor_lt": eb_shrink_factor_lt,
        "oof_gate_reverted": oof_gate_reverted,
        "center_temp": bool(center_temp),
        "mu_nn": round(mu_nn, 6) if mu_nn is not None else None,
        "t_nn_bounds": [t_nn_lo, t_nn_hi],
        "t_sign_bounds": [t_sign_lo, t_sign_hi],
        "decoupled_cal": decoupled_cal,
    }
    return decoupled_cal, fit_info


def _train_loto_fold_ensemble_vmap(
    fold_ens: CEFWProbabilisticEnsemble,
    fold_train: Dict[str, np.ndarray],
    fold_inner_val: Dict[str, np.ndarray],
    fold_cfg: dict,
    device: torch.device,
    fold_seed: int,
    beta_nll: float,
    obs_r: np.ndarray,
    obs_a: np.ndarray,
) -> CEFWProbabilisticEnsemble:
    """Vectorized torch.func.vmap multi-task training across M ensemble members for one LOTO fold."""
    M = fold_ens.num_members
    epochs = int(fold_cfg.get("ens_epochs", 60))
    bs = int(fold_cfg.get("ens_batch_size", 512))
    eval_every = max(1, int(fold_cfg.get("ens_eval_every", 10)))
    lr = float(fold_cfg.get("lr", 0.0025))
    wd = float(fold_cfg.get("weight_decay", 0.001))
    lambda_delta = float(fold_cfg.get("lambda_delta", 1.0))
    lambda_ce = float(fold_cfg.get("lambda_ce", 1.5))
    lambda_var = float(fold_cfg.get("lambda_var", 1.0))
    outcome_label_smoothing = float(fold_cfg.get("outcome_label_smoothing", 0.0))
    tissue_context_dropout = float(fold_cfg.get("tissue_context_dropout", 0.0))
    outcome_zu_dropout = float(fold_cfg.get("outcome_zu_dropout", fold_ens.outcome_zu_dropout))
    outcome_zu_mixup_alpha = float(fold_cfg.get("outcome_zu_mixup_alpha", fold_ens.outcome_zu_mixup_alpha))
    vrex_outcome_weight = float(fold_cfg.get("vrex_outcome_weight", 0.0))
    tissue_balanced_outcome_ce = bool(fold_cfg.get("tissue_balanced_outcome_ce", False))
    tissue_cal_reg_weight = float(fold_cfg.get("tissue_cal_reg_weight", 0.0))
    tissue_coral_weight = float(fold_cfg.get("tissue_coral_weight", 0.0))
    nonnull_tissue_moment_weight = float(fold_cfg.get("nonnull_tissue_moment_weight", 0.0))
    nonnull_tissue_std_weight = float(fold_cfg.get("nonnull_tissue_std_weight", 0.5))
    nonnull_logit_l2 = float(fold_cfg.get("nonnull_logit_l2", 0.0))
    nonnull_logit_l2_centered = bool(fold_cfg.get("nonnull_logit_l2_centered", False))
    outcome_unweighted_ce = bool(fold_cfg.get("outcome_unweighted_ce", False))
    faithful_heteroscedastic = bool(fold_cfg.get("faithful_heteroscedastic", False))
    var_c = float(fold_cfg.get("vicreg_var_coeff", 2.0))
    cov_c = float(fold_cfg.get("vicreg_cov_coeff", 0.08))
    lambda_nll = float(fold_cfg.get("lambda_nll", 0.75))
    use_amp = bool(fold_cfg.get("use_amp", True))
    scaler = create_grad_scaler(device, use_amp=use_amp)

    fold_ens.set_observed_support(obs_r, obs_a)
    fold_ens.zero_unobserved_residuals()
    for m in fold_ens.members:
        m.to(device)

    cls_xv = torch.from_numpy(fold_train["cls_xv"]).to(device)
    cls_xu = torch.from_numpy(fold_train["cls_xu"]).to(device)
    cls_rel = torch.from_numpy(fold_train["cls_rel"]).to(device)
    cls_anc = torch.from_numpy(fold_train["cls_anc"]).to(device)
    cls_y = torch.from_numpy(outcome_val_to_idx(fold_train["cls_outcome"])).to(device)
    need_tids = (
        vrex_outcome_weight > 0.0
        or tissue_balanced_outcome_ce
        or tissue_cal_reg_weight > 0.0
        or tissue_coral_weight > 0.0
        or (nonnull_tissue_moment_weight > 0.0 and fold_ens.decoupled_nonnull_outcome_head)
    )
    cls_tid, num_tissues = _encode_tissue_ids(fold_train, device) if need_tids else (None, 0)
    cls_tissue_w = _compute_tissue_sample_weights(cls_tid, num_tissues) if tissue_balanced_outcome_ce else None

    tr_xv = torch.from_numpy(fold_train["tr_xv"]).to(device)
    tr_xv_full = torch.from_numpy(fold_train["tr_xv_full"]).to(device)
    tr_xu = torch.from_numpy(fold_train["tr_xu"]).to(device)
    tr_rel = torch.from_numpy(fold_train["tr_rel"]).to(device)
    tr_anc = torch.from_numpy(fold_train["tr_anc"]).to(device)
    tr_oidx = torch.from_numpy(outcome_val_to_idx(fold_train["tr_outcome"])).to(device)
    tr_delta = torch.from_numpy(fold_train["tr_delta_eta"]).to(device)

    vt = prepare_val_tensors(fold_inner_val, device)
    val_xv = vt["cls_xv"]
    val_xu = vt["cls_xu"]
    val_rel = vt["cls_rel"]
    val_anc = vt["cls_anc"]
    val_y_cls = fold_inner_val["cls_outcome"]
    val_txv = vt["tr_xv"]
    val_txv_full = vt["tr_xv_full"]
    val_txu = vt["tr_xu"]
    val_trel = vt["tr_rel"]
    val_tanc = vt["tr_anc"]
    val_toid = vt["tr_oidx"]
    val_tdelta_true = fold_inner_val["tr_delta_eta"]
    val_nn_mask = fold_inner_val["tr_outcome"] != 0

    counts = torch.bincount(cls_y, minlength=3).float().clamp(min=1.0)
    ce_weights = (
        torch.ones(3, device=device, dtype=torch.float32)
        if outcome_unweighted_ce
        else (counts.sum() / (3.0 * counts)).to(device)
    )
    prior_probs = (counts / counts.sum().clamp(min=1.0)).to(device)

    n_cls = cls_xv.shape[0]
    n_tr = tr_xv.shape[0]
    n_boot_cls = min(n_cls, max(16, int(0.85 * n_cls)))
    n_boot_tr = min(n_tr, max(16, int(0.85 * n_tr)))
    boot_cls_list = []
    boot_tr_list = []
    for mi in range(M):
        rng = np.random.default_rng(fold_seed + 1009 * (mi + 1))
        boot_tr_list.append(rng.choice(n_tr, size=n_boot_tr, replace=False))
        boot_cls_list.append(rng.choice(n_cls, size=n_boot_cls, replace=False))
    boot_cls = torch.from_numpy(np.stack(boot_cls_list, axis=0)).to(device)
    boot_tr = torch.from_numpy(np.stack(boot_tr_list, axis=0)).to(device)

    steps_per_ep = max(1, max(n_boot_cls, n_boot_tr) // bs)

    torch.manual_seed(fold_seed + 1009)
    raw_params, raw_buffers = stack_module_state(fold_ens.members)
    params = {k: nn.Parameter(v.detach().clone()) for k, v in raw_params.items()}
    buffers = {k: v.detach().clone() for k, v in raw_buffers.items()}

    opt = torch.optim.AdamW(list(params.values()), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=2e-4)

    template = fold_ens.members[0]
    step_kwargs = {
        "_mode": "ens_train_step",
        "beta_nll": beta_nll,
        "lambda_delta": lambda_delta,
        "lambda_nll": lambda_nll,
        "lambda_ce": lambda_ce,
        "lambda_var": lambda_var,
        "outcome_label_smoothing": outcome_label_smoothing,
        "prior_probs": prior_probs,
        "tissue_context_dropout": tissue_context_dropout,
        "outcome_zu_dropout": outcome_zu_dropout,
        "outcome_zu_mixup_alpha": outcome_zu_mixup_alpha,
        "vrex_outcome_weight": vrex_outcome_weight,
        "tissue_cal_reg_weight": tissue_cal_reg_weight,
        "tissue_coral_weight": tissue_coral_weight,
        "nonnull_tissue_moment_weight": nonnull_tissue_moment_weight,
        "nonnull_tissue_std_weight": nonnull_tissue_std_weight,
        "nonnull_logit_l2": nonnull_logit_l2,
        "nonnull_logit_l2_centered": nonnull_logit_l2_centered,
        "num_tissues": num_tissues,
        "faithful_heteroscedastic": faithful_heteroscedastic,
        "var_c": var_c,
        "cov_c": cov_c,
    }

    def _member_train_step(p, b, ic_m, it_m):
        kw = step_kwargs
        if cls_tid is not None or cls_tissue_w is not None:
            kw = dict(step_kwargs)
            if cls_tid is not None:
                kw["cls_tid"] = cls_tid[ic_m]
            if cls_tissue_w is not None:
                kw["cls_tissue_w"] = cls_tissue_w[ic_m]
        return functional_call(
            template,
            (p, b),
            (
                cls_xv[ic_m], cls_xu[ic_m], cls_rel[ic_m], cls_anc[ic_m], cls_y[ic_m],
                tr_xv[it_m], tr_xu[it_m], tr_xv_full[it_m], tr_rel[it_m], tr_anc[it_m], tr_oidx[it_m], tr_delta[it_m],
                ce_weights,
            ),
            kw,
        )

    vmapped_train_step = vmap(_member_train_step, in_dims=(0, 0, 0, 0), randomness="different")

    def _member_eval_val(p, b):
        return functional_call(
            template,
            (p, b),
            (val_xv, val_xu, val_rel, val_anc, val_txv, val_txv_full, val_txu, val_trel, val_tanc, val_toid),
            {"_mode": "eval_val_member"},
        )

    vmapped_eval_val = vmap(_member_eval_val, in_dims=(0, 0))

    best_scores = [-1e9] * M
    best_states: List[Optional[Dict[str, torch.Tensor]]] = [None] * M

    for ep in range(epochs):
        template.train()
        cls_member_batches = [_iter_epoch_batches(n_boot_cls, bs, steps_per_ep, device) for _ in range(M)]
        tr_member_batches = [_iter_epoch_batches(n_boot_tr, bs, steps_per_ep, device) for _ in range(M)]
        for step_idx in range(steps_per_ep):
            opt.zero_grad()
            ic = torch.stack([boot_cls[mi, cls_member_batches[mi][step_idx]] for mi in range(M)], dim=0)
            it = torch.stack([boot_tr[mi, tr_member_batches[mi][step_idx]] for mi in range(M)], dim=0)
            with amp_autocast(device, use_amp=use_amp):
                losses = vmapped_train_step(params, buffers, ic, it)
                total_loss = losses.sum()
            if scaler is not None:
                scaler.scale(total_loss).backward()
                scaler.unscale_(opt)
                _clip_stacked_grad_norm_(params, 2.0, M)
                scaler.step(opt)
                scaler.update()
            else:
                total_loss.backward()
                _clip_stacked_grad_norm_(params, 2.0, M)
                opt.step()

        scheduler.step()
        if (ep + 1) % eval_every == 0 or ep == epochs - 1:
            template.eval()
            with torch.no_grad(), amp_autocast(device, use_amp=use_amp):
                o_probs_all, dh_all, zp_all, ztv_all, ztf_all, ed_all, lv_all = vmapped_eval_val(params, buffers)
            o_probs_np = o_probs_all.float().cpu().numpy()
            dh_np_all = dh_all.float().cpu().numpy()
            dz_p_all = (zp_all.float() - ztv_all.float()).cpu().numpy()
            dz_t_all = (ztf_all.float() - ztv_all.float()).cpu().numpy()
            ed_np_all = ed_all.float().cpu().numpy()
            val_y_idx = outcome_val_to_idx(val_y_cls)
            val_nn_t = torch.from_numpy(val_nn_mask).to(device)
            val_tdelta_t = vt["tr_delta_eta"]
            has_val_nn = bool(val_nn_mask.any())

            for mi in range(M):
                o_pred = o_probs_np[mi].argmax(axis=1) - 1
                acc = float((o_pred == val_y_cls).mean())
                val_ece = compute_multiclass_ece(o_probs_np[mi], val_y_idx, n_bins=10)
                val_nll = (
                    float(beta_nll_loss(dh_all[mi][val_nn_t], lv_all[mi][val_nn_t], val_tdelta_t[val_nn_t], beta=0.0).item())
                    if has_val_nn
                    else 0.0
                )
                dh_np = dh_np_all[mi]
                rho = (
                    float(spearmanr(dh_np, val_tdelta_true).statistic)
                    if np.std(dh_np) > 1e-8 and np.std(val_tdelta_true) > 1e-8
                    else 0.0
                )
                if np.isnan(rho):
                    rho = 0.0
                ed_np = ed_np_all[mi]
                rho_exp = (
                    float(spearmanr(ed_np, val_tdelta_true).statistic)
                    if np.std(ed_np) > 1e-8 and np.std(val_tdelta_true) > 1e-8
                    else 0.0
                )
                if np.isnan(rho_exp):
                    rho_exp = 0.0
                delta_rmse = float(np.sqrt(np.mean((dh_np - val_tdelta_true) ** 2)))
                delta_r10 = compute_retrieval_recall_at_k(
                    dz_p_all[mi][val_nn_mask][:300],
                    dz_t_all[mi][val_nn_mask][:300],
                    k=10,
                )
                score = _score_prob_member({
                    "spearman_rho": rho,
                    "spearman_rho_expected": rho_exp,
                    "recall_at_10": delta_r10,
                    "outcome_acc": acc,
                    "delta_rmse": delta_rmse,
                    "val_nll": val_nll,
                    "val_ece": val_ece,
                })
                if score > best_scores[mi]:
                    best_scores[mi] = score
                    best_states[mi] = {
                        **{k: v[mi].detach().cpu().clone() for k, v in params.items()},
                        **{k: v[mi].detach().cpu().clone() for k, v in buffers.items()},
                    }

    for mi, m in enumerate(fold_ens.members):
        if best_states[mi] is not None:
            m.load_state_dict(best_states[mi])
        else:
            m.load_state_dict({
                **{k: v[mi].detach().cpu().clone() for k, v in params.items()},
                **{k: v[mi].detach().cpu().clone() for k, v in buffers.items()},
            })
        m.to(device)
        m.eval()
    fold_ens.set_observed_support(obs_r, obs_a)
    fold_ens.zero_unobserved_residuals()
    fold_ens.sync_stacked_params()
    return fold_ens


def fit_loto_ensemble_outcome_temp(
    oracle,
    ego_cache,
    scorer,
    allowed_genes: np.ndarray,
    wm_cfg: dict,
    device: torch.device,
    seed: int,
    max_pos_edges: int = 3200,
    neg_null_ratio: float = 0.30,
    loto_num_members: Optional[int] = None,
    loto_epochs: Optional[int] = None,
    beta_nll: float = 0.3,
    tissue_matched_neg: bool = True,
    zero_cols: Optional[Sequence[int]] = None,
    nll_weighting: str = "unweighted",
    class_prior_bias: bool = True,
    min_fold_train_edges: int = 32,
    min_fold_val_edges: int = 8,
    min_fold_val_pos: int = 4,
    include_masked16_diag: bool = False,
    val_frac: float = 0.20,
    use_vmap: bool = True,
    tissue_balanced: Optional[bool] = None,
    bias_l2: Optional[float] = None,
    tissue_variance_shrinkage: Optional[bool] = None,
    nonnull_brier_weight: Optional[float] = None,
    group_dro_eta: Optional[float] = None,
    nonnull_ece_weight: Optional[float] = None,
    decoupled_calibration: Optional[bool] = None,
    decoupled_fold_agg: Optional[str] = None,
    decoupled_eb_shrink: Optional[bool] = None,
    decoupled_center_temp: Optional[bool] = None,
    decoupled_t_nn_min: Optional[float] = None,
) -> Tuple[float, dict]:
    """Leave-One-Observed-Tissue-Out (LOTO) multi-task ensemble calibration strictly inside G_0.

    Trains a full multi-task `CEFWProbabilisticEnsemble` per held-out observed tissue fold
    via `_train_prob_member` (identical 6-term multi-task loss, CosineAnnealingLR, 85%
    bootstrap subsampling, and best-validation checkpointing), collects per-member OOF
    logits via `predict_outcome_logits_members`, and fits scalar `T_out` using the exact
    ensemble probability aggregation of `CEFWProbabilisticEnsemble.predict_batch`.
    """
    n_members = int(loto_num_members) if loto_num_members is not None else int(wm_cfg.get("ens_num_members", 5))
    epochs = int(loto_epochs) if loto_epochs is not None else int(wm_cfg.get("ens_epochs", 60))
    embed_dim = int(wm_cfg.get("embed_dim", 64))
    hidden_dim = int(wm_cfg.get("hidden_dim", 128))

    fold_cfg = dict(wm_cfg)
    fold_cfg["ens_epochs"] = epochs
    use_amp = bool(fold_cfg.get("use_amp", True))
    use_vmap_fold = bool(use_vmap) and n_members > 1 and (_train_prob_member is _ORIG_TRAIN_PROB_MEMBER)

    pool = build_loto_replay_pool(
        oracle=oracle,
        ego_cache=ego_cache,
        scorer=scorer,
        allowed_genes=allowed_genes,
        device=device,
        seed=seed,
        max_pos_edges=max_pos_edges,
        neg_null_ratio=neg_null_ratio,
        tissue_matched_neg=tissue_matched_neg,
        zero_cols=zero_cols,
    )

    ego_dim = int(pool["ego_dim"])  # type: ignore[arg-type]
    t_lo = int(pool["t_lo"])  # type: ignore[arg-type]
    n_obs_t = int(pool["n_obs_t"])  # type: ignore[arg-type]
    tid_to_name: Dict[int, str] = pool["tid_to_name"]  # type: ignore[assignment]
    eff_zero_cols: Optional[List[int]] = pool["zero_cols"]  # type: ignore[assignment]

    train_mean_16 = None
    if include_masked16_diag and oracle.node_features.shape[1] >= 16:
        train_mean_16 = oracle.node_features[oracle.train_genes, :16].mean(axis=0)

    oof_logits_members: List[np.ndarray] = []
    oof_logits_m16_members: List[np.ndarray] = []
    oof_y: List[np.ndarray] = []
    oof_fold_ids: List[np.ndarray] = []
    per_tissue: Dict[str, dict] = {}
    skipped_folds: List[dict] = []
    eff_tissue_balanced = bool(wm_cfg.get("loto_tissue_balanced", True)) if tissue_balanced is None else bool(tissue_balanced)
    eff_bias_l2 = float(wm_cfg.get("loto_bias_l2", 1e-4)) if bias_l2 is None else float(bias_l2)
    eff_tvs = (
        bool(wm_cfg.get("loto_tissue_variance_shrinkage", False))
        if tissue_variance_shrinkage is None
        else bool(tissue_variance_shrinkage)
    )
    eff_nn_brier_w = (
        float(wm_cfg.get("loto_nonnull_brier_weight", 0.0))
        if nonnull_brier_weight is None
        else float(nonnull_brier_weight)
    )
    eff_group_dro_eta = (
        float(wm_cfg.get("loto_group_dro_eta", 0.0))
        if group_dro_eta is None
        else float(group_dro_eta)
    )
    eff_nn_ece_w = (
        float(wm_cfg.get("loto_nonnull_ece_weight", 0.0))
        if nonnull_ece_weight is None
        else float(nonnull_ece_weight)
    )
    eff_decoupled_cal = (
        bool(wm_cfg.get("loto_decoupled_calibration", False))
        if decoupled_calibration is None
        else bool(decoupled_calibration)
    )
    eff_decoupled_fold_agg = (
        str(wm_cfg.get("loto_decoupled_fold_agg", "auto"))
        if decoupled_fold_agg is None
        else str(decoupled_fold_agg)
    )
    eff_decoupled_eb_shrink = (
        bool(wm_cfg.get("loto_decoupled_eb_shrink", False))
        if decoupled_eb_shrink is None
        else bool(decoupled_eb_shrink)
    )
    eff_decoupled_center_temp = (
        bool(wm_cfg.get("loto_decoupled_center_temp", False))
        if decoupled_center_temp is None
        else bool(decoupled_center_temp)
    )
    eff_decoupled_t_nn_min = (
        wm_cfg.get("loto_t_nn_min", None)
        if decoupled_t_nn_min is None
        else decoupled_t_nn_min
    )
    eff_t_nn_bounds = (
        (float(eff_decoupled_t_nn_min), 4.0)
        if eff_decoupled_t_nn_min is not None
        else (1.0, 4.0)
    )
    use_cosine_head = bool(wm_cfg.get("use_cosine_outcome_head", False))
    wide_delta = bool(wm_cfg.get("wide_delta_head", False))
    delta_raw_skip = bool(wm_cfg.get("delta_raw_feature_skip", False))
    outcome_zu_drop = float(wm_cfg.get("outcome_zu_dropout", 0.0))
    outcome_zu_mix = float(wm_cfg.get("outcome_zu_mixup_alpha", 0.0))
    decoupled_nonnull = bool(wm_cfg.get("decoupled_nonnull_outcome_head", False))
    nonnull_tissue_free = bool(wm_cfg.get("nonnull_head_tissue_free", False))
    nonnull_zv_drop = float(wm_cfg.get("nonnull_zv_dropout", 0.0))
    nonnull_s_drop = float(wm_cfg.get("nonnull_s_dropout", 0.0))
    nonnull_intrinsic = bool(wm_cfg.get("nonnull_intrinsic_only", False))
    mask_unseen_tissue_ego = bool(wm_cfg.get("mask_unseen_tissue_ego", False))

    for fi in range(n_obs_t):
        t_hold = t_lo + fi
        t_name = tid_to_name[t_hold]
        fold_rng = np.random.default_rng(seed + 4001 + fi)
        fold_train, fold_inner_val, fold_eval = partition_loto_fold_replay(
            pool, holdout_tissue_id=t_hold, rng=fold_rng, val_frac=val_frac
        )

        n_tr_cls = len(fold_train["cls_outcome"])
        n_tr_trans = len(fold_train["tr_outcome"])
        n_iv_cls = len(fold_inner_val["cls_outcome"])
        n_iv_trans = len(fold_inner_val["tr_outcome"])
        n_ev_cls = len(fold_eval["cls_outcome"])
        n_ev_pos = int((fold_eval["cls_outcome"] != 0).sum())

        if (
            n_tr_cls < min_fold_train_edges
            or n_tr_trans < 16
            or n_iv_cls < 2
            or n_iv_trans < 2
            or n_ev_cls < min_fold_val_edges
            or n_ev_pos < min_fold_val_pos
        ):
            reason = (
                f"sparse fold '{t_name}': n_tr_cls={n_tr_cls}, n_tr_trans={n_tr_trans}, "
                f"n_inner_val_cls={n_iv_cls}, n_eval_cls={n_ev_cls}, n_eval_pos={n_ev_pos}"
            )
            warnings.warn(f"Skipping LOTO fold: {reason}", RuntimeWarning, stacklevel=2)
            skipped_folds.append({"tissue": t_name, "reason": reason})
            continue

        fold_ens = CEFWProbabilisticEnsemble(
            ego_dim=ego_dim,
            num_members=n_members,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            num_rel_types=4,
            use_cosine_outcome_head=use_cosine_head,
            wide_delta_head=wide_delta,
            delta_raw_feature_skip=delta_raw_skip,
            outcome_zu_dropout=outcome_zu_drop,
            outcome_zu_mixup_alpha=outcome_zu_mix,
            decoupled_nonnull_outcome_head=decoupled_nonnull,
            nonnull_head_tissue_free=nonnull_tissue_free,
            nonnull_zv_dropout=nonnull_zv_drop,
            nonnull_s_dropout=nonnull_s_drop,
            nonnull_intrinsic_only=nonnull_intrinsic,
            mask_unseen_tissue_ego=mask_unseen_tissue_ego,
        )
        obs_r, obs_a = compute_train_data_support(
            fold_train,
            num_rel_types=fold_ens.num_rel_types,
            num_ancestries=fold_ens.num_ancestries,
        )
        fold_ens.set_observed_support(obs_r, obs_a)
        fold_ens.zero_unobserved_residuals()

        if use_vmap_fold:
            fold_ens = _train_loto_fold_ensemble_vmap(
                fold_ens=fold_ens,
                fold_train=fold_train,
                fold_inner_val=fold_inner_val,
                fold_cfg=fold_cfg,
                device=device,
                fold_seed=seed + 3001 + 100 * fi,
                beta_nll=beta_nll,
                obs_r=obs_r,
                obs_a=obs_a,
            )
        else:
            for mi, member in enumerate(fold_ens.members):
                trained_m, _ = _train_prob_member(
                    member,
                    fold_train,
                    fold_inner_val,
                    fold_cfg,
                    device,
                    member_seed=seed + 3001 + 100 * fi + 1009 * (mi + 1),
                    beta_nll=beta_nll,
                )
                fold_ens.members[mi] = trained_m
            fold_ens.set_observed_support(obs_r, obs_a)
            fold_ens.zero_unobserved_residuals()
            fold_ens.sync_stacked_params()

        fold_ens.eval()
        with torch.no_grad():
            xv_va = torch.from_numpy(fold_eval["cls_xv"]).to(device)
            xu_va = torch.from_numpy(fold_eval["cls_xu"]).to(device)
            rt_va = torch.from_numpy(fold_eval["cls_rel"]).to(device)
            at_va = torch.from_numpy(fold_eval["cls_anc"]).to(device)
            l_va_m = (
                fold_ens.predict_outcome_logits_members(xv_va, xu_va, rt_va, at_va, use_amp=use_amp)
                .float()
                .cpu()
                .numpy()
            )

            l_m16_m = None
            if include_masked16_diag:
                xu_m16 = fold_eval["cls_xu"].copy()
                if train_mean_16 is not None and xu_m16.shape[1] >= 16:
                    xu_m16[:, :16] = train_mean_16[None, :]
                    if eff_zero_cols:
                        xu_m16[:, eff_zero_cols] = 0.0
                l_m16_m = (
                    fold_ens.predict_outcome_logits_members(
                        xv_va, torch.from_numpy(xu_m16).to(device), rt_va, at_va, use_amp=use_amp
                    )
                    .float()
                    .cpu()
                    .numpy()
                )

        y_va = outcome_val_to_idx(fold_eval["cls_outcome"])
        oof_logits_members.append(l_va_m)
        oof_y.append(y_va)
        oof_fold_ids.append(np.full(len(y_va), fi, dtype=np.int64))
        raw_metrics = compute_3class_cal_metrics(
            ensemble_probs_from_member_logits_np(l_va_m, temp=1.0), y_va
        )
        if include_masked16_diag and l_m16_m is not None:
            oof_logits_m16_members.append(l_m16_m)
            per_tissue[t_name] = {
                "plain_raw": raw_metrics,
                "masked16_raw": compute_3class_cal_metrics(
                    ensemble_probs_from_member_logits_np(l_m16_m, temp=1.0), y_va
                ),
            }
        else:
            per_tissue[t_name] = raw_metrics

    if not oof_logits_members:
        return 1.0, {
            "T_out_loto": 1.0,
            "status": "insufficient_folds",
            "num_members": n_members,
            "loto_num_members": n_members,
            "loto_epochs": epochs,
            "beta_nll": beta_nll,
            "nll_weighting": nll_weighting,
            "class_prior_bias": class_prior_bias,
            "logit_bias": None,
            "decoupled_cal": None,
            "loto_decoupled_calibration": eff_decoupled_cal,
            "tissue_matched_neg": tissue_matched_neg,
            "zero_cols": eff_zero_cols,
            "skipped_folds": skipped_folds,
            "num_active_folds": 0,
            "pos_t_dist": pool["pos_t_dist"],
            "neg_t_dist": pool["neg_t_dist"],
            "before": {},
            "after": {},
            "per_obs_tissue": per_tissue,
            "shortcut_diag": pool["shortcut_diag"],
        }

    L_members = np.concatenate(oof_logits_members, axis=1)  # [M, N_oof, 3]
    Y_oof = np.concatenate(oof_y, axis=0)
    F_oof = np.concatenate(oof_fold_ids, axis=0) if eff_tissue_balanced else None

    decoupled_cal: Optional[Dict[str, float]] = None
    if eff_decoupled_cal:
        decoupled_cal, fit_info = fit_decoupled_loto_calibration(
            L_members,
            Y_oof,
            fold_ids=F_oof,
            brier_weight=eff_nn_brier_w if eff_nn_brier_w > 0.0 else 1.0,
            ece_weight=eff_nn_ece_w if eff_nn_ece_w > 0.0 else 0.75,
            l2_reg=eff_bias_l2,
            t_nn_bounds=eff_t_nn_bounds,
            group_dro_eta=eff_group_dro_eta,
            fold_agg=eff_decoupled_fold_agg,
            eb_shrink_b=eff_decoupled_eb_shrink,
            center_temp=eff_decoupled_center_temp,
        )
        t_opt = float(decoupled_cal["T_nn"])
        logit_bias = None
        before_metrics = compute_3class_cal_metrics(
            ensemble_probs_from_member_logits_np(L_members, temp=1.0), Y_oof
        )
        after_metrics = compute_3class_cal_metrics(
            ensemble_probs_from_member_logits_np(L_members, decoupled_cal=decoupled_cal), Y_oof
        )
    else:
        t_opt, logit_bias, fit_info = fit_ensemble_outcome_temperature(
            L_members,
            Y_oof,
            nll_weighting=nll_weighting,
            class_prior_bias=class_prior_bias,
            fold_ids=F_oof,
            bias_l2=eff_bias_l2,
            tissue_variance_shrinkage=eff_tvs,
            nonnull_brier_weight=eff_nn_brier_w,
            group_dro_eta=eff_group_dro_eta,
            nonnull_ece_weight=eff_nn_ece_w,
        )
        before_metrics = compute_3class_cal_metrics(
            ensemble_probs_from_member_logits_np(L_members, temp=1.0), Y_oof
        )
        after_metrics = compute_3class_cal_metrics(
            ensemble_probs_from_member_logits_np(L_members, temp=t_opt, logit_bias=logit_bias), Y_oof
        )

    audit: dict = {
        "T_out_loto": round(t_opt, 4),
        "num_members": n_members,
        "loto_num_members": n_members,
        "loto_epochs": epochs,
        "beta_nll": beta_nll,
        "nll_weighting": nll_weighting,
        "class_prior_bias": class_prior_bias,
        "logit_bias": [round(float(b), 4) for b in logit_bias] if logit_bias is not None else None,
        "decoupled_cal": decoupled_cal,
        "loto_decoupled_calibration": eff_decoupled_cal,
        "fit_info": fit_info,
        "tissue_matched_neg": tissue_matched_neg,
        "zero_cols": eff_zero_cols,
        "skipped_folds": skipped_folds,
        "num_active_folds": len(oof_logits_members),
        "pos_t_dist": pool["pos_t_dist"],
        "neg_t_dist": pool["neg_t_dist"],
        "before": before_metrics,
        "after": after_metrics,
        "per_obs_tissue": per_tissue,
        "shortcut_diag": pool["shortcut_diag"],
    }

    if include_masked16_diag and oof_logits_m16_members:
        L_m16_members = np.concatenate(oof_logits_m16_members, axis=1)
        if eff_decoupled_cal:
            m16_decoupled_cal, _ = fit_decoupled_loto_calibration(
                L_m16_members,
                Y_oof,
                fold_ids=F_oof,
                brier_weight=eff_nn_brier_w if eff_nn_brier_w > 0.0 else 1.0,
                ece_weight=eff_nn_ece_w if eff_nn_ece_w > 0.0 else 0.75,
                l2_reg=eff_bias_l2,
                t_nn_bounds=eff_t_nn_bounds,
                group_dro_eta=eff_group_dro_eta,
                fold_agg=eff_decoupled_fold_agg,
                eb_shrink_b=eff_decoupled_eb_shrink,
                center_temp=eff_decoupled_center_temp,
            )
            t_m16 = float(m16_decoupled_cal["T_nn"])
            m16_after = compute_3class_cal_metrics(
                ensemble_probs_from_member_logits_np(L_m16_members, decoupled_cal=m16_decoupled_cal), Y_oof
            )
        else:
            t_m16, m16_bias, _ = fit_ensemble_outcome_temperature(
                L_m16_members,
                Y_oof,
                nll_weighting=nll_weighting,
                class_prior_bias=class_prior_bias,
                fold_ids=F_oof,
                bias_l2=eff_bias_l2,
                tissue_variance_shrinkage=eff_tvs,
                nonnull_brier_weight=eff_nn_brier_w,
                group_dro_eta=eff_group_dro_eta,
                nonnull_ece_weight=eff_nn_ece_w,
            )
            m16_after = compute_3class_cal_metrics(
                ensemble_probs_from_member_logits_np(L_m16_members, temp=t_m16, logit_bias=m16_bias), Y_oof
            )
        audit["T_out_loto_masked16"] = round(t_m16, 4)
        audit["plain_before"] = before_metrics
        audit["plain_after"] = after_metrics
        audit["masked16_before"] = compute_3class_cal_metrics(
            ensemble_probs_from_member_logits_np(L_m16_members, temp=1.0), Y_oof
        )
        audit["masked16_after"] = m16_after

    return t_opt, audit
