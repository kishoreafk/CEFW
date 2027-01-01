"""Counterfactual Edge-Flip World Model (CEFW-Act) with VICReg Anti-Collapse Floor.

Predicts:
  1. Post-edit latent embedding: z_tilde' = T_psi(z_v, z_u, r, a, o_tilde)
  2. Counterfactual logit shift: delta_eta_hat = g_psi(z_tilde' - z_v, o_tilde, a)
  3. 3-way outcome distribution: p_hat(o in {-1, 0, +1} | z_v, z_u, r, a) = softmax(h_psi(...))

Also supports predicting expected effect magnitude |delta_eta_hat| cleanly via the
bilinear latent compatibility bottleneck (captures both sign via linear dot-product
and non-null existence / driver magnitude via |b| and b^2 without memorizing node IDs).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr
from torch.func import functional_call, stack_module_state, vmap

from cefw_act.data.split_verifier import verify_replay_split_data
from cefw_act.models.amp_utils import (
    PaddedSequential,
    align_dim_8,
    amp_autocast,
    create_grad_scaler,
    fp32_autocast,
)
from cefw_act.models.factorized import (
    FactorizedBilinear,
    FactorizedEmbedding,
    compute_observed_support,
    compute_train_data_support,
)


def compute_vicreg_reg(
    z: torch.Tensor,
    var_coeff: float = 1.0,
    cov_coeff: float = 0.08,
    eps: float = 1e-4,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """VICReg variance floor (std >= 1) and off-diagonal covariance decorrelation."""
    with fp32_autocast(z.device):
        z_f = z.float()
        if z_f.shape[0] < 4:
            zero = z_f.new_tensor(0.0)
            return zero, zero, zero
        z_c = z_f - z_f.mean(dim=0, keepdim=True)
        std = torch.sqrt(z_c.var(dim=0, unbiased=False) + eps)
        var_loss = F.relu(1.0 - std).mean()

        n, d = z_c.shape
        cov = (z_c.T @ z_c) / float(max(n - 1, 1))
        off_diag = cov - torch.diag(torch.diag(cov))
        cov_loss = (off_diag.pow(2).sum()) / float(d)
        return var_coeff * var_loss + cov_coeff * cov_loss, var_loss, cov_loss


def compute_infonce_loss(
    dz_pred: torch.Tensor,
    dz_true: torch.Tensor,
    temperature: float = 0.12,
) -> torch.Tensor:
    """Symmetric InfoNCE cosine loss computed in FP32 so F.normalize eps=1e-12 never underflows."""
    with fp32_autocast(dz_pred.device):
        zp_n = F.normalize(dz_pred.float(), dim=-1)
        zt_n = F.normalize(dz_true.float(), dim=-1)
        sim_mat = (zp_n @ zt_n.T) / float(temperature)
        tgt_idx = torch.arange(sim_mat.shape[0], device=sim_mat.device)
        return 0.5 * (F.cross_entropy(sim_mat, tgt_idx) + F.cross_entropy(sim_mat.T, tgt_idx))


def compute_effective_rank(z: np.ndarray) -> Tuple[float, int, float]:
    """Compute SVD entropy effective rank (Roy & Vetterli), 1% numerical rank, and mean dim std."""
    z_c = z - z.mean(axis=0, keepdims=True)
    std_mean = float(z_c.std(axis=0).mean())
    if np.allclose(z_c, 0.0):
        return 0.0, 0, std_mean
    s = np.linalg.svd(z_c, compute_uv=False)
    s_sum = s.sum()
    if s_sum <= 1e-12:
        return 0.0, 0, std_mean
    p = s / s_sum
    p = p[p > 1e-12]
    erank = float(np.exp(-np.sum(p * np.log(p))))
    num_rank = int(np.sum(s >= 0.01 * s[0]))
    return erank, num_rank, std_mean


def compute_multiclass_ece(probs: np.ndarray, y_idx: np.ndarray, n_bins: int = 10) -> float:
    """Compute top-confidence Expected Calibration Error (ECE) for multiclass predictions."""
    if len(y_idx) == 0:
        return 0.0
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_idx, dtype=np.int64)
    conf = p.max(axis=1)
    acc = (p.argmax(axis=1) == y).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (conf >= lo) & (conf <= hi if i == n_bins - 1 else conf < hi)
        if m.sum() > 0:
            ece += (m.sum() / len(y)) * abs(float(acc[m].mean()) - float(conf[m].mean()))
    return float(ece)


def _iter_epoch_batches(
    n_items: int,
    batch_size: int,
    num_steps: int,
    device: torch.device,
) -> list[torch.Tensor]:
    """Generate `num_steps` contiguous minibatches without replacement via epoch-level randperm.

    When `num_steps` requires more samples than `n_items` (e.g. when pairing a shorter index
    array with a longer one) or when a trailing slice would be too small for InfoNCE/VICReg,
    reshuffles with a fresh `torch.randperm` so every minibatch remains duplicate-free.
    """
    if n_items <= 0 or num_steps <= 0:
        return []
    eff_bs = min(batch_size, n_items)
    min_tail = min(eff_bs, 8)
    batches: list[torch.Tensor] = []
    perm = torch.randperm(n_items, device=device)
    cursor = 0
    for _ in range(num_steps):
        remaining = n_items - cursor
        if remaining < min_tail:
            perm = torch.randperm(n_items, device=device)
            cursor = 0
            remaining = n_items
        take = min(eff_bs, remaining)
        batches.append(perm[cursor : cursor + take])
        cursor += take
    return batches


def _should_accept_polish(
    vm_p: dict,
    best_acc: float,
    pre_polish_rho: float,
    pre_polish_r10: float,
    pre_polish_rmse: float,
    tol: float = 1e-6,
) -> bool:
    """Accept outcome-polish checkpoint only when outcome_acc improves without regressing rollout metrics."""
    return (
        vm_p["outcome_acc"] > best_acc
        and vm_p["spearman_rho"] >= pre_polish_rho - tol
        and vm_p["recall_at_10"] >= pre_polish_r10 - tol
        and vm_p["delta_rmse"] <= pre_polish_rmse + tol
    )


def _score_prob_member(vm: dict) -> float:
    """Checkpoint selection score for probabilistic world-model members including NLL and ECE."""
    return (
        0.7 * vm["spearman_rho"]
        + 0.6 * vm["spearman_rho_expected"]
        + 1.2 * vm["recall_at_10"]
        + 0.6 * vm["outcome_acc"]
        - 1.8 * vm["delta_rmse"]
        - 0.25 * vm.get("val_nll", 0.0)
        - 0.25 * vm.get("val_ece", 0.0)
    )


def outcome_val_to_idx(o_val: np.ndarray) -> np.ndarray:
    """Map {-1, 0, +1} -> {0, 1, 2}."""
    return o_val.astype(np.int64) + 1


def prepare_val_tensors(
    val_data: Dict[str, np.ndarray],
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Pre-upload validation NumPy arrays to target device once for reuse across evaluations."""
    return {
        "cls_xv": torch.from_numpy(val_data["cls_xv"]).to(device),
        "cls_xu": torch.from_numpy(val_data["cls_xu"]).to(device),
        "cls_rel": torch.from_numpy(val_data["cls_rel"]).to(device),
        "cls_anc": torch.from_numpy(val_data["cls_anc"]).to(device),
        "tr_xv": torch.from_numpy(val_data["tr_xv"]).to(device),
        "tr_xv_full": torch.from_numpy(val_data["tr_xv_full"]).to(device),
        "tr_xu": torch.from_numpy(val_data["tr_xu"]).to(device),
        "tr_rel": torch.from_numpy(val_data["tr_rel"]).to(device),
        "tr_anc": torch.from_numpy(val_data["tr_anc"]).to(device),
        "tr_oidx": torch.from_numpy(outcome_val_to_idx(val_data["tr_outcome"])).to(device),
        "tr_delta_eta": torch.from_numpy(val_data["tr_delta_eta"]).to(device),
    }


def masked_infonce_loss(
    dz_pred: torch.Tensor,
    dz_true: torch.Tensor,
    mask: torch.Tensor,
    temperature: float = 0.12,
    min_count: int = 8,
) -> torch.Tensor:
    """Sync-free masked symmetric InfoNCE loss gated by (nn_count >= min_count) in FP32."""
    with fp32_autocast(dz_pred.device):
        dz_p = dz_pred.float()
        dz_t = dz_true.float()
        if dz_p.shape[0] == 0:
            return dz_p.new_tensor(0.0)
        mask_b = mask.to(dtype=torch.bool)
        nn_f = mask_b.to(dtype=torch.float32)
        nn_count = nn_f.sum()

        zp_n = F.normalize(dz_p, dim=-1)
        zt_n = F.normalize(dz_t, dim=-1)
        sim_mat = (zp_n @ zt_n.T) / float(temperature)

        inv_mask = ~mask_b
        sim_row = sim_mat.masked_fill(inv_mask.unsqueeze(0), -1e9)
        row_nll = -F.log_softmax(sim_row, dim=1).diagonal()
        loss_row = (row_nll * nn_f).sum() / nn_count.clamp(min=1.0)

        sim_col = sim_mat.masked_fill(inv_mask.unsqueeze(1), -1e9)
        col_nll = -F.log_softmax(sim_col, dim=0).diagonal()
        loss_col = (col_nll * nn_f).sum() / nn_count.clamp(min=1.0)

        gate = (nn_count >= min_count).to(dtype=sim_mat.dtype)
        return 0.5 * (loss_row + loss_col) * gate


def compute_retrieval_recall_at_k(
    z_pred: np.ndarray,
    z_true: np.ndarray,
    k: int = 10,
) -> float:
    """Tie-aware cosine retrieval Recall@k (Musgrave et al. 2020)."""
    z_pred = np.asarray(z_pred, dtype=np.float64)
    z_true = np.asarray(z_true, dtype=np.float64)
    if z_pred.ndim != 2 or z_true.ndim != 2 or len(z_pred) == 0 or len(z_true) == 0:
        return 0.0
    if not (np.all(np.isfinite(z_pred)) and np.all(np.isfinite(z_true))):
        return 0.0
    zp = z_pred / np.maximum(np.linalg.norm(z_pred, axis=1, keepdims=True), 1e-8)
    zt = z_true / np.maximum(np.linalg.norm(z_true, axis=1, keepdims=True), 1e-8)
    sim = zp @ zt.T
    k_eff = min(k, sim.shape[1])
    if k_eff <= 0:
        return 0.0
    diag = np.diag(sim)[:, None]
    eps = 1e-7
    strict = (sim > diag + eps).sum(axis=1)
    ties = (np.abs(sim - diag) <= eps).sum(axis=1)
    rem = np.clip(k_eff - strict, 0, ties)
    recall_per_query = rem / np.maximum(ties, 1)
    return float(recall_per_query.mean())


class _ResidualMLPBlock(nn.Module):
    """vmap-compatible pre-norm residual MLP block for counterfactual delta regression."""

    def __init__(self, dim: int, use_silu: bool = False):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.use_silu = bool(use_silu)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(self.norm(x))
        h = F.silu(h) if self.use_silu else F.gelu(h)
        return x + self.fc2(h)


class _CosineLogitHead(nn.Module):
    """vmap-compatible L2-normalized cosine-similarity logit head (Techapanurak et al., ACCV 2020).

    Prevents feature-norm collapse and OOD logit shrinkage toward NULL on unseen tissues U_0.
    """

    def __init__(self, in_features: int, out_features: int = 3, init_scale: float = 8.0):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.weight = nn.Parameter(torch.empty(self.out_features, self.in_features))
        self.bias = nn.Parameter(torch.zeros(self.out_features))
        self.log_scale = nn.Parameter(torch.tensor(float(np.log(max(init_scale, 1e-2))), dtype=torch.float32))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with fp32_autocast(x.device):
            x_n = F.normalize(x.float(), dim=-1, eps=1e-6)
            w_n = F.normalize(self.weight.float(), dim=-1, eps=1e-6)
            scale = torch.exp(self.log_scale.float().clamp(-2.0, 3.5))
            return scale * F.linear(x_n, w_n) + self.bias.float()


def _non_null_corr_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    nn_mask: torch.Tensor,
    min_count: int = 8,
    eps: float = 1e-6,
) -> torch.Tensor:
    """vmap-compatible FP32 masked Pearson correlation loss (1 - r) gated by nn_count >= min_count."""
    with fp32_autocast(pred.device):
        p_f = pred.float()
        t_f = target.float()
        nn_f = nn_mask.to(dtype=torch.float32)
        nn_count = nn_f.sum()
        denom = nn_count.clamp(min=1.0)
        p_mean = (p_f * nn_f).sum() / denom
        t_mean = (t_f * nn_f).sum() / denom
        p_c = (p_f - p_mean) * nn_f
        t_c = (t_f - t_mean) * nn_f
        cov = (p_c * t_c).sum()
        p_var = (p_c * p_c).sum()
        t_var = (t_c * t_c).sum()
        r = (cov / torch.sqrt((p_var + eps) * (t_var + eps))).clamp(-1.0, 1.0)
        return torch.where(nn_count >= float(min_count), 1.0 - r, p_f.new_tensor(0.0))


def _vmap_cross_entropy_per_sample(
    logits: torch.Tensor,
    target: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    label_smoothing: float = 0.0,
    prior_probs: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (per_sample_loss [B], sample_denom_weight [B]) compatible with torch.func.vmap."""
    eps = float(label_smoothing)
    num_classes = logits.shape[-1]
    log_probs = F.log_softmax(logits.float(), dim=-1)
    one_hot = F.one_hot(target, num_classes=num_classes).to(dtype=log_probs.dtype)
    if eps > 0.0:
        if prior_probs is not None:
            prior = prior_probs.to(device=log_probs.device, dtype=log_probs.dtype)
            prior = prior / prior.sum().clamp(min=1e-12)
            smooth_target = (1.0 - eps) * one_hot + eps * prior.unsqueeze(0)
        else:
            smooth_target = (1.0 - eps) * one_hot + (eps / float(num_classes))
    else:
        smooth_target = one_hot
    if weight is not None:
        w = weight.to(device=log_probs.device, dtype=log_probs.dtype)
        per_sample = -(smooth_target * log_probs * w).sum(dim=-1)
        denom_w = (smooth_target * w).sum(dim=-1).clamp(min=1e-12)
        return per_sample, denom_w
    per_sample = -(smooth_target * log_probs).sum(dim=-1)
    return per_sample, torch.ones_like(per_sample)


def _vmap_cross_entropy(
    logits: torch.Tensor,
    target: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    label_smoothing: float = 0.0,
    prior_probs: Optional[torch.Tensor] = None,
    sample_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """vmap-compatible weighted cross-entropy with optional prior-preserving smoothing & per-sample weights."""
    eps = float(label_smoothing)
    if eps <= 0.0 and sample_weights is None:
        return F.cross_entropy(logits, target, weight=weight)
    per_sample, denom_w = _vmap_cross_entropy_per_sample(
        logits, target, weight=weight, label_smoothing=eps, prior_probs=prior_probs
    )
    if sample_weights is not None:
        sw = sample_weights.to(device=per_sample.device, dtype=per_sample.dtype)
        per_sample = per_sample * sw
        denom_w = denom_w * sw
        return per_sample.sum() / denom_w.sum().clamp(min=1e-12)
    if weight is not None:
        return per_sample.sum() / denom_w.sum().clamp(min=1e-12)
    return per_sample.mean()


def _compute_tissue_sample_weights(
    cls_tid: Optional[torch.Tensor],
    num_tissues: int,
) -> Optional[torch.Tensor]:
    """Compute per-sample inverse observed-tissue frequency weights normalized to mean 1.0 (strictly on G_0)."""
    if cls_tid is None or num_tissues < 2:
        return None
    t_counts = torch.bincount(cls_tid.long(), minlength=int(num_tissues)).float().clamp(min=1.0)
    w = (1.0 / t_counts)[cls_tid.long()]
    return w / w.mean().clamp(min=1e-12)


def _tissue_cal_reg_penalty(
    o_logits: torch.Tensor,
    cls_y: torch.Tensor,
    cls_tid: Optional[torch.Tensor],
    num_tissues: int,
    min_per_tissue: int = 2,
) -> torch.Tensor:
    """vmap-compatible CLOvE (Wald et al., NeurIPS 2021) per-tissue non-null mean-calibration penalty.

    Penalizes mean_t((mean_{i in t} p_nn(i) - mean_{i in t} y_nn(i))^2) across observed G_0 tissues
    using fixed-shape tensor ops (no dynamic torch.unique or .item()).
    """
    if cls_tid is None or num_tissues < 2:
        return o_logits.new_tensor(0.0)
    with fp32_autocast(o_logits.device):
        probs = F.softmax(o_logits.float(), dim=-1)
        p_nn = probs[:, 0] + probs[:, 2]
        y_nn = (cls_y != 1).to(dtype=torch.float32)
        one_hot_t = F.one_hot(cls_tid.long(), num_classes=int(num_tissues)).to(dtype=torch.float32)
        t_counts = one_hot_t.sum(dim=0)
        t_denom = t_counts.clamp(min=1.0)
        t_pnn = (one_hot_t * p_nn.unsqueeze(-1)).sum(dim=0) / t_denom
        t_ynn = (one_hot_t * y_nn.unsqueeze(-1)).sum(dim=0) / t_denom
        t_present = (t_counts >= float(min_per_tissue)).to(dtype=torch.float32)
        n_present = t_present.sum()
        cal_mse = (((t_pnn - t_ynn).pow(2)) * t_present).sum() / n_present.clamp(min=1.0)
        return torch.where(n_present >= 1.0, cal_mse, o_logits.new_tensor(0.0, dtype=torch.float32))


def _tissue_coral_penalty(
    h_penult: torch.Tensor,
    cls_tid: Optional[torch.Tensor],
    num_tissues: int,
    min_per_tissue: int = 4,
) -> torch.Tensor:
    """vmap-compatible Deep CORAL (Sun & Saenko, ECCV 2016) penultimate feature alignment across G_0 tissues."""
    if cls_tid is None or num_tissues < 2:
        return h_penult.new_tensor(0.0)
    with fp32_autocast(h_penult.device):
        h_f = h_penult.float()
        one_hot_t = F.one_hot(cls_tid.long(), num_classes=int(num_tissues)).to(dtype=torch.float32)
        t_counts = one_hot_t.sum(dim=0)  # [K]
        t_present = (t_counts >= float(min_per_tissue)).to(dtype=torch.float32)
        n_present = t_present.sum()
        t_denom = t_counts.clamp(min=1.0)
        # Per-tissue mean [K, D]
        mu_t = (one_hot_t.T @ h_f) / t_denom.unsqueeze(-1)
        grand_mu = (mu_t * t_present.unsqueeze(-1)).sum(dim=0, keepdim=True) / n_present.clamp(min=1.0)
        mean_pen = (((mu_t - grand_mu).pow(2).mean(dim=-1)) * t_present).sum() / n_present.clamp(min=1.0)
        # Per-tissue second moment & covariance [K, D, D]
        second_t = torch.einsum("bk,bd,be->kde", one_hot_t, h_f, h_f) / t_denom.view(-1, 1, 1)
        cov_t = second_t - mu_t.unsqueeze(2) * mu_t.unsqueeze(1)
        grand_cov = (cov_t * t_present.view(-1, 1, 1)).sum(dim=0, keepdim=True) / n_present.clamp(min=1.0)
        cov_pen = (((cov_t - grand_cov).pow(2).mean(dim=(-1, -2))) * t_present).sum() / n_present.clamp(min=1.0)
        return torch.where(n_present >= 2.0, mean_pen + 0.25 * cov_pen, h_f.new_tensor(0.0))


def _nonnull_tissue_moment_penalty(
    o_logits: torch.Tensor,
    cls_tid: Optional[torch.Tensor],
    num_tissues: int,
    min_per_tissue: int = 2,
    eps: float = 1e-4,
    std_weight: float = 0.5,
) -> torch.Tensor:
    """vmap-safe 1D V-REx/CORAL moment invariance on scalar non-null log-odds across G_0 tissues.

    Penalizes var_across_tissues(mean_t) + std_weight * var_across_tissues(std_t) where
    logit_nn = logsumexp(l_0, l_2) - l_1, using fixed-shape masked sums (no .item() or torch.unique).
    """
    if cls_tid is None or num_tissues < 2:
        return o_logits.new_tensor(0.0)
    with fp32_autocast(o_logits.device):
        o_f = o_logits.float()
        logit_nn = torch.logaddexp(o_f[:, 0], o_f[:, 2]) - o_f[:, 1]
        one_hot_t = F.one_hot(cls_tid.long(), num_classes=int(num_tissues)).to(dtype=torch.float32)  # [B, K]
        t_counts = one_hot_t.sum(dim=0)  # [K]
        t_denom = t_counts.clamp(min=1.0)
        t_present = (t_counts >= float(min_per_tissue)).to(dtype=torch.float32)  # [K]
        n_present = t_present.sum()
        n_denom = n_present.clamp(min=1.0)
        mean_t = (one_hot_t * logit_nn.unsqueeze(-1)).sum(dim=0) / t_denom  # [K]
        centered = logit_nn.unsqueeze(-1) - mean_t.unsqueeze(0)  # [B, K]
        var_t = (one_hot_t * centered.pow(2)).sum(dim=0) / t_denom  # [K]
        std_t = torch.sqrt(var_t.clamp(min=0.0) + float(eps))  # [K]
        grand_mean = (mean_t * t_present).sum() / n_denom
        var_mean_t = (((mean_t - grand_mean).pow(2)) * t_present).sum() / n_denom
        grand_std = (std_t * t_present).sum() / n_denom
        var_std_t = (((std_t - grand_std).pow(2)) * t_present).sum() / n_denom
        pen = var_mean_t + float(std_weight) * var_std_t
        return torch.where(n_present >= 2.0, pen, o_f.new_tensor(0.0))


def _nonnull_logit_l2_penalty(o_logits: torch.Tensor, centered: bool = False) -> torch.Tensor:
    """vmap-safe FP32 L2 regularization on non-null log-odds logit_nn = logaddexp(o_0, o_2) - o_1.

    When centered=True, penalizes variance (logit_nn - logit_nn.mean())^2 so logit spread is
    regularized without biasing the batch mean away from the empirical non-null prior.
    """
    with fp32_autocast(o_logits.device):
        o_f = o_logits.float()
        logit_nn = torch.logaddexp(o_f[:, 0], o_f[:, 2]) - o_f[:, 1]
        if centered:
            return (logit_nn - logit_nn.mean()).pow(2).mean()
        return logit_nn.pow(2).mean()


def _decoupled_cal_probs_torch(
    o_logits: torch.Tensor,
    decoupled_cal: Dict[str, float],
) -> torch.Tensor:
    """Apply factorized (T_nn, b_nn, T_sign[, mu_nn]) calibration to 3-class logits [..., 3] -> valid simplex probs."""
    t_nn = max(float(decoupled_cal.get("T_nn", 1.0)), 1e-4)
    b_nn = float(decoupled_cal.get("b_nn", 0.0))
    t_sign = max(float(decoupled_cal.get("T_sign", 1.0)), 1e-4)
    mu_nn = decoupled_cal.get("mu_nn", None)
    with fp32_autocast(o_logits.device):
        l_f = o_logits.float()
        l_nn = torch.logaddexp(l_f[..., 0], l_f[..., 2]) - l_f[..., 1]
        l_sign = l_f[..., 2] - l_f[..., 0]
        if mu_nn is not None:
            mu_val = float(mu_nn)
            l_cal = mu_val + (l_nn - mu_val) / t_nn + b_nn
        else:
            l_cal = (l_nn + b_nn) / t_nn
        p_nn = torch.sigmoid(l_cal)
        p_pos = torch.sigmoid(l_sign / t_sign)
        return torch.stack([p_nn * (1.0 - p_pos), 1.0 - p_nn, p_nn * p_pos], dim=-1)


def _fit_convex_stacking_weights(
    member_preds: np.ndarray,
    targets: np.ndarray,
    mask: Optional[np.ndarray] = None,
    ridge: float = 1e-4,
) -> np.ndarray:
    """Breiman (1996) simplex-constrained NNLS convex stacking weights strictly on out-of-sample val_data."""
    from scipy.optimize import minimize

    P = np.asarray(member_preds, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64).ravel()
    M = int(P.shape[0])
    if M <= 1:
        return np.ones(max(M, 1), dtype=np.float64)
    if mask is not None:
        m_arr = np.asarray(mask, dtype=bool).ravel()
        if int(m_arr.sum()) >= 2:
            P = P[:, m_arr]
            y = y[m_arr]
    n_pts = max(int(y.shape[0]), 1)
    unif = np.full(M, 1.0 / float(M), dtype=np.float64)
    eff_ridge = max(float(ridge), 0.0)

    def _obj(w: np.ndarray) -> float:
        r = w @ P - y
        return float(np.dot(r, r) / n_pts + eff_ridge * np.sum((w - unif) ** 2))

    def _jac(w: np.ndarray) -> np.ndarray:
        r = w @ P - y
        return (2.0 / n_pts) * (P @ r) + 2.0 * eff_ridge * (w - unif)

    res = minimize(
        _obj,
        x0=unif,
        jac=_jac,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * M,
        constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0), "jac": lambda w: np.ones(M)},
        options={"ftol": 1e-10, "maxiter": 200},
    )
    if not res.success or not np.all(np.isfinite(res.x)):
        return unif
    w_opt = np.maximum(res.x, 0.0)
    w_sum = float(w_opt.sum())
    return (w_opt / w_sum) if w_sum > 1e-12 else unif


def _vrex_outcome_penalty(
    per_sample_loss: torch.Tensor,
    sample_weights: torch.Tensor,
    cls_tid: Optional[torch.Tensor],
    num_tissues: int,
    min_per_tissue: int = 2,
) -> torch.Tensor:
    """vmap-compatible V-REx (Krueger et al., ICML 2021) variance penalty across observed G_0 tissues.

    Computes Var_t(L_ce(t)) across tissues present with >= min_per_tissue samples in the batch
    using fixed-shape tensor ops (no dynamic torch.unique or .item()).
    """
    if cls_tid is None or num_tissues < 2:
        return per_sample_loss.new_tensor(0.0)
    with fp32_autocast(per_sample_loss.device):
        losses_f = per_sample_loss.float()
        sw_f = sample_weights.float()
        one_hot_t = F.one_hot(cls_tid.long(), num_classes=int(num_tissues)).to(dtype=torch.float32)  # [B, K]
        t_counts = one_hot_t.sum(dim=0)  # [K]
        t_w_sum = (one_hot_t * sw_f.unsqueeze(-1)).sum(dim=0).clamp(min=1e-12)  # [K]
        t_loss_sum = (one_hot_t * losses_f.unsqueeze(-1)).sum(dim=0)  # [K]
        t_means = t_loss_sum / t_w_sum
        t_present = (t_counts >= float(min_per_tissue)).to(dtype=torch.float32)
        n_present = t_present.sum()
        grand_mean = (t_means * t_present).sum() / n_present.clamp(min=1.0)
        t_var = (((t_means - grand_mean).pow(2)) * t_present).sum() / n_present.clamp(min=1.0)
        return torch.where(n_present >= 2.0, t_var, losses_f.new_tensor(0.0))


def _encode_tissue_ids(
    train_data: Dict[str, np.ndarray],
    device: torch.device,
) -> Tuple[Optional[torch.Tensor], int]:
    """Map optional train_data['cls_src'] observed tissue IDs to contiguous [0..K-1] indices."""
    cls_src = train_data.get("cls_src")
    if cls_src is None or len(cls_src) == 0:
        return None, 0
    uniq_t, inv_t = np.unique(np.asarray(cls_src, dtype=np.int64), return_inverse=True)
    if len(uniq_t) < 2:
        return None, len(uniq_t)
    return torch.from_numpy(inv_t.astype(np.int64)).to(device), int(len(uniq_t))


def _apply_tissue_context_dropout(
    xu: torch.Tensor,
    dropout_rate: float,
    training: bool = True,
) -> torch.Tensor:
    """Domain-generalization tissue-context feature dropout toward batch mean (strictly inside G_0 batch)."""
    p = float(dropout_rate)
    if (not training) or p <= 0.0 or xu.shape[0] < 2:
        return xu
    p_clamped = min(max(p, 0.0), 0.9)
    xu_mean = xu.mean(dim=0, keepdim=True)
    mask = (torch.rand_like(xu) < p_clamped).to(dtype=xu.dtype)
    return xu * (1.0 - mask) + xu_mean * mask


def _perturb_outcome_zu(
    z_u: torch.Tensor,
    zu_dropout: float = 0.0,
    zu_mixup_alpha: float = 0.0,
    training: bool = True,
) -> torch.Tensor:
    """vmap-safe tissue-embedding dropout & inter-tissue manifold mixup strictly inside outcome_head.

    Applied ONLY to the z_u tensor entering outcome_head during training (never to delta_head
    or during eval), preventing outcome_head from memorizing individual G_0 tissue embeddings.
    """
    p_drop = float(zu_dropout)
    alpha = float(zu_mixup_alpha)
    if (not training) or (p_drop <= 0.0 and alpha <= 0.0):
        return z_u
    z_out = z_u
    if alpha > 0.0 and z_out.shape[0] >= 2:
        b = z_out.shape[0]
        # argsort(rand) is 100% compatible with torch.func.vmap(..., randomness="different")
        perm = torch.argsort(torch.rand(b, device=z_out.device))
        u = torch.rand(b, 1, device=z_out.device, dtype=z_out.dtype)
        # Concentration in [0.5, 1.0] controlled by alpha (mirrors max(Beta(a,a), 1-Beta(a,a)))
        lam = 1.0 - 0.5 * u.pow(1.0 / max(alpha, 1e-3))
        z_out = lam * z_out + (1.0 - lam) * z_out[perm]
    if p_drop > 0.0:
        z_out = F.dropout(z_out, p=min(max(p_drop, 0.0), 0.9), training=True)
    return z_out


def _fit_ridge_affine_delta_calibration(
    mu_nn: np.ndarray,
    y_nn: np.ndarray,
    ridge_a: float = 1e-2,
    ridge_b: float = 1e-2,
    scale_bounds: Tuple[float, float] = (0.75, 1.60),
    bias_bound: float = 0.25,
) -> Tuple[float, float]:
    """Closed-form ridge-regularized affine calibration (a * mu + b) shrunk toward (a=1, b=0).

    Strictly fit on out-of-sample val_data non-null transitions only.
    Returns (1.0, 0.0) if calibration does not strictly improve validation RMSE.
    """
    mu = np.asarray(mu_nn, dtype=np.float64).ravel()
    y = np.asarray(y_nn, dtype=np.float64).ravel()
    if len(mu) < 2 or not (np.all(np.isfinite(mu)) and np.all(np.isfinite(y))):
        return 1.0, 0.0
    r = y - mu
    ra = max(float(ridge_a), 1e-6)
    rb = max(float(ridge_b), 1e-6)
    h00 = float(np.mean(mu * mu)) + ra
    h01 = float(np.mean(mu))
    h11 = 1.0 + rb
    g0 = float(np.mean(mu * r))
    g1 = float(np.mean(r))
    det = h00 * h11 - h01 * h01
    if abs(det) <= 1e-12:
        return 1.0, 0.0
    da = (h11 * g0 - h01 * g1) / det
    db = (-h01 * g0 + h00 * g1) / det
    cand_a = float(np.clip(1.0 + da, float(scale_bounds[0]), float(scale_bounds[1])))
    cand_b = float(np.clip(db, -float(bias_bound), float(bias_bound)))
    rmse_before = float(np.sqrt(np.mean((mu - y) ** 2)))
    rmse_after = float(np.sqrt(np.mean((cand_a * mu + cand_b - y) ** 2)))
    if rmse_after < rmse_before - 1e-5:
        return cand_a, cand_b
    return 1.0, 0.0


def _non_null_delta_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    nn_mask: torch.Tensor,
) -> torch.Tensor:
    """vmap-compatible non-null-focused MSE + Huber (SmoothL1) + Pearson correlation delta regression loss."""
    with fp32_autocast(pred.device):
        p_f = pred.float()
        t_f = target.float()
        nn_f = nn_mask.to(dtype=torch.float32)
        denom = nn_f.sum().clamp(min=1.0)
        sq_err = (p_f - t_f).pow(2)
        huber_err = F.smooth_l1_loss(p_f, t_f, beta=0.1, reduction="none")
        loss_mse_nn = (sq_err * nn_f).sum() / denom
        loss_huber_nn = (huber_err * nn_f).sum() / denom
        loss_corr_nn = _non_null_corr_loss(p_f, t_f, nn_mask)
        return 0.55 * loss_mse_nn + 0.30 * loss_huber_nn + 0.15 * loss_corr_nn


def _resolve_logit_bias(
    logit_bias: Optional[torch.Tensor | Sequence[float]],
    outcome_logit_bias: Optional[Sequence[float] | torch.Tensor],
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> Optional[torch.Tensor]:
    eff = outcome_logit_bias if outcome_logit_bias is not None else logit_bias
    if eff is None:
        return None
    if isinstance(eff, torch.Tensor):
        return eff.to(device=device, dtype=dtype)
    return torch.as_tensor(eff, device=device, dtype=dtype)


def _mask_tissue_ego_tail(
    x_u: torch.Tensor,
    feat_dim: Optional[int],
    mask_unseen_tissue_ego: bool,
) -> torch.Tensor:
    """Zero out graph-neighbor summary tail x_u[..., feat_dim:] on tissue nodes for outcome prediction.

    vmap-safe (pure out-of-place slice + cat). Preserves intrinsic tissue features x_u[..., :feat_dim].
    """
    if (not mask_unseen_tissue_ego) or feat_dim is None or feat_dim >= x_u.shape[-1]:
        return x_u
    return torch.cat(
        [x_u[..., :feat_dim], torch.zeros_like(x_u[..., feat_dim:])],
        dim=-1,
    )


class CEFWWorldModel(nn.Module):
    """Edit-anchored counterfactual edge-flip world model with bilinear compatibility head."""

    def __init__(
        self,
        ego_dim: int,
        embed_dim: int = 64,
        hidden_dim: int = 128,
        num_rel_types: int = 3,
        num_ancestries: int = 2,
        dropout: float = 0.25,
        use_cosine_outcome_head: bool = False,
        wide_delta_head: bool = False,
        delta_raw_feature_skip: bool = False,
        outcome_zu_dropout: float = 0.0,
        outcome_zu_mixup_alpha: float = 0.0,
        decoupled_nonnull_outcome_head: bool = False,
        nonnull_head_tissue_free: bool = False,
        nonnull_zv_dropout: float = 0.0,
        nonnull_s_dropout: float = 0.0,
        nonnull_intrinsic_only: bool = False,
        feat_dim: Optional[int] = None,
        mask_unseen_tissue_ego: bool = False,
    ):
        super().__init__()
        self.ego_dim = ego_dim
        self.embed_dim = embed_dim
        self.num_rel_types = num_rel_types
        self.num_ancestries = num_ancestries
        self.use_cosine_outcome_head = bool(use_cosine_outcome_head)
        self.wide_delta_head = bool(wide_delta_head)
        self.delta_raw_feature_skip = bool(delta_raw_feature_skip)
        self.outcome_zu_dropout = float(outcome_zu_dropout)
        self.outcome_zu_mixup_alpha = float(outcome_zu_mixup_alpha)
        self.decoupled_nonnull_outcome_head = bool(decoupled_nonnull_outcome_head)
        self.nonnull_head_tissue_free = bool(nonnull_head_tissue_free)
        self.nonnull_zv_dropout = max(0.0, min(0.95, float(nonnull_zv_dropout)))
        self.nonnull_s_dropout = max(0.0, min(0.95, float(nonnull_s_dropout)))
        self.nonnull_intrinsic_only = bool(nonnull_intrinsic_only)
        self.mask_unseen_tissue_ego = bool(mask_unseen_tissue_ego)
        inferred_feat_dim = (
            int(feat_dim)
            if feat_dim is not None
            else (int(ego_dim) - int(num_rel_types) * 2 * 5 - 8) // 2
        )
        self.feat_dim: Optional[int] = (
            inferred_feat_dim if 1 <= inferred_feat_dim <= int(ego_dim) else None
        )
        self.use_intrinsic_nonnull = bool(
            self.decoupled_nonnull_outcome_head
            and self.nonnull_intrinsic_only
            and self.feat_dim is not None
        )
        self.intrinsic_dim: int = max(8, embed_dim // 2)

        # 2-hop ego encoder E_phi (low dropout preserves crisp single-edge delta_z!)
        enc_drop = 0.05
        self.encoder = PaddedSequential(
            ego_dim,
            nn.Linear(align_dim_8(ego_dim), hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(enc_drop),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(enc_drop),
            nn.Linear(hidden_dim, embed_dim),
        )
        # Factorized shared-base + zero-initialized residual embeddings for edge relation & ancestry
        self.rel_emb = FactorizedEmbedding(num_rel_types, 16)
        self.anc_emb = FactorizedEmbedding(num_ancestries, 8)
        self.out_emb = nn.Embedding(3, 16)

        # Low-rank bilinear compatibility module (captures both sign and |M| magnitude cleanly)
        bil_rank = 16
        self.bil_v = nn.Linear(embed_dim, bil_rank, bias=False)
        self.bil_u = nn.Linear(embed_dim, bil_rank, bias=False)
        self.bil_mat = FactorizedBilinear(num_rel_types, num_ancestries, rank=bil_rank, init_std=0.15)
        self.compat_v = nn.Sequential(nn.Dropout(dropout), nn.Linear(embed_dim, 16))
        self.compat_u = nn.Sequential(nn.Dropout(dropout), nn.Linear(embed_dim, 16))

        cls_in = bil_rank * 2 + 3 + 16 + 8 + embed_dim
        cls_in_pad = align_dim_8(cls_in)
        if self.decoupled_nonnull_outcome_head:
            if self.use_intrinsic_nonnull:
                assert self.feat_dim is not None
                intr_hid = max(8, hidden_dim // 2)
                intr_dim = self.intrinsic_dim
                self.intrinsic_encoder: Optional[PaddedSequential] = PaddedSequential(
                    self.feat_dim,
                    nn.LayerNorm(self.feat_dim),
                    nn.Linear(align_dim_8(self.feat_dim), intr_hid),
                    nn.LayerNorm(intr_hid),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(intr_hid, intr_dim),
                    nn.LayerNorm(intr_dim),
                    pad_at_index=1,
                )
                # Mask-invariant & held-out-tissue-invariant Non-Null Head:
                # consumes ONLY intrinsic features [intr_v, intr_u_reg, intr_v * intr_u_reg, r_e, a_e]
                nn_in = intr_dim * 3 + 16 + 8
                self.nonnull_s_norm: Optional[nn.Module] = None
            elif self.nonnull_head_tissue_free:
                self.intrinsic_encoder = None
                # Strictly tissue-free Non-Null Head: takes ONLY [z_v, r_e, a_e] (zero dependence on z_u / s_feats)
                nn_in = embed_dim + 16 + 8
                self.nonnull_s_norm = None
            else:
                self.intrinsic_encoder = None
                # Tissue-invariant Non-Null Head: takes ONLY [z_v, r_e, a_e, LayerNorm(s_feats)] (NO b_prod / |b_prod|)
                nn_in = embed_dim + 16 + 8 + 3
                self.nonnull_s_norm = nn.LayerNorm(3)
            nn_in_pad = align_dim_8(nn_in)
            self.nonnull_head: Optional[PaddedSequential] = PaddedSequential(
                nn_in,
                nn.LayerNorm(nn_in),
                nn.Dropout(dropout),
                nn.Linear(nn_in_pad, hidden_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, 1),
                pad_at_index=2,
            )
            # Sign Head: takes full [b_prod, |b_prod|, s_feats, r_e, a_e, z_v] -> scalar logit_sign
            self.sign_head: Optional[PaddedSequential] = PaddedSequential(
                cls_in,
                nn.LayerNorm(cls_in),
                nn.Dropout(dropout),
                nn.Linear(cls_in_pad, hidden_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, 1),
                pad_at_index=2,
            )
            self.outcome_head: Optional[PaddedSequential] = None
        else:
            outcome_proj: nn.Module = (
                _CosineLogitHead(hidden_dim // 2, 3, init_scale=8.0)
                if self.use_cosine_outcome_head
                else nn.Linear(hidden_dim // 2, 3)
            )
            self.outcome_head = PaddedSequential(
                cls_in,
                nn.LayerNorm(cls_in),
                nn.Dropout(dropout),
                nn.Linear(cls_in_pad, hidden_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                outcome_proj,
                pad_at_index=2,
            )
            self.intrinsic_encoder = None
            self.nonnull_s_norm = None
            self.nonnull_head = None
            self.sign_head = None

        # Transition predictor T_psi(z_v, z_u, r, a, o_tilde, compat_feats) -> z_tilde'
        trans_in = embed_dim * 2 + 16 + 8 + 16 + 3
        self.transition = PaddedSequential(
            trans_in,
            nn.Linear(align_dim_8(trans_in), hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
        )
        # Logit-shift decoder g_psi(z_v, z_tilde' - z_v, r_emb, o_emb, anc_emb, compat_feats) -> delta_eta_hat
        delta_in = embed_dim * 2 + 16 + 16 + 8 + 3
        if self.wide_delta_head:
            delta_w = align_dim_8(hidden_dim * 2)
            self.delta_head = PaddedSequential(
                delta_in,
                nn.Linear(align_dim_8(delta_in), delta_w),
                nn.LayerNorm(delta_w),
                nn.SiLU(),
                _ResidualMLPBlock(delta_w, use_silu=True),
                _ResidualMLPBlock(delta_w, use_silu=True),
                nn.LayerNorm(delta_w),
                nn.Linear(delta_w, 1),
            )
        else:
            delta_w = hidden_dim
            self.delta_head = PaddedSequential(
                delta_in,
                nn.Linear(align_dim_8(delta_in), hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                _ResidualMLPBlock(hidden_dim),
                nn.Linear(hidden_dim, 1),
            )
        if self.delta_raw_feature_skip:
            raw_skip_in = ego_dim * 2 + 3
            self.delta_raw_skip = PaddedSequential(
                raw_skip_in,
                nn.LayerNorm(raw_skip_in),
                nn.Linear(align_dim_8(raw_skip_in), delta_w),
                nn.LayerNorm(delta_w),
                nn.SiLU(),
                nn.Linear(delta_w, delta_w),
                pad_at_index=1,
            )
            self.delta_raw_skip_scale = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
        else:
            self.delta_raw_skip = None
            self.delta_raw_skip_scale = None

    def set_observed_support(
        self,
        observed_rels: Optional[Sequence[bool] | np.ndarray | torch.Tensor] = None,
        observed_ancestries: Optional[Sequence[bool] | np.ndarray | torch.Tensor] = None,
    ) -> None:
        if observed_rels is not None:
            self.rel_emb.set_observed_mask(observed_rels)
        if observed_ancestries is not None:
            self.anc_emb.set_observed_mask(observed_ancestries)
        self.bil_mat.set_observed_support(observed_rels, observed_ancestries)

    @torch.no_grad()
    def zero_unobserved_residuals(self) -> None:
        self.rel_emb.zero_unobserved_residuals()
        self.anc_emb.zero_unobserved_residuals()
        self.bil_mat.zero_unobserved_residuals()

    def encode(self, ego_x: torch.Tensor) -> torch.Tensor:
        return self.encoder(ego_x)

    def _compat_features(
        self,
        z_v: torch.Tensor,
        z_u: torch.Tensor,
        rel_type: torch.Tensor,
        ancestry: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute low-rank signed bilinear compatibility & magnitude features."""
        with fp32_autocast(z_v.device):
            zv_f = z_v.float()
            zu_f = z_u.float()
            bv = self.bil_v(zv_f)
            bu = self.bil_u(zu_f)
            b_prod = bv * bu  # [B, bil_rank]
            cv = self.compat_v(zv_f)
            cu = self.compat_u(zu_f)
            M = self.bil_mat(rel_type, ancestry).float()  # [B, 16, 16]
            s_val = torch.bmm(torch.bmm(cv.unsqueeze(1), M), cu.unsqueeze(-1)).squeeze(-1)  # [B, 1]
            s_sq = s_val.clamp(-5.0, 5.0).pow(2)
            s_feats = torch.cat([s_val, s_val.abs(), s_sq], dim=-1)  # [B, 3]
            return b_prod, s_feats

    def _compute_decoupled_outcome_logits(
        self,
        z_v: torch.Tensor,
        r_e: torch.Tensor,
        a_e: torch.Tensor,
        b_prod: torch.Tensor,
        s_feats: torch.Tensor,
        return_hidden: bool = False,
        x_v: Optional[torch.Tensor] = None,
        x_u: Optional[torch.Tensor] = None,
        z_u: Optional[torch.Tensor] = None,
        eff_zu_drop: float = 0.0,
        eff_zu_mix: float = 0.0,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Factorized tissue-invariant non-null + sign recombination into 3-class log-probs [neg, null, pos]."""
        assert self.nonnull_head is not None and self.sign_head is not None
        if self.use_intrinsic_nonnull and self.intrinsic_encoder is not None and self.feat_dim is not None:
            if x_v is not None and x_u is not None:
                intr_v = self.intrinsic_encoder(x_v[..., : self.feat_dim])
                intr_u = self.intrinsic_encoder(x_u[..., : self.feat_dim])
            else:
                intr_v = z_v[..., : self.intrinsic_dim]
                intr_u = (z_u if z_u is not None else z_v)[..., : self.intrinsic_dim]
            intr_v_nn = (
                F.dropout(intr_v, p=self.nonnull_zv_dropout, training=self.training)
                if self.nonnull_zv_dropout > 0.0
                else intr_v
            )
            intr_u_reg = _perturb_outcome_zu(intr_u, eff_zu_drop, eff_zu_mix, training=self.training)
            nn_feat = torch.cat([intr_v_nn, intr_u_reg, intr_v_nn * intr_u_reg, r_e, a_e], dim=-1)
        else:
            zv_nn = (
                F.dropout(z_v, p=self.nonnull_zv_dropout, training=self.training)
                if self.nonnull_zv_dropout > 0.0
                else z_v
            )
            if self.nonnull_head_tissue_free:
                nn_feat = torch.cat([zv_nn, r_e, a_e], dim=-1)
            else:
                assert self.nonnull_s_norm is not None
                s_norm = self.nonnull_s_norm(s_feats.to(z_v.dtype))
                if self.nonnull_s_dropout > 0.0 and self.training:
                    s_norm = F.dropout(s_norm, p=self.nonnull_s_dropout, training=True)
                nn_feat = torch.cat([zv_nn, r_e, a_e, s_norm], dim=-1)
        logit_nn = self.nonnull_head(nn_feat).squeeze(-1)

        sign_feat = torch.cat([b_prod, b_prod.abs(), s_feats, r_e, a_e, z_v], dim=-1)
        h_penult: Optional[torch.Tensor] = None
        if return_hidden:
            h = sign_feat
            n_layers = len(self.sign_head)
            for idx, module in enumerate(self.sign_head):
                if idx == self.sign_head.pad_at_index:
                    h = self.sign_head._pad_input(h)
                if idx == n_layers - 1:
                    h_penult = h
                    logit_sign = module(h_penult).squeeze(-1)
                    break
                h = module(h)
            else:
                logit_sign = h.squeeze(-1)
        else:
            logit_sign = self.sign_head(sign_feat).squeeze(-1)

        with fp32_autocast(z_v.device):
            l_nn = logit_nn.float()
            l_sgn = logit_sign.float()
            log_p_nn = F.logsigmoid(l_nn)
            log_p_null = F.logsigmoid(-l_nn)
            log_p_pos_given_nn = F.logsigmoid(l_sgn)
            log_p_neg_given_nn = F.logsigmoid(-l_sgn)
            logits = torch.stack(
                [
                    log_p_nn + log_p_neg_given_nn,
                    log_p_null,
                    log_p_nn + log_p_pos_given_nn,
                ],
                dim=-1,
            )
        return logits, h_penult

    def _prepare_outcome_xu(self, x_u: torch.Tensor) -> torch.Tensor:
        return _mask_tissue_ego_tail(x_u, self.feat_dim, self.mask_unseen_tissue_ego)

    def predict_outcome_logits_with_hidden(
        self,
        z_v: torch.Tensor,
        z_u: torch.Tensor,
        rel_type: torch.Tensor,
        ancestry: torch.Tensor,
        compat_feats: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        zu_dropout: Optional[float] = None,
        zu_mixup_alpha: Optional[float] = None,
        x_v: Optional[torch.Tensor] = None,
        x_u: Optional[torch.Tensor] = None,
        xu_already_masked: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (outcome_logits [B, 3], penultimate_hidden [B, hidden_dim//2])."""
        if self.mask_unseen_tissue_ego and x_u is not None and not xu_already_masked:
            xu_eff = self._prepare_outcome_xu(x_u)
            z_u = self.encode(xu_eff)
            x_u = xu_eff
            compat_feats = None
        r_e = self.rel_emb(rel_type)
        a_e = self.anc_emb(ancestry)
        eff_drop = self.outcome_zu_dropout if zu_dropout is None else float(zu_dropout)
        eff_mix = self.outcome_zu_mixup_alpha if zu_mixup_alpha is None else float(zu_mixup_alpha)
        if compat_feats is None:
            z_u_eff = _perturb_outcome_zu(z_u, eff_drop, eff_mix, training=self.training)
            b_prod, s_feats = self._compat_features(z_v, z_u_eff, rel_type, ancestry)
        else:
            b_prod, s_feats = compat_feats
        if self.decoupled_nonnull_outcome_head:
            logits, h_penult = self._compute_decoupled_outcome_logits(
                z_v, r_e, a_e, b_prod, s_feats, return_hidden=True,
                x_v=x_v, x_u=x_u, z_u=z_u, eff_zu_drop=eff_drop, eff_zu_mix=eff_mix,
            )
            assert h_penult is not None
            return logits, h_penult
        assert self.outcome_head is not None
        feat = torch.cat([b_prod, b_prod.abs(), s_feats, r_e, a_e, z_v], dim=-1)
        h = feat
        n_layers = len(self.outcome_head)
        for idx, module in enumerate(self.outcome_head):
            if idx == self.outcome_head.pad_at_index:
                h = self.outcome_head._pad_input(h)
            if idx == n_layers - 1:
                h_penult = h
                logits = module(h_penult)
                return logits, h_penult
            h = module(h)
        return h, h

    def predict_outcome_logits(
        self,
        z_v: torch.Tensor,
        z_u: torch.Tensor,
        rel_type: torch.Tensor,
        ancestry: torch.Tensor,
        compat_feats: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        zu_dropout: Optional[float] = None,
        zu_mixup_alpha: Optional[float] = None,
        x_v: Optional[torch.Tensor] = None,
        x_u: Optional[torch.Tensor] = None,
        xu_already_masked: bool = False,
    ) -> torch.Tensor:
        if self.mask_unseen_tissue_ego and x_u is not None and not xu_already_masked:
            xu_eff = self._prepare_outcome_xu(x_u)
            z_u = self.encode(xu_eff)
            x_u = xu_eff
            compat_feats = None
        r_e = self.rel_emb(rel_type)
        a_e = self.anc_emb(ancestry)
        eff_drop = self.outcome_zu_dropout if zu_dropout is None else float(zu_dropout)
        eff_mix = self.outcome_zu_mixup_alpha if zu_mixup_alpha is None else float(zu_mixup_alpha)
        if compat_feats is None:
            z_u_eff = _perturb_outcome_zu(z_u, eff_drop, eff_mix, training=self.training)
            b_prod, s_feats = self._compat_features(z_v, z_u_eff, rel_type, ancestry)
        else:
            b_prod, s_feats = compat_feats
        if self.decoupled_nonnull_outcome_head:
            logits, _ = self._compute_decoupled_outcome_logits(
                z_v, r_e, a_e, b_prod, s_feats, return_hidden=False,
                x_v=x_v, x_u=x_u, z_u=z_u, eff_zu_drop=eff_drop, eff_zu_mix=eff_mix,
            )
            return logits
        assert self.outcome_head is not None
        # Include z_v for SAS/gene bias while avoiding full pairwise (z_v, z_u) ID memorization
        feat = torch.cat([b_prod, b_prod.abs(), s_feats, r_e, a_e, z_v], dim=-1)
        return self.outcome_head(feat)

    def _eval_delta_head(
        self,
        delta_inp: torch.Tensor,
        x_v: Optional[torch.Tensor] = None,
        x_u: Optional[torch.Tensor] = None,
        s_feats: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if (
            not self.delta_raw_feature_skip
            or self.delta_raw_skip is None
            or self.delta_raw_skip_scale is None
            or x_v is None
            or x_u is None
            or s_feats is None
        ):
            return self.delta_head(delta_inp)
        h = self.delta_head[0](self.delta_head._pad_input(delta_inp))
        raw_res = self.delta_raw_skip(torch.cat([x_v, x_u, s_feats], dim=-1))
        h = h + self.delta_raw_skip_scale * raw_res
        for idx in range(1, len(self.delta_head)):
            h = self.delta_head[idx](h)
        return h

    def rollout(
        self,
        z_v: torch.Tensor,
        z_u: torch.Tensor,
        rel_type: torch.Tensor,
        ancestry: torch.Tensor,
        outcome_idx: torch.Tensor,
        s_feats: Optional[torch.Tensor] = None,
        r_e: Optional[torch.Tensor] = None,
        a_e: Optional[torch.Tensor] = None,
        x_v: Optional[torch.Tensor] = None,
        x_u: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict post-edit embedding z_tilde' and logit shift delta_eta_hat."""
        if r_e is None:
            r_e = self.rel_emb(rel_type)
        if a_e is None:
            a_e = self.anc_emb(ancestry)
        o_e = self.out_emb(outcome_idx)
        if s_feats is None:
            _, s_feats = self._compat_features(z_v, z_u, rel_type, ancestry)
        dz = self.transition(torch.cat([z_v, z_u, r_e, a_e, o_e, s_feats], dim=-1))
        non_null_mask = (outcome_idx != 1).float().unsqueeze(-1)
        dz = dz * non_null_mask
        z_prime = z_v + dz
        delta_inp = torch.cat([z_v, dz, r_e, o_e, a_e, s_feats], dim=-1)
        delta_eta = self._eval_delta_head(delta_inp, x_v=x_v, x_u=x_u, s_feats=s_feats).squeeze(-1) * non_null_mask.squeeze(-1)
        return z_prime, delta_eta


def train_cefw_world_model(
    model: CEFWWorldModel,
    train_data: Dict[str, np.ndarray],
    val_data: Dict[str, np.ndarray],
    cfg: dict,
    device: torch.device,
    observed_rels: Optional[Sequence[bool] | np.ndarray] = None,
    observed_ancestries: Optional[Sequence[bool] | np.ndarray] = None,
    cal_data: Optional[Dict[str, np.ndarray]] = None,
    *,
    train_genes: Optional[np.ndarray] = None,
    val_genes: Optional[np.ndarray] = None,
    forbidden_genes: Optional[np.ndarray] = None,
) -> Tuple[CEFWWorldModel, dict]:
    """Train CEFWWorldModel offline on exact masked-edge replay tuples from frozen base scorer."""
    verify_replay_split_data(
        train_data,
        val_data,
        train_genes=train_genes,
        val_genes=val_genes,
        forbidden_genes=forbidden_genes,
        context="train_cefw_world_model",
    )
    if cal_data is not None:
        from cefw_act.data.splits import assert_disjoint_replay_splits
        assert_disjoint_replay_splits(train=train_data, val_select=val_data, val_cal=cal_data)
    model = model.to(device)
    obs_r, obs_a = compute_train_data_support(
        train_data, model.num_rel_types, model.num_ancestries, observed_rels, observed_ancestries
    )
    model.set_observed_support(obs_r, obs_a)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.get("lr", 0.0025)),
        weight_decay=float(cfg.get("weight_decay", 0.001)),
    )
    epochs = int(cfg.get("epochs", 100))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-4)
    bs = int(cfg.get("batch_size", 256))
    lambda_delta = float(cfg.get("lambda_delta", 3.0))
    lambda_ce = float(cfg.get("lambda_ce", 1.5))
    lambda_var = float(cfg.get("lambda_var", 0.25))
    outcome_label_smoothing = float(cfg.get("outcome_label_smoothing", 0.0))
    tissue_context_dropout = float(cfg.get("tissue_context_dropout", 0.0))
    outcome_zu_dropout = float(cfg.get("outcome_zu_dropout", model.outcome_zu_dropout))
    outcome_zu_mixup_alpha = float(cfg.get("outcome_zu_mixup_alpha", model.outcome_zu_mixup_alpha))
    vrex_outcome_weight = float(cfg.get("vrex_outcome_weight", 0.0))
    tissue_balanced_outcome_ce = bool(cfg.get("tissue_balanced_outcome_ce", False))
    tissue_cal_reg_weight = float(cfg.get("tissue_cal_reg_weight", 0.0))
    tissue_coral_weight = float(cfg.get("tissue_coral_weight", 0.0))
    nonnull_tissue_moment_weight = float(cfg.get("nonnull_tissue_moment_weight", 0.0))
    nonnull_tissue_std_weight = float(cfg.get("nonnull_tissue_std_weight", 0.5))
    nonnull_logit_l2 = float(cfg.get("nonnull_logit_l2", 0.0))
    nonnull_logit_l2_centered = bool(cfg.get("nonnull_logit_l2_centered", False))
    outcome_unweighted_ce = bool(cfg.get("outcome_unweighted_ce", False))
    var_c = float(cfg.get("vicreg_var_coeff", 1.0))
    cov_c = float(cfg.get("vicreg_cov_coeff", 0.08))
    use_amp = bool(cfg.get("use_amp", True))
    scaler = create_grad_scaler(device, use_amp=use_amp)

    cls_xv = torch.from_numpy(train_data["cls_xv"]).to(device)
    cls_xu = torch.from_numpy(train_data["cls_xu"]).to(device)
    cls_rel = torch.from_numpy(train_data["cls_rel"]).to(device)
    cls_anc = torch.from_numpy(train_data["cls_anc"]).to(device)
    cls_y = torch.from_numpy(outcome_val_to_idx(train_data["cls_outcome"])).to(device)
    need_tids = (
        vrex_outcome_weight > 0.0
        or tissue_balanced_outcome_ce
        or tissue_cal_reg_weight > 0.0
        or tissue_coral_weight > 0.0
        or (nonnull_tissue_moment_weight > 0.0 and model.decoupled_nonnull_outcome_head)
    )
    cls_tid, num_tissues = _encode_tissue_ids(train_data, device) if need_tids else (None, 0)
    cls_tissue_w = _compute_tissue_sample_weights(cls_tid, num_tissues) if tissue_balanced_outcome_ce else None

    tr_xv = torch.from_numpy(train_data["tr_xv"]).to(device)
    tr_xv_full = torch.from_numpy(train_data["tr_xv_full"]).to(device)
    tr_xu = torch.from_numpy(train_data["tr_xu"]).to(device)
    tr_rel = torch.from_numpy(train_data["tr_rel"]).to(device)
    tr_anc = torch.from_numpy(train_data["tr_anc"]).to(device)
    tr_oidx = torch.from_numpy(outcome_val_to_idx(train_data["tr_outcome"])).to(device)
    tr_delta = torch.from_numpy(train_data["tr_delta_eta"]).to(device)

    counts = torch.bincount(cls_y, minlength=3).float().clamp(min=1.0)
    ce_weights = (
        torch.ones(3, device=device, dtype=torch.float32)
        if outcome_unweighted_ce
        else (counts.sum() / (3.0 * counts)).to(device)
    )
    prior_probs = (counts / counts.sum().clamp(min=1.0)).to(device)

    n_cls = cls_xv.shape[0]
    n_tr = tr_xv.shape[0]
    steps_per_ep = max(1, (max(n_cls, n_tr) + bs - 1) // bs)

    val_tensors = prepare_val_tensors(val_data, device)

    best_score = -1e9
    best_state = None
    best_train_stats = {}
    best_val_metrics = {}

    for ep in range(epochs):
        model.train()
        ep_mse = torch.zeros((), device=device, dtype=torch.float32)
        ep_ce = torch.zeros((), device=device, dtype=torch.float32)
        ep_vic = torch.zeros((), device=device, dtype=torch.float32)
        cls_batches = _iter_epoch_batches(n_cls, bs, steps_per_ep, device)
        tr_batches = _iter_epoch_batches(n_tr, bs, steps_per_ep, device)
        for ic, it in zip(cls_batches, tr_batches):
            opt.zero_grad()

            nc = ic.shape[0]
            nt = it.shape[0]
            with amp_autocast(device, use_amp=use_amp):
                cls_xu_in = _apply_tissue_context_dropout(
                    model._prepare_outcome_xu(cls_xu[ic]), tissue_context_dropout, training=True
                )
                z_all = model.encode(torch.cat([cls_xv[ic], cls_xu_in, tr_xv[it], tr_xu[it], tr_xv_full[it]], dim=0))
                zc_v, zc_u, zt_v, zt_u, zt_full = torch.split(z_all, [nc, nc, nt, nt, nt], dim=0)
                if tissue_coral_weight > 0.0 and cls_tid is not None and num_tissues >= 2:
                    o_logits, h_penult = model.predict_outcome_logits_with_hidden(
                        zc_v, zc_u, cls_rel[ic], cls_anc[ic],
                        zu_dropout=outcome_zu_dropout, zu_mixup_alpha=outcome_zu_mixup_alpha,
                        x_v=cls_xv[ic], x_u=cls_xu_in, xu_already_masked=True,
                    )
                else:
                    o_logits = model.predict_outcome_logits(
                        zc_v, zc_u, cls_rel[ic], cls_anc[ic],
                        zu_dropout=outcome_zu_dropout, zu_mixup_alpha=outcome_zu_mixup_alpha,
                        x_v=cls_xv[ic], x_u=cls_xu_in, xu_already_masked=True,
                    )
                    h_penult = None
                sw_b = cls_tissue_w[ic] if cls_tissue_w is not None else None
                loss_ce = _vmap_cross_entropy(
                    o_logits,
                    cls_y[ic],
                    weight=ce_weights,
                    label_smoothing=outcome_label_smoothing,
                    prior_probs=prior_probs,
                    sample_weights=sw_b,
                )
                if vrex_outcome_weight > 0.0 and cls_tid is not None and num_tissues >= 2:
                    ps_ce, ps_w = _vmap_cross_entropy_per_sample(
                        o_logits,
                        cls_y[ic],
                        weight=ce_weights,
                        label_smoothing=outcome_label_smoothing,
                        prior_probs=prior_probs,
                    )
                    loss_ce = loss_ce + vrex_outcome_weight * _vrex_outcome_penalty(
                        ps_ce, ps_w, cls_tid[ic], num_tissues
                    )
                if tissue_cal_reg_weight > 0.0 and cls_tid is not None and num_tissues >= 2:
                    loss_ce = loss_ce + tissue_cal_reg_weight * _tissue_cal_reg_penalty(
                        o_logits, cls_y[ic], cls_tid[ic], num_tissues
                    )
                if tissue_coral_weight > 0.0 and h_penult is not None and cls_tid is not None and num_tissues >= 2:
                    loss_ce = loss_ce + tissue_coral_weight * _tissue_coral_penalty(
                        h_penult, cls_tid[ic], num_tissues
                    )
                if (
                    model.decoupled_nonnull_outcome_head
                    and nonnull_tissue_moment_weight > 0.0
                    and cls_tid is not None
                    and num_tissues >= 2
                ):
                    loss_ce = loss_ce + nonnull_tissue_moment_weight * _nonnull_tissue_moment_penalty(
                        o_logits, cls_tid[ic], num_tissues, std_weight=nonnull_tissue_std_weight
                    )
                if nonnull_logit_l2 > 0.0:
                    loss_ce = loss_ce + nonnull_logit_l2 * _nonnull_logit_l2_penalty(
                        o_logits, centered=nonnull_logit_l2_centered
                    )

                z_prime, delta_hat = model.rollout(
                    zt_v, zt_u, tr_rel[it], tr_anc[it], tr_oidx[it],
                    x_v=tr_xv[it], x_u=tr_xu[it],
                )
                nn_b = (tr_oidx[it] != 1)
                loss_mse = _non_null_delta_loss(delta_hat, tr_delta[it], nn_b)
                # Edit-anchored delta latent supervision (detached target + InfoNCE prevents shrinkage collapse!)
                dz_true = (zt_full - zt_v).detach()
                dz_pred = z_prime - zt_v
                loss_lat = F.mse_loss(dz_pred, dz_true)

                loss_nce = masked_infonce_loss(dz_pred, dz_true, nn_b, temperature=0.12, min_count=8)

                z_pool = torch.cat([zc_v, zc_u, zt_v], dim=0)
                loss_vic, _, _ = compute_vicreg_reg(z_pool, var_coeff=var_c, cov_coeff=cov_c)

                loss = lambda_delta * loss_mse + 0.35 * loss_lat + 1.05 * loss_nce + lambda_ce * loss_ce + lambda_var * loss_vic
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            model.zero_unobserved_residuals()

            ep_mse += loss_mse.detach().float()
            ep_ce += loss_ce.detach().float()
            ep_vic += loss_vic.detach().float()

        scheduler.step()
        if (ep + 1) % 10 == 0 or ep == epochs - 1:
            vm = evaluate_cefw_world_model(model, val_data, device, use_amp=use_amp, val_tensors=val_tensors)
            score = (
                1.1 * vm["spearman_rho"]
                + 0.8 * vm["spearman_rho_expected"]
                + 1.0 * vm["recall_at_10"]
                + 0.7 * vm["outcome_acc"]
                - 0.5 * vm["delta_rmse"]
            )
            if score > best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_train_stats = {
                    "epoch": ep + 1,
                    "train_mse": round(float(ep_mse.item()) / steps_per_ep, 4),
                    "train_ce": round(float(ep_ce.item()) / steps_per_ep, 4),
                    "train_vicreg": round(float(ep_vic.item()) / steps_per_ep, 4),
                }
                best_val_metrics = dict(vm)

    if best_state is not None:
        model.load_state_dict(best_state)

    # Decoupled outcome-head polish (only outcome-exclusive params trainable -> zero drift on rollout/transition/delta_head!)
    best_acc = float(best_val_metrics.get("outcome_acc", 0.0))
    base_val_rho = float(best_val_metrics.get("spearman_rho", 0.0))
    base_val_r10 = float(best_val_metrics.get("recall_at_10", 0.0))
    base_val_rmse = float(best_val_metrics.get("delta_rmse", 1e9))
    best_out_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.eval()
    cls_xu_pol = model._prepare_outcome_xu(cls_xu)
    with torch.no_grad(), amp_autocast(device, use_amp=use_amp):
        zv_tr_all, zu_tr_all = model.encode(torch.cat([cls_xv, cls_xu_pol], dim=0)).chunk(2, dim=0)
    zv_tr_all = zv_tr_all.float()
    zu_tr_all = zu_tr_all.float()
    if model.decoupled_nonnull_outcome_head:
        assert model.nonnull_head is not None and model.sign_head is not None
        head_params = (
            list(model.bil_v.parameters())
            + list(model.bil_u.parameters())
            + (list(model.intrinsic_encoder.parameters()) if model.intrinsic_encoder is not None else [])
            + (list(model.nonnull_s_norm.parameters()) if model.nonnull_s_norm is not None else [])
            + list(model.nonnull_head.parameters())
            + list(model.sign_head.parameters())
        )
    else:
        assert model.outcome_head is not None
        head_params = (
            list(model.bil_v.parameters())
            + list(model.bil_u.parameters())
            + list(model.outcome_head.parameters())
        )
    orig_requires_grad = {name: p.requires_grad for name, p in model.named_parameters()}
    for p in model.parameters():
        p.requires_grad_(False)
    for p in head_params:
        p.requires_grad_(True)
    polish_epochs = int(cfg.get("polish_epochs", 40))
    polish_steps = max(1, n_cls // bs)
    opt_h = torch.optim.AdamW(head_params, lr=0.002, weight_decay=0.002)
    polish_scaler = create_grad_scaler(device, use_amp=use_amp)
    try:
        for p_ep in range(polish_epochs):
            model.train()
            for ic in _iter_epoch_batches(n_cls, bs, polish_steps, device):
                opt_h.zero_grad()
                with amp_autocast(device, use_amp=use_amp):
                    if tissue_coral_weight > 0.0 and cls_tid is not None and num_tissues >= 2:
                        o_l, h_p_pol = model.predict_outcome_logits_with_hidden(
                            zv_tr_all[ic], zu_tr_all[ic], cls_rel[ic], cls_anc[ic],
                            zu_dropout=outcome_zu_dropout, zu_mixup_alpha=outcome_zu_mixup_alpha,
                            x_v=cls_xv[ic], x_u=cls_xu_pol[ic], xu_already_masked=True,
                        )
                    else:
                        o_l = model.predict_outcome_logits(
                            zv_tr_all[ic], zu_tr_all[ic], cls_rel[ic], cls_anc[ic],
                            zu_dropout=outcome_zu_dropout, zu_mixup_alpha=outcome_zu_mixup_alpha,
                            x_v=cls_xv[ic], x_u=cls_xu_pol[ic], xu_already_masked=True,
                        )
                        h_p_pol = None
                    sw_pol = cls_tissue_w[ic] if cls_tissue_w is not None else None
                    l_ce = _vmap_cross_entropy(
                        o_l,
                        cls_y[ic],
                        weight=ce_weights,
                        label_smoothing=outcome_label_smoothing,
                        prior_probs=prior_probs,
                        sample_weights=sw_pol,
                    )
                    if tissue_cal_reg_weight > 0.0 and cls_tid is not None and num_tissues >= 2:
                        l_ce = l_ce + tissue_cal_reg_weight * _tissue_cal_reg_penalty(
                            o_l, cls_y[ic], cls_tid[ic], num_tissues
                        )
                    if tissue_coral_weight > 0.0 and h_p_pol is not None and cls_tid is not None and num_tissues >= 2:
                        l_ce = l_ce + tissue_coral_weight * _tissue_coral_penalty(
                            h_p_pol, cls_tid[ic], num_tissues
                        )
                    if (
                        model.decoupled_nonnull_outcome_head
                        and nonnull_tissue_moment_weight > 0.0
                        and cls_tid is not None
                        and num_tissues >= 2
                    ):
                        l_ce = l_ce + nonnull_tissue_moment_weight * _nonnull_tissue_moment_penalty(
                            o_l, cls_tid[ic], num_tissues, std_weight=nonnull_tissue_std_weight
                        )
                    if nonnull_logit_l2 > 0.0:
                        l_ce = l_ce + nonnull_logit_l2 * _nonnull_logit_l2_penalty(
                            o_l, centered=nonnull_logit_l2_centered
                        )
                if polish_scaler is not None:
                    polish_scaler.scale(l_ce).backward()
                    polish_scaler.unscale_(opt_h)
                    polish_scaler.step(opt_h)
                    polish_scaler.update()
                else:
                    l_ce.backward()
                    opt_h.step()
            if (p_ep + 1) % 10 == 0:
                vm_p = evaluate_cefw_world_model(model, val_data, device, use_amp=use_amp, val_tensors=val_tensors)
                # Only keep polish if outcome improves with zero regression on rho, R@10, and delta_rmse!
                if _should_accept_polish(vm_p, best_acc, base_val_rho, base_val_r10, base_val_rmse):
                    best_acc = vm_p["outcome_acc"]
                    best_out_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    best_val_metrics.update(vm_p)
    finally:
        for name, p in model.named_parameters():
            p.requires_grad_(orig_requires_grad[name])
    model.load_state_dict(best_out_state)
    model.eval()

    if cal_data is not None:
        cal_metrics = evaluate_cefw_world_model(model, cal_data, device, use_amp=use_amp)
        final_logs = {**best_train_stats, **cal_metrics, "eval_split": "cal_data"}
    else:
        final_logs = {**best_train_stats, **best_val_metrics, "eval_split": "val_data"}
    return model, final_logs


@torch.no_grad()
def fit_world_model_outcome_temperature(
    model: CEFWWorldModel,
    val_data: Dict[str, np.ndarray],
    device: torch.device,
    use_amp: bool = True,
    t_bounds: Tuple[float, float] = (0.25, 10.0),
) -> Tuple[float, dict]:
    """Fit post-hoc outcome-head temperature scaling T_out strictly on validation replay data.

    Implements single-parameter temperature scaling (Guo et al., ICML 2017) minimizing
    3-class negative log-likelihood on `val_data['cls_*']` (never touches cal/cand/U_0).
    """
    from scipy.optimize import minimize_scalar

    model.eval()
    n_cls = int(len(val_data.get("cls_outcome", [])))
    if n_cls == 0:
        return 1.0, {
            "outcome_temp": 1.0,
            "val_nll_raw": 0.0,
            "val_nll_cal": 0.0,
            "val_ece_raw": 0.0,
            "val_ece_cal": 0.0,
        }

    vt = prepare_val_tensors(val_data, device)
    xv = vt["cls_xv"]
    xu = vt["cls_xu"]
    rel = vt["cls_rel"]
    anc = vt["cls_anc"]
    y_idx = torch.from_numpy(outcome_val_to_idx(val_data["cls_outcome"])).to(device)

    with amp_autocast(device, use_amp=use_amp):
        z_both = model.encode(torch.cat([xv, xu], dim=0))
        z_v, z_u = z_both.chunk(2, dim=0)
        o_logits = model.predict_outcome_logits(z_v, z_u, rel, anc, x_v=xv, x_u=xu)
    o_logits_f = o_logits.float()

    nll_raw = float(F.cross_entropy(o_logits_f, y_idx).item())
    probs_raw = F.softmax(o_logits_f, dim=-1).cpu().numpy()
    y_np = y_idx.cpu().numpy()
    ece_raw = compute_multiclass_ece(probs_raw, y_np)

    def _nll_at_temp(temp: float) -> float:
        t_safe = max(float(temp), 1e-4)
        return float(F.cross_entropy(o_logits_f / t_safe, y_idx).item())

    res = minimize_scalar(
        _nll_at_temp,
        bounds=(float(t_bounds[0]), float(t_bounds[1])),
        method="bounded",
    )
    t_opt = float(np.clip(res.x, t_bounds[0], t_bounds[1])) if np.isfinite(res.x) else 1.0
    nll_cal = _nll_at_temp(t_opt)
    if nll_cal > nll_raw:
        t_opt = 1.0
        nll_cal = nll_raw
    probs_cal = F.softmax(o_logits_f / t_opt, dim=-1).cpu().numpy()
    ece_cal = compute_multiclass_ece(probs_cal, y_np)

    # Also compute calibrated outcome-blind expected shift correlation on val_data['tr_*']
    rho_exp_cal = 0.0
    n_tr = int(len(val_data.get("tr_delta_eta", [])))
    if n_tr > 0:
        txv = vt["tr_xv"]
        txu = vt["tr_xu"]
        trel = vt["tr_rel"]
        tanc = vt["tr_anc"]
        toid = vt["tr_oidx"]
        with amp_autocast(device, use_amp=use_amp):
            zt_both = model.encode(torch.cat([txv, txu], dim=0))
            zt_v, zt_u = zt_both.chunk(2, dim=0)
            b_prod_t, s_feats_t = model._compat_features(zt_v, zt_u, trel, tanc)
            val_o_logits = model.predict_outcome_logits(
                zt_v, zt_u, trel, tanc, compat_feats=(b_prod_t, s_feats_t), x_v=txv, x_u=txu
            )
            ok_02 = torch.cat([torch.zeros_like(toid), torch.full_like(toid, 2)], dim=0)
            _, d_02 = model.rollout(
                torch.cat([zt_v, zt_v], dim=0),
                torch.cat([zt_u, zt_u], dim=0),
                torch.cat([trel, trel], dim=0),
                torch.cat([tanc, tanc], dim=0),
                ok_02,
                s_feats=torch.cat([s_feats_t, s_feats_t], dim=0),
                x_v=torch.cat([txv, txv], dim=0),
                x_u=torch.cat([txu, txu], dim=0),
            )
        val_o_probs_cal = F.softmax(val_o_logits.float() / t_opt, dim=-1)
        d_0, d_2 = d_02.float().chunk(2, dim=0)
        ed_np = (val_o_probs_cal[:, 0] * d_0 + val_o_probs_cal[:, 2] * d_2).cpu().numpy()
        tdelta_true = val_data["tr_delta_eta"]
        if np.std(ed_np) > 1e-8 and np.std(tdelta_true) > 1e-8:
            rho_val = float(spearmanr(ed_np, tdelta_true).statistic)
            rho_exp_cal = 0.0 if np.isnan(rho_val) else rho_val

    return t_opt, {
        "outcome_temp": round(t_opt, 4),
        "val_nll_raw": round(nll_raw, 4),
        "val_nll_cal": round(nll_cal, 4),
        "val_ece_raw": round(ece_raw, 4),
        "val_ece_cal": round(ece_cal, 4),
        "spearman_rho_expected_cal": round(rho_exp_cal, 4),
    }


@torch.no_grad()
def evaluate_cefw_world_model(
    model: CEFWWorldModel,
    val_data: Dict[str, np.ndarray],
    device: torch.device,
    use_amp: bool = True,
    val_tensors: Optional[Dict[str, torch.Tensor]] = None,
) -> dict:
    """Evaluate non-trivial delta-state Recall@10, state Recall@10, eRank, outcome acc, and rho."""
    model.eval()
    vt = val_tensors if val_tensors is not None else prepare_val_tensors(val_data, device)
    xv = vt["cls_xv"]
    xu = vt["cls_xu"]
    rel = vt["cls_rel"]
    anc = vt["cls_anc"]
    y_cls = val_data["cls_outcome"]

    txv = vt["tr_xv"]
    txv_full = vt["tr_xv_full"]
    txu = vt["tr_xu"]
    trel = vt["tr_rel"]
    tanc = vt["tr_anc"]
    toid = vt["tr_oidx"]
    tdelta_true = val_data["tr_delta_eta"]

    n_c = xv.shape[0]
    n_t = txv.shape[0]
    with amp_autocast(device, use_amp=use_amp):
        xu_cls = model._prepare_outcome_xu(xu)
        z_all = model.encode(torch.cat([xv, xu_cls, txv, txv_full, txu], dim=0))
        z_v, z_u, zt_v, zt_full, zt_u = torch.split(z_all, [n_c, n_c, n_t, n_t, n_t], dim=0)
        o_logits = model.predict_outcome_logits(z_v, z_u, rel, anc, x_v=xv, x_u=xu_cls, xu_already_masked=True)
        b_prod_t, s_feats_t = model._compat_features(zt_v, zt_u, trel, tanc)
        z_prime, delta_hat = model.rollout(
            zt_v, zt_u, trel, tanc, toid, s_feats=s_feats_t, x_v=txv, x_u=txu
        )

        val_o_logits = model.predict_outcome_logits(
            zt_v, zt_u, trel, tanc, compat_feats=(b_prod_t, s_feats_t), x_v=txv, x_u=txu
        )
        ok_02 = torch.cat([
            torch.zeros_like(toid),
            torch.full_like(toid, 2),
        ], dim=0)
        _, d_02 = model.rollout(
            torch.cat([zt_v, zt_v], dim=0),
            torch.cat([zt_u, zt_u], dim=0),
            torch.cat([trel, trel], dim=0),
            torch.cat([tanc, tanc], dim=0),
            ok_02,
            s_feats=torch.cat([s_feats_t, s_feats_t], dim=0),
            x_v=torch.cat([txv, txv], dim=0),
            x_u=torch.cat([txu, txu], dim=0),
        )
    o_probs = F.softmax(o_logits.float(), dim=-1).cpu().numpy()
    o_pred = o_probs.argmax(axis=1) - 1
    acc = float((o_pred == y_cls).mean())

    dh_np = delta_hat.float().cpu().numpy()
    rho = float(spearmanr(dh_np, tdelta_true).statistic) if np.std(dh_np) > 1e-8 and np.std(tdelta_true) > 1e-8 else 0.0
    if np.isnan(rho):
        rho = 0.0
    delta_rmse = float(np.sqrt(np.mean((dh_np - tdelta_true) ** 2)))
    delta_true_std = float(np.std(tdelta_true))
    delta_nrmse = float(delta_rmse / max(delta_true_std, 1e-8))
    delta_res_std = float(np.std(tdelta_true - dh_np))

    # Non-trivial edit-anchored DELTA retrieval Recall@10 (removes node-identity shortcut!)
    nn_mask = val_data["tr_outcome"] != 0
    dz_pred_np = (z_prime.float() - zt_v.float()).cpu().numpy()[nn_mask][:300]
    dz_true_np = (zt_full.float() - zt_v.float()).cpu().numpy()[nn_mask][:300]
    delta_r10 = compute_retrieval_recall_at_k(dz_pred_np, dz_true_np, k=10)
    # Also log full-state Recall@10 for transparency
    state_r10 = compute_retrieval_recall_at_k(
        z_prime.float().cpu().numpy()[nn_mask][:300],
        zt_full.float().cpu().numpy()[nn_mask][:300],
        k=10,
    )

    z_eval = np.concatenate([z_v.float().cpu().numpy(), z_u.float().cpu().numpy()], axis=0)
    erank, num_rank, std_mean = compute_effective_rank(z_eval)

    # Outcome-blind expected shift correlation (crucial for real acquisition efficiency!)
    val_o_probs = F.softmax(val_o_logits.float(), dim=-1)
    d_0, d_2 = d_02.float().chunk(2, dim=0)
    exp_delta = val_o_probs[:, 0] * d_0 + val_o_probs[:, 2] * d_2
    ed_np = exp_delta.cpu().numpy()
    rho_exp = float(spearmanr(ed_np, tdelta_true).statistic) if np.std(ed_np) > 1e-8 and np.std(tdelta_true) > 1e-8 else 0.0
    if np.isnan(rho_exp):
        rho_exp = 0.0

    # Diagnostic decomposition: non-null AUC vs conditional sign AUC
    from sklearn.metrics import roc_auc_score
    nn_y = (y_cls != 0).astype(np.int64)
    p_nn = o_probs[:, 0] + o_probs[:, 2]
    try:
        nonnull_auc = float(roc_auc_score(nn_y, p_nn))
    except Exception:
        nonnull_auc = 0.5
    nn_idx_c = np.where(y_cls != 0)[0]
    try:
        s_y = (y_cls[nn_idx_c] == 1).astype(np.int64)
        p_pos_cond = o_probs[nn_idx_c, 2] / np.maximum(o_probs[nn_idx_c, 0] + o_probs[nn_idx_c, 2], 1e-8)
        sign_auc = float(roc_auc_score(s_y, p_pos_cond))
    except Exception:
        sign_auc = 0.5

    return {
        "outcome_acc": round(acc, 4),
        "nonnull_auc": round(nonnull_auc, 4),
        "sign_auc": round(sign_auc, 4),
        "spearman_rho": round(rho, 4),
        "spearman_rho_expected": round(rho_exp, 4),
        "delta_rmse": round(delta_rmse, 4),
        "delta_true_std": round(delta_true_std, 4),
        "delta_nrmse": round(delta_nrmse, 4),
        "delta_res_std": round(delta_res_std, 4),
        "recall_at_10": round(delta_r10, 4),
        "state_recall_at_10": round(state_r10, 4),
        "effective_rank": round(erank, 2),
        "numerical_rank": num_rank,
        "embed_std_mean": round(std_mean, 4),
    }


def beta_nll_loss(
    mu: torch.Tensor,
    logvar: torch.Tensor,
    target: torch.Tensor,
    beta: float = 0.5,
    mask: Optional[torch.Tensor] = None,
    min_count: int = 0,
) -> torch.Tensor:
    """Seitzer et al. (2022) beta-NLL heteroscedastic Gaussian loss (avoids variance gaming)."""
    with fp32_autocast(mu.device):
        mu_f = mu.float()
        logvar_f = logvar.float()
        target_f = target.float()
        var = torch.exp(logvar_f).clamp(min=1e-4, max=25.0)
        nll = 0.5 * ((target_f - mu_f).pow(2) / var + torch.log(var))
        elem = var.detach().pow(beta) * nll if beta > 0.0 else nll
        if mask is None:
            return elem.mean()
        m_f = mask.float()
        cnt = m_f.sum()
        loss_raw = (elem * m_f).sum() / cnt.clamp(min=1.0)
        if min_count > 0:
            return torch.where(cnt >= float(min_count), loss_raw, mu_f.new_tensor(0.0))
        return loss_raw


def _masked_infonce_loss(
    dz_pred: torch.Tensor,
    dz_true: torch.Tensor,
    nn_mask: torch.Tensor,
    min_count: int = 8,
    temp: float = 0.12,
) -> torch.Tensor:
    """Fixed-shape masked symmetric InfoNCE loss compatible with torch.func.vmap in FP32."""
    with fp32_autocast(dz_pred.device):
        dz_p = dz_pred.float()
        dz_t = dz_true.float()
        nn_f = nn_mask.float()
        nn_cnt = nn_f.sum()
        zp_n = F.normalize(dz_p, dim=-1)
        zt_n = F.normalize(dz_t, dim=-1)
        sim_mat = (zp_n @ zt_n.T) / float(temp)
        col_valid = nn_mask.unsqueeze(0)
        sim_row = sim_mat.masked_fill(~col_valid, -1e9)
        sim_col = sim_mat.T.masked_fill(~col_valid, -1e9)
        denom = nn_cnt.clamp(min=1.0)
        nce_row = -(F.log_softmax(sim_row, dim=-1).diagonal() * nn_f).sum() / denom
        nce_col = -(F.log_softmax(sim_col, dim=-1).diagonal() * nn_f).sum() / denom
        loss_raw = 0.5 * (nce_row + nce_col)
        return torch.where(nn_cnt >= float(min_count), loss_raw, dz_p.new_tensor(0.0))


def _clip_stacked_grad_norm_(
    params: Dict[str, torch.Tensor],
    max_norm: float,
    num_models: int,
) -> None:
    """Clip gradient L2 norm independently per stacked model along dim 0."""
    first_p = next(iter(params.values()))
    sq_norms = torch.zeros(num_models, device=first_p.device, dtype=torch.float32)
    for p in params.values():
        if p.grad is not None:
            sq_norms = sq_norms + p.grad.detach().reshape(num_models, -1).pow(2).sum(dim=1)
    norms = torch.sqrt(sq_norms)
    clip_coef = (float(max_norm) / (norms + 1e-6)).clamp(max=1.0)
    for p in params.values():
        if p.grad is not None:
            view_shape = (num_models,) + (1,) * (p.grad.ndim - 1)
            p.grad.mul_(clip_coef.view(view_shape))


class CEFWProbabilisticMember(CEFWWorldModel):
    """Single heteroscedastic CEFW world-model member predicting (z_prime, mu, logvar)."""

    def __init__(
        self,
        ego_dim: int,
        embed_dim: int = 64,
        hidden_dim: int = 128,
        num_rel_types: int = 4,
        num_ancestries: int = 2,
        dropout: float = 0.25,
        use_cosine_outcome_head: bool = False,
        wide_delta_head: bool = False,
        delta_raw_feature_skip: bool = False,
        outcome_zu_dropout: float = 0.0,
        outcome_zu_mixup_alpha: float = 0.0,
        decoupled_nonnull_outcome_head: bool = False,
        nonnull_head_tissue_free: bool = False,
        nonnull_zv_dropout: float = 0.0,
        nonnull_s_dropout: float = 0.0,
        nonnull_intrinsic_only: bool = False,
        feat_dim: Optional[int] = None,
        mask_unseen_tissue_ego: bool = False,
    ):
        super().__init__(
            ego_dim=ego_dim,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            num_rel_types=num_rel_types,
            num_ancestries=num_ancestries,
            dropout=dropout,
            use_cosine_outcome_head=use_cosine_outcome_head,
            wide_delta_head=wide_delta_head,
            delta_raw_feature_skip=delta_raw_feature_skip,
            outcome_zu_dropout=outcome_zu_dropout,
            outcome_zu_mixup_alpha=outcome_zu_mixup_alpha,
            decoupled_nonnull_outcome_head=decoupled_nonnull_outcome_head,
            nonnull_head_tissue_free=nonnull_head_tissue_free,
            nonnull_zv_dropout=nonnull_zv_dropout,
            nonnull_s_dropout=nonnull_s_dropout,
            nonnull_intrinsic_only=nonnull_intrinsic_only,
            feat_dim=feat_dim,
            mask_unseen_tissue_ego=mask_unseen_tissue_ego,
        )
        # Replace scalar delta_head output with (mu, logvar) head (identical LayerNorm + residual MLP structure)
        delta_in = embed_dim * 2 + 16 + 16 + 8 + 3
        if self.wide_delta_head:
            delta_w = align_dim_8(hidden_dim * 2)
            self.delta_head = PaddedSequential(
                delta_in,
                nn.Linear(align_dim_8(delta_in), delta_w),
                nn.LayerNorm(delta_w),
                nn.SiLU(),
                _ResidualMLPBlock(delta_w, use_silu=True),
                _ResidualMLPBlock(delta_w, use_silu=True),
                nn.LayerNorm(delta_w),
                nn.Linear(delta_w, 2),
            )
        else:
            self.delta_head = PaddedSequential(
                delta_in,
                nn.Linear(align_dim_8(delta_in), hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                _ResidualMLPBlock(hidden_dim),
                nn.Linear(hidden_dim, 2),
            )
        # Initialize logvar bias near log(0.25^2) ~ -2.77 for gentle early training
        nn.init.zeros_(self.delta_head[-1].weight[1])
        self.delta_head[-1].bias.data[1] = -2.5

    def rollout_dist(
        self,
        z_v: torch.Tensor,
        z_u: torch.Tensor,
        rel_type: torch.Tensor,
        ancestry: torch.Tensor,
        outcome_idx: torch.Tensor,
        s_feats: Optional[torch.Tensor] = None,
        r_e: Optional[torch.Tensor] = None,
        a_e: Optional[torch.Tensor] = None,
        x_v: Optional[torch.Tensor] = None,
        x_u: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if r_e is None:
            r_e = self.rel_emb(rel_type)
        if a_e is None:
            a_e = self.anc_emb(ancestry)
        o_e = self.out_emb(outcome_idx)
        if s_feats is None:
            _, s_feats = self._compat_features(z_v, z_u, rel_type, ancestry)
        dz = self.transition(torch.cat([z_v, z_u, r_e, a_e, o_e, s_feats], dim=-1))
        non_null_mask = (outcome_idx != 1).float().unsqueeze(-1)
        dz = dz * non_null_mask
        z_prime = z_v + dz
        delta_inp = torch.cat([z_v, dz, r_e, o_e, a_e, s_feats], dim=-1)
        out = self._eval_delta_head(delta_inp, x_v=x_v, x_u=x_u, s_feats=s_feats)
        mu = out[:, 0] * non_null_mask.squeeze(-1)
        logvar = out[:, 1].clamp(-6.0, 2.5)
        return z_prime, mu, logvar

    def rollout(
        self,
        z_v: torch.Tensor,
        z_u: torch.Tensor,
        rel_type: torch.Tensor,
        ancestry: torch.Tensor,
        outcome_idx: torch.Tensor,
        s_feats: Optional[torch.Tensor] = None,
        r_e: Optional[torch.Tensor] = None,
        a_e: Optional[torch.Tensor] = None,
        x_v: Optional[torch.Tensor] = None,
        x_u: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        z_prime, mu, _ = self.rollout_dist(
            z_v, z_u, rel_type, ancestry, outcome_idx, s_feats=s_feats, r_e=r_e, a_e=a_e, x_v=x_v, x_u=x_u
        )
        return z_prime, mu

    def predict_from_latents(
        self,
        z_v: torch.Tensor,
        z_u: torch.Tensor,
        rel_type: torch.Tensor,
        ancestry: torch.Tensor,
        outcome_temp: float = 1.0,
        logit_bias: Optional[torch.Tensor] = None,
        x_v: Optional[torch.Tensor] = None,
        x_u: Optional[torch.Tensor] = None,
        decoupled_cal: Optional[Dict[str, float]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute (probs [B,3], mu [B,3], var_al [B,3]) with 1x compat_features and batched {0,2} rollout."""
        B = z_v.shape[0]
        t_out = max(float(outcome_temp), 1e-4)
        b_prod, s_feats = self._compat_features(z_v, z_u, rel_type, ancestry)
        o_logits = self.predict_outcome_logits(
            z_v, z_u, rel_type, ancestry, compat_feats=(b_prod, s_feats), x_v=x_v, x_u=x_u
        )
        if decoupled_cal is not None:
            probs = _decoupled_cal_probs_torch(o_logits, decoupled_cal)
        else:
            logits_adj = o_logits + logit_bias if logit_bias is not None else o_logits
            scaled = logits_adj / t_out if t_out != 1.0 else logits_adj
            probs = F.softmax(scaled, dim=-1)

        zv_2 = torch.cat([z_v, z_v], dim=0)
        zu_2 = torch.cat([z_u, z_u], dim=0)
        rel_2 = torch.cat([rel_type, rel_type], dim=0)
        anc_2 = torch.cat([ancestry, ancestry], dim=0)
        sf_2 = torch.cat([s_feats, s_feats], dim=0)
        ok_2 = torch.cat([
            torch.zeros(B, dtype=torch.long, device=z_v.device),
            torch.full((B,), 2, dtype=torch.long, device=z_v.device),
        ], dim=0)
        if self.delta_raw_feature_skip and x_v is not None and x_u is not None:
            xv_2 = torch.cat([x_v, x_v], dim=0)
            xu_2 = torch.cat([x_u, x_u], dim=0)
            _, mu_2, lv_2 = self.rollout_dist(zv_2, zu_2, rel_2, anc_2, ok_2, s_feats=sf_2, x_v=xv_2, x_u=xu_2)
        else:
            _, mu_2, lv_2 = self.rollout_dist(zv_2, zu_2, rel_2, anc_2, ok_2, s_feats=sf_2)
        mu_0, mu_pos = mu_2.chunk(2, dim=0)
        lv_0, lv_pos = lv_2.chunk(2, dim=0)
        zeros_b = torch.zeros_like(mu_0)
        mu = torch.stack([mu_0, zeros_b, mu_pos], dim=-1)
        va = torch.stack([
            torch.exp(lv_0).clamp(min=1e-4, max=25.0),
            zeros_b,
            torch.exp(lv_pos).clamp(min=1e-4, max=25.0),
        ], dim=-1)
        return probs, mu, va

    def forward(self, *args, _mode: str = "encode", **kwargs):
        """Dispatch entry point for torch.func.functional_call / vmap."""
        if _mode == "encode":
            return self.encode(*args)
        if _mode == "outcome_logits_raw":
            xv, xu, rel, anc = args
            xu_eff = self._prepare_outcome_xu(xu)
            z_both = self.encode(torch.cat([xv, xu_eff], dim=0))
            zv, zu = z_both.chunk(2, dim=0)
            return self.predict_outcome_logits(zv, zu, rel, anc, x_v=xv, x_u=xu_eff, xu_already_masked=True)
        if _mode == "predict_from_latents":
            return self.predict_from_latents(*args, **kwargs)
        if _mode == "ens_train_step":
            (
                cls_xv_b, cls_xu_b, cls_rel_b, cls_anc_b, cls_y_b,
                tr_xv_b, tr_xu_b, tr_xv_full_b, tr_rel_b, tr_anc_b, tr_oidx_b, tr_delta_b,
                ce_weights,
            ) = args
            beta_nll = kwargs["beta_nll"]
            lambda_delta = float(kwargs.get("lambda_delta", 1.0))
            lambda_nll = kwargs["lambda_nll"]
            lambda_ce = kwargs["lambda_ce"]
            lambda_var = kwargs["lambda_var"]
            outcome_label_smoothing = float(kwargs.get("outcome_label_smoothing", 0.0))
            prior_probs = kwargs.get("prior_probs", None)
            tissue_context_dropout = float(kwargs.get("tissue_context_dropout", 0.0))
            outcome_zu_dropout = float(kwargs.get("outcome_zu_dropout", self.outcome_zu_dropout))
            outcome_zu_mixup_alpha = float(kwargs.get("outcome_zu_mixup_alpha", self.outcome_zu_mixup_alpha))
            vrex_outcome_weight = float(kwargs.get("vrex_outcome_weight", 0.0))
            tissue_cal_reg_weight = float(kwargs.get("tissue_cal_reg_weight", 0.0))
            tissue_coral_weight = float(kwargs.get("tissue_coral_weight", 0.0))
            nonnull_tissue_moment_weight = float(kwargs.get("nonnull_tissue_moment_weight", 0.0))
            nonnull_tissue_std_weight = float(kwargs.get("nonnull_tissue_std_weight", 0.5))
            nonnull_logit_l2 = float(kwargs.get("nonnull_logit_l2", 0.0))
            nonnull_logit_l2_centered = bool(kwargs.get("nonnull_logit_l2_centered", False))
            cls_tid_b = kwargs.get("cls_tid", None)
            cls_tissue_w_b = kwargs.get("cls_tissue_w", None)
            num_tissues = int(kwargs.get("num_tissues", 0))
            faithful_heteroscedastic = bool(kwargs.get("faithful_heteroscedastic", False))
            var_c = kwargs["var_c"]
            cov_c = kwargs["cov_c"]

            nc = cls_xv_b.shape[0]
            nt = tr_xv_b.shape[0]
            cls_xu_in = _apply_tissue_context_dropout(
                self._prepare_outcome_xu(cls_xu_b), tissue_context_dropout, training=self.training
            )
            z_all = self.encode(torch.cat([cls_xv_b, cls_xu_in, tr_xv_b, tr_xu_b, tr_xv_full_b], dim=0))
            zc_v, zc_u, zt_v, zt_u, zt_full = torch.split(z_all, [nc, nc, nt, nt, nt], dim=0)
            if tissue_coral_weight > 0.0 and cls_tid_b is not None and num_tissues >= 2:
                o_logits, h_penult = self.predict_outcome_logits_with_hidden(
                    zc_v, zc_u, cls_rel_b, cls_anc_b,
                    zu_dropout=outcome_zu_dropout, zu_mixup_alpha=outcome_zu_mixup_alpha,
                    x_v=cls_xv_b, x_u=cls_xu_in, xu_already_masked=True,
                )
            else:
                o_logits = self.predict_outcome_logits(
                    zc_v, zc_u, cls_rel_b, cls_anc_b,
                    zu_dropout=outcome_zu_dropout, zu_mixup_alpha=outcome_zu_mixup_alpha,
                    x_v=cls_xv_b, x_u=cls_xu_in, xu_already_masked=True,
                )
                h_penult = None
            loss_ce = _vmap_cross_entropy(
                o_logits,
                cls_y_b,
                weight=ce_weights,
                label_smoothing=outcome_label_smoothing,
                prior_probs=prior_probs,
                sample_weights=cls_tissue_w_b,
            )
            if vrex_outcome_weight > 0.0 and cls_tid_b is not None and num_tissues >= 2:
                ps_ce, ps_w = _vmap_cross_entropy_per_sample(
                    o_logits,
                    cls_y_b,
                    weight=ce_weights,
                    label_smoothing=outcome_label_smoothing,
                    prior_probs=prior_probs,
                )
                loss_ce = loss_ce + vrex_outcome_weight * _vrex_outcome_penalty(
                    ps_ce, ps_w, cls_tid_b, num_tissues
                )
            if tissue_cal_reg_weight > 0.0 and cls_tid_b is not None and num_tissues >= 2:
                loss_ce = loss_ce + tissue_cal_reg_weight * _tissue_cal_reg_penalty(
                    o_logits, cls_y_b, cls_tid_b, num_tissues
                )
            if tissue_coral_weight > 0.0 and h_penult is not None and cls_tid_b is not None and num_tissues >= 2:
                loss_ce = loss_ce + tissue_coral_weight * _tissue_coral_penalty(
                    h_penult, cls_tid_b, num_tissues
                )
            if (
                self.decoupled_nonnull_outcome_head
                and nonnull_tissue_moment_weight > 0.0
                and cls_tid_b is not None
                and num_tissues >= 2
            ):
                loss_ce = loss_ce + nonnull_tissue_moment_weight * _nonnull_tissue_moment_penalty(
                    o_logits, cls_tid_b, num_tissues, std_weight=nonnull_tissue_std_weight
                )
            if nonnull_logit_l2 > 0.0:
                loss_ce = loss_ce + nonnull_logit_l2 * _nonnull_logit_l2_penalty(
                    o_logits, centered=nonnull_logit_l2_centered
                )

            z_prime, mu_hat, lv_hat = self.rollout_dist(
                zt_v, zt_u, tr_rel_b, tr_anc_b, tr_oidx_b, x_v=tr_xv_b, x_u=tr_xu_b
            )
            nn_b = (tr_oidx_b != 1)
            loss_delta = _non_null_delta_loss(mu_hat, tr_delta_b, nn_b)

            mu_for_nll = mu_hat.detach() if faithful_heteroscedastic else mu_hat
            loss_nll = beta_nll_loss(mu_for_nll, lv_hat, tr_delta_b, beta=beta_nll, mask=nn_b, min_count=4)

            dz_true = (zt_full - zt_v).detach()
            dz_pred = z_prime - zt_v
            loss_lat = F.mse_loss(dz_pred, dz_true)
            loss_nce = _masked_infonce_loss(dz_pred, dz_true, nn_b, min_count=8, temp=0.12)

            z_pool = torch.cat([zc_v, zc_u, zt_v], dim=0)
            loss_vic, _, _ = compute_vicreg_reg(z_pool, var_coeff=var_c, cov_coeff=cov_c)
            return (
                lambda_delta * loss_delta
                + lambda_nll * loss_nll
                + 0.35 * loss_lat
                + 1.05 * loss_nce
                + lambda_ce * loss_ce
                + lambda_var * loss_vic
            )
        if _mode == "eval_val_member":
            xv, xu, rel, anc, txv, txv_full, txu, trel, tanc, toid = args
            n_c = xv.shape[0]
            n_t = txv.shape[0]
            xu_cls = self._prepare_outcome_xu(xu)
            z_all = self.encode(torch.cat([xv, xu_cls, txv, txv_full, txu], dim=0))
            z_v, z_u, zt_v, zt_full, zt_u = torch.split(z_all, [n_c, n_c, n_t, n_t, n_t], dim=0)
            o_probs = F.softmax(
                self.predict_outcome_logits(z_v, z_u, rel, anc, x_v=xv, x_u=xu_cls, xu_already_masked=True), dim=-1
            )
            b_prod_t, s_feats_t = self._compat_features(zt_v, zt_u, trel, tanc)
            z_prime, delta_hat, lv_hat = self.rollout_dist(
                zt_v, zt_u, trel, tanc, toid, s_feats=s_feats_t, x_v=txv, x_u=txu
            )
            val_o_probs = F.softmax(
                self.predict_outcome_logits(
                    zt_v, zt_u, trel, tanc, compat_feats=(b_prod_t, s_feats_t), x_v=txv, x_u=txu
                ),
                dim=-1,
            )
            ok_02 = torch.cat([torch.zeros_like(toid), torch.full_like(toid, 2)], dim=0)
            _, d_02, _ = self.rollout_dist(
                torch.cat([zt_v, zt_v], dim=0),
                torch.cat([zt_u, zt_u], dim=0),
                torch.cat([trel, trel], dim=0),
                torch.cat([tanc, tanc], dim=0),
                ok_02,
                s_feats=torch.cat([s_feats_t, s_feats_t], dim=0),
                x_v=torch.cat([txv, txv], dim=0),
                x_u=torch.cat([txu, txu], dim=0),
            )
            d_0, d_2 = d_02.chunk(2, dim=0)
            exp_delta = val_o_probs[:, 0] * d_0 + val_o_probs[:, 2] * d_2
            return o_probs, delta_hat, z_prime, zt_v, zt_full, exp_delta, lv_hat
        if _mode == "loto_train_step":
            xv_b, xu_b, rt_b, at_b, yy_b, ce_w = args
            var_c = kwargs["var_c"]
            cov_c = kwargs["cov_c"]
            nonnull_logit_l2 = float(kwargs.get("nonnull_logit_l2", 0.0))
            nonnull_logit_l2_centered = bool(kwargs.get("nonnull_logit_l2_centered", False))
            xu_eff = self._prepare_outcome_xu(xu_b)
            z_both = self.encode(torch.cat([xv_b, xu_eff], dim=0))
            zv, zu = z_both.chunk(2, dim=0)
            logits = self.predict_outcome_logits(zv, zu, rt_b, at_b, x_v=xv_b, x_u=xu_eff, xu_already_masked=True)
            loss_ce = F.cross_entropy(logits, yy_b, weight=ce_w)
            if nonnull_logit_l2 > 0.0:
                loss_ce = loss_ce + nonnull_logit_l2 * _nonnull_logit_l2_penalty(
                    logits, centered=nonnull_logit_l2_centered
                )
            loss_vic, _, _ = compute_vicreg_reg(z_both, var_coeff=var_c, cov_coeff=cov_c)
            return loss_ce + 0.5 * loss_vic
        raise ValueError(f"Unknown CEFWProbabilisticMember.forward mode: {_mode}")


def ensemble_outcome_probs_from_logits(
    logits_members: torch.Tensor,
    outcome_temp: float = 1.0,
    logit_bias: Optional[torch.Tensor | Sequence[float]] = None,
    decoupled_cal: Optional[Dict[str, float]] = None,
) -> torch.Tensor:
    """Exact ensemble probability aggregation: mean_m softmax((logits_m [+ logit_bias]) / T),
    or mean_m decoupled_cal_probs(logits_m) when decoupled_cal is provided.

    Args:
        logits_members: Per-member outcome logits of shape [M, B, 3].
        outcome_temp: Positive scalar temperature applied before softmax.
        logit_bias: Optional class logit bias of shape [3] (or broadcastable to [M, B, 3]).
        decoupled_cal: Optional dict with keys ('T_nn', 'b_nn', 'T_sign').
    Returns:
        Ensemble-averaged 3-class probabilities of shape [B, 3].
    """
    if decoupled_cal is not None:
        return _decoupled_cal_probs_torch(logits_members, decoupled_cal).mean(dim=0)
    t_out = max(float(outcome_temp), 1e-4)
    logits_adj = logits_members
    if logit_bias is not None:
        bias_t = (
            logit_bias.to(device=logits_adj.device, dtype=logits_adj.dtype)
            if isinstance(logit_bias, torch.Tensor)
            else torch.as_tensor(logit_bias, device=logits_adj.device, dtype=logits_adj.dtype)
        )
        logits_adj = logits_adj + bias_t
    scaled = logits_adj / t_out if t_out != 1.0 else logits_adj
    return F.softmax(scaled, dim=-1).mean(dim=0)


class CEFWProbabilisticEnsemble:
    """Compact M-member heteroscedastic beta-NLL ensemble (sigma_tot^2 = sigma_al^2 + sigma_ep^2)."""

    def __init__(
        self,
        ego_dim: int,
        num_members: int = 5,
        embed_dim: int = 64,
        hidden_dim: int = 128,
        num_rel_types: int = 4,
        num_ancestries: int = 2,
        dropout: float = 0.25,
        use_cosine_outcome_head: bool = False,
        wide_delta_head: bool = False,
        delta_raw_feature_skip: bool = False,
        outcome_zu_dropout: float = 0.0,
        outcome_zu_mixup_alpha: float = 0.0,
        decoupled_nonnull_outcome_head: bool = False,
        nonnull_head_tissue_free: bool = False,
        nonnull_zv_dropout: float = 0.0,
        nonnull_s_dropout: float = 0.0,
        nonnull_intrinsic_only: bool = False,
        feat_dim: Optional[int] = None,
        mask_unseen_tissue_ego: bool = False,
    ):
        self.ego_dim = ego_dim
        self.embed_dim = embed_dim
        self.num_members = num_members
        self.num_rel_types = num_rel_types
        self.num_ancestries = num_ancestries
        self.use_cosine_outcome_head = bool(use_cosine_outcome_head)
        self.wide_delta_head = bool(wide_delta_head)
        self.delta_raw_feature_skip = bool(delta_raw_feature_skip)
        self.outcome_zu_dropout = float(outcome_zu_dropout)
        self.outcome_zu_mixup_alpha = float(outcome_zu_mixup_alpha)
        self.decoupled_nonnull_outcome_head = bool(decoupled_nonnull_outcome_head)
        self.nonnull_head_tissue_free = bool(nonnull_head_tissue_free)
        self.nonnull_zv_dropout = max(0.0, min(0.95, float(nonnull_zv_dropout)))
        self.nonnull_s_dropout = max(0.0, min(0.95, float(nonnull_s_dropout)))
        self.nonnull_intrinsic_only = bool(nonnull_intrinsic_only)
        self.feat_dim = feat_dim
        self.mask_unseen_tissue_ego = bool(mask_unseen_tissue_ego)
        self.members = [
            CEFWProbabilisticMember(
                ego_dim=ego_dim,
                embed_dim=embed_dim,
                hidden_dim=hidden_dim,
                num_rel_types=num_rel_types,
                num_ancestries=num_ancestries,
                dropout=dropout,
                use_cosine_outcome_head=self.use_cosine_outcome_head,
                wide_delta_head=self.wide_delta_head,
                delta_raw_feature_skip=self.delta_raw_feature_skip,
                outcome_zu_dropout=self.outcome_zu_dropout,
                outcome_zu_mixup_alpha=self.outcome_zu_mixup_alpha,
                decoupled_nonnull_outcome_head=self.decoupled_nonnull_outcome_head,
                nonnull_head_tissue_free=self.nonnull_head_tissue_free,
                nonnull_zv_dropout=self.nonnull_zv_dropout,
                nonnull_s_dropout=self.nonnull_s_dropout,
                nonnull_intrinsic_only=self.nonnull_intrinsic_only,
                feat_dim=self.feat_dim,
                mask_unseen_tissue_ego=self.mask_unseen_tissue_ego,
            )
            for _ in range(num_members)
        ]

        self._stacked_params: Optional[Dict[str, torch.Tensor]] = None
        self._stacked_buffers: Optional[Dict[str, torch.Tensor]] = None
        self._stacked_meta: Optional[Tuple[torch.device, Tuple[Tuple[int, int], ...]]] = None
        self.delta_scale: float = 1.0
        self.delta_bias: float = 0.0
        self.member_weights: Optional[np.ndarray] = None

    def set_member_weights(self, weights: Optional[Sequence[float] | np.ndarray]) -> None:
        """Set normalized non-negative per-member aggregation weights (None restores uniform 1/M)."""
        if weights is None:
            self.member_weights = None
            return
        w_arr = np.asarray(weights, dtype=np.float64).ravel()
        if len(w_arr) != self.num_members:
            raise ValueError(
                f"member_weights length ({len(w_arr)}) must match num_members ({self.num_members})"
            )
        w_arr = np.maximum(w_arr, 0.0)
        w_sum = float(w_arr.sum())
        if w_sum <= 1e-12:
            w_arr = np.full(self.num_members, 1.0 / float(self.num_members), dtype=np.float64)
        else:
            w_arr = w_arr / w_sum
        self.member_weights = w_arr.astype(np.float32)

    def _member_param_meta(self) -> Tuple[Tuple[int, int], ...]:
        return tuple((p.data_ptr(), p._version) for m in self.members for p in m.parameters())

    def sync_stacked_params(self) -> None:
        """Stack member parameters/buffers for vectorized vmap inference."""
        if not self.members:
            self._stacked_params = None
            self._stacked_buffers = None
            self._stacked_meta = None
            return
        params, buffers = stack_module_state(self.members)
        self._stacked_params = {k: v.detach() for k, v in params.items()}
        self._stacked_buffers = {k: v.detach() for k, v in buffers.items()}
        first_dev = next(self.members[0].parameters()).device
        self._stacked_meta = (first_dev, self._member_param_meta())

    def _get_stacked_state(
        self, device: torch.device
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        meta = self._member_param_meta()
        if (
            self._stacked_params is None
            or self._stacked_buffers is None
            or self._stacked_meta is None
            or self._stacked_meta[0] != device
            or self._stacked_meta[1] != meta
        ):
            for m in self.members:
                if next(m.parameters()).device != device:
                    m.to(device)
            self.sync_stacked_params()
        assert self._stacked_params is not None and self._stacked_buffers is not None
        return self._stacked_params, self._stacked_buffers

    def to(self, device: torch.device) -> "CEFWProbabilisticEnsemble":
        for m in self.members:
            m.to(device)
        self.sync_stacked_params()
        return self

    def eval(self) -> None:
        for m in self.members:
            m.eval()

    def set_observed_support(
        self,
        observed_rels: Optional[Sequence[bool] | np.ndarray | torch.Tensor] = None,
        observed_ancestries: Optional[Sequence[bool] | np.ndarray | torch.Tensor] = None,
    ) -> None:
        for m in self.members:
            m.set_observed_support(observed_rels, observed_ancestries)
        self._stacked_meta = None

    @torch.no_grad()
    def zero_unobserved_residuals(self) -> None:
        for m in self.members:
            m.zero_unobserved_residuals()
        self._stacked_meta = None

    @torch.no_grad()
    def encode_members(self, ego_x: torch.Tensor) -> torch.Tensor:
        """Encode node ego features across all M members in parallel -> [M, N, embed_dim]."""
        self.eval()
        if ego_x.shape[0] == 0:
            return torch.zeros((self.num_members, 0, self.embed_dim), device=ego_x.device, dtype=torch.float32)
        params, buffers = self._get_stacked_state(ego_x.device)
        template = self.members[0]
        template.eval()

        def _enc_one(p, b, x):
            return functional_call(template, (p, b), (x,), {"_mode": "encode"})

        return vmap(_enc_one, in_dims=(0, 0, None))(params, buffers, ego_x)

    @torch.no_grad()
    def predict_outcome_logits_members(
        self,
        xv: torch.Tensor,
        xu: torch.Tensor,
        rel: torch.Tensor,
        anc: torch.Tensor,
        use_amp: bool = True,
    ) -> torch.Tensor:
        """Return per-member raw 3-class outcome logits [M, B, 3] for temperature calibration."""
        self.eval()
        B = xv.shape[0]
        M = self.num_members
        if B == 0:
            return torch.zeros((M, 0, 3), device=xv.device, dtype=torch.float32)
        params, buffers = self._get_stacked_state(xv.device)
        template = self.members[0]
        template.eval()

        def _logits_one(p, b, x_v, x_u, r, a):
            return functional_call(template, (p, b), (x_v, x_u, r, a), {"_mode": "outcome_logits_raw"})

        with amp_autocast(xv.device, use_amp=use_amp):
            logits = vmap(_logits_one, in_dims=(0, 0, None, None, None, None))(params, buffers, xv, xu, rel, anc)
        return logits.float()

    @torch.no_grad()
    def predict_batch_from_latents(
        self,
        zv_all: torch.Tensor,
        zu_all: torch.Tensor,
        rel: torch.Tensor,
        anc: torch.Tensor,
        outcome_temp: float = 1.0,
        logit_bias: Optional[torch.Tensor] = None,
        outcome_logit_bias: Optional[Sequence[float] | torch.Tensor] = None,
        xv: Optional[torch.Tensor] = None,
        xu: Optional[torch.Tensor] = None,
        decoupled_cal: Optional[Dict[str, float]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict from pre-encoded member latents [M, B, D] -> (probs, mu, sigma_tot, var_al, var_ep)."""
        self.eval()
        B = rel.shape[0]
        device = rel.device
        if B == 0:
            z = torch.zeros((0, 3), device=device, dtype=torch.float32)
            return z, z.clone(), z.clone(), z.clone(), z.clone()
        t_out = max(float(outcome_temp), 1e-4)
        bias_t = _resolve_logit_bias(logit_bias, outcome_logit_bias, device=device, dtype=torch.float32)
        params, buffers = self._get_stacked_state(device)
        template = self.members[0]
        template.eval()

        def _pred_one(p, b, zv_m, zu_m):
            return functional_call(
                template,
                (p, b),
                (zv_m, zu_m, rel, anc),
                {
                    "_mode": "predict_from_latents",
                    "outcome_temp": t_out,
                    "logit_bias": bias_t,
                    "x_v": xv,
                    "x_u": xu,
                    "decoupled_cal": decoupled_cal,
                },
            )

        p_all, mu_all, va_all = vmap(_pred_one, in_dims=(0, 0, 0, 0))(params, buffers, zv_all, zu_all)
        with fp32_autocast(device):
            p_f = p_all.float()
            mu_f = mu_all.float()
            va_f = va_all.float()
            if self.member_weights is not None:
                w_m = torch.as_tensor(self.member_weights, device=device, dtype=torch.float32).view(-1, 1, 1)
                p_bar = (p_f * w_m).sum(dim=0)
                mu_bar = (mu_f * w_m).sum(dim=0)
                var_al = (va_f * w_m).sum(dim=0)
                var_ep = ((mu_f - mu_bar.unsqueeze(0)).pow(2) * w_m).sum(dim=0)
            else:
                p_bar = p_f.mean(dim=0)
                mu_bar = mu_f.mean(dim=0)
                var_al = va_f.mean(dim=0)
                var_ep = mu_f.var(dim=0, unbiased=False)
            var_ep[:, 1] = 0.0
            sigma_tot = torch.sqrt((var_al + var_ep).clamp(min=0.0) + 1e-6)
            sigma_tot[:, 1] = 0.0
            if self.delta_scale != 1.0 or self.delta_bias != 0.0:
                s = float(self.delta_scale)
                b = float(self.delta_bias)
                if s != 1.0:
                    mu_bar = mu_bar * s
                    var_al = var_al * (s * s)
                    var_ep = var_ep * (s * s)
                    sigma_tot = sigma_tot * abs(s)
                if b != 0.0:
                    # Apply affine offset strictly to non-null outcomes (cols 0 and 2); NULL col 1 stays 0.0
                    bias_vec = torch.tensor([b, 0.0, b], device=mu_bar.device, dtype=mu_bar.dtype)
                    mu_bar = mu_bar + bias_vec
        return p_bar, mu_bar, sigma_tot, var_al, var_ep

    @torch.no_grad()
    def predict_batch(
        self,
        xv: torch.Tensor,
        xu: torch.Tensor,
        rel: torch.Tensor,
        anc: torch.Tensor,
        outcome_temp: float = 1.0,
        logit_bias: Optional[torch.Tensor] = None,
        use_amp: bool = True,
        outcome_logit_bias: Optional[Sequence[float] | torch.Tensor] = None,
        decoupled_cal: Optional[Dict[str, float]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (probs [B,3], mu [B,3], sigma_tot [B,3], var_al [B,3], var_ep [B,3])."""
        B = xv.shape[0]
        if B == 0:
            z = torch.zeros((0, 3), device=xv.device, dtype=torch.float32)
            return z, z.clone(), z.clone(), z.clone(), z.clone()
        with amp_autocast(xv.device, use_amp=use_amp):
            z_both = self.encode_members(torch.cat([xv, xu], dim=0))
            zv_all, zu_all = z_both.chunk(2, dim=1)
            return self.predict_batch_from_latents(
                zv_all,
                zu_all,
                rel,
                anc,
                outcome_temp=outcome_temp,
                logit_bias=logit_bias,
                outcome_logit_bias=outcome_logit_bias,
                xv=xv,
                xu=xu,
                decoupled_cal=decoupled_cal,
            )


@torch.no_grad()
def _evaluate_prob_member_calibration(
    model: CEFWProbabilisticMember,
    val_data: Dict[str, np.ndarray],
    device: torch.device,
    val_tensors: Optional[Dict[str, torch.Tensor]] = None,
) -> Tuple[Dict[str, float], float]:
    """Evaluate heteroscedastic Gaussian NLL, 3-class outcome ECE, and |err|-sigma correlation."""
    model.eval()
    vt = val_tensors if val_tensors is not None else prepare_val_tensors(val_data, device)
    xv = vt["cls_xv"]
    xu = vt["cls_xu"]
    rel = vt["cls_rel"]
    anc = vt["cls_anc"]
    y_idx = outcome_val_to_idx(val_data["cls_outcome"])
    if len(y_idx) > 0:
        o_logits = model.predict_outcome_logits(
            model.encode(xv), model.encode(xu), rel, anc, x_v=xv, x_u=xu
        )
        o_probs = F.softmax(o_logits, dim=-1).cpu().numpy()
        val_ece = compute_multiclass_ece(o_probs, y_idx, n_bins=10)
    else:
        val_ece = 0.0

    txv = vt["tr_xv"]
    txu = vt["tr_xu"]
    trel = vt["tr_rel"]
    tanc = vt["tr_anc"]
    toid = vt["tr_oidx"]
    tdelta = vt["tr_delta_eta"] if "tr_delta_eta" in vt else torch.from_numpy(val_data["tr_delta_eta"]).to(device)

    zt_v = model.encode(txv)
    zt_u = model.encode(txu)
    if getattr(model, "delta_raw_feature_skip", False):
        _, mu_hat, lv_hat = model.rollout_dist(zt_v, zt_u, trel, tanc, toid, x_v=txv, x_u=txu)
    else:
        _, mu_hat, lv_hat = model.rollout_dist(zt_v, zt_u, trel, tanc, toid)

    nn_mask = toid != 1
    if not bool(nn_mask.any()):
        return {
            "val_nll": 0.0,
            "val_ece": round(val_ece, 4),
            "err_sigma_pearson": 0.0,
            "err_sigma_spearman": 0.0,
        }, 0.0

    mu_nn = mu_hat[nn_mask]
    lv_nn = lv_hat[nn_mask]
    target_nn = tdelta[nn_mask]
    raw_val_nll = float(beta_nll_loss(mu_nn, lv_nn, target_nn, beta=0.0).item())

    sig_nn = torch.sqrt(torch.exp(lv_nn).clamp(min=1e-4, max=25.0)).cpu().numpy()
    abs_err_nn = torch.abs(target_nn - mu_nn).cpu().numpy()

    def _safe_corr(fn, a: np.ndarray, b: np.ndarray) -> float:
        if len(a) < 5 or np.std(a) < 1e-8 or np.std(b) < 1e-8:
            return 0.0
        val = fn(a, b).statistic
        return 0.0 if (val is None or np.isnan(val)) else float(val)

    err_sigma_pearson = _safe_corr(pearsonr, abs_err_nn, sig_nn)
    err_sigma_spearman = _safe_corr(spearmanr, abs_err_nn, sig_nn)
    return {
        "val_nll": round(raw_val_nll, 4),
        "val_ece": round(val_ece, 4),
        "err_sigma_pearson": round(err_sigma_pearson, 4),
        "err_sigma_spearman": round(err_sigma_spearman, 4),
    }, raw_val_nll


def _train_prob_member(
    model: CEFWProbabilisticMember,
    train_data: Dict[str, np.ndarray],
    val_data: Dict[str, np.ndarray],
    cfg: dict,
    device: torch.device,
    member_seed: int,
    beta_nll: float = 0.5,
    observed_rels: Optional[Sequence[bool] | np.ndarray] = None,
    observed_ancestries: Optional[Sequence[bool] | np.ndarray] = None,
    val_tensors: Optional[Dict[str, torch.Tensor]] = None,
) -> Tuple[CEFWProbabilisticMember, dict]:
    torch.manual_seed(member_seed)
    model = model.to(device)
    obs_r, obs_a = compute_train_data_support(
        train_data, model.num_rel_types, model.num_ancestries, observed_rels, observed_ancestries
    )
    model.set_observed_support(obs_r, obs_a)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.get("lr", 0.0025)),
        weight_decay=float(cfg.get("weight_decay", 0.001)),
    )
    epochs = int(cfg.get("ens_epochs", 60))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-4)
    bs = int(cfg.get("ens_batch_size", 512))
    eval_every = max(1, int(cfg.get("ens_eval_every", 10)))
    lambda_delta = float(cfg.get("lambda_delta", 1.0))
    lambda_ce = float(cfg.get("lambda_ce", 1.5))
    lambda_var = float(cfg.get("lambda_var", 1.0))
    outcome_label_smoothing = float(cfg.get("outcome_label_smoothing", 0.0))
    tissue_context_dropout = float(cfg.get("tissue_context_dropout", 0.0))
    outcome_zu_dropout = float(cfg.get("outcome_zu_dropout", model.outcome_zu_dropout))
    outcome_zu_mixup_alpha = float(cfg.get("outcome_zu_mixup_alpha", model.outcome_zu_mixup_alpha))
    vrex_outcome_weight = float(cfg.get("vrex_outcome_weight", 0.0))
    tissue_balanced_outcome_ce = bool(cfg.get("tissue_balanced_outcome_ce", False))
    tissue_cal_reg_weight = float(cfg.get("tissue_cal_reg_weight", 0.0))
    tissue_coral_weight = float(cfg.get("tissue_coral_weight", 0.0))
    nonnull_tissue_moment_weight = float(cfg.get("nonnull_tissue_moment_weight", 0.0))
    nonnull_tissue_std_weight = float(cfg.get("nonnull_tissue_std_weight", 0.5))
    nonnull_logit_l2 = float(cfg.get("nonnull_logit_l2", 0.0))
    nonnull_logit_l2_centered = bool(cfg.get("nonnull_logit_l2_centered", False))
    outcome_unweighted_ce = bool(cfg.get("outcome_unweighted_ce", False))
    faithful_heteroscedastic = bool(cfg.get("faithful_heteroscedastic", False))
    var_c = float(cfg.get("vicreg_var_coeff", 2.0))
    cov_c = float(cfg.get("vicreg_cov_coeff", 0.08))
    lambda_nll = float(cfg.get("lambda_nll", 0.75))
    val_nll_weight = float(cfg.get("ens_val_nll_weight", 0.25))
    use_amp = bool(cfg.get("use_amp", True))
    scaler = create_grad_scaler(device, use_amp=use_amp)

    cls_xv = torch.from_numpy(train_data["cls_xv"]).to(device)
    cls_xu = torch.from_numpy(train_data["cls_xu"]).to(device)
    cls_rel = torch.from_numpy(train_data["cls_rel"]).to(device)
    cls_anc = torch.from_numpy(train_data["cls_anc"]).to(device)
    cls_y = torch.from_numpy(outcome_val_to_idx(train_data["cls_outcome"])).to(device)
    need_tids = (
        vrex_outcome_weight > 0.0
        or tissue_balanced_outcome_ce
        or tissue_cal_reg_weight > 0.0
        or tissue_coral_weight > 0.0
        or (nonnull_tissue_moment_weight > 0.0 and model.decoupled_nonnull_outcome_head)
    )
    cls_tid, num_tissues = _encode_tissue_ids(train_data, device) if need_tids else (None, 0)
    cls_tissue_w = _compute_tissue_sample_weights(cls_tid, num_tissues) if tissue_balanced_outcome_ce else None

    tr_xv = torch.from_numpy(train_data["tr_xv"]).to(device)
    tr_xv_full = torch.from_numpy(train_data["tr_xv_full"]).to(device)
    tr_xu = torch.from_numpy(train_data["tr_xu"]).to(device)
    tr_rel = torch.from_numpy(train_data["tr_rel"]).to(device)
    tr_anc = torch.from_numpy(train_data["tr_anc"]).to(device)
    tr_oidx = torch.from_numpy(outcome_val_to_idx(train_data["tr_outcome"])).to(device)
    tr_delta = torch.from_numpy(train_data["tr_delta_eta"]).to(device)

    counts = torch.bincount(cls_y, minlength=3).float().clamp(min=1.0)
    ce_weights = (
        torch.ones(3, device=device, dtype=torch.float32)
        if outcome_unweighted_ce
        else (counts.sum() / (3.0 * counts)).to(device)
    )
    prior_probs = (counts / counts.sum().clamp(min=1.0)).to(device)

    # Mild bootstrap subsample (85%) per member for healthy epistemic diversity
    n_cls = cls_xv.shape[0]
    n_tr = tr_xv.shape[0]
    rng = np.random.default_rng(member_seed)
    boot_tr = torch.from_numpy(rng.choice(n_tr, size=min(n_tr, max(16, int(0.85 * n_tr))), replace=False)).to(device)
    boot_cls = torch.from_numpy(rng.choice(n_cls, size=min(n_cls, max(16, int(0.85 * n_cls))), replace=False)).to(device)
    steps_per_ep = max(1, max(len(boot_cls), len(boot_tr)) // bs)

    best_score = -1e9
    best_state = None
    best_logs = {}

    for ep in range(epochs):
        model.train()
        cls_local_batches = _iter_epoch_batches(len(boot_cls), bs, steps_per_ep, device)
        tr_local_batches = _iter_epoch_batches(len(boot_tr), bs, steps_per_ep, device)
        for ic_loc, it_loc in zip(cls_local_batches, tr_local_batches):
            opt.zero_grad()
            ic = boot_cls[ic_loc]
            it = boot_tr[it_loc]

            nc = ic.shape[0]
            nt = it.shape[0]
            with amp_autocast(device, use_amp=use_amp):
                cls_xu_in = _apply_tissue_context_dropout(
                    model._prepare_outcome_xu(cls_xu[ic]), tissue_context_dropout, training=True
                )
                z_all = model.encode(torch.cat([cls_xv[ic], cls_xu_in, tr_xv[it], tr_xu[it], tr_xv_full[it]], dim=0))
                zc_v, zc_u, zt_v, zt_u, zt_full = torch.split(z_all, [nc, nc, nt, nt, nt], dim=0)
                if tissue_coral_weight > 0.0 and cls_tid is not None and num_tissues >= 2:
                    o_logits, h_penult = model.predict_outcome_logits_with_hidden(
                        zc_v, zc_u, cls_rel[ic], cls_anc[ic],
                        zu_dropout=outcome_zu_dropout, zu_mixup_alpha=outcome_zu_mixup_alpha,
                        x_v=cls_xv[ic], x_u=cls_xu_in, xu_already_masked=True,
                    )
                else:
                    o_logits = model.predict_outcome_logits(
                        zc_v, zc_u, cls_rel[ic], cls_anc[ic],
                        zu_dropout=outcome_zu_dropout, zu_mixup_alpha=outcome_zu_mixup_alpha,
                        x_v=cls_xv[ic], x_u=cls_xu_in, xu_already_masked=True,
                    )
                    h_penult = None
                sw_b = cls_tissue_w[ic] if cls_tissue_w is not None else None
                loss_ce = _vmap_cross_entropy(
                    o_logits,
                    cls_y[ic],
                    weight=ce_weights,
                    label_smoothing=outcome_label_smoothing,
                    prior_probs=prior_probs,
                    sample_weights=sw_b,
                )
                if vrex_outcome_weight > 0.0 and cls_tid is not None and num_tissues >= 2:
                    ps_ce, ps_w = _vmap_cross_entropy_per_sample(
                        o_logits,
                        cls_y[ic],
                        weight=ce_weights,
                        label_smoothing=outcome_label_smoothing,
                        prior_probs=prior_probs,
                    )
                    loss_ce = loss_ce + vrex_outcome_weight * _vrex_outcome_penalty(
                        ps_ce, ps_w, cls_tid[ic], num_tissues
                    )
                if tissue_cal_reg_weight > 0.0 and cls_tid is not None and num_tissues >= 2:
                    loss_ce = loss_ce + tissue_cal_reg_weight * _tissue_cal_reg_penalty(
                        o_logits, cls_y[ic], cls_tid[ic], num_tissues
                    )
                if tissue_coral_weight > 0.0 and h_penult is not None and cls_tid is not None and num_tissues >= 2:
                    loss_ce = loss_ce + tissue_coral_weight * _tissue_coral_penalty(
                        h_penult, cls_tid[ic], num_tissues
                    )
                if (
                    model.decoupled_nonnull_outcome_head
                    and nonnull_tissue_moment_weight > 0.0
                    and cls_tid is not None
                    and num_tissues >= 2
                ):
                    loss_ce = loss_ce + nonnull_tissue_moment_weight * _nonnull_tissue_moment_penalty(
                        o_logits, cls_tid[ic], num_tissues, std_weight=nonnull_tissue_std_weight
                    )
                if nonnull_logit_l2 > 0.0:
                    loss_ce = loss_ce + nonnull_logit_l2 * _nonnull_logit_l2_penalty(
                        o_logits, centered=nonnull_logit_l2_centered
                    )

                if getattr(model, "delta_raw_feature_skip", False):
                    z_prime, mu_hat, lv_hat = model.rollout_dist(
                        zt_v, zt_u, tr_rel[it], tr_anc[it], tr_oidx[it], x_v=tr_xv[it], x_u=tr_xu[it]
                    )
                else:
                    z_prime, mu_hat, lv_hat = model.rollout_dist(
                        zt_v, zt_u, tr_rel[it], tr_anc[it], tr_oidx[it]
                    )
                nn_b = (tr_oidx[it] != 1)
                loss_delta = _non_null_delta_loss(mu_hat, tr_delta[it], nn_b)

                mu_for_nll = mu_hat.detach() if faithful_heteroscedastic else mu_hat
                loss_nll = beta_nll_loss(mu_for_nll, lv_hat, tr_delta[it], beta=beta_nll, mask=nn_b, min_count=4)

                dz_true = (zt_full - zt_v).detach()
                dz_pred = z_prime - zt_v
                loss_lat = F.mse_loss(dz_pred, dz_true)
                loss_nce = _masked_infonce_loss(dz_pred, dz_true, nn_b, min_count=8, temp=0.12)

                z_pool = torch.cat([zc_v, zc_u, zt_v], dim=0)
                loss_vic, _, _ = compute_vicreg_reg(z_pool, var_coeff=var_c, cov_coeff=cov_c)
                loss = (
                    lambda_delta * loss_delta
                    + lambda_nll * loss_nll
                    + 0.35 * loss_lat
                    + 1.05 * loss_nce
                    + lambda_ce * loss_ce
                    + lambda_var * loss_vic
                )
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            model.zero_unobserved_residuals()

        scheduler.step()
        if (ep + 1) % eval_every == 0 or ep == epochs - 1:
            if use_amp:
                vm = evaluate_cefw_world_model(model, val_data, device, val_tensors=val_tensors)
            else:
                vm = evaluate_cefw_world_model(model, val_data, device, use_amp=False, val_tensors=val_tensors)
            cal, raw_val_nll = _evaluate_prob_member_calibration(model, val_data, device, val_tensors=val_tensors)
            vm.update(cal)
            score = (
                0.7 * vm["spearman_rho"]
                + 0.6 * vm["spearman_rho_expected"]
                + 1.2 * vm["recall_at_10"]
                + 0.6 * vm["outcome_acc"]
                - 1.8 * vm["delta_rmse"]
                - val_nll_weight * raw_val_nll
            )
            if score > best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_logs = {"epoch": ep + 1, **vm}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, best_logs


def train_cefw_ensemble(
    ensemble: CEFWProbabilisticEnsemble,
    train_data: Dict[str, np.ndarray],
    val_data: Dict[str, np.ndarray],
    cfg: dict,
    device: torch.device,
    base_seed: int = 42,
    beta_nll: float = 0.5,
    observed_rels: Optional[Sequence[bool] | np.ndarray] = None,
    observed_ancestries: Optional[Sequence[bool] | np.ndarray] = None,
    cal_data: Optional[Dict[str, np.ndarray]] = None,
    *,
    train_genes: Optional[np.ndarray] = None,
    val_genes: Optional[np.ndarray] = None,
    forbidden_genes: Optional[np.ndarray] = None,
) -> Tuple[CEFWProbabilisticEnsemble, dict]:
    """Train M-member heteroscedastic beta-NLL ensemble and audit epistemic calibration."""
    verify_replay_split_data(
        train_data,
        val_data,
        train_genes=train_genes,
        val_genes=val_genes,
        forbidden_genes=forbidden_genes,
        context="train_cefw_ensemble",
    )
    if cal_data is not None:
        from cefw_act.data.splits import assert_disjoint_replay_splits
        assert_disjoint_replay_splits(train=train_data, val_select=val_data, val_cal=cal_data)
    obs_rels, obs_ancs = compute_train_data_support(
        train_data,
        num_rel_types=ensemble.members[0].num_rel_types,
        num_ancestries=ensemble.members[0].num_ancestries,
        observed_rels=observed_rels,
        observed_ancestries=observed_ancestries,
    )
    ensemble.set_observed_support(obs_rels, obs_ancs)

    M = ensemble.num_members
    epochs = int(cfg.get("ens_epochs", 60))
    bs = int(cfg.get("ens_batch_size", 512))
    eval_every = max(1, int(cfg.get("ens_eval_every", 10)))
    lr = float(cfg.get("lr", 0.0025))
    wd = float(cfg.get("weight_decay", 0.001))
    lambda_delta = float(cfg.get("lambda_delta", 1.0))
    lambda_ce = float(cfg.get("lambda_ce", 1.5))
    lambda_var = float(cfg.get("lambda_var", 1.0))
    outcome_label_smoothing = float(cfg.get("outcome_label_smoothing", 0.0))
    tissue_context_dropout = float(cfg.get("tissue_context_dropout", 0.0))
    outcome_zu_dropout = float(cfg.get("outcome_zu_dropout", ensemble.outcome_zu_dropout))
    outcome_zu_mixup_alpha = float(cfg.get("outcome_zu_mixup_alpha", ensemble.outcome_zu_mixup_alpha))
    vrex_outcome_weight = float(cfg.get("vrex_outcome_weight", 0.0))
    tissue_balanced_outcome_ce = bool(cfg.get("tissue_balanced_outcome_ce", False))
    tissue_cal_reg_weight = float(cfg.get("tissue_cal_reg_weight", 0.0))
    tissue_coral_weight = float(cfg.get("tissue_coral_weight", 0.0))
    nonnull_tissue_moment_weight = float(cfg.get("nonnull_tissue_moment_weight", 0.0))
    nonnull_tissue_std_weight = float(cfg.get("nonnull_tissue_std_weight", 0.5))
    nonnull_logit_l2 = float(cfg.get("nonnull_logit_l2", 0.0))
    nonnull_logit_l2_centered = bool(cfg.get("nonnull_logit_l2_centered", False))
    outcome_unweighted_ce = bool(cfg.get("outcome_unweighted_ce", False))
    wm_ema_decay = float(cfg.get("wm_ema_decay", 0.0))
    faithful_heteroscedastic = bool(cfg.get("faithful_heteroscedastic", False))
    calibrate_delta_scale = bool(cfg.get("calibrate_delta_scale", False))
    weighted_ensemble_members = bool(cfg.get("weighted_ensemble_members", False))
    stacking_ridge = float(cfg.get("stacking_ridge", 1e-4))
    early_stopping_patience = int(cfg.get("ens_early_stopping_patience", 0))
    var_c = float(cfg.get("vicreg_var_coeff", 2.0))
    cov_c = float(cfg.get("vicreg_cov_coeff", 0.08))
    lambda_nll = float(cfg.get("lambda_nll", 0.75))
    use_amp = bool(cfg.get("use_amp", True))
    scaler = create_grad_scaler(device, use_amp=use_amp)

    # Upload all 12 training arrays and validation arrays to device ONCE
    cls_xv = torch.from_numpy(train_data["cls_xv"]).to(device)
    cls_xu = torch.from_numpy(train_data["cls_xu"]).to(device)
    cls_rel = torch.from_numpy(train_data["cls_rel"]).to(device)
    cls_anc = torch.from_numpy(train_data["cls_anc"]).to(device)
    cls_y = torch.from_numpy(outcome_val_to_idx(train_data["cls_outcome"])).to(device)
    need_tids = (
        vrex_outcome_weight > 0.0
        or tissue_balanced_outcome_ce
        or tissue_cal_reg_weight > 0.0
        or tissue_coral_weight > 0.0
        or (nonnull_tissue_moment_weight > 0.0 and ensemble.decoupled_nonnull_outcome_head)
    )
    cls_tid, num_tissues = _encode_tissue_ids(train_data, device) if need_tids else (None, 0)
    cls_tissue_w = _compute_tissue_sample_weights(cls_tid, num_tissues) if tissue_balanced_outcome_ce else None

    tr_xv = torch.from_numpy(train_data["tr_xv"]).to(device)
    tr_xv_full = torch.from_numpy(train_data["tr_xv_full"]).to(device)
    tr_xu = torch.from_numpy(train_data["tr_xu"]).to(device)
    tr_rel = torch.from_numpy(train_data["tr_rel"]).to(device)
    tr_anc = torch.from_numpy(train_data["tr_anc"]).to(device)
    tr_oidx = torch.from_numpy(outcome_val_to_idx(train_data["tr_outcome"])).to(device)
    tr_delta = torch.from_numpy(train_data["tr_delta_eta"]).to(device)

    val_tensors = prepare_val_tensors(val_data, device)
    val_xv = val_tensors["cls_xv"]
    val_xu = val_tensors["cls_xu"]
    val_rel = val_tensors["cls_rel"]
    val_anc = val_tensors["cls_anc"]
    val_y_cls = val_data["cls_outcome"]

    val_txv = val_tensors["tr_xv"]
    val_txv_full = val_tensors["tr_xv_full"]
    val_txu = val_tensors["tr_xu"]
    val_trel = val_tensors["tr_rel"]
    val_tanc = val_tensors["tr_anc"]
    val_toid = val_tensors["tr_oidx"]
    val_tdelta_true = val_data["tr_delta_eta"]
    val_nn_mask = val_data["tr_outcome"] != 0

    counts = torch.bincount(cls_y, minlength=3).float().clamp(min=1.0)
    ce_weights = (
        torch.ones(3, device=device, dtype=torch.float32)
        if outcome_unweighted_ce
        else (counts.sum() / (3.0 * counts)).to(device)
    )
    prior_probs = (counts / counts.sum().clamp(min=1.0)).to(device)

    # Per-member 85% bootstrap subsampling for epistemic diversity
    n_cls = cls_xv.shape[0]
    n_tr = tr_xv.shape[0]
    n_boot_cls = min(n_cls, max(16, int(0.85 * n_cls)))
    n_boot_tr = min(n_tr, max(16, int(0.85 * n_tr)))
    boot_cls_list = []
    boot_tr_list = []
    for mi in range(M):
        rng = np.random.default_rng(base_seed + 1009 * (mi + 1))
        boot_tr_list.append(rng.choice(n_tr, size=n_boot_tr, replace=False))
        boot_cls_list.append(rng.choice(n_cls, size=n_boot_cls, replace=False))
    boot_cls = torch.from_numpy(np.stack(boot_cls_list, axis=0)).to(device)
    boot_tr = torch.from_numpy(np.stack(boot_tr_list, axis=0)).to(device)

    steps_per_ep = max(1, max(n_boot_cls, n_boot_tr) // bs)

    torch.manual_seed(base_seed + 1009)
    for m in ensemble.members:
        m.to(device)
    raw_params, raw_buffers = stack_module_state(ensemble.members)
    params = {k: nn.Parameter(v.detach().clone()) for k, v in raw_params.items()}
    buffers = {k: v.detach().clone() for k, v in raw_buffers.items()}

    opt = torch.optim.AdamW(list(params.values()), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-4)

    template = ensemble.members[0]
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

    ema_params: Optional[Dict[str, torch.Tensor]] = (
        {k: v.detach().clone() for k, v in params.items()} if wm_ema_decay > 0.0 else None
    )
    ema_warmup = max(1, epochs // 4)
    best_scores = [-1e9] * M
    best_states: List[Optional[Dict[str, torch.Tensor]]] = [None] * M
    best_logs: List[dict] = [{} for _ in range(M)]
    epochs_since_improve = 0
    epochs_run = 0

    for ep in range(epochs):
        epochs_run = ep + 1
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

        if ema_params is not None:
            with torch.no_grad():
                if ep < ema_warmup:
                    for k, v in params.items():
                        ema_params[k].copy_(v.detach())
                else:
                    for k, v in params.items():
                        ema_params[k].mul_(wm_ema_decay).add_(v.detach(), alpha=1.0 - wm_ema_decay)

        scheduler.step()
        if (ep + 1) % eval_every == 0 or ep == epochs - 1:
            template.eval()
            val_y_idx = outcome_val_to_idx(val_y_cls)
            val_nn_t = torch.from_numpy(val_nn_mask).to(device)
            val_tdelta_t = val_tensors["tr_delta_eta"]
            has_val_nn = bool(val_nn_mask.any())

            cand_param_sets = [params]
            if ema_params is not None and ep >= ema_warmup:
                cand_param_sets.append(ema_params)

            any_improved = False
            for cand_p in cand_param_sets:
                with torch.no_grad(), amp_autocast(device, use_amp=use_amp):
                    o_probs_all, dh_all, zp_all, ztv_all, ztf_all, ed_all, lv_all = vmapped_eval_val(cand_p, buffers)
                o_probs_np = o_probs_all.float().cpu().numpy()
                dh_np_all = dh_all.float().cpu().numpy()
                dz_p_all = (zp_all.float() - ztv_all.float()).cpu().numpy()
                dz_t_all = (ztf_all.float() - ztv_all.float()).cpu().numpy()
                ed_np_all = ed_all.float().cpu().numpy()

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
                        any_improved = True
                        best_scores[mi] = score
                        best_states[mi] = {
                            **{k: v[mi].detach().cpu().clone() for k, v in cand_p.items()},
                            **{k: v[mi].detach().cpu().clone() for k, v in buffers.items()},
                        }
                        best_logs[mi] = {
                            "epoch": ep + 1,
                            "outcome_acc": round(acc, 4),
                            "spearman_rho": round(rho, 4),
                            "spearman_rho_expected": round(rho_exp, 4),
                            "delta_rmse": round(delta_rmse, 4),
                            "recall_at_10": round(delta_r10, 4),
                            "val_nll": round(val_nll, 4),
                            "val_ece": round(val_ece, 4),
                        }
            if any_improved:
                epochs_since_improve = 0
            else:
                epochs_since_improve += eval_every
            if (
                early_stopping_patience > 0
                and (ep + 1) >= max(2 * eval_every, early_stopping_patience)
                and epochs_since_improve >= early_stopping_patience
            ):
                break

    # Synchronize best per-member weights back into ensemble.members and refresh stacked cache
    for mi, m in enumerate(ensemble.members):
        if best_states[mi] is not None:
            m.load_state_dict(best_states[mi])
        else:
            m.load_state_dict({
                **{k: v[mi].detach().cpu().clone() for k, v in params.items()},
                **{k: v[mi].detach().cpu().clone() for k, v in buffers.items()},
            })
        m.to(device)
        m.eval()
    ensemble.delta_scale = 1.0
    ensemble.delta_bias = 0.0
    ensemble.set_member_weights(None)
    ensemble.sync_stacked_params()

    member_val_rmses: List[float] = []
    if weighted_ensemble_members and M > 1 and len(val_tdelta_true) > 0:
        member_preds_list: List[np.ndarray] = []
        with torch.no_grad():
            z_tr_w = ensemble.encode_members(torch.cat([val_txv, val_txu], dim=0))
            ztv_w, ztu_w = z_tr_w.chunk(2, dim=1)
            for mi, m in enumerate(ensemble.members):
                _, mu_m, _ = m.rollout_dist(
                    ztv_w[mi], ztu_w[mi], val_trel, val_tanc, val_toid, x_v=val_txv, x_u=val_txu
                )
                mu_m_np = mu_m.float().cpu().numpy()
                member_preds_list.append(mu_m_np)
                member_val_rmses.append(float(np.sqrt(np.mean((mu_m_np - val_tdelta_true) ** 2))))
        w_mem = _fit_convex_stacking_weights(
            np.stack(member_preds_list, axis=0),
            val_tdelta_true,
            mask=val_nn_mask if bool(val_nn_mask.any()) else None,
            ridge=stacking_ridge,
        )
        ensemble.set_member_weights(w_mem)

    if calibrate_delta_scale and bool(val_nn_mask.any()):
        with torch.no_grad():
            _, mu_val_t, _, _, _ = ensemble.predict_batch(val_txv, val_txu, val_trel, val_tanc, use_amp=use_amp)
            toid_val = outcome_val_to_idx(val_data["tr_outcome"])
            mu_val_np = mu_val_t.float().cpu().numpy()[np.arange(len(toid_val)), toid_val]
            mu_nn = mu_val_np[val_nn_mask].astype(np.float64)
            y_nn = val_tdelta_true[val_nn_mask].astype(np.float64)
            cand_scale, cand_bias = _fit_ridge_affine_delta_calibration(
                mu_nn,
                y_nn,
                ridge_a=float(cfg.get("delta_cal_ridge_a", 1e-2)),
                ridge_b=float(cfg.get("delta_cal_ridge_b", 1e-2)),
            )
            ensemble.delta_scale = cand_scale
            ensemble.delta_bias = cand_bias

    if cal_data is not None:
        audit = evaluate_cefw_ensemble(ensemble, cal_data, device, use_amp=use_amp)
        audit["eval_split"] = "cal_data"
    else:
        audit = evaluate_cefw_ensemble(ensemble, val_data, device, use_amp=use_amp, val_tensors=val_tensors)
        audit["eval_split"] = "val_data"
    audit["beta_nll"] = beta_nll
    audit["delta_scale"] = round(float(ensemble.delta_scale), 4)
    audit["delta_bias"] = round(float(ensemble.delta_bias), 4)
    audit["member_weights"] = (
        [round(float(x), 4) for x in ensemble.member_weights]
        if ensemble.member_weights is not None
        else [round(1.0 / float(M), 4)] * M
    )
    if member_val_rmses:
        audit["member_val_rmse"] = [round(float(x), 4) for x in member_val_rmses]
    audit["epochs_run"] = int(epochs_run)
    audit["num_members"] = ensemble.num_members
    audit["member_recall_at_10"] = [ml["recall_at_10"] for ml in best_logs]
    audit["member_selected_epochs"] = [ml["epoch"] for ml in best_logs]
    with torch.no_grad():
        val_nn_t = torch.from_numpy(val_nn_mask).to(device)
        if int(val_nn_t.sum().item()) > 0:
            z_tr_both = ensemble.encode_members(torch.cat([val_txv, val_txu], dim=0))
            ztv_m, ztu_m = z_tr_both.chunk(2, dim=1)
            val_tdelta_t = torch.from_numpy(val_tdelta_true.astype(np.float32)).to(device)
            member_val_nlls = []
            for mi, m in enumerate(ensemble.members):
                _, mu_m, lv_m = m.rollout_dist(
                    ztv_m[mi], ztu_m[mi], val_trel, val_tanc, val_toid, x_v=val_txv, x_u=val_txu
                )
                nll_m = float(beta_nll_loss(mu_m, lv_m, val_tdelta_t, beta=0.0, mask=val_nn_t, min_count=1).item())
                member_val_nlls.append(round(nll_m, 4))
        else:
            member_val_nlls = [0.0] * ensemble.num_members
    audit["member_val_nll"] = member_val_nlls
    return ensemble, audit


def train_loto_outcome_folds(
    all_xv: np.ndarray,
    all_xu: np.ndarray,
    all_rel: np.ndarray,
    all_anc: np.ndarray,
    all_y: np.ndarray,
    fold_specs: Sequence[Tuple[int, np.ndarray, np.ndarray]],
    ego_dim: int,
    wm_cfg: dict,
    device: torch.device,
    seed: int,
    loto_epochs: int = 35,
    all_xu_masked16: Optional[np.ndarray] = None,
) -> Tuple[List[np.ndarray], Optional[List[np.ndarray]]]:
    """Train all valid LOTO outcome calibration folds in parallel via torch.func.vmap."""
    if not fold_specs:
        return [], ([] if all_xu_masked16 is not None else None)

    F_cnt = len(fold_specs)
    bs = int(wm_cfg.get("ens_batch_size", 512))
    lr = float(wm_cfg.get("lr", 0.0025))
    wd = float(wm_cfg.get("weight_decay", 0.001))
    var_c = float(wm_cfg.get("vicreg_var_coeff", 2.0))
    cov_c = float(wm_cfg.get("vicreg_cov_coeff", 0.08))
    use_amp = bool(wm_cfg.get("use_amp", True))
    scaler = create_grad_scaler(device, use_amp=use_amp)

    # Upload shared fold source arrays to device ONCE
    xv_all_t = torch.from_numpy(all_xv).to(device)
    xu_all_t = torch.from_numpy(all_xu).to(device)
    rel_all_t = torch.from_numpy(all_rel).to(device)
    anc_all_t = torch.from_numpy(all_anc).to(device)
    y_all_t = torch.from_numpy(all_y).to(device)
    xu_m16_t = torch.from_numpy(all_xu_masked16).to(device) if all_xu_masked16 is not None else None

    models: List[CEFWProbabilisticMember] = []
    tr_idx_tensors: List[torch.Tensor] = []
    ce_w_list: List[torch.Tensor] = []
    min_tr_len = None
    max_tr_len = 0

    decoupled_nonnull = bool(wm_cfg.get("decoupled_nonnull_outcome_head", False))
    nonnull_tissue_free = bool(wm_cfg.get("nonnull_head_tissue_free", False))
    nonnull_zv_drop = float(wm_cfg.get("nonnull_zv_dropout", 0.0))
    nonnull_s_drop = float(wm_cfg.get("nonnull_s_dropout", 0.0))
    nonnull_logit_l2 = float(wm_cfg.get("nonnull_logit_l2", 0.0))
    nonnull_logit_l2_centered = bool(wm_cfg.get("nonnull_logit_l2_centered", False))
    nonnull_intrinsic = bool(wm_cfg.get("nonnull_intrinsic_only", False))
    mask_unseen_tissue_ego = bool(wm_cfg.get("mask_unseen_tissue_ego", False))
    for fi, tr_idx, _ in fold_specs:
        torch.manual_seed(seed + 3001 + fi)
        m = CEFWProbabilisticMember(
            ego_dim=ego_dim, embed_dim=64, hidden_dim=128, num_rel_types=4,
            decoupled_nonnull_outcome_head=decoupled_nonnull,
            nonnull_head_tissue_free=nonnull_tissue_free,
            nonnull_zv_dropout=nonnull_zv_drop,
            nonnull_s_dropout=nonnull_s_drop,
            nonnull_intrinsic_only=nonnull_intrinsic,
            mask_unseen_tissue_ego=mask_unseen_tissue_ego,
        ).to(device)
        obs_r_f, obs_a_f = compute_observed_support(
            all_rel[tr_idx], all_anc[tr_idx], num_rel_types=m.num_rel_types, num_ancestries=m.num_ancestries
        )
        m.set_observed_support(obs_r_f, obs_a_f)
        models.append(m)
        tr_t = torch.from_numpy(tr_idx.astype(np.int64)).to(device)
        tr_idx_tensors.append(tr_t)
        n_tr_f = len(tr_idx)
        min_tr_len = n_tr_f if min_tr_len is None else min(min_tr_len, n_tr_f)
        max_tr_len = max(max_tr_len, n_tr_f)
        counts = torch.bincount(y_all_t[tr_t], minlength=3).float().clamp(min=1.0)
        ce_w_list.append(counts.sum() / (3.0 * counts))

    assert min_tr_len is not None
    ce_w_all = torch.stack(ce_w_list, dim=0)  # [F, 3]
    bs_eff = min(bs, min_tr_len)
    steps = max(1, max_tr_len // bs)

    raw_params, raw_buffers = stack_module_state(models)
    params = {k: nn.Parameter(v.detach().clone()) for k, v in raw_params.items()}
    buffers = {k: v.detach().clone() for k, v in raw_buffers.items()}
    opt = torch.optim.AdamW(list(params.values()), lr=lr, weight_decay=wd)

    template = models[0]
    loto_kwargs = {
        "_mode": "loto_train_step",
        "var_c": var_c,
        "cov_c": cov_c,
        "nonnull_logit_l2": nonnull_logit_l2,
        "nonnull_logit_l2_centered": nonnull_logit_l2_centered,
    }

    def _fold_step(p, b, idx_f, ce_w_f):
        return functional_call(
            template,
            (p, b),
            (xv_all_t[idx_f], xu_all_t[idx_f], rel_all_t[idx_f], anc_all_t[idx_f], y_all_t[idx_f], ce_w_f),
            loto_kwargs,
        )

    vmapped_fold_step = vmap(_fold_step, in_dims=(0, 0, 0, 0), randomness="different")

    for _ in range(loto_epochs):
        template.train()
        for _ in range(steps):
            opt.zero_grad()
            idx_all = torch.stack(
                [
                    tr_t[torch.randint(0, tr_t.shape[0], (bs_eff,), device=device)]
                    for tr_t in tr_idx_tensors
                ],
                dim=0,
            )
            with amp_autocast(device, use_amp=use_amp):
                losses = vmapped_fold_step(params, buffers, idx_all, ce_w_all)
                total_loss = losses.sum()
            if scaler is not None:
                scaler.scale(total_loss).backward()
                scaler.unscale_(opt)
                _clip_stacked_grad_norm_(params, 2.0, F_cnt)
                scaler.step(opt)
                scaler.update()
            else:
                total_loss.backward()
                _clip_stacked_grad_norm_(params, 2.0, F_cnt)
                opt.step()

    template.eval()
    oof_plain: List[np.ndarray] = []
    oof_m16: Optional[List[np.ndarray]] = [] if xu_m16_t is not None else None
    with torch.no_grad(), amp_autocast(device, use_amp=use_amp):
        for k, (_, _, va_idx) in enumerate(fold_specs):
            p_k = {name: v[k].detach() for name, v in params.items()}
            b_k = {name: v[k].detach() for name, v in buffers.items()}
            va_t = torch.from_numpy(va_idx.astype(np.int64)).to(device)
            xv_va = xv_all_t[va_t]
            xu_va = xu_all_t[va_t]
            rt_va = rel_all_t[va_t]
            at_va = anc_all_t[va_t]
            if xu_m16_t is None:
                l_plain = functional_call(
                    template, (p_k, b_k), (xv_va, xu_va, rt_va, at_va), {"_mode": "outcome_logits_raw"}
                ).float().cpu().numpy()
                oof_plain.append(l_plain)
            else:
                xu_va_m = xu_m16_t[va_t]
                n_va = xv_va.shape[0]
                z_va = functional_call(
                    template,
                    (p_k, b_k),
                    (torch.cat([xv_va, xu_va, xu_va_m], dim=0),),
                    {"_mode": "encode"},
                )
                zv_va, zu_va, zu_va_m = torch.split(z_va, [n_va, n_va, n_va], dim=0)
                # Temporarily bind fold params/buffers for logits
                models[k].load_state_dict({**p_k, **b_k}, strict=False)
                models[k].eval()
                l_plain = models[k].predict_outcome_logits(
                    zv_va, zu_va, rt_va, at_va, x_v=xv_va, x_u=xu_va
                ).float().cpu().numpy()
                l_m16 = models[k].predict_outcome_logits(
                    zv_va, zu_va_m, rt_va, at_va, x_v=xv_va, x_u=xu_va_m
                ).float().cpu().numpy()
                oof_plain.append(l_plain)
                assert oof_m16 is not None
                oof_m16.append(l_m16)

    return oof_plain, oof_m16


@torch.no_grad()
def evaluate_cefw_ensemble(
    ensemble: CEFWProbabilisticEnsemble,
    val_data: Dict[str, np.ndarray],
    device: torch.device,
    use_amp: bool = True,
    val_tensors: Optional[Dict[str, torch.Tensor]] = None,
) -> dict:
    """Evaluate ensemble accuracy, RMSE, delta-R@10, and epistemic/total uncertainty calibration."""
    from scipy.stats import pearsonr
    from sklearn.metrics import roc_auc_score

    ensemble.eval()
    vt = val_tensors if val_tensors is not None else prepare_val_tensors(val_data, device)
    xv = vt["cls_xv"]
    xu = vt["cls_xu"]
    rel = vt["cls_rel"]
    anc = vt["cls_anc"]
    y_cls = val_data["cls_outcome"]

    p_cls, _, _, _, _ = ensemble.predict_batch(xv, xu, rel, anc, use_amp=use_amp)
    o_probs = p_cls.float().cpu().numpy()
    o_pred = o_probs.argmax(axis=1) - 1
    acc = float((o_pred == y_cls).mean())

    nn_y = (y_cls != 0).astype(np.int64)
    p_nn = o_probs[:, 0] + o_probs[:, 2]
    nonnull_auc = float(roc_auc_score(nn_y, p_nn)) if len(np.unique(nn_y)) > 1 else 0.5
    nn_idx_c = np.where(y_cls != 0)[0]
    if len(nn_idx_c) > 2 and len(np.unique(y_cls[nn_idx_c])) > 1:
        p_pos_cond = o_probs[nn_idx_c, 2] / np.maximum(o_probs[nn_idx_c, 0] + o_probs[nn_idx_c, 2], 1e-8)
        sign_auc = float(roc_auc_score((y_cls[nn_idx_c] == 1).astype(np.int64), p_pos_cond))
    else:
        sign_auc = 0.5

    txv = vt["tr_xv"]
    txv_full = vt["tr_xv_full"]
    txu = vt["tr_xu"]
    trel = vt["tr_rel"]
    tanc = vt["tr_anc"]
    toid = outcome_val_to_idx(val_data["tr_outcome"])
    toid_t = vt["tr_oidx"]
    tdelta_true = val_data["tr_delta_eta"]
    nn_mask = val_data["tr_outcome"] != 0

    p_tr, mu_tr, sig_tr, val_al_tr, val_ep_tr = ensemble.predict_batch(txv, txu, trel, tanc, use_amp=use_amp)
    row_idx = np.arange(len(toid))
    mu_np = mu_tr.float().cpu().numpy()[row_idx, toid]
    sig_np = sig_tr.float().cpu().numpy()[row_idx, toid]
    sal_np = np.sqrt(val_al_tr.float().cpu().numpy()[row_idx, toid] + 1e-8)
    sep_np = np.sqrt(val_ep_tr.float().cpu().numpy()[row_idx, toid] + 1e-8)

    abs_err = np.abs(tdelta_true - mu_np)
    def _safe_corr(fn, a, b):
        if len(a) < 5 or np.std(a) < 1e-8 or np.std(b) < 1e-8:
            return 0.0
        val = fn(a, b).statistic
        return 0.0 if (val is None or np.isnan(val)) else float(val)

    r_tot_nn = _safe_corr(pearsonr, abs_err[nn_mask], sig_np[nn_mask])
    rho_tot_nn = _safe_corr(spearmanr, abs_err[nn_mask], sig_np[nn_mask])
    r_ep_nn = _safe_corr(pearsonr, abs_err[nn_mask], sep_np[nn_mask])
    r_tot_all = _safe_corr(pearsonr, abs_err, sig_np)

    # Outcome-blind expected shift correlation
    exp_d = (p_tr * mu_tr).sum(dim=-1).cpu().numpy()
    rho = _safe_corr(spearmanr, mu_np, tdelta_true)
    rho_exp = _safe_corr(spearmanr, exp_d, tdelta_true)
    delta_rmse = float(np.sqrt(np.mean((mu_np - tdelta_true) ** 2)))
    delta_true_std = float(np.std(tdelta_true))
    delta_nrmse = float(delta_rmse / max(delta_true_std, 1e-8))
    delta_res_std = float(np.std(tdelta_true - mu_np))

    # Member-averaged delta_R@10 and eRank (using member 0 for representation geometry audit)
    m0_vm = evaluate_cefw_world_model(ensemble.members[0], val_data, device, use_amp=use_amp, val_tensors=vt)
    state_r10 = float(m0_vm["state_recall_at_10"])
    erank = float(m0_vm["effective_rank"])
    num_rank = int(m0_vm["numerical_rank"])
    std_mean = float(m0_vm["embed_std_mean"])
    dr10_list = []
    n_t = txv.shape[0]
    txv_full = torch.from_numpy(val_data["tr_xv_full"]).to(device)
    toid_t = torch.from_numpy(toid).to(device)
    z_tr_all = ensemble.encode_members(torch.cat([txv, txv_full, txu], dim=0))
    zt_v_all, zt_f_all, zt_u_all = torch.split(z_tr_all, [n_t, n_t, n_t], dim=1)
    for mi, m in enumerate(ensemble.members):
        zt_v = zt_v_all[mi]
        zt_f = zt_f_all[mi]
        zt_u = zt_u_all[mi]
        zp, _ = m.rollout(zt_v, zt_u, trel, tanc, toid_t, x_v=txv, x_u=txu)
        dz_p = (zp - zt_v).cpu().numpy()[nn_mask][:300]
        dz_t = (zt_f - zt_v).cpu().numpy()[nn_mask][:300]
        dr10_list.append(compute_retrieval_recall_at_k(dz_p, dz_t, k=10))

    return {
        "outcome_acc": round(acc, 4),
        "nonnull_auc": round(nonnull_auc, 4),
        "sign_auc": round(sign_auc, 4),
        "spearman_rho": round(rho, 4),
        "spearman_rho_expected": round(rho_exp, 4),
        "delta_rmse": round(delta_rmse, 4),
        "delta_true_std": round(delta_true_std, 4),
        "delta_nrmse": round(delta_nrmse, 4),
        "delta_res_std": round(delta_res_std, 4),
        "err_sigma_pearson": round(r_tot_nn, 4),
        "err_sigma_spearman": round(rho_tot_nn, 4),
        "err_sigma_ep_pearson": round(r_ep_nn, 4),
        "err_sigma_all_pearson": round(r_tot_all, 4),
        "sigma_al_mean": round(float(sal_np[nn_mask].mean()), 4) if nn_mask.any() else 0.0,
        "sigma_ep_mean": round(float(sep_np[nn_mask].mean()), 4) if nn_mask.any() else 0.0,
        "sigma_tot_mean": round(float(sig_np[nn_mask].mean()), 4) if nn_mask.any() else 0.0,
        "recall_at_10": round(float(np.mean(dr10_list)), 4),
        "state_recall_at_10": round(state_r10, 4),
        "effective_rank": round(erank, 2),
        "numerical_rank": num_rank,
        "embed_std_mean": round(std_mean, 4),
    }

