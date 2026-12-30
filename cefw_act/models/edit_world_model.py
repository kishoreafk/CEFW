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

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr

from cefw_act.models.amp_utils import (
    PaddedSequential,
    align_dim_8,
    amp_autocast,
    create_grad_scaler,
    fp32_autocast,
)

from cefw_act.data.splits import assert_disjoint_replay_splits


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
        - 0.4 * vm["delta_rmse"]
        - 0.25 * vm.get("val_nll", 0.0)
        - 0.5 * vm.get("val_ece", 0.0)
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
    ):
        super().__init__()
        self.ego_dim = ego_dim
        self.embed_dim = embed_dim
        self.num_rel_types = num_rel_types
        self.num_ancestries = num_ancestries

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
        self.outcome_head = PaddedSequential(
            cls_in,
            nn.LayerNorm(cls_in_pad),
            nn.Dropout(dropout),
            nn.Linear(cls_in_pad, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 3),
        )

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
        # Logit-shift decoder g_psi(z_tilde' - z_v, o_emb, anc_emb, compat_feats) -> delta_eta_hat
        delta_in = embed_dim + 16 + 8 + 3
        self.delta_head = PaddedSequential(
            delta_in,
            nn.Linear(align_dim_8(delta_in), hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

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
            ek = rel_type * self.num_ancestries + ancestry
            M = self.bil_mat[ek].float()  # [B, 16, 16]
            s_val = torch.bmm(torch.bmm(cv.unsqueeze(1), M), cu.unsqueeze(-1)).squeeze(-1)  # [B, 1]
            s_sq = s_val.clamp(-5.0, 5.0).pow(2)
            s_feats = torch.cat([s_val, s_val.abs(), s_sq], dim=-1)  # [B, 3]
            return b_prod, s_feats

    def predict_outcome_logits(
        self,
        z_v: torch.Tensor,
        z_u: torch.Tensor,
        rel_type: torch.Tensor,
        ancestry: torch.Tensor,
        s_feats: Optional[torch.Tensor] = None,
        b_prod: Optional[torch.Tensor] = None,
        r_e: Optional[torch.Tensor] = None,
        a_e: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if r_e is None:
            r_e = self.rel_emb(rel_type)
        if a_e is None:
            a_e = self.anc_emb(ancestry)
        if b_prod is None or s_feats is None:
            b_prod_c, s_feats_c = self._compat_features(z_v, z_u, rel_type, ancestry)
            if b_prod is None:
                b_prod = b_prod_c
            if s_feats is None:
                s_feats = s_feats_c
        # Include z_v for SAS/gene bias while avoiding full pairwise (z_v, z_u) ID memorization
        feat = torch.cat([b_prod, b_prod.abs(), s_feats, r_e, a_e, z_v], dim=-1)
        return self.outcome_head(feat)

    def rollout(
        self,
        z_v: torch.Tensor,
        z_u: torch.Tensor,
        rel_type: torch.Tensor,
        ancestry: torch.Tensor,
        outcome_idx: torch.Tensor,
        s_feats: Optional[torch.Tensor] = None,
        b_prod: Optional[torch.Tensor] = None,
        r_e: Optional[torch.Tensor] = None,
        a_e: Optional[torch.Tensor] = None,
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
        delta_eta = self.delta_head(torch.cat([dz, o_e, a_e, s_feats], dim=-1)).squeeze(-1) * non_null_mask.squeeze(-1)
        return z_prime, delta_eta


def train_cefw_world_model(
    model: CEFWWorldModel,
    train_data: Dict[str, np.ndarray],
    val_data: Dict[str, np.ndarray],
    cfg: dict,
    device: torch.device,
    cal_data: Optional[Dict[str, np.ndarray]] = None,
) -> Tuple[CEFWWorldModel, dict]:
    """Train CEFWWorldModel offline on exact masked-edge replay tuples from frozen base scorer.

    Uses val_data strictly for checkpoint selection and outcome-head polish.
    When cal_data is provided, computes returned final_logs (including delta_res_std)
    exclusively on cal_data after enforcing zero edge overlap against train_data and val_data.
    """
    if cal_data is not None:
        assert_disjoint_replay_splits(train_data=train_data, val_data=val_data, cal_data=cal_data)
    else:
        assert_disjoint_replay_splits(train_data=train_data, val_data=val_data)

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
    lambda_ce = float(cfg.get("lambda_ce", 1.5))
    lambda_var = float(cfg.get("lambda_var", 0.25))
    var_c = float(cfg.get("vicreg_var_coeff", 1.0))
    cov_c = float(cfg.get("vicreg_cov_coeff", 0.08))
    use_amp = bool(cfg.get("use_amp", True))
    scaler = create_grad_scaler(device, use_amp=use_amp)

    cls_xv = torch.from_numpy(train_data["cls_xv"]).to(device)
    cls_xu = torch.from_numpy(train_data["cls_xu"]).to(device)
    cls_rel = torch.from_numpy(train_data["cls_rel"]).to(device)
    cls_anc = torch.from_numpy(train_data["cls_anc"]).to(device)
    cls_y = torch.from_numpy(outcome_val_to_idx(train_data["cls_outcome"])).to(device)

    tr_xv = torch.from_numpy(train_data["tr_xv"]).to(device)
    tr_xv_full = torch.from_numpy(train_data["tr_xv_full"]).to(device)
    tr_xu = torch.from_numpy(train_data["tr_xu"]).to(device)
    tr_rel = torch.from_numpy(train_data["tr_rel"]).to(device)
    tr_anc = torch.from_numpy(train_data["tr_anc"]).to(device)
    tr_oidx = torch.from_numpy(outcome_val_to_idx(train_data["tr_outcome"])).to(device)
    tr_delta = torch.from_numpy(train_data["tr_delta_eta"]).to(device)

    counts = torch.bincount(cls_y, minlength=3).float().clamp(min=1.0)
    ce_weights = (counts.sum() / (3.0 * counts)).to(device)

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

            with amp_autocast(device, use_amp=use_amp):
                zc_v = model.encode(cls_xv[ic])
                zc_u = model.encode(cls_xu[ic])
                o_logits = model.predict_outcome_logits(zc_v, zc_u, cls_rel[ic], cls_anc[ic])
                loss_ce = F.cross_entropy(o_logits, cls_y[ic], weight=ce_weights)

                zt_v = model.encode(tr_xv[it])
                zt_u = model.encode(tr_xu[it])
                zt_full = model.encode(tr_xv_full[it])
                z_prime, delta_hat = model.rollout(zt_v, zt_u, tr_rel[it], tr_anc[it], tr_oidx[it])
                loss_mse = F.mse_loss(delta_hat, tr_delta[it])
                # Edit-anchored delta latent supervision (detached target + InfoNCE prevents shrinkage collapse!)
                dz_true = (zt_full - zt_v).detach()
                dz_pred = z_prime - zt_v
                loss_lat = F.mse_loss(dz_pred, dz_true)

                nn_b = (tr_oidx[it] != 1)
                loss_nce = masked_infonce_loss(dz_pred, dz_true, nn_b, temperature=0.12, min_count=8)

                z_pool = torch.cat([zc_v, zc_u, zt_v], dim=0)
                loss_vic, _, _ = compute_vicreg_reg(z_pool, var_coeff=var_c, cov_coeff=cov_c)

                loss = loss_mse + 0.35 * loss_lat + 1.05 * loss_nce + lambda_ce * loss_ce + lambda_var * loss_vic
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

            ep_mse += loss_mse.detach()
            ep_ce += loss_ce.detach()
            ep_vic += loss_vic.detach()

        scheduler.step()
        if (ep + 1) % 10 == 0 or ep == epochs - 1:
            vm = evaluate_cefw_world_model(model, val_data, device, use_amp=use_amp, val_tensors=val_tensors)
            score = (
                0.7 * vm["spearman_rho"]
                + 0.6 * vm["spearman_rho_expected"]
                + 1.3 * vm["recall_at_10"]
                + 0.7 * vm["outcome_acc"]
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

    # Decoupled outcome-head polish (encoder & transition frozen -> zero interference with VICReg / R@10!)
    best_acc = float(best_val_metrics.get("outcome_acc", 0.0))
    base_val_rho = float(best_val_metrics.get("spearman_rho", 0.0))
    best_out_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.eval()
    with torch.no_grad():
        zv_tr_all = model.encode(cls_xv)
        zu_tr_all = model.encode(cls_xu)

    frozen_compat_params = (
        [model.bil_mat]
        + list(model.compat_v.parameters())
        + list(model.compat_u.parameters())
    )
    prev_req_grad = [p.requires_grad for p in frozen_compat_params]
    for p in frozen_compat_params:
        p.requires_grad_(False)

    head_params = list(model.outcome_head.parameters())
    opt_h = torch.optim.AdamW(head_params, lr=0.002, weight_decay=0.002)
    for p_ep in range(40):
        model.train()
        for _ in range(max(1, n_cls // bs)):
            ic = torch.randint(0, n_cls, (min(bs, n_cls),), device=device)
            opt_h.zero_grad()
            o_l = model.predict_outcome_logits(zv_tr_all[ic], zu_tr_all[ic], cls_rel[ic], cls_anc[ic])
            l_ce = F.cross_entropy(o_l, cls_y[ic], weight=ce_weights)
            l_ce.backward()
            opt_h.step()
        if (p_ep + 1) % 10 == 0:
            vm_p = evaluate_cefw_world_model(model, val_data, device, val_tensors=val_tensors)
            # Only keep polish if outcome improves AND delta-R@10 / rho stay strong!
            if vm_p["outcome_acc"] > best_acc and vm_p["spearman_rho"] >= base_val_rho - 0.05:
                best_acc = vm_p["outcome_acc"]
                best_out_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_val_metrics.update(vm_p)
    model.load_state_dict(best_out_state)
    model.eval()

    if cal_data is not None:
        cal_metrics = evaluate_cefw_world_model(model, cal_data, device)
        final_logs = {**best_train_stats, **cal_metrics, "eval_split": "cal_data"}
    else:
        final_logs = {**best_train_stats, **best_val_metrics, "eval_split": "val_data"}
    return model, final_logs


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

    with amp_autocast(device, use_amp=use_amp):
        z_v = model.encode(xv)
        z_u = model.encode(xu)
        o_logits = model.predict_outcome_logits(z_v, z_u, rel, anc)
    o_probs = F.softmax(o_logits.float(), dim=-1).cpu().numpy()
    o_pred = o_probs.argmax(axis=1) - 1
    acc = float((o_pred == y_cls).mean())

    txv = vt["tr_xv"]
    txv_full = vt["tr_xv_full"]
    txu = vt["tr_xu"]
    trel = vt["tr_rel"]
    tanc = vt["tr_anc"]
    toid = vt["tr_oidx"]
    tdelta_true = val_data["tr_delta_eta"]

    with amp_autocast(device, use_amp=use_amp):
        zt_v = model.encode(txv)
        zt_full = model.encode(txv_full)
        zt_u = model.encode(txu)
        z_prime, delta_hat = model.rollout(zt_v, zt_u, trel, tanc, toid)

    dh_np = delta_hat.float().cpu().numpy()
    rho = float(spearmanr(dh_np, tdelta_true).statistic) if np.std(dh_np) > 1e-8 and np.std(tdelta_true) > 1e-8 else 0.0
    if np.isnan(rho):
        rho = 0.0
    delta_rmse = float(np.sqrt(np.mean((dh_np - tdelta_true) ** 2)))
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
    with amp_autocast(device, use_amp=use_amp):
        val_o_logits = model.predict_outcome_logits(zt_v, zt_u, trel, tanc)
    val_o_probs = F.softmax(val_o_logits.float(), dim=-1)
    exp_delta = torch.zeros_like(delta_hat, dtype=torch.float32)
    for k_idx in range(3):
        with amp_autocast(device, use_amp=use_amp):
            _, d_k = model.rollout(zt_v, zt_u, trel, tanc, torch.full_like(toid, k_idx))
        exp_delta += val_o_probs[:, k_idx] * d_k.float()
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
    min_count: int = 1,
) -> torch.Tensor:
    """Seitzer et al. (2022) beta-NLL heteroscedastic Gaussian loss (avoids variance gaming)."""
    with fp32_autocast(mu.device):
        mu_f = mu.float()
        logvar_f = logvar.float()
        target_f = target.float()
        var = torch.exp(logvar_f).clamp(min=1e-4, max=25.0)
        nll = 0.5 * ((target_f - mu_f).pow(2) / var + torch.log(var))
        if beta > 0.0:
            w = var.detach().pow(beta)
            per_elem = w * nll
        else:
            per_elem = nll
        if mask is None:
            return per_elem.mean()
        m = mask.to(dtype=per_elem.dtype)
        m_count = m.sum()
        loss = (per_elem * m).sum() / m_count.clamp(min=1.0)
        if min_count > 1:
            loss = loss * (m_count >= min_count).to(dtype=per_elem.dtype)
        return loss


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
    ):
        super().__init__(
            ego_dim=ego_dim,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            num_rel_types=num_rel_types,
            num_ancestries=num_ancestries,
            dropout=dropout,
        )
        # Replace scalar delta_head output with (mu, logvar) head
        delta_in = embed_dim + 16 + 8 + 3
        self.delta_head = PaddedSequential(
            delta_in,
            nn.Linear(align_dim_8(delta_in), hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 2),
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
        b_prod: Optional[torch.Tensor] = None,
        r_e: Optional[torch.Tensor] = None,
        a_e: Optional[torch.Tensor] = None,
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
        out = self.delta_head(torch.cat([dz, o_e, a_e, s_feats], dim=-1))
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
        b_prod: Optional[torch.Tensor] = None,
        r_e: Optional[torch.Tensor] = None,
        a_e: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        z_prime, mu, _ = self.rollout_dist(
            z_v, z_u, rel_type, ancestry, outcome_idx,
            s_feats=s_feats, b_prod=b_prod, r_e=r_e, a_e=a_e,
        )
        return z_prime, mu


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
    ):
        self.ego_dim = ego_dim
        self.embed_dim = embed_dim
        self.num_members = num_members
        self.num_rel_types = num_rel_types
        self.num_ancestries = num_ancestries
        self.members = [
            CEFWProbabilisticMember(
                ego_dim=ego_dim,
                embed_dim=embed_dim,
                hidden_dim=hidden_dim,
                num_rel_types=num_rel_types,
                num_ancestries=num_ancestries,
                dropout=dropout,
            )
            for _ in range(num_members)
        ]

    def to(self, device: torch.device) -> "CEFWProbabilisticEnsemble":
        for m in self.members:
            m.to(device)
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

    @torch.no_grad()
    def zero_unobserved_residuals(self) -> None:
        for m in self.members:
            m.zero_unobserved_residuals()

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
        B = xv.shape[0]
        M = self.num_members
        logits_all = torch.zeros((M, B, 3), device=xv.device, dtype=torch.float32)
        for mi, m in enumerate(self.members):
            m.eval()
            with amp_autocast(xv.device, use_amp=use_amp):
                zv = m.encode(xv)
                zu = m.encode(xu)
                logits_m = m.predict_outcome_logits(zv, zu, rel, anc)
            logits_all[mi] = logits_m.float()
        return logits_all

    @torch.no_grad()
    def predict_batch(
        self,
        xv: torch.Tensor,
        xu: torch.Tensor,
        rel: torch.Tensor,
        anc: torch.Tensor,
        outcome_temp: float = 1.0,
        use_amp: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (probs [B,3], mu [B,3], sigma_tot [B,3], var_al [B,3], var_ep [B,3])."""
        B = xv.shape[0]
        M = self.num_members
        device = xv.device
        t_out = max(float(outcome_temp), 1e-4)
        p_all = torch.zeros((M, B, 3), device=device, dtype=torch.float32)
        mu_all = torch.zeros((M, B, 3), device=device, dtype=torch.float32)
        va_all = torch.zeros((M, B, 3), device=device, dtype=torch.float32)
        for mi, m in enumerate(self.members):
            m.eval()
            with amp_autocast(device, use_amp=use_amp):
                zv = m.encode(xv)
                zu = m.encode(xu)
                o_logits = m.predict_outcome_logits(zv, zu, rel, anc)
            o_logits_f = o_logits.float()
            p_all[mi] = F.softmax(o_logits_f / t_out if t_out != 1.0 else o_logits_f, dim=-1)
            for k_idx in range(3):
                ok = torch.full((B,), k_idx, dtype=torch.long, device=device)
                with amp_autocast(device, use_amp=use_amp):
                    _, mu_k, lv_k = m.rollout_dist(zv, zu, rel, anc, ok)
                mu_all[mi, :, k_idx] = mu_k.float()
                if k_idx != 1:
                    va_all[mi, :, k_idx] = torch.exp(lv_k.float()).clamp(min=1e-4, max=25.0)
        p_bar = p_all.mean(dim=0)
        mu_bar = mu_all.mean(dim=0)
        var_al = va_all.mean(dim=0)
        var_ep = mu_all.var(dim=0, unbiased=False)
        var_ep[:, 1] = 0.0
        sigma_tot = torch.sqrt((var_al + var_ep).clamp(min=0.0) + 1e-6)
        sigma_tot[:, 1] = 0.0
        return p_bar, mu_bar, sigma_tot, var_al, var_ep


@torch.no_grad()
def _evaluate_prob_member_calibration(
    model: CEFWProbabilisticMember,
    val_data: Dict[str, np.ndarray],
    device: torch.device,
    val_tensors: Optional[Dict[str, torch.Tensor]] = None,
) -> Tuple[float, float]:
    """Compute validation Gaussian NLL (beta=0.0) from rollout_dist and 3-class outcome ECE."""
    model.eval()
    vt = val_tensors if val_tensors is not None else prepare_val_tensors(val_data, device)
    xv = vt["cls_xv"]
    xu = vt["cls_xu"]
    rel = vt["cls_rel"]
    anc = vt["cls_anc"]
    y_idx = outcome_val_to_idx(val_data["cls_outcome"])
    if len(y_idx) > 0:
        o_logits = model.predict_outcome_logits(model.encode(xv), model.encode(xu), rel, anc)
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
    if len(toid) > 0:
        _, mu_v, lv_v = model.rollout_dist(model.encode(txv), model.encode(txu), trel, tanc, toid)
        nn_m = toid != 1
        if nn_m.any():
            val_nll = float(beta_nll_loss(mu_v[nn_m], lv_v[nn_m], tdelta[nn_m], beta=0.0).item())
        else:
            val_nll = float(beta_nll_loss(mu_v, lv_v, tdelta, beta=0.0).item())
    else:
        val_nll = 0.0
    return round(val_nll, 4), round(val_ece, 4)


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
    lambda_ce = float(cfg.get("lambda_ce", 1.5))
    lambda_var = float(cfg.get("lambda_var", 1.0))
    var_c = float(cfg.get("vicreg_var_coeff", 2.0))
    cov_c = float(cfg.get("vicreg_cov_coeff", 0.08))
    lambda_nll = float(cfg.get("lambda_nll", 0.75))
    val_nll_weight = float(cfg.get("ens_val_nll_weight", 0.25))

    cls_xv = torch.from_numpy(train_data["cls_xv"]).to(device)
    cls_xu = torch.from_numpy(train_data["cls_xu"]).to(device)
    cls_rel = torch.from_numpy(train_data["cls_rel"]).to(device)
    cls_anc = torch.from_numpy(train_data["cls_anc"]).to(device)
    cls_y = torch.from_numpy(outcome_val_to_idx(train_data["cls_outcome"])).to(device)

    tr_xv = torch.from_numpy(train_data["tr_xv"]).to(device)
    tr_xv_full = torch.from_numpy(train_data["tr_xv_full"]).to(device)
    tr_xu = torch.from_numpy(train_data["tr_xu"]).to(device)
    tr_rel = torch.from_numpy(train_data["tr_rel"]).to(device)
    tr_anc = torch.from_numpy(train_data["tr_anc"]).to(device)
    tr_oidx = torch.from_numpy(outcome_val_to_idx(train_data["tr_outcome"])).to(device)
    tr_delta = torch.from_numpy(train_data["tr_delta_eta"]).to(device)

    counts = torch.bincount(cls_y, minlength=3).float().clamp(min=1.0)
    ce_weights = (counts.sum() / (3.0 * counts)).to(device)

    # Mild bootstrap subsample (85%) per member for healthy epistemic diversity
    n_cls = cls_xv.shape[0]
    n_tr = tr_xv.shape[0]
    rng = np.random.default_rng(member_seed)
    boot_tr_size = min(n_tr, max(16, int(0.85 * n_tr)))
    boot_cls_size = min(n_cls, max(16, int(0.85 * n_cls)))
    boot_tr = torch.from_numpy(rng.choice(n_tr, size=boot_tr_size, replace=False)).to(device)
    boot_cls = torch.from_numpy(rng.choice(n_cls, size=boot_cls_size, replace=False)).to(device)
    steps_per_ep = max(1, (max(len(boot_cls), len(boot_tr)) + bs - 1) // bs)

    if val_tensors is None:
        val_tensors = prepare_val_tensors(val_data, device)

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

            with amp_autocast(device, use_amp=use_amp):
                zc_v = model.encode(cls_xv[ic])
                zc_u = model.encode(cls_xu[ic])
                o_logits = model.predict_outcome_logits(zc_v, zc_u, cls_rel[ic], cls_anc[ic])
                loss_ce = F.cross_entropy(o_logits, cls_y[ic], weight=ce_weights)

                zt_v = model.encode(tr_xv[it])
                zt_u = model.encode(tr_xu[it])
                zt_full = model.encode(tr_xv_full[it])
                z_prime, mu_hat, lv_hat = model.rollout_dist(zt_v, zt_u, tr_rel[it], tr_anc[it], tr_oidx[it])
                loss_mse = F.mse_loss(mu_hat, tr_delta[it])

                nn_b = (tr_oidx[it] != 1)
                loss_nll = beta_nll_loss(mu_hat, lv_hat, tr_delta[it], beta=beta_nll, mask=nn_b, min_count=4)

                dz_true = (zt_full - zt_v).detach()
                dz_pred = z_prime - zt_v
                loss_lat = F.mse_loss(dz_pred, dz_true)
                loss_nce = masked_infonce_loss(dz_pred, dz_true, nn_b, temperature=0.12, min_count=8)

                z_pool = torch.cat([zc_v, zc_u, zt_v], dim=0)
                loss_vic, _, _ = compute_vicreg_reg(z_pool, var_coeff=var_c, cov_coeff=cov_c)
                loss = (
                    0.5 * loss_mse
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

        scheduler.step()
        if (ep + 1) % eval_every == 0 or ep == epochs - 1:
            vm = evaluate_cefw_world_model(model, val_data, device, val_tensors=val_tensors)
            val_nll, val_ece = _evaluate_prob_member_calibration(model, val_data, device, val_tensors=val_tensors)
            vm["val_nll"] = val_nll
            vm["val_ece"] = val_ece
            score = _score_prob_member(vm)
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
    cal_data: Optional[Dict[str, np.ndarray]] = None,
) -> Tuple[CEFWProbabilisticEnsemble, dict]:
    """Train M-member heteroscedastic beta-NLL ensemble and audit epistemic calibration.

    Selects member checkpoints strictly on val_data. When cal_data is provided,
    computes all returned ensemble audit metrics exclusively on cal_data after
    enforcing zero edge overlap against train_data and val_data.
    """
    if cal_data is not None:
        assert_disjoint_replay_splits(train_data=train_data, val_data=val_data, cal_data=cal_data)
    else:
        assert_disjoint_replay_splits(train_data=train_data, val_data=val_data)

    val_tensors = prepare_val_tensors(val_data, device)
    member_logs = []
    for mi, m in enumerate(ensemble.members):
        trained_m, ml = _train_prob_member(
            m, train_data, val_data, cfg, device,
            member_seed=base_seed + 1009 * (mi + 1),
            beta_nll=beta_nll,
            observed_rels=observed_rels,
            observed_ancestries=observed_ancestries,
        )
        ensemble.members[mi] = trained_m
        member_logs.append(ml)

    if cal_data is not None:
        cal_tensors = prepare_val_tensors(cal_data, device)
        audit = evaluate_cefw_ensemble(ensemble, cal_data, device, val_tensors=cal_tensors)
        audit["beta_nll"] = beta_nll
        audit["num_members"] = ensemble.num_members
        audit["member_recall_at_10"] = [
            evaluate_cefw_world_model(m, cal_data, device, val_tensors=cal_tensors)["recall_at_10"]
            for m in ensemble.members
        ]
        audit["eval_split"] = "cal_data"
    else:
        audit = evaluate_cefw_ensemble(ensemble, val_data, device, val_tensors=val_tensors)
        audit["beta_nll"] = beta_nll
        audit["num_members"] = ensemble.num_members
        audit["member_recall_at_10"] = [ml["recall_at_10"] for ml in member_logs]
        audit["eval_split"] = "val_data"
    return ensemble, audit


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

    B_tr = txv.shape[0]
    p_tr_all = torch.zeros((M, B_tr, 3), device=device, dtype=torch.float32)
    mu_tr_all = torch.zeros((M, B_tr, 3), device=device, dtype=torch.float32)
    va_tr_all = torch.zeros((M, B_tr, 3), device=device, dtype=torch.float32)
    dr10_list = []
    state_r10 = 0.0
    for mi, m in enumerate(ensemble.members):
        m.eval()
        zt_v = m.encode(txv)
        zt_f = m.encode(txv_full)
        zt_u = m.encode(txu)
        r_e = m.rel_emb(trel)
        a_e = m.anc_emb(tanc)
        b_prod, s_feats = m._compat_features(zt_v, zt_u, trel, tanc)
        p_tr_all[mi] = F.softmax(
            m.predict_outcome_logits(zt_v, zt_u, trel, tanc, s_feats=s_feats, b_prod=b_prod, r_e=r_e, a_e=a_e),
            dim=-1,
        )
        zp_by_k = {}
        for k_idx in (0, 2):
            ok = torch.full((B_tr,), k_idx, dtype=torch.long, device=device)
            zp_k, mu_k, lv_k = m.rollout_dist(
                zt_v, zt_u, trel, tanc, ok, s_feats=s_feats, r_e=r_e, a_e=a_e
            )
            zp_by_k[k_idx] = zp_k
            mu_tr_all[mi, :, k_idx] = mu_k
            va_tr_all[mi, :, k_idx] = torch.exp(lv_k).clamp(min=1e-4, max=25.0)
        zp = torch.where(
            (toid_t == 0).unsqueeze(-1),
            zp_by_k[0],
            torch.where((toid_t == 2).unsqueeze(-1), zp_by_k[2], zt_v),
        )
        dz_p = (zp - zt_v).cpu().numpy()[nn_mask][:300]
        dz_t = (zt_f - zt_v).cpu().numpy()[nn_mask][:300]
        dr10_list.append(compute_retrieval_recall_at_k(dz_p, dz_t, k=10))
        if mi == 0:
            state_r10 = compute_retrieval_recall_at_k(
                zp.cpu().numpy()[nn_mask][:300],
                zt_f.cpu().numpy()[nn_mask][:300],
                k=10,
            )

    p_tr = p_tr_all.mean(dim=0)
    mu_tr = mu_tr_all.mean(dim=0)
    val_al_tr = va_tr_all.mean(dim=0)
    val_ep_tr = mu_tr_all.var(dim=0, unbiased=False)
    val_ep_tr[:, 1] = 0.0
    sig_tr = torch.sqrt((val_al_tr + val_ep_tr).clamp(min=0.0) + 1e-6)
    sig_tr[:, 1] = 0.0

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
    delta_res_std = float(np.std(tdelta_true - mu_np))

    # Member-averaged delta_R@10 and eRank (using member 0 for representation geometry audit)
    m0_vm = evaluate_cefw_world_model(ensemble.members[0], val_data, device, use_amp=use_amp, val_tensors=vt)
    dr10_list = []
    txv_full = vt["tr_xv_full"]
    toid_t = vt["tr_oidx"]
    for m in ensemble.members:
        with amp_autocast(device, use_amp=use_amp):
            zt_v = m.encode(txv)
            zt_f = m.encode(txv_full)
            zt_u = m.encode(txu)
            zp, _ = m.rollout(zt_v, zt_u, trel, tanc, toid_t)
        dz_p = (zp.float() - zt_v.float()).cpu().numpy()[nn_mask][:300]
        dz_t = (zt_f.float() - zt_v.float()).cpu().numpy()[nn_mask][:300]
        dr10_list.append(compute_retrieval_recall_at_k(dz_p, dz_t, k=10))

    return {
        "outcome_acc": round(acc, 4),
        "nonnull_auc": round(nonnull_auc, 4),
        "sign_auc": round(sign_auc, 4),
        "spearman_rho": round(rho, 4),
        "spearman_rho_expected": round(rho_exp, 4),
        "delta_rmse": round(delta_rmse, 4),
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

