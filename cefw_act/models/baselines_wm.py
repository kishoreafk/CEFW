"""Baseline World Models for CEFW-Act Falsification:
1. EMA Graph-JEPA (explicit collapse check): same ego encoder backbone, EMA target
   encoder, pure latent MSE WITHOUT edit-anchored logit-shift supervision or VICReg floor.
2. Variational EIG (GO-CBED proxy, explicit surrogate-gaming check): jointly trained
   variational posterior q(y | z_v, e, o) that updates its own surrogate beliefs online
   without a frozen-scorer anchor.
"""

from __future__ import annotations

import copy
import warnings
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr

from cefw_act.data.split_verifier import verify_disjoint_splits, verify_replay_split_data
from cefw_act.models.amp_utils import (
    PaddedSequential,
    align_dim_8,
    amp_autocast,
    create_grad_scaler,
    fp32_autocast,
)
from cefw_act.models.edit_world_model import (
    compute_effective_rank,
    compute_retrieval_recall_at_k,
    outcome_val_to_idx,
    prepare_val_tensors,
)
from cefw_act.models.factorized import FactorizedEmbedding, compute_train_data_support


class EMAGraphJEPA(nn.Module):
    """Graph-JEPA baseline using an EMA target encoder and NO edit-anchor / NO VICReg."""

    def __init__(
        self,
        ego_dim: int,
        embed_dim: int = 64,
        hidden_dim: int = 128,
        num_rel_types: int = 3,
        num_ancestries: int = 2,
        ema_momentum: float = 0.996,
    ):
        super().__init__()
        self.ema_momentum = ema_momentum
        self.embed_dim = embed_dim
        self.encoder = PaddedSequential(
            ego_dim,
            nn.Linear(align_dim_8(ego_dim), hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
        )
        # EMA target encoder (stop-grad)
        self.target_encoder = copy.deepcopy(self.encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad = False

        self.num_rel_types = num_rel_types
        self.num_ancestries = num_ancestries
        self.rel_emb = FactorizedEmbedding(num_rel_types, 16)
        self.anc_emb = FactorizedEmbedding(num_ancestries, 8)
        self.out_emb = nn.Embedding(3, 16)
        self.predictor = nn.Sequential(
            nn.Linear(embed_dim * 2 + 16 + 8 + 16, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
        )
        # Frozen linear readout probes (fit post-hoc on frozen JEPA embeddings)
        self.probe_delta = nn.Linear(embed_dim, 1)
        self.probe_outcome = nn.Linear(embed_dim * 2 + 16 + 8, 3)

    def set_observed_support(
        self,
        observed_rels: Optional[Sequence[bool] | np.ndarray | torch.Tensor] = None,
        observed_ancestries: Optional[Sequence[bool] | np.ndarray | torch.Tensor] = None,
    ) -> None:
        if observed_rels is not None:
            self.rel_emb.set_observed_mask(observed_rels)
        if observed_ancestries is not None:
            self.anc_emb.set_observed_mask(observed_ancestries)

    @torch.no_grad()
    def zero_unobserved_residuals(self) -> None:
        self.rel_emb.zero_unobserved_residuals()
        self.anc_emb.zero_unobserved_residuals()

    @torch.no_grad()
    def update_ema(self) -> None:
        m = self.ema_momentum
        for p_q, p_k in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            p_k.data.mul_(m).add_(p_q.data, alpha=1.0 - m)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def predict_latent(
        self,
        z_v: torch.Tensor,
        z_u: torch.Tensor,
        rel_type: torch.Tensor,
        ancestry: torch.Tensor,
        outcome_idx: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if outcome_idx is None:
            outcome_idx = torch.ones(z_v.shape[0], dtype=torch.long, device=z_v.device)
        inp = torch.cat(
            [z_v, z_u, self.rel_emb(rel_type), self.anc_emb(ancestry), self.out_emb(outcome_idx)],
            dim=-1,
        )
        return self.predictor(inp)


def train_ema_jepa_baseline(
    model: EMAGraphJEPA,
    train_data: Dict[str, np.ndarray],
    val_data: Dict[str, np.ndarray],
    cfg: dict,
    device: torch.device,
    observed_rels: Optional[Sequence[bool] | np.ndarray] = None,
    observed_ancestries: Optional[Sequence[bool] | np.ndarray] = None,
    *,
    train_genes: Optional[np.ndarray] = None,
    val_genes: Optional[np.ndarray] = None,
    forbidden_genes: Optional[np.ndarray] = None,
) -> Tuple[EMAGraphJEPA, dict]:
    """Train EMA Graph-JEPA strictly via latent MSE (no VICReg, no logit-shift anchor)."""
    verify_replay_split_data(
        train_data,
        val_data,
        train_genes=train_genes,
        val_genes=val_genes,
        forbidden_genes=forbidden_genes,
        context="train_ema_jepa_baseline",
    )
    model = model.to(device)
    if "ema_momentum" in cfg and cfg["ema_momentum"] is not None:
        model.ema_momentum = float(cfg["ema_momentum"])
    obs_rels, obs_ancs = compute_train_data_support(
        train_data,
        num_rel_types=model.num_rel_types,
        num_ancestries=model.num_ancestries,
        observed_rels=observed_rels,
        observed_ancestries=observed_ancestries,
    )
    model.set_observed_support(obs_rels, obs_ancs)
    enc_params = (
        list(model.encoder.parameters())
        + list(model.rel_emb.parameters())
        + list(model.anc_emb.parameters())
        + list(model.out_emb.parameters())
        + list(model.predictor.parameters())
    )
    opt = torch.optim.AdamW(enc_params, lr=float(cfg.get("lr", 0.002)), weight_decay=1e-4)

    txv = torch.from_numpy(train_data["tr_xv"]).to(device)
    txv_full = torch.from_numpy(train_data["tr_xv_full"]).to(device)
    txu = torch.from_numpy(train_data["tr_xu"]).to(device)
    trel = torch.from_numpy(train_data["tr_rel"]).to(device)
    tanc = torch.from_numpy(train_data["tr_anc"]).to(device)
    toid = torch.from_numpy(outcome_val_to_idx(train_data["tr_outcome"])).to(device)

    epochs = int(cfg.get("epochs", 35))
    bs = int(cfg.get("batch_size", 256))
    use_amp = bool(cfg.get("use_amp", True))
    scaler = create_grad_scaler(device, use_amp=use_amp)
    n = txv.shape[0]
    steps = max(1, n // bs)

    for _ in range(epochs):
        model.train()
        for _ in range(steps):
            it = torch.randint(0, n, (min(bs, n),), device=device)
            opt.zero_grad()
            with amp_autocast(device, use_amp=use_amp):
                zv = model.encode(txv[it])
                zu = model.encode(txu[it])
                z_pred = model.predict_latent(zv, zu, trel[it], tanc[it], toid[it])
                with torch.no_grad():
                    z_tgt = model.target_encoder(txv_full[it])
                loss = F.mse_loss(z_pred, z_tgt)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(enc_params, 2.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(enc_params, 2.0)
                opt.step()
            model.zero_unobserved_residuals()
            model.update_ema()

    # Fit linear readout probes post-hoc on FROZEN JEPA representation
    for p in enc_params:
        p.requires_grad = False
    probe_opt = torch.optim.Adam(
        list(model.probe_delta.parameters()) + list(model.probe_outcome.parameters()), lr=0.01
    )
    probe_scaler = create_grad_scaler(device, use_amp=use_amp)
    cls_xv = torch.from_numpy(train_data["cls_xv"]).to(device)
    cls_xu = torch.from_numpy(train_data["cls_xu"]).to(device)
    cls_rel = torch.from_numpy(train_data["cls_rel"]).to(device)
    cls_anc = torch.from_numpy(train_data["cls_anc"]).to(device)
    cls_y = torch.from_numpy(outcome_val_to_idx(train_data["cls_outcome"])).to(device)
    tr_delta = torch.from_numpy(train_data["tr_delta_eta"]).to(device)

    with torch.no_grad():
        with amp_autocast(device, use_amp=use_amp):
            zv_tr = model.encode(txv)
            zu_tr = model.encode(txu)
            zp_tr = model.predict_latent(zv_tr, zu_tr, trel, tanc, toid)
            dz_tr = (zp_tr - zv_tr).float()
            zv_c = model.encode(cls_xv)
            zu_c = model.encode(cls_xu)
            feat_c = torch.cat([zv_c, zu_c, model.rel_emb(cls_rel), model.anc_emb(cls_anc)], dim=-1).float()

    for _ in range(120):
        probe_opt.zero_grad()
        with amp_autocast(device, use_amp=use_amp):
            l1 = F.mse_loss(model.probe_delta(dz_tr).squeeze(-1), tr_delta)
            l2 = F.cross_entropy(model.probe_outcome(feat_c), cls_y)
            probe_loss = l1 + l2
        if probe_scaler is not None:
            probe_scaler.scale(probe_loss).backward()
            probe_scaler.unscale_(probe_opt)
            probe_scaler.step(probe_opt)
            probe_scaler.update()
        else:
            probe_loss.backward()
            probe_opt.step()

    val_tensors = prepare_val_tensors(val_data, device)
    model.eval()
    metrics = evaluate_ema_jepa(model, val_data, device, use_amp=use_amp, val_tensors=val_tensors)
    return model, metrics


@torch.no_grad()
def evaluate_ema_jepa(
    model: EMAGraphJEPA,
    val_data: Dict[str, np.ndarray],
    device: torch.device,
    use_amp: bool = True,
    val_tensors: Optional[Dict[str, torch.Tensor]] = None,
) -> dict:
    model.eval()
    vt = val_tensors if val_tensors is not None else prepare_val_tensors(val_data, device)
    vxv = vt["cls_xv"]
    vxu = vt["cls_xu"]
    vrel = vt["cls_rel"]
    vanc = vt["cls_anc"]
    y_cls = val_data["cls_outcome"]

    with amp_autocast(device, use_amp=use_amp):
        zv = model.encode(vxv)
        zu = model.encode(vxu)
        feat_c = torch.cat([zv, zu, model.rel_emb(vrel), model.anc_emb(vanc)], dim=-1)
        o_logits = model.probe_outcome(feat_c)
    o_pred = o_logits.float().argmax(dim=-1).cpu().numpy() - 1
    acc = float((o_pred == y_cls).mean())

    txv = vt["tr_xv"]
    txv_full = vt["tr_xv_full"]
    txu = vt["tr_xu"]
    trel = vt["tr_rel"]
    tanc = vt["tr_anc"]
    toid = vt["tr_oidx"]
    tdelta_true = val_data["tr_delta_eta"]

    with amp_autocast(device, use_amp=use_amp):
        ztv = model.encode(txv)
        ztu = model.encode(txu)
        zt_pred = model.predict_latent(ztv, ztu, trel, tanc, toid)
        zt_full = model.target_encoder(txv_full)
        dh_t = model.probe_delta(zt_pred - ztv).squeeze(-1)
        zt_masked_tgt = model.target_encoder(txv)
    dh = dh_t.float().cpu().numpy()

    rho = float(spearmanr(dh, tdelta_true).statistic) if np.std(dh) > 1e-8 and np.std(tdelta_true) > 1e-8 else 0.0
    if np.isnan(rho):
        rho = 0.0

    # Outcome-blind expected shift correlation (marginalizing probe_delta over probe_outcome probabilities)
    t_feat_c = torch.cat([ztv, ztu, model.rel_emb(trel), model.anc_emb(tanc)], dim=-1)
    val_o_probs = F.softmax(model.probe_outcome(t_feat_c), dim=-1)
    exp_delta = torch.zeros(txv.shape[0], device=device, dtype=ztv.dtype)
    for k_idx in range(3):
        zt_pred_k = model.predict_latent(ztv, ztu, trel, tanc, torch.full_like(toid, k_idx))
        d_k = model.probe_delta(zt_pred_k - ztv).squeeze(-1)
        exp_delta += val_o_probs[:, k_idx] * d_k
    ed_np = exp_delta.cpu().numpy()
    rho_exp = float(spearmanr(ed_np, tdelta_true).statistic) if np.std(ed_np) > 1e-8 and np.std(tdelta_true) > 1e-8 else 0.0
    if np.isnan(rho_exp):
        rho_exp = 0.0

    nn_mask = val_data["tr_outcome"] != 0
    dz_pred_np = (zt_pred.float() - ztv.float()).cpu().numpy()[nn_mask][:300]
    dz_true_np = (zt_full.float() - zt_masked_tgt.float()).cpu().numpy()[nn_mask][:300]
    delta_r10 = compute_retrieval_recall_at_k(dz_pred_np, dz_true_np, k=10)
    state_r10 = compute_retrieval_recall_at_k(
        zt_pred.float().cpu().numpy()[nn_mask][:300],
        zt_full.float().cpu().numpy()[nn_mask][:300],
        k=10,
    )
    z_eval = np.concatenate([zv.float().cpu().numpy(), zu.float().cpu().numpy()], axis=0)
    erank, num_rank, std_mean = compute_effective_rank(z_eval)
    return {
        "outcome_acc": round(acc, 4),
        "spearman_rho": round(rho, 4),
        "spearman_rho_expected": round(rho_exp, 4),
        "recall_at_10": round(delta_r10, 4),
        "state_recall_at_10": round(state_r10, 4),
        "effective_rank": round(erank, 2),
        "numerical_rank": num_rank,
        "embed_std_mean": round(std_mean, 4),
    }


class VariationalEIGProxy(nn.Module):
    """GO-CBED proxy: variational latent posterior + EIG surrogate (NO frozen-scorer anchor)."""

    def __init__(
        self,
        ego_dim: int,
        latent_dim: int = 32,
        hidden_dim: int = 96,
        num_rel_types: int = 3,
        num_ancestries: int = 2,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.num_rel_types = int(num_rel_types)
        self.num_ancestries = int(num_ancestries)
        ego_in_pad = align_dim_8(ego_dim)
        self.enc_mu = PaddedSequential(
            ego_dim,
            nn.Linear(ego_in_pad, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.enc_logvar = PaddedSequential(
            ego_dim,
            nn.Linear(ego_in_pad, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.rel_emb = FactorizedEmbedding(num_rel_types, 8)
        self.anc_emb = FactorizedEmbedding(num_ancestries, 4)
        self.out_emb = nn.Embedding(3, 8)

        # Variational posterior update conditioned on edge + outcome
        post_in = latent_dim * 2 + 8 + 4 + 8
        self.post_delta = PaddedSequential(
            post_in,
            nn.Linear(align_dim_8(post_in), hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim * 2),
        )
        outcome_in = latent_dim * 2 + 8 + 4
        self.outcome_head = PaddedSequential(
            outcome_in,
            nn.Linear(align_dim_8(outcome_in), hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 3),
        )
        self.y_head = nn.Linear(latent_dim, 1)

    def set_observed_support(
        self,
        observed_rels: Optional[Sequence[bool] | np.ndarray | torch.Tensor] = None,
        observed_ancestries: Optional[Sequence[bool] | np.ndarray | torch.Tensor] = None,
    ) -> None:
        if observed_rels is not None:
            self.rel_emb.set_observed_mask(observed_rels)
        if observed_ancestries is not None:
            self.anc_emb.set_observed_mask(observed_ancestries)

    @torch.no_grad()
    def zero_unobserved_residuals(self) -> None:
        self.rel_emb.zero_unobserved_residuals()
        self.anc_emb.zero_unobserved_residuals()

    def encode_params(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mu = self.enc_mu(x)
        logvar = self.enc_logvar(x).clamp(-5.0, 2.5)
        return mu, logvar

    def predict_posterior_params(
        self,
        mu_v: torch.Tensor,
        lv_v: torch.Tensor,
        mu_u: torch.Tensor,
        rel: torch.Tensor,
        anc: torch.Tensor,
        outcome_idx: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict post-edit diagonal Gaussian posterior (mu1, lv1) given edge + outcome."""
        r_e = self.rel_emb(rel)
        a_e = self.anc_emb(anc)
        o_e = self.out_emb(outcome_idx)
        upd = self.post_delta(torch.cat([mu_v, mu_u, r_e, a_e, o_e], dim=-1))
        d_mu, d_lv = upd.chunk(2, dim=-1)
        mu1 = mu_v + 0.5 * d_mu
        lv1 = (lv_v + 0.3 * d_lv).clamp(-5.0, 2.5)
        return mu1, lv1

    def binary_entropy_from_gauss(self, mu_y: torch.Tensor, var_y: torch.Tensor) -> torch.Tensor:
        # Probit approximation to expected Bernoulli entropy under Gaussian logit
        with fp32_autocast(mu_y.device):
            mu_f = mu_y.float()
            var_f = var_y.float()
            denom = torch.sqrt(1.0 + (np.pi / 8.0) * var_f.clamp(min=1e-5))
            p = torch.sigmoid(mu_f / denom).clamp(1e-6, 1.0 - 1e-6)
            return -(p * torch.log(p) + (1.0 - p) * torch.log(1.0 - p))

    @torch.no_grad()
    def compute_eig_scores(
        self,
        xv: torch.Tensor,
        xu: torch.Tensor,
        rel: torch.Tensor,
        anc: torch.Tensor,
        use_amp: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute variational EIG scores for candidate queries.

        Returns (eig_scores, predicted_outcome_probs).
        """
        self.eval()
        with amp_autocast(xv.device, use_amp=use_amp):
            mu_v, lv_v = self.encode_params(xv)
            mu_u, _ = self.encode_params(xu)
            var_v = torch.exp(lv_v.float())

            w_norm_sq = (self.y_head.weight.squeeze(0).float() ** 2)
            mu_y0 = self.y_head(mu_v).squeeze(-1)
            var_y0 = (var_v * w_norm_sq).sum(dim=-1)
            h0 = self.binary_entropy_from_gauss(mu_y0, var_y0)

            r_e = self.rel_emb(rel)
            a_e = self.anc_emb(anc)
            p_o = F.softmax(self.outcome_head(torch.cat([mu_v, mu_u, r_e, a_e], dim=-1)).float(), dim=-1)

            exp_h1 = torch.zeros_like(h0)
            for k_idx in range(3):
                o_e = self.out_emb(torch.full_like(rel, k_idx))
                upd = self.post_delta(torch.cat([mu_v, mu_u, r_e, a_e, o_e], dim=-1))
                d_mu, d_lv = upd.chunk(2, dim=-1)
                mu1 = mu_v + 0.5 * d_mu
                var1 = torch.exp((lv_v.float() + 0.3 * d_lv.float()).clamp(-5.0, 2.5))
                mu_y1 = self.y_head(mu1).squeeze(-1)
                var_y1 = (var1 * w_norm_sq).sum(dim=-1)
                h1_k = self.binary_entropy_from_gauss(mu_y1, var_y1)
                exp_h1 += p_o[:, k_idx] * h1_k

        eig = (h0 - exp_h1).float().cpu().numpy()
        return eig, p_o.float().cpu().numpy()


def _gaussian_kl_div(
    mu_tgt: torch.Tensor,
    lv_tgt: torch.Tensor,
    mu_pred: torch.Tensor,
    lv_pred: torch.Tensor,
) -> torch.Tensor:
    """Mean per-dimension KL(N(mu_tgt, exp(lv_tgt)) || N(mu_pred, exp(lv_pred))) in FP32."""
    with fp32_autocast(mu_tgt.device):
        mu_t = mu_tgt.float()
        lv_t = lv_tgt.float()
        mu_p = mu_pred.float()
        lv_p = lv_pred.float()
        var_tgt = torch.exp(lv_t)
        var_pred = torch.exp(lv_p)
        kl = 0.5 * (lv_p - lv_t + (var_tgt + (mu_t - mu_p).pow(2)) / var_pred - 1.0)
        return kl.mean()


def train_go_cbed_proxy(
    model: VariationalEIGProxy,
    train_data: Dict[str, np.ndarray],
    train_gene_ego: np.ndarray,
    train_gene_y: np.ndarray,
    cfg: dict,
    device: torch.device,
    observed_rels: Optional[Sequence[bool] | np.ndarray] = None,
    observed_ancestries: Optional[Sequence[bool] | np.ndarray] = None,
    *,
    train_genes: Optional[np.ndarray] = None,
    forbidden_genes: Optional[np.ndarray] = None,
) -> VariationalEIGProxy:
    """Train variational EIG proxy (GO-CBED) jointly on viability + outcome prediction."""
    if len(train_gene_ego) == 0 or len(train_gene_ego) != len(train_gene_y):
        raise AssertionError(
            f"[train_go_cbed_proxy] invalid train gene arrays: "
            f"ego={len(train_gene_ego)}, y={len(train_gene_y)}"
        )
    if train_genes is not None and forbidden_genes is not None:
        verify_disjoint_splits(
            {"train_genes": train_genes, "forbidden_genes": forbidden_genes},
            require_non_empty=True,
            context="train_go_cbed_proxy",
        )
    model = model.to(device)
    obs_r, obs_a = compute_train_data_support(
        train_data, model.num_rel_types, model.num_ancestries, observed_rels, observed_ancestries
    )
    model.set_observed_support(obs_r, obs_a)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.get("lr", 0.003)), weight_decay=1e-4)
    beta_kl = float(cfg.get("beta_kl", 0.05))
    lambda_post = float(cfg.get("lambda_post", 0.5))
    epochs = int(cfg.get("epochs", 30))
    use_amp = bool(cfg.get("use_amp", True))
    scaler = create_grad_scaler(device, use_amp=use_amp)

    gx = torch.from_numpy(train_gene_ego.astype(np.float32)).to(device)
    gy = torch.from_numpy(train_gene_y.astype(np.float32)).to(device)

    cxv = torch.from_numpy(train_data["cls_xv"]).to(device)
    cxu = torch.from_numpy(train_data["cls_xu"]).to(device)
    crel = torch.from_numpy(train_data["cls_rel"]).to(device)
    canc = torch.from_numpy(train_data["cls_anc"]).to(device)
    cy = torch.from_numpy(outcome_val_to_idx(train_data["cls_outcome"])).to(device)

    has_tr = "tr_xv" in train_data and len(train_data["tr_xv"]) > 0
    if has_tr:
        txv = torch.from_numpy(train_data["tr_xv"]).to(device)
        txv_full = torch.from_numpy(train_data["tr_xv_full"]).to(device)
        txu = torch.from_numpy(train_data["tr_xu"]).to(device)
        trel = torch.from_numpy(train_data["tr_rel"]).to(device)
        tanc = torch.from_numpy(train_data["tr_anc"]).to(device)
        toid = torch.from_numpy(outcome_val_to_idx(train_data["tr_outcome"])).to(device)

    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        with amp_autocast(device, use_amp=use_amp):
            mu_g, lv_g = model.encode_params(gx)
            z_g = mu_g + torch.exp(0.5 * lv_g) * torch.randn_like(mu_g)
            y_loss = F.binary_cross_entropy_with_logits(model.y_head(z_g).squeeze(-1), gy)
            with fp32_autocast(device):
                mu_gf = mu_g.float()
                lv_gf = lv_g.float()
                kl = -0.5 * (1.0 + lv_gf - mu_gf.pow(2) - lv_gf.exp()).sum(dim=-1).mean()

            ic = torch.randint(0, cxv.shape[0], (min(256, cxv.shape[0]),), device=device)
            mu_v, _ = model.encode_params(cxv[ic])
            mu_u, _ = model.encode_params(cxu[ic])
            o_logits = model.outcome_head(
                torch.cat([mu_v, mu_u, model.rel_emb(crel[ic]), model.anc_emb(canc[ic])], dim=-1)
            )
            o_loss = F.cross_entropy(o_logits, cy[ic])

            post_loss = torch.zeros((), device=device)
            if has_tr:
                it = torch.randint(0, txv.shape[0], (min(256, txv.shape[0]),), device=device)
                mu_tv, lv_tv = model.encode_params(txv[it])
                mu_tu, _ = model.encode_params(txu[it])
                mu1, lv1 = model.predict_posterior_params(
                    mu_tv, lv_tv, mu_tu, trel[it], tanc[it], toid[it]
                )
                with torch.no_grad():
                    mu_target, lv_target = model.encode_params(txv_full[it])
                post_loss = _gaussian_kl_div(mu_target, lv_target, mu1, lv1)

            loss = y_loss + beta_kl * kl + 0.5 * o_loss + lambda_post * post_loss
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            opt.step()
        model.zero_unobserved_residuals()

    model.eval()
    return model


def online_update_go_cbed(
    model: VariationalEIGProxy,
    xv_obs: np.ndarray,
    xu_obs: np.ndarray,
    rel_obs: np.ndarray,
    anc_obs: np.ndarray,
    outcome_obs: np.ndarray,
    steps: int = 8,
    device: torch.device = torch.device("cpu"),
    use_amp: bool = True,
    xv_post: Optional[np.ndarray] = None,
    post_xv: Optional[np.ndarray] = None,
) -> None:
    """Simulate GO-CBED joint online variational self-update on revealed edges (surrogate drift)."""
    if len(outcome_obs) == 0:
        return
    if xv_post is None:
        xv_post = post_xv
    if xv_post is None:
        warnings.warn(
            "online_update_go_cbed called without post_xv/xv_post; skipping post_delta/out_emb posterior update.",
            UserWarning,
            stacklevel=2,
        )
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=0.002)
    scaler = create_grad_scaler(device, use_amp=use_amp)
    txv = torch.from_numpy(xv_obs.astype(np.float32)).to(device)
    txu = torch.from_numpy(xu_obs.astype(np.float32)).to(device)
    trel = torch.from_numpy(rel_obs.astype(np.int64)).to(device)
    tanc = torch.from_numpy(anc_obs.astype(np.int64)).to(device)
    ty = torch.from_numpy(outcome_val_to_idx(outcome_obs)).to(device)
    tpost_xv = torch.from_numpy(xv_post.astype(np.float32)).to(device) if xv_post is not None else None
    for _ in range(steps):
        opt.zero_grad()
        with amp_autocast(device, use_amp=use_amp):
            mu_v, lv_v = model.encode_params(txv)
            mu_u, _ = model.encode_params(txu)
            logits = model.outcome_head(
                torch.cat([mu_v, mu_u, model.rel_emb(trel), model.anc_emb(tanc)], dim=-1)
            )
            loss = F.cross_entropy(logits, ty)
            if tpost_xv is not None:
                mu1, lv1 = model.predict_posterior_params(mu_v, lv_v, mu_u, trel, tanc, ty)
                with torch.no_grad():
                    mu_target, lv_target = model.encode_params(tpost_xv)
                loss = loss + 0.5 * _gaussian_kl_div(mu_target, lv_target, mu1, lv1)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            opt.step()
        model.zero_unobserved_residuals()
    model.eval()
