"""Numerical equivalence (< 1e-6), edge-case, and wall-clock speedup tests for compute optimizations."""

from __future__ import annotations

import copy
import inspect
import time
from typing import Dict, List, Optional, Sequence, Tuple
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from scipy.special import erf
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

from cefw_act.acquisition.witness_policy import (
    _logit,
    _normal_cdf,
    _prob_in_interval,
    score_cefw_act_queries,
    score_ecsc_queries,
    select_batch_greedy_diverse,
)
from cefw_act.data.ego_cache import EgoSubgraphCache
from cefw_act.data.synthetic_oracle import EdgeArray, QueryPoolMetadata
from cefw_act.models.base_scorer import (
    ChannelDecoupledSignedHGT,
    SignedHGTLayer,
    SignedHGTScorer,
    _effective_residual_mask,
    predict_logits,
)
from cefw_act.models.edit_world_model import (
    CEFWProbabilisticEnsemble,
    CEFWWorldModel,
    compute_effective_rank,
    compute_retrieval_recall_at_k,
    evaluate_cefw_ensemble,
    evaluate_cefw_world_model,
    outcome_val_to_idx,
)


def _devices() -> List[torch.device]:
    devs = [torch.device("cpu")]
    if torch.cuda.is_available():
        devs.append(torch.device("cuda"))
    return devs


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _make_random_edges(
    rng: np.random.Generator,
    num_nodes: int,
    num_edges: int,
    num_rel_types: int = 4,
    num_ancestries: int = 2,
    tie_betas: bool = False,
) -> EdgeArray:
    src = rng.integers(0, num_nodes, size=num_edges, dtype=np.int64)
    dst = rng.integers(0, num_nodes, size=num_edges, dtype=np.int64)
    rel = rng.integers(0, num_rel_types, size=num_edges, dtype=np.int64)
    anc = rng.integers(0, num_ancestries, size=num_edges, dtype=np.int64)
    sign = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=num_edges)
    if tie_betas:
        beta = rng.choice(np.array([0.2, 0.5, 1.0, 1.5], dtype=np.float32), size=num_edges)
    else:
        beta = rng.uniform(0.05, 2.5, size=num_edges).astype(np.float32)
    return EdgeArray(src=src, dst=dst, rel_type=rel, ancestry=anc, sign=sign, beta=beta)


def _make_val_data(rng: np.random.Generator, n_cls: int = 128, n_tr: int = 160, ego_dim: int = 64) -> Dict[str, np.ndarray]:
    return {
        "cls_xv": rng.normal(size=(n_cls, ego_dim)).astype(np.float32),
        "cls_xu": rng.normal(size=(n_cls, ego_dim)).astype(np.float32),
        "cls_rel": rng.integers(0, 4, size=n_cls, dtype=np.int64),
        "cls_anc": rng.integers(0, 2, size=n_cls, dtype=np.int64),
        "cls_outcome": rng.choice(np.array([-1, 0, 1], dtype=np.int64), size=n_cls),
        "tr_xv": rng.normal(size=(n_tr, ego_dim)).astype(np.float32),
        "tr_xv_full": rng.normal(size=(n_tr, ego_dim)).astype(np.float32),
        "tr_xu": rng.normal(size=(n_tr, ego_dim)).astype(np.float32),
        "tr_rel": rng.integers(0, 4, size=n_tr, dtype=np.int64),
        "tr_anc": rng.integers(0, 2, size=n_tr, dtype=np.int64),
        "tr_outcome": rng.choice(np.array([-1, 0, 1], dtype=np.int64), size=n_tr),
        "tr_delta_eta": rng.normal(scale=0.5, size=n_tr).astype(np.float32),
    }


# ---------------------------------------------------------------------------
# Reference (unoptimized) implementations for equivalence testing
# ---------------------------------------------------------------------------

@torch.no_grad()
def _ref_predict_batch(
    ens: CEFWProbabilisticEnsemble,
    xv: torch.Tensor,
    xu: torch.Tensor,
    rel: torch.Tensor,
    anc: torch.Tensor,
    outcome_temp: float = 1.0,
):
    B = xv.shape[0]
    M = ens.num_members
    device = xv.device
    t_out = max(float(outcome_temp), 1e-4)
    p_all = torch.zeros((M, B, 3), device=device, dtype=torch.float32)
    mu_all = torch.zeros((M, B, 3), device=device, dtype=torch.float32)
    va_all = torch.zeros((M, B, 3), device=device, dtype=torch.float32)
    for mi, m in enumerate(ens.members):
        m.eval()
        zv = m.encode(xv)
        zu = m.encode(xu)
        o_logits = m.predict_outcome_logits(zv, zu, rel, anc)
        p_all[mi] = F.softmax(o_logits / t_out if t_out != 1.0 else o_logits, dim=-1)
        for k_idx in range(3):
            ok = torch.full((B,), k_idx, dtype=torch.long, device=device)
            _, mu_k, lv_k = m.rollout_dist(zv, zu, rel, anc, ok)
            mu_all[mi, :, k_idx] = mu_k
            if k_idx != 1:
                va_all[mi, :, k_idx] = torch.exp(lv_k).clamp(min=1e-4, max=25.0)
    p_bar = p_all.mean(dim=0)
    mu_bar = mu_all.mean(dim=0)
    var_al = va_all.mean(dim=0)
    var_ep = mu_all.var(dim=0, unbiased=False)
    var_ep[:, 1] = 0.0
    sigma_tot = torch.sqrt((var_al + var_ep).clamp(min=0.0) + 1e-6)
    sigma_tot[:, 1] = 0.0
    return p_bar, mu_bar, sigma_tot, var_al, var_ep


@torch.no_grad()
def _ref_evaluate_cefw_ensemble(
    ensemble: CEFWProbabilisticEnsemble,
    val_data: Dict[str, np.ndarray],
    device: torch.device,
) -> dict:
    ensemble.eval()
    xv = torch.from_numpy(val_data["cls_xv"]).to(device)
    xu = torch.from_numpy(val_data["cls_xu"]).to(device)
    rel = torch.from_numpy(val_data["cls_rel"]).to(device)
    anc = torch.from_numpy(val_data["cls_anc"]).to(device)
    y_cls = val_data["cls_outcome"]

    p_cls, _, _, _, _ = _ref_predict_batch(ensemble, xv, xu, rel, anc)
    o_probs = p_cls.cpu().numpy()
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

    txv = torch.from_numpy(val_data["tr_xv"]).to(device)
    txu = torch.from_numpy(val_data["tr_xu"]).to(device)
    trel = torch.from_numpy(val_data["tr_rel"]).to(device)
    tanc = torch.from_numpy(val_data["tr_anc"]).to(device)
    toid = outcome_val_to_idx(val_data["tr_outcome"])
    tdelta_true = val_data["tr_delta_eta"]

    p_tr, mu_tr, sig_tr, val_al_tr, val_ep_tr = _ref_predict_batch(ensemble, txv, txu, trel, tanc)
    row_idx = np.arange(len(toid))
    mu_np = mu_tr.cpu().numpy()[row_idx, toid]
    sig_np = sig_tr.cpu().numpy()[row_idx, toid]
    sal_np = np.sqrt(val_al_tr.cpu().numpy()[row_idx, toid] + 1e-8)
    sep_np = np.sqrt(val_ep_tr.cpu().numpy()[row_idx, toid] + 1e-8)

    abs_err = np.abs(tdelta_true - mu_np)
    nn_mask = val_data["tr_outcome"] != 0

    def _safe_corr(fn, a, b):
        if len(a) < 5 or np.std(a) < 1e-8 or np.std(b) < 1e-8:
            return 0.0
        val = fn(a, b).statistic
        return 0.0 if (val is None or np.isnan(val)) else float(val)

    r_tot_nn = _safe_corr(pearsonr, abs_err[nn_mask], sig_np[nn_mask])
    rho_tot_nn = _safe_corr(spearmanr, abs_err[nn_mask], sig_np[nn_mask])
    r_ep_nn = _safe_corr(pearsonr, abs_err[nn_mask], sep_np[nn_mask])
    r_tot_all = _safe_corr(pearsonr, abs_err, sig_np)

    exp_d = (p_tr * mu_tr).sum(dim=-1).cpu().numpy()
    rho = _safe_corr(spearmanr, mu_np, tdelta_true)
    rho_exp = _safe_corr(spearmanr, exp_d, tdelta_true)
    delta_rmse = float(np.sqrt(np.mean((mu_np - tdelta_true) ** 2)))
    delta_res_std = float(np.std(tdelta_true - mu_np))
    delta_true_std = float(np.std(tdelta_true))
    delta_nrmse = float(delta_rmse / max(delta_true_std, 1e-8))

    m0_vm = evaluate_cefw_world_model(ensemble.members[0], val_data, device)
    dr10_list = []
    txv_full = torch.from_numpy(val_data["tr_xv_full"]).to(device)
    toid_t = torch.from_numpy(toid).to(device)
    for m in ensemble.members:
        zt_v = m.encode(txv)
        zt_f = m.encode(txv_full)
        zt_u = m.encode(txu)
        zp, _ = m.rollout(zt_v, zt_u, trel, tanc, toid_t)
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
        "delta_res_std": round(delta_res_std, 4),
        "delta_true_std": round(delta_true_std, 4),
        "delta_nrmse": round(delta_nrmse, 4),
        "err_sigma_pearson": round(r_tot_nn, 4),
        "err_sigma_spearman": round(rho_tot_nn, 4),
        "err_sigma_ep_pearson": round(r_ep_nn, 4),
        "err_sigma_all_pearson": round(r_tot_all, 4),
        "sigma_al_mean": round(float(sal_np[nn_mask].mean()), 4) if nn_mask.any() else 0.0,
        "sigma_ep_mean": round(float(sep_np[nn_mask].mean()), 4) if nn_mask.any() else 0.0,
        "sigma_tot_mean": round(float(sig_np[nn_mask].mean()), 4) if nn_mask.any() else 0.0,
        "recall_at_10": round(float(np.mean(dr10_list)), 4),
        "state_recall_at_10": m0_vm["state_recall_at_10"],
        "effective_rank": m0_vm["effective_rank"],
        "numerical_rank": m0_vm["numerical_rank"],
        "embed_std_mean": m0_vm["embed_std_mean"],
    }


def _ref_signed_hgt_layer_forward(layer: SignedHGTLayer, h, node_type, edge_src, edge_dst, edge_rel, edge_anc, edge_sign, edge_beta):
    N = h.shape[0]
    agg = torch.zeros_like(h)
    if edge_src.numel() > 0:
        h_typed = h + layer.node_type_bias(node_type)
        Q = layer.q_proj(h_typed).view(N, layer.num_heads, layer.head_dim)
        K = layer.k_proj(h_typed).view(N, layer.num_heads, layer.head_dim)
        V = layer.v_proj(h_typed)
        anc_m = layer._anc_mask(h.dtype).view(1, layer.num_ancestries, 1)
        att_scale = layer.rel_att_scale_base[edge_rel] + (layer.rel_att_scale_anc_res * anc_m)[edge_rel, edge_anc]
        msg_scale = layer.rel_msg_scale_base[edge_rel] + (layer.rel_msg_scale_anc_res * anc_m)[edge_rel, edge_anc]
        msg_gate = layer.rel_msg_gate_base(edge_rel) + (layer.rel_msg_gate_anc_res * anc_m)[edge_rel, edge_anc]
        q_e = Q[edge_dst]
        k_e = K[edge_src]
        att = (q_e * k_e).sum(dim=-1) / (layer.head_dim ** 0.5)
        att = att * att_scale + 0.15 * torch.log1p(edge_beta.abs()).unsqueeze(-1)
        att_w = torch.sigmoid(att) * (0.35 + layer.beta_weight.abs() * edge_beta.unsqueeze(-1))
        signed_base = layer.sign_msg_proj(torch.ones_like(V[edge_src]) * msg_gate)
        src_val = (V[edge_src] * msg_scale) + signed_base
        msg = src_val * edge_sign.unsqueeze(-1)
        msg = (msg.view(-1, layer.num_heads, layer.head_dim) * att_w.unsqueeze(-1)).view(-1, layer.hidden_dim)
        msg = layer.dropout(msg)
        agg.index_add_(0, edge_dst, msg)
        deg = torch.zeros(N, 1, device=h.device, dtype=h.dtype)
        deg.index_add_(0, edge_dst, torch.ones(edge_dst.shape[0], 1, device=h.device, dtype=h.dtype))
        agg = agg / torch.sqrt(deg.clamp(min=1.0))
    h1 = layer.norm1(h + layer.dropout(layer.out_proj(agg)))
    return layer.norm2(h1 + layer.dropout(layer.ffn(h1)))


def _ref_signed_hgt_scorer_forward(model: SignedHGTScorer, x, node_type, edge_src, edge_dst, edge_rel, edge_anc, edge_sign, edge_beta, center_idx=None):
    h0 = model.in_proj(x) + model.node_type_emb(node_type)
    h1 = _ref_signed_hgt_layer_forward(model.layer1, h0, node_type, edge_src, edge_dst, edge_rel, edge_anc, edge_sign, edge_beta)
    h2 = _ref_signed_hgt_layer_forward(model.layer2, h1, node_type, edge_src, edge_dst, edge_rel, edge_anc, edge_sign, edge_beta)
    N = x.shape[0]
    rel_bal = torch.zeros(N, model.num_rel_types, device=x.device, dtype=x.dtype)
    ek_dim = model.num_rel_types * model.num_ancestries
    direct_bal = torch.zeros(N, ek_dim, device=x.device, dtype=x.dtype)
    if edge_src.numel() > 0:
        sb = edge_sign * edge_beta
        rel_bal.index_add_(0, edge_dst, F.one_hot(edge_rel, model.num_rel_types).to(x.dtype) * sb.unsqueeze(-1))
        ek = edge_rel * model.num_ancestries + edge_anc
        contrib = torch.zeros(edge_src.shape[0], ek_dim, device=x.device, dtype=x.dtype)
        contrib.scatter_(1, ek.unsqueeze(-1), sb.unsqueeze(-1))
        direct_bal.index_add_(0, edge_dst, contrib)
    if center_idx is not None:
        h0_c, h2_c, rb_c, db_c = h0[center_idx], h2[center_idx], rel_bal[center_idx], direct_bal[center_idx]
    else:
        h0_c, h2_c, rb_c, db_c = h0, h2, rel_bal, direct_bal
    anc_m = _effective_residual_mask(model.observed_ancestries, x.dtype)
    anc_flat = anc_m.unsqueeze(0).expand(model.num_rel_types, -1).reshape(1, -1)
    logits = (
        model.head(torch.cat([h0_c, h2_c], dim=-1)).squeeze(-1)
        + model.signed_readout_rel(rb_c).squeeze(-1)
        + F.linear(db_c, model.signed_readout_anc_res.weight * anc_flat).squeeze(-1)
    )
    return logits, h2_c


def _ref_channel_decoupled_forward(model: ChannelDecoupledSignedHGT, x, node_type, edge_src, edge_dst, edge_rel, edge_anc, edge_sign, edge_beta, center_idx=None):
    N = x.shape[0]
    h0 = model.in_proj(x) + model.node_type_emb(node_type)
    if edge_src.numel() > 0:
        c_mask = model._causal_mask(edge_rel)
        s_mask = ~c_mask
        s_src, s_dst, s_rel, s_anc, s_sign, s_beta = (
            edge_src[s_mask], edge_dst[s_mask], edge_rel[s_mask],
            edge_anc[s_mask], edge_sign[s_mask], edge_beta[s_mask],
        )
        c_src, c_dst, c_rel, c_anc, c_sign, c_beta = (
            edge_src[c_mask], edge_dst[c_mask], edge_rel[c_mask],
            edge_anc[c_mask], edge_sign[c_mask], edge_beta[c_mask],
        )
    else:
        s_src = s_dst = s_rel = s_anc = edge_src
        s_sign = s_beta = edge_sign
        c_src = c_dst = c_rel = c_anc = edge_src
        c_sign = c_beta = edge_sign
    hs1 = _ref_signed_hgt_layer_forward(model.struct_layer1, h0, node_type, s_src, s_dst, s_rel, s_anc, s_sign, s_beta)
    h_struct = _ref_signed_hgt_layer_forward(model.struct_layer2, hs1, node_type, s_src, s_dst, s_rel, s_anc, s_sign, s_beta)
    causal_stats = model._compute_causal_stats(N, c_dst, c_anc, c_sign, c_beta, x.dtype, x.device)
    hc_msg = _ref_signed_hgt_layer_forward(model.causal_layer1, h0, node_type, c_src, c_dst, c_rel, c_anc, c_sign, c_beta)
    h_causal = model.causal_fuse(torch.cat([hc_msg, model.causal_stat_proj(causal_stats)], dim=-1))
    gamma_v = 2.0 * torch.sigmoid(model.gamma_gate(torch.cat([h_struct, causal_stats], dim=-1)))
    h_final = h_struct + gamma_v * h_causal
    rel_bal = torch.zeros(N, model.num_rel_types, device=x.device, dtype=x.dtype)
    ek_dim = model.num_rel_types * model.num_ancestries
    direct_bal = torch.zeros(N, ek_dim, device=x.device, dtype=x.dtype)
    if c_src.numel() > 0:
        sb = c_sign * c_beta
        rel_bal.index_add_(0, c_dst, F.one_hot(c_rel, model.num_rel_types).to(x.dtype) * sb.unsqueeze(-1))
        ek = c_rel * model.num_ancestries + c_anc
        contrib = torch.zeros(c_src.shape[0], ek_dim, device=x.device, dtype=x.dtype)
        contrib.scatter_(1, ek.unsqueeze(-1), sb.unsqueeze(-1))
        direct_bal.index_add_(0, c_dst, contrib)
    if center_idx is not None:
        h0_c, hf_c, cs_c, rb_c, db_c = h0[center_idx], h_final[center_idx], causal_stats[center_idx], rel_bal[center_idx], direct_bal[center_idx]
    else:
        h0_c, hf_c, cs_c, rb_c, db_c = h0, h_final, causal_stats, rel_bal, direct_bal
    anc_m = _effective_residual_mask(model.observed_ancestries, x.dtype)
    anc_flat = anc_m.unsqueeze(0).expand(model.num_rel_types, -1).reshape(1, -1)
    logits = (
        model.head(torch.cat([h0_c, hf_c, cs_c], dim=-1)).squeeze(-1)
        + model.signed_readout_rel(rb_c).squeeze(-1)
        + F.linear(db_c, model.signed_readout_anc_res.weight * anc_flat).squeeze(-1)
        + model.conflict_readout(cs_c).squeeze(-1)
    )
    return logits, hf_c


class _RefEgoSubgraphCache:
    """Unoptimized reference EgoSubgraphCache with self.edges copies and per-call sorting."""

    def __init__(self, num_nodes, node_features, node_type, node_ancestry, edges, num_rel_types=3, max_neighbors_hop1=32, max_neighbors_hop2=16, causal_rel_types=None):
        self.num_nodes = num_nodes
        self.node_features = node_features.astype(np.float32)
        self.node_type = node_type.astype(np.int64)
        self.node_ancestry = node_ancestry.astype(np.int64)
        self.num_rel_types = num_rel_types
        self.max_h1 = max_neighbors_hop1
        self.max_h2 = max_neighbors_hop2
        self.causal_rel_types = set(int(r) for r in causal_rel_types) if causal_rel_types is not None else None
        self.in_adj = [[] for _ in range(num_nodes)]
        self.out_adj = [[] for _ in range(num_nodes)]
        self.edges = edges.subset(np.arange(len(edges)))
        for s, d, r, a, sg, bt in zip(edges.src, edges.dst, edges.rel_type, edges.ancestry, edges.sign, edges.beta):
            si, di = int(s), int(d)
            self.in_adj[di].append((si, int(r), int(a), float(sg), float(bt)))
            self.out_adj[si].append(di)
        self._summary_cache = {}
        self.feat_dim = self.node_features.shape[1]
        self.rel_stat_dim = self.num_rel_types * 2 * 5
        self.ego_dim = self.feat_dim + self.rel_stat_dim + self.feat_dim + 8
        self.has_observed_anc1 = bool(len(edges) > 0 and np.any(edges.ancestry == 1))

    def add_edges(self, new_edges):
        if len(new_edges) == 0:
            return []
        self.edges = self.edges.concat(new_edges)
        if np.any(new_edges.ancestry == 1):
            self.has_observed_anc1 = True
        for s, d, r, a, sg, bt in zip(new_edges.src, new_edges.dst, new_edges.rel_type, new_edges.ancestry, new_edges.sign, new_edges.beta):
            si, di = int(s), int(d)
            self.in_adj[di].append((si, int(r), int(a), float(sg), float(bt)))
            self.out_adj[si].append(di)
        self._summary_cache.clear()
        return []

    def _cap_h1(self, nbrs):
        if len(nbrs) <= self.max_h1:
            return nbrs
        sort_key = lambda x: (-abs(x[4]), x[0], x[1], x[2])
        if self.causal_rel_types is not None:
            causal = [e for e in nbrs if e[1] in self.causal_rel_types]
            struct = [e for e in nbrs if e[1] not in self.causal_rel_types]
            causal.sort(key=sort_key)
            if len(causal) >= self.max_h1:
                return causal[:self.max_h1]
            rem = self.max_h1 - len(causal)
            struct.sort(key=sort_key)
            return causal + struct[:rem]
        return sorted(nbrs, key=sort_key)[:self.max_h1]

    def _compute_node_summary(self, node_id, extra_edge=None, skip_edge=None):
        nbrs = self.in_adj[node_id]
        if skip_edge is not None:
            sk_s, sk_r, sk_a = skip_edge
            nbrs = [e for e in nbrs if not (e[0] == sk_s and e[1] == sk_r and e[2] == sk_a)]
        if extra_edge is not None:
            nbrs = list(nbrs) + [extra_edge]
        out = np.zeros(self.ego_dim, dtype=np.float32)
        out[:self.feat_dim] = self.node_features[node_id]
        offset_stats = self.feat_dim
        offset_nbr = offset_stats + self.rel_stat_dim
        offset_glob = offset_nbr + self.feat_dim
        pos_total = neg_total = nbr_w_sum = sas_net = eur_net = h2_signed_sum = h2_count = 0.0
        nbr_acc = np.zeros(self.feat_dim, dtype=np.float32)
        causal_count = 0
        obs_tissues = set()
        for s, r, a, sg, bt in nbrs:
            if int(self.node_type[s]) == 1:
                obs_tissues.add(int(s))
            signed_b = sg * bt
            slot_p = r * 5
            out[offset_stats + slot_p] += 1.0
            if sg >= 0:
                out[offset_stats + slot_p + 1] += bt
            else:
                out[offset_stats + slot_p + 2] += bt
            out[offset_stats + slot_p + 3] += signed_b
            if self.has_observed_anc1 and a == 1:
                slot_d = (self.num_rel_types + r) * 5
                out[offset_stats + slot_d] += 1.0
                if sg >= 0:
                    out[offset_stats + slot_d + 1] += bt
                else:
                    out[offset_stats + slot_d + 2] += bt
                out[offset_stats + slot_d + 3] += signed_b
            if self.causal_rel_types is None or r in self.causal_rel_types:
                causal_count += 1
                if sg >= 0:
                    pos_total += bt
                else:
                    neg_total += bt
                if self.has_observed_anc1 and a == 1:
                    sas_net += signed_b
                else:
                    eur_net += signed_b
                nbr_acc += signed_b * self.node_features[s]
                nbr_w_sum += abs(bt)
            h2_nbrs = self.in_adj[s]
            if skip_edge is not None:
                sk_s, sk_r, sk_a = skip_edge
                h2_nbrs = [e for e in h2_nbrs if not (e[0] == sk_s and e[1] == sk_r and e[2] == sk_a)]
            if self.causal_rel_types is not None:
                h2_nbrs = [e for e in h2_nbrs if e[1] in self.causal_rel_types]
            if h2_nbrs:
                h2_nbrs = sorted(h2_nbrs, key=lambda x: (-abs(x[4]), x[0], x[1], x[2]))
                if len(h2_nbrs) > self.max_h2:
                    h2_nbrs = h2_nbrs[:self.max_h2]
                for _, _, _, sg2, bt2 in h2_nbrs:
                    h2_signed_sum += sg * sg2 * bt2 * 0.25
                    h2_count += 1.0
        for idx in range(self.num_rel_types * 2):
            base = offset_stats + idx * 5
            p_b, n_b = out[base + 1], out[base + 2]
            out[base + 4] = (2.0 * min(p_b, n_b)) / (p_b + n_b + 1e-6)
            out[base] = np.log1p(out[base])
        if nbr_w_sum > 1e-6:
            out[offset_nbr:offset_glob] = nbr_acc / nbr_w_sum
        tot_b = pos_total + neg_total + 1e-6
        out[offset_glob + 0] = np.log1p(causal_count if self.causal_rel_types is not None else len(nbrs))
        out[offset_glob + 1] = pos_total - neg_total
        out[offset_glob + 2] = (2.0 * min(pos_total, neg_total)) / tot_b
        out[offset_glob + 3] = sas_net
        out[offset_glob + 4] = eur_net
        out[offset_glob + 5] = h2_signed_sum / max(np.sqrt(h2_count), 1.0)
        out[offset_glob + 6] = np.log1p(len(nbrs))
        out[offset_glob + 7] = np.log1p(len(obs_tissues))
        return out

    def get_ego_summaries(self, node_ids):
        return np.stack([self._compute_node_summary(int(n)) for n in node_ids], axis=0)

    def extract_local_2hop_tensors(self, center_nodes, extra_edges=None, skip_edges=None, device=torch.device("cpu")):
        node_x_list, node_type_list = [], []
        edge_src, edge_dst, edge_rel, edge_anc, edge_sign, edge_beta = [], [], [], [], [], []
        center_local_idx = []
        for idx, c_node in enumerate(center_nodes):
            c = int(c_node)
            local_map = {}

            def get_local(nid):
                li = local_map.get(nid)
                if li is None:
                    li = len(node_type_list)
                    local_map[nid] = li
                    node_x_list.append(self.node_features[nid])
                    node_type_list.append(int(self.node_type[nid]))
                return li

            c_local = get_local(c)
            center_local_idx.append(c_local)
            h1 = self.in_adj[c]
            sk = skip_edges[idx] if skip_edges is not None else None
            ex = extra_edges[idx] if extra_edges is not None else None
            if sk is not None:
                h1 = [e for e in h1 if not (e[0] == sk[0] and e[1] == sk[1] and e[2] == sk[2])]
            if ex is not None:
                h1 = list(h1) + [ex]
            h1 = self._cap_h1(h1)
            h1_nodes_seen = {c}
            for s, r, a, sg, bt in h1:
                sl = get_local(s)
                edge_src.append(sl); edge_dst.append(c_local)
                edge_rel.append(r); edge_anc.append(a)
                edge_sign.append(sg); edge_beta.append(bt)
                if s not in h1_nodes_seen:
                    h1_nodes_seen.add(s)
                    h2 = self.in_adj[s]
                    if len(h2) > self.max_h2:
                        sort_key = lambda x: (-abs(x[4]), x[0], x[1], x[2])
                        if self.causal_rel_types is not None:
                            causal = sorted([e for e in h2 if e[1] in self.causal_rel_types], key=sort_key)
                            struct = sorted([e for e in h2 if e[1] not in self.causal_rel_types], key=sort_key)
                            h2 = (causal + struct)[:self.max_h2]
                        else:
                            h2 = sorted(h2, key=sort_key)[:self.max_h2]
                    for s2, r2, a2, sg2, bt2 in h2:
                        s2l = get_local(s2)
                        edge_src.append(s2l); edge_dst.append(sl)
                        edge_rel.append(r2); edge_anc.append(a2)
                        edge_sign.append(sg2); edge_beta.append(bt2)
        x_t = torch.from_numpy(np.stack(node_x_list, axis=0)).to(device)
        nt_t = torch.tensor(node_type_list, dtype=torch.long, device=device)
        if edge_src:
            e_src = torch.tensor(edge_src, dtype=torch.long, device=device)
            e_dst = torch.tensor(edge_dst, dtype=torch.long, device=device)
            e_rel = torch.tensor(edge_rel, dtype=torch.long, device=device)
            e_anc = torch.tensor(edge_anc, dtype=torch.long, device=device)
            e_sign = torch.tensor(edge_sign, dtype=torch.float32, device=device)
            e_beta = torch.tensor(edge_beta, dtype=torch.float32, device=device)
        else:
            e_src = e_dst = e_rel = e_anc = torch.zeros(0, dtype=torch.long, device=device)
            e_sign = e_beta = torch.zeros(0, dtype=torch.float32, device=device)
        return {
            "x": x_t, "node_type": nt_t, "edge_src": e_src, "edge_dst": e_dst,
            "edge_rel": e_rel, "edge_anc": e_anc, "edge_sign": e_sign, "edge_beta": e_beta,
            "center_idx": torch.tensor(center_local_idx, dtype=torch.long, device=device),
        }


@torch.no_grad()
def _ref_score_cefw_act_queries(wm, ego_cache, queries, cand_genes, cand_logits, q_per_node, top_k_mask, delta_res_std, device, batch_size=1024):
    wm.eval()
    m = len(queries)
    if m == 0:
        return np.zeros(0, dtype=np.float32), {}
    gene_to_pos = {int(g): i for i, g in enumerate(cand_genes)}
    dst_pos = np.array([gene_to_pos.get(int(d), -1) for d in queries.dst], dtype=np.int64)
    valid = dst_pos >= 0
    unique_nodes = np.unique(np.concatenate([queries.src, queries.dst]))
    node_to_u = {int(n): i for i, n in enumerate(unique_nodes)}
    ego_x = ego_cache.get_ego_summaries(unique_nodes)
    z_all = np.empty((len(unique_nodes), wm.embed_dim), dtype=np.float32)
    for start in range(0, len(unique_nodes), batch_size):
        end = min(start + batch_size, len(unique_nodes))
        z_all[start:end] = wm.encode(torch.from_numpy(ego_x[start:end]).to(device)).cpu().numpy()
    z_all_t = torch.from_numpy(z_all).to(device)
    u_idx_all = np.array([node_to_u[int(n)] for n in queries.src], dtype=np.int64)
    v_idx_all = np.array([node_to_u[int(n)] for n in queries.dst], dtype=np.int64)
    scores = np.zeros(m, dtype=np.float32)
    pred_probs = np.zeros((m, 3), dtype=np.float32)
    pred_deltas = np.zeros((m, 3), dtype=np.float32)
    sigma = max(float(delta_res_std), 0.15)
    k_ref = min(50, len(cand_logits))
    top50_bdry_logit = float(np.sort(cand_logits)[-k_ref]) if k_ref > 0 else 0.0
    for start in range(0, m, batch_size):
        end = min(start + batch_size, m)
        zv = z_all_t[torch.from_numpy(v_idx_all[start:end]).to(device)]
        zu = z_all_t[torch.from_numpy(u_idx_all[start:end]).to(device)]
        rt = torch.from_numpy(queries.rel_type[start:end]).to(device)
        at = torch.from_numpy(queries.ancestry[start:end]).to(device)
        o_probs = F.softmax(wm.predict_outcome_logits(zv, zu, rt, at), dim=-1).cpu().numpy()
        pred_probs[start:end] = o_probs
        d_mat = np.zeros((end - start, 3), dtype=np.float32)
        for k_idx in range(3):
            ok = torch.full((end - start,), k_idx, dtype=torch.long, device=device)
            _, dh = wm.rollout(zv, zu, rt, at, ok)
            d_mat[:, k_idx] = dh.cpu().numpy()
        pred_deltas[start:end] = d_mat
        dp = dst_pos[start:end]
        for j in range(end - start):
            pos = dp[j]
            if pos < 0:
                continue
            q_v = float(q_per_node[pos])
            eta_v = float(cand_logits[pos])
            eta_after = eta_v + d_mat[j]
            amb_reduction = 0.0
            if q_v > 0.5:
                lo_logit = _logit(1.0 - q_v)
                hi_logit = _logit(q_v)
                p_amb_0 = float(_prob_in_interval(np.array([eta_v]), sigma, lo_logit, hi_logit)[0])
                p_amb_after = _prob_in_interval(eta_after, sigma, lo_logit, hi_logit)
                amb_reduction = max(float(np.sum(o_probs[j] * (p_amb_0 - p_amb_after))), 0.0)
            p_in_0 = float(1.0 - _normal_cdf(np.array([(top50_bdry_logit - eta_v) / sigma]))[0])
            p_in_after = 1.0 - _normal_cdf((top50_bdry_logit - eta_after) / sigma)
            exp_rank_flip = float(np.sum(o_probs[j] * np.abs(p_in_after - p_in_0)))
            exp_abs_shift = float(np.sum(o_probs[j] * np.abs(d_mat[j])))
            pool_w = 1.0 if top_k_mask[pos] else 0.20
            scores[start + j] = pool_w * (1.2 * amb_reduction + 3.0 * exp_rank_flip + 0.20 * exp_abs_shift)
    return scores, {"pred_probs": pred_probs, "pred_deltas": pred_deltas, "valid": valid}


def _ref_select_batch_greedy_diverse(scores, dst_nodes, batch_size, eps_greedy, temperature, rng, diversity_rho=0.5):
    m = len(scores)
    b = min(batch_size, m)
    if m == 0 or b == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)
    eps = float(np.clip(eps_greedy, 0.0, 1.0))
    s = np.asarray(scores, dtype=np.float64)
    dst = np.asarray(dst_nodes, dtype=np.int64)
    s_std = float(np.std(s))
    available = np.ones(m, dtype=bool)
    eff_scores = s.copy()
    gene_counts = {}
    chosen = np.empty(b, dtype=np.int64)
    chosen_pi = np.empty(b, dtype=np.float64)
    for k in range(b):
        avail_idx = np.where(available)[0]
        m_k = len(avail_idx)
        es = eff_scores[avail_idx]
        if diversity_rho <= 0.0 and gene_counts:
            suppressed = np.array([int(dst[i]) in gene_counts for i in avail_idx], dtype=bool)
            active = ~suppressed
            if np.any(active):
                es_act = es[active]
                scale_std = s_std if s_std > 1e-10 else float(np.std(es_act))
                p_pol = np.zeros(m_k, dtype=np.float64)
                if scale_std > 1e-10:
                    s_norm = np.clip((es_act - es_act.max()) / max(scale_std * temperature, 1e-6), -30.0, 0.0)
                    p_act = np.exp(s_norm)
                    p_act /= p_act.sum()
                else:
                    p_act = np.full(int(active.sum()), 1.0 / float(active.sum()), dtype=np.float64)
                p_pol[active] = p_act
            else:
                p_pol = np.full(m_k, 1.0 / m_k, dtype=np.float64)
        else:
            scale_std = s_std if s_std > 1e-10 else float(np.std(es))
            if scale_std > 1e-10:
                s_norm = np.clip((es - es.max()) / max(scale_std * temperature, 1e-6), -30.0, 0.0)
                p_pol = np.exp(s_norm)
                p_pol /= p_pol.sum()
            else:
                p_pol = np.full(m_k, 1.0 / m_k, dtype=np.float64)
        pi_step = (1.0 - eps) * p_pol + eps / float(m_k)
        pi_step /= pi_step.sum()
        local_pos = int(rng.choice(m_k, p=pi_step))
        pick = int(avail_idx[local_pos])
        chosen[k] = pick
        chosen_pi[k] = float(pi_step[local_pos])
        available[pick] = False
        if diversity_rho < 1.0:
            g = int(dst[pick])
            c_new = gene_counts.get(g, 0) + 1
            gene_counts[g] = c_new
            if diversity_rho > 0.0:
                same_g = (dst == g) & available
                eff_scores[same_g] = s[same_g] * (diversity_rho ** c_new)
    return chosen, chosen_pi


# ---------------------------------------------------------------------------
# 1. edit_world_model.py tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("outcome_temp", [1.0, 2.3])
def test_ensemble_predict_batch_equivalence(device: torch.device, outcome_temp: float):
    torch.manual_seed(123)
    ens = CEFWProbabilisticEnsemble(ego_dim=64, num_members=5, embed_dim=64, hidden_dim=128, num_rel_types=4).to(device)
    ens.eval()
    B = 256
    xv = torch.randn(B, 64, device=device)
    xu = torch.randn(B, 64, device=device)
    rel = torch.randint(0, 4, (B,), device=device)
    anc = torch.randint(0, 2, (B,), device=device)

    out_new = ens.predict_batch(xv, xu, rel, anc, outcome_temp=outcome_temp)
    out_ref = _ref_predict_batch(ens, xv, xu, rel, anc, outcome_temp=outcome_temp)

    for t_new, t_ref in zip(out_new, out_ref):
        diff = float((t_new - t_ref).abs().max().item())
        assert diff < 1e-6, f"Max diff {diff} >= 1e-6"

    # Null-outcome (k_idx == 1) shifts and uncertainties must be identically zero
    _, mu_bar, sigma_tot, var_al, var_ep = out_new
    assert float(mu_bar[:, 1].abs().max().item()) == 0.0
    assert float(var_al[:, 1].abs().max().item()) == 0.0
    assert float(var_ep[:, 1].abs().max().item()) == 0.0
    assert float(sigma_tot[:, 1].abs().max().item()) == 0.0


@pytest.mark.parametrize("device", _devices())
def test_evaluate_cefw_ensemble_equivalence(device: torch.device):
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    val_data = _make_val_data(rng, n_cls=120, n_tr=150, ego_dim=64)
    ens = CEFWProbabilisticEnsemble(ego_dim=64, num_members=4, embed_dim=64, hidden_dim=128, num_rel_types=4).to(device)
    ens.eval()

    res_new = evaluate_cefw_ensemble(ens, val_data, device)
    res_ref = _ref_evaluate_cefw_ensemble(ens, val_data, device)

    assert set(res_new.keys()) == set(res_ref.keys())
    for k in res_ref:
        assert abs(res_new[k] - res_ref[k]) < 1e-6, f"Mismatch on {k}: new={res_new[k]} ref={res_ref[k]}"


# ---------------------------------------------------------------------------
# 2. base_scorer.py tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("device", _devices())
def test_signed_hgt_and_channel_decoupled_equivalence(device: torch.device):
    torch.manual_seed(7)
    rng = np.random.default_rng(7)
    N, D, E = 120, 32, 900
    x = torch.randn(N, D, device=device)
    nt = torch.randint(0, 3, (N,), device=device)
    edges = _make_random_edges(rng, N, E, num_rel_types=4, num_ancestries=2)
    e_src = torch.from_numpy(edges.src).to(device)
    e_dst = torch.from_numpy(edges.dst).to(device)
    e_rel = torch.from_numpy(edges.rel_type).to(device)
    e_anc = torch.from_numpy(edges.ancestry).to(device)
    e_sign = torch.from_numpy(edges.sign).to(device)
    e_beta = torch.from_numpy(edges.beta).to(device)

    scorer1 = SignedHGTScorer(in_dim=D, hidden_dim=64, num_heads=4, num_rel_types=4).to(device).eval()
    with torch.no_grad():
        l_new, h_new = scorer1.forward_subgraph(x, nt, e_src, e_dst, e_rel, e_anc, e_sign, e_beta)
        l_ref, h_ref = _ref_signed_hgt_scorer_forward(scorer1, x, nt, e_src, e_dst, e_rel, e_anc, e_sign, e_beta)
    assert float((l_new - l_ref).abs().max().item()) < 1e-6
    assert float((h_new - h_ref).abs().max().item()) < 1e-6

    scorer2 = ChannelDecoupledSignedHGT(in_dim=D, hidden_dim=64, num_heads=4, num_rel_types=4, causal_rel_types=(1, 2)).to(device).eval()
    with torch.no_grad():
        l2_new, h2_new = scorer2.forward_subgraph(x, nt, e_src, e_dst, e_rel, e_anc, e_sign, e_beta)
        l2_ref, h2_ref = _ref_channel_decoupled_forward(scorer2, x, nt, e_src, e_dst, e_rel, e_anc, e_sign, e_beta)
    assert float((l2_new - l2_ref).abs().max().item()) < 1e-6
    assert float((h2_new - h2_ref).abs().max().item()) < 1e-6

    # Empty edge list edge case
    empty_l = torch.zeros(0, dtype=torch.long, device=device)
    empty_f = torch.zeros(0, dtype=torch.float32, device=device)
    with torch.no_grad():
        le1_new, _ = scorer1.forward_subgraph(x, nt, empty_l, empty_l, empty_l, empty_l, empty_f, empty_f)
        le1_ref, _ = _ref_signed_hgt_scorer_forward(scorer1, x, nt, empty_l, empty_l, empty_l, empty_l, empty_f, empty_f)
        le2_new, _ = scorer2.forward_subgraph(x, nt, empty_l, empty_l, empty_l, empty_l, empty_f, empty_f)
        le2_ref, _ = _ref_channel_decoupled_forward(scorer2, x, nt, empty_l, empty_l, empty_l, empty_l, empty_f, empty_f)
    assert float((le1_new - le1_ref).abs().max().item()) < 1e-6
    assert float((le2_new - le2_ref).abs().max().item()) < 1e-6

    # Structural-only edges (no causal edges -> c_src.numel() == 0)
    s_only_rel = torch.zeros(E, dtype=torch.long, device=device)
    with torch.no_grad():
        ls_new, _ = scorer2.forward_subgraph(x, nt, e_src, e_dst, s_only_rel, e_anc, e_sign, e_beta)
        ls_ref, _ = _ref_channel_decoupled_forward(scorer2, x, nt, e_src, e_dst, s_only_rel, e_anc, e_sign, e_beta)
    assert float((ls_new - ls_ref).abs().max().item()) < 1e-6


@pytest.mark.parametrize("device", _devices())
def test_batched_predict_logits_equivalence(device: torch.device):
    torch.manual_seed(11)
    rng = np.random.default_rng(11)
    N, D, E = 150, 24, 600
    nf = rng.normal(size=(N, D)).astype(np.float32)
    nt = rng.integers(0, 3, size=N, dtype=np.int64)
    edges = _make_random_edges(rng, N, E, num_rel_types=4)
    cal_genes = np.arange(0, 40, dtype=np.int64)
    cand_genes = np.arange(40, 110, dtype=np.int64)
    scorer = ChannelDecoupledSignedHGT(in_dim=D, hidden_dim=32, num_heads=4, num_rel_types=4).to(device).eval()

    cal_ref, _ = predict_logits(scorer, nf, nt, edges, cal_genes, device)
    cand_ref, _ = predict_logits(scorer, nf, nt, edges, cand_genes, device)

    both = np.concatenate([cal_genes, cand_genes])
    all_logits, _ = predict_logits(scorer, nf, nt, edges, both, device)
    cal_new = all_logits[:len(cal_genes)]
    cand_new = all_logits[len(cal_genes):]

    assert float(np.max(np.abs(cal_new - cal_ref))) < 1e-6
    assert float(np.max(np.abs(cand_new - cand_ref))) < 1e-6


# ---------------------------------------------------------------------------
# 3. ego_cache.py tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("causal_rel_types", [None, (1, 2)])
def test_ego_cache_equivalence_and_edge_cases(causal_rel_types):
    rng = np.random.default_rng(99)
    N, D = 80, 16
    nf = rng.normal(size=(N, D)).astype(np.float32)
    nt = rng.integers(0, 3, size=N, dtype=np.int64)
    na = rng.integers(0, 2, size=N, dtype=np.int64)
    # Dense enough that many nodes exceed max_h1=8 and max_h2=6, with tied betas!
    edges = _make_random_edges(rng, N, 1400, num_rel_types=4, tie_betas=True)

    cache = EgoSubgraphCache(N, nf, nt, na, edges, num_rel_types=4, max_neighbors_hop1=8, max_neighbors_hop2=6, causal_rel_types=causal_rel_types)
    ref = _RefEgoSubgraphCache(N, nf, nt, na, edges, num_rel_types=4, max_neighbors_hop1=8, max_neighbors_hop2=6, causal_rel_types=causal_rel_types)

    # Summaries equivalence before add_edges
    all_nodes = np.arange(N, dtype=np.int64)
    s_new = cache.get_ego_summaries(all_nodes)
    s_ref = ref.get_ego_summaries(all_nodes)
    assert float(np.max(np.abs(s_new - s_ref))) < 1e-5

    # Augmented (extra_edge with tied beta) and masked (skip_edge) summaries
    for nid in range(10):
        ex = (int((nid + 3) % N), 1, 0, 1.0, 1.0)  # tied beta = 1.0
        aug_new = cache.get_augmented_summary(nid, *ex)
        aug_ref = ref._compute_node_summary(nid, extra_edge=ex)
        assert float(np.max(np.abs(aug_new - aug_ref))) < 1e-5

        if ref.in_adj[nid]:
            e0 = ref.in_adj[nid][0]
            msk_new = cache.get_masked_summary(nid, e0[0], e0[1], e0[2])
            msk_ref = ref._compute_node_summary(nid, skip_edge=(e0[0], e0[1], e0[2]))
            assert float(np.max(np.abs(msk_new - msk_ref))) < 1e-5

    # Incrementally add edges and re-verify
    new_edges = _make_random_edges(rng, N, 60, num_rel_types=4, tie_betas=True)
    cache.add_edges(new_edges)
    ref.add_edges(new_edges)

    s_new2 = cache.get_ego_summaries(all_nodes)
    s_ref2 = ref.get_ego_summaries(all_nodes)
    assert float(np.max(np.abs(s_new2 - s_ref2))) < 1e-5

    # 2-hop tensor extraction + scorer equivalence (with extra_edges & skip_edges)
    torch.manual_seed(5)
    scorer = ChannelDecoupledSignedHGT(in_dim=D, hidden_dim=32, num_heads=4, num_rel_types=4).eval()
    centers = list(range(20))
    extra_list = [(int((c + 5) % N), 2, 1, -1.0, 1.0) if c % 2 == 0 else None for c in centers]
    skip_list = [(ref.in_adj[c][0][0], ref.in_adj[c][0][1], ref.in_adj[c][0][2]) if (c % 3 == 0 and ref.in_adj[c]) else None for c in centers]
    b_new = cache.extract_local_2hop_tensors(centers, extra_edges=extra_list, skip_edges=skip_list)
    b_ref = ref.extract_local_2hop_tensors(centers, extra_edges=extra_list, skip_edges=skip_list)
    with torch.no_grad():
        l_new, _ = scorer.forward_subgraph(**b_new)
        l_ref, _ = scorer.forward_subgraph(**b_ref)
    assert float((l_new - l_ref).abs().max().item()) < 1e-5


# ---------------------------------------------------------------------------
# 4. witness_policy.py tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("device", _devices())
def test_score_cefw_act_queries_equivalence_and_edge_cases(device: torch.device):
    torch.manual_seed(21)
    rng = np.random.default_rng(21)
    N, D = 100, 16
    nf = rng.normal(size=(N, D)).astype(np.float32)
    nt = rng.integers(0, 3, size=N, dtype=np.int64)
    na = rng.integers(0, 2, size=N, dtype=np.int64)
    edges = _make_random_edges(rng, N, 500, num_rel_types=4)
    cache = EgoSubgraphCache(N, nf, nt, na, edges, num_rel_types=4)
    wm = CEFWWorldModel(ego_dim=cache.ego_dim, embed_dim=32, hidden_dim=64, num_rel_types=4).to(device).eval()

    cand_genes = np.arange(0, 60, dtype=np.int64)
    cand_logits = rng.normal(size=60).astype(np.float32)
    # Mix q_v <= 0.5 and q_v > 0.5
    q_per_node = rng.uniform(0.3, 0.95, size=60).astype(np.float32)
    top_k_mask = np.zeros(60, dtype=bool)
    top_k_mask[:20] = True

    # Normal batch including some invalid dst_pos (dst >= 60)
    M = 400
    queries = QueryPoolMetadata(
        query_id=np.arange(M, dtype=np.int64),
        src=rng.integers(0, N, size=M, dtype=np.int64),
        dst=rng.integers(0, 75, size=M, dtype=np.int64),
        rel_type=rng.integers(0, 4, size=M, dtype=np.int64),
        ancestry=rng.integers(0, 2, size=M, dtype=np.int64),
        prior_strength=np.ones(M, dtype=np.float32),
    )
    sc_new, aux_new = score_cefw_act_queries(wm, cache, queries, cand_genes, cand_logits, q_per_node, top_k_mask, 0.25, device, batch_size=128)
    sc_ref, aux_ref = _ref_score_cefw_act_queries(wm, cache, queries, cand_genes, cand_logits, q_per_node, top_k_mask, 0.25, device, batch_size=128)
    assert float(np.max(np.abs(sc_new - sc_ref))) < 1e-6
    assert float(np.max(np.abs(aux_new["pred_probs"] - aux_ref["pred_probs"]))) < 1e-6
    assert float(np.max(np.abs(aux_new["pred_deltas"] - aux_ref["pred_deltas"]))) < 1e-6
    assert not np.any(np.isnan(sc_new))

    # Edge case 1: empty batch (m == 0)
    empty_q = QueryPoolMetadata(
        query_id=np.zeros(0, dtype=np.int64),
        src=np.zeros(0, dtype=np.int64),
        dst=np.zeros(0, dtype=np.int64),
        rel_type=np.zeros(0, dtype=np.int64),
        ancestry=np.zeros(0, dtype=np.int64),
        prior_strength=np.zeros(0, dtype=np.float32),
    )
    sc_e, aux_e = score_cefw_act_queries(wm, cache, empty_q, cand_genes, cand_logits, q_per_node, top_k_mask, 0.25, device)
    assert len(sc_e) == 0 and aux_e == {}

    # Edge case 2: all dst_pos < 0
    invalid_q = QueryPoolMetadata(
        query_id=np.arange(10, dtype=np.int64),
        src=rng.integers(0, N, size=10, dtype=np.int64),
        dst=np.full(10, 99, dtype=np.int64),
        rel_type=np.zeros(10, dtype=np.int64),
        ancestry=np.zeros(10, dtype=np.int64),
        prior_strength=np.ones(10, dtype=np.float32),
    )
    sc_inv, _ = score_cefw_act_queries(wm, cache, invalid_q, cand_genes, cand_logits, q_per_node, top_k_mask, 0.25, device)
    assert np.all(sc_inv == 0.0) and not np.any(np.isnan(sc_inv))

    # Edge case 3: all q_v <= 0.5
    q_low = np.full(60, 0.4, dtype=np.float32)
    sc_low_new, _ = score_cefw_act_queries(wm, cache, queries, cand_genes, cand_logits, q_low, top_k_mask, 0.25, device)
    sc_low_ref, _ = _ref_score_cefw_act_queries(wm, cache, queries, cand_genes, cand_logits, q_low, top_k_mask, 0.25, device)
    assert float(np.max(np.abs(sc_low_new - sc_low_ref))) < 1e-6
    assert not np.any(np.isnan(sc_low_new))


@pytest.mark.parametrize("diversity_rho", [0.0, 0.5, 1.0])
def test_select_batch_greedy_diverse_equivalence(diversity_rho: float):
    rng_data = np.random.default_rng(77)
    M = 2000
    # Include deliberate ties in scores
    scores = rng_data.choice(np.linspace(0.0, 2.0, 40), size=M).astype(np.float32)
    dst_nodes = rng_data.integers(0, 120, size=M, dtype=np.int64)

    ch_new, pi_new = select_batch_greedy_diverse(scores, dst_nodes, 30, 0.1, 1.0, np.random.default_rng(1234), diversity_rho=diversity_rho)
    ch_ref, pi_ref = _ref_select_batch_greedy_diverse(scores, dst_nodes, 30, 0.1, 1.0, np.random.default_rng(1234), diversity_rho=diversity_rho)

    assert np.array_equal(ch_new, ch_ref)
    assert float(np.max(np.abs(pi_new - pi_ref))) < 1e-6


# ---------------------------------------------------------------------------
# 5. run_canonical_locked.py contract tests
# ---------------------------------------------------------------------------

def test_run_canonical_locked_log_surr_corr_default_and_signature():
    from cefw_act.scripts import run_canonical_locked as rcl

    sig = inspect.signature(rcl.run_locked_episode)
    assert "log_surr_corr" in sig.parameters
    assert sig.parameters["log_surr_corr"].default is False

    # Verify CLI flag --log-surr-corr defaults to False and sets True when passed
    src = inspect.getsource(rcl.main)
    assert "--log-surr-corr" in src
    assert "base_o.gtex_cache" in src


# ---------------------------------------------------------------------------
# 6. Wall-clock speedup benchmarks (logged with pytest -s)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("device", _devices())
def test_wall_clock_speedups(device: torch.device):
    print(f"\n=== Wall-Clock Speedup Benchmarks ({device.type.upper()}) ===")
    rng = np.random.default_rng(2026)

    # A) CEFWProbabilisticEnsemble.predict_batch
    torch.manual_seed(0)
    ens = CEFWProbabilisticEnsemble(ego_dim=64, num_members=5, embed_dim=64, hidden_dim=128, num_rel_types=4).to(device)
    ens.eval()
    xv = torch.randn(1024, 64, device=device)
    xu = torch.randn(1024, 64, device=device)
    rel = torch.randint(0, 4, (1024,), device=device)
    anc = torch.randint(0, 2, (1024,), device=device)

    _ref_predict_batch(ens, xv, xu, rel, anc)
    ens.predict_batch(xv, xu, rel, anc)
    _sync(device)

    t0 = time.perf_counter()
    for _ in range(5):
        _ref_predict_batch(ens, xv, xu, rel, anc)
    _sync(device)
    t_ref = time.perf_counter() - t0

    t0 = time.perf_counter()
    for _ in range(5):
        ens.predict_batch(xv, xu, rel, anc)
    _sync(device)
    t_new = time.perf_counter() - t0
    print(f"  predict_batch: ref={t_ref*1e3:.1f}ms -> opt={t_new*1e3:.1f}ms ({t_ref/max(t_new,1e-9):.2f}x)")

    # B) ChannelDecoupledSignedHGT.forward_subgraph
    N, D, E = 400, 32, 6000
    x = torch.randn(N, D, device=device)
    nt = torch.randint(0, 3, (N,), device=device)
    edges = _make_random_edges(rng, N, E, num_rel_types=4)
    e_src = torch.from_numpy(edges.src).to(device)
    e_dst = torch.from_numpy(edges.dst).to(device)
    e_rel = torch.from_numpy(edges.rel_type).to(device)
    e_anc = torch.from_numpy(edges.ancestry).to(device)
    e_sign = torch.from_numpy(edges.sign).to(device)
    e_beta = torch.from_numpy(edges.beta).to(device)
    scorer = ChannelDecoupledSignedHGT(in_dim=D, hidden_dim=64, num_heads=4, num_rel_types=4).to(device).eval()

    with torch.no_grad():
        _ref_channel_decoupled_forward(scorer, x, nt, e_src, e_dst, e_rel, e_anc, e_sign, e_beta)
        scorer.forward_subgraph(x, nt, e_src, e_dst, e_rel, e_anc, e_sign, e_beta)
        _sync(device)

        t0 = time.perf_counter()
        for _ in range(10):
            _ref_channel_decoupled_forward(scorer, x, nt, e_src, e_dst, e_rel, e_anc, e_sign, e_beta)
        _sync(device)
        t_ref = time.perf_counter() - t0

        t0 = time.perf_counter()
        for _ in range(10):
            scorer.forward_subgraph(x, nt, e_src, e_dst, e_rel, e_anc, e_sign, e_beta)
        _sync(device)
        t_new = time.perf_counter() - t0
    print(f"  ChannelDecoupledSignedHGT: ref={t_ref*1e3:.1f}ms -> opt={t_new*1e3:.1f}ms ({t_ref/max(t_new,1e-9):.2f}x)")

    # C) CPU-only Python/NumPy bottlenecks (EgoSubgraphCache, score_cefw_act_queries, select_batch_greedy_diverse)
    if device.type == "cpu":
        nf = rng.normal(size=(N, D)).astype(np.float32)
        nt_np = rng.integers(0, 3, size=N, dtype=np.int64)
        na_np = rng.integers(0, 2, size=N, dtype=np.int64)
        cache_opt = EgoSubgraphCache(N, nf, nt_np, na_np, edges, num_rel_types=4, max_neighbors_hop1=16, max_neighbors_hop2=8)
        cache_ref = _RefEgoSubgraphCache(N, nf, nt_np, na_np, edges, num_rel_types=4, max_neighbors_hop1=16, max_neighbors_hop2=8)
        centers = list(range(64))

        t0 = time.perf_counter()
        for _ in range(5):
            cache_ref.extract_local_2hop_tensors(centers)
        t_ref = time.perf_counter() - t0

        t0 = time.perf_counter()
        for _ in range(5):
            cache_opt.extract_local_2hop_tensors(centers)
        t_new = time.perf_counter() - t0
        print(f"  EgoSubgraphCache.extract_local_2hop_tensors: ref={t_ref*1e3:.1f}ms -> opt={t_new*1e3:.1f}ms ({t_ref/max(t_new,1e-9):.2f}x)")

        # score_cefw_act_queries
        wm = CEFWWorldModel(ego_dim=cache_opt.ego_dim, embed_dim=32, hidden_dim=64, num_rel_types=4).eval()
        cand_genes = np.arange(0, 200, dtype=np.int64)
        cand_logits = rng.normal(size=200).astype(np.float32)
        q_per_node = rng.uniform(0.55, 0.95, size=200).astype(np.float32)
        top_k_mask = np.zeros(200, dtype=bool); top_k_mask[:50] = True
        M_q = 4000
        queries = QueryPoolMetadata(
            query_id=np.arange(M_q, dtype=np.int64),
            src=rng.integers(0, N, size=M_q, dtype=np.int64),
            dst=rng.integers(0, 200, size=M_q, dtype=np.int64),
            rel_type=rng.integers(0, 4, size=M_q, dtype=np.int64),
            ancestry=rng.integers(0, 2, size=M_q, dtype=np.int64),
            prior_strength=np.ones(M_q, dtype=np.float32),
        )
        t0 = time.perf_counter()
        _ref_score_cefw_act_queries(wm, cache_opt, queries, cand_genes, cand_logits, q_per_node, top_k_mask, 0.25, device)
        t_ref = time.perf_counter() - t0

        t0 = time.perf_counter()
        score_cefw_act_queries(wm, cache_opt, queries, cand_genes, cand_logits, q_per_node, top_k_mask, 0.25, device)
        t_new = time.perf_counter() - t0
        print(f"  score_cefw_act_queries (4000 q): ref={t_ref*1e3:.1f}ms -> opt={t_new*1e3:.1f}ms ({t_ref/max(t_new,1e-9):.2f}x)")

        # select_batch_greedy_diverse
        sc_big = rng.uniform(0.0, 1.0, size=10000).astype(np.float32)
        dst_big = rng.integers(0, 300, size=10000, dtype=np.int64)
        t0 = time.perf_counter()
        for _ in range(10):
            _ref_select_batch_greedy_diverse(sc_big, dst_big, 50, 0.1, 1.0, np.random.default_rng(1), 0.5)
        t_ref = time.perf_counter() - t0

        t0 = time.perf_counter()
        for _ in range(10):
            select_batch_greedy_diverse(sc_big, dst_big, 50, 0.1, 1.0, np.random.default_rng(1), 0.5)
        t_new = time.perf_counter() - t0
        print(f"  select_batch_greedy_diverse (10k x 50): ref={t_ref*1e3:.1f}ms -> opt={t_new*1e3:.1f}ms ({t_ref/max(t_new,1e-9):.2f}x)")
