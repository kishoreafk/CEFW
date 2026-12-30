"""Frozen 2-layer Signed Heterogeneous Graph Transformer (Signed-HGT) base scorer.

Pure PyTorch implementation (zero dependency on torch_scatter), running natively
on both CPU and CUDA GPUs. Incorporates node-type projections, relation/ancestry
message transforms, and explicit signed effect_beta weighting so that flipping or
adding a signed edge induces a faithful logit shift.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cefw_act.data.ego_cache import EgoSubgraphCache
from cefw_act.data.synthetic_oracle import EdgeArray
from cefw_act.models.factorized import _effective_residual_mask, compute_observed_support


class SignedHGTLayer(nn.Module):
    """Relation- and sign-aware heterogeneous attention message passing layer."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int = 4,
        num_node_types: int = 3,
        num_rel_types: int = 3,
        num_ancestries: int = 2,
        dropout: float = 0.15,
    ):
        super().__init__()
        assert hidden_dim % num_heads == 0
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.num_rel_types = num_rel_types
        self.num_ancestries = num_ancestries
        self.num_edge_kinds = num_rel_types * num_ancestries

        # Node-type linear projections (compact HGT style)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.node_type_bias = nn.Embedding(num_node_types, hidden_dim)

        # Shared relation weights plus zero-initialized ancestry residuals
        self.rel_att_scale_base = nn.Parameter(torch.ones(num_rel_types, num_heads))
        self.rel_att_scale_anc_res = nn.Parameter(torch.zeros(num_rel_types, num_ancestries, num_heads))
        self.rel_msg_scale_base = nn.Parameter(torch.ones(num_rel_types, hidden_dim))
        self.rel_msg_scale_anc_res = nn.Parameter(torch.zeros(num_rel_types, num_ancestries, hidden_dim))
        self.rel_msg_gate_base = nn.Embedding(num_rel_types, hidden_dim)
        self.rel_msg_gate_anc_res = nn.Parameter(torch.zeros(num_rel_types, num_ancestries, hidden_dim))
        self.register_buffer("observed_ancestries", torch.ones(num_ancestries, dtype=torch.bool))
        # Signed effect transform preserves sign direction cleanly
        self.sign_msg_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.beta_weight = nn.Parameter(torch.tensor(0.8))

        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def set_observed_support(
        self,
        observed_rels: Optional[Sequence[bool] | np.ndarray | torch.Tensor] = None,
        observed_ancestries: Optional[Sequence[bool] | np.ndarray | torch.Tensor] = None,
    ) -> None:
        if observed_ancestries is not None:
            a_t = (
                observed_ancestries.to(device=self.observed_ancestries.device, dtype=torch.bool)
                if isinstance(observed_ancestries, torch.Tensor)
                else torch.as_tensor(
                    np.asarray(observed_ancestries, dtype=bool),
                    device=self.observed_ancestries.device,
                    dtype=torch.bool,
                )
            )
            self.observed_ancestries.copy_(a_t[: self.num_ancestries])
        self.zero_unobserved_residuals()

    @torch.no_grad()
    def zero_unobserved_residuals(self) -> None:
        anc_m = _effective_residual_mask(self.observed_ancestries, self.rel_att_scale_anc_res.dtype).view(
            1, self.num_ancestries, 1
        )
        self.rel_att_scale_anc_res.data.mul_(anc_m)
        self.rel_msg_scale_anc_res.data.mul_(anc_m)
        self.rel_msg_gate_anc_res.data.mul_(anc_m)

    def forward(
        self,
        h: torch.Tensor,
        node_type: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_rel: torch.Tensor,
        edge_anc: torch.Tensor,
        edge_sign: torch.Tensor,
        edge_beta: torch.Tensor,
    ) -> torch.Tensor:
        N = h.shape[0]
        if edge_src.numel() == 0:
            return self.norm2(h + self.dropout(self.ffn(h)))

        h_typed = h + self.node_type_bias(node_type)
        Q = self.q_proj(h_typed).view(N, self.num_heads, self.head_dim)
        K = self.k_proj(h_typed).view(N, self.num_heads, self.head_dim)
        V = self.v_proj(h_typed)

        anc_m = _effective_residual_mask(self.observed_ancestries, h.dtype).view(1, self.num_ancestries, 1)
        att_scale = self.rel_att_scale_base[edge_rel] + (self.rel_att_scale_anc_res * anc_m)[edge_rel, edge_anc]
        msg_scale = self.rel_msg_scale_base[edge_rel] + (self.rel_msg_scale_anc_res * anc_m)[edge_rel, edge_anc]
        msg_gate = self.rel_msg_gate_base(edge_rel) + (self.rel_msg_gate_anc_res * anc_m)[edge_rel, edge_anc]

        # Attention score using magnitude of beta (sign modulates message direction)
        q_e = Q[edge_dst]
        k_e = K[edge_src]
        att = (q_e * k_e).sum(dim=-1) / (self.head_dim ** 0.5)
        att = att * att_scale + 0.15 * torch.log1p(edge_beta.abs()).unsqueeze(-1)
        # Softmax-like bounded per-edge weighting normalized by sqrt(degree) for faithful linear additivity
        # (so adding a strong flip-witness edge genuinely shifts the target logit instead of vanishing)
        att_w = torch.sigmoid(att) * (0.35 + self.beta_weight.abs() * edge_beta.unsqueeze(-1))

        # Signed message preserves both source features and direct edge polarity
        signed_base = self.sign_msg_proj(torch.ones_like(V[edge_src]) * msg_gate)
        src_val = (V[edge_src] * msg_scale) + signed_base
        msg = src_val * edge_sign.unsqueeze(-1)  # [E, D]
        msg = (msg.view(-1, self.num_heads, self.head_dim) * att_w.unsqueeze(-1)).view(-1, self.hidden_dim)
        msg = self.dropout(msg)

        agg = torch.zeros_like(h)
        if edge_src.numel() > 0:
            h_typed = h + self.node_type_bias(node_type)
            Q = self.q_proj(h_typed).view(N, self.num_heads, self.head_dim)
            K = self.k_proj(h_typed).view(N, self.num_heads, self.head_dim)
            V = self.v_proj(h_typed)

            edge_kind = edge_rel * self.num_ancestries + edge_anc  # [E]

            # Attention score using magnitude of beta (sign modulates message direction)
            q_e = Q[edge_dst]
            k_e = K[edge_src]
            att = (q_e * k_e).sum(dim=-1) / (self.head_dim ** 0.5)
            att = att * self.rel_att_scale[edge_kind] + 0.15 * torch.log1p(edge_beta.abs()).unsqueeze(-1)
            # Softmax-like bounded per-edge weighting normalized by sqrt(degree) for faithful linear additivity
            # (so adding a strong flip-witness edge genuinely shifts the target logit instead of vanishing)
            att_w = torch.sigmoid(att) * (0.35 + self.beta_weight.abs() * edge_beta.unsqueeze(-1))

            # Signed message preserves both source features and direct edge polarity
            signed_base = self.sign_msg_proj(torch.ones_like(V[edge_src]) * self.rel_msg_gate(edge_kind))
            src_val = (V[edge_src] * self.rel_msg_scale[edge_kind]) + signed_base
            msg = src_val * edge_sign.unsqueeze(-1)  # [E, D]
            msg = (msg.view(-1, self.num_heads, self.head_dim) * att_w.unsqueeze(-1)).view(-1, self.hidden_dim)
            msg = self.dropout(msg)

            agg.index_add_(0, edge_dst, msg)
            deg = torch.zeros(N, 1, device=h.device, dtype=h.dtype)
            deg.index_add_(0, edge_dst, torch.ones(edge_dst.shape[0], 1, device=h.device, dtype=h.dtype))
            agg = agg / torch.sqrt(deg.clamp(min=1.0))

        h1 = self.norm1(h + self.dropout(self.out_proj(agg)))
        h2 = self.norm2(h1 + self.dropout(self.ffn(h1)))
        return h2


class SignedHGTScorer(nn.Module):
    """2-layer Signed-HGT target viability scorer f_hat(v) = sigmoid(eta(v))."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 64,
        num_heads: int = 4,
        num_node_types: int = 3,
        num_rel_types: int = 3,
        num_ancestries: int = 2,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.node_type_emb = nn.Embedding(num_node_types, hidden_dim)
        self.layer1 = SignedHGTLayer(
            hidden_dim, num_heads, num_node_types, num_rel_types, num_ancestries, dropout
        )
        self.layer2 = SignedHGTLayer(
            hidden_dim, num_heads, num_node_types, num_rel_types, num_ancestries, dropout
        )
        # Direct signed regulatory evidence readout residual (shared relation base + zero-init ancestry residual)
        self.signed_readout_rel = nn.Linear(num_rel_types, 1, bias=False)
        self.signed_readout_anc_res = nn.Linear(num_rel_types * num_ancestries, 1, bias=False)
        nn.init.zeros_(self.signed_readout_anc_res.weight)
        self.register_buffer("observed_ancestries", torch.ones(num_ancestries, dtype=torch.bool))
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.num_ancestries = num_ancestries
        self.num_rel_types = num_rel_types

    def set_observed_support(
        self,
        observed_rels: Optional[Sequence[bool] | np.ndarray | torch.Tensor] = None,
        observed_ancestries: Optional[Sequence[bool] | np.ndarray | torch.Tensor] = None,
    ) -> None:
        if observed_ancestries is not None:
            a_t = (
                observed_ancestries.to(device=self.observed_ancestries.device, dtype=torch.bool)
                if isinstance(observed_ancestries, torch.Tensor)
                else torch.as_tensor(
                    np.asarray(observed_ancestries, dtype=bool),
                    device=self.observed_ancestries.device,
                    dtype=torch.bool,
                )
            )
            self.observed_ancestries.copy_(a_t[: self.num_ancestries])
        self.layer1.set_observed_support(observed_rels, observed_ancestries)
        self.layer2.set_observed_support(observed_rels, observed_ancestries)
        self.zero_unobserved_residuals()

    @torch.no_grad()
    def zero_unobserved_residuals(self) -> None:
        self.layer1.zero_unobserved_residuals()
        self.layer2.zero_unobserved_residuals()
        anc_m = _effective_residual_mask(self.observed_ancestries, self.signed_readout_anc_res.weight.dtype)
        anc_flat = anc_m.repeat(self.num_rel_types).unsqueeze(0)
        self.signed_readout_anc_res.weight.data.mul_(anc_flat)

    def forward_subgraph(
        self,
        x: torch.Tensor,
        node_type: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_rel: torch.Tensor,
        edge_anc: torch.Tensor,
        edge_sign: torch.Tensor,
        edge_beta: torch.Tensor,
        center_idx: Optional[torch.Tensor] = None,
        split_edges: Optional[Tuple[Tuple[torch.Tensor, ...], Tuple[torch.Tensor, ...]]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        del split_edges
        h0 = self.in_proj(x) + self.node_type_emb(node_type)
        h1 = self.layer1(h0, node_type, edge_src, edge_dst, edge_rel, edge_anc, edge_sign, edge_beta)
        h2 = self.layer2(h1, node_type, edge_src, edge_dst, edge_rel, edge_anc, edge_sign, edge_beta)

        # Direct signed balance per relation (pooled) + per (rel, ancestry) residual
        N = x.shape[0]
        ek_dim = self.num_rel_types * self.num_ancestries
        direct_bal_rel = torch.zeros(N, self.num_rel_types, device=x.device, dtype=x.dtype)
        direct_bal_ek = torch.zeros(N, ek_dim, device=x.device, dtype=x.dtype)
        if edge_src.numel() > 0:
            sb = (edge_sign * edge_beta).unsqueeze(-1)
            c_rel = torch.zeros(edge_src.shape[0], self.num_rel_types, device=x.device, dtype=x.dtype)
            c_rel.scatter_(1, edge_rel.unsqueeze(-1), sb)
            direct_bal_rel.index_add_(0, edge_dst, c_rel)

            ek = edge_rel * self.num_ancestries + edge_anc
            c_ek = torch.zeros(edge_src.shape[0], ek_dim, device=x.device, dtype=x.dtype)
            c_ek.scatter_(1, ek.unsqueeze(-1), sb)
            direct_bal_ek.index_add_(0, edge_dst, c_ek)

        if center_idx is not None:
            h0_c = h0[center_idx]
            h2_c = h2[center_idx]
            dbr_c = direct_bal_rel[center_idx]
            dbek_c = direct_bal_ek[center_idx]
        else:
            h0_c, h2_c, dbr_c, dbek_c = h0, h2, direct_bal_rel, direct_bal_ek

        anc_m = _effective_residual_mask(self.observed_ancestries, x.dtype)
        anc_flat = anc_m.repeat(self.num_rel_types).unsqueeze(0)
        readout = self.signed_readout_rel(dbr_c).squeeze(-1) + F.linear(
            dbek_c, self.signed_readout_anc_res.weight * anc_flat
        ).squeeze(-1)
        logits = self.head(torch.cat([h0_c, h2_c], dim=-1)).squeeze(-1) + readout
        return logits, h2_c

    def freeze(self) -> None:
        self.eval()
        for p in self.parameters():
            p.requires_grad = False


class ChannelDecoupledSignedHGT(nn.Module):
    """Channel-Decoupled Signed-Residual HGT separating structure from causal signed edges.

    Architecture:
        h_v = h_v^struct(PrimeKG PPI + non-disease ctx)
            + gamma_v * h_v^causal(signed eQTL / GWAS only)

    Causal message passing is normalized strictly by each gene's signed causal degree
    (never total PrimeKG degree), and concatenates explicit per-gene signed conflict
    statistics so a single flipped eQTL edge produces an un-diluted latent jump even
    inside a dense PPI neighborhood.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 64,
        num_heads: int = 4,
        num_node_types: int = 3,
        num_rel_types: int = 4,
        num_ancestries: int = 2,
        causal_rel_types: Sequence[int] = (REL_GENE_TISSUE, REL_GENE_DISEASE),
        dropout: float = 0.15,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.num_rel_types = num_rel_types
        self.num_ancestries = num_ancestries
        self.causal_rel_types = tuple(int(r) for r in causal_rel_types)
        self.causal_stat_dim = 8  # [pos, neg, disagree, net, log1p(deg), max_pos, max_neg, sas_net]

        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.node_type_emb = nn.Embedding(num_node_types, hidden_dim)

        # Pathway 1: Structural (PrimeKG PPI + non-disease ctx)
        self.struct_layer1 = SignedHGTLayer(
            hidden_dim, num_heads, num_node_types, num_rel_types, num_ancestries, dropout
        )
        self.struct_layer2 = SignedHGTLayer(
            hidden_dim, num_heads, num_node_types, num_rel_types, num_ancestries, dropout
        )

        # Pathway 2: Causal signed eQTL/GWAS ONLY (normalized strictly by causal degree!)
        self.causal_layer1 = SignedHGTLayer(
            hidden_dim, num_heads, num_node_types, num_rel_types, num_ancestries, dropout=0.05
        )
        # Direct causal signed balance & conflict projection (un-diluted by PrimeKG degree!)
        self.causal_stat_proj = nn.Sequential(
            nn.Linear(self.causal_stat_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.causal_fuse = nn.Linear(hidden_dim * 2, hidden_dim)

        # Learned scalar residual gate gamma_v in (0, 2), initialized near ~1.0
        self.gamma_gate = nn.Sequential(
            nn.Linear(hidden_dim + self.causal_stat_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        nn.init.zeros_(self.gamma_gate[-1].weight)
        nn.init.zeros_(self.gamma_gate[-1].bias)

        self.signed_readout_rel = nn.Linear(num_rel_types, 1, bias=False)
        self.signed_readout_anc_res = nn.Linear(num_rel_types * num_ancestries, 1, bias=False)
        nn.init.zeros_(self.signed_readout_anc_res.weight)
        self.register_buffer("observed_ancestries", torch.ones(num_ancestries, dtype=torch.bool))

        self.conflict_readout = nn.Linear(self.causal_stat_dim, 1)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2 + self.causal_stat_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        # Guard causal_stats[:, 7] (sas_sum): zero-initialize all projection & readout weights consuming it
        self._zero_sas_channel_weights()

    def _sas_channel_active(self) -> bool:
        return (
            self.num_ancestries > 1
            and bool(self.observed_ancestries[1].item())
            and int(self.observed_ancestries.sum().item()) > 1
        )

    @torch.no_grad()
    def _zero_sas_channel_weights(self) -> None:
        self.causal_stat_proj[0].weight.data[:, 7] = 0.0
        self.gamma_gate[0].weight.data[:, self.hidden_dim + 7] = 0.0
        self.conflict_readout.weight.data[:, 7] = 0.0
        self.head[0].weight.data[:, self.hidden_dim * 2 + 7] = 0.0

    def set_observed_support(
        self,
        observed_rels: Optional[Sequence[bool] | np.ndarray | torch.Tensor] = None,
        observed_ancestries: Optional[Sequence[bool] | np.ndarray | torch.Tensor] = None,
    ) -> None:
        if observed_ancestries is not None:
            a_t = (
                observed_ancestries.to(device=self.observed_ancestries.device, dtype=torch.bool)
                if isinstance(observed_ancestries, torch.Tensor)
                else torch.as_tensor(
                    np.asarray(observed_ancestries, dtype=bool),
                    device=self.observed_ancestries.device,
                    dtype=torch.bool,
                )
            )
            self.observed_ancestries.copy_(a_t[: self.num_ancestries])
        self.struct_layer1.set_observed_support(observed_rels, observed_ancestries)
        self.struct_layer2.set_observed_support(observed_rels, observed_ancestries)
        self.causal_layer1.set_observed_support(observed_rels, observed_ancestries)
        self.zero_unobserved_residuals()

    @torch.no_grad()
    def zero_unobserved_residuals(self) -> None:
        self.struct_layer1.zero_unobserved_residuals()
        self.struct_layer2.zero_unobserved_residuals()
        self.causal_layer1.zero_unobserved_residuals()
        anc_m = _effective_residual_mask(self.observed_ancestries, self.signed_readout_anc_res.weight.dtype)
        anc_flat = anc_m.repeat(self.num_rel_types).unsqueeze(0)
        self.signed_readout_anc_res.weight.data.mul_(anc_flat)
        if not self._sas_channel_active():
            self._zero_sas_channel_weights()

    def _causal_mask(self, edge_rel: torch.Tensor) -> torch.Tensor:
        mask = torch.zeros_like(edge_rel, dtype=torch.bool)
        for r in self.causal_rel_types:
            mask = mask | (edge_rel == r)
        return mask

    def _compute_causal_stats(
        self,
        num_nodes: int,
        c_dst: torch.Tensor,
        c_anc: torch.Tensor,
        c_sign: torch.Tensor,
        c_beta: torch.Tensor,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        stats = torch.zeros(num_nodes, self.causal_stat_dim, dtype=dtype, device=device)
        if c_dst.numel() == 0:
            return stats
        pos_m = torch.where(c_sign >= 0, c_beta, torch.zeros_like(c_beta))
        neg_m = torch.where(c_sign < 0, c_beta, torch.zeros_like(c_beta))
        signed_b = c_sign * c_beta
        sas_b = torch.where(c_anc == 1, signed_b, torch.zeros_like(signed_b))

        pos_sum = torch.zeros(num_nodes, dtype=dtype, device=device)
        neg_sum = torch.zeros(num_nodes, dtype=dtype, device=device)
        deg_c = torch.zeros(num_nodes, dtype=dtype, device=device)
        sas_sum = torch.zeros(num_nodes, dtype=dtype, device=device)
        pos_sum.index_add_(0, c_dst, pos_m)
        neg_sum.index_add_(0, c_dst, neg_m)
        deg_c.index_add_(0, c_dst, torch.ones_like(c_beta))
        sas_sum.index_add_(0, c_dst, sas_b)

        # Smooth max via scatter_reduce (PyTorch >= 1.12)
        max_pos = torch.zeros(num_nodes, dtype=dtype, device=device)
        max_neg = torch.zeros(num_nodes, dtype=dtype, device=device)
        max_pos.scatter_reduce_(0, c_dst, pos_m, reduce="amax", include_self=True)
        max_neg.scatter_reduce_(0, c_dst, neg_m, reduce="amax", include_self=True)

        disagree = (2.0 * torch.minimum(pos_sum, neg_sum)) / (pos_sum + neg_sum + 1e-6)
        # Normalize mass sums by sqrt(causal_deg) only (never total PrimeKG degree!)
        denom = torch.sqrt(deg_c.clamp(min=1.0))
        stats[:, 0] = pos_sum / denom
        stats[:, 1] = neg_sum / denom
        stats[:, 2] = disagree
        stats[:, 3] = (pos_sum - neg_sum) / denom
        stats[:, 4] = torch.log1p(deg_c)
        stats[:, 5] = max_pos
        stats[:, 6] = max_neg
        if self._sas_channel_active():
            stats[:, 7] = sas_sum / denom
        return stats

    def split_graph_edges(
        self,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_rel: torch.Tensor,
        edge_anc: torch.Tensor,
        edge_sign: torch.Tensor,
        edge_beta: torch.Tensor,
    ) -> Tuple[Tuple[torch.Tensor, ...], Tuple[torch.Tensor, ...]]:
        """Pre-split graph edges into (structural_edges, causal_edges) tuples."""
        if edge_src.numel() > 0:
            c_mask = self._causal_mask(edge_rel)
            s_mask = ~c_mask
            struct_edges = (
                edge_src[s_mask], edge_dst[s_mask], edge_rel[s_mask],
                edge_anc[s_mask], edge_sign[s_mask], edge_beta[s_mask],
            )
            causal_edges = (
                edge_src[c_mask], edge_dst[c_mask], edge_rel[c_mask],
                edge_anc[c_mask], edge_sign[c_mask], edge_beta[c_mask],
            )
        else:
            empty_l = edge_src
            empty_f = edge_sign
            struct_edges = (empty_l, empty_l, empty_l, empty_l, empty_f, empty_f)
            causal_edges = (empty_l, empty_l, empty_l, empty_l, empty_f, empty_f)
        return struct_edges, causal_edges

    def forward_subgraph(
        self,
        x: torch.Tensor,
        node_type: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_rel: torch.Tensor,
        edge_anc: torch.Tensor,
        edge_sign: torch.Tensor,
        edge_beta: torch.Tensor,
        center_idx: Optional[torch.Tensor] = None,
        split_edges: Optional[Tuple[Tuple[torch.Tensor, ...], Tuple[torch.Tensor, ...]]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        N = x.shape[0]
        h0 = self.in_proj(x) + self.node_type_emb(node_type)

        if split_edges is None:
            split_edges = self.split_graph_edges(
                edge_src, edge_dst, edge_rel, edge_anc, edge_sign, edge_beta
            )
        (s_src, s_dst, s_rel, s_anc, s_sign, s_beta), (
            c_src, c_dst, c_rel, c_anc, c_sign, c_beta
        ) = split_edges

        # Pathway 1: Structural representation (PrimeKG PPI + non-disease ctx only)
        hs1 = self.struct_layer1(h0, node_type, s_src, s_dst, s_rel, s_anc, s_sign, s_beta)
        h_struct = self.struct_layer2(hs1, node_type, s_src, s_dst, s_rel, s_anc, s_sign, s_beta)

        # Pathway 2: Causal signed representation (normalized strictly by signed causal degree)
        causal_stats = self._compute_causal_stats(N, c_dst, c_anc, c_sign, c_beta, x.dtype, x.device)
        hc_msg = self.causal_layer1(h0, node_type, c_src, c_dst, c_rel, c_anc, c_sign, c_beta)
        h_causal = self.causal_fuse(torch.cat([hc_msg, self.causal_stat_proj(causal_stats)], dim=-1))

        # Learned scalar residual gate gamma_v in (0, 2)
        gamma_v = 2.0 * torch.sigmoid(self.gamma_gate(torch.cat([h_struct, causal_stats], dim=-1)))
        h_final = h_struct + gamma_v * h_causal

        # Direct causal signed balance: shared per-relation base + zero-init per-(rel, ancestry) residual
        ek_dim = self.num_rel_types * self.num_ancestries
        direct_bal_rel = torch.zeros(N, self.num_rel_types, device=x.device, dtype=x.dtype)
        direct_bal_ek = torch.zeros(N, ek_dim, device=x.device, dtype=x.dtype)
        if c_src.numel() > 0:
            sb = (c_sign * c_beta).unsqueeze(-1)
            c_rel_contrib = torch.zeros(c_src.shape[0], self.num_rel_types, device=x.device, dtype=x.dtype)
            c_rel_contrib.scatter_(1, c_rel.unsqueeze(-1), sb)
            direct_bal_rel.index_add_(0, c_dst, c_rel_contrib)

            ek = c_rel * self.num_ancestries + c_anc
            c_ek_contrib = torch.zeros(c_src.shape[0], ek_dim, device=x.device, dtype=x.dtype)
            c_ek_contrib.scatter_(1, ek.unsqueeze(-1), sb)
            direct_bal_ek.index_add_(0, c_dst, c_ek_contrib)

        if center_idx is not None:
            h0_c = h0[center_idx]
            hf_c = h_final[center_idx]
            cs_c = causal_stats[center_idx]
            dbr_c = direct_bal_rel[center_idx]
            dbek_c = direct_bal_ek[center_idx]
        else:
            h0_c, hf_c, cs_c, dbr_c, dbek_c = h0, h_final, causal_stats, direct_bal_rel, direct_bal_ek

        anc_m = _effective_residual_mask(self.observed_ancestries, x.dtype)
        anc_flat = anc_m.repeat(self.num_rel_types).unsqueeze(0)
        readout = self.signed_readout_rel(dbr_c).squeeze(-1) + F.linear(
            dbek_c, self.signed_readout_anc_res.weight * anc_flat
        ).squeeze(-1)
        logits = (
            self.head(torch.cat([h0_c, hf_c, cs_c], dim=-1)).squeeze(-1)
            + readout
            + self.conflict_readout(cs_c).squeeze(-1)
        )
        return logits, hf_c

    @torch.no_grad()
    def compute_full_structural_cache(
        self,
        x: torch.Tensor,
        node_type: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_rel: torch.Tensor,
        edge_anc: torch.Tensor,
        edge_sign: torch.Tensor,
        edge_beta: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute full-graph (h0, h_struct) using only non-causal structural edges."""
        h0 = self.in_proj(x) + self.node_type_emb(node_type)
        if edge_src.numel() > 0:
            s_mask = ~self._causal_mask(edge_rel)
            s_src, s_dst, s_rel, s_anc, s_sign, s_beta = (
                edge_src[s_mask], edge_dst[s_mask], edge_rel[s_mask],
                edge_anc[s_mask], edge_sign[s_mask], edge_beta[s_mask],
            )
        else:
            s_src = s_dst = s_rel = s_anc = edge_src
            s_sign = s_beta = edge_sign
        hs1 = self.struct_layer1(h0, node_type, s_src, s_dst, s_rel, s_anc, s_sign, s_beta)
        h_struct = self.struct_layer2(hs1, node_type, s_src, s_dst, s_rel, s_anc, s_sign, s_beta)
        return h0, h_struct

    @torch.no_grad()
    def forward_causal_from_struct_cache(
        self,
        h0: torch.Tensor,
        h_struct: torch.Tensor,
        node_type: torch.Tensor,
        dst_nodes: torch.Tensor,
        c_src_global: torch.Tensor,
        c_dst_local: torch.Tensor,
        c_rel: torch.Tensor,
        c_anc: torch.Tensor,
        c_sign: torch.Tensor,
        c_beta: torch.Tensor,
        graph_has_causal: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Evaluate exact target logits using cached (h0, h_struct) and uncapped 1-hop causal edges."""
        B = dst_nodes.shape[0]
        device = h0.device
        dtype = h0.dtype
        h0_c = h0[dst_nodes]
        hs_c = h_struct[dst_nodes]
        nt_c = node_type[dst_nodes]

        causal_stats = self._compute_causal_stats(B, c_dst_local, c_anc, c_sign, c_beta, dtype, device)

        cl = self.causal_layer1
        agg = torch.zeros_like(h0_c)
        if c_src_global.numel() > 0:
            h0_c_typed = h0_c + cl.node_type_bias(nt_c)
            Q_c = cl.q_proj(h0_c_typed).view(B, cl.num_heads, cl.head_dim)

            uniq_src, inv_src = torch.unique(c_src_global, return_inverse=True)
            h0_s_typed = h0[uniq_src] + cl.node_type_bias(node_type[uniq_src])
            K_u = cl.k_proj(h0_s_typed).view(uniq_src.shape[0], cl.num_heads, cl.head_dim)
            V_u = cl.v_proj(h0_s_typed)

            edge_kind = c_rel * cl.num_ancestries + c_anc
            q_e = Q_c[c_dst_local]
            k_e = K_u[inv_src]
            v_e = V_u[inv_src]

            att = (q_e * k_e).sum(dim=-1) / (cl.head_dim ** 0.5)
            att = att * cl.rel_att_scale[edge_kind] + 0.15 * torch.log1p(c_beta.abs()).unsqueeze(-1)
            att_w = torch.sigmoid(att) * (0.35 + cl.beta_weight.abs() * c_beta.unsqueeze(-1))

            signed_base = cl.sign_msg_proj(torch.ones_like(v_e) * cl.rel_msg_gate(edge_kind))
            src_val = (v_e * cl.rel_msg_scale[edge_kind]) + signed_base
            msg = src_val * c_sign.unsqueeze(-1)
            msg = (msg.view(-1, cl.num_heads, cl.head_dim) * att_w.unsqueeze(-1)).view(-1, cl.hidden_dim)
            msg = cl.dropout(msg)

            agg.index_add_(0, c_dst_local, msg)
            deg = torch.zeros(B, 1, device=device, dtype=dtype)
            deg.index_add_(0, c_dst_local, torch.ones(c_dst_local.shape[0], 1, device=device, dtype=dtype))
            agg = agg / torch.sqrt(deg.clamp(min=1.0))

        h1_mp = cl.norm1(h0_c + cl.dropout(cl.out_proj(agg)))
        hc_msg_mp = cl.norm2(h1_mp + cl.dropout(cl.ffn(h1_mp)))
        if graph_has_causal is not None and not bool(graph_has_causal.all()):
            hc_msg_empty = cl.norm2(h0_c + cl.dropout(cl.ffn(h0_c)))
            hc_msg = torch.where(graph_has_causal.unsqueeze(-1), hc_msg_mp, hc_msg_empty)
        else:
            hc_msg = hc_msg_mp

        h_causal = self.causal_fuse(torch.cat([hc_msg, self.causal_stat_proj(causal_stats)], dim=-1))
        gamma_v = 2.0 * torch.sigmoid(self.gamma_gate(torch.cat([hs_c, causal_stats], dim=-1)))
        hf_c = hs_c + gamma_v * h_causal

        ek_dim = self.num_rel_types * self.num_ancestries
        db_c = torch.zeros(B, ek_dim, device=device, dtype=dtype)
        if c_src_global.numel() > 0:
            ek = c_rel * self.num_ancestries + c_anc
            contrib = torch.zeros(c_src_global.shape[0], ek_dim, device=device, dtype=dtype)
            contrib.scatter_(1, ek.unsqueeze(-1), (c_sign * c_beta).unsqueeze(-1))
            db_c.index_add_(0, c_dst_local, contrib)

        logits = (
            self.head(torch.cat([h0_c, hf_c, causal_stats], dim=-1)).squeeze(-1)
            + self.signed_readout(db_c).squeeze(-1)
            + self.conflict_readout(causal_stats).squeeze(-1)
        )
        return logits

    def freeze(self) -> None:
        self.eval()
        for p in self.parameters():
            p.requires_grad = False



def build_full_graph_tensors(
    node_features: np.ndarray,
    node_type: np.ndarray,
    edges: EdgeArray,
    device: torch.device,
) -> dict:
    return {
        "x": torch.from_numpy(node_features.astype(np.float32)).to(device),
        "node_type": torch.from_numpy(node_type.astype(np.int64)).to(device),
        "edge_src": torch.from_numpy(edges.src.astype(np.int64)).to(device),
        "edge_dst": torch.from_numpy(edges.dst.astype(np.int64)).to(device),
        "edge_rel": torch.from_numpy(edges.rel_type.astype(np.int64)).to(device),
        "edge_anc": torch.from_numpy(edges.ancestry.astype(np.int64)).to(device),
        "edge_sign": torch.from_numpy(edges.sign.astype(np.float32)).to(device),
        "edge_beta": torch.from_numpy(edges.beta.astype(np.float32)).to(device),
    }


DEFAULT_SPLIT_FRACTIONS: dict = {
    "fit": 0.65,
    "es": 0.15,
    "cal": 0.10,
    "eval": 0.10,
}


def partition_train_genes(
    train_genes: np.ndarray,
    labels: np.ndarray,
    seed: int,
    split_fractions: Optional[dict] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Partition train_genes into stratified, pairwise-disjoint (tr_fit, tr_es, tr_cal, tr_eval).

    Only indices from ``train_genes`` are used; calibration/candidate/held-out nodes are never read.
    """
    genes = np.asarray(train_genes, dtype=np.int64)
    if genes.ndim != 1:
        raise ValueError(f"train_genes must be 1D, got shape {genes.shape}")
    if len(genes) < 4:
        raise ValueError(f"train_genes must contain at least 4 genes, got {len(genes)}")
    if len(np.unique(genes)) != len(genes):
        raise ValueError("train_genes must not contain duplicate indices")

    fracs = dict(DEFAULT_SPLIT_FRACTIONS)
    if split_fractions is not None:
        for key in ("fit", "es", "cal", "eval"):
            if key in split_fractions:
                fracs[key] = float(split_fractions[key])

    vals = [fracs[k] for k in ("fit", "es", "cal", "eval")]
    if any(v <= 0.0 for v in vals):
        raise ValueError(f"All split fractions must be > 0, got {fracs}")
    total_f = sum(vals)
    f_fit, f_es, f_cal, f_eval = (v / total_f for v in vals)

    rng = np.random.default_rng(int(seed) + 101)
    y_train = np.asarray(labels)[genes]
    unique_classes = np.unique(y_train)

    fit_parts: List[np.ndarray] = []
    es_parts: List[np.ndarray] = []
    cal_parts: List[np.ndarray] = []
    eval_parts: List[np.ndarray] = []

    for cls in unique_classes:
        cls_genes = rng.permutation(genes[y_train == cls])
        n_c = len(cls_genes)
        if n_c >= 4:
            n_es = max(1, int(round(n_c * f_es)))
            n_cal = max(1, int(round(n_c * f_cal)))
            n_eval = max(1, int(round(n_c * f_eval)))
            n_fit = n_c - n_es - n_cal - n_eval
            while n_fit < 1:
                if n_es >= n_cal and n_es >= n_eval and n_es > 1:
                    n_es -= 1
                elif n_cal >= n_eval and n_cal > 1:
                    n_cal -= 1
                elif n_eval > 1:
                    n_eval -= 1
                else:
                    break
                n_fit = n_c - n_es - n_cal - n_eval
        else:
            # Tiny class fallback: distribute round-robin starting with fit
            counts = [0, 0, 0, 0]
            for idx_i in range(n_c):
                counts[idx_i % 4] += 1
            n_fit, n_es, n_cal, n_eval = counts

        i1 = n_fit
        i2 = i1 + n_es
        i3 = i2 + n_cal
        fit_parts.append(cls_genes[:i1])
        es_parts.append(cls_genes[i1:i2])
        cal_parts.append(cls_genes[i2:i3])
        eval_parts.append(cls_genes[i3:])

    tr_fit = rng.permutation(np.concatenate(fit_parts)).astype(np.int64)
    tr_es = rng.permutation(np.concatenate(es_parts)).astype(np.int64)
    tr_cal = rng.permutation(np.concatenate(cal_parts)).astype(np.int64)
    tr_eval = rng.permutation(np.concatenate(eval_parts)).astype(np.int64)
    return tr_fit, tr_es, tr_cal, tr_eval


def train_base_scorer(
    model: SignedHGTScorer,
    node_features: np.ndarray,
    node_type: np.ndarray,
    edges: EdgeArray,
    train_genes: np.ndarray,
    val_genes: np.ndarray,
    labels: np.ndarray,
    cfg: dict,
    device: torch.device,
) -> Tuple[SignedHGTScorer, dict]:
    """Train the 2-layer Signed-HGT base scorer on observed graph G_0 and freeze it.

    Uses shuffled mini-batches of ``train_genes`` of size ``cfg["batch_size"]``,
    optional cosine annealing LR decay, per-epoch evaluation on ``val_genes`` (``tr_es``),
    and early stopping with configurable patience.
    """
    model = model.to(device)
    obs_rels, obs_ancs = compute_observed_support(
        edges, num_rel_types=model.num_rel_types, num_ancestries=model.num_ancestries
    )
    if hasattr(model, "set_observed_support"):
        model.set_observed_support(obs_rels, obs_ancs)
    g = build_full_graph_tensors(node_features, node_type, edges, device)
    split_edges = (
        model.split_graph_edges(
            g["edge_src"], g["edge_dst"], g["edge_rel"],
            g["edge_anc"], g["edge_sign"], g["edge_beta"],
        )
        if hasattr(model, "split_graph_edges")
        else None
    )
    y_all = torch.from_numpy(labels.astype(np.float32)).to(device)
    tr_idx = torch.from_numpy(train_genes.astype(np.int64)).to(device)
    va_idx = torch.from_numpy(val_genes.astype(np.int64)).to(device)

    lr = float(cfg.get("lr", 0.003))
    weight_decay = float(cfg.get("weight_decay", 0.0005))
    epochs = int(cfg.get("epochs", 40))
    batch_size = max(1, int(cfg.get("batch_size", 256)))
    lr_schedule = str(cfg.get("lr_schedule", "cosine")).lower()
    lr_min = float(cfg.get("lr_min", lr * 0.05))
    patience = int(cfg.get("early_stopping_patience", 10))
    min_delta = float(cfg.get("early_stopping_min_delta", 1e-4))

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )
    scheduler = None
    if lr_schedule == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(epochs, 1), eta_min=lr_min
        )
    elif lr_schedule not in ("none", "constant"):
        raise ValueError(f"Unsupported lr_schedule: {lr_schedule!r}")

    best_loss = float("inf")
    best_epoch = 0
    best_state = None
    no_improve = 0
    optimizer_steps = 0
    n_train = int(len(tr_idx))
    history = []

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_train, device=device)
        epoch_loss_sum = 0.0
        epoch_samples = 0
        for start in range(0, n_train, batch_size):
            batch_idx = tr_idx[perm[start : start + batch_size]]
            opt.zero_grad()
            logits, _ = model.forward_subgraph(
                g["x"], g["node_type"], g["edge_src"], g["edge_dst"],
                g["edge_rel"], g["edge_anc"], g["edge_sign"], g["edge_beta"],
            )
            loss = F.binary_cross_entropy_with_logits(logits[batch_idx], y_all[batch_idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            optimizer_steps += 1
            bsz = int(len(batch_idx))
            epoch_loss_sum += float(loss.item()) * bsz
            epoch_samples += bsz

        lr_epoch = float(opt.param_groups[0]["lr"])
        if scheduler is not None:
            scheduler.step()

        train_bce = epoch_loss_sum / max(epoch_samples, 1)
        model.eval()
        with torch.no_grad():
            val_logits, _ = model.forward_subgraph(
                g["x"], g["node_type"], g["edge_src"], g["edge_dst"],
                g["edge_rel"], g["edge_anc"], g["edge_sign"], g["edge_beta"],
            )
            v_loss = float(F.binary_cross_entropy_with_logits(val_logits[va_idx], y_all[va_idx]).item())
            v_probs = torch.sigmoid(val_logits[va_idx]).cpu().numpy()
            v_acc = float(((v_probs >= 0.5) == labels[val_genes]).mean())

        history.append({
            "epoch": ep + 1,
            "lr": lr_epoch,
            "train_bce": train_bce,
            "val_bce": v_loss,
            "val_acc": v_acc,
        })
        if best_state is None or v_loss < (best_loss - min_delta):
            best_loss = v_loss
            best_epoch = ep + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if patience > 0 and no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.freeze()

    from sklearn.metrics import average_precision_score, roc_auc_score
    with torch.no_grad():
        logits, _ = model.forward_subgraph(
            g["x"], g["node_type"], g["edge_src"], g["edge_dst"],
            g["edge_rel"], g["edge_anc"], g["edge_sign"], g["edge_beta"],
            split_edges=split_edges,
        )
        probs = torch.sigmoid(logits).cpu().numpy()
    val_y = labels[val_genes]
    tr_y = labels[train_genes]
    metrics = {
        "val_bce": round(best_loss, 4),
        "val_auprc": round(float(average_precision_score(val_y, probs[val_genes])), 4) if len(np.unique(val_y)) == 2 else 0.0,
        "val_auroc": round(float(roc_auc_score(val_y, probs[val_genes])), 4) if len(np.unique(val_y)) == 2 else 0.5,
        "val_acc": round(float(((probs[val_genes] >= 0.5) == val_y).mean()), 4),
        "train_auroc": round(float(roc_auc_score(tr_y, probs[train_genes])), 4) if len(np.unique(tr_y)) == 2 else 0.5,
        "best_epoch": int(best_epoch),
        "epochs_run": int(len(history)),
        "optimizer_steps": int(optimizer_steps),
        "batch_size": int(batch_size),
        "lr_schedule": lr_schedule,
        "lr_start": round(lr, 6),
        "lr_final": round(float(opt.param_groups[0]["lr"]), 6),
        "n_train_fit": int(len(train_genes)),
        "n_val_es": int(len(val_genes)),
    }
    return model, metrics


@torch.no_grad()
def predict_logits(
    model: SignedHGTScorer,
    node_features: np.ndarray,
    node_type: np.ndarray,
    edges: EdgeArray,
    node_indices: np.ndarray,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run frozen base scorer on a graph snapshot and return (logits, hidden_emb) for node_indices."""
    model.eval()
    g, split_edges = _get_cached_full_graph(node_features, node_type, edges, device, model=model)
    logits, h = model.forward_subgraph(
        g["x"], g["node_type"], g["edge_src"], g["edge_dst"],
        g["edge_rel"], g["edge_anc"], g["edge_sign"], g["edge_beta"],
        split_edges=split_edges,
    )
    idx_t = torch.from_numpy(node_indices.astype(np.int64)).to(device)
    return logits[idx_t].cpu().numpy(), h[idx_t].cpu().numpy()


@torch.no_grad()
def predict_mc_dropout_probs(
    model: SignedHGTScorer,
    node_features: np.ndarray,
    node_type: np.ndarray,
    edges: EdgeArray,
    node_indices: np.ndarray,
    device: torch.device,
    mc_samples: int = 8,
    temperature: float = 1.0,
) -> np.ndarray:
    """MC-dropout predictive samples [S, N] for BALD uncertainty baseline (weights stay frozen)."""
    model.train()  # activates dropout only; requires_grad remains False
    t_scale = max(float(temperature), 1e-6)
    g = build_full_graph_tensors(node_features, node_type, edges, device)
    idx_t = torch.from_numpy(node_indices.astype(np.int64)).to(device)
    outs = []
    for _ in range(mc_samples):
        logits, _ = model.forward_subgraph(
            g["x"], g["node_type"], g["edge_src"], g["edge_dst"],
            g["edge_rel"], g["edge_anc"], g["edge_sign"], g["edge_beta"],
            split_edges=split_edges,
        )
        outs.append(torch.sigmoid(logits[idx_t] / t_scale).cpu().numpy())
    model.eval()
    return torch.stack(outs, dim=0).cpu().numpy()


def _unwrap_ego_cache(ego_cache: EgoSubgraphCache) -> EgoSubgraphCache:
    """Unwrap proxy wrappers (e.g. MaskedEgoCacheProxy) to access unmasked base cache."""
    cache = ego_cache
    while hasattr(cache, "_base"):
        cache = cache._base
    return cache


def _append_isolated_dummy_edge(batch: dict, rel_type: int) -> dict:
    """Append an isolated dummy node + self-loop so empty local batches match full-graph norm1 path."""
    device = batch["x"].device
    dtype = batch["x"].dtype
    dummy_idx = batch["x"].shape[0]
    dummy_x = torch.zeros((1, batch["x"].shape[1]), device=device, dtype=dtype)
    dummy_nt = torch.zeros((1,), device=device, dtype=torch.long)
    one_idx = torch.tensor([dummy_idx], device=device, dtype=torch.long)
    one_rel = torch.tensor([int(rel_type)], device=device, dtype=torch.long)
    one_anc = torch.zeros((1,), device=device, dtype=torch.long)
    one_f = torch.zeros((1,), device=device, dtype=dtype)
    return {
        "x": torch.cat([batch["x"], dummy_x], dim=0),
        "node_type": torch.cat([batch["node_type"], dummy_nt], dim=0),
        "edge_src": torch.cat([batch["edge_src"], one_idx], dim=0),
        "edge_dst": torch.cat([batch["edge_dst"], one_idx], dim=0),
        "edge_rel": torch.cat([batch["edge_rel"], one_rel], dim=0),
        "edge_anc": torch.cat([batch["edge_anc"], one_anc], dim=0),
        "edge_sign": torch.cat([batch["edge_sign"], one_f], dim=0),
        "edge_beta": torch.cat([batch["edge_beta"], one_f], dim=0),
        "center_idx": batch["center_idx"],
    }


def _align_batch_edge_presence(
    batch: dict,
    model: nn.Module,
    has_any_edges: bool,
    has_struct_edges: bool = False,
    has_causal_edges: bool = False,
) -> dict:
    """Ensure local subgraph batch takes the same empty/non-empty SignedHGTLayer branch as full graph."""
    if isinstance(model, ChannelDecoupledSignedHGT):
        if batch["edge_src"].numel() == 0:
            has_local_s = False
            has_local_c = False
        else:
            c_mask = model._causal_mask(batch["edge_rel"])
            has_local_c = bool(c_mask.any().item())
            has_local_s = bool((~c_mask).any().item())
        if has_struct_edges and not has_local_s:
            struct_rel = next(
                (r for r in range(model.num_rel_types) if r not in model.causal_rel_types),
                0,
            )
            batch = _append_isolated_dummy_edge(batch, struct_rel)
        if has_causal_edges and not has_local_c and model.causal_rel_types:
            batch = _append_isolated_dummy_edge(batch, model.causal_rel_types[0])
        return batch
    if has_any_edges and batch["edge_src"].numel() == 0:
        return _append_isolated_dummy_edge(batch, 0)
    return batch


def _eval_uncapped_2hop_indices(
    model: nn.Module,
    cache: EgoSubgraphCache,
    indices: Sequence[int],
    dst_nodes: Sequence[int],
    extra_edges: Optional[List[Optional[Tuple[int, int, int, float, float]]]],
    skip_edges: Optional[List[Optional[Tuple[int, int, int]]]],
    device: torch.device,
    batch_size: int,
    deltas: np.ndarray,
    max_edges_per_batch: int = 65536,
) -> None:
    """Evaluate exact uncapped 2-hop counterfactual shifts with adaptive edge-budget chunking."""
    if not indices:
        return

    total_edges = cache.total_edge_count()
    is_decoupled = isinstance(model, ChannelDecoupledSignedHGT)
    total_causal = cache.count_edges_for_rels(model.causal_rel_types) if is_decoupled else 0
    total_struct = total_edges - total_causal if is_decoupled else 0

    pos = 0
    m = len(indices)
    while pos < m:
        chunk_idx: List[int] = []
        edge_budget = 0
        while pos < m and len(chunk_idx) < batch_size:
            i = indices[pos]
            c = int(dst_nodes[i])
            ex = extra_edges[i] if extra_edges is not None else None
            sk = skip_edges[i] if skip_edges is not None else None
            est = max(
                cache.estimate_local_2hop_edge_count(c),
                cache.estimate_local_2hop_edge_count(c, extra_edge=ex, skip_edge=sk),
            )
            if chunk_idx and edge_budget + est > max_edges_per_batch:
                break
            chunk_idx.append(i)
            edge_budget += est
            pos += 1

        chunk_dst = [int(dst_nodes[i]) for i in chunk_idx]
        ex_chunk = [extra_edges[i] for i in chunk_idx] if extra_edges is not None else None
        sk_chunk = [skip_edges[i] for i in chunk_idx] if skip_edges is not None else None

        base_batch = cache.extract_local_2hop_tensors(chunk_dst, device=device, cap_neighbors=False)
        base_batch = _align_batch_edge_presence(
            base_batch,
            model,
            has_any_edges=(total_edges > 0),
            has_struct_edges=(total_struct > 0),
            has_causal_edges=(total_causal > 0),
        )
        base_logits, _ = model.forward_subgraph(**base_batch)

        pert_batch = cache.extract_local_2hop_tensors(
            chunk_dst, extra_edges=ex_chunk, skip_edges=sk_chunk, device=device, cap_neighbors=False
        )
        # Check if any edit could leave the entire graph with 0 edges (or 0 struct/causal edges)
        if is_decoupled:
            has_pert_struct = total_struct > 0 or any(
                ex is not None and int(ex[1]) not in model.causal_rel_types for ex in (ex_chunk or [])
            )
            has_pert_causal = total_causal > 0 or any(
                ex is not None and int(ex[1]) in model.causal_rel_types for ex in (ex_chunk or [])
            )
            has_pert_any = has_pert_struct or has_pert_causal
        else:
            has_pert_struct = False
            has_pert_causal = False
            has_pert_any = total_edges > 0 or any(ex is not None for ex in (ex_chunk or []))

        pert_batch = _align_batch_edge_presence(
            pert_batch,
            model,
            has_any_edges=has_pert_any,
            has_struct_edges=has_pert_struct,
            has_causal_edges=has_pert_causal,
        )
        pert_logits, _ = model.forward_subgraph(**pert_batch)

        chunk_deltas = (pert_logits - base_logits).cpu().numpy()
        for local_i, orig_i in enumerate(chunk_idx):
            deltas[orig_i] = chunk_deltas[local_i]


@torch.no_grad()
def exact_counterfactual_logit_shifts(
    model: SignedHGTScorer,
    ego_cache: EgoSubgraphCache,
    dst_nodes: Sequence[int],
    extra_edges: Optional[List[Optional[Tuple[int, int, int, float, float]]]] = None,
    skip_edges: Optional[List[Optional[Tuple[int, int, int]]]] = None,
    device: torch.device = torch.device("cpu"),
    batch_size: int = 512,
) -> np.ndarray:
    """Compute exact full-graph delta_eta = eta(G_t + edit) - eta(G_t) without neighbor capping."""
    model.eval()
    n = len(dst_nodes)
    deltas = np.zeros(n, dtype=np.float32)
    if n == 0:
        return deltas

    cache = _unwrap_ego_cache(ego_cache)

    # Identify active edits (items with neither extra_edge nor skip_edge have exact shift 0.0)
    active_indices = [
        i for i in range(n)
        if (extra_edges is not None and extra_edges[i] is not None)
        or (skip_edges is not None and skip_edges[i] is not None)
    ]
    if not active_indices:
        return deltas

    if isinstance(model, ChannelDecoupledSignedHGT):
        causal_set = set(model.causal_rel_types)
        causal_indices: List[int] = []
        struct_indices: List[int] = []
        for i in active_indices:
            ex = extra_edges[i] if extra_edges is not None else None
            sk = skip_edges[i] if skip_edges is not None else None
            ex_is_struct = ex is not None and int(ex[1]) not in causal_set
            sk_is_struct = sk is not None and int(sk[1]) not in causal_set
            if ex_is_struct or sk_is_struct:
                struct_indices.append(i)
            else:
                causal_indices.append(i)

        if causal_indices:
            entry = cache.get_struct_cache_entry(model, device)
            if entry is None:
                g = build_full_graph_tensors(cache.node_features, cache.node_type, cache.edges, device)
                h0, h_struct = model.compute_full_structural_cache(
                    g["x"], g["node_type"], g["edge_src"], g["edge_dst"],
                    g["edge_rel"], g["edge_anc"], g["edge_sign"], g["edge_beta"],
                )
                entry = cache.set_struct_cache_entry(
                    model, device, model.causal_rel_types, h0, h_struct, g["node_type"]
                )
            h0 = entry["h0"]
            h_struct = entry["h_struct"]
            node_type_t = entry["node_type"]
            total_causal = cache.count_edges_for_rels(model.causal_rel_types)

            for start in range(0, len(causal_indices), batch_size):
                chunk_idx = causal_indices[start:start + batch_size]
                chunk_dst = [int(dst_nodes[i]) for i in chunk_idx]
                ex_chunk = [extra_edges[i] for i in chunk_idx] if extra_edges is not None else None
                sk_chunk = [skip_edges[i] for i in chunk_idx] if skip_edges is not None else None
                dst_t = torch.tensor(chunk_dst, dtype=torch.long, device=device)

                base_c, _ = cache.extract_causal_1hop_tensors(
                    chunk_dst, model.causal_rel_types, device=device
                )
                base_has_causal = torch.full(
                    (len(chunk_dst),), total_causal > 0, dtype=torch.bool, device=device
                )
                base_logits = model.forward_causal_from_struct_cache(
                    h0, h_struct, node_type_t, dst_t,
                    base_c["c_src_global"], base_c["c_dst_local"],
                    base_c["c_rel"], base_c["c_anc"], base_c["c_sign"], base_c["c_beta"],
                    graph_has_causal=base_has_causal,
                )

                pert_c, net_delta = cache.extract_causal_1hop_tensors(
                    chunk_dst, model.causal_rel_types,
                    extra_edges=ex_chunk, skip_edges=sk_chunk, device=device,
                )
                pert_has_causal = torch.from_numpy((total_causal + net_delta) > 0).to(device)
                pert_logits = model.forward_causal_from_struct_cache(
                    h0, h_struct, node_type_t, dst_t,
                    pert_c["c_src_global"], pert_c["c_dst_local"],
                    pert_c["c_rel"], pert_c["c_anc"], pert_c["c_sign"], pert_c["c_beta"],
                    graph_has_causal=pert_has_causal,
                )

                chunk_deltas = (pert_logits - base_logits).cpu().numpy()
                for local_i, orig_i in enumerate(chunk_idx):
                    deltas[orig_i] = chunk_deltas[local_i]

        if struct_indices:
            _eval_uncapped_2hop_indices(
                model, cache, struct_indices, dst_nodes, extra_edges, skip_edges,
                device=device, batch_size=batch_size, deltas=deltas,
            )
        return deltas

    _eval_uncapped_2hop_indices(
        model, cache, active_indices, dst_nodes, extra_edges, skip_edges,
        device=device, batch_size=batch_size, deltas=deltas,
    )
    return deltas
