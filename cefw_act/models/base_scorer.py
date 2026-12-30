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


_FULL_GRAPH_CACHE_MAX_ENTRIES = 4
_FULL_GRAPH_CACHE: "OrderedDict[tuple, dict]" = OrderedDict()


def clear_full_graph_cache() -> None:
    """Clear the bounded full-graph tensor cache."""
    _FULL_GRAPH_CACHE.clear()


def _make_full_graph_cache_key(
    node_features: np.ndarray,
    node_type: np.ndarray,
    edges: EdgeArray,
    device: torch.device,
) -> tuple:
    dev = torch.device(device)
    return (
        dev.type,
        dev.index,
        node_features.__array_interface__["data"][0],
        node_features.shape,
        node_features.dtype.str,
        node_type.__array_interface__["data"][0],
        node_type.shape,
        node_type.dtype.str,
        edges.src.__array_interface__["data"][0],
        edges.dst.__array_interface__["data"][0],
        edges.rel_type.__array_interface__["data"][0],
        edges.ancestry.__array_interface__["data"][0],
        edges.sign.__array_interface__["data"][0],
        edges.beta.__array_interface__["data"][0],
        len(edges),
    )


def _get_cached_full_graph(
    node_features: np.ndarray,
    node_type: np.ndarray,
    edges: EdgeArray,
    device: torch.device,
    model: Optional[nn.Module] = None,
) -> Tuple[dict, Optional[Tuple[Tuple[torch.Tensor, ...], Tuple[torch.Tensor, ...]]]]:
    key = _make_full_graph_cache_key(node_features, node_type, edges, device)
    entry = _FULL_GRAPH_CACHE.get(key)
    if entry is not None:
        _FULL_GRAPH_CACHE.move_to_end(key)
    else:
        entry = {
            "tensors": build_full_graph_tensors(node_features, node_type, edges, device),
            "split_edges": {},
        }
        _FULL_GRAPH_CACHE[key] = entry
        if len(_FULL_GRAPH_CACHE) > _FULL_GRAPH_CACHE_MAX_ENTRIES:
            _FULL_GRAPH_CACHE.popitem(last=False)

    g = entry["tensors"]
    split_edges = None
    if model is not None and hasattr(model, "split_graph_edges"):
        c_key = getattr(model, "causal_rel_types", ())
        split_edges = entry["split_edges"].get(c_key)
        if split_edges is None:
            split_edges = model.split_graph_edges(
                g["edge_src"], g["edge_dst"], g["edge_rel"],
                g["edge_anc"], g["edge_sign"], g["edge_beta"],
            )
            entry["split_edges"][c_key] = split_edges
    return g, split_edges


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
    """Train the 2-layer Signed-HGT base scorer on observed graph G_0 and freeze it."""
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

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.get("lr", 0.003)),
        weight_decay=float(cfg.get("weight_decay", 0.0005)),
    )
    epochs = int(cfg.get("epochs", 40))

    best_loss = float("inf")
    best_state = None
    history = []
    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        logits, _ = model.forward_subgraph(
            g["x"], g["node_type"], g["edge_src"], g["edge_dst"],
            g["edge_rel"], g["edge_anc"], g["edge_sign"], g["edge_beta"],
            split_edges=split_edges,
        )
        loss = F.binary_cross_entropy_with_logits(logits[tr_idx], y_all[tr_idx])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        if hasattr(model, "zero_unobserved_residuals"):
            model.zero_unobserved_residuals()

        if (ep + 1) % 5 == 0 or ep == epochs - 1:
            model.eval()
            with torch.no_grad():
                val_logits, _ = model.forward_subgraph(
                    g["x"], g["node_type"], g["edge_src"], g["edge_dst"],
                    g["edge_rel"], g["edge_anc"], g["edge_sign"], g["edge_beta"],
                    split_edges=split_edges,
                )
                v_loss = float(F.binary_cross_entropy_with_logits(val_logits[va_idx], y_all[va_idx]).item())
                v_probs = torch.sigmoid(val_logits[va_idx]).cpu().numpy()
                v_acc = float(((v_probs >= 0.5) == labels[val_genes]).mean())
            history.append({"epoch": ep + 1, "train_bce": float(loss.item()), "val_bce": v_loss, "val_acc": v_acc})
            if v_loss < best_loss:
                best_loss = v_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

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
    metrics = {
        "val_bce": round(best_loss, 4),
        "val_auprc": round(float(average_precision_score(labels[val_genes], probs[val_genes])), 4),
        "val_auroc": round(float(roc_auc_score(labels[val_genes], probs[val_genes])), 4),
        "val_acc": round(float(((probs[val_genes] >= 0.5) == labels[val_genes]).mean()), 4),
        "train_auroc": round(float(roc_auc_score(labels[train_genes], probs[train_genes])), 4),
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
) -> np.ndarray:
    """MC-dropout predictive samples [S, N] for BALD uncertainty baseline (weights stay frozen)."""
    model.train()  # activates dropout only; requires_grad remains False
    g, split_edges = _get_cached_full_graph(node_features, node_type, edges, device, model=model)
    idx_t = torch.from_numpy(node_indices.astype(np.int64)).to(device)
    outs = []
    for _ in range(mc_samples):
        logits, _ = model.forward_subgraph(
            g["x"], g["node_type"], g["edge_src"], g["edge_dst"],
            g["edge_rel"], g["edge_anc"], g["edge_sign"], g["edge_beta"],
            split_edges=split_edges,
        )
        outs.append(torch.sigmoid(logits[idx_t]))
    model.eval()
    return torch.stack(outs, dim=0).cpu().numpy()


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
    """Compute exact delta_eta = eta(G_t + edit) - eta(G_t) using local 2-hop ego-subgraphs."""
    model.eval()
    n = len(dst_nodes)
    if n == 0 or (extra_edges is None and skip_edges is None):
        return np.zeros(n, dtype=np.float32)

    target_device = torch.device(device)
    dst_arr = np.asarray(dst_nodes, dtype=np.int64)

    # Identify active queries that actually have an extra_edge or skip_edge perturbation
    active_idx = [
        i for i in range(n)
        if (extra_edges is not None and extra_edges[i] is not None)
        or (skip_edges is not None and skip_edges[i] is not None)
    ]
    if not active_idx:
        return np.zeros(n, dtype=np.float32)

    active_arr = np.asarray(active_idx, dtype=np.int64)
    active_dst = dst_arr[active_arr]

    # Cache unperturbed base_logits once per unique active dst_node on device
    uniq_dst, inv_idx = np.unique(active_dst, return_inverse=True)
    base_logits_uniq = torch.empty(len(uniq_dst), dtype=torch.float32, device=target_device)
    for start in range(0, len(uniq_dst), batch_size):
        end = min(start + batch_size, len(uniq_dst))
        base_batch = ego_cache.extract_local_2hop_tensors(uniq_dst[start:end], device=target_device)
        bl, _ = model.forward_subgraph(**base_batch)
        base_logits_uniq[start:end] = bl

    inv_t = torch.from_numpy(inv_idx)
    if target_device.type == "cuda":
        inv_t = inv_t.pin_memory().to(target_device, non_blocking=True)
    else:
        inv_t = inv_t.to(target_device)
    base_logits_active = base_logits_uniq[inv_t]

    # Accumulate deltas on device and perform a single final .cpu().numpy() readback
    deltas_t = torch.zeros(n, dtype=torch.float32, device=target_device)
    active_idx_t = torch.from_numpy(active_arr)
    if target_device.type == "cuda":
        active_idx_t = active_idx_t.pin_memory().to(target_device, non_blocking=True)
    else:
        active_idx_t = active_idx_t.to(target_device)

    m = len(active_idx)
    for start in range(0, m, batch_size):
        end = min(start + batch_size, m)
        chunk_pos = active_idx[start:end]
        chunk_dst = active_dst[start:end]
        sk_chunk = [skip_edges[i] for i in chunk_pos] if skip_edges is not None else None
        ex_chunk = [extra_edges[i] for i in chunk_pos] if extra_edges is not None else None

        pert_batch = ego_cache.extract_local_2hop_tensors(
            chunk_dst, extra_edges=ex_chunk, skip_edges=sk_chunk, device=target_device
        )
        pert_logits, _ = model.forward_subgraph(**pert_batch)
        deltas_t[active_idx_t[start:end]] = pert_logits - base_logits_active[start:end]

    return deltas_t.cpu().numpy()
