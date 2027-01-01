"""Frozen 2-layer Signed Heterogeneous Graph Transformer (Signed-HGT) base scorer.

Pure PyTorch implementation (zero dependency on torch_scatter), running natively
on both CPU and CUDA GPUs. Incorporates node-type projections, relation/ancestry
message transforms, and explicit signed effect_beta weighting so that flipping or
adding a signed edge induces a faithful logit shift.
"""

from __future__ import annotations

from collections import OrderedDict
import hashlib
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cefw_act.data.ego_cache import EgoSubgraphCache
from cefw_act.data.split_verifier import verify_disjoint_splits
from cefw_act.data.synthetic_oracle import EdgeArray, NODE_GENE, REL_GENE_DISEASE, REL_GENE_TISSUE
from cefw_act.models.amp_utils import (
    PaddedSequential,
    align_dim_8,
    amp_autocast,
    create_grad_scaler,
    fp32_autocast,
)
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

    def _anc_mask(self, dtype: torch.dtype) -> torch.Tensor:
        return _effective_residual_mask(self.observed_ancestries, dtype)

    @torch.no_grad()
    def zero_unobserved_residuals(self) -> None:
        anc_m = self._anc_mask(self.rel_att_scale_anc_res.dtype).view(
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
        agg = torch.zeros_like(h)
        if edge_src.numel() > 0:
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
        self.in_proj = PaddedSequential(
            in_dim,
            nn.Linear(align_dim_8(in_dim), hidden_dim),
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
        direct_bal = torch.zeros(N * ek_dim, device=x.device, dtype=x.dtype)
        if edge_src.numel() > 0:
            ek = edge_rel * self.num_ancestries + edge_anc
            flat_idx = edge_dst * ek_dim + ek
            direct_bal.index_add_(0, flat_idx, (edge_sign * edge_beta).to(x.dtype))
        direct_bal_ek = direct_bal.view(N, ek_dim)
        direct_bal_rel = direct_bal_ek.view(N, self.num_rel_types, self.num_ancestries).sum(dim=-1)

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
        use_feature_skip: bool = False,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.num_rel_types = num_rel_types
        self.num_ancestries = num_ancestries
        self.causal_rel_types = tuple(int(r) for r in causal_rel_types)
        self.causal_stat_dim = 8  # [pos, neg, disagree, net, log1p(deg), max_pos, max_neg, sas_net]
        self.use_feature_skip = bool(use_feature_skip)

        self.in_proj = PaddedSequential(
            in_dim,
            nn.Linear(align_dim_8(in_dim), hidden_dim),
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

        # Opt-in regularized residual node-feature skip connection (fused into structural state)
        if self.use_feature_skip:
            self.feat_skip_mlp = PaddedSequential(
                in_dim,
                nn.LayerNorm(in_dim),
                nn.Dropout(dropout),
                nn.Linear(align_dim_8(in_dim), hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
                pad_at_index=2,
            )
            self.feat_skip_gate = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim // 2),
                nn.GELU(),
                nn.Linear(hidden_dim // 2, 1),
            )
            nn.init.zeros_(self.feat_skip_gate[-1].weight)
            nn.init.zeros_(self.feat_skip_gate[-1].bias)
        else:
            self.feat_skip_mlp = None
            self.feat_skip_gate = None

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
        with fp32_autocast(device):
            stats = torch.zeros(num_nodes, self.causal_stat_dim, dtype=torch.float32, device=device)
            if c_dst.numel() == 0:
                return stats
            c_sign_f = c_sign.float()
            c_beta_f = c_beta.float()
            pos_m = torch.where(c_sign_f >= 0, c_beta_f, torch.zeros_like(c_beta_f))
            neg_m = torch.where(c_sign_f < 0, c_beta_f, torch.zeros_like(c_beta_f))
            signed_b = c_sign_f * c_beta_f
            sas_b = torch.where(c_anc == 1, signed_b, torch.zeros_like(signed_b))

            pos_sum = torch.zeros(num_nodes, dtype=torch.float32, device=device)
            neg_sum = torch.zeros(num_nodes, dtype=torch.float32, device=device)
            deg_c = torch.zeros(num_nodes, dtype=torch.float32, device=device)
            sas_sum = torch.zeros(num_nodes, dtype=torch.float32, device=device)
            pos_sum.index_add_(0, c_dst, pos_m)
            neg_sum.index_add_(0, c_dst, neg_m)
            deg_c.index_add_(0, c_dst, torch.ones_like(c_beta_f))
            sas_sum.index_add_(0, c_dst, sas_b)

            # Smooth max via scatter_reduce (PyTorch >= 1.12)
            max_pos = torch.zeros(num_nodes, dtype=torch.float32, device=device)
            max_neg = torch.zeros(num_nodes, dtype=torch.float32, device=device)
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
        if self.use_feature_skip and self.feat_skip_mlp is not None and self.feat_skip_gate is not None:
            h_skip = self.feat_skip_mlp(x)
            skip_gate = torch.sigmoid(self.feat_skip_gate(torch.cat([h_struct, h_skip], dim=-1)))
            h_struct = h_struct + skip_gate * h_skip

        # Pathway 2: Causal signed representation (normalized strictly by signed causal degree)
        causal_stats = self._compute_causal_stats(N, c_dst, c_anc, c_sign, c_beta, x.dtype, x.device)
        hc_msg = self.causal_layer1(h0, node_type, c_src, c_dst, c_rel, c_anc, c_sign, c_beta)
        h_causal = self.causal_fuse(torch.cat([hc_msg, self.causal_stat_proj(causal_stats)], dim=-1))

        # Learned scalar residual gate gamma_v in (0, 2)
        gamma_v = 2.0 * torch.sigmoid(self.gamma_gate(torch.cat([h_struct, causal_stats], dim=-1)))
        h_final = h_struct + gamma_v * h_causal

        # Direct causal signed balance: shared per-relation base + zero-init per-(rel, ancestry) residual
        ek_dim = self.num_rel_types * self.num_ancestries
        direct_bal = torch.zeros(N * ek_dim, device=x.device, dtype=x.dtype)
        if c_src.numel() > 0:
            ek = c_rel * self.num_ancestries + c_anc
            flat_idx = c_dst * ek_dim + ek
            direct_bal.index_add_(0, flat_idx, (c_sign * c_beta).to(x.dtype))
        direct_bal_ek = direct_bal.view(N, ek_dim)
        direct_bal_rel = direct_bal_ek.view(N, self.num_rel_types, self.num_ancestries).sum(dim=-1)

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
        if self.use_feature_skip and self.feat_skip_mlp is not None and self.feat_skip_gate is not None:
            h_skip = self.feat_skip_mlp(x)
            skip_gate = torch.sigmoid(self.feat_skip_gate(torch.cat([h_struct, h_skip], dim=-1)))
            h_struct = h_struct + skip_gate * h_skip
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

            anc_m = _effective_residual_mask(cl.observed_ancestries, dtype).view(1, cl.num_ancestries, 1)
            att_scale = cl.rel_att_scale_base[c_rel] + (cl.rel_att_scale_anc_res * anc_m)[c_rel, c_anc]
            msg_scale = cl.rel_msg_scale_base[c_rel] + (cl.rel_msg_scale_anc_res * anc_m)[c_rel, c_anc]
            msg_gate = cl.rel_msg_gate_base(c_rel) + (cl.rel_msg_gate_anc_res * anc_m)[c_rel, c_anc]

            q_e = Q_c[c_dst_local]
            k_e = K_u[inv_src]
            v_e = V_u[inv_src]

            att = (q_e * k_e).sum(dim=-1) / (cl.head_dim ** 0.5)
            att = att * att_scale + 0.15 * torch.log1p(c_beta.abs()).unsqueeze(-1)
            att_w = torch.sigmoid(att) * (0.35 + cl.beta_weight.abs() * c_beta.unsqueeze(-1))

            signed_base = cl.sign_msg_proj(torch.ones_like(v_e) * msg_gate)
            src_val = (v_e * msg_scale) + signed_base
            msg = src_val * c_sign.unsqueeze(-1)
            msg = (msg.view(-1, cl.num_heads, cl.head_dim) * att_w.unsqueeze(-1)).view(-1, cl.hidden_dim)
            msg = cl.dropout(msg)

            agg.index_add_(0, c_dst_local, msg)
            deg = torch.zeros(B, 1, device=device, dtype=dtype)
            deg.index_add_(0, c_dst_local, torch.ones(c_dst_local.shape[0], 1, device=device, dtype=dtype))
            agg = agg / torch.sqrt(deg.clamp(min=1.0))

        h1_mp = cl.norm1(h0_c + cl.dropout(cl.out_proj(agg)))
        hc_msg = cl.norm2(h1_mp + cl.dropout(cl.ffn(h1_mp)))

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

        dbr_c = db_c.view(B, self.num_rel_types, self.num_ancestries).sum(dim=-1)
        anc_m_ro = _effective_residual_mask(self.observed_ancestries, dtype)
        anc_flat_ro = anc_m_ro.repeat(self.num_rel_types).unsqueeze(0)
        readout = self.signed_readout_rel(dbr_c).squeeze(-1) + F.linear(
            db_c, self.signed_readout_anc_res.weight * anc_flat_ro
        ).squeeze(-1)
        logits = (
            self.head(torch.cat([h0_c, hf_c, causal_stats], dim=-1)).squeeze(-1)
            + readout
            + self.conflict_readout(causal_stats).squeeze(-1)
        )
        return logits

    def freeze(self) -> None:
        self.eval()
        for p in self.parameters():
            p.requires_grad = False


def _compute_sign_structural_features(
    x: torch.Tensor,
    s_src: torch.Tensor,
    s_dst: torch.Tensor,
) -> torch.Tensor:
    """Compute SIGN-style multi-hop structural aggregations [1-hop mean, 1-hop max, 2-hop mean].

    Strictly uses only the provided structural edge subset (s_src -> s_dst), guaranteeing
    zero leakage when called on stripped tr_fit / tr_val subgraphs.
    """
    n_nodes, in_dim = x.shape
    device, dtype = x.device, x.dtype
    if s_src.numel() == 0:
        zeros = torch.zeros(n_nodes, in_dim, device=device, dtype=dtype)
        return torch.cat([zeros, zeros, zeros], dim=-1)

    deg = torch.zeros(n_nodes, 1, device=device, dtype=dtype)
    deg.index_add_(0, s_dst, torch.ones(s_dst.shape[0], 1, device=device, dtype=dtype))
    inv_deg = torch.where(deg > 0.0, 1.0 / deg.clamp(min=1.0), torch.zeros_like(deg))

    # 1-hop mean
    h1_sum = torch.zeros(n_nodes, in_dim, device=device, dtype=dtype)
    h1_sum.index_add_(0, s_dst, x[s_src])
    h1_mean = h1_sum * inv_deg

    # 1-hop max (zero-filled for isolated nodes)
    h1_max = torch.full((n_nodes, in_dim), -1e9, device=device, dtype=dtype)
    h1_max.index_reduce_(0, s_dst, x[s_src], reduce="amax", include_self=True)
    h1_max = torch.where(deg > 0.0, h1_max, torch.zeros_like(h1_max))

    # 2-hop mean (structural propagation of 1-hop mean)
    h2_sum = torch.zeros(n_nodes, in_dim, device=device, dtype=dtype)
    h2_sum.index_add_(0, s_dst, h1_mean[s_src])
    h2_mean = h2_sum * inv_deg

    return torch.cat([h1_mean, h1_max, h2_mean], dim=-1)


def _aggregate_sign_causal_1hop(
    x_global: torch.Tensor,
    n_centers: int,
    c_src_global: torch.Tensor,
    c_dst_local: torch.Tensor,
    c_rel: torch.Tensor,
    c_anc: torch.Tensor,
    c_sign: torch.Tensor,
    c_beta: torch.Tensor,
    num_rel_types: int,
    num_ancestries: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Aggregate 1-hop signed causal features, conflict stats, and signed readouts."""
    device, dtype = x_global.device, x_global.dtype
    in_dim = x_global.shape[1]
    ek_dim = num_rel_types * num_ancestries
    c1_signed = torch.zeros(n_centers, in_dim, device=device, dtype=dtype)
    db_ek = torch.zeros(n_centers, ek_dim, device=device, dtype=dtype)
    pos_w = torch.zeros(n_centers, device=device, dtype=dtype)
    neg_w = torch.zeros(n_centers, device=device, dtype=dtype)
    pos_cnt = torch.zeros(n_centers, device=device, dtype=dtype)
    neg_cnt = torch.zeros(n_centers, device=device, dtype=dtype)

    if c_src_global.numel() > 0:
        c_beta_t = c_beta.to(dtype)
        c_sign_t = c_sign.to(dtype)
        c_w = (c_sign_t * c_beta_t).unsqueeze(-1)
        abs_b = c_beta_t.abs()

        c_sum = torch.zeros(n_centers, in_dim, device=device, dtype=dtype)
        c_sum.index_add_(0, c_dst_local, x_global[c_src_global] * c_w)
        c_wsum = torch.zeros(n_centers, 1, device=device, dtype=dtype)
        c_wsum.index_add_(0, c_dst_local, abs_b.unsqueeze(-1))
        c1_signed = c_sum / c_wsum.clamp(min=1.0)

        pos_m = (c_sign_t > 0).to(dtype)
        neg_m = (c_sign_t < 0).to(dtype)
        pos_w.index_add_(0, c_dst_local, abs_b * pos_m)
        neg_w.index_add_(0, c_dst_local, abs_b * neg_m)
        pos_cnt.index_add_(0, c_dst_local, pos_m)
        neg_cnt.index_add_(0, c_dst_local, neg_m)

        ek = (c_rel.clamp(0, num_rel_types - 1) * num_ancestries
              + c_anc.clamp(0, num_ancestries - 1))
        contrib = torch.zeros(c_src_global.shape[0], ek_dim, device=device, dtype=dtype)
        contrib.scatter_(1, ek.unsqueeze(-1), (c_sign_t * c_beta_t).unsqueeze(-1))
        db_ek.index_add_(0, c_dst_local, contrib)

    tot_w = pos_w + neg_w
    conflict_mass = torch.minimum(pos_w, neg_w)
    conflict_ratio = conflict_mass / (tot_w + 1e-6)
    causal_stats = torch.stack(
        [
            pos_w,
            neg_w,
            pos_w - neg_w,
            conflict_mass,
            conflict_ratio,
            torch.log1p(pos_cnt + neg_cnt),
        ],
        dim=-1,
    )
    db_rel = db_ek.view(n_centers, num_rel_types, num_ancestries).sum(dim=-1)
    return c1_signed, causal_stats, db_rel, db_ek


class SIGNMultiHopScorer(nn.Module):
    """SIGN-style Multi-Hop Tabular Residual MLP Scorer (Frasca et al., ICML 2020 GRL+).

    Precomputes 0-hop (x_v), 1-hop structural mean/max, and 2-hop structural mean aggregations
    strictly on structural edges, plus 1-hop causal signed aggregations on causal edges
    (REL_GENE_TISSUE, REL_GENE_DISEASE). Preserves exact O(1)-hop structural-cache
    counterfactual parity for witness scoring and world-model replay.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 64,
        num_node_types: int = 4,
        num_rel_types: int = 4,
        num_ancestries: int = 2,
        causal_rel_types: Tuple[int, ...] = (REL_GENE_TISSUE, REL_GENE_DISEASE),
        dropout: float = 0.35,
        causal_logit_cap: float = 0.0,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_rel_types = int(num_rel_types)
        self.num_ancestries = int(num_ancestries)
        self.causal_rel_types = tuple(int(r) for r in causal_rel_types)
        self.dropout = float(dropout)
        self.causal_logit_cap = max(0.0, float(causal_logit_cap))

        self.node_type_emb = nn.Embedding(int(num_node_types), self.hidden_dim)
        self.register_buffer("observed_rels", torch.ones(self.num_rel_types, dtype=torch.bool))
        self.register_buffer("observed_ancestries", torch.ones(self.num_ancestries, dtype=torch.bool))

        # 0-hop residual stem + 3x structural hop encoder + 1-hop signed causal encoder
        self.x0_proj = nn.Sequential(
            nn.Linear(self.in_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
        )
        self.struct_proj = nn.Sequential(
            nn.Linear(3 * self.in_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
        )
        self.causal_proj = nn.Sequential(
            nn.Linear(self.in_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
        )
        fused_dim = 3 * self.hidden_dim + 6
        self.res_in = nn.Sequential(
            nn.Linear(fused_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout),
        )
        self.res_block = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
        )
        self.head = nn.Linear(self.hidden_dim, 1)
        self.signed_readout_rel = nn.Linear(self.num_rel_types, 1, bias=False)
        self.signed_readout_anc_res = nn.Linear(self.num_rel_types * self.num_ancestries, 1, bias=False)
        self.conflict_readout = nn.Linear(6, 1, bias=False)

    def set_observed_support(
        self,
        observed_rels: Optional[Sequence[bool] | np.ndarray | torch.Tensor] = None,
        observed_ancestries: Optional[Sequence[bool] | np.ndarray | torch.Tensor] = None,
    ) -> None:
        if observed_rels is not None:
            r_t = torch.as_tensor(observed_rels, dtype=torch.bool, device=self.observed_rels.device)
            if r_t.numel() == self.num_rel_types:
                self.observed_rels.copy_(r_t.view(self.num_rel_types))
        if observed_ancestries is not None:
            a_t = torch.as_tensor(observed_ancestries, dtype=torch.bool, device=self.observed_ancestries.device)
            if a_t.numel() == self.num_ancestries:
                self.observed_ancestries.copy_(a_t.view(self.num_ancestries))
        self.zero_unobserved_residuals()

    @torch.no_grad()
    def zero_unobserved_residuals(self) -> None:
        anc_m = _effective_residual_mask(self.observed_ancestries, self.signed_readout_anc_res.weight.dtype)
        anc_flat = anc_m.repeat(self.num_rel_types).unsqueeze(0)
        self.signed_readout_anc_res.weight.mul_(anc_flat)

    def split_graph_edges(
        self,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_rel: torch.Tensor,
        edge_anc: torch.Tensor,
        edge_sign: torch.Tensor,
        edge_beta: torch.Tensor,
    ) -> Tuple[Tuple[torch.Tensor, ...], Tuple[torch.Tensor, ...]]:
        if edge_rel.numel() == 0:
            empty = (edge_src, edge_dst, edge_rel, edge_anc, edge_sign, edge_beta)
            return empty, empty
        causal_mask = torch.zeros_like(edge_rel, dtype=torch.bool)
        for r in self.causal_rel_types:
            causal_mask = causal_mask | (edge_rel == r)
        struct_mask = ~causal_mask
        struct_edges = (
            edge_src[struct_mask], edge_dst[struct_mask], edge_rel[struct_mask],
            edge_anc[struct_mask], edge_sign[struct_mask], edge_beta[struct_mask],
        )
        causal_edges = (
            edge_src[causal_mask], edge_dst[causal_mask], edge_rel[causal_mask],
            edge_anc[causal_mask], edge_sign[causal_mask], edge_beta[causal_mask],
        )
        return struct_edges, causal_edges

    def _aggregate_causal_1hop(
        self,
        x_global: torch.Tensor,
        n_centers: int,
        c_src_global: torch.Tensor,
        c_dst_local: torch.Tensor,
        c_rel: torch.Tensor,
        c_anc: torch.Tensor,
        c_sign: torch.Tensor,
        c_beta: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Aggregate 1-hop signed causal features, conflict stats, and signed readouts."""
        return _aggregate_sign_causal_1hop(
            x_global, n_centers, c_src_global, c_dst_local, c_rel, c_anc, c_sign, c_beta,
            self.num_rel_types, self.num_ancestries,
        )

    def precompute_graph_features(
        self,
        x: torch.Tensor,
        node_type: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_rel: torch.Tensor,
        edge_anc: torch.Tensor,
        edge_sign: torch.Tensor,
        edge_beta: torch.Tensor,
        split_edges: Optional[Tuple[Tuple[torch.Tensor, ...], Tuple[torch.Tensor, ...]]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Precompute all SIGN multi-hop structural and 1-hop causal tensors for fast MLP training."""
        if split_edges is None:
            struct_edges, causal_edges = self.split_graph_edges(
                edge_src, edge_dst, edge_rel, edge_anc, edge_sign, edge_beta
            )
        else:
            struct_edges, causal_edges = split_edges
        s_src, s_dst, _, _, _, _ = struct_edges
        c_src, c_dst, c_rel, c_anc, c_sign, c_beta = causal_edges

        h_struct_raw = _compute_sign_structural_features(x, s_src, s_dst)
        c1_signed, causal_stats, db_rel, db_ek = self._aggregate_causal_1hop(
            x, x.shape[0], c_src, c_dst, c_rel, c_anc, c_sign, c_beta
        )
        return {
            "x0": x,
            "h_struct_raw": h_struct_raw,
            "c1_signed": c1_signed,
            "causal_stats": causal_stats,
            "db_rel": db_rel,
            "db_ek": db_ek,
            "node_type": node_type,
        }

    def forward_precomputed(
        self,
        x0: torch.Tensor,
        h_struct_raw: torch.Tensor,
        c1_signed: torch.Tensor,
        causal_stats: torch.Tensor,
        db_rel: torch.Tensor,
        db_ek: torch.Tensor,
        node_type: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h0 = self.x0_proj(x0) + self.node_type_emb(node_type.clamp(0, self.node_type_emb.num_embeddings - 1))
        hs = self.struct_proj(h_struct_raw)
        if self.causal_logit_cap > 0.0:
            c1_in = torch.tanh(c1_signed / 3.0)
            stats_in = torch.tanh(causal_stats / 3.0)
        else:
            c1_in = c1_signed
            stats_in = causal_stats
        hc = self.causal_proj(c1_in)
        fused = torch.cat([h0, hs, hc, stats_in], dim=-1)
        h_mid = self.res_in(fused)
        h_final = F.gelu(h_mid + self.res_block(h_mid) + h0)

        anc_m_ro = _effective_residual_mask(self.observed_ancestries, db_ek.dtype)
        anc_flat_ro = anc_m_ro.repeat(self.num_rel_types).unsqueeze(0)
        readout = self.signed_readout_rel(db_rel).squeeze(-1) + F.linear(
            db_ek, self.signed_readout_anc_res.weight * anc_flat_ro
        ).squeeze(-1)
        raw_causal_readout = readout + self.conflict_readout(stats_in).squeeze(-1)
        if self.causal_logit_cap > 0.0:
            cap = self.causal_logit_cap
            causal_readout = cap * torch.tanh(raw_causal_readout / cap)
        else:
            causal_readout = raw_causal_readout
        logits = self.head(h_final).squeeze(-1) + causal_readout
        return logits, h_final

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
        feats = self.precompute_graph_features(
            x, node_type, edge_src, edge_dst, edge_rel, edge_anc, edge_sign, edge_beta,
            split_edges=split_edges,
        )
        if center_idx is not None:
            return self.forward_precomputed(
                feats["x0"][center_idx],
                feats["h_struct_raw"][center_idx],
                feats["c1_signed"][center_idx],
                feats["causal_stats"][center_idx],
                feats["db_rel"][center_idx],
                feats["db_ek"][center_idx],
                feats["node_type"][center_idx],
            )
        return self.forward_precomputed(
            feats["x0"],
            feats["h_struct_raw"],
            feats["c1_signed"],
            feats["causal_stats"],
            feats["db_rel"],
            feats["db_ek"],
            feats["node_type"],
        )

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
        """Compute (x, h_struct_raw) once on the full structural subgraph for O(1)-hop counterfactuals."""
        struct_edges, _ = self.split_graph_edges(
            edge_src, edge_dst, edge_rel, edge_anc, edge_sign, edge_beta
        )
        s_src, s_dst, _, _, _, _ = struct_edges
        h_struct_raw = _compute_sign_structural_features(x, s_src, s_dst)
        return x, h_struct_raw

    @torch.no_grad()
    def forward_causal_from_struct_cache(
        self,
        h0: torch.Tensor,
        h_struct: torch.Tensor,
        node_type: torch.Tensor,
        center_idx: torch.Tensor,
        c_src_global: torch.Tensor,
        c_dst_local: torch.Tensor,
        c_rel: torch.Tensor,
        c_anc: torch.Tensor,
        c_sign: torch.Tensor,
        c_beta: torch.Tensor,
        graph_has_causal: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Exact O(1)-hop causal counterfactual evaluation from cached (x, h_struct_raw)."""
        n_centers = int(center_idx.shape[0])
        c1_signed, causal_stats, db_rel, db_ek = self._aggregate_causal_1hop(
            h0, n_centers, c_src_global, c_dst_local, c_rel, c_anc, c_sign, c_beta
        )
        logits, _ = self.forward_precomputed(
            h0[center_idx],
            h_struct[center_idx],
            c1_signed,
            causal_stats,
            db_rel,
            db_ek,
            node_type[center_idx],
        )
        return logits

    def freeze(self) -> None:
        self.eval()
        for p in self.parameters():
            p.requires_grad = False


class GBDTSIGNScorer(nn.Module):
    """Fast, zero-leakage Tabular GBDT + Regularized Linear SIGN Scorer.

    Consumes the exact same precomputed stripped-subgraph SIGN features
    `[x0, h1_mean, h1_max, h2_mean, c1_signed, causal_stats, db_rel, db_ek]`
    as `SIGNMultiHopScorer`, fits a strongly regularized `HistGradientBoostingClassifier`
    plus standardized L2 `LogisticRegression` strictly on `tr_genes`, and preserves exact
    O(1)-hop structural-cache counterfactual parity for `EnsembleBaseScorer` and witness scoring.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 64,
        num_node_types: int = 4,
        num_rel_types: int = 4,
        num_ancestries: int = 2,
        causal_rel_types: Tuple[int, ...] = (REL_GENE_TISSUE, REL_GENE_DISEASE),
        gbdt_max_depth: int = 4,
        gbdt_max_iter: int = 150,
        gbdt_learning_rate: float = 0.05,
        gbdt_min_samples_leaf: int = 20,
        gbdt_l2_regularization: float = 2.0,
        linear_c: float = 0.2,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_rel_types = int(num_rel_types)
        self.num_ancestries = int(num_ancestries)
        self.causal_rel_types = tuple(int(r) for r in causal_rel_types)
        self.gbdt_max_depth = int(gbdt_max_depth)
        self.gbdt_max_iter = int(gbdt_max_iter)
        self.gbdt_learning_rate = float(gbdt_learning_rate)
        self.gbdt_min_samples_leaf = int(gbdt_min_samples_leaf)
        self.gbdt_l2_regularization = float(gbdt_l2_regularization)
        self.linear_c = float(linear_c)

        # Lightweight embedding metadata for full compatibility with predict_logits / EnsembleBaseScorer
        self.node_type_emb = nn.Embedding(int(num_node_types), self.hidden_dim)
        for p in self.node_type_emb.parameters():
            p.requires_grad = False
        self.register_buffer("observed_rels", torch.ones(self.num_rel_types, dtype=torch.bool))
        self.register_buffer("observed_ancestries", torch.ones(self.num_ancestries, dtype=torch.bool))
        self.register_buffer("gbdt_lin_alpha", torch.tensor(0.5, dtype=torch.float32))

        self._gbdt = None
        self._scaler = None
        self._logreg = None
        self._const_logit: Optional[float] = None
        self._is_fitted: bool = False

    def set_observed_support(
        self,
        observed_rels: Optional[Sequence[bool] | np.ndarray | torch.Tensor] = None,
        observed_ancestries: Optional[Sequence[bool] | np.ndarray | torch.Tensor] = None,
    ) -> None:
        if observed_rels is not None:
            r_t = torch.as_tensor(observed_rels, dtype=torch.bool, device=self.observed_rels.device)
            if r_t.numel() == self.num_rel_types:
                self.observed_rels.copy_(r_t.view(self.num_rel_types))
        if observed_ancestries is not None:
            a_t = torch.as_tensor(observed_ancestries, dtype=torch.bool, device=self.observed_ancestries.device)
            if a_t.numel() == self.num_ancestries:
                self.observed_ancestries.copy_(a_t.view(self.num_ancestries))

    @torch.no_grad()
    def zero_unobserved_residuals(self) -> None:
        # Unobserved ancestry columns in db_ek are masked at feature assembly time.
        return None

    def split_graph_edges(
        self,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_rel: torch.Tensor,
        edge_anc: torch.Tensor,
        edge_sign: torch.Tensor,
        edge_beta: torch.Tensor,
    ) -> Tuple[Tuple[torch.Tensor, ...], Tuple[torch.Tensor, ...]]:
        if edge_rel.numel() == 0:
            empty = (edge_src, edge_dst, edge_rel, edge_anc, edge_sign, edge_beta)
            return empty, empty
        causal_mask = torch.zeros_like(edge_rel, dtype=torch.bool)
        for r in self.causal_rel_types:
            causal_mask = causal_mask | (edge_rel == r)
        struct_mask = ~causal_mask
        struct_edges = (
            edge_src[struct_mask], edge_dst[struct_mask], edge_rel[struct_mask],
            edge_anc[struct_mask], edge_sign[struct_mask], edge_beta[struct_mask],
        )
        causal_edges = (
            edge_src[causal_mask], edge_dst[causal_mask], edge_rel[causal_mask],
            edge_anc[causal_mask], edge_sign[causal_mask], edge_beta[causal_mask],
        )
        return struct_edges, causal_edges

    def _assemble_tabular_matrix(
        self,
        x0: torch.Tensor,
        h_struct_raw: torch.Tensor,
        c1_signed: torch.Tensor,
        causal_stats: torch.Tensor,
        db_rel: torch.Tensor,
        db_ek: torch.Tensor,
    ) -> np.ndarray:
        anc_m = _effective_residual_mask(self.observed_ancestries, torch.float32).to(db_ek.device)
        anc_flat = anc_m.repeat(self.num_rel_types).unsqueeze(0)
        db_ek_masked = db_ek.float() * anc_flat
        feat = torch.cat(
            [
                x0.float(),
                h_struct_raw.float(),
                c1_signed.float(),
                causal_stats.float(),
                db_rel.float(),
                db_ek_masked,
            ],
            dim=-1,
        )
        arr = feat.detach().cpu().numpy().astype(np.float32, copy=False)
        return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    def precompute_graph_features(
        self,
        x: torch.Tensor,
        node_type: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_rel: torch.Tensor,
        edge_anc: torch.Tensor,
        edge_sign: torch.Tensor,
        edge_beta: torch.Tensor,
        split_edges: Optional[Tuple[Tuple[torch.Tensor, ...], Tuple[torch.Tensor, ...]]] = None,
    ) -> Dict[str, torch.Tensor]:
        if split_edges is None:
            struct_edges, causal_edges = self.split_graph_edges(
                edge_src, edge_dst, edge_rel, edge_anc, edge_sign, edge_beta
            )
        else:
            struct_edges, causal_edges = split_edges
        s_src, s_dst, _, _, _, _ = struct_edges
        c_src, c_dst, c_rel, c_anc, c_sign, c_beta = causal_edges
        h_struct_raw = _compute_sign_structural_features(x.float(), s_src, s_dst)
        c1_signed, causal_stats, db_rel, db_ek = _aggregate_sign_causal_1hop(
            x.float(), x.shape[0], c_src, c_dst, c_rel, c_anc, c_sign, c_beta,
            self.num_rel_types, self.num_ancestries,
        )
        return {
            "x0": x.float(),
            "h_struct_raw": h_struct_raw,
            "c1_signed": c1_signed,
            "causal_stats": causal_stats,
            "db_rel": db_rel,
            "db_ek": db_ek,
            "node_type": node_type,
        }

    def fit_from_precomputed(
        self,
        tr_feats: Dict[str, torch.Tensor],
        tr_genes: np.ndarray,
        labels: np.ndarray,
        val_feats: Optional[Dict[str, torch.Tensor]] = None,
        val_genes: Optional[np.ndarray] = None,
        seed: int = 42,
    ) -> Tuple[dict, Optional[np.ndarray]]:
        """Fit HistGradientBoostingClassifier + standardized L2 LogisticRegression strictly on tr_genes."""
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score
        from sklearn.preprocessing import StandardScaler

        tr_idx = torch.as_tensor(np.asarray(tr_genes, dtype=np.int64), device=tr_feats["x0"].device)
        X_tr = self._assemble_tabular_matrix(
            tr_feats["x0"][tr_idx],
            tr_feats["h_struct_raw"][tr_idx],
            tr_feats["c1_signed"][tr_idx],
            tr_feats["causal_stats"][tr_idx],
            tr_feats["db_rel"][tr_idx],
            tr_feats["db_ek"][tr_idx],
        )
        y_tr = np.asarray(labels[tr_genes], dtype=np.int64)

        X_val: Optional[np.ndarray] = None
        y_val: Optional[np.ndarray] = None
        if val_feats is not None and val_genes is not None and len(val_genes) > 0:
            va_idx = torch.as_tensor(np.asarray(val_genes, dtype=np.int64), device=val_feats["x0"].device)
            X_val = self._assemble_tabular_matrix(
                val_feats["x0"][va_idx],
                val_feats["h_struct_raw"][va_idx],
                val_feats["c1_signed"][va_idx],
                val_feats["causal_stats"][va_idx],
                val_feats["db_rel"][va_idx],
                val_feats["db_ek"][va_idx],
            )
            y_val = np.asarray(labels[val_genes], dtype=np.int64)

        if len(np.unique(y_tr)) < 2:
            p_bar = float(np.clip(np.mean(y_tr) if len(y_tr) > 0 else 0.5, 1e-4, 1.0 - 1e-4))
            self._const_logit = float(np.log(p_bar / (1.0 - p_bar)))
            self._gbdt = None
            self._scaler = None
            self._logreg = None
            self._is_fitted = True
            val_logits = (
                np.full(len(y_val), self._const_logit, dtype=np.float32)
                if y_val is not None
                else None
            )
            return {"val_auroc": 0.5, "gbdt_lin_alpha": 0.5}, val_logits

        eff_min_leaf = min(self.gbdt_min_samples_leaf, max(2, len(y_tr) // 6))
        gbdt = HistGradientBoostingClassifier(
            max_depth=self.gbdt_max_depth,
            max_iter=self.gbdt_max_iter,
            learning_rate=self.gbdt_learning_rate,
            min_samples_leaf=eff_min_leaf,
            l2_regularization=self.gbdt_l2_regularization,
            early_stopping=False,
            random_state=int(seed),
        )
        gbdt.fit(X_tr, y_tr)

        scaler = StandardScaler()
        X_tr_scaled = scaler.fit_transform(X_tr)
        logreg = LogisticRegression(
            C=self.linear_c,
            max_iter=500,
            random_state=int(seed),
        )
        logreg.fit(X_tr_scaled, y_tr)

        self._gbdt = gbdt
        self._scaler = scaler
        self._logreg = logreg
        self._const_logit = None
        self._is_fitted = True

        alpha = 0.5
        val_logits_out: Optional[np.ndarray] = None
        val_auc = 0.5
        if X_val is not None and y_val is not None:
            l_gbdt = np.asarray(gbdt.decision_function(X_val), dtype=np.float64).ravel()
            l_lin = np.asarray(logreg.decision_function(scaler.transform(X_val)), dtype=np.float64).ravel()
            if len(np.unique(y_val)) == 2:
                alpha = _fit_auroc_blend_alpha(l_gbdt, l_lin, y_val.astype(np.float64))
            val_logits_out = ((1.0 - alpha) * l_gbdt + alpha * l_lin).astype(np.float32)
            if len(np.unique(y_val)) == 2:
                val_probs = 1.0 / (1.0 + np.exp(-np.clip(val_logits_out, -30.0, 30.0)))
                val_auc = float(roc_auc_score(y_val, val_probs))
        self.gbdt_lin_alpha.fill_(float(alpha))
        return {
            "val_auroc": round(val_auc, 4),
            "gbdt_lin_alpha": round(float(alpha), 4),
        }, val_logits_out

    def _predict_logits_from_matrix(self, X_mat: np.ndarray, device: torch.device) -> torch.Tensor:
        n = int(X_mat.shape[0])
        if n == 0:
            return torch.zeros(0, dtype=torch.float32, device=device)
        if not self._is_fitted:
            return torch.zeros(n, dtype=torch.float32, device=device)
        if self._const_logit is not None or self._gbdt is None or self._logreg is None or self._scaler is None:
            val = 0.0 if self._const_logit is None else float(self._const_logit)
            return torch.full((n,), val, dtype=torch.float32, device=device)
        alpha = float(self.gbdt_lin_alpha.item())
        l_gbdt = np.asarray(self._gbdt.decision_function(X_mat), dtype=np.float64).ravel()
        l_lin = np.asarray(self._logreg.decision_function(self._scaler.transform(X_mat)), dtype=np.float64).ravel()
        logits_np = ((1.0 - alpha) * l_gbdt + alpha * l_lin).astype(np.float32)
        return torch.from_numpy(logits_np).to(device=device, dtype=torch.float32)

    @torch.no_grad()
    def forward_precomputed(
        self,
        x0: torch.Tensor,
        h_struct_raw: torch.Tensor,
        c1_signed: torch.Tensor,
        causal_stats: torch.Tensor,
        db_rel: torch.Tensor,
        db_ek: torch.Tensor,
        node_type: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        del node_type
        X_mat = self._assemble_tabular_matrix(x0, h_struct_raw, c1_signed, causal_stats, db_rel, db_ek)
        logits = self._predict_logits_from_matrix(X_mat, device=x0.device)
        h_zeros = torch.zeros((x0.shape[0], self.hidden_dim), dtype=torch.float32, device=x0.device)
        return logits, h_zeros

    @torch.no_grad()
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
        feats = self.precompute_graph_features(
            x, node_type, edge_src, edge_dst, edge_rel, edge_anc, edge_sign, edge_beta,
            split_edges=split_edges,
        )
        if center_idx is not None:
            return self.forward_precomputed(
                feats["x0"][center_idx],
                feats["h_struct_raw"][center_idx],
                feats["c1_signed"][center_idx],
                feats["causal_stats"][center_idx],
                feats["db_rel"][center_idx],
                feats["db_ek"][center_idx],
                feats["node_type"][center_idx],
            )
        return self.forward_precomputed(
            feats["x0"],
            feats["h_struct_raw"],
            feats["c1_signed"],
            feats["causal_stats"],
            feats["db_rel"],
            feats["db_ek"],
            feats["node_type"],
        )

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
        """Compute (x_fp32, h_struct_raw) once on the full structural subgraph for O(1)-hop counterfactuals."""
        del node_type
        struct_edges, _ = self.split_graph_edges(
            edge_src, edge_dst, edge_rel, edge_anc, edge_sign, edge_beta
        )
        s_src, s_dst, _, _, _, _ = struct_edges
        x_f = x.float()
        h_struct_raw = _compute_sign_structural_features(x_f, s_src, s_dst)
        return x_f, h_struct_raw

    @torch.no_grad()
    def forward_causal_from_struct_cache(
        self,
        h0: torch.Tensor,
        h_struct: torch.Tensor,
        node_type: torch.Tensor,
        center_idx: torch.Tensor,
        c_src_global: torch.Tensor,
        c_dst_local: torch.Tensor,
        c_rel: torch.Tensor,
        c_anc: torch.Tensor,
        c_sign: torch.Tensor,
        c_beta: torch.Tensor,
        graph_has_causal: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Exact O(1)-hop causal counterfactual evaluation from cached (x, h_struct_raw)."""
        del graph_has_causal
        n_centers = int(center_idx.shape[0])
        c1_signed, causal_stats, db_rel, db_ek = _aggregate_sign_causal_1hop(
            h0.float(), n_centers, c_src_global, c_dst_local, c_rel, c_anc, c_sign, c_beta,
            self.num_rel_types, self.num_ancestries,
        )
        logits, _ = self.forward_precomputed(
            h0[center_idx],
            h_struct[center_idx],
            c1_signed,
            causal_stats,
            db_rel,
            db_ek,
            node_type[center_idx],
        )
        return logits

    def freeze(self) -> None:
        self.eval()
        for p in self.parameters():
            p.requires_grad = False


class SmoothLinearSIGNScorer(nn.Module):
    """GPU-native Smooth Multi-C Bagged Standardized L2 Linear SIGN Scorer.

    Consumes the exact same precomputed stripped-subgraph SIGN features
    `[x0, h1_mean, h1_max, h2_mean, c1_signed, causal_stats, db_rel, db_ek]`
    as `SIGNMultiHopScorer` / `GBDTSIGNScorer`, fits a multi-C bagged standardized
    L2 `LogisticRegression` ensemble strictly on `tr_genes` (selecting/averaging across
    C strictly on `tr_val` AUROC), and folds the standardized linear weights + intercept
    into a native PyTorch `nn.Linear(feat_dim, 1)` layer.

    Runs 100% on-device (GPU/CPU) in <0.1ms with zero decision-tree discontinuities
    and exact O(1)-hop structural-cache counterfactual parity.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 64,
        num_node_types: int = 4,
        num_rel_types: int = 4,
        num_ancestries: int = 2,
        causal_rel_types: Tuple[int, ...] = (REL_GENE_TISSUE, REL_GENE_DISEASE),
        c_grid: Sequence[float] = (0.02, 0.08, 0.3),
        num_bags: int = 3,
        bag_frac: float = 0.85,
        c_weight_tau: float = 0.02,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_rel_types = int(num_rel_types)
        self.num_ancestries = int(num_ancestries)
        self.causal_rel_types = tuple(int(r) for r in causal_rel_types)
        self.c_grid = tuple(float(c) for c in c_grid)
        self.num_bags = max(1, int(num_bags))
        self.bag_frac = float(bag_frac)
        self.c_weight_tau = float(c_weight_tau)
        self.feat_dim = (
            5 * self.in_dim
            + 6
            + self.num_rel_types
            + self.num_rel_types * self.num_ancestries
        )

        # Lightweight embedding metadata for full compatibility with predict_logits / EnsembleBaseScorer
        self.node_type_emb = nn.Embedding(int(num_node_types), self.hidden_dim)
        for p in self.node_type_emb.parameters():
            p.requires_grad = False
        self.register_buffer("observed_rels", torch.ones(self.num_rel_types, dtype=torch.bool))
        self.register_buffer("observed_ancestries", torch.ones(self.num_ancestries, dtype=torch.bool))

        # Native PyTorch linear layer storing folded standardized weights & intercept
        self.linear = nn.Linear(self.feat_dim, 1)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)
        self._is_fitted: bool = False

    def set_observed_support(
        self,
        observed_rels: Optional[Sequence[bool] | np.ndarray | torch.Tensor] = None,
        observed_ancestries: Optional[Sequence[bool] | np.ndarray | torch.Tensor] = None,
    ) -> None:
        if observed_rels is not None:
            r_t = torch.as_tensor(observed_rels, dtype=torch.bool, device=self.observed_rels.device)
            if r_t.numel() == self.num_rel_types:
                self.observed_rels.copy_(r_t.view(self.num_rel_types))
        if observed_ancestries is not None:
            a_t = torch.as_tensor(observed_ancestries, dtype=torch.bool, device=self.observed_ancestries.device)
            if a_t.numel() == self.num_ancestries:
                self.observed_ancestries.copy_(a_t.view(self.num_ancestries))

    @torch.no_grad()
    def zero_unobserved_residuals(self) -> None:
        # Unobserved ancestry columns in db_ek are masked at feature assembly time.
        return None

    def split_graph_edges(
        self,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_rel: torch.Tensor,
        edge_anc: torch.Tensor,
        edge_sign: torch.Tensor,
        edge_beta: torch.Tensor,
    ) -> Tuple[Tuple[torch.Tensor, ...], Tuple[torch.Tensor, ...]]:
        if edge_rel.numel() == 0:
            empty = (edge_src, edge_dst, edge_rel, edge_anc, edge_sign, edge_beta)
            return empty, empty
        causal_mask = torch.zeros_like(edge_rel, dtype=torch.bool)
        for r in self.causal_rel_types:
            causal_mask = causal_mask | (edge_rel == r)
        struct_mask = ~causal_mask
        struct_edges = (
            edge_src[struct_mask], edge_dst[struct_mask], edge_rel[struct_mask],
            edge_anc[struct_mask], edge_sign[struct_mask], edge_beta[struct_mask],
        )
        causal_edges = (
            edge_src[causal_mask], edge_dst[causal_mask], edge_rel[causal_mask],
            edge_anc[causal_mask], edge_sign[causal_mask], edge_beta[causal_mask],
        )
        return struct_edges, causal_edges

    def _assemble_feature_tensor(
        self,
        x0: torch.Tensor,
        h_struct_raw: torch.Tensor,
        c1_signed: torch.Tensor,
        causal_stats: torch.Tensor,
        db_rel: torch.Tensor,
        db_ek: torch.Tensor,
    ) -> torch.Tensor:
        anc_m = _effective_residual_mask(self.observed_ancestries, torch.float32).to(db_ek.device)
        anc_flat = anc_m.repeat(self.num_rel_types).unsqueeze(0)
        db_ek_masked = db_ek.float() * anc_flat
        feat = torch.cat(
            [
                x0.float(),
                h_struct_raw.float(),
                c1_signed.float(),
                causal_stats.float(),
                db_rel.float(),
                db_ek_masked,
            ],
            dim=-1,
        )
        return torch.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)

    def precompute_graph_features(
        self,
        x: torch.Tensor,
        node_type: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_rel: torch.Tensor,
        edge_anc: torch.Tensor,
        edge_sign: torch.Tensor,
        edge_beta: torch.Tensor,
        split_edges: Optional[Tuple[Tuple[torch.Tensor, ...], Tuple[torch.Tensor, ...]]] = None,
    ) -> Dict[str, torch.Tensor]:
        if split_edges is None:
            struct_edges, causal_edges = self.split_graph_edges(
                edge_src, edge_dst, edge_rel, edge_anc, edge_sign, edge_beta
            )
        else:
            struct_edges, causal_edges = split_edges
        s_src, s_dst, _, _, _, _ = struct_edges
        c_src, c_dst, c_rel, c_anc, c_sign, c_beta = causal_edges
        h_struct_raw = _compute_sign_structural_features(x.float(), s_src, s_dst)
        c1_signed, causal_stats, db_rel, db_ek = _aggregate_sign_causal_1hop(
            x.float(), x.shape[0], c_src, c_dst, c_rel, c_anc, c_sign, c_beta,
            self.num_rel_types, self.num_ancestries,
        )
        return {
            "x0": x.float(),
            "h_struct_raw": h_struct_raw,
            "c1_signed": c1_signed,
            "causal_stats": causal_stats,
            "db_rel": db_rel,
            "db_ek": db_ek,
            "node_type": node_type,
        }

    @torch.no_grad()
    def fit_from_precomputed(
        self,
        tr_feats: Dict[str, torch.Tensor],
        tr_genes: np.ndarray,
        labels: np.ndarray,
        val_feats: Optional[Dict[str, torch.Tensor]] = None,
        val_genes: Optional[np.ndarray] = None,
        seed: int = 42,
    ) -> Tuple[dict, Optional[np.ndarray]]:
        """Fit multi-C bagged standardized L2 LogisticRegression strictly on tr_genes and fold into nn.Linear."""
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score
        from sklearn.preprocessing import StandardScaler

        tr_idx = torch.as_tensor(np.asarray(tr_genes, dtype=np.int64), device=tr_feats["x0"].device)
        X_tr = self._assemble_feature_tensor(
            tr_feats["x0"][tr_idx],
            tr_feats["h_struct_raw"][tr_idx],
            tr_feats["c1_signed"][tr_idx],
            tr_feats["causal_stats"][tr_idx],
            tr_feats["db_rel"][tr_idx],
            tr_feats["db_ek"][tr_idx],
        ).detach().cpu().numpy().astype(np.float64, copy=False)
        y_tr = np.asarray(labels[tr_genes], dtype=np.int64)

        X_val_t: Optional[torch.Tensor] = None
        X_val: Optional[np.ndarray] = None
        y_val: Optional[np.ndarray] = None
        if val_feats is not None and val_genes is not None and len(val_genes) > 0:
            va_idx = torch.as_tensor(np.asarray(val_genes, dtype=np.int64), device=val_feats["x0"].device)
            X_val_t = self._assemble_feature_tensor(
                val_feats["x0"][va_idx],
                val_feats["h_struct_raw"][va_idx],
                val_feats["c1_signed"][va_idx],
                val_feats["causal_stats"][va_idx],
                val_feats["db_rel"][va_idx],
                val_feats["db_ek"][va_idx],
            )
            X_val = X_val_t.detach().cpu().numpy().astype(np.float64, copy=False)
            y_val = np.asarray(labels[val_genes], dtype=np.int64)

        if len(np.unique(y_tr)) < 2:
            p_bar = float(np.clip(np.mean(y_tr) if len(y_tr) > 0 else 0.5, 1e-4, 1.0 - 1e-4))
            const_logit = float(np.log(p_bar / (1.0 - p_bar)))
            self.linear.weight.zero_()
            self.linear.bias.fill_(const_logit)
            self._is_fitted = True
            val_logits = (
                np.full(len(y_val), const_logit, dtype=np.float32)
                if y_val is not None
                else None
            )
            return {
                "val_auroc": 0.5,
                "c_weights": [round(1.0 / max(len(self.c_grid), 1), 4)] * len(self.c_grid),
            }, val_logits

        scaler = StandardScaler()
        X_tr_scaled = scaler.fit_transform(X_tr)
        X_val_scaled = scaler.transform(X_val) if X_val is not None else None
        val_has_two = y_val is not None and len(np.unique(y_val)) == 2

        pos_idx = np.where(y_tr == 1)[0]
        neg_idx = np.where(y_tr == 0)[0]
        can_bag = (
            self.num_bags > 1
            and 0.0 < self.bag_frac < 1.0
            and len(pos_idx) >= 2
            and len(neg_idx) >= 2
        )

        c_coefs: List[np.ndarray] = []
        c_intercepts: List[float] = []
        c_val_aurocs: List[float] = []

        for ci, c_val in enumerate(self.c_grid):
            bag_coefs: List[np.ndarray] = []
            bag_intercepts: List[float] = []
            for bi in range(self.num_bags):
                b_seed = int(seed) + 1009 * ci + 97 * bi
                if bi == 0 or not can_bag:
                    sub_idx = np.arange(len(y_tr), dtype=np.int64)
                else:
                    rng_b = np.random.default_rng(b_seed)
                    n_pos_s = max(1, min(len(pos_idx), int(round(len(pos_idx) * self.bag_frac))))
                    n_neg_s = max(1, min(len(neg_idx), int(round(len(neg_idx) * self.bag_frac))))
                    sub_idx = np.concatenate([
                        rng_b.choice(pos_idx, size=n_pos_s, replace=False),
                        rng_b.choice(neg_idx, size=n_neg_s, replace=False),
                    ]).astype(np.int64)
                lr_clf = LogisticRegression(
                    C=float(c_val),
                    max_iter=500,
                    random_state=b_seed,
                )
                lr_clf.fit(X_tr_scaled[sub_idx], y_tr[sub_idx])
                bag_coefs.append(np.asarray(lr_clf.coef_, dtype=np.float64).ravel())
                bag_intercepts.append(float(np.asarray(lr_clf.intercept_, dtype=np.float64).ravel()[0]))

            coef_c = np.mean(np.stack(bag_coefs, axis=0), axis=0)
            intercept_c = float(np.mean(bag_intercepts))
            c_coefs.append(coef_c)
            c_intercepts.append(intercept_c)

            if X_val_scaled is not None and val_has_two and y_val is not None:
                l_val_c = X_val_scaled @ coef_c + intercept_c
                p_val_c = 1.0 / (1.0 + np.exp(-np.clip(l_val_c, -30.0, 30.0)))
                c_val_aurocs.append(float(roc_auc_score(y_val, p_val_c)))
            else:
                c_val_aurocs.append(0.5)

        if val_has_two and len(c_val_aurocs) > 1:
            aucs_arr = np.asarray(c_val_aurocs, dtype=np.float64)
            z = (aucs_arr - float(aucs_arr.max())) / max(self.c_weight_tau, 1e-4)
            c_w = np.exp(np.clip(z, -40.0, 0.0))
            c_w = c_w / max(float(c_w.sum()), 1e-12)
        else:
            c_w = np.full(len(self.c_grid), 1.0 / float(max(len(self.c_grid), 1)), dtype=np.float64)

        coef_scaled = np.sum(np.stack(c_coefs, axis=0) * c_w[:, None], axis=0)
        intercept_scaled = float(np.sum(np.asarray(c_intercepts, dtype=np.float64) * c_w))

        # Fold StandardScaler (x - mean) / scale into raw-feature nn.Linear(feat_dim, 1)
        scale_np = np.asarray(scaler.scale_, dtype=np.float64)
        scale_safe = np.where(np.abs(scale_np) > 1e-12, scale_np, 1.0)
        mean_np = np.asarray(scaler.mean_, dtype=np.float64)
        w_eff = coef_scaled / scale_safe
        b_eff = intercept_scaled - float(np.dot(w_eff, mean_np))

        lin_dev = self.linear.weight.device
        self.linear.weight.copy_(torch.from_numpy(w_eff.astype(np.float32)).view(1, -1).to(lin_dev))
        self.linear.bias.copy_(torch.tensor([float(b_eff)], dtype=torch.float32, device=lin_dev))
        self._is_fitted = True

        val_logits_out: Optional[np.ndarray] = None
        val_auc = 0.5
        if X_val_t is not None and y_val is not None:
            logits_t = self.linear(X_val_t.to(lin_dev)).squeeze(-1)
            val_logits_out = logits_t.detach().cpu().numpy().astype(np.float32)
            if val_has_two:
                val_probs = 1.0 / (1.0 + np.exp(-np.clip(val_logits_out, -30.0, 30.0)))
                val_auc = float(roc_auc_score(y_val, val_probs))
        return {
            "val_auroc": round(val_auc, 4),
            "c_weights": [round(float(x), 4) for x in c_w],
        }, val_logits_out

    @torch.no_grad()
    def forward_precomputed(
        self,
        x0: torch.Tensor,
        h_struct_raw: torch.Tensor,
        c1_signed: torch.Tensor,
        causal_stats: torch.Tensor,
        db_rel: torch.Tensor,
        db_ek: torch.Tensor,
        node_type: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        del node_type
        n = int(x0.shape[0])
        if n == 0:
            return (
                torch.zeros(0, dtype=torch.float32, device=x0.device),
                torch.zeros((0, self.hidden_dim), dtype=torch.float32, device=x0.device),
            )
        feat = self._assemble_feature_tensor(x0, h_struct_raw, c1_signed, causal_stats, db_rel, db_ek)
        with fp32_autocast(x0.device):
            logits = self.linear(feat.float()).squeeze(-1)
        h_zeros = torch.zeros((n, self.hidden_dim), dtype=torch.float32, device=x0.device)
        return logits, h_zeros

    @torch.no_grad()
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
        feats = self.precompute_graph_features(
            x, node_type, edge_src, edge_dst, edge_rel, edge_anc, edge_sign, edge_beta,
            split_edges=split_edges,
        )
        if center_idx is not None:
            return self.forward_precomputed(
                feats["x0"][center_idx],
                feats["h_struct_raw"][center_idx],
                feats["c1_signed"][center_idx],
                feats["causal_stats"][center_idx],
                feats["db_rel"][center_idx],
                feats["db_ek"][center_idx],
                feats["node_type"][center_idx],
            )
        return self.forward_precomputed(
            feats["x0"],
            feats["h_struct_raw"],
            feats["c1_signed"],
            feats["causal_stats"],
            feats["db_rel"],
            feats["db_ek"],
            feats["node_type"],
        )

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
        """Compute (x_fp32, h_struct_raw) once on the full structural subgraph for O(1)-hop counterfactuals."""
        del node_type
        struct_edges, _ = self.split_graph_edges(
            edge_src, edge_dst, edge_rel, edge_anc, edge_sign, edge_beta
        )
        s_src, s_dst, _, _, _, _ = struct_edges
        x_f = x.float()
        h_struct_raw = _compute_sign_structural_features(x_f, s_src, s_dst)
        return x_f, h_struct_raw

    @torch.no_grad()
    def forward_causal_from_struct_cache(
        self,
        h0: torch.Tensor,
        h_struct: torch.Tensor,
        node_type: torch.Tensor,
        center_idx: torch.Tensor,
        c_src_global: torch.Tensor,
        c_dst_local: torch.Tensor,
        c_rel: torch.Tensor,
        c_anc: torch.Tensor,
        c_sign: torch.Tensor,
        c_beta: torch.Tensor,
        graph_has_causal: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Exact GPU-native O(1)-hop causal counterfactual evaluation from cached (x, h_struct_raw)."""
        del graph_has_causal
        n_centers = int(center_idx.shape[0])
        c1_signed, causal_stats, db_rel, db_ek = _aggregate_sign_causal_1hop(
            h0.float(), n_centers, c_src_global, c_dst_local, c_rel, c_anc, c_sign, c_beta,
            self.num_rel_types, self.num_ancestries,
        )
        logits, _ = self.forward_precomputed(
            h0[center_idx],
            h_struct[center_idx],
            c1_signed,
            causal_stats,
            db_rel,
            db_ek,
            node_type[center_idx],
        )
        return logits

    def freeze(self) -> None:
        self.eval()
        for p in self.parameters():
            p.requires_grad = False


class StructuralGBDTScorer(nn.Module):
    """Causal-Invariant (or GAM-Additive Smooth Causal Residual) Tabular GBDT + Linear SIGN Scorer.

    Step 1 consumes ONLY structural SIGN features `[x0, h1_mean, h1_max, h2_mean]` computed strictly
    on non-causal structural edges (`struct_edges`). When `causal_residual_cap == 0.0` (default),
    the model has zero dependence on causal features and exact counterfactual shift `0.0`.
    When `causal_residual_cap > 0.0`, Step 2 adds a strongly L2-regularized smooth bounded-Lipschitz
    causal residual `gamma * cap * tanh(causal_linear(phi_c) / cap)` evaluated in O(1) on GPU while
    caching structural logits across causal-only edits.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 64,
        num_node_types: int = 4,
        num_rel_types: int = 4,
        num_ancestries: int = 2,
        causal_rel_types: Tuple[int, ...] = (REL_GENE_TISSUE, REL_GENE_DISEASE),
        gbdt_max_depth: int = 4,
        gbdt_max_iter: int = 100,
        gbdt_learning_rate: float = 0.05,
        gbdt_min_samples_leaf: int = 20,
        gbdt_l2_regularization: float = 2.0,
        linear_c: float = 0.1,
        hgb_weight_grid: Tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0),
        causal_residual_cap: float = 0.0,
        causal_residual_l2: float = 1.0,
        causal_gamma_grid: Tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0),
        linear_c_grid: Tuple[float, ...] = (0.01, 0.05, 0.2, 0.8),
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_rel_types = int(num_rel_types)
        self.num_ancestries = int(num_ancestries)
        self.causal_rel_types = tuple(int(r) for r in causal_rel_types)
        self.gbdt_max_depth = int(gbdt_max_depth)
        self.gbdt_max_iter = int(gbdt_max_iter)
        self.gbdt_learning_rate = float(gbdt_learning_rate)
        self.gbdt_min_samples_leaf = int(gbdt_min_samples_leaf)
        self.gbdt_l2_regularization = float(gbdt_l2_regularization)
        self.linear_c = float(linear_c)
        self.linear_c_grid = tuple(float(c) for c in linear_c_grid)
        self.hgb_weight_grid = tuple(float(w) for w in hgb_weight_grid)
        self.causal_residual_cap = max(0.0, float(causal_residual_cap))
        self.causal_residual_l2 = max(1e-6, float(causal_residual_l2))
        self.causal_gamma_grid = tuple(float(g) for g in causal_gamma_grid)
        self.causal_dim = 6 + self.num_rel_types + self.num_rel_types * self.num_ancestries

        # Lightweight embedding metadata for full compatibility with predict_logits / EnsembleBaseScorer
        self.node_type_emb = nn.Embedding(int(num_node_types), self.hidden_dim)
        for p in self.node_type_emb.parameters():
            p.requires_grad = False
        self.register_buffer("observed_rels", torch.ones(self.num_rel_types, dtype=torch.bool))
        self.register_buffer("observed_ancestries", torch.ones(self.num_ancestries, dtype=torch.bool))
        self.register_buffer("hgb_blend_weight", torch.tensor(0.5, dtype=torch.float32))
        self.register_buffer("l2norm_lr_weight", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("causal_gamma", torch.tensor(0.0, dtype=torch.float32))

        # GPU-resident folded causal linear layer (StandardScaler folded into weight & bias)
        self.causal_linear = nn.Linear(self.causal_dim, 1, bias=True)
        with torch.no_grad():
            self.causal_linear.weight.zero_()
            self.causal_linear.bias.zero_()
        for p in self.causal_linear.parameters():
            p.requires_grad = False

        self._gbdt = None
        self._gbdts: List[object] = []
        self._scaler = None
        self._logreg = None
        self._l2norm_logreg = None
        self._selected_linear_c: float = float(linear_c)
        self._const_logit: Optional[float] = None
        self._is_fitted: bool = False
        self._struct_logit_cache: OrderedDict[Tuple[object, ...], torch.Tensor] = OrderedDict()
        self._struct_last_ref: Optional[Tuple[torch.Tensor, int, torch.Tensor, int, torch.Tensor, int, str, float, torch.Tensor]] = None
        self._struct_cache_maxsize: int = 4

    def clear_structural_cache(self) -> None:
        self._struct_logit_cache.clear()
        self._struct_last_ref = None

    def set_observed_support(
        self,
        observed_rels: Optional[Sequence[bool] | np.ndarray | torch.Tensor] = None,
        observed_ancestries: Optional[Sequence[bool] | np.ndarray | torch.Tensor] = None,
    ) -> None:
        if observed_rels is not None:
            r_t = torch.as_tensor(observed_rels, dtype=torch.bool, device=self.observed_rels.device)
            if r_t.numel() == self.num_rel_types:
                self.observed_rels.copy_(r_t.view(self.num_rel_types))
        if observed_ancestries is not None:
            a_t = torch.as_tensor(observed_ancestries, dtype=torch.bool, device=self.observed_ancestries.device)
            if a_t.numel() == self.num_ancestries:
                self.observed_ancestries.copy_(a_t.view(self.num_ancestries))

    @torch.no_grad()
    def zero_unobserved_residuals(self) -> None:
        return None

    def split_graph_edges(
        self,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_rel: torch.Tensor,
        edge_anc: torch.Tensor,
        edge_sign: torch.Tensor,
        edge_beta: torch.Tensor,
    ) -> Tuple[Tuple[torch.Tensor, ...], Tuple[torch.Tensor, ...]]:
        if edge_rel.numel() == 0:
            empty = (edge_src, edge_dst, edge_rel, edge_anc, edge_sign, edge_beta)
            return empty, empty
        causal_mask = torch.zeros_like(edge_rel, dtype=torch.bool)
        for r in self.causal_rel_types:
            causal_mask = causal_mask | (edge_rel == r)
        struct_mask = ~causal_mask
        struct_edges = (
            edge_src[struct_mask], edge_dst[struct_mask], edge_rel[struct_mask],
            edge_anc[struct_mask], edge_sign[struct_mask], edge_beta[struct_mask],
        )
        causal_edges = (
            edge_src[causal_mask], edge_dst[causal_mask], edge_rel[causal_mask],
            edge_anc[causal_mask], edge_sign[causal_mask], edge_beta[causal_mask],
        )
        return struct_edges, causal_edges

    @staticmethod
    def _assemble_structural_matrix(
        x0: torch.Tensor,
        h_struct_raw: torch.Tensor,
    ) -> np.ndarray:
        feat = torch.cat([x0.float(), h_struct_raw.float()], dim=-1)
        arr = feat.detach().cpu().numpy().astype(np.float32, copy=False)
        return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    def _assemble_causal_tensor(
        self,
        causal_stats: torch.Tensor,
        db_rel: torch.Tensor,
        db_ek: torch.Tensor,
    ) -> torch.Tensor:
        anc_m = _effective_residual_mask(self.observed_ancestries, torch.float32).to(device=db_ek.device)
        anc_flat = anc_m.repeat(self.num_rel_types).unsqueeze(0)
        db_ek_masked = db_ek.float() * anc_flat
        phi_c = torch.cat([causal_stats.float(), db_rel.float(), db_ek_masked], dim=-1)
        return torch.nan_to_num(phi_c, nan=0.0, posinf=0.0, neginf=0.0)

    def _compute_causal_residual(
        self,
        causal_stats: torch.Tensor,
        db_rel: torch.Tensor,
        db_ek: torch.Tensor,
    ) -> torch.Tensor:
        if self.causal_residual_cap <= 0.0:
            return torch.zeros(causal_stats.shape[0], dtype=torch.float32, device=causal_stats.device)
        gamma = float(self.causal_gamma.item())
        if gamma == 0.0 or causal_stats.shape[0] == 0:
            return torch.zeros(causal_stats.shape[0], dtype=torch.float32, device=causal_stats.device)
        phi_c = self._assemble_causal_tensor(causal_stats, db_rel, db_ek)
        cap = self.causal_residual_cap
        with fp32_autocast(phi_c.device):
            lin = F.linear(
                phi_c.float(),
                self.causal_linear.weight.float(),
                self.causal_linear.bias.float(),
            ).squeeze(-1)
            return gamma * cap * torch.tanh(lin / cap)

    @staticmethod
    def _structural_cache_key(
        x_f: torch.Tensor,
        s_src: torch.Tensor,
        s_dst: torch.Tensor,
        w_val: float,
    ) -> Tuple[object, ...]:
        h = hashlib.blake2b(digest_size=16)
        x_np = np.ascontiguousarray(x_f.detach().cpu().numpy(), dtype=np.float32)
        src_np = np.ascontiguousarray(s_src.detach().cpu().numpy(), dtype=np.int64)
        dst_np = np.ascontiguousarray(s_dst.detach().cpu().numpy(), dtype=np.int64)
        h.update(x_np.tobytes())
        h.update(src_np.tobytes())
        h.update(dst_np.tobytes())
        return (
            tuple(x_f.shape),
            int(s_src.numel()),
            str(x_f.device),
            round(w_val, 6),
            h.digest(),
        )

    def _lookup_structural_cache(
        self,
        x_f: torch.Tensor,
        s_src: torch.Tensor,
        s_dst: torch.Tensor,
    ) -> Tuple[Optional[torch.Tensor], Optional[Tuple[object, ...]]]:
        if not self._is_fitted:
            return None, None
        dev_str = str(x_f.device)
        w_val = float(self.hgb_blend_weight.item())
        last = self._struct_last_ref
        if (
            last is not None
            and last[0] is x_f
            and last[1] == x_f._version
            and last[2] is s_src
            and last[3] == s_src._version
            and last[4] is s_dst
            and last[5] == s_dst._version
            and last[6] == dev_str
            and last[7] == w_val
        ):
            return last[8], None
        key = self._structural_cache_key(x_f, s_src, s_dst, w_val)
        cached = self._struct_logit_cache.get(key)
        if cached is not None:
            self._struct_logit_cache.move_to_end(key)
            self._struct_last_ref = (
                x_f, x_f._version, s_src, s_src._version, s_dst, s_dst._version, dev_str, w_val, cached
            )
            return cached, key
        return None, key

    def _get_or_compute_structural_logits(
        self,
        x_f: torch.Tensor,
        s_src: torch.Tensor,
        s_dst: torch.Tensor,
    ) -> torch.Tensor:
        cached, key = self._lookup_structural_cache(x_f, s_src, s_dst)
        if cached is not None:
            return cached
        h_struct_raw = _compute_sign_structural_features(x_f, s_src, s_dst)
        X_mat = self._assemble_structural_matrix(x_f, h_struct_raw)
        struct_logits = self._predict_logits_from_matrix(X_mat, device=x_f.device)
        if self._is_fitted and key is not None:
            self._struct_logit_cache[key] = struct_logits
            self._struct_logit_cache.move_to_end(key)
            while len(self._struct_logit_cache) > self._struct_cache_maxsize:
                self._struct_logit_cache.popitem(last=False)
            self._struct_last_ref = (
                x_f, x_f._version, s_src, s_src._version, s_dst, s_dst._version,
                str(x_f.device), float(self.hgb_blend_weight.item()), struct_logits,
            )
        return struct_logits

    def precompute_graph_features(
        self,
        x: torch.Tensor,
        node_type: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_rel: torch.Tensor,
        edge_anc: torch.Tensor,
        edge_sign: torch.Tensor,
        edge_beta: torch.Tensor,
        split_edges: Optional[Tuple[Tuple[torch.Tensor, ...], Tuple[torch.Tensor, ...]]] = None,
    ) -> Dict[str, torch.Tensor]:
        if split_edges is None:
            struct_edges, causal_edges = self.split_graph_edges(
                edge_src, edge_dst, edge_rel, edge_anc, edge_sign, edge_beta
            )
        else:
            struct_edges, causal_edges = split_edges
        s_src, s_dst, _, _, _, _ = struct_edges
        x_f = x.float()
        h_struct_raw = _compute_sign_structural_features(x_f, s_src, s_dst)
        out: Dict[str, torch.Tensor] = {
            "x0": x_f,
            "h_struct_raw": h_struct_raw,
            "node_type": node_type,
        }
        if self.causal_residual_cap > 0.0:
            c_src, c_dst, c_rel, c_anc, c_sign, c_beta = causal_edges
            _, causal_stats, db_rel, db_ek = _aggregate_sign_causal_1hop(
                x_f, x_f.shape[0], c_src, c_dst, c_rel, c_anc, c_sign, c_beta,
                self.num_rel_types, self.num_ancestries,
            )
            out["causal_stats"] = causal_stats
            out["db_rel"] = db_rel
            out["db_ek"] = db_ek
        return out

    def fit_from_precomputed(
        self,
        tr_feats: Dict[str, torch.Tensor],
        tr_genes: np.ndarray,
        labels: np.ndarray,
        val_feats: Optional[Dict[str, torch.Tensor]] = None,
        val_genes: Optional[np.ndarray] = None,
        seed: int = 42,
    ) -> Tuple[dict, Optional[np.ndarray]]:
        """Fit Step 1 structural GBDT+LR strictly on tr_genes, and optional Step 2 smooth bounded
        causal residual strictly on tr_genes (with hgb_blend_weight & gamma selected on tr_val)."""
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score
        from sklearn.preprocessing import StandardScaler

        self.clear_structural_cache()
        tr_idx = torch.as_tensor(np.asarray(tr_genes, dtype=np.int64), device=tr_feats["x0"].device)
        X_tr = self._assemble_structural_matrix(
            tr_feats["x0"][tr_idx],
            tr_feats["h_struct_raw"][tr_idx],
        )
        y_tr = np.asarray(labels[tr_genes], dtype=np.int64)

        X_val: Optional[np.ndarray] = None
        y_val: Optional[np.ndarray] = None
        va_idx: Optional[torch.Tensor] = None
        if val_feats is not None and val_genes is not None and len(val_genes) > 0:
            va_idx = torch.as_tensor(np.asarray(val_genes, dtype=np.int64), device=val_feats["x0"].device)
            X_val = self._assemble_structural_matrix(
                val_feats["x0"][va_idx],
                val_feats["h_struct_raw"][va_idx],
            )
            y_val = np.asarray(labels[val_genes], dtype=np.int64)

        if len(np.unique(y_tr)) < 2:
            p_bar = float(np.clip(np.mean(y_tr) if len(y_tr) > 0 else 0.5, 1e-4, 1.0 - 1e-4))
            self._const_logit = float(np.log(p_bar / (1.0 - p_bar)))
            self._gbdt = None
            self._gbdts = []
            self._scaler = None
            self._logreg = None
            self._l2norm_logreg = None
            self._is_fitted = True
            self.hgb_blend_weight.fill_(0.5)
            self.l2norm_lr_weight.fill_(0.0)
            self.causal_gamma.fill_(0.0)
            with torch.no_grad():
                self.causal_linear.weight.zero_()
                self.causal_linear.bias.zero_()
            val_logits = (
                np.full(len(y_val), self._const_logit, dtype=np.float32)
                if y_val is not None
                else None
            )
            return {"val_auroc": 0.5, "hgb_blend_weight": 0.5, "causal_gamma": 0.0}, val_logits

        max_leaf_cap = max(2, len(y_tr) // 6)
        eff_max_iter = min(max(int(self.gbdt_max_iter), 1), 100)
        use_early_stop = len(y_tr) >= 100
        hgb_configs = (
            (3, 5.0, min(25, max_leaf_cap), int(seed)),
            (5, 2.0, min(15, max_leaf_cap), int(seed) + 17),
        )
        gbdts: List[object] = []
        for depth, l2_reg, min_leaf, hgb_seed in hgb_configs:
            gbdt_m = HistGradientBoostingClassifier(
                max_depth=depth,
                max_iter=eff_max_iter,
                learning_rate=self.gbdt_learning_rate,
                min_samples_leaf=min_leaf,
                l2_regularization=l2_reg,
                early_stopping=use_early_stop,
                validation_fraction=0.15 if use_early_stop else None,
                n_iter_no_change=10,
                random_state=hgb_seed,
            )
            gbdt_m.fit(X_tr, y_tr)
            gbdts.append(gbdt_m)

        scaler = StandardScaler()
        X_tr_scaled = scaler.fit_transform(X_tr)
        X_tr_l2 = self._row_l2_normalize(X_tr_scaled)

        best_c = self.linear_c
        l2norm_logreg = None
        best_l2_w = 0.0
        if X_val is not None and y_val is not None and len(np.unique(y_val)) == 2 and len(self.linear_c_grid) > 0:
            X_val_scaled = scaler.transform(X_val)
            X_val_l2 = self._row_l2_normalize(X_val_scaled)
            best_lr_auc = -1.0
            logreg = None
            p_lr_best = None
            for c_cand in self.linear_c_grid:
                lr_cand = LogisticRegression(
                    C=float(c_cand),
                    max_iter=500,
                    random_state=int(seed),
                )
                lr_cand.fit(X_tr_scaled, y_tr)
                p_lr_cand = np.asarray(lr_cand.predict_proba(X_val_scaled)[:, 1], dtype=np.float64).ravel()
                auc_lr = float(roc_auc_score(y_val, p_lr_cand))
                if auc_lr > best_lr_auc + 1e-12:
                    best_lr_auc = auc_lr
                    best_c = float(c_cand)
                    logreg = lr_cand
                    p_lr_best = p_lr_cand
            assert logreg is not None and p_lr_best is not None

            # Complementary hub-norm-invariant L2-row-normalized LogisticRegression (fast CPU linear head)
            best_l2_auc = -1.0
            p_l2_best = None
            for c_cand in self.linear_c_grid:
                l2_cand = LogisticRegression(
                    C=float(c_cand),
                    max_iter=500,
                    random_state=int(seed),
                )
                l2_cand.fit(X_tr_l2, y_tr)
                p_l2_cand = np.asarray(l2_cand.predict_proba(X_val_l2)[:, 1], dtype=np.float64).ravel()
                auc_l2 = float(roc_auc_score(y_val, p_l2_cand))
                if auc_l2 > best_l2_auc + 1e-12:
                    best_l2_auc = auc_l2
                    l2norm_logreg = l2_cand
                    p_l2_best = p_l2_cand
            if p_l2_best is not None:
                best_lin_auc = best_lr_auc
                for w_l2 in (0.0, 0.25, 0.5, 0.75, 1.0):
                    p_lin_cand = (1.0 - w_l2) * p_lr_best + w_l2 * p_l2_best
                    auc_lin = float(roc_auc_score(y_val, p_lin_cand))
                    if auc_lin > best_lin_auc + 1e-12:
                        best_lin_auc = auc_lin
                        best_l2_w = float(w_l2)
        else:
            logreg = LogisticRegression(
                C=self.linear_c,
                max_iter=500,
                random_state=int(seed),
            )
            logreg.fit(X_tr_scaled, y_tr)
            l2norm_logreg = LogisticRegression(
                C=self.linear_c,
                max_iter=500,
                random_state=int(seed),
            )
            l2norm_logreg.fit(X_tr_l2, y_tr)

        self._gbdts = gbdts
        self._gbdt = gbdts[0]
        self._scaler = scaler
        self._logreg = logreg
        self._l2norm_logreg = l2norm_logreg
        self._selected_linear_c = float(best_c)
        self._const_logit = None
        self._is_fitted = True
        self.l2norm_lr_weight.fill_(float(best_l2_w))

        best_w = 0.5
        val_logits_out: Optional[np.ndarray] = None
        val_auc = 0.5
        if X_val is not None and y_val is not None:
            p_gbdt = self._predict_gbdt_proba(X_val)
            p_lr = self._predict_linear_proba(X_val)
            if len(np.unique(y_val)) == 2:
                p_default = 0.5 * p_gbdt + 0.5 * p_lr
                best_auc = float(roc_auc_score(y_val, p_default))
                best_w = 0.5
                for w_cand in self.hgb_weight_grid:
                    p_cand = float(w_cand) * p_gbdt + (1.0 - float(w_cand)) * p_lr
                    auc_cand = float(roc_auc_score(y_val, p_cand))
                    if auc_cand > best_auc + 1e-12:
                        best_auc = auc_cand
                        best_w = float(w_cand)
                val_auc = best_auc
            p_blend = np.clip(best_w * p_gbdt + (1.0 - best_w) * p_lr, 1e-6, 1.0 - 1e-6)
            val_logits_out = np.log(p_blend / (1.0 - p_blend)).astype(np.float32)

        self.hgb_blend_weight.fill_(float(best_w))
        best_gamma = 0.0
        with torch.no_grad():
            self.causal_linear.weight.zero_()
            self.causal_linear.bias.zero_()
        self.causal_gamma.fill_(0.0)

        # Step 2 (opt-in): Smooth bounded-Lipschitz causal residual fit strictly on tr_genes
        has_tr_causal = (
            self.causal_residual_cap > 0.0
            and "causal_stats" in tr_feats
            and "db_rel" in tr_feats
            and "db_ek" in tr_feats
        )
        if has_tr_causal:
            p_gbdt_tr = self._predict_gbdt_proba(X_tr)
            p_lr_tr = self._predict_linear_proba(X_tr)
            p_blend_tr = np.clip(best_w * p_gbdt_tr + (1.0 - best_w) * p_lr_tr, 1e-6, 1.0 - 1e-6)
            s_logit_tr_np = np.log(p_blend_tr / (1.0 - p_blend_tr)).astype(np.float32)

            phi_c_tr_t = self._assemble_causal_tensor(
                tr_feats["causal_stats"][tr_idx],
                tr_feats["db_rel"][tr_idx],
                tr_feats["db_ek"][tr_idx],
            )
            phi_c_tr_np = phi_c_tr_t.detach().cpu().numpy().astype(np.float64)
            mean_c = phi_c_tr_np.mean(axis=0)
            std_c = phi_c_tr_np.std(axis=0)
            scale_c = np.where(std_c > 1e-6, std_c, 1.0)
            z_c_tr_np = ((phi_c_tr_np - mean_c) / scale_c).astype(np.float32)

            cap = self.causal_residual_cap
            l2_eff = self.causal_residual_l2 / float(max(self.causal_dim, 1))
            with torch.enable_grad():
                z_t = torch.from_numpy(z_c_tr_np)
                s_off_t = torch.from_numpy(s_logit_tr_np)
                y_t = torch.from_numpy(y_tr.astype(np.float32))
                w_param = nn.Parameter(torch.zeros(self.causal_dim, dtype=torch.float32))
                b_param = nn.Parameter(torch.zeros(1, dtype=torch.float32))
                opt = torch.optim.LBFGS(
                    [w_param, b_param],
                    lr=1.0,
                    max_iter=60,
                    line_search_fn="strong_wolfe",
                )

                def _closure() -> torch.Tensor:
                    opt.zero_grad()
                    raw = z_t @ w_param + b_param
                    pred = s_off_t + cap * torch.tanh(raw / cap)
                    loss = F.binary_cross_entropy_with_logits(pred, y_t) + 0.5 * l2_eff * w_param.pow(2).sum()
                    loss.backward()
                    return loss

                opt.step(_closure)
                w_z_np = w_param.detach().cpu().numpy().astype(np.float64)
                b_z_val = float(b_param.detach().cpu().item())

            if np.all(np.isfinite(w_z_np)) and np.isfinite(b_z_val):
                w_folded = (w_z_np / scale_c).astype(np.float32)
                b_folded = float(b_z_val - np.dot(mean_c / scale_c, w_z_np))
                dev_m = self.hgb_blend_weight.device
                with torch.no_grad():
                    self.causal_linear.weight.copy_(torch.from_numpy(w_folded).to(dev_m).view(1, -1))
                    self.causal_linear.bias.fill_(b_folded)

                if (
                    val_logits_out is not None
                    and y_val is not None
                    and val_feats is not None
                    and va_idx is not None
                    and "causal_stats" in val_feats
                    and "db_rel" in val_feats
                    and "db_ek" in val_feats
                ):
                    phi_c_va_t = self._assemble_causal_tensor(
                        val_feats["causal_stats"][va_idx],
                        val_feats["db_rel"][va_idx],
                        val_feats["db_ek"][va_idx],
                    )
                    with torch.no_grad():
                        lin_va = F.linear(
                            phi_c_va_t.to(dev_m).float(),
                            self.causal_linear.weight.float(),
                            self.causal_linear.bias.float(),
                        ).squeeze(-1)
                        res_va_unit = (cap * torch.tanh(lin_va / cap)).cpu().numpy().astype(np.float64)
                    s_va_f64 = val_logits_out.astype(np.float64)
                    if len(np.unique(y_val)) == 2:
                        best_auc_g = float(roc_auc_score(y_val, s_va_f64))
                        best_gamma = 0.0
                        for g_cand in self.causal_gamma_grid:
                            cand_logits = s_va_f64 + float(g_cand) * res_va_unit
                            auc_g = float(roc_auc_score(y_val, cand_logits))
                            if auc_g > best_auc_g + 1e-12:
                                best_auc_g = auc_g
                                best_gamma = float(g_cand)
                        val_auc = best_auc_g
                    val_logits_out = (s_va_f64 + best_gamma * res_va_unit).astype(np.float32)
                else:
                    best_gamma = 1.0
                self.causal_gamma.fill_(float(best_gamma))

        return {
            "val_auroc": round(val_auc, 4),
            "hgb_blend_weight": round(float(best_w), 4),
            "l2norm_lr_weight": round(float(best_l2_w), 4),
            "causal_gamma": round(float(best_gamma), 4),
            "linear_c": round(float(best_c), 4),
        }, val_logits_out

    @staticmethod
    def _row_l2_normalize(X_scaled: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(X_scaled, axis=1, keepdims=True)
        return X_scaled / np.maximum(norms, 1e-8)

    def _predict_linear_proba(self, X_mat: np.ndarray) -> np.ndarray:
        assert self._scaler is not None and self._logreg is not None
        X_scaled = self._scaler.transform(X_mat)
        p_lr = np.asarray(self._logreg.predict_proba(X_scaled)[:, 1], dtype=np.float64).ravel()
        w_l2 = float(self.l2norm_lr_weight.item())
        if w_l2 > 0.0 and self._l2norm_logreg is not None:
            X_l2 = self._row_l2_normalize(X_scaled)
            p_l2 = np.asarray(self._l2norm_logreg.predict_proba(X_l2)[:, 1], dtype=np.float64).ravel()
            return (1.0 - w_l2) * p_lr + w_l2 * p_l2
        return p_lr

    def _predict_gbdt_proba(self, X_mat: np.ndarray) -> np.ndarray:
        if self._gbdts:
            probs = [np.asarray(m.predict_proba(X_mat)[:, 1], dtype=np.float64).ravel() for m in self._gbdts]
            return np.mean(probs, axis=0)
        assert self._gbdt is not None
        return np.asarray(self._gbdt.predict_proba(X_mat)[:, 1], dtype=np.float64).ravel()

    def _predict_logits_from_matrix(self, X_mat: np.ndarray, device: torch.device) -> torch.Tensor:
        n = int(X_mat.shape[0])
        if n == 0:
            return torch.zeros(0, dtype=torch.float32, device=device)
        if not self._is_fitted:
            return torch.zeros(n, dtype=torch.float32, device=device)
        if self._const_logit is not None or (not self._gbdts and self._gbdt is None) or self._logreg is None or self._scaler is None:
            val = 0.0 if self._const_logit is None else float(self._const_logit)
            return torch.full((n,), val, dtype=torch.float32, device=device)
        w = float(self.hgb_blend_weight.item())
        p_gbdt = self._predict_gbdt_proba(X_mat)
        p_lr = self._predict_linear_proba(X_mat)
        p_blend = np.clip(w * p_gbdt + (1.0 - w) * p_lr, 1e-6, 1.0 - 1e-6)
        logits_np = np.log(p_blend / (1.0 - p_blend)).astype(np.float32)
        return torch.from_numpy(logits_np).to(device=device, dtype=torch.float32)

    @torch.no_grad()
    def forward_precomputed(
        self,
        x0: torch.Tensor,
        h_struct_raw: torch.Tensor,
        node_type: Optional[torch.Tensor] = None,
        causal_stats: Optional[torch.Tensor] = None,
        db_rel: Optional[torch.Tensor] = None,
        db_ek: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        del node_type
        X_mat = self._assemble_structural_matrix(x0, h_struct_raw)
        logits = self._predict_logits_from_matrix(X_mat, device=x0.device)
        if (
            self.causal_residual_cap > 0.0
            and causal_stats is not None
            and db_rel is not None
            and db_ek is not None
        ):
            logits = logits + self._compute_causal_residual(causal_stats, db_rel, db_ek)
        h_zeros = torch.zeros((x0.shape[0], self.hidden_dim), dtype=torch.float32, device=x0.device)
        return logits, h_zeros

    @torch.no_grad()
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
        del node_type
        if split_edges is None:
            struct_edges, causal_edges = self.split_graph_edges(
                edge_src, edge_dst, edge_rel, edge_anc, edge_sign, edge_beta
            )
        else:
            struct_edges, causal_edges = split_edges
        s_src, s_dst, _, _, _, _ = struct_edges
        x_f = x.float()

        if center_idx is None:
            logits = self._get_or_compute_structural_logits(x_f, s_src, s_dst)
            n_out = x_f.shape[0]
        else:
            cached, _ = self._lookup_structural_cache(x_f, s_src, s_dst)
            if cached is not None:
                logits = cached[center_idx]
            else:
                h_struct_raw = _compute_sign_structural_features(x_f, s_src, s_dst)
                X_mat = self._assemble_structural_matrix(x_f[center_idx], h_struct_raw[center_idx])
                logits = self._predict_logits_from_matrix(X_mat, device=x_f.device)
            n_out = int(center_idx.shape[0])

        if self.causal_residual_cap > 0.0 and float(self.causal_gamma.item()) != 0.0:
            c_src, c_dst, c_rel, c_anc, c_sign, c_beta = causal_edges
            _, causal_stats, db_rel, db_ek = _aggregate_sign_causal_1hop(
                x_f, x_f.shape[0], c_src, c_dst, c_rel, c_anc, c_sign, c_beta,
                self.num_rel_types, self.num_ancestries,
            )
            if center_idx is not None:
                causal_stats = causal_stats[center_idx]
                db_rel = db_rel[center_idx]
                db_ek = db_ek[center_idx]
            logits = logits + self._compute_causal_residual(causal_stats, db_rel, db_ek)

        h_zeros = torch.zeros((n_out, self.hidden_dim), dtype=torch.float32, device=x_f.device)
        return logits, h_zeros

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
        """Precompute structural logits once for all nodes on G_struct, caching in (h0, h_struct)."""
        del node_type
        struct_edges, _ = self.split_graph_edges(
            edge_src, edge_dst, edge_rel, edge_anc, edge_sign, edge_beta
        )
        s_src, s_dst, _, _, _, _ = struct_edges
        x_f = x.float()
        struct_logits = self._get_or_compute_structural_logits(x_f, s_src, s_dst)
        return x_f, struct_logits

    @torch.no_grad()
    def forward_causal_from_struct_cache(
        self,
        h0: torch.Tensor,
        h_struct: torch.Tensor,
        node_type: torch.Tensor,
        center_idx: torch.Tensor,
        c_src_global: torch.Tensor,
        c_dst_local: torch.Tensor,
        c_rel: torch.Tensor,
        c_anc: torch.Tensor,
        c_sign: torch.Tensor,
        c_beta: torch.Tensor,
        graph_has_causal: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """O(1) GPU evaluation: cached structural logits + optional smooth bounded causal residual."""
        del node_type, graph_has_causal
        s_logits = h_struct[center_idx]
        if self.causal_residual_cap <= 0.0 or float(self.causal_gamma.item()) == 0.0:
            return s_logits
        n_centers = int(center_idx.shape[0])
        _, causal_stats, db_rel, db_ek = _aggregate_sign_causal_1hop(
            h0, n_centers, c_src_global, c_dst_local, c_rel, c_anc, c_sign, c_beta,
            self.num_rel_types, self.num_ancestries,
        )
        return s_logits + self._compute_causal_residual(causal_stats, db_rel, db_ek)

    def freeze(self) -> None:
        self.eval()
        for p in self.parameters():
            p.requires_grad = False


class EnsembleBaseScorer(nn.Module):
    """Lightweight Deep Ensemble wrapper over M signed-HGT base scorers (Lakshminarayanan et al., 2017).

    Averages member logits and hidden embeddings while preserving exact forward_subgraph,
    split_graph_edges, observed-support masking, and fast structural-cache counterfactual parity.
    """

    def __init__(
        self,
        members: Sequence[nn.Module],
        member_weights: Optional[Sequence[float]] = None,
        member_logit_scales: Optional[Sequence[float]] = None,
    ):
        super().__init__()
        if not members:
            raise ValueError("EnsembleBaseScorer requires at least one member")
        self.members = nn.ModuleList(list(members))
        m0 = self.members[0]
        self.hidden_dim = int(getattr(m0, "hidden_dim", m0.node_type_emb.embedding_dim))
        self.num_rel_types = int(getattr(m0, "num_rel_types", 4))
        self.num_ancestries = int(getattr(m0, "num_ancestries", 2))
        self.causal_rel_types = tuple(getattr(m0, "causal_rel_types", (REL_GENE_TISSUE, REL_GENE_DISEASE)))
        if member_weights is not None:
            w_arr = np.asarray(member_weights, dtype=np.float64).ravel()
            if len(w_arr) != len(self.members):
                raise ValueError(
                    f"member_weights length ({len(w_arr)}) must match number of members ({len(self.members)})"
                )
            w_arr = np.maximum(w_arr, 0.0)
            w_sum = float(w_arr.sum())
            if w_sum <= 1e-12:
                w_arr = np.full(len(self.members), 1.0 / float(len(self.members)), dtype=np.float64)
            else:
                w_arr = w_arr / w_sum
            self.register_buffer("member_weights", torch.tensor(w_arr, dtype=torch.float32))
        else:
            self.member_weights = None
        if member_logit_scales is not None:
            s_arr = np.asarray(member_logit_scales, dtype=np.float64).ravel()
            if len(s_arr) != len(self.members):
                raise ValueError(
                    f"member_logit_scales length ({len(s_arr)}) must match number of members ({len(self.members)})"
                )
            s_arr = np.maximum(s_arr, 1e-6)
            self.register_buffer("member_logit_scales", torch.tensor(s_arr, dtype=torch.float32))
        else:
            self.member_logit_scales = None

    @property
    def node_type_emb(self) -> nn.Embedding:
        return self.members[0].node_type_emb

    def set_observed_support(
        self,
        observed_rels: Optional[Sequence[bool] | np.ndarray | torch.Tensor] = None,
        observed_ancestries: Optional[Sequence[bool] | np.ndarray | torch.Tensor] = None,
    ) -> None:
        for m in self.members:
            if hasattr(m, "set_observed_support"):
                m.set_observed_support(observed_rels, observed_ancestries)

    @torch.no_grad()
    def zero_unobserved_residuals(self) -> None:
        for m in self.members:
            if hasattr(m, "zero_unobserved_residuals"):
                m.zero_unobserved_residuals()

    def split_graph_edges(
        self,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_rel: torch.Tensor,
        edge_anc: torch.Tensor,
        edge_sign: torch.Tensor,
        edge_beta: torch.Tensor,
    ) -> Tuple[Tuple[torch.Tensor, ...], Tuple[torch.Tensor, ...]]:
        return self.members[0].split_graph_edges(
            edge_src, edge_dst, edge_rel, edge_anc, edge_sign, edge_beta
        )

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
        logits_acc: Optional[torch.Tensor] = None
        h_acc: Optional[torch.Tensor] = None
        scales_list = (
            [float(s) for s in self.member_logit_scales.detach().cpu().tolist()]
            if self.member_logit_scales is not None
            else [1.0] * len(self.members)
        )
        if self.member_weights is not None:
            weights_list = [float(w) for w in self.member_weights.detach().cpu().tolist()]
            for m, w_m, s_m in zip(self.members, weights_list, scales_list):
                ml, mh = m.forward_subgraph(
                    x, node_type, edge_src, edge_dst, edge_rel, edge_anc, edge_sign, edge_beta,
                    center_idx=center_idx, split_edges=split_edges,
                )
                lw = w_m * s_m
                logits_acc = (ml * lw) if logits_acc is None else (logits_acc + ml * lw)
                h_acc = (mh * w_m) if h_acc is None else (h_acc + mh * w_m)
            assert logits_acc is not None and h_acc is not None
            return logits_acc, h_acc
        inv_m = 1.0 / float(len(self.members))
        for m, s_m in zip(self.members, scales_list):
            ml, mh = m.forward_subgraph(
                x, node_type, edge_src, edge_dst, edge_rel, edge_anc, edge_sign, edge_beta,
                center_idx=center_idx, split_edges=split_edges,
            )
            lw = inv_m * s_m
            logits_acc = (ml * lw) if logits_acc is None else (logits_acc + ml * lw)
            h_acc = (mh * inv_m) if h_acc is None else (h_acc + mh * inv_m)
        assert logits_acc is not None and h_acc is not None
        return logits_acc, h_acc

    def freeze(self) -> None:
        self.eval()
        for m in self.members:
            if hasattr(m, "freeze"):
                m.freeze()
            else:
                for p in m.parameters():
                    p.requires_grad = False


def pairwise_auc_ranking_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    """Smooth pairwise logistic AUC ranking loss (Yuan et al., ICCV 2021).

    Directly optimizes pairwise ranking of positive over negative genes on imbalanced batches.
    """
    with fp32_autocast(logits.device):
        l_f = logits.float()
        y_pos = targets > 0.5
        pos_l = l_f[y_pos]
        neg_l = l_f[~y_pos]
        if pos_l.numel() == 0 or neg_l.numel() == 0:
            return l_f.new_tensor(0.0)
        diff = pos_l.unsqueeze(1) - neg_l.unsqueeze(0)
        return F.softplus(-diff).mean()


def _instantiate_fresh_scorer_member(template: nn.Module, member_seed: int) -> nn.Module:
    """Create a freshly initialized copy of `template` with deterministic seed `member_seed`."""
    torch.manual_seed(int(member_seed))
    in_dim = int(template.in_proj.expected_in_dim)
    num_node_types = int(template.node_type_emb.num_embeddings)
    num_rel_types = int(getattr(template, "num_rel_types", 4))
    num_ancestries = int(getattr(template, "num_ancestries", 2))
    if isinstance(template, ChannelDecoupledSignedHGT):
        return ChannelDecoupledSignedHGT(
            in_dim=in_dim,
            hidden_dim=int(template.hidden_dim),
            num_heads=int(template.num_heads),
            num_node_types=num_node_types,
            num_rel_types=num_rel_types,
            num_ancestries=num_ancestries,
            causal_rel_types=template.causal_rel_types,
            dropout=float(template.struct_layer1.dropout.p),
            use_feature_skip=bool(getattr(template, "use_feature_skip", False)),
        )
    if isinstance(template, SignedHGTScorer):
        return SignedHGTScorer(
            in_dim=in_dim,
            hidden_dim=int(template.layer1.hidden_dim),
            num_heads=int(template.layer1.num_heads),
            num_node_types=num_node_types,
            num_rel_types=num_rel_types,
            num_ancestries=num_ancestries,
            dropout=float(template.layer1.dropout.p),
        )
    raise TypeError(f"Unsupported base scorer type for ensembling: {type(template)!r}")


DEFAULT_BATCH_SIZE = 256
DEFAULT_MAX_FULL_GRAPH_EDGES = 250_000


def _resolve_batch_size(batch_size: Optional[int]) -> int:
    if batch_size is None:
        return DEFAULT_BATCH_SIZE
    bs = int(batch_size)
    return bs if bs > 0 else DEFAULT_BATCH_SIZE


class IncomingGraphIndex:
    """CSR incoming-edge index for exact, deduplicated 2-hop mini-batch extraction.

    Keeps all incoming 1-hop and 2-hop edges without neighbor capping so that a
    2-layer SignedHGTScorer or ChannelDecoupledSignedHGT forward pass on the
    extracted batch matches the full-graph receptive field for `center_nodes`.
    """

    def __init__(
        self,
        node_features: np.ndarray,
        node_type: np.ndarray,
        edges: EdgeArray,
    ) -> None:
        self.node_features = np.ascontiguousarray(node_features, dtype=np.float32)
        self.node_type = np.ascontiguousarray(node_type, dtype=np.int64)
        self.num_nodes = int(self.node_features.shape[0])
        self.num_edges = len(edges)

        if self.num_edges > 0:
            order = np.argsort(edges.dst, kind="mergesort")
            self.sorted_src = np.ascontiguousarray(edges.src[order], dtype=np.int64)
            self.sorted_dst = np.ascontiguousarray(edges.dst[order], dtype=np.int64)
            self.sorted_rel = np.ascontiguousarray(edges.rel_type[order], dtype=np.int64)
            self.sorted_anc = np.ascontiguousarray(edges.ancestry[order], dtype=np.int64)
            self.sorted_sign = np.ascontiguousarray(edges.sign[order], dtype=np.float32)
            self.sorted_beta = np.ascontiguousarray(edges.beta[order], dtype=np.float32)
            counts = np.bincount(self.sorted_dst, minlength=self.num_nodes)
            self.indptr = np.empty(self.num_nodes + 1, dtype=np.int64)
            self.indptr[0] = 0
            np.cumsum(counts, out=self.indptr[1:])
        else:
            self.sorted_src = np.zeros(0, dtype=np.int64)
            self.sorted_dst = np.zeros(0, dtype=np.int64)
            self.sorted_rel = np.zeros(0, dtype=np.int64)
            self.sorted_anc = np.zeros(0, dtype=np.int64)
            self.sorted_sign = np.zeros(0, dtype=np.float32)
            self.sorted_beta = np.zeros(0, dtype=np.float32)
            self.indptr = np.zeros(self.num_nodes + 1, dtype=np.int64)

    def _gather_incoming_edge_indices(self, dst_nodes_unique: np.ndarray) -> np.ndarray:
        if dst_nodes_unique.size == 0 or self.num_edges == 0:
            return np.zeros(0, dtype=np.int64)
        starts = self.indptr[dst_nodes_unique]
        ends = self.indptr[dst_nodes_unique + 1]
        lengths = ends - starts
        total = int(lengths.sum())
        if total == 0:
            return np.zeros(0, dtype=np.int64)
        nz = lengths > 0
        starts = starts[nz]
        lengths = lengths[nz]
        offsets = np.arange(total, dtype=np.int64)
        cum = np.cumsum(lengths)
        seg_starts = np.repeat(cum - lengths, lengths)
        return np.repeat(starts, lengths) + (offsets - seg_starts)

    def extract_2hop_batch(
        self,
        center_nodes: Sequence[int] | np.ndarray,
        device: torch.device = torch.device("cpu"),
    ) -> dict:
        """Extract an exact deduplicated 2-hop incoming subgraph for `center_nodes`."""
        centers = np.asarray(center_nodes, dtype=np.int64)
        if centers.size == 0:
            feat_dim = int(self.node_features.shape[1]) if self.node_features.ndim == 2 else 0
            return {
                "x": torch.zeros((0, feat_dim), dtype=torch.float32, device=device),
                "node_type": torch.zeros(0, dtype=torch.long, device=device),
                "edge_src": torch.zeros(0, dtype=torch.long, device=device),
                "edge_dst": torch.zeros(0, dtype=torch.long, device=device),
                "edge_rel": torch.zeros(0, dtype=torch.long, device=device),
                "edge_anc": torch.zeros(0, dtype=torch.long, device=device),
                "edge_sign": torch.zeros(0, dtype=torch.float32, device=device),
                "edge_beta": torch.zeros(0, dtype=torch.float32, device=device),
                "center_idx": torch.zeros(0, dtype=torch.long, device=device),
            }

        v0 = np.unique(centers)
        if self.num_edges > 0:
            e1_idx = self._gather_incoming_edge_indices(v0)
            if e1_idx.size > 0:
                v01 = np.unique(np.concatenate([v0, self.sorted_src[e1_idx]]))
                e12_idx = self._gather_incoming_edge_indices(v01)
                if e12_idx.size > 0:
                    sub_nodes = np.unique(np.concatenate([v01, self.sorted_src[e12_idx]]))
                else:
                    sub_nodes = v01
            else:
                e12_idx = e1_idx
                sub_nodes = v0
        else:
            e12_idx = np.zeros(0, dtype=np.int64)
            sub_nodes = v0

        center_local = np.searchsorted(sub_nodes, centers)
        x_t = torch.from_numpy(self.node_features[sub_nodes]).to(device)
        nt_t = torch.from_numpy(self.node_type[sub_nodes]).to(device)

        if e12_idx.size > 0:
            local_src = np.searchsorted(sub_nodes, self.sorted_src[e12_idx])
            local_dst = np.searchsorted(sub_nodes, self.sorted_dst[e12_idx])
            e_src = torch.from_numpy(local_src).to(device)
            e_dst = torch.from_numpy(local_dst).to(device)
            e_rel = torch.from_numpy(self.sorted_rel[e12_idx]).to(device)
            e_anc = torch.from_numpy(self.sorted_anc[e12_idx]).to(device)
            e_sign = torch.from_numpy(self.sorted_sign[e12_idx]).to(device)
            e_beta = torch.from_numpy(self.sorted_beta[e12_idx]).to(device)
        else:
            e_src = torch.zeros(0, dtype=torch.long, device=device)
            e_dst = torch.zeros(0, dtype=torch.long, device=device)
            e_rel = torch.zeros(0, dtype=torch.long, device=device)
            e_anc = torch.zeros(0, dtype=torch.long, device=device)
            e_sign = torch.zeros(0, dtype=torch.float32, device=device)
            e_beta = torch.zeros(0, dtype=torch.float32, device=device)

        return {
            "x": x_t,
            "node_type": nt_t,
            "edge_src": e_src,
            "edge_dst": e_dst,
            "edge_rel": e_rel,
            "edge_anc": e_anc,
            "edge_sign": e_sign,
            "edge_beta": e_beta,
            "center_idx": torch.from_numpy(center_local).to(device),
        }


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


def filter_inductive_edges(
    edges: EdgeArray,
    node_type: np.ndarray,
    allowed_genes: np.ndarray,
) -> EdgeArray:
    """Filter edges inductively using EdgeArray.subset.

    Retains only edges whose endpoints are both either non-gene context nodes
    (node_type != NODE_GENE) or explicitly listed in allowed_genes. This prevents
    1-hop and 2-hop message passing through held-out genes.
    """
    node_type_arr = np.asarray(node_type)
    allowed_nodes = node_type_arr != NODE_GENE
    allowed_genes_arr = np.asarray(allowed_genes, dtype=np.int64).ravel()
    if allowed_genes_arr.size > 0:
        allowed_nodes[allowed_genes_arr] = True
    if len(edges) == 0:
        return edges.subset(np.zeros(0, dtype=bool))
    edge_mask = allowed_nodes[edges.src] & allowed_nodes[edges.dst]
    return edges.subset(edge_mask)


_FULL_GRAPH_CACHE_MAX_ENTRIES = 4
_FULL_GRAPH_CACHE: "OrderedDict[tuple, dict]" = OrderedDict()

DEFAULT_SPLIT_FRACTIONS: dict = {
    "fit": 0.65,
    "es": 0.15,
    "cal": 0.10,
    "eval": 0.10,
}


def clear_full_graph_cache() -> None:
    """Clear the cached full-graph GPU/CPU tensor store."""
    _FULL_GRAPH_CACHE.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _get_cached_full_graph(
    node_features: np.ndarray,
    node_type: np.ndarray,
    edges: EdgeArray,
    device: torch.device,
    model: Optional[nn.Module] = None,
) -> Tuple[dict, Optional[Tuple[Tuple[torch.Tensor, ...], Tuple[torch.Tensor, ...]]]]:
    """Build or retrieve cached full-graph tensors and optional pre-split edges."""
    dev = torch.device(device)
    causal_key = tuple(getattr(model, "causal_rel_types", ())) if hasattr(model, "split_graph_edges") else None
    key = (
        id(node_features),
        node_features.shape,
        id(node_type),
        id(edges.src),
        id(edges.dst),
        id(edges.rel_type),
        id(edges.ancestry),
        id(edges.sign),
        id(edges.beta),
        len(edges),
        str(dev),
        causal_key,
    )
    entry = _FULL_GRAPH_CACHE.get(key)
    if entry is not None:
        refs = entry["refs"]
        if (
            refs[0] is node_features
            and refs[1] is node_type
            and refs[2] is edges.src
            and refs[3] is edges.dst
            and refs[4] is edges.rel_type
            and refs[5] is edges.ancestry
            and refs[6] is edges.sign
            and refs[7] is edges.beta
        ):
            _FULL_GRAPH_CACHE.move_to_end(key)
            return entry["g"], entry["split_edges"]

    g = build_full_graph_tensors(node_features, node_type, edges, dev)
    split_edges = (
        model.split_graph_edges(
            g["edge_src"], g["edge_dst"], g["edge_rel"],
            g["edge_anc"], g["edge_sign"], g["edge_beta"],
        )
        if model is not None and hasattr(model, "split_graph_edges")
        else None
    )
    _FULL_GRAPH_CACHE[key] = {
        "g": g,
        "split_edges": split_edges,
        # Hold references while cached (max 4 entries) so CPython cannot
        # recycle any input array's id() into a false cache hit.
        "refs": (
            node_features,
            node_type,
            edges.src,
            edges.dst,
            edges.rel_type,
            edges.ancestry,
            edges.sign,
            edges.beta,
        ),
    }
    while len(_FULL_GRAPH_CACHE) > _FULL_GRAPH_CACHE_MAX_ENTRIES:
        _FULL_GRAPH_CACHE.popitem(last=False)
    return g, split_edges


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


def _train_sign_mlp_member(
    model: SIGNMultiHopScorer,
    tr_feats: Dict[str, torch.Tensor],
    val_feats: Dict[str, torch.Tensor],
    tr_genes: np.ndarray,
    val_genes: np.ndarray,
    labels: np.ndarray,
    cfg: dict,
    device: torch.device,
    member_seed: int,
) -> Tuple[SIGNMultiHopScorer, dict, np.ndarray]:
    """Train a single SIGNMultiHopScorer on precomputed stripped-graph features (strictly zero leakage)."""
    from sklearn.metrics import roc_auc_score

    torch.manual_seed(int(member_seed))
    model = model.to(device)
    lr = float(cfg.get("sign_mlp_lr", cfg.get("lr", 0.002)))
    wd = float(cfg.get("sign_mlp_weight_decay", 0.05))
    epochs = int(cfg.get("sign_mlp_epochs", 40))
    batch_size = _resolve_batch_size(cfg.get("batch_size", DEFAULT_BATCH_SIZE))
    feature_dropout = float(cfg.get("feature_dropout", 0.15))
    label_smoothing = float(cfg.get("label_smoothing", 0.05))
    auc_loss_weight = float(cfg.get("auc_loss_weight", 0.35))
    patience = int(cfg.get("early_stopping_patience", 10))
    selection_metric = str(cfg.get("selection_metric", "val_auroc_bce")).lower()
    use_amp = bool(cfg.get("use_amp", True))
    scaler = create_grad_scaler(device, use_amp=use_amp)

    tr_idx = torch.from_numpy(np.asarray(tr_genes, dtype=np.int64)).to(device)
    va_idx = torch.from_numpy(np.asarray(val_genes, dtype=np.int64)).to(device)
    y_all = torch.from_numpy(labels.astype(np.float32)).to(device)
    val_y_np = labels[val_genes]
    val_has_two = len(np.unique(val_y_np)) == 2

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr * 0.05)

    def _eval_val() -> Tuple[float, float, float, np.ndarray]:
        model.eval()
        with torch.no_grad(), amp_autocast(device, use_amp=use_amp):
            vl, _ = model.forward_precomputed(
                val_feats["x0"][va_idx],
                val_feats["h_struct_raw"][va_idx],
                val_feats["c1_signed"][va_idx],
                val_feats["causal_stats"][va_idx],
                val_feats["db_rel"][va_idx],
                val_feats["db_ek"][va_idx],
                val_feats["node_type"][va_idx],
            )
        vl_f = vl.float()
        v_loss = float(F.binary_cross_entropy_with_logits(vl_f, y_all[va_idx]).item())
        v_probs = torch.sigmoid(vl_f).cpu().numpy()
        v_auc = float(roc_auc_score(val_y_np, v_probs)) if val_has_two else 0.5
        if selection_metric == "val_bce":
            sc = -v_loss
        elif selection_metric == "val_auroc":
            sc = v_auc
        else:
            sc = v_auc - 0.15 * v_loss
        return sc, v_loss, v_auc, vl_f.cpu().numpy()

    best_score = -float("inf")
    best_loss = float("inf")
    best_auc = 0.5
    best_state = None
    best_val_logits = None
    no_improve = 0
    n_train = int(len(tr_idx))
    eps_ls = float(np.clip(label_smoothing, 0.0, 0.5))
    f_drop = float(np.clip(feature_dropout, 0.0, 0.8))

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_train, device=device)
        for start in range(0, n_train, batch_size):
            b_idx = tr_idx[perm[start : start + batch_size]]
            opt.zero_grad()
            x0_b = tr_feats["x0"][b_idx]
            hs_b = tr_feats["h_struct_raw"][b_idx]
            c1_b = tr_feats["c1_signed"][b_idx]
            if f_drop > 0.0:
                x0_b = F.dropout(x0_b, p=f_drop, training=True)
                hs_b = F.dropout(hs_b, p=f_drop, training=True)
            with amp_autocast(device, use_amp=use_amp):
                logits_b, _ = model.forward_precomputed(
                    x0_b,
                    hs_b,
                    c1_b,
                    tr_feats["causal_stats"][b_idx],
                    tr_feats["db_rel"][b_idx],
                    tr_feats["db_ek"][b_idx],
                    tr_feats["node_type"][b_idx],
                )
                y_raw = y_all[b_idx]
                y_sm = y_raw * (1.0 - eps_ls) + 0.5 * eps_ls if eps_ls > 0.0 else y_raw
                loss = F.binary_cross_entropy_with_logits(logits_b, y_sm)
                if auc_loss_weight > 0.0:
                    loss = loss + auc_loss_weight * pairwise_auc_ranking_loss(logits_b, y_raw)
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

        sc, v_loss, v_auc, v_logits = _eval_val()
        if best_state is None or sc > best_score + 1e-4:
            best_score = sc
            best_loss = v_loss
            best_auc = v_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_val_logits = v_logits
            no_improve = 0
        else:
            no_improve += 1
            if patience > 0 and ep >= 4 and no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.freeze()
    assert best_val_logits is not None
    return model, {"val_bce": round(best_loss, 4), "val_auroc": round(best_auc, 4)}, best_val_logits


def _fit_auroc_blend_alpha(
    logits_a: np.ndarray,
    logits_b: np.ndarray,
    y_val: np.ndarray,
    grid_points: int = 41,
) -> float:
    """Find out-of-sample tr_val AUROC-optimal convex blend weight alpha in [0, 1] for (1-a)*A + a*B."""
    from sklearn.metrics import roc_auc_score

    y_f = np.asarray(y_val, dtype=np.float64)
    has_two = len(np.unique(y_f)) == 2
    a_arr = np.asarray(logits_a, dtype=np.float64)
    b_arr = np.asarray(logits_b, dtype=np.float64)
    best_alpha = 0.0
    best_score = -float("inf")
    for alpha in np.linspace(0.0, 1.0, max(int(grid_points), 3)):
        comb = (1.0 - alpha) * a_arr + alpha * b_arr
        probs = 1.0 / (1.0 + np.exp(-np.clip(comb, -30.0, 30.0)))
        p_clip = np.clip(probs, 1e-7, 1.0 - 1e-7)
        bce = float(-np.mean(y_f * np.log(p_clip) + (1.0 - y_f) * np.log(1.0 - p_clip)))
        auc = float(roc_auc_score(y_f, probs)) if has_two else 0.5
        score = auc - 0.05 * bce
        if score > best_score + 1e-9:
            best_score = score
            best_alpha = float(alpha)
    return best_alpha


def _fit_binary_logit_temperature(
    logits: np.ndarray,
    y_val: np.ndarray,
    t_min: float = 0.5,
    t_max: float = 4.0,
) -> float:
    """Fit a 1-parameter positive temperature scalar T in [t_min, t_max] minimizing tr_val BCE/NLL."""
    from scipy.optimize import minimize_scalar

    z = np.asarray(logits, dtype=np.float64).ravel()
    y = np.asarray(y_val, dtype=np.float64).ravel()
    if len(z) == 0 or len(np.unique(y)) < 2 or float(np.std(z)) < 1e-8:
        return 1.0

    def _bce_at_temp(temp: float) -> float:
        scaled = np.clip(z / max(float(temp), 1e-6), -40.0, 40.0)
        # Numerically stable BCE with logits: max(s, 0) - s * y + log1p(exp(-|s|))
        loss = np.maximum(scaled, 0.0) - scaled * y + np.log1p(np.exp(-np.abs(scaled)))
        return float(np.mean(loss))

    res = minimize_scalar(_bce_at_temp, bounds=(float(t_min), float(t_max)), method="bounded")
    t_opt = float(res.x) if res.success and np.isfinite(res.x) else 1.0
    return float(np.clip(t_opt, t_min, t_max))


def _fit_auroc_blend_weights_simplex(
    logits_list: Sequence[np.ndarray],
    y_val: np.ndarray,
    grid_steps: int = 20,
    l2_reg: float = 0.02,
) -> np.ndarray:
    """Find out-of-sample tr_val AUROC-optimal simplex-constrained convex blend weights.

    Applies lightweight L2 regularization toward equal weights `1/k` to prevent overfitting
    on finite `tr_val` splits (strictly zero leakage from `cal_genes` or `cand_genes`).
    Supports arbitrary `k >= 1` via 1D grid (k=2), 2D simplex grid + local coordinate
    refinement (k=3), and simplex coordinate search (k>3).
    """
    from sklearn.metrics import roc_auc_score

    k = len(logits_list)
    if k == 0:
        return np.zeros(0, dtype=np.float64)
    if k == 1:
        return np.ones(1, dtype=np.float64)

    y_f = np.asarray(y_val, dtype=np.float64)
    has_two = len(np.unique(y_f)) == 2
    arrs = [np.asarray(lg, dtype=np.float64).ravel() for lg in logits_list]
    mat = np.stack(arrs, axis=0)  # [k, N]
    unif = np.full(k, 1.0 / float(k), dtype=np.float64)
    eff_l2 = max(float(l2_reg), 0.0)
    n_steps = max(int(grid_steps), 4)

    def _eval_w(w_vec: np.ndarray) -> float:
        comb = w_vec @ mat
        probs = 1.0 / (1.0 + np.exp(-np.clip(comb, -30.0, 30.0)))
        p_clip = np.clip(probs, 1e-7, 1.0 - 1e-7)
        bce = float(-np.mean(y_f * np.log(p_clip) + (1.0 - y_f) * np.log(1.0 - p_clip)))
        auc = float(roc_auc_score(y_f, probs)) if has_two else 0.5
        reg_pen = eff_l2 * float(np.sum((w_vec - unif) ** 2))
        return auc - 0.05 * bce - reg_pen

    if k == 2:
        if eff_l2 <= 0.0:
            alpha = _fit_auroc_blend_alpha(
                logits_list[0], logits_list[1], y_val, grid_points=max(n_steps * 2 + 1, 3)
            )
            return np.array([1.0 - alpha, alpha], dtype=np.float64)
        best_w = unif.copy()
        best_score = _eval_w(best_w)
        for alpha in np.linspace(0.0, 1.0, max(n_steps * 2 + 1, 3)):
            w_cand = np.array([1.0 - float(alpha), float(alpha)], dtype=np.float64)
            sc = _eval_w(w_cand)
            if sc > best_score + 1e-9:
                best_score = sc
                best_w = w_cand
        return best_w

    best_w = unif.copy()
    best_score = _eval_w(best_w)

    if k == 3:
        for i in range(n_steps + 1):
            w0 = i / float(n_steps)
            for j in range(n_steps + 1 - i):
                w1 = j / float(n_steps)
                w2 = max(0.0, 1.0 - w0 - w1)
                w_cand = np.array([w0, w1, w2], dtype=np.float64)
                sc = _eval_w(w_cand)
                if sc > best_score + 1e-9:
                    best_score = sc
                    best_w = w_cand

    # Lightweight pairwise simplex coordinate refinement (refines k=3 and optimizes k>3)
    for step in (0.05, 0.02, 0.01):
        improved = True
        iters = 0
        while improved and iters < 20:
            improved = False
            iters += 1
            for i in range(k):
                for j in range(k):
                    if i == j or best_w[j] < step - 1e-12:
                        continue
                    w_cand = best_w.copy()
                    delta = min(step, w_cand[j])
                    w_cand[i] += delta
                    w_cand[j] = max(0.0, w_cand[j] - delta)
                    w_cand /= float(w_cand.sum())
                    sc = _eval_w(w_cand)
                    if sc > best_score + 1e-9:
                        best_score = sc
                        best_w = w_cand
                        improved = True

    return best_w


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
    verify_disjoint_splits(
        {"train_genes": train_genes, "val_genes": val_genes},
        require_non_empty=True,
        num_items=len(node_features),
        context="train_base_scorer",
    )
    num_ensemble_members = max(1, int(cfg.get("num_ensemble_members", 1)))
    use_sign_mlp = bool(cfg.get("use_sign_mlp_ensemble", False))
    use_gbdt_sign = bool(cfg.get("use_gbdt_sign_scorer", False))
    use_smooth_linear_sign = bool(cfg.get("use_smooth_linear_sign_scorer", False))
    use_structural_gbdt = bool(cfg.get("use_structural_gbdt_scorer", False))
    calibrate_family_temps = bool(cfg.get("calibrate_family_temperatures", False))
    if (
        num_ensemble_members > 1 or use_sign_mlp or use_gbdt_sign or use_smooth_linear_sign or use_structural_gbdt
    ) and not isinstance(model, EnsembleBaseScorer):
        member_cfg = dict(cfg)
        member_cfg["num_ensemble_members"] = 1
        member_cfg["use_sign_mlp_ensemble"] = False
        member_cfg["use_gbdt_sign_scorer"] = False
        member_cfg["use_smooth_linear_sign_scorer"] = False
        member_cfg["use_structural_gbdt_scorer"] = False
        member_cfg["calibrate_family_temperatures"] = False
        bootstrap_frac = float(cfg.get("ensemble_bootstrap_frac", 1.0))
        use_val_auroc_weights = bool(cfg.get("val_auroc_weighted_ensemble", False))
        weight_tau = float(cfg.get("ensemble_weight_tau", 0.05))
        members: List[nn.Module] = []
        member_val_aurocs: List[float] = []
        base_ens_seed = int(torch.initial_seed() % (2 ** 31 - 1))
        tr_genes_base = np.asarray(train_genes, dtype=np.int64)
        tr_y_base = np.asarray(labels)[tr_genes_base]

        def _sample_bootstrap_genes(seed_m: int) -> np.ndarray:
            if 0.0 < bootstrap_frac < 1.0 and len(tr_genes_base) >= 16:
                rng_m = np.random.default_rng(seed_m)
                pos_g = tr_genes_base[tr_y_base > 0.5]
                neg_g = tr_genes_base[tr_y_base <= 0.5]
                if len(pos_g) >= 2 and len(neg_g) >= 2:
                    n_pos_s = max(1, min(len(pos_g), int(round(len(pos_g) * bootstrap_frac))))
                    n_neg_s = max(1, min(len(neg_g), int(round(len(neg_g) * bootstrap_frac))))
                    return np.concatenate([
                        rng_m.choice(pos_g, size=n_pos_s, replace=False),
                        rng_m.choice(neg_g, size=n_neg_s, replace=False),
                    ]).astype(np.int64)
                n_sub = max(2, int(round(len(tr_genes_base) * bootstrap_frac)))
                return rng_m.choice(tr_genes_base, size=n_sub, replace=False).astype(np.int64)
            return tr_genes_base

        m_metrics: dict = {}
        for mi in range(num_ensemble_members):
            m_seed = base_ens_seed + 1009 * (mi + 1)
            m_i = model if mi == 0 else _instantiate_fresh_scorer_member(model, m_seed)
            m_tr_genes = _sample_bootstrap_genes(m_seed)
            torch.manual_seed(m_seed)
            trained_m, m_metrics = train_base_scorer(
                m_i, node_features, node_type, edges, m_tr_genes, val_genes, labels, member_cfg, device
            )
            members.append(trained_m)
            member_val_aurocs.append(float(m_metrics["val_auroc"]))

        def _auroc_weights(aucs_list: Sequence[float]) -> np.ndarray:
            if use_val_auroc_weights and len(aucs_list) > 1:
                aucs = np.asarray(aucs_list, dtype=np.float64)
                z = (aucs - float(aucs.max())) / max(weight_tau, 1e-4)
                w = np.exp(np.clip(z, -40.0, 0.0))
                return w / max(float(w.sum()), 1e-12)
            return np.full(len(aucs_list), 1.0 / float(max(len(aucs_list), 1)), dtype=np.float64)

        hgt_weights = _auroc_weights(member_val_aurocs)
        val_edges_e = filter_inductive_edges(edges, node_type, np.union1d(train_genes, val_genes))
        train_edges_e = filter_inductive_edges(edges, node_type, train_genes)
        use_amp_e = bool(cfg.get("use_amp", True))
        val_y_e = labels[val_genes].astype(np.float32)
        tr_y_e = labels[train_genes].astype(np.float32)
        val_has_two = len(np.unique(val_y_e)) == 2

        from sklearn.metrics import average_precision_score, roc_auc_score

        sign_blend_alpha: Optional[float] = None
        hgt_val_auroc: Optional[float] = None
        sign_val_auroc: Optional[float] = None
        gbdt_val_auroc: Optional[float] = None
        gbdt_lin_alpha: Optional[float] = None
        smooth_linear_val_auroc: Optional[float] = None
        smooth_linear_c_weights: Optional[List[float]] = None
        structural_gbdt_val_auroc: Optional[float] = None
        structural_gbdt_hgb_weight: Optional[float] = None
        hgt_blend_weight: Optional[float] = None
        sign_blend_weight: Optional[float] = None
        gbdt_blend_weight: Optional[float] = None
        smooth_linear_blend_weight: Optional[float] = None
        structural_gbdt_blend_weight: Optional[float] = None
        family_temperatures: Optional[Dict[str, float]] = None
        member_logit_scales_np: Optional[np.ndarray] = None
        num_sign_members = 0
        num_gbdt_members = 0
        num_smooth_linear_members = 0
        num_structural_gbdt_members = 0

        if use_sign_mlp or use_gbdt_sign or use_smooth_linear_sign or use_structural_gbdt:
            in_dim_s = int(node_features.shape[1])
            hidden_dim_s = int(getattr(model, "hidden_dim", model.node_type_emb.embedding_dim))
            num_nt_s = int(model.node_type_emb.num_embeddings)
            num_rel_s = int(getattr(model, "num_rel_types", 4))
            num_anc_s = int(getattr(model, "num_ancestries", 2))
            causal_rels_s = tuple(getattr(model, "causal_rel_types", (REL_GENE_TISSUE, REL_GENE_DISEASE)))
            sign_dropout = float(cfg.get("sign_mlp_dropout", 0.35))
            sign_causal_logit_cap = float(cfg.get("sign_mlp_causal_logit_cap", 0.0))

            obs_r_s, obs_a_s = compute_observed_support(
                train_edges_e.rel_type, train_edges_e.ancestry, num_rel_s, num_anc_s
            )
            g_tr_s = build_full_graph_tensors(node_features, node_type, train_edges_e, device)
            g_va_s = build_full_graph_tensors(node_features, node_type, val_edges_e, device)
            sign_proto = SIGNMultiHopScorer(
                in_dim=in_dim_s, hidden_dim=hidden_dim_s, num_node_types=num_nt_s,
                num_rel_types=num_rel_s, num_ancestries=num_anc_s,
                causal_rel_types=causal_rels_s, dropout=sign_dropout,
            ).to(device)
            sign_tr_feats = sign_proto.precompute_graph_features(
                g_tr_s["x"], g_tr_s["node_type"], g_tr_s["edge_src"], g_tr_s["edge_dst"],
                g_tr_s["edge_rel"], g_tr_s["edge_anc"], g_tr_s["edge_sign"], g_tr_s["edge_beta"],
            )
            sign_va_feats = sign_proto.precompute_graph_features(
                g_va_s["x"], g_va_s["node_type"], g_va_s["edge_src"], g_va_s["edge_dst"],
                g_va_s["edge_rel"], g_va_s["edge_anc"], g_va_s["edge_sign"], g_va_s["edge_beta"],
            )

            hgt_sub_ens = EnsembleBaseScorer(members, member_weights=hgt_weights).to(device)
            hgt_sub_ens.freeze()
            l_hgt_val, _ = predict_logits(
                hgt_sub_ens, node_features, node_type, val_edges_e, val_genes, device, use_amp=use_amp_e
            )
            p_hgt_v = 1.0 / (1.0 + np.exp(-np.clip(l_hgt_val, -30.0, 30.0)))
            hgt_val_auroc = round(float(roc_auc_score(val_y_e, p_hgt_v)), 4) if val_has_two else 0.5

            family_logits: List[np.ndarray] = [l_hgt_val]
            family_members: List[List[nn.Module]] = [members]
            family_sub_weights: List[np.ndarray] = [hgt_weights]
            family_names: List[str] = ["hgt"]

            if use_sign_mlp:
                num_sign_members = max(1, int(cfg.get("sign_mlp_num_members", 3)))
                sign_members: List[nn.Module] = []
                sign_val_aurocs: List[float] = []
                sign_val_logits_list: List[np.ndarray] = []
                for si in range(num_sign_members):
                    s_seed = base_ens_seed + 7919 * (si + 1)
                    torch.manual_seed(s_seed)
                    sm_i = SIGNMultiHopScorer(
                        in_dim=in_dim_s, hidden_dim=hidden_dim_s, num_node_types=num_nt_s,
                        num_rel_types=num_rel_s, num_ancestries=num_anc_s,
                        causal_rel_types=causal_rels_s, dropout=sign_dropout,
                        causal_logit_cap=sign_causal_logit_cap,
                    )
                    sm_i.set_observed_support(obs_r_s, obs_a_s)
                    s_tr_genes = _sample_bootstrap_genes(s_seed)
                    trained_sm, sm_metrics, sm_val_logits = _train_sign_mlp_member(
                        sm_i, sign_tr_feats, sign_va_feats, s_tr_genes, val_genes, labels, cfg, device, s_seed
                    )
                    sign_members.append(trained_sm)
                    sign_val_aurocs.append(float(sm_metrics["val_auroc"]))
                    sign_val_logits_list.append(sm_val_logits)

                sign_weights = _auroc_weights(sign_val_aurocs)
                l_sign_val = np.sum(
                    np.stack(sign_val_logits_list, axis=0) * sign_weights.reshape(-1, 1), axis=0
                ).astype(np.float32)
                p_sign_v = 1.0 / (1.0 + np.exp(-np.clip(l_sign_val, -30.0, 30.0)))
                sign_val_auroc = round(float(roc_auc_score(val_y_e, p_sign_v)), 4) if val_has_two else 0.5
                member_val_aurocs = member_val_aurocs + sign_val_aurocs
                family_logits.append(l_sign_val)
                family_members.append(sign_members)
                family_sub_weights.append(sign_weights)
                family_names.append("sign")

            if use_gbdt_sign:
                num_gbdt_members = 1
                gbdt_scorer = GBDTSIGNScorer(
                    in_dim=in_dim_s,
                    hidden_dim=hidden_dim_s,
                    num_node_types=num_nt_s,
                    num_rel_types=num_rel_s,
                    num_ancestries=num_anc_s,
                    causal_rel_types=causal_rels_s,
                    gbdt_max_depth=int(cfg.get("gbdt_max_depth", 4)),
                    gbdt_max_iter=int(cfg.get("gbdt_max_iter", 150)),
                    gbdt_learning_rate=float(cfg.get("gbdt_learning_rate", 0.05)),
                    gbdt_min_samples_leaf=int(cfg.get("gbdt_min_samples_leaf", 20)),
                    gbdt_l2_regularization=float(cfg.get("gbdt_l2_regularization", 2.0)),
                    linear_c=float(cfg.get("gbdt_linear_c", 0.2)),
                ).to(device)
                gbdt_scorer.set_observed_support(obs_r_s, obs_a_s)
                gbdt_metrics, l_gbdt_val = gbdt_scorer.fit_from_precomputed(
                    sign_tr_feats, train_genes, labels,
                    val_feats=sign_va_feats, val_genes=val_genes,
                    seed=base_ens_seed + 15485863 % 99991,
                )
                gbdt_scorer.freeze()
                assert l_gbdt_val is not None
                gbdt_val_auroc = float(gbdt_metrics["val_auroc"])
                gbdt_lin_alpha = float(gbdt_metrics["gbdt_lin_alpha"])
                member_val_aurocs = member_val_aurocs + [gbdt_val_auroc]
                family_logits.append(l_gbdt_val)
                family_members.append([gbdt_scorer])
                family_sub_weights.append(np.ones(1, dtype=np.float64))
                family_names.append("gbdt")

            if use_smooth_linear_sign:
                num_smooth_linear_members = 1
                c_grid_cfg = tuple(float(c) for c in cfg.get("smooth_linear_c_grid", (0.02, 0.08, 0.3)))
                smooth_scorer = SmoothLinearSIGNScorer(
                    in_dim=in_dim_s,
                    hidden_dim=hidden_dim_s,
                    num_node_types=num_nt_s,
                    num_rel_types=num_rel_s,
                    num_ancestries=num_anc_s,
                    causal_rel_types=causal_rels_s,
                    c_grid=c_grid_cfg,
                    num_bags=int(cfg.get("smooth_linear_num_bags", 3)),
                    bag_frac=float(cfg.get("smooth_linear_bag_frac", 0.85)),
                    c_weight_tau=float(cfg.get("smooth_linear_c_weight_tau", 0.02)),
                ).to(device)
                smooth_scorer.set_observed_support(obs_r_s, obs_a_s)
                smooth_metrics, l_smooth_val = smooth_scorer.fit_from_precomputed(
                    sign_tr_feats, train_genes, labels,
                    val_feats=sign_va_feats, val_genes=val_genes,
                    seed=base_ens_seed + 15485863 % 99991,
                )
                smooth_scorer.freeze()
                assert l_smooth_val is not None
                smooth_linear_val_auroc = float(smooth_metrics["val_auroc"])
                smooth_linear_c_weights = list(smooth_metrics["c_weights"])
                member_val_aurocs = member_val_aurocs + [smooth_linear_val_auroc]
                family_logits.append(l_smooth_val)
                family_members.append([smooth_scorer])
                family_sub_weights.append(np.ones(1, dtype=np.float64))
                family_names.append("smooth_linear")

            if use_structural_gbdt:
                num_structural_gbdt_members = 1
                struct_gbdt_scorer = StructuralGBDTScorer(
                    in_dim=in_dim_s,
                    hidden_dim=hidden_dim_s,
                    num_node_types=num_nt_s,
                    num_rel_types=num_rel_s,
                    num_ancestries=num_anc_s,
                    causal_rel_types=causal_rels_s,
                    gbdt_max_depth=int(cfg.get("structural_gbdt_max_depth", 4)),
                    gbdt_max_iter=int(cfg.get("structural_gbdt_max_iter", 100)),
                    gbdt_learning_rate=float(cfg.get("structural_gbdt_learning_rate", 0.05)),
                    gbdt_min_samples_leaf=int(cfg.get("structural_gbdt_min_samples_leaf", 20)),
                    gbdt_l2_regularization=float(cfg.get("structural_gbdt_l2_regularization", 2.0)),
                    linear_c=float(cfg.get("structural_gbdt_linear_c", 0.1)),
                    causal_residual_cap=float(cfg.get("structural_gbdt_causal_residual_cap", 0.0)),
                ).to(device)
                struct_gbdt_scorer.set_observed_support(obs_r_s, obs_a_s)
                struct_gbdt_metrics, l_struct_gbdt_val = struct_gbdt_scorer.fit_from_precomputed(
                    sign_tr_feats, train_genes, labels,
                    val_feats=sign_va_feats, val_genes=val_genes,
                    seed=base_ens_seed + 15485863 % 99991,
                )
                struct_gbdt_scorer.freeze()
                assert l_struct_gbdt_val is not None
                structural_gbdt_val_auroc = float(struct_gbdt_metrics["val_auroc"])
                structural_gbdt_hgb_weight = float(struct_gbdt_metrics["hgb_blend_weight"])
                member_val_aurocs = member_val_aurocs + [structural_gbdt_val_auroc]
                family_logits.append(l_struct_gbdt_val)
                family_members.append([struct_gbdt_scorer])
                family_sub_weights.append(np.ones(1, dtype=np.float64))
                family_names.append("structural_gbdt")

            if calibrate_family_temps:
                fam_temps = [
                    _fit_binary_logit_temperature(fl, val_y_e, t_min=0.5, t_max=4.0)
                    for fl in family_logits
                ]
                family_temperatures = {
                    name: round(float(tf), 4) for name, tf in zip(family_names, fam_temps)
                }
                blend_logits = [
                    (np.asarray(fl, dtype=np.float64) / float(tf)).astype(np.float32)
                    for fl, tf in zip(family_logits, fam_temps)
                ]
                member_logit_scales_np = np.concatenate([
                    np.full(len(fm), 1.0 / float(tf), dtype=np.float64)
                    for fm, tf in zip(family_members, fam_temps)
                ])
            else:
                blend_logits = family_logits

            blend_l2_reg = float(cfg.get("ensemble_blend_l2_reg", 0.02))
            fam_w = _fit_auroc_blend_weights_simplex(blend_logits, val_y_e, l2_reg=blend_l2_reg)
            members = [m for fm in family_members for m in fm]
            member_weights_np: Optional[np.ndarray] = np.concatenate([
                float(fw) * sw for fw, sw in zip(fam_w, family_sub_weights)
            ])
            fam_w_map = {name: float(w) for name, w in zip(family_names, fam_w)}
            hgt_blend_weight = fam_w_map.get("hgt")
            sign_blend_weight = fam_w_map.get("sign")
            gbdt_blend_weight = fam_w_map.get("gbdt")
            smooth_linear_blend_weight = fam_w_map.get("smooth_linear")
            structural_gbdt_blend_weight = fam_w_map.get("structural_gbdt")
            if use_sign_mlp:
                sign_blend_alpha = sign_blend_weight
        else:
            member_weights_np = hgt_weights if (use_val_auroc_weights and len(member_val_aurocs) > 1) else None
            if calibrate_family_temps:
                hgt_only_ens = EnsembleBaseScorer(members, member_weights=member_weights_np).to(device)
                hgt_only_ens.freeze()
                l_hgt_only, _ = predict_logits(
                    hgt_only_ens, node_features, node_type, val_edges_e, val_genes, device, use_amp=use_amp_e
                )
                t_hgt = _fit_binary_logit_temperature(l_hgt_only, val_y_e, t_min=0.5, t_max=4.0)
                family_temperatures = {"hgt": round(float(t_hgt), 4)}
                member_logit_scales_np = np.full(len(members), 1.0 / float(t_hgt), dtype=np.float64)

        ens_model = EnsembleBaseScorer(
            members,
            member_weights=member_weights_np,
            member_logit_scales=member_logit_scales_np,
        ).to(device)
        ens_model.freeze()

        val_logits_e, _ = predict_logits(
            ens_model, node_features, node_type, val_edges_e, val_genes, device, use_amp=use_amp_e
        )
        tr_logits_e, _ = predict_logits(
            ens_model, node_features, node_type, train_edges_e, train_genes, device, use_amp=use_amp_e
        )
        val_probs_e = 1.0 / (1.0 + np.exp(-np.clip(val_logits_e, -30.0, 30.0)))
        tr_probs_e = 1.0 / (1.0 + np.exp(-np.clip(tr_logits_e, -30.0, 30.0)))
        val_bce_e = float(
            F.binary_cross_entropy_with_logits(
                torch.from_numpy(val_logits_e), torch.from_numpy(val_y_e)
            ).item()
        )
        ens_metrics = {
            **m_metrics,
            "val_bce": round(val_bce_e, 4),
            "val_auprc": round(float(average_precision_score(val_y_e, val_probs_e)), 4) if val_has_two else 0.0,
            "val_auroc": round(float(roc_auc_score(val_y_e, val_probs_e)), 4) if val_has_two else 0.5,
            "val_acc": round(float(((val_probs_e >= 0.5) == val_y_e).mean()), 4),
            "train_auroc": round(float(roc_auc_score(tr_y_e, tr_probs_e)), 4) if len(np.unique(tr_y_e)) == 2 else 0.5,
            "num_ensemble_members": len(members),
            "num_hgt_members": num_ensemble_members,
            "num_sign_members": num_sign_members,
            "num_gbdt_members": num_gbdt_members,
            "num_smooth_linear_members": num_smooth_linear_members,
            "num_structural_gbdt_members": num_structural_gbdt_members,
            "member_val_aurocs": [round(x, 4) for x in member_val_aurocs],
            "member_weights": (
                [round(float(x), 4) for x in member_weights_np]
                if member_weights_np is not None
                else [round(1.0 / float(len(members)), 4)] * len(members)
            ),
        }
        if hgt_val_auroc is not None:
            ens_metrics["hgt_val_auroc"] = hgt_val_auroc
        if hgt_blend_weight is not None:
            ens_metrics["hgt_blend_weight"] = round(float(hgt_blend_weight), 4)
        if sign_blend_alpha is not None:
            ens_metrics["sign_blend_alpha"] = round(float(sign_blend_alpha), 4)
            ens_metrics["sign_blend_weight"] = round(float(sign_blend_alpha), 4)
            ens_metrics["sign_val_auroc"] = sign_val_auroc
        if gbdt_val_auroc is not None:
            ens_metrics["gbdt_val_auroc"] = round(float(gbdt_val_auroc), 4)
            ens_metrics["gbdt_blend_weight"] = round(float(gbdt_blend_weight or 0.0), 4)
            ens_metrics["gbdt_lin_alpha"] = round(float(gbdt_lin_alpha or 0.5), 4)
        if smooth_linear_val_auroc is not None:
            ens_metrics["smooth_linear_val_auroc"] = round(float(smooth_linear_val_auroc), 4)
            ens_metrics["smooth_linear_blend_weight"] = round(float(smooth_linear_blend_weight or 0.0), 4)
            if smooth_linear_c_weights is not None:
                ens_metrics["smooth_linear_c_weights"] = smooth_linear_c_weights
        if structural_gbdt_val_auroc is not None:
            ens_metrics["structural_gbdt_val_auroc"] = round(float(structural_gbdt_val_auroc), 4)
            ens_metrics["structural_gbdt_blend_weight"] = round(float(structural_gbdt_blend_weight or 0.0), 4)
            if structural_gbdt_hgb_weight is not None:
                ens_metrics["structural_gbdt_hgb_weight"] = round(float(structural_gbdt_hgb_weight), 4)
        if family_temperatures is not None:
            ens_metrics["family_temperatures"] = family_temperatures
        return ens_model, ens_metrics

    model = model.to(device)
    train_edges = filter_inductive_edges(edges, node_type, train_genes)
    if hasattr(model, "set_observed_support"):
        obs_rels, obs_ancs = compute_observed_support(
            train_edges.rel_type,
            train_edges.ancestry,
            model.num_rel_types,
            model.num_ancestries,
        )
        model.set_observed_support(obs_rels, obs_ancs)
    val_edges = filter_inductive_edges(edges, node_type, np.union1d(train_genes, val_genes))
    g_tr = build_full_graph_tensors(node_features, node_type, train_edges, device)
    g_val = build_full_graph_tensors(node_features, node_type, val_edges, device)
    split_edges_tr = (
        model.split_graph_edges(
            g_tr["edge_src"], g_tr["edge_dst"], g_tr["edge_rel"],
            g_tr["edge_anc"], g_tr["edge_sign"], g_tr["edge_beta"],
        )
        if hasattr(model, "split_graph_edges")
        else None
    )
    split_edges_val = (
        model.split_graph_edges(
            g_val["edge_src"], g_val["edge_dst"], g_val["edge_rel"],
            g_val["edge_anc"], g_val["edge_sign"], g_val["edge_beta"],
        )
        if hasattr(model, "split_graph_edges")
        else None
    )

    y_all = torch.from_numpy(labels.astype(np.float32)).to(device)
    tr_idx = torch.from_numpy(np.asarray(train_genes, dtype=np.int64)).to(device)
    va_idx = torch.from_numpy(np.asarray(val_genes, dtype=np.int64)).to(device)

    lr = float(cfg.get("lr", 0.003))
    weight_decay = float(cfg.get("weight_decay", 1e-4))
    epochs = int(cfg.get("epochs", 40))
    batch_size = _resolve_batch_size(cfg.get("batch_size", DEFAULT_BATCH_SIZE))
    lr_schedule = str(cfg.get("lr_schedule", "cosine")).lower()
    lr_min = float(cfg.get("lr_min", lr * 0.05))
    warmup_epochs = max(0, int(cfg.get("warmup_epochs", 0)))
    drop_edge_rate = float(cfg.get("drop_edge_rate", 0.0))
    feature_dropout = float(cfg.get("feature_dropout", 0.0))
    auc_loss_weight = float(cfg.get("auc_loss_weight", 0.0))
    label_smoothing = float(cfg.get("label_smoothing", 0.0))
    ema_decay = float(cfg.get("ema_decay", 0.0))
    selection_metric = str(cfg.get("selection_metric", "val_bce")).lower()
    patience = int(cfg.get("early_stopping_patience", 10))
    min_delta = float(cfg.get("early_stopping_min_delta", 1e-4))
    max_full_graph_edges = int(cfg.get("max_full_graph_edges", DEFAULT_MAX_FULL_GRAPH_EDGES))
    force_minibatch = bool(cfg.get("force_minibatch", False))
    subgraph_parity_mode = ("force_minibatch" in cfg) or ("max_full_graph_edges" in cfg)
    use_subgraph_mb = subgraph_parity_mode and (force_minibatch or len(train_edges) > max_full_graph_edges)
    use_val_subgraph_mb = subgraph_parity_mode and (force_minibatch or len(val_edges) > max_full_graph_edges)
    tr_graph_index = IncomingGraphIndex(node_features, node_type, train_edges) if use_subgraph_mb else None
    val_graph_index = IncomingGraphIndex(node_features, node_type, val_edges) if use_val_subgraph_mb else None
    tr_genes_arr = np.asarray(train_genes, dtype=np.int64)
    va_genes_arr = np.asarray(val_genes, dtype=np.int64)
    val_y_np = labels[val_genes]
    val_has_two_classes = len(np.unique(val_y_np)) == 2
    if selection_metric not in ("val_bce", "val_auroc_bce", "val_auroc"):
        raise ValueError(f"Unsupported selection_metric: {selection_metric!r}")

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )
    scheduler = None
    if lr_schedule == "cosine":
        if warmup_epochs > 0:
            lr_min_ratio = max(lr_min / max(lr, 1e-12), 0.0)
            decay_epochs = max(epochs - warmup_epochs, 1)

            def _warmup_cosine_lambda(ep_idx: int) -> float:
                if ep_idx < warmup_epochs:
                    return float(ep_idx + 1) / float(warmup_epochs)
                progress = min(float(ep_idx - warmup_epochs) / float(decay_epochs), 1.0)
                cos_val = 0.5 * (1.0 + float(np.cos(np.pi * progress)))
                return lr_min_ratio + (1.0 - lr_min_ratio) * cos_val

            scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_warmup_cosine_lambda)
        else:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=max(epochs, 1), eta_min=lr_min
            )
    elif lr_schedule not in ("none", "constant"):
        raise ValueError(f"Unsupported lr_schedule: {lr_schedule!r}")

    use_amp = bool(cfg.get("use_amp", True))
    scaler = create_grad_scaler(device, use_amp=use_amp)

    def _eval_split_logits(is_val: bool) -> torch.Tensor:
        if is_val and use_val_subgraph_mb and val_graph_index is not None:
            parts = []
            for start in range(0, len(va_genes_arr), batch_size):
                chunk = va_genes_arr[start : start + batch_size]
                batch = val_graph_index.extract_2hop_batch(chunk, device=device)
                with amp_autocast(device, use_amp=use_amp):
                    c_logits, _ = model.forward_subgraph(**batch)
                parts.append(c_logits.float())
            return torch.cat(parts, dim=0)
        if (not is_val) and use_subgraph_mb and tr_graph_index is not None:
            parts = []
            for start in range(0, len(tr_genes_arr), batch_size):
                chunk = tr_genes_arr[start : start + batch_size]
                batch = tr_graph_index.extract_2hop_batch(chunk, device=device)
                with amp_autocast(device, use_amp=use_amp):
                    c_logits, _ = model.forward_subgraph(**batch)
                parts.append(c_logits.float())
            return torch.cat(parts, dim=0)
        g = g_val if is_val else g_tr
        sp = split_edges_val if is_val else split_edges_tr
        idx = va_idx if is_val else tr_idx
        with amp_autocast(device, use_amp=use_amp):
            full_logits, _ = model.forward_subgraph(
                g["x"], g["node_type"], g["edge_src"], g["edge_dst"],
                g["edge_rel"], g["edge_anc"], g["edge_sign"], g["edge_beta"],
                split_edges=sp,
            )
        return full_logits[idx].float()

    def _smooth_targets(y_t: torch.Tensor) -> torch.Tensor:
        if label_smoothing > 0.0:
            eps = float(np.clip(label_smoothing, 0.0, 0.5))
            return y_t * (1.0 - eps) + 0.5 * eps
        return y_t

    def _compute_train_loss(batch_logits: torch.Tensor, y_raw: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(batch_logits, _smooth_targets(y_raw))
        if auc_loss_weight > 0.0:
            return bce + auc_loss_weight * pairwise_auc_ranking_loss(batch_logits, y_raw)
        return bce

    def _drop_train_features(x_in: torch.Tensor) -> torch.Tensor:
        if feature_dropout > 0.0:
            return F.dropout(x_in, p=float(np.clip(feature_dropout, 0.0, 0.8)), training=True)
        return x_in

    def _drop_train_edges() -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[Tuple[Tuple[torch.Tensor, ...], Tuple[torch.Tensor, ...]]]]:
        if drop_edge_rate > 0.0 and g_tr["edge_src"].numel() > 0:
            keep = torch.rand(g_tr["edge_src"].shape[0], device=device) >= drop_edge_rate
            return (
                g_tr["edge_src"][keep], g_tr["edge_dst"][keep], g_tr["edge_rel"][keep],
                g_tr["edge_anc"][keep], g_tr["edge_sign"][keep], g_tr["edge_beta"][keep],
                None,
            )
        return (
            g_tr["edge_src"], g_tr["edge_dst"], g_tr["edge_rel"],
            g_tr["edge_anc"], g_tr["edge_sign"], g_tr["edge_beta"],
            split_edges_tr,
        )

    from sklearn.metrics import average_precision_score, roc_auc_score

    def _compute_val_score(v_loss_val: float, v_probs_arr: np.ndarray) -> Tuple[float, float]:
        v_auc_val = float(roc_auc_score(val_y_np, v_probs_arr)) if val_has_two_classes else 0.5
        if selection_metric == "val_bce":
            return -v_loss_val, v_auc_val
        if selection_metric == "val_auroc":
            return v_auc_val, v_auc_val
        return v_auc_val - 0.15 * v_loss_val, v_auc_val

    ema_state: Optional[Dict[str, torch.Tensor]] = (
        {k: v.detach().clone() for k, v in model.state_dict().items()}
        if ema_decay > 0.0
        else None
    )

    best_score = -float("inf")
    best_loss = float("inf")
    best_epoch = 0
    best_state = None
    best_used_ema = False
    no_improve = 0
    optimizer_steps = 0
    n_train = int(len(tr_idx))
    history = []

    for ep in range(epochs):
        model.train()
        if subgraph_parity_mode:
            opt.zero_grad()
            if use_subgraph_mb and tr_graph_index is not None:
                train_bce_val = 0.0
                for start in range(0, n_train, batch_size):
                    chunk = tr_genes_arr[start : start + batch_size]
                    chunk_t = torch.from_numpy(chunk).to(device)
                    batch = tr_graph_index.extract_2hop_batch(chunk, device=device)
                    with amp_autocast(device, use_amp=use_amp):
                        c_logits, _ = model.forward_subgraph(**batch)
                        c_loss = F.binary_cross_entropy_with_logits(
                            c_logits, _smooth_targets(y_all[chunk_t]), reduction="sum"
                        ) / float(n_train)
                    if scaler is not None:
                        scaler.scale(c_loss).backward()
                    else:
                        c_loss.backward()
                    train_bce_val += float(c_loss.item())
                if scaler is not None:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
            else:
                e_src, e_dst, e_rel, e_anc, e_sign, e_beta, sp_tr = _drop_train_edges()
                with amp_autocast(device, use_amp=use_amp):
                    logits, _ = model.forward_subgraph(
                        _drop_train_features(g_tr["x"]), g_tr["node_type"], e_src, e_dst,
                        e_rel, e_anc, e_sign, e_beta,
                        split_edges=sp_tr,
                    )
                    loss = _compute_train_loss(logits[tr_idx], y_all[tr_idx])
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
                train_bce_val = float(loss.item())
            if hasattr(model, "zero_unobserved_residuals"):
                model.zero_unobserved_residuals()
            optimizer_steps += 1
            train_bce = train_bce_val
        else:
            perm = torch.randperm(n_train, device=device)
            epoch_loss_sum = 0.0
            epoch_samples = 0
            for start in range(0, n_train, batch_size):
                batch_idx = tr_idx[perm[start : start + batch_size]]
                opt.zero_grad()
                e_src, e_dst, e_rel, e_anc, e_sign, e_beta, sp_tr = _drop_train_edges()
                with amp_autocast(device, use_amp=use_amp):
                    logits, _ = model.forward_subgraph(
                        _drop_train_features(g_tr["x"]), g_tr["node_type"], e_src, e_dst,
                        e_rel, e_anc, e_sign, e_beta,
                        split_edges=sp_tr,
                    )
                    loss = _compute_train_loss(logits[batch_idx], y_all[batch_idx])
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
                if hasattr(model, "zero_unobserved_residuals"):
                    model.zero_unobserved_residuals()
                optimizer_steps += 1
                bsz = int(len(batch_idx))
                epoch_loss_sum += float(loss.item()) * bsz
                epoch_samples += bsz
            train_bce = epoch_loss_sum / max(epoch_samples, 1)

        if ema_state is not None:
            with torch.no_grad():
                if warmup_epochs > 0 and ep == warmup_epochs - 1:
                    # Re-anchor EMA at end of warmup so random epoch-0 weights do not lag post-warmup EMA
                    for k, v in model.state_dict().items():
                        ema_state[k].copy_(v.detach())
                else:
                    eff_ema = min(ema_decay, float(ep + 1) / float(ep + 5)) if warmup_epochs == 0 else ema_decay
                    for k, v in model.state_dict().items():
                        if v.is_floating_point():
                            ema_state[k].mul_(eff_ema).add_(v.detach(), alpha=1.0 - eff_ema)
                        else:
                            ema_state[k].copy_(v.detach())

        lr_epoch = float(opt.param_groups[0]["lr"])
        if scheduler is not None:
            scheduler.step()

        model.eval()
        with torch.no_grad():
            val_sel_logits = _eval_split_logits(is_val=True)
            v_loss = float(F.binary_cross_entropy_with_logits(val_sel_logits, y_all[va_idx]).item())
            v_probs = torch.sigmoid(val_sel_logits).cpu().numpy()
            v_acc = float(((v_probs >= 0.5) == val_y_np).mean())
            cand_score, v_auc = _compute_val_score(v_loss, v_probs)
            cand_loss = v_loss
            cand_is_ema = False

            if ema_state is not None and ep >= warmup_epochs:
                live_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                model.load_state_dict(ema_state)
                ema_logits = _eval_split_logits(is_val=True)
                ema_loss = float(F.binary_cross_entropy_with_logits(ema_logits, y_all[va_idx]).item())
                ema_probs = torch.sigmoid(ema_logits).cpu().numpy()
                ema_score, ema_auc = _compute_val_score(ema_loss, ema_probs)
                model.load_state_dict(live_state)
                if ema_score > cand_score:
                    cand_score = ema_score
                    cand_loss = ema_loss
                    v_auc = ema_auc
                    cand_is_ema = True

        history.append({
            "epoch": ep + 1,
            "lr": lr_epoch,
            "train_bce": train_bce,
            "val_bce": cand_loss,
            "val_auroc": v_auc,
            "val_acc": v_acc,
        })
        if best_state is None or cand_score > (best_score + min_delta):
            best_score = cand_score
            best_loss = cand_loss
            best_epoch = ep + 1
            best_used_ema = cand_is_ema
            src_state = ema_state if (cand_is_ema and ema_state is not None) else model.state_dict()
            best_state = {k: v.detach().cpu().clone() for k, v in src_state.items()}
            no_improve = 0
        else:
            no_improve += 1
            if patience > 0 and ep >= warmup_epochs and no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.freeze()

    with torch.no_grad():
        val_probs_sel = torch.sigmoid(_eval_split_logits(is_val=True)).cpu().numpy()
        tr_probs_sel = torch.sigmoid(_eval_split_logits(is_val=False)).cpu().numpy()
    val_y = val_y_np
    tr_y = labels[train_genes]
    metrics = {
        "val_bce": round(best_loss, 4),
        "val_auprc": round(float(average_precision_score(val_y, val_probs_sel)), 4) if val_has_two_classes else 0.0,
        "val_auroc": round(float(roc_auc_score(val_y, val_probs_sel)), 4) if val_has_two_classes else 0.5,
        "val_acc": round(float(((val_probs_sel >= 0.5) == val_y).mean()), 4),
        "train_auroc": round(float(roc_auc_score(tr_y, tr_probs_sel)), 4) if len(np.unique(tr_y)) == 2 else 0.5,
        "best_epoch": int(best_epoch),
        "best_used_ema": bool(best_used_ema),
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
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_full_graph_edges: int = DEFAULT_MAX_FULL_GRAPH_EDGES,
    force_minibatch: bool = False,
    use_amp: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run frozen base scorer on a graph snapshot and return (logits, hidden_emb) for node_indices."""
    model.eval()
    idx_arr = np.asarray(node_indices, dtype=np.int64)
    if idx_arr.size == 0:
        hidden_dim = int(model.node_type_emb.embedding_dim)
        return np.zeros(0, dtype=np.float32), np.zeros((0, hidden_dim), dtype=np.float32)
    if force_minibatch or len(edges) > max_full_graph_edges:
        bs = _resolve_batch_size(batch_size)
        graph_index = IncomingGraphIndex(node_features, node_type, edges)
        logits_parts = []
        emb_parts = []
        for start in range(0, len(idx_arr), bs):
            chunk = idx_arr[start : start + bs]
            batch = graph_index.extract_2hop_batch(chunk, device=device)
            with amp_autocast(device, use_amp=use_amp):
                chunk_logits, chunk_h = model.forward_subgraph(**batch)
            logits_parts.append(chunk_logits.float().cpu().numpy())
            emb_parts.append(chunk_h.float().cpu().numpy())
        return np.concatenate(logits_parts, axis=0), np.concatenate(emb_parts, axis=0)

    g, split_edges = _get_cached_full_graph(node_features, node_type, edges, device, model=model)
    with amp_autocast(device, use_amp=use_amp):
        logits, h = model.forward_subgraph(
            g["x"], g["node_type"], g["edge_src"], g["edge_dst"],
            g["edge_rel"], g["edge_anc"], g["edge_sign"], g["edge_beta"],
            split_edges=split_edges,
        )
    idx_t = torch.from_numpy(idx_arr).to(device)
    return logits[idx_t].float().cpu().numpy(), h[idx_t].float().cpu().numpy()


@torch.no_grad()
def predict_mc_dropout_probs(
    model: SignedHGTScorer,
    node_features: np.ndarray,
    node_type: np.ndarray,
    edges: EdgeArray,
    node_indices: np.ndarray,
    device: torch.device,
    mc_samples: int = 8,
    seed: Optional[int] = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_full_graph_edges: int = DEFAULT_MAX_FULL_GRAPH_EDGES,
    force_minibatch: bool = False,
    use_amp: bool = True,
    temperature: float = 1.0,
) -> np.ndarray:
    """MC-dropout predictive samples [S, N] for BALD uncertainty baseline (weights stay frozen)."""
    dev = torch.device(device)
    t_scale = max(float(temperature), 1e-6)
    idx_arr = np.asarray(node_indices, dtype=np.int64)
    if idx_arr.size == 0:
        return np.zeros((mc_samples, 0), dtype=np.float32)
    use_mb = force_minibatch or len(edges) > max_full_graph_edges
    if use_mb:
        bs = _resolve_batch_size(batch_size)
        graph_index = IncomingGraphIndex(node_features, node_type, edges)
    else:
        g, split_edges = _get_cached_full_graph(node_features, node_type, edges, dev, model=model)
        idx_t = torch.from_numpy(idx_arr).to(dev)

    fork_devices = [dev] if (dev.type == "cuda" and torch.cuda.is_available()) else []
    outs = []
    model.train()  # activates dropout only; requires_grad remains False
    try:
        with torch.random.fork_rng(devices=fork_devices):
            if seed is not None:
                seed_int = int(seed)
                torch.manual_seed(seed_int)
                if dev.type == "cuda" and torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed_int)
            for _ in range(mc_samples):
                if use_mb:
                    parts = []
                    for start in range(0, len(idx_arr), bs):
                        chunk = idx_arr[start : start + bs]
                        batch = graph_index.extract_2hop_batch(chunk, device=dev)
                        with amp_autocast(dev, use_amp=use_amp):
                            chunk_logits, _ = model.forward_subgraph(**batch)
                        parts.append(torch.sigmoid(chunk_logits.float() / t_scale).cpu().numpy())
                    outs.append(np.concatenate(parts, axis=0))
                else:
                    with amp_autocast(dev, use_amp=use_amp):
                        logits, _ = model.forward_subgraph(
                            g["x"], g["node_type"], g["edge_src"], g["edge_dst"],
                            g["edge_rel"], g["edge_anc"], g["edge_sign"], g["edge_beta"],
                            split_edges=split_edges,
                        )
                    outs.append(torch.sigmoid(logits[idx_t].float() / t_scale).cpu().numpy())
    finally:
        model.eval()
    return np.stack(outs, axis=0)


@torch.no_grad()
def exact_counterfactual_logit_shifts(
    model: SignedHGTScorer,
    ego_cache: EgoSubgraphCache,
    dst_nodes: Sequence[int],
    extra_edges: Optional[List[Optional[Tuple[int, int, int, float, float]]]] = None,
    skip_edges: Optional[List[Optional[Tuple[int, int, int]]]] = None,
    device: torch.device = torch.device("cpu"),
    batch_size: int = 512,
    max_h1: Optional[int] = None,
    max_h2: Optional[int] = None,
    use_amp: bool = True,
) -> np.ndarray:
    """Compute exact full-graph delta_eta = eta(G_t + edit) - eta(G_t) without neighbor capping."""
    model.eval()
    n = len(dst_nodes)
    if n == 0:
        return np.zeros(0, dtype=np.float32)

    cache = ego_cache
    while isinstance(getattr(cache, "_base", None), EgoSubgraphCache):
        cache = cache._base

    target_device = torch.device(device)
    dst_arr = np.asarray(dst_nodes, dtype=np.int64)

    # Identify active edits (items with neither extra_edge nor skip_edge have exact shift 0.0)
    active_idx = [
        i for i in range(n)
        if (extra_edges is not None and extra_edges[i] is not None)
        or (skip_edges is not None and skip_edges[i] is not None)
    ]
    if not active_idx:
        return np.zeros(n, dtype=np.float32)

    if isinstance(model, EnsembleBaseScorer):
        scales_np = (
            model.member_logit_scales.detach().cpu().numpy().ravel()
            if model.member_logit_scales is not None
            else np.ones(len(model.members), dtype=np.float64)
        )
        if model.member_weights is not None:
            w_np = model.member_weights.detach().cpu().numpy().ravel()
        else:
            w_np = np.full(len(model.members), 1.0 / float(len(model.members)), dtype=np.float64)
        out_acc = np.zeros(n, dtype=np.float64)
        for m, w_i, s_i in zip(model.members, w_np, scales_np):
            eff_w = float(w_i) * float(s_i)
            if eff_w <= 0.0:
                continue
            d_i = exact_counterfactual_logit_shifts(
                m, ego_cache, dst_nodes,
                extra_edges=extra_edges, skip_edges=skip_edges,
                device=device, batch_size=batch_size,
                max_h1=max_h1, max_h2=max_h2, use_amp=use_amp,
            )
            out_acc += eff_w * d_i.astype(np.float64)
        return out_acc.astype(np.float32)

    if isinstance(
        model,
        (ChannelDecoupledSignedHGT, SIGNMultiHopScorer, GBDTSIGNScorer, SmoothLinearSIGNScorer, StructuralGBDTScorer),
    ) and max_h1 is None and max_h2 is None:
        causal_set = set(model.causal_rel_types)
        causal_indices: List[int] = []
        struct_indices: List[int] = []
        for i in active_idx:
            ex = extra_edges[i] if extra_edges is not None else None
            sk = skip_edges[i] if skip_edges is not None else None
            ex_is_struct = ex is not None and int(ex[1]) not in causal_set
            sk_is_struct = sk is not None and int(sk[1]) not in causal_set
            if ex_is_struct or sk_is_struct:
                struct_indices.append(i)
            else:
                causal_indices.append(i)

        if causal_indices and not struct_indices:
            if isinstance(model, StructuralGBDTScorer) and (
                float(getattr(model, "causal_residual_cap", 0.0)) <= 0.0
                or float(model.causal_gamma.item()) == 0.0
            ):
                return np.zeros(n, dtype=np.float32)
            deltas_np = np.zeros(n, dtype=np.float32)
            entry = cache.get_struct_cache_entry(model, target_device)
            if entry is None:
                g = build_full_graph_tensors(cache.node_features, cache.node_type, cache.edges, target_device)
                with amp_autocast(target_device, use_amp=use_amp):
                    h0, h_struct = model.compute_full_structural_cache(
                        g["x"], g["node_type"], g["edge_src"], g["edge_dst"],
                        g["edge_rel"], g["edge_anc"], g["edge_sign"], g["edge_beta"],
                    )
                entry = cache.set_struct_cache_entry(
                    model, target_device, model.causal_rel_types, h0.float(), h_struct.float(), g["node_type"]
                )
            h0 = entry["h0"]
            h_struct = entry["h_struct"]
            node_type_t = entry["node_type"]
            total_causal = cache.count_edges_for_rels(model.causal_rel_types)

            for start in range(0, len(causal_indices), batch_size):
                chunk_idx = causal_indices[start : start + batch_size]
                chunk_dst = [int(dst_arr[i]) for i in chunk_idx]
                ex_chunk = [extra_edges[i] for i in chunk_idx] if extra_edges is not None else None
                sk_chunk = [skip_edges[i] for i in chunk_idx] if skip_edges is not None else None
                dst_t = torch.tensor(chunk_dst, dtype=torch.long, device=target_device)

                base_c, _ = cache.extract_causal_1hop_tensors(
                    chunk_dst, model.causal_rel_types, device=target_device
                )
                base_has_causal = torch.full(
                    (len(chunk_dst),), total_causal > 0, dtype=torch.bool, device=target_device
                )
                with amp_autocast(target_device, use_amp=use_amp):
                    base_logits = model.forward_causal_from_struct_cache(
                        h0, h_struct, node_type_t, dst_t,
                        base_c["c_src_global"], base_c["c_dst_local"],
                        base_c["c_rel"], base_c["c_anc"], base_c["c_sign"], base_c["c_beta"],
                        graph_has_causal=base_has_causal,
                    )

                pert_c, net_delta = cache.extract_causal_1hop_tensors(
                    chunk_dst, model.causal_rel_types,
                    extra_edges=ex_chunk, skip_edges=sk_chunk, device=target_device,
                )
                pert_has_causal = torch.from_numpy((total_causal + net_delta) > 0).to(target_device)
                with amp_autocast(target_device, use_amp=use_amp):
                    pert_logits = model.forward_causal_from_struct_cache(
                        h0, h_struct, node_type_t, dst_t,
                        pert_c["c_src_global"], pert_c["c_dst_local"],
                        pert_c["c_rel"], pert_c["c_anc"], pert_c["c_sign"], pert_c["c_beta"],
                        graph_has_causal=pert_has_causal,
                    )

                chunk_deltas = (pert_logits.float() - base_logits.float()).cpu().numpy()
                for local_i, orig_i in enumerate(chunk_idx):
                    deltas_np[orig_i] = chunk_deltas[local_i]
            return deltas_np

    active_arr = np.asarray(active_idx, dtype=np.int64)
    active_dst = dst_arr[active_arr]

    # Cache unperturbed base_logits once per unique active dst_node on device
    uniq_dst, inv_idx = np.unique(active_dst, return_inverse=True)
    base_logits_uniq = torch.empty(len(uniq_dst), dtype=torch.float32, device=target_device)
    for start in range(0, len(uniq_dst), batch_size):
        end = min(start + batch_size, len(uniq_dst))
        base_batch = cache.extract_local_2hop_tensors(
            uniq_dst[start:end], device=target_device, max_h1=max_h1, max_h2=max_h2
        )
        with amp_autocast(target_device, use_amp=use_amp):
            bl, _ = model.forward_subgraph(**base_batch)
        base_logits_uniq[start:end] = bl.float()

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

        pert_batch = cache.extract_local_2hop_tensors(
            chunk_dst,
            extra_edges=ex_chunk,
            skip_edges=sk_chunk,
            device=target_device,
            max_h1=max_h1,
            max_h2=max_h2,
        )
        with amp_autocast(target_device, use_amp=use_amp):
            pert_logits, _ = model.forward_subgraph(**pert_batch)
        deltas_t[active_idx_t[start:end]] = pert_logits.float() - base_logits_active[start:end]

    return deltas_t.cpu().numpy()
