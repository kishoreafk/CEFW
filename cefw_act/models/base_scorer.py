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

        # Edge-kind (rel_type, ancestry) conditioning vectors + scaling
        self.rel_att_scale = nn.Parameter(torch.ones(self.num_edge_kinds, num_heads))
        self.rel_msg_scale = nn.Parameter(torch.ones(self.num_edge_kinds, hidden_dim))
        self.rel_msg_gate = nn.Embedding(self.num_edge_kinds, hidden_dim)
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
            h1 = self.norm1(h + self.dropout(self.out_proj(torch.zeros_like(h))))
            return self.norm2(h1 + self.dropout(self.ffn(h1)))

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
        signed_base = self.sign_msg_proj(self.rel_msg_gate.weight)[edge_kind]
        src_val = (V[edge_src] * self.rel_msg_scale[edge_kind]) + signed_base
        msg = src_val * edge_sign.unsqueeze(-1)  # [E, D]
        msg = (msg.view(-1, self.num_heads, self.head_dim) * att_w.unsqueeze(-1)).view(-1, self.hidden_dim)
        msg = self.dropout(msg)

        agg = torch.zeros_like(h)
        agg.index_add_(0, edge_dst, msg)
        deg = torch.bincount(edge_dst, minlength=N).to(h.dtype).unsqueeze(-1)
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
        # Direct signed regulatory evidence readout residual (ensures high edge-flip sensitivity)
        self.signed_readout = nn.Linear(num_rel_types * num_ancestries, 1, bias=False)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.num_ancestries = num_ancestries
        self.num_rel_types = num_rel_types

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

        # Direct signed balance per (rel, ancestry) aggregated into dst
        N = x.shape[0]
        ek_dim = self.num_rel_types * self.num_ancestries
        direct_bal = torch.zeros(N * ek_dim, device=x.device, dtype=x.dtype)
        if edge_src.numel() > 0:
            ek = edge_rel * self.num_ancestries + edge_anc
            flat_idx = edge_dst * ek_dim + ek
            direct_bal.index_add_(0, flat_idx, (edge_sign * edge_beta).to(x.dtype))
        direct_bal = direct_bal.view(N, ek_dim)

        if center_idx is not None:
            h0_c = h0[center_idx]
            h2_c = h2[center_idx]
            db_c = direct_bal[center_idx]
        else:
            h0_c, h2_c, db_c = h0, h2, direct_bal

        logits = self.head(torch.cat([h0_c, h2_c], dim=-1)).squeeze(-1) + self.signed_readout(db_c).squeeze(-1)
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
        causal_rel_types: Sequence[int] = (1, 2),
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

        self.signed_readout = nn.Linear(num_rel_types * num_ancestries, 1, bias=False)
        self.conflict_readout = nn.Linear(self.causal_stat_dim, 1)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2 + self.causal_stat_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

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
        deg_c = torch.bincount(c_dst, minlength=num_nodes).to(dtype)
        sas_sum = torch.zeros(num_nodes, dtype=dtype, device=device)
        pos_sum.index_add_(0, c_dst, pos_m)
        neg_sum.index_add_(0, c_dst, neg_m)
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

        # Direct causal signed balance per (rel, ancestry) — zero PrimeKG contamination
        ek_dim = self.num_rel_types * self.num_ancestries
        direct_bal = torch.zeros(N * ek_dim, device=x.device, dtype=x.dtype)
        if c_src.numel() > 0:
            ek = c_rel * self.num_ancestries + c_anc
            flat_idx = c_dst * ek_dim + ek
            direct_bal.index_add_(0, flat_idx, (c_sign * c_beta).to(x.dtype))
        direct_bal = direct_bal.view(N, ek_dim)

        if center_idx is not None:
            h0_c = h0[center_idx]
            hf_c = h_final[center_idx]
            cs_c = causal_stats[center_idx]
            db_c = direct_bal[center_idx]
        else:
            h0_c, hf_c, cs_c, db_c = h0, h_final, causal_stats, direct_bal

        logits = (
            self.head(torch.cat([h0_c, hf_c, cs_c], dim=-1)).squeeze(-1)
            + self.signed_readout(db_c).squeeze(-1)
            + self.conflict_readout(cs_c).squeeze(-1)
        )
        return logits, hf_c

    def freeze(self) -> None:
        self.eval()
        for p in self.parameters():
            p.requires_grad = False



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
    batch_size = _resolve_batch_size(cfg.get("batch_size", DEFAULT_BATCH_SIZE))
    max_full_graph_edges = int(cfg.get("max_full_graph_edges", DEFAULT_MAX_FULL_GRAPH_EDGES))
    force_minibatch = bool(cfg.get("force_minibatch", False))
    use_minibatch = force_minibatch or (len(edges) > max_full_graph_edges)

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.get("lr", 0.003)),
        weight_decay=float(cfg.get("weight_decay", 0.0005)),
    )
    epochs = int(cfg.get("epochs", 40))

    best_loss = float("inf")
    best_state = None
    history = []

    if not use_minibatch:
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

    # Thresholded 2-hop ego-subgraph mini-batching with exact full-batch gradient accumulation
    graph_index = IncomingGraphIndex(node_features, node_type, edges)
    labels_f32 = np.asarray(labels, dtype=np.float32)
    train_genes_arr = np.asarray(train_genes, dtype=np.int64)
    val_genes_arr = np.asarray(val_genes, dtype=np.int64)
    n_train = len(train_genes_arr)

    def _eval_minibatch_logits(node_indices: np.ndarray) -> torch.Tensor:
        chunks = []
        for start in range(0, len(node_indices), batch_size):
            chunk = node_indices[start : start + batch_size]
            batch = graph_index.extract_2hop_batch(chunk, device=device)
            chunk_logits, _ = model.forward_subgraph(**batch)
            chunks.append(chunk_logits)
        if not chunks:
            return torch.zeros(0, dtype=torch.float32, device=device)
        return torch.cat(chunks, dim=0)

    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        train_loss_val = 0.0
        if n_train > 0:
            for start in range(0, n_train, batch_size):
                chunk = train_genes_arr[start : start + batch_size]
                batch = graph_index.extract_2hop_batch(chunk, device=device)
                chunk_logits, _ = model.forward_subgraph(**batch)
                chunk_y = torch.from_numpy(labels_f32[chunk]).to(device)
                chunk_loss = (
                    F.binary_cross_entropy_with_logits(chunk_logits, chunk_y, reduction="sum")
                    / float(n_train)
                )
                chunk_loss.backward()
                train_loss_val += float(chunk_loss.item())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()

        if (ep + 1) % 5 == 0 or ep == epochs - 1:
            model.eval()
            with torch.no_grad():
                val_logits = _eval_minibatch_logits(val_genes_arr)
                val_y = torch.from_numpy(labels_f32[val_genes_arr]).to(device)
                v_loss = float(F.binary_cross_entropy_with_logits(val_logits, val_y).item())
                v_probs = torch.sigmoid(val_logits).cpu().numpy()
                v_acc = float(((v_probs >= 0.5) == labels[val_genes_arr]).mean())
            history.append({"epoch": ep + 1, "train_bce": train_loss_val, "val_bce": v_loss, "val_acc": v_acc})
            if v_loss < best_loss:
                best_loss = v_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.freeze()

    from sklearn.metrics import average_precision_score, roc_auc_score
    with torch.no_grad():
        val_probs = torch.sigmoid(_eval_minibatch_logits(val_genes_arr)).cpu().numpy()
        train_probs = torch.sigmoid(_eval_minibatch_logits(train_genes_arr)).cpu().numpy()
    metrics = {
        "val_bce": round(best_loss, 4),
        "val_auprc": round(float(average_precision_score(labels[val_genes_arr], val_probs)), 4),
        "val_auroc": round(float(roc_auc_score(labels[val_genes_arr], val_probs)), 4),
        "val_acc": round(float(((val_probs >= 0.5) == labels[val_genes_arr]).mean()), 4),
        "train_auroc": round(float(roc_auc_score(labels[train_genes_arr], train_probs)), 4),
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
) -> Tuple[np.ndarray, np.ndarray]:
    """Run frozen base scorer on a graph snapshot and return (logits, hidden_emb) for node_indices."""
    model.eval()
    idx_arr = np.asarray(node_indices, dtype=np.int64)
    if force_minibatch or len(edges) > max_full_graph_edges:
        bs = _resolve_batch_size(batch_size)
        if idx_arr.size == 0:
            hidden_dim = int(model.node_type_emb.embedding_dim)
            return np.zeros(0, dtype=np.float32), np.zeros((0, hidden_dim), dtype=np.float32)
        graph_index = IncomingGraphIndex(node_features, node_type, edges)
        logits_parts = []
        emb_parts = []
        for start in range(0, len(idx_arr), bs):
            chunk = idx_arr[start : start + bs]
            batch = graph_index.extract_2hop_batch(chunk, device=device)
            chunk_logits, chunk_h = model.forward_subgraph(**batch)
            logits_parts.append(chunk_logits.cpu().numpy())
            emb_parts.append(chunk_h.cpu().numpy())
        return np.concatenate(logits_parts, axis=0), np.concatenate(emb_parts, axis=0)

    g, split_edges = _get_cached_full_graph(node_features, node_type, edges, device, model=model)
    logits, h = model.forward_subgraph(
        g["x"], g["node_type"], g["edge_src"], g["edge_dst"],
        g["edge_rel"], g["edge_anc"], g["edge_sign"], g["edge_beta"],
        split_edges=split_edges,
    )
    idx_t = torch.from_numpy(idx_arr).to(device)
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
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_full_graph_edges: int = DEFAULT_MAX_FULL_GRAPH_EDGES,
    force_minibatch: bool = False,
) -> np.ndarray:
    """MC-dropout predictive samples [S, N] for BALD uncertainty baseline (weights stay frozen)."""
    model.train()  # activates dropout only; requires_grad remains False
    try:
        idx_arr = np.asarray(node_indices, dtype=np.int64)
        if force_minibatch or len(edges) > max_full_graph_edges:
            bs = _resolve_batch_size(batch_size)
            n = len(idx_arr)
            outs = np.empty((mc_samples, n), dtype=np.float32)
            if n == 0:
                return outs
            graph_index = IncomingGraphIndex(node_features, node_type, edges)
            for start in range(0, n, bs):
                end = min(start + bs, n)
                batch = graph_index.extract_2hop_batch(idx_arr[start:end], device=device)
                batch_split = (
                    model.split_graph_edges(
                        batch["edge_src"], batch["edge_dst"], batch["edge_rel"],
                        batch["edge_anc"], batch["edge_sign"], batch["edge_beta"],
                    )
                    if hasattr(model, "split_graph_edges")
                    else None
                )
                chunk_samples = []
                for _ in range(mc_samples):
                    logits, _ = model.forward_subgraph(**batch, split_edges=batch_split)
                    chunk_samples.append(torch.sigmoid(logits))
                outs[:, start:end] = torch.stack(chunk_samples, dim=0).cpu().numpy()
            return outs

        g, split_edges = _get_cached_full_graph(node_features, node_type, edges, device, model=model)
        idx_t = torch.from_numpy(idx_arr).to(device)
        outs_list = []
        for _ in range(mc_samples):
            logits, _ = model.forward_subgraph(
                g["x"], g["node_type"], g["edge_src"], g["edge_dst"],
                g["edge_rel"], g["edge_anc"], g["edge_sign"], g["edge_beta"],
                split_edges=split_edges,
            )
            outs_list.append(torch.sigmoid(logits[idx_t]))
        return torch.stack(outs_list, dim=0).cpu().numpy()
    finally:
        model.eval()


@torch.no_grad()
def exact_counterfactual_logit_shifts(
    model: SignedHGTScorer,
    ego_cache: EgoSubgraphCache,
    dst_nodes: Sequence[int],
    extra_edges: Optional[List[Optional[Tuple[int, int, int, float, float]]]] = None,
    skip_edges: Optional[List[Optional[Tuple[int, int, int]]]] = None,
    device: torch.device = torch.device("cpu"),
    batch_size: int = 128,
) -> np.ndarray:
    """Compute exact delta_eta = eta(G_t + edit) - eta(G_t) using local 2-hop ego-subgraphs."""
    model.eval()
    n = len(dst_nodes)
    deltas = np.zeros(n, dtype=np.float32)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        chunk_dst = dst_nodes[start:end]
        sk_chunk = skip_edges[start:end] if skip_edges is not None else None
        ex_chunk = extra_edges[start:end] if extra_edges is not None else None

        base_batch = ego_cache.extract_local_2hop_tensors(chunk_dst, device=device)
        pert_batch = ego_cache.extract_local_2hop_tensors(
            chunk_dst, extra_edges=ex_chunk, skip_edges=sk_chunk, device=device
        )
        base_logits, _ = model.forward_subgraph(**base_batch)
        pert_logits, _ = model.forward_subgraph(**pert_batch)
        deltas[start:end] = (pert_logits - base_logits).cpu().numpy()
    return deltas
