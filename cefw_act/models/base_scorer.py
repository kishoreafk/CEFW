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
from cefw_act.data.synthetic_oracle import EdgeArray, REL_GENE_DISEASE, REL_GENE_TISSUE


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
        direct_bal = torch.zeros(N, ek_dim, device=x.device, dtype=x.dtype)
        if edge_src.numel() > 0:
            ek = edge_rel * self.num_ancestries + edge_anc
            contrib = torch.zeros(edge_src.shape[0], ek_dim, device=x.device, dtype=x.dtype)
            contrib.scatter_(1, ek.unsqueeze(-1), (edge_sign * edge_beta).unsqueeze(-1))
            direct_bal.index_add_(0, edge_dst, contrib)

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
        direct_bal = torch.zeros(N, ek_dim, device=x.device, dtype=x.dtype)
        if c_src.numel() > 0:
            ek = c_rel * self.num_ancestries + c_anc
            contrib = torch.zeros(c_src.shape[0], ek_dim, device=x.device, dtype=x.dtype)
            contrib.scatter_(1, ek.unsqueeze(-1), (c_sign * c_beta).unsqueeze(-1))
            direct_bal.index_add_(0, c_dst, contrib)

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
