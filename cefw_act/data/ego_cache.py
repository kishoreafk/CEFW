"""Fast k=2-hop ego-subgraph cache and incremental edge perturbation helpers.

Maintains GPU-resident (or CPU) compressed sparse row (CSR) incoming adjacency
tensors with copy-on-write `clone()` delta overlays, vectorized 2-hop subgraph
extraction, and batched 2-hop ego summary computation with G_0 masked-summary
caching.
"""

from __future__ import annotations

from collections import deque
import weakref
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

from cefw_act.data.synthetic_oracle import EdgeArray, NODE_TISSUE


def _to_device_async(arr: np.ndarray, device: torch.device) -> torch.Tensor:
    """Transfer a small numpy array to `device`, using pinned memory on CUDA."""
    t = torch.from_numpy(np.ascontiguousarray(arr))
    if device.type == "cuda":
        return t.pin_memory().to(device, non_blocking=True)
    return t.to(device)


class _BaseCSRGraph:
    """Immutable base G_0 graph snapshot shared across copy-on-write clones.

    Stores:
      - Node features `x_t` [N, feat_dim] and `nt_t` [N] on `device`.
      - H1-sorted incoming CSR (`h1_*`): all incoming edges per destination node,
        pre-sorted by `(not is_causal, -abs(beta), orig_idx)` when
        `causal_rel_types` is set, else `(-abs(beta), orig_idx)`.
      - H2-sorted incoming CSR (`h2_*`): top-`max_h2` incoming edges per node,
        pre-sorted by `(-abs(beta), orig_idx)` (matches 2-hop extraction).
      - Original-insertion-order 2-hop summary aggregates (`h2_orig_val`,
        `h2_orig_cnt`, `in_deg_np`) using each node's first `max_h2` incoming
        edges in original insertion order (matches `_compute_node_summary`).
      - CPU outgoing CSR (`out_ptr_np`, `out_dst_np`) for fast 2-hop invalidation
        BFS without host-device synchronization.
    """

    def __init__(
        self,
        num_nodes: int,
        node_features: np.ndarray,
        node_type: np.ndarray,
        node_ancestry: np.ndarray,
        edges: EdgeArray,
        num_rel_types: int,
        max_h1: int,
        max_h2: int,
        causal_rel_types: Optional[set],
        device: torch.device,
    ):
        self.num_nodes = int(num_nodes)
        self.node_features = np.ascontiguousarray(node_features, dtype=np.float32)
        self.node_type = np.ascontiguousarray(node_type, dtype=np.int64)
        self.node_ancestry = np.ascontiguousarray(node_ancestry, dtype=np.int64)
        self.num_rel_types = int(num_rel_types)
        self.max_h1 = int(max_h1)
        self.max_h2 = int(max_h2)
        self.causal_rel_types = set(causal_rel_types) if causal_rel_types is not None else None
        self.edges = edges.subset(np.arange(len(edges)))
        self.device = torch.device(device)

        num_edges = len(self.edges)
        src = np.ascontiguousarray(self.edges.src, dtype=np.int64)
        dst = np.ascontiguousarray(self.edges.dst, dtype=np.int64)
        rel = np.ascontiguousarray(self.edges.rel_type, dtype=np.int64)
        anc = np.ascontiguousarray(self.edges.ancestry, dtype=np.int64)
        sign = np.ascontiguousarray(self.edges.sign, dtype=np.float32)
        beta = np.ascontiguousarray(self.edges.beta, dtype=np.float32)

        if self.causal_rel_types is not None:
            causal_mask = np.isin(rel, list(self.causal_rel_types))
        else:
            causal_mask = np.ones(num_edges, dtype=bool)

        # --- Outgoing CSR on CPU (for 2-hop cache invalidation BFS) ---
        out_deg = np.bincount(src, minlength=self.num_nodes).astype(np.int64) if num_edges > 0 else np.zeros(self.num_nodes, dtype=np.int64)
        self.out_ptr_np = np.zeros(self.num_nodes + 1, dtype=np.int64)
        np.cumsum(out_deg, out=self.out_ptr_np[1:])
        if num_edges > 0:
            out_order = np.argsort(src, kind="mergesort")
            self.out_dst_np = dst[out_order].copy()
        else:
            self.out_dst_np = np.zeros(0, dtype=np.int64)

        # --- Incoming degree & original-order 2-hop summary aggregates ---
        in_deg = np.bincount(dst, minlength=self.num_nodes).astype(np.int64) if num_edges > 0 else np.zeros(self.num_nodes, dtype=np.int64)
        self.in_deg_np = in_deg
        h1_ptr_np = np.zeros(self.num_nodes + 1, dtype=np.int64)
        np.cumsum(in_deg, out=h1_ptr_np[1:])

        h2_orig_val_np = np.zeros(self.num_nodes, dtype=np.float32)
        h2_orig_cnt_np = np.zeros(self.num_nodes, dtype=np.float32)
        max_dup_mult = 1

        if num_edges > 0:
            # Stable sort by dst preserves original insertion order within each dst bucket
            orig_by_dst = np.argsort(dst, kind="mergesort")
            dst_orig = dst[orig_by_dst]
            rel_orig = rel[orig_by_dst]
            sign_orig = sign[orig_by_dst]
            beta_orig = beta[orig_by_dst]
            causal_orig = causal_mask[orig_by_dst]

            # Position within each dst bucket in original insertion order
            pos_in_dst = np.arange(num_edges, dtype=np.int64) - np.repeat(h1_ptr_np[:-1], in_deg)
            keep_h2_orig = (pos_in_dst < self.max_h2) & causal_orig
            if np.any(keep_h2_orig):
                np.add.at(h2_orig_val_np, dst_orig[keep_h2_orig], (sign_orig[keep_h2_orig] * beta_orig[keep_h2_orig] * 0.25).astype(np.float32))
                np.add.at(h2_orig_cnt_np, dst_orig[keep_h2_orig], 1.0)

            # Compute exact max multiplicity of any (dst, src, rel, anc) key for skip_edge slack
            keys = np.stack([dst, src, rel, anc], axis=1)
            _, counts = np.unique(keys, axis=0, return_counts=True)
            max_dup_mult = int(counts.max()) if len(counts) > 0 else 1

            # --- H1-sorted incoming CSR: (dst, not is_causal, -abs(beta), orig_idx) ---
            # np.lexsort sorts by the LAST key first; tie-breaking is stable on index order.
            abs_beta = np.abs(beta).astype(np.float64)
            orig_idx = np.arange(num_edges, dtype=np.int64)
            if self.causal_rel_types is not None:
                non_causal = (~causal_mask).astype(np.int64)
                h1_order = np.lexsort((orig_idx, -abs_beta, non_causal, dst))
            else:
                h1_order = np.lexsort((orig_idx, -abs_beta, dst))

            h1_src_np = src[h1_order]
            h1_rel_np = rel[h1_order]
            h1_anc_np = anc[h1_order]
            h1_sign_np = sign[h1_order]
            h1_beta_np = beta[h1_order]
            h1_is_causal_np = causal_mask[h1_order]

            # --- H2-sorted incoming CSR (top max_h2 per node by (-abs(beta), orig_idx)) ---
            if self.causal_rel_types is None:
                h2_order_full = h1_order
            else:
                h2_order_full = np.lexsort((orig_idx, -abs_beta, dst))

            keep_h2 = pos_in_dst < self.max_h2
            h2_order = h2_order_full[keep_h2]
            h2_deg = np.minimum(in_deg, self.max_h2)
            h2_ptr_np = np.zeros(self.num_nodes + 1, dtype=np.int64)
            np.cumsum(h2_deg, out=h2_ptr_np[1:])

            h2_src_np = src[h2_order]
            h2_rel_np = rel[h2_order]
            h2_anc_np = anc[h2_order]
            h2_sign_np = sign[h2_order]
            h2_beta_np = beta[h2_order]
        else:
            h1_src_np = np.zeros(0, dtype=np.int64)
            h1_rel_np = np.zeros(0, dtype=np.int64)
            h1_anc_np = np.zeros(0, dtype=np.int64)
            h1_sign_np = np.zeros(0, dtype=np.float32)
            h1_beta_np = np.zeros(0, dtype=np.float32)
            h1_is_causal_np = np.zeros(0, dtype=bool)

            h2_ptr_np = np.zeros(self.num_nodes + 1, dtype=np.int64)
            h2_src_np = np.zeros(0, dtype=np.int64)
            h2_rel_np = np.zeros(0, dtype=np.int64)
            h2_anc_np = np.zeros(0, dtype=np.int64)
            h2_sign_np = np.zeros(0, dtype=np.float32)
            h2_beta_np = np.zeros(0, dtype=np.float32)

        self.max_dup_mult = max_dup_mult
        self.num_h1_edges = int(len(h1_src_np))
        self.num_h2_edges = int(len(h2_src_np))

        # Keep CPU copies of h2_ptr and h2 arrays for fast incremental delta h2 overrides
        self.h2_ptr_np = h2_ptr_np
        self.h2_src_np = h2_src_np
        self.h2_rel_np = h2_rel_np
        self.h2_anc_np = h2_anc_np
        self.h2_sign_np = h2_sign_np
        self.h2_beta_np = h2_beta_np
        self.h2_orig_val_np = h2_orig_val_np
        self.h2_orig_cnt_np = h2_orig_cnt_np

        # Allocate device-resident tensors
        d = self.device
        self.x_t = torch.from_numpy(self.node_features).to(d)
        self.nt_t = torch.from_numpy(self.node_type).to(d)

        self.h1_ptr = torch.from_numpy(h1_ptr_np).to(d)
        self.h1_deg = self.h1_ptr[1:] - self.h1_ptr[:-1]
        self.h1_src = torch.from_numpy(h1_src_np).to(d)
        self.h1_rel = torch.from_numpy(h1_rel_np).to(d)
        self.h1_anc = torch.from_numpy(h1_anc_np).to(d)
        self.h1_sign = torch.from_numpy(h1_sign_np).to(d)
        self.h1_beta = torch.from_numpy(h1_beta_np).to(d)
        self.h1_is_causal = torch.from_numpy(h1_is_causal_np).to(d)

        self.h2_ptr = torch.from_numpy(h2_ptr_np).to(d)
        self.h2_deg = self.h2_ptr[1:] - self.h2_ptr[:-1]
        self.h2_src = torch.from_numpy(h2_src_np).to(d)
        self.h2_rel = torch.from_numpy(h2_rel_np).to(d)
        self.h2_anc = torch.from_numpy(h2_anc_np).to(d)
        self.h2_sign = torch.from_numpy(h2_sign_np).to(d)
        self.h2_beta = torch.from_numpy(h2_beta_np).to(d)

        self.h2_orig_val = torch.from_numpy(h2_orig_val_np).to(d)
        self.h2_orig_cnt = torch.from_numpy(h2_orig_cnt_np).to(d)

    def to(self, device: torch.device) -> None:
        device = torch.device(device)
        if device == self.device:
            return
        self.device = device
        self.x_t = self.x_t.to(device)
        self.nt_t = self.nt_t.to(device)
        self.h1_ptr = self.h1_ptr.to(device)
        self.h1_deg = self.h1_deg.to(device)
        self.h1_src = self.h1_src.to(device)
        self.h1_rel = self.h1_rel.to(device)
        self.h1_anc = self.h1_anc.to(device)
        self.h1_sign = self.h1_sign.to(device)
        self.h1_beta = self.h1_beta.to(device)
        self.h1_is_causal = self.h1_is_causal.to(device)
        self.h2_ptr = self.h2_ptr.to(device)
        self.h2_deg = self.h2_deg.to(device)
        self.h2_src = self.h2_src.to(device)
        self.h2_rel = self.h2_rel.to(device)
        self.h2_anc = self.h2_anc.to(device)
        self.h2_sign = self.h2_sign.to(device)
        self.h2_beta = self.h2_beta.to(device)
        self.h2_orig_val = self.h2_orig_val.to(device)
        self.h2_orig_cnt = self.h2_orig_cnt.to(device)


class EgoSubgraphCache:
    """Maintains GPU/CPU CSR incoming adjacency and cached 2-hop ego descriptors for G_t."""

    def __init__(
        self,
        num_nodes: int,
        node_features: np.ndarray,
        node_type: np.ndarray,
        node_ancestry: np.ndarray,
        edges: EdgeArray,
        num_rel_types: int = 3,
        max_neighbors_hop1: int = 32,
        max_neighbors_hop2: int = 16,
        causal_rel_types: Optional[Sequence[int]] = None,
        summary_mask_feat_cols: Optional[Sequence[int]] = None,
    ):
        self.num_nodes = num_nodes
        self.node_features = node_features.astype(np.float32)
        self.node_type = node_type.astype(np.int64)
        self.node_ancestry = node_ancestry.astype(np.int64)
        self.num_rel_types = num_rel_types
        self.max_h1 = max_neighbors_hop1
        self.max_h2 = max_neighbors_hop2
        self.causal_rel_types = set(int(r) for r in causal_rel_types) if causal_rel_types is not None else None

        # Incoming adjacency: dst -> list of (src, rel_type, ancestry, sign, beta)
        self.in_adj: List[List[Tuple[int, int, int, float, float]]] = [[] for _ in range(num_nodes)]
        # Outgoing adjacency (used ONLY for 2-hop cache invalidation traversal)
        self.out_adj: List[List[int]] = [[] for _ in range(num_nodes)]
        self.edges = edges.subset(np.arange(len(edges)))
        self._edge_counts_by_rel: Dict[int, int] = {}
        for s, d, r, a, sg, bt in zip(
            edges.src, edges.dst, edges.rel_type, edges.ancestry, edges.sign, edges.beta
        ):
            si, di, ri = int(s), int(d), int(r)
            self.in_adj[di].append((si, ri, int(a), float(sg), float(bt)))
            self.out_adj[si].append(di)
            self._edge_counts_by_rel[ri] = self._edge_counts_by_rel.get(ri, 0) + 1

        # Compact ego summary cache: node_id -> np.ndarray [ego_feat_dim]
        self._summary_cache: Dict[int, np.ndarray] = {}
        # Raw ego feature dimension: node_feat + per-rel-anc signed stats + weighted 1-hop neighbor feat mean + conflict/deg/tissue stats
        self.feat_dim = self.node_features.shape[1]
        self.rel_stat_dim = self.num_rel_types * 2 * 5  # count, pos_beta, neg_beta, net_beta, conflict_idx
        self.ego_dim = self.feat_dim + self.rel_stat_dim + self.feat_dim + 8

    def total_edge_count(self) -> int:
        return sum(self._edge_counts_by_rel.values())

    def count_edges_for_rels(self, rel_types: Iterable[int]) -> int:
        return sum(self._edge_counts_by_rel.get(int(r), 0) for r in rel_types)

    def get_struct_cache_entry(self, model: object, device: torch.device) -> Optional[dict]:
        key = (id(model), str(device))
        entry = self._struct_embed_cache.get(key)
        if entry is None:
            return None
        if entry["model_ref"]() is not model:
            self._struct_embed_cache.pop(key, None)
            return None
        return entry

    def set_struct_cache_entry(
        self,
        model: object,
        device: torch.device,
        causal_rel_types: Iterable[int],
        h0: torch.Tensor,
        h_struct: torch.Tensor,
        node_type: torch.Tensor,
    ) -> dict:
        key = (id(model), str(device))
        entry = {
            "model_ref": weakref.ref(model),
            "causal_rel_types": frozenset(int(r) for r in causal_rel_types),
            "h0": h0,
            "h_struct": h_struct,
            "node_type": node_type,
        }
        self._struct_embed_cache[key] = entry
        return entry

        if summary_mask_feat_cols is not None:
            raw_mask_cols = sorted(set(int(c) for c in summary_mask_feat_cols))
            for c in raw_mask_cols:
                if c < 0 or c >= self.feat_dim:
                    raise ValueError(
                        f"summary_mask_feat_cols index {c} out of bounds for feat_dim={self.feat_dim}"
                    )
            self.summary_mask_feat_cols: Tuple[int, ...] = tuple(raw_mask_cols)
        else:
            self.summary_mask_feat_cols = ()

        offset_nbr = self.feat_dim + self.rel_stat_dim
        self.summary_mask_cols: Tuple[int, ...] = tuple(
            list(self.summary_mask_feat_cols)
            + [offset_nbr + c for c in self.summary_mask_feat_cols]
        )
        self._summary_mask_idx = np.array(self.summary_mask_cols, dtype=np.int64)

    def add_edges(self, new_edges: EdgeArray) -> List[int]:
        """Incrementally insert revealed edges into copy-on-write delta overlays and invalidate affected <=2-hop nodes."""
        if len(new_edges) == 0:
            return []

        self._delta_edge_arrays.append(new_edges.subset(np.arange(len(new_edges))))
        self._num_delta_edges += len(new_edges)

        # Copy-on-write init for original-order 2-hop summary aggregates
        if self._cow_in_deg_np is None:
            self._cow_in_deg_np = self._base.in_deg_np.copy()
            self._cow_h2_orig_val_np = self._base.h2_orig_val_np.copy()
            self._cow_h2_orig_cnt_np = self._base.h2_orig_cnt_np.copy()

        seeds = set()
        added_rels = set()
        for s, d, r, a, sg, bt in zip(
            new_edges.src,
            new_edges.dst,
            new_edges.rel_type,
            new_edges.ancestry,
            new_edges.sign,
            new_edges.beta,
        ):
            si, di, ri = int(s), int(d), int(r)
            self.in_adj[di].append((si, ri, int(a), float(sg), float(bt)))
            self.out_adj[si].append(di)
            self._edge_counts_by_rel[ri] = self._edge_counts_by_rel.get(ri, 0) + 1
            added_rels.add(ri)
            seeds.add(di)
            seeds.add(si)

        # Invalidate cached full-graph structural embeddings only if any added edge is non-causal
        if self._struct_embed_cache:
            stale_keys = [
                k for k, entry in self._struct_embed_cache.items()
                if not added_rels.issubset(entry["causal_rel_types"])
            ]
            for k in stale_keys:
                del self._struct_embed_cache[k]

        # BFS forward up to 2 hops from endpoints to invalidate stale summaries
        affected = set(seeds)
        q = deque((n, 0) for n in seeds)
        while q:
            u, dist = q.popleft()
            if dist >= 2:
                continue
            start = int(out_ptr[u])
            end = int(out_ptr[u + 1])
            for j in range(start, end):
                v = int(out_dst[j])
                if v not in affected:
                    affected.add(v)
                    q.append((v, dist + 1))
            if u in self._delta_out_adj:
                for v in self._delta_out_adj[u]:
                    if v not in affected:
                        affected.add(v)
                        q.append((v, dist + 1))

        for n in affected:
            self._summary_cache.pop(n, None)
        if self._masked_summary_cache:
            stale_keys = [k for k in self._masked_summary_cache if k[0] in affected]
            for k in stale_keys:
                del self._masked_summary_cache[k]
        return sorted(affected)

    def _gather_capped_h1(
        self,
        centers_t: torch.Tensor,
        extra_edges: Optional[List[Optional[Tuple[int, int, int, float, float]]]] = None,
        skip_edges: Optional[List[Optional[Tuple[int, int, int]]]] = None,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Gather and cap 1-hop incoming edges for `centers_t` [B] on `self.device`.

        Returns padded `[B, M]` tensors (M <= max_h1):
          (valid, src, rel, anc, sign, beta, is_causal)
        """
        device = self.device
        B = int(centers_t.shape[0])
        b = self._base

        has_skip_arg = skip_edges is not None
        has_extra_arg = extra_edges is not None
        has_delta = self._num_delta_edges > 0

        # Number of base H1 slots needed per center:
        # Without skip_edges, base is already H1-sorted so top max_h1 suffices.
        # With skip_edges, max_h1 + max_dup_mult guarantees all surviving top max_h1 base edges are included.
        if b.num_h1_edges > 0:
            K_base = self.max_h1 + (b.max_dup_mult if has_skip_arg else 0)
            offsets = torch.arange(K_base, dtype=torch.long, device=device)
            b_start = b.h1_ptr[centers_t]  # [B]
            b_deg = b.h1_deg[centers_t]    # [B]
            valid = offsets.unsqueeze(0) < b_deg.unsqueeze(1)  # [B, K_base]
            idx = (b_start.unsqueeze(1) + offsets.unsqueeze(0)).clamp(max=b.num_h1_edges - 1)
            src = b.h1_src[idx]
            rel = b.h1_rel[idx]
            anc = b.h1_anc[idx]
            sign = b.h1_sign[idx]
            beta = b.h1_beta[idx]
            is_causal = b.h1_is_causal[idx]
        else:
            valid = torch.zeros((B, 0), dtype=torch.bool, device=device)
            src = torch.zeros((B, 0), dtype=torch.long, device=device)
            rel = torch.zeros((B, 0), dtype=torch.long, device=device)
            anc = torch.zeros((B, 0), dtype=torch.long, device=device)
            sign = torch.zeros((B, 0), dtype=torch.float32, device=device)
            beta = torch.zeros((B, 0), dtype=torch.float32, device=device)
            is_causal = torch.zeros((B, 0), dtype=torch.bool, device=device)

        # Append delta incoming edges if present
        if has_delta and self._max_delta_deg > 0:
            K_d = self._max_delta_deg
            d_offsets = torch.arange(K_d, dtype=torch.long, device=device)
            d_start = self._delta_ptr[centers_t]
            d_deg = self._delta_deg[centers_t]
            d_valid = d_offsets.unsqueeze(0) < d_deg.unsqueeze(1)
            d_idx = (d_start.unsqueeze(1) + d_offsets.unsqueeze(0)).clamp(max=self._num_delta_edges - 1)
            valid = torch.cat([valid, d_valid], dim=1)
            src = torch.cat([src, self._delta_src[d_idx]], dim=1)
            rel = torch.cat([rel, self._delta_rel[d_idx]], dim=1)
            anc = torch.cat([anc, self._delta_anc[d_idx]], dim=1)
            sign = torch.cat([sign, self._delta_sign[d_idx]], dim=1)
            beta = torch.cat([beta, self._delta_beta[d_idx]], dim=1)
            is_causal = torch.cat([is_causal, self._delta_is_causal[d_idx]], dim=1)

        # Apply skip_edges mask BEFORE adding extra_edges (matches reference L123-127, L268-271)
        if has_skip_arg and valid.shape[1] > 0:
            sk_mask_np = np.zeros(B, dtype=bool)
            sk_s_np = np.zeros(B, dtype=np.int64)
            sk_r_np = np.zeros(B, dtype=np.int64)
            sk_a_np = np.zeros(B, dtype=np.int64)
            any_skip = False
            for i, sk in enumerate(skip_edges):
                if sk is not None:
                    sk_mask_np[i] = True
                    sk_s_np[i] = int(sk[0])
                    sk_r_np[i] = int(sk[1])
                    sk_a_np[i] = int(sk[2])
                    any_skip = True
            if any_skip:
                sk_mask = _to_device_async(sk_mask_np, device).unsqueeze(1)
                sk_s = _to_device_async(sk_s_np, device).unsqueeze(1)
                sk_r = _to_device_async(sk_r_np, device).unsqueeze(1)
                sk_a = _to_device_async(sk_a_np, device).unsqueeze(1)
                matched = sk_mask & (src == sk_s) & (rel == sk_r) & (anc == sk_a)
                valid = valid & (~matched)

        # Append extra_edges if present
        need_sort = has_delta or has_skip_arg
        if has_extra_arg:
            ex_mask_np = np.zeros(B, dtype=bool)
            ex_s_np = np.zeros(B, dtype=np.int64)
            ex_r_np = np.zeros(B, dtype=np.int64)
            ex_a_np = np.zeros(B, dtype=np.int64)
            ex_sg_np = np.zeros(B, dtype=np.float32)
            ex_bt_np = np.zeros(B, dtype=np.float32)
            ex_c_np = np.zeros(B, dtype=bool)
            any_extra = False
            for i, ex in enumerate(extra_edges):
                if ex is not None:
                    ex_mask_np[i] = True
                    ex_s_np[i] = int(ex[0])
                    r_val = int(ex[1])
                    ex_r_np[i] = r_val
                    ex_a_np[i] = int(ex[2])
                    ex_sg_np[i] = float(ex[3])
                    ex_bt_np[i] = float(ex[4])
                    ex_c_np[i] = True if self.causal_rel_types is None else (r_val in self.causal_rel_types)
                    any_extra = True
            if any_extra:
                need_sort = True
                valid = torch.cat([valid, _to_device_async(ex_mask_np, device).unsqueeze(1)], dim=1)
                src = torch.cat([src, _to_device_async(ex_s_np, device).unsqueeze(1)], dim=1)
                rel = torch.cat([rel, _to_device_async(ex_r_np, device).unsqueeze(1)], dim=1)
                anc = torch.cat([anc, _to_device_async(ex_a_np, device).unsqueeze(1)], dim=1)
                sign = torch.cat([sign, _to_device_async(ex_sg_np, device).unsqueeze(1)], dim=1)
                beta = torch.cat([beta, _to_device_async(ex_bt_np, device).unsqueeze(1)], dim=1)
                is_causal = torch.cat([is_causal, _to_device_async(ex_c_np, device).unsqueeze(1)], dim=1)

        K_cur = int(valid.shape[1])
        if K_cur == 0:
            return valid, src, rel, anc, sign, beta, is_causal

        # Sort & cap to max_h1 when delta/skip/extra may have changed order or count > max_h1
        if need_sort and K_cur > self.max_h1:
            # Float64 sort key preserves full float32 precision of abs(beta) with zero collision:
            # causal valid: -abs(beta) in (-1e6, 0]
            # struct valid: 1e9 - abs(beta)
            # invalid:      2e9
            key = -beta.abs().to(torch.float64)
            if self.causal_rel_types is not None:
                key = torch.where(is_causal, key, key + 1e9)
            key = torch.where(valid, key, torch.full_like(key, 2e9))
            order = torch.argsort(key, dim=1, stable=True)[:, : self.max_h1]
            valid = torch.gather(valid, 1, order)
            src = torch.gather(src, 1, order)
            rel = torch.gather(rel, 1, order)
            anc = torch.gather(anc, 1, order)
            sign = torch.gather(sign, 1, order)
            beta = torch.gather(beta, 1, order)
            is_causal = torch.gather(is_causal, 1, order)

        return valid, src, rel, anc, sign, beta, is_causal

    @torch.no_grad()
    def compute_node_summaries_batch(
        self,
        node_ids: Sequence[int],
        extra_edges: Optional[List[Optional[Tuple[int, int, int, float, float]]]] = None,
        skip_edges: Optional[List[Optional[Tuple[int, int, int]]]] = None,
    ) -> np.ndarray:
        """Vectorized batched 2-hop ego descriptor computation for `node_ids` [B]."""
        B = len(node_ids)
        if B == 0:
            return np.zeros((0, self.ego_dim), dtype=np.float32)

        Supports exact hypothetical single-edge addition (`extra_edge`) or
        removal (`skip_edge`) without mutating the underlying graph cache.
        """
        nbrs = self.in_adj[node_id]
        if skip_edge is not None:
            sk_s, sk_r, sk_a = skip_edge
            nbrs = [e for e in nbrs if not (e[0] == sk_s and e[1] == sk_r and e[2] == sk_a)]
        if extra_edge is not None:
            nbrs = list(nbrs) + [extra_edge]
        total_deg = len(nbrs)
        obs_tissue_count = len({s for s, *_ in nbrs if self.node_type[s] == NODE_TISSUE})
        nbrs = self._cap_h1(nbrs)

        out = torch.zeros((B, self.ego_dim), dtype=torch.float32, device=device)
        out[:, : self.feat_dim] = b.x_t[centers_t]

        offset_stats = self.feat_dim
        offset_nbr = offset_stats + self.rel_stat_dim
        offset_glob = offset_nbr + self.feat_dim

        if valid.shape[1] > 0:
            num_slots = self.num_rel_types * 2
            slot = (rel * 2 + anc).clamp(0, num_slots - 1)
            zero_f = torch.zeros_like(beta)
            valid_f = valid.to(torch.float32)
            pos_b = torch.where(valid & (sign >= 0), beta, zero_f)
            neg_b = torch.where(valid & (sign < 0), beta, zero_f)
            signed_b = torch.where(valid, sign * beta, zero_f)

            # When causal_rel_types is enabled, keep global causal balance & neighbor
            # mean strictly un-diluted by unsigned PrimeKG PPI / context edges!
            if self.causal_rel_types is not None and r not in self.causal_rel_types:
                continue
            causal_count += 1
            if sg >= 0:
                pos_total += bt
            else:
                neg_total += bt
            if a == 1:
                sas_net += signed_b
            else:
                eur_net += signed_b
            nbr_acc += signed_b * self.node_features[s]
            nbr_w_sum += abs(bt)

            # 2-hop aggregate signal: uncapped for causal_rel_types; deterministic -abs(beta) ranking otherwise
            h2_nbrs = self.in_adj[s]
            if skip_edge is not None:
                sk_s, sk_r, sk_a = skip_edge
                h2_nbrs = [
                    e for e in h2_nbrs
                    if not (e[0] == sk_s and e[1] == sk_r and e[2] == sk_a)
                ]
            if len(h2_nbrs) > self.max_h2:
                h2_nbrs = h2_nbrs[:self.max_h2]
            for _, r2, _, sg2, bt2 in h2_nbrs:
                if self.causal_rel_types is not None and r2 not in self.causal_rel_types:
                    continue
                h2_signed_sum += sg * sg2 * bt2 * 0.25
                h2_count += 1.0

        # Per-(rel, anc) conflict index = 2*min(pos, neg)/(pos+neg+eps)
        for idx in range(self.num_rel_types * 2):
            base = offset_stats + idx * 5
            p_b = out[base + 1]
            n_b = out[base + 2]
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
        if len(self._summary_mask_idx) > 0:
            out[self._summary_mask_idx] = 0.0
        return out

    def get_ego_summaries(self, node_ids: Sequence[int]) -> np.ndarray:
        """Return cached 2-hop ego summary vectors [N, ego_dim], batch-computing misses."""
        n = len(node_ids)
        if n == 0:
            return np.zeros((0, self.ego_dim), dtype=np.float32)

        nids = [int(nid) for nid in node_ids]
        missing_unique: List[int] = []
        missing_seen = set()
        for ni in nids:
            if ni not in self._summary_cache and ni not in missing_seen:
                missing_seen.add(ni)
                missing_unique.append(ni)

        if missing_unique:
            computed = self.compute_node_summaries_batch(missing_unique)
            for idx, ni in enumerate(missing_unique):
                self._summary_cache[ni] = computed[idx]

        res = np.empty((n, self.ego_dim), dtype=np.float32)
        for i, ni in enumerate(nids):
            res[i] = self._summary_cache[ni]
        return res

    def get_masked_summary(self, dst_node: int, src_node: int, rel_type: int, ancestry: int) -> np.ndarray:
        """Compute (and cache) node summary with one observed edge removed."""
        key = (int(dst_node), int(src_node), int(rel_type), int(ancestry))
        vec = self._masked_summary_cache.get(key)
        if vec is None:
            vec = self._compute_node_summary(key[0], skip_edge=(key[1], key[2], key[3]))
            self._masked_summary_cache[key] = vec
        return vec

    def get_masked_summaries(
        self,
        dst_nodes: Sequence[int],
        src_nodes: Sequence[int],
        rel_types: Sequence[int],
        ancestries: Sequence[int],
    ) -> np.ndarray:
        """Batched cached masked summaries keyed by (dst, src, rel_type, ancestry)."""
        n = len(dst_nodes)
        if n == 0:
            return np.zeros((0, self.ego_dim), dtype=np.float32)

        keys = [
            (int(d), int(s), int(r), int(a))
            for d, s, r, a in zip(dst_nodes, src_nodes, rel_types, ancestries)
        ]
        missing_keys: List[Tuple[int, int, int, int]] = []
        missing_seen = set()
        for k in keys:
            if k not in self._masked_summary_cache and k not in missing_seen:
                missing_seen.add(k)
                missing_keys.append(k)

        if missing_keys:
            m_dsts = [k[0] for k in missing_keys]
            m_skips = [(k[1], k[2], k[3]) for k in missing_keys]
            computed = self.compute_node_summaries_batch(m_dsts, skip_edges=m_skips)
            for idx, k in enumerate(missing_keys):
                self._masked_summary_cache[k] = computed[idx]

        res = np.empty((n, self.ego_dim), dtype=np.float32)
        for i, k in enumerate(keys):
            res[i] = self._masked_summary_cache[k]
        return res

    def get_augmented_summary(
        self, dst_node: int, src_node: int, rel_type: int, ancestry: int, sign: float, beta: float
    ) -> np.ndarray:
        """Compute node summary with one hypothetical edge added."""
        return self._compute_node_summary(
            int(dst_node), extra_edge=(int(src_node), int(rel_type), int(ancestry), float(sign), float(beta))
        )

    def get_augmented_summaries(
        self,
        dst_nodes: Sequence[int],
        src_nodes: Sequence[int],
        rel_types: Sequence[int],
        ancestries: Sequence[int],
        signs: Sequence[float],
        betas: Sequence[float],
    ) -> np.ndarray:
        """Batched node summaries with one hypothetical edge added per query."""
        n = len(dst_nodes)
        if n == 0:
            return np.zeros((0, self.ego_dim), dtype=np.float32)
        extra_list: List[Optional[Tuple[int, int, int, float, float]]] = [
            (int(s), int(r), int(a), float(sg), float(bt))
            for s, r, a, sg, bt in zip(src_nodes, rel_types, ancestries, signs, betas)
        ]
        return self.compute_node_summaries_batch(dst_nodes, extra_edges=extra_list)

    def extract_causal_1hop_tensors(
        self,
        center_nodes: Sequence[int],
        causal_rel_types: Sequence[int],
        extra_edges: Optional[List[Optional[Tuple[int, int, int, float, float]]]] = None,
        skip_edges: Optional[List[Optional[Tuple[int, int, int]]]] = None,
        device: torch.device = torch.device("cpu"),
    ) -> Tuple[dict, np.ndarray]:
        """Extract uncapped 1-hop incoming causal edges for center_nodes without mutating in_adj."""
        causal_set = set(int(r) for r in causal_rel_types)
        c_src_global: List[int] = []
        c_dst_local: List[int] = []
        c_rel: List[int] = []
        c_anc: List[int] = []
        c_sign: List[float] = []
        c_beta: List[float] = []
        net_causal_delta = np.zeros(len(center_nodes), dtype=np.int64)

        for idx, c_node in enumerate(center_nodes):
            c = int(c_node)
            sk = skip_edges[idx] if skip_edges is not None else None
            ex = extra_edges[idx] if extra_edges is not None else None
            removed = 0
            for s, r, a, sg, bt in self.in_adj[c]:
                if r not in causal_set:
                    continue
                if sk is not None and s == sk[0] and r == sk[1] and a == sk[2]:
                    removed += 1
                    continue
                c_src_global.append(s)
                c_dst_local.append(idx)
                c_rel.append(r)
                c_anc.append(a)
                c_sign.append(sg)
                c_beta.append(bt)
            added = 0
            if ex is not None and int(ex[1]) in causal_set:
                added = 1
                c_src_global.append(int(ex[0]))
                c_dst_local.append(idx)
                c_rel.append(int(ex[1]))
                c_anc.append(int(ex[2]))
                c_sign.append(float(ex[3]))
                c_beta.append(float(ex[4]))
            net_causal_delta[idx] = added - removed

        if c_src_global:
            tensors = {
                "c_src_global": torch.tensor(c_src_global, dtype=torch.long, device=device),
                "c_dst_local": torch.tensor(c_dst_local, dtype=torch.long, device=device),
                "c_rel": torch.tensor(c_rel, dtype=torch.long, device=device),
                "c_anc": torch.tensor(c_anc, dtype=torch.long, device=device),
                "c_sign": torch.tensor(c_sign, dtype=torch.float32, device=device),
                "c_beta": torch.tensor(c_beta, dtype=torch.float32, device=device),
            }
        else:
            tensors = {
                "c_src_global": torch.zeros(0, dtype=torch.long, device=device),
                "c_dst_local": torch.zeros(0, dtype=torch.long, device=device),
                "c_rel": torch.zeros(0, dtype=torch.long, device=device),
                "c_anc": torch.zeros(0, dtype=torch.long, device=device),
                "c_sign": torch.zeros(0, dtype=torch.float32, device=device),
                "c_beta": torch.zeros(0, dtype=torch.float32, device=device),
            }
        return tensors, net_causal_delta

    def estimate_local_2hop_edge_count(
        self,
        center_node: int,
        extra_edge: Optional[Tuple[int, int, int, float, float]] = None,
        skip_edge: Optional[Tuple[int, int, int]] = None,
    ) -> int:
        """Estimate uncapped 2-hop incoming edge count for adaptive memory-bounded chunking."""
        c = int(center_node)
        seen = {c}
        total = 0
        for s, r, a, _, _ in self.in_adj[c]:
            if skip_edge is not None and s == skip_edge[0] and r == skip_edge[1] and a == skip_edge[2]:
                continue
            total += 1
            if s not in seen:
                seen.add(s)
                total += len(self.in_adj[s])
        if extra_edge is not None:
            total += 1
            es = int(extra_edge[0])
            if es not in seen:
                seen.add(es)
                total += len(self.in_adj[es])
        return total

    def get_swapped_summary(
        self,
        dst_node: int,
        skip_edge: Tuple[int, int, int],
        extra_edge: Tuple[int, int, int, float, float],
    ) -> np.ndarray:
        """Compute node summary with one edge removed and a replacement edge added."""
        return self._compute_node_summary(dst_node, extra_edge=extra_edge, skip_edge=skip_edge)

    def extract_local_2hop_tensors(
        self,
        center_nodes: Sequence[int],
        extra_edges: Optional[List[Optional[Tuple[int, int, int, float, float]]]] = None,
        skip_edges: Optional[List[Optional[Tuple[int, int, int]]]] = None,
        device: torch.device = torch.device("cpu"),
        cap_neighbors: bool = False,
    ) -> dict:
        """Extract a batched disjoint union of local 2-hop ego-subgraphs on `device`.

        When cap_neighbors=False (default), extracts the full uncapped 2-hop incoming
        neighborhood so a 2-layer SignedHGT forward pass matches full-graph predict_logits
        exactly without neighbor eviction.
        """
        node_x_list: List[np.ndarray] = []
        node_type_list: List[int] = []
        edge_src: List[int] = []
        edge_dst: List[int] = []
        edge_rel: List[int] = []
        edge_anc: List[int] = []
        edge_sign: List[float] = []
        edge_beta: List[float] = []
        center_local_idx: List[int] = []

        for idx, c_node in enumerate(center_nodes):
            c = int(c_node)
            local_map: Dict[int, int] = {}

            def get_local(nid: int) -> int:
                li = local_map.get(nid)
                if li is None:
                    li = len(node_type_list)
                    local_map[nid] = li
                    node_x_list.append(self.node_features[nid])
                    node_type_list.append(int(self.node_type[nid]))
                return li

            c_local = get_local(c)
            center_local_idx.append(c_local)

            # 1-hop incoming neighbors of center c
            h1 = self.in_adj[c]
            sk = skip_edges[idx] if skip_edges is not None else None
            ex = extra_edges[idx] if extra_edges is not None else None
            if sk is not None:
                h1 = [e for e in h1 if not (e[0] == sk[0] and e[1] == sk[1] and e[2] == sk[2])]
            if ex is not None:
                h1 = list(h1) + [ex]
            if cap_neighbors:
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
                    if sk is not None:
                        h2 = [
                            e for e in h2
                            if not (e[0] == sk[0] and e[1] == sk[1] and e[2] == sk[2])
                        ]
                    if len(h2) > self.max_h2:
                        h2 = sorted(h2, key=lambda x: -abs(x[4]))[:self.max_h2]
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
            empty_l = torch.zeros(0, dtype=torch.long, device=target_device)
            empty_f = torch.zeros(0, dtype=torch.float32, device=target_device)
            h2_q = empty_l
            h2_dst = empty_l
            h2_src = empty_l
            h2_rel = empty_l
            h2_anc = empty_l
            h2_sign = empty_f
            h2_beta = empty_f

        # Step 4: Exact per-query local node deduplication via torch.unique + searchsorted
        if h2_src.numel() > 0:
            h2_src_keys = h2_q * N + h2_src
            h2_dst_keys = h2_q * N + h2_dst
            all_node_keys = torch.cat([center_keys, uniq_u1_keys, h2_src_keys], dim=0)
        else:
            all_node_keys = torch.cat([center_keys, uniq_u1_keys], dim=0)

        uniq_node_keys = torch.unique(all_node_keys)
        uniq_global_nids = uniq_node_keys - torch.div(uniq_node_keys, N, rounding_mode="floor") * N

        center_local_idx = torch.searchsorted(uniq_node_keys, center_keys)
        e1_src_local = torch.searchsorted(uniq_node_keys, h1_src_keys)
        e1_dst_local = center_local_idx[h1_q]

        if h2_src.numel() > 0:
            e2_src_local = torch.searchsorted(uniq_node_keys, h2_src_keys)
            e2_dst_local = torch.searchsorted(uniq_node_keys, h2_dst_keys)
            e_src = torch.cat([e1_src_local, e2_src_local], dim=0)
            e_dst = torch.cat([e1_dst_local, e2_dst_local], dim=0)
            e_rel = torch.cat([h1_rel, h2_rel], dim=0)
            e_anc = torch.cat([h1_anc, h2_anc], dim=0)
            e_sign = torch.cat([h1_sign, h2_sign], dim=0)
            e_beta = torch.cat([h1_beta, h2_beta], dim=0)
        else:
            e_src = e1_src_local
            e_dst = e1_dst_local
            e_rel = h1_rel
            e_anc = h1_anc
            e_sign = h1_sign
            e_beta = h1_beta

        return {
            "x": b.x_t[uniq_global_nids],
            "node_type": b.nt_t[uniq_global_nids],
            "edge_src": e_src,
            "edge_dst": e_dst,
            "edge_rel": e_rel,
            "edge_anc": e_anc,
            "edge_sign": e_sign,
            "edge_beta": e_beta,
            "center_idx": center_local_idx,
        }

    def cache_size(self) -> int:
        return len(self._summary_cache)

    def masked_cache_size(self) -> int:
        return len(self._masked_summary_cache)


def compute_leak_mask_cols(
    disease: str,
    core_dim: int,
    feat_dim: int,
    rel_stat_dim: int,
) -> List[int]:
    """Derive ego-summary column indices to mask for world-model inputs.

    Masks static G_0 in-degree `obs_deg` (`core_dim + 4`) and its neighbor mean
    (`feat_dim + rel_stat_dim + core_dim + 4`) on both AD and T2D. On AD, also
    masks `obs_t_counts` (`9`), `node_ancestry` (`core_dim + 3`), and their
    neighbor means.
    """
    nbr_offset = int(feat_dim) + int(rel_stat_dim)
    self_cols = [int(core_dim) + 4]
    if disease.lower() == "ad":
        self_cols.extend([9, int(core_dim) + 3])
    mask_cols = set()
    for c in self_cols:
        mask_cols.add(c)
        mask_cols.add(nbr_offset + c)
    return sorted(mask_cols)
