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

_UNSET = object()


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
            # Position within each dst bucket (valid for any primary-by-dst ordering)
            pos_in_dst = np.arange(num_edges, dtype=np.int64) - np.repeat(h1_ptr_np[:-1], in_deg)

            # Compute exact max multiplicity of any (dst, src, rel, anc) key for skip_edge slack
            keys = np.stack([dst, src, rel, anc], axis=1)
            _, counts = np.unique(keys, axis=0, return_counts=True)
            max_dup_mult = int(counts.max()) if len(counts) > 0 else 1

            # --- H1-sorted incoming CSR: (dst, not is_causal, -abs(beta), src, rel, anc, orig_idx) ---
            # np.lexsort sorts by the LAST key first; tie-breaking is deterministic on (src, rel, anc).
            abs_beta = np.abs(beta).astype(np.float64)
            orig_idx = np.arange(num_edges, dtype=np.int64)
            if self.causal_rel_types is not None:
                non_causal = (~causal_mask).astype(np.int64)
                h1_order = np.lexsort((orig_idx, anc, rel, src, -abs_beta, non_causal, dst))
            else:
                h1_order = np.lexsort((orig_idx, anc, rel, src, -abs_beta, dst))

            h1_src_np = src[h1_order]
            h1_rel_np = rel[h1_order]
            h1_anc_np = anc[h1_order]
            h1_sign_np = sign[h1_order]
            h1_beta_np = beta[h1_order]
            h1_is_causal_np = causal_mask[h1_order]

            # --- H2-sorted incoming CSR (top max_h2 per node, causal-prioritized & deterministic) ---
            keep_h2 = pos_in_dst < self.max_h2
            h2_order = h1_order[keep_h2]
            h2_deg = np.minimum(in_deg, self.max_h2)
            h2_ptr_np = np.zeros(self.num_nodes + 1, dtype=np.int64)
            np.cumsum(h2_deg, out=h2_ptr_np[1:])

            h2_src_np = src[h2_order]
            h2_rel_np = rel[h2_order]
            h2_anc_np = anc[h2_order]
            h2_sign_np = sign[h2_order]
            h2_beta_np = beta[h2_order]

            # --- 2-hop summary aggregates: top max_h2 causal edges per node by (-abs(beta), src, rel, anc) ---
            # Since h1_order places causal edges first in that exact order, the causal subset of h2_order
            # is the exact top-max_h2 causal incoming edge set for every node.
            h2_dst_np = dst[h2_order]
            h2_is_causal_np = causal_mask[h2_order]
            if np.any(h2_is_causal_np):
                np.add.at(
                    h2_orig_val_np,
                    h2_dst_np[h2_is_causal_np],
                    (h2_sign_np[h2_is_causal_np] * h2_beta_np[h2_is_causal_np] * 0.25).astype(np.float32),
                )
                np.add.at(h2_orig_cnt_np, h2_dst_np[h2_is_causal_np], 1.0)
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

        # Keep CPU copies of h1/h2 CSR arrays for fast delta overrides and uncapped CPU queries
        self.h1_ptr_np = h1_ptr_np
        self.h1_src_np = h1_src_np
        self.h1_rel_np = h1_rel_np
        self.h1_anc_np = h1_anc_np
        self.h1_sign_np = h1_sign_np
        self.h1_beta_np = h1_beta_np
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
        device: Optional[torch.device] = None,
        _shared_base: Optional[_BaseCSRGraph] = None,
        allow_anc_delta: Optional[bool] = None,
        summary_mask_feat_cols: Optional[Sequence[int]] = None,
    ):
        target_device = torch.device(device) if device is not None else torch.device("cpu")
        if _shared_base is not None:
            self._base = _shared_base
        else:
            causal_set = set(int(r) for r in causal_rel_types) if causal_rel_types is not None else None
            self._base = _BaseCSRGraph(
                num_nodes=num_nodes,
                node_features=node_features,
                node_type=node_type,
                node_ancestry=node_ancestry,
                edges=edges,
                num_rel_types=num_rel_types,
                max_h1=max_neighbors_hop1,
                max_h2=max_neighbors_hop2,
                causal_rel_types=causal_set,
                device=target_device,
            )

        self.num_nodes = self._base.num_nodes
        self.node_features = self._base.node_features
        self.node_type = self._base.node_type
        self.node_ancestry = self._base.node_ancestry
        self.num_rel_types = self._base.num_rel_types
        self.max_h1 = self._base.max_h1
        self.max_h2 = self._base.max_h2
        self.causal_rel_types = self._base.causal_rel_types
        # Strictly determined from initial G_0 edges so anc=1 delta slots stay zero when anc=1 is absent from G_0
        self._allow_anc_delta_override: Optional[bool] = allow_anc_delta
        self.has_observed_anc1 = (
            bool(np.any(self._base.edges.ancestry == 1)) if allow_anc_delta is None else bool(allow_anc_delta)
        )

        # Raw ego feature dimension:
        # node_feat + per-rel-anc signed stats (num_rel_types*2*5) + weighted 1-hop neighbor feat mean + conflict/deg/tissue stats
        self.feat_dim = int(self.node_features.shape[1])
        self.rel_stat_dim = self.num_rel_types * 2 * 5  # count, pos_beta, neg_beta, net_beta, conflict_idx
        self.ego_dim = self.feat_dim + self.rel_stat_dim + self.feat_dim + 8

        # Edge counts by relation and full-graph structural embedding cache for ChannelDecoupledSignedHGT
        self._edge_counts_by_rel: Dict[int, int] = {}
        if len(self._base.edges) > 0:
            u_rels, u_cnts = np.unique(self._base.edges.rel_type, return_counts=True)
            for r_val, c_val in zip(u_rels.tolist(), u_cnts.tolist()):
                self._edge_counts_by_rel[int(r_val)] = int(c_val)
        self._struct_embed_cache: Dict[Tuple[int, str], dict] = {}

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
        self._summary_mask_idx_t: Optional[torch.Tensor] = (
            torch.as_tensor(self._summary_mask_idx, dtype=torch.long, device=self.device)
            if self._summary_mask_idx.size > 0
            else None
        )

        # Summary caches
        self._summary_cache: Dict[int, np.ndarray] = {}
        self._masked_summary_cache: Dict[Tuple[int, int, int, int], np.ndarray] = {}

        # Copy-on-write delta overlay state (empty for G_0)
        self._delta_edge_arrays: List[EdgeArray] = []
        self._num_delta_edges: int = 0
        self._max_delta_deg: int = 0
        self._delta_in_by_dst: Dict[int, List[Tuple[int, int, int, float, float]]] = {}
        self._delta_out_adj: Dict[int, List[int]] = {}

        # Per-instance delta CSR tensors on device (None when _num_delta_edges == 0)
        self._delta_ptr: Optional[torch.Tensor] = None
        self._delta_deg: Optional[torch.Tensor] = None
        self._delta_src: Optional[torch.Tensor] = None
        self._delta_rel: Optional[torch.Tensor] = None
        self._delta_anc: Optional[torch.Tensor] = None
        self._delta_sign: Optional[torch.Tensor] = None
        self._delta_beta: Optional[torch.Tensor] = None
        self._delta_is_causal: Optional[torch.Tensor] = None

        # Copy-on-write H2 original-order summary overrides (None -> use self._base)
        self._cow_in_deg_np: Optional[np.ndarray] = None
        self._cow_h2_orig_val_np: Optional[np.ndarray] = None
        self._cow_h2_orig_cnt_np: Optional[np.ndarray] = None
        self._cow_h2_orig_val: Optional[torch.Tensor] = None
        self._cow_h2_orig_cnt: Optional[torch.Tensor] = None

        # Copy-on-write H2 sorted-by-abs(beta) overrides for dirty nodes (None -> use self._base)
        self._h2_ov_idx: Optional[torch.Tensor] = None
        self._h2_ov_len: Optional[torch.Tensor] = None
        self._h2_ov_src: Optional[torch.Tensor] = None
        self._h2_ov_rel: Optional[torch.Tensor] = None
        self._h2_ov_anc: Optional[torch.Tensor] = None
        self._h2_ov_sign: Optional[torch.Tensor] = None
        self._h2_ov_beta: Optional[torch.Tensor] = None

    @property
    def device(self) -> torch.device:
        return self._base.device

    @property
    def edges(self) -> EdgeArray:
        if not self._delta_edge_arrays:
            return self._base.edges
        cur = self._base.edges
        for ea in self._delta_edge_arrays:
            cur = cur.concat(ea)
        return cur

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

    def to(self, device: torch.device) -> "EgoSubgraphCache":
        """Move base and delta CSR tensors to `device`."""
        device = torch.device(device)
        self._base.to(device)
        if self._delta_ptr is not None:
            self._delta_ptr = self._delta_ptr.to(device)
            self._delta_deg = self._delta_deg.to(device)
            self._delta_src = self._delta_src.to(device)
            self._delta_rel = self._delta_rel.to(device)
            self._delta_anc = self._delta_anc.to(device)
            self._delta_sign = self._delta_sign.to(device)
            self._delta_beta = self._delta_beta.to(device)
            self._delta_is_causal = self._delta_is_causal.to(device)
        if self._cow_h2_orig_val is not None:
            self._cow_h2_orig_val = self._cow_h2_orig_val.to(device)
            self._cow_h2_orig_cnt = self._cow_h2_orig_cnt.to(device)
        if self._h2_ov_idx is not None:
            self._h2_ov_idx = self._h2_ov_idx.to(device)
            self._h2_ov_len = self._h2_ov_len.to(device)
            self._h2_ov_src = self._h2_ov_src.to(device)
            self._h2_ov_rel = self._h2_ov_rel.to(device)
            self._h2_ov_anc = self._h2_ov_anc.to(device)
            self._h2_ov_sign = self._h2_ov_sign.to(device)
            self._h2_ov_beta = self._h2_ov_beta.to(device)
        if self._summary_mask_idx_t is not None:
            self._summary_mask_idx_t = self._summary_mask_idx_t.to(device)
        return self

    def clone(self) -> "EgoSubgraphCache":
        """Create a copy-on-write clone sharing the immutable base CSR buffers."""
        cloned = EgoSubgraphCache(
            num_nodes=self.num_nodes,
            node_features=self.node_features,
            node_type=self.node_type,
            node_ancestry=self.node_ancestry,
            edges=self._base.edges,
            num_rel_types=self.num_rel_types,
            max_neighbors_hop1=self.max_h1,
            max_neighbors_hop2=self.max_h2,
            causal_rel_types=self.causal_rel_types,
            device=self.device,
            _shared_base=self._base,
            allow_anc_delta=self._allow_anc_delta_override,
            summary_mask_feat_cols=self.summary_mask_feat_cols or None,
        )
        cloned.has_observed_anc1 = self.has_observed_anc1
        # Shallow copy of summary cache dict (arrays are never mutated in-place)
        cloned._summary_cache = dict(self._summary_cache)
        cloned._masked_summary_cache = dict(self._masked_summary_cache)
        cloned._edge_counts_by_rel = dict(self._edge_counts_by_rel)

        # If source already has delta overlays, copy them so nested clones stay isolated
        if self._num_delta_edges > 0:
            cloned._delta_edge_arrays = [ea.subset(np.arange(len(ea))) for ea in self._delta_edge_arrays]
            cloned._num_delta_edges = self._num_delta_edges
            cloned._max_delta_deg = self._max_delta_deg
            cloned._delta_in_by_dst = {k: list(v) for k, v in self._delta_in_by_dst.items()}
            cloned._delta_out_adj = {k: list(v) for k, v in self._delta_out_adj.items()}
            cloned._delta_ptr = self._delta_ptr.clone()
            cloned._delta_deg = self._delta_deg.clone()
            cloned._delta_src = self._delta_src.clone()
            cloned._delta_rel = self._delta_rel.clone()
            cloned._delta_anc = self._delta_anc.clone()
            cloned._delta_sign = self._delta_sign.clone()
            cloned._delta_beta = self._delta_beta.clone()
            cloned._delta_is_causal = self._delta_is_causal.clone()
            cloned._cow_in_deg_np = self._cow_in_deg_np.copy()
            cloned._cow_h2_orig_val_np = self._cow_h2_orig_val_np.copy()
            cloned._cow_h2_orig_cnt_np = self._cow_h2_orig_cnt_np.copy()
            cloned._cow_h2_orig_val = self._cow_h2_orig_val.clone()
            cloned._cow_h2_orig_cnt = self._cow_h2_orig_cnt.clone()
            cloned._h2_ov_idx = self._h2_ov_idx.clone()
            cloned._h2_ov_len = self._h2_ov_len.clone()
            cloned._h2_ov_src = self._h2_ov_src.clone()
            cloned._h2_ov_rel = self._h2_ov_rel.clone()
            cloned._h2_ov_anc = self._h2_ov_anc.clone()
            cloned._h2_ov_sign = self._h2_ov_sign.clone()
            cloned._h2_ov_beta = self._h2_ov_beta.clone()
        return cloned

    def _iter_incoming_edges(self, node_id: int) -> Iterable[Tuple[int, int, int, float, float]]:
        """Yield all incoming (src, rel, anc, sign, beta) edges for `node_id` from CSR + delta."""
        b = self._base
        start = int(b.h1_ptr_np[node_id])
        end = int(b.h1_ptr_np[node_id + 1])
        for j in range(start, end):
            yield (
                int(b.h1_src_np[j]),
                int(b.h1_rel_np[j]),
                int(b.h1_anc_np[j]),
                float(b.h1_sign_np[j]),
                float(b.h1_beta_np[j]),
            )
        if node_id in self._delta_in_by_dst:
            yield from self._delta_in_by_dst[node_id]

    def _incoming_degree(self, node_id: int) -> int:
        if self._cow_in_deg_np is not None:
            return int(self._cow_in_deg_np[node_id])
        return int(self._base.in_deg_np[node_id])

    def _rebuild_delta_tensors(self) -> None:
        """Build compact GPU/CPU delta CSR and H2 override tables from `_delta_in_by_dst`."""
        d = self.device
        dirty_dsts = sorted(self._delta_in_by_dst.keys())
        num_dirty = len(dirty_dsts)

        # Build delta incoming CSR (preserving insertion order within each dst)
        delta_ptr_np = np.zeros(self.num_nodes + 1, dtype=np.int64)
        max_d_deg = 0
        for dst_id in dirty_dsts:
            deg = len(self._delta_in_by_dst[dst_id])
            delta_ptr_np[dst_id + 1] = deg
            if deg > max_d_deg:
                max_d_deg = deg
        np.cumsum(delta_ptr_np, out=delta_ptr_np)
        total_d = int(delta_ptr_np[-1])
        self._max_delta_deg = max_d_deg

        d_src = np.empty(total_d, dtype=np.int64)
        d_rel = np.empty(total_d, dtype=np.int64)
        d_anc = np.empty(total_d, dtype=np.int64)
        d_sign = np.empty(total_d, dtype=np.float32)
        d_beta = np.empty(total_d, dtype=np.float32)
        d_causal = np.empty(total_d, dtype=bool)

        # Also build exact top-max_h2 sorted overrides for each dirty node
        ov_idx_np = np.full(self.num_nodes, -1, dtype=np.int64)
        ov_len_np = np.zeros(num_dirty, dtype=np.int64)
        ov_src_np = np.zeros((num_dirty, self.max_h2), dtype=np.int64)
        ov_rel_np = np.zeros((num_dirty, self.max_h2), dtype=np.int64)
        ov_anc_np = np.zeros((num_dirty, self.max_h2), dtype=np.int64)
        ov_sign_np = np.zeros((num_dirty, self.max_h2), dtype=np.float32)
        ov_beta_np = np.zeros((num_dirty, self.max_h2), dtype=np.float32)

        b = self._base
        pos = 0
        for row_i, dst_id in enumerate(dirty_dsts):
            ov_idx_np[dst_id] = row_i
            entries = self._delta_in_by_dst[dst_id]
            for s, r, a, sg, bt in entries:
                d_src[pos] = s
                d_rel[pos] = r
                d_anc[pos] = a
                d_sign[pos] = sg
                d_beta[pos] = bt
                d_causal[pos] = True if self.causal_rel_types is None else (r in self.causal_rel_types)
                pos += 1

            # Merge base top-max_h2 with delta entries for dst_id, sort deterministically
            # with causal_rel_types prioritized before structural edges.
            b_start = int(b.h2_ptr_np[dst_id])
            b_end = int(b.h2_ptr_np[dst_id + 1])
            merged: List[Tuple[int, int, int, float, float]] = [
                (
                    int(b.h2_src_np[j]),
                    int(b.h2_rel_np[j]),
                    int(b.h2_anc_np[j]),
                    float(b.h2_sign_np[j]),
                    float(b.h2_beta_np[j]),
                )
                for j in range(b_start, b_end)
            ]
            merged.extend(entries)
            if self.causal_rel_types is not None:
                merged.sort(key=lambda x: (0 if x[1] in self.causal_rel_types else 1, -abs(x[4]), x[0], x[1], x[2]))
            else:
                merged.sort(key=lambda x: (-abs(x[4]), x[0], x[1], x[2]))
            if len(merged) > self.max_h2:
                merged = merged[: self.max_h2]
            ov_len_np[row_i] = len(merged)
            h2_val = 0.0
            h2_cnt = 0.0
            for k, (s, r, a, sg, bt) in enumerate(merged):
                ov_src_np[row_i, k] = s
                ov_rel_np[row_i, k] = r
                ov_anc_np[row_i, k] = a
                ov_sign_np[row_i, k] = sg
                ov_beta_np[row_i, k] = bt
                if self.causal_rel_types is None or r in self.causal_rel_types:
                    h2_val += sg * bt * 0.25
                    h2_cnt += 1.0
            if self._cow_h2_orig_val_np is not None:
                self._cow_h2_orig_val_np[dst_id] = np.float32(h2_val)
                self._cow_h2_orig_cnt_np[dst_id] = np.float32(h2_cnt)

        self._delta_ptr = _to_device_async(delta_ptr_np, d)
        self._delta_deg = self._delta_ptr[1:] - self._delta_ptr[:-1]
        self._delta_src = _to_device_async(d_src, d)
        self._delta_rel = _to_device_async(d_rel, d)
        self._delta_anc = _to_device_async(d_anc, d)
        self._delta_sign = _to_device_async(d_sign, d)
        self._delta_beta = _to_device_async(d_beta, d)
        self._delta_is_causal = _to_device_async(d_causal, d)

        if self._cow_h2_orig_val_np is not None:
            self._cow_h2_orig_val = _to_device_async(self._cow_h2_orig_val_np, d)
            self._cow_h2_orig_cnt = _to_device_async(self._cow_h2_orig_cnt_np, d)

        self._h2_ov_idx = _to_device_async(ov_idx_np, d)
        self._h2_ov_len = _to_device_async(ov_len_np, d)
        self._h2_ov_src = _to_device_async(ov_src_np, d)
        self._h2_ov_rel = _to_device_async(ov_rel_np, d)
        self._h2_ov_anc = _to_device_async(ov_anc_np, d)
        self._h2_ov_sign = _to_device_async(ov_sign_np, d)
        self._h2_ov_beta = _to_device_async(ov_beta_np, d)

    def add_edges(self, new_edges: EdgeArray) -> List[int]:
        """Incrementally insert revealed edges into copy-on-write delta overlays and invalidate affected <=2-hop nodes."""
        if len(new_edges) == 0:
            return []

        self._delta_edge_arrays.append(new_edges.subset(np.arange(len(new_edges))))
        self._num_delta_edges += len(new_edges)
        if (
            self._allow_anc_delta_override is None
            and not self.has_observed_anc1
            and len(self._base.edges) == 0
            and np.any(new_edges.ancestry == 1)
        ):
            self.has_observed_anc1 = True
            self._summary_cache.clear()
            self._masked_summary_cache.clear()

        # Copy-on-write init for 2-hop causal summary aggregates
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
            si, di, ri, ai = int(s), int(d), int(r), int(a)
            sgf, btf = float(sg), float(bt)
            self._delta_in_by_dst.setdefault(di, []).append((si, ri, ai, sgf, btf))
            self._delta_out_adj.setdefault(si, []).append(di)
            self._cow_in_deg_np[di] += 1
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

        # Refresh compact delta tensors and 2-hop causal summary aggregates on device
        self._rebuild_delta_tensors()

        # BFS forward up to 2 hops from endpoints to invalidate stale summaries
        out_ptr = self._base.out_ptr_np
        out_dst = self._base.out_dst_np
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
        max_h1: Optional[int] = _UNSET,  # type: ignore[assignment]
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Gather and optionally cap 1-hop incoming edges for `centers_t` [B] on `self.device`.

        When `max_h1` is omitted (`_UNSET`), caps to `self.max_h1`.
        When `max_h1` is `None`, returns all incoming edges without capping.
        Returns padded `[B, M]` tensors:
          (valid, src, rel, anc, sign, beta, is_causal)
        """
        device = self.device
        B = int(centers_t.shape[0])
        b = self._base
        eff_max_h1: Optional[int] = self.max_h1 if max_h1 is _UNSET else max_h1

        has_skip_arg = skip_edges is not None
        has_extra_arg = extra_edges is not None
        has_delta = self._num_delta_edges > 0

        # Number of base H1 slots needed per center:
        # Without skip_edges, base is already H1-sorted so top eff_max_h1 suffices.
        # With skip_edges, eff_max_h1 + max_dup_mult guarantees all surviving top eff_max_h1 base edges are included.
        # When eff_max_h1 is None, gather up to the maximum base degree across centers_t.
        if b.num_h1_edges > 0 and B > 0:
            if eff_max_h1 is None:
                K_base = int(b.h1_deg[centers_t].max().item())
            elif eff_max_h1 == 0:
                K_base = 0
            else:
                K_base = eff_max_h1 + (b.max_dup_mult if has_skip_arg else 0)
        else:
            K_base = 0

        if K_base > 0:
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

        # Apply skip_edges mask BEFORE adding extra_edges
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
        if K_cur == 0 or eff_max_h1 is None:
            return valid, src, rel, anc, sign, beta, is_causal

        if eff_max_h1 == 0:
            return (
                valid[:, :0],
                src[:, :0],
                rel[:, :0],
                anc[:, :0],
                sign[:, :0],
                beta[:, :0],
                is_causal[:, :0],
            )

        # Sort & cap to eff_max_h1 when delta/skip/extra may have changed order or count > eff_max_h1
        if K_cur > eff_max_h1:
            if need_sort:
                # Deterministic tie-breaking by (not is_causal, -abs(beta), src, rel, anc):
                idx_cur = torch.argsort(anc, dim=1, stable=True)
                rel_s = torch.gather(rel, 1, idx_cur)
                idx_cur = torch.gather(idx_cur, 1, torch.argsort(rel_s, dim=1, stable=True))
                src_s = torch.gather(src, 1, idx_cur)
                idx_cur = torch.gather(idx_cur, 1, torch.argsort(src_s, dim=1, stable=True))
                beta_s = torch.gather(beta, 1, idx_cur)
                causal_s = torch.gather(is_causal, 1, idx_cur)
                valid_s = torch.gather(valid, 1, idx_cur)

                key = -beta_s.abs().to(torch.float64)
                if self.causal_rel_types is not None:
                    key = torch.where(causal_s, key, key + 1e9)
                key = torch.where(valid_s, key, torch.full_like(key, 2e9))
                order = torch.gather(idx_cur, 1, torch.argsort(key, dim=1, stable=True))[:, :eff_max_h1]
                valid = torch.gather(valid, 1, order)
                src = torch.gather(src, 1, order)
                rel = torch.gather(rel, 1, order)
                anc = torch.gather(anc, 1, order)
                sign = torch.gather(sign, 1, order)
                beta = torch.gather(beta, 1, order)
                is_causal = torch.gather(is_causal, 1, order)
            else:
                valid = valid[:, :eff_max_h1]
                src = src[:, :eff_max_h1]
                rel = rel[:, :eff_max_h1]
                anc = anc[:, :eff_max_h1]
                sign = sign[:, :eff_max_h1]
                beta = beta[:, :eff_max_h1]
                is_causal = is_causal[:, :eff_max_h1]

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

        device = self.device
        b = self._base
        centers_np = np.asarray(node_ids, dtype=np.int64)
        centers_t = _to_device_async(centers_np, device)

        valid, src, rel, anc, sign, beta, is_causal = self._gather_capped_h1(
            centers_t, extra_edges=extra_edges, skip_edges=skip_edges, max_h1=None
        )

        out = torch.zeros((B, self.ego_dim), dtype=torch.float32, device=device)
        out[:, : self.feat_dim] = b.x_t[centers_t]

        offset_stats = self.feat_dim
        offset_nbr = offset_stats + self.rel_stat_dim
        offset_glob = offset_nbr + self.feat_dim

        if valid.shape[1] > 0:
            num_slots = self.num_rel_types * 2
            zero_f = torch.zeros_like(beta)
            valid_f = valid.to(torch.float32)
            pos_b = torch.where(valid & (sign >= 0), beta, zero_f)
            neg_b = torch.where(valid & (sign < 0), beta, zero_f)
            signed_b = torch.where(valid, sign * beta, zero_f)

            cnt = torch.zeros((B, num_slots), dtype=torch.float32, device=device)
            pb = torch.zeros((B, num_slots), dtype=torch.float32, device=device)
            nb = torch.zeros((B, num_slots), dtype=torch.float32, device=device)
            sb = torch.zeros((B, num_slots), dtype=torch.float32, device=device)

            # Block 1 [0 .. num_rel_types-1]: ancestry-pooled per-relation stats
            pooled_slot = rel.clamp(0, self.num_rel_types - 1)
            cnt.scatter_add_(1, pooled_slot, valid_f)
            pb.scatter_add_(1, pooled_slot, pos_b)
            nb.scatter_add_(1, pooled_slot, neg_b)
            sb.scatter_add_(1, pooled_slot, signed_b)

            # Block 2 [num_rel_types .. 2*num_rel_types-1]: optional anc=1 delta stats
            if self.has_observed_anc1:
                anc1_m = valid & (anc == 1)
                anc1_f = anc1_m.to(torch.float32)
                delta_slot = (self.num_rel_types + rel).clamp(self.num_rel_types, num_slots - 1)
                cnt.scatter_add_(1, delta_slot, anc1_f)
                pb.scatter_add_(1, delta_slot, torch.where(anc1_m & (sign >= 0), beta, zero_f))
                nb.scatter_add_(1, delta_slot, torch.where(anc1_m & (sign < 0), beta, zero_f))
                sb.scatter_add_(1, delta_slot, torch.where(anc1_m, sign * beta, zero_f))

            conflict = (2.0 * torch.minimum(pb, nb)) / (pb + nb + 1e-6)
            log_cnt = torch.log1p(cnt)
            rel_stats = torch.stack([log_cnt, pb, nb, sb, conflict], dim=-1).reshape(B, self.rel_stat_dim)
            out[:, offset_stats:offset_nbr] = rel_stats

            # Global causal balance & weighted 1-hop neighbor feature mean
            c_valid = valid & is_causal
            c_pos_b = torch.where(c_valid & (sign >= 0), beta, zero_f)
            c_neg_b = torch.where(c_valid & (sign < 0), beta, zero_f)
            c_signed_b = torch.where(c_valid, sign * beta, zero_f)

            pos_total = c_pos_b.sum(dim=1)
            neg_total = c_neg_b.sum(dim=1)
            if self.has_observed_anc1:
                sas_net = torch.where(c_valid & (anc == 1), c_signed_b, zero_f).sum(dim=1)
                eur_net = torch.where(c_valid & (anc != 1), c_signed_b, zero_f).sum(dim=1)
            else:
                sas_net = torch.zeros(B, dtype=torch.float32, device=device)
                eur_net = c_signed_b.sum(dim=1)
            nbr_w_sum = torch.where(c_valid, beta.abs(), zero_f).sum(dim=1)

            nbr_feats = b.x_t[src]  # [B, M, feat_dim]
            nbr_acc = (c_signed_b.unsqueeze(-1) * nbr_feats).sum(dim=1)
            has_nbr = nbr_w_sum > 1e-6
            out[:, offset_nbr:offset_glob] = torch.where(
                has_nbr.unsqueeze(-1),
                nbr_acc / nbr_w_sum.clamp(min=1e-6).unsqueeze(-1),
                torch.zeros_like(nbr_acc),
            )

            # Bounded 2-hop aggregate signal (traverse ALL 1-hop edges including PPI bridges)
            h2_val_tbl = self._cow_h2_orig_val if self._cow_h2_orig_val is not None else b.h2_orig_val
            h2_cnt_tbl = self._cow_h2_orig_cnt if self._cow_h2_orig_cnt is not None else b.h2_orig_cnt
            h2_signed_sum = torch.where(valid, sign * h2_val_tbl[src], zero_f).sum(dim=1)
            h2_count = torch.where(valid, h2_cnt_tbl[src], zero_f).sum(dim=1)

            # When skip_edges is active, exclude matching skip_edge from 2-hop incoming edges too
            if skip_edges is not None:
                valid_np = valid.cpu().numpy()
                src_np = src.cpu().numpy()
                sign_np = sign.cpu().numpy()
                for qi, sk in enumerate(skip_edges):
                    if sk is None:
                        continue
                    sk_s, sk_r, sk_a = int(sk[0]), int(sk[1]), int(sk[2])
                    h2_s_q = 0.0
                    h2_c_q = 0.0
                    row_valid = valid_np[qi]
                    for j_idx in np.nonzero(row_valid)[0]:
                        s1 = int(src_np[qi, j_idx])
                        sg1 = float(sign_np[qi, j_idx])
                        h2_list = [
                            e for e in self._iter_incoming_edges(s1)
                            if not (e[0] == sk_s and e[1] == sk_r and e[2] == sk_a)
                            and (self.causal_rel_types is None or e[1] in self.causal_rel_types)
                        ]
                        if self.max_h2 > 0 and len(h2_list) > self.max_h2:
                            h2_list.sort(key=lambda x: (-abs(x[4]), x[0], x[1], x[2]))
                            h2_list = h2_list[: self.max_h2]
                        for _, _, _, sg2, bt2 in h2_list:
                            h2_s_q += sg1 * sg2 * bt2 * 0.25
                            h2_c_q += 1.0
                    h2_signed_sum[qi] = h2_s_q
                    h2_count[qi] = h2_c_q

            causal_count = c_valid.to(torch.float32).sum(dim=1)
            total_deg = valid_f.sum(dim=1)
            is_tissue_valid = valid & (b.nt_t[src] == NODE_TISSUE)
            t_src = torch.where(is_tissue_valid, src, torch.full_like(src, -1))
            t_sorted, _ = torch.sort(t_src, dim=1)
            is_new_t = t_sorted >= 0
            if t_sorted.shape[1] > 1:
                is_new_t[:, 1:] = is_new_t[:, 1:] & (t_sorted[:, 1:] != t_sorted[:, :-1])
            obs_tissue_count = is_new_t.to(torch.float32).sum(dim=1)

            tot_b = pos_total + neg_total + 1e-6
            out[:, offset_glob + 0] = torch.log1p(causal_count)
            out[:, offset_glob + 1] = pos_total - neg_total
            out[:, offset_glob + 2] = (2.0 * torch.minimum(pos_total, neg_total)) / tot_b
            out[:, offset_glob + 3] = sas_net
            out[:, offset_glob + 4] = eur_net
            out[:, offset_glob + 5] = h2_signed_sum / torch.sqrt(h2_count).clamp(min=1.0)
            out[:, offset_glob + 6] = torch.log1p(total_deg)
            out[:, offset_glob + 7] = torch.log1p(obs_tissue_count)

        if self._summary_mask_idx_t is not None:
            out[:, self._summary_mask_idx_t] = 0.0
        return out.cpu().numpy()

    def _compute_node_summary(
        self,
        node_id: int,
        extra_edge: Optional[Tuple[int, int, int, float, float]] = None,
        skip_edge: Optional[Tuple[int, int, int]] = None,
    ) -> np.ndarray:
        """Build a compact 2-hop ego descriptor for a single node_id."""
        ex_list = [extra_edge] if extra_edge is not None else None
        sk_list = [skip_edge] if skip_edge is not None else None
        return self.compute_node_summaries_batch([int(node_id)], extra_edges=ex_list, skip_edges=sk_list)[0]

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
            for s, r, a, sg, bt in self._iter_incoming_edges(c):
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
        for s, r, a, _, _ in self._iter_incoming_edges(c):
            if skip_edge is not None and s == skip_edge[0] and r == skip_edge[1] and a == skip_edge[2]:
                continue
            total += 1
            if s not in seen:
                seen.add(s)
                total += self._incoming_degree(s)
        if extra_edge is not None:
            total += 1
            es = int(extra_edge[0])
            if es not in seen:
                seen.add(es)
                total += self._incoming_degree(es)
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
        max_h1: Optional[int] = _UNSET,  # type: ignore[assignment]
        max_h2: Optional[int] = _UNSET,  # type: ignore[assignment]
    ) -> dict:
        """Extract a batched disjoint union of local 2-hop ego-subgraphs on `device`.

        Uses GPU/CPU CSR gather, mask, unique, and searchsorted operations to produce
        exact local 2-hop subgraphs. Omitting `max_h1`/`max_h2` preserves `self.max_h1`/
        `self.max_h2`; passing `None` disables capping so a 2-layer SignedHGT forward pass
        matches full-graph `predict_logits` on hub genes.
        """
        eff_max_h1: Optional[int] = self.max_h1 if max_h1 is _UNSET else max_h1
        eff_max_h2: Optional[int] = self.max_h2 if max_h2 is _UNSET else max_h2

        target_device = torch.device(device)
        if target_device != self.device:
            self.to(target_device)

        B = len(center_nodes)
        if B == 0:
            empty_l = torch.zeros(0, dtype=torch.long, device=target_device)
            empty_f = torch.zeros(0, dtype=torch.float32, device=target_device)
            return {
                "x": torch.zeros((0, self.feat_dim), dtype=torch.float32, device=target_device),
                "node_type": empty_l,
                "edge_src": empty_l,
                "edge_dst": empty_l,
                "edge_rel": empty_l,
                "edge_anc": empty_l,
                "edge_sign": empty_f,
                "edge_beta": empty_f,
                "center_idx": empty_l,
            }

        b = self._base
        N = self.num_nodes
        centers_np = np.asarray(center_nodes, dtype=np.int64)
        centers_t = _to_device_async(centers_np, target_device)

        # Step 1: Gather & optionally cap 1-hop incoming edges for all B centers
        valid1, src1, rel1, anc1, sign1, beta1, _ = self._gather_capped_h1(
            centers_t, extra_edges=extra_edges, skip_edges=skip_edges, max_h1=eff_max_h1
        )

        q_grid1 = torch.arange(B, dtype=torch.long, device=target_device).unsqueeze(1).expand_as(valid1)
        h1_q = q_grid1[valid1]
        h1_src = src1[valid1]
        h1_rel = rel1[valid1]
        h1_anc = anc1[valid1]
        h1_sign = sign1[valid1]
        h1_beta = beta1[valid1]

        center_keys = torch.arange(B, dtype=torch.long, device=target_device) * N + centers_t

        if h1_src.numel() == 0:
            empty_l = torch.zeros(0, dtype=torch.long, device=target_device)
            empty_f = torch.zeros(0, dtype=torch.float32, device=target_device)
            return {
                "x": b.x_t[centers_t],
                "node_type": b.nt_t[centers_t],
                "edge_src": empty_l,
                "edge_dst": empty_l,
                "edge_rel": empty_l,
                "edge_anc": empty_l,
                "edge_sign": empty_f,
                "edge_beta": empty_f,
                "center_idx": torch.arange(B, dtype=torch.long, device=target_device),
            }

        # Step 2: Deduplicate (query_idx, h1_src), excluding self-loops on center c
        h1_src_keys = h1_q * N + h1_src
        non_self = h1_src != centers_t[h1_q]
        uniq_u1_keys = torch.unique(h1_src_keys[non_self])
        u1_q = torch.div(uniq_u1_keys, N, rounding_mode="floor")
        u1_node = uniq_u1_keys - u1_q * N

        # Step 3: Gather 2-hop incoming edges for all unique non-center 1-hop nodes
        has_h2_edges = (b.num_h2_edges > 0) or (self._h2_ov_idx is not None) or (self._num_delta_edges > 0)
        if uniq_u1_keys.numel() > 0 and has_h2_edges and (eff_max_h2 is None or eff_max_h2 > 0):
            if eff_max_h2 == self.max_h2:
                offsets2 = torch.arange(self.max_h2, dtype=torch.long, device=target_device)
                if b.num_h2_edges > 0:
                    h2_start = b.h2_ptr[u1_node]
                    h2_deg = b.h2_deg[u1_node]
                    valid2 = offsets2.unsqueeze(0) < h2_deg.unsqueeze(1)
                    idx2 = (h2_start.unsqueeze(1) + offsets2.unsqueeze(0)).clamp(max=b.num_h2_edges - 1)
                    src2 = b.h2_src[idx2]
                    rel2 = b.h2_rel[idx2]
                    anc2 = b.h2_anc[idx2]
                    sign2 = b.h2_sign[idx2]
                    beta2 = b.h2_beta[idx2]
                else:
                    U1 = int(u1_node.shape[0])
                    valid2 = torch.zeros((U1, self.max_h2), dtype=torch.bool, device=target_device)
                    src2 = torch.zeros((U1, self.max_h2), dtype=torch.long, device=target_device)
                    rel2 = torch.zeros((U1, self.max_h2), dtype=torch.long, device=target_device)
                    anc2 = torch.zeros((U1, self.max_h2), dtype=torch.long, device=target_device)
                    sign2 = torch.zeros((U1, self.max_h2), dtype=torch.float32, device=target_device)
                    beta2 = torch.zeros((U1, self.max_h2), dtype=torch.float32, device=target_device)

                # Apply copy-on-write H2 overrides for nodes that received delta edges
                if self._h2_ov_idx is not None:
                    ov_i = self._h2_ov_idx[u1_node]
                    has_ov = (ov_i >= 0).unsqueeze(1)
                    ov_i_safe = ov_i.clamp(min=0)
                    ov_valid = offsets2.unsqueeze(0) < self._h2_ov_len[ov_i_safe].unsqueeze(1)
                    valid2 = torch.where(has_ov, ov_valid, valid2)
                    src2 = torch.where(has_ov, self._h2_ov_src[ov_i_safe], src2)
                    rel2 = torch.where(has_ov, self._h2_ov_rel[ov_i_safe], rel2)
                    anc2 = torch.where(has_ov, self._h2_ov_anc[ov_i_safe], anc2)
                    sign2 = torch.where(has_ov, self._h2_ov_sign[ov_i_safe], sign2)
                    beta2 = torch.where(has_ov, self._h2_ov_beta[ov_i_safe], beta2)
            else:
                valid2, src2, rel2, anc2, sign2, beta2, _ = self._gather_capped_h1(
                    u1_node, max_h1=eff_max_h2
                )

            if skip_edges is not None:
                skip_mask2 = torch.zeros_like(valid2)
                u1_q_np = u1_q.cpu().numpy()
                u1_node_np = u1_node.cpu().numpy()
                centers_np = centers_t.cpu().numpy()
                for row_idx in range(len(u1_q_np)):
                    q_idx = int(u1_q_np[row_idx])
                    if int(u1_node_np[row_idx]) != int(centers_np[q_idx]):
                        continue
                    sk = skip_edges[q_idx]
                    if sk is None:
                        continue
                    sk_s, sk_r, sk_a = int(sk[0]), int(sk[1]), int(sk[2])
                    skip_mask2[row_idx] = (
                        (src2[row_idx] == sk_s)
                        & (rel2[row_idx] == sk_r)
                        & (anc2[row_idx] == sk_a)
                    )
                valid2 = valid2 & (~skip_mask2)

            h2_q = u1_q.unsqueeze(1).expand_as(valid2)[valid2]
            h2_dst = u1_node.unsqueeze(1).expand_as(valid2)[valid2]
            h2_src = src2[valid2]
            h2_rel = rel2[valid2]
            h2_anc = anc2[valid2]
            h2_sign = sign2[valid2]
            h2_beta = beta2[valid2]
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
