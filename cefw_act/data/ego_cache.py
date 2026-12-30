"""Fast k=2-hop ego-subgraph cache and incremental edge perturbation helpers.

Prevents full-graph re-encoding during simulated edge perturbations by caching
compact 2-hop adjacency summaries and raw ego tensors keyed on G_t, and
invalidating only nodes within 2 hops of newly revealed edges.
"""

from __future__ import annotations

from collections import deque
import weakref
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

from cefw_act.data.synthetic_oracle import EdgeArray


class EgoSubgraphCache:
    """Maintains incoming adjacency lists and cached 2-hop ego descriptors for G_t."""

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
        # Full-graph structural embedding cache for ChannelDecoupledSignedHGT:
        # (id(model), str(device)) -> {"model_ref": weakref, "causal_rel_types": frozenset, "h0": Tensor, "h_struct": Tensor, "node_type": Tensor}
        self._struct_embed_cache: Dict[Tuple[int, str], dict] = {}
        # Raw ego feature dimension: node_feat + per-rel-anc signed stats (3*2*5=30) + weighted 1-hop neighbor feat mean + conflict/deg stats
        self.feat_dim = self.node_features.shape[1]
        self.rel_stat_dim = self.num_rel_types * 2 * 5  # count, pos_beta, neg_beta, net_beta, conflict_idx
        self.ego_dim = self.feat_dim + self.rel_stat_dim + self.feat_dim + 6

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

    def add_edges(self, new_edges: EdgeArray) -> List[int]:
        """Incrementally insert revealed edges and invalidate only affected <=2-hop nodes."""
        if len(new_edges) == 0:
            return []
        self.edges = self.edges.concat(new_edges)
        seeds = set()
        added_rels = set()
        for s, d, r, a, sg, bt in zip(
            new_edges.src, new_edges.dst, new_edges.rel_type,
            new_edges.ancestry, new_edges.sign, new_edges.beta,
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
            for v in self.out_adj[u]:
                if v not in affected:
                    affected.add(v)
                    q.append((v, dist + 1))

        for n in affected:
            self._summary_cache.pop(n, None)
        return sorted(affected)

    def _cap_h1(
        self,
        nbrs: List[Tuple[int, int, int, float, float]],
    ) -> List[Tuple[int, int, int, float, float]]:
        if len(nbrs) <= self.max_h1:
            return nbrs
        if self.causal_rel_types is not None:
            causal = [e for e in nbrs if e[1] in self.causal_rel_types]
            struct = [e for e in nbrs if e[1] not in self.causal_rel_types]
            causal.sort(key=lambda x: -abs(x[4]))
            if len(causal) >= self.max_h1:
                return causal[:self.max_h1]
            rem = self.max_h1 - len(causal)
            struct.sort(key=lambda x: -abs(x[4]))
            return causal + struct[:rem]
        return sorted(nbrs, key=lambda x: -abs(x[4]))[:self.max_h1]

    def _compute_node_summary(
        self,
        node_id: int,
        extra_edge: Optional[Tuple[int, int, int, float, float]] = None,
        skip_edge: Optional[Tuple[int, int, int]] = None,
    ) -> np.ndarray:
        """Build a compact 2-hop ego descriptor for node_id.

        Supports exact hypothetical single-edge addition (`extra_edge`) or
        removal (`skip_edge`) without mutating the underlying graph cache.
        """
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

        pos_total = 0.0
        neg_total = 0.0
        nbr_acc = np.zeros(self.feat_dim, dtype=np.float32)
        nbr_w_sum = 0.0
        sas_net = 0.0
        eur_net = 0.0
        h2_signed_sum = 0.0
        h2_count = 0.0

        causal_count = 0
        for s, r, a, sg, bt in nbrs:
            slot = (r * 2 + a) * 5
            out[offset_stats + slot] += 1.0
            if sg >= 0:
                out[offset_stats + slot + 1] += bt
            else:
                out[offset_stats + slot + 2] += bt
            signed_b = sg * bt
            out[offset_stats + slot + 3] += signed_b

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
            if self.causal_rel_types is not None:
                for _, r2, _, sg2, bt2 in h2_nbrs:
                    if r2 not in self.causal_rel_types:
                        continue
                    h2_signed_sum += sg * sg2 * bt2 * 0.25
                    h2_count += 1.0
            else:
                if self.max_h2 > 0 and len(h2_nbrs) > self.max_h2:
                    h2_nbrs = sorted(h2_nbrs, key=lambda x: (-abs(x[4]), x[0], x[1], x[2]))[:self.max_h2]
                for _, r2, _, sg2, bt2 in h2_nbrs:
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
        return out

    def get_ego_summaries(self, node_ids: Sequence[int]) -> np.ndarray:
        """Return cached 2-hop ego summary vectors [N, ego_dim]."""
        res = np.empty((len(node_ids), self.ego_dim), dtype=np.float32)
        for i, nid in enumerate(node_ids):
            ni = int(nid)
            vec = self._summary_cache.get(ni)
            if vec is None:
                vec = self._compute_node_summary(ni)
                self._summary_cache[ni] = vec
            res[i] = vec
        return res

    def get_masked_summary(self, dst_node: int, src_node: int, rel_type: int, ancestry: int) -> np.ndarray:
        """Compute node summary with one observed edge removed (for masked-edge replay)."""
        return self._compute_node_summary(dst_node, skip_edge=(src_node, rel_type, ancestry))

    def get_augmented_summary(
        self, dst_node: int, src_node: int, rel_type: int, ancestry: int, sign: float, beta: float
    ) -> np.ndarray:
        """Compute node summary with one hypothetical edge added."""
        return self._compute_node_summary(dst_node, extra_edge=(src_node, rel_type, ancestry, sign, beta))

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

    def extract_local_2hop_tensors(
        self,
        center_nodes: Sequence[int],
        extra_edges: Optional[List[Optional[Tuple[int, int, int, float, float]]]] = None,
        skip_edges: Optional[List[Optional[Tuple[int, int, int]]]] = None,
        device: torch.device = torch.device("cpu"),
        cap_neighbors: bool = False,
    ) -> dict:
        """Extract a batched disjoint union of local 2-hop ego-subgraphs for exact scorer eval.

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
                    if cap_neighbors and len(h2) > self.max_h2:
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
            "center_idx": torch.tensor(center_local_idx, dtype=torch.long, device=device),
        }

    def cache_size(self) -> int:
        return len(self._summary_cache)
