"""Unit tests verifying numerical parity, copy-on-write isolation, and cache reuse
for the CSR-backed EgoSubgraphCache and refactored exact_counterfactual_logit_shifts.
"""

from __future__ import annotations

from collections import deque
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pytest
import torch

from cefw_act.data.ego_cache import EgoSubgraphCache, compute_leak_mask_cols
from cefw_act.data.synthetic_oracle import EdgeArray, REL_GENE_TISSUE
from cefw_act.models.base_scorer import (
    ChannelDecoupledSignedHGT,
    SignedHGTScorer,
    exact_counterfactual_logit_shifts,
)
from cefw_act.models.calibration import fit_loto_outcome_temp_matched
from cefw_act.models.loto_calibration import MaskedEgoCacheProxy
from cefw_act.models.replay_dataset import build_masked_edge_replay_data

AD_LEAK_COLS = list(compute_leak_mask_cols("ad", core_dim=40, feat_dim=45, rel_stat_dim=40))


# ---------------------------------------------------------------------------
# Reference pure-Python EgoSubgraphCache (exact baseline before CSR refactor)
# ---------------------------------------------------------------------------


class ReferencePythonEgoSubgraphCache:
    """Exact copy of the original pure-Python EgoSubgraphCache for parity testing."""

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

        self.in_adj: List[List[Tuple[int, int, int, float, float]]] = [[] for _ in range(num_nodes)]
        self.out_adj: List[List[int]] = [[] for _ in range(num_nodes)]
        self.edges = edges.subset(np.arange(len(edges)))
        for s, d, r, a, sg, bt in zip(
            edges.src, edges.dst, edges.rel_type, edges.ancestry, edges.sign, edges.beta
        ):
            si, di = int(s), int(d)
            self.in_adj[di].append((si, int(r), int(a), float(sg), float(bt)))
            self.out_adj[si].append(di)

        self._summary_cache: Dict[int, np.ndarray] = {}
        self.feat_dim = self.node_features.shape[1]
        self.rel_stat_dim = self.num_rel_types * 2 * 5
        self.ego_dim = self.feat_dim + self.rel_stat_dim + self.feat_dim + 8
        self.has_observed_anc1 = bool(len(edges) > 0 and np.any(edges.ancestry == 1))

    def add_edges(self, new_edges: EdgeArray) -> List[int]:
        if len(new_edges) == 0:
            return []
        self.edges = self.edges.concat(new_edges)
        if np.any(new_edges.ancestry == 1):
            self.has_observed_anc1 = True
        seeds = set()
        for s, d, r, a, sg, bt in zip(
            new_edges.src,
            new_edges.dst,
            new_edges.rel_type,
            new_edges.ancestry,
            new_edges.sign,
            new_edges.beta,
        ):
            si, di = int(s), int(d)
            self.in_adj[di].append((si, int(r), int(a), float(sg), float(bt)))
            self.out_adj[si].append(di)
            seeds.add(di)
            seeds.add(si)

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

    def _cap_neighbors(self, nbrs, limit):
        if limit is None or len(nbrs) <= limit:
            return nbrs
        sort_key = lambda x: (-abs(x[4]), x[0], x[1], x[2])
        if self.causal_rel_types is not None:
            causal = [e for e in nbrs if e[1] in self.causal_rel_types]
            struct = [e for e in nbrs if e[1] not in self.causal_rel_types]
            causal.sort(key=sort_key)
            if len(causal) >= limit:
                return causal[:limit]
            rem = limit - len(causal)
            struct.sort(key=sort_key)
            return causal + struct[:rem]
        return sorted(nbrs, key=sort_key)[:limit]

    def _cap_h1(self, nbrs):
        return self._cap_neighbors(nbrs, self.max_h1)

    def _compute_node_summary(self, node_id, extra_edge=None, skip_edge=None):
        nbrs = self.in_adj[node_id]
        if skip_edge is not None:
            sk_s, sk_r, sk_a = skip_edge
            nbrs = [e for e in nbrs if not (e[0] == sk_s and e[1] == sk_r and e[2] == sk_a)]
        if extra_edge is not None:
            nbrs = list(nbrs) + [extra_edge]
        # Summaries aggregate ALL 1-hop incoming edges without capping

        out = np.zeros(self.ego_dim, dtype=np.float32)
        out[: self.feat_dim] = self.node_features[node_id]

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
        obs_tissues = set()

        for s, r, a, sg, bt in nbrs:
            if int(self.node_type[s]) == 1:
                obs_tissues.add(int(s))
            signed_b = sg * bt
            # Block 1: pooled per-relation stats
            slot_p = r * 5
            out[offset_stats + slot_p] += 1.0
            if sg >= 0:
                out[offset_stats + slot_p + 1] += bt
            else:
                out[offset_stats + slot_p + 2] += bt
            out[offset_stats + slot_p + 3] += signed_b

            # Block 2: optional anc=1 delta stats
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
                if self.max_h2 is not None and len(h2_nbrs) > self.max_h2:
                    h2_nbrs = h2_nbrs[: self.max_h2]
                for _, _, _, sg2, bt2 in h2_nbrs:
                    h2_signed_sum += sg * sg2 * bt2 * 0.25
                    h2_count += 1.0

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
        out[offset_glob + 6] = np.log1p(len(nbrs))
        out[offset_glob + 7] = np.log1p(len(obs_tissues))
        return out

    def get_ego_summaries(self, node_ids):
        res = np.empty((len(node_ids), self.ego_dim), dtype=np.float32)
        for i, nid in enumerate(node_ids):
            ni = int(nid)
            vec = self._summary_cache.get(ni)
            if vec is None:
                vec = self._compute_node_summary(ni)
                self._summary_cache[ni] = vec
            res[i] = vec
        return res

    def get_masked_summary(self, dst_node, src_node, rel_type, ancestry):
        return self._compute_node_summary(dst_node, skip_edge=(src_node, rel_type, ancestry))

    def get_augmented_summary(self, dst_node, src_node, rel_type, ancestry, sign, beta):
        return self._compute_node_summary(dst_node, extra_edge=(src_node, rel_type, ancestry, sign, beta))

    def extract_local_2hop_tensors(self, center_nodes, extra_edges=None, skip_edges=None, device=torch.device("cpu"), max_h1=-1, max_h2=-1):
        eff_max_h1 = self.max_h1 if max_h1 == -1 else max_h1
        eff_max_h2 = self.max_h2 if max_h2 == -1 else max_h2
        node_x_list, node_type_list = [], []
        edge_src, edge_dst, edge_rel, edge_anc, edge_sign, edge_beta = [], [], [], [], [], []
        center_local_idx = []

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

            h1 = self.in_adj[c]
            sk = skip_edges[idx] if skip_edges is not None else None
            ex = extra_edges[idx] if extra_edges is not None else None
            if sk is not None:
                h1 = [e for e in h1 if not (e[0] == sk[0] and e[1] == sk[1] and e[2] == sk[2])]
            if ex is not None:
                h1 = list(h1) + [ex]
            h1 = self._cap_neighbors(h1, eff_max_h1)

            h1_nodes_seen = {c}
            for s, r, a, sg, bt in h1:
                sl = get_local(s)
                edge_src.append(sl); edge_dst.append(c_local)
                edge_rel.append(r); edge_anc.append(a)
                edge_sign.append(sg); edge_beta.append(bt)
                if s not in h1_nodes_seen:
                    h1_nodes_seen.add(s)
                    h2 = self._cap_neighbors(self.in_adj[s], eff_max_h2)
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


@torch.no_grad()
def ref_exact_counterfactual_logit_shifts(model, ref_cache, dst_nodes, extra_edges=None, skip_edges=None, device=torch.device("cpu")):
    model.eval()
    n = len(dst_nodes)
    deltas = np.zeros(n, dtype=np.float32)
    for start in range(0, n, 64):
        end = min(start + 64, n)
        chunk_dst = dst_nodes[start:end]
        sk = skip_edges[start:end] if skip_edges is not None else None
        ex = extra_edges[start:end] if extra_edges is not None else None
        b_in = ref_cache.extract_local_2hop_tensors(chunk_dst, device=device, max_h1=None, max_h2=None)
        p_in = ref_cache.extract_local_2hop_tensors(chunk_dst, extra_edges=ex, skip_edges=sk, device=device, max_h1=None, max_h2=None)
        bl, _ = model.forward_subgraph(**b_in)
        pl, _ = model.forward_subgraph(**p_in)
        deltas[start:end] = (pl - bl).cpu().numpy()
    return deltas


# ---------------------------------------------------------------------------
# Synthetic graph fixture covering all edge cases
# ---------------------------------------------------------------------------


def make_stress_graph(seed: int = 7, num_nodes: int = 120, feat_dim: int = 45, num_rel_types: int = 4):
    """Build a graph with isolated nodes, high-degree hubs (>max_h1, >max_h2),
    self-loops, duplicate (src, dst) edges with distinct (rel, anc), exact beta ties,
    and mixed causal/structural relations.
    """
    rng = np.random.default_rng(seed)
    node_features = rng.normal(0.0, 1.0, size=(num_nodes, feat_dim)).astype(np.float32)
    node_type = rng.integers(0, 3, size=num_nodes, dtype=np.int64)
    node_ancestry = rng.integers(0, 2, size=num_nodes, dtype=np.int64)

    srcs, dsts, rels, ancs, signs, betas = [], [], [], [], [], []

    # Leave nodes 0, 1 completely isolated (empty neighbor lists)
    # Hub node 2: 50 incoming edges (> max_h1=32) with mixed causal/struct & beta ties
    for i in range(50):
        srcs.append(int(rng.integers(2, num_nodes)))
        dsts.append(2)
        rels.append(int(i % num_rel_types))
        ancs.append(int(i % 2))
        signs.append(1.0 if i % 3 != 0 else -1.0)
        betas.append(float(0.5 if i % 5 == 0 else rng.uniform(0.05, 2.5)))

    # Duplicate (src, dst) with different (rel, anc) AND exact duplicate (src, dst, rel, anc)
    for r in range(num_rel_types):
        for a in range(2):
            srcs.append(10); dsts.append(3); rels.append(r); ancs.append(a)
            signs.append(1.0 if (r + a) % 2 == 0 else -1.0); betas.append(1.25)
    # Exact duplicate (src=10, dst=2, rel=0, anc=0) twice
    for _ in range(2):
        srcs.append(10); dsts.append(2); rels.append(0); ancs.append(0)
        signs.append(-1.0); betas.append(3.0)

    # Self-loop on node 4
    srcs.append(4); dsts.append(4); rels.append(0); ancs.append(1); signs.append(1.0); betas.append(1.7)

    # Dense 2-hop hubs on nodes 5..15 (> max_h2=16)
    for h in range(5, 16):
        for j in range(24):
            srcs.append(int(rng.integers(2, num_nodes)))
            dsts.append(h)
            rels.append(int(rng.integers(0, num_rel_types)))
            ancs.append(int(rng.integers(0, 2)))
            signs.append(1.0 if rng.random() > 0.4 else -1.0)
            betas.append(float(0.75 if j % 4 == 0 else rng.uniform(0.1, 2.0)))

    # Random background edges
    for _ in range(900):
        srcs.append(int(rng.integers(2, num_nodes)))
        dsts.append(int(rng.integers(2, num_nodes)))
        rels.append(int(rng.integers(0, num_rel_types)))
        ancs.append(int(rng.integers(0, 2)))
        signs.append(1.0 if rng.random() > 0.5 else -1.0)
        betas.append(float(rng.uniform(0.05, 2.5)))

    edges = EdgeArray(
        src=np.array(srcs, dtype=np.int64),
        dst=np.array(dsts, dtype=np.int64),
        rel_type=np.array(rels, dtype=np.int64),
        ancestry=np.array(ancs, dtype=np.int64),
        sign=np.array(signs, dtype=np.float32),
        beta=np.array(betas, dtype=np.float32),
    )
    return num_nodes, node_features, node_type, node_ancestry, edges


def _available_devices() -> List[torch.device]:
    devs = [torch.device("cpu")]
    if torch.cuda.is_available():
        devs.append(torch.device("cuda"))
    return devs


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("causal_rel_types", [None, (0, 1)])
@pytest.mark.parametrize("device", _available_devices())
def test_extract_2hop_and_counterfactual_shifts_parity(causal_rel_types, device):
    """Verify extract_local_2hop_tensors and exact_counterfactual_logit_shifts match
    the pure-Python reference within 1e-5 across both SignedHGTScorer and
    ChannelDecoupledSignedHGT, with skip_edges, extra_edges, both, and no-ops.
    """
    torch.manual_seed(123)
    num_nodes, x, nt, anc, edges = make_stress_graph(seed=11)

    ref = ReferencePythonEgoSubgraphCache(
        num_nodes, x, nt, anc, edges, num_rel_types=4,
        max_neighbors_hop1=32, max_neighbors_hop2=16, causal_rel_types=causal_rel_types,
    )
    csr = EgoSubgraphCache(
        num_nodes, x, nt, anc, edges, num_rel_types=4,
        max_neighbors_hop1=32, max_neighbors_hop2=16, causal_rel_types=causal_rel_types,
        device=device,
    )

    scorers = [
        SignedHGTScorer(in_dim=45, hidden_dim=32, num_heads=4, num_rel_types=4, dropout=0.0).to(device),
        ChannelDecoupledSignedHGT(
            in_dim=45, hidden_dim=32, num_heads=4, num_rel_types=4,
            causal_rel_types=(0, 1), dropout=0.0,
        ).to(device),
    ]

    # Queries including isolated nodes (0, 1), high-deg hub (2), multi-edge (3), self-loop (4), duplicates
    dsts = [0, 1, 2, 2, 3, 4, 5, 10, 2, 15, 25, 40, 2, 3]
    skip_edges = [
        None,
        (10, 0, 0),
        (10, 0, 0),   # removes duplicate high-beta edge on hub 2
        None,
        (10, 1, 1),
        (4, 0, 1),    # removes self-loop on 4
        None,
        (int(edges.src[0]), int(edges.rel_type[0]), int(edges.ancestry[0])),
        (10, 0, 0),
        None,
        None,
        None,
        None,
        (10, 2, 0),
    ]
    extra_edges = [
        None,
        (12, 0, 1, 1.0, 2.2),
        (10, 0, 0, 1.0, 3.0),   # sign-flipped swap on hub 2
        (9, 1, 0, -1.0, 1.9),
        None,
        (6, 2, 0, -1.0, 0.8),
        (7, 0, 1, 1.0, 1.5),
        None,
        None,
        (8, 3, 0, 1.0, 2.5),
        None,                   # pure no-op (both skip and extra None)
        (11, 0, 0, -1.0, 0.9),
        (14, 0, 1, 1.0, 0.5),   # exact tie with beta=0.5 on hub 2
        (10, 2, 0, -1.0, 1.25),
    ]

    for scorer in scorers:
        scorer.eval()
        # 1. Direct extract_local_2hop_tensors + forward_subgraph parity
        ref_b = ref.extract_local_2hop_tensors(dsts, extra_edges=extra_edges, skip_edges=skip_edges, device=device)
        csr_b = csr.extract_local_2hop_tensors(dsts, extra_edges=extra_edges, skip_edges=skip_edges, device=device)
        with torch.no_grad():
            ref_logits, _ = scorer.forward_subgraph(**ref_b)
            csr_logits, _ = scorer.forward_subgraph(**csr_b)
        max_diff = float((ref_logits - csr_logits).abs().max().item())
        assert max_diff < 1e-5, f"forward_subgraph mismatch: {max_diff}"

        # 2. exact_counterfactual_logit_shifts parity (skip only, extra only, both)
        for ex, sk in [(None, skip_edges), (extra_edges, None), (extra_edges, skip_edges)]:
            ref_d = ref_exact_counterfactual_logit_shifts(scorer, ref, dsts, extra_edges=ex, skip_edges=sk, device=device)
            csr_d = exact_counterfactual_logit_shifts(scorer, csr, dsts, extra_edges=ex, skip_edges=sk, device=device, batch_size=5)
            diff = float(np.max(np.abs(ref_d - csr_d)))
            assert diff < 1e-5, f"exact_counterfactual_logit_shifts mismatch: {diff}"


@pytest.mark.parametrize("causal_rel_types", [None, (0, 1)])
@pytest.mark.parametrize("device", _available_devices())
def test_summaries_and_incremental_add_edges_parity(causal_rel_types, device):
    """Verify get_ego_summaries, get_masked_summary(ies), get_augmented_summary(ies),
    and compute_node_summaries_batch match reference within 1e-5 before and after
    multiple incremental add_edges calls.
    """
    num_nodes, x, nt, anc, edges = make_stress_graph(seed=22)

    ref = ReferencePythonEgoSubgraphCache(
        num_nodes, x, nt, anc, edges, num_rel_types=4,
        max_neighbors_hop1=32, max_neighbors_hop2=16, causal_rel_types=causal_rel_types,
    )
    csr = EgoSubgraphCache(
        num_nodes, x, nt, anc, edges, num_rel_types=4,
        max_neighbors_hop1=32, max_neighbors_hop2=16, causal_rel_types=causal_rel_types,
        device=device,
    )

    all_nodes = list(range(num_nodes))
    assert float(np.max(np.abs(ref.get_ego_summaries(all_nodes) - csr.get_ego_summaries(all_nodes)))) < 1e-5
    assert csr.cache_size() == num_nodes

    # Masked summaries (single and batched)
    sample_idx = np.arange(0, min(60, len(edges)))
    m_dsts = edges.dst[sample_idx]
    m_srcs = edges.src[sample_idx]
    m_rels = edges.rel_type[sample_idx]
    m_ancs = edges.ancestry[sample_idx]

    ref_masked = np.stack(
        [ref.get_masked_summary(int(d), int(s), int(r), int(a))
         for d, s, r, a in zip(m_dsts, m_srcs, m_rels, m_ancs)],
        axis=0,
    )
    csr_masked_batch = csr.get_masked_summaries(m_dsts, m_srcs, m_rels, m_ancs)
    assert float(np.max(np.abs(ref_masked - csr_masked_batch))) < 1e-5
    # Verify single call hits cache and matches
    assert float(np.max(np.abs(ref_masked[0] - csr.get_masked_summary(int(m_dsts[0]), int(m_srcs[0]), int(m_rels[0]), int(m_ancs[0]))))) < 1e-5

    # Augmented summaries (single and batched)
    aug_signs = np.where(sample_idx % 2 == 0, 1.0, -1.0).astype(np.float32)
    aug_betas = np.linspace(0.2, 3.5, len(sample_idx), dtype=np.float32)
    ref_aug = np.stack(
        [ref.get_augmented_summary(int(d), int(s), int(r), int(a), float(sg), float(bt))
         for d, s, r, a, sg, bt in zip(m_dsts, m_srcs, m_rels, m_ancs, aug_signs, aug_betas)],
        axis=0,
    )
    csr_aug_batch = csr.get_augmented_summaries(m_dsts, m_srcs, m_rels, m_ancs, aug_signs, aug_betas)
    assert float(np.max(np.abs(ref_aug - csr_aug_batch))) < 1e-5

    # Multiple incremental add_edges rounds (including edges into isolated node 0, hub 2, and 2-hop hubs)
    rng = np.random.default_rng(99)
    scorer = ChannelDecoupledSignedHGT(
        in_dim=45, hidden_dim=32, num_heads=4, num_rel_types=4,
        causal_rel_types=(0, 1), dropout=0.0,
    ).to(device)
    scorer.eval()

    for rnd in range(3):
        new_e = EdgeArray(
            src=np.array([0, 2, 5, 10, 12, 15, int(rng.integers(0, num_nodes))], dtype=np.int64),
            dst=np.array([0, 2, 6, 3, 5, 1, int(rng.integers(0, num_nodes))], dtype=np.int64),
            rel_type=np.array([0, 1, 0, 2, 1, 0, int(rng.integers(0, 4))], dtype=np.int64),
            ancestry=np.array([1, 0, 1, 0, 1, 1, int(rng.integers(0, 2))], dtype=np.int64),
            sign=np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0], dtype=np.float32),
            beta=np.array([2.5, 4.0, 1.8, 0.9, 3.2, 1.1, 2.0], dtype=np.float32),
        )
        aff_ref = ref.add_edges(new_e)
        aff_csr = csr.add_edges(new_e)
        assert aff_ref == aff_csr, f"Round {rnd} affected node set mismatch"

        # Check all node summaries match after invalidation
        assert float(np.max(np.abs(ref.get_ego_summaries(all_nodes) - csr.get_ego_summaries(all_nodes)))) < 1e-5

        # Check 2-hop extraction & counterfactual shifts match after delta overlays
        q_dsts = [0, 1, 2, 3, 5, 6, 10, 20]
        q_extra = [(11, 0, 1, 1.0, 2.1), None, (8, 1, 0, -1.0, 3.5), (4, 0, 0, 1.0, 1.2), None, (2, 0, 1, -1.0, 2.0), None, (3, 2, 0, 1.0, 0.5)]
        ref_d = ref_exact_counterfactual_logit_shifts(scorer, ref, q_dsts, extra_edges=q_extra, device=device)
        csr_d = exact_counterfactual_logit_shifts(scorer, csr, q_dsts, extra_edges=q_extra, device=device)
        assert float(np.max(np.abs(ref_d - csr_d))) < 1e-5


@pytest.mark.parametrize("device", _available_devices())
def test_clone_copy_on_write_isolation(device):
    """Verify ego_raw_0.clone() isolates add_edges mutations between policies and
    matches freshly constructed EgoSubgraphCache instances.
    """
    num_nodes, x, nt, anc, edges = make_stress_graph(seed=33)
    ego_0 = EgoSubgraphCache(
        num_nodes, x, nt, anc, edges, num_rel_types=4,
        max_neighbors_hop1=32, max_neighbors_hop2=16, causal_rel_types=(0, 1),
        device=device,
    )
    all_nodes = list(range(num_nodes))
    base_summaries_before = ego_0.get_ego_summaries(all_nodes).copy()

    scorer = ChannelDecoupledSignedHGT(
        in_dim=45, hidden_dim=32, num_heads=4, num_rel_types=4,
        causal_rel_types=(0, 1), dropout=0.0,
    ).to(device)
    scorer.eval()
    base_logits_before, _ = scorer.forward_subgraph(**ego_0.extract_local_2hop_tensors([0, 2, 3, 5], device=device))

    clone_a = ego_0.clone()
    clone_b = ego_0.clone()

    # Shared base CSR buffer must be the exact same object (zero copy!)
    assert clone_a._base is ego_0._base
    assert clone_b._base is ego_0._base

    edges_a = EdgeArray(
        src=np.array([10, 11, 12], dtype=np.int64),
        dst=np.array([0, 2, 5], dtype=np.int64),
        rel_type=np.array([0, 1, 0], dtype=np.int64),
        ancestry=np.array([1, 0, 1], dtype=np.int64),
        sign=np.array([1.0, -1.0, 1.0], dtype=np.float32),
        beta=np.array([3.5, 4.2, 2.8], dtype=np.float32),
    )
    edges_b = EdgeArray(
        src=np.array([15, 16], dtype=np.int64),
        dst=np.array([1, 3], dtype=np.int64),
        rel_type=np.array([1, 0], dtype=np.int64),
        ancestry=np.array([0, 1], dtype=np.int64),
        sign=np.array([-1.0, 1.0], dtype=np.float32),
        beta=np.array([2.9, 3.1], dtype=np.float32),
    )

    clone_a.add_edges(edges_a)
    clone_b.add_edges(edges_b)

    # ego_0 must be completely untouched
    assert float(np.max(np.abs(ego_0.get_ego_summaries(all_nodes) - base_summaries_before))) == 0.0
    base_logits_after, _ = scorer.forward_subgraph(**ego_0.extract_local_2hop_tensors([0, 2, 3, 5], device=device))
    assert float((base_logits_before - base_logits_after).abs().max().item()) == 0.0

    # clone_a and clone_b must match freshly built caches with edges.concat(edges_a/b)
    fresh_a = EgoSubgraphCache(
        num_nodes, x, nt, anc, edges.concat(edges_a), num_rel_types=4,
        max_neighbors_hop1=32, max_neighbors_hop2=16, causal_rel_types=(0, 1),
        device=device,
    )
    fresh_b = EgoSubgraphCache(
        num_nodes, x, nt, anc, edges.concat(edges_b), num_rel_types=4,
        max_neighbors_hop1=32, max_neighbors_hop2=16, causal_rel_types=(0, 1),
        device=device,
    )
    assert float(np.max(np.abs(clone_a.get_ego_summaries(all_nodes) - fresh_a.get_ego_summaries(all_nodes)))) < 1e-5
    assert float(np.max(np.abs(clone_b.get_ego_summaries(all_nodes) - fresh_b.get_ego_summaries(all_nodes)))) < 1e-5

    q_dsts = [0, 1, 2, 3, 5, 6]
    q_ex = [(7, 0, 1, 1.0, 1.5)] * len(q_dsts)
    assert float(np.max(np.abs(
        exact_counterfactual_logit_shifts(scorer, clone_a, q_dsts, extra_edges=q_ex, device=device)
        - exact_counterfactual_logit_shifts(scorer, fresh_a, q_dsts, extra_edges=q_ex, device=device)
    ))) < 1e-5
    assert float(np.max(np.abs(
        exact_counterfactual_logit_shifts(scorer, clone_b, q_dsts, extra_edges=q_ex, device=device)
        - exact_counterfactual_logit_shifts(scorer, fresh_b, q_dsts, extra_edges=q_ex, device=device)
    ))) < 1e-5


def test_masked_proxy_and_loto_cache_reuse():
    """Verify MaskedEgoCacheProxy masks AD_LEAK_COLS only on summaries (not 2-hop tensors),
    supports clone(), and fit_loto_outcome_temp_matched reuses G_0 masked summaries
    cached by build_masked_edge_replay_data without recomputing overlapping edges.
    """
    device = torch.device("cpu")
    rng = np.random.default_rng(42)
    num_genes = 60
    num_tissues = 4
    num_nodes = num_genes + num_tissues
    feat_dim = 45

    x = rng.normal(0.0, 1.0, size=(num_nodes, feat_dim)).astype(np.float32)
    nt = np.array([0] * num_genes + [1] * num_tissues, dtype=np.int64)
    anc = np.zeros(num_nodes, dtype=np.int64)

    srcs, dsts, rels, ancs, signs, betas = [], [], [], [], [], []
    for t in range(num_genes, num_nodes):
        for g in range(num_genes):
            if rng.random() < 0.55:
                srcs.append(t); dsts.append(g); rels.append(REL_GENE_TISSUE); ancs.append(0)
                signs.append(1.0 if rng.random() > 0.45 else -1.0)
                betas.append(float(rng.uniform(0.2, 2.0)))
    obs_edges = EdgeArray(
        src=np.array(srcs, dtype=np.int64),
        dst=np.array(dsts, dtype=np.int64),
        rel_type=np.array(rels, dtype=np.int64),
        ancestry=np.array(ancs, dtype=np.int64),
        sign=np.array(signs, dtype=np.float32),
        beta=np.array(betas, dtype=np.float32),
    )

    ego_raw_0 = EgoSubgraphCache(
        num_nodes, x, nt, anc, obs_edges, num_rel_types=4,
        max_neighbors_hop1=32, max_neighbors_hop2=16, causal_rel_types=(0, 1),
        device=device,
    )
    ego_wm_0 = MaskedEgoCacheProxy(ego_raw_0, AD_LEAK_COLS)

    # MaskedEgoCacheProxy zeroes AD_LEAK_COLS on summaries but NOT on extract_local_2hop_tensors
    s_raw = ego_raw_0.get_ego_summaries([0, 1, 2])
    s_wm = ego_wm_0.get_ego_summaries([0, 1, 2])
    assert np.all(s_wm[:, AD_LEAK_COLS] == 0.0)
    assert np.any(s_raw[:, AD_LEAK_COLS] != 0.0)

    t_raw = ego_raw_0.extract_local_2hop_tensors([0, 1, 2], device=device)
    t_wm = ego_wm_0.extract_local_2hop_tensors([0, 1, 2], device=device)
    assert torch.equal(t_raw["x"], t_wm["x"])

    # Proxy clone preserves masking and isolates base
    proxy_clone = ego_wm_0.clone()
    assert isinstance(proxy_clone, MaskedEgoCacheProxy)
    assert np.all(proxy_clone.get_ego_summaries([0, 1])[:, AD_LEAK_COLS] == 0.0)

    # Build replay dataset -> populates ego_raw_0._masked_summary_cache for ALL observed REL_GENE_TISSUE edges
    scorer = ChannelDecoupledSignedHGT(
        in_dim=feat_dim, hidden_dim=32, num_heads=4, num_rel_types=4,
        causal_rel_types=(0, 1), dropout=0.0,
    ).to(device)
    allowed = np.arange(num_genes, dtype=np.int64)
    build_masked_edge_replay_data(
        obs_edges, ego_raw_0, scorer, allowed,
        tissue_range=(num_genes, num_nodes),
        node_ancestry=anc, device=device, seed=42,
        max_pos_edges=500, neg_null_ratio=0.30, tissue_matched_neg=True,
    )
    cached_after_replay = ego_raw_0.masked_cache_size()
    # Train split uses an isolated train_cache (excluding val target edges); val split populates ego_raw_0
    assert 0 < cached_after_replay <= len(obs_edges)

    fake_oracle = SimpleNamespace(
        obs_edges_0=obs_edges,
        tissue_offset=num_genes,
        obs_tissues=[f"t{i}" for i in range(num_tissues)],
        node_ancestry=anc,
    )
    fit_loto_outcome_temp_matched(
        fake_oracle, ego_wm_0, allowed,
        wm_cfg={"ens_batch_size": 64, "lr": 0.002, "weight_decay": 0.001},
        device=device, seed=42, max_pos_edges=500, loto_epochs=2, tissue_matched_neg=True,
    )
    assert ego_raw_0.masked_cache_size() == len(obs_edges)

    # Now instrument compute_node_summaries_batch to verify repeat LOTO does ZERO masked recomputations
    recompute_calls = []
    orig_compute = ego_raw_0.compute_node_summaries_batch

    def spy_compute(node_ids, extra_edges=None, skip_edges=None):
        if skip_edges is not None:
            recompute_calls.append(len(node_ids))
        return orig_compute(node_ids, extra_edges=extra_edges, skip_edges=skip_edges)

    ego_raw_0.compute_node_summaries_batch = spy_compute

    fit_loto_outcome_temp_matched(
        fake_oracle, ego_wm_0, allowed,
        wm_cfg={"ens_batch_size": 64, "lr": 0.002, "weight_decay": 0.001},
        device=device, seed=42, max_pos_edges=500, loto_epochs=2, tissue_matched_neg=True,
    )
    assert recompute_calls == [], f"Expected zero masked summary recomputations in LOTO, got {recompute_calls}"


def test_empty_graph_empty_batches_and_nested_clones():
    """Verify edge cases: 0-edge graph, empty query lists, and nested clones with add_edges."""
    device = torch.device("cpu")
    rng = np.random.default_rng(7)
    num_nodes, feat_dim = 10, 8
    x = rng.normal(0.0, 1.0, (num_nodes, feat_dim)).astype(np.float32)
    nt = np.zeros(num_nodes, dtype=np.int64)
    anc = np.zeros(num_nodes, dtype=np.int64)
    empty_edges = EdgeArray(
        src=np.zeros(0, dtype=np.int64),
        dst=np.zeros(0, dtype=np.int64),
        rel_type=np.zeros(0, dtype=np.int64),
        ancestry=np.zeros(0, dtype=np.int64),
        sign=np.zeros(0, dtype=np.float32),
        beta=np.zeros(0, dtype=np.float32),
    )

    ref = ReferencePythonEgoSubgraphCache(num_nodes, x, nt, anc, empty_edges, num_rel_types=4, causal_rel_types=(0, 1))
    csr = EgoSubgraphCache(num_nodes, x, nt, anc, empty_edges, num_rel_types=4, causal_rel_types=(0, 1), device=device)

    # Empty query batches
    assert csr.get_ego_summaries([]).shape == (0, csr.ego_dim)
    assert csr.get_masked_summaries([], [], [], []).shape == (0, csr.ego_dim)
    assert csr.get_augmented_summaries([], [], [], [], [], []).shape == (0, csr.ego_dim)
    eb = csr.extract_local_2hop_tensors([], device=device)
    assert eb["x"].shape == (0, feat_dim)
    assert eb["edge_src"].numel() == 0

    # Non-empty queries on 0-edge graph
    assert float(np.max(np.abs(ref.get_ego_summaries(list(range(num_nodes))) - csr.get_ego_summaries(list(range(num_nodes)))))) < 1e-5
    scorer = SignedHGTScorer(in_dim=feat_dim, hidden_dim=16, num_heads=2, num_rel_types=4, dropout=0.0).to(device)
    scorer.eval()
    d0 = exact_counterfactual_logit_shifts(scorer, csr, [0, 1], extra_edges=[(2, 0, 0, 1.0, 1.5), None], device=device)
    r0 = ref_exact_counterfactual_logit_shifts(scorer, ref, [0], extra_edges=[(2, 0, 0, 1.0, 1.5)], device=device)
    assert abs(float(d0[0] - r0[0])) < 1e-5
    assert float(d0[1]) == 0.0

    # Nested clone: csr -> c1 (+e1) -> c2 (+e2)
    e1 = EdgeArray(
        src=np.array([1, 2], dtype=np.int64),
        dst=np.array([0, 1], dtype=np.int64),
        rel_type=np.array([0, 1], dtype=np.int64),
        ancestry=np.array([0, 1], dtype=np.int64),
        sign=np.array([1.0, -1.0], dtype=np.float32),
        beta=np.array([1.5, 2.0], dtype=np.float32),
    )
    e2 = EdgeArray(
        src=np.array([3], dtype=np.int64),
        dst=np.array([0], dtype=np.int64),
        rel_type=np.array([0], dtype=np.int64),
        ancestry=np.array([1], dtype=np.int64),
        sign=np.array([-1.0], dtype=np.float32),
        beta=np.array([2.5], dtype=np.float32),
    )
    c1 = csr.clone()
    c1.add_edges(e1)
    c2 = c1.clone()
    c2.add_edges(e2)

    ref_e1 = ReferencePythonEgoSubgraphCache(num_nodes, x, nt, anc, e1, num_rel_types=4, causal_rel_types=(0, 1))
    ref_e12 = ReferencePythonEgoSubgraphCache(num_nodes, x, nt, anc, e1.concat(e2), num_rel_types=4, causal_rel_types=(0, 1))

    assert len(csr.edges) == 0
    assert len(c1.edges) == 2
    assert len(c2.edges) == 3
    assert float(np.max(np.abs(c1.get_ego_summaries([0, 1, 2]) - ref_e1.get_ego_summaries([0, 1, 2])))) < 1e-5
    assert float(np.max(np.abs(c2.get_ego_summaries([0, 1, 2]) - ref_e12.get_ego_summaries([0, 1, 2])))) < 1e-5

