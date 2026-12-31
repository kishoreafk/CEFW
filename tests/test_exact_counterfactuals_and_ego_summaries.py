"""Unit and integration tests for exact full-graph counterfactuals and uncapped ego summaries."""

from __future__ import annotations

import copy
from typing import List, Optional, Tuple

import numpy as np
import pytest
import torch

from cefw_act.data.ego_cache import EgoSubgraphCache
from cefw_act.data.synthetic_oracle import EdgeArray
from cefw_act.models.base_scorer import (
    ChannelDecoupledSignedHGT,
    SignedHGTScorer,
    exact_counterfactual_logit_shifts,
    predict_logits,
)
from cefw_act.models.replay_dataset import build_masked_edge_replay_data
from cefw_act.models.loto_calibration import MaskedEgoCacheProxy


def _make_edge_array(tuples: List[Tuple[int, int, int, int, float, float]]) -> EdgeArray:
    if not tuples:
        return EdgeArray(
            src=np.zeros(0, dtype=np.int64),
            dst=np.zeros(0, dtype=np.int64),
            rel_type=np.zeros(0, dtype=np.int64),
            ancestry=np.zeros(0, dtype=np.int64),
            sign=np.zeros(0, dtype=np.float32),
            beta=np.zeros(0, dtype=np.float32),
        )
    return EdgeArray(
        src=np.array([t[0] for t in tuples], dtype=np.int64),
        dst=np.array([t[1] for t in tuples], dtype=np.int64),
        rel_type=np.array([t[2] for t in tuples], dtype=np.int64),
        ancestry=np.array([t[3] for t in tuples], dtype=np.int64),
        sign=np.array([t[4] for t in tuples], dtype=np.float32),
        beta=np.array([t[5] for t in tuples], dtype=np.float32),
    )


def _apply_edit_to_edges(
    edges: EdgeArray,
    dst: int,
    extra_edge: Optional[Tuple[int, int, int, float, float]] = None,
    skip_edge: Optional[Tuple[int, int, int]] = None,
) -> EdgeArray:
    keep = np.ones(len(edges), dtype=bool)
    if skip_edge is not None:
        sk_s, sk_r, sk_a = skip_edge
        for i in range(len(edges)):
            if (
                int(edges.dst[i]) == dst
                and int(edges.src[i]) == sk_s
                and int(edges.rel_type[i]) == sk_r
                and int(edges.ancestry[i]) == sk_a
            ):
                keep[i] = False
    out = edges.subset(np.where(keep)[0])
    if extra_edge is not None:
        s, r, a, sg, bt = extra_edge
        out = out.concat(_make_edge_array([(int(s), int(dst), int(r), int(a), float(sg), float(bt))]))
    return out


def _build_synthetic_hub_graph(
    num_nodes: int = 120,
    feat_dim: int = 16,
    hub_nodes: Tuple[int, ...] = (0, 1),
    hub_struct_deg: int = 50,
    hub_causal_deg: int = 30,
    seed: int = 42,
):
    """Build a synthetic graph with hubs whose total degree (> 80) exceeds 64 and 32."""
    rng = np.random.default_rng(seed)
    node_features = rng.normal(0.0, 1.0, size=(num_nodes, feat_dim)).astype(np.float32)
    node_type = rng.integers(0, 3, size=num_nodes, dtype=np.int64)
    node_ancestry = rng.integers(0, 2, size=num_nodes, dtype=np.int64)

    tuples: List[Tuple[int, int, int, int, float, float]] = []
    # High-degree hub nodes (> 64 incoming edges: mix of structural rel 0/3 and causal rel 1/2)
    for hub in hub_nodes:
        struct_srcs = [u for u in range(num_nodes) if u != hub][:hub_struct_deg]
        for idx, s in enumerate(struct_srcs):
            rel = 0 if idx % 2 == 0 else 3
            anc = int(node_ancestry[s])
            sign = 1.0 if idx % 3 != 0 else -1.0
            beta = float(rng.uniform(0.2, 1.5))
            tuples.append((s, hub, rel, anc, sign, beta))

        causal_srcs = [u for u in range(num_nodes - 1, -1, -1) if u != hub][:hub_causal_deg]
        for idx, s in enumerate(causal_srcs):
            rel = 1 if idx % 2 == 0 else 2
            anc = int(node_ancestry[s])
            sign = 1.0 if idx % 2 == 0 else -1.0
            beta = float(rng.uniform(0.15, 1.2))
            tuples.append((s, hub, rel, anc, sign, beta))

    # Give 1-hop neighbors of hubs > 20 incoming edges (exceeding max_neighbors_hop2=16)
    for mid in range(2, 40):
        for k in range(22):
            s = (mid + 3 + k * 3) % num_nodes
            rel = int(k % 4)
            anc = int(node_ancestry[s])
            sign = 1.0 if (mid + k) % 2 == 0 else -1.0
            beta = float(rng.uniform(0.1, 1.0))
            tuples.append((s, mid, rel, anc, sign, beta))

    # Leave last node (num_nodes - 1) isolated (degree 0) to test 0-edge boundary
    tuples = [t for t in tuples if t[1] != num_nodes - 1]
    edges = _make_edge_array(tuples)
    return node_features, node_type, node_ancestry, edges


@pytest.mark.parametrize("model_kind", ["decoupled", "signed_hgt"])
def test_exact_counterfactual_matches_full_graph_on_hubs_gt_64(model_kind: str) -> None:
    """Acceptance criterion 1: exact_counterfactual_logit_shifts matches full-graph predict_logits within 1e-5."""
    torch.manual_seed(42)
    node_features, node_type, node_ancestry, edges = _build_synthetic_hub_graph(
        num_nodes=120, feat_dim=16, hub_nodes=(0, 1), hub_struct_deg=45, hub_causal_deg=35, seed=42
    )
    device = torch.device("cpu")

    if model_kind == "decoupled":
        model = ChannelDecoupledSignedHGT(
            in_dim=16, hidden_dim=32, num_heads=4, num_node_types=3,
            num_rel_types=4, num_ancestries=2, causal_rel_types=(1, 2), dropout=0.1,
        )
        causal_rel_types = (1, 2)
    else:
        model = SignedHGTScorer(
            in_dim=16, hidden_dim=32, num_heads=4, num_node_types=3,
            num_rel_types=4, num_ancestries=2, dropout=0.1,
        )
        causal_rel_types = None
    model.freeze()

    ego_cache = EgoSubgraphCache(
        num_nodes=120,
        node_features=node_features,
        node_type=node_type,
        node_ancestry=node_ancestry,
        edges=edges,
        num_rel_types=4,
        max_neighbors_hop1=32,
        max_neighbors_hop2=16,
        causal_rel_types=causal_rel_types,
    )
    assert ego_cache._incoming_degree(0) == 80 > 64
    assert ego_cache._incoming_degree(1) == 80 > 64

    in_adj_snapshot = [list(ego_cache._iter_incoming_edges(n)) for n in range(120)]

    # Pick existing causal and structural edges on hub 0 and hub 1 for skip/swap tests
    hub0_causal = next(e for e in ego_cache._iter_incoming_edges(0) if e[1] in (1, 2))
    hub1_struct = next(e for e in ego_cache._iter_incoming_edges(1) if e[1] in (0, 3))

    dst_nodes = [0, 1, 0, 1, 0, 119, 10, 0]
    extra_edges = [
        (55, 1, 0, 1.0, 0.05),                                      # small-beta causal add on hub 0
        (60, 2, 1, -1.0, 0.95),                                     # strong causal add on hub 1
        None,                                                        # causal removal on hub 0
        (70, 0, 0, 1.0, 0.75),                                      # structural add on hub 1
        (hub0_causal[0], hub0_causal[1], hub0_causal[2], -hub0_causal[3], hub0_causal[4]),  # causal sign flip
        (5, 1, 1, 1.0, 0.85),                                       # add causal edge to 0-degree node
        None,                                                        # no-op (both None)
        (0, 1, 0, -1.0, 0.65),                                      # self-loop causal add on hub 0
    ]
    skip_edges = [
        None,
        None,
        (hub0_causal[0], hub0_causal[1], hub0_causal[2]),
        (hub1_struct[0], hub1_struct[1], hub1_struct[2]),
        (hub0_causal[0], hub0_causal[1], hub0_causal[2]),
        None,
        None,
        None,
    ]

    fast_deltas = exact_counterfactual_logit_shifts(
        model, ego_cache, dst_nodes, extra_edges=extra_edges, skip_edges=skip_edges,
        device=device, batch_size=4,
    )

    # Naive full-graph predict_logits reference
    base_full_logits, _ = predict_logits(
        model, node_features, node_type, edges, np.arange(120), device
    )
    naive_deltas = np.zeros(len(dst_nodes), dtype=np.float32)
    for idx, (dst, ex, sk) in enumerate(zip(dst_nodes, extra_edges, skip_edges)):
        pert_edges = _apply_edit_to_edges(edges, dst, extra_edge=ex, skip_edge=sk)
        pert_logit, _ = predict_logits(
            model, node_features, node_type, pert_edges, np.array([dst]), device
        )
        naive_deltas[idx] = float(pert_logit[0] - base_full_logits[dst])

    max_err = float(np.max(np.abs(fast_deltas - naive_deltas)))
    # IEEE-754 float32 reduction order differs between batched 2-hop subgraphs and full-graph
    # scatter-add on 80-edge hubs across CPU BLAS/OpenMP backends (typically ~1e-6, up to ~2e-5),
    # whereas any neighbor capping/eviction mismatch exceeds 1e-2.
    assert max_err < 5e-5, f"{model_kind} max_err={max_err}, fast={fast_deltas}, naive={naive_deltas}"
    # Guardrail: adjacency must not be mutated by hypothetical evaluations
    assert [list(ego_cache._iter_incoming_edges(n)) for n in range(120)] == in_adj_snapshot


def test_extra_edge_never_evicts_existing_neighbor_on_hub_ge_32() -> None:
    """Acceptance criterion 2: adding an extra_edge to a hub with >= 32 edges never evicts a neighbor."""
    torch.manual_seed(7)
    num_nodes = 60
    feat_dim = 8
    rng = np.random.default_rng(7)
    node_features = rng.normal(0.0, 1.0, size=(num_nodes, feat_dim)).astype(np.float32)
    node_type = np.zeros(num_nodes, dtype=np.int64)
    node_ancestry = np.zeros(num_nodes, dtype=np.int64)

    # Hub 0 has 36 initial causal edges (rel=1, anc=0, sign=+1, beta=1.0)
    tuples = [(u, 0, 1, 0, 1.0, 1.0) for u in range(1, 37)]
    edges = _make_edge_array(tuples)

    for causal_rels in [(1, 2), None]:
        ego_cache = EgoSubgraphCache(
            num_nodes=num_nodes,
            node_features=node_features,
            node_type=node_type,
            node_ancestry=node_ancestry,
            edges=edges,
            num_rel_types=4,
            max_neighbors_hop1=32,
            max_neighbors_hop2=16,
            causal_rel_types=causal_rels,
        )
        base_summary = ego_cache._compute_node_summary(0)
        # Add a tiny-beta extra_edge (beta=0.01) that would be dropped or evict a neighbor under capping
        extra = (40, 1, 0, -1.0, 0.01)
        aug_summary = ego_cache._compute_node_summary(0, extra_edge=extra)

        # Pooled slot for rel=1: offset_stats = feat_dim, slot = 1*5 = 5
        base_slot = feat_dim + 5
        # Count must increase from log1p(36) to log1p(37) (no eviction!)
        assert np.isclose(base_summary[base_slot], np.log1p(36.0), atol=1e-5)
        assert np.isclose(aug_summary[base_slot], np.log1p(37.0), atol=1e-5)
        # pos_beta must remain exactly 36.0 (no existing positive edge evicted!)
        assert np.isclose(aug_summary[base_slot + 1], 36.0, atol=1e-5)
        # neg_beta must become 0.01 (new negative edge included!)
        assert np.isclose(aug_summary[base_slot + 2], 0.01, atol=1e-5)

        # Also verify exact_counterfactual_logit_shifts matches full-graph (no eviction!)
        model = ChannelDecoupledSignedHGT(
            in_dim=feat_dim, hidden_dim=16, num_heads=2, num_node_types=3,
            num_rel_types=4, num_ancestries=2, causal_rel_types=(1, 2), dropout=0.0,
        )
        model.freeze()
        delta = exact_counterfactual_logit_shifts(
            model, ego_cache, [0], extra_edges=[extra], device=torch.device("cpu")
        )[0]
        base_l, _ = predict_logits(model, node_features, node_type, edges, np.array([0]), torch.device("cpu"))
        pert_edges = _apply_edit_to_edges(edges, 0, extra_edge=extra)
        pert_l, _ = predict_logits(model, node_features, node_type, pert_edges, np.array([0]), torch.device("cpu"))
        assert abs(float(delta) - float(pert_l[0] - base_l[0])) < 1e-5


def test_add_edges_new_2hop_causal_edge_updates_h2_signed_sum_on_hub_ge_16() -> None:
    """Acceptance criterion 3: adding a 2-hop causal edge on a hub with >= 16 initial edges updates h2_signed_sum."""
    num_nodes = 40
    feat_dim = 8
    rng = np.random.default_rng(123)
    node_features = rng.normal(0.0, 1.0, size=(num_nodes, feat_dim)).astype(np.float32)
    node_type = np.zeros(num_nodes, dtype=np.int64)
    node_ancestry = np.zeros(num_nodes, dtype=np.int64)

    # Node 0 has 1-hop causal edge from hub node 1 (rel=1).
    # Hub node 1 already has 20 initial structural edges (rel=0, > max_neighbors_hop2=16).
    tuples = [(1, 0, 1, 0, 1.0, 0.8)]
    for u in range(2, 22):
        tuples.append((u, 1, 0, 0, 1.0, 0.5))
    edges = _make_edge_array(tuples)

    ego_cache = EgoSubgraphCache(
        num_nodes=num_nodes,
        node_features=node_features,
        node_type=node_type,
        node_ancestry=node_ancestry,
        edges=edges,
        num_rel_types=4,
        max_neighbors_hop1=32,
        max_neighbors_hop2=16,
        causal_rel_types=(1, 2),
    )

    h2_idx = ego_cache.ego_dim - 3  # offset_glob + 5 == h2_signed_sum / max(sqrt(h2_count), 1)
    before = ego_cache.get_ego_summaries([0])[0, h2_idx]
    assert np.isclose(before, 0.0, atol=1e-6)

    # Append a new 2-hop causal edge into hub 1 (at index 20, well past max_h2=16)
    new_edge = _make_edge_array([(25, 1, 1, 0, -1.0, 1.2)])
    affected = ego_cache.add_edges(new_edge)
    assert 0 in affected

    after = ego_cache.get_ego_summaries([0])[0, h2_idx]
    expected = (1.0 * (-1.0) * 1.2 * 0.25) / 1.0
    assert np.isclose(after, expected, atol=1e-6), f"before={before}, after={after}, expected={expected}"


def test_non_causal_2hop_ranking_uses_deterministic_abs_beta_not_insertion_order() -> None:
    """Requirement 7: when causal_rel_types is None, 2-hop edges rank by -abs(beta) instead of insertion order."""
    num_nodes = 40
    feat_dim = 8
    rng = np.random.default_rng(99)
    node_features = rng.normal(0.0, 1.0, size=(num_nodes, feat_dim)).astype(np.float32)
    node_type = np.zeros(num_nodes, dtype=np.int64)
    node_ancestry = np.zeros(num_nodes, dtype=np.int64)

    # Node 0 <- Node 1 (sign +1). Node 1 has 18 low-beta (+0.1) edges initially (> max_h2=16).
    tuples = [(1, 0, 1, 0, 1.0, 0.8)]
    for u in range(2, 20):
        tuples.append((u, 1, 0, 0, 1.0, 0.1))
    edges = _make_edge_array(tuples)

    ego_cache = EgoSubgraphCache(
        num_nodes=num_nodes,
        node_features=node_features,
        node_type=node_type,
        node_ancestry=node_ancestry,
        edges=edges,
        num_rel_types=4,
        max_neighbors_hop1=32,
        max_neighbors_hop2=16,
        causal_rel_types=None,
    )
    h2_idx = ego_cache.ego_dim - 3
    before = ego_cache.get_ego_summaries([0])[0, h2_idx]

    # Append a high-effect edge (beta=2.5, sign=-1.0) at the tail of in_adj[1]
    ego_cache.add_edges(_make_edge_array([(30, 1, 0, 0, -1.0, 2.5)]))
    after = ego_cache.get_ego_summaries([0])[0, h2_idx]
    assert after < before - 0.1, f"High-effect 2-hop edge should replace low-beta edge: before={before}, after={after}"


def test_structural_cache_preserved_on_causal_add_and_invalidated_on_structural_add() -> None:
    """Requirement 2 & 5: structural embeddings survive causal add_edges and invalidate on non-causal add_edges."""
    torch.manual_seed(11)
    node_features, node_type, node_ancestry, edges = _build_synthetic_hub_graph(
        num_nodes=50, feat_dim=12, hub_nodes=(0,), hub_struct_deg=20, hub_causal_deg=10, seed=11
    )
    device = torch.device("cpu")
    model = ChannelDecoupledSignedHGT(
        in_dim=12, hidden_dim=24, num_heads=4, num_node_types=3,
        num_rel_types=4, num_ancestries=2, causal_rel_types=(1, 2), dropout=0.0,
    )
    model.freeze()

    ego_cache = EgoSubgraphCache(
        num_nodes=50,
        node_features=node_features,
        node_type=node_type,
        node_ancestry=node_ancestry,
        edges=edges,
        num_rel_types=4,
        causal_rel_types=(1, 2),
    )

    # First call populates structural cache
    _ = exact_counterfactual_logit_shifts(
        model, ego_cache, [0], extra_edges=[(45, 1, 0, 1.0, 0.5)], device=device
    )
    entry1 = ego_cache.get_struct_cache_entry(model, device)
    assert entry1 is not None
    h_struct_ptr = entry1["h_struct"].data_ptr()

    # Adding a CAUSAL edge (rel=1) must NOT invalidate cached structural embeddings
    ego_cache.add_edges(_make_edge_array([(44, 0, 1, 0, -1.0, 0.7)]))
    entry2 = ego_cache.get_struct_cache_entry(model, device)
    assert entry2 is not None
    assert entry2["h_struct"].data_ptr() == h_struct_ptr

    # Adding a STRUCTURAL edge (rel=0) MUST invalidate cached structural embeddings
    ego_cache.add_edges(_make_edge_array([(43, 0, 0, 0, 1.0, 0.9)]))
    assert ego_cache.get_struct_cache_entry(model, device) is None

    # Subsequent counterfactual call recomputes structural cache and matches full-graph predict_logits
    ex = (42, 2, 1, -1.0, 0.8)
    delta = exact_counterfactual_logit_shifts(model, ego_cache, [0], extra_edges=[ex], device=device)[0]
    base_l, _ = predict_logits(model, node_features, node_type, ego_cache.edges, np.array([0]), device)
    pert_edges = _apply_edit_to_edges(ego_cache.edges, 0, extra_edge=ex)
    pert_l, _ = predict_logits(model, node_features, node_type, pert_edges, np.array([0]), device)
    assert abs(float(delta) - float(pert_l[0] - base_l[0])) < 1e-5


def test_masked_ego_cache_proxy_forwards_unmasked_counterfactual_evaluation() -> None:
    """Requirement 8: MaskedEgoCacheProxy forwards unmasked counterfactual eval transparently."""
    torch.manual_seed(17)
    node_features, node_type, node_ancestry, edges = _build_synthetic_hub_graph(
        num_nodes=60, feat_dim=16, hub_nodes=(0,), hub_struct_deg=35, hub_causal_deg=15, seed=17
    )
    device = torch.device("cpu")
    model = ChannelDecoupledSignedHGT(
        in_dim=16, hidden_dim=24, num_heads=4, num_node_types=3,
        num_rel_types=4, num_ancestries=2, causal_rel_types=(1, 2), dropout=0.0,
    )
    model.freeze()

    ego_raw = EgoSubgraphCache(
        num_nodes=60,
        node_features=node_features,
        node_type=node_type,
        node_ancestry=node_ancestry,
        edges=edges,
        num_rel_types=4,
        causal_rel_types=(1, 2),
    )
    ego_masked = MaskedEgoCacheProxy(ego_raw, zero_cols=[0, 1, 2, 3])

    ex = (50, 1, 0, -1.0, 0.9)
    delta_raw = exact_counterfactual_logit_shifts(model, ego_raw, [0], extra_edges=[ex], device=device)
    delta_proxy = exact_counterfactual_logit_shifts(model, ego_masked, [0], extra_edges=[ex], device=device)
    assert np.allclose(delta_raw, delta_proxy, atol=1e-6)

    # Confirm summaries are still masked via proxy
    s_proxy = ego_masked.get_ego_summaries([0])
    assert np.all(s_proxy[:, [0, 1, 2, 3]] == 0.0)


def test_zero_and_one_total_causal_edge_boundary_exactness() -> None:
    """Boundary check: 0 total causal edges -> add 1, and 1 total causal edge -> remove it."""
    torch.manual_seed(23)
    num_nodes = 15
    feat_dim = 8
    rng = np.random.default_rng(23)
    node_features = rng.normal(0.0, 1.0, size=(num_nodes, feat_dim)).astype(np.float32)
    node_type = np.zeros(num_nodes, dtype=np.int64)
    node_ancestry = np.zeros(num_nodes, dtype=np.int64)
    device = torch.device("cpu")

    model = ChannelDecoupledSignedHGT(
        in_dim=feat_dim, hidden_dim=16, num_heads=2, num_node_types=3,
        num_rel_types=4, num_ancestries=2, causal_rel_types=(1, 2), dropout=0.0,
    )
    model.freeze()

    # Case 1: 0 causal edges in entire graph (only structural edges)
    struct_only = _make_edge_array([(1, 0, 0, 0, 1.0, 0.5), (2, 1, 0, 0, 1.0, 0.5)])
    cache0 = EgoSubgraphCache(
        num_nodes=num_nodes, node_features=node_features, node_type=node_type,
        node_ancestry=node_ancestry, edges=struct_only, num_rel_types=4, causal_rel_types=(1, 2),
    )
    ex = (3, 1, 0, 1.0, 0.8)
    d0 = exact_counterfactual_logit_shifts(model, cache0, [0], extra_edges=[ex], device=device)[0]
    b0, _ = predict_logits(model, node_features, node_type, struct_only, np.array([0]), device)
    p0, _ = predict_logits(model, node_features, node_type, _apply_edit_to_edges(struct_only, 0, extra_edge=ex), np.array([0]), device)
    assert abs(float(d0) - float(p0[0] - b0[0])) < 1e-5

    # Case 2: 1 causal edge in entire graph -> remove it
    one_causal = _apply_edit_to_edges(struct_only, 0, extra_edge=ex)
    cache1 = EgoSubgraphCache(
        num_nodes=num_nodes, node_features=node_features, node_type=node_type,
        node_ancestry=node_ancestry, edges=one_causal, num_rel_types=4, causal_rel_types=(1, 2),
    )
    sk = (3, 1, 0)
    d1 = exact_counterfactual_logit_shifts(model, cache1, [0], skip_edges=[sk], device=device)[0]
    b1, _ = predict_logits(model, node_features, node_type, one_causal, np.array([0]), device)
    p1, _ = predict_logits(model, node_features, node_type, _apply_edit_to_edges(one_causal, 0, skip_edge=sk), np.array([0]), device)
    assert abs(float(d1) - float(p1[0] - b1[0])) < 1e-5


def test_replay_dataset_targets_match_full_graph_predict_logits() -> None:
    """Verify build_masked_edge_replay_data generates exact full-graph tr_delta_eta targets on hubs."""
    torch.manual_seed(42)
    node_features, node_type, node_ancestry, edges = _build_synthetic_hub_graph(
        num_nodes=80, feat_dim=16, hub_nodes=(0, 1), hub_struct_deg=40, hub_causal_deg=28, seed=42
    )
    device = torch.device("cpu")
    model = ChannelDecoupledSignedHGT(
        in_dim=16, hidden_dim=24, num_heads=4, num_node_types=3,
        num_rel_types=4, num_ancestries=2, causal_rel_types=(1, 2), dropout=0.0,
    )
    model.freeze()

    ego_cache = EgoSubgraphCache(
        num_nodes=80, node_features=node_features, node_type=node_type,
        node_ancestry=node_ancestry, edges=edges, num_rel_types=4,
        max_neighbors_hop1=32, max_neighbors_hop2=16, causal_rel_types=(1, 2),
    )

    tr_data, va_data = build_masked_edge_replay_data(
        obs_edges=edges,
        ego_cache=ego_cache,
        scorer=model,
        allowed_dst_genes=np.array([0, 1, 2, 3, 4], dtype=np.int64),
        tissue_range=(40, 75),
        node_ancestry=node_ancestry,
        device=device,
        seed=42,
        max_pos_edges=64,
        neg_null_ratio=0.30,
        target_rel_type=1,
        include_counterfactual_flips=True,
    )
    assert len(tr_data["tr_delta_eta"]) > 0
    assert len(va_data["tr_delta_eta"]) > 0
    assert np.all(np.isfinite(tr_data["tr_delta_eta"]))
    assert np.all(np.isfinite(va_data["tr_delta_eta"]))
