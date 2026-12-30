"""Unit and regression tests for EgoSubgraphCache, SignedHGTLayer, and counterfactual shifts."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from cefw_act.data.ego_cache import EgoSubgraphCache
from cefw_act.data.synthetic_oracle import (
    ANC_EUR,
    ANC_SAS,
    EdgeArray,
    NODE_DISEASE,
    NODE_GENE,
    NODE_TISSUE,
    REL_GENE_DISEASE,
    REL_GENE_GENE,
    REL_GENE_TISSUE,
)
from cefw_act.models.base_scorer import (
    ChannelDecoupledSignedHGT,
    SignedHGTLayer,
    SignedHGTScorer,
    exact_counterfactual_logit_shifts,
    predict_logits,
)

REL_GENE_CTX = 3
CAUSAL_REL_TYPES = (REL_GENE_TISSUE, REL_GENE_DISEASE)


def _make_edge_array(tuples: list[tuple[int, int, int, int, float, float]]) -> EdgeArray:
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
        src=np.array([e[0] for e in tuples], dtype=np.int64),
        dst=np.array([e[1] for e in tuples], dtype=np.int64),
        rel_type=np.array([e[2] for e in tuples], dtype=np.int64),
        ancestry=np.array([e[3] for e in tuples], dtype=np.int64),
        sign=np.array([e[4] for e in tuples], dtype=np.float32),
        beta=np.array([e[5] for e in tuples], dtype=np.float32),
    )


def _apply_full_graph_edit(
    edges: EdgeArray,
    dst: int,
    extra_edge: tuple[int, int, int, float, float] | None = None,
    skip_edge: tuple[int, int, int] | None = None,
) -> EdgeArray:
    keep = np.ones(len(edges), dtype=bool)
    if skip_edge is not None:
        sk_s, sk_r, sk_a = skip_edge
        keep &= ~(
            (edges.dst == dst)
            & (edges.src == sk_s)
            & (edges.rel_type == sk_r)
            & (edges.ancestry == sk_a)
        )
    out = edges.subset(keep)
    if extra_edge is not None:
        s, r, a, sg, bt = extra_edge
        out = out.concat(_make_edge_array([(s, dst, r, a, sg, bt)]))
    return out


class TestComputeNodeSummary2Hop:
    def test_ppi_bridge_produces_nonzero_2hop_without_diluting_1hop_causal_stats(self):
        rng = np.random.default_rng(7)
        num_nodes = 7
        feat_dim = 6
        node_features = rng.normal(size=(num_nodes, feat_dim)).astype(np.float32)
        # 0: target gene, 1: PPI neighbor gene, 2: PPI neighbor gene,
        # 3, 4: tissue nodes, 5, 6: disease nodes (no incoming edges on tissue/disease)
        node_type = np.array(
            [NODE_GENE, NODE_GENE, NODE_GENE, NODE_TISSUE, NODE_TISSUE, NODE_DISEASE, NODE_DISEASE],
            dtype=np.int64,
        )
        node_ancestry = np.array([0, 0, 0, ANC_EUR, ANC_SAS, ANC_EUR, ANC_SAS], dtype=np.int64)

        causal_1hop_only = [
            (3, 0, REL_GENE_TISSUE, ANC_EUR, 1.0, 1.5),
            (5, 0, REL_GENE_DISEASE, ANC_SAS, -1.0, 0.5),
        ]
        ppi_and_2hop_causal = causal_1hop_only + [
            # Structural PPI edges into gene 0
            (1, 0, REL_GENE_GENE, ANC_EUR, 1.0, 2.0),
            (2, 0, REL_GENE_GENE, ANC_EUR, 1.0, 1.0),
            # 2-hop causal edges into PPI neighbor genes 1 and 2
            (4, 1, REL_GENE_TISSUE, ANC_SAS, 1.0, 1.2),
            (6, 1, REL_GENE_DISEASE, ANC_SAS, 1.0, 0.8),
            (3, 2, REL_GENE_TISSUE, ANC_EUR, -1.0, 0.4),
            # 2-hop structural edge into gene 1 (must be ignored by causal 2-hop filter)
            (2, 1, REL_GENE_GENE, ANC_EUR, 1.0, 5.0),
        ]

        cache_no_ppi = EgoSubgraphCache(
            num_nodes, node_features, node_type, node_ancestry,
            _make_edge_array(causal_1hop_only),
            num_rel_types=4, max_neighbors_hop1=32, max_neighbors_hop2=16,
            causal_rel_types=CAUSAL_REL_TYPES,
        )
        cache_with_ppi = EgoSubgraphCache(
            num_nodes, node_features, node_type, node_ancestry,
            _make_edge_array(ppi_and_2hop_causal),
            num_rel_types=4, max_neighbors_hop1=32, max_neighbors_hop2=16,
            causal_rel_types=CAUSAL_REL_TYPES,
        )

        s_no_ppi = cache_no_ppi._compute_node_summary(0)
        s_with_ppi = cache_with_ppi._compute_node_summary(0)

        offset_stats = feat_dim
        offset_nbr = offset_stats + cache_with_ppi.rel_stat_dim
        offset_glob = offset_nbr + feat_dim

        # 1-hop global causal stats (indices 0..4) and neighbor weighted mean must be unchanged
        np.testing.assert_allclose(s_with_ppi[offset_nbr:offset_glob], s_no_ppi[offset_nbr:offset_glob], atol=1e-6)
        np.testing.assert_allclose(s_with_ppi[offset_glob:offset_glob + 5], s_no_ppi[offset_glob:offset_glob + 5], atol=1e-6)

        # 2-hop causal summary must be 0 without PPI bridge and exact expected value with PPI bridge
        assert s_no_ppi[offset_glob + 5] == 0.0
        expected_h2_sum = (1.0 * 1.0 * 1.2 + 1.0 * 1.0 * 0.8 + 1.0 * (-1.0) * 0.4) * 0.25
        expected_h2_feat = expected_h2_sum / np.sqrt(3.0)
        assert s_with_ppi[offset_glob + 5] == pytest.approx(expected_h2_feat, abs=1e-6)
        assert s_with_ppi[offset_glob + 5] != 0.0

    def test_2hop_summary_deterministic_under_edge_permutation_and_cap(self):
        rng = np.random.default_rng(13)
        num_nodes = 30
        feat_dim = 4
        node_features = rng.normal(size=(num_nodes, feat_dim)).astype(np.float32)
        node_type = np.full(num_nodes, NODE_TISSUE, dtype=np.int64)
        node_type[0:2] = NODE_GENE
        node_ancestry = np.zeros(num_nodes, dtype=np.int64)

        # Gene 1 -> Gene 0 via PPI, plus 20 causal edges and 5 high-beta structural edges into Gene 1
        # with several tied betas to verify tie-breaking on (s2, r2, a2).
        edges = [(1, 0, REL_GENE_GENE, ANC_EUR, 1.0, 1.0)]
        for i in range(2, 22):
            bt = 1.0 if i % 4 == 0 else float(0.1 * (i % 7) + 0.2)
            sg = 1.0 if i % 2 == 0 else -1.0
            rel = REL_GENE_TISSUE if i % 3 != 0 else REL_GENE_DISEASE
            edges.append((i, 1, rel, i % 2, sg, bt))
        for i in range(22, 27):
            edges.append((i, 1, REL_GENE_CTX, ANC_EUR, 1.0, 9.9))

        cache_orig = EgoSubgraphCache(
            num_nodes, node_features, node_type, node_ancestry,
            _make_edge_array(edges),
            num_rel_types=4, max_neighbors_hop1=32, max_neighbors_hop2=6,
            causal_rel_types=CAUSAL_REL_TYPES,
        )
        perm = rng.permutation(len(edges))
        shuffled_edges = [edges[i] for i in perm]
        cache_shuf = EgoSubgraphCache(
            num_nodes, node_features, node_type, node_ancestry,
            _make_edge_array(shuffled_edges),
            num_rel_types=4, max_neighbors_hop1=32, max_neighbors_hop2=6,
            causal_rel_types=CAUSAL_REL_TYPES,
        )

        sum_orig = cache_orig._compute_node_summary(0)
        sum_shuf = cache_shuf._compute_node_summary(0)
        np.testing.assert_allclose(sum_orig, sum_shuf, atol=1e-6)
        assert sum_orig[-1] != 0.0

    def test_summary_edge_cases_none_causal_zero_edges_and_extra_skip(self):
        rng = np.random.default_rng(21)
        num_nodes = 5
        feat_dim = 4
        node_features = rng.normal(size=(num_nodes, feat_dim)).astype(np.float32)
        node_type = np.array([NODE_GENE, NODE_GENE, NODE_GENE, NODE_TISSUE, NODE_TISSUE], dtype=np.int64)
        node_ancestry = np.zeros(num_nodes, dtype=np.int64)

        edges = [
            (1, 0, REL_GENE_GENE, ANC_EUR, 1.0, 1.0),
            (3, 1, REL_GENE_TISSUE, ANC_EUR, 1.0, 2.0),
            (4, 0, REL_GENE_TISSUE, ANC_EUR, 1.0, 1.5),
        ]
        cache_unfiltered = EgoSubgraphCache(
            num_nodes, node_features, node_type, node_ancestry,
            _make_edge_array(edges),
            num_rel_types=4, max_neighbors_hop1=32, max_neighbors_hop2=16,
            causal_rel_types=None,
        )
        # Isolated node 2 has zero incoming edges
        s_iso = cache_unfiltered._compute_node_summary(2)
        assert s_iso.shape == (cache_unfiltered.ego_dim,)
        assert np.all(s_iso[feat_dim:] == 0.0)

        # causal_rel_types=None still computes non-zero 2-hop summary
        s_0 = cache_unfiltered._compute_node_summary(0)
        assert s_0[-1] != 0.0

        # Simultaneous skip_edge and extra_edge on center node 0 (sign flip of edge 4 -> 0)
        s_flip = cache_unfiltered._compute_node_summary(
            0,
            skip_edge=(4, REL_GENE_TISSUE, ANC_EUR),
            extra_edge=(4, REL_GENE_TISSUE, ANC_EUR, -1.0, 1.5),
        )
        offset_glob = feat_dim + cache_unfiltered.rel_stat_dim + feat_dim
        assert s_flip[offset_glob + 1] < s_0[offset_glob + 1]


class TestExactSubgraphExtractionAndCounterfactualShifts:
    def _build_hub_graph(self, seed: int = 101):
        rng = np.random.default_rng(seed)
        # 4 hub genes (0..3), 45 PPI neighbor genes (4..48), 25 tissues (49..73), 10 diseases (74..83)
        num_nodes = 84
        feat_dim = 8
        node_features = rng.normal(size=(num_nodes, feat_dim)).astype(np.float32)
        node_type = np.zeros(num_nodes, dtype=np.int64)
        node_type[49:74] = NODE_TISSUE
        node_type[74:84] = NODE_DISEASE
        node_ancestry = (rng.random(num_nodes) > 0.5).astype(np.int64)

        edges: list[tuple[int, int, int, int, float, float]] = []
        # Give hub gene 0: 40 PPI neighbors + 12 causal 1-hop edges (total 1-hop degree = 52 > 32)
        for g in range(4, 44):
            edges.append((g, 0, REL_GENE_GENE, int(node_ancestry[g]), 1.0, float(rng.uniform(0.2, 2.0))))
        for t in range(49, 57):
            sg = 1.0 if rng.random() > 0.5 else -1.0
            edges.append((t, 0, REL_GENE_TISSUE, int(node_ancestry[t]), sg, float(rng.uniform(0.3, 1.8))))
        for d in range(74, 78):
            sg = 1.0 if rng.random() > 0.5 else -1.0
            edges.append((d, 0, REL_GENE_DISEASE, int(node_ancestry[d]), sg, float(rng.uniform(0.3, 1.8))))

        # Give hub gene 1: 35 PPI neighbors + 5 causal edges (total 1-hop degree = 40 > 32)
        for g in range(10, 45):
            edges.append((g, 1, REL_GENE_GENE, int(node_ancestry[g]), 1.0, float(rng.uniform(0.1, 1.5))))
        for t in range(55, 60):
            sg = 1.0 if rng.random() > 0.5 else -1.0
            edges.append((t, 1, REL_GENE_TISSUE, int(node_ancestry[t]), sg, float(rng.uniform(0.2, 1.5))))

        # Give 1-hop neighbors of hub genes > 16 incoming 2-hop edges (mix of structural + causal)
        for g in range(4, 24):
            for other_g in range(24, 44):  # 20 structural 2-hop edges
                edges.append((other_g, g, REL_GENE_GENE, ANC_EUR, 1.0, float(rng.uniform(0.5, 2.5))))
            for t in range(60, 68):  # 8 causal 2-hop edges
                sg = 1.0 if rng.random() > 0.5 else -1.0
                edges.append((t, g, REL_GENE_TISSUE, int(node_ancestry[t]), sg, float(rng.uniform(0.1, 1.0))))

        return num_nodes, feat_dim, node_features, node_type, node_ancestry, _make_edge_array(edges)

    @pytest.mark.parametrize("model_cls", [SignedHGTScorer, ChannelDecoupledSignedHGT])
    def test_exact_counterfactual_shifts_match_full_graph_on_hub_genes(self, model_cls):
        torch.manual_seed(42)
        num_nodes, feat_dim, node_features, node_type, node_ancestry, edges = self._build_hub_graph()
        ego_cache = EgoSubgraphCache(
            num_nodes, node_features, node_type, node_ancestry, edges,
            num_rel_types=4, max_neighbors_hop1=32, max_neighbors_hop2=16,
            causal_rel_types=CAUSAL_REL_TYPES,
        )

        kwargs = dict(
            in_dim=feat_dim, hidden_dim=32, num_heads=4,
            num_node_types=3, num_rel_types=4, num_ancestries=2, dropout=0.1,
        )
        if model_cls is ChannelDecoupledSignedHGT:
            kwargs["causal_rel_types"] = CAUSAL_REL_TYPES
        model = model_cls(**kwargs)
        model.freeze()

        device = torch.device("cpu")
        base_full, _ = predict_logits(
            model, node_features, node_type, edges, np.array([0, 1], dtype=np.int64), device
        )

        # Case 1: edge removal (skip_edges)
        skip_list = [
            (49, REL_GENE_TISSUE, int(node_ancestry[49])),
            (55, REL_GENE_TISSUE, int(node_ancestry[55])),
        ]
        local_rm = exact_counterfactual_logit_shifts(
            model, ego_cache, [0, 1], skip_edges=skip_list, device=device, batch_size=2
        )
        full_rm = []
        for idx, (dst, sk) in enumerate(zip([0, 1], skip_list)):
            e_pert = _apply_full_graph_edit(edges, dst, skip_edge=sk)
            pert_full, _ = predict_logits(model, node_features, node_type, e_pert, np.array([dst]), device)
            full_rm.append(float(pert_full[0] - base_full[idx]))
        assert np.max(np.abs(local_rm - np.array(full_rm, dtype=np.float32))) < 1e-5

        # Case 2: edge addition (extra_edges)
        extra_list = [
            (70, REL_GENE_TISSUE, int(node_ancestry[70]), -1.0, 1.75),
            (79, REL_GENE_DISEASE, int(node_ancestry[79]), 1.0, 1.25),
        ]
        local_add = exact_counterfactual_logit_shifts(
            model, ego_cache, [0, 1], extra_edges=extra_list, device=device, batch_size=2
        )
        full_add = []
        for idx, (dst, ex) in enumerate(zip([0, 1], extra_list)):
            e_pert = _apply_full_graph_edit(edges, dst, extra_edge=ex)
            pert_full, _ = predict_logits(model, node_features, node_type, e_pert, np.array([dst]), device)
            full_add.append(float(pert_full[0] - base_full[idx]))
        assert np.max(np.abs(local_add - np.array(full_add, dtype=np.float32))) < 1e-5

        # Case 3: simultaneous skip_edge + extra_edge (sign swap) on same hub node
        swap_extra = [
            (49, REL_GENE_TISSUE, int(node_ancestry[49]), -1.0, 2.1),
            (55, REL_GENE_TISSUE, int(node_ancestry[55]), 1.0, 1.9),
        ]
        local_swap = exact_counterfactual_logit_shifts(
            model, ego_cache, [0, 1], extra_edges=swap_extra, skip_edges=skip_list, device=device, batch_size=2
        )
        full_swap = []
        for idx, (dst, sk, ex) in enumerate(zip([0, 1], skip_list, swap_extra)):
            e_pert = _apply_full_graph_edit(edges, dst, extra_edge=ex, skip_edge=sk)
            pert_full, _ = predict_logits(model, node_features, node_type, e_pert, np.array([dst]), device)
            full_swap.append(float(pert_full[0] - base_full[idx]))
        assert np.max(np.abs(local_swap - np.array(full_swap, dtype=np.float32))) < 1e-5

    def test_extract_local_2hop_bounded_defaults_and_causal_h2_priority(self):
        num_nodes = 40
        feat_dim = 4
        node_features = np.zeros((num_nodes, feat_dim), dtype=np.float32)
        node_type = np.full(num_nodes, NODE_TISSUE, dtype=np.int64)
        node_type[0:2] = NODE_GENE
        node_ancestry = np.zeros(num_nodes, dtype=np.int64)

        # Gene 1 -> Gene 0 (1-hop), and into Gene 1: 20 high-beta structural edges + 4 lower-beta causal edges
        edges = [(1, 0, REL_GENE_GENE, ANC_EUR, 1.0, 1.0)]
        for i in range(2, 22):
            edges.append((i, 1, REL_GENE_GENE, ANC_EUR, 1.0, 5.0))
        for i in range(22, 26):
            edges.append((i, 1, REL_GENE_TISSUE, ANC_EUR, 1.0, 0.2))

        cache = EgoSubgraphCache(
            num_nodes, node_features, node_type, node_ancestry, _make_edge_array(edges),
            num_rel_types=4, max_neighbors_hop1=32, max_neighbors_hop2=6,
            causal_rel_types=CAUSAL_REL_TYPES,
        )

        # Default omitted max_h1/max_h2 keeps bounded self.max_h2=6 and prioritizes all 4 causal edges
        bounded = cache.extract_local_2hop_tensors([0])
        # 1 edge into center (1->0) + 6 capped 2-hop edges into node 1 = 7 edges total
        assert bounded["edge_src"].numel() == 7
        causal_in_batch = int((bounded["edge_rel"] == REL_GENE_TISSUE).sum().item())
        assert causal_in_batch == 4

        # Passing max_h1=None, max_h2=None disables capping and includes all 25 edges
        unbounded = cache.extract_local_2hop_tensors([0], max_h1=None, max_h2=None)
        assert unbounded["edge_src"].numel() == 25


class TestEmptyEdgeNorm1Continuity:
    def test_signed_hgt_layer_empty_edges_matches_isolated_node_in_nonempty_batch(self):
        torch.manual_seed(77)
        layer = SignedHGTLayer(
            hidden_dim=16, num_heads=4, num_node_types=3, num_rel_types=4, num_ancestries=2, dropout=0.1
        )
        layer.eval()
        # Give out_proj a non-trivial bias so skipping out_proj(0) would clearly diverge
        with torch.no_grad():
            layer.out_proj.bias.fill_(0.75)

        h = torch.randn(3, 16)
        node_type = torch.tensor([NODE_GENE, NODE_GENE, NODE_TISSUE], dtype=torch.long)

        # Empty-edge forward pass for node 0
        empty_l = torch.zeros(0, dtype=torch.long)
        empty_f = torch.zeros(0, dtype=torch.float32)
        out_empty = layer(h[:1], node_type[:1], empty_l, empty_l, empty_l, empty_l, empty_f, empty_f)

        # Non-empty batch where node 0 is isolated, while node 2 -> node 1 has an edge
        out_nonempty = layer(
            h,
            node_type,
            edge_src=torch.tensor([2], dtype=torch.long),
            edge_dst=torch.tensor([1], dtype=torch.long),
            edge_rel=torch.tensor([REL_GENE_TISSUE], dtype=torch.long),
            edge_anc=torch.tensor([ANC_EUR], dtype=torch.long),
            edge_sign=torch.tensor([1.0], dtype=torch.float32),
            edge_beta=torch.tensor([1.2], dtype=torch.float32),
        )

        diff = float((out_empty[0] - out_nonempty[0]).abs().max().item())
        assert diff < 1e-6

    def test_degree1_causal_gene_removal_matches_full_graph_and_smooth_as_beta_to_zero(self):
        torch.manual_seed(99)
        num_nodes = 6
        feat_dim = 8
        rng = np.random.default_rng(99)
        node_features = rng.normal(size=(num_nodes, feat_dim)).astype(np.float32)
        # 0: degree-1 causal gene, 1: PPI neighbor of 0, 2: another gene with its own causal edge,
        # 3, 4: tissues, 5: disease
        node_type = np.array(
            [NODE_GENE, NODE_GENE, NODE_GENE, NODE_TISSUE, NODE_TISSUE, NODE_DISEASE], dtype=np.int64
        )
        node_ancestry = np.array([0, 0, 0, ANC_EUR, ANC_SAS, ANC_EUR], dtype=np.int64)

        model = ChannelDecoupledSignedHGT(
            in_dim=feat_dim, hidden_dim=32, num_heads=4,
            num_node_types=3, num_rel_types=4, num_ancestries=2,
            causal_rel_types=CAUSAL_REL_TYPES, dropout=0.1,
        )
        with torch.no_grad():
            model.causal_layer1.out_proj.bias.fill_(0.5)
        model.freeze()
        device = torch.device("cpu")

        shifts_by_beta = []
        for beta_val in [1.0, 0.25, 1e-2, 1e-4, 1e-6]:
            edges = _make_edge_array([
                # Gene 0 has 1 PPI edge and 1 causal edge (removing it makes local c_src empty!)
                (1, 0, REL_GENE_GENE, ANC_EUR, 1.0, 1.0),
                (3, 0, REL_GENE_TISSUE, ANC_EUR, 1.0, beta_val),
                # Gene 2 keeps a causal edge in the full graph so full-graph c_src is non-empty
                (4, 2, REL_GENE_TISSUE, ANC_SAS, -1.0, 1.3),
            ])
            ego_cache = EgoSubgraphCache(
                num_nodes, node_features, node_type, node_ancestry, edges,
                num_rel_types=4, max_neighbors_hop1=32, max_neighbors_hop2=16,
                causal_rel_types=CAUSAL_REL_TYPES,
            )

            skip = [(3, REL_GENE_TISSUE, ANC_EUR)]
            local_delta = exact_counterfactual_logit_shifts(
                model, ego_cache, [0], skip_edges=skip, device=device, batch_size=1
            )
            full_base, _ = predict_logits(model, node_features, node_type, edges, np.array([0]), device)
            e_pert = _apply_full_graph_edit(edges, 0, skip_edge=skip[0])
            full_pert, _ = predict_logits(model, node_features, node_type, e_pert, np.array([0]), device)
            full_delta = float(full_pert[0] - full_base[0])

            assert abs(float(local_delta[0]) - full_delta) < 1e-5
            shifts_by_beta.append(float(local_delta[0]))

        # As beta -> 0, shifts should converge smoothly without wild oscillation
        assert abs(shifts_by_beta[-1] - shifts_by_beta[-2]) < 1e-3
