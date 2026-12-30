"""Unit tests for SignedHGTLayer, ChannelDecoupledSignedHGT, and counterfactual shifts."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from cefw_act.data.ego_cache import EgoSubgraphCache
from cefw_act.data.synthetic_oracle import (
    EdgeArray,
    REL_GENE_DISEASE,
    REL_GENE_GENE,
    REL_GENE_TISSUE,
)
from cefw_act.models.base_scorer import (
    ChannelDecoupledSignedHGT,
    SignedHGTLayer,
    SignedHGTScorer,
    exact_counterfactual_logit_shifts,
)


def _empty_edges(device: torch.device = torch.device("cpu"), dtype: torch.dtype = torch.float32):
    empty_l = torch.empty(0, dtype=torch.long, device=device)
    empty_f = torch.empty(0, dtype=dtype, device=device)
    return empty_l, empty_l, empty_l, empty_l, empty_f, empty_f


def test_signed_hgt_layer_empty_edge_invariance():
    """Isolated nodes produce identical outputs in empty-edge vs. non-empty batches."""
    torch.manual_seed(0)
    layer = SignedHGTLayer(
        hidden_dim=16,
        num_heads=4,
        num_node_types=3,
        num_rel_types=4,
        num_ancestries=2,
        dropout=0.15,
    )
    # Use a clearly non-zero bias to ensure out_proj.bias + norm1 are exercised.
    with torch.no_grad():
        layer.out_proj.bias.fill_(0.75)
    layer.eval()

    h = torch.randn(3, 16)
    node_type = torch.tensor([0, 0, 1], dtype=torch.long)

    # Batch with zero edges
    out_empty = layer(h, node_type, *_empty_edges())

    # Batch with one edge targeting node 1 only; nodes 0 and 2 remain zero-degree
    edge_src = torch.tensor([2], dtype=torch.long)
    edge_dst = torch.tensor([1], dtype=torch.long)
    edge_rel = torch.tensor([REL_GENE_TISSUE], dtype=torch.long)
    edge_anc = torch.tensor([0], dtype=torch.long)
    edge_sign = torch.tensor([1.0], dtype=torch.float32)
    edge_beta = torch.tensor([1.2], dtype=torch.float32)

    out_non_empty = layer(h, node_type, edge_src, edge_dst, edge_rel, edge_anc, edge_sign, edge_beta)

    assert torch.allclose(out_empty[0], out_non_empty[0], atol=1e-6, rtol=0.0)
    assert torch.allclose(out_empty[2], out_non_empty[2], atol=1e-6, rtol=0.0)
    # Connected destination node should differ from the empty-edge output.
    assert not torch.allclose(out_empty[1], out_non_empty[1], atol=1e-4)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_signed_hgt_layer_empty_edge_preserves_dtype_and_device(dtype: torch.dtype):
    """Empty-edge forward preserves input dtype and device."""
    torch.manual_seed(1)
    layer = SignedHGTLayer(hidden_dim=8, num_heads=2, num_node_types=3, num_rel_types=4).to(dtype=dtype)
    layer.eval()

    h = torch.randn(2, 8, dtype=dtype)
    node_type = torch.tensor([0, 1], dtype=torch.long)
    out = layer(h, node_type, *_empty_edges(device=h.device, dtype=dtype))

    assert out.shape == h.shape
    assert out.dtype == dtype
    assert out.device == h.device


@pytest.mark.parametrize("model_cls", [SignedHGTScorer, ChannelDecoupledSignedHGT])
def test_exact_counterfactual_logit_shifts_zero_on_null_queries(model_cls):
    """Null queries in a mixed batch with causal edits must produce zero delta_eta."""
    torch.manual_seed(42)
    rng = np.random.default_rng(42)

    num_nodes = 5
    in_dim = 8
    node_features = rng.standard_normal((num_nodes, in_dim)).astype(np.float32)
    node_type = np.array([0, 0, 0, 1, 0], dtype=np.int64)
    node_ancestry = np.zeros(num_nodes, dtype=np.int64)

    # Graph contains only a structural PPI edge (zero causal edges in base_batch).
    edges = EdgeArray(
        src=np.array([4], dtype=np.int64),
        dst=np.array([2], dtype=np.int64),
        rel_type=np.array([REL_GENE_GENE], dtype=np.int64),
        ancestry=np.array([0], dtype=np.int64),
        sign=np.array([1.0], dtype=np.float32),
        beta=np.array([0.5], dtype=np.float32),
    )
    ego_cache = EgoSubgraphCache(
        num_nodes=num_nodes,
        node_features=node_features,
        node_type=node_type,
        node_ancestry=node_ancestry,
        edges=edges,
        num_rel_types=4,
        causal_rel_types=(REL_GENE_TISSUE, REL_GENE_DISEASE),
    )

    model = model_cls(
        in_dim=in_dim,
        hidden_dim=16,
        num_heads=4,
        num_node_types=3,
        num_rel_types=4,
        num_ancestries=2,
        dropout=0.15,
    )
    # Set explicit non-zero out_proj biases so any skipped out_proj/norm1 branch would diverge.
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, SignedHGTLayer):
                module.out_proj.bias.fill_(0.8)
    model.eval()

    # Node 0 and Node 2 receive null edits; Node 1 receives a causal eQTL edge.
    dst_nodes = [0, 1, 2]
    extra_edges = [
        None,
        (3, REL_GENE_TISSUE, 0, 1.0, 1.5),
        None,
    ]
    deltas = exact_counterfactual_logit_shifts(
        model=model,
        ego_cache=ego_cache,
        dst_nodes=dst_nodes,
        extra_edges=extra_edges,
        device=torch.device("cpu"),
        batch_size=128,
    )

    assert abs(float(deltas[0])) < 1e-6
    assert abs(float(deltas[2])) < 1e-6
    assert abs(float(deltas[1])) > 1e-5


def test_channel_decoupled_signed_hgt_default_causal_rel_types():
    """ChannelDecoupledSignedHGT defaults causal_rel_types to canonical (0, 1)."""
    model = ChannelDecoupledSignedHGT(in_dim=8)
    assert model.causal_rel_types == (0, 1)
    assert model.causal_rel_types == (REL_GENE_TISSUE, REL_GENE_DISEASE)

    edge_rel = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    mask = model._causal_mask(edge_rel)
    assert mask.tolist() == [True, True, False, False]
