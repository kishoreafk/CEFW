"""Unit tests for base_scorer allocation cleanup and 2-hop mini-batch training/inference."""

from __future__ import annotations

import copy
from typing import Tuple

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from cefw_act.data.synthetic_oracle import EdgeArray
from cefw_act.models.base_scorer import (
    ChannelDecoupledSignedHGT,
    DEFAULT_BATCH_SIZE,
    IncomingGraphIndex,
    SignedHGTLayer,
    SignedHGTScorer,
    _resolve_batch_size,
    build_full_graph_tensors,
    predict_logits,
    predict_mc_dropout_probs,
    train_base_scorer,
)


def _make_synthetic_graph(
    num_nodes: int = 45,
    feat_dim: int = 12,
    num_edges: int = 240,
    num_node_types: int = 3,
    num_rel_types: int = 4,
    num_ancestries: int = 2,
    seed: int = 7,
) -> Tuple[np.ndarray, np.ndarray, EdgeArray, np.ndarray]:
    rng = np.random.default_rng(seed)
    node_features = rng.normal(size=(num_nodes, feat_dim)).astype(np.float32)
    node_type = rng.integers(0, num_node_types, size=num_nodes, dtype=np.int64)
    if num_edges > 0:
        src = rng.integers(0, num_nodes, size=num_edges, dtype=np.int64)
        dst = rng.integers(0, num_nodes, size=num_edges, dtype=np.int64)
        rel_type = rng.integers(0, num_rel_types, size=num_edges, dtype=np.int64)
        ancestry = rng.integers(0, num_ancestries, size=num_edges, dtype=np.int64)
        sign = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=num_edges)
        beta = rng.uniform(0.05, 2.0, size=num_edges).astype(np.float32)
    else:
        src = np.zeros(0, dtype=np.int64)
        dst = np.zeros(0, dtype=np.int64)
        rel_type = np.zeros(0, dtype=np.int64)
        ancestry = np.zeros(0, dtype=np.int64)
        sign = np.zeros(0, dtype=np.float32)
        beta = np.zeros(0, dtype=np.float32)

    edges = EdgeArray(
        src=src,
        dst=dst,
        rel_type=rel_type,
        ancestry=ancestry,
        sign=sign,
        beta=beta,
    )
    # Deterministic binary labels with both classes represented
    labels = (np.arange(num_nodes) % 2).astype(np.float32)
    return node_features, node_type, edges, labels


def _disable_all_dropout(model: nn.Module) -> None:
    for mod in model.modules():
        if isinstance(mod, nn.Dropout):
            mod.p = 0.0


def _reference_signed_hgt_layer_forward(
    layer: SignedHGTLayer,
    h: torch.Tensor,
    node_type: torch.Tensor,
    edge_src: torch.Tensor,
    edge_dst: torch.Tensor,
    edge_rel: torch.Tensor,
    edge_anc: torch.Tensor,
    edge_sign: torch.Tensor,
    edge_beta: torch.Tensor,
) -> torch.Tensor:
    """Pre-optimization reference implementation of SignedHGTLayer.forward."""
    N = h.shape[0]
    if edge_src.numel() == 0:
        return layer.norm2(h + layer.dropout(layer.ffn(h)))

    h_typed = h + layer.node_type_bias(node_type)
    Q = layer.q_proj(h_typed).view(N, layer.num_heads, layer.head_dim)
    K = layer.k_proj(h_typed).view(N, layer.num_heads, layer.head_dim)
    V = layer.v_proj(h_typed)

    anc_m = layer._anc_mask(h.dtype).view(1, layer.num_ancestries, 1)
    att_scale = layer.rel_att_scale_base[edge_rel] + (layer.rel_att_scale_anc_res * anc_m)[edge_rel, edge_anc]
    msg_scale = layer.rel_msg_scale_base[edge_rel] + (layer.rel_msg_scale_anc_res * anc_m)[edge_rel, edge_anc]
    msg_gate = layer.rel_msg_gate_base(edge_rel) + (layer.rel_msg_gate_anc_res * anc_m)[edge_rel, edge_anc]
    q_e = Q[edge_dst]
    k_e = K[edge_src]
    att = (q_e * k_e).sum(dim=-1) / (layer.head_dim ** 0.5)
    att = att * att_scale + 0.15 * torch.log1p(edge_beta.abs()).unsqueeze(-1)
    att_w = torch.sigmoid(att) * (0.35 + layer.beta_weight.abs() * edge_beta.unsqueeze(-1))

    signed_base = layer.sign_msg_proj(torch.ones_like(V[edge_src]) * msg_gate)
    src_val = (V[edge_src] * msg_scale) + signed_base
    msg = src_val * edge_sign.unsqueeze(-1)
    msg = (msg.view(-1, layer.num_heads, layer.head_dim) * att_w.unsqueeze(-1)).view(-1, layer.hidden_dim)
    msg = layer.dropout(msg)

    agg = torch.zeros_like(h)
    agg.index_add_(0, edge_dst, msg)
    deg = torch.zeros(N, 1, device=h.device, dtype=h.dtype)
    deg.index_add_(0, edge_dst, torch.ones(edge_dst.shape[0], 1, device=h.device, dtype=h.dtype))
    agg = agg / torch.sqrt(deg.clamp(min=1.0))

    h1 = layer.norm1(h + layer.dropout(layer.out_proj(agg)))
    return layer.norm2(h1 + layer.dropout(layer.ffn(h1)))


def _reference_direct_balance(
    num_nodes: int,
    num_rel_types: int,
    num_ancestries: int,
    edge_dst: torch.Tensor,
    edge_rel: torch.Tensor,
    edge_anc: torch.Tensor,
    edge_sign: torch.Tensor,
    edge_beta: torch.Tensor,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    ek_dim = num_rel_types * num_ancestries
    direct_bal = torch.zeros(num_nodes, ek_dim, device=device, dtype=dtype)
    if edge_dst.numel() > 0:
        ek = edge_rel * num_ancestries + edge_anc
        contrib = torch.zeros(edge_dst.shape[0], ek_dim, device=device, dtype=dtype)
        contrib.scatter_(1, ek.unsqueeze(-1), (edge_sign * edge_beta).unsqueeze(-1))
        direct_bal.index_add_(0, edge_dst, contrib)
    return direct_bal


def test_signed_hgt_layer_forward_and_grad_equivalence():
    torch.manual_seed(0)
    node_features, node_type, edges, _ = _make_synthetic_graph(
        num_nodes=30, feat_dim=16, num_edges=150, num_rel_types=3, num_ancestries=2, seed=11
    )
    g = build_full_graph_tensors(node_features, node_type, edges, torch.device("cpu"))

    layer_opt = SignedHGTLayer(hidden_dim=16, num_heads=4, num_rel_types=3, num_ancestries=2, dropout=0.0)
    layer_ref = copy.deepcopy(layer_opt)

    h_opt = g["x"].clone().requires_grad_(True)
    h_ref = g["x"].clone().requires_grad_(True)

    out_opt = layer_opt(
        h_opt, g["node_type"], g["edge_src"], g["edge_dst"],
        g["edge_rel"], g["edge_anc"], g["edge_sign"], g["edge_beta"],
    )
    out_ref = _reference_signed_hgt_layer_forward(
        layer_ref, h_ref, g["node_type"], g["edge_src"], g["edge_dst"],
        g["edge_rel"], g["edge_anc"], g["edge_sign"], g["edge_beta"],
    )

    torch.testing.assert_close(out_opt, out_ref, atol=1e-5, rtol=1e-5)

    out_opt.pow(2).mean().backward()
    out_ref.pow(2).mean().backward()

    torch.testing.assert_close(h_opt.grad, h_ref.grad, atol=1e-5, rtol=1e-5)
    for (name, p_opt), (_, p_ref) in zip(layer_opt.named_parameters(), layer_ref.named_parameters()):
        assert p_opt.grad is not None and p_ref.grad is not None, f"Missing grad for {name}"
        torch.testing.assert_close(p_opt.grad, p_ref.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("model_cls", [SignedHGTScorer, ChannelDecoupledSignedHGT])
def test_direct_balance_and_scorer_forward_grad_equivalence(model_cls):
    torch.manual_seed(1)
    node_features, node_type, edges, labels = _make_synthetic_graph(
        num_nodes=32, feat_dim=12, num_edges=180, num_rel_types=4, num_ancestries=2, seed=13
    )
    g = build_full_graph_tensors(node_features, node_type, edges, torch.device("cpu"))
    y = torch.from_numpy(labels)

    model = model_cls(in_dim=12, hidden_dim=16, num_heads=4, num_rel_types=4, num_ancestries=2, dropout=0.0)
    _disable_all_dropout(model)

    # Verify flat index_add_ direct balance matches scatter_+index_add_ reference
    N = g["x"].shape[0]
    ek_dim = model.num_rel_types * model.num_ancestries
    flat_bal = torch.zeros(N * ek_dim, dtype=g["x"].dtype)
    ek = g["edge_rel"] * model.num_ancestries + g["edge_anc"]
    flat_bal.index_add_(0, g["edge_dst"] * ek_dim + ek, g["edge_sign"] * g["edge_beta"])
    flat_bal = flat_bal.view(N, ek_dim)
    ref_bal = _reference_direct_balance(
        N, model.num_rel_types, model.num_ancestries,
        g["edge_dst"], g["edge_rel"], g["edge_anc"], g["edge_sign"], g["edge_beta"],
        g["x"].dtype, g["x"].device,
    )
    torch.testing.assert_close(flat_bal, ref_bal, atol=1e-6, rtol=1e-6)

    # Verify causal stats deg_c via bincount matches index_add_(ones_like)
    if isinstance(model, ChannelDecoupledSignedHGT):
        c_mask = model._causal_mask(g["edge_rel"])
        c_dst = g["edge_dst"][c_mask]
        c_anc = g["edge_anc"][c_mask]
        c_sign = g["edge_sign"][c_mask]
        c_beta = g["edge_beta"][c_mask]
        stats = model._compute_causal_stats(N, c_dst, c_anc, c_sign, c_beta, g["x"].dtype, g["x"].device)
        ref_deg = torch.zeros(N, dtype=g["x"].dtype)
        ref_deg.index_add_(0, c_dst, torch.ones_like(c_beta))
        torch.testing.assert_close(stats[:, 4], torch.log1p(ref_deg), atol=1e-6, rtol=1e-6)

    # Verify full forward + backward runs cleanly with finite gradients
    logits, emb = model.forward_subgraph(**g)
    loss = F.binary_cross_entropy_with_logits(logits, y)
    loss.backward()
    assert torch.isfinite(logits).all()
    assert torch.isfinite(emb).all()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Non-finite grad for {name}"


@pytest.mark.parametrize("model_cls", [SignedHGTScorer, ChannelDecoupledSignedHGT])
def test_full_graph_vs_minibatch_logit_and_gradient_parity(model_cls):
    torch.manual_seed(2)
    node_features, node_type, edges, labels = _make_synthetic_graph(
        num_nodes=50, feat_dim=10, num_edges=260, num_rel_types=4, num_ancestries=2, seed=21
    )
    device = torch.device("cpu")
    model_full = model_cls(in_dim=10, hidden_dim=16, num_heads=4, num_rel_types=4, num_ancestries=2, dropout=0.0)
    _disable_all_dropout(model_full)
    model_mb = copy.deepcopy(model_full)

    # Non-divisible batch size: 23 target genes with batch_size=7 (chunks of 7, 7, 7, 2)
    target_genes = np.arange(23, dtype=np.int64)
    y_all = torch.from_numpy(labels)

    # Full-graph forward + backward
    g = build_full_graph_tensors(node_features, node_type, edges, device)
    logits_full, emb_full = model_full.forward_subgraph(**g)
    tr_idx = torch.from_numpy(target_genes)
    loss_full = F.binary_cross_entropy_with_logits(logits_full[tr_idx], y_all[tr_idx])
    loss_full.backward()

    # Mini-batch 2-hop forward + accumulated backward
    graph_index = IncomingGraphIndex(node_features, node_type, edges)
    mb_logits_list = []
    mb_emb_list = []
    mb_loss_total = 0.0
    batch_size = 7
    for start in range(0, len(target_genes), batch_size):
        chunk = target_genes[start : start + batch_size]
        batch = graph_index.extract_2hop_batch(chunk, device=device)
        c_logits, c_emb = model_mb.forward_subgraph(**batch)
        mb_logits_list.append(c_logits.detach())
        mb_emb_list.append(c_emb.detach())
        c_loss = (
            F.binary_cross_entropy_with_logits(c_logits, y_all[chunk], reduction="sum")
            / float(len(target_genes))
        )
        c_loss.backward()
        mb_loss_total += float(c_loss.item())

    mb_logits = torch.cat(mb_logits_list, dim=0)
    mb_emb = torch.cat(mb_emb_list, dim=0)

    torch.testing.assert_close(mb_logits, logits_full[tr_idx].detach(), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(mb_emb, emb_full[tr_idx].detach(), atol=1e-5, rtol=1e-5)
    assert abs(mb_loss_total - float(loss_full.item())) < 1e-5

    for (name, p_full), (_, p_mb) in zip(model_full.named_parameters(), model_mb.named_parameters()):
        assert p_full.grad is not None and p_mb.grad is not None, f"Missing grad for {name}"
        torch.testing.assert_close(p_mb.grad, p_full.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("model_cls", [SignedHGTScorer, ChannelDecoupledSignedHGT])
def test_train_base_scorer_full_vs_minibatch_convergence_parity(model_cls):
    torch.manual_seed(3)
    node_features, node_type, edges, labels = _make_synthetic_graph(
        num_nodes=48, feat_dim=10, num_edges=220, num_rel_types=4, num_ancestries=2, seed=31
    )
    train_genes = np.arange(0, 23, dtype=np.int64)  # non-divisible by batch_size=7
    val_genes = np.arange(23, 36, dtype=np.int64)   # non-divisible by batch_size=7
    test_genes = np.arange(36, 48, dtype=np.int64)
    device = torch.device("cpu")

    m_full = model_cls(in_dim=10, hidden_dim=16, num_heads=4, num_rel_types=4, num_ancestries=2, dropout=0.0)
    _disable_all_dropout(m_full)
    m_mb = copy.deepcopy(m_full)
    m_thresh = copy.deepcopy(m_full)

    base_cfg = {"epochs": 10, "lr": 0.005, "weight_decay": 0.0005, "batch_size": 7}
    m_full, metrics_full = train_base_scorer(
        m_full, node_features, node_type, edges, train_genes, val_genes, labels,
        {**base_cfg, "force_minibatch": False}, device,
    )
    m_mb, metrics_mb = train_base_scorer(
        m_mb, node_features, node_type, edges, train_genes, val_genes, labels,
        {**base_cfg, "force_minibatch": True}, device,
    )
    m_thresh, metrics_thresh = train_base_scorer(
        m_thresh, node_features, node_type, edges, train_genes, val_genes, labels,
        {**base_cfg, "max_full_graph_edges": 10}, device,
    )

    assert metrics_mb == metrics_full
    assert metrics_thresh == metrics_full

    for (name, p_f), (_, p_m), (_, p_t) in zip(
        m_full.named_parameters(), m_mb.named_parameters(), m_thresh.named_parameters()
    ):
        assert not p_m.requires_grad, f"{name} should be frozen after training"
        torch.testing.assert_close(p_m, p_f, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(p_t, p_f, atol=1e-5, rtol=1e-5)

    logits_f, emb_f = predict_logits(m_full, node_features, node_type, edges, test_genes, device)
    logits_m, emb_m = predict_logits(
        m_mb, node_features, node_type, edges, test_genes, device, batch_size=5, force_minibatch=True
    )
    logits_t, emb_t = predict_logits(
        m_thresh, node_features, node_type, edges, test_genes, device, batch_size=5, max_full_graph_edges=10
    )
    np.testing.assert_allclose(logits_m, logits_f, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(emb_m, emb_f, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(logits_t, logits_f, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(emb_t, emb_f, atol=1e-5, rtol=1e-5)


def test_predict_mc_dropout_probs_full_and_minibatch():
    torch.manual_seed(4)
    node_features, node_type, edges, _ = _make_synthetic_graph(
        num_nodes=35, feat_dim=8, num_edges=160, num_rel_types=3, num_ancestries=2, seed=41
    )
    device = torch.device("cpu")
    node_indices = np.arange(11, dtype=np.int64)

    # Deterministic check with dropout=0.0: full-graph == minibatch
    model_det = SignedHGTScorer(in_dim=8, hidden_dim=16, num_heads=4, num_rel_types=3, num_ancestries=2, dropout=0.0)
    model_det.freeze()
    mc_full = predict_mc_dropout_probs(
        model_det, node_features, node_type, edges, node_indices, device, mc_samples=4
    )
    mc_mb = predict_mc_dropout_probs(
        model_det, node_features, node_type, edges, node_indices, device,
        mc_samples=4, batch_size=4, force_minibatch=True,
    )
    assert mc_mb.shape == (4, 11)
    assert not model_det.training
    np.testing.assert_allclose(mc_mb, mc_full, atol=1e-5, rtol=1e-5)

    # Stochastic check with dropout > 0
    model_stoch = SignedHGTScorer(in_dim=8, hidden_dim=16, num_heads=4, num_rel_types=3, num_ancestries=2, dropout=0.3)
    model_stoch.freeze()
    mc_stoch = predict_mc_dropout_probs(
        model_stoch, node_features, node_type, edges, node_indices, device,
        mc_samples=6, batch_size=4, max_full_graph_edges=10,
    )
    assert mc_stoch.shape == (6, 11)
    assert np.all((mc_stoch >= 0.0) & (mc_stoch <= 1.0))
    assert not model_stoch.training
    assert float(mc_stoch.std(axis=0).max()) > 0.0


@pytest.mark.parametrize("model_cls", [SignedHGTScorer, ChannelDecoupledSignedHGT])
def test_empty_graph_isolated_batches_and_edge_cases(model_cls):
    torch.manual_seed(5)
    node_features, node_type, empty_edges, labels = _make_synthetic_graph(
        num_nodes=20, feat_dim=8, num_edges=0, num_rel_types=4, num_ancestries=2, seed=51
    )
    device = torch.device("cpu")
    train_genes = np.arange(0, 10, dtype=np.int64)
    val_genes = np.arange(10, 16, dtype=np.int64)
    test_genes = np.arange(16, 20, dtype=np.int64)

    # Batch size fallback for omitted / None / zero / negative values
    assert _resolve_batch_size(None) == DEFAULT_BATCH_SIZE == 256
    assert _resolve_batch_size(0) == 256
    assert _resolve_batch_size(-16) == 256
    assert _resolve_batch_size(32) == 32

    model = model_cls(in_dim=8, hidden_dim=16, num_heads=4, num_rel_types=4, num_ancestries=2, dropout=0.0)
    _disable_all_dropout(model)
    model_mb = copy.deepcopy(model)

    # Empty graph training in both full-graph and forced mini-batch modes (with invalid batch_size <= 0)
    model, metrics_f = train_base_scorer(
        model, node_features, node_type, empty_edges, train_genes, val_genes, labels,
        {"epochs": 5, "force_minibatch": False}, device,
    )
    model_mb, metrics_mb = train_base_scorer(
        model_mb, node_features, node_type, empty_edges, train_genes, val_genes, labels,
        {"epochs": 5, "batch_size": 0, "force_minibatch": True}, device,
    )
    assert metrics_mb == metrics_f

    # Empty graph inference & duplicate center indices
    dup_idx = np.array([16, 17, 16, 19], dtype=np.int64)
    lf, hf = predict_logits(model, node_features, node_type, empty_edges, dup_idx, device)
    lm, hm = predict_logits(
        model_mb, node_features, node_type, empty_edges, dup_idx, device, batch_size=2, force_minibatch=True
    )
    np.testing.assert_allclose(lm, lf, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(hm, hf, atol=1e-5, rtol=1e-5)

    # Empty node_indices
    empty_idx = np.zeros(0, dtype=np.int64)
    le, he = predict_logits(
        model_mb, node_features, node_type, empty_edges, empty_idx, device, force_minibatch=True
    )
    assert le.shape == (0,)
    assert he.shape == (0, 16)
    mc_e = predict_mc_dropout_probs(
        model_mb, node_features, node_type, empty_edges, empty_idx, device, mc_samples=4, force_minibatch=True
    )
    assert mc_e.shape == (4, 0)

    # Isolated batch inside a non-empty graph (edges only among nodes 0..9, query nodes 16..19)
    partial_edges = EdgeArray(
        src=np.array([0, 1, 2, 3], dtype=np.int64),
        dst=np.array([1, 2, 3, 4], dtype=np.int64),
        rel_type=np.array([0, 1, 2, 3], dtype=np.int64),
        ancestry=np.array([0, 1, 0, 1], dtype=np.int64),
        sign=np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float32),
        beta=np.array([0.5, 0.8, 1.2, 0.3], dtype=np.float32),
    )
    lf_iso, hf_iso = predict_logits(model, node_features, node_type, partial_edges, test_genes, device)
    lm_iso, hm_iso = predict_logits(
        model_mb, node_features, node_type, partial_edges, test_genes, device, batch_size=2, force_minibatch=True
    )
    np.testing.assert_allclose(lm_iso, lf_iso, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(hm_iso, hf_iso, atol=1e-5, rtol=1e-5)
