"""Numerical parity and edge-case tests for GPU sync elimination and caching optimizations."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from cefw_act.acquisition.witness_policy import (
    _logit,
    _normal_cdf,
    _prob_in_interval,
    score_cefw_act_queries,
)
from cefw_act.data.synthetic_oracle import EdgeArray, QueryPoolMetadata
from cefw_act.models import base_scorer
from cefw_act.models.base_scorer import (
    ChannelDecoupledSignedHGT,
    SignedHGTScorer,
    build_full_graph_tensors,
    clear_full_graph_cache,
    predict_logits,
    predict_mc_dropout_probs,
    train_base_scorer,
)
from cefw_act.models.baselines_wm import (
    EMAGraphJEPA,
    evaluate_ema_jepa,
    train_ema_jepa_baseline,
)
from cefw_act.models.edit_world_model import (
    CEFWProbabilisticEnsemble,
    CEFWWorldModel,
    beta_nll_loss,
    evaluate_cefw_ensemble,
    evaluate_cefw_world_model,
    masked_infonce_loss,
    prepare_val_tensors,
    train_cefw_ensemble,
    train_cefw_world_model,
)


def _make_synthetic_replay_data(
    n_cls: int = 40,
    n_tr: int = 40,
    ego_dim: int = 16,
    num_rel: int = 3,
    seed: int = 0,
) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        "cls_xv": rng.normal(size=(n_cls, ego_dim)).astype(np.float32),
        "cls_xu": rng.normal(size=(n_cls, ego_dim)).astype(np.float32),
        "cls_rel": rng.integers(0, num_rel, size=(n_cls,), dtype=np.int64),
        "cls_anc": rng.integers(0, 2, size=(n_cls,), dtype=np.int64),
        "cls_outcome": rng.choice([-1, 0, 1], size=(n_cls,)).astype(np.int64),
        "tr_xv": rng.normal(size=(n_tr, ego_dim)).astype(np.float32),
        "tr_xv_full": rng.normal(size=(n_tr, ego_dim)).astype(np.float32),
        "tr_xu": rng.normal(size=(n_tr, ego_dim)).astype(np.float32),
        "tr_rel": rng.integers(0, num_rel, size=(n_tr,), dtype=np.int64),
        "tr_anc": rng.integers(0, 2, size=(n_tr,), dtype=np.int64),
        "tr_outcome": rng.choice([-1, 0, 1], size=(n_tr,)).astype(np.int64),
        "tr_delta_eta": rng.normal(scale=0.5, size=(n_tr,)).astype(np.float32),
    }


def _make_synthetic_graph(
    num_nodes: int = 24,
    in_dim: int = 12,
    num_edges: int = 60,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, EdgeArray]:
    rng = np.random.default_rng(seed)
    node_features = rng.normal(size=(num_nodes, in_dim)).astype(np.float32)
    node_type = rng.integers(0, 3, size=(num_nodes,), dtype=np.int64)
    edges = EdgeArray(
        src=rng.integers(0, num_nodes, size=(num_edges,), dtype=np.int64),
        dst=rng.integers(0, num_nodes, size=(num_edges,), dtype=np.int64),
        rel_type=rng.integers(0, 4, size=(num_edges,), dtype=np.int64),
        ancestry=rng.integers(0, 2, size=(num_edges,), dtype=np.int64),
        sign=rng.choice([-1.0, 1.0], size=(num_edges,)).astype(np.float32),
        beta=rng.uniform(0.1, 1.5, size=(num_edges,)).astype(np.float32),
    )
    return node_features, node_type, edges


class _DummyEgoCache:
    def __init__(self, ego_table: np.ndarray):
        self.ego_table = ego_table

    def get_ego_summaries(self, nodes: np.ndarray) -> np.ndarray:
        return self.ego_table[nodes]


@torch.no_grad()
def _reference_score_cefw_act_queries(
    wm: CEFWWorldModel,
    ego_cache: _DummyEgoCache,
    queries: QueryPoolMetadata,
    cand_genes: np.ndarray,
    cand_logits: np.ndarray,
    q_per_node: np.ndarray,
    top_k_mask: np.ndarray,
    delta_res_std: float,
    device: torch.device,
    batch_size: int = 1024,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Original scalar SciPy-erf reference implementation of score_cefw_act_queries."""
    wm.eval()
    m = len(queries)
    if m == 0:
        return np.zeros(0, dtype=np.float32), {}

    gene_to_pos = {int(g): i for i, g in enumerate(cand_genes)}
    dst_pos = np.array([gene_to_pos.get(int(d), -1) for d in queries.dst], dtype=np.int64)
    valid = dst_pos >= 0

    unique_nodes = np.unique(np.concatenate([queries.src, queries.dst]))
    node_to_u = {int(n): i for i, n in enumerate(unique_nodes)}
    ego_x = ego_cache.get_ego_summaries(unique_nodes)
    z_all = np.empty((len(unique_nodes), wm.embed_dim), dtype=np.float32)
    for start in range(0, len(unique_nodes), batch_size):
        end = min(start + batch_size, len(unique_nodes))
        xt = torch.from_numpy(ego_x[start:end]).to(device)
        z_all[start:end] = wm.encode(xt).cpu().numpy()
    z_all_t = torch.from_numpy(z_all).to(device)

    u_idx_all = np.array([node_to_u[int(n)] for n in queries.src], dtype=np.int64)
    v_idx_all = np.array([node_to_u[int(n)] for n in queries.dst], dtype=np.int64)

    scores = np.zeros(m, dtype=np.float32)
    pred_probs = np.zeros((m, 3), dtype=np.float32)
    pred_deltas = np.zeros((m, 3), dtype=np.float32)

    sigma = max(float(delta_res_std), 0.15)
    k_ref = min(50, len(cand_logits))
    top50_bdry_logit = float(np.sort(cand_logits)[-k_ref]) if k_ref > 0 else 0.0

    for start in range(0, m, batch_size):
        end = min(start + batch_size, m)
        zv = z_all_t[torch.from_numpy(v_idx_all[start:end]).to(device)]
        zu = z_all_t[torch.from_numpy(u_idx_all[start:end]).to(device)]
        rt = torch.from_numpy(queries.rel_type[start:end]).to(device)
        at = torch.from_numpy(queries.ancestry[start:end]).to(device)

        o_probs = F.softmax(wm.predict_outcome_logits(zv, zu, rt, at), dim=-1).cpu().numpy()
        pred_probs[start:end] = o_probs

        d_mat = np.zeros((end - start, 3), dtype=np.float32)
        for k_idx in range(3):
            ok = torch.full((end - start,), k_idx, dtype=torch.long, device=device)
            _, dh = wm.rollout(zv, zu, rt, at, ok)
            d_mat[:, k_idx] = dh.cpu().numpy()
        pred_deltas[start:end] = d_mat

        dp = dst_pos[start:end]
        for j in range(end - start):
            pos = dp[j]
            if pos < 0:
                continue
            q_v = float(q_per_node[pos])
            eta_v = float(cand_logits[pos])
            eta_after = eta_v + d_mat[j]

            amb_reduction = 0.0
            if q_v > 0.5:
                lo_logit = _logit(1.0 - q_v)
                hi_logit = _logit(q_v)
                p_amb_0 = float(_prob_in_interval(np.array([eta_v]), sigma, lo_logit, hi_logit)[0])
                p_amb_after = _prob_in_interval(eta_after, sigma, lo_logit, hi_logit)
                amb_reduction = max(float(np.sum(o_probs[j] * (p_amb_0 - p_amb_after))), 0.0)

            p_in_0 = float(1.0 - _normal_cdf(np.array([(top50_bdry_logit - eta_v) / sigma]))[0])
            p_in_after = 1.0 - _normal_cdf((top50_bdry_logit - eta_after) / sigma)
            exp_rank_flip = float(np.sum(o_probs[j] * np.abs(p_in_after - p_in_0)))

            exp_abs_shift = float(np.sum(o_probs[j] * np.abs(d_mat[j])))

            pool_w = 1.0 if top_k_mask[pos] else 0.20
            scores[start + j] = pool_w * (
                1.2 * amb_reduction + 3.0 * exp_rank_flip + 0.20 * exp_abs_shift
            )

    return scores, {"pred_probs": pred_probs, "pred_deltas": pred_deltas, "valid": valid}


@pytest.mark.parametrize("beta", [0.0, 0.5])
@pytest.mark.parametrize("nn_count", [0, 3, 4, 15])
def test_masked_beta_nll_loss_parity(beta: float, nn_count: int) -> None:
    torch.manual_seed(123)
    B = 24
    mask = torch.zeros(B, dtype=torch.bool)
    if nn_count > 0:
        mask[:nn_count] = True
        mask = mask[torch.randperm(B)]

    mu_base = torch.randn(B)
    lv_base = torch.randn(B).clamp(-6.0, 2.5)
    target = torch.randn(B)

    mu_m = mu_base.clone().requires_grad_(True)
    lv_m = lv_base.clone().requires_grad_(True)
    loss_masked = beta_nll_loss(mu_m, lv_m, target, beta=beta, mask=mask, min_count=4)
    loss_masked.backward()

    assert torch.isfinite(loss_masked)
    assert torch.isfinite(mu_m.grad).all()
    assert torch.isfinite(lv_m.grad).all()

    if nn_count >= 4:
        mu_r = mu_base.clone().requires_grad_(True)
        lv_r = lv_base.clone().requires_grad_(True)
        loss_ref = beta_nll_loss(mu_r[mask], lv_r[mask], target[mask], beta=beta)
        loss_ref.backward()

        assert torch.allclose(loss_masked, loss_ref, atol=1e-5, rtol=1e-5)
        assert torch.allclose(mu_m.grad, mu_r.grad, atol=1e-5, rtol=1e-5)
        assert torch.allclose(lv_m.grad, lv_r.grad, atol=1e-5, rtol=1e-5)
    else:
        assert loss_masked.item() == 0.0
        assert torch.equal(mu_m.grad, torch.zeros_like(mu_m))
        assert torch.equal(lv_m.grad, torch.zeros_like(lv_m))


@pytest.mark.parametrize("nn_count", [0, 1, 7, 8, 20])
def test_masked_infonce_loss_parity(nn_count: int) -> None:
    torch.manual_seed(456)
    B, D = 24, 32
    mask = torch.zeros(B, dtype=torch.bool)
    if nn_count > 0:
        mask[:nn_count] = True
        mask = mask[torch.randperm(B)]

    dz_pred_base = torch.randn(B, D)
    # Simulate rollout zeroing null rows
    dz_pred_base[~mask] = 0.0
    dz_true = torch.randn(B, D)

    dz_m = dz_pred_base.clone().requires_grad_(True)
    loss_masked = masked_infonce_loss(dz_m, dz_true, mask, temperature=0.12, min_count=8)
    loss_masked.backward()

    assert torch.isfinite(loss_masked)
    assert torch.isfinite(dz_m.grad).all()

    if nn_count >= 8:
        dz_r = dz_pred_base.clone().requires_grad_(True)
        zp_n = F.normalize(dz_r[mask], dim=-1)
        zt_n = F.normalize(dz_true[mask], dim=-1)
        sim_mat = (zp_n @ zt_n.T) / 0.12
        tgt_idx = torch.arange(sim_mat.shape[0])
        loss_ref = 0.5 * (F.cross_entropy(sim_mat, tgt_idx) + F.cross_entropy(sim_mat.T, tgt_idx))
        loss_ref.backward()

        assert torch.allclose(loss_masked, loss_ref, atol=1e-5, rtol=1e-5)
        assert torch.allclose(dz_m.grad, dz_r.grad, atol=1e-5, rtol=1e-5)
        assert torch.equal(dz_m.grad[~mask], torch.zeros_like(dz_m.grad[~mask]))
    else:
        assert loss_masked.item() == 0.0
        assert torch.equal(dz_m.grad, torch.zeros_like(dz_m))


def test_masked_infonce_loss_empty_batch() -> None:
    dz_p = torch.zeros((0, 16), requires_grad=True)
    dz_t = torch.zeros((0, 16))
    mask = torch.zeros((0,), dtype=torch.bool)
    loss = masked_infonce_loss(dz_p, dz_t, mask)
    assert loss.item() == 0.0
    assert torch.isfinite(loss)


def test_preuploaded_val_tensors_parity_and_training() -> None:
    device = torch.device("cpu")
    train_data = _make_synthetic_replay_data(n_cls=32, n_tr=32, ego_dim=12, seed=1)
    val_data = _make_synthetic_replay_data(n_cls=24, n_tr=24, ego_dim=12, seed=2)
    vt = prepare_val_tensors(val_data, device)

    torch.manual_seed(7)
    wm = CEFWWorldModel(ego_dim=12, embed_dim=16, hidden_dim=32, num_rel_types=3, num_ancestries=2)
    m_plain = evaluate_cefw_world_model(wm, val_data, device)
    m_pre = evaluate_cefw_world_model(wm, val_data, device, val_tensors=vt)
    assert m_plain == m_pre

    wm_trained, logs = train_cefw_world_model(
        wm, train_data, val_data, {"epochs": 2, "batch_size": 16}, device
    )
    assert "train_mse" in logs and "recall_at_10" in logs
    assert np.isfinite(logs["train_mse"])

    torch.manual_seed(8)
    ens = CEFWProbabilisticEnsemble(
        ego_dim=12, num_members=2, embed_dim=16, hidden_dim=32, num_rel_types=3, num_ancestries=2
    )
    e_plain = evaluate_cefw_ensemble(ens, val_data, device)
    e_pre = evaluate_cefw_ensemble(ens, val_data, device, val_tensors=vt)
    assert e_plain == e_pre

    _, ens_audit = train_cefw_ensemble(
        ens,
        train_data,
        val_data,
        {"ens_epochs": 2, "ens_batch_size": 16, "ens_eval_every": 2},
        device,
        base_seed=11,
    )
    assert ens_audit["num_members"] == 2
    assert len(ens_audit["member_recall_at_10"]) == 2

    torch.manual_seed(9)
    jepa = EMAGraphJEPA(ego_dim=12, embed_dim=16, hidden_dim=32, num_rel_types=3, num_ancestries=2)
    j_plain = evaluate_ema_jepa(jepa, val_data, device)
    j_pre = evaluate_ema_jepa(jepa, val_data, device, val_tensors=vt)
    assert j_plain == j_pre

    _, j_metrics = train_ema_jepa_baseline(
        jepa, train_data, val_data, {"epochs": 2, "batch_size": 16}, device
    )
    assert "recall_at_10" in j_metrics


def test_presplit_forward_subgraph_parity() -> None:
    device = torch.device("cpu")
    torch.manual_seed(21)
    model = ChannelDecoupledSignedHGT(
        in_dim=12, hidden_dim=16, num_heads=4, num_node_types=3, num_rel_types=4, num_ancestries=2
    ).to(device)
    model.eval()

    nf, nt, edges = _make_synthetic_graph(num_nodes=20, in_dim=12, num_edges=50, seed=3)
    g = build_full_graph_tensors(nf, nt, edges, device)
    split_edges = model.split_graph_edges(
        g["edge_src"], g["edge_dst"], g["edge_rel"],
        g["edge_anc"], g["edge_sign"], g["edge_beta"],
    )

    with torch.no_grad():
        logits_ref, h_ref = model.forward_subgraph(
            g["x"], g["node_type"], g["edge_src"], g["edge_dst"],
            g["edge_rel"], g["edge_anc"], g["edge_sign"], g["edge_beta"],
        )
        logits_pre, h_pre = model.forward_subgraph(
            g["x"], g["node_type"], g["edge_src"], g["edge_dst"],
            g["edge_rel"], g["edge_anc"], g["edge_sign"], g["edge_beta"],
            split_edges=split_edges,
        )
    assert torch.allclose(logits_pre, logits_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(h_pre, h_ref, atol=1e-5, rtol=1e-5)

    # Empty edges case
    empty_edges = edges.subset(np.zeros(0, dtype=np.int64))
    g_empty = build_full_graph_tensors(nf, nt, empty_edges, device)
    split_empty = model.split_graph_edges(
        g_empty["edge_src"], g_empty["edge_dst"], g_empty["edge_rel"],
        g_empty["edge_anc"], g_empty["edge_sign"], g_empty["edge_beta"],
    )
    with torch.no_grad():
        l_e_ref, h_e_ref = model.forward_subgraph(
            g_empty["x"], g_empty["node_type"], g_empty["edge_src"], g_empty["edge_dst"],
            g_empty["edge_rel"], g_empty["edge_anc"], g_empty["edge_sign"], g_empty["edge_beta"],
        )
        l_e_pre, h_e_pre = model.forward_subgraph(
            g_empty["x"], g_empty["node_type"], g_empty["edge_src"], g_empty["edge_dst"],
            g_empty["edge_rel"], g_empty["edge_anc"], g_empty["edge_sign"], g_empty["edge_beta"],
            split_edges=split_empty,
        )
    assert torch.allclose(l_e_pre, l_e_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(h_e_pre, h_e_ref, atol=1e-5, rtol=1e-5)

    # train_base_scorer works for both ChannelDecoupledSignedHGT and SignedHGTScorer
    labels = np.array([i % 2 for i in range(20)], dtype=np.float32)
    train_genes = np.arange(0, 10, dtype=np.int64)
    val_genes = np.arange(10, 20, dtype=np.int64)
    _, m_cd = train_base_scorer(
        ChannelDecoupledSignedHGT(in_dim=12, hidden_dim=16, num_heads=4, num_rel_types=4),
        nf, nt, edges, train_genes, val_genes, labels, {"epochs": 3}, device,
    )
    _, m_s = train_base_scorer(
        SignedHGTScorer(in_dim=12, hidden_dim=16, num_heads=4, num_rel_types=4),
        nf, nt, edges, train_genes, val_genes, labels, {"epochs": 3}, device,
    )
    assert "val_auroc" in m_cd and "val_auroc" in m_s


def test_bounded_graph_cache_and_predict_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    clear_full_graph_cache()
    device = torch.device("cpu")
    torch.manual_seed(33)
    model = ChannelDecoupledSignedHGT(
        in_dim=12, hidden_dim=16, num_heads=4, num_node_types=3, num_rel_types=4, num_ancestries=2
    ).to(device)
    model.freeze()

    nf, nt, edges = _make_synthetic_graph(num_nodes=24, in_dim=12, num_edges=50, seed=4)
    idx_a = np.array([0, 2, 5, 9], dtype=np.int64)
    idx_b = np.array([1, 3, 7, 11], dtype=np.int64)

    # Compute uncached reference directly
    g_ref = build_full_graph_tensors(nf, nt, edges, device)
    with torch.no_grad():
        all_logits_ref, all_h_ref = model.forward_subgraph(
            g_ref["x"], g_ref["node_type"], g_ref["edge_src"], g_ref["edge_dst"],
            g_ref["edge_rel"], g_ref["edge_anc"], g_ref["edge_sign"], g_ref["edge_beta"],
        )

    build_calls = 0
    orig_build = base_scorer.build_full_graph_tensors

    def counting_build(*args, **kwargs):
        nonlocal build_calls
        build_calls += 1
        return orig_build(*args, **kwargs)

    monkeypatch.setattr(base_scorer, "build_full_graph_tensors", counting_build)

    l_a, h_a = predict_logits(model, nf, nt, edges, idx_a, device)
    l_b, h_b = predict_logits(model, nf, nt, edges, idx_b, device)
    assert build_calls == 1
    assert len(base_scorer._FULL_GRAPH_CACHE) == 1
    assert np.allclose(l_a, all_logits_ref[idx_a].numpy(), atol=1e-5, rtol=1e-5)
    assert np.allclose(h_a, all_h_ref[idx_a].numpy(), atol=1e-5, rtol=1e-5)
    assert np.allclose(l_b, all_logits_ref[idx_b].numpy(), atol=1e-5, rtol=1e-5)

    # MC dropout reuses cached graph and matches seeded forward passes
    torch.manual_seed(99)
    mc_cached = predict_mc_dropout_probs(model, nf, nt, edges, idx_a, device, mc_samples=4)
    assert build_calls == 1
    assert mc_cached.shape == (4, len(idx_a))

    torch.manual_seed(99)
    model.train()
    ref_mc = []
    with torch.no_grad():
        for _ in range(4):
            lg, _ = model.forward_subgraph(
                g_ref["x"], g_ref["node_type"], g_ref["edge_src"], g_ref["edge_dst"],
                g_ref["edge_rel"], g_ref["edge_anc"], g_ref["edge_sign"], g_ref["edge_beta"],
            )
            ref_mc.append(torch.sigmoid(lg[idx_a]).numpy())
    model.eval()
    assert np.allclose(mc_cached, np.stack(ref_mc, axis=0), atol=1e-5, rtol=1e-5)

    # Adding an edge via concat creates a new EdgeArray and triggers cache miss
    extra = EdgeArray(
        src=np.array([0], dtype=np.int64),
        dst=np.array([2], dtype=np.int64),
        rel_type=np.array([1], dtype=np.int64),
        ancestry=np.array([1], dtype=np.int64),
        sign=np.array([1.0], dtype=np.float32),
        beta=np.array([2.5], dtype=np.float32),
    )
    edges2 = edges.concat(extra)
    l_a2, _ = predict_logits(model, nf, nt, edges2, idx_a, device)
    assert build_calls == 2
    assert len(base_scorer._FULL_GRAPH_CACHE) == 2

    g_ref2 = orig_build(nf, nt, edges2, device)
    with torch.no_grad():
        lg2_ref, _ = model.forward_subgraph(
            g_ref2["x"], g_ref2["node_type"], g_ref2["edge_src"], g_ref2["edge_dst"],
            g_ref2["edge_rel"], g_ref2["edge_anc"], g_ref2["edge_sign"], g_ref2["edge_beta"],
        )
    assert np.allclose(l_a2, lg2_ref[idx_a].numpy(), atol=1e-5, rtol=1e-5)

    # Bounded cache size <= 4
    cur = edges2
    for _ in range(5):
        cur = cur.concat(extra)
        predict_logits(model, nf, nt, cur, idx_a, device)
    assert len(base_scorer._FULL_GRAPH_CACHE) == base_scorer._FULL_GRAPH_CACHE_MAX_ENTRIES == 4
    clear_full_graph_cache()


def test_score_cefw_act_queries_vectorized_parity() -> None:
    device = torch.device("cpu")
    torch.manual_seed(77)
    rng = np.random.default_rng(77)

    num_nodes = 40
    ego_dim = 12
    wm = CEFWWorldModel(ego_dim=ego_dim, embed_dim=16, hidden_dim=32, num_rel_types=3, num_ancestries=2)
    wm.eval()
    ego_cache = _DummyEgoCache(rng.normal(size=(num_nodes, ego_dim)).astype(np.float32))

    # Candidate genes are a subset of nodes so some queries have invalid dst_pos == -1
    cand_genes = np.arange(0, 20, dtype=np.int64)
    cand_logits = rng.normal(scale=1.5, size=(20,)).astype(np.float32)
    q_per_node = np.linspace(0.3, 0.99999, 20).astype(np.float32)
    q_per_node[5] = 0.5  # exact boundary q_v == 0.5
    top_k_mask = np.array([i % 2 == 0 for i in range(20)], dtype=bool)

    m = 25
    dst_nodes = np.concatenate([
        rng.integers(0, 20, size=(20,), dtype=np.int64),
        np.array([25, 30, 35, 38, 39], dtype=np.int64),  # invalid dst nodes
    ])
    queries = QueryPoolMetadata(
        query_id=np.arange(m, dtype=np.int64),
        src=rng.integers(0, num_nodes, size=(m,), dtype=np.int64),
        dst=dst_nodes,
        rel_type=rng.integers(0, 3, size=(m,), dtype=np.int64),
        ancestry=rng.integers(0, 2, size=(m,), dtype=np.int64),
        prior_strength=np.ones(m, dtype=np.float32),
    )

    scores_vec, info_vec = score_cefw_act_queries(
        wm, ego_cache, queries, cand_genes, cand_logits, q_per_node, top_k_mask,
        delta_res_std=0.25, device=device, batch_size=7,
    )
    scores_ref, info_ref = _reference_score_cefw_act_queries(
        wm, ego_cache, queries, cand_genes, cand_logits, q_per_node, top_k_mask,
        delta_res_std=0.25, device=device, batch_size=7,
    )

    assert np.allclose(scores_vec, scores_ref, atol=1e-5, rtol=1e-5)
    assert np.allclose(info_vec["pred_probs"], info_ref["pred_probs"], atol=1e-5, rtol=1e-5)
    assert np.allclose(info_vec["pred_deltas"], info_ref["pred_deltas"], atol=1e-5, rtol=1e-5)
    assert np.array_equal(info_vec["valid"], info_ref["valid"])
    # Invalid destination nodes must have exact 0 score
    assert np.all(scores_vec[~info_vec["valid"]] == 0.0)

    # Empty query pool edge case
    empty_queries = QueryPoolMetadata(
        query_id=np.zeros(0, dtype=np.int64),
        src=np.zeros(0, dtype=np.int64),
        dst=np.zeros(0, dtype=np.int64),
        rel_type=np.zeros(0, dtype=np.int64),
        ancestry=np.zeros(0, dtype=np.int64),
        prior_strength=np.zeros(0, dtype=np.float32),
    )
    s_empty, i_empty = score_cefw_act_queries(
        wm, ego_cache, empty_queries, cand_genes, cand_logits, q_per_node, top_k_mask,
        delta_res_std=0.25, device=device,
    )
    assert len(s_empty) == 0 and i_empty == {}

    # Empty candidate genes edge case
    s_nocand, i_nocand = score_cefw_act_queries(
        wm, ego_cache, queries, np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32),
        np.zeros(0, dtype=np.float32), np.zeros(0, dtype=bool),
        delta_res_std=0.25, device=device,
    )
    assert s_nocand.shape == (m,) and np.all(s_nocand == 0.0)
    assert not np.any(i_nocand["valid"])


def test_full_graph_cache_no_stale_hit_on_id_reuse_or_shared_src() -> None:
    """Regression: _FULL_GRAPH_CACHE must not return stale tensors when temp EdgeArrays are freed or share src."""
    clear_full_graph_cache()
    device = torch.device("cpu")
    torch.manual_seed(42)
    x = np.random.default_rng(0).normal(size=(10, 16)).astype(np.float32)
    nt = np.zeros(10, dtype=np.int64)
    model = ChannelDecoupledSignedHGT(
        in_dim=16, hidden_dim=32, num_heads=4, num_node_types=3,
        num_rel_types=4, num_ancestries=2, causal_rel_types=(1, 2), dropout=0.0,
    ).to(device)
    model.freeze()

    e1 = EdgeArray(
        src=np.array([1, 2], dtype=np.int64),
        dst=np.array([0, 0], dtype=np.int64),
        rel_type=np.array([1, 1], dtype=np.int64),
        ancestry=np.array([0, 0], dtype=np.int64),
        sign=np.array([1.0, 1.0], dtype=np.float32),
        beta=np.array([1.0, 1.0], dtype=np.float32),
    )
    l1, _ = predict_logits(model, x, nt, e1, np.array([0]), device)
    e1_src_id = id(e1.src)

    # Case 1: New EdgeArray sharing src with e1 but with flipped sign must miss cache
    e_flipped = EdgeArray(
        src=e1.src,
        dst=e1.dst,
        rel_type=e1.rel_type,
        ancestry=e1.ancestry,
        sign=np.array([-1.0, -1.0], dtype=np.float32),
        beta=e1.beta,
    )
    l_flip_cached, _ = predict_logits(model, x, nt, e_flipped, np.array([0]), device)
    clear_full_graph_cache()
    l_flip_ref, _ = predict_logits(model, x, nt, e_flipped, np.array([0]), device)
    assert np.allclose(l_flip_cached, l_flip_ref, atol=1e-6)
    assert abs(float(l_flip_ref[0]) - float(l1[0])) > 1e-2

    # Case 2: Dropping e1 while cached must not allow a newly allocated array to recycle e1_src_id
    clear_full_graph_cache()
    predict_logits(model, x, nt, e1, np.array([0]), device)
    del e1, e_flipped
    new_arrays = [np.array([3, 4], dtype=np.int64) for _ in range(16)]
    assert all(id(a) != e1_src_id for a in new_arrays)

    e2 = EdgeArray(
        src=new_arrays[0],
        dst=np.array([0, 0], dtype=np.int64),
        rel_type=np.array([1, 1], dtype=np.int64),
        ancestry=np.array([0, 0], dtype=np.int64),
        sign=np.array([-1.0, -1.0], dtype=np.float32),
        beta=np.array([1.0, 1.0], dtype=np.float32),
    )
    l2_cached, _ = predict_logits(model, x, nt, e2, np.array([0]), device)
    clear_full_graph_cache()
    l2_ref, _ = predict_logits(model, x, nt, e2, np.array([0]), device)
    assert np.allclose(l2_cached, l2_ref, atol=1e-6)
    clear_full_graph_cache()

