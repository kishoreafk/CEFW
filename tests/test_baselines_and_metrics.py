"""Unit tests for GO-CBED posterior training, outcome-conditioned EMA Graph-JEPA, and tie-aware Recall@k."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import numpy as np
import pytest
import torch

from cefw_act.acquisition.witness_policy import score_jepa_queries
from cefw_act.models.baselines_wm import (
    EMAGraphJEPA,
    VariationalEIGProxy,
    online_update_go_cbed,
    train_ema_jepa_baseline,
    train_go_cbed_proxy,
)
from cefw_act.models.edit_world_model import compute_retrieval_recall_at_k


def _make_synthetic_replay(
    n_cls: int = 64,
    n_tr: int = 64,
    ego_dim: int = 24,
    num_rel_types: int = 3,
    num_ancestries: int = 2,
    seed: int = 0,
):
    rng = np.random.default_rng(seed)
    cls_xv = rng.normal(size=(n_cls, ego_dim)).astype(np.float32)
    cls_xu = rng.normal(size=(n_cls, ego_dim)).astype(np.float32)
    cls_rel = rng.integers(0, num_rel_types, size=n_cls, dtype=np.int64)
    cls_anc = rng.integers(0, num_ancestries, size=n_cls, dtype=np.int64)
    cls_outcome = rng.choice([-1, 0, 1], size=n_cls).astype(np.int64)

    tr_xv = rng.normal(size=(n_tr, ego_dim)).astype(np.float32)
    tr_xu = rng.normal(size=(n_tr, ego_dim)).astype(np.float32)
    tr_rel = rng.integers(0, num_rel_types, size=n_tr, dtype=np.int64)
    tr_anc = rng.integers(0, num_ancestries, size=n_tr, dtype=np.int64)
    tr_outcome = rng.choice([-1, 0, 1], size=n_tr).astype(np.int64)
    # Distinct post-edit ego features conditioned on outcome sign
    shift = (tr_outcome[:, None].astype(np.float32)) * (0.3 * tr_xu)
    tr_xv_full = (tr_xv + shift).astype(np.float32)
    tr_delta_eta = (tr_outcome.astype(np.float32) * 0.5 + rng.normal(0.0, 0.05, size=n_tr)).astype(np.float32)

    return {
        "cls_xv": cls_xv,
        "cls_xu": cls_xu,
        "cls_rel": cls_rel,
        "cls_anc": cls_anc,
        "cls_outcome": cls_outcome,
        "tr_xv": tr_xv,
        "tr_xv_full": tr_xv_full,
        "tr_xu": tr_xu,
        "tr_rel": tr_rel,
        "tr_anc": tr_anc,
        "tr_outcome": tr_outcome,
        "tr_delta_eta": tr_delta_eta,
    }


def test_go_cbed_train_posterior_heads_receive_gradients():
    """After 1 step of train_go_cbed_proxy, out_emb and post_delta must have finite non-zero gradients."""
    torch.manual_seed(42)
    ego_dim = 24
    data = _make_synthetic_replay(n_cls=32, n_tr=32, ego_dim=ego_dim, seed=42)
    rng = np.random.default_rng(42)
    gene_ego = rng.normal(size=(40, ego_dim)).astype(np.float32)
    gene_y = rng.integers(0, 2, size=40).astype(np.float32)

    model = VariationalEIGProxy(ego_dim=ego_dim, latent_dim=16, hidden_dim=32)
    train_go_cbed_proxy(
        model,
        data,
        gene_ego,
        gene_y,
        cfg={"lr": 0.003, "epochs": 1, "batch_size": 32, "beta_kl": 0.05},
        device=torch.device("cpu"),
    )

    assert model.out_emb.weight.grad is not None
    out_grad_norm = float(model.out_emb.weight.grad.norm().item())
    assert np.isfinite(out_grad_norm) and out_grad_norm > 0.0

    for name, param in model.post_delta.named_parameters():
        assert param.grad is not None, f"post_delta.{name}.grad is None"
        gnorm = float(param.grad.norm().item())
        assert np.isfinite(gnorm) and gnorm > 0.0, f"post_delta.{name} grad norm={gnorm}"


def test_go_cbed_online_update_with_and_without_xv_post():
    """online_update_go_cbed trains out_emb & post_delta when xv_post is provided and stays backward compatible."""
    torch.manual_seed(7)
    ego_dim = 24
    rng = np.random.default_rng(7)
    xv = rng.normal(size=(16, ego_dim)).astype(np.float32)
    xu = rng.normal(size=(16, ego_dim)).astype(np.float32)
    rel = rng.integers(0, 3, size=16, dtype=np.int64)
    anc = rng.integers(0, 2, size=16, dtype=np.int64)
    outcomes = np.array([-1, 0, 1] * 5 + [1], dtype=np.int64)
    xv_post = (xv + outcomes[:, None].astype(np.float32) * 0.25 * xu).astype(np.float32)

    # 1. With xv_post -> out_emb and post_delta must have finite non-zero gradients
    model = VariationalEIGProxy(ego_dim=ego_dim, latent_dim=16, hidden_dim=32)
    online_update_go_cbed(
        model, xv, xu, rel, anc, outcomes, steps=1, device=torch.device("cpu"), xv_post=xv_post
    )

    assert model.out_emb.weight.grad is not None
    out_grad_norm = float(model.out_emb.weight.grad.norm().item())
    assert np.isfinite(out_grad_norm) and out_grad_norm > 0.0

    for name, param in model.post_delta.named_parameters():
        assert param.grad is not None, f"post_delta.{name}.grad is None"
        gnorm = float(param.grad.norm().item())
        assert np.isfinite(gnorm) and gnorm > 0.0, f"post_delta.{name} grad norm={gnorm}"

    # 2. Backward compatibility without xv_post
    model_compat = VariationalEIGProxy(ego_dim=ego_dim, latent_dim=16, hidden_dim=32)
    online_update_go_cbed(model_compat, xv, xu, rel, anc, outcomes, steps=2, device=torch.device("cpu"))


def test_recall_at_k_collapse_resistance_and_orthonormal():
    """compute_retrieval_recall_at_k resists constant/zero collapse and scores 1.0 on orthonormal identity."""
    n, d, k = 300, 64, 10
    chance = k / n

    # Constant non-zero embeddings
    const = np.ones((n, d), dtype=np.float32) * 3.14
    r_const = compute_retrieval_recall_at_k(const, const, k=k)
    assert r_const <= chance + 1e-9
    assert np.isclose(r_const, chance, atol=1e-6)

    # All-zero embeddings
    zeros = np.zeros((n, d), dtype=np.float32)
    r_zero = compute_retrieval_recall_at_k(zeros, zeros, k=k)
    assert r_zero <= chance + 1e-9
    assert np.isclose(r_zero, chance, atol=1e-6)

    # Identity-matched orthonormal embeddings (N=64, D=64)
    rng = np.random.default_rng(123)
    q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    r_ortho = compute_retrieval_recall_at_k(q, q, k=k)
    assert np.isclose(r_ortho, 1.0, atol=1e-9)

    # Non-finite and empty guards
    bad = q.copy()
    bad[0, 0] = np.nan
    assert compute_retrieval_recall_at_k(bad, q, k=k) == 0.0
    bad_inf = q.copy()
    bad_inf[0, 0] = np.inf
    assert compute_retrieval_recall_at_k(q, bad_inf, k=k) == 0.0
    assert compute_retrieval_recall_at_k(np.zeros((0, d)), np.zeros((0, d)), k=k) == 0.0


def test_jepa_predict_latent_outcome_conditioning():
    """EMAGraphJEPA.predict_latent produces distinct predictions for outcome_idx=0 vs 2 and supports None."""
    torch.manual_seed(99)
    model = EMAGraphJEPA(ego_dim=24, embed_dim=32, hidden_dim=64)
    model.eval()
    bs = 12
    z_v = torch.randn(bs, 32)
    z_u = torch.randn(bs, 32)
    rel = torch.zeros(bs, dtype=torch.long)
    anc = torch.zeros(bs, dtype=torch.long)

    o_neg = torch.zeros(bs, dtype=torch.long)  # outcome -1 -> idx 0
    o_pos = torch.full((bs,), 2, dtype=torch.long)  # outcome +1 -> idx 2

    pred_neg = model.predict_latent(z_v, z_u, rel, anc, o_neg)
    pred_pos = model.predict_latent(z_v, z_u, rel, anc, o_pos)
    pred_none = model.predict_latent(z_v, z_u, rel, anc)

    assert pred_neg.shape == (bs, 32)
    assert pred_pos.shape == (bs, 32)
    assert pred_none.shape == (bs, 32)
    diff = float((pred_pos - pred_neg).norm(dim=-1).mean().item())
    assert diff > 1e-3, f"Expected distinct predictions for opposite outcomes, got mean L2 diff {diff}"


def test_jepa_train_and_score_queries():
    """train_ema_jepa_baseline trains out_emb and score_jepa_queries returns finite marginalized scores."""
    torch.manual_seed(11)
    ego_dim = 24
    tr_data = _make_synthetic_replay(n_cls=48, n_tr=64, ego_dim=ego_dim, seed=11)
    va_data = _make_synthetic_replay(n_cls=24, n_tr=32, ego_dim=ego_dim, seed=12)

    model = EMAGraphJEPA(ego_dim=ego_dim, embed_dim=32, hidden_dim=64)
    init_out_w = model.out_emb.weight.detach().clone()
    model, metrics = train_ema_jepa_baseline(
        model, tr_data, va_data, cfg={"lr": 0.002, "epochs": 3, "batch_size": 32}, device=torch.device("cpu")
    )
    assert not torch.allclose(model.out_emb.weight.detach(), init_out_w)
    assert np.isfinite(metrics["recall_at_10"])
    assert np.isfinite(metrics["spearman_rho"])

    @dataclass
    class _DummyQueries:
        src: np.ndarray
        dst: np.ndarray
        rel_type: np.ndarray
        ancestry: np.ndarray

        def __len__(self) -> int:
            return len(self.src)

    class _DummyEgoCache:
        def __init__(self, x):
            self._x = x

        def get_ego_summaries(self, node_ids):
            return self._x[np.asarray(node_ids, dtype=np.int64)]

    rng = np.random.default_rng(13)
    ego_cache = _DummyEgoCache(rng.normal(size=(20, ego_dim)).astype(np.float32))
    queries = _DummyQueries(
        src=np.array([0, 1, 2, 3], dtype=np.int64),
        dst=np.array([4, 5, 6, 7], dtype=np.int64),
        rel_type=np.array([0, 1, 2, 0], dtype=np.int64),
        ancestry=np.array([0, 1, 0, 1], dtype=np.int64),
    )
    scores = score_jepa_queries(model, ego_cache, queries, torch.device("cpu"))
    assert scores.shape == (4,)
    assert np.all(np.isfinite(scores))
    assert np.all(scores >= 0.0)


@pytest.mark.parametrize(
    "module_name",
    [
        "cefw_act.acquisition.witness_policy",
        "cefw_act.scripts.run_canonical_locked",
        "cefw_act.scripts.run_stage2_synthetic",
        "cefw_act.scripts.run_stage3_v3_2_t2d_15seed",
        "cefw_act.scripts.run_stage3_ad_15seed",
        "cefw_act.scripts.run_v4_gates",
    ],
)
def test_existing_scripts_import_cleanly(module_name: str):
    """All downstream scripts and policy modules import cleanly without signature or import errors."""
    mod = importlib.import_module(module_name)
    assert mod is not None
