"""Automated tests for outcome-conditioned EMAGraphJEPA, end-to-end GO-CBED posteriors,
marginalized JEPA acquisition scoring, and matched canonical locked summary reporting.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Dict

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from cefw_act.acquisition.witness_policy import score_go_cbed_queries, score_jepa_queries
from cefw_act.data.ego_cache import EgoSubgraphCache
from cefw_act.data.synthetic_oracle import SyntheticConflictOracle
from cefw_act.models.base_scorer import SignedHGTScorer
from cefw_act.models.baselines_wm import (
    EMAGraphJEPA,
    VariationalEIGProxy,
    evaluate_ema_jepa,
    online_update_go_cbed,
    train_ema_jepa_baseline,
    train_go_cbed_proxy,
)
from cefw_act.models.replay_dataset import build_masked_edge_replay_data
from cefw_act.scripts.analyze_canonical_locked import summarize_locked

ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_replay(
    n_cls: int = 96,
    n_tr: int = 96,
    ego_dim: int = 24,
    num_rel_types: int = 3,
    num_ancestries: int = 2,
    seed: int = 7,
) -> Dict[str, np.ndarray]:
    """Build synthetic replay dicts with sign-flipped counterfactual pairs."""
    rng = np.random.default_rng(seed)

    # Classification tuples
    cls_xv = rng.normal(0.0, 1.0, size=(n_cls, ego_dim)).astype(np.float32)
    cls_xu = rng.normal(0.0, 1.0, size=(n_cls, ego_dim)).astype(np.float32)
    cls_rel = rng.integers(0, num_rel_types, size=(n_cls,), dtype=np.int64)
    cls_anc = rng.integers(0, num_ancestries, size=(n_cls,), dtype=np.int64)
    cls_outcome = rng.choice(np.array([-1, 0, 1], dtype=np.int64), size=(n_cls,))

    # Transition tuples: pairs with identical (xv, xu, rel, anc) and opposite outcome / delta
    n_pairs = n_tr // 3
    n_null = n_tr - 2 * n_pairs
    base_xv = rng.normal(0.0, 1.0, size=(n_pairs, ego_dim)).astype(np.float32)
    base_xu = rng.normal(0.0, 1.0, size=(n_pairs, ego_dim)).astype(np.float32)
    base_rel = rng.integers(0, num_rel_types, size=(n_pairs,), dtype=np.int64)
    base_anc = rng.integers(0, num_ancestries, size=(n_pairs,), dtype=np.int64)
    shift_vec = 0.6 * base_xu
    base_delta = (base_xu[:, 0] * 0.8 + 0.5).astype(np.float32)

    null_xv = rng.normal(0.0, 1.0, size=(n_null, ego_dim)).astype(np.float32)
    null_xu = rng.normal(0.0, 1.0, size=(n_null, ego_dim)).astype(np.float32)
    null_rel = rng.integers(0, num_rel_types, size=(n_null,), dtype=np.int64)
    null_anc = rng.integers(0, num_ancestries, size=(n_null,), dtype=np.int64)

    tr_xv = np.concatenate([base_xv, base_xv, null_xv], axis=0)
    tr_xv_full = np.concatenate([base_xv + shift_vec, base_xv - shift_vec, null_xv], axis=0)
    tr_xu = np.concatenate([base_xu, base_xu, null_xu], axis=0)
    tr_rel = np.concatenate([base_rel, base_rel, null_rel], axis=0)
    tr_anc = np.concatenate([base_anc, base_anc, null_anc], axis=0)
    tr_outcome = np.concatenate(
        [
            np.ones(n_pairs, dtype=np.int64),
            -np.ones(n_pairs, dtype=np.int64),
            np.zeros(n_null, dtype=np.int64),
        ],
        axis=0,
    )
    tr_delta_eta = np.concatenate(
        [base_delta, -base_delta, np.zeros(n_null, dtype=np.float32)], axis=0
    )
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


def _clone_params(module: torch.nn.Module) -> Dict[str, torch.Tensor]:
    return {name: p.detach().clone() for name, p in module.named_parameters()}


def _any_param_changed(before: Dict[str, torch.Tensor], module: torch.nn.Module) -> bool:
    for name, p in module.named_parameters():
        if not torch.allclose(before[name], p.detach()):
            return True
    return False


def test_go_cbed_offline_training_updates_out_emb_and_post_delta() -> None:
    torch.manual_seed(0)
    ego_dim = 24
    train_data = _make_synthetic_replay(ego_dim=ego_dim, seed=11)
    rng = np.random.default_rng(11)
    gene_ego = rng.normal(0.0, 1.0, size=(32, ego_dim)).astype(np.float32)
    gene_y = rng.integers(0, 2, size=(32,)).astype(np.float32)

    model = VariationalEIGProxy(ego_dim=ego_dim, latent_dim=16, hidden_dim=32, num_rel_types=3)
    out_emb_before = _clone_params(model.out_emb)
    post_delta_before = _clone_params(model.post_delta)

    model = train_go_cbed_proxy(
        model,
        train_data,
        gene_ego,
        gene_y,
        cfg={"lr": 0.005, "epochs": 1, "beta_kl": 0.05},
        device=torch.device("cpu"),
    )

    assert _any_param_changed(out_emb_before, model.out_emb)
    assert _any_param_changed(post_delta_before, model.post_delta)
    for p in model.parameters():
        assert torch.isfinite(p).all()


def test_go_cbed_online_update_updates_out_emb_and_post_delta_and_warns_without_post_xv() -> None:
    torch.manual_seed(1)
    ego_dim = 24
    rng = np.random.default_rng(12)
    n = 16
    pre_xv = rng.normal(0.0, 1.0, size=(n, ego_dim)).astype(np.float32)
    post_xv = pre_xv + rng.normal(0.0, 0.5, size=(n, ego_dim)).astype(np.float32)
    xu = rng.normal(0.0, 1.0, size=(n, ego_dim)).astype(np.float32)
    rel = rng.integers(0, 3, size=(n,), dtype=np.int64)
    anc = rng.integers(0, 2, size=(n,), dtype=np.int64)
    outcomes = np.array([-1, 0, 1] * 5 + [1], dtype=np.int64)

    model = VariationalEIGProxy(ego_dim=ego_dim, latent_dim=16, hidden_dim=32, num_rel_types=3)
    out_emb_before = _clone_params(model.out_emb)
    post_delta_before = _clone_params(model.post_delta)

    online_update_go_cbed(
        model,
        pre_xv,
        xu,
        rel,
        anc,
        outcomes,
        steps=1,
        device=torch.device("cpu"),
        post_xv=post_xv,
    )

    assert _any_param_changed(out_emb_before, model.out_emb)
    assert _any_param_changed(post_delta_before, model.post_delta)

    # Backward-compatible fallback when post_xv is omitted
    out_emb_after = _clone_params(model.out_emb)
    post_delta_after = _clone_params(model.post_delta)
    with pytest.warns(UserWarning, match="post_xv"):
        online_update_go_cbed(
            model,
            pre_xv,
            xu,
            rel,
            anc,
            outcomes,
            steps=1,
            device=torch.device("cpu"),
        )
    assert not _any_param_changed(out_emb_after, model.out_emb)
    assert not _any_param_changed(post_delta_after, model.post_delta)


def test_ema_jepa_predict_latent_distinct_for_opposite_outcomes() -> None:
    torch.manual_seed(2)
    model = EMAGraphJEPA(ego_dim=24, embed_dim=32, hidden_dim=64, num_rel_types=3)
    model.eval()

    bsz = 12
    z_v = torch.randn(bsz, 32)
    z_u = torch.randn(bsz, 32)
    rel_type = torch.zeros(bsz, dtype=torch.long)
    ancestry = torch.zeros(bsz, dtype=torch.long)
    neg_idx = torch.zeros(bsz, dtype=torch.long)      # outcome -1 -> idx 0
    pos_idx = torch.full((bsz,), 2, dtype=torch.long)   # outcome +1 -> idx 2

    z_pred_neg = model.predict_latent(z_v, z_u, rel_type, ancestry, neg_idx)
    z_pred_pos = model.predict_latent(z_v, z_u, rel_type, ancestry, pos_idx)

    assert z_pred_neg.shape == (bsz, 32)
    assert z_pred_pos.shape == (bsz, 32)
    assert not torch.allclose(z_pred_neg - z_v, z_pred_pos - z_v)


def test_evaluate_ema_jepa_returns_oracle_and_expected_metrics() -> None:
    torch.manual_seed(3)
    train_data = _make_synthetic_replay(n_cls=120, n_tr=120, ego_dim=24, seed=21)
    val_data = _make_synthetic_replay(n_cls=60, n_tr=60, ego_dim=24, seed=22)

    model = EMAGraphJEPA(ego_dim=24, embed_dim=32, hidden_dim=64, num_rel_types=3)
    model, metrics = train_ema_jepa_baseline(
        model,
        train_data,
        val_data,
        cfg={"lr": 0.003, "epochs": 8, "batch_size": 32},
        device=torch.device("cpu"),
    )

    for key in ("spearman_rho", "spearman_rho_expected", "recall_at_10"):
        assert key in metrics
        assert math.isfinite(metrics[key])

    # Standalone evaluate_ema_jepa call returns the same keys with finite values
    eval_metrics = evaluate_ema_jepa(model, val_data, torch.device("cpu"))
    for key in ("spearman_rho", "spearman_rho_expected", "recall_at_10"):
        assert key in eval_metrics
        assert math.isfinite(eval_metrics[key])


def _make_small_oracle_cfg() -> dict:
    return {
        "num_genes": 100,
        "num_tissues": 20,
        "num_diseases": 20,
        "num_full_edges": 800,
        "feature_dim": 16,
        "num_train_genes": 50,
        "num_cal_genes": 25,
        "num_candidates": 25,
        "query_pool_size": 120,
    }


def test_score_jepa_queries_marginalizes_over_outcome_probabilities() -> None:
    torch.manual_seed(4)
    oracle = SyntheticConflictOracle(_make_small_oracle_cfg(), seed=7)
    ego_cache = EgoSubgraphCache(
        num_nodes=oracle.num_nodes,
        node_features=oracle.node_features,
        node_type=oracle.node_type,
        node_ancestry=oracle.node_ancestry,
        edges=oracle.obs_edges_0,
        num_rel_types=3,
    )
    jepa = EMAGraphJEPA(ego_dim=ego_cache.ego_dim, embed_dim=32, hidden_dim=64, num_rel_types=3)
    jepa.eval()

    queries = oracle.get_unmeasured_queries()
    scores = score_jepa_queries(jepa, ego_cache, queries, torch.device("cpu"), batch_size=64)
    assert scores.shape == (len(queries),)
    assert np.isfinite(scores).all()
    assert (scores >= 0.0).all()

    # Verify exact agreement with manual marginalization on first 10 queries
    n_chk = min(10, len(queries))
    with torch.no_grad():
        xv = torch.from_numpy(ego_cache.get_ego_summaries(queries.dst[:n_chk].tolist()))
        xu = torch.from_numpy(ego_cache.get_ego_summaries(queries.src[:n_chk].tolist()))
        rt = torch.from_numpy(queries.rel_type[:n_chk])
        at = torch.from_numpy(queries.ancestry[:n_chk])
        zv = jepa.encode(xv)
        zu = jepa.encode(xu)
        feat_c = torch.cat([zv, zu, jepa.rel_emb(rt), jepa.anc_emb(at)], dim=-1)
        probs = F.softmax(jepa.probe_outcome(feat_c), dim=-1)
        expected = torch.zeros(n_chk)
        for k_idx in range(3):
            ok = torch.full((n_chk,), k_idx, dtype=torch.long)
            dz = jepa.predict_latent(zv, zu, rt, at, ok) - zv
            dh = jepa.probe_delta(dz).squeeze(-1).abs()
            expected += probs[:, k_idx] * (dz.norm(dim=-1) + dh)
    np.testing.assert_allclose(scores[:n_chk], expected.numpy(), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    ("disease", "json_rel"),
    [
        ("t2d", "cefw_act/reports/canon_t2d_15seed.json"),
        ("ad", "cefw_act/reports/canon_ad_15seed.json"),
    ],
)
def test_summarize_locked_emits_matched_oracle_and_outcome_blind_fields(
    disease: str, json_rel: str
) -> None:
    raw = json.loads((ROOT / json_rel).read_text())

    # 1) Legacy locked artifact (jepa_val lacks spearman_rho_expected): must not crash
    legacy_summary = summarize_locked(disease, raw)
    wm_legacy = legacy_summary["wm_summary"]
    assert "oracle_conditioned" in wm_legacy
    assert "outcome_blind" in wm_legacy
    assert wm_legacy["oracle_conditioned"]["ens_rho_mean"] == wm_legacy["ens_rho_mean"]
    assert wm_legacy["oracle_conditioned"]["jepa_rho_mean"] == wm_legacy["jepa_rho_mean"]
    assert wm_legacy["outcome_blind"]["ens_rho_expected_mean"] is not None
    assert wm_legacy["outcome_blind"]["jepa_rho_expected_mean"] is None
    assert wm_legacy["outcome_blind"]["rho_expected_vs_jepa"] is None

    # 2) Updated artifact with jepa_val["spearman_rho_expected"] populated
    updated = copy.deepcopy(raw)
    for idx, s in enumerate(updated["seeds"]):
        updated["per_seed"][str(s)]["wm_audit"]["jepa_val"]["spearman_rho_expected"] = round(
            0.30 + 0.005 * idx, 4
        )
    new_summary = summarize_locked(disease, updated)
    wm = new_summary["wm_summary"]

    assert set(wm["oracle_conditioned"].keys()) == {
        "ens_delta_r10_mean",
        "jepa_delta_r10_mean",
        "delta_r10_ratio",
        "delta_r10_vs_jepa",
        "ens_rho_mean",
        "jepa_rho_mean",
        "rho_vs_jepa",
    }
    assert set(wm["outcome_blind"].keys()) == {
        "ens_rho_expected_mean",
        "jepa_rho_expected_mean",
        "rho_expected_vs_jepa",
    }
    assert math.isfinite(wm["ens_rho_expected_mean"])
    assert math.isfinite(wm["jepa_rho_expected_mean"])
    assert math.isfinite(wm["rho_expected_vs_jepa"]["mean_diff"])
    assert math.isfinite(wm["rho_expected_vs_jepa"]["wilcoxon_p"])


def test_synthetic_end_to_end_smoke_run_no_shape_errors_or_nans() -> None:
    torch.manual_seed(5)
    np.random.seed(5)
    device = torch.device("cpu")

    oracle = SyntheticConflictOracle(_make_small_oracle_cfg(), seed=5)
    ego_cache = EgoSubgraphCache(
        num_nodes=oracle.num_nodes,
        node_features=oracle.node_features,
        node_type=oracle.node_type,
        node_ancestry=oracle.node_ancestry,
        edges=oracle.obs_edges_0,
        num_rel_types=3,
    )
    scorer = SignedHGTScorer(in_dim=oracle.feature_dim, hidden_dim=32, num_heads=2, num_rel_types=3)
    scorer.eval()

    allowed = np.concatenate([oracle.train_genes, oracle.cal_genes])
    tr_data, va_data = build_masked_edge_replay_data(
        oracle.obs_edges_0,
        ego_cache,
        scorer,
        allowed,
        tissue_range=(oracle.tissue_offset, oracle.tissue_offset + oracle.num_tissues),
        node_ancestry=oracle.node_ancestry,
        device=device,
        seed=5,
        max_pos_edges=80,
        neg_null_ratio=0.35,
    )

    jepa = EMAGraphJEPA(ego_dim=ego_cache.ego_dim, embed_dim=32, hidden_dim=64, num_rel_types=3)
    jepa, jepa_metrics = train_ema_jepa_baseline(
        jepa, tr_data, va_data, cfg={"lr": 0.002, "epochs": 3, "batch_size": 32}, device=device
    )
    assert all(math.isfinite(v) for v in jepa_metrics.values())

    go_model = VariationalEIGProxy(ego_dim=ego_cache.ego_dim, latent_dim=16, hidden_dim=32, num_rel_types=3)
    go_model = train_go_cbed_proxy(
        go_model,
        tr_data,
        ego_cache.get_ego_summaries(oracle.train_genes.tolist()),
        oracle.true_label[oracle.train_genes],
        cfg={"lr": 0.003, "epochs": 3, "beta_kl": 0.05},
        device=device,
    )

    queries = oracle.get_unmeasured_queries()
    jepa_scores = score_jepa_queries(jepa, ego_cache, queries, device)
    go_scores, go_probs = score_go_cbed_queries(go_model, ego_cache, queries, device)
    assert np.isfinite(jepa_scores).all()
    assert np.isfinite(go_scores).all()
    assert np.isfinite(go_probs).all()

    local_sel = np.arange(min(8, len(queries)))
    pre_xv = ego_cache.get_ego_summaries(queries.dst[local_sel].tolist())
    pre_xu = ego_cache.get_ego_summaries(queries.src[local_sel].tolist())
    new_edges, info = oracle.query(queries.query_id[local_sel])
    ego_cache.add_edges(new_edges)
    post_xv = ego_cache.get_ego_summaries(queries.dst[local_sel].tolist())

    online_update_go_cbed(
        go_model,
        pre_xv,
        pre_xu,
        queries.rel_type[local_sel],
        queries.ancestry[local_sel],
        info["outcomes"],
        steps=2,
        device=device,
        post_xv=post_xv,
    )
    for p in go_model.parameters():
        assert torch.isfinite(p).all()
