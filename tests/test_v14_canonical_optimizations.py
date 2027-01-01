"""Unit tests for CEFW Canonical 15-Seed v14 zero-leakage optimizations:

1. Mask-invariant & held-out-tissue-invariant intrinsic encoder for `nonnull_head`
   (`nonnull_intrinsic_only=True`):
   - Identically zero `nonnull_head` logit difference when only `ego_x[:, feat_dim:]`
     (masked causal edge stats / held-out tissue zero-edge stats) is perturbed.
   - `delta_head` remains sensitive to `ego_x[:, feat_dim:]`.
   - Safe fallback when `ego_dim <= num_rel_types * 2 * 5 + 8` or `x_v`/`x_u` omitted.
   - Full `torch.func.vmap` compatibility in `train_cefw_ensemble`,
     `_train_loto_fold_ensemble_vmap`, `predict_outcome_logits_members`, `predict_batch`,
     `predict_batch_from_latents`, and `score_ecsc_queries`.
2. `StructuralGBDTScorer` `tr_val` C-tuning + 2-config structural HGB ensemble:
   - Fits 2-config HGB `(max_depth=3, l2=5.0)` + `(max_depth=5, l2=2.0)` and tunes
     `LogisticRegression` `C in (0.01, 0.05, 0.2, 0.8)` strictly on `tr_val`.
   - Preserves exact structural logit caching across causal-only edits.
   - Preserves strict zero-leakage split isolation.
3. `cefw_canonical` uses `use_tau_cal=True, include_margin=True` from `canonical_locked.yaml`.
4. `canonical_locked.yaml` v14 contract.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.nn.functional as F
import yaml

from cefw_act.acquisition.witness_policy import score_ecsc_queries
from cefw_act.data.ego_cache import EgoSubgraphCache
from cefw_act.data.synthetic_oracle import EdgeArray, QueryPoolMetadata, REL_GENE_DISEASE, REL_GENE_TISSUE
from cefw_act.models.base_scorer import StructuralGBDTScorer
from cefw_act.models.edit_world_model import (
    CEFWProbabilisticEnsemble,
    CEFWProbabilisticMember,
    CEFWWorldModel,
    train_cefw_ensemble,
    train_cefw_world_model,
)
from cefw_act.models.loto_calibration import _train_loto_fold_ensemble_vmap

ROOT = Path(__file__).resolve().parents[1]


def _make_dummy_replay(ego_dim: int, n_cls: int = 32, n_tr: int = 32, seed: int = 11) -> dict:
    rng = np.random.default_rng(seed)
    return {
        "cls_xv": rng.standard_normal((n_cls, ego_dim)).astype(np.float32),
        "cls_xu": rng.standard_normal((n_cls, ego_dim)).astype(np.float32),
        "cls_rel": rng.integers(0, 4, size=n_cls, dtype=np.int64),
        "cls_anc": rng.integers(0, 2, size=n_cls, dtype=np.int64),
        "cls_outcome": rng.choice([-1, 0, 1], size=n_cls).astype(np.int64),
        "cls_src": rng.integers(0, 4, size=n_cls, dtype=np.int64),
        "tr_xv": rng.standard_normal((n_tr, ego_dim)).astype(np.float32),
        "tr_xv_full": rng.standard_normal((n_tr, ego_dim)).astype(np.float32),
        "tr_xu": rng.standard_normal((n_tr, ego_dim)).astype(np.float32),
        "tr_rel": rng.integers(0, 4, size=n_tr, dtype=np.int64),
        "tr_anc": rng.integers(0, 2, size=n_tr, dtype=np.int64),
        "tr_outcome": rng.choice([-1, 0, 1], size=n_tr).astype(np.int64),
        "tr_delta_eta": rng.standard_normal(n_tr).astype(np.float32) * 0.3,
    }


def test_nonnull_intrinsic_only_invariance_and_delta_sensitivity():
    """Perturbing only ego_x[:, feat_dim:] produces identically zero nonnull_head logit diff
    while delta_head remains sensitive to ego_x[:, feat_dim:]."""
    torch.manual_seed(42)
    feat_dim = 24
    num_rel = 4
    ego_dim = 2 * feat_dim + num_rel * 2 * 5 + 8  # 96
    device = torch.device("cpu")

    wm = CEFWWorldModel(
        ego_dim=ego_dim,
        embed_dim=32,
        hidden_dim=64,
        num_rel_types=num_rel,
        dropout=0.0,
        decoupled_nonnull_outcome_head=True,
        nonnull_head_tissue_free=False,
        nonnull_zv_dropout=0.15,
        nonnull_intrinsic_only=True,
    ).to(device)
    wm.eval()

    assert wm.feat_dim == feat_dim
    assert wm.use_intrinsic_nonnull is True
    assert wm.intrinsic_encoder is not None
    assert wm.nonnull_s_norm is None

    B = 16
    xv_base = torch.randn(B, ego_dim, device=device)
    xu_base = torch.randn(B, ego_dim, device=device)
    # Perturb ONLY suffix [:, feat_dim:] (simulating G_0 edge masking on x_v and zero-edge U_0 on x_u)
    xv_pert = xv_base.clone()
    xu_pert = xu_base.clone()
    xv_pert[:, feat_dim:] = torch.randn(B, ego_dim - feat_dim, device=device) * 5.0
    xu_pert[:, feat_dim:] = 0.0

    rel = torch.randint(0, num_rel, (B,), device=device)
    anc = torch.randint(0, 2, (B,), device=device)
    oidx = torch.full((B,), 2, dtype=torch.long, device=device)

    with torch.no_grad():
        zv_b, zu_b = wm.encode(xv_base), wm.encode(xu_base)
        zv_p, zu_p = wm.encode(xv_pert), wm.encode(xu_pert)

        logits_b = wm.predict_outcome_logits(zv_b, zu_b, rel, anc, x_v=xv_base, x_u=xu_base)
        logits_p = wm.predict_outcome_logits(zv_p, zu_p, rel, anc, x_v=xv_pert, x_u=xu_pert)

        # In decoupled mode, logits[:, 1] == log_p_null == logsigmoid(-logit_nn),
        # so p_nn = 1 - exp(logits[:, 1]) depends ONLY on nonnull_head!
        max_null_logit_diff = (logits_b[:, 1] - logits_p[:, 1]).abs().max().item()
        assert max_null_logit_diff == 0.0, f"Expected identically zero nonnull diff, got {max_null_logit_diff}"

        probs_b = F.softmax(logits_b, dim=-1)
        probs_p = F.softmax(logits_p, dim=-1)
        pnn_b = probs_b[:, 0] + probs_b[:, 2]
        pnn_p = probs_p[:, 0] + probs_p[:, 2]
        assert torch.allclose(pnn_b, pnn_p, atol=1e-7, rtol=0.0)

        # Meanwhile delta_head operates on full (z_v, z_u) and MUST remain sensitive to ego_x[:, feat_dim:]
        _, delta_b = wm.rollout(zv_b, zu_b, rel, anc, oidx)
        _, delta_p = wm.rollout(zv_p, zu_p, rel, anc, oidx)
        delta_diff = (delta_b - delta_p).abs().max().item()
        assert delta_diff > 1e-3, f"Expected delta_head to remain sensitive to causal suffix, got {delta_diff}"

        # Safe fallback when x_v / x_u are omitted (backward compatibility)
        logits_fb = wm.predict_outcome_logits(zv_b, zu_b, rel, anc)
        assert logits_fb.shape == (B, 3) and torch.isfinite(logits_fb).all()

    # Safe fallback when ego_dim <= num_rel_types * 2 * 5 + 8
    wm_small = CEFWWorldModel(
        ego_dim=32,
        embed_dim=32,
        hidden_dim=64,
        num_rel_types=4,
        decoupled_nonnull_outcome_head=True,
        nonnull_intrinsic_only=True,
    )
    assert wm_small.feat_dim is None
    assert wm_small.use_intrinsic_nonnull is False
    assert wm_small.intrinsic_encoder is None


def test_nonnull_intrinsic_only_vmap_training_and_ecsc_inference():
    """Verify vmap training (train_cefw_ensemble & _train_loto_fold_ensemble_vmap),
    single-model training, ensemble inference, and score_ecsc_queries with nonnull_intrinsic_only=True."""
    torch.manual_seed(7)
    feat_dim = 16
    num_rel = 4
    ego_dim = 2 * feat_dim + num_rel * 2 * 5 + 8  # 80
    device = torch.device("cpu")

    tr_data = _make_dummy_replay(ego_dim, n_cls=40, n_tr=40, seed=101)
    va_data = _make_dummy_replay(ego_dim, n_cls=20, n_tr=20, seed=202)

    # 1) Deterministic CEFWWorldModel training + outcome polish
    det = CEFWWorldModel(
        ego_dim=ego_dim,
        embed_dim=32,
        hidden_dim=64,
        num_rel_types=num_rel,
        decoupled_nonnull_outcome_head=True,
        nonnull_intrinsic_only=True,
        nonnull_zv_dropout=0.15,
        outcome_zu_dropout=0.2,
        outcome_zu_mixup_alpha=0.3,
    )
    det, det_logs = train_cefw_world_model(
        det,
        tr_data,
        va_data,
        {"epochs": 2, "polish_epochs": 2, "batch_size": 16, "use_amp": False},
        device,
    )
    assert np.isfinite(det_logs["delta_rmse"])

    # 2) Ensemble vmap training + inference invariance check
    ens = CEFWProbabilisticEnsemble(
        ego_dim=ego_dim,
        num_members=2,
        embed_dim=32,
        hidden_dim=64,
        num_rel_types=num_rel,
        decoupled_nonnull_outcome_head=True,
        nonnull_intrinsic_only=True,
        nonnull_zv_dropout=0.15,
        outcome_zu_dropout=0.2,
        outcome_zu_mixup_alpha=0.3,
    )
    ens, ens_logs = train_cefw_ensemble(
        ens,
        tr_data,
        va_data,
        {"ens_epochs": 2, "ens_batch_size": 16, "ens_eval_every": 2, "use_amp": False},
        device,
        base_seed=17,
        beta_nll=0.3,
    )
    assert np.isfinite(ens_logs["delta_rmse"])

    # Verify ensemble predict_outcome_logits_members & predict_batch are identically invariant to suffix
    xv = torch.from_numpy(va_data["cls_xv"]).to(device)
    xu = torch.from_numpy(va_data["cls_xu"]).to(device)
    xv_p = xv.clone()
    xu_p = xu.clone()
    xv_p[:, feat_dim:] = 7.5
    xu_p[:, feat_dim:] = 0.0
    rel = torch.from_numpy(va_data["cls_rel"]).to(device)
    anc = torch.from_numpy(va_data["cls_anc"]).to(device)

    lm_a = ens.predict_outcome_logits_members(xv, xu, rel, anc, use_amp=False)
    lm_b = ens.predict_outcome_logits_members(xv_p, xu_p, rel, anc, use_amp=False)
    assert lm_a.shape == (2, 20, 3) and torch.isfinite(lm_a).all()
    assert (lm_a[:, :, 1] - lm_b[:, :, 1]).abs().max().item() == 0.0

    p_a, mu_a, _, _, _ = ens.predict_batch(xv, xu, rel, anc, use_amp=False)
    p_b, mu_b, _, _, _ = ens.predict_batch(xv_p, xu_p, rel, anc, use_amp=False)
    assert torch.allclose(p_a[:, 0] + p_a[:, 2], p_b[:, 0] + p_b[:, 2], atol=1e-6)
    assert (mu_a[:, 2] - mu_b[:, 2]).abs().max().item() > 1e-4

    # 3) LOTO vmap fold training
    fold_ens = CEFWProbabilisticEnsemble(
        ego_dim=ego_dim,
        num_members=2,
        embed_dim=32,
        hidden_dim=64,
        num_rel_types=num_rel,
        decoupled_nonnull_outcome_head=True,
        nonnull_intrinsic_only=True,
        nonnull_zv_dropout=0.15,
    )
    fold_ens = _train_loto_fold_ensemble_vmap(
        fold_ens=fold_ens,
        fold_train=tr_data,
        fold_inner_val=va_data,
        fold_cfg={"ens_epochs": 2, "ens_batch_size": 16, "ens_eval_every": 2, "use_amp": False},
        device=device,
        fold_seed=31,
        beta_nll=0.3,
        obs_r=np.ones(num_rel, dtype=bool),
        obs_a=np.ones(2, dtype=bool),
    )
    lm_f = fold_ens.predict_outcome_logits_members(xv, xu, rel, anc, use_amp=False)
    assert lm_f.shape == (2, 20, 3) and torch.isfinite(lm_f).all()

    # 4) score_ecsc_queries passes xv/xu cleanly for both ensemble and single model
    n_nodes = 24
    rng = np.random.default_rng(55)
    node_feats = rng.standard_normal((n_nodes, feat_dim)).astype(np.float32)
    node_type = np.zeros(n_nodes, dtype=np.int64)
    node_type[16:] = 1
    node_anc = np.zeros(n_nodes, dtype=np.int64)
    edges = EdgeArray(
        src=np.array([16, 17, 18], dtype=np.int64),
        dst=np.array([0, 1, 2], dtype=np.int64),
        rel_type=np.array([REL_GENE_TISSUE, REL_GENE_TISSUE, REL_GENE_TISSUE], dtype=np.int64),
        ancestry=np.array([0, 0, 0], dtype=np.int64),
        sign=np.array([1.0, -1.0, 1.0], dtype=np.float32),
        beta=np.array([0.4, 0.5, 0.3], dtype=np.float32),
    )
    ego_cache = EgoSubgraphCache(
        num_nodes=n_nodes,
        node_features=node_feats,
        node_type=node_type,
        node_ancestry=node_anc,
        edges=edges,
        num_rel_types=num_rel,
    )
    assert ego_cache.ego_dim == ego_dim
    cand_genes = np.arange(10, dtype=np.int64)
    queries = QueryPoolMetadata(
        query_id=np.arange(12, dtype=np.int64),
        src=np.array([19, 20, 21, 22] * 3, dtype=np.int64),
        dst=np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1], dtype=np.int64),
        rel_type=np.full(12, REL_GENE_TISSUE, dtype=np.int64),
        ancestry=np.zeros(12, dtype=np.int64),
        prior_strength=np.ones(12, dtype=np.float32),
    )
    cand_logits = rng.standard_normal(10).astype(np.float32)
    q_per_node = np.full(10, 0.7, dtype=np.float32)

    sc_ens, aux_ens = score_ecsc_queries(
        ens, ego_cache, queries, cand_genes, cand_logits, q_per_node,
        stability_top_k=4, device=device, include_margin=True, use_tau_cal=True,
        use_rem_var_only=True, mc_tau_samples=16, tau_seed=42, use_amp=False,
    )
    assert sc_ens.shape == (12,) and np.all(np.isfinite(sc_ens))
    assert np.all(np.isfinite(aux_ens["pred_probs"]))

    sc_det, _ = score_ecsc_queries(
        det, ego_cache, queries, cand_genes, cand_logits, q_per_node,
        stability_top_k=4, device=device, include_margin=True, use_tau_cal=True,
        use_rem_var_only=True, mc_tau_samples=16, tau_seed=42, use_amp=False,
    )
    assert sc_det.shape == (12,) and np.all(np.isfinite(sc_det))


def test_structural_gbdt_c_tuning_2config_hgb_caching_and_split_isolation():
    """Verify StructuralGBDTScorer tr_val C-tuning + 2-config HGB ensemble preserves
    exact structural logit caching and zero-leakage split isolation."""
    rng = np.random.default_rng(123)
    n_nodes = 140
    in_dim = 16
    x_np = rng.standard_normal((n_nodes, in_dim)).astype(np.float32)
    w_true = rng.standard_normal(in_dim).astype(np.float32)
    logits_true = x_np @ w_true + 0.5 * np.tanh(x_np[:, 0] * x_np[:, 1])
    y_all = (logits_true + rng.normal(0, 0.5, size=n_nodes) > 0.0).astype(np.int64)

    node_type = torch.zeros(n_nodes, dtype=torch.long)
    x_t = torch.from_numpy(x_np)

    # Structural edges (rel=0) + causal edges (rel=REL_GENE_TISSUE)
    s_src = torch.from_numpy(rng.integers(0, n_nodes, size=200, dtype=np.int64))
    s_dst = torch.from_numpy(rng.integers(0, n_nodes, size=200, dtype=np.int64))
    s_rel = torch.zeros(200, dtype=torch.long)
    c_src = torch.from_numpy(rng.integers(0, n_nodes, size=80, dtype=np.int64))
    c_dst = torch.from_numpy(rng.integers(0, n_nodes, size=80, dtype=np.int64))
    c_rel = torch.full((80,), REL_GENE_TISSUE, dtype=torch.long)

    e_src = torch.cat([s_src, c_src])
    e_dst = torch.cat([s_dst, c_dst])
    e_rel = torch.cat([s_rel, c_rel])
    e_anc = torch.zeros_like(e_rel)
    e_sign = torch.ones(len(e_rel), dtype=torch.float32)
    e_beta = torch.full((len(e_rel),), 0.5, dtype=torch.float32)

    tr_genes = np.arange(0, 70, dtype=np.int64)
    val_genes = np.arange(70, 105, dtype=np.int64)
    cand_genes = np.arange(105, n_nodes, dtype=np.int64)

    scorer = StructuralGBDTScorer(
        in_dim=in_dim,
        num_rel_types=4,
        causal_residual_cap=0.85,
        gbdt_max_iter=30,
    )
    tr_feats = scorer.precompute_graph_features(x_t, node_type, e_src, e_dst, e_rel, e_anc, e_sign, e_beta)
    info, val_logits = scorer.fit_from_precomputed(
        tr_feats, tr_genes, y_all, val_feats=tr_feats, val_genes=val_genes, seed=42
    )
    assert len(scorer._gbdts) == 2
    assert scorer._gbdts[0].max_depth == 3 and scorer._gbdts[0].l2_regularization == pytest.approx(5.0)
    assert scorer._gbdts[1].max_depth == 5 and scorer._gbdts[1].l2_regularization == pytest.approx(2.0)
    assert info["linear_c"] in (0.01, 0.05, 0.2, 0.8)
    assert val_logits is not None and val_logits.shape == (len(val_genes),)
    assert np.all(np.isfinite(val_logits))

    # Exact structural logit caching across causal-only edits
    scorer.clear_structural_cache()
    l1, _ = scorer.forward_subgraph(x_t, node_type, e_src, e_dst, e_rel, e_anc, e_sign, e_beta)
    assert len(scorer._struct_logit_cache) == 1

    # Flip causal edge signs only (structural edges identical) -> cache hit!
    e_sign_flipped = torch.cat([torch.ones(len(s_rel)), -torch.ones(len(c_rel))])
    with patch.object(
        scorer,
        "_predict_logits_from_matrix",
        side_effect=AssertionError("Structural cache miss on causal-only edit!"),
    ):
        l2, _ = scorer.forward_subgraph(x_t, node_type, e_src, e_dst, e_rel, e_anc, e_sign_flipped, e_beta)
    assert l1.shape == l2.shape and torch.isfinite(l2).all()

    # Zero-leakage split isolation: flipping candidate gene labels MUST produce identical model & predictions
    y_dirty = y_all.copy()
    y_dirty[cand_genes] = 1 - y_dirty[cand_genes]
    scorer_dirty = StructuralGBDTScorer(
        in_dim=in_dim,
        num_rel_types=4,
        causal_residual_cap=0.85,
        gbdt_max_iter=30,
    )
    info_d, val_logits_d = scorer_dirty.fit_from_precomputed(
        tr_feats, tr_genes, y_dirty, val_feats=tr_feats, val_genes=val_genes, seed=42
    )
    assert info == info_d
    assert np.allclose(val_logits, val_logits_d, atol=1e-7)
    l_clean, _ = scorer.forward_subgraph(x_t, node_type, e_src, e_dst, e_rel, e_anc, e_sign, e_beta)
    l_dirty, _ = scorer_dirty.forward_subgraph(x_t, node_type, e_src, e_dst, e_rel, e_anc, e_sign, e_beta)
    assert torch.allclose(l_clean, l_dirty, atol=1e-7)


def test_cefw_canonical_uses_tau_cal_and_margin_from_yaml():
    """Verify cefw_canonical reads use_tau_cal, include_margin, and unsigned_cross_gain from canonical_locked.yaml."""
    from cefw_act.scripts import run_canonical_locked as rcl

    ycfg = yaml.safe_load((ROOT / "cefw_act/configs/canonical_locked.yaml").read_text(encoding="utf-8"))
    assert ycfg["acquisition"]["canonical_use_tau_cal"] is True  # v19 restored tau_cal with shortlist_agree_weight
    assert ycfg["acquisition"]["canonical_include_margin"] is False  # v22 uses shortlist_agree_only
    assert ycfg["acquisition"]["canonical_unsigned_cross_gain"] is False  # v20 uses error_directed_weight
    assert ycfg["acquisition"]["canonical_topk_var_reduction"] is False

    # Verify source wiring inside run_locked_episode reads these YAML toggles
    import inspect

    src = inspect.getsource(rcl.run_locked_episode)
    assert 'cfg["acquisition"].get("canonical_use_tau_cal", False)' in src
    assert 'cfg["acquisition"].get("canonical_include_margin", True)' in src
    assert 'cfg["acquisition"].get("canonical_unsigned_cross_gain", False)' in src
    assert "include_margin=canon_include_margin" in src
    assert "use_tau_cal=canon_use_tau_cal" in src
    assert "unsigned_cross_gain=canon_unsigned_cross_gain" in src
    assert "use_rem_var_only=True" in src


def test_v14_canonical_locked_yaml_contract():
    """Verify canonical_locked.yaml v14/v15 settings across all optimizations."""
    ycfg = yaml.safe_load((ROOT / "cefw_act/configs/canonical_locked.yaml").read_text(encoding="utf-8"))

    bs = ycfg["base_scorer"]
    assert bs["use_sign_mlp_ensemble"] is True
    assert bs["sign_mlp_epochs"] == 35
    assert bs["sign_mlp_causal_logit_cap"] == pytest.approx(1.10)
    assert bs["use_structural_gbdt_scorer"] is True
    assert bs["structural_gbdt_causal_residual_cap"] == pytest.approx(0.85)

    wm = ycfg["world_model"]
    assert wm["epochs"] == 30  # v22 trimmed det baseline 40 -> 30
    assert wm["loto_epochs"] == 20
    assert wm["decoupled_nonnull_outcome_head"] is True
    assert wm["nonnull_head_tissue_free"] is False
    assert wm["nonnull_intrinsic_only"] is False  # v15 uses mask_unseen_tissue_ego instead
    assert wm["mask_unseen_tissue_ego"] is True
    assert wm["nonnull_zv_dropout"] == pytest.approx(0.20)  # v22 increased 0.15 -> 0.20
    assert wm["loto_nonnull_brier_weight"] == pytest.approx(1.0)
    assert wm["loto_nonnull_ece_weight"] == pytest.approx(0.75)
    assert wm["loto_group_dro_eta"] == pytest.approx(0.0)  # v18 uses median fold_agg

    cf = ycfg["conformal"]
    assert cf["pac_delta"] == pytest.approx(0.012)

    acq = ycfg["acquisition"]
    assert acq["canonical_use_tau_cal"] is True  # v19 restored tau_cal with shortlist_agree_weight
    assert acq["canonical_include_margin"] is False  # v22 uses shortlist_agree_only
    assert acq["canonical_unsigned_cross_gain"] is False  # v20 uses error_directed_weight
    assert acq["canonical_topk_var_reduction"] is False
