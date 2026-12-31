"""Unit tests for matched multi-task ensemble LOTO outcome temperature calibration."""

from __future__ import annotations

import warnings
from types import SimpleNamespace
from typing import List, Tuple

import numpy as np
import pytest
import torch

from cefw_act.data.ego_cache import EgoSubgraphCache, compute_leak_mask_cols
from cefw_act.data.proxy_replay_v4 import CAUSAL_REL_TYPES
from cefw_act.data.synthetic_oracle import EdgeArray, REL_GENE_TISSUE
from cefw_act.models.base_scorer import ChannelDecoupledSignedHGT
from cefw_act.models.edit_world_model import (
    CEFWProbabilisticEnsemble,
    ensemble_outcome_probs_from_logits,
)
from cefw_act.models import loto_calibration
from cefw_act.models.loto_calibration import (
    MaskedEgoCacheProxy,
    build_loto_replay_pool,
    ensemble_probs_from_member_logits_np,
    fit_ensemble_outcome_temperature,
    fit_loto_ensemble_outcome_temp,
    partition_loto_fold_replay,
)
AD_LEAK_COLS = list(compute_leak_mask_cols("ad", core_dim=40, feat_dim=45, rel_stat_dim=40))


def _make_synthetic_oracle_and_scorer(
    seed: int = 42,
    n_genes: int = 40,
    obs_tissue_edge_counts: Tuple[int, ...] = (30, 30, 30, 30),
    feat_dim: int = 45,
) -> Tuple[SimpleNamespace, EgoSubgraphCache, ChannelDecoupledSignedHGT, np.ndarray]:
    """Construct a lightweight synthetic G_0 oracle, EgoSubgraphCache, and frozen scorer."""
    rng = np.random.default_rng(seed)
    n_obs_t = len(obs_tissue_edge_counts)
    n_heldout_t = 2
    tissue_offset = n_genes
    num_nodes = n_genes + n_obs_t + n_heldout_t

    node_features = rng.normal(0.0, 1.0, size=(num_nodes, feat_dim)).astype(np.float32)
    # Put non-zero shortcut-like values into AD_LEAK_COLS source feature dims (9, 43)
    node_features[:, 9] = rng.uniform(1.0, 5.0, size=num_nodes).astype(np.float32)
    node_features[:, 43] = rng.uniform(0.5, 2.0, size=num_nodes).astype(np.float32)

    node_type = np.zeros(num_nodes, dtype=np.int64)
    node_type[tissue_offset:] = 1
    node_ancestry = np.zeros(num_nodes, dtype=np.int64)
    node_ancestry[tissue_offset + n_obs_t :] = 1  # held-out tissues

    train_genes = np.arange(0, 24, dtype=np.int64)
    cal_genes = np.arange(24, 32, dtype=np.int64)
    cand_genes = np.arange(32, n_genes, dtype=np.int64)
    allowed_genes = np.concatenate([train_genes, cal_genes])

    srcs: List[int] = []
    dsts: List[int] = []
    rels: List[int] = []
    ancs: List[int] = []
    signs: List[float] = []
    betas: List[float] = []

    for fi, cnt in enumerate(obs_tissue_edge_counts):
        t_id = tissue_offset + fi
        chosen_genes = rng.choice(allowed_genes, size=min(cnt, len(allowed_genes)), replace=False)
        for g_i, g_id in enumerate(chosen_genes):
            srcs.append(int(t_id))
            dsts.append(int(g_id))
            rels.append(int(REL_GENE_TISSUE))
            ancs.append(int(node_ancestry[t_id]))
            signs.append(1.0 if (g_i + fi) % 2 == 0 else -1.0)
            betas.append(float(rng.uniform(0.2, 0.8)))

    # Add a few candidate-gene edges (must be excluded by allowed_genes filter)
    for g_id in cand_genes[:4]:
        srcs.append(int(tissue_offset))
        dsts.append(int(g_id))
        rels.append(int(REL_GENE_TISSUE))
        ancs.append(0)
        signs.append(1.0)
        betas.append(0.5)

    obs_edges_0 = EdgeArray(
        src=np.array(srcs, dtype=np.int64),
        dst=np.array(dsts, dtype=np.int64),
        rel_type=np.array(rels, dtype=np.int64),
        ancestry=np.array(ancs, dtype=np.int64),
        sign=np.array(signs, dtype=np.float32),
        beta=np.array(betas, dtype=np.float32),
    )

    obs_tissues = [f"obs_tissue_{i}" for i in range(n_obs_t)]
    heldout_tissues = [f"heldout_tissue_{i}" for i in range(n_heldout_t)]
    oracle = SimpleNamespace(
        num_nodes=num_nodes,
        feature_dim=feat_dim,
        node_features=node_features,
        node_type=node_type,
        node_ancestry=node_ancestry,
        obs_edges_0=obs_edges_0,
        tissue_offset=tissue_offset,
        obs_tissues=obs_tissues,
        heldout_tissues=heldout_tissues,
        all_tissues=obs_tissues + heldout_tissues,
        train_genes=train_genes,
        cal_genes=cal_genes,
        cand_genes=cand_genes,
    )

    ego_raw = EgoSubgraphCache(
        num_nodes=num_nodes,
        node_features=node_features,
        node_type=node_type,
        node_ancestry=node_ancestry,
        edges=obs_edges_0,
        num_rel_types=4,
        max_neighbors_hop1=16,
        max_neighbors_hop2=8,
        causal_rel_types=CAUSAL_REL_TYPES,
    )

    torch.manual_seed(seed)
    scorer = ChannelDecoupledSignedHGT(
        in_dim=feat_dim,
        hidden_dim=16,
        num_heads=2,
        num_rel_types=4,
        causal_rel_types=CAUSAL_REL_TYPES,
        dropout=0.0,
    ).eval()

    return oracle, ego_raw, scorer, allowed_genes


def test_zero_tissue_leakage_across_loto_folds() -> None:
    oracle, ego_raw, scorer, allowed_genes = _make_synthetic_oracle_and_scorer(seed=7)
    device = torch.device("cpu")
    pool = build_loto_replay_pool(
        oracle=oracle,
        ego_cache=ego_raw,
        scorer=scorer,
        allowed_genes=allowed_genes,
        device=device,
        seed=7,
        max_pos_edges=500,
        neg_null_ratio=0.30,
        tissue_matched_neg=True,
    )

    t_lo = oracle.tissue_offset
    t_hi = t_lo + len(oracle.obs_tissues)
    heldout_tids = set(range(t_hi, t_hi + len(oracle.heldout_tissues)))

    # Pool must strictly contain only observed tissues in [t_lo, t_hi)
    for key in ("pos_src", "flip_src", "neg_src"):
        arr = pool[key]
        assert len(arr) > 0
        assert set(arr.tolist()).issubset(set(range(t_lo, t_hi)))
        assert set(arr.tolist()).isdisjoint(heldout_tids)

    # Every LOTO fold must strictly exclude t_hold from fold_train and fold_inner_val
    for fi in range(len(oracle.obs_tissues)):
        t_hold = t_lo + fi
        fold_tr, fold_iv, fold_ev = partition_loto_fold_replay(
            pool, holdout_tissue_id=t_hold, rng=np.random.default_rng(100 + fi), val_frac=0.20
        )
        assert t_hold not in set(fold_tr["cls_src"].tolist())
        assert t_hold not in set(fold_tr["tr_src"].tolist())
        assert t_hold not in set(fold_iv["cls_src"].tolist())
        assert t_hold not in set(fold_iv["tr_src"].tolist())
        assert set(fold_ev["cls_src"].tolist()) == {t_hold}
        assert set(fold_tr["cls_src"].tolist()).isdisjoint(heldout_tids)
        assert set(fold_iv["cls_src"].tolist()).isdisjoint(heldout_tids)


def test_ad_feature_masking_identical_across_all_loto_tensors() -> None:
    oracle, ego_raw, scorer, allowed_genes = _make_synthetic_oracle_and_scorer(seed=11, feat_dim=45)
    device = torch.device("cpu")

    # Sanity check: unmasked pool has non-zero values in AD_LEAK_COLS
    pool_unmasked = build_loto_replay_pool(
        oracle=oracle,
        ego_cache=ego_raw,
        scorer=scorer,
        allowed_genes=allowed_genes,
        device=device,
        seed=11,
        zero_cols=None,
    )
    assert np.abs(pool_unmasked["pos_xv_masked"][:, AD_LEAK_COLS]).max() > 0.0

    # Masked via explicit zero_cols AND via MaskedEgoCacheProxy must be identical
    pool_explicit = build_loto_replay_pool(
        oracle=oracle,
        ego_cache=ego_raw,
        scorer=scorer,
        allowed_genes=allowed_genes,
        device=device,
        seed=11,
        zero_cols=AD_LEAK_COLS,
    )
    pool_proxy = build_loto_replay_pool(
        oracle=oracle,
        ego_cache=MaskedEgoCacheProxy(ego_raw, AD_LEAK_COLS),
        scorer=scorer,
        allowed_genes=allowed_genes,
        device=device,
        seed=11,
        zero_cols=None,
    )

    # Exact scorer delta_eta targets must remain identical to unmasked scorer targets
    np.testing.assert_allclose(pool_explicit["pos_delta"], pool_unmasked["pos_delta"], atol=1e-6)
    np.testing.assert_allclose(pool_proxy["pos_delta"], pool_unmasked["pos_delta"], atol=1e-6)
    np.testing.assert_allclose(pool_explicit["flip_delta"], pool_unmasked["flip_delta"], atol=1e-6)

    # All 5 world-model ego feature tensors in every fold must have exact zeros in AD_LEAK_COLS
    for pool in (pool_explicit, pool_proxy):
        fold_tr, fold_iv, fold_ev = partition_loto_fold_replay(
            pool, holdout_tissue_id=oracle.tissue_offset, rng=np.random.default_rng(99), val_frac=0.20
        )
        for split in (fold_tr, fold_iv):
            for k in ("cls_xv", "cls_xu", "tr_xv", "tr_xv_full", "tr_xu"):
                assert np.all(split[k][:, AD_LEAK_COLS] == 0.0), f"{k} leaked AD_LEAK_COLS"
        for k in ("cls_xv", "cls_xu"):
            assert np.all(fold_ev[k][:, AD_LEAK_COLS] == 0.0), f"eval {k} leaked AD_LEAK_COLS"


def test_loto_probability_aggregation_matches_predict_batch_exact_parity() -> None:
    torch.manual_seed(123)
    ego_dim = 32
    batch_size = 17
    ens = CEFWProbabilisticEnsemble(
        ego_dim=ego_dim, num_members=5, embed_dim=16, hidden_dim=32, num_rel_types=4
    )
    ens.eval()

    xv = torch.randn(batch_size, ego_dim)
    xu = torch.randn(batch_size, ego_dim)
    rel = torch.randint(0, 4, (batch_size,))
    anc = torch.randint(0, 2, (batch_size,))

    logits_m_t = ens.predict_outcome_logits_members(xv, xu, rel, anc)
    logits_m_np = logits_m_t.cpu().numpy()

    # Verify backward compatibility when calling predict_batch with default outcome_temp=1.0
    p_default, mu_d, sig_d, val_al_d, val_ep_d = ens.predict_batch(xv, xu, rel, anc, outcome_temp=1.0)
    assert p_default.shape == (batch_size, 3)
    assert mu_d.shape == (batch_size, 3)
    assert sig_d.shape == (batch_size, 3)
    assert val_al_d.shape == (batch_size, 3)
    assert val_ep_d.shape == (batch_size, 3)

    for temp in (0.6, 1.0, 1.75, 4.2):
        p_batch, _, _, _, _ = ens.predict_batch(xv, xu, rel, anc, outcome_temp=temp)
        p_torch_helper = ensemble_outcome_probs_from_logits(logits_m_t, outcome_temp=temp)
        p_np_helper = ensemble_probs_from_member_logits_np(logits_m_np, temp=temp)
        np.testing.assert_allclose(p_torch_helper.cpu().numpy(), p_batch.cpu().numpy(), atol=1e-6)
        np.testing.assert_allclose(p_np_helper, p_batch.cpu().numpy(), atol=1e-6)

    # Verify exact parity with optional logit_bias as well
    bias_np = np.array([-0.3, 0.5, -0.2], dtype=np.float32)
    bias_t = torch.from_numpy(bias_np)
    p_batch_b, _, _, _, _ = ens.predict_batch(xv, xu, rel, anc, outcome_temp=1.4, logit_bias=bias_t)
    p_torch_b = ensemble_outcome_probs_from_logits(logits_m_t, outcome_temp=1.4, logit_bias=bias_t)
    p_np_b = ensemble_probs_from_member_logits_np(logits_m_np, temp=1.4, logit_bias=bias_np)
    np.testing.assert_allclose(p_torch_b.cpu().numpy(), p_batch_b.cpu().numpy(), atol=1e-6)
    np.testing.assert_allclose(p_np_b, p_batch_b.cpu().numpy(), atol=1e-6)


def test_sparse_observed_tissue_fold_is_skipped_safely() -> None:
    # 4th observed tissue has only 2 edges -> below min_fold_val_edges=8
    oracle, ego_raw, scorer, allowed_genes = _make_synthetic_oracle_and_scorer(
        seed=19, obs_tissue_edge_counts=(28, 28, 28, 2)
    )
    wm_cfg = {
        "embed_dim": 16,
        "hidden_dim": 32,
        "lr": 0.0025,
        "weight_decay": 0.001,
        "ens_batch_size": 32,
        "ens_eval_every": 2,
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        t_opt, audit = fit_loto_ensemble_outcome_temp(
            oracle=oracle,
            ego_cache=ego_raw,
            scorer=scorer,
            allowed_genes=allowed_genes,
            wm_cfg=wm_cfg,
            device=torch.device("cpu"),
            seed=19,
            loto_num_members=2,
            loto_epochs=2,
            min_fold_val_edges=8,
            min_fold_train_edges=20,
        )

    assert np.isfinite(t_opt) and 0.5 <= t_opt <= 15.0
    assert audit["num_active_folds"] == 3
    assert len(audit["skipped_folds"]) == 1
    assert audit["skipped_folds"][0]["tissue"] == "obs_tissue_3"
    assert any("obs_tissue_3" in str(w.message) for w in caught)


def test_class_weighting_alignment_prevents_temperature_inflation() -> None:
    """When logits are calibrated under inverse-frequency ce_weights (shifted by +log w_c),
    naive unweighted NLL inflates T_out while matched NLL and class_prior_bias recover T~1.0."""
    rng = np.random.default_rng(2026)
    n = 3000
    # Imbalanced 3-class distribution (similar to observed eQTL replay)
    true_prior = np.array([0.05, 0.85, 0.10], dtype=np.float64)
    y = rng.choice(3, size=n, p=true_prior)

    # Construct true well-calibrated log-posterior logits for each sample
    # True posterior P(Y|X) via Gaussian class-conditional model
    means = np.array([[-1.5], [0.0], [1.5]])
    x = means[y, 0] + rng.normal(0.0, 1.0, size=n)
    log_p_x_given_y = -0.5 * (x[:, None] - means.T) ** 2
    true_logits = log_p_x_given_y + np.log(true_prior)[None, :]

    # Inverse-frequency CE training shifts Bayes-optimal logits by +log(w_c) where w_c = N / (3 N_c)
    counts = np.bincount(y, minlength=3).astype(np.float64)
    w_c = counts.sum() / (3.0 * counts)
    shifted_logits = true_logits + np.log(w_c)[None, :]
    # 5-member ensemble logits [M=5, N, 3]
    logits_m = np.repeat(shifted_logits[None, :, :], 5, axis=0)

    t_unweighted, _, _ = fit_ensemble_outcome_temperature(
        logits_m, y, nll_weighting="unweighted", class_prior_bias=False
    )
    t_matched, _, _ = fit_ensemble_outcome_temperature(
        logits_m, y, nll_weighting="matched", class_prior_bias=False
    )
    t_bias, bias_vec, _ = fit_ensemble_outcome_temperature(
        logits_m, y, nll_weighting="unweighted", class_prior_bias=True
    )

    assert t_unweighted > t_matched + 0.3
    assert abs(t_matched - 1.0) < 0.15
    assert abs(t_bias - 1.0) < 0.15
    assert bias_vec is not None and bias_vec.shape == (3,)


def test_fit_loto_ensemble_uses_train_prob_member_and_logs_audit_metrics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    oracle, ego_raw, scorer, allowed_genes = _make_synthetic_oracle_and_scorer(
        seed=42, obs_tissue_edge_counts=(28, 28, 28)
    )
    calls = []
    orig_train_member = loto_calibration._train_prob_member

    def spy_train_member(model, train_data, val_data, cfg, device, member_seed, beta_nll=0.5):
        calls.append({
            "epochs": cfg["ens_epochs"],
            "beta_nll": beta_nll,
            "n_tr_cls": len(train_data["cls_outcome"]),
            "n_tr_trans": len(train_data["tr_outcome"]),
            "n_va_cls": len(val_data["cls_outcome"]),
        })
        return orig_train_member(model, train_data, val_data, cfg, device, member_seed, beta_nll=beta_nll)

    monkeypatch.setattr(loto_calibration, "_train_prob_member", spy_train_member)

    wm_cfg = {
        "embed_dim": 16,
        "hidden_dim": 32,
        "lr": 0.0025,
        "weight_decay": 0.001,
        "ens_batch_size": 32,
        "ens_eval_every": 2,
    }
    t_opt, audit = fit_loto_ensemble_outcome_temp(
        oracle=oracle,
        ego_cache=ego_raw,
        scorer=scorer,
        allowed_genes=allowed_genes,
        wm_cfg=wm_cfg,
        device=torch.device("cpu"),
        seed=42,
        loto_num_members=2,
        loto_epochs=3,
        beta_nll=0.3,
        zero_cols=AD_LEAK_COLS,
        include_masked16_diag=True,
    )

    # 3 observed tissues x 2 ensemble members = 6 calls to _train_prob_member
    assert len(calls) == 6
    assert all(c["epochs"] == 3 and c["beta_nll"] == 0.3 for c in calls)
    assert np.isfinite(t_opt)
    for section in ("before", "after", "plain_before", "plain_after", "masked16_before", "masked16_after"):
        assert section in audit
        for metric in ("nll_3c", "ece_nn", "nonnull_auc"):
            assert metric in audit[section]
    assert "T_out_loto" in audit and "T_out_loto_masked16" in audit
    assert audit["zero_cols"] == sorted(AD_LEAK_COLS)


def test_loto_per_fold_observed_support_isolation_and_vmap_vs_sequential() -> None:
    """fit_loto_ensemble_outcome_temp must apply per-fold observed-support masking and support vmap training."""
    oracle, ego_raw, scorer, allowed_genes = _make_synthetic_oracle_and_scorer(
        seed=53, obs_tissue_edge_counts=(28, 28, 28)
    )
    wm_cfg = {
        "embed_dim": 16,
        "hidden_dim": 32,
        "lr": 0.0025,
        "weight_decay": 0.001,
        "ens_batch_size": 32,
        "ens_eval_every": 2,
    }

    # Spy on set_observed_support and zero_unobserved_residuals on CEFWProbabilisticEnsemble
    support_calls = []
    zero_calls = 0
    orig_set_support = CEFWProbabilisticEnsemble.set_observed_support
    orig_zero = CEFWProbabilisticEnsemble.zero_unobserved_residuals

    def spy_set_support(self, observed_rels=None, observed_ancestries=None):
        support_calls.append((np.asarray(observed_rels, dtype=bool).copy(), np.asarray(observed_ancestries, dtype=bool).copy()))
        return orig_set_support(self, observed_rels, observed_ancestries)

    def spy_zero(self):
        nonlocal zero_calls
        zero_calls += 1
        return orig_zero(self)

    with (
        pytest.MonkeyPatch.context() as mp,
    ):
        mp.setattr(CEFWProbabilisticEnsemble, "set_observed_support", spy_set_support)
        mp.setattr(CEFWProbabilisticEnsemble, "zero_unobserved_residuals", spy_zero)

        t_vmap, audit_vmap = fit_loto_ensemble_outcome_temp(
            oracle=oracle,
            ego_cache=ego_raw,
            scorer=scorer,
            allowed_genes=allowed_genes,
            wm_cfg=wm_cfg,
            device=torch.device("cpu"),
            seed=53,
            loto_num_members=2,
            loto_epochs=3,
            beta_nll=0.3,
            use_vmap=True,
        )
        t_seq, audit_seq = fit_loto_ensemble_outcome_temp(
            oracle=oracle,
            ego_cache=ego_raw,
            scorer=scorer,
            allowed_genes=allowed_genes,
            wm_cfg=wm_cfg,
            device=torch.device("cpu"),
            seed=53,
            loto_num_members=2,
            loto_epochs=3,
            beta_nll=0.3,
            use_vmap=False,
        )

    assert len(support_calls) >= 6  # >= 3 folds for vmap + 3 folds for sequential
    assert zero_calls >= 6
    # All observed tissues have anc=0 only; anc=1 must never be marked observed in any fold
    for obs_r, obs_a in support_calls:
        assert bool(obs_r[REL_GENE_TISSUE]) is True
        assert bool(obs_a[0]) is True
        assert bool(obs_a[1]) is False

    assert np.isfinite(t_vmap) and 0.5 <= t_vmap <= 15.0
    assert np.isfinite(t_seq) and 0.5 <= t_seq <= 15.0
    assert audit_vmap["num_active_folds"] == audit_seq["num_active_folds"] == 3
    assert audit_vmap["after"]["nll_3c"] <= audit_vmap["before"]["nll_3c"] + 1e-4
    assert audit_seq["after"]["nll_3c"] <= audit_seq["before"]["nll_3c"] + 1e-4

