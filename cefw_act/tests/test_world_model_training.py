"""Unit tests for CEFW world model training, calibration, leak masking, and replay dataset fixes."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from cefw_act.data.ego_cache import EgoSubgraphCache, compute_leak_mask_cols
from cefw_act.data.synthetic_oracle import EdgeArray, REL_GENE_TISSUE
from cefw_act.models.base_scorer import SignedHGTScorer
from cefw_act.models.edit_world_model import (
    CEFWProbabilisticMember,
    CEFWWorldModel,
    _iter_epoch_batches,
    _score_prob_member,
    _should_accept_polish,
    _train_prob_member,
    compute_multiclass_ece,
    train_cefw_world_model,
)
from cefw_act.models.replay_dataset import build_masked_edge_replay_data
from cefw_act.models.loto_calibration import MaskedEgoCacheProxy


def _make_synthetic_replay_data(
    n_cls: int = 40,
    n_tr: int = 40,
    ego_dim: int = 24,
    num_rel_types: int = 3,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    cls_xv = rng.standard_normal((n_cls, ego_dim)).astype(np.float32)
    cls_xu = rng.standard_normal((n_cls, ego_dim)).astype(np.float32)
    cls_rel = rng.integers(0, num_rel_types, size=n_cls, dtype=np.int64)
    cls_anc = rng.integers(0, 2, size=n_cls, dtype=np.int64)
    cls_outcome = rng.choice(np.array([-1, 0, 1], dtype=np.int64), size=n_cls)

    tr_xv = rng.standard_normal((n_tr, ego_dim)).astype(np.float32)
    tr_xu = rng.standard_normal((n_tr, ego_dim)).astype(np.float32)
    tr_rel = rng.integers(0, num_rel_types, size=n_tr, dtype=np.int64)
    tr_anc = rng.integers(0, 2, size=n_tr, dtype=np.int64)
    tr_outcome = rng.choice(np.array([-1, 0, 1], dtype=np.int64), size=n_tr)
    # Guarantee at least a few non-null transitions for InfoNCE/NLL
    if (tr_outcome != 0).sum() < min(n_tr, 4):
        tr_outcome[: min(n_tr, 4)] = 1
    tr_xv_full = tr_xv + 0.25 * rng.standard_normal((n_tr, ego_dim)).astype(np.float32)
    tr_delta_eta = np.where(
        tr_outcome == 0,
        0.0,
        0.5 * tr_outcome + 0.1 * rng.standard_normal(n_tr),
    ).astype(np.float32)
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


def test_outcome_polish_freezes_rollout_and_shared_compat():
    """Outcome polishing must keep bil_mat/compat_v/compat_u and rollout outputs identical."""
    torch.manual_seed(7)
    ego_dim = 20
    train_data = _make_synthetic_replay_data(n_cls=64, n_tr=64, ego_dim=ego_dim, seed=1)
    val_data = _make_synthetic_replay_data(n_cls=32, n_tr=32, ego_dim=ego_dim, seed=2)
    device = torch.device("cpu")

    model = CEFWWorldModel(ego_dim=ego_dim, embed_dim=16, hidden_dim=32, num_rel_types=3)

    # Capture rollout outputs & shared compatibility params right before outcome polish (epochs=0)
    model.eval()
    txv = torch.from_numpy(val_data["tr_xv"])
    txu = torch.from_numpy(val_data["tr_xu"])
    trel = torch.from_numpy(val_data["tr_rel"])
    tanc = torch.from_numpy(val_data["tr_anc"])
    toid = torch.from_numpy(val_data["tr_outcome"] + 1)
    with torch.no_grad():
        pre_zp, pre_delta = model.rollout(model.encode(txv), model.encode(txu), trel, tanc, toid)
    pre_bil_mat = {k: v.detach().clone() for k, v in model.bil_mat.state_dict().items()}
    pre_compat_v = {k: v.detach().clone() for k, v in model.compat_v.state_dict().items()}
    pre_compat_u = {k: v.detach().clone() for k, v in model.compat_u.state_dict().items()}

    # Run train_cefw_world_model with epochs=0 so ONLY the outcome polish phase executes
    trained, _ = train_cefw_world_model(
        model,
        train_data,
        val_data,
        {"epochs": 0, "batch_size": 32, "lr": 0.005},
        device,
    )

    for k, v in pre_bil_mat.items():
        assert torch.equal(trained.bil_mat.state_dict()[k].detach(), v)
    for k, v in pre_compat_v.items():
        assert torch.equal(trained.compat_v.state_dict()[k].detach(), v)
    for k, v in pre_compat_u.items():
        assert torch.equal(trained.compat_u.state_dict()[k].detach(), v)

    # requires_grad must be restored after polish
    assert all(p.requires_grad for p in trained.bil_mat.parameters())
    assert all(p.requires_grad for p in trained.compat_v.parameters())
    assert all(p.requires_grad for p in trained.compat_u.parameters())

    trained.eval()
    with torch.no_grad():
        post_zp, post_delta = trained.rollout(trained.encode(txv), trained.encode(txu), trel, tanc, toid)
    assert torch.allclose(post_zp, pre_zp, atol=0.0, rtol=0.0)
    assert torch.allclose(post_delta, pre_delta, atol=0.0, rtol=0.0)


def test_polish_guard_rejects_rollout_regressions():
    """Polish acceptance guard must reject regressions in recall_at_10, delta_rmse, or spearman_rho."""
    base = {"outcome_acc": 0.60, "spearman_rho": 0.70, "recall_at_10": 0.80, "delta_rmse": 0.25}
    # Improved outcome_acc with unchanged rollout metrics -> accepted
    assert _should_accept_polish(
        {"outcome_acc": 0.65, "spearman_rho": 0.70, "recall_at_10": 0.80, "delta_rmse": 0.25},
        base["outcome_acc"], base["spearman_rho"], base["recall_at_10"], base["delta_rmse"],
    )
    # Regressed recall_at_10 -> rejected
    assert not _should_accept_polish(
        {"outcome_acc": 0.80, "spearman_rho": 0.70, "recall_at_10": 0.79, "delta_rmse": 0.25},
        base["outcome_acc"], base["spearman_rho"], base["recall_at_10"], base["delta_rmse"],
    )
    # Regressed delta_rmse -> rejected
    assert not _should_accept_polish(
        {"outcome_acc": 0.80, "spearman_rho": 0.70, "recall_at_10": 0.80, "delta_rmse": 0.26},
        base["outcome_acc"], base["spearman_rho"], base["recall_at_10"], base["delta_rmse"],
    )
    # Regressed spearman_rho -> rejected
    assert not _should_accept_polish(
        {"outcome_acc": 0.80, "spearman_rho": 0.69, "recall_at_10": 0.80, "delta_rmse": 0.25},
        base["outcome_acc"], base["spearman_rho"], base["recall_at_10"], base["delta_rmse"],
    )


def test_iter_epoch_batches_duplicate_free():
    """Epoch-level randperm batching must never yield duplicate indices within any minibatch."""
    device = torch.device("cpu")
    cases = [
        (100, 32, 4),   # standard
        (257, 256, 2),  # tiny tail (< 8) triggers reshuffle
        (12, 64, 5),    # n_items < batch_size, wrapped across multiple steps
        (30, 16, 6),    # shorter array paired with longer steps
        (1, 16, 3),     # single element
    ]
    for n_items, bs, steps in cases:
        batches = _iter_epoch_batches(n_items, bs, steps, device)
        assert len(batches) == steps
        for b in batches:
            assert len(b) > 0
            assert len(b) <= min(bs, n_items)
            assert len(torch.unique(b)) == len(b), f"Duplicate indices in batch for case {(n_items, bs, steps)}"

    assert _iter_epoch_batches(0, 16, 3, device) == []


def test_infonce_minibatches_have_no_duplicates_in_training():
    """Both train_cefw_world_model and _train_prob_member must feed duplicate-free transition batches."""
    ego_dim = 16
    # Deliberately make n_cls != n_tr so the shorter transition array wraps
    train_data = _make_synthetic_replay_data(n_cls=80, n_tr=25, ego_dim=ego_dim, seed=10)
    val_data = _make_synthetic_replay_data(n_cls=20, n_tr=20, ego_dim=ego_dim, seed=11)
    # Give every transition row a unique tag in column 0 so duplicates are directly detectable
    train_data["tr_xv"][:, 0] = np.arange(len(train_data["tr_xv"]), dtype=np.float32) * 100.0
    device = torch.device("cpu")

    # 1. Deterministic world model
    det = CEFWWorldModel(ego_dim=ego_dim, embed_dim=12, hidden_dim=24, num_rel_types=3)
    seen_det_batches = []
    orig_encode = det.encode

    def spy_encode_det(x):
        if det.training and x.shape[0] > 0:
            col0 = x[:, 0].detach().cpu().numpy()
            # Transition batches have exact multiples of 100.0 in col0 (may be part of a fused encode batch)
            tr_mask = (np.abs(col0 % 100.0) < 1e-4) & (col0 >= 0.0)
            if int(tr_mask.sum()) >= 2:
                tr_col0 = col0[tr_mask]
                seen_det_batches.append(tr_col0)
                assert len(np.unique(tr_col0)) == len(tr_col0), "Duplicate sample found in det_wm InfoNCE batch"
        return orig_encode(x)

    det.encode = spy_encode_det  # type: ignore[method-assign]
    train_cefw_world_model(det, train_data, val_data, {"epochs": 3, "batch_size": 16}, device)
    assert len(seen_det_batches) > 0

    # 2. Probabilistic ensemble member
    prob = CEFWProbabilisticMember(ego_dim=ego_dim, embed_dim=12, hidden_dim=24, num_rel_types=3)
    seen_prob_batches = []
    orig_encode_p = prob.encode

    def spy_encode_prob(x):
        if prob.training and x.shape[0] > 0:
            col0 = x[:, 0].detach().cpu().numpy()
            tr_mask = (np.abs(col0 % 100.0) < 1e-4) & (col0 >= 0.0)
            if int(tr_mask.sum()) >= 2:
                tr_col0 = col0[tr_mask]
                seen_prob_batches.append(tr_col0)
                assert len(np.unique(tr_col0)) == len(tr_col0), "Duplicate sample found in prob_member InfoNCE batch"
        return orig_encode_p(x)

    prob.encode = spy_encode_prob  # type: ignore[method-assign]
    _train_prob_member(
        prob,
        train_data,
        val_data,
        {"ens_epochs": 3, "ens_batch_size": 16, "ens_eval_every": 3},
        device,
        member_seed=123,
    )
    assert len(seen_prob_batches) > 0


def test_prob_member_small_bootstrap_and_calibration_logging():
    """_train_prob_member must handle n_tr < 16 / n_cls < 16 and log/penalize val_nll and val_ece."""
    ego_dim = 16
    small_train = _make_synthetic_replay_data(n_cls=10, n_tr=9, ego_dim=ego_dim, seed=21)
    small_val = _make_synthetic_replay_data(n_cls=12, n_tr=12, ego_dim=ego_dim, seed=22)
    device = torch.device("cpu")

    member = CEFWProbabilisticMember(ego_dim=ego_dim, embed_dim=12, hidden_dim=24, num_rel_types=3)
    trained, logs = _train_prob_member(
        member,
        small_train,
        small_val,
        {"ens_epochs": 4, "ens_batch_size": 32, "ens_eval_every": 2},
        device,
        member_seed=42,
    )
    assert trained is member
    assert "val_nll" in logs and np.isfinite(logs["val_nll"])
    assert "val_ece" in logs and 0.0 <= logs["val_ece"] <= 1.0

    # Verify ECE calculation on calibrated vs overconfident predictions
    perfect_probs = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    y_idx = np.array([1, 0, 2])
    assert compute_multiclass_ece(perfect_probs, y_idx) == pytest.approx(0.0, abs=1e-6)
    wrong_overconf = np.array([[0.99, 0.005, 0.005], [0.005, 0.99, 0.005], [0.99, 0.005, 0.005]])
    assert compute_multiclass_ece(wrong_overconf, y_idx) > 0.9

    # Verify checkpoint score strictly penalizes worse val_nll and val_ece
    base_vm = {
        "spearman_rho": 0.6,
        "spearman_rho_expected": 0.5,
        "recall_at_10": 0.7,
        "outcome_acc": 0.65,
        "delta_rmse": 0.3,
        "val_nll": 0.2,
        "val_ece": 0.05,
    }
    worse_nll = {**base_vm, "val_nll": 1.2}
    worse_ece = {**base_vm, "val_ece": 0.35}
    assert _score_prob_member(base_vm) > _score_prob_member(worse_nll)
    assert _score_prob_member(base_vm) > _score_prob_member(worse_ece)


def test_dynamic_leak_mask_cols_ad_and_t2d():
    """Dynamic leak mask must cover static obs_deg and neighbor means on both AD and T2D."""
    # AD with esm2_pca_dim=0: core_dim=40, feat_dim=45, rel_stat_dim=40 -> nbr_offset=85
    ad_cols_0 = compute_leak_mask_cols("ad", core_dim=40, feat_dim=45, rel_stat_dim=40)
    assert ad_cols_0 == [9, 43, 44, 94, 128, 129]

    # T2D with esm2_pca_dim=0: core_dim=47, feat_dim=52, rel_stat_dim=40 -> nbr_offset=92
    t2d_cols_0 = compute_leak_mask_cols("t2d", core_dim=47, feat_dim=52, rel_stat_dim=40)
    assert t2d_cols_0 == [51, 143]

    # With esm2_pca_dim=32: AD core_dim=72, feat_dim=77, rel_stat_dim=40 -> nbr_offset=117
    ad_cols_32 = compute_leak_mask_cols("ad", core_dim=72, feat_dim=77, rel_stat_dim=40)
    assert ad_cols_32 == [9, 75, 76, 126, 192, 193]

    # With esm2_pca_dim=32: T2D core_dim=79, feat_dim=84, rel_stat_dim=40 -> nbr_offset=124
    t2d_cols_32 = compute_leak_mask_cols("t2d", core_dim=79, feat_dim=84, rel_stat_dim=40)
    assert t2d_cols_32 == [83, 207]

    # Verify MaskedEgoCacheProxy masks obs_deg and its neighbor mean on T2D while keeping scorer tensors unmasked
    core_dim = 47
    feat_dim = core_dim + 5
    num_nodes = 6
    node_features = np.ones((num_nodes, feat_dim), dtype=np.float32) * 0.5
    node_features[:, core_dim + 4] = 0.99  # static obs_deg
    node_type = np.array([0, 0, 0, 0, 1, 1], dtype=np.int64)
    node_ancestry = np.array([0, 0, 1, 1, 0, 1], dtype=np.int64)
    edges = EdgeArray(
        src=np.array([4, 5], dtype=np.int64),
        dst=np.array([0, 0], dtype=np.int64),
        rel_type=np.array([REL_GENE_TISSUE, REL_GENE_TISSUE], dtype=np.int64),
        ancestry=np.array([0, 1], dtype=np.int64),
        sign=np.array([1.0, 1.0], dtype=np.float32),
        beta=np.array([1.0, 1.0], dtype=np.float32),
    )
    cache = EgoSubgraphCache(num_nodes, node_features, node_type, node_ancestry, edges, num_rel_types=4)
    t2d_mask = compute_leak_mask_cols("t2d", core_dim, cache.feat_dim, cache.rel_stat_dim)
    proxy = MaskedEgoCacheProxy(cache, t2d_mask)

    ego_raw = cache.get_ego_summaries([0])[0]
    ego_masked = proxy.get_ego_summaries([0])[0]
    assert ego_raw[core_dim + 4] == pytest.approx(0.99)
    assert ego_raw[cache.feat_dim + cache.rel_stat_dim + core_dim + 4] == pytest.approx(0.99)
    assert ego_masked[core_dim + 4] == 0.0
    assert ego_masked[cache.feat_dim + cache.rel_stat_dim + core_dim + 4] == 0.0

    masked_summary = proxy.get_masked_summary(0, 4, REL_GENE_TISSUE, 0)
    assert masked_summary[core_dim + 4] == 0.0
    assert masked_summary[cache.feat_dim + cache.rel_stat_dim + core_dim + 4] == 0.0

    # Frozen scorer extraction stays unmasked
    local = proxy.extract_local_2hop_tensors([0])
    assert float(local["x"][0, core_dim + 4].item()) == pytest.approx(0.99)


def test_degree_matched_negative_sampling_and_edge_cases():
    """Negative destination genes must match positive degree distribution and handle saturation/empty splits."""
    num_genes = 20
    num_tissues = 30
    num_nodes = num_genes + num_tissues
    feat_dim = 12
    rng = np.random.default_rng(7)
    node_features = rng.standard_normal((num_nodes, feat_dim)).astype(np.float32)
    # Encode gene ID directly in column 0 so we can read back sampled destination genes from neg_xv
    node_features[:num_genes, 0] = np.arange(num_genes, dtype=np.float32)
    node_type = np.array([0] * num_genes + [1] * num_tissues, dtype=np.int64)
    node_ancestry = np.zeros(num_nodes, dtype=np.int64)

    # Make genes 0, 1 hubs (12 edges each) and genes 2..19 low-degree (1 edge each)
    src_list, dst_list = [], []
    for g in [0, 1]:
        for t in range(12):
            src_list.append(num_genes + t)
            dst_list.append(g)
    for g in range(2, num_genes):
        src_list.append(num_genes + (g % num_tissues))
        dst_list.append(g)
    n_edges = len(src_list)
    edges = EdgeArray(
        src=np.array(src_list, dtype=np.int64),
        dst=np.array(dst_list, dtype=np.int64),
        rel_type=np.full(n_edges, REL_GENE_TISSUE, dtype=np.int64),
        ancestry=np.zeros(n_edges, dtype=np.int64),
        sign=np.ones(n_edges, dtype=np.float32),
        beta=np.ones(n_edges, dtype=np.float32),
    )
    cache = EgoSubgraphCache(num_nodes, node_features, node_type, node_ancestry, edges, num_rel_types=3)
    scorer = SignedHGTScorer(in_dim=feat_dim, hidden_dim=16, num_heads=2, num_rel_types=3)
    device = torch.device("cpu")
    allowed = np.arange(num_genes, dtype=np.int64)

    tr_deg, va_deg = build_masked_edge_replay_data(
        edges, cache, scorer, allowed, (num_genes, num_nodes), node_ancestry, device,
        seed=42, neg_null_ratio=0.5, include_counterfactual_flips=False, degree_matched_neg=True,
    )
    tr_uni, va_uni = build_masked_edge_replay_data(
        edges, cache, scorer, allowed, (num_genes, num_nodes), node_ancestry, device,
        seed=42, neg_null_ratio=0.5, include_counterfactual_flips=False, degree_matched_neg=False,
    )

    # Extract negative destination gene IDs (outcome == 0) from column 0 of cls_xv
    neg_genes_deg = np.concatenate([
        tr_deg["cls_xv"][tr_deg["cls_outcome"] == 0, 0],
        va_deg["cls_xv"][va_deg["cls_outcome"] == 0, 0],
    ])
    neg_genes_uni = np.concatenate([
        tr_uni["cls_xv"][tr_uni["cls_outcome"] == 0, 0],
        va_uni["cls_xv"][va_uni["cls_outcome"] == 0, 0],
    ])
    hub_frac_deg = float(np.isin(np.round(neg_genes_deg).astype(int), [0, 1]).mean())
    hub_frac_uni = float(np.isin(np.round(neg_genes_uni).astype(int), [0, 1]).mean())
    # Hubs account for 24/42 = 57% of positives vs 2/20 = 10% uniform
    assert hub_frac_deg > hub_frac_uni + 0.15

    # Edge case: saturated hub genes (every tissue already connected to hub gene 0)
    sat_src, sat_dst = [], []
    for t in range(num_tissues):
        sat_src.append(num_genes + t)
        sat_dst.append(0)
    sat_src.append(num_genes)
    sat_dst.append(1)
    sat_edges = EdgeArray(
        src=np.array(sat_src, dtype=np.int64),
        dst=np.array(sat_dst, dtype=np.int64),
        rel_type=np.full(len(sat_src), REL_GENE_TISSUE, dtype=np.int64),
        ancestry=np.zeros(len(sat_src), dtype=np.int64),
        sign=np.ones(len(sat_src), dtype=np.float32),
        beta=np.ones(len(sat_src), dtype=np.float32),
    )
    sat_cache = EgoSubgraphCache(num_nodes, node_features, node_type, node_ancestry, sat_edges, num_rel_types=3)
    sat_tr, sat_va = build_masked_edge_replay_data(
        sat_edges, sat_cache, scorer, allowed, (num_genes, num_nodes), node_ancestry, device,
        seed=42, neg_null_ratio=0.4, include_counterfactual_flips=False, degree_matched_neg=True,
    )
    n_sat_neg = int((sat_tr["cls_outcome"] == 0).sum() + (sat_va["cls_outcome"] == 0).sum())
    assert n_sat_neg > 0

    # Edge case: n_pos == 0 (no matching target_rel_type edges) must not crash
    empty_tr, empty_va = build_masked_edge_replay_data(
        edges, cache, scorer, allowed, (num_genes, num_nodes), node_ancestry, device,
        seed=42, target_rel_type=2, degree_matched_neg=True,
    )
    assert len(empty_tr["cls_outcome"]) == 0
    assert len(empty_va["cls_outcome"]) == 0


def test_ancestry_disjoint_counterfactual_flip_splits():
    """Counterfactual flips must be split by (src, dst, rel, ancestry), never leaking across ancestries."""
    num_genes = 8
    num_tissues = 6
    num_nodes = num_genes + num_tissues
    feat_dim = 10
    rng = np.random.default_rng(99)
    node_features = rng.standard_normal((num_nodes, feat_dim)).astype(np.float32)
    # Encode node_id uniquely in column 0 so we can identify (src, dst, rel, anc) in packed splits
    node_features[:, 0] = np.arange(num_nodes, dtype=np.float32)
    node_type = np.array([0] * num_genes + [1] * num_tissues, dtype=np.int64)
    node_ancestry = np.zeros(num_nodes, dtype=np.int64)

    # Create paired edges with identical (src, dst, rel) under BOTH ancestry=0 and ancestry=1
    src_list, dst_list, anc_list = [], [], []
    for g in range(num_genes):
        for t_off in range(3):
            t_id = num_genes + t_off
            for anc in (0, 1):
                src_list.append(t_id)
                dst_list.append(g)
                anc_list.append(anc)
    n_edges = len(src_list)
    edges = EdgeArray(
        src=np.array(src_list, dtype=np.int64),
        dst=np.array(dst_list, dtype=np.int64),
        rel_type=np.full(n_edges, REL_GENE_TISSUE, dtype=np.int64),
        ancestry=np.array(anc_list, dtype=np.int64),
        sign=np.ones(n_edges, dtype=np.float32),
        beta=np.ones(n_edges, dtype=np.float32),
    )
    cache = EgoSubgraphCache(num_nodes, node_features, node_type, node_ancestry, edges, num_rel_types=3)
    scorer = SignedHGTScorer(in_dim=feat_dim, hidden_dim=16, num_heads=2, num_rel_types=3)
    device = torch.device("cpu")
    allowed = np.arange(num_genes, dtype=np.int64)

    tr, va = build_masked_edge_replay_data(
        edges, cache, scorer, allowed, (num_genes, num_nodes), node_ancestry, device,
        seed=7, neg_null_ratio=0.2, val_frac=0.35, include_counterfactual_flips=True,
    )

    def _nonnull_keys(split: dict[str, np.ndarray]) -> set[tuple[int, int, int, int]]:
        m = split["tr_outcome"] != 0
        srcs = np.round(split["tr_xu"][m, 0]).astype(int)
        dsts = np.round(split["tr_xv"][m, 0]).astype(int)
        rels = split["tr_rel"][m].astype(int)
        ancs = split["tr_anc"][m].astype(int)
        return set(zip(srcs.tolist(), dsts.tolist(), rels.tolist(), ancs.tolist()))

    tr_keys = _nonnull_keys(tr)
    va_keys = _nonnull_keys(va)
    # Zero overlap on full (src, dst, rel, ancestry) keys between train and val transitions (including flips!)
    assert len(tr_keys) > 0 and len(va_keys) > 0
    assert tr_keys.isdisjoint(va_keys), f"Cross-split flip leakage detected: {tr_keys & va_keys}"

    # Verify both ancestries are represented across splits and destination genes are strictly disjoint
    assert {a for _, _, _, a in tr_keys} == {0, 1}
    assert {a for _, _, _, a in va_keys} == {0, 1}
    tr_dsts = {d for _, d, _, _ in tr_keys}
    va_dsts = {d for _, d, _, _ in va_keys}
    assert tr_dsts.isdisjoint(va_dsts)


def test_go_cbed_posterior_kl_supervision_and_fp32_guard(monkeypatch: pytest.MonkeyPatch):
    """train_go_cbed_proxy must use _gaussian_kl_div in FP32 to train post_delta and out_emb."""
    from cefw_act.models import baselines_wm

    # 1. Verify _gaussian_kl_div FP32 guard with extreme FP16 inputs
    mu_t = torch.full((16, 8), 10.0, dtype=torch.float16)
    lv_t = torch.full((16, 8), 2.5, dtype=torch.float16)
    mu_p = torch.full((16, 8), -10.0, dtype=torch.float16)
    lv_p = torch.full((16, 8), -5.0, dtype=torch.float16)
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=True):
        kl_val = baselines_wm._gaussian_kl_div(mu_t, lv_t, mu_p, lv_p)
    assert kl_val.dtype == torch.float32
    assert torch.isfinite(kl_val) and float(kl_val.item()) > 0.0

    # 2. Verify train_go_cbed_proxy invokes _gaussian_kl_div and updates post_delta & out_emb
    torch.manual_seed(7)
    ego_dim = 20
    train_data = _make_synthetic_replay_data(n_cls=48, n_tr=48, ego_dim=ego_dim, num_rel_types=3, seed=7)
    rng = np.random.default_rng(7)
    gene_ego = rng.standard_normal((24, ego_dim)).astype(np.float32)
    gene_y = rng.integers(0, 2, size=24).astype(np.float32)

    kl_calls = []
    orig_kl = baselines_wm._gaussian_kl_div

    def spy_kl(mu_tgt, lv_tgt, mu_pred, lv_pred):
        out = orig_kl(mu_tgt, lv_tgt, mu_pred, lv_pred)
        kl_calls.append(float(out.detach().item()))
        return out

    monkeypatch.setattr(baselines_wm, "_gaussian_kl_div", spy_kl)

    model = baselines_wm.VariationalEIGProxy(ego_dim=ego_dim, latent_dim=16, hidden_dim=32, num_rel_types=3)
    out_before = {k: v.detach().clone() for k, v in model.out_emb.named_parameters()}
    post_before = {k: v.detach().clone() for k, v in model.post_delta.named_parameters()}

    model = baselines_wm.train_go_cbed_proxy(
        model,
        train_data,
        gene_ego,
        gene_y,
        cfg={"lr": 0.005, "epochs": 3, "lambda_post": 0.5, "use_amp": True},
        device=torch.device("cpu"),
    )

    assert len(kl_calls) == 3
    assert all(np.isfinite(v) for v in kl_calls)
    assert any(not torch.allclose(out_before[k], p.detach()) for k, p in model.out_emb.named_parameters())
    assert any(not torch.allclose(post_before[k], p.detach()) for k, p in model.post_delta.named_parameters())


def test_state_and_relation_conditioned_delta_head_and_vmap():
    """delta_head conditions on [z_v, dz, r_e, o_e, a_e, s_feats] and remains vmap-compatible."""
    from torch.func import functional_call, stack_module_state, vmap
    from cefw_act.models.edit_world_model import CEFWProbabilisticEnsemble

    torch.manual_seed(17)
    ego_dim, embed_dim, hidden_dim = 20, 16, 32
    expected_delta_in = embed_dim * 2 + 16 + 16 + 8 + 3

    det = CEFWWorldModel(ego_dim=ego_dim, embed_dim=embed_dim, hidden_dim=hidden_dim, num_rel_types=3)
    prob = CEFWProbabilisticMember(ego_dim=ego_dim, embed_dim=embed_dim, hidden_dim=hidden_dim, num_rel_types=3)
    assert det.delta_head.expected_in_dim == expected_delta_in
    assert prob.delta_head.expected_in_dim == expected_delta_in

    B = 12
    z_v = torch.randn(B, embed_dim)
    z_u = torch.randn(B, embed_dim)
    rel = torch.randint(0, 3, (B,))
    anc = torch.randint(0, 2, (B,))
    oidx = torch.tensor([0, 1, 2] * 4, dtype=torch.long)

    det.eval()
    prob.eval()
    with torch.no_grad():
        zp_det, dh_det = det.rollout(z_v, z_u, rel, anc, oidx)
        zp_prob, mu_prob, lv_prob = prob.rollout_dist(z_v, z_u, rel, anc, oidx)

    assert zp_det.shape == (B, embed_dim)
    assert dh_det.shape == (B,)
    assert zp_prob.shape == (B, embed_dim)
    assert mu_prob.shape == (B,) and lv_prob.shape == (B,)
    assert torch.isfinite(dh_det).all() and torch.isfinite(mu_prob).all() and torch.isfinite(lv_prob).all()
    null_m = oidx == 1
    assert torch.all(dh_det[null_m] == 0.0)
    assert torch.all(mu_prob[null_m] == 0.0)

    # Verify vmap inference & vmap ens_train_step with gradient flow through delta_head
    ens = CEFWProbabilisticEnsemble(
        ego_dim=ego_dim, num_members=3, embed_dim=embed_dim, hidden_dim=hidden_dim, num_rel_types=3
    )
    xv = torch.randn(B, ego_dim)
    xu = torch.randn(B, ego_dim)
    probs, mu, sig, v_al, v_ep = ens.predict_batch(xv, xu, rel, anc, use_amp=False)
    assert probs.shape == (B, 3) and mu.shape == (B, 3) and sig.shape == (B, 3)
    assert torch.isfinite(mu).all() and torch.isfinite(sig).all()

    params, buffers = stack_module_state(ens.members)
    template = ens.members[0]
    template.train()
    cls_y = oidx.clone()
    tr_xv_full = xv + 0.1 * torch.randn_like(xv)
    tr_delta = torch.where(oidx == 1, torch.zeros(B), torch.randn(B))
    ce_w = torch.ones(3)

    def _step_one(p, b):
        return functional_call(
            template,
            (p, b),
            (xv, xu, rel, anc, cls_y, xv, xu, tr_xv_full, rel, anc, oidx, tr_delta, ce_w),
            {
                "_mode": "ens_train_step",
                "beta_nll": 0.5,
                "lambda_nll": 0.75,
                "lambda_ce": 1.5,
                "lambda_var": 1.0,
                "var_c": 2.0,
                "cov_c": 0.08,
            },
        )

    losses = vmap(_step_one, in_dims=(0, 0), randomness="different")(params, buffers)
    assert losses.shape == (3,)
    assert torch.isfinite(losses).all()
    losses.sum().backward()
    for name, p in params.items():
        if p.requires_grad and p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite gradient in {name}"


def test_non_null_delta_and_corr_loss_edge_cases_and_vmap():
    """_non_null_corr_loss and _non_null_delta_loss are finite, vmap-safe, and NaN-free on edge cases."""
    from torch.func import vmap
    from cefw_act.models.edit_world_model import _non_null_corr_loss, _non_null_delta_loss

    # 1. Perfect positive & negative correlation on >= min_count non-null items
    target = torch.linspace(-2.0, 2.0, 12)
    nn_all = torch.ones(12, dtype=torch.bool)
    loss_pos = _non_null_corr_loss(target.clone(), target, nn_all, min_count=8)
    loss_neg = _non_null_corr_loss(-target.clone(), target, nn_all, min_count=8)
    assert float(loss_pos.item()) < 1e-4
    assert abs(float(loss_neg.item()) - 2.0) < 1e-4

    # 2. All-null batch: zero loss and finite zero gradients (no NaN)
    pred_null = torch.randn(12, requires_grad=True)
    nn_none = torch.zeros(12, dtype=torch.bool)
    l_corr_null = _non_null_corr_loss(pred_null, target, nn_none)
    l_delta_null = _non_null_delta_loss(pred_null, target, nn_none)
    assert torch.isfinite(l_corr_null) and float(l_corr_null.item()) == 0.0
    assert torch.isfinite(l_delta_null) and float(l_delta_null.item()) == 0.0
    l_delta_null.backward()
    assert pred_null.grad is not None and torch.isfinite(pred_null.grad).all()
    assert torch.all(pred_null.grad == 0.0)

    # 3. Sparse batch (< min_count): corr loss gated to 0, delta loss finite
    pred_sparse = torch.randn(12, requires_grad=True)
    nn_sparse = torch.tensor([True] * 4 + [False] * 8, dtype=torch.bool)
    assert float(_non_null_corr_loss(pred_sparse, target, nn_sparse, min_count=8).item()) == 0.0
    l_delta_sparse = _non_null_delta_loss(pred_sparse, target, nn_sparse)
    assert torch.isfinite(l_delta_sparse)
    l_delta_sparse.backward()
    assert pred_sparse.grad is not None and torch.isfinite(pred_sparse.grad).all()

    # 4. Constant-target and constant-pred batches: zero-variance denominator safety
    for p_init, t_val in [
        (torch.randn(12), torch.full((12,), 0.5)),
        (torch.full((12,), 0.25), torch.full((12,), 0.25)),
        (torch.full((12,), 0.0), target),
    ]:
        p_req = p_init.clone().detach().requires_grad_(True)
        l_d = _non_null_delta_loss(p_req, t_val, nn_all)
        assert torch.isfinite(l_d)
        l_d.backward()
        assert p_req.grad is not None and torch.isfinite(p_req.grad).all()

    # 5. vmap compatibility across M stacked members
    preds_m = torch.randn(4, 16, requires_grad=True)
    targets_m = torch.randn(4, 16)
    masks_m = torch.stack([
        torch.ones(16, dtype=torch.bool),
        torch.zeros(16, dtype=torch.bool),
        torch.tensor([True] * 5 + [False] * 11, dtype=torch.bool),
        torch.tensor([True] * 10 + [False] * 6, dtype=torch.bool),
    ])
    v_losses = vmap(_non_null_delta_loss)(preds_m, targets_m, masks_m)
    assert v_losses.shape == (4,) and torch.isfinite(v_losses).all()
    v_losses.sum().backward()
    assert preds_m.grad is not None and torch.isfinite(preds_m.grad).all()


def test_outcome_label_smoothing_and_validation_temperature_scaling():
    """Label smoothing trains cleanly and fit_world_model_outcome_temperature lowers NLL on overconfident logits."""
    from cefw_act.models.edit_world_model import fit_world_model_outcome_temperature

    torch.manual_seed(17)
    ego_dim = 20
    train_data = _make_synthetic_replay_data(n_cls=80, n_tr=80, ego_dim=ego_dim, seed=31)
    val_data = _make_synthetic_replay_data(n_cls=60, n_tr=60, ego_dim=ego_dim, seed=32)
    device = torch.device("cpu")

    model = CEFWWorldModel(ego_dim=ego_dim, embed_dim=16, hidden_dim=32, num_rel_types=3, dropout=0.3)
    trained, logs = train_cefw_world_model(
        model,
        train_data,
        val_data,
        {"epochs": 4, "polish_epochs": 10, "batch_size": 32, "outcome_label_smoothing": 0.1},
        device,
    )
    assert np.isfinite(logs["outcome_acc"])

    # Artificially sharpen final outcome_head layer to create strong overconfidence
    with torch.no_grad():
        trained.outcome_head[-1].weight.mul_(6.0)
        trained.outcome_head[-1].bias.mul_(6.0)

    t_opt, cal_info = fit_world_model_outcome_temperature(trained, val_data, device, use_amp=False)
    assert 0.25 <= t_opt <= 10.0
    assert t_opt > 1.2
    assert cal_info["val_nll_cal"] < cal_info["val_nll_raw"]
    assert cal_info["val_ece_cal"] <= cal_info["val_ece_raw"] + 1e-4

    # Empty validation split returns safe identity temperature 1.0
    t_empty, info_empty = fit_world_model_outcome_temperature(
        trained, {"cls_outcome": np.zeros(0, dtype=np.int64)}, device, use_amp=False
    )
    assert t_empty == pytest.approx(1.0)
    assert info_empty["outcome_temp"] == pytest.approx(1.0)



