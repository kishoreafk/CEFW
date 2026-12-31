"""Tests for selective T4 FP16 AMP, FP32 hazard guards, multiple-of-8 alignment, and convergence parity."""

from __future__ import annotations

import contextlib
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import torch
import torch.nn as nn
import yaml

from cefw_act.acquisition.witness_policy import (
    score_cefw_act_queries,
    score_ecsc_queries,
    score_go_cbed_queries,
    score_jepa_queries,
)
from cefw_act.data.ego_cache import EgoSubgraphCache
from cefw_act.data.synthetic_oracle import EdgeArray, QueryPoolMetadata, SyntheticConflictOracle
from cefw_act.models.amp_utils import (
    AMP_DTYPE,
    PaddedSequential,
    align_dim_8,
    amp_autocast,
    create_grad_scaler,
    fp32_autocast,
    is_amp_enabled,
    pad_to_multiple_of_8,
)
from cefw_act.models.base_scorer import (
    ChannelDecoupledSignedHGT,
    SignedHGTLayer,
    SignedHGTScorer,
    exact_counterfactual_logit_shifts,
    predict_logits,
    predict_mc_dropout_probs,
    train_base_scorer,
)
from cefw_act.models.baselines_wm import (
    EMAGraphJEPA,
    VariationalEIGProxy,
    evaluate_ema_jepa,
    online_update_go_cbed,
    train_ema_jepa_baseline,
    train_go_cbed_proxy,
)
from cefw_act.models.edit_world_model import (
    CEFWProbabilisticEnsemble,
    CEFWProbabilisticMember,
    CEFWWorldModel,
    beta_nll_loss,
    compute_infonce_loss,
    compute_vicreg_reg,
    evaluate_cefw_ensemble,
    evaluate_cefw_world_model,
    train_cefw_ensemble,
    train_cefw_world_model,
)
from cefw_act.models.replay_dataset import build_masked_edge_replay_data

ROOT = Path(__file__).resolve().parents[2]


def _make_small_synthetic_problem(seed: int = 42):
    """Build a compact synthetic oracle, ego cache, and replay dataset for fast parity tests."""
    oracle_cfg = {
        "num_genes": 160,
        "num_tissues": 40,
        "num_diseases": 30,
        "num_full_edges": 1800,
        "num_candidates": 40,
        "num_cal_genes": 30,
        "num_train_genes": 90,
        "feature_dim": 24,
        "hide_sas_rate": 0.65,
        "hide_eur_tissue_rate": 0.40,
        "hide_low_deg_boost": 0.15,
        "conflict_candidate_frac": 0.30,
        "null_pool_ratio": 0.35,
        "viability_target_prev": 0.45,
        "oracle_noise_std": 0.15,
    }
    oracle = SyntheticConflictOracle(oracle_cfg, seed=seed)
    ego_cache = EgoSubgraphCache(
        num_nodes=oracle.num_nodes,
        node_features=oracle.node_features,
        node_type=oracle.node_type,
        node_ancestry=oracle.node_ancestry,
        edges=oracle.obs_edges,
        max_neighbors_hop1=16,
        max_neighbors_hop2=8,
    )
    return oracle, ego_cache


def _assert_all_linear_aligned_8(module: nn.Module, name: str) -> None:
    """Assert every hidden and input nn.Linear projection has in_features % 8 == 0
    and (excluding 1/2/3-dim final output heads) out_features % 8 == 0.
    """
    for sub_name, sub in module.named_modules():
        if isinstance(sub, nn.Linear):
            if sub.out_features in (1, 2, 3) and "signed_readout" in sub_name:
                # Final 1-dim direct edge-kind readout head is excluded
                continue
            assert sub.in_features % 8 == 0, (
                f"{name}.{sub_name} has unaligned in_features={sub.in_features}"
            )
            if sub.out_features not in (1, 2, 3):
                assert sub.out_features % 8 == 0, (
                    f"{name}.{sub_name} has unaligned out_features={sub.out_features}"
                )


# ---------------------------------------------------------------------------
# 1. Shared AMP helper & YAML configuration tests
# ---------------------------------------------------------------------------


def test_amp_helper_strictly_fp16_never_bf16():
    assert AMP_DTYPE is torch.float16
    assert AMP_DTYPE is not torch.bfloat16

    assert is_amp_enabled(torch.device("cpu"), use_amp=True) is False
    assert is_amp_enabled(torch.device("cpu"), use_amp=False) is False
    assert is_amp_enabled(torch.device("cuda"), use_amp=False) is False
    assert create_grad_scaler(torch.device("cpu"), use_amp=True) is None
    assert create_grad_scaler(torch.device("cuda"), use_amp=False) is None
    assert isinstance(amp_autocast(torch.device("cpu"), use_amp=True), contextlib.nullcontext)
    assert isinstance(amp_autocast(torch.device("cuda"), use_amp=False), contextlib.nullcontext)

    with mock.patch("torch.cuda.is_available", return_value=True):
        assert is_amp_enabled(torch.device("cuda"), use_amp=True) is True
        assert is_amp_enabled(torch.device("cuda"), use_amp=False) is False
        ctx = amp_autocast(torch.device("cuda"), use_amp=True)
        assert isinstance(ctx, torch.amp.autocast)
        assert ctx.device == "cuda"
        assert ctx.fast_dtype is torch.float16
        scaler = create_grad_scaler(torch.device("cuda"), use_amp=True)
        assert isinstance(scaler, torch.amp.GradScaler)


def test_yaml_configs_contain_use_amp_flag():
    for rel_path, sections in [
        ("cefw_act/configs/proxy_replay.yaml", ["base_scorer", "world_model", "jepa_baseline"]),
        (
            "cefw_act/configs/synthetic.yaml",
            ["base_scorer", "world_model", "jepa_baseline", "go_cbed_baseline"],
        ),
    ]:
        cfg_path = ROOT / rel_path
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f)
        assert cfg.get("use_amp") is True, f"Missing top-level use_amp: true in {rel_path}"
        for sec in sections:
            assert cfg[sec].get("use_amp") is True, f"Missing {sec}.use_amp: true in {rel_path}"


# ---------------------------------------------------------------------------
# 2. Multiple-of-8 alignment tests (Requirement 6 & Acceptance Criterion 3)
# ---------------------------------------------------------------------------


def test_multiple_of_8_alignment_and_feature_contract_preserved():
    # EgoSubgraphCache preserves canonical ego_dim = 140 (47 + 4*2*5 + 47 + 6 = 140)
    empty_edges = EdgeArray(
        src=np.zeros(0, dtype=np.int64),
        dst=np.zeros(0, dtype=np.int64),
        rel_type=np.zeros(0, dtype=np.int64),
        ancestry=np.zeros(0, dtype=np.int64),
        sign=np.zeros(0, dtype=np.float32),
        beta=np.zeros(0, dtype=np.float32),
    )
    cache = EgoSubgraphCache(
        num_nodes=4,
        node_features=np.zeros((4, 47), dtype=np.float32),
        node_type=np.zeros(4, dtype=np.int64),
        node_ancestry=np.zeros(4, dtype=np.int64),
        edges=empty_edges,
        num_rel_types=4,
    )
    assert cache.ego_dim == 142
    assert cache.get_ego_summaries([0, 1]).shape == (2, 142)

    # Check exact padded dimensions specified in Requirement 6
    wm = CEFWWorldModel(ego_dim=140, embed_dim=64, hidden_dim=128, num_rel_types=4)
    assert wm.encoder[0].in_features == 144
    assert wm.outcome_head[2].in_features == 128
    assert wm.transition[0].in_features == 176
    assert wm.delta_head[0].in_features == 176
    _assert_all_linear_aligned_8(wm, "CEFWWorldModel")

    member = CEFWProbabilisticMember(ego_dim=140, embed_dim=64, hidden_dim=128, num_rel_types=4)
    assert member.encoder[0].in_features == 144
    assert member.delta_head[0].in_features == 176
    _assert_all_linear_aligned_8(member, "CEFWProbabilisticMember")

    ens = CEFWProbabilisticEnsemble(ego_dim=140, num_members=2, embed_dim=64, hidden_dim=128, num_rel_types=4)
    for mi, m in enumerate(ens.members):
        _assert_all_linear_aligned_8(m, f"CEFWProbabilisticEnsemble.member[{mi}]")

    jepa = EMAGraphJEPA(ego_dim=140, embed_dim=64, hidden_dim=128, num_rel_types=4)
    assert jepa.encoder[0].in_features == 144
    assert jepa.target_encoder[0].in_features == 144
    _assert_all_linear_aligned_8(jepa, "EMAGraphJEPA")

    go = VariationalEIGProxy(ego_dim=140, latent_dim=32, hidden_dim=96, num_rel_types=4)
    assert go.enc_mu[0].in_features == 144
    assert go.enc_logvar[0].in_features == 144
    assert go.post_delta[0].in_features == 88
    assert go.outcome_head[0].in_features == 80
    _assert_all_linear_aligned_8(go, "VariationalEIGProxy")

    scorer_s = SignedHGTScorer(in_dim=47, hidden_dim=64, num_heads=4, num_rel_types=4)
    assert scorer_s.in_proj[0].in_features == 48
    _assert_all_linear_aligned_8(scorer_s, "SignedHGTScorer")

    scorer_cd = ChannelDecoupledSignedHGT(in_dim=47, hidden_dim=64, num_heads=4, num_rel_types=4)
    assert scorer_cd.in_proj[0].in_features == 48
    _assert_all_linear_aligned_8(scorer_cd, "ChannelDecoupledSignedHGT")

    # Verify forward pass accepts unpadded 140-dim ego inputs seamlessly (including jepa.target_encoder)
    x140 = torch.randn(8, 140)
    rel = torch.zeros(8, dtype=torch.long)
    anc = torch.zeros(8, dtype=torch.long)
    oid = torch.full((8,), 2, dtype=torch.long)

    zv = wm.encode(x140)
    assert zv.shape == (8, 64)
    assert wm.predict_outcome_logits(zv, zv, rel, anc).shape == (8, 3)
    zp, dh = wm.rollout(zv, zv, rel, anc, oid)
    assert zp.shape == (8, 64) and dh.shape == (8,)

    assert jepa.encode(x140).shape == (8, 64)
    assert jepa.target_encoder(x140).shape == (8, 64)

    eig, po = go.compute_eig_scores(x140, x140, rel, anc)
    assert eig.shape == (8,) and po.shape == (8, 3)


# ---------------------------------------------------------------------------
# 3. All six FP32 numerical hazard guard tests (Requirement 5 & AC 2)
# ---------------------------------------------------------------------------


def _hazard_device() -> torch.device:
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def test_hazard1_beta_nll_loss_fp32_guard():
    device = _hazard_device()
    # Residual = 50.0, var clamped to 1e-4 -> 50^2 / 1e-4 = 2.5e7 (would overflow FP16 max 65504)
    mu = torch.zeros(32, device=device, dtype=torch.float16)
    target = torch.full((32,), 50.0, device=device, dtype=torch.float16)
    logvar = torch.full((32,), -20.0, device=device, dtype=torch.float16)

    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=True):
        loss = beta_nll_loss(mu, logvar, target, beta=0.5)

    assert loss.dtype == torch.float32
    assert torch.isfinite(loss).all()


def test_hazard2_compute_vicreg_reg_fp32_guard():
    device = _hazard_device()
    # 1,536 rows x 64 dims with scale 15.0 -> z_c.T @ z_c ~ 3.4e5 (overflows FP16 65504)
    torch.manual_seed(0)
    z = (torch.randn(1536, 64, device=device) * 15.0).half()

    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=True):
        tot, var_l, cov_l = compute_vicreg_reg(z, var_coeff=2.0, cov_coeff=0.08)

    assert tot.dtype == torch.float32
    assert var_l.dtype == torch.float32
    assert cov_l.dtype == torch.float32
    assert torch.isfinite(tot) and torch.isfinite(var_l) and torch.isfinite(cov_l)


def test_hazard3_compat_features_fp32_guard_and_preclamp():
    device = _hazard_device()
    wm = CEFWWorldModel(ego_dim=140, embed_dim=64, hidden_dim=128, num_rel_types=4).to(device)
    wm.eval()
    # Force large s_val > 500 so s_val.pow(2) would overflow FP16 without pre-clamp
    with torch.no_grad():
        wm.bil_mat.base.fill_(2.0)
    zv = torch.full((16, 64), 20.0, device=device, dtype=torch.float16)
    zu = torch.full((16, 64), 20.0, device=device, dtype=torch.float16)
    rel = torch.zeros(16, device=device, dtype=torch.long)
    anc = torch.zeros(16, device=device, dtype=torch.long)

    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=True):
        b_prod, s_feats = wm._compat_features(zv, zu, rel, anc)

    assert b_prod.dtype == torch.float32
    assert s_feats.dtype == torch.float32
    assert torch.isfinite(b_prod).all()
    assert torch.isfinite(s_feats).all()
    assert float(s_feats[:, 2].max().item()) <= 25.0 + 1e-5


def test_hazard4_infonce_normalize_fp32_guard():
    device = _hazard_device()
    # Near-zero norms (1e-7) where FP16 eps=1e-12 underflows to 0.0 -> 0/0 = NaN
    dz_pred = torch.full((16, 64), 1e-7, device=device, dtype=torch.float32)
    dz_true = torch.full((16, 64), 1e-7, device=device, dtype=torch.float32)
    # Also test exact FP16 zeros
    dz_zero = torch.zeros((16, 64), device=device, dtype=torch.float16)

    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=True):
        loss_tiny = compute_infonce_loss(dz_pred, dz_true, temperature=0.12)
        loss_zero = compute_infonce_loss(dz_zero, dz_zero, temperature=0.12)

    assert loss_tiny.dtype == torch.float32 and torch.isfinite(loss_tiny)
    assert loss_zero.dtype == torch.float32 and torch.isfinite(loss_zero)


def test_hazard5_binary_entropy_from_gauss_fp32_guard():
    device = _hazard_device()
    go = VariationalEIGProxy(ego_dim=140, latent_dim=32, hidden_dim=96).to(device)
    # Extreme logits (+/- 20) and subnormal FP16 variance (1e-6)
    mu_y = torch.tensor([-20.0, -10.0, 0.0, 10.0, 20.0], device=device, dtype=torch.float16)
    var_y = torch.tensor([1e-6, 0.0, 1e-5, 1e-6, 0.0], device=device, dtype=torch.float16)

    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=True):
        h = go.binary_entropy_from_gauss(mu_y, var_y)

    assert h.dtype == torch.float32
    assert torch.isfinite(h).all()
    assert (h >= 0.0).all()


def test_hazard6_base_scorer_graph_reductions_fp32_guard():
    device = _hazard_device()
    num_nodes = 16
    num_edges = 10000  # High-degree node 0 -> sum = 10000 * 10 = 100,000 > FP16 max 65,504
    cd = ChannelDecoupledSignedHGT(in_dim=24, hidden_dim=64, num_heads=4, num_rel_types=4).to(device)
    cd.eval()

    c_dst = torch.zeros(num_edges, device=device, dtype=torch.long)
    c_anc = torch.zeros(num_edges, device=device, dtype=torch.long)
    c_sign = torch.ones(num_edges, device=device, dtype=torch.float16)
    c_sign[1::2] = -1.0
    c_beta = torch.full((num_edges,), 10.0, device=device, dtype=torch.float16)

    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=True):
        stats = cd._compute_causal_stats(
            num_nodes, c_dst, c_anc, c_sign, c_beta, torch.float16, device
        )
    assert stats.dtype == torch.float32
    assert torch.isfinite(stats).all()

    # Also test tiny edges near 1e-6 denominator
    c_beta_tiny = torch.full((16,), 1e-7, device=device, dtype=torch.float32)
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=True):
        stats_tiny = cd._compute_causal_stats(
            num_nodes, c_dst[:16], c_anc[:16], c_sign[:16], c_beta_tiny, torch.float16, device
        )
    assert stats_tiny.dtype == torch.float32
    assert torch.isfinite(stats_tiny).all()

    # Test SignedHGTLayer.forward, SignedHGTScorer.forward_subgraph, ChannelDecoupledSignedHGT.forward_subgraph
    x = torch.randn(num_nodes, 24, device=device)
    node_type = torch.zeros(num_nodes, device=device, dtype=torch.long)
    edge_src = torch.arange(num_edges, device=device) % num_nodes
    edge_dst = torch.zeros(num_edges, device=device, dtype=torch.long)
    edge_rel = torch.ones(num_edges, device=device, dtype=torch.long)
    edge_anc = torch.zeros(num_edges, device=device, dtype=torch.long)
    edge_sign = torch.ones(num_edges, device=device, dtype=torch.float32)
    edge_beta = torch.full((num_edges,), 10.0, device=device, dtype=torch.float32)

    layer = SignedHGTLayer(hidden_dim=64, num_heads=4, num_rel_types=4).to(device).eval()
    scorer_s = SignedHGTScorer(in_dim=24, hidden_dim=64, num_heads=4, num_rel_types=4).to(device).eval()

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=True):
        h_out = layer(
            torch.randn(num_nodes, 64, device=device),
            node_type, edge_src, edge_dst, edge_rel, edge_anc, edge_sign, edge_beta,
        )
        logits_s, h_s = scorer_s.forward_subgraph(
            x, node_type, edge_src, edge_dst, edge_rel, edge_anc, edge_sign, edge_beta
        )
        logits_cd, h_cd = cd.forward_subgraph(
            x, node_type, edge_src, edge_dst, edge_rel, edge_anc, edge_sign, edge_beta
        )

    assert torch.isfinite(h_out).all()
    assert torch.isfinite(logits_s).all() and torch.isfinite(h_s).all()
    assert torch.isfinite(logits_cd).all() and torch.isfinite(h_cd).all()


# ---------------------------------------------------------------------------
# 4. use_amp=False reproduces FP32 path without invoking autocast or GradScaler
# ---------------------------------------------------------------------------


def test_use_amp_false_never_invokes_autocast_or_grad_scaler():
    device = _hazard_device()
    oracle, ego_cache = _make_small_synthetic_problem(seed=42)
    n_fit = int(len(oracle.train_genes) * 0.8)
    tr_g, va_g = oracle.train_genes[:n_fit], oracle.train_genes[n_fit:]

    def _forbid(*args, **kwargs):
        raise AssertionError("autocast/GradScaler must not be invoked when use_amp=False")

    with mock.patch("torch.amp.autocast", side_effect=_forbid), \
         mock.patch("torch.amp.GradScaler", side_effect=_forbid):
        scorer = SignedHGTScorer(in_dim=oracle.feature_dim, hidden_dim=32, num_heads=4)
        scorer, _ = train_base_scorer(
            scorer, oracle.node_features, oracle.node_type, oracle.obs_edges,
            tr_g, va_g, oracle.true_label, {"epochs": 4, "lr": 0.003, "use_amp": False}, device,
        )
        cand_logits, _ = predict_logits(
            scorer, oracle.node_features, oracle.node_type, oracle.obs_edges,
            oracle.cand_genes, device, use_amp=False,
        )
        _ = predict_mc_dropout_probs(
            scorer, oracle.node_features, oracle.node_type, oracle.obs_edges,
            oracle.cand_genes, device, mc_samples=2, use_amp=False,
        )
        allowed = np.concatenate([oracle.train_genes, oracle.cal_genes])
        tr_data, va_data = build_masked_edge_replay_data(
            oracle.obs_edges, ego_cache, scorer, allowed,
            tissue_range=(oracle.tissue_offset, oracle.disease_offset),
            node_ancestry=oracle.node_ancestry, device=device, seed=42,
            max_pos_edges=120, use_amp=False,
        )

        wm = CEFWWorldModel(ego_dim=ego_cache.ego_dim, embed_dim=32, hidden_dim=64)
        wm, _ = train_cefw_world_model(
            wm, tr_data, va_data, {"epochs": 4, "batch_size": 64, "use_amp": False}, device
        )

        ens = CEFWProbabilisticEnsemble(ego_dim=ego_cache.ego_dim, num_members=2, embed_dim=32, hidden_dim=64, num_rel_types=3)
        ens, _ = train_cefw_ensemble(
            ens, tr_data, va_data,
            {"ens_epochs": 4, "ens_batch_size": 64, "ens_eval_every": 4, "use_amp": False},
            device, base_seed=42,
        )

        jepa = EMAGraphJEPA(ego_dim=ego_cache.ego_dim, embed_dim=32, hidden_dim=64)
        jepa, _ = train_ema_jepa_baseline(
            jepa, tr_data, va_data, {"epochs": 4, "batch_size": 64, "use_amp": False}, device
        )

        go = VariationalEIGProxy(ego_dim=ego_cache.ego_dim, latent_dim=16, hidden_dim=32)
        go = train_go_cbed_proxy(
            go, tr_data, ego_cache.get_ego_summaries(tr_g.tolist()), oracle.true_label[tr_g],
            {"epochs": 4, "lr": 0.003, "use_amp": False}, device,
        )
        online_update_go_cbed(
            go, tr_data["cls_xv"][:16], tr_data["cls_xu"][:16],
            tr_data["cls_rel"][:16], tr_data["cls_anc"][:16], tr_data["cls_outcome"][:16],
            steps=2, device=device, use_amp=False,
        )

        queries = oracle.get_unmeasured_queries()
        sub_q = QueryPoolMetadata(
            query_id=queries.query_id[:32],
            src=queries.src[:32], dst=queries.dst[:32],
            rel_type=queries.rel_type[:32], ancestry=queries.ancestry[:32],
            prior_strength=queries.prior_strength[:32],
        )
        q_node = np.full(len(oracle.cand_genes), 0.7, dtype=np.float32)
        top_mask = np.ones(len(oracle.cand_genes), dtype=bool)

        _ = score_cefw_act_queries(wm, ego_cache, sub_q, oracle.cand_genes, cand_logits, q_node, top_mask, 0.2, device, use_amp=False)
        _ = score_jepa_queries(jepa, ego_cache, sub_q, device, use_amp=False)
        _ = score_go_cbed_queries(go, ego_cache, sub_q, device, use_amp=False)
        _ = score_ecsc_queries(ens, ego_cache, sub_q, oracle.cand_genes, cand_logits, q_node, 10, device, use_amp=False)
        _ = score_ecsc_queries(wm, ego_cache, sub_q, oracle.cand_genes, cand_logits, q_node, 10, device, use_amp=False)


# ---------------------------------------------------------------------------
# 5. Automated FP32-vs-FP16 convergence parity test (Requirement 7 & AC 1, 4)
# ---------------------------------------------------------------------------


def _run_full_pipeline_once(device: torch.device, use_amp: bool, seed: int = 42) -> dict:
    """Train and evaluate all 5 model families + scoring routines on a fixed seed."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    oracle, ego_cache = _make_small_synthetic_problem(seed=seed)
    n_fit = int(len(oracle.train_genes) * 0.8)
    tr_g, va_g = oracle.train_genes[:n_fit], oracle.train_genes[n_fit:]

    # 1. Base scorer (ChannelDecoupledSignedHGT)
    torch.manual_seed(seed + 1)
    scorer = ChannelDecoupledSignedHGT(
        in_dim=oracle.feature_dim, hidden_dim=32, num_heads=4, num_rel_types=3, causal_rel_types=(1, 2)
    )
    scorer, scorer_metrics = train_base_scorer(
        scorer, oracle.node_features, oracle.node_type, oracle.obs_edges,
        tr_g, va_g, oracle.true_label, {"epochs": 15, "lr": 0.003, "use_amp": use_amp}, device,
    )
    cand_logits, cand_h = predict_logits(
        scorer, oracle.node_features, oracle.node_type, oracle.obs_edges,
        oracle.cand_genes, device, use_amp=use_amp,
    )
    assert np.isfinite(cand_logits).all() and np.isfinite(cand_h).all()

    allowed = np.concatenate([oracle.train_genes, oracle.cal_genes])
    tr_data, va_data = build_masked_edge_replay_data(
        oracle.obs_edges, ego_cache, scorer, allowed,
        tissue_range=(oracle.tissue_offset, oracle.disease_offset),
        node_ancestry=oracle.node_ancestry, device=device, seed=seed,
        max_pos_edges=250, use_amp=use_amp,
    )

    # 2. CEFWWorldModel
    torch.manual_seed(seed + 2)
    wm = CEFWWorldModel(ego_dim=ego_cache.ego_dim, embed_dim=32, hidden_dim=64, num_rel_types=3)
    wm, wm_metrics = train_cefw_world_model(
        wm, tr_data, va_data,
        {"epochs": 15, "batch_size": 64, "lr": 0.0025, "use_amp": use_amp},
        device,
    )
    for k, v in wm_metrics.items():
        if isinstance(v, (int, float)):
            assert np.isfinite(v), f"Non-finite wm metric {k}={v}"

    # 3. CEFWProbabilisticEnsemble
    torch.manual_seed(seed + 3)
    ens = CEFWProbabilisticEnsemble(
        ego_dim=ego_cache.ego_dim, num_members=2, embed_dim=32, hidden_dim=64, num_rel_types=3
    )
    ens, ens_metrics = train_cefw_ensemble(
        ens, tr_data, va_data,
        {"ens_epochs": 12, "ens_batch_size": 64, "ens_eval_every": 6, "use_amp": use_amp},
        device, base_seed=seed,
    )
    for k, v in ens_metrics.items():
        if isinstance(v, (int, float)):
            assert np.isfinite(v), f"Non-finite ensemble metric {k}={v}"

    # 4. EMAGraphJEPA
    torch.manual_seed(seed + 4)
    jepa = EMAGraphJEPA(ego_dim=ego_cache.ego_dim, embed_dim=32, hidden_dim=64, num_rel_types=3)
    jepa, jepa_metrics = train_ema_jepa_baseline(
        jepa, tr_data, va_data,
        {"epochs": 10, "batch_size": 64, "use_amp": use_amp},
        device,
    )
    for k, v in jepa_metrics.items():
        if isinstance(v, (int, float)):
            assert np.isfinite(v), f"Non-finite jepa metric {k}={v}"

    # 5. VariationalEIGProxy
    torch.manual_seed(seed + 5)
    go = VariationalEIGProxy(ego_dim=ego_cache.ego_dim, latent_dim=16, hidden_dim=32, num_rel_types=3)
    go = train_go_cbed_proxy(
        go, tr_data, ego_cache.get_ego_summaries(tr_g.tolist()), oracle.true_label[tr_g],
        {"epochs": 10, "lr": 0.003, "use_amp": use_amp}, device,
    )
    online_update_go_cbed(
        go, tr_data["cls_xv"][:32], tr_data["cls_xu"][:32],
        tr_data["cls_rel"][:32], tr_data["cls_anc"][:32], tr_data["cls_outcome"][:32],
        steps=4, device=device, use_amp=use_amp,
    )

    # Acquisition scoring sanity check (all finite)
    queries = oracle.get_unmeasured_queries()
    sub_q = QueryPoolMetadata(
        query_id=queries.query_id[:64],
        src=queries.src[:64], dst=queries.dst[:64],
        rel_type=queries.rel_type[:64], ancestry=queries.ancestry[:64],
        prior_strength=queries.prior_strength[:64],
    )
    q_node = np.full(len(oracle.cand_genes), 0.7, dtype=np.float32)
    top_mask = np.ones(len(oracle.cand_genes), dtype=bool)
    sc_cefw, _ = score_cefw_act_queries(wm, ego_cache, sub_q, oracle.cand_genes, cand_logits, q_node, top_mask, 0.2, device, use_amp=use_amp)
    sc_jepa = score_jepa_queries(jepa, ego_cache, sub_q, device, use_amp=use_amp)
    sc_go, po_go = score_go_cbed_queries(go, ego_cache, sub_q, device, use_amp=use_amp)
    sc_ecsc, _ = score_ecsc_queries(ens, ego_cache, sub_q, oracle.cand_genes, cand_logits, q_node, 10, device, use_amp=use_amp)
    for arr_name, arr in [
        ("sc_cefw", sc_cefw), ("sc_jepa", sc_jepa), ("sc_go", sc_go), ("po_go", po_go), ("sc_ecsc", sc_ecsc)
    ]:
        assert np.isfinite(arr).all(), f"Non-finite values in {arr_name}"

    return {
        "scorer": scorer_metrics,
        "wm": wm_metrics,
        "ens": ens_metrics,
        "jepa": jepa_metrics,
        "go_eig_mean": float(sc_go.mean()),
    }


def test_fp32_vs_fp16_convergence_parity():
    """Verify FP32 (use_amp=False) vs AMP (use_amp=True) parity across all 5 model families.

    On CUDA, this compares true FP16 autocast + GradScaler against FP32.
    On CPU-only environments, this verifies exact FP32 bit-compatibility when use_amp=True is ignored.
    """
    device = _hazard_device()
    fp32_res = _run_full_pipeline_once(device, use_amp=False, seed=42)
    amp_res = _run_full_pipeline_once(device, use_amp=True, seed=42)

    if device.type == "cuda":
        # Tight convergence parity tolerances on CUDA FP16 vs FP32
        assert abs(fp32_res["scorer"]["val_auroc"] - amp_res["scorer"]["val_auroc"]) <= 0.03
        for model_key in ("wm", "ens"):
            assert abs(fp32_res[model_key]["spearman_rho"] - amp_res[model_key]["spearman_rho"]) <= 0.05
            assert abs(fp32_res[model_key]["outcome_acc"] - amp_res[model_key]["outcome_acc"]) <= 0.05
            assert abs(fp32_res[model_key]["recall_at_10"] - amp_res[model_key]["recall_at_10"]) <= 0.08
            assert abs(fp32_res[model_key]["delta_rmse"] - amp_res[model_key]["delta_rmse"]) <= 0.08
        assert abs(fp32_res["jepa"]["outcome_acc"] - amp_res["jepa"]["outcome_acc"]) <= 0.05
        assert abs(fp32_res["go_eig_mean"] - amp_res["go_eig_mean"]) <= 0.05
    else:
        # On CPU, use_amp=True must be bit-identical to use_amp=False
        assert fp32_res["scorer"]["val_auroc"] == amp_res["scorer"]["val_auroc"]
        for model_key in ("wm", "ens"):
            assert fp32_res[model_key]["spearman_rho"] == amp_res[model_key]["spearman_rho"]
            assert fp32_res[model_key]["outcome_acc"] == amp_res[model_key]["outcome_acc"]
            assert fp32_res[model_key]["recall_at_10"] == amp_res[model_key]["recall_at_10"]
            assert fp32_res[model_key]["delta_rmse"] == amp_res[model_key]["delta_rmse"]
        assert fp32_res["jepa"]["outcome_acc"] == amp_res["jepa"]["outcome_acc"]
        assert np.isclose(fp32_res["go_eig_mean"], amp_res["go_eig_mean"], atol=1e-6)


def test_outcome_head_layernorm_before_padding_and_zero_pad_invariance():
    """outcome_head must apply LayerNorm over true cls_in features before zero-padding to cls_in_pad."""
    torch.manual_seed(0)
    embed_dim = 64
    wm = CEFWWorldModel(ego_dim=140, embed_dim=embed_dim, hidden_dim=128, num_rel_types=4, dropout=0.0)
    wm.eval()
    cls_in = 16 * 2 + 3 + 16 + 8 + embed_dim  # 123 (unaligned)
    cls_in_pad = align_dim_8(cls_in)  # 128

    assert isinstance(wm.outcome_head[0], nn.LayerNorm)
    assert wm.outcome_head[0].normalized_shape == (cls_in,)
    assert isinstance(wm.outcome_head[2], nn.Linear)
    assert wm.outcome_head[2].in_features == cls_in_pad

    x = torch.randn(12, cls_in)
    with torch.no_grad():
        got = wm.outcome_head(x)
        # Manual reference: LayerNorm(cls_in) -> zero-pad -> Linear -> GELU -> Linear
        h = wm.outcome_head[0](x)
        h_pad = pad_to_multiple_of_8(h, cls_in_pad)
        ref = wm.outcome_head[5](wm.outcome_head[3](wm.outcome_head[2](h_pad)))
        torch.testing.assert_close(got, ref, atol=1e-6, rtol=0.0)

        # Mutating weights in padded columns [cls_in:cls_in_pad] must have zero effect on outputs
        wm.outcome_head[2].weight[:, cls_in:].add_(100.0)
        got_after = wm.outcome_head(x)
        torch.testing.assert_close(got_after, got, atol=1e-6, rtol=0.0)


def test_masked_infonce_loss_vmap_fp32_guard():
    from cefw_act.models.edit_world_model import _masked_infonce_loss

    device = _hazard_device()
    dz_zero = torch.zeros((16, 64), device=device, dtype=torch.float16)
    mask = torch.ones(16, device=device, dtype=torch.bool)
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=True):
        loss = _masked_infonce_loss(dz_zero, dz_zero, mask, min_count=8, temp=0.12)
    assert loss.dtype == torch.float32
    assert torch.isfinite(loss)


def test_amp_autocast_and_grad_scaler_wired_across_world_model_and_loto():
    """Verify amp_autocast and GradScaler hooks are actively entered in all trainers and logit inference."""
    from cefw_act.models import edit_world_model as ewm

    class _DummyScaler:
        def __init__(self):
            self.scale_calls = 0
            self.unscale_calls = 0
            self.step_calls = 0
            self.update_calls = 0

        def scale(self, loss):
            self.scale_calls += 1
            return loss

        def unscale_(self, opt):
            self.unscale_calls += 1

        def step(self, opt):
            self.step_calls += 1
            opt.step()

        def update(self):
            self.update_calls += 1

    autocast_calls = []

    def _spy_autocast(dev, use_amp=True):
        autocast_calls.append(bool(use_amp))
        return contextlib.nullcontext()

    scalers: list[_DummyScaler] = []

    def _spy_scaler(dev, use_amp=True):
        if not use_amp:
            return None
        s = _DummyScaler()
        scalers.append(s)
        return s

    rng = np.random.default_rng(9)
    ego_dim = 24
    n = 32
    data = {
        "cls_xv": rng.standard_normal((n, ego_dim)).astype(np.float32),
        "cls_xu": rng.standard_normal((n, ego_dim)).astype(np.float32),
        "cls_rel": rng.integers(0, 4, size=n, dtype=np.int64),
        "cls_anc": rng.integers(0, 2, size=n, dtype=np.int64),
        "cls_outcome": rng.choice(np.array([-1, 0, 1], dtype=np.int64), size=n),
        "tr_xv": rng.standard_normal((n, ego_dim)).astype(np.float32),
        "tr_xv_full": rng.standard_normal((n, ego_dim)).astype(np.float32),
        "tr_xu": rng.standard_normal((n, ego_dim)).astype(np.float32),
        "tr_rel": rng.integers(0, 4, size=n, dtype=np.int64),
        "tr_anc": rng.integers(0, 2, size=n, dtype=np.int64),
        "tr_outcome": np.array([-1, 1, 0, 1] * (n // 4), dtype=np.int64),
        "tr_delta_eta": rng.standard_normal(n).astype(np.float32),
    }
    device = torch.device("cpu")

    with (
        mock.patch.object(ewm, "amp_autocast", side_effect=_spy_autocast),
        mock.patch.object(ewm, "create_grad_scaler", side_effect=_spy_scaler),
    ):
        wm = CEFWWorldModel(ego_dim=ego_dim, embed_dim=16, hidden_dim=32, num_rel_types=4)
        ewm.train_cefw_world_model(
            wm, data, data, {"epochs": 1, "polish_epochs": 1, "batch_size": 16, "use_amp": True}, device
        )
        member = CEFWProbabilisticMember(ego_dim=ego_dim, embed_dim=16, hidden_dim=32, num_rel_types=4)
        ewm._train_prob_member(
            member, data, data, {"ens_epochs": 1, "ens_batch_size": 16, "ens_eval_every": 1, "use_amp": True},
            device, member_seed=1,
        )
        ens = CEFWProbabilisticEnsemble(ego_dim=ego_dim, num_members=2, embed_dim=16, hidden_dim=32, num_rel_types=4)
        ewm.train_cefw_ensemble(
            ens, data, data, {"ens_epochs": 1, "ens_batch_size": 16, "ens_eval_every": 1, "use_amp": True},
            device, base_seed=1,
        )
        logits = ens.predict_outcome_logits_members(
            torch.from_numpy(data["cls_xv"][:8]),
            torch.from_numpy(data["cls_xu"][:8]),
            torch.from_numpy(data["cls_rel"][:8]),
            torch.from_numpy(data["cls_anc"][:8]),
            use_amp=True,
        )
        assert logits.dtype == torch.float32
        assert logits.shape == (2, 8, 3)

        fold_specs = [(0, np.arange(0, 24), np.arange(24, 32)), (1, np.arange(8, 32), np.arange(0, 8))]
        oof_p, _ = ewm.train_loto_outcome_folds(
            data["cls_xv"], data["cls_xu"], data["cls_rel"], data["cls_anc"],
            ewm.outcome_val_to_idx(data["cls_outcome"]),
            fold_specs, ego_dim, {"ens_batch_size": 16, "use_amp": True}, device, seed=1, loto_epochs=1,
        )
        assert len(oof_p) == 2 and all(arr.dtype == np.float32 for arr in oof_p)

    # Every trainer created and stepped a scaler, and amp_autocast was entered with use_amp=True
    assert len(scalers) >= 5
    assert all(s.scale_calls > 0 and s.unscale_calls > 0 and s.step_calls > 0 and s.update_calls > 0 for s in scalers)
    assert len(autocast_calls) > 0 and all(autocast_calls)

