"""Verification tests for vectorized ensemble training/inference and LOTO calibration."""

from __future__ import annotations

import copy
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch.func import vmap

from cefw_act.acquisition.witness_policy import score_ecsc_queries
from cefw_act.models.edit_world_model import (
    CEFWProbabilisticEnsemble,
    CEFWProbabilisticMember,
    CEFWWorldModel,
    _masked_infonce_loss,
    _train_prob_member,
    beta_nll_loss,
    evaluate_cefw_ensemble,
    evaluate_cefw_world_model,
    outcome_val_to_idx,
    train_cefw_ensemble,
    train_cefw_world_model,
    train_loto_outcome_folds,
)


def _make_synthetic_replay_data(
    n_cls: int = 240,
    n_tr: int = 240,
    ego_dim: int = 136,
    seed: int = 123,
) -> dict:
    rng = np.random.default_rng(seed)
    w_cls = rng.normal(0.0, 0.5, size=(ego_dim, 3)).astype(np.float32)
    w_delta = rng.normal(0.0, 0.3, size=(ego_dim,)).astype(np.float32)

    cls_xv = rng.normal(0.0, 1.0, size=(n_cls, ego_dim)).astype(np.float32)
    cls_xu = rng.normal(0.0, 1.0, size=(n_cls, ego_dim)).astype(np.float32)
    cls_rel = rng.integers(0, 4, size=(n_cls,), dtype=np.int64)
    cls_anc = rng.integers(0, 2, size=(n_cls,), dtype=np.int64)
    logits = (cls_xv - cls_xu) @ w_cls
    cls_outcome = (logits.argmax(axis=1) - 1).astype(np.int64)

    tr_xv = rng.normal(0.0, 1.0, size=(n_tr, ego_dim)).astype(np.float32)
    tr_xu = rng.normal(0.0, 1.0, size=(n_tr, ego_dim)).astype(np.float32)
    tr_rel = rng.integers(0, 4, size=(n_tr,), dtype=np.int64)
    tr_anc = rng.integers(0, 2, size=(n_tr,), dtype=np.int64)
    tr_outcome = rng.choice([-1, 0, 1], size=(n_tr,), p=[0.35, 0.30, 0.35]).astype(np.int64)
    shift = (tr_outcome[:, None].astype(np.float32)) * (0.25 * tr_xu)
    tr_xv_full = (tr_xv + shift).astype(np.float32)
    tr_delta_eta = (tr_outcome.astype(np.float32) * (0.2 * (tr_xv @ w_delta))).astype(np.float32)
    tr_delta_eta[tr_outcome == 0] = 0.0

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


@torch.no_grad()
def _sequential_predict_batch_ref(
    ens: CEFWProbabilisticEnsemble,
    xv: torch.Tensor,
    xu: torch.Tensor,
    rel: torch.Tensor,
    anc: torch.Tensor,
    outcome_temp: float = 1.0,
):
    """Exact original sequential baseline for CEFWProbabilisticEnsemble.predict_batch."""
    B = xv.shape[0]
    M = ens.num_members
    device = xv.device
    t_out = max(float(outcome_temp), 1e-4)
    p_all = torch.zeros((M, B, 3), device=device, dtype=torch.float32)
    mu_all = torch.zeros((M, B, 3), device=device, dtype=torch.float32)
    va_all = torch.zeros((M, B, 3), device=device, dtype=torch.float32)
    for mi, m in enumerate(ens.members):
        m.eval()
        zv = m.encode(xv)
        zu = m.encode(xu)
        o_logits = m.predict_outcome_logits(zv, zu, rel, anc)
        p_all[mi] = F.softmax(o_logits / t_out if t_out != 1.0 else o_logits, dim=-1)
        for k_idx in range(3):
            ok = torch.full((B,), k_idx, dtype=torch.long, device=device)
            _, mu_k, lv_k = m.rollout_dist(zv, zu, rel, anc, ok)
            mu_all[mi, :, k_idx] = mu_k
            if k_idx != 1:
                va_all[mi, :, k_idx] = torch.exp(lv_k).clamp(min=1e-4, max=25.0)
    p_bar = p_all.mean(dim=0)
    mu_bar = mu_all.mean(dim=0)
    var_al = va_all.mean(dim=0)
    var_ep = mu_all.var(dim=0, unbiased=False)
    var_ep[:, 1] = 0.0
    sigma_tot = torch.sqrt((var_al + var_ep).clamp(min=0.0) + 1e-6)
    sigma_tot[:, 1] = 0.0
    return p_bar, mu_bar, sigma_tot, var_al, var_ep


@pytest.mark.parametrize("ego_dim", [136, 214])
@pytest.mark.parametrize("outcome_temp", [1.0, 2.35])
def test_predict_batch_and_logits_parity(ego_dim: int, outcome_temp: float):
    torch.manual_seed(7)
    device = torch.device("cpu")
    ens = CEFWProbabilisticEnsemble(ego_dim=ego_dim, num_members=5).to(device)
    ens.eval()

    B = 64
    xv = torch.randn(B, ego_dim, device=device)
    xu = torch.randn(B, ego_dim, device=device)
    rel = torch.randint(0, 4, (B,), device=device)
    anc = torch.randint(0, 2, (B,), device=device)

    ref_p, ref_mu, ref_sig, ref_val, ref_vep = _sequential_predict_batch_ref(
        ens, xv, xu, rel, anc, outcome_temp=outcome_temp
    )
    got_p, got_mu, got_sig, got_val, got_vep = ens.predict_batch(
        xv, xu, rel, anc, outcome_temp=outcome_temp
    )

    assert torch.allclose(got_p, ref_p, atol=1e-5)
    assert torch.allclose(got_mu, ref_mu, atol=1e-5)
    assert torch.allclose(got_sig, ref_sig, atol=1e-5)
    assert torch.allclose(got_val, ref_val, atol=1e-5)
    assert torch.allclose(got_vep, ref_vep, atol=1e-5)
    assert torch.all(got_mu[:, 1] == 0.0)
    assert torch.all(got_sig[:, 1] == 0.0)
    assert torch.all(got_vep[:, 1] == 0.0)

    # Pre-encoded latent entry point parity
    zv_all = ens.encode_members(xv)
    zu_all = ens.encode_members(xu)
    lat_p, lat_mu, lat_sig, lat_val, lat_vep = ens.predict_batch_from_latents(
        zv_all, zu_all, rel, anc, outcome_temp=outcome_temp
    )
    assert torch.allclose(lat_p, ref_p, atol=1e-5)
    assert torch.allclose(lat_mu, ref_mu, atol=1e-5)
    assert torch.allclose(lat_sig, ref_sig, atol=1e-5)
    assert torch.allclose(lat_val, ref_val, atol=1e-5)
    assert torch.allclose(lat_vep, ref_vep, atol=1e-5)

    # predict_outcome_logits_members parity
    got_logits = ens.predict_outcome_logits_members(xv, xu, rel, anc)
    ref_logits = torch.stack(
        [m.predict_outcome_logits(m.encode(xv), m.encode(xu), rel, anc) for m in ens.members],
        dim=0,
    )
    assert torch.allclose(got_logits, ref_logits, atol=1e-5)

    # Stale cache safety: mutate member 2 directly and verify cache refreshes automatically
    with torch.no_grad():
        ens.members[2].outcome_head[-1].bias.add_(1.5)
    got_logits_after = ens.predict_outcome_logits_members(xv, xu, rel, anc)
    ref_logits_after = torch.stack(
        [m.predict_outcome_logits(m.encode(xv), m.encode(xu), rel, anc) for m in ens.members],
        dim=0,
    )
    assert torch.allclose(got_logits_after, ref_logits_after, atol=1e-5)

    # Empty batch handling
    empty_xv = torch.zeros(0, ego_dim, device=device)
    empty_r = torch.zeros(0, dtype=torch.long, device=device)
    ep, emu, esig, _, _ = ens.predict_batch(empty_xv, empty_xv, empty_r, empty_r)
    assert ep.shape == (0, 3) and emu.shape == (0, 3) and esig.shape == (0, 3)


def test_zero_null_rollout_and_single_compat_call():
    torch.manual_seed(11)
    device = torch.device("cpu")
    ego_dim = 136
    ens = CEFWProbabilisticEnsemble(ego_dim=ego_dim, num_members=5).to(device)
    ens.eval()

    B = 32
    xv = torch.randn(B, ego_dim, device=device)
    xu = torch.randn(B, ego_dim, device=device)
    rel = torch.randint(0, 4, (B,), device=device)
    anc = torch.randint(0, 2, (B,), device=device)

    compat_calls = 0
    rollout_calls = 0
    saw_null_outcome = False

    orig_compat = CEFWProbabilisticMember._compat_features
    orig_rollout_dist = CEFWProbabilisticMember.rollout_dist

    def wrapped_compat(self, *args, **kwargs):
        nonlocal compat_calls
        compat_calls += 1
        return orig_compat(self, *args, **kwargs)

    def wrapped_rollout_dist(self, z_v, z_u, rel_type, ancestry, outcome_idx, s_feats=None):
        nonlocal rollout_calls, saw_null_outcome
        rollout_calls += 1
        # Inside vmap, outcome_idx is non-batched or batched; check values when concrete
        if (outcome_idx == 1).any():
            saw_null_outcome = True
        assert s_feats is not None, "s_feats should be cached and passed into rollout_dist"
        return orig_rollout_dist(self, z_v, z_u, rel_type, ancestry, outcome_idx, s_feats=s_feats)

    with (
        patch.object(CEFWProbabilisticMember, "_compat_features", wrapped_compat),
        patch.object(CEFWProbabilisticMember, "rollout_dist", wrapped_rollout_dist),
    ):
        ens.predict_batch(xv, xu, rel, anc, outcome_temp=1.5)

    # Under vmap, Python body executes once per batch across all M=5 members
    assert compat_calls == 1
    assert rollout_calls == 1
    assert not saw_null_outcome


class _MockEgoCache:
    def __init__(self, features: np.ndarray):
        self._features = features
        self.ego_dim = features.shape[1]

    def get_ego_summaries(self, node_ids):
        return self._features[np.asarray(node_ids, dtype=np.int64)]


class _MockQueries:
    def __init__(self, src, dst, rel_type, ancestry):
        self.src = np.asarray(src, dtype=np.int64)
        self.dst = np.asarray(dst, dtype=np.int64)
        self.rel_type = np.asarray(rel_type, dtype=np.int64)
        self.ancestry = np.asarray(ancestry, dtype=np.int64)

    def __len__(self):
        return len(self.src)


@pytest.mark.parametrize("outcome_temp", [1.0, 2.2])
@pytest.mark.parametrize("use_rem_var_only", [False, True])
def test_score_ecsc_queries_parity_and_unique_node_encoding(outcome_temp: float, use_rem_var_only: bool):
    torch.manual_seed(19)
    rng = np.random.default_rng(19)
    device = torch.device("cpu")
    ego_dim = 136
    n_nodes = 50
    features = rng.normal(0.0, 1.0, size=(n_nodes, ego_dim)).astype(np.float32)
    ego_cache = _MockEgoCache(features)

    # 300 edges over only 40 unique nodes (heavy node reuse across edges)
    src = rng.integers(0, 8, size=300)
    dst = rng.integers(10, 42, size=300)
    rel = rng.integers(0, 4, size=300)
    anc = rng.integers(0, 2, size=300)
    queries = _MockQueries(src, dst, rel, anc)
    unique_count = len(np.unique(np.concatenate([src, dst])))

    cand_genes = np.arange(10, 45, dtype=np.int64)
    cand_logits = rng.normal(0.0, 1.5, size=len(cand_genes)).astype(np.float32)
    q_per_node = np.full(len(cand_genes), 0.85, dtype=np.float32)

    ens = CEFWProbabilisticEnsemble(ego_dim=ego_dim, num_members=5).to(device)
    ens.eval()

    # Baseline wrapper exposing ONLY predict_batch (forces raw per-edge baseline path)
    class _LegacyEnsembleWrapper:
        def __init__(self, inner):
            self._inner = inner

        def eval(self):
            self._inner.eval()

        def predict_batch(self, xv, xu, rt, at, outcome_temp=1.0):
            return _sequential_predict_batch_ref(self._inner, xv, xu, rt, at, outcome_temp=outcome_temp)

    ref_scores, ref_info = score_ecsc_queries(
        _LegacyEnsembleWrapper(ens),
        ego_cache,
        queries,
        cand_genes,
        cand_logits,
        q_per_node,
        stability_top_k=10,
        device=device,
        batch_size=128,
        outcome_temp=outcome_temp,
        use_tau_cal=True,
        use_rem_var_only=use_rem_var_only,
    )

    encoded_rows = 0
    orig_encode_members = ens.encode_members

    def spy_encode_members(ego_x):
        nonlocal encoded_rows
        encoded_rows += int(ego_x.shape[0])
        return orig_encode_members(ego_x)

    with patch.object(ens, "encode_members", side_effect=spy_encode_members):
        got_scores, got_info = score_ecsc_queries(
            ens,
            ego_cache,
            queries,
            cand_genes,
            cand_logits,
            q_per_node,
            stability_top_k=10,
            device=device,
            batch_size=128,
            outcome_temp=outcome_temp,
            use_tau_cal=True,
            use_rem_var_only=use_rem_var_only,
        )

    assert encoded_rows == unique_count, f"Expected {unique_count} encoded nodes, got {encoded_rows}"
    assert np.allclose(got_scores, ref_scores, atol=1e-5)
    assert np.allclose(got_info["pred_probs"], ref_info["pred_probs"], atol=1e-5)
    assert np.allclose(got_info["pred_mu"], ref_info["pred_mu"], atol=1e-5)
    assert np.allclose(got_info["pred_sigma"], ref_info["pred_sigma"], atol=1e-5)

    # Single-model path: verify zero k_idx == 1 rollouts and parity
    single_wm = CEFWWorldModel(ego_dim=ego_dim, num_rel_types=4).to(device)
    single_wm.eval()
    saw_null = False
    orig_rollout = single_wm.rollout

    def spy_rollout(zv, zu, rt, at, ok, s_feats=None):
        nonlocal saw_null
        if (ok == 1).any():
            saw_null = True
        return orig_rollout(zv, zu, rt, at, ok, s_feats=s_feats)

    with patch.object(single_wm, "rollout", side_effect=spy_rollout):
        s_scores, s_info = score_ecsc_queries(
            single_wm,
            ego_cache,
            queries,
            cand_genes,
            cand_logits,
            q_per_node,
            stability_top_k=10,
            device=device,
            batch_size=128,
            outcome_temp=outcome_temp,
        )
    assert not saw_null
    assert np.all(s_info["pred_mu"][:, 1] == 0.0)
    assert np.isfinite(s_scores).all()


@pytest.mark.parametrize("nn_cnt", [0, 3, 4, 7, 8, 16, 32])
def test_masked_beta_nll_and_infonce_exact_parity(nn_cnt: int):
    torch.manual_seed(23 + nn_cnt)
    B, D = 32, 64
    mask = torch.zeros(B, dtype=torch.bool)
    if nn_cnt > 0:
        mask[:nn_cnt] = True

    mu = torch.randn(B, requires_grad=True)
    lv = torch.randn(B, requires_grad=True)
    tgt = torch.randn(B)

    got_nll = beta_nll_loss(mu, lv, tgt, beta=0.5, mask=mask, min_count=4)
    got_nll.backward()
    got_mu_g = mu.grad.clone()
    got_lv_g = lv.grad.clone()

    mu2 = mu.detach().clone().requires_grad_(True)
    lv2 = lv.detach().clone().requires_grad_(True)
    if nn_cnt >= 4:
        ref_nll = beta_nll_loss(mu2[mask], lv2[mask], tgt[mask], beta=0.5)
    else:
        ref_nll = mu2.new_tensor(0.0)
    if ref_nll.requires_grad:
        ref_nll.backward()
        ref_mu_g = mu2.grad.clone()
        ref_lv_g = lv2.grad.clone()
    else:
        ref_mu_g = torch.zeros_like(mu2)
        ref_lv_g = torch.zeros_like(lv2)

    assert torch.allclose(got_nll, ref_nll, atol=1e-6)
    assert torch.allclose(got_mu_g, ref_mu_g, atol=1e-6)
    assert torch.allclose(got_lv_g, ref_lv_g, atol=1e-6)

    # Masked InfoNCE parity (including zero vectors on null rows!)
    dz_p = torch.randn(B, D) * mask.float().unsqueeze(-1)
    dz_p.requires_grad_(True)
    dz_t = torch.randn(B, D) * mask.float().unsqueeze(-1)

    got_nce = _masked_infonce_loss(dz_p, dz_t, mask, min_count=8, temp=0.12)
    got_nce.backward()
    got_dz_g = dz_p.grad.clone()
    assert torch.isfinite(got_dz_g).all()

    dz_p2 = dz_p.detach().clone().requires_grad_(True)
    if nn_cnt >= 8:
        zp_n = F.normalize(dz_p2[mask], dim=-1)
        zt_n = F.normalize(dz_t[mask], dim=-1)
        sim_mat = (zp_n @ zt_n.T) / 0.12
        t_idx = torch.arange(sim_mat.shape[0])
        ref_nce = 0.5 * (F.cross_entropy(sim_mat, t_idx) + F.cross_entropy(sim_mat.T, t_idx))
        ref_nce.backward()
        ref_dz_g = dz_p2.grad.clone()
    else:
        ref_nce = dz_p2.new_tensor(0.0)
        ref_dz_g = torch.zeros_like(dz_p2)

    assert torch.allclose(got_nce, ref_nce, atol=1e-5)
    assert torch.allclose(got_dz_g, ref_dz_g, atol=1e-5)


def test_masked_losses_under_vmap_mixed_counts():
    torch.manual_seed(31)
    M, B, D = 5, 24, 32
    masks = torch.zeros(M, B, dtype=torch.bool)
    counts = [0, 3, 5, 10, 24]
    for i, c in enumerate(counts):
        if c > 0:
            masks[i, :c] = True

    mu = torch.randn(M, B, requires_grad=True)
    lv = torch.randn(M, B, requires_grad=True)
    tgt = torch.randn(M, B)
    dz_p = (torch.randn(M, B, D) * masks.float().unsqueeze(-1)).requires_grad_(True)
    dz_t = torch.randn(M, B, D) * masks.float().unsqueeze(-1)

    nll_v = vmap(lambda m_, l_, t_, mk: beta_nll_loss(m_, l_, t_, beta=0.5, mask=mk, min_count=4))(
        mu, lv, tgt, masks
    )
    nce_v = vmap(lambda p_, t_, mk: _masked_infonce_loss(p_, t_, mk, min_count=8))(dz_p, dz_t, masks)
    (nll_v.sum() + nce_v.sum()).backward()

    assert nll_v[0].item() == 0.0 and nll_v[1].item() == 0.0 and nll_v[2].item() != 0.0
    assert nce_v[0].item() == 0.0 and nce_v[2].item() == 0.0 and nce_v[3].item() > 0.0
    assert torch.isfinite(mu.grad).all()
    assert torch.isfinite(lv.grad).all()
    assert torch.isfinite(dz_p.grad).all()


def test_train_cefw_ensemble_vmap_single_upload_and_diversity():
    device = torch.device("cpu")
    ego_dim = 136
    train_data = _make_synthetic_replay_data(n_cls=160, n_tr=160, ego_dim=ego_dim, seed=101)
    val_data = _make_synthetic_replay_data(n_cls=80, n_tr=80, ego_dim=ego_dim, seed=202)
    cfg = {
        "ens_epochs": 6,
        "ens_batch_size": 64,
        "ens_eval_every": 3,
        "lr": 0.0025,
        "weight_decay": 0.001,
    }

    torch.manual_seed(42)
    ens = CEFWProbabilisticEnsemble(ego_dim=ego_dim, num_members=5)

    # Count encode calls inside training loop (should be 1 fused encode per step)
    encode_calls = 0
    orig_encode = CEFWProbabilisticMember.encode

    def spy_encode(self, ego_x):
        nonlocal encode_calls
        encode_calls += 1
        return orig_encode(self, ego_x)

    # Count from_numpy calls on cls_xv (should be uploaded once for train_data)
    orig_from_numpy = torch.from_numpy
    train_cls_xv_uploads = 0

    def spy_from_numpy(arr):
        nonlocal train_cls_xv_uploads
        if arr is train_data["cls_xv"]:
            train_cls_xv_uploads += 1
        return orig_from_numpy(arr)

    with (
        patch.object(CEFWProbabilisticMember, "encode", spy_encode),
        patch("torch.from_numpy", side_effect=spy_from_numpy),
    ):
        ens, audit = train_cefw_ensemble(ens, train_data, val_data, cfg, device, base_seed=42, beta_nll=0.5)

    assert train_cls_xv_uploads == 1, f"Expected 1 upload of train_data['cls_xv'], got {train_cls_xv_uploads}"
    # 6 epochs * 2 steps/ep = 12 train steps + 2 eval checkpoints + evaluate_cefw_ensemble calls
    assert encode_calls < 25, f"Expected fused encode calls, got {encode_calls}"
    assert audit["num_members"] == 5
    assert len(audit["member_recall_at_10"]) == 5
    assert audit["sigma_ep_mean"] > 0.0, "Ensemble members must retain epistemic diversity"

    # Verify stacked params match ensemble.members after training
    xv = torch.from_numpy(val_data["cls_xv"][:16]).to(device)
    xu = torch.from_numpy(val_data["cls_xu"][:16]).to(device)
    rel = torch.from_numpy(val_data["cls_rel"][:16]).to(device)
    anc = torch.from_numpy(val_data["cls_anc"][:16]).to(device)
    ref_p, ref_mu, ref_sig, _, _ = _sequential_predict_batch_ref(ens, xv, xu, rel, anc)
    got_p, got_mu, got_sig, _, _ = ens.predict_batch(xv, xu, rel, anc)
    assert torch.allclose(got_p, ref_p, atol=1e-5)
    assert torch.allclose(got_mu, ref_mu, atol=1e-5)
    assert torch.allclose(got_sig, ref_sig, atol=1e-5)


def test_train_cefw_world_model_fused_encode():
    device = torch.device("cpu")
    ego_dim = 64
    train_data = _make_synthetic_replay_data(n_cls=80, n_tr=80, ego_dim=ego_dim, seed=5)
    val_data = _make_synthetic_replay_data(n_cls=40, n_tr=40, ego_dim=ego_dim, seed=6)
    cfg = {"epochs": 2, "batch_size": 40, "lr": 0.0025}
    torch.manual_seed(5)
    wm = CEFWWorldModel(ego_dim=ego_dim, num_rel_types=4)
    wm, logs = train_cefw_world_model(wm, train_data, val_data, cfg, device)
    assert "outcome_acc" in logs and "spearman_rho_expected" in logs


def test_loto_vectorized_folds_and_parity():
    device = torch.device("cpu")
    ego_dim = 136
    rng = np.random.default_rng(77)
    n_per_tissue = 60
    n_obs_t = 4
    N = n_per_tissue * n_obs_t

    all_src = np.repeat(np.arange(n_obs_t, dtype=np.int64), n_per_tissue)
    all_xv = rng.normal(0.0, 1.0, size=(N, ego_dim)).astype(np.float32)
    all_xu = rng.normal(0.0, 1.0, size=(N, ego_dim)).astype(np.float32)
    all_xu_m16 = all_xu.copy()
    all_xu_m16[:, :16] = 0.0
    all_rel = rng.integers(0, 4, size=(N,), dtype=np.int64)
    all_anc = rng.integers(0, 2, size=(N,), dtype=np.int64)
    w = rng.normal(0.0, 0.5, size=(ego_dim, 3)).astype(np.float32)
    all_y = ((all_xv - all_xu) @ w).argmax(axis=1).astype(np.int64)

    fold_specs = []
    for fi in range(n_obs_t):
        tr_idx = np.where(all_src != fi)[0]
        va_idx = np.where(all_src == fi)[0]
        fold_specs.append((fi, tr_idx, va_idx))

    wm_cfg = {"ens_batch_size": 64, "lr": 0.0025, "weight_decay": 0.001}

    # Verify single upload of all_xv
    orig_from_numpy = torch.from_numpy
    xv_uploads = 0

    def spy_from_numpy(arr):
        nonlocal xv_uploads
        if arr is all_xv:
            xv_uploads += 1
        return orig_from_numpy(arr)

    with patch("torch.from_numpy", side_effect=spy_from_numpy):
        oof_plain, oof_m16 = train_loto_outcome_folds(
            all_xv=all_xv,
            all_xu=all_xu,
            all_rel=all_rel,
            all_anc=all_anc,
            all_y=all_y,
            fold_specs=fold_specs,
            ego_dim=ego_dim,
            wm_cfg=wm_cfg,
            device=device,
            seed=42,
            loto_epochs=5,
            all_xu_masked16=all_xu_m16,
        )

    assert xv_uploads == 1
    assert len(oof_plain) == n_obs_t
    assert oof_m16 is not None and len(oof_m16) == n_obs_t
    for fi in range(n_obs_t):
        assert oof_plain[fi].shape == (n_per_tissue, 3)
        assert oof_m16[fi].shape == (n_per_tissue, 3)
        assert np.isfinite(oof_plain[fi]).all()
        assert np.isfinite(oof_m16[fi]).all()

    # Empty fold_specs edge case
    e_plain, e_m16 = train_loto_outcome_folds(
        all_xv, all_xu, all_rel, all_anc, all_y, [], ego_dim, wm_cfg, device, seed=42
    )
    assert e_plain == [] and e_m16 is None
