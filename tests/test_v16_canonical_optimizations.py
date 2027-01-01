"""Unit tests for v16 canonical optimizations targeting the final 2 canonical gaps:

1. `score_ecsc_queries(..., topk_var_reduction=True)`:
   - Exact 0.0 score for zero-shift edges where mu_k and sigma_k are constant across k.
   - Exact invariance to uniform negative drift across candidate genes (cand_logits + c, mu_k + d).
   - Strict non-negativity and avoidance of boundary sign cancellation.
   - Exact backward compatibility when topk_var_reduction=False.
   - Zero label leakage (mutating held-out candidate labels has zero effect).
2. Decoupled factorized LOTO calibration `(T_nn, b_nn, T_sign)`:
   - Tissue-balanced calibration reduces binary non-null ECE on synthetic multi-tissue shifted logits.
   - Valid simplex probabilities (non-negative, sum to 1) with exact NumPy/PyTorch parity.
   - Clean integration with CEFWProbabilisticEnsemble.predict_batch / predict_batch_from_latents,
     score_ecsc_queries, and audit_u0_per_study, and backward compatibility when None.
3. 1D `nonnull_tissue_moment_weight` loss:
   - torch.func.vmap compatibility and finite gradients (including degenerate tissues).
   - Reduces cross-tissue logit_nn mean and std variance during optimization.
   - No-op when decoupled_nonnull_outcome_head=False or < 2 observed tissues.
4. `canonical_locked.yaml` and `run_canonical_locked.py` wiring.
"""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from torch.func import functional_call, stack_module_state, vmap

from cefw_act.acquisition.witness_policy import score_ecsc_queries
from cefw_act.data.synthetic_oracle import QueryPoolMetadata, SyntheticConflictOracle
from cefw_act.models.edit_world_model import (
    CEFWProbabilisticEnsemble,
    CEFWProbabilisticMember,
    _decoupled_cal_probs_torch,
    _nonnull_tissue_moment_penalty,
    ensemble_outcome_probs_from_logits,
    train_cefw_ensemble,
)
from cefw_act.models.loto_calibration import (
    _decoupled_cal_probs_np,
    compute_ece,
    ensemble_probs_from_member_logits_np,
    fit_decoupled_loto_calibration,
)
from cefw_act.scripts.run_g2_g3_surgical import audit_u0_per_study

ROOT = Path(__file__).resolve().parents[1]


class _DummyEgoCache:
    def __init__(self, ego_dim: int = 8):
        self.ego_dim = ego_dim

    def get_ego_summaries(self, nodes):
        n = len(nodes)
        return np.zeros((n, self.ego_dim), dtype=np.float32)


class _ControlledEnsembleWM:
    """Deterministic stub ensemble returning specified (probs, mu, sigma) per query."""

    def __init__(self, probs: np.ndarray, mu: np.ndarray, sigma: np.ndarray):
        self._probs = torch.as_tensor(probs, dtype=torch.float32)
        self._mu = torch.as_tensor(mu, dtype=torch.float32)
        self._sigma = torch.as_tensor(sigma, dtype=torch.float32)

    def eval(self):
        return self

    def predict_batch(self, xv, xu, rt, at, outcome_temp=1.0, outcome_logit_bias=None, **kwargs):
        bsz = xv.shape[0]
        p = self._probs[:bsz].to(xv.device)
        m = self._mu[:bsz].to(xv.device)
        s = self._sigma[:bsz].to(xv.device)
        v = s.pow(2)
        return p, m, s, v, torch.zeros_like(v)


def _make_queries(dsts: np.ndarray, srcs: np.ndarray | None = None) -> QueryPoolMetadata:
    n = len(dsts)
    if srcs is None:
        srcs = np.arange(1000, 1000 + n, dtype=np.int64)
    return QueryPoolMetadata(
        query_id=np.arange(n, dtype=np.int64),
        src=srcs.astype(np.int64),
        dst=dsts.astype(np.int64),
        rel_type=np.zeros(n, dtype=np.int64),
        ancestry=np.zeros(n, dtype=np.int64),
        prior_strength=np.ones(n, dtype=np.float32),
    )


# ---------------------------------------------------------------------------
# 1. topk_var_reduction in score_ecsc_queries
# ---------------------------------------------------------------------------


def test_topk_var_reduction_exact_zero_for_zero_shift_edges():
    """Edges with constant (mu_k, sigma_k) across k in {0, 1, 2} must score exact 0.0."""
    cand_genes = np.arange(10, dtype=np.int64)
    cand_logits = np.linspace(-1.0, 1.0, 10, dtype=np.float32)
    q_per_node = np.full(10, 0.7, dtype=np.float32)
    # 2 edges per gene: edge 0 has constant (mu_k, sigma_k), edge 1 has genuine shift
    dsts = np.array([4, 5, 6, 7], dtype=np.int64)
    queries = _make_queries(dsts)

    probs = np.array([
        [0.35, 0.30, 0.35],
        [0.20, 0.60, 0.20],
        [0.40, 0.20, 0.40],
        [0.30, 0.40, 0.30],
    ], dtype=np.float32)
    mu = np.array([
        [0.0, 0.0, 0.0],       # zero-shift edge
        [-0.2, -0.2, -0.2],    # constant shift across outcomes
        [-0.5, 0.0, 0.5],      # genuine symmetric shift
        [-0.4, 0.0, 0.6],      # genuine asymmetric shift
    ], dtype=np.float32)
    sigma = np.array([
        [0.20, 0.20, 0.20],    # constant sigma across outcomes
        [0.15, 0.15, 0.15],    # constant sigma across outcomes
        [0.20, 0.05, 0.20],
        [0.20, 0.05, 0.20],
    ], dtype=np.float32)
    wm = _ControlledEnsembleWM(probs, mu, sigma)

    scores, diag = score_ecsc_queries(
        wm,
        _DummyEgoCache(),
        queries,
        cand_genes,
        cand_logits,
        q_per_node,
        stability_top_k=5,
        device=torch.device("cpu"),
        include_margin=False,
        topk_var_reduction=True,
    )
    assert scores[0] == 0.0
    assert scores[1] == 0.0
    assert scores[2] > 0.0
    assert scores[3] > 0.0
    assert np.all(scores >= 0.0)
    assert np.isfinite(diag["mu_tau_cal"])


def test_topk_var_reduction_invariant_to_uniform_negative_drift():
    """Shifting cand_logits by c and mu_k by d shifts both (eta_v + mu_k + rem_mu) and mu_tau_post equally."""
    rng = np.random.default_rng(7)
    n_c = 12
    cand_genes = np.arange(n_c, dtype=np.int64)
    cand_logits = rng.normal(0.0, 0.8, size=n_c).astype(np.float32)
    q_per_node = np.full(n_c, 0.75, dtype=np.float32)

    # Exactly 2 unmeasured edges per candidate gene so uniform shift d shifts every gene's sum_mu by 2*d
    dsts = np.repeat(cand_genes, 2)
    m = len(dsts)
    queries = _make_queries(dsts)
    probs = rng.dirichlet([2.0, 2.0, 2.0], size=m).astype(np.float32)
    mu = np.stack([
        -rng.uniform(0.1, 0.6, size=m),
        np.zeros(m),
        rng.uniform(0.1, 0.6, size=m),
    ], axis=-1).astype(np.float32)
    sigma = np.full((m, 3), 0.2, dtype=np.float32)
    sigma[:, 1] = 0.05

    wm_base = _ControlledEnsembleWM(probs, mu, sigma)
    scores_base, diag_base = score_ecsc_queries(
        wm_base,
        _DummyEgoCache(),
        queries,
        cand_genes,
        cand_logits,
        q_per_node,
        stability_top_k=4,
        device=torch.device("cpu"),
        include_margin=False,
        topk_var_reduction=True,
    )

    c_shift = -0.35
    d_shift = -0.18
    wm_drift = _ControlledEnsembleWM(probs, mu + d_shift, sigma)
    scores_drift, diag_drift = score_ecsc_queries(
        wm_drift,
        _DummyEgoCache(),
        queries,
        cand_genes,
        cand_logits + c_shift,
        q_per_node,
        stability_top_k=4,
        device=torch.device("cpu"),
        include_margin=False,
        topk_var_reduction=True,
    )

    assert np.allclose(scores_base, scores_drift, atol=1e-5)
    assert diag_drift["mu_tau_cal"] == pytest.approx(diag_base["mu_tau_cal"] + c_shift + 2.0 * d_shift, abs=1e-5)


def test_topk_var_reduction_backward_compatibility_and_zero_leakage():
    """Default topk_var_reduction=False preserves exact legacy scores and has zero label leakage."""
    oracle = SyntheticConflictOracle(
        cfg={
            "num_genes": 160,
            "num_train_genes": 100,
            "num_cal_genes": 30,
            "num_candidates": 30,
        },
        seed=11,
    )
    queries = oracle.get_unmeasured_queries()
    m = len(queries)
    rng = np.random.default_rng(13)
    probs = rng.dirichlet([1.5, 2.0, 1.5], size=m).astype(np.float32)
    mu = np.stack([-rng.uniform(0.05, 0.4, m), np.zeros(m), rng.uniform(0.05, 0.4, m)], axis=-1).astype(np.float32)
    sigma = np.full((m, 3), 0.2, dtype=np.float32)
    sigma[:, 1] = 0.05
    wm = _ControlledEnsembleWM(probs, mu, sigma)

    cand_logits = rng.normal(-0.5, 0.7, size=len(oracle.cand_genes)).astype(np.float32)
    q_per_node = np.full(len(oracle.cand_genes), 0.7, dtype=np.float32)

    s_default, _ = score_ecsc_queries(
        wm, _DummyEgoCache(), queries, oracle.cand_genes, cand_logits, q_per_node,
        stability_top_k=10, device=torch.device("cpu"), use_rem_var_only=True,
    )
    s_explicit_false, _ = score_ecsc_queries(
        wm, _DummyEgoCache(), queries, oracle.cand_genes, cand_logits, q_per_node,
        stability_top_k=10, device=torch.device("cpu"), use_rem_var_only=True, topk_var_reduction=False,
    )
    assert np.array_equal(s_default, s_explicit_false)

    # Zero label leakage: mutating true_label on cand_genes must not change topk_var_reduction scores
    s_clean, _ = score_ecsc_queries(
        wm, _DummyEgoCache(), queries, oracle.cand_genes, cand_logits, q_per_node,
        stability_top_k=10, device=torch.device("cpu"), topk_var_reduction=True,
    )
    oracle.true_label[oracle.cand_genes] = 1 - oracle.true_label[oracle.cand_genes]
    s_dirty, _ = score_ecsc_queries(
        wm, _DummyEgoCache(), queries, oracle.cand_genes, cand_logits, q_per_node,
        stability_top_k=10, device=torch.device("cpu"), topk_var_reduction=True,
    )
    assert np.array_equal(s_clean, s_dirty)


# ---------------------------------------------------------------------------
# 2. Decoupled factorized LOTO calibration (T_nn, b_nn, T_sign)
# ---------------------------------------------------------------------------


def test_decoupled_loto_calibration_reduces_multitissue_ece_and_valid_simplex():
    """Tissue-balanced decoupled calibration reduces binary non-null ECE and yields valid simplex probs."""
    rng = np.random.default_rng(42)
    M = 5
    # 3 small tissues (brain-like, n=150 each) + 1 large tissue (blood-like, n=900)
    # Overconfident non-null logits (scale 2.5x) + positive bias (+0.8) on small tissues
    fold_sizes = [150, 150, 150, 900]
    logits_list = []
    y_list = []
    f_list = []
    for fi, nf in enumerate(fold_sizes):
        z_true_nn = rng.normal(0.0, 1.0, size=nf)
        p_true_nn = 1.0 / (1.0 + np.exp(-z_true_nn))
        y_nn = (rng.random(nf) < p_true_nn).astype(np.int64)

        z_true_sign = rng.normal(0.0, 1.2, size=nf)
        p_true_pos = 1.0 / (1.0 + np.exp(-z_true_sign))
        y_pos = (rng.random(nf) < p_true_pos).astype(np.int64)

        y_3c = np.where(y_nn == 0, 1, np.where(y_pos == 1, 2, 0))

        # Raw model logits are overconfident (2.4x) and positively biased (+0.7)
        l_nn_raw = 2.4 * z_true_nn + 0.7 + rng.normal(0.0, 0.25, size=(M, nf))
        l_sign_raw = 2.0 * z_true_sign + rng.normal(0.0, 0.2, size=(M, nf))

        # Recombine into decoupled 3-class log-probs [log_p_nn + log_p_neg, log_p_null, log_p_nn + log_p_pos]
        log_p_nn = -np.logaddexp(0.0, -l_nn_raw)
        log_p_null = -np.logaddexp(0.0, l_nn_raw)
        log_p_pos = -np.logaddexp(0.0, -l_sign_raw)
        log_p_neg = -np.logaddexp(0.0, l_sign_raw)
        lm = np.stack([log_p_nn + log_p_neg, log_p_null, log_p_nn + log_p_pos], axis=-1)

        logits_list.append(lm)
        y_list.append(y_3c)
        f_list.append(np.full(nf, fi, dtype=np.int64))

    L_members = np.concatenate(logits_list, axis=1)
    Y_oof = np.concatenate(y_list, axis=0)
    F_oof = np.concatenate(f_list, axis=0)

    dcal, info = fit_decoupled_loto_calibration(L_members, Y_oof, fold_ids=F_oof)
    assert info["tissue_balanced"] is True
    assert 0.5 <= dcal["T_nn"] <= 4.0
    assert -1.5 <= dcal["b_nn"] <= 1.5
    assert 0.5 <= dcal["T_sign"] <= 4.0
    assert dcal["T_nn"] > 1.3  # recovers overconfidence softening
    assert dcal["b_nn"] < -0.2  # recovers negative bias correction

    p_raw = ensemble_probs_from_member_logits_np(L_members, temp=1.0)
    p_cal = ensemble_probs_from_member_logits_np(L_members, decoupled_cal=dcal)

    # Valid simplex probabilities
    assert np.all(p_cal >= 0.0) and np.all(p_cal <= 1.0)
    assert np.allclose(p_cal.sum(axis=-1), 1.0, atol=1e-6)

    # Binary non-null ECE significantly reduced
    y_nn_all = (Y_oof != 1).astype(np.float64)
    ece_raw = compute_ece(p_raw[:, 0] + p_raw[:, 2], y_nn_all)
    ece_cal = compute_ece(p_cal[:, 0] + p_cal[:, 2], y_nn_all)
    assert ece_cal < ece_raw * 0.5
    assert ece_cal <= 0.04


def test_decoupled_cal_numpy_torch_parity_and_ensemble_integration():
    """Verify exact NumPy/PyTorch parity and backward compatibility across ensemble and policy callers."""
    torch.manual_seed(0)
    ens = CEFWProbabilisticEnsemble(
        ego_dim=24,
        num_members=3,
        embed_dim=16,
        hidden_dim=32,
        num_rel_types=4,
        decoupled_nonnull_outcome_head=True,
        mask_unseen_tissue_ego=True,
    )
    ens.eval()

    B = 12
    xv = torch.randn(B, 24)
    xu = torch.randn(B, 24)
    rel = torch.zeros(B, dtype=torch.long)
    anc = torch.zeros(B, dtype=torch.long)

    dcal = {"T_nn": 1.85, "b_nn": -0.35, "T_sign": 1.40}

    lm = ens.predict_outcome_logits_members(xv, xu, rel, anc, use_amp=False)
    p_np = ensemble_probs_from_member_logits_np(lm.numpy(), decoupled_cal=dcal)
    p_pt_helper = ensemble_outcome_probs_from_logits(lm, decoupled_cal=dcal).numpy()
    p_batch, _, _, _, _ = ens.predict_batch(xv, xu, rel, anc, use_amp=False, decoupled_cal=dcal)
    zv_all = ens.encode_members(xv)
    zu_all = ens.encode_members(xu)
    p_lat, _, _, _, _ = ens.predict_batch_from_latents(
        zv_all, zu_all, rel, anc, xv=xv, xu=xu, decoupled_cal=dcal
    )

    assert np.allclose(p_np, p_pt_helper, atol=1e-6)
    assert np.allclose(p_np, p_batch.numpy(), atol=1e-5)
    assert np.allclose(p_np, p_lat.numpy(), atol=1e-5)
    assert np.allclose(p_batch.numpy().sum(axis=-1), 1.0, atol=1e-6)

    # Backward compatibility when decoupled_cal=None
    p_none, _, _, _, _ = ens.predict_batch(xv, xu, rel, anc, outcome_temp=1.5, use_amp=False, decoupled_cal=None)
    p_legacy, _, _, _, _ = ens.predict_batch(xv, xu, rel, anc, outcome_temp=1.5, use_amp=False)
    assert torch.allclose(p_none, p_legacy, atol=1e-7)

    # Verify audit_u0_per_study accepts decoupled_cal
    sig_audit = inspect.signature(audit_u0_per_study)
    assert "decoupled_cal" in sig_audit.parameters


# ---------------------------------------------------------------------------
# 3. 1D nonnull_tissue_moment_weight loss
# ---------------------------------------------------------------------------


def test_nonnull_tissue_moment_penalty_vmap_safe_and_finite_grads():
    """Verify _nonnull_tissue_moment_penalty and ens_train_step are vmap-safe with finite gradients."""
    torch.manual_seed(5)
    B, K = 32, 4
    o_logits = torch.randn(B, 3, requires_grad=True)
    cls_tid = torch.arange(B) % K

    pen = _nonnull_tissue_moment_penalty(o_logits, cls_tid, num_tissues=K)
    assert pen.ndim == 0 and float(pen.item()) >= 0.0
    pen.backward()
    assert o_logits.grad is not None and torch.all(torch.isfinite(o_logits.grad))

    # Degenerate case: single tissue present -> exact 0.0 and finite zero grad
    o_single = torch.randn(B, 3, requires_grad=True)
    tid_single = torch.zeros(B, dtype=torch.long)
    pen_s = _nonnull_tissue_moment_penalty(o_single, tid_single, num_tissues=K)
    assert float(pen_s.item()) == 0.0
    pen_s.backward()
    assert torch.all(torch.isfinite(o_single.grad))

    # vmap compatibility across ensemble members in ens_train_step
    ens = CEFWProbabilisticEnsemble(
        ego_dim=24,
        num_members=2,
        embed_dim=16,
        hidden_dim=32,
        num_rel_types=4,
        decoupled_nonnull_outcome_head=True,
        mask_unseen_tissue_ego=True,
    )
    raw_params, raw_buffers = stack_module_state(ens.members)
    params = {k: torch.nn.Parameter(v.detach().clone()) for k, v in raw_params.items()}
    buffers = {k: v.detach().clone() for k, v in raw_buffers.items()}
    template = ens.members[0]
    template.train()

    cls_xv = torch.randn(2, 16, 24)
    cls_xu = torch.randn(2, 16, 24)
    cls_rel = torch.zeros(2, 16, dtype=torch.long)
    cls_anc = torch.zeros(2, 16, dtype=torch.long)
    cls_y = torch.randint(0, 3, (2, 16))
    cls_tid_m = torch.randint(0, 3, (2, 16))
    tr_xv = torch.randn(2, 16, 24)
    tr_xu = torch.randn(2, 16, 24)
    tr_xv_full = torch.randn(2, 16, 24)
    tr_rel = torch.zeros(2, 16, dtype=torch.long)
    tr_anc = torch.zeros(2, 16, dtype=torch.long)
    tr_oidx = torch.randint(0, 3, (2, 16))
    tr_delta = torch.randn(2, 16)
    ce_w = torch.ones(3)

    def _step(p, b, cxv, cxu, cr, ca, cy, ctid, txv, txu, txvf, tr, ta, to, td):
        return functional_call(
            template,
            (p, b),
            (cxv, cxu, cr, ca, cy, txv, txu, txvf, tr, ta, to, td, ce_w),
            {
                "_mode": "ens_train_step",
                "beta_nll": 0.3,
                "lambda_delta": 1.0,
                "lambda_nll": 0.5,
                "lambda_ce": 1.5,
                "lambda_var": 0.5,
                "nonnull_tissue_moment_weight": 0.5,
                "cls_tid": ctid,
                "num_tissues": 3,
                "var_c": 1.0,
                "cov_c": 0.08,
            },
        )

    losses = vmap(_step, in_dims=(0,) * 15, randomness="different")(
        params, buffers, cls_xv, cls_xu, cls_rel, cls_anc, cls_y, cls_tid_m,
        tr_xv, tr_xu, tr_xv_full, tr_rel, tr_anc, tr_oidx, tr_delta,
    )
    assert losses.shape == (2,)
    assert torch.all(torch.isfinite(losses))
    losses.sum().backward()
    for p in params.values():
        if p.grad is not None:
            assert torch.all(torch.isfinite(p.grad))


def test_nonnull_tissue_moment_penalty_reduces_cross_tissue_moment_variance():
    """Optimizing with _nonnull_tissue_moment_penalty drives cross-tissue logit_nn mean/std variance down."""
    torch.manual_seed(19)
    # 3 tissues with strongly different logit_nn means (-1.5, 0.0, +2.0) and stds (0.3, 1.0, 2.5)
    l_nn_init = torch.cat([
        torch.randn(40) * 0.3 - 1.5,
        torch.randn(40) * 1.0 + 0.0,
        torch.randn(40) * 2.5 + 2.0,
    ])
    cls_tid = torch.cat([
        torch.zeros(40, dtype=torch.long),
        torch.ones(40, dtype=torch.long),
        torch.full((40,), 2, dtype=torch.long),
    ])
    # Parameterize 3-class decoupled logits via learnable l_nn
    l_nn = l_nn_init.clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([l_nn], lr=0.1)

    def _to_3c(lnn: torch.Tensor) -> torch.Tensor:
        log_p_nn = torch.nn.functional.logsigmoid(lnn)
        log_p_null = torch.nn.functional.logsigmoid(-lnn)
        half = np.log(0.5)
        return torch.stack([log_p_nn + half, log_p_null, log_p_nn + half], dim=-1)

    pen_before = float(_nonnull_tissue_moment_penalty(_to_3c(l_nn), cls_tid, num_tissues=3).item())
    for _ in range(80):
        opt.zero_grad()
        loss = _nonnull_tissue_moment_penalty(_to_3c(l_nn), cls_tid, num_tissues=3)
        loss.backward()
        opt.step()
    pen_after = float(_nonnull_tissue_moment_penalty(_to_3c(l_nn), cls_tid, num_tissues=3).item())
    assert pen_before > 1.0
    assert pen_after < pen_before * 0.05


# ---------------------------------------------------------------------------
# 4. Canonical YAML & runner wiring
# ---------------------------------------------------------------------------


def test_v16_canonical_locked_yaml_and_runner_wiring():
    """Verify v16 settings in canonical_locked.yaml and wiring in run_canonical_locked.py."""
    from cefw_act.scripts import run_canonical_locked as rcl

    ycfg = yaml.safe_load((ROOT / "cefw_act/configs/canonical_locked.yaml").read_text(encoding="utf-8"))

    # Preserved epoch budgets & mask_unseen_tissue_ego
    assert ycfg["world_model"]["ens_epochs"] == 50
    assert ycfg["jepa_baseline"]["epochs"] == 35  # peer-review remediation restored matched budget
    assert ycfg["go_cbed_baseline"]["epochs"] == 30  # peer-review remediation restored matched budget
    assert ycfg["world_model"]["mask_unseen_tissue_ego"] is True

    # v16/v17 Gap 1 & Gap 2 config keys
    assert ycfg["acquisition"]["canonical_topk_var_reduction"] is False
    assert ycfg["acquisition"]["canonical_unsigned_cross_gain"] is False  # v20 uses error_directed_weight
    assert ycfg["calibration"]["loto_decoupled_calibration"] is True
    assert ycfg["world_model"]["nonnull_tissue_moment_weight"] == pytest.approx(2.0)  # v22 reverted 2.5 -> 2.0 with std_weight=0.25

    # Runner wiring
    ep_src = inspect.getsource(rcl.run_locked_episode)
    assert 'cfg["acquisition"].get("canonical_topk_var_reduction", False)' in ep_src
    assert "topk_var_reduction=canon_topk_var_reduction" in ep_src
    assert "decoupled_cal=decoupled_cal" in ep_src

    seed_src = inspect.getsource(rcl._worker_canonical_seed)
    assert "loto_decoupled_calibration" in seed_src
    assert "decoupled_calibration=loto_decoupled_cal" in seed_src
    assert 'loto_audit.get("decoupled_cal")' in seed_src
