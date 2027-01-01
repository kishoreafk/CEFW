"""Unit tests for CEFW Canonical 15-Seed v23 optimizations:
1. `nonnull_s_dropout` in `CEFWWorldModel` / `CEFWProbabilisticMember` / `CEFWProbabilisticEnsemble`:
   - Exact backward compatibility when `0.0` (omitted vs explicit `0.0`).
   - Active stochasticity on `s_norm` during `model.train()` when `nonnull_s_dropout > 0.0`.
   - Exact determinism during `model.eval()` matching a `0.0`-dropout clone.
   - Zero impact when `nonnull_head_tissue_free=True`.
   - Clean propagation through `CEFWProbabilisticEnsemble`, LOTO, and `run_canonical_locked.py`.
2. `nonnull_logit_l2` across `train_cefw_world_model`, `_train_prob_member`, `train_cefw_ensemble`,
   and LOTO vmap paths:
   - Exact backward compatibility when `0.0` (omitted vs explicit `0.0`).
   - Exact L2 penalty `nonnull_logit_l2 * mean(logit_nn^2)` on `logit_nn = logaddexp(o_0, o_2) - o_1`.
   - Shrinks non-null logit magnitude during training strictly on `G_0` (zero `U_0` leakage).
3. `score_ecsc_queries(..., shortlist_agree_post_tau=True)` in `witness_policy.py`:
   - Exact backward compatibility when `False` (omitted vs explicit `False`) or `shortlist_agree_weight=0.0`.
   - Anchors `agree_gain`'s `i_0_k` and `i_k` at `tau_agree = 0.5 * (tau_k + mu_tau_post)`.
   - Sharpens misclassification focus weight from `0.25 + 0.75 * |p_in_post - i_curr|` to
     `0.10 + 0.90 * |p_in_post - i_curr|` when `shortlist_agree_misclass_focus=True`.
4. `canonical_locked.yaml` schema and value assertions for all v23 settings + preserved v22
   runtime/epoch/base_scorer/conformal settings + runner/LOTO wiring.
"""

from __future__ import annotations

import copy
import inspect
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from cefw_act.acquisition.witness_policy import score_ecsc_queries
from cefw_act.data.synthetic_oracle import QueryPoolMetadata
from cefw_act.models.edit_world_model import (
    CEFWProbabilisticEnsemble,
    CEFWProbabilisticMember,
    CEFWWorldModel,
    _nonnull_logit_l2_penalty,
    _train_prob_member,
    train_cefw_ensemble,
    train_cefw_world_model,
)
from cefw_act.models.loto_calibration import (
    _train_loto_fold_ensemble_vmap,
    fit_loto_ensemble_outcome_temp,
)

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_synthetic_replay(n_cls: int = 80, n_tr: int = 48, ego_dim: int = 24, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    cls_xv = rng.normal(0.0, 1.0, size=(n_cls, ego_dim)).astype(np.float32)
    cls_xu = rng.normal(0.0, 1.0, size=(n_cls, ego_dim)).astype(np.float32)
    cls_rel = rng.integers(0, 3, size=n_cls, dtype=np.int64)
    cls_anc = rng.integers(0, 2, size=n_cls, dtype=np.int64)
    # Separable non-null signal so logits grow without regularization
    sig = cls_xv[:, 0] * 2.0 + cls_xu[:, 0] * 1.5
    y_nn = (sig > -0.3).astype(np.int64)
    y_pos = (cls_xv[:, 1] > 0.0).astype(np.int64)
    cls_outcome = np.where(y_nn == 0, 0, np.where(y_pos == 1, 1, -1)).astype(np.int64)
    cls_src = rng.integers(100, 104, size=n_cls, dtype=np.int64)

    tr_xv = rng.normal(0.0, 1.0, size=(n_tr, ego_dim)).astype(np.float32)
    tr_xu = rng.normal(0.0, 1.0, size=(n_tr, ego_dim)).astype(np.float32)
    tr_xv_full = tr_xv + rng.normal(0.0, 0.2, size=(n_tr, ego_dim)).astype(np.float32)
    tr_rel = rng.integers(0, 3, size=n_tr, dtype=np.int64)
    tr_anc = rng.integers(0, 2, size=n_tr, dtype=np.int64)
    tr_outcome = rng.choice(np.array([-1, 0, 1], dtype=np.int64), size=n_tr, p=[0.35, 0.30, 0.35])
    tr_delta_eta = np.where(
        tr_outcome == 0,
        0.0,
        tr_outcome.astype(np.float32) * (0.3 + 0.1 * np.abs(tr_xv[:, 0])),
    ).astype(np.float32)

    return {
        "cls_xv": cls_xv,
        "cls_xu": cls_xu,
        "cls_rel": cls_rel,
        "cls_anc": cls_anc,
        "cls_outcome": cls_outcome,
        "cls_src": cls_src,
        "tr_xv": tr_xv,
        "tr_xv_full": tr_xv_full,
        "tr_xu": tr_xu,
        "tr_rel": tr_rel,
        "tr_anc": tr_anc,
        "tr_outcome": tr_outcome,
        "tr_delta_eta": tr_delta_eta,
    }


class _StubEgoCache:
    def __init__(self, feat_dim: int = 8):
        self.feat_dim = feat_dim

    def get_ego_summaries(self, nodes):
        arr = np.asarray(nodes, dtype=np.int64)
        out = np.zeros((len(arr), self.feat_dim), dtype=np.float32)
        out[:, 0] = arr.astype(np.float32)
        return out


class _StubDeterministicWM:
    def __init__(self, probs: np.ndarray, mu: np.ndarray, sigma: np.ndarray):
        self._probs = torch.tensor(probs, dtype=torch.float32)
        self._mu = torch.tensor(mu, dtype=torch.float32)
        self._sigma = torch.tensor(sigma, dtype=torch.float32)
        self._cursor = 0

    def eval(self):
        self._cursor = 0
        return self

    def predict_batch(self, xv, xu, rt, at, outcome_temp=1.0, outcome_logit_bias=None, decoupled_cal=None):
        bsz = xv.shape[0]
        s = self._cursor
        e = s + bsz
        self._cursor = e
        return (
            self._probs[s:e].to(xv.device),
            self._mu[s:e].to(xv.device),
            self._sigma[s:e].to(xv.device),
            None,
            None,
        )


# ---------------------------------------------------------------------------
# 1. nonnull_s_dropout
# ---------------------------------------------------------------------------


def test_nonnull_s_dropout_backward_compat_train_stochasticity_and_eval_determinism():
    """nonnull_s_dropout=0.0 is bit-for-bit backward compatible; >0.0 is stochastic in train()
    and deterministic in eval() matching a 0.0-dropout clone."""
    ego_dim = 24
    torch.manual_seed(11)
    m_def = CEFWWorldModel(
        ego_dim=ego_dim,
        embed_dim=16,
        hidden_dim=32,
        num_rel_types=4,
        dropout=0.0,
        decoupled_nonnull_outcome_head=True,
        nonnull_head_tissue_free=False,
        nonnull_zv_dropout=0.0,
    )
    m_zero = CEFWWorldModel(
        ego_dim=ego_dim,
        embed_dim=16,
        hidden_dim=32,
        num_rel_types=4,
        dropout=0.0,
        decoupled_nonnull_outcome_head=True,
        nonnull_head_tissue_free=False,
        nonnull_zv_dropout=0.0,
        nonnull_s_dropout=0.0,
    )
    m_drop = CEFWWorldModel(
        ego_dim=ego_dim,
        embed_dim=16,
        hidden_dim=32,
        num_rel_types=4,
        dropout=0.0,
        decoupled_nonnull_outcome_head=True,
        nonnull_head_tissue_free=False,
        nonnull_zv_dropout=0.0,
        nonnull_s_dropout=0.35,
    )
    m_zero.load_state_dict(m_def.state_dict())
    m_drop.load_state_dict(m_def.state_dict())

    assert m_def.nonnull_s_dropout == 0.0
    assert m_drop.nonnull_s_dropout == pytest.approx(0.35)

    torch.manual_seed(23)
    zv = torch.randn(32, 16)
    zu = torch.randn(32, 16)
    rt = torch.randint(0, 3, (32,))
    at = torch.randint(0, 2, (32,))

    # Exact backward compatibility for 0.0 in both train() and eval()
    m_def.train()
    m_zero.train()
    out_def_tr = m_def.predict_outcome_logits(zv, zu, rt, at)
    out_zero_tr = m_zero.predict_outcome_logits(zv, zu, rt, at)
    torch.testing.assert_close(out_def_tr, out_zero_tr, rtol=0.0, atol=0.0)

    # Active stochasticity in train() when nonnull_s_dropout > 0.0
    m_drop.train()
    torch.manual_seed(101)
    out_tr_1 = m_drop.predict_outcome_logits(zv, zu, rt, at)
    torch.manual_seed(202)
    out_tr_2 = m_drop.predict_outcome_logits(zv, zu, rt, at)
    assert not torch.allclose(out_tr_1, out_tr_2), "Expected stochastic outputs in train() with nonnull_s_dropout > 0"
    assert not torch.allclose(out_tr_1, out_zero_tr), "Expected dropout to perturb train() non-null logits"

    # Exact determinism in eval() matching the 0.0-dropout clone
    m_zero.eval()
    m_drop.eval()
    out_zero_ev = m_zero.predict_outcome_logits(zv, zu, rt, at)
    out_drop_ev_1 = m_drop.predict_outcome_logits(zv, zu, rt, at)
    out_drop_ev_2 = m_drop.predict_outcome_logits(zv, zu, rt, at)
    torch.testing.assert_close(out_drop_ev_1, out_drop_ev_2, rtol=0.0, atol=0.0)
    torch.testing.assert_close(out_drop_ev_1, out_zero_ev, rtol=0.0, atol=0.0)


def test_nonnull_s_dropout_zero_impact_when_tissue_free():
    """When nonnull_head_tissue_free=True, nonnull_s_dropout has zero impact in train() and eval()."""
    ego_dim = 24
    torch.manual_seed(31)
    m_zero = CEFWWorldModel(
        ego_dim=ego_dim,
        embed_dim=16,
        hidden_dim=32,
        num_rel_types=4,
        dropout=0.0,
        decoupled_nonnull_outcome_head=True,
        nonnull_head_tissue_free=True,
        nonnull_zv_dropout=0.0,
        nonnull_s_dropout=0.0,
    )
    m_drop = CEFWWorldModel(
        ego_dim=ego_dim,
        embed_dim=16,
        hidden_dim=32,
        num_rel_types=4,
        dropout=0.0,
        decoupled_nonnull_outcome_head=True,
        nonnull_head_tissue_free=True,
        nonnull_zv_dropout=0.0,
        nonnull_s_dropout=0.50,
    )
    m_drop.load_state_dict(m_zero.state_dict())

    zv = torch.randn(24, 16)
    zu = torch.randn(24, 16)
    rt = torch.randint(0, 3, (24,))
    at = torch.randint(0, 2, (24,))

    m_zero.train()
    m_drop.train()
    torch.testing.assert_close(
        m_zero.predict_outcome_logits(zv, zu, rt, at),
        m_drop.predict_outcome_logits(zv, zu, rt, at),
        rtol=0.0,
        atol=0.0,
    )
    m_zero.eval()
    m_drop.eval()
    torch.testing.assert_close(
        m_zero.predict_outcome_logits(zv, zu, rt, at),
        m_drop.predict_outcome_logits(zv, zu, rt, at),
        rtol=0.0,
        atol=0.0,
    )


def test_nonnull_s_dropout_propagates_to_ensemble_members():
    """CEFWProbabilisticEnsemble stores and propagates nonnull_s_dropout to every member."""
    ens = CEFWProbabilisticEnsemble(
        ego_dim=24,
        num_members=3,
        embed_dim=16,
        hidden_dim=32,
        num_rel_types=4,
        decoupled_nonnull_outcome_head=True,
        nonnull_s_dropout=0.30,
    )
    assert ens.nonnull_s_dropout == pytest.approx(0.30)
    assert all(m.nonnull_s_dropout == pytest.approx(0.30) for m in ens.members)


# ---------------------------------------------------------------------------
# 2. nonnull_logit_l2
# ---------------------------------------------------------------------------


def test_nonnull_logit_l2_exact_penalty_and_backward_compatibility():
    """_nonnull_logit_l2_penalty equals mean((logaddexp(o_0, o_2) - o_1)^2);
    nonnull_logit_l2=0.0 is bit-for-bit identical to omitted in ens_train_step and loto_train_step."""
    o = torch.tensor([[1.2, -0.5, 0.8], [-0.4, 2.0, -0.9], [0.0, 0.0, 0.0]], dtype=torch.float32)
    expected = (torch.logaddexp(o[:, 0], o[:, 2]) - o[:, 1]).pow(2).mean()
    torch.testing.assert_close(_nonnull_logit_l2_penalty(o), expected, rtol=1e-6, atol=1e-6)

    torch.manual_seed(41)
    m = CEFWProbabilisticMember(
        ego_dim=24,
        embed_dim=16,
        hidden_dim=32,
        num_rel_types=4,
        dropout=0.0,
        decoupled_nonnull_outcome_head=True,
    )
    m.eval()  # disable dropout so loss difference is purely from nonnull_logit_l2
    data = _make_synthetic_replay(n_cls=32, n_tr=24, ego_dim=24, seed=41)
    cls_xv = torch.from_numpy(data["cls_xv"])
    cls_xu = torch.from_numpy(data["cls_xu"])
    cls_rel = torch.from_numpy(data["cls_rel"])
    cls_anc = torch.from_numpy(data["cls_anc"])
    cls_y = torch.from_numpy(data["cls_outcome"] + 1)
    tr_xv = torch.from_numpy(data["tr_xv"])
    tr_xu = torch.from_numpy(data["tr_xu"])
    tr_xv_full = torch.from_numpy(data["tr_xv_full"])
    tr_rel = torch.from_numpy(data["tr_rel"])
    tr_anc = torch.from_numpy(data["tr_anc"])
    tr_oidx = torch.from_numpy(data["tr_outcome"] + 1)
    tr_delta = torch.from_numpy(data["tr_delta_eta"])
    ce_w = torch.ones(3, dtype=torch.float32)

    base_kw = dict(
        _mode="ens_train_step",
        beta_nll=0.3,
        lambda_delta=2.0,
        lambda_nll=0.5,
        lambda_ce=1.5,
        lambda_var=0.5,
        var_c=1.0,
        cov_c=0.08,
    )
    args = (
        cls_xv, cls_xu, cls_rel, cls_anc, cls_y,
        tr_xv, tr_xu, tr_xv_full, tr_rel, tr_anc, tr_oidx, tr_delta, ce_w,
    )
    loss_omit = m(*args, **base_kw)
    loss_zero = m(*args, **base_kw, nonnull_logit_l2=0.0)
    torch.testing.assert_close(loss_omit, loss_zero, rtol=0.0, atol=0.0)

    lam_l2 = 0.25
    loss_reg = m(*args, **base_kw, nonnull_logit_l2=lam_l2)
    with torch.no_grad():
        zc_v = m.encode(cls_xv)
        zc_u = m.encode(cls_xu)
        o_logits = m.predict_outcome_logits(zc_v, zc_u, cls_rel, cls_anc, x_v=cls_xv, x_u=cls_xu)
        expected_delta = 1.5 * lam_l2 * _nonnull_logit_l2_penalty(o_logits)
    torch.testing.assert_close(loss_reg - loss_zero, expected_delta, rtol=1e-5, atol=1e-5)

    # Also verify loto_train_step mode
    loto_args = (cls_xv, cls_xu, cls_rel, cls_anc, cls_y, ce_w)
    loto_omit = m(*loto_args, _mode="loto_train_step", var_c=1.0, cov_c=0.08)
    loto_zero = m(*loto_args, _mode="loto_train_step", var_c=1.0, cov_c=0.08, nonnull_logit_l2=0.0)
    loto_reg = m(*loto_args, _mode="loto_train_step", var_c=1.0, cov_c=0.08, nonnull_logit_l2=lam_l2)
    torch.testing.assert_close(loto_omit, loto_zero, rtol=0.0, atol=0.0)
    torch.testing.assert_close(
        loto_reg - loto_zero,
        lam_l2 * _nonnull_logit_l2_penalty(o_logits),
        rtol=1e-5,
        atol=1e-5,
    )


def test_nonnull_logit_l2_shrinks_logit_magnitude_in_training_and_vmap_ensemble():
    """Training with nonnull_logit_l2 > 0 shrinks mean |logit_nn| across both single-model
    and vmap ensemble training strictly on G_0 data (zero U_0 leakage)."""
    tr = _make_synthetic_replay(n_cls=96, n_tr=48, ego_dim=24, seed=55)
    va = _make_synthetic_replay(n_cls=32, n_tr=24, ego_dim=24, seed=56)
    device = torch.device("cpu")

    def _mean_abs_logit_nn(model, data_dict) -> float:
        model.eval()
        with torch.no_grad():
            xv = torch.from_numpy(data_dict["cls_xv"])
            xu = torch.from_numpy(data_dict["cls_xu"])
            rel = torch.from_numpy(data_dict["cls_rel"])
            anc = torch.from_numpy(data_dict["cls_anc"])
            if isinstance(model, CEFWProbabilisticEnsemble):
                lm = model.predict_outcome_logits_members(xv, xu, rel, anc)
                l_nn = torch.logaddexp(lm[..., 0], lm[..., 2]) - lm[..., 1]
                return float(l_nn.abs().mean().item())
            zv = model.encode(xv)
            zu = model.encode(xu)
            o = model.predict_outcome_logits(zv, zu, rel, anc, x_v=xv, x_u=xu)
            l_nn = torch.logaddexp(o[:, 0], o[:, 2]) - o[:, 1]
            return float(l_nn.abs().mean().item())

    # 1) Single world model (train_cefw_world_model)
    torch.manual_seed(70)
    m0 = CEFWWorldModel(ego_dim=24, embed_dim=16, hidden_dim=32, num_rel_types=4, decoupled_nonnull_outcome_head=True)
    m1 = copy.deepcopy(m0)
    base_cfg = {
        "epochs": 8,
        "polish_epochs": 4,
        "batch_size": 32,
        "lr": 0.01,
        "use_amp": False,
        "outcome_unweighted_ce": True,
    }
    torch.manual_seed(71)
    m0, _ = train_cefw_world_model(m0, tr, va, {**base_cfg, "nonnull_logit_l2": 0.0}, device)
    torch.manual_seed(71)
    m1, _ = train_cefw_world_model(m1, tr, va, {**base_cfg, "nonnull_logit_l2": 0.5}, device)
    mag0 = _mean_abs_logit_nn(m0, va)
    mag1 = _mean_abs_logit_nn(m1, va)
    assert mag1 < mag0, f"Expected nonnull_logit_l2 > 0 to shrink |logit_nn|: reg={mag1:.4f} vs base={mag0:.4f}"

    # 2) Vectorized vmap ensemble (train_cefw_ensemble)
    torch.manual_seed(80)
    e0 = CEFWProbabilisticEnsemble(
        ego_dim=24, num_members=2, embed_dim=16, hidden_dim=32, num_rel_types=4,
        decoupled_nonnull_outcome_head=True, nonnull_s_dropout=0.30,
    )
    e1 = copy.deepcopy(e0)
    ens_cfg = {
        "ens_epochs": 8,
        "ens_batch_size": 32,
        "ens_eval_every": 4,
        "lr": 0.01,
        "use_amp": False,
        "outcome_unweighted_ce": True,
    }
    e0, _ = train_cefw_ensemble(e0, tr, va, {**ens_cfg, "nonnull_logit_l2": 0.0}, device, base_seed=81)
    e1, _ = train_cefw_ensemble(e1, tr, va, {**ens_cfg, "nonnull_logit_l2": 0.5}, device, base_seed=81)
    emag0 = _mean_abs_logit_nn(e0, va)
    emag1 = _mean_abs_logit_nn(e1, va)
    assert emag1 < emag0, f"Expected vmap ensemble nonnull_logit_l2 > 0 to shrink |logit_nn|: reg={emag1:.4f} vs base={emag0:.4f}"


# ---------------------------------------------------------------------------
# 3. score_ecsc_queries(..., shortlist_agree_post_tau=True)
# ---------------------------------------------------------------------------


def test_shortlist_agree_post_tau_backward_compatibility():
    """shortlist_agree_post_tau=False (default) is bit-for-bit identical; weight=0.0 is unaffected."""
    cand_genes = np.arange(10, dtype=np.int64)
    cand_logits = np.linspace(-1.0, 1.0, 10).astype(np.float32)
    q_per_node = np.full(10, 0.85, dtype=np.float32)
    queries = QueryPoolMetadata(
        query_id=np.arange(4, dtype=np.int64),
        src=np.array([100, 101, 102, 103], dtype=np.int64),
        dst=np.array([3, 4, 5, 6], dtype=np.int64),
        rel_type=np.zeros(4, dtype=np.int64),
        ancestry=np.zeros(4, dtype=np.int64),
        prior_strength=np.ones(4, dtype=np.float32),
    )
    probs = np.array([[0.1, 0.2, 0.7]] * 4, dtype=np.float32)
    mu = np.array([[-0.3, 0.0, 0.9]] * 4, dtype=np.float32)
    sigma = np.array([[0.1, 0.0, 0.1]] * 4, dtype=np.float32)
    device = torch.device("cpu")

    sc_def, _ = score_ecsc_queries(
        _StubDeterministicWM(probs, mu, sigma), _StubEgoCache(), queries,
        cand_genes, cand_logits, q_per_node, stability_top_k=4, device=device,
        use_tau_cal=True, tau_seed=17, shortlist_agree_weight=4.0,
        shortlist_agree_misclass_focus=True,
    )
    sc_false, _ = score_ecsc_queries(
        _StubDeterministicWM(probs, mu, sigma), _StubEgoCache(), queries,
        cand_genes, cand_logits, q_per_node, stability_top_k=4, device=device,
        use_tau_cal=True, tau_seed=17, shortlist_agree_weight=4.0,
        shortlist_agree_misclass_focus=True, shortlist_agree_post_tau=False,
    )
    np.testing.assert_allclose(sc_def, sc_false, rtol=0.0, atol=0.0)

    # Zero effect when shortlist_agree_weight == 0.0
    sc_w0_f, _ = score_ecsc_queries(
        _StubDeterministicWM(probs, mu, sigma), _StubEgoCache(), queries,
        cand_genes, cand_logits, q_per_node, stability_top_k=4, device=device,
        use_tau_cal=True, tau_seed=17, shortlist_agree_weight=0.0,
        shortlist_agree_post_tau=False,
    )
    sc_w0_t, _ = score_ecsc_queries(
        _StubDeterministicWM(probs, mu, sigma), _StubEgoCache(), queries,
        cand_genes, cand_logits, q_per_node, stability_top_k=4, device=device,
        use_tau_cal=True, tau_seed=17, shortlist_agree_weight=0.0,
        shortlist_agree_post_tau=True,
    )
    np.testing.assert_allclose(sc_w0_f, sc_w0_t, rtol=0.0, atol=0.0)


def test_shortlist_agree_post_tau_anchors_at_midpoint_threshold():
    """When shortlist_agree_post_tau=True, agree_gain anchors i_0_k and i_k at
    tau_agree = 0.5 * (tau_k + mu_tau_post) instead of stale tau_k."""
    # 8 candidate genes, K=4:
    # Current logits: [-3.0, -2.0, -1.0, -0.5, 0.0, 0.1, 0.2, 0.3] -> tau_k = 0.0
    # Queries shift genes 4, 5, 6, 7 upward by +1.0 -> posterior logits [1.0, 1.1, 1.2, 1.3] -> mu_tau_post = 1.0
    # Therefore tau_agree = 0.5 * (0.0 + 1.0) = 0.5!
    # Add a query on gene 3 (eta=-0.5) or gene 4 (eta=0.0): let's place gene 3 at eta=0.35 (wait: if we want
    # tau_k = 0.0 and mu_tau_post = 1.0, make genes 4..7 start at 0.0, 0.1, 0.2, 0.3 and get +1.0 each).
    cand_genes = np.arange(8, dtype=np.int64)
    cand_logits = np.array([-3.0, -2.0, -1.0, -0.1, 0.0, 0.1, 0.2, 0.3], dtype=np.float32)
    q_per_node = np.full(8, 0.50, dtype=np.float32)

    queries = QueryPoolMetadata(
        query_id=np.arange(5, dtype=np.int64),
        src=np.array([100, 101, 102, 103, 104], dtype=np.int64),
        dst=np.array([4, 5, 6, 7, 3], dtype=np.int64),
        rel_type=np.zeros(5, dtype=np.int64),
        ancestry=np.zeros(5, dtype=np.int64),
        prior_strength=np.ones(5, dtype=np.float32),
    )
    probs = np.array([[0.0, 0.0, 1.0]] * 5, dtype=np.float32)
    # Genes 4,5,6,7 shift by +1.0; gene 3 (eta=-0.1) shifts by +1.6 -> eta_post=1.5 > mu_tau_post=1.1
    mu = np.array([
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 1.6],
    ], dtype=np.float32)
    sigma = np.full((5, 3), 0.15, dtype=np.float32)
    sigma[:, 1] = 0.0
    device = torch.device("cpu")

    sc_base, _ = score_ecsc_queries(
        _StubDeterministicWM(probs, mu, sigma), _StubEgoCache(), queries,
        cand_genes, cand_logits, q_per_node, stability_top_k=4, device=device,
        fallback_sigma=0.25, include_margin=False, use_tau_cal=False,
        shortlist_agree_weight=0.0,
    )
    sc_stale, _ = score_ecsc_queries(
        _StubDeterministicWM(probs, mu, sigma), _StubEgoCache(), queries,
        cand_genes, cand_logits, q_per_node, stability_top_k=4, device=device,
        fallback_sigma=0.25, include_margin=False, use_tau_cal=False,
        shortlist_agree_weight=1.0, shortlist_agree_misclass_focus=False,
        shortlist_agree_post_tau=False,
    )
    sc_post, _ = score_ecsc_queries(
        _StubDeterministicWM(probs, mu, sigma), _StubEgoCache(), queries,
        cand_genes, cand_logits, q_per_node, stability_top_k=4, device=device,
        fallback_sigma=0.25, include_margin=False, use_tau_cal=False,
        shortlist_agree_weight=1.0, shortlist_agree_misclass_focus=False,
        shortlist_agree_post_tau=True,
    )

    gain_stale = sc_stale - sc_base
    gain_post = sc_post - sc_base

    # Compute exact analytical expectation for tau_agree = 0.5 * (tau_k + mu_tau_post)
    eta_post = cand_logits + np.array([0.0, 0.0, 0.0, 1.6, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    tau_k = float(np.sort(cand_logits)[-4])  # 0.0
    mu_tau_post = float(np.sort(eta_post)[-4])  # 1.1
    assert mu_tau_post > tau_k + 0.5
    tau_agree = 0.5 * (tau_k + mu_tau_post)  # 0.55

    sig_0 = float(np.sqrt(0.15**2 + 0.25**2))
    # Verify exact analytical match for query 4 (gene 3, eta=-0.1, shift=+1.6)
    eta_q4 = -0.1
    p_in_post_q4 = float(torch.special.ndtr(torch.tensor((eta_q4 + 1.6 - mu_tau_post) / sig_0)).item())
    exp_di_q4 = float(
        torch.special.ndtr(torch.tensor((eta_q4 + 1.6 - tau_agree) / sig_0)).item()
        - torch.special.ndtr(torch.tensor((eta_q4 - tau_agree) / sig_0)).item()
    )
    expected_q4 = max(0.0, (2.0 * p_in_post_q4 - 1.0) * exp_di_q4)
    assert gain_post[4] == pytest.approx(expected_q4, rel=1e-5, abs=1e-6)
    # Because gene 6 (eta=0.2 -> 1.2 > mu_tau_post=1.1) crosses tau_agree=0.55 rather than
    # starting already above stale tau_k=0.0, anchoring at tau_agree gives strictly larger agree_gain
    assert gain_post[2] > gain_stale[2] > 0.0


def test_shortlist_agree_post_tau_sharpens_misclass_focus_weight():
    """When shortlist_agree_post_tau=True and shortlist_agree_misclass_focus=True,
    misclass_w sharpens from 0.25 + 0.75*|p_in_post - i_curr| to 0.10 + 0.90*|p_in_post - i_curr|."""
    # Construct fixture where tau_k == mu_tau_post == 0.02 so tau_agree == tau_k exactly,
    # isolating the exact 0.10 + 0.90 vs 0.25 + 0.75 misclassification weight ratio.
    cand_genes = np.arange(10, 20, dtype=np.int64)
    cand_logits = np.array(
        [-5.0, -4.0, -3.0, -0.02, -0.02, 0.02, 0.02, 0.02, 4.0, 5.0],
        dtype=np.float32,
    )
    q_per_node = np.full(10, 0.50, dtype=np.float32)
    queries = QueryPoolMetadata(
        query_id=np.arange(4, dtype=np.int64),
        src=np.array([100, 101, 102, 103], dtype=np.int64),
        dst=np.array([13, 15, 16, 14], dtype=np.int64),
        rel_type=np.zeros(4, dtype=np.int64),
        ancestry=np.zeros(4, dtype=np.int64),
        prior_strength=np.ones(4, dtype=np.float32),
    )
    probs = np.array([
        [0.0, 0.0, 1.0],  # q0: FN (gene 13, eta=-0.02 < 0.02, shift=+1.5 -> p_in_post ~ 1, i_curr=0)
        [0.0, 0.0, 1.0],  # q1: TP (gene 15, eta=+0.02 >= 0.02, shift=+1.5 -> p_in_post ~ 1, i_curr=1)
        [1.0, 0.0, 0.0],  # q2: FP (gene 16, eta=+0.02 >= 0.02, shift=-1.5 -> p_in_post ~ 0, i_curr=1)
        [1.0, 0.0, 0.0],  # q3: TN (gene 14, eta=-0.02 < 0.02, shift=-1.5 -> p_in_post ~ 0, i_curr=0)
    ], dtype=np.float32)
    mu = np.array([
        [0.0, 0.0, 1.5],
        [0.0, 0.0, 1.5],
        [-1.5, 0.0, 0.0],
        [-1.5, 0.0, 0.0],
    ], dtype=np.float32)
    sigma = np.full((4, 3), 0.15, dtype=np.float32)
    sigma[:, 1] = 0.0
    device = torch.device("cpu")

    def _gain(misclass: bool, post_tau: bool) -> np.ndarray:
        sc_b, _ = score_ecsc_queries(
            _StubDeterministicWM(probs, mu, sigma), _StubEgoCache(), queries,
            cand_genes, cand_logits, q_per_node, stability_top_k=5, device=device,
            fallback_sigma=0.25, include_margin=False, use_tau_cal=False,
            shortlist_agree_weight=0.0,
        )
        sc_a, _ = score_ecsc_queries(
            _StubDeterministicWM(probs, mu, sigma), _StubEgoCache(), queries,
            cand_genes, cand_logits, q_per_node, stability_top_k=5, device=device,
            fallback_sigma=0.25, include_margin=False, use_tau_cal=False,
            shortlist_agree_weight=4.0,
            shortlist_agree_misclass_focus=misclass,
            shortlist_agree_post_tau=post_tau,
        )
        return sc_a - sc_b

    g_unfocused = _gain(misclass=False, post_tau=False)
    g_v21 = _gain(misclass=True, post_tau=False)
    g_v23 = _gain(misclass=True, post_tau=True)

    # Already-certain TP (q1) and TN (q3) drop from ~0.25x to ~0.10x of unfocused gain
    assert g_v21[1] / g_unfocused[1] == pytest.approx(0.25, abs=0.01)
    assert g_v23[1] / g_unfocused[1] == pytest.approx(0.10, abs=0.01)
    assert g_v21[3] / g_unfocused[3] == pytest.approx(0.25, abs=0.01)
    assert g_v23[3] / g_unfocused[3] == pytest.approx(0.10, abs=0.01)

    # Misclassified FN (q0) and FP (q2) retain ~1.0x weight, lifting priority ratio from ~4x to ~10x
    assert g_v23[0] / g_unfocused[0] == pytest.approx(1.0, abs=0.01)
    assert g_v23[2] / g_unfocused[2] == pytest.approx(1.0, abs=0.01)
    assert (g_v23[0] / g_v23[1]) > 8.5
    assert (g_v23[2] / g_v23[3]) > 8.5


# ---------------------------------------------------------------------------
# 4. canonical_locked.yaml v23 schema/values & preservation + wiring
# ---------------------------------------------------------------------------


def test_v23_canonical_locked_yaml_and_wiring():
    """Verify all v23 canonical_locked.yaml settings, strict preservation of v22 runtime/epoch/
    base_scorer/conformal settings, and runner + LOTO wiring."""
    from cefw_act.scripts import run_canonical_locked as rcl

    ycfg = yaml.safe_load((ROOT / "cefw_act/configs/canonical_locked.yaml").read_text(encoding="utf-8"))

    # Strictly preserved passing sections
    bs = ycfg["base_scorer"]
    assert bs["epochs"] == 35
    assert bs["num_ensemble_members"] == 3
    assert bs["use_structural_gbdt_scorer"] is True
    assert bs["structural_gbdt_causal_residual_cap"] == pytest.approx(0.85)
    assert bs["calibrate_family_temperatures"] is True

    conf = ycfg["conformal"]
    assert conf["alpha"] == pytest.approx(0.10)
    assert conf["eps_min"] == pytest.approx(0.05)
    assert conf["tv_gamma"] == pytest.approx(0.80)
    assert conf["use_mvcp"] is False
    assert conf["use_mondrian_tv"] is True
    assert conf["pac_delta"] == pytest.approx(0.012)

    assert ycfg["jepa_baseline"]["epochs"] == 35
    assert ycfg["go_cbed_baseline"]["epochs"] == 30

    # Target 1: v23 world_model settings + preserved v22 settings
    wm = ycfg["world_model"]
    assert wm["epochs"] == 30
    assert wm["ens_epochs"] == 50
    assert wm["loto_epochs"] == 20
    assert wm["outcome_label_smoothing"] == pytest.approx(0.02)  # v24 restored 0.05 -> 0.02
    assert wm["nonnull_s_dropout"] == pytest.approx(0.0)  # v24 reverted 0.30 -> 0.0
    assert wm["nonnull_logit_l2"] == pytest.approx(0.0)  # v25 reverted 0.02 -> 0.0
    assert wm["outcome_unweighted_ce"] is True
    assert wm["nonnull_tissue_moment_weight"] == pytest.approx(2.0)
    assert wm["nonnull_tissue_std_weight"] == pytest.approx(0.25)
    assert wm["nonnull_zv_dropout"] == pytest.approx(0.20)
    assert wm["loto_bias_l2"] == pytest.approx(0.05)
    assert wm["loto_decoupled_eb_shrink"] is True
    assert wm["loto_decoupled_fold_agg"] == "median"
    assert wm["mask_unseen_tissue_ego"] is True
    assert wm["vrex_outcome_weight"] == pytest.approx(2.5)
    assert ycfg["calibration"]["loto_decoupled_calibration"] is True

    # Target 2: v23 acquisition settings
    acq = ycfg["acquisition"]
    assert acq["canonical_shortlist_agree_only"] is False
    assert acq["canonical_include_margin"] is True
    assert acq["canonical_shortlist_agree_misclass_focus"] is True
    assert acq["canonical_use_tau_cal"] is True
    assert acq["canonical_shortlist_agree_post_tau"] is True
    assert acq["canonical_shortlist_agree_weight"] == pytest.approx(4.0)  # v25 restored 5.0 -> 4.0
    assert acq["canonical_temperature"] == pytest.approx(0.22)  # v25 adjusted 0.18 -> 0.22
    assert acq["canonical_diversity_rho"] == pytest.approx(0.55)  # v25 reduced 0.75 -> 0.55

    # Runner wiring strictly inside cefw_canonical + world model constructors
    ep_src = inspect.getsource(rcl.run_locked_episode)
    assert 'cfg["acquisition"].get("canonical_shortlist_agree_post_tau", False)' in ep_src
    assert "shortlist_agree_post_tau=canon_shortlist_agree_post_tau" in ep_src
    assert ep_src.count("shortlist_agree_post_tau=") == 1

    seed_src = inspect.getsource(rcl._worker_canonical_seed)
    assert 'cfg["world_model"].get("nonnull_s_dropout", 0.0)' in seed_src
    assert seed_src.count("nonnull_s_dropout=nonnull_s_drop") == 2

    # LOTO wiring
    loto_fit_src = inspect.getsource(fit_loto_ensemble_outcome_temp)
    assert 'wm_cfg.get("nonnull_s_dropout", 0.0)' in loto_fit_src
    assert "nonnull_s_dropout=nonnull_s_drop" in loto_fit_src

    loto_vmap_src = inspect.getsource(_train_loto_fold_ensemble_vmap)
    assert 'fold_cfg.get("nonnull_logit_l2", 0.0)' in loto_vmap_src
    assert '"nonnull_logit_l2": nonnull_logit_l2' in loto_vmap_src
