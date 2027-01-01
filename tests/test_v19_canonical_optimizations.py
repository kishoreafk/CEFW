"""Unit tests for CEFW Canonical 15-Seed v19 optimizations:
1. `_nonnull_tissue_moment_penalty(..., std_weight=...)` and `nonnull_tissue_std_weight` threading:
   - Exact backward compatibility at default `std_weight=0.5`.
   - `std_weight=0.0` ignores within-tissue std variance completely.
   - vmap-safe with finite gradients.
   - Threaded through single-model, single-member, vmap ensemble, and vmap LOTO fold training.
   - Zero data leakage.
2. `score_ecsc_queries(..., shortlist_agree_weight=...)`:
   - Exact backward compatibility when `shortlist_agree_weight == 0.0`.
   - Exact `0.0` agree_gain on zero-shift edges.
   - Positive agree_gain for Case C (false-negative upward edge) and Case A (false-positive downward edge).
   - Suppressed `0.0` agree_gain for Case D (non-Top-K upward false-positive edge crossing stale tau_k).
   - Works standalone (even when `exp_shift_weight == 0.0` and `post_discrepancy_weight == 0.0`).
   - Finite non-negative outputs and zero leakage.
3. `canonical_locked.yaml` v19 configuration & `run_locked_episode` wiring.
"""

from __future__ import annotations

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
    _nonnull_tissue_moment_penalty,
    _train_prob_member,
    train_cefw_ensemble,
    train_cefw_world_model,
)
from cefw_act.models.loto_calibration import _train_loto_fold_ensemble_vmap


ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_3c_logits_from_nn(logit_nn: torch.Tensor) -> torch.Tensor:
    """Convert 1D non-null log-odds into 3-class logits [B, 3] with exact logaddexp(l0, l2) - l1 == logit_nn."""
    # l0 = l2 = logit_nn - log(2), l1 = 0 => logaddexp(l0, l2) - l1 = logit_nn
    half = logit_nn - float(np.log(2.0))
    return torch.stack([half, torch.zeros_like(logit_nn), half], dim=-1)


class _StubEgoCache:
    def __init__(self, feat_dim: int = 8):
        self.feat_dim = feat_dim

    def get_ego_summaries(self, nodes):
        arr = np.asarray(nodes, dtype=np.int64)
        out = np.zeros((len(arr), self.feat_dim), dtype=np.float32)
        out[:, 0] = arr.astype(np.float32)
        return out


class _StubDeterministicWM:
    """Deterministic stub ensemble WM returning pre-specified (probs, mu, sigma) per query."""

    def __init__(self, probs: np.ndarray, mu: np.ndarray, sigma: np.ndarray):
        self._probs = torch.tensor(probs, dtype=torch.float32)
        self._mu = torch.tensor(mu, dtype=torch.float32)
        self._sigma = torch.tensor(sigma, dtype=torch.float32)
        self._cursor = 0

    def eval(self):
        self._cursor = 0
        return self

    def predict_batch(
        self,
        xv,
        xu,
        rt,
        at,
        outcome_temp: float = 1.0,
        outcome_logit_bias=None,
        decoupled_cal=None,
        use_amp: bool = True,
    ):
        bsz = xv.shape[0]
        s = self._cursor
        e = s + bsz
        self._cursor = e
        p = self._probs[s:e].to(xv.device)
        m = self._mu[s:e].to(xv.device)
        sd = self._sigma[s:e].to(xv.device)
        return p, m, sd, torch.zeros_like(sd), torch.zeros_like(sd)


# ---------------------------------------------------------------------------
# 1. _nonnull_tissue_moment_penalty(..., std_weight=...) & threading
# ---------------------------------------------------------------------------


def test_nonnull_tissue_moment_penalty_std_weight_behavior_and_vmap():
    """Verify backward compatibility at default 0.5, std_weight=0.0 ignores std variance, and vmap safety."""
    # Two tissues with IDENTICAL mean (0.0) but DIFFERENT stds (tissue 0: +-0.5, tissue 1: +-2.5)
    nn_same_mean_diff_std = torch.tensor([-0.5, 0.5, -0.5, 0.5, -2.5, 2.5, -2.5, 2.5], dtype=torch.float32)
    cls_tid = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.long)
    o_logits = _make_3c_logits_from_nn(nn_same_mean_diff_std)

    pen_default = _nonnull_tissue_moment_penalty(o_logits, cls_tid, num_tissues=2)
    pen_explicit_half = _nonnull_tissue_moment_penalty(o_logits, cls_tid, num_tissues=2, std_weight=0.5)
    pen_zero = _nonnull_tissue_moment_penalty(o_logits, cls_tid, num_tissues=2, std_weight=0.0)
    pen_small = _nonnull_tissue_moment_penalty(o_logits, cls_tid, num_tissues=2, std_weight=0.05)

    # Exact backward compatibility at default std_weight=0.5
    assert torch.equal(pen_default, pen_explicit_half)
    # std_weight=0.0 ignores within-tissue std variance completely (var_mean_t == 0)
    assert pen_zero.item() == pytest.approx(0.0, abs=1e-7)
    # Positive and linear scaling in std_weight when means match
    assert pen_small.item() > 0.0
    assert pen_explicit_half.item() == pytest.approx(10.0 * pen_small.item(), rel=1e-5)

    # Two tissues with DIFFERENT means (-1.0 vs +1.0) and IDENTICAL stds (0.5)
    nn_diff_mean_same_std = torch.tensor([-1.5, -0.5, -1.5, -0.5, 0.5, 1.5, 0.5, 1.5], dtype=torch.float32)
    o_logits_m = _make_3c_logits_from_nn(nn_diff_mean_same_std)
    pen_m_zero = _nonnull_tissue_moment_penalty(o_logits_m, cls_tid, num_tissues=2, std_weight=0.0)
    pen_m_small = _nonnull_tissue_moment_penalty(o_logits_m, cls_tid, num_tissues=2, std_weight=0.05)
    pen_m_half = _nonnull_tissue_moment_penalty(o_logits_m, cls_tid, num_tissues=2, std_weight=0.5)
    assert pen_m_zero.item() == pytest.approx(1.0, abs=1e-5)
    assert pen_m_small.item() == pytest.approx(pen_m_zero.item(), abs=1e-6)
    assert pen_m_half.item() == pytest.approx(pen_m_zero.item(), abs=1e-6)

    # vmap-safe with finite gradients
    o_batch = torch.stack([o_logits, o_logits_m], dim=0).clone().requires_grad_(True)
    tid_batch = torch.stack([cls_tid, cls_tid], dim=0)
    pens = torch.func.vmap(
        lambda ol, tid: _nonnull_tissue_moment_penalty(ol, tid, num_tissues=2, std_weight=0.05)
    )(o_batch, tid_batch)
    assert pens.shape == (2,)
    assert torch.isfinite(pens).all()
    pens.sum().backward()
    assert o_batch.grad is not None and torch.isfinite(o_batch.grad).all()


def test_nonnull_tissue_std_weight_threaded_all_call_sites():
    """Verify nonnull_tissue_std_weight is threaded through vmap, member, single-model, ensemble, and LOTO paths."""
    # 1. Source audit: every call site of _nonnull_tissue_moment_penalty in edit_world_model.py passes std_weight
    ewm_src = (ROOT / "cefw_act/models/edit_world_model.py").read_text(encoding="utf-8")
    call_lines = [
        line.strip()
        for line in ewm_src.splitlines()
        if "_nonnull_tissue_moment_penalty(" in line and not line.strip().startswith("def ")
    ]
    assert len(call_lines) == 4  # train_cefw_world_model (main + polish), ens_train_step, _train_prob_member
    for fn in (train_cefw_world_model, _train_prob_member, train_cefw_ensemble):
        src = inspect.getsource(fn)
        assert 'cfg.get("nonnull_tissue_std_weight", 0.5)' in src
    loto_src = inspect.getsource(_train_loto_fold_ensemble_vmap)
    assert 'fold_cfg.get("nonnull_tissue_std_weight", 0.5)' in loto_src
    assert '"nonnull_tissue_std_weight": nonnull_tissue_std_weight' in loto_src

    # Verify every _nonnull_tissue_moment_penalty call in edit_world_model.py includes std_weight=
    ewm_lines = ewm_src.splitlines()
    for idx, line in enumerate(ewm_lines):
        if "_nonnull_tissue_moment_penalty(" in line and not line.strip().startswith("def "):
            snippet = "\n".join(ewm_lines[idx : idx + 3])
            assert "std_weight=nonnull_tissue_std_weight" in snippet, f"Missing std_weight at line {idx + 1}: {snippet}"

    # 2. Functional check on ens_train_step (vmap path used by both train_cefw_ensemble and _train_loto_fold_vmap)
    torch.manual_seed(0)
    model = CEFWProbabilisticMember(
        ego_dim=8,
        embed_dim=16,
        hidden_dim=16,
        num_rel_types=3,
        num_ancestries=2,
        decoupled_nonnull_outcome_head=True,
    )
    model.eval()  # disable dropout for deterministic comparison
    B = 16
    cls_xv = torch.randn(B, 8)
    cls_xu = torch.randn(B, 8)
    cls_rel = torch.zeros(B, dtype=torch.long)
    cls_anc = torch.zeros(B, dtype=torch.long)
    cls_y = torch.tensor([0, 1, 2, 1] * 4, dtype=torch.long)
    cls_tid = torch.tensor([0] * 8 + [1] * 8, dtype=torch.long)
    # Give tissue 1 much higher input variance so within-tissue std differs across tissues
    cls_xv[8:] = cls_xv[8:] * 4.0
    tr_xv = torch.randn(B, 8)
    tr_xu = torch.randn(B, 8)
    tr_xv_full = torch.randn(B, 8)
    tr_rel = torch.zeros(B, dtype=torch.long)
    tr_anc = torch.zeros(B, dtype=torch.long)
    tr_oidx = torch.tensor([0, 2, 0, 2] * 4, dtype=torch.long)
    tr_delta = torch.randn(B)
    ce_w = torch.ones(3)

    base_kw = dict(
        _mode="ens_train_step",
        beta_nll=0.3,
        lambda_delta=1.0,
        lambda_nll=0.5,
        lambda_ce=1.0,
        lambda_var=0.5,
        outcome_zu_dropout=0.0,
        outcome_zu_mixup_alpha=0.0,
        nonnull_tissue_moment_weight=2.5,
        cls_tid=cls_tid,
        num_tissues=2,
        var_c=1.0,
        cov_c=0.08,
    )
    args = (cls_xv, cls_xu, cls_rel, cls_anc, cls_y, tr_xv, tr_xu, tr_xv_full, tr_rel, tr_anc, tr_oidx, tr_delta, ce_w)
    loss_default = model(*args, **base_kw)
    loss_half = model(*args, **base_kw, nonnull_tissue_std_weight=0.5)
    loss_zero = model(*args, **base_kw, nonnull_tissue_std_weight=0.0)
    loss_high = model(*args, **base_kw, nonnull_tissue_std_weight=5.0)

    assert torch.allclose(loss_default, loss_half, atol=1e-6)
    assert torch.isfinite(loss_zero) and torch.isfinite(loss_high)
    assert loss_high.item() > loss_zero.item()


# ---------------------------------------------------------------------------
# 2. score_ecsc_queries(..., shortlist_agree_weight=...)
# ---------------------------------------------------------------------------


def test_shortlist_agree_weight_backward_compat_and_zero_leakage():
    """shortlist_agree_weight=0.0 matches default bit-for-bit, works standalone, and uses zero oracle labels."""
    cand_genes = np.array([10, 20, 30, 40, 50], dtype=np.int64)
    cand_logits = np.array([2.0, 1.0, 0.2, -0.5, -1.5], dtype=np.float32)
    q_per_node = np.full(5, 0.9, dtype=np.float32)
    queries = QueryPoolMetadata(
        query_id=np.arange(4, dtype=np.int64),
        src=np.array([100, 101, 102, 103], dtype=np.int64),
        dst=np.array([10, 20, 30, 40], dtype=np.int64),
        rel_type=np.zeros(4, dtype=np.int64),
        ancestry=np.zeros(4, dtype=np.int64),
        prior_strength=np.ones(4, dtype=np.float32),
    )
    probs = np.array([[0.1, 0.2, 0.7], [0.6, 0.2, 0.2], [0.1, 0.1, 0.8], [0.2, 0.5, 0.3]], dtype=np.float32)
    mu = np.array([[-0.5, 0.0, 0.8], [-1.2, 0.0, 0.3], [-0.2, 0.0, 1.5], [-0.3, 0.0, 0.4]], dtype=np.float32)
    sigma = np.full((4, 3), 0.2, dtype=np.float32)
    sigma[:, 1] = 0.0
    wm = _StubDeterministicWM(probs, mu, sigma)
    ego = _StubEgoCache()
    device = torch.device("cpu")

    sc_def, _ = score_ecsc_queries(
        wm, ego, queries, cand_genes, cand_logits, q_per_node,
        stability_top_k=2, device=device, include_margin=True, use_tau_cal=True,
        unsigned_cross_gain=True, exp_shift_weight=0.15, tau_seed=7,
    )
    sc_zero, _ = score_ecsc_queries(
        wm, ego, queries, cand_genes, cand_logits, q_per_node,
        stability_top_k=2, device=device, include_margin=True, use_tau_cal=True,
        unsigned_cross_gain=True, exp_shift_weight=0.15, tau_seed=7,
        shortlist_agree_weight=0.0,
    )
    assert np.array_equal(sc_def, sc_zero)

    # Works standalone even when exp_shift_weight=0.0 and post_discrepancy_weight=0.0
    sc_base_only, _ = score_ecsc_queries(
        wm, ego, queries, cand_genes, cand_logits, q_per_node,
        stability_top_k=2, device=device, include_margin=False, use_tau_cal=False,
        exp_shift_weight=0.0, post_discrepancy_weight=0.0, shortlist_agree_weight=0.0,
    )
    sc_agree_only, _ = score_ecsc_queries(
        wm, ego, queries, cand_genes, cand_logits, q_per_node,
        stability_top_k=2, device=device, include_margin=False, use_tau_cal=False,
        exp_shift_weight=0.0, post_discrepancy_weight=0.0, shortlist_agree_weight=1.0,
    )
    assert np.all(np.isfinite(sc_agree_only))
    assert np.all(sc_agree_only >= 0.0)
    assert np.any(sc_agree_only > sc_base_only)


def test_shortlist_agree_weight_zero_shift_and_cases_a_c_d():
    """Verify exact 0.0 on zero-shift, positive on Case C & Case A, and suppressed 0.0 on Case D."""
    # Candidate genes (k=3 => initial Top-3 are genes 0, 1, 2; tau_k = 1.0):
    #   gene 0 (TP anchor): eta=4.0, +0.0 shift -> post=4.0 (#1)
    #   gene 1 (TP anchor): eta=3.0, +0.0 shift -> post=3.0 (#3 => mu_tau_post = 3.0)
    #   gene 2 (Case A FP): eta=1.0, -2.0 shift -> post=-1.0 (drops out of Top-3; p_in_post < 0.5, exp_di < 0 => agree_gain > 0)
    #   gene 3 (Case C FN): eta=0.5, +3.0 shift -> post=3.5 (strictly above mu_tau_post=3.0; p_in_post > 0.5, exp_di > 0 => agree_gain > 0)
    #   gene 4 (Case D non-Top-K trap): eta=0.8, +0.4 shift -> post=1.2 (crosses stale tau_k=1.0, STILL < mu_tau_post=3.0!
    #                                   p_in_post < 0.5, exp_di > 0 => agree_gain == 0.0 suppressed!)
    #   gene 5 (Zero-shift): eta=0.9, 0.0 shift -> post=0.9 (pred_mu == 0 => agree_gain == 0.0 identically!)
    cand_genes = np.array([0, 1, 2, 3, 4, 5], dtype=np.int64)
    cand_logits = np.array([4.0, 3.0, 1.0, 0.5, 0.8, 0.9], dtype=np.float32)
    q_per_node = np.full(6, 0.9, dtype=np.float32)

    queries = QueryPoolMetadata(
        query_id=np.arange(4, dtype=np.int64),
        src=np.array([102, 103, 104, 105], dtype=np.int64),
        dst=np.array([2, 3, 4, 5], dtype=np.int64),
        rel_type=np.zeros(4, dtype=np.int64),
        ancestry=np.zeros(4, dtype=np.int64),
        prior_strength=np.ones(4, dtype=np.float32),
    )
    probs = np.array([
        [1.0, 0.0, 0.0],  # edge 0 -> gene 2 (Case A): -2.0
        [0.0, 0.0, 1.0],  # edge 1 -> gene 3 (Case C): +3.0
        [0.0, 0.0, 1.0],  # edge 2 -> gene 4 (Case D): +0.4 (crosses stale tau_k=1.0, below mu_tau_post=3.0)
        [0.5, 0.0, 0.5],  # edge 3 -> gene 5 (Zero-shift): mu == 0 everywhere
    ], dtype=np.float32)
    mu = np.array([
        [-2.0, 0.0, 0.0],
        [0.0, 0.0, 3.0],
        [0.0, 0.0, 0.4],
        [0.0, 0.0, 0.0],
    ], dtype=np.float32)
    sigma = np.full((4, 3), 0.15, dtype=np.float32)
    sigma[:, 1] = 0.0
    wm = _StubDeterministicWM(probs, mu, sigma)
    ego = _StubEgoCache()
    device = torch.device("cpu")

    sc_0, _ = score_ecsc_queries(
        wm, ego, queries, cand_genes, cand_logits, q_per_node,
        stability_top_k=3, device=device, fallback_sigma=0.15,
        include_margin=False, use_tau_cal=False,
        exp_shift_weight=0.0, post_discrepancy_weight=0.0, shortlist_agree_weight=0.0,
    )
    sc_1, _ = score_ecsc_queries(
        wm, ego, queries, cand_genes, cand_logits, q_per_node,
        stability_top_k=3, device=device, fallback_sigma=0.15,
        include_margin=False, use_tau_cal=False,
        exp_shift_weight=0.0, post_discrepancy_weight=0.0, shortlist_agree_weight=1.0,
    )
    diff = sc_1 - sc_0

    assert np.all(np.isfinite(sc_1))
    assert np.all(sc_1 >= 0.0)
    # Case A (edge 0 -> gene 2, FP downward): positive agree_gain
    assert diff[0] > 0.1
    # Case C (edge 1 -> gene 3, FN upward): positive agree_gain
    assert diff[1] > 0.1
    # Case D (edge 2 -> gene 4, non-Top-K upward false positive): suppressed to exact 0.0
    assert diff[2] == 0.0
    # Zero-shift edge (edge 3 -> gene 5): exact 0.0 agree_gain
    assert diff[3] == 0.0


# ---------------------------------------------------------------------------
# 3. canonical_locked.yaml v19 config & runner wiring
# ---------------------------------------------------------------------------


def test_v19_canonical_locked_yaml_and_runner_wiring():
    """Verify v19 canonical_locked.yaml settings, preserved sections, and cefw_canonical runner wiring."""
    from cefw_act.scripts import run_canonical_locked as rcl

    ycfg = yaml.safe_load((ROOT / "cefw_act/configs/canonical_locked.yaml").read_text(encoding="utf-8"))

    # Preserved base_scorer & conformal settings
    assert ycfg["base_scorer"]["epochs"] == 35
    assert ycfg["base_scorer"]["num_ensemble_members"] == 3
    assert ycfg["base_scorer"]["use_structural_gbdt_scorer"] is True
    assert ycfg["conformal"]["alpha"] == pytest.approx(0.10)
    assert ycfg["conformal"]["tv_gamma"] == pytest.approx(0.80)
    assert ycfg["conformal"]["pac_delta"] == pytest.approx(0.012)

    # Target 1: world_model settings
    wm = ycfg["world_model"]
    assert wm["nonnull_tissue_moment_weight"] == pytest.approx(2.0)  # v22 reverted 2.5 -> 2.0
    assert wm["nonnull_tissue_std_weight"] == pytest.approx(0.25)  # v22 reverted 0.20 -> 0.25
    assert wm["loto_decoupled_fold_agg"] == "median"
    assert wm["loto_group_dro_eta"] == pytest.approx(0.0)
    assert wm["loto_nonnull_brier_weight"] == pytest.approx(1.0)
    assert wm["loto_nonnull_ece_weight"] == pytest.approx(0.75)
    assert wm["mask_unseen_tissue_ego"] is True
    assert wm["vrex_outcome_weight"] == pytest.approx(2.5)

    # Target 2: acquisition settings
    acq = ycfg["acquisition"]
    assert acq["canonical_use_tau_cal"] is True
    assert acq["canonical_shortlist_agree_weight"] == pytest.approx(3.0)  # v21 misclass-focused agree_gain
    assert acq["canonical_post_discrepancy_weight"] == pytest.approx(0.0)
    assert acq["canonical_include_margin"] is False  # v22 uses shortlist_agree_only
    assert acq["canonical_unsigned_cross_gain"] is False
    assert acq["canonical_exp_shift_weight"] == pytest.approx(0.0)  # v21 removed undirected shift dilution
    assert acq["canonical_topk_var_reduction"] is False
    assert acq["canonical_lucb_balance"] is False
    assert acq["canonical_temperature"] == pytest.approx(0.10)  # v22 tightened 0.20 -> 0.10
    assert acq["canonical_diversity_rho"] == pytest.approx(0.90)  # v22 increased 0.72 -> 0.90

    # Runner wiring strictly inside cefw_canonical
    ep_src = inspect.getsource(rcl.run_locked_episode)
    assert 'cfg["acquisition"].get("canonical_shortlist_agree_weight", 0.0)' in ep_src
    assert "shortlist_agree_weight=canon_shortlist_agree_weight" in ep_src
    assert ep_src.count("shortlist_agree_weight=") == 1
