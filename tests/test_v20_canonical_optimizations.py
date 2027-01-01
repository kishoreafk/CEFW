"""Unit tests for CEFW Canonical 15-Seed v20 optimizations:
1. `outcome_unweighted_ce` (default `False` vs `True`) in `edit_world_model.py` and `loto_calibration.py`:
   - Exact backward compatibility when omitted or `False` across `train_cefw_world_model`,
     `_train_prob_member`, `train_cefw_ensemble`, and `_train_loto_fold_ensemble_vmap`.
   - When `True`, uses uniform `ce_weights = torch.ones(3)` at every construction site,
     preserving the true empirical non-null base rate on imbalanced 3-class replay data.
2. `score_ecsc_queries(..., error_directed_weight=...)`:
   - Exact backward compatibility when `error_directed_weight == 0.0`.
   - Works standalone even when all other Pass 1.5 flags are off.
   - Exact `0.0` on zero-shift edges.
   - Strictly positive ONLY on correcting false negatives (upward) and false positives (downward).
   - Exact `0.0` on wrong-direction shifts (FN downward, FP upward) and reinforcing shifts on
     already-correct genes; near-zero on already-correct genes in general.
   - Zero oracle/label leakage.
3. `canonical_locked.yaml` v20 configuration & `run_canonical_locked.py` wiring.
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
    CEFWWorldModel,
    _train_prob_member,
    train_cefw_ensemble,
    train_cefw_world_model,
)
from cefw_act.models.loto_calibration import _train_loto_fold_ensemble_vmap


ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_imbalanced_replay_data(
    n_cls: int = 96,
    n_tr: int = 64,
    ego_dim: int = 12,
    seed: int = 123,
    null_frac: float = 0.15,
) -> dict[str, np.ndarray]:
    """Synthetic replay dict with imbalanced 3-class outcomes (NULL minority) for CE weight tests."""
    rng = np.random.default_rng(seed)
    n_null = max(4, int(round(n_cls * null_frac)))
    n_pos = (n_cls - n_null) // 2
    n_neg = n_cls - n_null - n_pos
    cls_outcome = np.array([-1] * n_neg + [0] * n_null + [1] * n_pos, dtype=np.int64)
    rng.shuffle(cls_outcome)

    cls_xv = rng.normal(0.0, 1.0, size=(n_cls, ego_dim)).astype(np.float32)
    cls_xu = rng.normal(0.0, 1.0, size=(n_cls, ego_dim)).astype(np.float32)
    # Mild signal so training stays well-conditioned while still reflecting class priors
    cls_xv[:, 0] += 0.3 * cls_outcome.astype(np.float32)
    cls_rel = np.zeros(n_cls, dtype=np.int64)
    cls_anc = np.zeros(n_cls, dtype=np.int64)
    cls_src = np.where(np.arange(n_cls) % 2 == 0, 10, 11).astype(np.int64)

    tr_outcome = rng.choice([-1, 0, 1], size=n_tr, p=[0.4, 0.2, 0.4]).astype(np.int64)
    tr_xv = rng.normal(0.0, 1.0, size=(n_tr, ego_dim)).astype(np.float32)
    tr_xv_full = tr_xv + 0.1 * tr_outcome[:, None].astype(np.float32)
    tr_xu = rng.normal(0.0, 1.0, size=(n_tr, ego_dim)).astype(np.float32)
    tr_rel = np.zeros(n_tr, dtype=np.int64)
    tr_anc = np.zeros(n_tr, dtype=np.int64)
    tr_delta = (0.25 * tr_outcome + rng.normal(0.0, 0.05, size=n_tr)).astype(np.float32)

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
        "tr_delta_eta": tr_delta,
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
# 1. outcome_unweighted_ce in edit_world_model.py and loto_calibration.py
# ---------------------------------------------------------------------------


def test_outcome_unweighted_ce_source_audit_all_sites():
    """Verify outcome_unweighted_ce (default False) is threaded at every ce_weights site."""
    for fn in (train_cefw_world_model, _train_prob_member, train_cefw_ensemble):
        src = inspect.getsource(fn)
        assert 'cfg.get("outcome_unweighted_ce", False)' in src
        assert "torch.ones(3, device=device, dtype=torch.float32)" in src
        assert "if outcome_unweighted_ce" in src

    loto_src = inspect.getsource(_train_loto_fold_ensemble_vmap)
    assert 'fold_cfg.get("outcome_unweighted_ce", False)' in loto_src
    assert "torch.ones(3, device=device, dtype=torch.float32)" in loto_src
    assert "if outcome_unweighted_ce" in loto_src


def test_outcome_unweighted_ce_default_compat_and_effect_all_trainers():
    """Verify default==False bit-for-bit and True produces higher mean p_nn on NULL-minority data."""
    device = torch.device("cpu")
    train_data = _make_imbalanced_replay_data(n_cls=96, n_tr=64, ego_dim=12, seed=7, null_frac=0.15)
    val_data = _make_imbalanced_replay_data(n_cls=48, n_tr=32, ego_dim=12, seed=99, null_frac=0.15)

    base_cfg = {
        "epochs": 6,
        "ens_epochs": 6,
        "batch_size": 32,
        "ens_batch_size": 32,
        "ens_eval_every": 3,
        "lr": 0.005,
        "lambda_ce": 2.5,
        "use_amp": False,
    }
    cfg_false = {**base_cfg, "outcome_unweighted_ce": False}
    cfg_true = {**base_cfg, "outcome_unweighted_ce": True}

    xv_val = torch.from_numpy(val_data["cls_xv"])
    xu_val = torch.from_numpy(val_data["cls_xu"])
    rel_val = torch.from_numpy(val_data["cls_rel"])
    anc_val = torch.from_numpy(val_data["cls_anc"])

    def _mean_pnn_single(m: CEFWWorldModel) -> float:
        m.eval()
        with torch.no_grad():
            probs = torch.softmax(m.predict_outcome_logits(m.encode(xv_val), m.encode(xu_val), rel_val, anc_val), dim=-1)
            return float((probs[:, 0] + probs[:, 2]).mean().item())

    # 1) train_cefw_world_model
    torch.manual_seed(42)
    m_def = CEFWWorldModel(ego_dim=12, embed_dim=16, hidden_dim=16, num_rel_types=3, num_ancestries=2)
    init_state = {k: v.clone() for k, v in m_def.state_dict().items()}
    m_def, _ = train_cefw_world_model(m_def, train_data, val_data, base_cfg, device)

    torch.manual_seed(42)
    m_false = CEFWWorldModel(ego_dim=12, embed_dim=16, hidden_dim=16, num_rel_types=3, num_ancestries=2)
    m_false.load_state_dict(init_state)
    m_false, _ = train_cefw_world_model(m_false, train_data, val_data, cfg_false, device)

    torch.manual_seed(42)
    m_true = CEFWWorldModel(ego_dim=12, embed_dim=16, hidden_dim=16, num_rel_types=3, num_ancestries=2)
    m_true.load_state_dict(init_state)
    m_true, _ = train_cefw_world_model(m_true, train_data, val_data, cfg_true, device)

    for k in init_state:
        assert torch.equal(m_def.state_dict()[k], m_false.state_dict()[k])
    assert _mean_pnn_single(m_true) > _mean_pnn_single(m_false)

    # 2) _train_prob_member
    torch.manual_seed(42)
    pm_def = CEFWProbabilisticMember(ego_dim=12, embed_dim=16, hidden_dim=16, num_rel_types=3, num_ancestries=2)
    pm_init = {k: v.clone() for k, v in pm_def.state_dict().items()}
    pm_def, _ = _train_prob_member(pm_def, train_data, val_data, base_cfg, device, member_seed=11)

    pm_false = CEFWProbabilisticMember(ego_dim=12, embed_dim=16, hidden_dim=16, num_rel_types=3, num_ancestries=2)
    pm_false.load_state_dict(pm_init)
    pm_false, _ = _train_prob_member(pm_false, train_data, val_data, cfg_false, device, member_seed=11)

    pm_true = CEFWProbabilisticMember(ego_dim=12, embed_dim=16, hidden_dim=16, num_rel_types=3, num_ancestries=2)
    pm_true.load_state_dict(pm_init)
    pm_true, _ = _train_prob_member(pm_true, train_data, val_data, cfg_true, device, member_seed=11)

    for k in pm_init:
        assert torch.equal(pm_def.state_dict()[k], pm_false.state_dict()[k])
    assert _mean_pnn_single(pm_true) > _mean_pnn_single(pm_false)

    # 3) train_cefw_ensemble
    def _mean_pnn_ens(ens: CEFWProbabilisticEnsemble) -> float:
        ens.eval()
        with torch.no_grad():
            probs, _, _, _, _ = ens.predict_batch(xv_val, xu_val, rel_val, anc_val)
            return float((probs[:, 0] + probs[:, 2]).mean().item())

    torch.manual_seed(17)
    ens_def = CEFWProbabilisticEnsemble(ego_dim=12, num_members=2, embed_dim=16, hidden_dim=16, num_rel_types=3, num_ancestries=2)
    ens_init = [{k: v.clone() for k, v in m.state_dict().items()} for m in ens_def.members]
    ens_def, _ = train_cefw_ensemble(ens_def, train_data, val_data, base_cfg, device, base_seed=5)

    ens_false = CEFWProbabilisticEnsemble(ego_dim=12, num_members=2, embed_dim=16, hidden_dim=16, num_rel_types=3, num_ancestries=2)
    for m, st in zip(ens_false.members, ens_init):
        m.load_state_dict(st)
    ens_false, _ = train_cefw_ensemble(ens_false, train_data, val_data, cfg_false, device, base_seed=5)

    ens_true = CEFWProbabilisticEnsemble(ego_dim=12, num_members=2, embed_dim=16, hidden_dim=16, num_rel_types=3, num_ancestries=2)
    for m, st in zip(ens_true.members, ens_init):
        m.load_state_dict(st)
    ens_true, _ = train_cefw_ensemble(ens_true, train_data, val_data, cfg_true, device, base_seed=5)

    for m0, m1 in zip(ens_def.members, ens_false.members):
        for k in m0.state_dict():
            assert torch.equal(m0.state_dict()[k], m1.state_dict()[k])
    assert _mean_pnn_ens(ens_true) > _mean_pnn_ens(ens_false)

    # 4) _train_loto_fold_ensemble_vmap
    obs_r = np.array([True, False, False], dtype=bool)
    obs_a = np.array([True, False], dtype=bool)

    loto_def = CEFWProbabilisticEnsemble(ego_dim=12, num_members=2, embed_dim=16, hidden_dim=16, num_rel_types=3, num_ancestries=2)
    for m, st in zip(loto_def.members, ens_init):
        m.load_state_dict(st)
    loto_def = _train_loto_fold_ensemble_vmap(loto_def, train_data, val_data, base_cfg, device, fold_seed=21, beta_nll=0.3, obs_r=obs_r, obs_a=obs_a)

    loto_false = CEFWProbabilisticEnsemble(ego_dim=12, num_members=2, embed_dim=16, hidden_dim=16, num_rel_types=3, num_ancestries=2)
    for m, st in zip(loto_false.members, ens_init):
        m.load_state_dict(st)
    loto_false = _train_loto_fold_ensemble_vmap(loto_false, train_data, val_data, cfg_false, device, fold_seed=21, beta_nll=0.3, obs_r=obs_r, obs_a=obs_a)

    loto_true = CEFWProbabilisticEnsemble(ego_dim=12, num_members=2, embed_dim=16, hidden_dim=16, num_rel_types=3, num_ancestries=2)
    for m, st in zip(loto_true.members, ens_init):
        m.load_state_dict(st)
    loto_true = _train_loto_fold_ensemble_vmap(loto_true, train_data, val_data, cfg_true, device, fold_seed=21, beta_nll=0.3, obs_r=obs_r, obs_a=obs_a)

    for m0, m1 in zip(loto_def.members, loto_false.members):
        for k in m0.state_dict():
            assert torch.equal(m0.state_dict()[k], m1.state_dict()[k])
    assert _mean_pnn_ens(loto_true) > _mean_pnn_ens(loto_false)


# ---------------------------------------------------------------------------
# 2. score_ecsc_queries(..., error_directed_weight=...)
# ---------------------------------------------------------------------------


def test_error_directed_weight_backward_compat_and_standalone():
    """error_directed_weight=0.0 matches default bit-for-bit and works standalone."""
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
    probs = np.array([[0.1, 0.2, 0.7], [0.8, 0.1, 0.1], [0.1, 0.1, 0.8], [0.2, 0.5, 0.3]], dtype=np.float32)
    mu = np.array([[-0.5, 0.0, 0.8], [-2.0, 0.0, 0.2], [-0.2, 0.0, 2.5], [-0.3, 0.0, 0.4]], dtype=np.float32)
    sigma = np.full((4, 3), 0.15, dtype=np.float32)
    sigma[:, 1] = 0.0
    wm = _StubDeterministicWM(probs, mu, sigma)
    ego = _StubEgoCache()
    device = torch.device("cpu")

    sc_def, _ = score_ecsc_queries(
        wm, ego, queries, cand_genes, cand_logits, q_per_node,
        stability_top_k=2, device=device, include_margin=True, use_tau_cal=True,
        exp_shift_weight=0.05, tau_seed=7,
    )
    sc_zero, _ = score_ecsc_queries(
        wm, ego, queries, cand_genes, cand_logits, q_per_node,
        stability_top_k=2, device=device, include_margin=True, use_tau_cal=True,
        exp_shift_weight=0.05, tau_seed=7, error_directed_weight=0.0,
    )
    assert np.array_equal(sc_def, sc_zero)

    # Works standalone without any other Pass 1.5 flag enabled
    sc_base_only, _ = score_ecsc_queries(
        wm, ego, queries, cand_genes, cand_logits, q_per_node,
        stability_top_k=2, device=device, include_margin=False, use_tau_cal=False,
        use_rem_rollout=False, use_rem_var_only=False,
        exp_shift_weight=0.0, post_discrepancy_weight=0.0,
        shortlist_agree_weight=0.0, error_directed_weight=0.0,
    )
    sc_err_only, _ = score_ecsc_queries(
        wm, ego, queries, cand_genes, cand_logits, q_per_node,
        stability_top_k=2, device=device, include_margin=False, use_tau_cal=False,
        use_rem_rollout=False, use_rem_var_only=False,
        exp_shift_weight=0.0, post_discrepancy_weight=0.0,
        shortlist_agree_weight=0.0, error_directed_weight=2.0,
    )
    assert np.all(np.isfinite(sc_err_only))
    assert np.all(sc_err_only >= 0.0)
    assert np.any(sc_err_only > sc_base_only)


def test_error_directed_weight_semantics_fp_fn_correct_wrong_dir_and_zero_shift():
    """Verify exact 0 on zero-shift & wrong-dir, near-0 on already-correct, and strictly positive on FP/FN fixes."""
    # k=3 => initial Top-3 are genes 0, 1, 2 (tau_k = 1.0):
    #   gene 0 (already-correct TP): eta=4.5, edges [+1.0, -0.5] -> sum_mu=+0.5, post=5.0 (p_in_post ~ 1.0, err_dir ~ 0)
    #   gene 1 (TP anchor):          eta=3.0, no edges           -> post=3.0 (#3 => mu_tau_post = 3.0)
    #   gene 2 (predicted FP):       eta=1.0, edges [-2.5, +0.5] -> sum_mu=-2.0, post=-1.0 (p_in_post ~ 0.0, err_dir ~ -1.0)
    #   gene 3 (predicted FN):       eta=0.5, edges [+3.5, -0.5] -> sum_mu=+3.0, post=3.5 (p_in_post > 0.9, err_dir ~ +1.0)
    #   gene 4 (already-correct TN): eta=-2.0, edges [-1.0, +0.5] -> sum_mu=-0.5, post=-2.5 (p_in_post ~ 0.0, err_dir ~ 0)
    #   gene 5 (zero-shift on FN-like/boundary): eta=0.9, edge [0.0] -> exact 0.0
    cand_genes = np.array([0, 1, 2, 3, 4, 5], dtype=np.int64)
    cand_logits = np.array([4.5, 3.0, 1.0, 0.5, -2.0, 0.9], dtype=np.float32)
    q_per_node = np.full(6, 0.9, dtype=np.float32)

    queries = QueryPoolMetadata(
        query_id=np.arange(9, dtype=np.int64),
        src=np.arange(100, 109, dtype=np.int64),
        dst=np.array([0, 0, 2, 2, 3, 3, 4, 4, 5], dtype=np.int64),
        rel_type=np.zeros(9, dtype=np.int64),
        ancestry=np.zeros(9, dtype=np.int64),
        prior_strength=np.ones(9, dtype=np.float32),
    )
    probs = np.array([
        [0.0, 0.0, 1.0],  # 0: TP reinforcing (+1.0) -> err_dir <= 0, e_mu > 0 => exact 0.0
        [1.0, 0.0, 0.0],  # 1: TP slight downward (-0.5) -> err_dir ~ 0 => near-zero
        [1.0, 0.0, 0.0],  # 2: FP correcting downward (-2.5) -> err_dir ~ -1, e_mu < 0 => strictly positive!
        [0.0, 0.0, 1.0],  # 3: FP wrong-direction upward (+0.5) -> err_dir < 0, e_mu > 0 => exact 0.0!
        [0.0, 0.0, 1.0],  # 4: FN correcting upward (+3.5) -> err_dir ~ +1, e_mu > 0 => strictly positive!
        [1.0, 0.0, 0.0],  # 5: FN wrong-direction downward (-0.5) -> err_dir > 0, e_mu < 0 => exact 0.0!
        [1.0, 0.0, 0.0],  # 6: TN reinforcing downward (-1.0) -> err_dir >= 0, e_mu < 0 => exact 0.0
        [0.0, 0.0, 1.0],  # 7: TN slight upward (+0.5) -> err_dir ~ 0 => near-zero
        [0.5, 0.0, 0.5],  # 8: Zero-shift (mu == 0) => exact 0.0!
    ], dtype=np.float32)
    mu = np.array([
        [0.0, 0.0, 1.0],
        [-0.5, 0.0, 0.0],
        [-2.5, 0.0, 0.0],
        [0.0, 0.0, 0.5],
        [0.0, 0.0, 3.5],
        [-0.5, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 0.0, 0.5],
        [0.0, 0.0, 0.0],
    ], dtype=np.float32)
    sigma = np.full((9, 3), 0.15, dtype=np.float32)
    sigma[:, 1] = 0.0
    wm = _StubDeterministicWM(probs, mu, sigma)
    ego = _StubEgoCache()
    device = torch.device("cpu")

    sc_0, _ = score_ecsc_queries(
        wm, ego, queries, cand_genes, cand_logits, q_per_node,
        stability_top_k=3, device=device, fallback_sigma=0.15,
        include_margin=False, use_tau_cal=False,
        exp_shift_weight=0.0, post_discrepancy_weight=0.0,
        shortlist_agree_weight=0.0, error_directed_weight=0.0,
    )
    sc_w, _ = score_ecsc_queries(
        wm, ego, queries, cand_genes, cand_logits, q_per_node,
        stability_top_k=3, device=device, fallback_sigma=0.15,
        include_margin=False, use_tau_cal=False,
        exp_shift_weight=0.0, post_discrepancy_weight=0.0,
        shortlist_agree_weight=0.0, error_directed_weight=2.0,
    )
    gain = sc_w - sc_0

    assert np.all(np.isfinite(sc_w))
    assert np.all(sc_w >= 0.0)

    # Correcting FP (idx 2) and correcting FN (idx 4): large strictly positive gains
    assert gain[2] > 1.0
    assert gain[4] > 1.0

    # Wrong-direction shifts on FP (idx 3) and FN (idx 5): exact 0.0
    assert gain[3] == 0.0
    assert gain[5] == 0.0

    # Reinforcing shifts on already-correct TP (idx 0) and TN (idx 6): exact 0.0
    assert gain[0] == 0.0
    assert gain[6] == 0.0

    # Already-correct TP/TN slight opposite shifts (idx 1, idx 7): near-zero (<< FP/FN gains)
    assert gain[1] < 1e-4
    assert gain[7] < 1e-4

    # Zero-shift edge (idx 8): exact 0.0
    assert gain[8] == 0.0


# ---------------------------------------------------------------------------
# 3. canonical_locked.yaml v20 config & runner wiring
# ---------------------------------------------------------------------------


def test_v20_canonical_locked_yaml_and_runner_wiring():
    """Verify v20 canonical_locked.yaml settings, preserved sections, and cefw_canonical runner wiring."""
    from cefw_act.scripts import run_canonical_locked as rcl

    ycfg = yaml.safe_load((ROOT / "cefw_act/configs/canonical_locked.yaml").read_text(encoding="utf-8"))

    # Preserved base_scorer & conformal settings & epoch budgets
    assert ycfg["base_scorer"]["epochs"] == 35
    assert ycfg["base_scorer"]["num_ensemble_members"] == 3
    assert ycfg["base_scorer"]["use_structural_gbdt_scorer"] is True
    assert ycfg["conformal"]["alpha"] == pytest.approx(0.10)
    assert ycfg["conformal"]["tv_gamma"] == pytest.approx(0.80)
    assert ycfg["conformal"]["pac_delta"] == pytest.approx(0.012)

    # Target 1: world_model settings
    wm = ycfg["world_model"]
    assert wm["epochs"] == 30  # v22 trimmed det baseline 40 -> 30
    assert wm["ens_epochs"] == 50
    assert wm["loto_epochs"] == 20
    assert wm["outcome_unweighted_ce"] is True
    assert wm["nonnull_tissue_moment_weight"] == pytest.approx(2.0)  # v22 reverted 2.5 -> 2.0
    assert wm["nonnull_tissue_std_weight"] == pytest.approx(0.25)  # v22 reverted 0.20 -> 0.25
    assert ycfg["calibration"]["loto_decoupled_calibration"] is True
    assert wm["loto_decoupled_fold_agg"] == "median"
    assert wm["loto_group_dro_eta"] == pytest.approx(0.0)
    assert wm["loto_nonnull_brier_weight"] == pytest.approx(1.0)
    assert wm["loto_nonnull_ece_weight"] == pytest.approx(0.75)
    assert wm["mask_unseen_tissue_ego"] is True
    assert wm["vrex_outcome_weight"] == pytest.approx(2.5)

    # Target 2: acquisition settings
    acq = ycfg["acquisition"]
    assert acq["canonical_error_directed_weight"] == pytest.approx(0.0)  # v21 reverted to misclass-focused agree_gain
    assert acq["canonical_shortlist_agree_weight"] == pytest.approx(3.0)  # v21 misclass-focused agree_gain
    assert acq["canonical_unsigned_cross_gain"] is False
    assert acq["canonical_use_tau_cal"] is True
    assert acq["canonical_include_margin"] is False  # v22 uses shortlist_agree_only
    assert acq["canonical_exp_shift_weight"] == pytest.approx(0.0)  # v21 removed undirected shift dilution
    assert acq["canonical_post_discrepancy_weight"] == pytest.approx(0.0)
    assert acq["canonical_topk_var_reduction"] is False
    assert acq["canonical_lucb_balance"] is False
    assert acq["canonical_temperature"] == pytest.approx(0.10)  # v22 tightened 0.20 -> 0.10
    assert acq["canonical_diversity_rho"] == pytest.approx(0.90)  # v22 increased 0.72 -> 0.90

    # Runner wiring strictly inside cefw_canonical (baselines untouched)
    ep_src = inspect.getsource(rcl.run_locked_episode)
    assert 'cfg["acquisition"].get("canonical_error_directed_weight", 0.0)' in ep_src
    assert "error_directed_weight=canon_error_directed_weight" in ep_src
    assert ep_src.count("error_directed_weight=") == 1
