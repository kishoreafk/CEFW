"""Focused unit tests for CEFW Canonical 15-Seed v15 optimizations:

1. `score_ecsc_queries(..., unsigned_cross_gain=True)`:
   - Prevents sign cancellation for symmetric uncertain boundary edges (`eta_v ~ tau_k`).
   - Preserves exact 0.0 score for zero-shift noisy edges.
   - Default `unsigned_cross_gain=False` preserves exact backward compatibility.

2. `mask_unseen_tissue_ego=True` on `CEFWWorldModel`, `CEFWProbabilisticMember`,
   `CEFWProbabilisticEnsemble`, and LOTO calibration:
   - Exact invariance of outcome logits/probs to tissue graph-neighbor summary tail `x_u[:, feat_dim:]`
     across `predict_outcome_logits`, `predict_outcome_logits_members`, `predict_batch`, and
     `score_ecsc_queries`.
   - Preserves sensitivity to intrinsic tissue features `x_u[:, :feat_dim]` and full 2-hop gene
     ego features `x_v` (including `x_v[:, feat_dim:]`).
   - Leaves transition/delta rollout (`rollout`, `rollout_dist`, `delta_head`, `mu` in `predict_batch`)
     completely untouched by `mask_unseen_tissue_ego`.
   - End-to-end vmap ensemble training and LOTO fold training work without errors.

3. Base scorer L2-regularized simplex ensemble blending & fast `StructuralGBDTScorer`:
   - `_fit_auroc_blend_weights_simplex` returns valid simplex weights (`>= 0`, `sum == 1`) for
     `k in {2, 3, 4}`, shrinks noisy ties toward equal weights `1/k` via `l2_reg`, and achieves
     high AUROC when one family is genuinely superior.
   - `StructuralGBDTScorer` caps HGB `max_iter <= 100`, enables internal early stopping on larger
     `tr_fit` splits, fits the complementary L2-row-normalized LogisticRegression strictly on
     `tr_fit`/`tr_val`, and maintains zero leakage from candidate labels.

4. `canonical_locked.yaml` v15 contract & `run_canonical_locked.py` wiring.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from cefw_act.acquisition.witness_policy import score_ecsc_queries
from cefw_act.data.synthetic_oracle import REL_GENE_TISSUE
from cefw_act.models.base_scorer import (
    StructuralGBDTScorer,
    _fit_auroc_blend_weights_simplex,
)
from cefw_act.models.edit_world_model import (
    CEFWProbabilisticEnsemble,
    CEFWWorldModel,
    train_cefw_ensemble,
    train_cefw_world_model,
)
from cefw_act.models.loto_calibration import _train_loto_fold_ensemble_vmap


ROOT = Path(__file__).resolve().parents[1]


@dataclass
class _DummyQueryPool:
    src: np.ndarray
    dst: np.ndarray
    rel_type: np.ndarray
    ancestry: np.ndarray

    def __len__(self) -> int:
        return len(self.src)


class _DictEgoCache:
    def __init__(self, table: dict[int, np.ndarray]):
        self._table = table
        first = next(iter(table.values()))
        self.ego_dim = int(first.shape[0])

    def get_ego_summaries(self, nodes: np.ndarray) -> np.ndarray:
        return np.stack([self._table[int(n)] for n in nodes], axis=0).astype(np.float32)


class _MockEnsembleWM:
    def __init__(self, probs: np.ndarray, mu: np.ndarray, sigma: np.ndarray):
        self._probs = np.asarray(probs, dtype=np.float32)
        self._mu = np.asarray(mu, dtype=np.float32)
        self._sigma = np.asarray(sigma, dtype=np.float32)
        self._cursor = 0

    def eval(self) -> None:
        self._cursor = 0

    def predict_batch(self, xv, xu, rel, anc, outcome_temp: float = 1.0):
        b = xv.shape[0]
        s, e = self._cursor, self._cursor + b
        self._cursor = e
        dev = xv.device
        p = torch.from_numpy(self._probs[s:e]).to(dev)
        mu = torch.from_numpy(self._mu[s:e]).to(dev)
        sig = torch.from_numpy(self._sigma[s:e]).to(dev)
        zeros = torch.zeros_like(sig)
        return p, mu, sig, zeros, zeros


def _make_synthetic_replay(n_cls: int, n_tr: int, ego_dim: int, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    return {
        "cls_xv": rng.standard_normal((n_cls, ego_dim)).astype(np.float32),
        "cls_xu": rng.standard_normal((n_cls, ego_dim)).astype(np.float32),
        "cls_rel": rng.integers(0, 4, size=n_cls, dtype=np.int64),
        "cls_anc": rng.integers(0, 2, size=n_cls, dtype=np.int64),
        "cls_outcome": rng.choice(np.array([-1, 0, 1], dtype=np.int64), size=n_cls),
        "cls_src": rng.integers(0, 3, size=n_cls, dtype=np.int64),
        "tr_xv": rng.standard_normal((n_tr, ego_dim)).astype(np.float32),
        "tr_xv_full": rng.standard_normal((n_tr, ego_dim)).astype(np.float32),
        "tr_xu": rng.standard_normal((n_tr, ego_dim)).astype(np.float32),
        "tr_rel": rng.integers(0, 4, size=n_tr, dtype=np.int64),
        "tr_anc": rng.integers(0, 2, size=n_tr, dtype=np.int64),
        "tr_outcome": rng.choice(np.array([-1, 0, 1], dtype=np.int64), size=n_tr),
        "tr_delta_eta": rng.standard_normal(n_tr).astype(np.float32) * 0.25,
    }


# ---------------------------------------------------------------------------
# 1. unsigned_cross_gain in score_ecsc_queries
# ---------------------------------------------------------------------------


def test_unsigned_cross_gain_prevents_boundary_sign_cancellation():
    """Symmetric high-impact boundary edge (`eta_v == tau_k`, `p(-1)=p(+1)=0.4`, `mu=+/-0.6`)
    cancels to ~0 with signed gain but scores strongly positive with `unsigned_cross_gain=True`,
    while a zero-shift noisy edge still scores exact 0.0."""
    cand_genes = np.array([0, 1, 2], dtype=np.int64)
    # sorted = [0.0, 1.0, 2.0], k=2 -> tau_k = 1.0; gene 0 sits right at boundary eta_v = 1.0
    cand_logits = np.array([1.0, 0.0, 2.0], dtype=np.float32)
    queries = _DummyQueryPool(
        src=np.array([10, 11], dtype=np.int64),
        dst=np.array([0, 0], dtype=np.int64),
        rel_type=np.zeros(2, dtype=np.int64),
        ancestry=np.zeros(2, dtype=np.int64),
    )
    ego_cache = _DictEgoCache({n: np.zeros(8, dtype=np.float32) for n in (0, 1, 2, 10, 11)})
    wm = _MockEnsembleWM(
        probs=[
            [0.4, 0.2, 0.4],  # edge 0: symmetric high-impact boundary edge
            [0.4, 0.2, 0.4],  # edge 1: zero-shift noisy edge
        ],
        mu=[
            [-0.6, 0.0, 0.6],
            [0.0, 0.0, 0.0],
        ],
        sigma=[
            [0.2, 0.0, 0.2],
            [1.5, 0.0, 1.5],
        ],
    )

    sc_signed, _ = score_ecsc_queries(
        wm=wm,
        ego_cache=ego_cache,
        queries=queries,
        cand_genes=cand_genes,
        cand_logits=cand_logits,
        q_per_node=np.full(3, 0.85, dtype=np.float32),
        stability_top_k=2,
        device=torch.device("cpu"),
        include_margin=False,
        use_tau_cal=False,
        unsigned_cross_gain=False,
    )
    sc_unsigned, _ = score_ecsc_queries(
        wm=wm,
        ego_cache=ego_cache,
        queries=queries,
        cand_genes=cand_genes,
        cand_logits=cand_logits,
        q_per_node=np.full(3, 0.85, dtype=np.float32),
        stability_top_k=2,
        device=torch.device("cpu"),
        include_margin=False,
        use_tau_cal=False,
        unsigned_cross_gain=True,
    )

    # Signed gain cancels to ~0 at the boundary
    assert float(sc_signed[0]) == pytest.approx(0.0, abs=1e-6)
    assert float(sc_signed[1]) == pytest.approx(0.0, abs=1e-6)
    # Unsigned gain recovers strong positive boundary value while keeping zero-shift edge at exact 0.0
    assert float(sc_unsigned[0]) > 0.35
    assert float(sc_unsigned[1]) == pytest.approx(0.0, abs=1e-7)


# ---------------------------------------------------------------------------
# 2. mask_unseen_tissue_ego in world models, ensemble, LOTO, and E-CSC
# ---------------------------------------------------------------------------


def test_mask_unseen_tissue_ego_invariance_and_delta_untouched():
    """Verify `mask_unseen_tissue_ego=True`:
    - Outcome logits/probs are strictly invariant to `x_u[:, feat_dim:]` across
      `predict_outcome_logits`, `predict_outcome_logits_members`, `predict_batch`, and `score_ecsc_queries`.
    - Outcome logits remain sensitive to intrinsic tissue features `x_u[:, :feat_dim]` and
      full 2-hop gene ego features `x_v` (including `x_v[:, feat_dim:]`).
    - Counterfactual `rollout` / `delta_head` (`mu` in `predict_batch`) is untouched by `mask_unseen_tissue_ego`.
    """
    torch.manual_seed(15)
    num_rel = 4
    feat_dim = 16
    ego_dim = feat_dim * 2 + num_rel * 2 * 5 + 8  # matches EgoSubgraphCache layout -> 80

    det_wm = CEFWWorldModel(
        ego_dim=ego_dim,
        embed_dim=32,
        hidden_dim=64,
        num_rel_types=num_rel,
        decoupled_nonnull_outcome_head=True,
        nonnull_intrinsic_only=False,
        mask_unseen_tissue_ego=True,
    )
    det_wm.eval()
    assert det_wm.feat_dim == feat_dim

    ens_wm = CEFWProbabilisticEnsemble(
        ego_dim=ego_dim,
        num_members=2,
        embed_dim=32,
        hidden_dim=64,
        num_rel_types=num_rel,
        decoupled_nonnull_outcome_head=True,
        nonnull_intrinsic_only=False,
        mask_unseen_tissue_ego=True,
    )
    ens_wm.eval()

    B = 12
    xv = torch.randn(B, ego_dim)
    xu = torch.randn(B, ego_dim)
    rel = torch.randint(0, num_rel, (B,))
    anc = torch.randint(0, 2, (B,))
    oidx = torch.full((B,), 2, dtype=torch.long)

    # Perturb ONLY tissue graph-neighbor summary tail x_u[:, feat_dim:]
    xu_tail_pert = xu.clone()
    xu_tail_pert[:, feat_dim:] += 5.0 * torch.randn(B, ego_dim - feat_dim)

    # Perturb ONLY tissue intrinsic head x_u[:, :feat_dim]
    xu_intr_pert = xu.clone()
    xu_intr_pert[:, :feat_dim] += 5.0 * torch.randn(B, feat_dim)

    # Perturb ONLY gene 2-hop ego tail x_v[:, feat_dim:]
    xv_tail_pert = xv.clone()
    xv_tail_pert[:, feat_dim:] += 5.0 * torch.randn(B, ego_dim - feat_dim)

    with torch.no_grad():
        # (a) CEFWWorldModel.predict_outcome_logits invariance to x_u[:, feat_dim:]
        zv = det_wm.encode(xv)
        zu = det_wm.encode(xu)
        zu_tail = det_wm.encode(xu_tail_pert)
        l_base = det_wm.predict_outcome_logits(zv, zu, rel, anc, x_v=xv, x_u=xu)
        l_tail = det_wm.predict_outcome_logits(zv, zu_tail, rel, anc, x_v=xv, x_u=xu_tail_pert)
        assert torch.allclose(l_base, l_tail, atol=1e-6), "Outcome logits must ignore x_u[:, feat_dim:]!"

        # (b) Sensitivity to x_u[:, :feat_dim] and x_v[:, feat_dim:]
        l_intr = det_wm.predict_outcome_logits(zv, det_wm.encode(xu_intr_pert), rel, anc, x_v=xv, x_u=xu_intr_pert)
        l_xv_tail = det_wm.predict_outcome_logits(det_wm.encode(xv_tail_pert), zu, rel, anc, x_v=xv_tail_pert, x_u=xu)
        assert not torch.allclose(l_base, l_intr, atol=1e-4), "Outcome logits must use intrinsic x_u[:, :feat_dim]!"
        assert not torch.allclose(l_base, l_xv_tail, atol=1e-4), "Outcome logits must preserve full 2-hop x_v!"

        # (c) Rollout / delta_head MUST still depend on full unmasked x_u (delta_head untouched!)
        _, d_base = det_wm.rollout(zv, zu, rel, anc, oidx, x_v=xv, x_u=xu)
        _, d_tail = det_wm.rollout(zv, zu_tail, rel, anc, oidx, x_v=xv, x_u=xu_tail_pert)
        assert not torch.allclose(d_base, d_tail, atol=1e-5), "Delta rollout must remain untouched by mask_unseen_tissue_ego!"

        # (d) CEFWProbabilisticEnsemble.predict_outcome_logits_members & predict_batch
        lm_base = ens_wm.predict_outcome_logits_members(xv, xu, rel, anc, use_amp=False)
        lm_tail = ens_wm.predict_outcome_logits_members(xv, xu_tail_pert, rel, anc, use_amp=False)
        assert torch.allclose(lm_base, lm_tail, atol=1e-6)

        p_base, mu_base, _, _, _ = ens_wm.predict_batch(xv, xu, rel, anc, use_amp=False)
        p_tail, mu_tail, _, _, _ = ens_wm.predict_batch(xv, xu_tail_pert, rel, anc, use_amp=False)
        assert torch.allclose(p_base, p_tail, atol=1e-6), "Ensemble outcome probs must ignore x_u[:, feat_dim:]!"
        assert not torch.allclose(mu_base, mu_tail, atol=1e-5), "Ensemble delta mu must remain untouched!"

    # (e) score_ecsc_queries forwards x_u when mask_unseen_tissue_ego=True -> pred_probs invariant to x_u[:, feat_dim:]
    table_a = {i: xv[i].numpy() for i in range(B)}
    table_b = {i: xv[i].numpy() for i in range(B)}
    for i in range(B):
        table_a[100 + i] = xu[i].numpy()
        table_b[100 + i] = xu_tail_pert[i].numpy()
    queries = _DummyQueryPool(
        src=np.arange(100, 100 + B, dtype=np.int64),
        dst=np.arange(B, dtype=np.int64),
        rel_type=rel.numpy(),
        ancestry=anc.numpy(),
    )
    cand_genes = np.arange(B, dtype=np.int64)
    cand_logits = np.linspace(-1.0, 1.0, B, dtype=np.float32)
    q_node = np.full(B, 0.85, dtype=np.float32)
    _, info_a = score_ecsc_queries(
        ens_wm, _DictEgoCache(table_a), queries, cand_genes, cand_logits, q_node,
        stability_top_k=4, device=torch.device("cpu"), use_amp=False, unsigned_cross_gain=True,
    )
    _, info_b = score_ecsc_queries(
        ens_wm, _DictEgoCache(table_b), queries, cand_genes, cand_logits, q_node,
        stability_top_k=4, device=torch.device("cpu"), use_amp=False, unsigned_cross_gain=True,
    )
    assert np.allclose(info_a["pred_probs"], info_b["pred_probs"], atol=1e-6)


def test_mask_unseen_tissue_ego_vmap_and_loto_training():
    """Verify single-model, vmap ensemble, and vmap LOTO fold training with mask_unseen_tissue_ego=True."""
    ego_dim = 80
    device = torch.device("cpu")
    tr = _make_synthetic_replay(32, 32, ego_dim, seed=1)
    va = _make_synthetic_replay(16, 16, ego_dim, seed=2)

    det_wm = CEFWWorldModel(
        ego_dim=ego_dim, embed_dim=16, hidden_dim=32, num_rel_types=4,
        decoupled_nonnull_outcome_head=True, mask_unseen_tissue_ego=True,
    )
    det_wm, det_val = train_cefw_world_model(
        det_wm, tr, va, {"epochs": 2, "polish_epochs": 2, "batch_size": 16, "use_amp": False}, device
    )
    assert np.isfinite(det_val["delta_rmse"])

    ens_wm = CEFWProbabilisticEnsemble(
        ego_dim=ego_dim, num_members=2, embed_dim=16, hidden_dim=32, num_rel_types=4,
        decoupled_nonnull_outcome_head=True, mask_unseen_tissue_ego=True,
    )
    ens_wm, ens_val = train_cefw_ensemble(
        ens_wm, tr, va, {"ens_epochs": 2, "ens_batch_size": 16, "ens_eval_every": 2, "use_amp": False},
        device, base_seed=42, beta_nll=0.3,
    )
    assert np.isfinite(ens_val["delta_rmse"])

    fold_ens = CEFWProbabilisticEnsemble(
        ego_dim=ego_dim, num_members=2, embed_dim=16, hidden_dim=32, num_rel_types=4,
        decoupled_nonnull_outcome_head=True, mask_unseen_tissue_ego=True,
    )
    fold_ens = _train_loto_fold_ensemble_vmap(
        fold_ens=fold_ens,
        fold_train=tr,
        fold_inner_val=va,
        fold_cfg={"ens_epochs": 2, "ens_batch_size": 16, "ens_eval_every": 2, "use_amp": False},
        device=device,
        fold_seed=123,
        beta_nll=0.3,
        obs_r=np.ones(4, dtype=bool),
        obs_a=np.ones(2, dtype=bool),
    )
    lm = fold_ens.predict_outcome_logits_members(
        torch.from_numpy(va["cls_xv"]),
        torch.from_numpy(va["cls_xu"]),
        torch.from_numpy(va["cls_rel"]),
        torch.from_numpy(va["cls_anc"]),
        use_amp=False,
    )
    assert lm.shape == (2, 16, 3) and torch.isfinite(lm).all()


# ---------------------------------------------------------------------------
# 3. Simplex ensemble weight optimization & StructuralGBDTScorer v15
# ---------------------------------------------------------------------------


def test_simplex_blend_weights_l2_regularization_and_coordinate_refinement():
    """Verify `_fit_auroc_blend_weights_simplex`:
    - Valid simplex weights (`>= 0`, `sum == 1`) for k in {2, 3, 4}.
    - Strong L2 regularization pulls identical/tied families to equal weights `1/k`.
    - Clearly superior family receives highest weight while staying regularized.
    """
    rng = np.random.default_rng(7)
    n = 120
    y = (rng.random(n) > 0.5).astype(np.float64)
    signal = np.where(y > 0.5, 1.5, -1.5)
    l_good = signal + rng.normal(0.0, 0.5, size=n)
    l_med = 0.5 * signal + rng.normal(0.0, 1.0, size=n)
    l_noise = rng.normal(0.0, 1.0, size=n)

    # k=3 with clearly ordered families
    w3 = _fit_auroc_blend_weights_simplex([l_good, l_med, l_noise], y, l2_reg=0.02)
    assert w3.shape == (3,)
    assert np.all(w3 >= 0.0) and float(w3.sum()) == pytest.approx(1.0, abs=1e-9)
    assert w3[0] > w3[2]

    # Tied identical families under l2_reg > 0 must stay at exact uniform 1/k
    for k in (2, 3, 4):
        w_tie = _fit_auroc_blend_weights_simplex([l_good] * k, y, l2_reg=0.05)
        assert w_tie.shape == (k,)
        assert np.allclose(w_tie, np.full(k, 1.0 / k), atol=1e-6)

    # Stronger l2_reg must shrink weights closer to uniform than l2_reg=0
    w_unreg = _fit_auroc_blend_weights_simplex([l_good, l_med, l_noise], y, l2_reg=0.0)
    w_reg = _fit_auroc_blend_weights_simplex([l_good, l_med, l_noise], y, l2_reg=0.20)
    unif = np.full(3, 1.0 / 3.0)
    assert float(np.sum((w_reg - unif) ** 2)) <= float(np.sum((w_unreg - unif) ** 2)) + 1e-9

    # k=4 coordinate search selects valid simplex weights favoring the informative family
    w4 = _fit_auroc_blend_weights_simplex([l_noise, l_good, l_noise, l_med], y, l2_reg=0.02)
    assert w4.shape == (4,)
    assert np.all(w4 >= 0.0) and float(w4.sum()) == pytest.approx(1.0, abs=1e-9)
    assert w4[1] > w4[0]


def test_structural_gbdt_v15_early_stopping_l2norm_complement_and_zero_leakage():
    """Verify StructuralGBDTScorer v15 caps HGB max_iter <= 100, enables internal early_stopping
    on >= 100 training genes, blends L2-row-normalized LR strictly on tr_val, and has zero leakage."""
    rng = np.random.default_rng(99)
    n_nodes = 220
    in_dim = 16
    x_np = rng.standard_normal((n_nodes, in_dim)).astype(np.float32)
    # Scale rows unevenly to make L2-row-normalized linear features useful
    row_scales = np.exp(rng.uniform(-1.5, 1.5, size=(n_nodes, 1))).astype(np.float32)
    x_unit = x_np / np.maximum(np.linalg.norm(x_np, axis=1, keepdims=True), 1e-8)
    w_true = rng.standard_normal(in_dim).astype(np.float32)
    y_all = ((x_unit @ w_true) + rng.normal(0.0, 0.35, size=n_nodes) > 0.0).astype(np.int64)
    x_scaled_input = x_np * row_scales

    node_type = torch.zeros(n_nodes, dtype=torch.long)
    x_t = torch.from_numpy(x_scaled_input)
    s_src = torch.from_numpy(rng.integers(0, n_nodes, size=300, dtype=np.int64))
    s_dst = torch.from_numpy(rng.integers(0, n_nodes, size=300, dtype=np.int64))
    s_rel = torch.zeros(300, dtype=torch.long)
    c_src = torch.from_numpy(rng.integers(0, n_nodes, size=80, dtype=np.int64))
    c_dst = torch.from_numpy(rng.integers(0, n_nodes, size=80, dtype=np.int64))
    c_rel = torch.full((80,), REL_GENE_TISSUE, dtype=torch.long)
    e_src = torch.cat([s_src, c_src])
    e_dst = torch.cat([s_dst, c_dst])
    e_rel = torch.cat([s_rel, c_rel])
    e_anc = torch.zeros_like(e_rel)
    e_sign = torch.ones(len(e_rel), dtype=torch.float32)
    e_beta = torch.full((len(e_rel),), 0.5, dtype=torch.float32)

    tr_genes = np.arange(0, 120, dtype=np.int64)
    val_genes = np.arange(120, 170, dtype=np.int64)
    cand_genes = np.arange(170, n_nodes, dtype=np.int64)

    scorer = StructuralGBDTScorer(in_dim=in_dim, num_rel_types=4, causal_residual_cap=0.85, gbdt_max_iter=150)
    tr_feats = scorer.precompute_graph_features(x_t, node_type, e_src, e_dst, e_rel, e_anc, e_sign, e_beta)
    info, val_logits = scorer.fit_from_precomputed(
        tr_feats, tr_genes, y_all, val_feats=tr_feats, val_genes=val_genes, seed=42
    )
    assert all(m.max_iter <= 100 for m in scorer._gbdts)
    assert all(m.early_stopping is True for m in scorer._gbdts)
    assert scorer._l2norm_logreg is not None
    assert info["l2norm_lr_weight"] in (0.0, 0.25, 0.5, 0.75, 1.0)
    assert val_logits is not None and np.all(np.isfinite(val_logits))

    # Zero leakage: flipping cand_genes labels must produce identical model and predictions
    y_dirty = y_all.copy()
    y_dirty[cand_genes] = 1 - y_dirty[cand_genes]
    scorer_d = StructuralGBDTScorer(in_dim=in_dim, num_rel_types=4, causal_residual_cap=0.85, gbdt_max_iter=150)
    info_d, val_logits_d = scorer_d.fit_from_precomputed(
        tr_feats, tr_genes, y_dirty, val_feats=tr_feats, val_genes=val_genes, seed=42
    )
    assert info == info_d
    assert np.allclose(val_logits, val_logits_d, atol=1e-7)


# ---------------------------------------------------------------------------
# 4. canonical_locked.yaml v15 contract & runner wiring
# ---------------------------------------------------------------------------


def test_v15_canonical_locked_yaml_and_runner_wiring():
    """Verify all 4 v15 config settings and wiring in run_canonical_locked.py."""
    from cefw_act.scripts import run_canonical_locked as rcl

    ycfg = yaml.safe_load((ROOT / "cefw_act/configs/canonical_locked.yaml").read_text(encoding="utf-8"))

    # 1. AUSSC J@50
    assert ycfg["acquisition"]["canonical_use_tau_cal"] is True  # v19 restored tau_cal with shortlist_agree_weight
    assert ycfg["acquisition"]["canonical_include_margin"] is True  # v23 restored v21 foundation
    assert ycfg["acquisition"]["canonical_unsigned_cross_gain"] is False  # v20 uses error_directed_weight
    assert ycfg["acquisition"]["canonical_topk_var_reduction"] is False

    # 2. Cross-Disease U0 Outcome ECE
    assert ycfg["world_model"]["nonnull_intrinsic_only"] is False
    assert ycfg["world_model"]["mask_unseen_tissue_ego"] is True

    # 4. Dual-T4 15-Seed Runtime
    assert ycfg["world_model"]["ens_epochs"] == 50
    assert ycfg["jepa_baseline"]["epochs"] == 35  # peer-review remediation restored matched budget
    assert ycfg["go_cbed_baseline"]["epochs"] == 30  # peer-review remediation restored matched budget

    # Runner wiring
    ep_src = inspect.getsource(rcl.run_locked_episode)
    assert 'cfg["acquisition"].get("canonical_unsigned_cross_gain", False)' in ep_src
    assert "unsigned_cross_gain=canon_unsigned_cross_gain" in ep_src
    seed_src = inspect.getsource(rcl._worker_canonical_seed)
    assert 'cfg["world_model"].get("mask_unseen_tissue_ego", False)' in seed_src
    assert "mask_unseen_tissue_ego=mask_unseen_tissue_ego" in seed_src
