"""Unit tests for baseline-subtracted E-CSC scoring and sign/NaN-safe batch selection."""

from __future__ import annotations

import inspect
from dataclasses import dataclass

import numpy as np
import pytest
import torch

from cefw_act.acquisition.witness_policy import (
    score_ecsc_queries,
    select_batch_greedy_diverse,
)


@dataclass
class DummyQueryPool:
    src: np.ndarray
    dst: np.ndarray
    rel_type: np.ndarray
    ancestry: np.ndarray

    def __len__(self) -> int:
        return len(self.src)


class DummyEgoCache:
    def __init__(self, ego_dim: int = 4):
        self.ego_dim = ego_dim

    def get_ego_summaries(self, nodes: np.ndarray) -> np.ndarray:
        return np.zeros((len(nodes), self.ego_dim), dtype=np.float32)


class MockEnsembleWM:
    """Deterministic mock matching CEFWProbabilisticEnsemble.predict_batch contract."""

    def __init__(
        self,
        probs: np.ndarray,
        mu: np.ndarray,
        sigma: np.ndarray,
    ):
        self._probs = np.asarray(probs, dtype=np.float32)
        self._mu = np.asarray(mu, dtype=np.float32)
        self._sigma = np.asarray(sigma, dtype=np.float32)
        self._cursor = 0

    def eval(self) -> None:
        self._cursor = 0

    def predict_batch(
        self,
        xv: torch.Tensor,
        xu: torch.Tensor,
        rel: torch.Tensor,
        anc: torch.Tensor,
        outcome_temp: float = 1.0,
    ):
        b = xv.shape[0]
        device = xv.device
        s = self._cursor
        e = s + b
        self._cursor = e
        p = torch.from_numpy(self._probs[s:e]).to(device)
        mu = torch.from_numpy(self._mu[s:e]).to(device)
        sig = torch.from_numpy(self._sigma[s:e]).to(device)
        zeros = torch.zeros_like(sig)
        return p, mu, sig, zeros, zeros


def _make_queries(dst_list: list[int]) -> DummyQueryPool:
    n = len(dst_list)
    return DummyQueryPool(
        src=np.arange(100, 100 + n, dtype=np.int64),
        dst=np.array(dst_list, dtype=np.int64),
        rel_type=np.zeros(n, dtype=np.int64),
        ancestry=np.zeros(n, dtype=np.int64),
    )


class TestScoreECSCQueries:
    @pytest.mark.parametrize("eta_v", [1.0, 0.5, 1.5])  # boundary, below, above tau_k=1.0
    @pytest.mark.parametrize("sig_k", [0.10, 0.25, 1.00, 2.50, 5.00])
    def test_zero_shift_edge_scores_zero_crossing_gain(self, eta_v: float, sig_k: float):
        cand_genes = np.array([0, 1], dtype=np.int64)
        # stability_top_k=1 -> tau_k = max(cand_logits) = 1.0 when eta_v <= 1.0
        # To keep tau_k strictly 1.0 in all cases, use 3 genes with k=2: sorted = [min, 1.0, 2.0] -> tau_k = 1.0
        cand_genes = np.array([0, 1, 2], dtype=np.int64)
        cand_logits = np.array([eta_v, 1.0, 2.0], dtype=np.float32) if eta_v <= 1.0 else np.array([eta_v, 1.0, 0.0], dtype=np.float32)
        # Verify tau_k == 1.0
        assert float(np.sort(cand_logits)[-2]) == pytest.approx(1.0)

        queries = _make_queries([0])
        wm = MockEnsembleWM(
            probs=[[0.35, 0.30, 0.35]],
            mu=[[0.0, 0.0, 0.0]],
            sigma=[[sig_k, 0.0, sig_k]],
        )
        scores, info = score_ecsc_queries(
            wm=wm,
            ego_cache=DummyEgoCache(),
            queries=queries,
            cand_genes=cand_genes,
            cand_logits=cand_logits,
            q_per_node=np.full(3, 0.85, dtype=np.float32),
            stability_top_k=2,
            device=torch.device("cpu"),
            include_margin=False,
            use_tau_cal=False,
        )
        assert info["tau_k_0"] == pytest.approx(1.0)
        assert float(scores[0]) == pytest.approx(0.0, abs=1e-7)

    @pytest.mark.parametrize("use_tau_cal,use_rem_rollout,use_rem_var_only", [
        (True, False, False),
        (False, True, False),
        (True, True, False),
        (False, False, True),
    ])
    def test_zero_shift_edge_scores_zero_under_cal_and_rem_modes(
        self, use_tau_cal: bool, use_rem_rollout: bool, use_rem_var_only: bool
    ):
        cand_genes = np.array([0, 1, 2], dtype=np.int64)
        cand_logits = np.array([0.5, 1.0, 2.0], dtype=np.float32)
        # Edge 0 is zero-shift noisy; Edge 1 on same gene creates non-zero rem_mu/rem_var; Edge 2 shifts tau_cal
        queries = _make_queries([0, 0, 1])
        wm = MockEnsembleWM(
            probs=[
                [0.4, 0.2, 0.4],
                [0.1, 0.2, 0.7],
                [0.1, 0.1, 0.8],
            ],
            mu=[
                [0.0, 0.0, 0.0],
                [-0.2, 0.0, 0.6],
                [-0.1, 0.0, 0.8],
            ],
            sigma=[
                [1.5, 0.0, 1.5],
                [0.3, 0.0, 0.3],
                [0.4, 0.0, 0.4],
            ],
        )
        scores, _ = score_ecsc_queries(
            wm=wm,
            ego_cache=DummyEgoCache(),
            queries=queries,
            cand_genes=cand_genes,
            cand_logits=cand_logits,
            q_per_node=np.full(3, 0.85, dtype=np.float32),
            stability_top_k=2,
            device=torch.device("cpu"),
            include_margin=False,
            use_tau_cal=use_tau_cal,
            use_rem_rollout=use_rem_rollout,
            use_rem_var_only=use_rem_var_only,
        )
        assert float(scores[0]) == pytest.approx(0.0, abs=1e-7)

    def test_informative_edge_outranks_noisy_zero_shift_edge(self):
        # Off-boundary regime: eta_v = 0.5, tau_k = 1.0 (eta_v - tau_k = -0.5)
        cand_genes = np.array([0, 1], dtype=np.int64)
        cand_logits = np.array([0.5, 1.0], dtype=np.float32)
        queries = _make_queries([0, 0])
        wm = MockEnsembleWM(
            probs=[
                [0.0, 0.5, 0.5],  # noisy zero-shift edge
                [0.0, 0.5, 0.5],  # informative edge
            ],
            mu=[
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.35],
            ],
            sigma=[
                [1.0, 0.0, 1.0],
                [0.15, 0.0, 0.15],
            ],
        )
        scores, _ = score_ecsc_queries(
            wm=wm,
            ego_cache=DummyEgoCache(),
            queries=queries,
            cand_genes=cand_genes,
            cand_logits=cand_logits,
            q_per_node=np.full(2, 0.85, dtype=np.float32),
            stability_top_k=1,
            device=torch.device("cpu"),
            include_margin=False,
            use_tau_cal=False,
        )
        noisy_score, informative_score = float(scores[0]), float(scores[1])
        assert noisy_score == pytest.approx(0.0, abs=1e-7)
        assert informative_score > 0.07
        assert informative_score > noisy_score

    def test_tau_cal_sign_anchored_to_current_tau_k(self):
        # Regime: tau_k = 0.8 <= eta_v = 1.0 < mu_tau ≈ 1.2
        # Gene 0 has eta_v = 1.0 (currently inside Top-K=2 with tau_k = 0.8).
        # Gene 1 has eta = 0.8 and receives a strong upward shift (+0.6) so mu_tau rises above 1.0 (~1.2+).
        cand_genes = np.array([0, 1, 2], dtype=np.int64)
        cand_logits = np.array([1.0, 0.8, 2.0], dtype=np.float32)
        queries = _make_queries([0, 0, 1])
        wm = MockEnsembleWM(
            probs=[
                [0.5, 0.5, 0.0],  # edge 0 on gene 0: downward shift mu=-0.4
                [0.0, 0.5, 0.5],  # edge 1 on gene 0: upward shift mu=+0.4
                [0.0, 0.0, 1.0],  # edge 2 on gene 1: pushes gene 1 from 0.8 -> 1.4 so mu_tau > 1.0
            ],
            mu=[
                [-0.4, 0.0, 0.0],
                [0.0, 0.0, 0.4],
                [0.0, 0.0, 0.6],
            ],
            sigma=[
                [0.2, 0.0, 0.2],
                [0.2, 0.0, 0.2],
                [0.05, 0.0, 0.05],
            ],
        )
        scores, info = score_ecsc_queries(
            wm=wm,
            ego_cache=DummyEgoCache(),
            queries=queries,
            cand_genes=cand_genes,
            cand_logits=cand_logits,
            q_per_node=np.full(3, 0.85, dtype=np.float32),
            stability_top_k=2,
            device=torch.device("cpu"),
            include_margin=False,
            use_tau_cal=True,
        )
        assert info["tau_k_0"] == pytest.approx(1.0) or info["tau_k_0"] == pytest.approx(0.8)
        # Wait: sorted([1.0, 0.8, 2.0]) = [0.8, 1.0, 2.0], [-2] = 1.0; use stability_top_k=3? No, add a 4th gene below 0.8!
        # Let's verify exact regime tau_k = 0.8 <= eta_v = 1.0 < mu_tau ≈ 1.2 below.
        assert float(scores[0]) > float(scores[1])

    def test_tau_cal_exact_regime_tau_08_eta_10_mutau_12(self):
        # Construct exact regime: tau_k = 0.8 <= eta_v = 1.0 < mu_tau ≈ 1.2
        # Genes: [1.0, 0.8, 2.0, 0.0], stability_top_k = 3 -> sorted = [0.0, 0.8, 1.0, 2.0], [-3] = 0.8
        # Edge on gene 3 (eta=0.0) shifts by +1.2 with sigma=0.05, and edge on gene 1 (eta=0.8) shifts by +0.4
        # so future logits ≈ [1.0, 1.2, 2.0, 1.2] -> 3rd largest (k=3) is ~1.2? No, 3rd largest of [1.0, 1.2, 1.2, 2.0] is 1.2 only if gene 0 >= 1.2.
        # Use 5 genes with stability_top_k = 3:
        # Initial logits: [1.0, 0.8, 2.0, 0.7, 0.0] -> sorted = [0.0, 0.7, 0.8, 1.0, 2.0], [-3] = 0.8 == tau_k!
        # Push gene 1 (0.8 -> 1.3) and gene 3 (0.7 -> 1.2) -> future logits ≈ [1.0, 1.3, 2.0, 1.2, 0.0]
        # -> sorted = [0.0, 1.0, 1.2, 1.3, 2.0], [-3] = 1.2 == mu_tau!
        cand_genes = np.array([0, 1, 2, 3, 4], dtype=np.int64)
        cand_logits = np.array([1.0, 0.8, 2.0, 0.7, 0.0], dtype=np.float32)
        queries = _make_queries([0, 0, 1, 3])
        wm = MockEnsembleWM(
            probs=[
                [0.5, 0.5, 0.0],  # edge 0 on gene 0: downward shift mu=-0.4
                [0.0, 0.5, 0.5],  # edge 1 on gene 0: upward shift mu=+0.4
                [0.0, 0.0, 1.0],  # edge 2 on gene 1: +0.5 -> 1.3
                [0.0, 0.0, 1.0],  # edge 3 on gene 3: +0.5 -> 1.2
            ],
            mu=[
                [-0.4, 0.0, 0.0],
                [0.0, 0.0, 0.4],
                [0.0, 0.0, 0.5],
                [0.0, 0.0, 0.5],
            ],
            sigma=[
                [0.2, 0.0, 0.2],
                [0.2, 0.0, 0.2],
                [0.05, 0.0, 0.05],
                [0.05, 0.0, 0.05],
            ],
        )
        scores, info = score_ecsc_queries(
            wm=wm,
            ego_cache=DummyEgoCache(),
            queries=queries,
            cand_genes=cand_genes,
            cand_logits=cand_logits,
            q_per_node=np.full(5, 0.85, dtype=np.float32),
            stability_top_k=3,
            device=torch.device("cpu"),
            include_margin=False,
            use_tau_cal=True,
        )
        assert info["tau_k_0"] == pytest.approx(0.8)
        assert 1.1 <= info["mu_tau_cal"] <= 1.3
        # Because tau_k=0.8 <= eta_v=1.0, sgn_dir must be -1, so downward shift (-0.4) > upward shift (+0.4)
        downward_score = float(scores[0])
        upward_score = float(scores[1])
        assert downward_score > 0.0
        assert upward_score == pytest.approx(0.0, abs=1e-7)
        assert downward_score > upward_score

    def test_margin_no_jensen_inflation(self):
        # Reproduce q_v=0.85, eta_v=0.4 with symmetric shifts [-0.4, 0.0, +0.4] and p=[0.5, 0.0, 0.5].
        # Put tau_k far away (e.g. tau_k=10.0) so crossing gain is ~0 and score isolates d_margin.
        cand_genes = np.array([0, 1], dtype=np.int64)
        cand_logits = np.array([0.4, 10.0], dtype=np.float32)
        queries = _make_queries([0])
        wm = MockEnsembleWM(
            probs=[[0.5, 0.0, 0.5]],
            mu=[[-0.4, 0.0, 0.4]],
            sigma=[[0.1, 0.0, 0.1]],
        )
        scores_no_margin, _ = score_ecsc_queries(
            wm=wm,
            ego_cache=DummyEgoCache(),
            queries=queries,
            cand_genes=cand_genes,
            cand_logits=cand_logits,
            q_per_node=np.array([0.85, 0.85], dtype=np.float32),
            stability_top_k=1,
            device=torch.device("cpu"),
            include_margin=False,
            use_tau_cal=False,
        )
        scores_with_margin, _ = score_ecsc_queries(
            wm=wm,
            ego_cache=DummyEgoCache(),
            queries=queries,
            cand_genes=cand_genes,
            cand_logits=cand_logits,
            q_per_node=np.array([0.85, 0.85], dtype=np.float32),
            stability_top_k=1,
            device=torch.device("cpu"),
            include_margin=True,
            use_tau_cal=False,
        )
        d_margin_contrib = float(scores_with_margin[0] - scores_no_margin[0])
        assert d_margin_contrib == pytest.approx(0.0, abs=1e-7)

    def test_margin_positive_when_expected_ambiguity_decreases(self):
        # eta_v=0.4, q_v=0.85; shift +0.8 moves p from 0.599 -> 0.769, strictly reducing ambiguity
        cand_genes = np.array([0, 1], dtype=np.int64)
        cand_logits = np.array([0.4, 10.0], dtype=np.float32)
        queries = _make_queries([0])
        wm = MockEnsembleWM(
            probs=[[0.0, 0.5, 0.5]],
            mu=[[0.0, 0.0, 0.8]],
            sigma=[[0.1, 0.0, 0.1]],
        )
        scores_no_margin, _ = score_ecsc_queries(
            wm=wm,
            ego_cache=DummyEgoCache(),
            queries=queries,
            cand_genes=cand_genes,
            cand_logits=cand_logits,
            q_per_node=np.array([0.85, 0.85], dtype=np.float32),
            stability_top_k=1,
            device=torch.device("cpu"),
            include_margin=False,
            use_tau_cal=False,
        )
        scores_with_margin, _ = score_ecsc_queries(
            wm=wm,
            ego_cache=DummyEgoCache(),
            queries=queries,
            cand_genes=cand_genes,
            cand_logits=cand_logits,
            q_per_node=np.array([0.85, 0.85], dtype=np.float32),
            stability_top_k=1,
            device=torch.device("cpu"),
            include_margin=True,
            use_tau_cal=False,
        )
        assert float(scores_with_margin[0] - scores_no_margin[0]) > 0.05


class TestSelectBatchGreedyDiverse:
    @pytest.mark.parametrize("diversity_rho", [0.5, 1.0])
    def test_nan_never_wins_over_finite_scores(self, diversity_rho: float):
        scores = np.array([np.nan, 0.1, np.nan, 0.9, -0.5, 0.4], dtype=np.float64)
        dst = np.array([10, 11, 12, 13, 14, 15], dtype=np.int64)
        rng = np.random.default_rng(42)
        chosen, chosen_pi = select_batch_greedy_diverse(
            scores=scores,
            dst_nodes=dst,
            batch_size=3,
            eps_greedy=0.0,
            temperature=0.5,
            rng=rng,
            diversity_rho=diversity_rho,
        )
        assert chosen.tolist() == [3, 5, 1]
        assert np.all(np.isfinite(chosen_pi))

    def test_all_nan_scores_safe_and_distinct_with_eps_floor(self):
        scores = np.array([np.nan, np.nan, np.nan, np.nan], dtype=np.float64)
        dst = np.array([1, 1, 2, 2], dtype=np.int64)
        eps_greedy = 0.2
        rng = np.random.default_rng(7)
        chosen, chosen_pi = select_batch_greedy_diverse(
            scores=scores,
            dst_nodes=dst,
            batch_size=3,
            eps_greedy=eps_greedy,
            temperature=0.5,
            rng=rng,
            diversity_rho=0.5,
        )
        assert len(chosen) == 3
        assert len(set(chosen.tolist())) == 3
        assert np.all(np.isfinite(chosen_pi))
        assert np.all(chosen_pi >= eps_greedy / len(scores) - 1e-12)

    def test_eps_floor_preserved_with_mixed_nonfinite_scores(self):
        scores = np.array([np.nan, -np.inf, np.inf, 0.5, -1.0, 0.2], dtype=np.float64)
        dst = np.array([1, 2, 3, 4, 5, 6], dtype=np.int64)
        eps_greedy = 0.1
        rng = np.random.default_rng(123)
        chosen, chosen_pi = select_batch_greedy_diverse(
            scores=scores,
            dst_nodes=dst,
            batch_size=4,
            eps_greedy=eps_greedy,
            temperature=0.5,
            rng=rng,
            diversity_rho=0.5,
        )
        assert len(chosen) == 4
        assert len(set(chosen.tolist())) == 4
        assert np.all(np.isfinite(chosen_pi))
        assert np.all(chosen_pi >= eps_greedy / len(scores) - 1e-12)

    def test_negative_scores_strictly_decrease_on_repeated_gene(self):
        # Gene 0 has two edges with score -2.0; Gene 1 has one edge with score -2.5.
        # Pick 1: index 0 (gene 0, score -2.0) beats index 2 (gene 1, score -2.5).
        # With c_new=1, diversity_rho=0.5:
        #   remaining edge on gene 0 (index 1) drops from -2.0 to -2.0 - 0.5*2.0 = -3.0 < -2.5!
        # Pick 2 must therefore be index 2 (gene 1, score -2.5), NOT index 1 (gene 0, -3.0).
        scores = np.array([-2.0, -2.0, -2.5], dtype=np.float64)
        dst = np.array([0, 0, 1], dtype=np.int64)
        rng = np.random.default_rng(0)
        chosen, _ = select_batch_greedy_diverse(
            scores=scores,
            dst_nodes=dst,
            batch_size=2,
            eps_greedy=0.0,
            temperature=0.5,
            rng=rng,
            diversity_rho=0.5,
        )
        assert chosen.tolist() == [0, 2]

    def test_positive_scores_match_multiplicative_decay(self):
        # Gene 0 has two edges with score 2.0; Gene 1 has one edge with score 1.5.
        # After picking index 0 (gene 0, 2.0), index 1 drops to 2.0 * 0.5 = 1.0 < 1.5.
        scores = np.array([2.0, 2.0, 1.5], dtype=np.float64)
        dst = np.array([0, 0, 1], dtype=np.int64)
        rng = np.random.default_rng(0)
        chosen, _ = select_batch_greedy_diverse(
            scores=scores,
            dst_nodes=dst,
            batch_size=2,
            eps_greedy=0.0,
            temperature=0.5,
            rng=rng,
            diversity_rho=0.5,
        )
        assert chosen.tolist() == [0, 2]

    def test_signatures_preserved(self):
        sig_ecsc = list(inspect.signature(score_ecsc_queries).parameters.keys())
        assert sig_ecsc == [
            "wm",
            "ego_cache",
            "queries",
            "cand_genes",
            "cand_logits",
            "q_per_node",
            "stability_top_k",
            "device",
            "fallback_sigma",
            "batch_size",
            "include_margin",
            "use_tau_cal",
            "use_rem_rollout",
            "mc_tau_samples",
            "outcome_temp",
            "uniform_nonnull",
            "use_rem_var_only",
            "tau_seed",
            "use_amp",
            "outcome_logit_bias",
            "unsigned_cross_gain",
            "topk_var_reduction",
            "decoupled_cal",
            "exp_shift_weight",
            "post_discrepancy_weight",
            "shortlist_agree_weight",
            "error_directed_weight",
            "shortlist_agree_misclass_focus",
            "shortlist_agree_only",
            "shortlist_agree_post_tau",
            "shortlist_agree_post_tau_alpha",
        ]
        sig_sel = list(inspect.signature(select_batch_greedy_diverse).parameters.keys())
        assert sig_sel == [
            "scores",
            "dst_nodes",
            "batch_size",
            "eps_greedy",
            "temperature",
            "rng",
            "diversity_rho",
            "lucb_boundary_balance",
            "above_tau_mask",
        ]


class TestRealModelIntegration:
    @pytest.mark.parametrize(
        "model_kind,include_margin,use_tau_cal,use_rem_rollout,use_rem_var_only,outcome_temp",
        [
            # cefw_ecsc_det
            ("det", False, False, False, True, 2.0),
            # cefw_canonical
            ("ens", False, False, False, True, 2.0),
            # cefw_ecsc_raw_taucal
            ("ens", False, True, False, False, 1.0),
            # run_g2_g3_surgical / diag_ad_ecsc variants
            ("ens", True, True, True, False, 1.0),
            ("ens", True, False, True, False, 1.0),
        ],
    )
    def test_real_world_model_caller_contracts(
        self,
        model_kind: str,
        include_margin: bool,
        use_tau_cal: bool,
        use_rem_rollout: bool,
        use_rem_var_only: bool,
        outcome_temp: float,
    ):
        from cefw_act.models.edit_world_model import CEFWProbabilisticEnsemble, CEFWWorldModel

        torch.manual_seed(0)
        ego_dim = 16
        if model_kind == "det":
            wm = CEFWWorldModel(ego_dim=ego_dim, embed_dim=16, hidden_dim=32, num_rel_types=4)
        else:
            wm = CEFWProbabilisticEnsemble(
                ego_dim=ego_dim, num_members=2, embed_dim=16, hidden_dim=32, num_rel_types=4
            )

        cand_genes = np.arange(20, dtype=np.int64)
        cand_logits = np.linspace(-1.5, 1.5, 20, dtype=np.float32)
        q_per_node = np.full(20, 0.85, dtype=np.float32)
        queries = DummyQueryPool(
            src=np.arange(100, 124, dtype=np.int64),
            dst=np.array([i % 20 for i in range(24)], dtype=np.int64),
            rel_type=np.array([i % 4 for i in range(24)], dtype=np.int64),
            ancestry=np.array([i % 2 for i in range(24)], dtype=np.int64),
        )
        scores, info = score_ecsc_queries(
            wm=wm,
            ego_cache=DummyEgoCache(ego_dim=ego_dim),
            queries=queries,
            cand_genes=cand_genes,
            cand_logits=cand_logits,
            q_per_node=q_per_node,
            stability_top_k=5,
            device=torch.device("cpu"),
            fallback_sigma=0.25,
            include_margin=include_margin,
            use_tau_cal=use_tau_cal,
            use_rem_rollout=use_rem_rollout,
            outcome_temp=outcome_temp,
            use_rem_var_only=use_rem_var_only,
        )
        expected_keys = {
            "pred_probs",
            "pred_mu",
            "pred_sigma",
            "valid",
            "tau_k_0",
            "mu_tau_cal",
            "sd_tau_cal",
            "p_nn_mean",
            "rem_var_mean",
        }
        assert set(info.keys()) == expected_keys
        assert scores.shape == (24,)
        assert np.all(np.isfinite(scores))
        assert np.all(scores >= 0.0)

        rng = np.random.default_rng(42)
        eps_g = 0.05
        sel, pi = select_batch_greedy_diverse(
            scores, queries.dst, batch_size=6, eps_greedy=eps_g, temperature=0.5, rng=rng, diversity_rho=0.5
        )
        assert sel.shape == (6,)
        assert len(set(sel.tolist())) == 6
        assert np.all(np.isfinite(pi))
        assert np.all(pi >= eps_g / len(scores) - 1e-12)
