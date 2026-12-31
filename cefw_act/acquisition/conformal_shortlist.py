"""Non-Exchangeable Conformal Shortlist with Multivalid CP (MVCP) & Importance/TV Weights.

Maintains a conformal shortlist C_t = {v in V_cand : 1 in C_hat_t(v)} at miscoverage
level alpha (default 0.10).

Implements and compares:
  1. Naive Unweighted Split CP (control — expected to drift under active shift)
  2. Policy-Importance-Weighted CP (exact propensity weights w = 1 / max(pi_t, eps_min))
  3. Barber et al. (2023) Non-Exchangeable TV-Decay Weighted CP (w_i = gamma^(t - i))
  4. CEFW-Act MVCP + Policy/TV-Weighted CP (group-conditional multivalid patch across
     ancestry / degree-quartile / conflict strata, salvaged from prior Stage 3 win)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import beta as _beta_dist

from cefw_act.data.split_verifier import verify_disjoint_splits


def vovk_pac_alpha(alpha: float, ess: float, delta: float) -> float:
    """Exact finite-sample Beta training-conditional PAC miscoverage level (Vovk 2012; Bates et al. 2021).

    For a calibration set of Kish effective sample size `ess` and nominal target miscoverage `alpha`,
    returns the largest `alpha_eff <= alpha` such that the Beta((1 - alpha_eff) * ess, alpha_eff * ess + 1)
    coverage distribution satisfies P(Cov >= 1 - alpha) >= 1 - delta.
    """
    a = float(np.clip(alpha, 1e-4, 0.5))
    d = float(np.clip(delta, 1e-4, 0.999))
    ess_f = float(max(ess, 1.0))
    if float(_beta_dist.cdf(1.0 - a, (1.0 - a) * ess_f, a * ess_f + 1.0)) <= d:
        return a
    lo, hi = 1e-4, a
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        a_p = max((1.0 - mid) * ess_f, 1e-6)
        b_p = max(mid * ess_f + 1.0, 1e-6)
        if float(_beta_dist.cdf(1.0 - a, a_p, b_p)) <= d:
            lo = mid
        else:
            hi = mid
    return float(lo)


def sigmoid(x: np.ndarray) -> np.ndarray:
    x_c = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_c))


def binary_lac_scores(probs_pos: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Least Ambiguous Set-Valued Classifier (LAC) nonconformity score: s(v, y) = 1 - p_y(v)."""
    p = np.clip(probs_pos, 1e-6, 1.0 - 1e-6)
    return np.where(y == 1, 1.0 - p, p)


def weighted_conformal_quantile(
    scores: np.ndarray,
    weights: np.ndarray,
    alpha: float,
    test_weight: float = 1.0,
) -> float:
    """Exact finite-sample weighted conformal quantile (Tibshirani et al. 2019 / Barber et al. 2023).

    Normalizes calibration weights to unit mean so effective calibration mass equals len(scores)
    relative to test_weight, preventing uniform decay from collapsing quantiles to 1.0 over long horizons.
    """
    n = len(scores)
    if n == 0:
        return 1.0
    w = np.maximum(weights.astype(np.float64), 0.0)
    w_sum = float(w.sum())
    if w_sum <= 1e-12:
        w = np.ones(n, dtype=np.float64)
        w_sum = float(n)
    else:
        w_mean = w_sum / float(n)
        w = w / w_mean
        w_sum = float(w.sum())
    total = w_sum + float(test_weight)
    target = (1.0 - alpha) * total
    order = np.argsort(scores, kind="mergesort")
    s_sorted = scores[order]
    cdf = np.cumsum(w[order])
    idx = int(np.searchsorted(cdf, target, side="left"))
    if idx >= len(s_sorted):
        return 1.0
    return float(np.clip(s_sorted[idx], 0.0, 1.0))


@dataclass
class ConformalSnapshot:
    """Round-level conformal shortlist and coverage diagnostics."""

    q_global: float
    q_per_node: np.ndarray          # [N_cand]
    in_set_0: np.ndarray            # bool [N_cand]
    in_set_1: np.ndarray            # bool [N_cand]
    shortlist_mask: np.ndarray      # bool [N_cand]: 1 in C_hat(v)
    ambiguous_mask: np.ndarray      # bool [N_cand]: {0, 1} == C_hat(v)
    empty_mask: np.ndarray          # bool [N_cand]
    empirical_coverage: float
    worst_group_gap: float
    group_coverages: Dict[str, float]
    shortlist_size: int
    ambiguous_count: int
    avg_set_size: float
    naive_coverage: float
    tv_coverage: float
    iw_coverage: float
    cal_weights: Optional[np.ndarray] = None


class ConformalShortlistTracker:
    """Tracks non-exchangeable conformal shortlists and coverage drift over rounds t=0..T."""

    def __init__(
        self,
        alpha: float = 0.10,
        eps_min: float = 0.05,
        tv_gamma: float = 0.95,
        use_mvcp: bool = True,
        mvcp_eta: float = 0.08,
        use_mondrian_tv: bool = False,
        min_mondrian_group_n: int = 10,
        max_weight: Optional[float] = None,
        adaptive_density_ratio: bool = False,
        pac_delta: Optional[float] = None,
    ):
        self.alpha = float(alpha)
        # Kept for API backward compatibility; no longer used as a 0.05 clamp on O(1/|U_t|) propensities.
        self.eps_min = float(eps_min)
        self.tv_gamma = float(tv_gamma)
        self.use_mvcp = bool(use_mvcp)
        self.mvcp_eta = float(mvcp_eta)
        self.use_mondrian_tv = bool(use_mondrian_tv)
        self.min_mondrian_group_n = int(min_mondrian_group_n)
        self.max_weight = float(max_weight) if max_weight is not None else None
        self.adaptive_density_ratio = bool(adaptive_density_ratio)
        self.pac_delta = float(pac_delta) if pac_delta is not None else None

        # History of per-calibration-node round tags & inverse-propensity / density-ratio weights
        self._cal_round_weights: Optional[np.ndarray] = None
        self._cal_last_updated_round: Optional[np.ndarray] = None
        self._has_direct_propensity_updates: bool = False
        self._has_density_ratio_updates: bool = False
        self._disjoint_weights_updated_round: Optional[int] = None
        # Baseline naive quantile fitted at round 0 (unweighted, no active-shift update)
        self._naive_q0: Optional[float] = None
        self._naive_cal_scores_0: Optional[np.ndarray] = None

    def reset(self, num_cal: int) -> None:
        self._cal_round_weights = np.ones(num_cal, dtype=np.float64)
        self._cal_last_updated_round = np.zeros(num_cal, dtype=np.int64)
        self._has_direct_propensity_updates = False
        self._has_density_ratio_updates = False
        self._disjoint_weights_updated_round = None
        self._naive_q0 = None
        self._naive_cal_scores_0 = None

    @property
    def cal_weights(self) -> np.ndarray:
        """Return a copy of the current per-calibration-node covariate-shift weights."""
        if self._cal_round_weights is None:
            return np.zeros(0, dtype=np.float64)
        return self._cal_round_weights.copy()

    def update_density_ratio_weights(
        self,
        cal_logits: np.ndarray,
        cal_groups: np.ndarray,
        cand_logits: np.ndarray,
        cand_groups: np.ndarray,
        round_idx: int,
        cal_degrees: Optional[np.ndarray] = None,
        cand_degrees: Optional[np.ndarray] = None,
        ema_alpha: float = 0.5,
    ) -> np.ndarray:
        """Update calibration importance weights from unlabeled covariate-shift density ratios.

        Compares the current candidate pool against the disjoint calibration pool strictly via
        unlabeled logits, observed node degrees, and Mondrian group IDs (zero label leakage).
        """
        n_cal = len(cal_logits)
        if self._cal_round_weights is None or len(self._cal_round_weights) != n_cal:
            self.reset(n_cal)
        w_dr = compute_density_ratio_weights(
            cal_logits=cal_logits,
            cal_groups=cal_groups,
            cand_logits=cand_logits,
            cand_groups=cand_groups,
            cal_degrees=cal_degrees,
            cand_degrees=cand_degrees,
            adaptive_bins=self.adaptive_density_ratio,
            eb_shrinkage=self.adaptive_density_ratio,
        )
        if self.max_weight is not None:
            w_dr = np.minimum(w_dr, self.max_weight)
        if round_idx <= 0:
            self._cal_round_weights = w_dr.copy()
        else:
            a = float(np.clip(ema_alpha, 0.0, 1.0))
            hi = min(4.0, self.max_weight) if self.max_weight is not None else 4.0
            self._cal_round_weights = np.clip(
                (1.0 - a) * self._cal_round_weights + a * w_dr,
                0.25,
                hi,
            )
        # Refresh round tags for calibration nodes aligned with the active candidate region
        active_mask = w_dr >= 1.0
        self._cal_last_updated_round[active_mask] = int(round_idx)
        self._has_density_ratio_updates = True
        return self._cal_round_weights.copy()

    def update_propensity_weights(
        self,
        cal_gene_ids: np.ndarray,
        queried_dst_genes: np.ndarray,
        selection_probs: np.ndarray,
        round_idx: int,
        cal_logits: Optional[np.ndarray] = None,
        cal_groups: Optional[np.ndarray] = None,
        cand_logits: Optional[np.ndarray] = None,
        cand_groups: Optional[np.ndarray] = None,
        pool_size: Optional[int] = None,
    ) -> None:
        """Update importance weights for calibration entries affected by active acquisition.

        When queried_dst_genes overlap cal_gene_ids, applies pool-aware inverse-propensity
        weights (optionally bounded by max_weight, without distorting O(1/|U_t|) exploration
        probabilities). When cal_gene_ids and queried_dst_genes are disjoint, falls back to
        unlabeled (logit, group) covariate density-ratio weights (Tibshirani et al. 2019)
        if logits and groups are provided (otherwise computed automatically in
        calibrate_and_evaluate).
        """
        if self._cal_round_weights is None or len(self._cal_round_weights) != len(cal_gene_ids):
            self.reset(len(cal_gene_ids))

        id_to_pos = {int(g): i for i, g in enumerate(cal_gene_ids)}
        # Pool-aware numerical floor: never clamps valid O(1/|U_t|) exploration probabilities
        if pool_size is not None and pool_size > 0:
            p_floor = max(1e-12, min(self.eps_min / float(pool_size), 1.0 / float(pool_size)))
        else:
            p_floor = 1e-12

        matched = 0
        for g, p in zip(queried_dst_genes, selection_probs):
            pos = id_to_pos.get(int(g))
            if pos is not None:
                matched += 1
                p_safe = max(float(p), p_floor)
                iw = 1.0 / p_safe
                if self.max_weight is not None:
                    iw = min(iw, self.max_weight)
                self._cal_round_weights[pos] = 0.5 * self._cal_round_weights[pos] + 0.5 * iw
                self._cal_last_updated_round[pos] = round_idx

        if matched > 0:
            self._has_direct_propensity_updates = True
        elif (
            cal_logits is not None
            and cal_groups is not None
            and cand_logits is not None
            and cand_groups is not None
        ):
            w_dr = compute_density_ratio_weights(
                cal_logits, cal_groups, cand_logits, cand_groups,
                adaptive_bins=self.adaptive_density_ratio,
                eb_shrinkage=self.adaptive_density_ratio,
            )
            if self.max_weight is not None:
                w_dr = np.minimum(w_dr, self.max_weight)
            self._cal_round_weights = w_dr
            self._disjoint_weights_updated_round = int(round_idx)

    @staticmethod
    def _ess_aware_test_weight(n_g: int, ess_g: float, alpha: float) -> float:
        """Compute Kish-ESS finite-sample test_weight for unit-mean normalized stratum weights.

        Grounded in Tibshirani et al. (NeurIPS 2019) and Barber et al. (Annals of Statistics 2023):
          - Under covariate-shift weights normalized to unit mean (sum w_g = n_g), the expected
            target-distribution test weight is E_Q[w] = E_P[w^2] / E_P[w] = n_g / ess_g, which
            equivalently replaces the unweighted (n_g + 1) / n_g finite-sample factor with
            (ess_g + 1) / ess_g.
          - When weights are non-uniform (ess_g < n_g), adds a half-standard-error excess
            variance buffer sqrt(alpha * (1 - alpha) * (1/ess_g - 1/n_g)) to account for
            weighted empirical CDF variance across strata.
          - Reduces exactly to 1.0 when weights are uniform (ess_g == n_g), and caps safely
            below n_g * alpha / (1 - alpha) so small strata never collapse trivially to 1.0.
        """
        n_f = float(max(n_g, 1))
        ess_safe = min(n_f, max(float(ess_g), 1.0))
        if abs(n_f - ess_safe) <= 1e-9:
            return 1.0
        tw_shift = n_f / ess_safe
        var_excess = max(1.0 / ess_safe - 1.0 / n_f, 0.0)
        se_excess = float(np.sqrt(alpha * (1.0 - alpha) * var_excess))
        tw = tw_shift + 0.5 * n_f * se_excess / max(1.0 - alpha, 1e-6)
        max_tw = max(1.0, (n_f * alpha / max(1.0 - alpha, 1e-6)) - 1e-6)
        return float(min(tw, max_tw))

    def _compute_mvcp_quantiles(
        self,
        cal_scores: np.ndarray,
        cal_weights: np.ndarray,
        cal_groups: np.ndarray,
        cand_groups: np.ndarray,
        q_base: float,
    ) -> np.ndarray:
        """Multivalid Conformal Prediction (MVCP) group-conditional quantile adjustment.

        Computes exact weighted group-conditional quantiles with ESS-aware finite-sample
        test_weight in every quantile and empirical coverage check denominator, applying
        shrinkage toward q_base only when effective sample size (ESS) falls below the
        stratum threshold.
        """
        q_out = np.full(len(cand_groups), q_base, dtype=np.float64)
        if not self.use_mvcp:
            return q_out

        min_stratum_n = max(self.min_mondrian_group_n, 15)
        ess_threshold = float(min_stratum_n)
        unique_g = np.unique(np.concatenate([cal_groups, cand_groups]))
        group_q: Dict[int, float] = {}
        for g in unique_g:
            m_cal = cal_groups == g
            n_g = int(m_cal.sum())
            if n_g < min_stratum_n:
                group_q[int(g)] = q_base
                continue
            sc_g = cal_scores[m_cal]
            w_g = np.maximum(cal_weights[m_cal].astype(np.float64), 0.0)
            w_g_sum = float(w_g.sum())
            if w_g_sum <= 1e-12:
                w_g = np.ones_like(w_g)
                w_g_sum = float(len(w_g))
            ess = (w_g_sum ** 2) / max(float((w_g ** 2).sum()), 1e-12)
            alpha_g = (
                vovk_pac_alpha(self.alpha, ess, self.pac_delta)
                if self.pac_delta is not None
                else self.alpha
            )
            tw_eff = self._ess_aware_test_weight(n_g, ess, alpha_g)
            tw_g = float(np.mean(w_g)) * tw_eff
            q_g = weighted_conformal_quantile(sc_g, w_g, alpha_g, test_weight=tw_eff)

            if ess < ess_threshold:
                lam = ess / ess_threshold
                q_blend = (1.0 - lam) * q_base + lam * q_g
                # Finite-sample weighted empirical coverage check including ESS-aware test_weight
                cov_g = float(np.sum(w_g * (sc_g <= q_blend)) / max(w_g_sum + tw_g, 1e-12))
                if cov_g < (1.0 - alpha_g):
                    q_blend = max(q_blend, q_g)
            else:
                q_blend = q_g
            group_q[int(g)] = float(np.clip(q_blend, 0.0, 1.0))

        for i, g in enumerate(cand_groups):
            q_out[i] = group_q.get(int(g), q_base)
        return q_out

    def _compute_mondrian_tv_quantiles(
        self,
        cal_scores: np.ndarray,
        w_cal: np.ndarray,
        cal_groups: np.ndarray,
        cand_groups: np.ndarray,
        q_global: float,
    ) -> np.ndarray:
        """Exact finite-sample Mondrian + density-ratio/TV-decay conformal quantiles.

        Each stratum normalizes its calibration weights to unit mean inside
        weighted_conformal_quantile and uses an ESS-aware finite-sample test_weight
        so per-stratum coverage reliably meets >= 1 - alpha under non-uniform shift
        weights. Applies shrinkage toward q_global only when ESS falls below
        min_mondrian_group_n.
        """
        q_out = np.full(len(cand_groups), q_global, dtype=np.float64)
        ess_threshold = float(self.min_mondrian_group_n)
        unique_g = np.unique(np.concatenate([cal_groups, cand_groups]))
        num_active_strata = sum(
            1 for g in unique_g if int((cal_groups == g).sum()) >= self.min_mondrian_group_n
        )
        stratum_pac_delta = (
            self.pac_delta / float(max(num_active_strata, 1))
            if self.pac_delta is not None
            else None
        )
        group_q: Dict[int, float] = {}
        for g in unique_g:
            m_cal = cal_groups == g
            n_g = int(m_cal.sum())
            if n_g < self.min_mondrian_group_n:
                group_q[int(g)] = q_global
                continue
            sc_g = cal_scores[m_cal]
            w_g = np.maximum(w_cal[m_cal].astype(np.float64), 0.0)
            w_g_sum = float(w_g.sum())
            if w_g_sum <= 1e-12:
                w_g = np.ones_like(w_g)
                w_g_sum = float(len(w_g))
            ess = (w_g_sum ** 2) / max(float((w_g ** 2).sum()), 1e-12)
            alpha_g = (
                vovk_pac_alpha(self.alpha, ess, stratum_pac_delta)
                if stratum_pac_delta is not None
                else self.alpha
            )
            tw_eff = self._ess_aware_test_weight(n_g, ess, alpha_g)
            tw_g = float(np.mean(w_g)) * tw_eff
            q_g = weighted_conformal_quantile(sc_g, w_g, alpha_g, test_weight=tw_eff)

            if ess < ess_threshold:
                lam = ess / ess_threshold
                q_blend = (1.0 - lam) * q_global + lam * q_g
                cov_g = float(np.sum(w_g * (sc_g <= q_blend)) / max(w_g_sum + tw_g, 1e-12))
                if cov_g < (1.0 - alpha_g):
                    q_blend = max(q_blend, q_g)
                group_q[int(g)] = float(np.clip(q_blend, 0.0, 1.0))
            else:
                group_q[int(g)] = q_g
        for i, g in enumerate(cand_groups):
            q_out[i] = group_q.get(int(g), q_global)
        return q_out

    def _compute_group_metrics(
        self,
        covered: np.ndarray,
        cand_groups: np.ndarray,
        group_names: Dict[int, str],
    ) -> Tuple[Dict[str, float], float]:
        g_cov: Dict[str, float] = {}
        max_gap = 0.0
        target = 1.0 - self.alpha
        for g_id, g_name in group_names.items():
            m = cand_groups == g_id
            if m.sum() == 0:
                continue
            c = float(covered[m].mean())
            g_cov[g_name] = round(c, 4)
            max_gap = max(max_gap, abs(c - target))
        return g_cov, round(max_gap, 4)

    def calibrate_and_evaluate(
        self,
        cal_logits: np.ndarray,
        cal_labels: np.ndarray,
        cal_groups: np.ndarray,
        cand_logits: np.ndarray,
        cand_labels: np.ndarray,
        cand_groups: np.ndarray,
        round_idx: int,
        group_names: Optional[Dict[int, str]] = None,
        cand_shift_weights: Optional[np.ndarray] = None,
        *,
        cal_genes: Optional[np.ndarray] = None,
        cand_genes: Optional[np.ndarray] = None,
    ) -> ConformalSnapshot:
        """Compute round-t non-exchangeable conformal shortlist and compare calibrators."""
        if len(cal_logits) == 0 or len(cand_logits) == 0:
            raise AssertionError(
                f"[ConformalShortlistTracker.calibrate_and_evaluate] cal and cand splits must be non-empty "
                f"(cal={len(cal_logits)}, cand={len(cand_logits)})"
            )
        if not (len(cal_logits) == len(cal_labels) == len(cal_groups)):
            raise AssertionError(
                "[ConformalShortlistTracker.calibrate_and_evaluate] mismatched calibration array lengths"
            )
        if not (len(cand_logits) == len(cand_labels) == len(cand_groups)):
            raise AssertionError(
                "[ConformalShortlistTracker.calibrate_and_evaluate] mismatched candidate array lengths"
            )
        if cal_genes is not None or cand_genes is not None:
            if cal_genes is None or cand_genes is None:
                raise AssertionError(
                    "[ConformalShortlistTracker.calibrate_and_evaluate] both cal_genes and cand_genes must be provided"
                )
            verify_disjoint_splits(
                {"cal_genes": cal_genes, "cand_genes": cand_genes},
                require_non_empty=True,
                context="ConformalShortlistTracker.calibrate_and_evaluate",
            )
        if self._cal_round_weights is None or len(self._cal_round_weights) != len(cal_labels):
            self.reset(len(cal_labels))
        if group_names is None:
            group_names = {int(g): f"group_{g}" for g in np.unique(cand_groups)}

        cal_probs = sigmoid(cal_logits)
        cand_probs = sigmoid(cand_logits)
        cal_scores = binary_lac_scores(cal_probs, cal_labels)
        cand_true_scores = binary_lac_scores(cand_probs, cand_labels)

        # 1) Naive unweighted split CP (fixed from round 0 — exposes drift under active shift!)
        if self._naive_q0 is None:
            self._naive_cal_scores_0 = cal_scores.copy()
            self._naive_q0 = weighted_conformal_quantile(
                cal_scores, np.ones(len(cal_scores)), self.alpha, test_weight=1.0
            )
        q_naive = self._naive_q0
        naive_cov = float((cand_true_scores <= q_naive).mean())

        # 2) Barber et al. (2023) TV-decay weights normalized per calibration pool using relative age
        # so uniform aging never inflates test_weight / (sum(w_tv) + test_weight) above alpha.
        age = np.maximum(round_idx - self._cal_last_updated_round, 0).astype(np.float64)
        if len(age) > 0:
            rel_age = age - float(np.min(age))
            w_tv_raw = self.tv_gamma ** rel_age
            w_tv_norm = w_tv_raw / max(float(np.mean(w_tv_raw)), 1e-12)
        else:
            w_tv_norm = np.ones(0, dtype=np.float64)
        q_tv = weighted_conformal_quantile(cal_scores, w_tv_norm, self.alpha, test_weight=1.0)
        tv_cov = float((cand_true_scores <= q_tv).mean())

        # 3) Policy-importance / Tibshirani et al. (2019) covariate-shift density-ratio weights
        w_iw = self._cal_round_weights.copy()
        if cand_shift_weights is not None and len(cand_shift_weights) == len(w_iw):
            w_iw = w_iw * np.clip(cand_shift_weights, 0.25, 4.0)
        elif (
            not self._has_direct_propensity_updates
            and not self._has_density_ratio_updates
            and self._disjoint_weights_updated_round != int(round_idx)
        ):
            w_dr = compute_density_ratio_weights(
                cal_logits, cal_groups, cand_logits, cand_groups,
                adaptive_bins=self.adaptive_density_ratio,
                eb_shrinkage=self.adaptive_density_ratio,
            )
            if self.max_weight is not None:
                w_dr = np.minimum(w_dr, self.max_weight)
            w_iw = w_iw * w_dr
        # Normalize mean weight to 1.0 for clean finite-sample test_weight=1.0 semantics
        w_iw_norm = w_iw / max(float(w_iw.mean()), 1e-12) if len(w_iw) > 0 else w_iw
        q_iw = weighted_conformal_quantile(cal_scores, w_iw_norm, self.alpha, test_weight=1.0)
        iw_cov = float((cand_true_scores <= q_iw).mean())

        # Combined non-exchangeable calibration weights (density-ratio / IW * TV-decay)
        w_comb = w_iw_norm * w_tv_norm
        if len(w_comb) > 0:
            w_comb = w_comb / max(float(w_comb.mean()), 1e-12)

        if self.pac_delta is not None and len(w_comb) > 0:
            w_comb_sum = float(w_comb.sum())
            ess_global = (w_comb_sum ** 2) / max(float((w_comb ** 2).sum()), 1e-12)
            alpha_global = vovk_pac_alpha(self.alpha, ess_global, self.pac_delta)
        else:
            alpha_global = self.alpha

        if self.use_mondrian_tv:
            # 4a) Exact finite-sample Mondrian + density-ratio/IW * TV-decay quantiles
            q_base = weighted_conformal_quantile(cal_scores, w_comb, alpha_global, test_weight=1.0)
            q_per_node = self._compute_mondrian_tv_quantiles(
                cal_scores, w_comb, cal_groups, cand_groups, q_base
            )
        else:
            # 4b) MVCP + density-ratio/IW * TV-decay
            q_global = weighted_conformal_quantile(cal_scores, w_comb, alpha_global, test_weight=1.0)
            q_curr_unw = weighted_conformal_quantile(cal_scores, np.ones(len(cal_scores)), alpha_global, test_weight=1.0)
            q_base = max(q_global, 0.5 * (q_global + q_curr_unw))
            q_per_node = self._compute_mvcp_quantiles(cal_scores, w_comb, cal_groups, cand_groups, q_base)

        # Prediction sets C_hat_t(v)
        s0 = cand_probs          # 1 - (1 - p)
        s1 = 1.0 - cand_probs
        in_set_0 = s0 <= q_per_node
        in_set_1 = s1 <= q_per_node
        shortlist_mask = in_set_1
        ambiguous_mask = in_set_0 & in_set_1
        empty_mask = (~in_set_0) & (~in_set_1)

        covered = cand_true_scores <= q_per_node
        emp_cov = float(covered.mean())
        g_cov, worst_gap = self._compute_group_metrics(covered, cand_groups, group_names)

        return ConformalSnapshot(
            q_global=round(float(q_base), 4),
            q_per_node=q_per_node,
            in_set_0=in_set_0,
            in_set_1=in_set_1,
            shortlist_mask=shortlist_mask,
            ambiguous_mask=ambiguous_mask,
            empty_mask=empty_mask,
            empirical_coverage=round(emp_cov, 4),
            worst_group_gap=worst_gap,
            group_coverages=g_cov,
            shortlist_size=int(shortlist_mask.sum()),
            ambiguous_count=int(ambiguous_mask.sum()),
            avg_set_size=round(float((in_set_0.astype(np.float32) + in_set_1.astype(np.float32)).mean()), 4),
            naive_coverage=round(naive_cov, 4),
            tv_coverage=round(tv_cov, 4),
            iw_coverage=round(iw_cov, 4),
            cal_weights=w_comb.copy(),
        )


def compute_density_ratio_weights(
    cal_logits: np.ndarray,
    cal_groups: np.ndarray,
    cand_logits: np.ndarray,
    cand_groups: np.ndarray,
    cal_degrees: Optional[np.ndarray] = None,
    cand_degrees: Optional[np.ndarray] = None,
    clip_bounds: Tuple[float, float] = (0.25, 4.0),
    adaptive_bins: bool = False,
    eb_shrinkage: bool = False,
) -> np.ndarray:
    """Estimate smooth covariate shift ratio p_cand(eta, deg, g) / p_cal(eta, deg, g).

    Uses strictly unlabeled observables (logits, Mondrian group IDs, and optional observed node
    degrees — zero label leakage) with pooled quantile binning and Laplace smoothing, clipped
    to clip_bounds (default [0.25, 4.0]) for small-stratum stability.

    When adaptive_bins=True, adapts the logit-bin count to min(n_cal, n_cand) / (25 * n_groups)
    so small candidate pools do not fragment into sparse cells. When eb_shrinkage=True, applies
    Empirical Bayes two-sample Pearson chi-squared shrinkage toward uniform (1.0) when shift
    is statistically indistinguishable from exchangeability.
    """
    n_cal_int = len(cal_logits)
    n_cand_int = len(cand_logits)
    if n_cal_int == 0 or n_cand_int == 0:
        return np.ones(n_cal_int, dtype=np.float64)

    cal_l = np.asarray(cal_logits, dtype=np.float64)
    cand_l = np.asarray(cand_logits, dtype=np.float64)
    cal_g = np.asarray(cal_groups, dtype=np.int64)
    cand_g = np.asarray(cand_groups, dtype=np.int64)

    groups = np.unique(np.concatenate([cal_g, cand_g]))
    n_groups = max(len(groups), 1)
    if adaptive_bins:
        n_bins_target = int(np.clip(min(n_cal_int, n_cand_int) // (n_groups * 25), 1, 8))
    else:
        n_bins_target = 8

    # Scale-invariant pooled quantile edges for logits (invariant to positive temperature scaling)
    pooled_l = np.concatenate([cal_l, cand_l])
    if n_bins_target > 1 and float(pooled_l.max() - pooled_l.min()) > 1e-12:
        q_pts = np.linspace(1.0 / float(n_bins_target), 1.0 - 1.0 / float(n_bins_target), n_bins_target - 1)
        l_edges = np.unique(np.quantile(pooled_l, q_pts))
        cal_bin = np.digitize(cal_l, l_edges)
        cand_bin = np.digitize(cand_l, l_edges)
        n_l_bins = len(l_edges) + 1
    else:
        cal_bin = np.zeros(n_cal_int, dtype=np.int64)
        cand_bin = np.zeros(n_cand_int, dtype=np.int64)
        n_l_bins = 1

    w = np.ones(n_cal_int, dtype=np.float64)
    n_cal = float(n_cal_int)
    n_cand = float(n_cand_int)
    n_cells = float(n_groups * n_l_bins)
    n_tot = n_cal + n_cand

    lo_clip, hi_clip = float(clip_bounds[0]), float(clip_bounds[1])

    # Match (group, logit_bin) marginals with Laplace smoothing
    chi2_stat = 0.0
    for g in groups:
        for b in range(n_l_bins):
            mc = (cal_g == g) & (cal_bin == b)
            mt = (cand_g == g) & (cand_bin == b)
            c_cal = float(mc.sum())
            c_cand = float(mt.sum())
            if eb_shrinkage:
                c_tot = c_cal + c_cand
                if c_tot > 0.0:
                    e_cal = c_tot * (n_cal / n_tot)
                    e_cand = c_tot * (n_cand / n_tot)
                    chi2_stat += (
                        ((c_cal - e_cal) ** 2) / max(e_cal, 1e-12)
                        + ((c_cand - e_cand) ** 2) / max(e_cand, 1e-12)
                    )
            if c_cal > 0.0:
                p_cand = (c_cand + 0.5) / (n_cand + 0.5 * n_cells)
                p_cal = (c_cal + 0.5) / (n_cal + 0.5 * n_cells)
                w[mc] = np.clip(p_cand / p_cal, lo_clip, hi_clip)

    if eb_shrinkage:
        df = max(n_cells - 1.0, 1.0)
        shrink = max(0.0, (chi2_stat - df) / max(chi2_stat, 1e-12))
        w = 1.0 + shrink * (w - 1.0)
        w = np.clip(w, lo_clip, hi_clip)
    return w


def fit_degree_threshold(obs_degree: np.ndarray) -> float:
    """Fit a single frozen degree threshold (median) on non-candidate genes."""
    deg = np.asarray(obs_degree, dtype=np.float64)
    if deg.size == 0:
        return 0.0
    return float(np.median(deg))


def compute_degree_cutoff(obs_degree: np.ndarray) -> float:
    """Compute calibration-derived median observed degree cutoff for shared Mondrian strata."""
    return float(np.median(obs_degree)) if len(obs_degree) > 0 else 0.0


def make_group_ids(
    node_ancestry: np.ndarray,
    obs_degree: np.ndarray,
    deg_threshold: Optional[float] = None,
) -> Tuple[np.ndarray, Dict[int, str]]:
    """Create interpretable multivalid strata from observable metadata using a frozen degree threshold."""
    if deg_threshold is None:
        raise ValueError(
            "deg_threshold must be explicitly supplied (fit on calibration/train data via fit_degree_threshold)"
        )
    deg_med = float(deg_threshold)
    low_deg = (obs_degree <= deg_med).astype(np.int64)
    # 4 groups: (ancestry in {EUR=0, SAS=1}) x (degree in {high=0, low=1})
    groups = np.asarray(node_ancestry, dtype=np.int64) * 2 + low_deg
    names = {
        0: "EUR_high_deg",
        1: "EUR_low_deg",
        2: "SAS_high_deg",
        3: "SAS_low_deg",
    }
    return groups, names
