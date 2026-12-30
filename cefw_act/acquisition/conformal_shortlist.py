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
    """Exact finite-sample weighted conformal quantile (Tibshirani et al. 2019 / Barber et al. 2023)."""
    if len(scores) == 0:
        return 1.0
    w = np.maximum(weights.astype(np.float64), 0.0)
    w_sum = w.sum()
    if w_sum <= 1e-12:
        w = np.ones_like(w)
        w_sum = float(len(w))
    total = w_sum + test_weight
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

        # History of per-calibration-node round tags & inverse-propensity / density-ratio weights
        self._cal_round_weights: Optional[np.ndarray] = None
        self._cal_last_updated_round: Optional[np.ndarray] = None
        self._has_direct_propensity_updates: bool = False
        self._disjoint_weights_updated_round: Optional[int] = None
        # Baseline naive quantile fitted at round 0 (unweighted, no active-shift update)
        self._naive_q0: Optional[float] = None
        self._naive_cal_scores_0: Optional[np.ndarray] = None

    def reset(self, num_cal: int) -> None:
        self._cal_round_weights = np.ones(num_cal, dtype=np.float64)
        self._cal_last_updated_round = np.zeros(num_cal, dtype=np.int64)
        self._has_direct_propensity_updates = False
        self._disjoint_weights_updated_round = None
        self._naive_q0 = None
        self._naive_cal_scores_0 = None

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
            w_dr = compute_density_ratio_weights(cal_logits, cal_groups, cand_logits, cand_groups)
            if self.max_weight is not None:
                w_dr = np.minimum(w_dr, self.max_weight)
            self._cal_round_weights = w_dr
            self._disjoint_weights_updated_round = int(round_idx)

    def _compute_mvcp_quantiles(
        self,
        cal_scores: np.ndarray,
        cal_weights: np.ndarray,
        cal_groups: np.ndarray,
        cand_groups: np.ndarray,
        q_base: float,
    ) -> np.ndarray:
        """Multivalid Conformal Prediction (MVCP) group-conditional quantile adjustment.

        Computes exact weighted group-conditional quantiles with finite-sample test_weight
        in every quantile and empirical coverage check denominator, applying shrinkage toward
        q_base only when effective sample size (ESS) falls below the stratum threshold.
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
            if int(m_cal.sum()) < min_stratum_n:
                group_q[int(g)] = q_base
                continue
            sc_g = cal_scores[m_cal]
            w_g = np.maximum(cal_weights[m_cal].astype(np.float64), 0.0)
            w_g_sum = float(w_g.sum())
            if w_g_sum <= 1e-12:
                w_g = np.ones_like(w_g)
                w_g_sum = float(len(w_g))
            tw_g = float(np.mean(w_g))
            ess = (w_g_sum ** 2) / max(float((w_g ** 2).sum()), 1e-12)
            q_g = weighted_conformal_quantile(sc_g, w_g, self.alpha, test_weight=tw_g)

            if ess < ess_threshold:
                lam = ess / ess_threshold
                q_blend = (1.0 - lam) * q_base + lam * q_g
                # Finite-sample weighted empirical coverage check including test_weight in denominator
                cov_g = float(np.sum(w_g * (sc_g <= q_blend)) / max(w_g_sum + tw_g, 1e-12))
                if cov_g < (1.0 - self.alpha):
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
        w_tv: np.ndarray,
        cal_groups: np.ndarray,
        cand_groups: np.ndarray,
        q_tv_global: float,
    ) -> np.ndarray:
        """Exact finite-sample Mondrian (degree x CSA) + weighted TV/covariate quantiles.

        Uses scale-consistent finite-sample test_weight = mean(w_g) per stratum (equivalent to
        normalizing stratum calibration weights to mean 1.0 with test_weight = 1.0) so uniform
        aging never inflates test mass above alpha. Applies shrinkage toward q_tv_global only
        when effective sample size falls below min_mondrian_group_n.
        """
        q_out = np.full(len(cand_groups), q_tv_global, dtype=np.float64)
        ess_threshold = float(self.min_mondrian_group_n)
        unique_g = np.unique(np.concatenate([cal_groups, cand_groups]))
        group_q: Dict[int, float] = {}
        for g in unique_g:
            m_cal = cal_groups == g
            if int(m_cal.sum()) < self.min_mondrian_group_n:
                group_q[int(g)] = q_tv_global
                continue
            sc_g = cal_scores[m_cal]
            w_g = np.maximum(w_tv[m_cal].astype(np.float64), 0.0)
            w_g_sum = float(w_g.sum())
            if w_g_sum <= 1e-12:
                w_g = np.ones_like(w_g)
                w_g_sum = float(len(w_g))
            tw_g = float(np.mean(w_g))
            ess = (w_g_sum ** 2) / max(float((w_g ** 2).sum()), 1e-12)
            q_g = weighted_conformal_quantile(sc_g, w_g, self.alpha, test_weight=tw_g)

            if ess < ess_threshold:
                lam = ess / ess_threshold
                q_blend = (1.0 - lam) * q_tv_global + lam * q_g
                cov_g = float(np.sum(w_g * (sc_g <= q_blend)) / max(w_g_sum + tw_g, 1e-12))
                if cov_g < (1.0 - self.alpha):
                    q_blend = max(q_blend, q_g)
                group_q[int(g)] = float(np.clip(q_blend, 0.0, 1.0))
            else:
                group_q[int(g)] = q_g
        for i, g in enumerate(cand_groups):
            q_out[i] = group_q.get(int(g), q_tv_global)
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
    ) -> ConformalSnapshot:
        """Compute round-t non-exchangeable conformal shortlist and compare calibrators."""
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

        # 2) Barber et al. (2023) TV-decay weights normalized per calibration pool so
        # uniform aging never inflates test_weight / (sum(w_tv) + test_weight) above alpha.
        age = np.maximum(round_idx - self._cal_last_updated_round, 0).astype(np.float64)
        if len(age) > 0:
            rel_age = age - float(np.min(age))
            w_tv_raw = self.tv_gamma ** rel_age
            w_tv = w_tv_raw / max(float(np.mean(w_tv_raw)), 1e-12)
        else:
            w_tv = np.ones(0, dtype=np.float64)
        q_tv = weighted_conformal_quantile(cal_scores, w_tv, self.alpha, test_weight=1.0)
        tv_cov = float((cand_true_scores <= q_tv).mean())

        # 3) Policy-importance / Tibshirani et al. (2019) covariate shift weights
        w_iw = self._cal_round_weights.copy()
        if cand_shift_weights is not None and len(cand_shift_weights) == len(w_iw):
            w_iw = w_iw * np.clip(cand_shift_weights, 0.2, 5.0)
        elif (
            not self._has_direct_propensity_updates
            and self._disjoint_weights_updated_round != int(round_idx)
        ):
            w_dr = compute_density_ratio_weights(cal_logits, cal_groups, cand_logits, cand_groups)
            if self.max_weight is not None:
                w_dr = np.minimum(w_dr, self.max_weight)
            w_iw = w_iw * w_dr
        # Normalize mean weight to 1.0 for clean finite-sample test_weight=1.0 semantics
        w_iw_norm = w_iw / max(float(w_iw.mean()), 1e-12) if len(w_iw) > 0 else w_iw
        q_iw = weighted_conformal_quantile(cal_scores, w_iw_norm, self.alpha, test_weight=1.0)
        iw_cov = float((cand_true_scores <= q_iw).mean())

        w_comb = w_iw_norm * w_tv
        if len(w_comb) > 0:
            w_comb = w_comb / max(float(w_comb.mean()), 1e-12)

        if self.use_mondrian_tv:
            # 4a) Finite-sample Mondrian (degree x CSA) + normalized TV/covariate weights
            q_base = weighted_conformal_quantile(cal_scores, w_comb, self.alpha, test_weight=1.0)
            q_per_node = self._compute_mondrian_tv_quantiles(
                cal_scores, w_comb, cal_groups, cand_groups, q_base
            )
        else:
            # 4b) MVCP + Policy-Importance/Covariate * TV-Decay (Stages 1/2/v2/v3)
            q_global = weighted_conformal_quantile(cal_scores, w_comb, self.alpha, test_weight=1.0)
            q_curr_unw = weighted_conformal_quantile(cal_scores, np.ones(len(cal_scores)), self.alpha, test_weight=1.0)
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
        )


def compute_density_ratio_weights(
    cal_logits: np.ndarray,
    cal_groups: np.ndarray,
    cand_logits: np.ndarray,
    cand_groups: np.ndarray,
) -> np.ndarray:
    """Estimate smooth covariate shift ratio p_cand(eta, g) / p_cal(eta, g) via histogram matching.

    Used strictly on unlabeled logits + metadata (zero label leakage!) so importance-weighted
    conformal quantiles adapt cleanly when active acquisition shifts the candidate pool.
    """
    if len(cal_logits) == 0 or len(cand_logits) == 0:
        return np.ones(len(cal_logits), dtype=np.float64)
    edges = np.linspace(-6.0, 6.0, 9)
    cal_bin = np.digitize(cal_logits, edges)
    cand_bin = np.digitize(cand_logits, edges)
    w = np.ones(len(cal_logits), dtype=np.float64)
    # Match (group, score_bin) marginals with Laplace smoothing
    groups = np.unique(np.concatenate([cal_groups, cand_groups]))
    n_cal = float(len(cal_logits))
    n_cand = float(len(cand_logits))
    for g in groups:
        for b in range(len(edges) + 1):
            mc = (cal_groups == g) & (cal_bin == b)
            mt = (cand_groups == g) & (cand_bin == b)
            if mc.sum() == 0:
                continue
            p_cand = (mt.sum() + 0.5) / (n_cand + 0.5 * len(groups) * (len(edges) + 1))
            p_cal = (mc.sum() + 0.5) / (n_cal + 0.5 * len(groups) * (len(edges) + 1))
            w[mc] = np.clip(p_cand / p_cal, 0.25, 4.0)
    return w


def compute_degree_cutoff(obs_degree: np.ndarray) -> float:
    """Compute calibration-derived median observed degree cutoff for shared Mondrian strata."""
    return float(np.median(obs_degree)) if len(obs_degree) > 0 else 0.0


def make_group_ids(
    node_ancestry: np.ndarray,
    obs_degree: np.ndarray,
    is_conflict_obs: np.ndarray,
    deg_cutoff: Optional[float] = None,
) -> Tuple[np.ndarray, Dict[int, str]]:
    """Create interpretable multivalid strata from observable metadata only (zero leakage!).

    When deg_cutoff is provided (e.g. computed once on cal_genes via compute_degree_cutoff),
    that shared threshold is reused so cal_genes and cand_genes share identical Mondrian strata.
    """
    deg_med = float(deg_cutoff) if deg_cutoff is not None else compute_degree_cutoff(obs_degree)
    low_deg = (obs_degree <= deg_med).astype(np.int64)
    # 4 groups: (ancestry in {EUR=0, SAS=1}) x (degree in {high=0, low=1})
    groups = node_ancestry.astype(np.int64) * 2 + low_deg
    names = {
        0: "EUR_high_deg",
        1: "EUR_low_deg",
        2: "SAS_high_deg",
        3: "SAS_low_deg",
    }
    return groups, names
