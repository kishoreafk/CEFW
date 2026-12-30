"""Calibrated Witness Acquisition Policy & Baselines for CEFW-Act.

Implements:
  - cefw_act: Expected Conformal Ambiguity Reduction via batched 3-outcome rollout
              of the edit-anchored world model T_psi with exact eps-greedy floor.
  - random:   Uniform random acquisition over U_t.
  - entropy:  Binary predictive entropy of frozen base scorer on incident gene v.
  - bald:     MC-dropout mutual information (BALD) on frozen base scorer.
  - jepa:     EMA Graph-JEPA latent shift / linear-probe ambiguity reduction.
  - go_cbed:  Variational EIG surrogate (GO-CBED proxy).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.special import erf

from cefw_act.data.ego_cache import EgoSubgraphCache
from cefw_act.data.synthetic_oracle import QueryPoolMetadata
from cefw_act.models.baselines_wm import EMAGraphJEPA, VariationalEIGProxy
from cefw_act.models.edit_world_model import CEFWWorldModel


def _normal_cdf(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + erf(x / np.sqrt(2.0)))


def _prob_in_interval(mu: np.ndarray, sigma: float, lo: float, hi: float) -> np.ndarray:
    if lo >= hi:
        return np.zeros_like(mu)
    s = max(float(sigma), 1e-4)
    return np.clip(_normal_cdf((hi - mu) / s) - _normal_cdf((lo - mu) / s), 0.0, 1.0)


def _logit(p: float) -> float:
    pc = float(np.clip(p, 1e-5, 1.0 - 1e-5))
    return float(np.log(pc / (1.0 - pc)))


def _compute_pps_inclusion_probs(pi_t: np.ndarray, b: int) -> np.ndarray:
    """Compute exact without-replacement inclusion probabilities summing to b via water-filling."""
    m = len(pi_t)
    if b >= m:
        return np.ones(m, dtype=np.float64)
    p = np.maximum(np.asarray(pi_t, dtype=np.float64), 0.0)
    p_sum = float(p.sum())
    if p_sum <= 1e-15:
        return np.full(m, float(b) / float(m), dtype=np.float64)
    p = p / p_sum

    p_inc = np.zeros(m, dtype=np.float64)
    free = np.ones(m, dtype=bool)
    rem_b = float(b)
    for _ in range(m):
        if not np.any(free) or rem_b <= 1e-12:
            break
        free_p = p[free]
        free_sum = float(free_p.sum())
        if free_sum <= 1e-15:
            p_inc[free] = rem_b / float(free.sum())
            break
        scaled = rem_b * (free_p / free_sum)
        over = scaled >= 1.0 - 1e-12
        if not np.any(over):
            p_inc[free] = scaled
            break
        free_idx = np.where(free)[0]
        certain_idx = free_idx[over]
        p_inc[certain_idx] = 1.0
        free[certain_idx] = False
        rem_b -= float(len(certain_idx))
    return np.clip(p_inc, 0.0, 1.0)


def _sample_pps_without_replacement(
    p_inc: np.ndarray,
    b: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample b distinct items with exact marginal inclusion probabilities p_inc."""
    m = len(p_inc)
    if b >= m:
        return np.arange(m, dtype=np.int64)
    certain = np.where(p_inc >= 1.0 - 1e-12)[0]
    if len(certain) >= b:
        return certain[:b].astype(np.int64)

    rem_b = b - len(certain)
    free = np.where(p_inc < 1.0 - 1e-12)[0]
    perm = free[rng.permutation(len(free))]
    p_perm = p_inc[perm]
    cdf = np.cumsum(p_perm)
    if cdf[-1] > 0.0:
        cdf = cdf * (float(rem_b) / float(cdf[-1]))
    u = float(rng.uniform(0.0, 1.0))
    targets = u + np.arange(rem_b, dtype=np.float64)
    pos = np.searchsorted(cdf, targets, side="right")
    pos = np.clip(pos, 0, len(perm) - 1)
    sampled = perm[pos]
    if len(certain) > 0:
        return np.concatenate([certain, sampled]).astype(np.int64)
    return sampled.astype(np.int64)


def select_batch_with_eps_floor(
    scores: np.ndarray,
    batch_size: int,
    eps_greedy: float,
    temperature: float,
    rng: np.random.Generator,
    sampling_mode: str = "greedy_floor",
) -> Tuple[np.ndarray, np.ndarray]:
    """Select B distinct query positions with exact logged inclusion probabilities.

    Supports two sampling modes:
      - "greedy_floor" (default): deterministic top-score exploit slots (logged pi = 1.0)
        plus uniform random explore slots from remaining items (logged pi = n_explore / len(rem)).
      - "exact_pi": samples B distinct items without replacement directly from the mixed
        distribution pi_t = (1 - eps) * softmax(z_score / temp) + eps / |U_t| using exact
        PPS sampling and returns exact marginal inclusion probabilities.

    Returns (selected_local_indices [B], exact_inclusion_probs [B]).
    """
    if sampling_mode not in ("greedy_floor", "exact_pi"):
        raise ValueError(f"Unsupported sampling_mode: {sampling_mode!r}")

    m = len(scores)
    b = min(batch_size, m)
    if m == 0 or b == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)

    s = np.asarray(scores, dtype=np.float64)
    if sampling_mode == "exact_pi":
        s_std = np.std(s)
        if s_std > 1e-10:
            s_norm = (s - s.max()) / max(s_std * temperature, 1e-6)
            s_norm = np.clip(s_norm, -30.0, 0.0)
            p_pol = np.exp(s_norm)
            p_pol /= p_pol.sum()
        else:
            p_pol = np.full(m, 1.0 / m, dtype=np.float64)

        pi_t = (1.0 - eps_greedy) * p_pol + eps_greedy / float(m)
        pi_t /= pi_t.sum()
        p_inc = _compute_pps_inclusion_probs(pi_t, b)
        chosen = _sample_pps_without_replacement(p_inc, b, rng)
        return chosen, p_inc[chosen]

    # Exact greedy-plus-epsilon-floor selection: reserve floor slots uniformly at random,
    # pick remaining slots deterministically by highest utility, and log exact inclusion probs.
    base_explore = int(round(b * eps_greedy))
    stochastic_single = eps_greedy > 0.0 and base_explore == 0
    if stochastic_single:
        p_bern = min(1.0, float(b * eps_greedy))
        n_explore = 1 if rng.random() < p_bern else 0
    else:
        p_bern = 0.0
        n_explore = min(base_explore, b)
    n_exploit = b - n_explore

    order = np.argsort(-s, kind="mergesort")
    exploit_idx = order[:n_exploit]
    if n_explore > 0:
        rem = order[n_exploit:]
        if len(rem) <= n_explore:
            explore_idx = rem
            p_exp = 1.0
        else:
            explore_idx = rng.choice(rem, size=n_explore, replace=False)
            p_exp = float(n_explore) / float(len(rem))
        chosen = np.concatenate([exploit_idx, explore_idx]).astype(np.int64)
        if stochastic_single:
            border_item = int(order[b - 1])
            rem_len = max(m - (b - 1), 1)
            explore_probs = np.where(
                explore_idx == border_item,
                (1.0 - p_bern) + p_bern / float(rem_len),
                p_bern / float(rem_len),
            )
            chosen_pi = np.concatenate([np.ones(len(exploit_idx), dtype=np.float64), explore_probs])
        else:
            chosen_pi = np.concatenate([
                np.ones(len(exploit_idx), dtype=np.float64),
                np.full(len(explore_idx), p_exp, dtype=np.float64),
            ])
    else:
        chosen = exploit_idx.astype(np.int64)
        chosen_pi = np.ones(len(chosen), dtype=np.float64)
        if stochastic_single and len(chosen) > 0:
            rem_len = max(m - (b - 1), 1)
            chosen_pi[-1] = (1.0 - p_bern) + p_bern / float(rem_len)

    return chosen, chosen_pi


@torch.no_grad()
def score_cefw_act_queries(
    wm: CEFWWorldModel,
    ego_cache: EgoSubgraphCache,
    queries: QueryPoolMetadata,
    cand_genes: np.ndarray,
    cand_logits: np.ndarray,
    q_per_node: np.ndarray,
    top_k_mask: np.ndarray,
    delta_res_std: float,
    device: torch.device,
    batch_size: int = 1024,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Batched 3-outcome world-model rollout computing Expected Conformal Ambiguity Reduction."""
    wm.eval()
    m = len(queries)
    if m == 0:
        return np.zeros(0, dtype=np.float32), {}

    gene_to_pos = {int(g): i for i, g in enumerate(cand_genes)}
    dst_pos = np.array([gene_to_pos.get(int(d), -1) for d in queries.dst], dtype=np.int64)
    valid = dst_pos >= 0

    # Unique node ego summaries computed ONCE per round via cache (fast!)
    unique_nodes = np.unique(np.concatenate([queries.src, queries.dst]))
    node_to_u = {int(n): i for i, n in enumerate(unique_nodes)}
    ego_x = ego_cache.get_ego_summaries(unique_nodes)
    z_all = np.empty((len(unique_nodes), wm.embed_dim), dtype=np.float32)
    for start in range(0, len(unique_nodes), batch_size):
        end = min(start + batch_size, len(unique_nodes))
        xt = torch.from_numpy(ego_x[start:end]).to(device)
        z_all[start:end] = wm.encode(xt).cpu().numpy()
    z_all_t = torch.from_numpy(z_all).to(device)

    u_idx_all = np.array([node_to_u[int(n)] for n in queries.src], dtype=np.int64)
    v_idx_all = np.array([node_to_u[int(n)] for n in queries.dst], dtype=np.int64)

    scores = np.zeros(m, dtype=np.float32)
    pred_probs = np.zeros((m, 3), dtype=np.float32)
    pred_deltas = np.zeros((m, 3), dtype=np.float32)

    sigma = max(float(delta_res_std), 0.15)
    # Conformal ambiguity interval in logit space: {0, 1} == C_hat(v) iff 1 - q <= p <= q
    # Note: if q < 0.5, ambiguity interval is empty (singleton or empty prediction set).
    # Unlabeled top-50 rank boundary logit (strictly from current observed logits cand_logits!)
    k_ref = min(50, len(cand_logits))
    top50_bdry_logit = float(np.sort(cand_logits)[-k_ref]) if k_ref > 0 else 0.0

    for start in range(0, m, batch_size):
        end = min(start + batch_size, m)
        zv = z_all_t[torch.from_numpy(v_idx_all[start:end]).to(device)]
        zu = z_all_t[torch.from_numpy(u_idx_all[start:end]).to(device)]
        rt = torch.from_numpy(queries.rel_type[start:end]).to(device)
        at = torch.from_numpy(queries.ancestry[start:end]).to(device)

        o_probs = F.softmax(wm.predict_outcome_logits(zv, zu, rt, at), dim=-1).cpu().numpy()
        pred_probs[start:end] = o_probs

        d_mat = np.zeros((end - start, 3), dtype=np.float32)
        for k_idx in range(3):
            ok = torch.full((end - start,), k_idx, dtype=torch.long, device=device)
            _, dh = wm.rollout(zv, zu, rt, at, ok)
            d_mat[:, k_idx] = dh.cpu().numpy()
        pred_deltas[start:end] = d_mat

        dp = dst_pos[start:end]
        for j in range(end - start):
            pos = dp[j]
            if pos < 0:
                continue
            q_v = float(q_per_node[pos])
            eta_v = float(cand_logits[pos])
            eta_after = eta_v + d_mat[j]

            # 1) Expected Conformal Ambiguity Reduction inside C_t
            amb_reduction = 0.0
            if q_v > 0.5:
                lo_logit = _logit(1.0 - q_v)
                hi_logit = _logit(q_v)
                p_amb_0 = float(_prob_in_interval(np.array([eta_v]), sigma, lo_logit, hi_logit)[0])
                p_amb_after = _prob_in_interval(eta_after, sigma, lo_logit, hi_logit)
                amb_reduction = max(float(np.sum(o_probs[j] * (p_amb_0 - p_amb_after))), 0.0)

            # 2) Expected Top-50 Shortlist-Boundary Crossing Probability (strictly from predicted shifts!)
            p_in_0 = float(1.0 - _normal_cdf(np.array([(top50_bdry_logit - eta_v) / sigma]))[0])
            p_in_after = 1.0 - _normal_cdf((top50_bdry_logit - eta_after) / sigma)
            exp_rank_flip = float(np.sum(o_probs[j] * np.abs(p_in_after - p_in_0)))

            # 3) Expected non-null absolute shift magnitude (catches hidden high-beta drivers!)
            exp_abs_shift = float(np.sum(o_probs[j] * np.abs(d_mat[j])))

            pool_w = 1.0 if top_k_mask[pos] else 0.20
            scores[start + j] = pool_w * (
                1.2 * amb_reduction + 3.0 * exp_rank_flip + 0.20 * exp_abs_shift
            )

    return scores, {"pred_probs": pred_probs, "pred_deltas": pred_deltas, "valid": valid}


def score_entropy_queries(
    queries: QueryPoolMetadata,
    cand_genes: np.ndarray,
    cand_logits: np.ndarray,
) -> np.ndarray:
    """Node-level binary predictive entropy H(f_hat(v)) on incident candidate gene."""
    gene_to_pos = {int(g): i for i, g in enumerate(cand_genes)}
    probs = 1.0 / (1.0 + np.exp(-np.clip(cand_logits, -30.0, 30.0)))
    probs = np.clip(probs, 1e-6, 1.0 - 1e-6)
    ent = -(probs * np.log(probs) + (1.0 - probs) * np.log(1.0 - probs))
    scores = np.zeros(len(queries), dtype=np.float32)
    for i, d in enumerate(queries.dst):
        pos = gene_to_pos.get(int(d), -1)
        if pos >= 0:
            scores[i] = ent[pos]
    return scores


def score_bald_queries(
    queries: QueryPoolMetadata,
    cand_genes: np.ndarray,
    mc_probs: np.ndarray,
) -> np.ndarray:
    """BALD mutual information score I(y; w | x) = H(E[p]) - E[H(p)] from MC-dropout samples [S, N_cand]."""
    p_bar = np.clip(mc_probs.mean(axis=0), 1e-6, 1.0 - 1e-6)
    h_mean = -(p_bar * np.log(p_bar) + (1.0 - p_bar) * np.log(1.0 - p_bar))
    pc = np.clip(mc_probs, 1e-6, 1.0 - 1e-6)
    mean_h = -(pc * np.log(pc) + (1.0 - pc) * np.log(1.0 - pc)).mean(axis=0)
    mi = np.maximum(h_mean - mean_h, 0.0)
    gene_to_pos = {int(g): i for i, g in enumerate(cand_genes)}
    scores = np.zeros(len(queries), dtype=np.float32)
    for i, d in enumerate(queries.dst):
        pos = gene_to_pos.get(int(d), -1)
        if pos >= 0:
            scores[i] = mi[pos]
    return scores


@torch.no_grad()
def score_jepa_queries(
    jepa: EMAGraphJEPA,
    ego_cache: EgoSubgraphCache,
    queries: QueryPoolMetadata,
    device: torch.device,
    batch_size: int = 1024,
) -> np.ndarray:
    """EMA Graph-JEPA acquisition score: predicted latent shift norm (uses probe_delta magnitude)."""
    jepa.eval()
    m = len(queries)
    if m == 0:
        return np.zeros(0, dtype=np.float32)
    unique_nodes = np.unique(np.concatenate([queries.src, queries.dst]))
    node_to_u = {int(n): i for i, n in enumerate(unique_nodes)}
    ego_x = ego_cache.get_ego_summaries(unique_nodes)
    z_all = torch.from_numpy(ego_x).to(device)
    z_enc = []
    for start in range(0, len(unique_nodes), batch_size):
        end = min(start + batch_size, len(unique_nodes))
        z_enc.append(jepa.encode(z_all[start:end]))
    z_enc_t = torch.cat(z_enc, dim=0)
    u_idx = np.array([node_to_u[int(n)] for n in queries.src], dtype=np.int64)
    v_idx = np.array([node_to_u[int(n)] for n in queries.dst], dtype=np.int64)

    scores = np.zeros(m, dtype=np.float32)
    for start in range(0, m, batch_size):
        end = min(start + batch_size, m)
        zv = z_enc_t[torch.from_numpy(v_idx[start:end]).to(device)]
        zu = z_enc_t[torch.from_numpy(u_idx[start:end]).to(device)]
        rt = torch.from_numpy(queries.rel_type[start:end]).to(device)
        at = torch.from_numpy(queries.ancestry[start:end]).to(device)
        zp = jepa.predict_latent(zv, zu, rt, at)
        dz = zp - zv
        dh = jepa.probe_delta(dz).squeeze(-1).abs()
        scores[start:end] = (dz.norm(dim=-1) + dh).cpu().numpy()
    return scores


@torch.no_grad()
def score_go_cbed_queries(
    model: VariationalEIGProxy,
    ego_cache: EgoSubgraphCache,
    queries: QueryPoolMetadata,
    device: torch.device,
    batch_size: int = 1024,
) -> Tuple[np.ndarray, np.ndarray]:
    """GO-CBED variational EIG scores (returns eig_scores, pred_probs)."""
    model.eval()
    m = len(queries)
    if m == 0:
        return np.zeros(0, dtype=np.float32), np.zeros((0, 3), dtype=np.float32)
    unique_nodes = np.unique(np.concatenate([queries.src, queries.dst]))
    node_to_u = {int(n): i for i, n in enumerate(unique_nodes)}
    ego_x = ego_cache.get_ego_summaries(unique_nodes)
    u_idx = np.array([node_to_u[int(n)] for n in queries.src], dtype=np.int64)
    v_idx = np.array([node_to_u[int(n)] for n in queries.dst], dtype=np.int64)

    scores = np.zeros(m, dtype=np.float32)
    probs = np.zeros((m, 3), dtype=np.float32)
    for start in range(0, m, batch_size):
        end = min(start + batch_size, m)
        xv = torch.from_numpy(ego_x[v_idx[start:end]]).to(device)
        xu = torch.from_numpy(ego_x[u_idx[start:end]]).to(device)
        rt = torch.from_numpy(queries.rel_type[start:end]).to(device)
        at = torch.from_numpy(queries.ancestry[start:end]).to(device)
        eig, po = model.compute_eig_scores(xv, xu, rt, at)
        scores[start:end] = eig
        probs[start:end] = po
    return scores, probs


def select_batch_greedy_diverse(
    scores: np.ndarray,
    dst_nodes: np.ndarray,
    batch_size: int,
    eps_greedy: float,
    temperature: float,
    rng: np.random.Generator,
    diversity_rho: float = 0.5,
    sampling_mode: str = "greedy_floor",
) -> Tuple[np.ndarray, np.ndarray]:
    """Greedy submodular batch selection with per-gene diminishing returns rho^{c(v)} and eps floor.

    Supports two sampling modes:
      - "greedy_floor" (default): greedily picks n_exploit slots deterministically (logged pi = 1.0)
        with diversity decay rho^{c(v)} and picks n_explore uniform random floor slots from
        remaining items (logged pi = n_explore / len(rem)).
      - "exact_pi": samples B distinct items without replacement directly from the mixed
        distribution pi_t = (1 - eps) * softmax(z_score / temp) + eps / |U_t| using exact
        PPS sampling and returns exact marginal inclusion probabilities.
    """
    if sampling_mode not in ("greedy_floor", "exact_pi"):
        raise ValueError(f"Unsupported sampling_mode: {sampling_mode!r}")

    m = len(scores)
    b = min(batch_size, m)
    if m == 0 or b == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)

    s = np.asarray(scores, dtype=np.float64)
    if sampling_mode == "exact_pi":
        s_std = np.std(s)
        if s_std > 1e-10:
            s_norm = np.clip((s - s.max()) / max(s_std * temperature, 1e-6), -30.0, 0.0)
            p_pol = np.exp(s_norm)
            p_pol /= p_pol.sum()
        else:
            p_pol = np.full(m, 1.0 / m, dtype=np.float64)
        pi_t = (1.0 - eps_greedy) * p_pol + eps_greedy / float(m)
        pi_t /= pi_t.sum()
        p_inc = _compute_pps_inclusion_probs(pi_t, b)
        chosen_arr = _sample_pps_without_replacement(p_inc, b, rng)
        return chosen_arr, p_inc[chosen_arr]

    base_explore = int(round(b * eps_greedy))
    stochastic_single = eps_greedy > 0.0 and base_explore == 0
    if stochastic_single:
        p_bern = min(1.0, float(b * eps_greedy))
        n_explore = 1 if rng.random() < p_bern else 0
    else:
        p_bern = 0.0
        n_explore = min(base_explore, b)
    n_exploit = b - n_explore

    available = np.ones(m, dtype=bool)
    gene_counts: Dict[int, int] = {}
    greedy_picks: list = []
    # Compute b deterministic greedy picks when stochastic_single so we know the border item
    n_greedy_steps = b if stochastic_single else n_exploit

    if diversity_rho >= 1.0:
        order = np.argsort(-s, kind="mergesort")
        for idx in order[:n_greedy_steps]:
            ii = int(idx)
            greedy_picks.append(ii)
    else:
        eff_scores = s.copy()
        avail_tmp = np.ones(m, dtype=bool)
        for _ in range(n_greedy_steps):
            # Tie-break deterministically by index
            pick = int(np.argmax(np.where(avail_tmp, eff_scores, -np.inf)))
            greedy_picks.append(pick)
            avail_tmp[pick] = False
            g = int(dst_nodes[pick])
            c_new = gene_counts.get(g, 0) + 1
            gene_counts[g] = c_new
            # Decay remaining edges touching gene g by diversity_rho
            if diversity_rho > 0.0:
                same_g = (dst_nodes == g) & avail_tmp
                eff_scores[same_g] = s[same_g] * (diversity_rho ** c_new)
            else:
                eff_scores[(dst_nodes == g) & avail_tmp] = -1e12

    exploit_list = greedy_picks[:n_exploit]
    for ii in exploit_list:
        available[ii] = False

    if n_explore > 0:
        rem = np.where(available)[0]
        if len(rem) <= n_explore:
            explore_idx = rem
            p_exp = 1.0
        else:
            explore_idx = rng.choice(rem, size=n_explore, replace=False)
            p_exp = float(n_explore) / float(len(rem))
        chosen_arr = np.concatenate([
            np.array(exploit_list, dtype=np.int64),
            explore_idx.astype(np.int64),
        ])
        if stochastic_single:
            border_item = int(greedy_picks[b - 1])
            rem_len = max(m - (b - 1), 1)
            explore_probs = np.where(
                explore_idx == border_item,
                (1.0 - p_bern) + p_bern / float(rem_len),
                p_bern / float(rem_len),
            )
            chosen_pi = np.concatenate([np.ones(len(exploit_list), dtype=np.float64), explore_probs])
        else:
            chosen_pi = np.concatenate([
                np.ones(len(exploit_list), dtype=np.float64),
                np.full(len(explore_idx), p_exp, dtype=np.float64),
            ])
    else:
        chosen_arr = np.array(exploit_list, dtype=np.int64)
        chosen_pi = np.ones(len(chosen_arr), dtype=np.float64)
        if stochastic_single and len(chosen_arr) > 0:
            rem_len = max(m - (b - 1), 1)
            chosen_pi[-1] = (1.0 - p_bern) + p_bern / float(rem_len)

    return chosen_arr, chosen_pi


@torch.no_grad()
def score_ecsc_queries(
    wm,
    ego_cache: EgoSubgraphCache,
    queries: QueryPoolMetadata,
    cand_genes: np.ndarray,
    cand_logits: np.ndarray,
    q_per_node: np.ndarray,
    stability_top_k: int,
    device: torch.device,
    fallback_sigma: float = 0.25,
    batch_size: int = 1024,
    include_margin: bool = True,
    use_tau_cal: bool = False,
    use_rem_rollout: bool = False,
    mc_tau_samples: int = 128,
    outcome_temp: float = 1.0,
    uniform_nonnull: bool = False,
    use_rem_var_only: bool = False,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Analytical Expected Conformal-Shortlist Crossing (E-CSC) acquisition utility.

    When use_tau_cal=True, estimates the unlabeled future Top-K threshold distribution
    (mu_tau_K, sigma_tau_K) via world-model posterior rollout over U_t (zero label leakage).
    When use_rem_rollout=True, marginalizes both mean and variance of remaining unmeasured
    edges U_t(v)\\{e}. When use_rem_var_only=True, adds only sigma_rem^2(v) into the
    denominator of Phi (zero mean shift, zero extra parameters).
    """
    m = len(queries)
    if m == 0:
        return np.zeros(0, dtype=np.float32), {}

    is_ensemble = hasattr(wm, "predict_batch")
    wm.eval()

    gene_to_pos = {int(g): i for i, g in enumerate(cand_genes)}
    dst_pos = np.array([gene_to_pos.get(int(d), -1) for d in queries.dst], dtype=np.int64)
    valid = dst_pos >= 0

    k_ref = min(max(1, int(stability_top_k)), len(cand_logits))
    tau_k = float(np.sort(cand_logits)[-k_ref]) if k_ref > 0 else 0.0

    unique_nodes = np.unique(np.concatenate([queries.src, queries.dst]))
    node_to_u = {int(n): i for i, n in enumerate(unique_nodes)}
    ego_x = ego_cache.get_ego_summaries(unique_nodes)
    ego_x_t = torch.from_numpy(ego_x).to(device)

    u_idx_all = np.array([node_to_u[int(n)] for n in queries.src], dtype=np.int64)
    v_idx_all = np.array([node_to_u[int(n)] for n in queries.dst], dtype=np.int64)

    cand_logits_t = torch.from_numpy(cand_logits.astype(np.float32)).to(device)
    q_node_t = torch.from_numpy(q_per_node.astype(np.float32)).to(device)
    dst_pos_t = torch.from_numpy(np.maximum(dst_pos, 0)).to(device)
    valid_t = torch.from_numpy(valid).to(device)

    z_all_single = None
    if not is_ensemble:
        zs = []
        for s in range(0, len(unique_nodes), batch_size):
            e = min(s + batch_size, len(unique_nodes))
            zs.append(wm.encode(ego_x_t[s:e]))
        z_all_single = torch.cat(zs, dim=0)

    t_out = max(float(outcome_temp), 1e-4)
    # Pass 1: predict (p, mu, sigma) for all unmeasured edges in U_t
    pred_probs_t = torch.zeros((m, 3), device=device, dtype=torch.float32)
    pred_mu_t = torch.zeros((m, 3), device=device, dtype=torch.float32)
    pred_sigma_t = torch.zeros((m, 3), device=device, dtype=torch.float32)

    for start in range(0, m, batch_size):
        end = min(start + batch_size, m)
        vi = torch.from_numpy(v_idx_all[start:end]).to(device)
        ui = torch.from_numpy(u_idx_all[start:end]).to(device)
        rt = torch.from_numpy(queries.rel_type[start:end]).to(device)
        at = torch.from_numpy(queries.ancestry[start:end]).to(device)

        if is_ensemble:
            p_b, mu_b, sig_b, _, _ = wm.predict_batch(
                ego_x_t[vi], ego_x_t[ui], rt, at, outcome_temp=t_out
            )
        else:
            zv = z_all_single[vi]
            zu = z_all_single[ui]
            o_logits = wm.predict_outcome_logits(zv, zu, rt, at)
            p_b = F.softmax(o_logits / t_out if t_out != 1.0 else o_logits, dim=-1)
            mu_b = torch.zeros((end - start, 3), device=device, dtype=torch.float32)
            for k_idx in range(3):
                ok = torch.full((end - start,), k_idx, dtype=torch.long, device=device)
                _, dh = wm.rollout(zv, zu, rt, at, ok)
                mu_b[:, k_idx] = dh
            sig_b = torch.full((end - start, 3), max(float(fallback_sigma), 0.05), device=device, dtype=torch.float32)
            sig_b[:, 1] = 0.0

        pred_probs_t[start:end] = p_b
        pred_mu_t[start:end] = mu_b
        pred_sigma_t[start:end] = sig_b

    if uniform_nonnull:
        p_nn = (pred_probs_t[:, 0] + pred_probs_t[:, 2]).clamp(min=1e-6)
        p_nn_mean = float(p_nn[valid_t].mean().item()) if valid_t.any() else float(p_nn.mean().item())
        p_neg_cond = pred_probs_t[:, 0] / p_nn
        p_pos_cond = pred_probs_t[:, 2] / p_nn
        pred_probs_t = torch.stack([
            p_nn_mean * p_neg_cond,
            torch.full_like(p_nn, max(0.0, 1.0 - p_nn_mean)),
            p_nn_mean * p_pos_cond,
        ], dim=-1)

    # Optional Pass 1.5: unlabeled world-model posterior Top-K threshold calibration / remaining-edge variance
    mu_tau = tau_k
    var_tau = 0.0
    rem_mu = torch.zeros(m, device=device, dtype=torch.float32)
    rem_var = torch.zeros(m, device=device, dtype=torch.float32)
    if use_tau_cal or use_rem_rollout or use_rem_var_only:
        # Per-edge marginal mean & variance over o in {-1, 0, +1}
        e_mu = (pred_probs_t * pred_mu_t).sum(dim=-1)
        e_var = (pred_probs_t * (pred_sigma_t.pow(2) + (pred_mu_t - e_mu.unsqueeze(-1)).pow(2))).sum(dim=-1)
        # Sum per candidate gene v over U_t(v)
        n_c = len(cand_logits)
        sum_mu = torch.zeros(n_c, device=device, dtype=torch.float32)
        sum_var = torch.zeros(n_c, device=device, dtype=torch.float32)
        val_f = valid_t.float()
        sum_mu.index_add_(0, dst_pos_t, e_mu * val_f)
        sum_var.index_add_(0, dst_pos_t, e_var * val_f)
        if use_rem_rollout:
            rem_mu = (sum_mu[dst_pos_t] - e_mu) * val_f
            rem_var = (sum_var[dst_pos_t] - e_var).clamp(min=0.0) * val_f
        elif use_rem_var_only:
            rem_var = (sum_var[dst_pos_t] - e_var).clamp(min=0.0) * val_f
        if use_tau_cal:
            eta_full_mu = cand_logits_t + sum_mu
            eta_full_sd = torch.sqrt(sum_var.clamp(min=0.0))
            gen = torch.Generator(device=device).manual_seed(0)
            eps = torch.randn((mc_tau_samples, n_c), generator=gen, device=device, dtype=torch.float32)
            samples = eta_full_mu.unsqueeze(0) + eta_full_sd.unsqueeze(0) * eps
            kth_vals = torch.topk(samples, k_ref, dim=1).values[:, -1]
            mu_tau = float(kth_vals.mean().item())
            var_tau = float(kth_vals.var(unbiased=False).item())

    # Pass 2: exact closed-form E-CSC score
    eta_v = cand_logits_t[dst_pos_t]
    q_v = q_node_t[dst_pos_t]
    # Current sign wrt calibrated target threshold (or current tau_k if use_tau_cal=False)
    sgn_dir = torch.where(eta_v < mu_tau, torch.ones_like(eta_v), -torch.ones_like(eta_v))

    p0 = torch.sigmoid(eta_v)
    m_amb_0 = F.relu(q_v - torch.maximum(p0, 1.0 - p0))

    ecsc = torch.zeros(m, device=device, dtype=torch.float32)
    for k_idx in (0, 2):
        mu_k = pred_mu_t[:, k_idx] + rem_mu
        var_k = pred_sigma_t[:, k_idx].clamp(min=0.05).pow(2) + rem_var + var_tau
        sig_k = torch.sqrt(var_k.clamp(min=1e-4))
        z_arg = (sgn_dir * (eta_v + mu_k - mu_tau)) / sig_k
        p_cross = torch.special.ndtr(z_arg)

        if include_margin:
            p_after = torch.sigmoid(eta_v + pred_mu_t[:, k_idx])
            m_amb_after = F.relu(q_v - torch.maximum(p_after, 1.0 - p_after))
            d_margin = F.relu(m_amb_0 - m_amb_after)
        else:
            d_margin = 0.0

        ecsc = ecsc + pred_probs_t[:, k_idx] * (p_cross + d_margin)

    scores = (ecsc * valid_t.float()).cpu().numpy()
    p_nn_out = (pred_probs_t[:, 0] + pred_probs_t[:, 2]).cpu().numpy()
    return scores, {
        "pred_probs": pred_probs_t.cpu().numpy(),
        "pred_mu": pred_mu_t.cpu().numpy(),
        "pred_sigma": pred_sigma_t.cpu().numpy(),
        "valid": valid,
        "tau_k_0": tau_k,
        "mu_tau_cal": mu_tau,
        "sd_tau_cal": float(np.sqrt(max(var_tau, 0.0))),
        "p_nn_mean": float(p_nn_out[valid].mean()) if valid.any() else float(p_nn_out.mean()),
        "rem_var_mean": float(rem_var[valid_t].mean().item()) if valid_t.any() else 0.0,
    }

