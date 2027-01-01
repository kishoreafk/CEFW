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

import inspect
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.special import erf

from cefw_act.data.ego_cache import EgoSubgraphCache
from cefw_act.data.split_verifier import verify_disjoint_splits, verify_query_targets_in_candidates
from cefw_act.data.synthetic_oracle import QueryPoolMetadata
from cefw_act.models.amp_utils import amp_autocast
from cefw_act.models.baselines_wm import EMAGraphJEPA, VariationalEIGProxy
from cefw_act.models.edit_world_model import CEFWWorldModel, _decoupled_cal_probs_torch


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
    sampling_mode: str = "sequential",
) -> Tuple[np.ndarray, np.ndarray]:
    """Select B distinct query positions with exact logged selection probabilities.

    Supports three sampling modes:
      - "sequential" (default): sequentially samples B distinct queries without replacement
        from pi_step(e) = (1 - eps) * p_pol_rem(e) + eps / m_k and records exact draw
        probabilities (guaranteed >= eps / |U_t|).
      - "greedy_floor": deterministic top-score exploit slots (logged pi = 1.0) plus
        uniform random explore slots from remaining items (logged pi = n_explore / len(rem)).
      - "exact_pi": samples B distinct items without replacement directly from the mixed
        distribution pi_t = (1 - eps) * softmax(z_score / temp) + eps / |U_t| using exact
        PPS sampling and returns exact marginal inclusion probabilities.

    Returns (selected_local_indices [B], exact_probs [B]).
    """
    if sampling_mode not in ("sequential", "greedy_floor", "exact_pi"):
        raise ValueError(f"Unsupported sampling_mode: {sampling_mode!r}")

    m = len(scores)
    b = min(batch_size, m)
    if m == 0 or b == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)

    eps = float(np.clip(eps_greedy, 0.0, 1.0))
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

        pi_t = (1.0 - eps) * p_pol + eps / float(m)
        pi_t /= pi_t.sum()
        p_inc = _compute_pps_inclusion_probs(pi_t, b)
        chosen = _sample_pps_without_replacement(p_inc, b, rng)
        return chosen, p_inc[chosen]

    if sampling_mode == "greedy_floor":
        base_explore = int(round(b * eps))
        stochastic_single = eps > 0.0 and base_explore == 0
        if stochastic_single:
            p_bern = min(1.0, float(b * eps))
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

    s_std = float(np.std(s))
    if s_std > 1e-10:
        s_norm = (s - s.max()) / max(s_std * temperature, 1e-6)
        s_norm = np.clip(s_norm, -30.0, 0.0)
        p_pol_base = np.exp(s_norm)
        p_pol_base /= p_pol_base.sum()
    else:
        p_pol_base = np.full(m, 1.0 / m, dtype=np.float64)

    available = np.ones(m, dtype=bool)
    chosen = np.empty(b, dtype=np.int64)
    chosen_pi = np.empty(b, dtype=np.float64)

    for k in range(b):
        avail_idx = np.where(available)[0]
        m_k = len(avail_idx)
        p_rem = p_pol_base[avail_idx]
        p_rem_sum = float(p_rem.sum())
        if p_rem_sum > 1e-15:
            p_rem = p_rem / p_rem_sum
        else:
            p_rem = np.full(m_k, 1.0 / m_k, dtype=np.float64)

        pi_step = (1.0 - eps) * p_rem + eps / float(m_k)
        pi_step /= pi_step.sum()

        local_pos = int(rng.choice(m_k, p=pi_step))
        pick = int(avail_idx[local_pos])
        chosen[k] = pick
        chosen_pi[k] = float(pi_step[local_pos])
        available[pick] = False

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
    use_amp: bool = True,
    *,
    forbidden_genes: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Batched 3-outcome world-model rollout computing Expected Conformal Ambiguity Reduction."""
    if forbidden_genes is not None:
        verify_query_targets_in_candidates(
            queries,
            cand_genes,
            forbidden_genes=forbidden_genes,
            context="score_cefw_act_queries",
        )
    else:
        verify_disjoint_splits(
            {"cand_genes": cand_genes},
            require_non_empty=False,
            context="score_cefw_act_queries",
        )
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
    ego_x_t = torch.from_numpy(ego_x).to(device)
    zs = []
    for start in range(0, len(unique_nodes), batch_size):
        end = min(start + batch_size, len(unique_nodes))
        with amp_autocast(device, use_amp=use_amp):
            zs.append(wm.encode(ego_x_t[start:end]).float())
    z_all_t = torch.cat(zs, dim=0)

    u_idx_all = np.array([node_to_u[int(n)] for n in queries.src], dtype=np.int64)
    v_idx_all = np.array([node_to_u[int(n)] for n in queries.dst], dtype=np.int64)

    pred_probs_t = torch.zeros((m, 3), device=device, dtype=torch.float32)
    pred_deltas_t = torch.zeros((m, 3), device=device, dtype=torch.float32)

    sigma = max(float(delta_res_std), 0.15)
    # Conformal ambiguity interval in logit space: {0, 1} == C_hat(v) iff 1 - q <= p <= q
    # Note: if q < 0.5, ambiguity interval is empty (singleton or empty prediction set).
    # Unlabeled top-50 rank boundary logit (strictly from current observed logits cand_logits!)
    k_ref = min(50, len(cand_logits))
    top50_bdry_logit = float(np.sort(cand_logits)[-k_ref]) if k_ref > 0 else 0.0

    has_raw_skip = bool(getattr(wm, "delta_raw_feature_skip", False))
    has_intr_nn = bool(getattr(wm, "nonnull_intrinsic_only", False))
    has_mask_u_ego = bool(getattr(wm, "mask_unseen_tissue_ego", False))
    for start in range(0, m, batch_size):
        end = min(start + batch_size, m)
        vi = torch.from_numpy(v_idx_all[start:end]).to(device)
        ui = torch.from_numpy(u_idx_all[start:end]).to(device)
        zv = z_all_t[vi]
        zu = z_all_t[ui]
        rt = torch.from_numpy(queries.rel_type[start:end]).to(device)
        at = torch.from_numpy(queries.ancestry[start:end]).to(device)

        with amp_autocast(device, use_amp=use_amp):
            if has_intr_nn or has_mask_u_ego:
                o_logits = wm.predict_outcome_logits(zv, zu, rt, at, x_v=ego_x_t[vi], x_u=ego_x_t[ui])
            else:
                o_logits = wm.predict_outcome_logits(zv, zu, rt, at)
        pred_probs_t[start:end] = F.softmax(o_logits.float(), dim=-1)

        for k_idx in (0, 2):
            ok = torch.full((end - start,), k_idx, dtype=torch.long, device=device)
            with amp_autocast(device, use_amp=use_amp):
                if has_raw_skip:
                    _, dh = wm.rollout(zv, zu, rt, at, ok, x_v=ego_x_t[vi], x_u=ego_x_t[ui])
                else:
                    _, dh = wm.rollout(zv, zu, rt, at, ok)
            pred_deltas_t[start:end, k_idx] = dh.float()

    if len(cand_logits) == 0:
        scores_t = torch.zeros(m, device=device, dtype=torch.float32)
    else:
        cand_logits_t = torch.from_numpy(cand_logits.astype(np.float32)).to(device)
        q_node_t = torch.from_numpy(q_per_node.astype(np.float32)).to(device)
        top_k_mask_t = torch.from_numpy(np.asarray(top_k_mask, dtype=np.bool_)).to(device)
        dst_pos_t = torch.from_numpy(np.maximum(dst_pos, 0)).to(device)
        valid_t = torch.from_numpy(valid).to(device)

        eta_v = cand_logits_t[dst_pos_t]
        q_v = q_node_t[dst_pos_t]
        eta_after = eta_v.unsqueeze(-1) + pred_deltas_t

        # 1) Expected Conformal Ambiguity Reduction inside C_t
        lo_logit = torch.logit((1.0 - q_v).clamp(1e-5, 1.0 - 1e-5))
        hi_logit = torch.logit(q_v.clamp(1e-5, 1.0 - 1e-5))
        p_amb_0 = (
            torch.special.ndtr((hi_logit - eta_v) / sigma)
            - torch.special.ndtr((lo_logit - eta_v) / sigma)
        ).clamp(0.0, 1.0)
        p_amb_after = (
            torch.special.ndtr((hi_logit.unsqueeze(-1) - eta_after) / sigma)
            - torch.special.ndtr((lo_logit.unsqueeze(-1) - eta_after) / sigma)
        ).clamp(0.0, 1.0)
        amb_raw = (pred_probs_t * (p_amb_0.unsqueeze(-1) - p_amb_after)).sum(dim=-1).clamp(min=0.0)
        amb_reduction = torch.where(q_v > 0.5, amb_raw, torch.zeros_like(amb_raw))

        # 2) Expected Top-50 Shortlist-Boundary Crossing Probability (strictly from predicted shifts!)
        p_in_0 = 1.0 - torch.special.ndtr((top50_bdry_logit - eta_v) / sigma)
        p_in_after = 1.0 - torch.special.ndtr((top50_bdry_logit - eta_after) / sigma)
        exp_rank_flip = (pred_probs_t * (p_in_after - p_in_0.unsqueeze(-1)).abs()).sum(dim=-1)

        # 3) Expected non-null absolute shift magnitude (catches hidden high-beta drivers!)
        exp_abs_shift = (pred_probs_t * pred_deltas_t.abs()).sum(dim=-1)

        pool_w = torch.where(
            top_k_mask_t[dst_pos_t],
            cand_logits_t.new_tensor(1.0),
            cand_logits_t.new_tensor(0.20),
        )
        scores_t = (
            pool_w * (1.2 * amb_reduction + 3.0 * exp_rank_flip + 0.20 * exp_abs_shift)
            * valid_t.float()
        )

    return scores_t.cpu().numpy(), {
        "pred_probs": pred_probs_t.cpu().numpy(),
        "pred_deltas": pred_deltas_t.cpu().numpy(),
        "valid": valid,
    }


def score_entropy_queries(
    queries: QueryPoolMetadata,
    cand_genes: np.ndarray,
    cand_logits: np.ndarray,
    *,
    forbidden_genes: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Node-level binary predictive entropy H(f_hat(v)) on incident candidate gene."""
    verify_query_targets_in_candidates(
        queries,
        cand_genes,
        forbidden_genes=forbidden_genes,
        context="score_entropy_queries",
    )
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
    *,
    forbidden_genes: Optional[np.ndarray] = None,
) -> np.ndarray:
    """BALD mutual information score I(y; w | x) = H(E[p]) - E[H(p)] from MC-dropout samples [S, N_cand]."""
    verify_query_targets_in_candidates(
        queries,
        cand_genes,
        forbidden_genes=forbidden_genes,
        context="score_bald_queries",
    )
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
    use_amp: bool = True,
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
    z_tgt = []
    for start in range(0, len(unique_nodes), batch_size):
        end = min(start + batch_size, len(unique_nodes))
        with amp_autocast(device, use_amp=use_amp):
            z_enc.append(jepa.encode(z_all[start:end]).float())
            z_tgt.append(jepa.target_encoder(z_all[start:end]).float())
    z_enc_t = torch.cat(z_enc, dim=0)
    z_tgt_t = torch.cat(z_tgt, dim=0)
    u_idx = np.array([node_to_u[int(n)] for n in queries.src], dtype=np.int64)
    v_idx = np.array([node_to_u[int(n)] for n in queries.dst], dtype=np.int64)

    scores = np.zeros(m, dtype=np.float32)
    for start in range(0, m, batch_size):
        end = min(start + batch_size, m)
        v_b = torch.from_numpy(v_idx[start:end]).to(device)
        u_b = torch.from_numpy(u_idx[start:end]).to(device)
        zv = z_enc_t[v_b]
        zv_tgt = z_tgt_t[v_b]
        zu = z_enc_t[u_b]
        rt = torch.from_numpy(queries.rel_type[start:end]).to(device)
        at = torch.from_numpy(queries.ancestry[start:end]).to(device)
        with amp_autocast(device, use_amp=use_amp):
            feat_c = torch.cat([zv, zu, jepa.rel_emb(rt), jepa.anc_emb(at)], dim=-1)
            probs = F.softmax(jepa.probe_outcome(feat_c).float(), dim=-1)
            exp_score = torch.zeros(end - start, device=device, dtype=torch.float32)
            for k_idx in range(3):
                ok = torch.full((end - start,), k_idx, dtype=torch.long, device=device)
                dz = jepa.predict_latent(zv, zu, rt, at, ok) - zv
                dh = jepa.probe_delta(dz).squeeze(-1).abs()
                exp_score = exp_score + probs[:, k_idx] * (dz.float().norm(dim=-1) + dh.float())
        scores[start:end] = exp_score.cpu().numpy()
    return scores


@torch.no_grad()
def score_go_cbed_queries(
    model: VariationalEIGProxy,
    ego_cache: EgoSubgraphCache,
    queries: QueryPoolMetadata,
    device: torch.device,
    batch_size: int = 1024,
    use_amp: bool = True,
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
        eig, po = model.compute_eig_scores(xv, xu, rt, at, use_amp=use_amp)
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
    lucb_boundary_balance: bool = False,
    above_tau_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Stochastic submodular batch selection with per-gene diminishing returns rho^{c(v)} and eps floor.

    Samples B queries sequentially without replacement from the mixed distribution:
        pi_step(e) = (1 - eps) * p_pol_step(e) + eps / m_k
    where p_pol_step recomputes the softmax over remaining available queries after multiplying
    scores of edges incident to already-selected gene v by diversity_rho^{c(v)}.
    When lucb_boundary_balance=True and above_tau_mask is provided (boolean mask of shape [m]
    derived strictly from unlabeled cand_logits >= tau_k), allocates B // 2 slots from above
    and B - B // 2 slots from below, falling back to the highest-scoring remaining valid edges
    if one side has fewer valid candidates than its quota.
    Returns (selected_local_indices [B], exact_draw_pi [B]) with exact_draw_pi >= eps / |U_t|.
    """
    m = len(scores)
    b = min(batch_size, m)
    if m == 0 or b == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)

    use_lucb = bool(lucb_boundary_balance) and above_tau_mask is not None
    above_mask: Optional[np.ndarray] = None
    rem_above = 0
    rem_below = 0
    if use_lucb:
        above_mask = np.asarray(above_tau_mask, dtype=bool)
        if above_mask.shape != (m,):
            raise ValueError(
                f"above_tau_mask must have shape ({m},), got {above_mask.shape}"
            )
        rem_above = b // 2
        rem_below = b - rem_above

    eps = float(np.clip(eps_greedy, 0.0, 1.0))
    s_raw = np.asarray(scores, dtype=np.float64)
    finite_mask = np.isfinite(s_raw)
    s = np.where(finite_mask, s_raw, -np.inf)
    dst = np.asarray(dst_nodes, dtype=np.int64)
    s_std = float(np.std(s_raw[finite_mask])) if np.any(finite_mask) else 0.0

    available = np.ones(m, dtype=bool)
    eff_scores = s.copy()
    gene_counts: Dict[int, int] = {}
    chosen = np.empty(b, dtype=np.int64)
    chosen_pi = np.empty(b, dtype=np.float64)

    dst_order = np.argsort(dst) if diversity_rho < 1.0 else None
    sorted_dst = dst[dst_order] if dst_order is not None else None
    suppressed_all = np.zeros(m, dtype=bool) if diversity_rho <= 0.0 else None

    for k in range(b):
        avail_idx = np.where(available)[0]
        m_k = len(avail_idx)
        es = eff_scores[avail_idx]

        if diversity_rho <= 0.0 and gene_counts:
            base_active = (~suppressed_all[avail_idx]) & np.isfinite(es)
        else:
            base_active = np.isfinite(es)

        active = base_active
        if use_lucb and above_mask is not None:
            if rem_above > 0 and (rem_below == 0 or (k % 2 == 0)):
                side_active = base_active & above_mask[avail_idx]
            elif rem_below > 0:
                side_active = base_active & (~above_mask[avail_idx])
            else:
                side_active = base_active
            if np.any(side_active):
                active = side_active

        if eps == 0.0:
            if np.any(active):
                masked_es = np.where(active, es, -np.inf)
                local_pos = int(np.argmax(masked_es))
            else:
                local_pos = 0
            pick = int(avail_idx[local_pos])
            chosen[k] = pick
            chosen_pi[k] = 1.0
            available[pick] = False
        else:
            if np.any(active):
                es_act = es[active]
                scale_std = s_std if s_std > 1e-10 else float(np.std(es_act))
                p_pol = np.zeros(m_k, dtype=np.float64)
                if scale_std > 1e-10:
                    s_norm = np.clip((es_act - es_act.max()) / max(scale_std * temperature, 1e-6), -30.0, 0.0)
                    p_act = np.exp(s_norm)
                    p_act /= p_act.sum()
                else:
                    p_act = np.full(int(active.sum()), 1.0 / float(active.sum()), dtype=np.float64)
                p_pol[active] = p_act
            else:
                p_pol = np.full(m_k, 1.0 / m_k, dtype=np.float64)

            pi_step = (1.0 - eps) * p_pol + eps / float(m_k)
            pi_step /= pi_step.sum()

            local_pos = int(rng.choice(m_k, p=pi_step))
            pick = int(avail_idx[local_pos])
            chosen[k] = pick
            chosen_pi[k] = float(pi_step[local_pos])
            available[pick] = False

        if use_lucb and above_mask is not None:
            if above_mask[pick]:
                rem_above = max(0, rem_above - 1)
            else:
                rem_below = max(0, rem_below - 1)

        if diversity_rho < 1.0:
            g = int(dst[pick])
            c_new = gene_counts.get(g, 0) + 1
            gene_counts[g] = c_new
            lo = int(np.searchsorted(sorted_dst, g, side="left"))
            hi = int(np.searchsorted(sorted_dst, g, side="right"))
            g_idx = dst_order[lo:hi]
            if diversity_rho > 0.0:
                same_g = g_idx[available[g_idx] & finite_mask[g_idx]]
                if same_g.size > 0:
                    decay_factor = 1.0 - (diversity_rho ** c_new)
                    eff_scores[same_g] = s[same_g] - decay_factor * np.abs(s[same_g])
            else:
                suppressed_all[g_idx] = True

    return chosen, chosen_pi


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
    tau_seed: Optional[int] = None,
    use_amp: bool = True,
    outcome_logit_bias: Optional[Sequence[float]] = None,
    unsigned_cross_gain: bool = False,
    topk_var_reduction: bool = False,
    decoupled_cal: Optional[Dict[str, float]] = None,
    exp_shift_weight: float = 0.0,
    post_discrepancy_weight: float = 0.0,
    shortlist_agree_weight: float = 0.0,
    error_directed_weight: float = 0.0,
    shortlist_agree_misclass_focus: bool = False,
    shortlist_agree_only: bool = False,
    shortlist_agree_post_tau: bool = False,
    shortlist_agree_post_tau_alpha: float = 0.5,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Analytical Expected Conformal-Shortlist Crossing (E-CSC) acquisition utility.

    When use_tau_cal=True, estimates the unlabeled future Top-K threshold distribution
    (mu_tau_K, sigma_tau_K) via world-model posterior rollout over U_t (zero label leakage).
    When use_rem_rollout=True, marginalizes both mean and variance of remaining unmeasured
    edges U_t(v)\\{e}. When use_rem_var_only=True, adds only sigma_rem^2(v) into the
    denominator of Phi (zero mean shift, zero extra parameters).
    """
    verify_query_targets_in_candidates(
        queries,
        cand_genes,
        context="score_ecsc_queries",
    )
    m = len(queries)
    if m == 0:
        return np.zeros(0, dtype=np.float32), {}

    is_ensemble = hasattr(wm, "predict_batch")
    predict_batch_accepts_amp = False
    if is_ensemble:
        _pb_params = inspect.signature(wm.predict_batch).parameters
        predict_batch_accepts_amp = (
            "use_amp" in _pb_params
            or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in _pb_params.values())
        )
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

    use_ens_latents = is_ensemble and hasattr(wm, "encode_members") and hasattr(wm, "predict_batch_from_latents")
    z_all_single = None
    z_all_ens = None
    if use_ens_latents:
        zs = []
        for s in range(0, len(unique_nodes), batch_size):
            e = min(s + batch_size, len(unique_nodes))
            zs.append(wm.encode_members(ego_x_t[s:e]))
        z_all_ens = torch.cat(zs, dim=1)  # [M, U, embed_dim]
    elif not is_ensemble:
        zs = []
        for s in range(0, len(unique_nodes), batch_size):
            e = min(s + batch_size, len(unique_nodes))
            with amp_autocast(device, use_amp=use_amp):
                zs.append(wm.encode(ego_x_t[s:e]).float())
        z_all_single = torch.cat(zs, dim=0)

    t_out = max(float(outcome_temp), 1e-4)
    bias_t = (
        torch.as_tensor(outcome_logit_bias, device=device, dtype=torch.float32)
        if outcome_logit_bias is not None
        else None
    )
    # Pass 1: predict (p, mu, sigma) for all unmeasured edges in U_t
    pred_probs_t = torch.zeros((m, 3), device=device, dtype=torch.float32)
    pred_mu_t = torch.zeros((m, 3), device=device, dtype=torch.float32)
    pred_sigma_t = torch.zeros((m, 3), device=device, dtype=torch.float32)

    has_raw_skip = bool(getattr(wm, "delta_raw_feature_skip", False))
    has_intr_nn = bool(getattr(wm, "nonnull_intrinsic_only", False))
    has_mask_u_ego = bool(getattr(wm, "mask_unseen_tissue_ego", False))
    for start in range(0, m, batch_size):
        end = min(start + batch_size, m)
        bsz = end - start
        vi = torch.from_numpy(v_idx_all[start:end]).to(device)
        ui = torch.from_numpy(u_idx_all[start:end]).to(device)
        rt = torch.from_numpy(queries.rel_type[start:end]).to(device)
        at = torch.from_numpy(queries.ancestry[start:end]).to(device)

        if use_ens_latents:
            skip_kw = {"xv": ego_x_t[vi], "xu": ego_x_t[ui]} if (has_raw_skip or has_intr_nn or has_mask_u_ego) else {}
            dcal_kw = {"decoupled_cal": decoupled_cal} if decoupled_cal is not None else {}
            if bias_t is not None:
                p_b, mu_b, sig_b, _, _ = wm.predict_batch_from_latents(
                    z_all_ens[:, vi],
                    z_all_ens[:, ui],
                    rt,
                    at,
                    outcome_temp=t_out,
                    outcome_logit_bias=bias_t,
                    **skip_kw,
                    **dcal_kw,
                )
            else:
                p_b, mu_b, sig_b, _, _ = wm.predict_batch_from_latents(
                    z_all_ens[:, vi], z_all_ens[:, ui], rt, at, outcome_temp=t_out, **skip_kw, **dcal_kw
                )
        elif is_ensemble:
            dcal_kw = {"decoupled_cal": decoupled_cal} if decoupled_cal is not None else {}
            if bias_t is not None:
                p_b, mu_b, sig_b, _, _ = wm.predict_batch(
                    ego_x_t[vi],
                    ego_x_t[ui],
                    rt,
                    at,
                    outcome_temp=t_out,
                    outcome_logit_bias=bias_t,
                    **dcal_kw,
                )
            else:
                p_b, mu_b, sig_b, _, _ = wm.predict_batch(
                    ego_x_t[vi], ego_x_t[ui], rt, at, outcome_temp=t_out, **dcal_kw
                )
        else:
            zv = z_all_single[vi]
            zu = z_all_single[ui]
            raw_ro_kw = (
                {"x_v": torch.cat([ego_x_t[vi], ego_x_t[vi]], dim=0), "x_u": torch.cat([ego_x_t[ui], ego_x_t[ui]], dim=0)}
                if has_raw_skip
                else {}
            )
            intr_kw = {"x_v": ego_x_t[vi], "x_u": ego_x_t[ui]} if (has_intr_nn or has_mask_u_ego) else {}
            if hasattr(wm, "_compat_features"):
                b_prod, s_feats = wm._compat_features(zv, zu, rt, at)
                o_logits = wm.predict_outcome_logits(zv, zu, rt, at, compat_feats=(b_prod, s_feats), **intr_kw)
                ok_02 = torch.cat([
                    torch.zeros(bsz, dtype=torch.long, device=device),
                    torch.full((bsz,), 2, dtype=torch.long, device=device),
                ], dim=0)
                _, d_02 = wm.rollout(
                    torch.cat([zv, zv], dim=0),
                    torch.cat([zu, zu], dim=0),
                    torch.cat([rt, rt], dim=0),
                    torch.cat([at, at], dim=0),
                    ok_02,
                    s_feats=torch.cat([s_feats, s_feats], dim=0),
                    **raw_ro_kw,
                )
            else:
                o_logits = wm.predict_outcome_logits(zv, zu, rt, at, **intr_kw)
                ok_02 = torch.cat([
                    torch.zeros(bsz, dtype=torch.long, device=device),
                    torch.full((bsz,), 2, dtype=torch.long, device=device),
                ], dim=0)
                _, d_02 = wm.rollout(
                    torch.cat([zv, zv], dim=0),
                    torch.cat([zu, zu], dim=0),
                    torch.cat([rt, rt], dim=0),
                    torch.cat([at, at], dim=0),
                    ok_02,
                    **raw_ro_kw,
                )
            if decoupled_cal is not None:
                p_b = _decoupled_cal_probs_torch(o_logits, decoupled_cal)
            else:
                logits_adj = o_logits + bias_t if bias_t is not None else o_logits
                p_b = F.softmax(logits_adj / t_out if t_out != 1.0 else logits_adj, dim=-1)
            d_0, d_2 = d_02.chunk(2, dim=0)
            mu_b = torch.stack([d_0, torch.zeros_like(d_0), d_2], dim=-1)
            sig_b = torch.full((bsz, 3), max(float(fallback_sigma), 0.05), device=device, dtype=torch.float32)
            sig_b[:, 1] = 0.0

        pred_probs_t[start:end] = p_b.float()
        pred_mu_t[start:end] = mu_b.float()
        pred_sigma_t[start:end] = sig_b.float()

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
    eff_post_disc_w = float(post_discrepancy_weight)
    eff_agree_w = float(shortlist_agree_weight)
    eff_err_dir_w = float(error_directed_weight)
    sum_mu: Optional[torch.Tensor] = None
    sum_var: Optional[torch.Tensor] = None
    if (
        topk_var_reduction
        or use_tau_cal
        or use_rem_rollout
        or use_rem_var_only
        or eff_post_disc_w > 0.0
        or eff_agree_w > 0.0
        or eff_err_dir_w > 0.0
    ):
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
        if topk_var_reduction:
            rem_mu = (sum_mu[dst_pos_t] - e_mu) * val_f
            rem_var = (sum_var[dst_pos_t] - e_var).clamp(min=0.0) * val_f
            eta_post_mu = cand_logits_t + sum_mu
            mu_tau = float(torch.topk(eta_post_mu, k_ref).values[-1].item()) if k_ref > 0 else 0.0
            var_tau = 0.0
        else:
            if use_rem_rollout:
                rem_mu = (sum_mu[dst_pos_t] - e_mu) * val_f
                rem_var = (sum_var[dst_pos_t] - e_var).clamp(min=0.0) * val_f
            elif use_rem_var_only:
                rem_var = (sum_var[dst_pos_t] - e_var).clamp(min=0.0) * val_f
            if use_tau_cal:
                eta_full_mu = cand_logits_t + sum_mu
                eta_full_sd = torch.sqrt(sum_var.clamp(min=0.0))
                gen_seed = 0 if tau_seed is None else int(tau_seed)
                gen = torch.Generator(device=device).manual_seed(gen_seed)
                eps = torch.randn((mc_tau_samples, n_c), generator=gen, device=device, dtype=torch.float32)
                samples = eta_full_mu.unsqueeze(0) + eta_full_sd.unsqueeze(0) * eps
                kth_vals = torch.topk(samples, k_ref, dim=1).values[:, -1]
                mu_tau = float(kth_vals.mean().item())
                var_tau = float(kth_vals.var(unbiased=False).item())

    # Pass 2: exact closed-form baseline-subtracted E-CSC score or posterior-drift-aligned Top-K variance reduction
    eta_v = cand_logits_t[dst_pos_t]
    q_v = q_node_t[dst_pos_t]

    p0 = torch.sigmoid(eta_v)
    m_amb_0 = F.relu(q_v - torch.maximum(p0, 1.0 - p0))

    exp_d_margin = torch.zeros(m, device=device, dtype=torch.float32)
    if topk_var_reduction:
        p_in_cols = []
        for k_idx in (0, 1, 2):
            var_k = pred_sigma_t[:, k_idx].clamp(min=0.05).pow(2) + rem_var
            sig_k = torch.sqrt(var_k.clamp(min=1e-4))
            p_in_k = torch.special.ndtr((eta_v + pred_mu_t[:, k_idx] + rem_mu - mu_tau) / sig_k)
            p_in_cols.append(p_in_k)
            if include_margin:
                p_after = torch.sigmoid(eta_v + pred_mu_t[:, k_idx])
                m_amb_after = F.relu(q_v - torch.maximum(p_after, 1.0 - p_after))
                exp_d_margin = exp_d_margin + pred_probs_t[:, k_idx] * (m_amb_0 - m_amb_after)
        p_in_all = torch.stack(p_in_cols, dim=-1)  # [m, 3]
        p_norm = pred_probs_t / pred_probs_t.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        mean_p_in = (p_norm * p_in_all).sum(dim=-1)
        var_red_raw = (p_norm * (p_in_all - mean_p_in.unsqueeze(-1)).pow(2)).sum(dim=-1).clamp(min=0.0)
        has_spread = (p_in_all.max(dim=-1).values - p_in_all.min(dim=-1).values) > 0.0
        var_red = torch.where(has_spread, var_red_raw, torch.zeros_like(var_red_raw))
        eps_sd = 1e-12
        exp_p_cross_gain = torch.where(
            has_spread,
            torch.sqrt(var_red + eps_sd) - float(np.sqrt(eps_sd)),
            torch.zeros_like(var_red),
        )
    else:
        # Current Top-K membership sign anchored strictly to observed tau_k
        sgn_dir = torch.where(eta_v < tau_k, torch.ones_like(eta_v), -torch.ones_like(eta_v))
        exp_p_cross_gain = torch.zeros(m, device=device, dtype=torch.float32)
        for k_idx in (0, 1, 2):
            mu_k = pred_mu_t[:, k_idx] + rem_mu
            var_k = pred_sigma_t[:, k_idx].clamp(min=0.05).pow(2) + rem_var + var_tau
            sig_k = torch.sqrt(var_k.clamp(min=1e-4))
            z_arg = (sgn_dir * (eta_v + mu_k - mu_tau)) / sig_k
            z_base = (sgn_dir * (eta_v + rem_mu - mu_tau)) / sig_k
            p_cross = torch.special.ndtr(z_arg)
            p_cross_base = torch.special.ndtr(z_base)
            delta_p_cross = (p_cross - p_cross_base).abs() if unsigned_cross_gain else (p_cross - p_cross_base)
            exp_p_cross_gain = exp_p_cross_gain + pred_probs_t[:, k_idx] * delta_p_cross

            if include_margin:
                p_after = torch.sigmoid(eta_v + pred_mu_t[:, k_idx])
                m_amb_after = F.relu(q_v - torch.maximum(p_after, 1.0 - p_after))
                exp_d_margin = exp_d_margin + pred_probs_t[:, k_idx] * (m_amb_0 - m_amb_after)

    ecsc = F.relu(exp_p_cross_gain)
    if include_margin:
        ecsc = ecsc + F.relu(exp_d_margin)
    eff_exp_shift_w = float(exp_shift_weight)
    if eff_exp_shift_w > 0.0 or eff_post_disc_w > 0.0 or eff_agree_w > 0.0 or eff_err_dir_w > 0.0:
        sigma_ref = max(float(np.std(cand_logits)), 1e-4) if len(cand_logits) > 0 else 1.0
        exp_abs_shift = (pred_probs_t * pred_mu_t.abs()).sum(dim=-1)
        if eff_exp_shift_w > 0.0:
            bdry_kernel = torch.exp(-0.5 * ((eta_v - tau_k) / sigma_ref).pow(2))
            ecsc = ecsc + eff_exp_shift_w * exp_abs_shift * bdry_kernel
        if (
            (eff_post_disc_w > 0.0 or eff_agree_w > 0.0 or eff_err_dir_w > 0.0)
            and sum_mu is not None
            and sum_var is not None
            and len(cand_logits) > 0
        ):
            eta_post_mu = cand_logits_t + sum_mu
            mu_tau_post = float(torch.topk(eta_post_mu, k_ref).values[-1].item()) if k_ref > 0 else 0.0
            sigma_floor = max(float(fallback_sigma), 0.05)
            denom_post = torch.sqrt(sum_var[dst_pos_t].clamp(min=0.0) + sigma_floor * sigma_floor)
            p_in_post = torch.special.ndtr((eta_v + sum_mu[dst_pos_t] - mu_tau_post) / denom_post)
            if eff_post_disc_w > 0.0:
                d_gene = ((eta_v >= tau_k).float() - p_in_post).abs()
                ecsc = ecsc + eff_post_disc_w * d_gene * (exp_abs_shift / max(sigma_ref, 1e-4))
            if eff_agree_w > 0.0:
                alpha_tau = float(np.clip(shortlist_agree_post_tau_alpha, 0.0, 1.0))
                tau_agree = (
                    (1.0 - alpha_tau) * tau_k + alpha_tau * mu_tau_post
                    if shortlist_agree_post_tau
                    else tau_k
                )
                exp_di = torch.zeros(m, device=device, dtype=torch.float32)
                for k_idx in (0, 1, 2):
                    sig_0 = torch.sqrt(pred_sigma_t[:, k_idx].clamp(min=0.05).pow(2) + sigma_floor * sigma_floor)
                    i_0_k = torch.special.ndtr((eta_v - tau_agree) / sig_0)
                    i_k = torch.special.ndtr((eta_v + pred_mu_t[:, k_idx] - tau_agree) / sig_0)
                    exp_di = exp_di + pred_probs_t[:, k_idx] * (i_k - i_0_k)
                agree_gain = F.relu((2.0 * p_in_post - 1.0) * exp_di)
                if shortlist_agree_misclass_focus:
                    i_curr = (eta_v >= tau_k).float()
                    if shortlist_agree_post_tau:
                        misclass_w = 0.10 + 0.90 * (p_in_post - i_curr).abs()
                    else:
                        misclass_w = 0.25 + 0.75 * (p_in_post - i_curr).abs()
                    agree_gain = misclass_w * agree_gain
                if shortlist_agree_only:
                    ecsc = eff_agree_w * agree_gain
                else:
                    ecsc = ecsc + eff_agree_w * agree_gain
            if eff_err_dir_w > 0.0:
                err_dir = p_in_post - (eta_v >= tau_k).float()
                e_mu_edge = (pred_probs_t * pred_mu_t).sum(dim=-1)
                error_directed_gain = F.relu(err_dir * e_mu_edge) / max(sigma_ref, 1e-4)
                ecsc = ecsc + eff_err_dir_w * error_directed_gain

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

