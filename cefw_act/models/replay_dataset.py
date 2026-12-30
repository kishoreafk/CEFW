"""Leakage-free offline masked-edge replay dataset builder.

Constructs exact training and validation tuples strictly from observed graph G_0
and the FROZEN base scorer f_hat (never touches unmeasured oracle pool U_0 or
private oracle labels).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from cefw_act.data.ego_cache import EgoSubgraphCache
from cefw_act.data.synthetic_oracle import EdgeArray, REL_GENE_TISSUE
from cefw_act.models.base_scorer import SignedHGTScorer, exact_counterfactual_logit_shifts
from cefw_act.models.split_guards import validate_allowed_genes


def build_masked_edge_replay_data(
    obs_edges: EdgeArray,
    ego_cache: EgoSubgraphCache,
    scorer: SignedHGTScorer,
    allowed_dst_genes: np.ndarray,
    tissue_range: Tuple[int, int],
    node_ancestry: np.ndarray,
    device: torch.device,
    seed: int = 42,
    max_pos_edges: int = 2400,
    neg_null_ratio: float = 0.35,
    val_frac: float = 0.20,
    target_rel_type: int = REL_GENE_TISSUE,
    target_rel_types: Optional[Sequence[int]] = None,
    include_counterfactual_flips: bool = True,
    tissue_matched_neg: bool = False,
    degree_matched_neg: bool = True,
    forbidden_genes: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Build exact masked-edge replay train/val splits strictly from observed G_0.

    Also returns exact delta_eta shifts evaluated via the frozen SignedHGTScorer on
    bounded 2-hop ego-subgraphs (zero full-graph re-encoding, zero oracle leakage).
    Supports multiple `target_rel_types` (e.g., `(REL_GENE_TISSUE, REL_GENE_DISEASE)`)
    so observed disease-panel edges and matched negative `(observed_panel, gene)` pairs
    train relation-specific embeddings without ever touching U_0.
    When tissue_matched_neg=True, samples unobserved non-edges per observed source
    proportional to that source's observed positive frequency, preventing density
    prior shortcuts in h_psi (e.g. sparse van_de_Bunt_islet on T2D).
    When forbidden_genes is provided, raises ValueError if allowed_dst_genes overlaps
    forbidden_genes. Train/val splits are grouped deterministically by destination gene.
    """
    allowed_dst_genes = validate_allowed_genes(
        allowed_dst_genes, forbidden_genes, context="build_masked_edge_replay_data"
    )
    rng = np.random.default_rng(seed)
    allowed_set = set(int(g) for g in allowed_dst_genes)
    rel_types = tuple(int(r) for r in target_rel_types) if target_rel_types is not None else (int(target_rel_type),)
    rel_type_set = set(rel_types)

    # Observed edges of the target relation(s) incident to allowed train/cal genes
    cand_idx = [
        i for i in range(len(obs_edges))
        if int(obs_edges.rel_type[i]) in rel_type_set and int(obs_edges.dst[i]) in allowed_set
    ]
    rng.shuffle(cand_idx)
    if len(cand_idx) > max_pos_edges:
        cand_idx = cand_idx[:max_pos_edges]
    cand_idx = np.array(cand_idx, dtype=np.int64)

    n_pos = len(cand_idx)
    srcs = obs_edges.src[cand_idx]
    dsts = obs_edges.dst[cand_idx]
    rels = obs_edges.rel_type[cand_idx]
    ancs = obs_edges.ancestry[cand_idx]
    signs = obs_edges.sign[cand_idx]
    betas = obs_edges.beta[cand_idx]

    # Exact delta_eta when removing observed edge e from G_0:
    # delta_eta_true = eta(v; G_0) - eta(v; G_0 \ {e})
    if n_pos > 0:
        skip_list = [(int(s), int(r), int(a)) for s, r, a in zip(srcs, rels, ancs)]
        neg_deltas = exact_counterfactual_logit_shifts(
            scorer, ego_cache, dsts.tolist(), skip_edges=skip_list, device=device, batch_size=512
        )
        delta_true = (-neg_deltas).astype(np.float32)  # eta(with e) - eta(without e)

        # Build ego summaries for factual masked edges (batched & cached on G_0)
        x_v_masked = ego_cache.get_masked_summaries(dsts, srcs, rels, ancs)
        x_v_full = ego_cache.get_ego_summaries(dsts.tolist())
        x_u = ego_cache.get_ego_summaries(srcs.tolist())
    else:
        neg_deltas = np.zeros(0, dtype=np.float32)
        delta_true = np.zeros(0, dtype=np.float32)
        x_v_masked = np.zeros((0, ego_cache.ego_dim), dtype=np.float32)
        x_v_full = np.zeros((0, ego_cache.ego_dim), dtype=np.float32)
        x_u = np.zeros((0, ego_cache.ego_dim), dtype=np.float32)
    o_pos = np.where(signs >= 0, 1, -1).astype(np.int64)

    # Counterfactual sign-flipped edges evaluated on frozen scorer (for balanced +/-1 transition learning)
    if include_counterfactual_flips and n_pos > 0:
        flip_sub = np.arange(0, n_pos, 2)  # 50% counterfactual flips keeps training fast and balanced
        f_srcs = srcs[flip_sub]
        f_dsts = dsts[flip_sub]
        f_rels = rels[flip_sub]
        f_ancs = ancs[flip_sub]
        f_signs = -signs[flip_sub]
        f_betas = betas[flip_sub]

        f_skip = [(int(s), int(r), int(a)) for s, r, a in zip(f_srcs, f_rels, f_ancs)]
        f_extra = [(int(s), int(r), int(a), float(sg), float(bt))
                   for s, r, a, sg, bt in zip(f_srcs, f_rels, f_ancs, f_signs, f_betas)]
        # eta(G_0 \ {e} + e_flip) - eta(G_0 \ {e}) = [eta(G_0 \ {e} + e_flip) - eta(G_0)] - [eta(G_0 \ {e}) - eta(G_0)]
        d_swap = exact_counterfactual_logit_shifts(
            scorer, ego_cache, f_dsts.tolist(),
            extra_edges=f_extra, skip_edges=f_skip, device=device, batch_size=512, use_amp=use_amp
        )
        d_flip_true = (d_swap - neg_deltas[flip_sub]).astype(np.float32)

        f_xv_masked = x_v_masked[flip_sub]
        f_xu = x_u[flip_sub]
        f_xv_full = ego_cache.compute_node_summaries_batch(
            f_dsts, extra_edges=f_extra, skip_edges=f_skip
        )
        f_o = np.where(f_signs >= 0, 1, -1).astype(np.int64)
    else:
        f_dsts = np.zeros(0, dtype=np.int64)
        f_xv_masked = np.zeros((0, ego_cache.ego_dim), dtype=np.float32)
        f_xv_full = np.zeros((0, ego_cache.ego_dim), dtype=np.float32)
        f_xu = np.zeros((0, ego_cache.ego_dim), dtype=np.float32)
        f_rels = np.zeros(0, dtype=np.int64)
        f_ancs = np.zeros(0, dtype=np.int64)
        f_o = np.zeros(0, dtype=np.int64)
        d_flip_true = np.zeros(0, dtype=np.float32)

    # Observed non-edges (negative sampling per observed relation from observed sources in G_0 only)
    obs_key_set = set(
        zip(obs_edges.src.tolist(), obs_edges.dst.tolist(), obs_edges.rel_type.tolist(), obs_edges.ancestry.tolist())
    )
    t_lo, t_hi = tissue_range
    t_choices = np.arange(t_lo, t_hi, dtype=np.int64)
    t_probs = None
    if tissue_matched_neg and len(t_choices) > 0 and n_pos > 0:
        t_counts = np.array([int(np.sum(srcs == t)) for t in t_choices], dtype=np.float64)
        if t_counts.sum() > 0:
            t_probs = t_counts / t_counts.sum()
    allowed_dst_arr = np.asarray(allowed_dst_genes, dtype=np.int64)
    g_probs = None
    if degree_matched_neg and len(allowed_dst_arr) > 0 and n_pos > 0:
        dst_counts = np.zeros(len(allowed_dst_arr), dtype=np.float64)
        gene_to_pos = {int(g): idx for idx, g in enumerate(allowed_dst_arr)}
        for d in dsts:
            idx = gene_to_pos.get(int(d))
            if idx is not None:
                dst_counts[idx] += 1.0
        if dst_counts.sum() > 0:
            eps = max(1e-3, 0.05 * float(dst_counts.sum()) / float(len(allowed_dst_arr)))
            g_weights = dst_counts + eps
            g_probs = g_weights / g_weights.sum()

    neg_srcs, neg_dsts, neg_ancs = [], [], []
    attempts = 0
    while len(neg_srcs) < n_neg and attempts < n_neg * 20 and len(allowed_dst_arr) > 0 and len(t_choices) > 0:
        attempts += 1
        t_id = int(rng.choice(t_choices, p=t_probs)) if t_probs is not None else int(rng.integers(t_lo, t_hi))
        g_id = int(rng.choice(allowed_dst_arr, p=g_probs)) if g_probs is not None else int(rng.choice(allowed_dst_arr))
        a_id = int(node_ancestry[t_id])
        if (t_id, g_id, target_rel_type, a_id) in obs_key_set:
            continue
        n_neg_r = int(round(n_pos_r * neg_null_ratio / max(1.0 - neg_null_ratio, 0.1)))
        if n_neg_r <= 0:
            continue

        if r_id == REL_GENE_TISSUE:
            src_choices = np.arange(t_lo, t_hi, dtype=np.int64)
        else:
            # Strictly observed sources for this relation in G_0 (e.g., EUR GWAS panel; never U_0 panels)
            obs_r_mask = (obs_edges.rel_type == r_id)
            src_choices = np.unique(obs_edges.src[obs_r_mask]).astype(np.int64)
        if len(src_choices) == 0:
            continue

        src_probs = None
        if tissue_matched_neg:
            pos_srcs_r = srcs[pos_mask_r]
            s_counts = np.array([int(np.sum(pos_srcs_r == s)) for s in src_choices], dtype=np.float64)
            if s_counts.sum() > 0:
                src_probs = s_counts / s_counts.sum()

        added_r = 0
        attempts = 0
        while added_r < n_neg_r and attempts < n_neg_r * 20:
            attempts += 1
            if src_probs is not None:
                s_id = int(rng.choice(src_choices, p=src_probs))
            else:
                s_id = int(src_choices[int(rng.integers(0, len(src_choices)))])
            g_id = int(rng.choice(allowed_dst_genes))
            a_id = int(node_ancestry[s_id])
            if (s_id, g_id, r_id, a_id) in obs_key_set:
                continue
            obs_key_set.add((s_id, g_id, r_id, a_id))
            neg_srcs.append(s_id)
            neg_dsts.append(g_id)
            neg_rels_list.append(r_id)
            neg_ancs.append(a_id)
            added_r += 1

    neg_srcs = np.array(neg_srcs, dtype=np.int64)
    neg_dsts = np.array(neg_dsts, dtype=np.int64)
    neg_rels = np.array(neg_rels_list, dtype=np.int64)
    neg_ancs = np.array(neg_ancs, dtype=np.int64)
    neg_o = np.zeros(len(neg_srcs), dtype=np.int64)
    neg_xv = ego_cache.get_ego_summaries(neg_dsts.tolist()) if len(neg_dsts) > 0 else np.zeros((0, ego_cache.ego_dim), dtype=np.float32)
    neg_xu = ego_cache.get_ego_summaries(neg_srcs.tolist()) if len(neg_srcs) > 0 else np.zeros((0, ego_cache.ego_dim), dtype=np.float32)

    # Split pos, neg, and counterfactual flips deterministically by destination gene
    # so all records for a given destination gene stay strictly in either train or val.
    pos_genes = np.unique(dsts)
    neg_only_genes = np.setdiff1d(np.unique(neg_dsts), pos_genes, assume_unique=True)

    val_gene_set: set[int] = set()
    if val_frac > 0.0:
        if len(pos_genes) >= 2:
            pos_perm = rng.permutation(pos_genes)
            n_val_pos_genes = min(len(pos_genes) - 1, max(1, int(round(len(pos_genes) * val_frac))))
            val_gene_set.update(int(g) for g in pos_perm[:n_val_pos_genes])
        if len(neg_only_genes) >= 2:
            neg_perm = rng.permutation(neg_only_genes)
            n_val_neg_genes = min(len(neg_only_genes) - 1, max(1, int(round(len(neg_only_genes) * val_frac))))
            val_gene_set.update(int(g) for g in neg_perm[:n_val_neg_genes])

    pos_is_val = np.array([int(d) in val_gene_set for d in dsts], dtype=bool)
    pos_tr = rng.permutation(np.where(~pos_is_val)[0])
    pos_va = rng.permutation(np.where(pos_is_val)[0])

    neg_is_val = np.array([int(d) in val_gene_set for d in neg_dsts], dtype=bool)
    neg_tr = rng.permutation(np.where(~neg_is_val)[0])
    neg_va = rng.permutation(np.where(neg_is_val)[0])

    if include_counterfactual_flips and n_pos > 0:
        flip_is_val = np.array([int(d) in val_gene_set for d in f_dsts], dtype=bool)
        flip_tr = rng.permutation(np.where(~flip_is_val)[0])
        flip_va = rng.permutation(np.where(flip_is_val)[0])
    else:
        flip_tr = np.zeros(0, dtype=np.int64)
        flip_va = np.zeros(0, dtype=np.int64)

    def pack(p_i, n_i, f_i) -> Dict[str, np.ndarray]:
        cls_xv = np.concatenate([x_v_masked[p_i], neg_xv[n_i]], axis=0)
        cls_xu = np.concatenate([x_u[p_i], neg_xu[n_i]], axis=0)
        cls_rel = np.concatenate([rels[p_i], neg_rels[n_i]], axis=0)
        cls_anc = np.concatenate([ancs[p_i], neg_ancs[n_i]], axis=0)
        cls_o = np.concatenate([o_pos[p_i], neg_o[n_i]], axis=0)
        cls_dst = np.concatenate([dsts[p_i], neg_dsts[n_i]], axis=0)

        # Transition dataset: factual masked edges + counterfactual flips + subset of null edges
        n_null_tr = min(len(n_i), max(1, len(p_i) // 3))
        ni_sub = n_i[:n_null_tr]
        tr_xv = np.concatenate([x_v_masked[p_i], f_xv_masked[f_i], neg_xv[ni_sub]], axis=0)
        tr_xv_full = np.concatenate([x_v_full[p_i], f_xv_full[f_i], neg_xv[ni_sub]], axis=0)
        tr_xu = np.concatenate([x_u[p_i], f_xu[f_i], neg_xu[ni_sub]], axis=0)
        tr_rel = np.concatenate([rels[p_i], f_rels[f_i], neg_rels[ni_sub]], axis=0)
        tr_anc = np.concatenate([ancs[p_i], f_ancs[f_i], neg_ancs[ni_sub]], axis=0)
        tr_o = np.concatenate([o_pos[p_i], f_o[f_i], np.zeros(n_null_tr, dtype=np.int64)], axis=0)
        tr_delta = np.concatenate([delta_true[p_i], d_flip_true[f_i], np.zeros(n_null_tr, dtype=np.float32)], axis=0)
        tr_dst = np.concatenate([dsts[p_i], f_dsts[f_i], neg_dsts[ni_sub]], axis=0)

        return {
            "cls_xv": cls_xv, "cls_xu": cls_xu, "cls_rel": cls_rel, "cls_anc": cls_anc, "cls_outcome": cls_o,
            "cls_dst": cls_dst,
            "tr_xv": tr_xv, "tr_xv_full": tr_xv_full, "tr_xu": tr_xu, "tr_rel": tr_rel,
            "tr_anc": tr_anc, "tr_outcome": tr_o, "tr_delta_eta": tr_delta, "tr_dst": tr_dst,
        }

    return pack(pos_tr, neg_tr, flip_tr), pack(pos_va, neg_va, flip_va)
