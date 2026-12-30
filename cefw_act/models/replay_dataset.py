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


def _build_split_replay_data(
    split_edges: EdgeArray,
    split_cache: EgoSubgraphCache,
    scorer: SignedHGTScorer,
    split_dst_genes: np.ndarray,
    tissue_range: Tuple[int, int],
    node_ancestry: np.ndarray,
    device: torch.device,
    rng: np.random.Generator,
    max_pos_edges: int,
    neg_null_ratio: float,
    target_rel_type: int,
    include_counterfactual_flips: bool,
    tissue_matched_neg: bool,
) -> Dict[str, np.ndarray]:
    """Construct replay classification and transition tuples strictly for one gene-disjoint split."""
    ego_dim = split_cache.ego_dim
    dst_set = set(int(g) for g in split_dst_genes)

    cand_idx = [
        i for i in range(len(split_edges))
        if int(split_edges.rel_type[i]) == target_rel_type and int(split_edges.dst[i]) in dst_set
    ]
    rng.shuffle(cand_idx)
    if len(cand_idx) > max_pos_edges:
        cand_idx = cand_idx[:max_pos_edges]
    cand_idx = np.array(cand_idx, dtype=np.int64)

    n_pos = len(cand_idx)
    if n_pos > 0:
        srcs = split_edges.src[cand_idx]
        dsts = split_edges.dst[cand_idx]
        rels = split_edges.rel_type[cand_idx]
        ancs = split_edges.ancestry[cand_idx]
        signs = split_edges.sign[cand_idx]
        betas = split_edges.beta[cand_idx]

        # Exact delta_eta when removing observed edge e from the split graph view:
        # delta_eta_true = eta(v; G) - eta(v; G \ {e})
        skip_list = [(int(s), int(r), int(a)) for s, r, a in zip(srcs, rels, ancs)]
        neg_deltas = exact_counterfactual_logit_shifts(
            scorer, split_cache, dsts.tolist(), skip_edges=skip_list, device=device, batch_size=128
        )
        delta_true = (-neg_deltas).astype(np.float32)

        x_v_masked = np.stack(
            [split_cache.get_masked_summary(int(d), int(s), int(r), int(a))
             for s, d, r, a in zip(srcs, dsts, rels, ancs)],
            axis=0,
        )
        x_v_full = split_cache.get_ego_summaries(dsts.tolist())
        x_u = split_cache.get_ego_summaries(srcs.tolist())
        o_pos = np.where(signs >= 0, 1, -1).astype(np.int64)
    else:
        srcs = np.zeros(0, dtype=np.int64)
        dsts = np.zeros(0, dtype=np.int64)
        rels = np.zeros(0, dtype=np.int64)
        ancs = np.zeros(0, dtype=np.int64)
        signs = np.zeros(0, dtype=np.float32)
        betas = np.zeros(0, dtype=np.float32)
        neg_deltas = np.zeros(0, dtype=np.float32)
        delta_true = np.zeros(0, dtype=np.float32)
        x_v_masked = np.zeros((0, ego_dim), dtype=np.float32)
        x_v_full = np.zeros((0, ego_dim), dtype=np.float32)
        x_u = np.zeros((0, ego_dim), dtype=np.float32)
        o_pos = np.zeros(0, dtype=np.int64)

    # Counterfactual sign-flipped edges evaluated on frozen scorer (for balanced +/-1 transition learning)
    if include_counterfactual_flips and n_pos > 0:
        flip_sub = np.arange(0, n_pos, 2)
        f_srcs = srcs[flip_sub]
        f_dsts = dsts[flip_sub]
        f_rels = rels[flip_sub]
        f_ancs = ancs[flip_sub]
        f_signs = -signs[flip_sub]
        f_betas = betas[flip_sub]

        f_skip = [(int(s), int(r), int(a)) for s, r, a in zip(f_srcs, f_rels, f_ancs)]
        f_extra = [(int(s), int(r), int(a), float(sg), float(bt))
                   for s, r, a, sg, bt in zip(f_srcs, f_rels, f_ancs, f_signs, f_betas)]
        d_swap = exact_counterfactual_logit_shifts(
            scorer, split_cache, f_dsts.tolist(),
            extra_edges=f_extra, skip_edges=f_skip, device=device, batch_size=128
        )
        d_flip_true = (d_swap - neg_deltas[flip_sub]).astype(np.float32)

        f_xv_masked = x_v_masked[flip_sub]
        f_xu = x_u[flip_sub]
        f_xv_full = np.stack(
            [split_cache.get_swapped_summary(int(d), skip_edge=sk, extra_edge=ex)
             for d, ex, sk in zip(f_dsts, f_extra, f_skip)],
            axis=0,
        )
        f_o = np.where(f_signs >= 0, 1, -1).astype(np.int64)
    else:
        f_dsts = np.zeros(0, dtype=np.int64)
        f_xv_masked = np.zeros((0, ego_dim), dtype=np.float32)
        f_xv_full = np.zeros((0, ego_dim), dtype=np.float32)
        f_xu = np.zeros((0, ego_dim), dtype=np.float32)
        f_rels = np.zeros(0, dtype=np.int64)
        f_ancs = np.zeros(0, dtype=np.int64)
        f_o = np.zeros(0, dtype=np.int64)
        d_flip_true = np.zeros(0, dtype=np.float32)

    # Observed non-edges strictly targeting split_dst_genes
    obs_key_set = set(
        zip(
            split_edges.src.tolist(),
            split_edges.dst.tolist(),
            split_edges.rel_type.tolist(),
            split_edges.ancestry.tolist(),
        )
    )
    n_neg = int(round(n_pos * neg_null_ratio / max(1.0 - neg_null_ratio, 0.1))) if len(split_dst_genes) > 0 else 0
    t_lo, t_hi = tissue_range
    t_choices = np.arange(t_lo, t_hi, dtype=np.int64)
    t_probs = None
    if tissue_matched_neg and len(t_choices) > 0 and n_pos > 0:
        t_counts = np.array([int(np.sum(srcs == t)) for t in t_choices], dtype=np.float64)
        if t_counts.sum() > 0:
            t_probs = t_counts / t_counts.sum()

    neg_srcs, neg_dsts, neg_ancs = [], [], []
    attempts = 0
    while len(neg_srcs) < n_neg and attempts < n_neg * 20 and len(t_choices) > 0:
        attempts += 1
        t_id = int(rng.choice(t_choices, p=t_probs)) if t_probs is not None else int(rng.integers(t_lo, t_hi))
        g_id = int(rng.choice(split_dst_genes))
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

    neg_srcs_arr = np.array(neg_srcs, dtype=np.int64)
    neg_dsts_arr = np.array(neg_dsts, dtype=np.int64)
    neg_rels = np.full(len(neg_srcs_arr), target_rel_type, dtype=np.int64)
    neg_ancs_arr = np.array(neg_ancs, dtype=np.int64)
    neg_o = np.zeros(len(neg_srcs_arr), dtype=np.int64)
    neg_xv = (
        split_cache.get_ego_summaries(neg_dsts_arr.tolist())
        if len(neg_dsts_arr) > 0
        else np.zeros((0, ego_dim), dtype=np.float32)
    )
    neg_xu = (
        split_cache.get_ego_summaries(neg_srcs_arr.tolist())
        if len(neg_srcs_arr) > 0
        else np.zeros((0, ego_dim), dtype=np.float32)
    )

    cls_xv = np.concatenate([x_v_masked, neg_xv], axis=0)
    cls_xu = np.concatenate([x_u, neg_xu], axis=0)
    cls_rel = np.concatenate([rels, neg_rels], axis=0)
    cls_anc = np.concatenate([ancs, neg_ancs_arr], axis=0)
    cls_o = np.concatenate([o_pos, neg_o], axis=0)
    cls_dst = np.concatenate([dsts, neg_dsts_arr], axis=0)

    n_null_tr = min(len(neg_srcs_arr), max(1, n_pos // 3)) if n_pos > 0 else 0
    tr_xv = np.concatenate([x_v_masked, f_xv_masked, neg_xv[:n_null_tr]], axis=0)
    tr_xv_full = np.concatenate([x_v_full, f_xv_full, neg_xv[:n_null_tr]], axis=0)
    tr_xu = np.concatenate([x_u, f_xu, neg_xu[:n_null_tr]], axis=0)
    tr_rel = np.concatenate([rels, f_rels, neg_rels[:n_null_tr]], axis=0)
    tr_anc = np.concatenate([ancs, f_ancs, neg_ancs_arr[:n_null_tr]], axis=0)
    tr_o = np.concatenate([o_pos, f_o, np.zeros(n_null_tr, dtype=np.int64)], axis=0)
    tr_delta = np.concatenate([delta_true, d_flip_true, np.zeros(n_null_tr, dtype=np.float32)], axis=0)
    tr_dst = np.concatenate([dsts, f_dsts, neg_dsts_arr[:n_null_tr]], axis=0)

    return {
        "cls_xv": cls_xv, "cls_xu": cls_xu, "cls_rel": cls_rel, "cls_anc": cls_anc, "cls_outcome": cls_o,
        "cls_dst": cls_dst,
        "tr_xv": tr_xv, "tr_xv_full": tr_xv_full, "tr_xu": tr_xu, "tr_rel": tr_rel,
        "tr_anc": tr_anc, "tr_outcome": tr_o, "tr_delta_eta": tr_delta,
        "tr_dst": tr_dst,
        "dst_genes": split_dst_genes.copy(),
    }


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
    include_counterfactual_flips: bool = True,
    tissue_matched_neg: bool = False,
    forbidden_genes: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Build exact masked-edge replay train/val splits strictly from observed G_0.

    Partitions `allowed_dst_genes` deterministically into disjoint `train_dst_genes`
    and `val_dst_genes` before sampling edges, counterfactual flips, or negative
    non-edges. Training summaries and targets are built strictly from a train-only
    graph view excluding all `target_rel_type` edges incident to `val_dst_genes`.

    Also returns exact delta_eta shifts evaluated via the frozen SignedHGTScorer on
    bounded 2-hop ego-subgraphs (zero full-graph re-encoding, zero oracle leakage).
    When tissue_matched_neg=True, samples unobserved non-edges per observed tissue
    proportional to that tissue's observed positive frequency, preventing tissue-density
    prior shortcuts in h_psi (e.g. sparse van_de_Bunt_islet on T2D).
    When forbidden_genes is provided, raises ValueError if allowed_dst_genes overlaps
    forbidden_genes. Train/val splits are grouped deterministically by destination gene.
    """
    allowed_dst_genes = validate_allowed_genes(
        allowed_dst_genes, forbidden_genes, context="build_masked_edge_replay_data"
    )
    rng = np.random.default_rng(seed)
    unique_allowed = np.unique(np.asarray(allowed_dst_genes, dtype=np.int64))
    perm_genes = rng.permutation(unique_allowed)
    n_genes = len(perm_genes)
    if n_genes > 1 and val_frac > 0.0:
        n_val_genes = max(1, int(round(n_genes * val_frac)))
        n_val_genes = min(n_val_genes, n_genes - 1)
    else:
        n_val_genes = 0

    val_dst_genes = np.sort(perm_genes[:n_val_genes])
    train_dst_genes = np.sort(perm_genes[n_val_genes:])

    # Independent RNG streams per split so validation perturbations never affect train sampling
    tr_seed, va_seed = int(rng.integers(0, 2**31 - 1)), int(rng.integers(0, 2**31 - 1))
    tr_rng = np.random.default_rng(tr_seed)
    va_rng = np.random.default_rng(va_seed)

    # Cap positive edges per split proportionally while preserving total <= max_pos_edges
    if n_val_genes > 0 and max_pos_edges > 0:
        max_va_pos = max(1, int(round(max_pos_edges * val_frac))) if max_pos_edges >= 2 else 0
        max_tr_pos = max(0, max_pos_edges - max_va_pos)
    else:
        max_va_pos = 0
        max_tr_pos = max_pos_edges

    # Build a train-only graph view excluding all target-relation edges incident to val_dst_genes
    if len(val_dst_genes) > 0 and len(obs_edges) > 0:
        keep_train_mask = ~(
            (obs_edges.rel_type == target_rel_type)
            & np.isin(obs_edges.dst, val_dst_genes)
        )
        train_only_edges = obs_edges.subset(np.where(keep_train_mask)[0])
    else:
        train_only_edges = obs_edges.subset(np.arange(len(obs_edges)))

    train_ego_cache = EgoSubgraphCache(
        num_nodes=ego_cache.num_nodes,
        node_features=ego_cache.node_features,
        node_type=ego_cache.node_type,
        node_ancestry=ego_cache.node_ancestry,
        edges=train_only_edges,
        num_rel_types=ego_cache.num_rel_types,
        max_neighbors_hop1=ego_cache.max_h1,
        max_neighbors_hop2=ego_cache.max_h2,
        causal_rel_types=(
            sorted(ego_cache.causal_rel_types)
            if ego_cache.causal_rel_types is not None
            else None
        ),
        summary_mask_feat_cols=ego_cache.summary_mask_feat_cols,
    )

    tr_data = _build_split_replay_data(
        split_edges=train_only_edges,
        split_cache=train_ego_cache,
        scorer=scorer,
        split_dst_genes=train_dst_genes,
        tissue_range=tissue_range,
        node_ancestry=node_ancestry,
        device=device,
        rng=tr_rng,
        max_pos_edges=max_tr_pos,
        neg_null_ratio=neg_null_ratio,
        target_rel_type=target_rel_type,
        include_counterfactual_flips=include_counterfactual_flips,
        tissue_matched_neg=tissue_matched_neg,
    )
    va_data = _build_split_replay_data(
        split_edges=obs_edges,
        split_cache=ego_cache,
        scorer=scorer,
        split_dst_genes=val_dst_genes,
        tissue_range=tissue_range,
        node_ancestry=node_ancestry,
        device=device,
        rng=va_rng,
        max_pos_edges=max_va_pos,
        neg_null_ratio=neg_null_ratio,
        target_rel_type=target_rel_type,
        include_counterfactual_flips=include_counterfactual_flips,
        tissue_matched_neg=tissue_matched_neg,
    )
    return tr_data, va_data
