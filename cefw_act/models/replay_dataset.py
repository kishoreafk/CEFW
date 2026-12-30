"""Leakage-free offline masked-edge replay dataset builder.

Constructs exact training and validation tuples strictly from observed graph G_0
and the FROZEN base scorer f_hat (never touches unmeasured oracle pool U_0 or
private oracle labels).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch

from cefw_act.data.ego_cache import EgoSubgraphCache
from cefw_act.data.splits import assert_disjoint_replay_splits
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
    seed: int = 42,
    max_pos_edges: int = 2400,
    neg_null_ratio: float = 0.35,
    val_frac: float = 0.20,
    cal_frac: float = 0.0,
    return_cal_split: bool = False,
    target_rel_type: int = REL_GENE_TISSUE,
    include_counterfactual_flips: bool = True,
    tissue_matched_neg: bool = False,
    forbidden_genes: Optional[np.ndarray] = None,
) -> Union[
    Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]],
    Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, np.ndarray]],
]:
    """Build exact masked-edge replay splits strictly from observed G_0.

    When cal_frac > 0 or return_cal_split=True, returns a deterministic three-way
    split (train, val_select, val_cal) grouped by destination gene with
    counterfactual flips aligned to their parent split and zero edge/gene overlap.
    Otherwise returns a backward-compatible two-way (train, val) split.

    Also returns exact delta_eta shifts evaluated via the frozen SignedHGTScorer on
    bounded 2-hop ego-subgraphs (zero full-graph re-encoding, zero oracle leakage).
    When tissue_matched_neg=True, samples unobserved non-edges per observed tissue
    proportional to that tissue's observed positive frequency, preventing tissue-density
    prior shortcuts in h_psi (e.g. sparse van_de_Bunt_islet on T2D).
    When forbidden_genes is provided, raises ValueError if allowed_dst_genes overlaps
    forbidden_genes. Train/val splits are grouped deterministically by destination gene.
    """
    if return_cal_split and cal_frac == 0.0:
        cal_frac = 0.15
    use_three_way = return_cal_split or (cal_frac > 0.0)
    if not (0.0 <= val_frac < 1.0) or not (0.0 <= cal_frac < 1.0) or (val_frac + cal_frac >= 1.0):
        raise ValueError(
            f"Invalid replay split fractions: val_frac={val_frac}, cal_frac={cal_frac}; "
            "require 0 <= val_frac, cal_frac < 1 and val_frac + cal_frac < 1."
        )
    allowed_dst_genes = validate_allowed_genes(
        allowed_dst_genes, forbidden_genes, context="build_masked_edge_replay_data"
    )
    rng = np.random.default_rng(seed)
    allowed_set = set(int(g) for g in allowed_dst_genes)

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
        flip_sub = np.zeros(0, dtype=np.int64)
        f_srcs = np.zeros(0, dtype=np.int64)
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
        obs_key_set.add((t_id, g_id, target_rel_type, a_id))
        neg_srcs.append(t_id); neg_dsts.append(g_id); neg_ancs.append(a_id)

    neg_srcs = np.array(neg_srcs, dtype=np.int64)
    neg_dsts = np.array(neg_dsts, dtype=np.int64)
    neg_rels = np.full(len(neg_srcs), target_rel_type, dtype=np.int64)
    neg_ancs = np.array(neg_ancs, dtype=np.int64)
    neg_o = np.zeros(len(neg_srcs), dtype=np.int64)
    neg_xv = ego_cache.get_ego_summaries(neg_dsts.tolist()) if len(neg_dsts) > 0 else np.zeros((0, ego_cache.ego_dim), dtype=np.float32)
    neg_xu = ego_cache.get_ego_summaries(neg_srcs.tolist()) if len(neg_srcs) > 0 else np.zeros((0, ego_cache.ego_dim), dtype=np.float32)

    def pack(p_i, n_i, f_i) -> Dict[str, np.ndarray]:
        cls_src = np.concatenate([srcs[p_i], neg_srcs[n_i]], axis=0)
        cls_dst = np.concatenate([dsts[p_i], neg_dsts[n_i]], axis=0)
        cls_xv = np.concatenate([x_v_masked[p_i], neg_xv[n_i]], axis=0)
        cls_xu = np.concatenate([x_u[p_i], neg_xu[n_i]], axis=0)
        cls_rel = np.concatenate([rels[p_i], neg_rels[n_i]], axis=0)
        cls_anc = np.concatenate([ancs[p_i], neg_ancs[n_i]], axis=0)
        cls_o = np.concatenate([o_pos[p_i], neg_o[n_i]], axis=0)

        # Transition dataset: factual masked edges + counterfactual flips + subset of null edges
        n_null_tr = min(len(n_i), max(1, len(p_i) // 3))
        ni_sub = n_i[:n_null_tr]
        tr_src = np.concatenate([srcs[p_i], f_srcs[f_i], neg_srcs[ni_sub]], axis=0)
        tr_dst = np.concatenate([dsts[p_i], f_dsts[f_i], neg_dsts[ni_sub]], axis=0)
        tr_xv = np.concatenate([x_v_masked[p_i], f_xv_masked[f_i], neg_xv[ni_sub]], axis=0)
        tr_xv_full = np.concatenate([x_v_full[p_i], f_xv_full[f_i], neg_xv[ni_sub]], axis=0)
        tr_xu = np.concatenate([x_u[p_i], f_xu[f_i], neg_xu[ni_sub]], axis=0)
        tr_rel = np.concatenate([rels[p_i], f_rels[f_i], neg_rels[ni_sub]], axis=0)
        tr_anc = np.concatenate([ancs[p_i], f_ancs[f_i], neg_ancs[ni_sub]], axis=0)
        tr_o = np.concatenate([o_pos[p_i], f_o[f_i], np.zeros(n_null_tr, dtype=np.int64)], axis=0)
        tr_delta = np.concatenate([delta_true[p_i], d_flip_true[f_i], np.zeros(n_null_tr, dtype=np.float32)], axis=0)

        return {
            "cls_src": cls_src, "cls_dst": cls_dst,
            "cls_xv": cls_xv, "cls_xu": cls_xu, "cls_rel": cls_rel, "cls_anc": cls_anc, "cls_outcome": cls_o,
            "tr_src": tr_src, "tr_dst": tr_dst,
            "tr_xv": tr_xv, "tr_xv_full": tr_xv_full, "tr_xu": tr_xu, "tr_rel": tr_rel,
            "tr_anc": tr_anc, "tr_outcome": tr_o, "tr_delta_eta": tr_delta,
        }

    # Split pos, neg, and counterfactual flips deterministically by destination gene
    # so all records (including counterfactual flips) for a given destination gene
    # stay strictly in one split with zero gene or edge overlap.
    pos_genes = np.unique(dsts)
    neg_only_genes = np.setdiff1d(np.unique(neg_dsts), pos_genes, assume_unique=True)

    if use_three_way:
        val_sel_gene_set: set[int] = set()
        val_cal_gene_set: set[int] = set()

        def _assign_genes_3(genes_arr: np.ndarray) -> None:
            n_g = len(genes_arr)
            if n_g < 3:
                return
            perm = rng.permutation(genes_arr)
            nv = max(1, int(round(n_g * val_frac))) if val_frac > 0.0 else 0
            nc = max(1, int(round(n_g * cal_frac))) if cal_frac > 0.0 else 0
            if nv + nc >= n_g:
                nv = max(1, (n_g - 1) // 2) if val_frac > 0.0 else 0
                nc = max(1, n_g - 1 - nv) if cal_frac > 0.0 else 0
            val_sel_gene_set.update(int(g) for g in perm[:nv])
            val_cal_gene_set.update(int(g) for g in perm[nv : nv + nc])

        _assign_genes_3(pos_genes)
        _assign_genes_3(neg_only_genes)

        def _split_by_gene_3(dst_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            if len(dst_arr) == 0:
                empty = np.zeros(0, dtype=np.int64)
                return empty, empty, empty
            is_sel = np.array([int(d) in val_sel_gene_set for d in dst_arr], dtype=bool)
            is_cal = np.array([int(d) in val_cal_gene_set for d in dst_arr], dtype=bool)
            is_tr = ~(is_sel | is_cal)
            return (
                rng.permutation(np.where(is_tr)[0]),
                rng.permutation(np.where(is_sel)[0]),
                rng.permutation(np.where(is_cal)[0]),
            )

        pos_tr, pos_va_sel, pos_va_cal = _split_by_gene_3(dsts)
        neg_tr, neg_va_sel, neg_va_cal = _split_by_gene_3(neg_dsts)
        if include_counterfactual_flips and n_pos > 0:
            flip_tr, flip_va_sel, flip_va_cal = _split_by_gene_3(f_dsts)
        else:
            flip_tr = np.zeros(0, dtype=np.int64)
            flip_va_sel = np.zeros(0, dtype=np.int64)
            flip_va_cal = np.zeros(0, dtype=np.int64)

        tr_pack = pack(pos_tr, neg_tr, flip_tr)
        va_sel_pack = pack(pos_va_sel, neg_va_sel, flip_va_sel)
        va_cal_pack = pack(pos_va_cal, neg_va_cal, flip_va_cal)
        assert_disjoint_replay_splits(train=tr_pack, val_select=va_sel_pack, val_cal=va_cal_pack)
        return tr_pack, va_sel_pack, va_cal_pack

    # Backward-compatible two-way split (train, val) grouped deterministically by destination gene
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
        flip_tr = np.zeros(0, dtype=np.int64)
        flip_va = np.zeros(0, dtype=np.int64)

    tr_pack = pack(pos_tr, neg_tr, flip_tr)
    va_pack = pack(pos_va, neg_va, flip_va)
    assert_disjoint_replay_splits(train=tr_pack, val=va_pack)
    return tr_pack, va_pack
