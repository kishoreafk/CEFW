"""Leakage-free offline masked-edge replay dataset builder.

Constructs exact training and validation tuples strictly from observed graph G_0
and the FROZEN base scorer f_hat (never touches unmeasured oracle pool U_0 or
private oracle labels).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from cefw_act.data.ego_cache import EgoSubgraphCache
from cefw_act.data.split_verifier import verify_disjoint_splits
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
    rng: np.random.Generator,
    max_pos_edges: int,
    neg_null_ratio: float,
    rel_types: Tuple[int, ...],
    include_counterfactual_flips: bool,
    tissue_matched_neg: bool,
    degree_matched_neg: bool,
    use_amp: bool,
) -> Dict[str, np.ndarray]:
    """Build replay tuples strictly for `split_dst_genes` using `split_edges` and `split_cache`."""
    allowed_set = set(int(g) for g in split_dst_genes)
    rel_type_set = set(rel_types)
    ego_dim = split_cache.ego_dim

    # Observed edges of the target relation(s) incident to split destination genes
    cand_idx = [
        i
        for i in range(len(split_edges))
        if int(split_edges.rel_type[i]) in rel_type_set and int(split_edges.dst[i]) in allowed_set
    ]
    rng.shuffle(cand_idx)
    if max_pos_edges >= 0 and len(cand_idx) > max_pos_edges:
        cand_idx = cand_idx[:max_pos_edges]
    cand_idx_arr = np.array(cand_idx, dtype=np.int64)

    n_pos = len(cand_idx_arr)
    if n_pos > 0:
        srcs = split_edges.src[cand_idx_arr]
        dsts = split_edges.dst[cand_idx_arr]
        rels = split_edges.rel_type[cand_idx_arr]
        ancs = split_edges.ancestry[cand_idx_arr]
        signs = split_edges.sign[cand_idx_arr]
        betas = split_edges.beta[cand_idx_arr]

        # Exact delta_eta when removing observed edge e from split graph:
        # delta_eta_true = eta(v; G) - eta(v; G \ {e})
        skip_list = [(int(s), int(r), int(a)) for s, r, a in zip(srcs, rels, ancs)]
        neg_deltas = exact_counterfactual_logit_shifts(
            scorer, split_cache, dsts.tolist(), skip_edges=skip_list, device=device, batch_size=512, use_amp=use_amp
        )
        delta_true = (-neg_deltas).astype(np.float32)

        x_v_masked = split_cache.get_masked_summaries(dsts, srcs, rels, ancs)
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
        f_extra = [
            (int(s), int(r), int(a), float(sg), float(bt))
            for s, r, a, sg, bt in zip(f_srcs, f_rels, f_ancs, f_signs, f_betas)
        ]
        d_swap = exact_counterfactual_logit_shifts(
            scorer,
            split_cache,
            f_dsts.tolist(),
            extra_edges=f_extra,
            skip_edges=f_skip,
            device=device,
            batch_size=512,
            use_amp=use_amp,
        )
        d_flip_true = (d_swap - neg_deltas[flip_sub]).astype(np.float32)

        f_xv_masked = x_v_masked[flip_sub]
        f_xu = x_u[flip_sub]
        f_xv_full = np.stack(
            [
                split_cache.get_swapped_summary(int(d), skip_edge=sk, extra_edge=ex)
                for d, ex, sk in zip(f_dsts, f_extra, f_skip)
            ],
            axis=0,
        )
        f_o = np.where(f_signs >= 0, 1, -1).astype(np.int64)
    else:
        f_srcs = np.zeros(0, dtype=np.int64)
        f_dsts = np.zeros(0, dtype=np.int64)
        f_xv_masked = np.zeros((0, ego_dim), dtype=np.float32)
        f_xv_full = np.zeros((0, ego_dim), dtype=np.float32)
        f_xu = np.zeros((0, ego_dim), dtype=np.float32)
        f_rels = np.zeros(0, dtype=np.int64)
        f_ancs = np.zeros(0, dtype=np.int64)
        f_o = np.zeros(0, dtype=np.int64)
        d_flip_true = np.zeros(0, dtype=np.float32)

    # Observed non-edges strictly targeting split_dst_genes, per target relation
    obs_key_set = set(
        zip(
            split_edges.src.tolist(),
            split_edges.dst.tolist(),
            split_edges.rel_type.tolist(),
            split_edges.ancestry.tolist(),
        )
    )
    t_lo, t_hi = tissue_range
    neg_srcs_list: List[int] = []
    neg_dsts_list: List[int] = []
    neg_rels_list: List[int] = []
    neg_ancs_list: List[int] = []

    if len(split_dst_genes) > 0:
        for rel_t in rel_types:
            rel_mask = rels == rel_t
            n_pos_rel = int(rel_mask.sum())
            if n_pos_rel == 0:
                if len(rel_types) == 1 and n_pos > 0:
                    n_neg_rel = max(1, int(n_pos * neg_null_ratio / max(1.0 - neg_null_ratio, 0.1)))
                else:
                    continue
            else:
                n_neg_rel = max(1, int(n_pos_rel * neg_null_ratio / max(1.0 - neg_null_ratio, 0.1)))

            rel_pos_srcs = srcs[rel_mask]
            if len(rel_pos_srcs) > 0:
                obs_srcs_u, obs_src_cnts = np.unique(rel_pos_srcs, return_counts=True)
                obs_src_probs = obs_src_cnts.astype(np.float64) / float(obs_src_cnts.sum())
            elif rel_t == REL_GENE_TISSUE and t_hi > t_lo:
                obs_srcs_u = np.arange(t_lo, t_hi, dtype=np.int64)
                obs_src_probs = np.full(len(obs_srcs_u), 1.0 / len(obs_srcs_u), dtype=np.float64)
            else:
                continue

            if degree_matched_neg:
                rel_pos_dsts = dsts[rel_mask]
                if len(rel_pos_dsts) > 0:
                    dst_u, dst_cnts = np.unique(rel_pos_dsts, return_counts=True)
                    dst_cnt_map = {int(g): float(c) for g, c in zip(dst_u, dst_cnts)}
                    dst_w = np.array([dst_cnt_map.get(int(g), 0.0) for g in split_dst_genes], dtype=np.float64)
                    if dst_w.sum() > 0.0:
                        dst_probs = dst_w / float(dst_w.sum())
                    else:
                        dst_probs = None
                else:
                    dst_probs = None
            else:
                dst_probs = None

            added_rel = 0
            attempts = 0
            max_attempts = max(n_neg_rel * 12, 64)
            while added_rel < n_neg_rel and attempts < max_attempts:
                attempts += 1
                if tissue_matched_neg or rel_t != REL_GENE_TISSUE:
                    s_id = int(rng.choice(obs_srcs_u, p=obs_src_probs))
                else:
                    s_id = int(rng.integers(t_lo, t_hi))
                if dst_probs is not None:
                    g_id = int(rng.choice(split_dst_genes, p=dst_probs))
                else:
                    g_id = int(split_dst_genes[rng.integers(0, len(split_dst_genes))])
                a_id = int(node_ancestry[s_id])
                if (s_id, g_id, rel_t, a_id) in obs_key_set:
                    continue
                obs_key_set.add((s_id, g_id, rel_t, a_id))
                neg_srcs_list.append(s_id)
                neg_dsts_list.append(g_id)
                neg_rels_list.append(rel_t)
                neg_ancs_list.append(a_id)
                added_rel += 1

    neg_srcs = np.array(neg_srcs_list, dtype=np.int64)
    neg_dsts = np.array(neg_dsts_list, dtype=np.int64)
    neg_rels = np.array(neg_rels_list, dtype=np.int64)
    neg_ancs = np.array(neg_ancs_list, dtype=np.int64)
    neg_o = np.zeros(len(neg_srcs), dtype=np.int64)
    neg_xv = (
        split_cache.get_ego_summaries(neg_dsts.tolist())
        if len(neg_dsts) > 0
        else np.zeros((0, ego_dim), dtype=np.float32)
    )
    neg_xu = (
        split_cache.get_ego_summaries(neg_srcs.tolist())
        if len(neg_srcs) > 0
        else np.zeros((0, ego_dim), dtype=np.float32)
    )

    p_i = rng.permutation(n_pos) if n_pos > 0 else np.zeros(0, dtype=np.int64)
    n_i = rng.permutation(len(neg_srcs)) if len(neg_srcs) > 0 else np.zeros(0, dtype=np.int64)
    f_i = rng.permutation(len(f_srcs)) if len(f_srcs) > 0 else np.zeros(0, dtype=np.int64)

    cls_src = np.concatenate([srcs[p_i], neg_srcs[n_i]], axis=0)
    cls_dst = np.concatenate([dsts[p_i], neg_dsts[n_i]], axis=0)
    cls_xv = np.concatenate([x_v_masked[p_i], neg_xv[n_i]], axis=0)
    cls_xu = np.concatenate([x_u[p_i], neg_xu[n_i]], axis=0)
    cls_rel = np.concatenate([rels[p_i], neg_rels[n_i]], axis=0)
    cls_anc = np.concatenate([ancs[p_i], neg_ancs[n_i]], axis=0)
    cls_o = np.concatenate([o_pos[p_i], neg_o[n_i]], axis=0)

    n_null_tr = min(len(n_i), max(1, len(p_i) // 3)) if len(p_i) > 0 else 0
    ni_sub = n_i[:n_null_tr]
    tr_src = np.concatenate([srcs[p_i], f_srcs[f_i], neg_srcs[ni_sub]], axis=0)
    tr_dst = np.concatenate([dsts[p_i], f_dsts[f_i], neg_dsts[ni_sub]], axis=0)
    tr_xv = np.concatenate([x_v_masked[p_i], f_xv_masked[f_i], neg_xv[ni_sub]], axis=0)
    tr_xv_full = np.concatenate([x_v_full[p_i], f_xv_full[f_i], neg_xv[ni_sub]], axis=0)
    tr_xu = np.concatenate([x_u[p_i], f_xu[f_i], neg_xu[ni_sub]], axis=0)
    tr_rel = np.concatenate([rels[p_i], f_rels[f_i], neg_rels[ni_sub]], axis=0)
    tr_anc = np.concatenate([ancs[p_i], f_ancs[f_i], neg_ancs[ni_sub]], axis=0)
    tr_o = np.concatenate([o_pos[p_i], f_o[f_i], np.zeros(n_null_tr, dtype=np.int64)], axis=0)
    tr_delta = np.concatenate(
        [delta_true[p_i], d_flip_true[f_i], np.zeros(n_null_tr, dtype=np.float32)], axis=0
    )

    dst_genes = np.unique(np.concatenate([cls_dst, tr_dst], axis=0))
    return {
        "dst_genes": dst_genes,
        "cls_src": cls_src,
        "cls_dst": cls_dst,
        "cls_xv": cls_xv,
        "cls_xu": cls_xu,
        "cls_rel": cls_rel,
        "cls_anc": cls_anc,
        "cls_outcome": cls_o,
        "tr_src": tr_src,
        "tr_dst": tr_dst,
        "tr_xv": tr_xv,
        "tr_xv_full": tr_xv_full,
        "tr_xu": tr_xu,
        "tr_rel": tr_rel,
        "tr_anc": tr_anc,
        "tr_outcome": tr_o,
        "tr_delta_eta": tr_delta,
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
    cal_frac: float = 0.0,
    return_cal_split: bool = False,
    target_rel_type: int = REL_GENE_TISSUE,
    target_rel_types: Optional[Sequence[int]] = None,
    include_counterfactual_flips: bool = True,
    tissue_matched_neg: bool = False,
    degree_matched_neg: bool = True,
    forbidden_genes: Optional[np.ndarray] = None,
    forbidden_dst_genes: Optional[np.ndarray] = None,
    use_amp: bool = True,
) -> Union[
    Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]],
    Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, np.ndarray]],
]:
    """Build exact masked-edge replay train/val (or train/val_select/val_cal) splits strictly from observed G_0.

    Partitions `allowed_dst_genes` deterministically into disjoint destination-gene splits
    BEFORE sampling edges, counterfactual flips, or negative non-edges. Training summaries
    and targets are built strictly from a train-only graph view excluding all target-relation
    edges incident to validation/calibration destination genes.
    """
    if return_cal_split and cal_frac == 0.0:
        cal_frac = 0.15
    use_three_way = return_cal_split or (cal_frac > 0.0)
    if not (0.0 <= val_frac < 1.0) or not (0.0 <= cal_frac < 1.0) or (val_frac + cal_frac >= 1.0):
        raise ValueError(
            f"Invalid replay split fractions: val_frac={val_frac}, cal_frac={cal_frac}; "
            "require 0 <= val_frac, cal_frac < 1 and val_frac + cal_frac < 1."
        )

    if forbidden_dst_genes is not None:
        verify_disjoint_splits(
            {"allowed_dst_genes": allowed_dst_genes, "forbidden_dst_genes": forbidden_dst_genes},
            require_non_empty=True,
            context="build_masked_edge_replay_data",
        )
    allowed_dst_genes = validate_allowed_genes(
        allowed_dst_genes, forbidden_genes, context="build_masked_edge_replay_data"
    )

    rel_types = (
        tuple(int(r) for r in target_rel_types)
        if target_rel_types is not None
        else (int(target_rel_type),)
    )

    rng = np.random.default_rng(seed)
    unique_allowed = np.unique(np.asarray(allowed_dst_genes, dtype=np.int64))
    perm_genes = rng.permutation(unique_allowed)
    n_genes = len(perm_genes)

    def _make_train_cache(heldout_dst_genes: np.ndarray) -> Tuple[EdgeArray, EgoSubgraphCache]:
        if len(heldout_dst_genes) > 0 and len(obs_edges) > 0:
            keep_train_mask = ~(
                np.isin(obs_edges.rel_type, list(rel_types))
                & np.isin(obs_edges.dst, heldout_dst_genes)
            )
            train_only_edges = obs_edges.subset(np.where(keep_train_mask)[0])
        else:
            train_only_edges = obs_edges.subset(np.arange(len(obs_edges)))

        base_cache = ego_cache
        zero_cols = getattr(ego_cache, "_zero_cols", None)
        while isinstance(getattr(base_cache, "_base", None), EgoSubgraphCache):
            base_cache = base_cache._base

        train_cache = EgoSubgraphCache(
            num_nodes=base_cache.num_nodes,
            node_features=base_cache.node_features,
            node_type=base_cache.node_type,
            node_ancestry=base_cache.node_ancestry,
            edges=train_only_edges,
            num_rel_types=base_cache.num_rel_types,
            max_neighbors_hop1=base_cache.max_h1,
            max_neighbors_hop2=base_cache.max_h2,
            causal_rel_types=(
                sorted(base_cache.causal_rel_types)
                if base_cache.causal_rel_types is not None
                else None
            ),
            device=base_cache.device,
            allow_anc_delta=base_cache.has_observed_anc1,
            summary_mask_feat_cols=base_cache.summary_mask_feat_cols or None,
        )
        if zero_cols is not None:
            from cefw_act.models.loto_calibration import MaskedEgoCacheProxy
            train_cache = MaskedEgoCacheProxy(train_cache, zero_cols)  # type: ignore[assignment]
        return train_only_edges, train_cache

    if use_three_way:
        if n_genes >= 3:
            nv = max(1, int(round(n_genes * val_frac))) if val_frac > 0.0 else 0
            nc = max(1, int(round(n_genes * cal_frac))) if cal_frac > 0.0 else 0
            if nv + nc >= n_genes:
                nv = max(1, (n_genes - 1) // 2) if val_frac > 0.0 else 0
                nc = max(1, n_genes - 1 - nv) if cal_frac > 0.0 else 0
        else:
            nv, nc = 0, 0

        val_sel_genes = np.sort(perm_genes[:nv])
        val_cal_genes = np.sort(perm_genes[nv : nv + nc])
        train_dst_genes = np.sort(perm_genes[nv + nc :])

        tr_rng = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))
        vs_rng = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))
        vc_rng = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))

        max_vs_pos = max(1, int(round(max_pos_edges * val_frac))) if nv > 0 and max_pos_edges > 0 else 0
        max_vc_pos = max(1, int(round(max_pos_edges * cal_frac))) if nc > 0 and max_pos_edges > 0 else 0
        max_tr_pos = max(0, max_pos_edges - max_vs_pos - max_vc_pos)

        heldout_all = np.union1d(val_sel_genes, val_cal_genes)
        train_only_edges, train_ego_cache = _make_train_cache(heldout_all)

        tr_pack = _build_split_replay_data(
            train_only_edges, train_ego_cache, scorer, train_dst_genes,
            tissue_range, node_ancestry, device, tr_rng, max_tr_pos, neg_null_ratio,
            rel_types, include_counterfactual_flips, tissue_matched_neg, degree_matched_neg, use_amp,
        )
        va_sel_pack = _build_split_replay_data(
            obs_edges, ego_cache, scorer, val_sel_genes,
            tissue_range, node_ancestry, device, vs_rng, max_vs_pos, neg_null_ratio,
            rel_types, include_counterfactual_flips, tissue_matched_neg, degree_matched_neg, use_amp,
        )
        va_cal_pack = _build_split_replay_data(
            obs_edges, ego_cache, scorer, val_cal_genes,
            tissue_range, node_ancestry, device, vc_rng, max_vc_pos, neg_null_ratio,
            rel_types, include_counterfactual_flips, tissue_matched_neg, degree_matched_neg, use_amp,
        )
        assert_disjoint_replay_splits(train=tr_pack, val_select=va_sel_pack, val_cal=va_cal_pack)
        return tr_pack, va_sel_pack, va_cal_pack

    # Backward-compatible two-way split (train, val) grouped deterministically by destination gene
    if n_genes > 1 and val_frac > 0.0:
        n_val_genes = max(1, int(round(n_genes * val_frac)))
        n_val_genes = min(n_val_genes, n_genes - 1)
    else:
        n_val_genes = 0

    val_dst_genes = np.sort(perm_genes[:n_val_genes])
    train_dst_genes = np.sort(perm_genes[n_val_genes:])

    tr_rng = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))
    va_rng = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))

    if n_val_genes > 0 and max_pos_edges > 0:
        max_va_pos = max(1, int(round(max_pos_edges * val_frac))) if max_pos_edges >= 2 else 0
        max_tr_pos = max(0, max_pos_edges - max_va_pos)
    else:
        max_va_pos = 0
        max_tr_pos = max_pos_edges

    train_only_edges, train_ego_cache = _make_train_cache(val_dst_genes)

    tr_pack = _build_split_replay_data(
        train_only_edges, train_ego_cache, scorer, train_dst_genes,
        tissue_range, node_ancestry, device, tr_rng, max_tr_pos, neg_null_ratio,
        rel_types, include_counterfactual_flips, tissue_matched_neg, degree_matched_neg, use_amp,
    )
    va_pack = _build_split_replay_data(
        obs_edges, ego_cache, scorer, val_dst_genes,
        tissue_range, node_ancestry, device, va_rng, max_va_pos, neg_null_ratio,
        rel_types, include_counterfactual_flips, tissue_matched_neg, degree_matched_neg, use_amp,
    )
    assert_disjoint_replay_splits(train=tr_pack, val=va_pack)
    return tr_pack, va_pack
