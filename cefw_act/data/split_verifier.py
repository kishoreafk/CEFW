"""Shared runtime split-integrity, key-uniqueness, and leakage verifier for CEFW-Act.

All checks use explicit ``if ...: raise AssertionError(...)`` statements so they are
never stripped under ``python -O``, execute in milliseconds with zero RNG side-effects,
and raise clear diagnostic messages on any split overlap, duplicate key, held-out
tissue leak, or post-query edge-isolation violation.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Set, Tuple

import numpy as np


_PACK_MAX_ID = (1 << 24) - 1
_PACK_MAX_SMALL = (1 << 8) - 1


def _as_1d_int_array(values: Any, name: str, ctx: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.int64)
    if arr.ndim != 1:
        raise AssertionError(
            f"{ctx}split '{name}' must be 1D, got shape {arr.shape}"
        )
    return arr


def verify_disjoint_splits(
    splits: Mapping[str, Any],
    *,
    require_non_empty: bool = True,
    num_items: Optional[int] = None,
    context: str = "",
) -> Dict[str, int]:
    """Verify non-emptiness, internal uniqueness, bounds, and pairwise disjointness."""
    ctx = f"[{context}] " if context else ""
    if not splits:
        raise AssertionError(f"{ctx}no splits provided for verification")

    arrays: Dict[str, np.ndarray] = {}
    sets: Dict[str, Set[int]] = {}
    counts: Dict[str, int] = {}

    for name, raw in splits.items():
        if raw is None:
            continue
        arr = _as_1d_int_array(raw, name, ctx)
        n = int(arr.shape[0])
        if require_non_empty and n == 0:
            raise AssertionError(f"{ctx}split '{name}' must be non-empty")
        if num_items is not None and n > 0:
            lo = int(arr.min())
            hi = int(arr.max())
            if lo < 0 or hi >= int(num_items):
                raise AssertionError(
                    f"{ctx}split '{name}' contains out-of-range index "
                    f"[{lo}, {hi}] for num_items={num_items}"
                )
        s = set(arr.tolist())
        if len(s) != n:
            raise AssertionError(
                f"{ctx}split '{name}' contains {n - len(s)} duplicate item(s)"
            )
        arrays[name] = arr
        sets[name] = s
        counts[name] = n

    names = list(sets.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            na, nb = names[i], names[j]
            overlap = sets[na] & sets[nb]
            if overlap:
                sample = sorted(overlap)[:5]
                raise AssertionError(
                    f"{ctx}split overlap detected between '{na}' and '{nb}': "
                    f"{len(overlap)} shared item(s), sample={sample}"
                )
    return counts


def verify_gene_splits(
    train_genes: Any,
    cal_genes: Any,
    cand_genes: Any,
    val_genes: Any = None,
    *,
    num_genes: Optional[int] = None,
    context: str = "",
) -> Dict[str, int]:
    """Verify pairwise disjointness and non-emptiness across train/val/cal/cand genes."""
    splits: Dict[str, Any] = {"train_genes": train_genes}
    if val_genes is not None:
        splits["val_genes"] = val_genes
    splits["cal_genes"] = cal_genes
    splits["cand_genes"] = cand_genes
    return verify_disjoint_splits(
        splits,
        require_non_empty=True,
        num_items=num_genes,
        context=context,
    )


def assert_unique_keys(
    df: Any,
    key_col: str,
    *,
    name: str = "table",
) -> None:
    """Assert that a Polars DataFrame has non-null, unique values in ``key_col``."""
    if key_col not in df.columns:
        raise AssertionError(f"[{name}] missing required key column '{key_col}'")
    n_rows = int(df.height)
    n_null = int(df[key_col].null_count())
    if n_null > 0:
        raise AssertionError(
            f"[{name}] key column '{key_col}' contains {n_null} null value(s)"
        )
    n_unique = int(df[key_col].n_unique())
    if n_rows != n_unique:
        raise AssertionError(
            f"[{name}] duplicate keys detected in '{key_col}': "
            f"{n_rows - n_unique} duplicate row(s) across {n_rows} rows"
        )


def deduplicate_by_key(
    df: Any,
    key_col: str,
    *,
    sort_by: Optional[Sequence[str]] = None,
    descending: Optional[Sequence[bool]] = None,
    name: str = "table",
) -> Any:
    """Deterministically sort, deduplicate on ``key_col``, and assert uniqueness."""
    if key_col not in df.columns:
        raise AssertionError(f"[{name}] missing required key column '{key_col}'")

    if sort_by is not None:
        order_cols = [c for c in sort_by if c in df.columns]
    else:
        order_cols = [key_col]

    if key_col not in order_cols:
        order_cols = [key_col] + order_cols

    if descending is not None and len(descending) == len(order_cols):
        desc_flags = list(descending)
    else:
        desc_flags = [False] * len(order_cols)

    if order_cols:
        df_sorted = df.sort(order_cols, descending=desc_flags, nulls_last=True)
    else:
        df_sorted = df

    deduped = df_sorted.unique(subset=[key_col], keep="first", maintain_order=True)
    assert_unique_keys(deduped, key_col, name=name)
    return deduped


def _can_pack_edge_keys(
    src: np.ndarray,
    dst: np.ndarray,
    rel: np.ndarray,
    anc: np.ndarray,
) -> bool:
    if len(src) == 0:
        return True
    return (
        int(src.min()) >= 0
        and int(src.max()) <= _PACK_MAX_ID
        and int(dst.min()) >= 0
        and int(dst.max()) <= _PACK_MAX_ID
        and int(rel.min()) >= 0
        and int(rel.max()) <= _PACK_MAX_SMALL
        and int(anc.min()) >= 0
        and int(anc.max()) <= _PACK_MAX_SMALL
    )


def _pack_edge_keys(
    src: np.ndarray,
    dst: np.ndarray,
    rel: np.ndarray,
    anc: np.ndarray,
) -> np.ndarray:
    return (
        (src.astype(np.uint64) << np.uint64(40))
        | (dst.astype(np.uint64) << np.uint64(16))
        | (rel.astype(np.uint64) << np.uint64(8))
        | anc.astype(np.uint64)
    )


def _edge_key_set(
    src: np.ndarray,
    dst: np.ndarray,
    rel: np.ndarray,
    anc: np.ndarray,
) -> Set[Tuple[int, int, int, int]]:
    return set(zip(src.tolist(), dst.tolist(), rel.tolist(), anc.tolist()))


def _get_heldout_source_ids(oracle: Any) -> Set[int]:
    """Return held-out tissue (and optional CSA panel) source node IDs for real oracles."""
    heldout_sources: Set[int] = set()
    heldout_tissues = getattr(oracle, "heldout_tissues", None)
    all_tissues = getattr(oracle, "all_tissues", None)
    tissue_offset = getattr(oracle, "tissue_offset", None)
    if heldout_tissues and all_tissues is not None and tissue_offset is not None:
        t_to_nid = {t: int(tissue_offset) + i for i, t in enumerate(all_tissues)}
        for t in heldout_tissues:
            if t in t_to_nid:
                heldout_sources.add(t_to_nid[t])
    csa_panel_id = getattr(oracle, "csa_panel_id", None)
    if csa_panel_id is not None:
        heldout_sources.add(int(csa_panel_id))
    return heldout_sources


def verify_oracle_integrity(
    oracle: Any,
    *,
    train_fit_genes: Any = None,
    val_genes: Any = None,
    context: str = "",
) -> Dict[str, int]:
    """Verify split disjointness, unique gene IDs, held-out tissue isolation, and edge separation."""
    ctx = context or oracle.__class__.__name__
    prefix = f"[{ctx}] "

    num_genes = int(oracle.num_genes)

    # 1. Verify gene_ids uniqueness when present (real-data oracles)
    gene_ids = getattr(oracle, "gene_ids", None)
    if gene_ids is not None:
        if len(gene_ids) != num_genes:
            raise AssertionError(
                f"{prefix}len(gene_ids)={len(gene_ids)} != num_genes={num_genes}"
            )
        n_unique_gids = len(set(gene_ids))
        if n_unique_gids != len(gene_ids):
            raise AssertionError(
                f"{prefix}duplicate targetId/gene_id detected in oracle.gene_ids: "
                f"{len(gene_ids) - n_unique_gids} duplicate(s)"
            )

    # 2. Verify pairwise disjointness and non-emptiness across train / [val] / cal / cand
    if train_fit_genes is not None or val_genes is not None:
        if train_fit_genes is None or val_genes is None:
            raise AssertionError(
                f"{prefix}both train_fit_genes and val_genes must be provided together"
            )
        counts = verify_gene_splits(
            train_fit_genes,
            oracle.cal_genes,
            oracle.cand_genes,
            val_genes=val_genes,
            num_genes=num_genes,
            context=ctx,
        )
        tr_union = set(np.asarray(train_fit_genes, dtype=np.int64).tolist()) | set(
            np.asarray(val_genes, dtype=np.int64).tolist()
        )
        tr_all = set(np.asarray(oracle.train_genes, dtype=np.int64).tolist())
        if not tr_union.issubset(tr_all):
            extra = sorted(tr_union - tr_all)[:5]
            raise AssertionError(
                f"{prefix}train_fit_genes/val_genes contain genes outside oracle.train_genes: {extra}"
            )
    else:
        counts = verify_gene_splits(
            oracle.train_genes,
            oracle.cal_genes,
            oracle.cand_genes,
            num_genes=num_genes,
            context=ctx,
        )

    # 3. Verify all query-pool destinations belong strictly to cand_genes
    cand_arr = np.asarray(oracle.cand_genes, dtype=np.int64)
    q_src = np.asarray(oracle._q_src, dtype=np.int64)
    q_dst = np.asarray(oracle._q_dst, dtype=np.int64)
    q_rel = np.asarray(oracle._q_rel, dtype=np.int64)
    q_anc = np.asarray(oracle._q_anc, dtype=np.int64)
    q_mask = np.asarray(oracle._queried_mask, dtype=bool)
    q_out = np.asarray(oracle._oracle_outcome, dtype=np.int64)

    if len(q_dst) > 0:
        bad_q_dst = ~np.isin(q_dst, cand_arr)
        if np.any(bad_q_dst):
            bad_sample = q_dst[bad_q_dst][:5].tolist()
            raise AssertionError(
                f"{prefix}oracle query pool contains destination genes outside cand_genes: {bad_sample}"
            )

    obs = oracle.obs_edges
    obs_src = np.asarray(obs.src, dtype=np.int64)
    obs_dst = np.asarray(obs.dst, dtype=np.int64)
    obs_rel = np.asarray(obs.rel_type, dtype=np.int64)
    obs_anc = np.asarray(obs.ancestry, dtype=np.int64)

    # 4. Verify unqueried vs queried edge separation between obs_edges and U_t
    unmeasured = ~q_mask
    queried_non_null = q_mask & (q_out != 0)
    queried_null = q_mask & (q_out == 0)

    use_packed = _can_pack_edge_keys(obs_src, obs_dst, obs_rel, obs_anc) and _can_pack_edge_keys(
        q_src, q_dst, q_rel, q_anc
    )

    if use_packed:
        obs_packed = _pack_edge_keys(obs_src, obs_dst, obs_rel, obs_anc)
        if np.any(unmeasured):
            unm_packed = _pack_edge_keys(
                q_src[unmeasured], q_dst[unmeasured], q_rel[unmeasured], q_anc[unmeasured]
            )
            leaked = np.isin(unm_packed, obs_packed)
            if np.any(leaked):
                idx = int(np.where(unmeasured)[0][np.where(leaked)[0][0]])
                key = (int(q_src[idx]), int(q_dst[idx]), int(q_rel[idx]), int(q_anc[idx]))
                raise AssertionError(
                    f"{prefix}LEAKAGE DETECTED: {int(leaked.sum())} unqueried candidate edge(s) "
                    f"present in obs_edges, e.g. {key}"
                )
        if np.any(queried_non_null):
            qnn_packed = _pack_edge_keys(
                q_src[queried_non_null],
                q_dst[queried_non_null],
                q_rel[queried_non_null],
                q_anc[queried_non_null],
            )
            missing = ~np.isin(qnn_packed, obs_packed)
            if np.any(missing):
                idx = int(np.where(queried_non_null)[0][np.where(missing)[0][0]])
                key = (int(q_src[idx]), int(q_dst[idx]), int(q_rel[idx]), int(q_anc[idx]))
                raise AssertionError(
                    f"{prefix}post-query invariant violated: {int(missing.sum())} queried non-null "
                    f"edge(s) missing from obs_edges, e.g. {key}"
                )
        if np.any(queried_null):
            qnull_packed = _pack_edge_keys(
                q_src[queried_null], q_dst[queried_null], q_rel[queried_null], q_anc[queried_null]
            )
            spurious = np.isin(qnull_packed, obs_packed)
            if np.any(spurious):
                idx = int(np.where(queried_null)[0][np.where(spurious)[0][0]])
                key = (int(q_src[idx]), int(q_dst[idx]), int(q_rel[idx]), int(q_anc[idx]))
                raise AssertionError(
                    f"{prefix}post-query invariant violated: {int(spurious.sum())} queried null "
                    f"edge(s) unexpectedly present in obs_edges, e.g. {key}"
                )
    else:
        obs_keys = _edge_key_set(obs_src, obs_dst, obs_rel, obs_anc)
        for i in np.where(unmeasured)[0]:
            key = (int(q_src[i]), int(q_dst[i]), int(q_rel[i]), int(q_anc[i]))
            if key in obs_keys:
                raise AssertionError(
                    f"{prefix}LEAKAGE DETECTED: unqueried edge {key} present in obs_edges"
                )
        for i in np.where(queried_non_null)[0]:
            key = (int(q_src[i]), int(q_dst[i]), int(q_rel[i]), int(q_anc[i]))
            if key not in obs_keys:
                raise AssertionError(
                    f"{prefix}post-query invariant violated: queried non-null edge {key} missing from obs_edges"
                )
        for i in np.where(queried_null)[0]:
            key = (int(q_src[i]), int(q_dst[i]), int(q_rel[i]), int(q_anc[i]))
            if key in obs_keys:
                raise AssertionError(
                    f"{prefix}post-query invariant violated: queried null edge {key} present in obs_edges"
                )

    # 5. Verify held-out tissue (and CSA panel) absence on train_genes and cal_genes,
    #    and ensure any held-out source edge in obs_edges came strictly from queried non-null U_t.
    heldout_sources = _get_heldout_source_ids(oracle)
    if heldout_sources and len(obs_src) > 0:
        hs_arr = np.array(sorted(heldout_sources), dtype=np.int64)
        from_heldout = np.isin(obs_src, hs_arr)
        if np.any(from_heldout):
            tr_cal = np.concatenate(
                [
                    np.asarray(oracle.train_genes, dtype=np.int64),
                    np.asarray(oracle.cal_genes, dtype=np.int64),
                ]
            )
            bad_tr_cal = from_heldout & np.isin(obs_dst, tr_cal)
            if np.any(bad_tr_cal):
                idx = int(np.where(bad_tr_cal)[0][0])
                raise AssertionError(
                    f"{prefix}HELD-OUT TISSUE LEAKAGE DETECTED: {int(bad_tr_cal.sum())} edge(s) "
                    f"from held-out source(s) incident to train_genes/cal_genes, "
                    f"e.g. (src={int(obs_src[idx])}, dst={int(obs_dst[idx])})"
                )

            # Any remaining held-out source edge must be a queried non-null edge in U_t
            if use_packed:
                obs_ho_packed = _pack_edge_keys(
                    obs_src[from_heldout],
                    obs_dst[from_heldout],
                    obs_rel[from_heldout],
                    obs_anc[from_heldout],
                )
                if np.any(queried_non_null):
                    qnn_packed = _pack_edge_keys(
                        q_src[queried_non_null],
                        q_dst[queried_non_null],
                        q_rel[queried_non_null],
                        q_anc[queried_non_null],
                    )
                    unauth = ~np.isin(obs_ho_packed, qnn_packed)
                else:
                    unauth = np.ones(len(obs_ho_packed), dtype=bool)
                if np.any(unauth):
                    ho_idx = int(np.where(from_heldout)[0][np.where(unauth)[0][0]])
                    raise AssertionError(
                        f"{prefix}HELD-OUT TISSUE LEAKAGE DETECTED: {int(unauth.sum())} unqueried "
                        f"held-out edge(s) present in obs_edges, "
                        f"e.g. (src={int(obs_src[ho_idx])}, dst={int(obs_dst[ho_idx])})"
                    )
            else:
                qnn_keys = _edge_key_set(
                    q_src[queried_non_null],
                    q_dst[queried_non_null],
                    q_rel[queried_non_null],
                    q_anc[queried_non_null],
                )
                for idx in np.where(from_heldout)[0]:
                    key = (int(obs_src[idx]), int(obs_dst[idx]), int(obs_rel[idx]), int(obs_anc[idx]))
                    if key not in qnn_keys:
                        raise AssertionError(
                            f"{prefix}HELD-OUT TISSUE LEAKAGE DETECTED: unqueried held-out edge {key} in obs_edges"
                        )

    return {
        **counts,
        "num_obs_edges": int(len(obs_src)),
        "num_unmeasured_queries": int(unmeasured.sum()),
        "num_queried": int(q_mask.sum()),
    }


def verify_query_targets_in_candidates(
    queries: Any,
    cand_genes: Any,
    *,
    forbidden_genes: Any = None,
    context: str = "",
) -> None:
    """Verify cand_genes validity, query target membership, and optional disjointness from forbidden genes."""
    ctx = f"[{context}] " if context else ""
    splits: Dict[str, Any] = {"cand_genes": cand_genes}
    if forbidden_genes is not None:
        splits["forbidden_genes"] = forbidden_genes
    verify_disjoint_splits(splits, require_non_empty=True, context=context)

    if len(queries) > 0:
        cand_arr = np.asarray(cand_genes, dtype=np.int64)
        q_dst = np.asarray(queries.dst, dtype=np.int64)
        bad = ~np.isin(q_dst, cand_arr)
        if np.any(bad):
            sample = q_dst[bad][:5].tolist()
            raise AssertionError(
                f"{ctx}queries contain {int(bad.sum())} target gene(s) outside cand_genes: {sample}"
            )


def verify_replay_split_data(
    train_data: Mapping[str, np.ndarray],
    val_data: Mapping[str, np.ndarray],
    *,
    train_genes: Any = None,
    val_genes: Any = None,
    forbidden_genes: Any = None,
    context: str = "",
) -> None:
    """Verify non-emptiness, schema consistency, and optional gene-split disjointness for replay dicts."""
    ctx = f"[{context}] " if context else ""
    required = ("cls_xv", "cls_xu", "cls_rel", "cls_anc", "cls_outcome", "tr_xv", "tr_xv_full", "tr_xu", "tr_rel", "tr_anc", "tr_outcome", "tr_delta_eta")
    for split_name, data in (("train_data", train_data), ("val_data", val_data)):
        for k in required:
            if k not in data:
                raise AssertionError(f"{ctx}{split_name} missing required key '{k}'")
        if len(data["cls_outcome"]) == 0 or len(data["tr_delta_eta"]) == 0:
            raise AssertionError(
                f"{ctx}{split_name} must be non-empty "
                f"(cls={len(data['cls_outcome'])}, tr={len(data['tr_delta_eta'])})"
            )

    if train_genes is not None or val_genes is not None or forbidden_genes is not None:
        splits: Dict[str, Any] = {}
        if train_genes is not None:
            splits["train_genes"] = train_genes
        if val_genes is not None:
            splits["val_genes"] = val_genes
        if forbidden_genes is not None:
            splits["forbidden_genes"] = forbidden_genes
        if len(splits) >= 2:
            verify_disjoint_splits(splits, require_non_empty=True, context=context)


def assert_disjoint_splits(**splits: np.ndarray) -> None:
    """Assert that all named 1-D index splits have pairwise empty intersections.

    Raises:
        ValueError: If any two splits share one or more elements.
    """
    items = [(name, np.asarray(arr, dtype=np.int64).ravel()) for name, arr in splits.items()]
    for i in range(len(items)):
        name_a, arr_a = items[i]
        set_a = set(arr_a.tolist())
        for j in range(i + 1, len(items)):
            name_b, arr_b = items[j]
            overlap = set_a.intersection(arr_b.tolist())
            if overlap:
                raise ValueError(
                    f"Split overlap detected between '{name_a}' and '{name_b}': "
                    f"{len(overlap)} shared element(s) (e.g. {sorted(overlap)[:5]})."
                )


def split_train_genes_three_way(
    train_genes: np.ndarray,
    seed: int,
    fit_frac: float = 0.70,
    val_frac: float = 0.15,
    tr_fit: Optional[np.ndarray] = None,
    tr_val: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministically partition train_genes into (tr_fit, tr_val_select, tr_temp_cal).

    When ``tr_fit`` and ``tr_val`` are supplied (single-source oracle ownership), ``tr_fit``
    is preserved verbatim and only ``tr_val`` is deterministically partitioned into
    ``(tr_val_select, tr_temp_cal)`` so oracle feature-fit genes never leak into early
    stopping or temperature calibration.
    """
    if not (0.0 < fit_frac < 1.0) or not (0.0 < val_frac < 1.0) or (fit_frac + val_frac >= 1.0):
        raise ValueError(
            f"Invalid split fractions: fit_frac={fit_frac}, val_frac={val_frac}; "
            "require 0 < fit_frac, val_frac < 1 and fit_frac + val_frac < 1."
        )

    genes = np.asarray(train_genes, dtype=np.int64).ravel()
    n = int(genes.shape[0])
    if n < 3:
        raise ValueError(f"Need at least 3 train_genes for a three-way split, got {n}.")
    if len(np.unique(genes)) != n:
        raise ValueError("train_genes contains duplicate gene indices.")

    if tr_fit is not None or tr_val is not None:
        if tr_fit is None or tr_val is None:
            raise ValueError("Both tr_fit and tr_val must be provided together.")
        fit_arr = np.asarray(tr_fit, dtype=np.int64).ravel()
        val_arr = np.asarray(tr_val, dtype=np.int64).ravel()
        if fit_arr.size == 0 or val_arr.size < 2:
            raise ValueError(
                f"Need non-empty tr_fit and at least 2 tr_val genes, got "
                f"len(tr_fit)={fit_arr.size}, len(tr_val)={val_arr.size}."
            )
        if len(np.unique(fit_arr)) != fit_arr.size or len(np.unique(val_arr)) != val_arr.size:
            raise ValueError("tr_fit or tr_val contains duplicate gene indices.")
        assert_disjoint_splits(tr_fit=fit_arr, tr_val=val_arr)
        gene_set = set(genes.tolist())
        if not set(fit_arr.tolist()).issubset(gene_set) or not set(val_arr.tolist()).issubset(gene_set):
            raise ValueError("tr_fit and tr_val must be subsets of train_genes.")

        rng = np.random.default_rng(int(seed))
        val_perm = rng.permutation(val_arr)
        cal_frac = 1.0 - fit_frac - val_frac
        val_ratio = val_frac / (val_frac + cal_frac)
        n_val_sel = max(1, min(val_arr.size - 1, int(round(val_arr.size * val_ratio))))
        tr_val_select = np.sort(val_perm[:n_val_sel].astype(np.int64))
        tr_temp_cal = np.sort(val_perm[n_val_sel:].astype(np.int64))
        assert_disjoint_splits(
            tr_fit=fit_arr,
            tr_val_select=tr_val_select,
            tr_temp_cal=tr_temp_cal,
        )
        return fit_arr.copy(), tr_val_select, tr_temp_cal

    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(genes)

    cal_frac = 1.0 - fit_frac - val_frac
    n_val = max(1, int(round(n * val_frac)))
    n_cal = max(1, int(round(n * cal_frac)))
    n_fit = n - n_val - n_cal
    if n_fit < 1:
        n_fit = 1
        rem = n - n_fit
        n_val = max(1, rem // 2)
        n_cal = rem - n_val

    tr_fit_out = perm[:n_fit]
    tr_val_select = perm[n_fit : n_fit + n_val]
    tr_temp_cal = perm[n_fit + n_val :]

    assert_disjoint_splits(
        tr_fit=tr_fit_out,
        tr_val_select=tr_val_select,
        tr_temp_cal=tr_temp_cal,
    )
    return tr_fit_out, tr_val_select, tr_temp_cal


def _extract_replay_edge_keys(data: Dict[str, np.ndarray]) -> Set[Tuple[int, int, int, int]]:
    """Extract canonical (src, dst, rel, anc) edge keys from a replay dict if present."""
    keys: Set[Tuple[int, int, int, int]] = set()
    if "cls_src" in data and "cls_dst" in data:
        keys.update(
            zip(
                np.asarray(data["cls_src"], dtype=np.int64).tolist(),
                np.asarray(data["cls_dst"], dtype=np.int64).tolist(),
                np.asarray(data["cls_rel"], dtype=np.int64).tolist(),
                np.asarray(data["cls_anc"], dtype=np.int64).tolist(),
            )
        )
    if "tr_src" in data and "tr_dst" in data:
        keys.update(
            zip(
                np.asarray(data["tr_src"], dtype=np.int64).tolist(),
                np.asarray(data["tr_dst"], dtype=np.int64).tolist(),
                np.asarray(data["tr_rel"], dtype=np.int64).tolist(),
                np.asarray(data["tr_anc"], dtype=np.int64).tolist(),
            )
        )
    return keys


def assert_disjoint_replay_splits(**splits: Dict[str, np.ndarray]) -> None:
    """Assert that named replay split dicts are distinct objects and share zero edges.

    Raises:
        ValueError: If two splits reference the same dict object or share any
            (src, dst, rel, anc) edge tuple.
    """
    items = [(name, data) for name, data in splits.items() if data is not None]
    edge_sets = [(name, data, _extract_replay_edge_keys(data)) for name, data in items]

    for i in range(len(edge_sets)):
        name_a, data_a, keys_a = edge_sets[i]
        for j in range(i + 1, len(edge_sets)):
            name_b, data_b, keys_b = edge_sets[j]
            if data_a is data_b:
                raise ValueError(
                    f"Replay split reuse detected: '{name_a}' and '{name_b}' reference the exact same dict."
                )
            if keys_a and keys_b:
                overlap = keys_a.intersection(keys_b)
                if overlap:
                    raise ValueError(
                        f"Replay edge overlap detected between '{name_a}' and '{name_b}': "
                        f"{len(overlap)} shared edge(s) (e.g. {sorted(overlap)[:5]})."
                    )


def _to_gene_id_set(genes: Iterable[int]) -> set[int]:
    return {int(g) for g in np.asarray(genes, dtype=np.int64).ravel().tolist()}


def validate_gene_splits(
    train_genes: Iterable[int],
    cal_genes: Iterable[int],
    cand_genes: Iterable[int],
) -> None:
    """Assert pairwise disjointness among train_genes, cal_genes, and cand_genes.

    Raises ValueError immediately if any two splits share one or more gene IDs.
    """
    train_set = _to_gene_id_set(train_genes)
    cal_set = _to_gene_id_set(cal_genes)
    cand_set = _to_gene_id_set(cand_genes)

    overlaps = []
    for name_a, set_a, name_b, set_b in (
        ("train_genes", train_set, "cal_genes", cal_set),
        ("train_genes", train_set, "cand_genes", cand_set),
        ("cal_genes", cal_set, "cand_genes", cand_set),
    ):
        inter = sorted(set_a & set_b)
        if inter:
            sample = inter[:5]
            overlaps.append(
                f"{name_a} & {name_b} overlap on {len(inter)} gene(s) (sample={sample})"
            )

    if overlaps:
        raise ValueError("Gene split leakage detected: " + "; ".join(overlaps))


def validate_allowed_genes(
    allowed_genes: Iterable[int],
    forbidden_genes: Optional[Iterable[int]] = None,
    context: str = "replay",
) -> np.ndarray:
    """Validate that allowed_genes has zero intersection with forbidden_genes.

    When forbidden_genes is None, returns allowed_genes as an int64 array for
    backward compatibility with external callers.
    """
    allowed_arr = np.asarray(allowed_genes, dtype=np.int64).ravel()
    if forbidden_genes is None:
        return allowed_arr

    allowed_set = {int(g) for g in allowed_arr.tolist()}
    forbidden_set = _to_gene_id_set(forbidden_genes)
    overlap = sorted(allowed_set & forbidden_set)
    if overlap:
        sample = overlap[:5]
        raise ValueError(
            f"{context}: allowed genes intersect forbidden_genes on {len(overlap)} gene(s) "
            f"(sample={sample}). Remove cal_genes and cand_genes from training/calibration inputs."
        )
    return allowed_arr
