"""Shared deterministic split and disjointness-assertion utilities.

Enforces three-way split isolation across base scorer training, post-hoc
temperature calibration, and offline world-model replay calibration.
"""

from __future__ import annotations

from typing import Dict, Optional, Set, Tuple

import numpy as np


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

    Args:
        train_genes: 1-D array of unique training gene node indices.
        seed: Integer RNG seed for deterministic permutation.
        fit_frac: Fraction allocated to model weight fitting (default 0.70).
        val_frac: Fraction allocated to early-stopping checkpoint selection (default 0.15).
            The remaining (1 - fit_frac - val_frac) is allocated to temperature calibration.
        tr_fit: Optional oracle-owned training fit genes to preserve verbatim.
        tr_val: Optional oracle-owned validation genes to split into (val_select, temp_cal).

    Returns:
        Tuple of (tr_fit, tr_val_select, tr_temp_cal) with pairwise empty intersections.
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
