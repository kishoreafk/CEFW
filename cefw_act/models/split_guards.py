"""Shared split-validation guards to prevent calibration and candidate leakage."""

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np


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
