"""Deterministic RNG seeding and train-validation split helpers for CEFW-Act."""

from __future__ import annotations

import hashlib
from typing import Tuple

import numpy as np


def make_policy_rng(seed: int, policy_name: str) -> np.random.Generator:
    """Create a cross-process deterministic NumPy Generator for (seed, policy_name).

    Uses BLAKE2b over the UTF-8 encoding of ``policy_name`` instead of Python's
    process-salted ``hash()`` so policy random streams are identical across
    processes regardless of ``PYTHONHASHSEED``.
    """
    digest = hashlib.blake2b(policy_name.encode("utf-8"), digest_size=8).digest()
    digest_int = int.from_bytes(digest, byteorder="little", signed=False)
    return np.random.default_rng([int(seed), digest_int])


def split_train_val_genes(
    train_genes: np.ndarray,
    seed: int,
    fit_fraction: float = 0.8,
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministically permute ``train_genes`` and split into disjoint fit/val sets.

    Uses ``np.random.default_rng(int(seed) + 101).permutation(train_genes)`` so
    sorted gene index arrays are not sliced contiguously.
    """
    genes = np.asarray(train_genes)
    if genes.ndim != 1:
        raise ValueError(f"train_genes must be a 1D array, got shape {genes.shape}")
    if len(genes) < 2:
        raise ValueError(f"train_genes must contain at least 2 genes, got {len(genes)}")
    if not (0.0 < fit_fraction < 1.0):
        raise ValueError(f"fit_fraction must be strictly between 0 and 1, got {fit_fraction}")

    n_fit = int(len(genes) * fit_fraction)
    if n_fit <= 0 or n_fit >= len(genes):
        raise ValueError(
            f"fit_fraction={fit_fraction} yields an empty split for {len(genes)} train_genes (n_fit={n_fit})"
        )

    tr_rng = np.random.default_rng(int(seed) + 101)
    tr_perm = tr_rng.permutation(genes)
    return tr_perm[:n_fit], tr_perm[n_fit:]
