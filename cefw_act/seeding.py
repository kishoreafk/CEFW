"""Centralized deterministic RNG seeding helpers for CEFW-Act."""

from __future__ import annotations

import hashlib
import random

import numpy as np
import torch


def seed_all(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch (CPU + all CUDA devices) deterministically."""
    seed_int = int(seed)
    random.seed(seed_int)
    np.random.seed(seed_int)
    torch.manual_seed(seed_int)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_int)


def derive_seed(base_seed: int, *keys: object) -> int:
    """Derive a process-independent 32-bit unsigned integer seed via BLAKE2b."""
    hasher = hashlib.blake2b(digest_size=4)
    hasher.update(str(int(base_seed)).encode("utf-8"))
    for key in keys:
        hasher.update(b"\x1f")
        hasher.update(str(key).encode("utf-8"))
    return int.from_bytes(hasher.digest(), byteorder="little", signed=False)
