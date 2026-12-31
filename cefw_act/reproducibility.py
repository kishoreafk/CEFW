"""Backward-compatible shim for CEFW-Act deterministic RNG and split helpers.

All canonical implementations live in :mod:`cefw_act.seeding`. Import from
``cefw_act.seeding`` in new code.
"""

from __future__ import annotations

import warnings

from cefw_act.seeding import make_policy_rng, split_train_val_genes

warnings.warn(
    "cefw_act.reproducibility is deprecated; import make_policy_rng and "
    "split_train_val_genes from cefw_act.seeding instead.",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = ["make_policy_rng", "split_train_val_genes"]
