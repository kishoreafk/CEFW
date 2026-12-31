"""Backward-compatible shim for CEFW-Act split utilities.

All canonical implementations live in :mod:`cefw_act.data.split_verifier`.
Import from ``cefw_act.data.split_verifier`` in new code.
"""

from __future__ import annotations

import warnings

from cefw_act.data.split_verifier import (
    _extract_replay_edge_keys,
    assert_disjoint_replay_splits,
    assert_disjoint_splits,
    split_train_genes_three_way,
)

warnings.warn(
    "cefw_act.data.splits is deprecated; import split utilities from "
    "cefw_act.data.split_verifier instead.",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = [
    "_extract_replay_edge_keys",
    "assert_disjoint_replay_splits",
    "assert_disjoint_splits",
    "split_train_genes_three_way",
]
