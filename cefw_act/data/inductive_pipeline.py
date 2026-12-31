"""Backward-compatible shim for CEFW-Act inductive preprocessing helpers.

All canonical implementations live in :mod:`cefw_act.data.split_transforms`.
Import from ``cefw_act.data.split_transforms`` in new code.
"""

from __future__ import annotations

import warnings

from cefw_act.data.split_transforms import (
    aggregate_train_only_node_features,
    cap_primekg_context_edges,
    fit_inductive_gtex_features,
    select_inductive_gene_universe,
    split_gene_universe,
    train_only_median_threshold,
    train_only_quantile_labels,
    zscore_train_only,
)

warnings.warn(
    "cefw_act.data.inductive_pipeline is deprecated; import inductive transform "
    "helpers from cefw_act.data.split_transforms instead.",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = [
    "aggregate_train_only_node_features",
    "cap_primekg_context_edges",
    "fit_inductive_gtex_features",
    "select_inductive_gene_universe",
    "split_gene_universe",
    "train_only_median_threshold",
    "train_only_quantile_labels",
    "zscore_train_only",
]
