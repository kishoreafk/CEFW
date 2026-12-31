"""Backward-compatible shim for split-validation guards.

All canonical implementations live in :mod:`cefw_act.data.split_verifier`.
Import from ``cefw_act.data.split_verifier`` in new code.
"""

from __future__ import annotations

import warnings

from cefw_act.data.split_verifier import (
    _to_gene_id_set,
    validate_allowed_genes,
    validate_gene_splits,
)

warnings.warn(
    "cefw_act.models.split_guards is deprecated; import validate_gene_splits "
    "and validate_allowed_genes from cefw_act.data.split_verifier instead.",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = ["_to_gene_id_set", "validate_allowed_genes", "validate_gene_splits"]
