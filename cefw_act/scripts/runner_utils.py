"""Shared runner helpers for conformal strata, YAML-first CLI resolution, GO-CBED updates, and VRAM cleanup."""

from __future__ import annotations

import gc
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from cefw_act.acquisition.conformal_shortlist import compute_degree_cutoff, make_group_ids
from cefw_act.models.base_scorer import clear_full_graph_cache
from cefw_act.models.baselines_wm import VariationalEIGProxy, online_update_go_cbed


def build_conformal_groups(
    node_ancestry: np.ndarray,
    obs_degree: np.ndarray,
    cal_genes: np.ndarray,
    cand_genes: np.ndarray,
    deg_threshold: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[int, str], float]:
    """Construct calibration and candidate Mondrian group IDs using a shared calibration degree cutoff."""
    cal_idx = np.asarray(cal_genes, dtype=np.int64)
    cand_idx = np.asarray(cand_genes, dtype=np.int64)
    thr = (
        compute_degree_cutoff(obs_degree[cal_idx])
        if deg_threshold is None
        else float(deg_threshold)
    )
    cal_groups, group_names = make_group_ids(
        node_ancestry[cal_idx],
        obs_degree[cal_idx],
        deg_threshold=thr,
    )
    cand_groups, _ = make_group_ids(
        node_ancestry[cand_idx],
        obs_degree[cand_idx],
        deg_threshold=thr,
    )
    return cal_groups, cand_groups, group_names, thr


def resolve_yaml_first_config(
    cfg: Mapping[str, Any],
    args: Any,
    specs: Sequence[Tuple[str, Tuple[str, ...], Any, Any, str]],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Resolve YAML-first settings where explicit CLI flags (non-None) override YAML values.

    Each entry in ``specs`` is ``(resolved_key, yaml_path, default_val, cast_fn, cli_attr)``.
    Returns ``(resolved, overrides)``.
    """
    resolved: Dict[str, Any] = {}
    overrides: Dict[str, Any] = {}
    for key, yaml_path, default_val, cast_fn, cli_attr in specs:
        cur: Any = cfg
        for part in yaml_path:
            if isinstance(cur, Mapping) and part in cur:
                cur = cur[part]
            else:
                cur = default_val
                break
        if cur is None:
            cur = default_val
        resolved[key] = cast_fn(cur) if cast_fn is not None else cur

        cli_val = getattr(args, cli_attr, None)
        if cli_val is not None:
            casted = cast_fn(cli_val) if cast_fn is not None else cli_val
            resolved[key] = casted
            overrides[cli_attr] = casted
    return resolved, overrides


def safe_online_update_go_cbed(
    model: VariationalEIGProxy,
    xv_obs: np.ndarray,
    xu_obs: np.ndarray,
    rel_obs: np.ndarray,
    anc_obs: np.ndarray,
    outcome_obs: np.ndarray,
    *,
    steps: int = 8,
    device: torch.device = torch.device("cpu"),
    use_amp: bool = True,
    post_xv: Optional[np.ndarray] = None,
) -> None:
    """Invoke ``online_update_go_cbed`` with consistent optional ``post_xv`` handling."""
    online_update_go_cbed(
        model,
        xv_obs,
        xu_obs,
        rel_obs,
        anc_obs,
        outcome_obs,
        steps=steps,
        device=device,
        use_amp=use_amp,
        post_xv=post_xv,
    )


def cleanup_cuda_and_cache() -> None:
    """Clear cached full-graph tensors and run Python GC between seeds/rounds."""
    clear_full_graph_cache()
    gc.collect()
