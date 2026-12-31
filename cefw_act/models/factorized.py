"""Shared-base plus zero-initialized residual conditioning modules and observed-support masks.

Prevents untrained embedding/bilinear/message-passing slices from corrupting rollouts when
a relation type or ancestry tag (e.g., ANC_SAS=1 on held-out real cohorts) is absent from G_0,
while preserving full multi-ancestry / multi-relation expressivity whenever multiple tags are
observed in G_0.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn


def compute_observed_support(
    edges_or_rels: Union[object, np.ndarray, Sequence[int]],
    ancs: Optional[Union[np.ndarray, Sequence[int]]] = None,
    num_rel_types: int = 4,
    num_ancestries: int = 2,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute boolean (observed_rels, observed_ancestries) strictly from observed G_0 edges.

    Accepts either an EdgeArray (having `.rel_type` and `.ancestry` attributes) or explicit
    `(rels, ancs)` arrays. Never touches U_0 or held-out metadata.
    """
    if hasattr(edges_or_rels, "rel_type") and hasattr(edges_or_rels, "ancestry"):
        rel_arr = np.asarray(edges_or_rels.rel_type, dtype=np.int64)
        anc_arr = np.asarray(edges_or_rels.ancestry, dtype=np.int64)
    else:
        rel_arr = np.asarray(edges_or_rels, dtype=np.int64)
        anc_arr = np.asarray(ancs, dtype=np.int64) if ancs is not None else np.zeros(0, dtype=np.int64)

    obs_rels = np.zeros(num_rel_types, dtype=bool)
    obs_ancs = np.zeros(num_ancestries, dtype=bool)

    if rel_arr.size > 0:
        valid_r = rel_arr[(rel_arr >= 0) & (rel_arr < num_rel_types)]
        if valid_r.size > 0:
            obs_rels[np.unique(valid_r)] = True
    if anc_arr.size > 0:
        valid_a = anc_arr[(anc_arr >= 0) & (anc_arr < num_ancestries)]
        if valid_a.size > 0:
            obs_ancs[np.unique(valid_a)] = True

    return obs_rels, obs_ancs


def compute_train_data_support(
    train_data: dict,
    num_rel_types: int,
    num_ancestries: int,
    observed_rels: Optional[Sequence[bool] | np.ndarray] = None,
    observed_ancestries: Optional[Sequence[bool] | np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute observed tag support from replay train_data, optionally intersected with G_0 support."""
    rel_parts = [np.asarray(train_data[k], dtype=np.int64) for k in ("cls_rel", "tr_rel") if k in train_data]
    anc_parts = [np.asarray(train_data[k], dtype=np.int64) for k in ("cls_anc", "tr_anc") if k in train_data]
    rels_all = np.concatenate(rel_parts) if rel_parts else np.zeros(0, dtype=np.int64)
    ancs_all = np.concatenate(anc_parts) if anc_parts else np.zeros(0, dtype=np.int64)

    tr_rels, tr_ancs = compute_observed_support(rels_all, ancs_all, num_rel_types, num_ancestries)
    if observed_rels is not None:
        tr_rels = tr_rels & np.asarray(observed_rels, dtype=bool)[:num_rel_types]
    if observed_ancestries is not None:
        tr_ancs = tr_ancs & np.asarray(observed_ancestries, dtype=bool)[:num_ancestries]
    return tr_rels, tr_ancs


def _effective_residual_mask(observed_mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Return float mask for residual rows: all-zero if <=1 tag is observed, else observed_mask.

    When at most one tag is observed in G_0, a tag-specific residual is collinear with the
    shared base; keeping all residuals at 0 puts 100% of the gradient into the shared base
    and guarantees that any unseen tag produces outputs bit-for-bit identical to the seen tag.
    """
    has_multi = observed_mask.sum() > 1
    zeros = torch.zeros(observed_mask.shape, device=observed_mask.device, dtype=dtype)
    return torch.where(has_multi, observed_mask.to(dtype=dtype), zeros)


class FactorizedEmbedding(nn.Module):
    """Drop-in embedding decomposed into a shared base vector plus zero-initialized residuals."""

    def __init__(self, num_embeddings: int, embedding_dim: int, init_std: float = 1.0):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.base = nn.Parameter(torch.randn(embedding_dim) * init_std)
        self.residual = nn.Parameter(torch.zeros(num_embeddings, embedding_dim))
        self.register_buffer("observed_mask", torch.ones(num_embeddings, dtype=torch.bool))

    def set_observed_mask(self, mask: Sequence[bool] | np.ndarray | torch.Tensor) -> None:
        if isinstance(mask, torch.Tensor):
            m = mask.to(device=self.observed_mask.device, dtype=torch.bool)
        else:
            m = torch.as_tensor(np.asarray(mask, dtype=bool), device=self.observed_mask.device, dtype=torch.bool)
        self.observed_mask.copy_(m[: self.num_embeddings])
        self.zero_unobserved_residuals()

    @torch.no_grad()
    def zero_unobserved_residuals(self) -> None:
        eff = _effective_residual_mask(self.observed_mask, self.residual.dtype).unsqueeze(-1)
        self.residual.data.mul_(eff)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        eff = _effective_residual_mask(self.observed_mask, self.residual.dtype).unsqueeze(-1)
        eff_res = self.residual * eff
        return self.base + eff_res[idx]


class FactorizedBilinear(nn.Module):
    """Bilinear interaction tensor M(r, a) = base + rel_residual[r] + anc_residual[a]."""

    def __init__(
        self,
        num_rel_types: int,
        num_ancestries: int,
        rank: int = 16,
        init_std: float = 0.15,
    ):
        super().__init__()
        self.num_rel_types = num_rel_types
        self.num_ancestries = num_ancestries
        self.rank = rank
        self.base = nn.Parameter(torch.randn(rank, rank) * init_std)
        self.rel_residual = nn.Parameter(torch.zeros(num_rel_types, rank, rank))
        self.anc_residual = nn.Parameter(torch.zeros(num_ancestries, rank, rank))
        self.register_buffer("observed_rels", torch.ones(num_rel_types, dtype=torch.bool))
        self.register_buffer("observed_ancestries", torch.ones(num_ancestries, dtype=torch.bool))

    def set_observed_support(
        self,
        observed_rels: Optional[Sequence[bool] | np.ndarray | torch.Tensor] = None,
        observed_ancestries: Optional[Sequence[bool] | np.ndarray | torch.Tensor] = None,
    ) -> None:
        if observed_rels is not None:
            r_t = (
                observed_rels.to(device=self.observed_rels.device, dtype=torch.bool)
                if isinstance(observed_rels, torch.Tensor)
                else torch.as_tensor(np.asarray(observed_rels, dtype=bool), device=self.observed_rels.device, dtype=torch.bool)
            )
            self.observed_rels.copy_(r_t[: self.num_rel_types])
        if observed_ancestries is not None:
            a_t = (
                observed_ancestries.to(device=self.observed_ancestries.device, dtype=torch.bool)
                if isinstance(observed_ancestries, torch.Tensor)
                else torch.as_tensor(np.asarray(observed_ancestries, dtype=bool), device=self.observed_ancestries.device, dtype=torch.bool)
            )
            self.observed_ancestries.copy_(a_t[: self.num_ancestries])
        self.zero_unobserved_residuals()

    @torch.no_grad()
    def zero_unobserved_residuals(self) -> None:
        rm = _effective_residual_mask(self.observed_rels, self.rel_residual.dtype).view(-1, 1, 1)
        am = _effective_residual_mask(self.observed_ancestries, self.anc_residual.dtype).view(-1, 1, 1)
        self.rel_residual.data.mul_(rm)
        self.anc_residual.data.mul_(am)

    def forward(self, rel_type: torch.Tensor, ancestry: torch.Tensor) -> torch.Tensor:
        rm = _effective_residual_mask(self.observed_rels, self.rel_residual.dtype).view(-1, 1, 1)
        am = _effective_residual_mask(self.observed_ancestries, self.anc_residual.dtype).view(-1, 1, 1)
        rel_eff = self.rel_residual * rm
        anc_eff = self.anc_residual * am
        return self.base.unsqueeze(0) + rel_eff[rel_type] + anc_eff[ancestry]
