"""Shared zero-leakage temporal gene-universe selection for real-data replay oracles.

Guarantees strict temporal and held-out tissue isolation during gene filtering,
ranking, truncation, and canonical indexing:
  1. Intersects candidate genes and counts eQTL support (nt_obs, ne_obs) strictly
     using observed tissues (`obs_tissues`), never held-out tissues.
  2. Ranks candidate genes for `max_genes` truncation using only 26.09-era inputs
     (`nt_obs` desc, `score_2609` desc, `ne_obs` desc, `targetId` asc) with no
     `score_2612`, `delta`, or `new_2612` force-inclusion branch.
  3. Sorts the retained gene universe canonically by Ensembl `targetId` ascending
     before constructing `gene_to_idx`, keeping downstream PrimeKG PPI striding
     and `max_ctx_edges` capping invariant to ranking heuristics and future labels.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import polars as pl


@dataclass(frozen=True)
class UniverseSelectionResult:
    """Canonically ordered gene universe and joined metadata table."""

    joined: pl.DataFrame
    gene_ids: List[str]
    gene_symbols: List[str]
    gene_to_idx: Dict[str, int]


def select_temporal_gene_universe(
    ot: pl.DataFrame,
    eq: pl.DataFrame,
    gn: pl.DataFrame,
    obs_tissues: Sequence[str],
    max_genes: int,
    ot_columns: Sequence[str],
    pan: Optional[pl.DataFrame] = None,
    min_gnomad_genes: int = 2500,
) -> UniverseSelectionResult:
    """Select, truncate, and canonically sort the gene universe using 26.09/obs-only data.

    Parameters
    ----------
    ot:
        Open Targets merged 26.09/26.12 table containing at least `targetId`, `symbol`,
        and `score_2609`, plus any evaluation label columns listed in `ot_columns`.
    eq:
        eQTL Catalogue edges table containing `gene_id` and `tissue`.
    gn:
        gnomAD v4.1 constraint table containing `gene_id`.
    obs_tissues:
        Observed tissue names permitted for universe construction (held-out tissues
        are strictly excluded).
    max_genes:
        Maximum number of genes retained after 26.09-era ranking.
    ot_columns:
        Columns from `ot` to attach to the final joined DataFrame after the canonical
        gene universe has been locked.
    pan:
        Optional Pan-UKBB gene table containing `gene_id` (used by T2D oracles).
    min_gnomad_genes:
        Minimum overlap size required to restrict `common_ids` to gnomAD-annotated
        Ensembl genes.
    """
    obs_tissue_list = list(obs_tissues)
    eq_obs = eq.filter(pl.col("tissue").is_in(obs_tissue_list))

    # Deduplicate gnomAD by Ensembl gene_id
    gn_ens = gn.filter(pl.col("gene_id").str.starts_with("ENSG")).unique(
        subset=["gene_id"], keep="first", maintain_order=True
    )

    # Use strictly 26.09-era / observed-tissue IDs for candidate intersection
    ot_2609 = (
        ot.select(["targetId", "score_2609"])
        .unique(subset=["targetId"], keep="first", maintain_order=True)
    )
    common_set = set(ot_2609["targetId"].to_list()) & set(eq_obs["gene_id"].to_list())
    if pan is not None:
        common_set &= set(pan["gene_id"].to_list())
    common_ids = sorted(common_set)

    gn_set = set(gn_ens["gene_id"].to_list())
    common_gn = [g for g in common_ids if g in gn_set]
    if len(common_gn) >= int(min_gnomad_genes):
        common_ids = common_gn

    # Observed-only eQTL support counts (strictly excludes held-out tissues)
    eq_counts = (
        eq_obs.filter(pl.col("gene_id").is_in(common_ids))
        .group_by("gene_id")
        .agg(
            pl.col("tissue").n_unique().alias("nt_obs"),
            pl.len().alias("ne_obs"),
        )
    )

    # Rank strictly on 26.09-era inputs and truncate deterministically
    ranked = (
        ot_2609.filter(pl.col("targetId").is_in(common_ids))
        .join(eq_counts, left_on="targetId", right_on="gene_id", how="inner")
        .with_columns(pl.col("score_2609").fill_null(0.0).alias("_rank_score_2609"))
        .sort(
            ["nt_obs", "_rank_score_2609", "ne_obs", "targetId"],
            descending=[True, True, True, False],
        )
        .drop("_rank_score_2609")
    )
    if len(ranked) > int(max_genes):
        ranked = ranked.head(int(max_genes))

    # Canonical Ensembl targetId ascending order before building gene_to_idx
    selected = ranked.select(["targetId", "nt_obs", "ne_obs"]).sort(
        "targetId", descending=False
    )
    selected_ids = selected["targetId"].to_list()

    # Attach full OT label columns, optional Pan-UKBB, and gnomAD AFTER universe lock
    ot_cols_dedup = list(dict.fromkeys(["targetId", *ot_columns]))
    ot_meta = (
        ot.filter(pl.col("targetId").is_in(selected_ids))
        .select(ot_cols_dedup)
        .unique(subset=["targetId"], keep="first", maintain_order=True)
    )
    joined = selected.join(ot_meta, on="targetId", how="left", maintain_order="left")
    if pan is not None:
        pan_meta = pan.filter(pl.col("gene_id").is_in(selected_ids)).unique(
            subset=["gene_id"], keep="first", maintain_order=True
        )
        joined = joined.join(
            pan_meta,
            left_on="targetId",
            right_on="gene_id",
            how="inner",
            maintain_order="left",
        )
    gn_meta = gn_ens.drop("gene") if "gene" in gn_ens.columns else gn_ens
    joined = joined.join(
        gn_meta,
        left_on="targetId",
        right_on="gene_id",
        how="left",
        maintain_order="left",
    ).sort("targetId", descending=False)

    gene_ids = joined["targetId"].to_list()
    gene_symbols = joined["symbol"].to_list()
    gene_to_idx = {g: i for i, g in enumerate(gene_ids)}

    return UniverseSelectionResult(
        joined=joined,
        gene_ids=gene_ids,
        gene_symbols=gene_symbols,
        gene_to_idx=gene_to_idx,
    )
