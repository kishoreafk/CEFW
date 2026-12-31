"""Shared strictly-inductive preprocessing pipeline for all T2D and AD replay oracles.

Eliminates temporal and transductive leakage across:
  - proxy_replay_v4.py (RealT2Dv4Oracle, RealADv4Oracle)
  - proxy_replay_v3.py (RealT2DPrimeKGReplayOracle)
  - proxy_replay_ad.py (RealADPrimeKGReplayOracle)
  - proxy_replay.py    (RealT2DProxyReplayOracle)

Invariants enforced:
  1. Gene universe selection uses ONLY observed tissues (obs_tissues) and 26.09 signals
     (never score_2612, new_2612 retention, or held-out tissue eQTL counts).
  2. Selected gene_ids are sorted deterministically by Ensembl ID (targetId) before any
     graph construction or PrimeKG/GTEx cache creation.
  3. Train/cal/cand split is created immediately after universe selection; all feature
     standardization, medians, label quantiles, and PCA transforms are fit strictly on
     train_genes (and observed GTEx tissues only for tissue PCA).
  4. PrimeKG context edge capping allocates edges fairly per context node using
     canonical gene ordering rather than greedy truncation on leaky gene indices.
  5. Observed tissue, EUR panel, and PrimeKG context node features aggregate connected
     train_genes only (falling back to train_genes mean), and held-out tissue ESM-2
     slices are populated from GTEx expression-weighted train_genes ESM-2 features.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import polars as pl
from sklearn.decomposition import PCA

from cefw_act.data.synthetic_oracle import EdgeArray


def zscore_train_only(
    x: np.ndarray,
    train_idx: np.ndarray,
    clip: float = 6.0,
) -> np.ndarray:
    """Standardize columns of `x` using mean/std computed strictly on `train_idx`."""
    arr = np.nan_to_num(x.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if arr.shape[1] == 0:
        return arr
    mu = arr[train_idx].mean(axis=0, keepdims=True)
    sd = arr[train_idx].std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return np.clip((arr - mu) / sd, -clip, clip).astype(np.float32)


def train_only_median_threshold(values: np.ndarray, train_idx: np.ndarray) -> float:
    """Compute a median threshold strictly on `train_idx`."""
    return float(np.median(values[train_idx]))


def train_only_quantile_labels(
    scores: np.ndarray,
    train_idx: np.ndarray,
    q: float = 0.65,
) -> Tuple[np.ndarray, float]:
    """Compute binary labels using a quantile threshold fit strictly on `train_idx`."""
    thr = float(np.quantile(scores[train_idx], q))
    return (scores >= thr).astype(np.int64), thr


def split_gene_universe(
    num_genes: int,
    num_candidates: int,
    num_cal_genes: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Randomly split gene indices into sorted (train_genes, cal_genes, cand_genes)."""
    g_perm = rng.permutation(num_genes)
    cand_genes = np.sort(g_perm[:num_candidates].astype(np.int64))
    cal_genes = np.sort(g_perm[num_candidates:num_candidates + num_cal_genes].astype(np.int64))
    train_genes = np.sort(g_perm[num_candidates + num_cal_genes:].astype(np.int64))
    return train_genes, cal_genes, cand_genes


def select_inductive_gene_universe(
    ot: pl.DataFrame,
    eq: pl.DataFrame,
    gn: pl.DataFrame,
    obs_tissues: Sequence[str],
    ot_columns: Sequence[str],
    max_genes: int,
    pan: Optional[pl.DataFrame] = None,
    min_gnomad_genes: int = 2500,
) -> pl.DataFrame:
    """Select and canonically order the gene universe using ONLY observable 26.09 signals.

    - Filters `eq` strictly to `obs_tissues` BEFORE intersecting gene IDs and counting
      `nt` (unique observed tissues) and `ne` (observed eQTL edges).
    - Ranks candidates by `nt` desc, `score_2609` desc, `ne` desc, `targetId` asc
      (never `score_2612` and no `new_2612` retention).
    - Truncates to `max_genes` and sorts the final table deterministically by `targetId` asc.
    """
    obs_tissue_list = list(obs_tissues)
    eq_obs = eq.filter(pl.col("tissue").is_in(obs_tissue_list))

    gn_ens = (
        gn.filter(pl.col("gene_id").str.starts_with("ENSG"))
        .sort("gene_id")
        .unique(subset=["gene_id"], keep="first", maintain_order=True)
    )

    common_set = set(ot["targetId"].to_list()) & set(eq_obs["gene_id"].to_list())
    if pan is not None:
        pan_dedup = (
            pan.sort("gene_id")
            .unique(subset=["gene_id"], keep="first", maintain_order=True)
        )
        common_set &= set(pan_dedup["gene_id"].to_list())
    else:
        pan_dedup = None

    common_ids = sorted(common_set)
    gn_set = set(gn_ens["gene_id"].to_list())
    common_gn = [g for g in common_ids if g in gn_set]
    if len(common_gn) >= min_gnomad_genes:
        common_ids = common_gn

    eq_counts = (
        eq_obs.filter(pl.col("gene_id").is_in(common_ids))
        .group_by("gene_id")
        .agg(
            pl.col("tissue").n_unique().alias("nt"),
            pl.len().alias("ne"),
        )
    )

    # Deduplicate Open Targets deterministically by (targetId asc, score_2609 desc)
    # so duplicate rows never leak a gene across splits or depend on score_2612.
    ot_sub = (
        ot.filter(pl.col("targetId").is_in(common_ids))
        .select(list(ot_columns))
        .with_columns(pl.col("score_2609").fill_null(0.0).alias("_score_2609_rank"))
        .sort(["targetId", "_score_2609_rank"], descending=[False, True])
        .unique(subset=["targetId"], keep="first", maintain_order=True)
    )

    joined = ot_sub.join(eq_counts, left_on="targetId", right_on="gene_id", how="inner")
    if pan_dedup is not None:
        joined = joined.join(pan_dedup, left_on="targetId", right_on="gene_id", how="inner")
    gn_join = gn_ens.drop("gene") if "gene" in gn_ens.columns else gn_ens
    joined = joined.join(gn_join, left_on="targetId", right_on="gene_id", how="left")

    joined = joined.sort(
        ["nt", "_score_2609_rank", "ne", "targetId"],
        descending=[True, True, True, False],
    )
    if len(joined) > max_genes:
        joined = joined.head(max_genes)

    # Canonical Ensembl ID sort so gene index order carries zero label or tissue-count info.
    joined = joined.drop("_score_2609_rank").sort("targetId")
    return joined


def cap_primekg_context_edges(
    ranked_ctx: Sequence[Tuple[str, Sequence[int]]],
    ctx_type: Dict[str, str],
    max_ctx_edges: int,
) -> List[Tuple[int, int, str]]:
    """Cap PrimeKG context edges fairly per context node using canonical gene ordering.

    Uses water-filling budget allocation across all selected context nodes and deterministic
    even striding over each node's sorted canonical gene indices when a node is capped.
    """
    if not ranked_ctx or max_ctx_edges <= 0:
        return []

    unique_lists = [sorted(set(int(g) for g in g_list)) for _, g_list in ranked_ctx]
    total_edges = sum(len(u) for u in unique_lists)
    if total_edges <= max_ctx_edges:
        budgets = [len(u) for u in unique_lists]
    else:
        n_ctx = len(unique_lists)
        budgets = [0] * n_ctx
        remaining = int(max_ctx_edges)
        active = list(range(n_ctx))
        while remaining > 0 and active:
            share = max(1, remaining // len(active))
            next_active = []
            for idx in active:
                if remaining <= 0:
                    break
                cap_left = len(unique_lists[idx]) - budgets[idx]
                add = min(cap_left, share, remaining)
                budgets[idx] += add
                remaining -= add
                if budgets[idx] < len(unique_lists[idx]):
                    next_active.append(idx)
            active = next_active

    ctx_edges_out: List[Tuple[int, int, str]] = []
    for c_idx, ((c_pkg, _), uniq_g, budget) in enumerate(zip(ranked_ctx, unique_lists, budgets)):
        if budget <= 0:
            continue
        if budget >= len(uniq_g):
            chosen = uniq_g
        else:
            step = len(uniq_g) / float(budget)
            chosen = [uniq_g[int(i * step)] for i in range(budget)]
        ct = ctx_type[c_pkg]
        for g in chosen:
            ctx_edges_out.append((c_idx, g, ct))
    return ctx_edges_out


def fit_inductive_gtex_features(
    gtex_mat: np.ndarray,
    gtex_tissues: Sequence[str],
    t_to_col: Dict[str, int],
    train_genes: np.ndarray,
    obs_tissues: Sequence[str],
    heldout_tissues: Sequence[str],
    eqtl_to_gtex: Dict[str, str],
    seed: int,
    tissue_pca_dim: int = 16,
    gene_pca_dim: int = 8,
    return_params: bool = False,
):
    """Fit GTEx tissue PCA and gene expression PCA strictly on observed tissues & train_genes.

    Held-out-only GTEx tissue columns are excluded from all centering, PCA fitting, z-scoring,
    and gene-side expression weighting; held-out tissue embeddings are projected using the
    frozen centering, PCA, and z-score parameters fit on observed tissues and train_genes.
    """
    from types import SimpleNamespace
    from cefw_act.data.split_transforms import fit_apply_zscore

    n_genes, n_tissues = gtex_mat.shape
    obs_gtex_names = {eqtl_to_gtex[t] for t in obs_tissues if t in eqtl_to_gtex}
    heldout_only_gtex = {
        eqtl_to_gtex[t] for t in heldout_tissues if t in eqtl_to_gtex
    } - obs_gtex_names

    obs_gtex_cols = np.array(
        [i for i, name in enumerate(gtex_tissues) if name not in heldout_only_gtex],
        dtype=np.int64,
    )
    if len(obs_gtex_cols) == 0:
        obs_gtex_cols = np.arange(n_tissues, dtype=np.int64)

    # 1. Tissue PCA fit strictly on (obs_gtex_cols x train_genes), then projected to all tissues
    X_t_obs = gtex_mat[train_genes][:, obs_gtex_cols].T  # [T_obs, N_train]
    X_t_mu = X_t_obs.mean(axis=0, keepdims=True)
    X_t_obs_c = X_t_obs - X_t_mu
    n_comp_t = min(tissue_pca_dim, X_t_obs_c.shape[0] - 1, X_t_obs_c.shape[1])

    tissue_pca_all = np.zeros((n_tissues, tissue_pca_dim), dtype=np.float32)
    pca_t = None
    if n_comp_t >= 1:
        pca_t = PCA(n_components=n_comp_t, random_state=seed)
        pca_t.fit(X_t_obs_c)
        X_t_all = gtex_mat[train_genes, :].T  # [T_all, N_train]
        proj_all = pca_t.transform(X_t_all - X_t_mu).astype(np.float32)
        proj_all = zscore_train_only(proj_all, obs_gtex_cols)
        tissue_pca_all[:, :n_comp_t] = proj_all

    # 2. Gene expression PCA fit strictly on (train_genes x obs_gtex_cols)
    X_g_obs = gtex_mat[:, obs_gtex_cols]
    X_g_train = X_g_obs[train_genes, :]
    n_comp_g = min(gene_pca_dim, X_g_train.shape[0] - 1, X_g_train.shape[1])

    gene_expr_pca = np.zeros((n_genes, gene_pca_dim), dtype=np.float32)
    pca_g = None
    if n_comp_g >= 1:
        pca_g = PCA(n_components=n_comp_g, random_state=seed).fit(X_g_train)
        raw_gene_pca = pca_g.transform(X_g_obs).astype(np.float32)
        gene_expr_pca[:, :n_comp_g] = zscore_train_only(raw_gene_pca, train_genes)

    # 3. Expression-weighted tissue PCA coordinates using ONLY observed GTEx columns
    expr_probs = np.maximum(X_g_obs, 0.0)
    expr_denom = expr_probs.sum(axis=1, keepdims=True)
    expr_w = np.where(
        expr_denom > 1e-6,
        expr_probs / np.maximum(expr_denom, 1e-6),
        1.0 / float(len(obs_gtex_cols)),
    )
    gene_t_pca, gene_t_pca_zscore_params = fit_apply_zscore(
        (expr_w @ tissue_pca_all[obs_gtex_cols]).astype(np.float32),
        train_genes,
    )
    if return_params:
        params = {
            "tissue_pca_params": SimpleNamespace(pca=pca_t, mean=X_t_mu),
            "gene_pca8_params": SimpleNamespace(pca=pca_g),
            "gene_t_pca16_zscore_params": gene_t_pca_zscore_params,
        }
        return tissue_pca_all, gene_expr_pca, gene_t_pca, params
    return tissue_pca_all, gene_expr_pca, gene_t_pca


def aggregate_train_only_node_features(
    node_features: np.ndarray,
    obs_edges_0: EdgeArray,
    train_genes: np.ndarray,
    num_genes: int,
    core_dim: int,
    tissue_to_nid: Dict[str, int],
    obs_tissues: Sequence[str],
    heldout_tissues: Sequence[str],
    tissue_core_end: int,
    ctx_genes: Optional[Dict[int, Sequence[int]]] = None,
    eur_panel_id: Optional[int] = None,
    eur_core_end: Optional[int] = None,
    esm2_start: Optional[int] = None,
    esm2_pca_dim: int = 0,
    gtex_mat: Optional[np.ndarray] = None,
    t_to_col: Optional[Dict[str, int]] = None,
    eqtl_to_gtex: Optional[Dict[str, str]] = None,
) -> None:
    """Populate non-gene node features in-place using connected `train_genes` only.

    - PrimeKG context nodes, EUR panel node, and observed tissue nodes average ONLY
      their connected `train_genes` (falling back to the `train_genes` mean if a node
      has no training-gene neighbors).
    - Held-out tissue nodes receive the `train_genes` mean on `:tissue_core_end` and,
      when `esm2_pca_dim > 0`, a GTEx expression-weighted `train_genes` ESM-2 mean on
      `esm2_start:core_dim` (falling back to unweighted `train_genes` ESM-2 mean) so
      held-out tissues match the observed tissue distribution instead of staying at 0.
    """
    train_set = set(int(g) for g in train_genes)
    train_mask = np.zeros(num_genes, dtype=bool)
    train_mask[train_genes] = True
    train_mean_core = node_features[train_genes, :core_dim].mean(axis=0)

    if ctx_genes is not None:
        for cid, glist in ctx_genes.items():
            tr_g = sorted(int(g) for g in glist if int(g) in train_set)
            if tr_g:
                node_features[cid, :core_dim] = node_features[tr_g, :core_dim].mean(axis=0)
            else:
                node_features[cid, :core_dim] = train_mean_core

    dst_is_gene = obs_edges_0.dst < num_genes
    dst_is_train = np.zeros(len(obs_edges_0), dtype=bool)
    if np.any(dst_is_gene):
        dst_is_train[dst_is_gene] = train_mask[obs_edges_0.dst[dst_is_gene]]

    has_esm2 = (esm2_pca_dim > 0) and (esm2_start is not None)

    if eur_panel_id is not None and eur_core_end is not None:
        m_eur = (obs_edges_0.src == eur_panel_id) & dst_is_train
        if np.any(m_eur):
            tr_dst = np.sort(obs_edges_0.dst[m_eur])
            node_features[eur_panel_id, :eur_core_end] = node_features[tr_dst, :eur_core_end].mean(axis=0)
            if has_esm2:
                node_features[eur_panel_id, esm2_start:core_dim] = node_features[tr_dst, esm2_start:core_dim].mean(axis=0)
        else:
            node_features[eur_panel_id, :eur_core_end] = train_mean_core[:eur_core_end]
            if has_esm2:
                node_features[eur_panel_id, esm2_start:core_dim] = train_mean_core[esm2_start:core_dim]

    for t_name in obs_tissues:
        nid = tissue_to_nid[t_name]
        m_t = (obs_edges_0.src == nid) & dst_is_train
        if np.any(m_t):
            tr_dst = np.sort(obs_edges_0.dst[m_t])
            node_features[nid, :tissue_core_end] = node_features[tr_dst, :tissue_core_end].mean(axis=0)
            if has_esm2:
                node_features[nid, esm2_start:core_dim] = node_features[tr_dst, esm2_start:core_dim].mean(axis=0)
        else:
            node_features[nid, :tissue_core_end] = train_mean_core[:tissue_core_end]
            if has_esm2:
                node_features[nid, esm2_start:core_dim] = train_mean_core[esm2_start:core_dim]

    for t_name in heldout_tissues:
        nid = tissue_to_nid[t_name]
        node_features[nid, :tissue_core_end] = train_mean_core[:tissue_core_end]
        if has_esm2:
            esm2_tr = node_features[train_genes, esm2_start:core_dim]
            filled = False
            if gtex_mat is not None and t_to_col is not None and eqtl_to_gtex is not None:
                gtex_name = eqtl_to_gtex.get(t_name)
                if gtex_name is not None and gtex_name in t_to_col:
                    col_idx = t_to_col[gtex_name]
                    w = np.maximum(gtex_mat[train_genes, col_idx].astype(np.float64), 0.0)
                    w_sum = float(w.sum())
                    if w_sum > 1e-6:
                        w_norm = (w / w_sum).astype(np.float32)
                        node_features[nid, esm2_start:core_dim] = (w_norm[:, None] * esm2_tr).sum(axis=0)
                        filled = True
            if not filled:
                node_features[nid, esm2_start:core_dim] = esm2_tr.mean(axis=0)
