"""Centralized split ownership and fit-transform isolation utilities for CEFW oracles.

Every statistical transform (z-score standardization, PCA projection, median thresholding,
and quantile thresholding) is split into pure `fit_*` and `apply_*` functions so that
parameters are estimated strictly on `tr_fit` and frozen before transforming `tr_val`,
`cal_genes`, and `cand_genes`.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple

import numpy as np
import polars as pl
from sklearn.decomposition import PCA

if TYPE_CHECKING:
    from cefw_act.data.synthetic_oracle import EdgeArray


@dataclass(frozen=True)
class GeneSplits:
    """Deterministic disjoint 4-way gene split plus backward-compatible train_genes union."""

    tr_fit: np.ndarray
    tr_val: np.ndarray
    train_genes: np.ndarray
    cal_genes: np.ndarray
    cand_genes: np.ndarray


def split_gene_indices(
    num_genes: int,
    num_candidates: int,
    num_cal_genes: int,
    rng: np.random.Generator,
    val_frac: float = 0.2,
    cand_first: bool = True,
) -> GeneSplits:
    """Partition `0..num_genes-1` deterministically into disjoint 4-way splits.

    Returns sorted int64 arrays for `tr_fit`, `tr_val`, `cal_genes`, `cand_genes`, and
    `train_genes` (the sorted union of `tr_fit` and `tr_val`).
    """
    num_genes = int(num_genes)
    num_candidates = int(num_candidates)
    num_cal_genes = int(num_cal_genes)
    val_frac = float(val_frac)
    if not (0.0 <= val_frac < 1.0):
        raise ValueError(f"val_frac must be in [0.0, 1.0), got {val_frac}")
    num_train = num_genes - num_candidates - num_cal_genes
    if num_candidates < 0 or num_cal_genes < 0 or num_train <= 0:
        raise ValueError(
            f"Invalid split sizes: num_genes={num_genes}, num_candidates={num_candidates}, "
            f"num_cal_genes={num_cal_genes}, num_train={num_train}"
        )

    g_perm = rng.permutation(num_genes).astype(np.int64)
    if cand_first:
        cand_genes = np.sort(g_perm[:num_candidates])
        cal_genes = np.sort(g_perm[num_candidates : num_candidates + num_cal_genes])
        train_perm = g_perm[num_candidates + num_cal_genes :]
    else:
        train_perm = g_perm[:num_train]
        cal_genes = np.sort(g_perm[num_train : num_train + num_cal_genes])
        cand_genes = np.sort(g_perm[num_train + num_cal_genes :])

    if val_frac == 0.0:
        n_fit = len(train_perm)
    else:
        n_fit = int(len(train_perm) * (1.0 - val_frac))
        if len(train_perm) >= 2:
            n_fit = max(1, min(n_fit, len(train_perm) - 1))
        else:
            n_fit = len(train_perm)

    tr_fit = np.sort(train_perm[:n_fit].astype(np.int64))
    tr_val = np.sort(train_perm[n_fit:].astype(np.int64))
    train_genes = np.sort(np.concatenate([tr_fit, tr_val]).astype(np.int64))

    return GeneSplits(
        tr_fit=tr_fit,
        tr_val=tr_val,
        train_genes=train_genes,
        cal_genes=cal_genes,
        cand_genes=cand_genes,
    )


@dataclass(frozen=True)
class ZScoreParams:
    """Frozen column-wise z-score parameters fitted strictly on `tr_fit`."""

    mean: np.ndarray
    std: np.ndarray
    clip: float = 6.0


def _sanitize_float32(x: np.ndarray) -> np.ndarray:
    return np.nan_to_num(np.asarray(x, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def fit_zscore(x: np.ndarray, fit_idx: np.ndarray, clip: float = 6.0) -> ZScoreParams:
    """Fit column-wise mean and std strictly on rows indexed by `fit_idx`."""
    idx = np.asarray(fit_idx, dtype=np.int64)
    if idx.size == 0:
        raise ValueError("fit_idx must be non-empty when fitting z-score parameters.")
    x_fit = _sanitize_float32(x[idx])
    mu = x_fit.mean(axis=0, keepdims=True).astype(np.float32)
    sd = x_fit.std(axis=0, keepdims=True).astype(np.float32)
    sd = np.where(sd < 1e-6, 1.0, sd).astype(np.float32)
    return ZScoreParams(mean=mu, std=sd, clip=float(clip))


def apply_zscore(x: np.ndarray, params: ZScoreParams) -> np.ndarray:
    """Apply frozen `ZScoreParams` to all rows of `x`."""
    x_clean = _sanitize_float32(x)
    return np.clip((x_clean - params.mean) / params.std, -params.clip, params.clip).astype(np.float32)


def fit_apply_zscore(
    x: np.ndarray, fit_idx: np.ndarray, clip: float = 6.0
) -> Tuple[np.ndarray, ZScoreParams]:
    """Fit z-score on `fit_idx` and transform all rows of `x`."""
    params = fit_zscore(x, fit_idx, clip=clip)
    return apply_zscore(x, params), params


@dataclass(frozen=True)
class PCATransformParams:
    """Frozen PCA basis and train-only post-PCA z-score parameters."""

    mean: np.ndarray
    pca: PCA
    zscore: ZScoreParams
    n_components: int
    actual_components: int


def fit_pca_zscore(
    x: np.ndarray,
    fit_idx: np.ndarray,
    n_components: int,
    seed: int = 42,
    center: bool = False,
    clip: float = 6.0,
) -> PCATransformParams:
    """Fit PCA and post-projection z-score strictly on rows indexed by `fit_idx`."""
    idx = np.asarray(fit_idx, dtype=np.int64)
    if idx.size < 2:
        raise ValueError("fit_idx must contain at least 2 rows to fit PCA.")
    x_fit = _sanitize_float32(x[idx])
    if center:
        mu = x_fit.mean(axis=0, keepdims=True).astype(np.float32)
    else:
        mu = np.zeros((1, x_fit.shape[1]), dtype=np.float32)
    x_fit_c = x_fit - mu
    k = min(int(n_components), x_fit_c.shape[0] - 1, x_fit_c.shape[1])
    if k < 1:
        raise ValueError(f"Cannot fit PCA with k={k} components on shape {x_fit_c.shape}.")
    pca = PCA(n_components=k, random_state=int(seed))
    proj_fit = pca.fit_transform(x_fit_c).astype(np.float32)
    z_params = fit_zscore(proj_fit, np.arange(proj_fit.shape[0], dtype=np.int64), clip=clip)
    return PCATransformParams(
        mean=mu,
        pca=pca,
        zscore=z_params,
        n_components=int(n_components),
        actual_components=k,
    )


def apply_pca_zscore(
    x: np.ndarray,
    params: PCATransformParams,
    valid_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Project `x` with frozen PCA basis and standardize with frozen `tr_fit` z-score."""
    x_clean = _sanitize_float32(x)
    out = np.zeros((x_clean.shape[0], params.n_components), dtype=np.float32)
    if valid_mask is None:
        proj = params.pca.transform(x_clean - params.mean).astype(np.float32)
        out[:, : params.actual_components] = apply_zscore(proj, params.zscore)
        return out

    m_idx = np.where(np.asarray(valid_mask, dtype=bool))[0]
    if m_idx.size > 0:
        proj_m = params.pca.transform(x_clean[m_idx] - params.mean).astype(np.float32)
        out[m_idx, : params.actual_components] = apply_zscore(proj_m, params.zscore)
    return out


def fit_apply_pca_zscore(
    x: np.ndarray,
    fit_idx: np.ndarray,
    n_components: int,
    seed: int = 42,
    center: bool = False,
    clip: float = 6.0,
    valid_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, PCATransformParams]:
    """Fit PCA + z-score on `fit_idx` and transform all rows of `x`."""
    params = fit_pca_zscore(
        x, fit_idx, n_components=n_components, seed=seed, center=center, clip=clip
    )
    return apply_pca_zscore(x, params, valid_mask=valid_mask), params


def fit_tissue_pca_zscore(
    gtex_mat: np.ndarray,
    fit_idx: np.ndarray,
    n_components: int = 16,
    seed: int = 42,
    clip: float = 6.0,
    obs_tissue_idx: Optional[np.ndarray] = None,
    exclude_tissue_idx: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, PCATransformParams]:
    """Fit tissue-level PCA across observed GTEx tissues using ONLY `tr_fit` genes.

    `gtex_mat` has shape `[num_genes, num_tissues]`. Only `gtex_mat[fit_idx, :]` is read,
    and when `obs_tissue_idx` or `exclude_tissue_idx` is provided, centering, PCA fitting,
    and post-PCA z-scoring are fitted strictly on observed tissue columns before projecting
    all tissues. Held-out tissues and non-`fit_idx` genes have zero influence on fitted
    parameters.
    """
    idx = np.asarray(fit_idx, dtype=np.int64)
    if idx.size == 0:
        raise ValueError("fit_idx must be non-empty when fitting tissue PCA.")
    x_t_fit = _sanitize_float32(gtex_mat[idx, :]).T  # [T, len(fit_idx)]
    n_tissues = int(x_t_fit.shape[0])

    if obs_tissue_idx is not None and exclude_tissue_idx is not None:
        raise ValueError("Specify at most one of obs_tissue_idx or exclude_tissue_idx.")
    if obs_tissue_idx is not None:
        tissue_idx = np.asarray(obs_tissue_idx, dtype=np.int64).ravel()
        if tissue_idx.size == 0:
            raise ValueError("obs_tissue_idx must be non-empty when fitting tissue PCA.")
        if int(tissue_idx.min()) < 0 or int(tissue_idx.max()) >= n_tissues:
            raise ValueError(
                f"obs_tissue_idx out of bounds for {n_tissues} tissues: "
                f"[{int(tissue_idx.min())}, {int(tissue_idx.max())}]"
            )
    elif exclude_tissue_idx is not None:
        excl = set(np.asarray(exclude_tissue_idx, dtype=np.int64).ravel().tolist())
        tissue_idx = np.array([i for i in range(n_tissues) if i not in excl], dtype=np.int64)
        if tissue_idx.size == 0:
            raise ValueError("exclude_tissue_idx excluded all GTEx tissue columns.")
    else:
        tissue_idx = np.arange(n_tissues, dtype=np.int64)

    return fit_apply_pca_zscore(
        x_t_fit,
        tissue_idx,
        n_components=n_components,
        seed=seed,
        center=True,
        clip=clip,
    )


def fit_log1p_max_scale(
    values: np.ndarray,
    fit_idx: np.ndarray,
    min_scale: float = 1.0,
) -> float:
    """Fit a frozen `max(log1p(values[fit_idx]).max(), min_scale)` denominator strictly on `fit_idx`."""
    idx = np.asarray(fit_idx, dtype=np.int64)
    if idx.size == 0:
        raise ValueError("fit_idx must be non-empty when fitting log1p max scale.")
    v_fit = np.maximum(_sanitize_float32(values[idx]), 0.0)
    return max(float(np.log1p(v_fit).max()), float(min_scale))


def apply_log1p_max_scale(
    values: np.ndarray,
    scale: float,
    clip_max: Optional[float] = 1.0,
) -> np.ndarray:
    """Apply a frozen `log1p` max-normalization denominator with safe clipping."""
    v = np.maximum(_sanitize_float32(values), 0.0)
    out = np.log1p(v) / max(float(scale), 1e-6)
    if clip_max is not None:
        out = np.clip(out, 0.0, float(clip_max))
    return out.astype(np.float32)


def fit_apply_log1p_max_scale(
    values: np.ndarray,
    fit_idx: np.ndarray,
    min_scale: float = 1.0,
    clip_max: Optional[float] = 1.0,
) -> Tuple[np.ndarray, float]:
    """Fit `log1p` max scale strictly on `fit_idx` and transform all elements with safe clipping."""
    scale = fit_log1p_max_scale(values, fit_idx, min_scale=min_scale)
    return apply_log1p_max_scale(values, scale, clip_max=clip_max), scale


def fit_median_threshold(values: np.ndarray, fit_idx: np.ndarray) -> float:
    """Compute a frozen median threshold strictly on `values[fit_idx]`."""
    idx = np.asarray(fit_idx, dtype=np.int64)
    if idx.size == 0:
        raise ValueError("fit_idx must be non-empty when fitting median threshold.")
    v = np.asarray(values, dtype=np.float64)[idx]
    return float(np.median(v))


def fit_quantile_threshold(values: np.ndarray, fit_idx: np.ndarray, q: float) -> float:
    """Compute a frozen quantile threshold strictly on `values[fit_idx]`."""
    idx = np.asarray(fit_idx, dtype=np.int64)
    if idx.size == 0:
        raise ValueError("fit_idx must be non-empty when fitting quantile threshold.")
    v = np.asarray(values, dtype=np.float64)[idx]
    return float(np.quantile(v, float(q)))


def apply_threshold(values: np.ndarray, threshold: float, op: str = "<=") -> np.ndarray:
    """Apply a frozen scalar threshold to produce binary int64 indicators."""
    arr = np.asarray(values)
    thr = float(threshold)
    if op == "<=":
        return (arr <= thr).astype(np.int64)
    if op == ">=":
        return (arr >= thr).astype(np.int64)
    if op == "<":
        return (arr < thr).astype(np.int64)
    if op == ">":
        return (arr > thr).astype(np.int64)
    raise ValueError(f"Unsupported threshold comparison operator: {op!r}")


def fit_apply_median_threshold(
    values: np.ndarray, fit_idx: np.ndarray, op: str = "<="
) -> Tuple[np.ndarray, float]:
    """Fit median threshold strictly on `fit_idx` and apply it to all elements."""
    thr = fit_median_threshold(values, fit_idx)
    return apply_threshold(values, thr, op=op), thr


def fit_apply_quantile_threshold(
    values: np.ndarray, fit_idx: np.ndarray, q: float, op: str = ">="
) -> Tuple[np.ndarray, float]:
    """Fit quantile threshold strictly on `fit_idx` and apply it to all elements."""
    thr = fit_quantile_threshold(values, fit_idx, q)
    return apply_threshold(values, thr, op=op), thr


def zscore_train_only(
    x: np.ndarray,
    train_idx: np.ndarray,
    clip: float = 6.0,
) -> np.ndarray:
    """Standardize columns of `x` using mean/std computed strictly on `train_idx`."""
    arr = _sanitize_float32(x)
    if arr.shape[1] == 0:
        return arr
    out, _ = fit_apply_zscore(arr, train_idx, clip=clip)
    return out


def train_only_median_threshold(values: np.ndarray, train_idx: np.ndarray) -> float:
    """Compute a median threshold strictly on `train_idx`."""
    return fit_median_threshold(values, train_idx)


def train_only_quantile_labels(
    scores: np.ndarray,
    train_idx: np.ndarray,
    q: float = 0.65,
) -> Tuple[np.ndarray, float]:
    """Compute binary labels using a quantile threshold fit strictly on `train_idx`."""
    return fit_apply_quantile_threshold(scores, train_idx, q=q, op=">=")


def split_gene_universe(
    num_genes: int,
    num_candidates: int,
    num_cal_genes: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Randomly split gene indices into sorted (train_genes, cal_genes, cand_genes)."""
    splits = split_gene_indices(
        num_genes=num_genes,
        num_candidates=num_candidates,
        num_cal_genes=num_cal_genes,
        rng=rng,
        val_frac=0.0,
        cand_first=True,
    )
    return splits.train_genes, splits.cal_genes, splits.cand_genes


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
    """Select and canonically order the gene universe using ONLY observable 26.09 signals."""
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

    joined = joined.drop("_score_2609_rank").sort("targetId")
    return joined


def cap_primekg_context_edges(
    ranked_ctx: Sequence[Tuple[str, Sequence[int]]],
    ctx_type: Dict[str, str],
    max_ctx_edges: int,
) -> List[Tuple[int, int, str]]:
    """Cap PrimeKG context edges fairly per context node using canonical gene ordering."""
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
    """Fit GTEx tissue PCA and gene expression PCA strictly on observed tissues & train_genes."""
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

    X_t_obs = gtex_mat[train_genes][:, obs_gtex_cols].T  # [T_obs, N_train]
    X_t_mu = X_t_obs.mean(axis=0, keepdims=True)
    n_comp_t = min(tissue_pca_dim, X_t_obs.shape[0] - 1, X_t_obs.shape[1])

    tissue_pca_all = np.zeros((n_tissues, tissue_pca_dim), dtype=np.float32)
    tissue_pca_params = SimpleNamespace(pca=None, mean=X_t_mu)
    if n_comp_t >= 1:
        tissue_pca_all, tissue_pca_params = fit_tissue_pca_zscore(
            gtex_mat,
            train_genes,
            n_components=tissue_pca_dim,
            seed=seed,
            obs_tissue_idx=obs_gtex_cols,
        )

    X_g_obs = gtex_mat[:, obs_gtex_cols]
    X_g_train = X_g_obs[train_genes, :]
    n_comp_g = min(gene_pca_dim, X_g_train.shape[0] - 1, X_g_train.shape[1])

    gene_expr_pca = np.zeros((n_genes, gene_pca_dim), dtype=np.float32)
    pca_g = None
    if n_comp_g >= 1:
        pca_g = PCA(n_components=n_comp_g, random_state=seed).fit(X_g_train)
        raw_gene_pca = pca_g.transform(X_g_obs).astype(np.float32)
        gene_expr_pca[:, :n_comp_g] = zscore_train_only(raw_gene_pca, train_genes)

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
            "tissue_pca_params": tissue_pca_params,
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
    """Populate non-gene node features in-place using connected `train_genes` only."""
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
