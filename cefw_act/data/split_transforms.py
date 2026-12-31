"""Centralized split ownership and fit-transform isolation utilities for CEFW oracles.

Every statistical transform (z-score standardization, PCA projection, median thresholding,
and quantile thresholding) is split into pure `fit_*` and `apply_*` functions so that
parameters are estimated strictly on `tr_fit` and frozen before transforming `tr_val`,
`cal_genes`, and `cand_genes`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from sklearn.decomposition import PCA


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
