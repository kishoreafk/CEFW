"""Stage 3 v4 Zero-Leakage Blind External Validation Oracle for IBD (MONDO_0005265 + IBDverse QTS000045).

Strictly open-access, zero-leakage replay oracle modeled on `RealADv4Oracle` & `RealT2Dv4Oracle`:
  1. PrimeKG IBD Stripping: strips ALL IBD / Crohn's disease / ulcerative colitis disease nodes
     (MONDO_0005265, MONDO_0005011, MONDO_0005101 + related IBD MONDO/name-matched nodes) AND
     2-hop disease-indicated drugs, enforcing `ibd_disease_edges == 0` via an explicit
     `RuntimeError` guard (active even under `python3 -O`).
  2. Explicit relation separation (`REL_GENE_TISSUE = 0`, `REL_GENE_DISEASE = 1`,
     `REL_GENE_GENE = 2`, `REL_GENE_CTX = 3`) matching locked Phase 1 `canonical_locked.yaml`.
  3. Disjoint `G_0` (observed GI/blood eQTL studies) and `U_0` (held-out oracle tissues,
     including IBDverse `QTS000045` PMID 42236949 + held-out immune/GI studies), enforced via
     explicit `RuntimeError` guards.
  4. Train-only (`tr_fit`) fit-transform isolation for GTEx v10 PCA, ESM-2 650M PCA-32,
     z-scoring, quantile thresholds, and non-gene node feature aggregation.
  5. Self-count shortcut protection: inspects static `node_features` columns on `tr_fit`
     observed edges vs. tissue-matched nulls against `is_nonnull` and masks any correlated
     static shortcut columns via `summary_mask_feat_cols` and `MaskedEgoCacheProxy`.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import polars as pl

from cefw_act.data.primekg_strip import (
    IBD_EXCLUDE_REGEX,
    IBD_MONDO_IDS,
    IBD_NAME_REGEX,
    match_disease_nodes,
    strip_disease_and_2hop_drugs,
)
from cefw_act.data.proxy_replay_v3 import (
    _active_disk_cache_dir,
    _atomic_write_pickle,
    _hash_cache_key,
    load_gtex_v10_matrix,
)
from cefw_act.data.proxy_replay_v4 import (
    CAUSAL_REL_TYPES,
    REL_GENE_CTX,
    align_esm2_matrix,
    fit_train_only_esm2_pca,
)
from cefw_act.data.split_transforms import (
    aggregate_train_only_node_features,
    apply_threshold,
    cap_primekg_context_edges,
    fit_apply_zscore,
    fit_inductive_gtex_features,
    fit_quantile_threshold,
    split_gene_indices,
)
from cefw_act.data.split_verifier import (
    assert_unique_keys,
    deduplicate_by_key,
    verify_oracle_integrity,
)
from cefw_act.data.synthetic_oracle import (
    ANC_EUR,
    ANC_SAS,
    EdgeArray,
    NODE_DISEASE,
    NODE_TISSUE,
    QueryPoolMetadata,
    REL_GENE_GENE,
    REL_GENE_TISSUE,
)
from cefw_act.data.universe_selection import select_temporal_gene_universe
from cefw_act.models.loto_calibration import MaskedEgoCacheProxy

IBD_OBS_TISSUES: List[str] = [
    "QTD000201_GTEx_colon_sigmoid",
    "QTD000206_GTEx_colon_transverse",
    "QTD000311_GTEx_small_intestine",
    "QTD000356_GTEx_blood",
]

IBD_HELDOUT_TISSUES: List[str] = [
    "QTD000609_OneK1K_CD14_Mono",
    "QTD000599_OneK1K_CD4_NC",
    "QTD000021_BLUEPRINT_monocyte",
    "QTD000058_CEDAR_transverse_colon",
    "QTD000459_Schmiedel_Tcell_CD4_naive",
]

IBD_EQTL_TO_GTEX_V10: Dict[str, str] = {
    "QTD000201_GTEx_colon_sigmoid": "Colon_Sigmoid",
    "QTD000206_GTEx_colon_transverse": "Colon_Transverse",
    "QTD000311_GTEx_small_intestine": "Small_Intestine_Terminal_Ileum",
    "QTD000356_GTEx_blood": "Whole_Blood",
    "QTD000609_OneK1K_CD14_Mono": "Whole_Blood",
    "QTD000599_OneK1K_CD4_NC": "Whole_Blood",
    "QTD000021_BLUEPRINT_monocyte": "Whole_Blood",
    "QTD000058_CEDAR_transverse_colon": "Colon_Transverse",
    "QTD000459_Schmiedel_Tcell_CD4_naive": "Whole_Blood",
}

_GNOMAD_COLS: List[str] = [
    "lof.oe",
    "lof.pLI",
    "lof.pNull",
    "lof.pRec",
    "lof.oe_ci.upper",
    "lof.z_score",
    "mis.oe",
    "mis.oe_ci.upper",
    "mis.z_score",
]


def resolve_ibd_gtex_tissue(
    tissue_name: str,
    t_to_col: Mapping[str, int],
    explicit_map: Optional[Mapping[str, str]] = None,
) -> str:
    """Resolve an IBD eQTL tissue/cell label (including IBDverse QTS000045) to a GTEx v10 column."""
    if explicit_map and tissue_name in explicit_map and explicit_map[tissue_name] in t_to_col:
        return str(explicit_map[tissue_name])
    if tissue_name in IBD_EQTL_TO_GTEX_V10 and IBD_EQTL_TO_GTEX_V10[tissue_name] in t_to_col:
        return IBD_EQTL_TO_GTEX_V10[tissue_name]

    low = str(tissue_name).lower()
    candidates: List[str] = []
    if "sigmoid" in low:
        candidates.extend(["Colon_Sigmoid", "Colon_Transverse"])
    elif "colon" in low or "rectum" in low or "rectal" in low or "gut" in low or "mucosa" in low:
        candidates.extend(["Colon_Transverse", "Colon_Sigmoid"])
    elif "ileum" in low or "small_intestine" in low or "intestin" in low or "duoden" in low:
        candidates.extend(["Small_Intestine_Terminal_Ileum", "Colon_Transverse"])
    elif "spleen" in low:
        candidates.extend(["Spleen", "Whole_Blood"])
    elif "esophag" in low:
        candidates.extend(["Esophagus_Mucosa", "Colon_Transverse"])
    elif "stomach" in low:
        candidates.extend(["Stomach", "Small_Intestine_Terminal_Ileum"])
    candidates.append("Whole_Blood")

    for cand in candidates:
        if cand in t_to_col:
            return cand
    if t_to_col:
        return next(iter(t_to_col.keys()))
    raise RuntimeError(f"GTEx v10 tissue map is empty; cannot resolve '{tissue_name}'.")


def load_primekg_ibd_stripped_context(
    primekg_dir: str | Path,
    gene_symbols: List[str],
    max_context_nodes: int = 450,
    max_ppi_edges: int = 45000,
    max_ctx_edges: int = 22000,
    cache_dir: Optional[str | Path] = None,
) -> dict:
    """Load PrimeKG and strip ALL IBD/Crohn/UC disease nodes and 2-hop drugs.

    Enforces `ibd_disease_edges == 0` via an explicit `RuntimeError` guard (active under `-O`).
    """
    primekg_dir = Path(primekg_dir)
    nodes_path = primekg_dir / "nodes.csv"
    edges_path = primekg_dir / "edges.csv"
    disk_cache = _active_disk_cache_dir(cache_dir)
    cache_path: Optional[Path] = None
    if disk_cache is not None:
        st_n = nodes_path.stat()
        st_e = edges_path.stat()
        key = _hash_cache_key([
            "primekg_ibd",
            st_n.st_size,
            st_n.st_mtime_ns,
            st_e.st_size,
            st_e.st_mtime_ns,
            max_context_nodes,
            max_ppi_edges,
            max_ctx_edges,
            gene_symbols,
        ])
        cache_path = disk_cache / f"primekg_ibd_{key}.pkl"
        if cache_path.exists():
            try:
                with open(cache_path, "rb") as fh:
                    cached = pickle.load(fh)
                if int(cached.get("ibd_disease_edges", -1)) == 0:
                    return cached
            except Exception:
                pass

    nodes = pl.read_csv(nodes_path, infer_schema=False)
    ibd_node_idx, ibd_names = match_disease_nodes(
        nodes,
        mondo_ids=IBD_MONDO_IDS,
        name_regex=IBD_NAME_REGEX,
        exclude_regex=IBD_EXCLUDE_REGEX,
    )

    pkg_genes = nodes.filter(pl.col("node_type") == "gene/protein")
    sym_to_pkg: Dict[str, str] = {}
    for row in pkg_genes.select(["node_index", "node_name"]).iter_rows():
        if row[1] not in sym_to_pkg:
            sym_to_pkg[row[1]] = row[0]

    universe_pkg_to_gid: Dict[str, int] = {}
    for gid, sym in enumerate(gene_symbols):
        if sym and sym in sym_to_pkg:
            universe_pkg_to_gid[sym_to_pkg[sym]] = gid
    universe_pkg_set = set(universe_pkg_to_gid.keys())
    node_type_map = dict(zip(nodes["node_index"].to_list(), nodes["node_type"].to_list()))

    edges = pl.read_csv(edges_path, infer_schema=False)
    ecols = edges.columns
    x_col = "x_index" if "x_index" in ecols else ecols[2]
    y_col = "y_index" if "y_index" in ecols else ecols[3]
    r_col = "relation" if "relation" in ecols else ecols[0]

    n_raw = len(edges)
    edges_clean, stripped_drug_idx, n_stripped, n_stripped_drug_edges = (
        strip_disease_and_2hop_drugs(
            edges,
            nodes,
            ibd_node_idx,
            x_col=x_col,
            y_col=y_col,
            disease_label="IBD",
        )
    )
    stripped_all = ibd_node_idx | stripped_drug_idx

    # Explicit -O-safe RuntimeError guard verifying zero IBD disease edges remain
    ibd_idx_list = list(ibd_node_idx)
    ibd_disease_edges = int(
        len(
            edges_clean.filter(
                pl.col(x_col).is_in(ibd_idx_list) | pl.col(y_col).is_in(ibd_idx_list)
            )
        )
    )
    if ibd_disease_edges != 0:
        raise RuntimeError(
            f"LEAKAGE: ibd_disease_edges={ibd_disease_edges} != 0 after PrimeKG IBD stripping!"
        )

    deg_types = ["gene/protein", "disease", "pathway", "drug", "biological_process", "anatomy"]
    dt_to_col = {t: i for i, t in enumerate(deg_types)}
    pkg_deg_feats = np.zeros((len(gene_symbols), len(deg_types)), dtype=np.float32)
    ppi_pairs = set()
    ctx_adj: Dict[str, List[int]] = {}
    ctx_type: Dict[str, str] = {}

    universe_pkg_list = list(universe_pkg_set)
    edges_rel = edges_clean.filter(
        pl.col(x_col).is_in(universe_pkg_list) | pl.col(y_col).is_in(universe_pkg_list)
    )
    for rel, x_id, y_id in edges_rel.select([r_col, x_col, y_col]).iter_rows():
        in_x = x_id in universe_pkg_set
        in_y = y_id in universe_pkg_set
        if in_x:
            gx = universe_pkg_to_gid[x_id]
            ty = node_type_map.get(y_id, "")
            ci = dt_to_col.get(ty)
            if ci is not None:
                pkg_deg_feats[gx, ci] += 1.0
            if in_y and rel == "protein_protein":
                gy = universe_pkg_to_gid[y_id]
                if gx != gy:
                    ppi_pairs.add((min(gx, gy), max(gx, gy)))
            elif (not in_y) and ty in ("disease", "pathway", "drug"):
                ctx_adj.setdefault(y_id, []).append(gx)
                ctx_type[y_id] = ty
        if in_y:
            gy = universe_pkg_to_gid[y_id]
            tx = node_type_map.get(x_id, "")
            ci = dt_to_col.get(tx)
            if ci is not None:
                pkg_deg_feats[gy, ci] += 1.0
            if (not in_x) and tx in ("disease", "pathway", "drug"):
                ctx_adj.setdefault(x_id, []).append(gy)
                ctx_type[x_id] = tx

    leaked_ctx = set(ctx_adj.keys()) & stripped_all
    if leaked_ctx:
        raise RuntimeError(
            f"LEAKAGE: {len(leaked_ctx)} stripped IBD disease/drug node(s) remained in ctx_adj!"
        )

    ranked_ctx = sorted(
        [(k, v) for k, v in ctx_adj.items() if len(v) >= 4],
        key=lambda kv: (-len(kv[1]), kv[0]),
    )[:max_context_nodes]
    ppi_list = sorted(ppi_pairs)
    if len(ppi_list) > max_ppi_edges:
        step = len(ppi_list) / float(max_ppi_edges)
        ppi_list = [ppi_list[int(i * step)] for i in range(max_ppi_edges)]
    ctx_edges_out = cap_primekg_context_edges(ranked_ctx, ctx_type, max_ctx_edges)

    print(
        f"  [PrimeKG-IBD] Stripped {n_stripped} edges across {len(ibd_node_idx)} IBD/Crohn/UC disease nodes "
        f"({ibd_names[:6]}) and {len(stripped_drug_idx)} 2-hop drug nodes ({n_stripped_drug_edges} drug edges); "
        f"ibd_disease_edges={ibd_disease_edges}; kept {len(ppi_list)} PPI edges, "
        f"{len(ranked_ctx)} non-IBD ctx nodes, {len(ctx_edges_out)} ctx edges"
    )
    result = {
        "n_raw_edges": n_raw,
        "ibd_disease_edges": ibd_disease_edges,
        "n_stripped_ibd_edges": n_stripped,
        "ibd_nodes_stripped": ibd_names,
        "n_stripped_drug_nodes": len(stripped_drug_idx),
        "n_stripped_drug_edges": n_stripped_drug_edges,
        "genes_matched_primekg": len(universe_pkg_to_gid),
        "pkg_deg_feats": np.log1p(pkg_deg_feats),
        "ppi_pairs": ppi_list,
        "num_ctx_nodes": len(ranked_ctx),
        "ctx_edges": ctx_edges_out,
    }
    if cache_path is not None:
        try:
            _atomic_write_pickle(cache_path, result)
        except OSError:
            pass
    return result


def detect_static_shortcut_cols(
    node_features: np.ndarray,
    obs_edges_0: EdgeArray,
    tr_fit: np.ndarray,
    obs_tissue_nids: Sequence[int],
    core_dim: int,
    *,
    corr_threshold: float = 0.85,
    seed: int = 42,
) -> Tuple[int, ...]:
    """Detect static `node_features` columns spuriously correlated with `is_nonnull` on `tr_fit`.

    Uses ONLY `tr_fit` genes and observed `G_0` edges (zero `tr_val`/`cal`/`cand`/`U_0` access)
    with a local deterministic RNG so caller RNG state is untouched.
    """
    tr_set = set(int(g) for g in np.asarray(tr_fit, dtype=np.int64).tolist())
    obs_t_set = set(int(t) for t in obs_tissue_nids)
    if not tr_set or not obs_t_set or core_dim <= 0:
        return ()

    pos_pairs = set()
    for s, d, r in zip(obs_edges_0.src.tolist(), obs_edges_0.dst.tolist(), obs_edges_0.rel_type.tolist()):
        if int(r) == REL_GENE_TISSUE and int(s) in obs_t_set and int(d) in tr_set:
            pos_pairs.add((int(s), int(d)))
    if len(pos_pairs) < 8:
        return ()

    pos_dst = [d for _s, d in sorted(pos_pairs)]
    rng = np.random.default_rng(int(seed) + 7919)
    tr_arr = np.sort(np.asarray(list(tr_set), dtype=np.int64))
    t_arr = np.sort(np.asarray(list(obs_t_set), dtype=np.int64))

    neg_dst: List[int] = []
    attempts = 0
    target_neg = len(pos_dst)
    while len(neg_dst) < target_neg and attempts < target_neg * 15:
        attempts += 1
        t_nid = int(t_arr[int(rng.integers(0, len(t_arr)))])
        g_id = int(tr_arr[int(rng.integers(0, len(tr_arr)))])
        if (t_nid, g_id) not in pos_pairs:
            neg_dst.append(g_id)
    if len(neg_dst) < 8:
        return ()

    all_dst = np.array(pos_dst + neg_dst, dtype=np.int64)
    y = np.concatenate(
        [np.ones(len(pos_dst), dtype=np.float64), np.zeros(len(neg_dst), dtype=np.float64)]
    )
    y_c = y - y.mean()
    y_norm = float(np.linalg.norm(y_c))
    if y_norm < 1e-8:
        return ()

    X = np.asarray(node_features[all_dst, :core_dim], dtype=np.float64)
    X_c = X - X.mean(axis=0, keepdims=True)
    X_norm = np.linalg.norm(X_c, axis=0)
    valid = X_norm > 1e-8
    corrs = np.zeros(core_dim, dtype=np.float64)
    corrs[valid] = np.abs((X_c[:, valid] * y_c[:, None]).sum(axis=0) / (X_norm[valid] * y_norm))

    flagged = tuple(int(c) for c in np.where(corrs >= float(corr_threshold))[0].tolist())
    return flagged


def build_ibd_masked_ego_proxy(
    ego_cache,
    zero_cols: Optional[Sequence[int]] = None,
) -> MaskedEgoCacheProxy:
    """Wrap an `EgoSubgraphCache` in `MaskedEgoCacheProxy` for self-count shortcut masking.

    Masks self and neighbor-mean summary columns for every column in `zero_cols` while
    leaving unmasked 2-hop scorer tensors untouched.
    """
    if zero_cols is None:
        base_cols = getattr(ego_cache, "summary_mask_feat_cols", ())
    else:
        base_cols = zero_cols
    feat_dim = int(getattr(ego_cache, "feat_dim", 0))
    rel_stat_dim = int(getattr(ego_cache, "rel_stat_dim", 0))
    nbr_offset = feat_dim + rel_stat_dim
    expanded: set[int] = set()
    for c in base_cols:
        ci = int(c)
        if 0 <= ci < feat_dim:
            expanded.add(ci)
            if nbr_offset > 0:
                expanded.add(nbr_offset + ci)
        elif ci >= 0:
            expanded.add(ci)
    return MaskedEgoCacheProxy(ego_cache, sorted(expanded))


def _fit_nondegenerate_binary_threshold(
    scores: np.ndarray,
    tr_fit: np.ndarray,
    q: float = 0.65,
) -> Tuple[np.ndarray, float]:
    """Fit a train-only quantile threshold on `scores[tr_fit]` with a non-degenerate zero guard.

    When `>= q` of `tr_fit` genes have `scores == 0.0`, the fitted quantile threshold is `<= 0.0`,
    which would cause `scores >= 0.0` to label 100% of non-negative genes as class `1`.
    In that case, switch to strict `>` at `0.0` so zeros remain class `0` and positive scores
    are class `1`.
    """
    arr = np.asarray(scores)
    thr = fit_quantile_threshold(arr, tr_fit, float(q))
    if thr <= 0.0:
        return apply_threshold(arr, 0.0, op=">"), 0.0
    return apply_threshold(arr, thr, op=">="), thr


def _resolve_ibd_tissue_splits(
    eq: pl.DataFrame,
    obs_tissues: Optional[Sequence[str]],
    heldout_tissues: Optional[Sequence[str]],
) -> Tuple[List[str], List[str], Dict[str, str]]:
    """Determine disjoint G_0 and U_0 tissue lists plus optional GTEx v10 mapping from eQTL table."""
    explicit_gtex: Dict[str, str] = {}
    if "gtex_v10_tissue" in eq.columns:
        for t_name, gtex_name in (
            eq.select(["tissue", "gtex_v10_tissue"]).unique().iter_rows()
        ):
            if t_name and gtex_name:
                explicit_gtex[str(t_name)] = str(gtex_name)

    if obs_tissues is not None and heldout_tissues is not None:
        g0 = list(dict.fromkeys(str(t) for t in obs_tissues))
        u0 = list(dict.fromkeys(str(t) for t in heldout_tissues))
    elif "split" in eq.columns:
        g0 = sorted(eq.filter(pl.col("split") == "G_0")["tissue"].unique().to_list())
        u0 = sorted(eq.filter(pl.col("split") == "U_0")["tissue"].unique().to_list())
    else:
        present = set(eq["tissue"].unique().to_list())
        g0 = [t for t in IBD_OBS_TISSUES if t in present]
        u0 = [t for t in IBD_HELDOUT_TISSUES if t in present]

    # Explicit -O-safe RuntimeError guards for G_0 / U_0 disjointness
    if not g0:
        raise RuntimeError("RealIBDv4Oracle: G_0 (observed) tissue list is empty.")
    if not u0:
        raise RuntimeError("RealIBDv4Oracle: U_0 (held-out) tissue list is empty.")
    overlap = sorted(set(g0) & set(u0))
    if overlap:
        raise RuntimeError(
            f"LEAKAGE: G_0 and U_0 tissues are NOT disjoint in RealIBDv4Oracle! Overlap: {overlap}"
        )
    return g0, u0, explicit_gtex


class RealIBDv4Oracle:
    """IBD v4 zero-leakage blind external validation oracle (MONDO_0005265 + IBDverse QTS000045)."""

    def __init__(
        self,
        ibd_overlay_dir: str | Path,
        primekg_dir: str | Path,
        gtex_path: str | Path,
        gnomad_path: Optional[str | Path] = None,
        esm2_map: Optional[Dict[str, np.ndarray]] = None,
        esm2_pca_dim: int = 32,
        seed: int = 42,
        max_genes: int = 3600,
        num_candidates: int = 350,
        num_cal_genes: int = 500,
        val_frac: float = 0.2,
        obs_tissues: Optional[Sequence[str]] = None,
        heldout_tissues: Optional[Sequence[str]] = None,
        shortcut_corr_threshold: float = 0.85,
        primekg_cache: Optional[dict] = None,
        gtex_cache: Optional[Tuple[np.ndarray, List[str], Dict[str, int]]] = None,
        overlay_cache: Optional[dict] = None,
    ):
        self.ibd_overlay_dir = Path(ibd_overlay_dir)
        self.primekg_dir = Path(primekg_dir)
        self.gtex_path = Path(gtex_path)
        self.gnomad_path = Path(gnomad_path) if gnomad_path is not None else None
        self.esm2_map = esm2_map
        self.esm2_pca_dim = int(esm2_pca_dim) if esm2_map is not None else 0
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.num_candidates = int(num_candidates)
        self.num_cal_genes = int(num_cal_genes)
        self.val_frac = float(val_frac)
        self.max_genes = int(max_genes)
        self.shortcut_corr_threshold = float(shortcut_corr_threshold)
        self.num_rel_types = 4
        self._explicit_obs_tissues = list(obs_tissues) if obs_tissues is not None else None
        self._explicit_heldout_tissues = list(heldout_tissues) if heldout_tissues is not None else None
        self._build(
            primekg_cache=primekg_cache,
            gtex_cache=gtex_cache,
            overlay_cache=overlay_cache,
        )

    def _load_gnomad_table(self, candidate_gene_ids: Sequence[str]) -> Tuple[pl.DataFrame, bool]:
        """Load gnomAD v4.1 constraint table if available, else return a zero-filled fallback."""
        candidates: List[Path] = []
        if self.gnomad_path is not None:
            candidates.append(self.gnomad_path)
        candidates.append(self.ibd_overlay_dir / "gnomad_v41_primekg_genes.parquet")
        for p in candidates:
            if p.exists():
                return pl.read_parquet(p), True
        # Graceful zero-filled fallback when gnomAD constraint file is not present
        fallback = pl.DataFrame(
            {
                "gene_id": list(dict.fromkeys(candidate_gene_ids)),
                **{c: np.zeros(len(dict.fromkeys(candidate_gene_ids)), dtype=np.float32) for c in _GNOMAD_COLS},
            }
        )
        return fallback, False

    def _build(self, primekg_cache=None, gtex_cache=None, overlay_cache=None) -> None:
        if overlay_cache is not None and overlay_cache.get("max_genes") == self.max_genes:
            ov = overlay_cache
        else:
            ot_p = self.ibd_overlay_dir / "ot_ibd_2612_v4.parquet"
            if not ot_p.exists():
                raise RuntimeError(f"Missing IBD Open Targets overlay file: {ot_p}")
            ot = deduplicate_by_key(
                pl.read_parquet(ot_p),
                "targetId",
                sort_by=["targetId", "score_2609" if "score_2609" in pl.read_parquet_schema(ot_p) else "score_2612"],
                descending=[False, True],
                name="ot_ibd_v4",
            )
            # Ensure expected columns exist even for minimal synthetic fixtures
            if "score_2609" not in ot.columns:
                if "genetic_2612" in ot.columns:
                    ot = ot.with_columns(pl.col("genetic_2612").fill_null(0.0).cast(pl.Float32).alias("score_2609"))
                else:
                    ot = ot.with_columns(pl.col("score_2612").fill_null(0.0).cast(pl.Float32).alias("score_2609"))
            for col in ("gwas_cs_2612", "chembl_2612", "clinical_2612", "genetic_2612"):
                if col not in ot.columns:
                    ot = ot.with_columns(pl.lit(0.0).cast(pl.Float32).alias(col))
            if "symbol" not in ot.columns:
                ot = ot.with_columns(pl.col("targetId").alias("symbol"))

            eq_p = self.ibd_overlay_dir / "eqtl_ibd_highpip_edges.parquet"
            if not eq_p.exists():
                raise RuntimeError(f"Missing IBD eQTL overlay file: {eq_p}")
            eq = pl.read_parquet(eq_p)

            obs_tissues, heldout_tissues, explicit_gtex = _resolve_ibd_tissue_splits(
                eq, self._explicit_obs_tissues, self._explicit_heldout_tissues
            )

            gn, gnomad_available = self._load_gnomad_table(ot["targetId"].to_list())

            universe = select_temporal_gene_universe(
                ot=ot,
                eq=eq,
                gn=gn,
                obs_tissues=obs_tissues,
                max_genes=self.max_genes,
                ot_columns=[
                    "targetId",
                    "symbol",
                    "score_2609",
                    "score_2612",
                    "gwas_cs_2612",
                    "chembl_2612",
                    "clinical_2612",
                    "genetic_2612",
                ],
                pan=None,
                min_gnomad_genes=2500 if gnomad_available else 0,
            )
            joined = universe.joined
            assert_unique_keys(joined, "targetId", name="joined_ibd_v4")

            gene_ids = universe.gene_ids
            gene_symbols = universe.gene_symbols
            gene_to_idx = universe.gene_to_idx

            score_2609 = np.nan_to_num(joined["score_2609"].to_numpy().astype(np.float32), nan=0.0)
            score_2612 = np.nan_to_num(joined["score_2612"].to_numpy().astype(np.float32), nan=0.0)
            is_new_2612 = (score_2609 == 0.0) & (score_2612 > 0.0)
            has_clinical_2612 = np.nan_to_num(joined["clinical_2612"].to_numpy().astype(np.float32), nan=0.0) > 0.0
            has_chembl_2612 = np.nan_to_num(joined["chembl_2612"].to_numpy().astype(np.float32), nan=0.0) > 0.0
            has_gwas_cs_2612 = np.nan_to_num(joined["gwas_cs_2612"].to_numpy().astype(np.float32), nan=0.0) > 0.0

            gn_arrays = []
            for c in _GNOMAD_COLS:
                if c in joined.columns:
                    gn_arrays.append(np.nan_to_num(joined[c].to_numpy().astype(np.float32), nan=0.0))
                else:
                    gn_arrays.append(np.zeros(len(gene_ids), dtype=np.float32))
            feat_base_raw = np.column_stack(gn_arrays)

            eq_f = eq.filter(pl.col("gene_id").is_in(gene_ids))
            eq_agg = (
                eq_f.group_by(["gene_id", "tissue"])
                .agg(
                    [
                        pl.col("beta").mean().alias("mean_beta"),
                        pl.col("se").mean().alias("mean_se"),
                        pl.col("pip").max().alias("max_pip"),
                    ]
                )
                .sort(["gene_id", "tissue"])
            )

            ov = {
                "max_genes": self.max_genes,
                "ot_source_file": ot_p.name,
                "gnomad_available": gnomad_available,
                "obs_tissues": obs_tissues,
                "heldout_tissues": heldout_tissues,
                "explicit_gtex": explicit_gtex,
                "joined": joined,
                "gene_ids": gene_ids,
                "gene_symbols": gene_symbols,
                "gene_to_idx": gene_to_idx,
                "score_2609": score_2609,
                "score_2612": score_2612,
                "is_new_2612": is_new_2612,
                "has_clinical_2612": has_clinical_2612,
                "has_chembl_2612": has_chembl_2612,
                "has_gwas_cs_2612": has_gwas_cs_2612,
                "feat_base_raw": feat_base_raw,
                "eq_agg": eq_agg,
                "aligned_esm2_by_id": {},
            }

        self.overlay_cache = ov
        self.ot_source_file = ov["ot_source_file"]
        self.gnomad_available = bool(ov["gnomad_available"])
        self.obs_tissues = list(ov["obs_tissues"])
        self.heldout_tissues = list(ov["heldout_tissues"])

        # Runtime -O-safe G_0 / U_0 disjointness guard
        if not set(self.obs_tissues).isdisjoint(set(self.heldout_tissues)):
            overlap = sorted(set(self.obs_tissues) & set(self.heldout_tissues))
            raise RuntimeError(
                f"LEAKAGE: RealIBDv4Oracle G_0 and U_0 tissues overlap: {overlap}"
            )
        self.all_tissues = self.obs_tissues + self.heldout_tissues

        self.gene_ids = list(ov["gene_ids"])
        self.gene_symbols = list(ov["gene_symbols"])
        self.num_genes = len(self.gene_ids)
        self.gene_to_idx = dict(ov["gene_to_idx"])
        gene_to_idx = self.gene_to_idx

        splits = split_gene_indices(
            self.num_genes,
            self.num_candidates,
            self.num_cal_genes,
            self.rng,
            val_frac=self.val_frac,
            cand_first=True,
        )
        self.tr_fit = splits.tr_fit
        self.tr_val = splits.tr_val
        self.train_genes = splits.train_genes
        self.cal_genes = splits.cal_genes
        self.cand_genes = splits.cand_genes
        cand_set = set(int(g) for g in self.cand_genes)

        pkg = (
            load_primekg_ibd_stripped_context(self.primekg_dir, self.gene_symbols)
            if primekg_cache is None
            else primekg_cache
        )
        if int(pkg.get("ibd_disease_edges", -1)) != 0:
            raise RuntimeError(
                f"LEAKAGE: PrimeKG cache reports ibd_disease_edges={pkg.get('ibd_disease_edges')} != 0!"
            )
        self.primekg_meta = pkg

        if gtex_cache is None:
            gtex_mat, gtex_tissues, t_to_col = load_gtex_v10_matrix(self.gtex_path, self.gene_ids)
        else:
            gtex_mat, gtex_tissues, t_to_col = gtex_cache
        self.gtex_cache = (gtex_mat, gtex_tissues, t_to_col)

        eqtl_to_gtex = {
            t_name: resolve_ibd_gtex_tissue(t_name, t_to_col, explicit_map=ov.get("explicit_gtex"))
            for t_name in self.all_tissues
        }
        self.eqtl_to_gtex = eqtl_to_gtex

        # tr_fit-only GTEx v10 PCA-16 + gene PCA-8 (zero held-out GTEx / cand / cal leak!)
        tissue_pca_all, gene_expr_pca8, gene_t_pca16, _gtex_params = fit_inductive_gtex_features(
            gtex_mat=gtex_mat,
            gtex_tissues=gtex_tissues,
            t_to_col=t_to_col,
            train_genes=self.tr_fit,
            obs_tissues=self.obs_tissues,
            heldout_tissues=self.heldout_tissues,
            eqtl_to_gtex=eqtl_to_gtex,
            seed=self.seed,
            tissue_pca_dim=16,
            gene_pca_dim=8,
            return_params=True,
        )
        self.tissue_pca_params = _gtex_params["tissue_pca_params"]
        self.gene_pca8_params = _gtex_params["gene_pca8_params"]
        self.gene_t_pca16_zscore_params = _gtex_params["gene_t_pca16_zscore_params"]

        # tr_fit-only ESM-2 650M PCA-32
        aligned_esm2 = None
        if self.esm2_map is not None and self.esm2_pca_dim > 0:
            esm2_key = id(self.esm2_map)
            aligned_cache = ov.setdefault("aligned_esm2_by_id", {})
            aligned_esm2 = aligned_cache.get(esm2_key)
            if aligned_esm2 is None:
                aligned_esm2 = align_esm2_matrix(self.gene_ids, self.esm2_map)
                aligned_cache[esm2_key] = aligned_esm2
        esm2_pca, esm2_cov = fit_train_only_esm2_pca(
            self.gene_ids,
            self.tr_fit,
            self.esm2_map,
            n_components=self.esm2_pca_dim,
            seed=self.seed,
            aligned_esm2=aligned_esm2,
        )
        self.esm2_coverage = round(esm2_cov, 4)

        self.num_tissues = len(self.all_tissues)
        self.tissue_offset = self.num_genes
        self.disease_offset = self.num_genes + self.num_tissues
        self.ctx_offset = self.disease_offset
        self.num_ctx_nodes = int(pkg["num_ctx_nodes"])
        self.num_nodes = self.ctx_offset + self.num_ctx_nodes
        tissue_to_nid = {t: self.tissue_offset + i for i, t in enumerate(self.all_tissues)}

        self.node_type = np.zeros(self.num_nodes, dtype=np.int64)
        self.node_type[self.tissue_offset:self.disease_offset] = NODE_TISSUE
        self.node_type[self.disease_offset:] = NODE_DISEASE

        self.node_ancestry = np.zeros(self.num_nodes, dtype=np.int64)
        for t in self.heldout_tissues:
            self.node_ancestry[tissue_to_nid[t]] = ANC_SAS

        # Open Targets 26.09 / 26.12 labels (NEVER placed in node_features!)
        self.score_2609 = ov["score_2609"].copy()
        self.score_2612 = ov["score_2612"].copy()
        self.is_new_2612 = ov["is_new_2612"].copy()
        self.has_clinical_2612 = ov["has_clinical_2612"].copy()
        self.has_chembl_2612 = ov["has_chembl_2612"].copy() | self.has_clinical_2612
        self.has_gwas_cs_2612 = ov["has_gwas_cs_2612"].copy()
        self.true_label, self.thr_2612 = _fit_nondegenerate_binary_threshold(
            self.score_2612, self.tr_fit, q=0.65
        )
        self.label_2609, self.thr_2609 = _fit_nondegenerate_binary_threshold(
            self.score_2609, self.tr_fit, q=0.65
        )
        # Explicit -O-safe RuntimeError guard against degenerate constant binary labels on tr_fit
        for _lbl_name, _lbl_arr, _sc_arr in (
            ("label_2609", self.label_2609, self.score_2609),
            ("true_label", self.true_label, self.score_2612),
        ):
            _sc_fit = np.asarray(_sc_arr)[self.tr_fit]
            if np.unique(_sc_fit).size > 1:
                _u_lbl = set(int(v) for v in np.unique(_lbl_arr[self.tr_fit]).tolist())
                if _u_lbl != {0, 1}:
                    raise RuntimeError(
                        f"RealIBDv4Oracle degenerate binary target: {_lbl_name}[tr_fit] is constant "
                        f"(unique labels={sorted(_u_lbl)}) despite non-constant scores "
                        f"(min={float(_sc_fit.min()):.6g}, max={float(_sc_fit.max()):.6g})."
                    )

        feat_base_z, self.feat_base_zscore_params = fit_apply_zscore(ov["feat_base_raw"], self.tr_fit)
        pkg_deg_z, self.pkg_deg_zscore_params = fit_apply_zscore(pkg["pkg_deg_feats"], self.tr_fit)

        core_dim = 9 + 6 + 8 + 16 + self.esm2_pca_dim
        self.core_dim = core_dim
        self.feature_dim = core_dim + 4
        self.node_features = np.zeros((self.num_nodes, self.feature_dim), dtype=np.float32)
        self.node_features[:self.num_genes, :9] = feat_base_z
        self.node_features[:self.num_genes, 9:15] = pkg_deg_z
        self.node_features[:self.num_genes, 15:23] = gene_expr_pca8
        self.node_features[:self.num_genes, 23:39] = gene_t_pca16
        if self.esm2_pca_dim > 0:
            self.node_features[:self.num_genes, 39:core_dim] = esm2_pca

        for t_name in self.all_tissues:
            nid = tissue_to_nid[t_name]
            self.node_features[nid, 23:39] = tissue_pca_all[t_to_col[eqtl_to_gtex[t_name]]]
            if "IBDverse" in t_name:
                self.node_features[nid, 15] = 0.25
            elif "OneK1K" in t_name or "BLUEPRINT" in t_name or "Schmiedel" in t_name:
                self.node_features[nid, 15] = -0.25

        for i in range(self.num_nodes):
            self.node_features[i, core_dim + self.node_type[i]] = 1.0
            self.node_features[i, core_dim + 3] = float(self.node_ancestry[i])

        eq_agg = ov["eq_agg"]
        obs_t_set, hid_t_set = set(self.obs_tissues), set(self.heldout_tissues)
        obs_src, obs_dst, obs_rel, obs_anc, obs_sign, obs_beta = [], [], [], [], [], []
        hid_src, hid_dst, hid_rel, hid_anc, hid_sign, hid_beta = [], [], [], [], [], []
        obs_gene_net: Dict[int, float] = {}
        hid_edge_keys, obs_edge_keys = set(), set()

        for row in eq_agg.iter_rows(named=True):
            gid = gene_to_idx[row["gene_id"]]
            t_name = row["tissue"]
            if t_name not in tissue_to_nid:
                continue
            tid = tissue_to_nid[t_name]
            mb, mse = float(row["mean_beta"]), max(float(row["mean_se"]), 0.05)
            sgn = 1.0 if mb >= 0.0 else -1.0
            bt = float(np.clip(abs(mb) * (0.5 + 0.5 * float(row["max_pip"])) + 0.1 * abs(mb / mse), 0.10, 3.0))
            anc = int(self.node_ancestry[tid])
            if t_name in obs_t_set:
                obs_src.append(tid)
                obs_dst.append(gid)
                obs_rel.append(REL_GENE_TISSUE)
                obs_anc.append(anc)
                obs_sign.append(sgn)
                obs_beta.append(bt)
                obs_gene_net[gid] = obs_gene_net.get(gid, 0.0) + sgn * bt
                obs_edge_keys.add((tid, gid, REL_GENE_TISSUE, anc))
            elif t_name in hid_t_set:
                hid_src.append(tid)
                hid_dst.append(gid)
                hid_rel.append(REL_GENE_TISSUE)
                hid_anc.append(anc)
                hid_sign.append(sgn)
                hid_beta.append(bt)
                hid_edge_keys.add((tid, gid, REL_GENE_TISSUE, anc))

        for ga, gb in pkg["ppi_pairs"]:
            obs_src.extend([ga, gb])
            obs_dst.extend([gb, ga])
            obs_rel.extend([REL_GENE_GENE, REL_GENE_GENE])
            obs_anc.extend([ANC_EUR, ANC_EUR])
            obs_sign.extend([1.0, 1.0])
            obs_beta.extend([0.55, 0.55])

        ctx_genes: Dict[int, List[int]] = {}
        for c_idx, g, _ct in pkg["ctx_edges"]:
            cid = self.ctx_offset + c_idx
            obs_src.append(cid)
            obs_dst.append(g)
            obs_rel.append(REL_GENE_CTX)
            obs_anc.append(ANC_EUR)
            obs_sign.append(1.0)
            obs_beta.append(0.45)
            ctx_genes.setdefault(cid, []).append(g)

        self.obs_edges_0 = EdgeArray(
            np.array(obs_src, dtype=np.int64),
            np.array(obs_dst, dtype=np.int64),
            np.array(obs_rel, dtype=np.int64),
            np.array(obs_anc, dtype=np.int64),
            np.array(obs_sign, dtype=np.float32),
            np.array(obs_beta, dtype=np.float32),
        )
        self.obs_edges = self.obs_edges_0.subset(np.arange(len(self.obs_edges_0)))

        aggregate_train_only_node_features(
            node_features=self.node_features,
            obs_edges_0=self.obs_edges_0,
            train_genes=self.tr_fit,
            num_genes=self.num_genes,
            core_dim=core_dim,
            tissue_to_nid=tissue_to_nid,
            obs_tissues=self.obs_tissues,
            heldout_tissues=self.heldout_tissues,
            tissue_core_end=15,
            ctx_genes=ctx_genes,
            esm2_start=39,
            esm2_pca_dim=self.esm2_pca_dim,
            gtex_mat=gtex_mat,
            t_to_col=t_to_col,
            eqtl_to_gtex=eqtl_to_gtex,
        )

        # Self-count shortcut protection on tr_fit observed edges vs. nulls
        obs_tissue_nids = [tissue_to_nid[t] for t in self.obs_tissues]
        self.summary_mask_feat_cols: Tuple[int, ...] = detect_static_shortcut_cols(
            self.node_features,
            self.obs_edges_0,
            self.tr_fit,
            obs_tissue_nids,
            core_dim=core_dim,
            corr_threshold=self.shortcut_corr_threshold,
            seed=self.seed,
        )

        cand_hid_mask = np.array([int(d) in cand_set for d in hid_dst], dtype=bool)
        self.full_cand_hidden_edges = EdgeArray(
            np.array(hid_src, dtype=np.int64)[cand_hid_mask],
            np.array(hid_dst, dtype=np.int64)[cand_hid_mask],
            np.array(hid_rel, dtype=np.int64)[cand_hid_mask],
            np.array(hid_anc, dtype=np.int64)[cand_hid_mask],
            np.array(hid_sign, dtype=np.float32)[cand_hid_mask],
            np.array(hid_beta, dtype=np.float32)[cand_hid_mask],
        )

        q_src, q_dst, q_rel, q_anc, q_out, q_beta, q_wit = [], [], [], [], [], [], []
        for s, d, r, a, sg, bt in zip(
            self.full_cand_hidden_edges.src,
            self.full_cand_hidden_edges.dst,
            self.full_cand_hidden_edges.rel_type,
            self.full_cand_hidden_edges.ancestry,
            self.full_cand_hidden_edges.sign,
            self.full_cand_hidden_edges.beta,
        ):
            net_obs = obs_gene_net.get(int(d), 0.0)
            is_w = bool((net_obs != 0.0) and (sg * net_obs < 0.0) and (bt >= 0.35))
            q_src.append(int(s))
            q_dst.append(int(d))
            q_rel.append(int(r))
            q_anc.append(int(a))
            q_out.append(1 if sg >= 0 else -1)
            q_beta.append(float(bt))
            q_wit.append(is_w)

        null_ratio = 0.30
        n_null = int(round(len(q_src) * null_ratio / (1.0 - null_ratio)))
        null_added, attempts = 0, 0
        used_q = set(zip(q_src, q_dst, q_rel, q_anc))
        while null_added < n_null and attempts < max(n_null * 20, 1):
            attempts += 1
            g = int(self.rng.choice(self.cand_genes))
            t_name = self.heldout_tissues[int(self.rng.integers(0, len(self.heldout_tissues)))]
            tid = tissue_to_nid[t_name]
            a = int(self.node_ancestry[tid])
            key = (tid, g, REL_GENE_TISSUE, a)
            if key in used_q or key in obs_edge_keys or key in hid_edge_keys:
                continue
            used_q.add(key)
            q_src.append(tid)
            q_dst.append(g)
            q_rel.append(REL_GENE_TISSUE)
            q_anc.append(a)
            q_out.append(0)
            q_beta.append(0.0)
            q_wit.append(False)
            null_added += 1

        perm = self.rng.permutation(len(q_src))
        self._q_src = np.array(q_src, dtype=np.int64)[perm]
        self._q_dst = np.array(q_dst, dtype=np.int64)[perm]
        self._q_rel = np.array(q_rel, dtype=np.int64)[perm]
        self._q_anc = np.array(q_anc, dtype=np.int64)[perm]
        self._q_prior = np.zeros(len(q_src), dtype=np.float32)
        self._oracle_outcome = np.array(q_out, dtype=np.int64)[perm]
        self._oracle_beta = np.array(q_beta, dtype=np.float32)[perm]
        self._oracle_is_witness = np.array(q_wit, dtype=bool)[perm]
        self._queried_mask = np.zeros(len(q_src), dtype=bool)
        self.round_idx = 0
        self._obs_keys_0 = set(
            zip(
                self.obs_edges_0.src.tolist(),
                self.obs_edges_0.dst.tolist(),
                self.obs_edges_0.rel_type.tolist(),
                self.obs_edges_0.ancestry.tolist(),
            )
        )
        self._q_keys = list(
            zip(
                self._q_src.tolist(),
                self._q_dst.tolist(),
                self._q_rel.tolist(),
                self._q_anc.tolist(),
            )
        )
        self._obs_keys_added: set = set()
        self._base_leakage_checked = False
        self.assert_no_leakage(full_check=True)

    def reset_closed_loop(self) -> None:
        self.obs_edges = self.obs_edges_0.subset(np.arange(len(self.obs_edges_0)))
        self._queried_mask = np.zeros(len(self._q_src), dtype=bool)
        self._obs_keys_added.clear()
        self.round_idx = 0
        self.assert_no_leakage()

    def assert_no_leakage(self, full_check: bool = True) -> None:
        """Runtime -O-safe leakage check (uses explicit RuntimeError, never bare assert)."""
        if not set(self.obs_tissues).isdisjoint(set(self.heldout_tissues)):
            raise RuntimeError("LEAKAGE DETECTED: G_0 and U_0 tissues are not disjoint.")
        if int(self.primekg_meta.get("ibd_disease_edges", -1)) != 0:
            raise RuntimeError(
                f"LEAKAGE DETECTED: ibd_disease_edges={self.primekg_meta.get('ibd_disease_edges')} != 0"
            )

        unmeasured = {self._q_keys[i] for i in np.where(~self._queried_mask)[0]}
        if full_check or not self._base_leakage_checked:
            obs_keys = set(
                zip(
                    self.obs_edges.src.tolist(),
                    self.obs_edges.dst.tolist(),
                    self.obs_edges.rel_type.tolist(),
                    self.obs_edges.ancestry.tolist(),
                )
            )
            leaked = (obs_keys | self._obs_keys_added) & unmeasured
            if leaked:
                raise RuntimeError(
                    f"LEAKAGE DETECTED: {len(leaked)} unmeasured query edge(s) found in observed graph"
                )
            if len(self.tr_val) > 0:
                verify_oracle_integrity(
                    self,
                    train_fit_genes=self.tr_fit,
                    val_genes=self.tr_val,
                    context="RealIBDv4Oracle",
                )
            else:
                verify_oracle_integrity(self, context="RealIBDv4Oracle")
            if (not self._obs_keys_added) and (not np.any(self._queried_mask)):
                self._base_leakage_checked = True
        else:
            leaked = self._obs_keys_added & unmeasured
            if leaked:
                raise RuntimeError(
                    f"LEAKAGE DETECTED: {len(leaked)} unmeasured query edge(s) found in _obs_keys_added"
                )

    def get_unmeasured_queries(self) -> QueryPoolMetadata:
        idx = np.where(~self._queried_mask)[0]
        return QueryPoolMetadata(
            query_id=idx.astype(np.int64),
            src=self._q_src[idx].copy(),
            dst=self._q_dst[idx].copy(),
            rel_type=self._q_rel[idx].copy(),
            ancestry=self._q_anc[idx].copy(),
            prior_strength=self._q_prior[idx].copy(),
        )

    def get_full_reference_edges(self) -> EdgeArray:
        return self.obs_edges_0.concat(self.full_cand_hidden_edges)

    def query(self, query_ids: np.ndarray) -> Tuple[EdgeArray, dict]:
        query_ids = np.asarray(query_ids, dtype=np.int64)
        if len(np.unique(query_ids)) != len(query_ids):
            raise RuntimeError("Duplicate query_ids in batch.")
        if np.any(self._queried_mask[query_ids]):
            raise RuntimeError("Attempted to re-query an already measured edge.")
        self._queried_mask[query_ids] = True
        outs = self._oracle_outcome[query_ids]
        betas = self._oracle_beta[query_ids]
        wits = self._oracle_is_witness[query_ids]
        nn = outs != 0
        new_edges = EdgeArray(
            src=self._q_src[query_ids[nn]].copy(),
            dst=self._q_dst[query_ids[nn]].copy(),
            rel_type=self._q_rel[query_ids[nn]].copy(),
            ancestry=self._q_anc[query_ids[nn]].copy(),
            sign=outs[nn].astype(np.float32),
            beta=betas[nn].astype(np.float32),
        )
        self.obs_edges = self.obs_edges.concat(new_edges)
        if len(new_edges) > 0:
            self._obs_keys_added.update(
                zip(
                    new_edges.src.tolist(),
                    new_edges.dst.tolist(),
                    new_edges.rel_type.tolist(),
                    new_edges.ancestry.tolist(),
                )
            )
        self.round_idx += 1
        self.assert_no_leakage(full_check=False)
        return new_edges, {
            "num_queried": int(len(query_ids)),
            "num_revealed_non_null": int(nn.sum()),
            "num_null": int((~nn).sum()),
            "num_flip_witnesses": int(wits.sum()),
            "outcomes": outs.copy(),
            "betas": betas.copy(),
            "is_witness": wits.copy(),
            "dst_genes": self._q_dst[query_ids].copy(),
        }

    def summary(self) -> Dict[str, object]:
        return {
            "seed": self.seed,
            "disease": "ibd",
            "disease_id": "MONDO_0005265",
            "num_nodes": self.num_nodes,
            "num_genes": self.num_genes,
            "num_obs_tissues": len(self.obs_tissues),
            "num_heldout_tissues": len(self.heldout_tissues),
            "ibd_disease_edges": int(self.primekg_meta.get("ibd_disease_edges", 0)),
            "esm2_pca_dim": self.esm2_pca_dim,
            "esm2_coverage": self.esm2_coverage,
            "gnomad_available": self.gnomad_available,
            "summary_mask_feat_cols": list(self.summary_mask_feat_cols),
            "num_obs_edges_0": len(self.obs_edges_0),
            "num_oracle_pool_0": int(len(self._q_src)),
            "num_flip_witnesses": int(self._oracle_is_witness.sum()),
            "num_clinical_2612": int(self.has_clinical_2612.sum()),
            "num_chembl_2612": int(self.has_chembl_2612.sum()),
        }
