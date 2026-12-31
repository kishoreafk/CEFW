"""Stage 3 v3 Real-World Open-Data Proxy Replay Oracle (PrimeKG + GTEx v10 TPM).

Upgrades Stage 3 v2 with two strictly zero-leakage biological assets:
  1. PrimeKG (huynhnhuthuyk18hcm/primekg, 129,375 nodes, 4,050,249 edges) with ALL
     direct T2D disease edges strictly stripped (verified by assertion):
       - Provides real gene-gene PPI edges and non-T2D pathway/disease/drug context
         nodes in G_0.
       - Provides T2D-stripped PrimeKG structural log-degree features per relation.
  2. GTEx v10 median TPM (59,033 genes x 68 tissues, including Pancreas_Islets,
     Pancreas, Liver, Adipose_Subcutaneous, Adipose_Visceral_Omentum, Whole_Blood):
       - Fits PCA-16 over the 68 GTEx tissues using ONLY train_genes (zero cal/cand
         or held-out eQTL sign leakage!).
       - Embeds every tissue node (both observed and held-out!) at its real GTEx v10
         transcriptomic coordinate, and embeds every gene at its expression-weighted
         GTEx v10 tissue coordinate so world-model compatibility genuinely generalizes
         to held-out tissues.

Zero score_2609 / score_2612 leakage in node_features.
All 31 negative csa_missing_frac outliers clipped to [0, 1] before z-scoring.
"""

from __future__ import annotations

import gzip
import hashlib
import os
import pickle
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import polars as pl

from cefw_act.data.inductive_pipeline import (
    aggregate_train_only_node_features,
    cap_primekg_context_edges,
    fit_inductive_gtex_features,
)
from cefw_act.data.primekg_strip import (
    T2D_EXCLUDE_REGEX,
    T2D_MONDO_IDS,
    T2D_NAME_REGEX,
    match_disease_nodes,
    strip_disease_and_2hop_drugs,
)
from cefw_act.data.split_transforms import (
    fit_apply_log1p_max_scale,
    fit_apply_median_threshold,
    fit_apply_pca_zscore,
    fit_apply_quantile_threshold,
    fit_apply_zscore,
    fit_tissue_pca_zscore,
    split_gene_indices,
)
from cefw_act.data.universe_selection import select_temporal_gene_universe

DEFAULT_CACHE_DIR = Path("cache/proxy_replay")


def resolve_cache_dir(
    cache_dir: Optional[str | Path] = None,
    cfg: Optional[dict] = None,
) -> Path:
    """Resolve portable cache directory: explicit arg > CEFW_CACHE_DIR env > cfg > default."""
    if cache_dir is not None and str(cache_dir).strip():
        return Path(cache_dir)
    env_dir = os.environ.get("CEFW_CACHE_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    if cfg is not None:
        cfg_dir = cfg.get("data", {}).get("cache_dir") if isinstance(cfg, dict) else None
        if cfg_dir is not None and str(cfg_dir).strip():
            return Path(cfg_dir)
    return DEFAULT_CACHE_DIR


def _active_disk_cache_dir(cache_dir: Optional[str | Path] = None) -> Optional[Path]:
    """Return disk cache dir when explicitly passed or when CEFW_CACHE_DIR is set."""
    if cache_dir is not None and str(cache_dir).strip():
        return Path(cache_dir)
    env_dir = os.environ.get("CEFW_CACHE_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    return None


def _hash_cache_key(parts: Sequence[object]) -> str:
    h = hashlib.sha256()
    for p in parts:
        if isinstance(p, (list, tuple)):
            h.update(f"len={len(p)}:".encode("utf-8"))
            for item in p:
                h.update(str(item).encode("utf-8"))
                h.update(b"\x00")
        else:
            h.update(str(p).encode("utf-8"))
        h.update(b"\x1f")
    return h.hexdigest()[:16]


def _atomic_write_pickle(cache_path: Path, payload: object) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.parent / f".{cache_path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    try:
        with open(tmp_path, "wb") as fh:
            pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, cache_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _atomic_write_npz(cache_path: Path, **arrays: np.ndarray) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.parent / f".{cache_path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    try:
        with open(tmp_path, "wb") as fh:
            np.savez(fh, **arrays)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, cache_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass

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
    NODE_GENE,
    NODE_TISSUE,
    QueryPoolMetadata,
    REL_GENE_DISEASE,
    REL_GENE_GENE,
    REL_GENE_TISSUE,
)


OBS_TISSUES_DEFAULT = [
    "QTD000116_GTEx_v10_adipose",
    "QTD000356_GTEx_v10_blood",
    "QTD000090_FUSION_adipose",
    "QTD000554_van_de_Bunt_islet",
]

HELDOUT_TISSUES_DEFAULT = [
    "QTD000121_GTEx_v10_adipose_visceral",
    "QTD000296_GTEx_v10_pancreas",
    "QTD000266_GTEx_v10_liver",
    "QTD000574_PISA_islet",
]

# Exact GTEx v10 median TPM tissue column mapping for all 8 eQTL Catalogue r8 studies
EQTL_TO_GTEX_V10 = {
    "QTD000116_GTEx_v10_adipose": "Adipose_Subcutaneous",
    "QTD000090_FUSION_adipose": "Adipose_Subcutaneous",
    "QTD000356_GTEx_v10_blood": "Whole_Blood",
    "QTD000554_van_de_Bunt_islet": "Pancreas_Islets",
    "QTD000121_GTEx_v10_adipose_visceral": "Adipose_Visceral_Omentum",
    "QTD000296_GTEx_v10_pancreas": "Pancreas",
    "QTD000266_GTEx_v10_liver": "Liver",
    "QTD000574_PISA_islet": "Pancreas_Islets",
}


def load_gtex_v10_matrix(
    gtex_path: Path,
    target_ensg_ids: List[str],
    cache_dir: Optional[str | Path] = None,
) -> Tuple[np.ndarray, List[str], Dict[str, int]]:
    """Stream GTEx v10 median TPM .gct.gz and extract log1p(TPM) matrix [G, T_all]."""
    gtex_path = Path(gtex_path)
    disk_cache = _active_disk_cache_dir(cache_dir)
    cache_path: Optional[Path] = None
    if disk_cache is not None:
        st = gtex_path.stat()
        key = _hash_cache_key(["gtex_v10", gtex_path.name, st.st_size, st.st_mtime_ns, target_ensg_ids])
        cache_path = disk_cache / f"gtex_v10_{key}.npz"
        if cache_path.exists():
            try:
                with np.load(cache_path, allow_pickle=False) as z:
                    t_mat = np.array(z["t_mat"], dtype=np.float32)
                    tissues = [str(t) for t in z["tissues"].tolist()]
                tissue_to_col = {t: i for i, t in enumerate(tissues)}
                return t_mat, tissues, tissue_to_col
            except Exception:
                pass

    id_to_row = {g: i for i, g in enumerate(target_ensg_ids)}
    with gzip.open(gtex_path, "rt") as f:
        _v = f.readline()
        _dims = f.readline()
        hdr = f.readline().rstrip("\r\n").split("\t")
        tissues = hdr[2:]
        t_mat = np.zeros((len(target_ensg_ids), len(tissues)), dtype=np.float32)
        filled = 0
        for line in f:
            tab_idx = line.find("\t")
            if tab_idx <= 0:
                continue
            first = line[:tab_idx]
            dot_idx = first.find(".")
            ensg = first[:dot_idx] if dot_idx != -1 else first
            r_idx = id_to_row.get(ensg)
            if r_idx is None:
                continue
            parts = line.rstrip("\r\n").split("\t")
            vals = np.array([float(x) if x else 0.0 for x in parts[2:]], dtype=np.float32)
            t_mat[r_idx] = np.log1p(np.maximum(vals, 0.0))
            filled += 1
    tissue_to_col = {t: i for i, t in enumerate(tissues)}
    print(f"  [GTEx v10] Matched {filled}/{len(target_ensg_ids)} genes across {len(tissues)} tissues")
    if cache_path is not None:
        try:
            _atomic_write_npz(cache_path, t_mat=t_mat, tissues=np.asarray(tissues))
        except OSError:
            pass
    return t_mat, tissues, tissue_to_col


def load_primekg_stripped_context(
    primekg_dir: Path,
    gene_symbols: List[str],
    max_context_nodes: int = 450,
    max_ppi_edges: int = 45000,
    max_ctx_edges: int = 22000,
    cache_dir: Optional[str | Path] = None,
) -> dict:
    """Load PrimeKG nodes.csv + edges.csv and strip T2D disease families and 2-hop drugs."""
    primekg_dir = Path(primekg_dir)
    nodes_path = primekg_dir / "nodes.csv"
    edges_path = primekg_dir / "edges.csv"
    disk_cache = _active_disk_cache_dir(cache_dir)
    cache_path: Optional[Path] = None
    if disk_cache is not None:
        st_n = nodes_path.stat()
        st_e = edges_path.stat()
        key = _hash_cache_key([
            "primekg_t2d",
            st_n.st_size,
            st_n.st_mtime_ns,
            st_e.st_size,
            st_e.st_mtime_ns,
            max_context_nodes,
            max_ppi_edges,
            max_ctx_edges,
            gene_symbols,
        ])
        cache_path = disk_cache / f"primekg_t2d_{key}.pkl"
        if cache_path.exists():
            try:
                with open(cache_path, "rb") as fh:
                    return pickle.load(fh)
            except Exception:
                pass

    nodes = pl.read_csv(nodes_path, infer_schema=False)
    # Identify ALL T2D disease-family nodes via MONDO/MONDO_grouped IDs + phenotype regex
    t2d_node_idx, t2d_names = match_disease_nodes(
        nodes,
        mondo_ids=T2D_MONDO_IDS,
        name_regex=T2D_NAME_REGEX,
        exclude_regex=T2D_EXCLUDE_REGEX,
    )

    # Map PrimeKG gene/protein symbols -> node_index
    pkg_genes = nodes.filter(pl.col("node_type") == "gene/protein")
    sym_to_pkg = {}
    for row in pkg_genes.select(["node_index", "node_name"]).iter_rows():
        if row[1] not in sym_to_pkg:
            sym_to_pkg[row[1]] = row[0]

    universe_pkg_to_gid = {}
    for gid, sym in enumerate(gene_symbols):
        if sym and sym in sym_to_pkg:
            universe_pkg_to_gid[sym_to_pkg[sym]] = gid
    universe_pkg_set = set(universe_pkg_to_gid.keys())

    # Node type lookup for structural degree counting
    node_type_map = dict(zip(nodes["node_index"].to_list(), nodes["node_type"].to_list()))

    # Read edges.csv (columns: relation, display_relation, x_index, y_index)
    edges = pl.read_csv(edges_path, infer_schema=False)
    ecols = edges.columns
    x_col = "x_index" if "x_index" in ecols else ecols[2]
    y_col = "y_index" if "y_index" in ecols else ecols[3]
    r_col = "relation" if "relation" in ecols else ecols[0]

    n_raw = len(edges)
    # Strip EVERY edge touching a T2D disease-family node or a 2-hop T2D-linked drug node
    edges_clean, stripped_drug_idx, n_stripped, n_stripped_drug_edges = (
        strip_disease_and_2hop_drugs(
            edges,
            nodes,
            t2d_node_idx,
            x_col=x_col,
            y_col=y_col,
            disease_label="T2D",
        )
    )
    stripped_all = t2d_node_idx | stripped_drug_idx

    # Compute T2D-stripped PrimeKG structural degree features per gene:
    # [ppi, disease_non_t2d, pathway, drug, biological_process, anatomy]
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
                lst = ctx_adj.get(y_id)
                if lst is None:
                    ctx_adj[y_id] = [gx]
                    ctx_type[y_id] = ty
                else:
                    lst.append(gx)
        if in_y:
            gy = universe_pkg_to_gid[y_id]
            tx = node_type_map.get(x_id, "")
            ci = dt_to_col.get(tx)
            if ci is not None:
                pkg_deg_feats[gy, ci] += 1.0
            if (not in_x) and tx in ("disease", "pathway", "drug"):
                lst = ctx_adj.get(x_id)
                if lst is None:
                    ctx_adj[x_id] = [gy]
                    ctx_type[x_id] = tx
                else:
                    lst.append(gy)

    # Verify zero stripped disease or 2-hop drug nodes leaked into ctx_adj
    leaked_ctx = set(ctx_adj.keys()) & stripped_all
    assert len(leaked_ctx) == 0, (
        f"LEAKAGE: {len(leaked_ctx)} stripped T2D disease/drug nodes remained in ctx_adj!"
    )

    # Select top non-T2D context nodes (balanced across disease / pathway / drug, deg >= 4)
    ranked_ctx = sorted(
        [(k, v) for k, v in ctx_adj.items() if len(v) >= 4],
        key=lambda kv: (-len(kv[1]), kv[0]),
    )[:max_context_nodes]

    # Cap PPI deterministically if huge (prefer keeping all up to max_ppi_edges)
    ppi_list = sorted(ppi_pairs)
    if len(ppi_list) > max_ppi_edges:
        # Keep edges evenly distributed across gene index order (deterministic)
        step = len(ppi_list) / float(max_ppi_edges)
        ppi_list = [ppi_list[int(i * step)] for i in range(max_ppi_edges)]

    ctx_edges_out = cap_primekg_context_edges(ranked_ctx, ctx_type, max_ctx_edges)

    print(
        f"  [PrimeKG] Stripped {n_stripped} edges across {len(t2d_node_idx)} T2D disease nodes "
        f"({t2d_names[:6]}) and {len(stripped_drug_idx)} 2-hop drug nodes ({n_stripped_drug_edges} drug edges); "
        f"kept {len(ppi_list)} PPI edges, {len(ranked_ctx)} non-T2D ctx nodes, {len(ctx_edges_out)} ctx edges"
    )
    result = {
        "n_raw_edges": n_raw,
        "n_stripped_t2d_edges": n_stripped,
        "t2d_nodes_stripped": t2d_names,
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


class RealT2DPrimeKGReplayOracle:
    """Zero-leakage Stage 3 v3 replay oracle with PrimeKG + GTEx v10 median TPM."""

    def __init__(
        self,
        overlay_dir: str | Path,
        primekg_dir: str | Path,
        gtex_path: str | Path,
        seed: int = 42,
        max_genes: int = 3600,
        num_candidates: int = 350,
        num_cal_genes: int = 500,
        val_frac: float = 0.2,
        obs_tissues: Optional[List[str]] = None,
        heldout_tissues: Optional[List[str]] = None,
        primekg_cache: Optional[dict] = None,
        gtex_cache: Optional[Tuple[np.ndarray, List[str], Dict[str, int]]] = None,
    ):
        self.overlay_dir = Path(overlay_dir)
        self.primekg_dir = Path(primekg_dir)
        self.gtex_path = Path(gtex_path)
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.obs_tissues = list(obs_tissues or OBS_TISSUES_DEFAULT)
        self.heldout_tissues = list(heldout_tissues or HELDOUT_TISSUES_DEFAULT)
        self.all_tissues = self.obs_tissues + self.heldout_tissues
        self.num_candidates = int(num_candidates)
        self.num_cal_genes = int(num_cal_genes)
        self.val_frac = float(val_frac)
        self.max_genes = int(max_genes)
        self._build(primekg_cache=primekg_cache, gtex_cache=gtex_cache)

    def _build(self, primekg_cache=None, gtex_cache=None) -> None:
        ot = deduplicate_by_key(
            pl.read_parquet(self.overlay_dir / "ot_t2d_2609_2612_merged.parquet"),
            "targetId",
            sort_by=["targetId", "score_2609"],
            descending=[False, True],
            name="ot_t2d_v3",
        )
        eq = pl.read_parquet(self.overlay_dir / "eqtl_r8_highpip_edges.parquet")
        pan = deduplicate_by_key(
            pl.read_parquet(self.overlay_dir / "pan_ukbb_t2d_gene_eur_csa.parquet"),
            "gene_id",
            name="pan_ukbb_t2d_v3",
        )
        gn = pl.read_parquet(self.overlay_dir / "gnomad_v41_primekg_genes.parquet")

        n_neg_csa = int((pan["csa_missing_frac"] < 0).sum())
        n_gt1_csa = int((pan["csa_missing_frac"] > 1).sum())
        pan = pan.with_columns(pl.col("csa_missing_frac").clip(0.0, 1.0).alias("csa_missing_frac"))
        self.clipped_csa_outliers = {"lt_0": n_neg_csa, "gt_1": n_gt1_csa}

        universe = select_temporal_gene_universe(
            ot=ot,
            eq=eq,
            gn=gn,
            obs_tissues=self.obs_tissues,
            max_genes=self.max_genes,
            ot_columns=[
                "targetId", "symbol", "score_2609", "score_2612",
                "gwas_cs_2612", "chembl_2612", "genetic_2612",
            ],
            pan=pan,
            min_gnomad_genes=2500,
        )
        joined = universe.joined
        assert_unique_keys(joined, "targetId", name="joined_t2d_v3")
        self.gene_ids = universe.gene_ids
        self.gene_symbols = universe.gene_symbols
        self.num_genes = len(self.gene_ids)
        self.gene_to_idx = universe.gene_to_idx
        gene_to_idx = self.gene_to_idx

        # Deterministic disjoint 4-way split FIRST (so all transforms fit strictly on tr_fit!)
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

        # Load (or reuse cached) T2D-stripped PrimeKG context
        if primekg_cache is None:
            pkg = load_primekg_stripped_context(self.primekg_dir, self.gene_symbols)
        else:
            pkg = primekg_cache
        self.primekg_meta = pkg

        # Load (or reuse cached) GTEx v10 median TPM [G, T_all]
        if gtex_cache is None:
            gtex_mat, gtex_tissues, t_to_col = load_gtex_v10_matrix(self.gtex_path, self.gene_ids)
        else:
            gtex_mat, gtex_tissues, t_to_col = gtex_cache

        # Fit PCA-16 across observed GTEx tissues using ONLY tr_fit (ZERO tr_val/cal/cand/heldout-GTEx leakage!)
        tissue_pca_all, gene_expr_pca8, gene_t_pca16, _gtex_params = fit_inductive_gtex_features(
            gtex_mat=gtex_mat,
            gtex_tissues=gtex_tissues,
            t_to_col=t_to_col,
            train_genes=self.tr_fit,
            obs_tissues=self.obs_tissues,
            heldout_tissues=self.heldout_tissues,
            eqtl_to_gtex=EQTL_TO_GTEX_V10,
            seed=self.seed,
            tissue_pca_dim=16,
            gene_pca_dim=8,
            return_params=True,
        )
        self.tissue_pca_params = _gtex_params["tissue_pca_params"]
        self.gene_pca8_params = _gtex_params["gene_pca8_params"]
        self.gene_t_pca16_zscore_params = _gtex_params["gene_t_pca16_zscore_params"]

        # Node layout: [genes | 8 eQTL r8 tissues | EUR_panel, CSA_panel | PrimeKG non-T2D ctx nodes]
        self.num_tissues = len(self.all_tissues)
        self.tissue_offset = self.num_genes
        self.eur_panel_id = self.num_genes + self.num_tissues
        self.csa_panel_id = self.eur_panel_id + 1
        self.ctx_offset = self.csa_panel_id + 1
        self.disease_offset = self.eur_panel_id
        self.num_ctx_nodes = int(pkg["num_ctx_nodes"])
        self.num_nodes = self.ctx_offset + self.num_ctx_nodes

        tissue_to_nid = {t: self.tissue_offset + i for i, t in enumerate(self.all_tissues)}

        self.node_type = np.zeros(self.num_nodes, dtype=np.int64)
        self.node_type[self.tissue_offset:self.disease_offset] = NODE_TISSUE
        self.node_type[self.disease_offset:] = NODE_DISEASE

        # Observable ancestry tag (median split on clipped csa_missing_frac fitted strictly on tr_fit)
        csa_miss = np.clip(np.nan_to_num(joined["csa_missing_frac"].to_numpy().astype(np.float32), nan=1.0), 0.0, 1.0)
        self.node_ancestry = np.zeros(self.num_nodes, dtype=np.int64)
        gene_anc, self.csa_miss_threshold = fit_apply_median_threshold(csa_miss, self.tr_fit, op="<=")
        self.node_ancestry[:self.num_genes] = gene_anc
        self.node_ancestry[self.csa_panel_id] = ANC_SAS
        for t in self.heldout_tissues:
            if "islet" in t or "pancreas" in t:
                self.node_ancestry[tissue_to_nid[t]] = ANC_SAS

        # Open Targets 26.09 (train/cal) vs 26.12 (eval) — NEVER placed in node_features!
        score_2609 = np.nan_to_num(joined["score_2609"].to_numpy().astype(np.float32), nan=0.0)
        score_2612 = np.nan_to_num(joined["score_2612"].to_numpy().astype(np.float32), nan=0.0)
        self.score_2609 = score_2609
        self.score_2612 = score_2612
        self.is_new_2612 = (score_2609 == 0.0) & (score_2612 > 0.0)
        self.has_chembl_2612 = np.nan_to_num(joined["chembl_2612"].to_numpy().astype(np.float32), nan=0.0) > 0.0
        self.has_gwas_cs_2612 = np.nan_to_num(joined["gwas_cs_2612"].to_numpy().astype(np.float32), nan=0.0) > 0.0

        self.true_label, self.thr_2612 = fit_apply_quantile_threshold(score_2612, self.tr_fit, 0.65, op=">=")
        self.label_2609, self.thr_2609 = fit_apply_quantile_threshold(score_2609, self.tr_fit, 0.65, op=">=")

        # Assemble strictly ZERO-LEAKAGE node features:
        # [gnomAD (9) | Pan-UKBB EUR + clipped csa_missing_frac (8) | PrimeKG T2D-stripped degs (6) |
        #  GTEx gene PCA-8 (8) | GTEx tissue-aligned PCA-16 (16) | node_type (3) | anc (1) | obs_deg (1)] = 52 dims!
        gn_cols = ["lof.oe", "lof.pLI", "lof.pNull", "lof.pRec", "lof.oe_ci.upper", "lof.z_score", "mis.oe", "mis.oe_ci.upper", "mis.z_score"]
        eur_cols = ["n_vars_eur", "csa_missing_frac", "max_nlp_eur", "mean_nlp_eur", "n_sig_eur_1e3", "eur_lead_beta", "eur_lead_se", "eur_lead_af_case"]
        feat_base = np.column_stack([joined[c].to_numpy().astype(np.float32) for c in (gn_cols + eur_cols)])
        feat_base_z, self.feat_base_zscore_params = fit_apply_zscore(feat_base, self.tr_fit)               # 17
        pkg_deg_z, self.pkg_deg_zscore_params = fit_apply_zscore(pkg["pkg_deg_feats"], self.tr_fit)        # 6

        core_dim = 17 + 6 + 8 + 16  # 47
        self.feature_dim = core_dim + 5  # 52
        self.node_features = np.zeros((self.num_nodes, self.feature_dim), dtype=np.float32)
        self.node_features[:self.num_genes, :17] = feat_base_z
        self.node_features[:self.num_genes, 17:23] = pkg_deg_z
        self.node_features[:self.num_genes, 23:31] = gene_expr_pca8
        self.node_features[:self.num_genes, 31:47] = gene_t_pca16

        # Place all 8 eQTL r8 tissue nodes at their REAL GTEx v10 PCA-16 coordinates (zero eQTL sign leak!)
        for t_name in self.all_tissues:
            nid = tissue_to_nid[t_name]
            gtex_name = EQTL_TO_GTEX_V10[t_name]
            col_idx = t_to_col[gtex_name]
            self.node_features[nid, 31:47] = tissue_pca_all[col_idx]
            # Subtle distinct cohort indicator offset in col 23 for FUSION vs GTEx adipose / PISA vs van_de_Bunt islet
            if "FUSION" in t_name:
                self.node_features[nid, 23] = 0.25
            elif "PISA" in t_name:
                self.node_features[nid, 23] = 0.25
            elif "van_de_Bunt" in t_name:
                self.node_features[nid, 23] = -0.25

        for i in range(self.num_nodes):
            nt = self.node_type[i]
            self.node_features[i, core_dim + nt] = 1.0
            self.node_features[i, core_dim + 3] = float(self.node_ancestry[i])

        # Aggregate real eQTL Catalogue r8 SuSiE high-PIP edges per (gene, tissue)
        eq_f = eq.filter(pl.col("gene_id").is_in(self.gene_ids))
        eq_agg = eq_f.group_by(["gene_id", "tissue"]).agg([
            pl.col("beta").mean().alias("mean_beta"),
            pl.col("se").mean().alias("mean_se"),
            pl.col("pip").max().alias("max_pip"),
            pl.len().alias("n_cs"),
        ]).sort(["gene_id", "tissue"])

        obs_src, obs_dst, obs_rel, obs_anc, obs_sign, obs_beta = [], [], [], [], [], []
        hid_src, hid_dst, hid_rel, hid_anc, hid_sign, hid_beta = [], [], [], [], [], []
        obs_t_set = set(self.obs_tissues)
        hid_t_set = set(self.heldout_tissues)
        obs_gene_net: Dict[int, float] = {}
        hid_edge_keys = set()
        obs_edge_keys = set()

        for row in eq_agg.iter_rows(named=True):
            gid = gene_to_idx[row["gene_id"]]
            t_name = row["tissue"]
            tid = tissue_to_nid[t_name]
            mb = float(row["mean_beta"])
            mse = max(float(row["mean_se"]), 0.05)
            sgn = 1.0 if mb >= 0.0 else -1.0
            bt = float(np.clip(abs(mb) * (0.5 + 0.5 * float(row["max_pip"])) + 0.1 * abs(mb / mse), 0.10, 3.0))
            anc = int(self.node_ancestry[tid])
            if t_name in obs_t_set:
                obs_src.append(tid); obs_dst.append(gid); obs_rel.append(REL_GENE_TISSUE)
                obs_anc.append(anc); obs_sign.append(sgn); obs_beta.append(bt)
                obs_gene_net[gid] = obs_gene_net.get(gid, 0.0) + sgn * bt
                obs_edge_keys.add((tid, gid, REL_GENE_TISSUE, anc))
            elif t_name in hid_t_set:
                hid_src.append(tid); hid_dst.append(gid); hid_rel.append(REL_GENE_TISSUE)
                hid_anc.append(anc); hid_sign.append(sgn); hid_beta.append(bt)
                hid_edge_keys.add((tid, gid, REL_GENE_TISSUE, anc))

        # Pan-UKBB EUR in G_0; CSA held out in U_0
        sh_eur_b = np.nan_to_num(joined["sh_eur_beta"].to_numpy().astype(np.float32), nan=0.0)
        sh_eur_se = np.maximum(np.nan_to_num(joined["sh_eur_se"].to_numpy().astype(np.float32), nan=1.0), 0.05)
        sh_csa_b = np.nan_to_num(joined["sh_csa_beta"].to_numpy().astype(np.float32), nan=0.0)
        sh_csa_se = np.maximum(np.nan_to_num(joined["sh_csa_se"].to_numpy().astype(np.float32), nan=1.0), 0.05)
        sh_conflict = np.nan_to_num(joined["sh_eur_csa_sign_conflict"].to_numpy().astype(np.int64), nan=0)

        for gid in range(self.num_genes):
            eb = float(sh_eur_b[gid])
            if abs(eb) > 1e-6:
                esg = 1.0 if eb >= 0 else -1.0
                ebt = float(np.clip(abs(eb) * 2.0 + 0.1 * abs(eb / sh_eur_se[gid]), 0.10, 2.5))
                obs_src.append(self.eur_panel_id); obs_dst.append(gid); obs_rel.append(REL_GENE_DISEASE)
                obs_anc.append(ANC_EUR); obs_sign.append(esg); obs_beta.append(ebt)
                obs_gene_net[gid] = obs_gene_net.get(gid, 0.0) + esg * ebt
                obs_edge_keys.add((self.eur_panel_id, gid, REL_GENE_DISEASE, ANC_EUR))

            cb = float(sh_csa_b[gid])
            if abs(cb) > 1e-6:
                csg = 1.0 if cb >= 0 else -1.0
                cbt = float(np.clip(abs(cb) * 2.0 + 0.1 * abs(cb / sh_csa_se[gid]), 0.10, 2.5))
                hid_src.append(self.csa_panel_id); hid_dst.append(gid); hid_rel.append(REL_GENE_DISEASE)
                hid_anc.append(ANC_SAS); hid_sign.append(csg); hid_beta.append(cbt)
                hid_edge_keys.add((self.csa_panel_id, gid, REL_GENE_DISEASE, ANC_SAS))

        # Attach REAL T2D-stripped PrimeKG PPI edges (bidirectional)
        for ga, gb in pkg["ppi_pairs"]:
            obs_src.extend([ga, gb]); obs_dst.extend([gb, ga])
            obs_rel.extend([REL_GENE_GENE, REL_GENE_GENE])
            obs_anc.extend([ANC_EUR, ANC_EUR])
            obs_sign.extend([1.0, 1.0])
            obs_beta.extend([0.55, 0.55])

        # Attach REAL T2D-stripped PrimeKG non-T2D disease / pathway / drug context edges
        ctx_genes: Dict[int, List[int]] = {}
        for c_idx, g, _ct in pkg["ctx_edges"]:
            cid = self.ctx_offset + c_idx
            obs_src.append(cid); obs_dst.append(g)
            obs_rel.append(REL_GENE_DISEASE)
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

        # Populate non-T2D context nodes, EUR panel, and tissue features from tr_fit ONLY (zero leak!)
        aggregate_train_only_node_features(
            node_features=self.node_features,
            obs_edges_0=self.obs_edges_0,
            train_genes=self.tr_fit,
            num_genes=self.num_genes,
            core_dim=core_dim,
            tissue_to_nid=tissue_to_nid,
            obs_tissues=self.obs_tissues,
            heldout_tissues=self.heldout_tissues,
            tissue_core_end=23,
            ctx_genes=ctx_genes,
            eur_panel_id=self.eur_panel_id,
            eur_core_end=31,
        )

        obs_deg = np.bincount(self.obs_edges_0.dst, minlength=self.num_nodes).astype(np.float32)
        self.node_features[:, core_dim + 4], self.obs_deg_scale = fit_apply_log1p_max_scale(
            obs_deg, self.tr_fit
        )
        self.summary_mask_feat_cols: Tuple[int, ...] = (core_dim + 4,)

        # Build candidate-incident real hidden oracle pool U_0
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
            self.full_cand_hidden_edges.src, self.full_cand_hidden_edges.dst,
            self.full_cand_hidden_edges.rel_type, self.full_cand_hidden_edges.ancestry,
            self.full_cand_hidden_edges.sign, self.full_cand_hidden_edges.beta,
        ):
            net_obs = obs_gene_net.get(int(d), 0.0)
            if int(r) == REL_GENE_DISEASE and int(s) == self.csa_panel_id:
                is_w = bool((sh_conflict[int(d)] == 1) and (bt >= 0.35))
            else:
                is_w = bool((net_obs != 0.0) and (sg * net_obs < 0.0) and (bt >= 0.35))
            q_src.append(int(s)); q_dst.append(int(d)); q_rel.append(int(r)); q_anc.append(int(a))
            q_out.append(1 if sg >= 0 else -1)
            q_beta.append(float(bt))
            q_wit.append(is_w)

        # Add real null (gene, heldout_tissue) pairs (no high-PIP SuSiE credible set)
        n_null = int(round(len(q_src) * 0.30))
        null_added = 0
        attempts = 0
        used_q = set(zip(q_src, q_dst, q_rel, q_anc))
        while null_added < n_null and attempts < n_null * 20:
            attempts += 1
            g = int(self.rng.choice(self.cand_genes))
            t_name = self.heldout_tissues[int(self.rng.integers(0, len(self.heldout_tissues)))]
            tid = tissue_to_nid[t_name]
            a = int(self.node_ancestry[tid])
            key = (tid, g, REL_GENE_TISSUE, a)
            if key in used_q or key in obs_edge_keys or key in hid_edge_keys:
                continue
            used_q.add(key)
            q_src.append(tid); q_dst.append(g); q_rel.append(REL_GENE_TISSUE); q_anc.append(a)
            q_out.append(0); q_beta.append(0.0); q_wit.append(False)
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

        self.assert_no_leakage()

    def reset_closed_loop(self) -> None:
        self.obs_edges = self.obs_edges_0.subset(np.arange(len(self.obs_edges_0)))
        self._queried_mask = np.zeros(len(self._q_src), dtype=bool)
        self.round_idx = 0
        self.assert_no_leakage()

    def assert_no_leakage(self) -> None:
        if len(self.tr_val) > 0:
            verify_oracle_integrity(
                self,
                train_fit_genes=self.tr_fit,
                val_genes=self.tr_val,
                context="RealT2DPrimeKGReplayOracle",
            )
        else:
            verify_oracle_integrity(self, context="RealT2DPrimeKGReplayOracle")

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
            raise AssertionError("Duplicate query_ids in batch.")
        if np.any(self._queried_mask[query_ids]):
            raise AssertionError("Attempted to re-query an already measured edge.")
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
        self.round_idx += 1
        self.assert_no_leakage()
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
            "num_nodes": self.num_nodes,
            "num_genes": self.num_genes,
            "num_tissues": self.num_tissues,
            "num_ctx_nodes": self.num_ctx_nodes,
            "primekg_raw_edges": self.primekg_meta["n_raw_edges"],
            "primekg_stripped_t2d_edges": self.primekg_meta["n_stripped_t2d_edges"],
            "primekg_genes_matched": self.primekg_meta["genes_matched_primekg"],
            "primekg_ppi_edges": len(self.primekg_meta["ppi_pairs"]),
            "primekg_ctx_edges": len(self.primekg_meta["ctx_edges"]),
            "clipped_csa_outliers": self.clipped_csa_outliers,
            "num_obs_edges_0": len(self.obs_edges_0),
            "num_oracle_pool_0": int(len(self._q_src)),
            "num_oracle_non_null": int((self._oracle_outcome != 0).sum()),
            "num_oracle_null": int((self._oracle_outcome == 0).sum()),
            "num_flip_witnesses": int(self._oracle_is_witness.sum()),
            "num_new_2612_targets": int(self.is_new_2612.sum()),
            "num_chembl_2612": int(self.has_chembl_2612.sum()),
            "num_gwas_cs_2612": int(self.has_gwas_cs_2612.sum()),
        }
