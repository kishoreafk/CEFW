"""Stage 3 AD (MONDO_0004975) Zero-Leakage Open-Data Replay Oracle.

Independent 2nd disease validation using the exact same open-access architecture:
  1. PrimeKG (huynhnhuthuyk18hcm/primekg) with ALL direct Alzheimer's / AD disease
     edges strictly stripped (verified by assertion).
  2. GTEx v10 median TPM (59,033 genes x 68 tissues, including Brain_Cortex,
     Brain_Frontal_Cortex_BA9, Brain_Cerebellum, Brain_Hippocampus, Brain_Amygdala,
     Whole_Blood) — PCA-16 fit strictly on train_genes only.
  3. eQTL Catalogue SuSiE high-PIP credible sets across 8 brain/myeloid studies:
       - Observed (G_0):  QTD000171 (brain_cortex), QTD000176 (brain_frontal_cortex),
                          QTD000166 (brain_cerebellum), QTD000356 (blood)
       - Held-out (U_0):  QTD000434 (ROSMAP DLPFC), QTD000181 (brain_hippocampus),
                          QTD000146 (brain_amygdala), QTD000609 (OneK1K CD14_Mono)
  4. Open Targets 26.09 -> 26.12 direct associations for MONDO_0004975 (labels ONLY,
     NEVER placed in node_features).
  5. gnomAD v4.1 constraint features (strictly observable, zero leakage).
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import polars as pl
from sklearn.decomposition import PCA

from cefw_act.data.proxy_replay_v3 import _zscore_cols, load_gtex_v10_matrix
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

AD_OBS_TISSUES = [
    "QTD000171_GTEx_brain_cortex",
    "QTD000176_GTEx_brain_frontal_cortex",
    "QTD000166_GTEx_brain_cerebellum",
    "QTD000356_GTEx_blood",
]

AD_HELDOUT_TISSUES = [
    "QTD000434_ROSMAP_DLPFC",
    "QTD000181_GTEx_brain_hippocampus",
    "QTD000146_GTEx_brain_amygdala",
    "QTD000609_OneK1K_CD14_Mono",
]

AD_EQTL_TO_GTEX_V10 = {
    "QTD000171_GTEx_brain_cortex": "Brain_Cortex",
    "QTD000176_GTEx_brain_frontal_cortex": "Brain_Frontal_Cortex_BA9",
    "QTD000166_GTEx_brain_cerebellum": "Brain_Cerebellum",
    "QTD000356_GTEx_blood": "Whole_Blood",
    "QTD000434_ROSMAP_DLPFC": "Brain_Frontal_Cortex_BA9",
    "QTD000181_GTEx_brain_hippocampus": "Brain_Hippocampus",
    "QTD000146_GTEx_brain_amygdala": "Brain_Amygdala",
    "QTD000609_OneK1K_CD14_Mono": "Whole_Blood",
}


def load_primekg_ad_stripped_context(
    primekg_dir: Path,
    gene_symbols: List[str],
    max_context_nodes: int = 450,
    max_ppi_edges: int = 45000,
    max_ctx_edges: int = 22000,
    cache_dir: Optional[str | Path] = None,
) -> dict:
    """Load PrimeKG and strip ALL direct Alzheimer's Disease edges (assert 0 remain)."""
    primekg_dir = Path(primekg_dir)
    nodes_path = primekg_dir / "nodes.csv"
    edges_path = primekg_dir / "edges.csv"
    disk_cache = _active_disk_cache_dir(cache_dir)
    cache_path: Optional[Path] = None
    if disk_cache is not None:
        st_n = nodes_path.stat()
        st_e = edges_path.stat()
        key = _hash_cache_key([
            "primekg_ad",
            st_n.st_size,
            st_n.st_mtime_ns,
            st_e.st_size,
            st_e.st_mtime_ns,
            max_context_nodes,
            max_ppi_edges,
            max_ctx_edges,
            gene_symbols,
        ])
        cache_path = disk_cache / f"primekg_ad_{key}.pkl"
        if cache_path.exists():
            try:
                with open(cache_path, "rb") as fh:
                    return pickle.load(fh)
            except Exception:
                pass

    nodes = pl.read_csv(nodes_path, infer_schema=False)
    ad_nodes_df = nodes.filter(
        (pl.col("node_type") == "disease")
        & pl.col("node_name").str.to_lowercase().str.contains(r"alzheimer")
    )
    ad_node_idx = set(ad_nodes_df["node_index"].to_list())
    ad_names = ad_nodes_df["node_name"].to_list()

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
    node_type_map = dict(zip(nodes["node_index"].to_list(), nodes["node_type"].to_list()))

    edges = pl.read_csv(edges_path, infer_schema=False)
    ecols = edges.columns
    x_col = "x_index" if "x_index" in ecols else ecols[2]
    y_col = "y_index" if "y_index" in ecols else ecols[3]
    r_col = "relation" if "relation" in ecols else ecols[0]

    n_raw = len(edges)
    ad_list = list(ad_node_idx)
    edges_clean = edges.filter((~pl.col(x_col).is_in(ad_list)) & (~pl.col(y_col).is_in(ad_list)))
    n_stripped = n_raw - len(edges_clean)
    rem = edges_clean.filter(pl.col(x_col).is_in(ad_list) | pl.col(y_col).is_in(ad_list))
    assert len(rem) == 0, f"LEAKAGE: {len(rem)} direct Alzheimer edges remained in PrimeKG!"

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

    ranked_ctx = sorted(
        [(k, v) for k, v in ctx_adj.items() if len(v) >= 4],
        key=lambda kv: -len(kv[1]),
    )[:max_context_nodes]
    ppi_list = sorted(ppi_pairs)
    if len(ppi_list) > max_ppi_edges:
        step = len(ppi_list) / float(max_ppi_edges)
        ppi_list = [ppi_list[int(i * step)] for i in range(max_ppi_edges)]
    ctx_edges_out = []
    for c_idx, (c_pkg, g_list) in enumerate(ranked_ctx):
        for g in sorted(set(g_list)):
            ctx_edges_out.append((c_idx, g, ctx_type[c_pkg]))
            if len(ctx_edges_out) >= max_ctx_edges:
                break
        if len(ctx_edges_out) >= max_ctx_edges:
            break

    print(
        f"  [PrimeKG-AD] Stripped {n_stripped} direct AD edges across {len(ad_node_idx)} nodes ({ad_names[:6]}); "
        f"kept {len(ppi_list)} PPI edges, {len(ranked_ctx)} non-AD ctx nodes, {len(ctx_edges_out)} ctx edges"
    )
    result = {
        "n_raw_edges": n_raw,
        "n_stripped_ad_edges": n_stripped,
        "ad_nodes_stripped": ad_names,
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


class RealADPrimeKGReplayOracle:
    """Zero-leakage Alzheimer's Disease (MONDO_0004975) open-data replay oracle."""

    def __init__(
        self,
        ad_overlay_dir: str | Path,
        gnomad_path: str | Path,
        primekg_dir: str | Path,
        gtex_path: str | Path,
        seed: int = 42,
        max_genes: int = 3600,
        num_candidates: int = 350,
        num_cal_genes: int = 500,
        primekg_cache: Optional[dict] = None,
        gtex_cache: Optional[Tuple[np.ndarray, List[str], Dict[str, int]]] = None,
    ):
        self.ad_overlay_dir = Path(ad_overlay_dir)
        self.gnomad_path = Path(gnomad_path)
        self.primekg_dir = Path(primekg_dir)
        self.gtex_path = Path(gtex_path)
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.obs_tissues = list(AD_OBS_TISSUES)
        self.heldout_tissues = list(AD_HELDOUT_TISSUES)
        self.all_tissues = self.obs_tissues + self.heldout_tissues
        self.num_candidates = int(num_candidates)
        self.num_cal_genes = int(num_cal_genes)
        self.max_genes = int(max_genes)
        self._build(primekg_cache=primekg_cache, gtex_cache=gtex_cache)

    def _build(self, primekg_cache=None, gtex_cache=None) -> None:
        ot = deduplicate_by_key(
            pl.read_parquet(self.ad_overlay_dir / "ot_ad_2609_2612_merged.parquet"),
            "targetId",
            sort_by=["targetId", "score_2612", "score_2609"],
            descending=[False, True, True],
            name="ot_ad",
        )
        eq = pl.read_parquet(self.ad_overlay_dir / "eqtl_ad_highpip_edges.parquet")
        gn = pl.read_parquet(self.gnomad_path)
        gn_ens = gn.filter(pl.col("gene_id").str.starts_with("ENSG")).unique(subset=["gene_id"], keep="first")

        common_ids = sorted(set(ot["targetId"].to_list()) & set(eq["gene_id"].to_list()))
        gn_set = set(gn_ens["gene_id"].to_list())
        common_gn = [g for g in common_ids if g in gn_set]
        if len(common_gn) >= 2500:
            common_ids = common_gn

        eq_counts = eq.filter(pl.col("gene_id").is_in(common_ids)).group_by("gene_id").agg(
            pl.col("tissue").n_unique().alias("nt"),
            pl.len().alias("ne"),
        )
        ot_sub = ot.filter(pl.col("targetId").is_in(common_ids)).select(
            ["targetId", "symbol", "score_2609", "score_2612", "delta", "gwas_cs_2612", "chembl_2612", "genetic_2612"]
        )
        assert_unique_keys(ot_sub, "targetId", name="ot_sub_ad")
        assert_unique_keys(eq_counts, "gene_id", name="eq_counts_ad")
        assert_unique_keys(gn_ens, "gene_id", name="gn_ens_ad")
        joined = (
            ot_sub.join(eq_counts, left_on="targetId", right_on="gene_id", how="inner")
            .join(gn_ens.drop("gene"), left_on="targetId", right_on="gene_id", how="left")
            .sort(["nt", "score_2612", "ne"], descending=[True, True, True])
        )
        assert_unique_keys(joined, "targetId", name="joined_ad")
        if len(joined) > self.max_genes:
            new_2612 = joined.filter((pl.col("score_2609").fill_null(0.0) == 0.0) & (pl.col("score_2612") > 0.0))
            rest = joined.filter(~((pl.col("score_2609").fill_null(0.0) == 0.0) & (pl.col("score_2612") > 0.0)))
            keep_rest = max(self.max_genes - len(new_2612), 1000)
            joined = pl.concat([rest.head(keep_rest), new_2612.head(self.max_genes - keep_rest)])

        self.gene_ids = joined["targetId"].to_list()
        self.gene_symbols = joined["symbol"].to_list()
        self.num_genes = len(self.gene_ids)
        self.gene_to_idx = universe.gene_to_idx
        gene_to_idx = self.gene_to_idx

        g_perm = self.rng.permutation(self.num_genes)
        self.cand_genes = np.sort(g_perm[:self.num_candidates].astype(np.int64))
        self.cal_genes = np.sort(g_perm[self.num_candidates:self.num_candidates + self.num_cal_genes].astype(np.int64))
        self.train_genes = np.sort(g_perm[self.num_candidates + self.num_cal_genes:].astype(np.int64))
        cand_set = set(int(g) for g in self.cand_genes)

        pkg = load_primekg_ad_stripped_context(self.primekg_dir, self.gene_symbols) if primekg_cache is None else primekg_cache
        self.primekg_meta = pkg

        if gtex_cache is None:
            gtex_mat, gtex_tissues, t_to_col = load_gtex_v10_matrix(self.gtex_path, self.gene_ids)
        else:
            gtex_mat, gtex_tissues, t_to_col = gtex_cache

        # Fit GTEx PCA-16 across 68 tissues strictly on train_genes (zero leakage!)
        X_t_train = gtex_mat[self.train_genes, :].T
        X_t_c = X_t_train - X_t_train.mean(axis=0, keepdims=True)
        n_comp = min(16, X_t_c.shape[0] - 1, X_t_c.shape[1])
        pca_t = PCA(n_components=n_comp, random_state=self.seed)
        tissue_pca_all = _zscore_cols(pca_t.fit_transform(X_t_c).astype(np.float32))

        pca_g = PCA(n_components=8, random_state=self.seed)
        pca_g.fit(gtex_mat[self.train_genes, :])
        gene_expr_pca8 = _zscore_cols(pca_g.transform(gtex_mat).astype(np.float32))

        expr_probs = np.maximum(gtex_mat, 0.0)
        expr_denom = expr_probs.sum(axis=1, keepdims=True)
        expr_w = np.where(expr_denom > 1e-6, expr_probs / np.maximum(expr_denom, 1e-6), 1.0 / len(gtex_tissues))
        gene_t_pca16 = _zscore_cols((expr_w @ tissue_pca_all).astype(np.float32))

        # Node layout: [genes | 8 AD eQTL tissues | PrimeKG non-AD ctx nodes]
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

        # Observable binary stratum proxy (gnomAD LOEUF depletion median split -> metadata only!)
        obs_t_set = set(self.obs_tissues)
        hid_t_set = set(self.heldout_tissues)
        eq_f = eq.filter(pl.col("gene_id").is_in(self.gene_ids))
        obs_t_counts = np.zeros(self.num_genes, dtype=np.int64)
        for gid_s, t_name in eq_f.filter(pl.col("tissue").is_in(list(obs_t_set))).select(["gene_id", "tissue"]).unique().iter_rows():
            obs_t_counts[gene_to_idx[gid_s]] += 1
        self.node_ancestry = np.zeros(self.num_nodes, dtype=np.int64)
        # 1 = scarce observed tissue coverage (<= 1 obs brain/blood study), 0 = well-covered
        self.node_ancestry[:self.num_genes] = (obs_t_counts <= 1).astype(np.int64)
        for t in self.heldout_tissues:
            self.node_ancestry[tissue_to_nid[t]] = ANC_SAS

        # Open Targets 26.09 (train/cal) vs 26.12 (eval) — NEVER in node_features!
        score_2609 = np.nan_to_num(joined["score_2609"].to_numpy().astype(np.float32), nan=0.0)
        score_2612 = np.nan_to_num(joined["score_2612"].to_numpy().astype(np.float32), nan=0.0)
        self.score_2609 = score_2609
        self.score_2612 = score_2612
        self.is_new_2612 = (score_2609 == 0.0) & (score_2612 > 0.0)
        self.has_chembl_2612 = np.nan_to_num(joined["chembl_2612"].to_numpy().astype(np.float32), nan=0.0) > 0.0
        self.has_gwas_cs_2612 = np.nan_to_num(joined["gwas_cs_2612"].to_numpy().astype(np.float32), nan=0.0) > 0.0

        thr_2612 = float(np.quantile(score_2612, 0.65))
        thr_2609 = float(np.quantile(score_2609, 0.65))
        self.true_label = (score_2612 >= thr_2612).astype(np.int64)
        self.label_2609 = (score_2609 >= thr_2609).astype(np.int64)

        # Strictly ZERO-LEAKAGE features:
        # [gnomAD (9) | obs_tissue_count (1) | PrimeKG AD-stripped degs (6) | GTEx gene PCA-8 (8) |
        #  GTEx tissue-aligned PCA-16 (16) | node_type (3) | stratum (1) | obs_deg (1)] = 45 dims
        gn_cols = ["lof.oe", "lof.pLI", "lof.pNull", "lof.pRec", "lof.oe_ci.upper", "lof.z_score", "mis.oe", "mis.oe_ci.upper", "mis.z_score"]
        gn_mat = np.column_stack([joined[c].to_numpy().astype(np.float32) for c in gn_cols])
        feat_base_z = _zscore_cols(np.column_stack([gn_mat, obs_t_counts.astype(np.float32)]))  # 10
        pkg_deg_z = _zscore_cols(pkg["pkg_deg_feats"])                                          # 6

        core_dim = 10 + 6 + 8 + 16  # 40
        self.feature_dim = core_dim + 5  # 45
        self.node_features = np.zeros((self.num_nodes, self.feature_dim), dtype=np.float32)
        self.node_features[:self.num_genes, :10] = feat_base_z
        self.node_features[:self.num_genes, 10:16] = pkg_deg_z
        self.node_features[:self.num_genes, 16:24] = gene_expr_pca8
        self.node_features[:self.num_genes, 24:40] = gene_t_pca16

        for t_name in self.all_tissues:
            nid = tissue_to_nid[t_name]
            col_idx = t_to_col[AD_EQTL_TO_GTEX_V10[t_name]]
            self.node_features[nid, 24:40] = tissue_pca_all[col_idx]
            if "ROSMAP" in t_name:
                self.node_features[nid, 16] = 0.25
            elif "OneK1K" in t_name:
                self.node_features[nid, 16] = -0.25

        for i in range(self.num_nodes):
            self.node_features[i, core_dim + self.node_type[i]] = 1.0
            self.node_features[i, core_dim + 3] = float(self.node_ancestry[i])

        # Aggregate eQTL Catalogue SuSiE edges per (gene, tissue)
        eq_agg = eq_f.group_by(["gene_id", "tissue"]).agg([
            pl.col("beta").mean().alias("mean_beta"),
            pl.col("se").mean().alias("mean_se"),
            pl.col("pip").max().alias("max_pip"),
        ])

        obs_src, obs_dst, obs_rel, obs_anc, obs_sign, obs_beta = [], [], [], [], [], []
        hid_src, hid_dst, hid_rel, hid_anc, hid_sign, hid_beta = [], [], [], [], [], []
        obs_gene_net: Dict[int, float] = {}
        hid_edge_keys, obs_edge_keys = set(), set()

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

        for ga, gb in pkg["ppi_pairs"]:
            obs_src.extend([ga, gb]); obs_dst.extend([gb, ga])
            obs_rel.extend([REL_GENE_GENE, REL_GENE_GENE])
            obs_anc.extend([ANC_EUR, ANC_EUR])
            obs_sign.extend([1.0, 1.0]); obs_beta.extend([0.55, 0.55])

        ctx_genes: Dict[int, List[int]] = {}
        for c_idx, g, _ct in pkg["ctx_edges"]:
            cid = self.ctx_offset + c_idx
            obs_src.append(cid); obs_dst.append(g)
            obs_rel.append(REL_GENE_DISEASE); obs_anc.append(ANC_EUR)
            obs_sign.append(1.0); obs_beta.append(0.45)
            ctx_genes.setdefault(cid, []).append(g)

        self.obs_edges_0 = EdgeArray(
            np.array(obs_src, dtype=np.int64), np.array(obs_dst, dtype=np.int64),
            np.array(obs_rel, dtype=np.int64), np.array(obs_anc, dtype=np.int64),
            np.array(obs_sign, dtype=np.float32), np.array(obs_beta, dtype=np.float32),
        )
        self.obs_edges = self.obs_edges_0.subset(np.arange(len(self.obs_edges_0)))

        for cid, glist in ctx_genes.items():
            self.node_features[cid, :core_dim] = self.node_features[glist, :core_dim].mean(axis=0)
        for t_name in self.obs_tissues:
            nid = tissue_to_nid[t_name]
            m_t = (self.obs_edges_0.src == nid) & (self.obs_edges_0.dst < self.num_genes)
            if m_t.sum() > 0:
                self.node_features[nid, :16] = self.node_features[self.obs_edges_0.dst[m_t], :16].mean(axis=0)
        train_mean_16 = self.node_features[self.train_genes, :16].mean(axis=0)
        for t_name in self.heldout_tissues:
            self.node_features[tissue_to_nid[t_name], :16] = train_mean_16

        obs_deg = np.bincount(self.obs_edges_0.dst, minlength=self.num_nodes).astype(np.float32)
        self.node_features[:, core_dim + 4] = np.log1p(obs_deg) / max(float(np.log1p(obs_deg).max()), 1.0)

        cand_hid_mask = np.array([int(d) in cand_set for d in hid_dst], dtype=bool)
        self.full_cand_hidden_edges = EdgeArray(
            np.array(hid_src, dtype=np.int64)[cand_hid_mask], np.array(hid_dst, dtype=np.int64)[cand_hid_mask],
            np.array(hid_rel, dtype=np.int64)[cand_hid_mask], np.array(hid_anc, dtype=np.int64)[cand_hid_mask],
            np.array(hid_sign, dtype=np.float32)[cand_hid_mask], np.array(hid_beta, dtype=np.float32)[cand_hid_mask],
        )

        q_src, q_dst, q_rel, q_anc, q_out, q_beta, q_wit = [], [], [], [], [], [], []
        for s, d, r, a, sg, bt in zip(
            self.full_cand_hidden_edges.src, self.full_cand_hidden_edges.dst,
            self.full_cand_hidden_edges.rel_type, self.full_cand_hidden_edges.ancestry,
            self.full_cand_hidden_edges.sign, self.full_cand_hidden_edges.beta,
        ):
            net_obs = obs_gene_net.get(int(d), 0.0)
            is_w = bool((net_obs != 0.0) and (sg * net_obs < 0.0) and (bt >= 0.35))
            q_src.append(int(s)); q_dst.append(int(d)); q_rel.append(int(r)); q_anc.append(int(a))
            q_out.append(1 if sg >= 0 else -1); q_beta.append(float(bt)); q_wit.append(is_w)

        n_null = int(round(len(q_src) * 0.30))
        null_added, attempts = 0, 0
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
        verify_oracle_integrity(self, context="RealADPrimeKGReplayOracle")

    def get_unmeasured_queries(self) -> QueryPoolMetadata:
        idx = np.where(~self._queried_mask)[0]
        return QueryPoolMetadata(
            query_id=idx.astype(np.int64), src=self._q_src[idx].copy(), dst=self._q_dst[idx].copy(),
            rel_type=self._q_rel[idx].copy(), ancestry=self._q_anc[idx].copy(), prior_strength=self._q_prior[idx].copy(),
        )

    def get_full_reference_edges(self) -> EdgeArray:
        return self.obs_edges_0.concat(self.full_cand_hidden_edges)

    def query(self, query_ids: np.ndarray) -> Tuple[EdgeArray, dict]:
        query_ids = np.asarray(query_ids, dtype=np.int64)
        if len(np.unique(query_ids)) != len(query_ids):
            raise AssertionError("Duplicate query_ids in batch!")
        if np.any(self._queried_mask[query_ids]):
            raise AssertionError("Attempted to re-query already revealed edge!")
        self._queried_mask[query_ids] = True
        outs = self._oracle_outcome[query_ids]
        betas = self._oracle_beta[query_ids]
        wits = self._oracle_is_witness[query_ids]
        nn = outs != 0
        new_edges = EdgeArray(
            src=self._q_src[query_ids[nn]].copy(), dst=self._q_dst[query_ids[nn]].copy(),
            rel_type=self._q_rel[query_ids[nn]].copy(), ancestry=self._q_anc[query_ids[nn]].copy(),
            sign=outs[nn].astype(np.float32), beta=betas[nn].astype(np.float32),
        )
        self.obs_edges = self.obs_edges.concat(new_edges)
        self.round_idx += 1
        self.assert_no_leakage()
        return new_edges, {
            "num_queried": int(len(query_ids)), "num_revealed_non_null": int(nn.sum()),
            "num_null": int((~nn).sum()), "num_flip_witnesses": int(wits.sum()),
            "outcomes": outs.copy(), "betas": betas.copy(), "is_witness": wits.copy(),
            "dst_genes": self._q_dst[query_ids].copy(),
        }

    def summary(self) -> Dict[str, object]:
        return {
            "seed": self.seed, "disease": "MONDO_0004975_alzheimer_disease",
            "num_nodes": self.num_nodes, "num_genes": self.num_genes,
            "num_tissues": self.num_tissues, "num_ctx_nodes": self.num_ctx_nodes,
            "primekg_raw_edges": self.primekg_meta["n_raw_edges"],
            "primekg_stripped_ad_edges": self.primekg_meta["n_stripped_ad_edges"],
            "primekg_genes_matched": self.primekg_meta["genes_matched_primekg"],
            "primekg_ppi_edges": len(self.primekg_meta["ppi_pairs"]),
            "primekg_ctx_edges": len(self.primekg_meta["ctx_edges"]),
            "num_obs_edges_0": len(self.obs_edges_0),
            "num_oracle_pool_0": int(len(self._q_src)),
            "num_oracle_non_null": int((self._oracle_outcome != 0).sum()),
            "num_oracle_null": int((self._oracle_outcome == 0).sum()),
            "num_flip_witnesses": int(self._oracle_is_witness.sum()),
            "num_new_2612_targets": int(self.is_new_2612.sum()),
            "num_chembl_2612": int(self.has_chembl_2612.sum()),
            "num_gwas_cs_2612": int(self.has_gwas_cs_2612.sum()),
        }
