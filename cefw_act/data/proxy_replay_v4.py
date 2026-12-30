"""Stage 3 v4 Zero-Leakage Replay Oracles (T2D + AD) with:
  1. Explicit relation separation:
       - REL_GENE_TISSUE  = 0  (eQTL Catalogue SuSiE — causal signed)
       - REL_GENE_DISEASE = 1  (Pan-UKBB EUR/CSA GWAS — causal signed)
       - REL_GENE_GENE    = 2  (PrimeKG PPI — structural unsigned)
       - REL_GENE_CTX     = 3  (PrimeKG non-target disease/pathway/drug — structural unsigned)
     so ChannelDecoupledSignedHGT normalizes causal signed edges strictly by causal degree
     (never total PrimeKG degree), eliminating degree dilution.
  2. Precomputed ESM-2 (650M, UniProt reviewed human, zero GO filter) embeddings compressed
     via PCA-32 FIT STRICTLY ON train_genes ONLY (0 GB extra GPU VRAM during GNN training).
  3. Fixed Open Targets 26.12 clinical evaluation using clinical_2612 > 0 (captures
     clinical_precedence across both curated ChEMBL and electronic mechanisms on AD and T2D).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import polars as pl

from cefw_act.data.ego_cache import compute_leak_mask_cols
from cefw_act.data.proxy_replay_ad import (
    AD_EQTL_TO_GTEX_V10,
    AD_HELDOUT_TISSUES,
    AD_OBS_TISSUES,
    load_primekg_ad_stripped_context,
)
from cefw_act.data.proxy_replay_v3 import (
    EQTL_TO_GTEX_V10,
    HELDOUT_TISSUES_DEFAULT,
    OBS_TISSUES_DEFAULT,
    load_gtex_v10_matrix,
    load_primekg_stripped_context,
)
from cefw_act.data.split_transforms import (
    fit_apply_median_threshold,
    fit_apply_pca_zscore,
    fit_apply_quantile_threshold,
    fit_apply_zscore,
    fit_tissue_pca_zscore,
    split_gene_indices,
)
from cefw_act.data.universe_selection import select_temporal_gene_universe
from cefw_act.data.synthetic_oracle import (
    ANC_EUR,
    ANC_SAS,
    EdgeArray,
    NODE_DISEASE,
    NODE_TISSUE,
    QueryPoolMetadata,
    REL_GENE_DISEASE,
    REL_GENE_GENE,
    REL_GENE_TISSUE,
)

REL_GENE_CTX = 3
CAUSAL_REL_TYPES = (REL_GENE_TISSUE, REL_GENE_DISEASE)


def load_esm2_lookup(esm2_dir: str | Path) -> Dict[str, np.ndarray]:
    """Load precomputed float16 ESM-2 650M embeddings keyed by Ensembl gene_id."""
    d = Path(esm2_dir)
    emb = np.load(d / "esm2_650m_embeddings.npy")  # [N, 1280] float16
    meta = pl.read_parquet(d / "esm2_650m_meta.parquet")
    gids = meta["gene_id"].to_list()
    assert len(gids) == emb.shape[0], f"ESM-2 shape mismatch: {len(gids)} vs {emb.shape[0]}"
    return {g: emb[i] for i, g in enumerate(gids)}


def align_esm2_matrix(
    gene_ids: List[str],
    esm2_map: Optional[Dict[str, np.ndarray]],
) -> Tuple[np.ndarray, np.ndarray]:
    """Align precomputed ESM-2 embeddings to gene_ids once as a float32 matrix + matched mask."""
    G = len(gene_ids)
    if esm2_map is None or len(esm2_map) == 0:
        return np.zeros((G, 0), dtype=np.float32), np.zeros(G, dtype=bool)
    sample_vec = next(iter(esm2_map.values()))
    D = int(sample_vec.shape[0])
    mat = np.zeros((G, D), dtype=np.float32)
    matched = np.zeros(G, dtype=bool)
    for i, g in enumerate(gene_ids):
        v = esm2_map.get(g)
        if v is not None:
            mat[i] = v.astype(np.float32)
            matched[i] = True
    return mat, matched


def _project_pca_gpu_lowrank(
    Xc_tr: np.ndarray,
    Xc_m: np.ndarray,
    k: int,
    seed: int,
) -> Optional[np.ndarray]:
    """Optional CUDA low-rank SVD projection matching train-only PCA; returns None to fall back to CPU."""
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    min_dim = min(int(Xc_tr.shape[0]), int(Xc_tr.shape[1]))
    if k <= 0 or k >= min_dim:
        return None
    try:
        device = torch.device("cuda")
        torch.manual_seed(int(seed))
        torch.cuda.manual_seed_all(int(seed))
        A = torch.as_tensor(Xc_tr, dtype=torch.float32, device=device)
        q = min(k + 8, min_dim)
        U, _S, V = torch.svd_lowrank(A, q=q, niter=4)
        U_k = U[:, :k]
        V_k = V[:, :k]
        # Deterministic sign convention (matches sklearn svd_flip on U)
        max_abs_rows = torch.argmax(torch.abs(U_k), dim=0)
        signs = torch.sign(U_k[max_abs_rows, torch.arange(k, device=device)])
        signs = torch.where(signs == 0, torch.ones_like(signs), signs)
        V_k = V_k * signs.unsqueeze(0)
        M = torch.as_tensor(Xc_m, dtype=torch.float32, device=device)
        proj = (M @ V_k).detach().cpu().numpy().astype(np.float32)
        if not np.all(np.isfinite(proj)):
            return None
        return proj
    except Exception:
        return None


def fit_train_only_esm2_pca(
    gene_ids: List[str],
    train_genes: np.ndarray,
    esm2_map: Optional[Dict[str, np.ndarray]],
    n_components: int = 32,
    seed: int = 42,
    aligned_esm2: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    use_gpu: bool = True,
) -> Tuple[np.ndarray, float]:
    """Compress ESM-2 650M embeddings via PCA-32 fit strictly on train_genes (zero leakage!)."""
    G = len(gene_ids)
    if (esm2_map is None and aligned_esm2 is None) or n_components <= 0:
        return np.zeros((G, 0), dtype=np.float32), 0.0

    if aligned_esm2 is not None:
        mat, matched = aligned_esm2
        if mat.shape[0] != G or mat.shape[1] == 0:
            return np.zeros((G, 0), dtype=np.float32), 0.0
    else:
        mat, matched = align_esm2_matrix(gene_ids, esm2_map)
        if mat.shape[1] == 0:
            return np.zeros((G, 0), dtype=np.float32), 0.0

    tr_matched = train_genes[matched[train_genes]]
    if len(tr_matched) < n_components + 5:
        return np.zeros((G, n_components), dtype=np.float32), float(matched.mean())

    proj_m: Optional[np.ndarray] = None
    if use_gpu:
        mu = mat[tr_matched].mean(axis=0, keepdims=True)
        Xc_tr = mat[tr_matched] - mu
        k = min(n_components, Xc_tr.shape[0] - 1, Xc_tr.shape[1])
        m_idx = np.where(matched)[0]
        Xc_m = mat[m_idx] - mu
        proj_m = _project_pca_gpu_lowrank(Xc_tr, Xc_m, k, seed)

    if proj_m is not None:
        out = np.zeros((G, n_components), dtype=np.float32)
        tr_pos_in_m = np.where(np.isin(m_idx, tr_matched))[0]
        proj_z, _ = fit_apply_zscore(proj_m, tr_pos_in_m, clip=6.0)
        out[m_idx, :k] = proj_z
    else:
        out, _ = fit_apply_pca_zscore(
            mat,
            tr_matched,
            n_components=n_components,
            seed=seed,
            center=True,
            valid_mask=matched,
        )
    return out, float(matched.mean())


class RealT2Dv4Oracle:
    """T2D v4 zero-leakage replay oracle: REL_GENE_CTX separation + train-PCA ESM-2 650M."""

    def __init__(
        self,
        overlay_dir: str | Path,
        primekg_dir: str | Path,
        gtex_path: str | Path,
        esm2_map: Optional[Dict[str, np.ndarray]] = None,
        esm2_pca_dim: int = 32,
        seed: int = 42,
        max_genes: int = 3600,
        num_candidates: int = 350,
        num_cal_genes: int = 500,
        val_frac: float = 0.2,
        primekg_cache: Optional[dict] = None,
        gtex_cache: Optional[Tuple[np.ndarray, List[str], Dict[str, int]]] = None,
        overlay_cache: Optional[dict] = None,
    ):
        self.overlay_dir = Path(overlay_dir)
        self.primekg_dir = Path(primekg_dir)
        self.gtex_path = Path(gtex_path)
        self.esm2_map = esm2_map
        self.esm2_pca_dim = int(esm2_pca_dim) if esm2_map is not None else 0
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.obs_tissues = list(OBS_TISSUES_DEFAULT)
        self.heldout_tissues = list(HELDOUT_TISSUES_DEFAULT)
        self.all_tissues = self.obs_tissues + self.heldout_tissues
        self.num_candidates = int(num_candidates)
        self.num_cal_genes = int(num_cal_genes)
        self.val_frac = float(val_frac)
        self.max_genes = int(max_genes)
        self.num_rel_types = 4
        self._build(primekg_cache=primekg_cache, gtex_cache=gtex_cache)

    def _build(self, primekg_cache=None, gtex_cache=None) -> None:
        ot = pl.read_parquet(self.overlay_dir / "ot_t2d_2609_2612_merged.parquet")
        eq = pl.read_parquet(self.overlay_dir / "eqtl_r8_highpip_edges.parquet")
        pan = pl.read_parquet(self.overlay_dir / "pan_ukbb_t2d_gene_eur_csa.parquet")
        gn = pl.read_parquet(self.overlay_dir / "gnomad_v41_primekg_genes.parquet")

        n_neg_csa = int((pan["csa_missing_frac"] < 0).sum())
        n_gt1_csa = int((pan["csa_missing_frac"] > 1).sum())
        pan = pan.with_columns(pl.col("csa_missing_frac").clip(0.0, 1.0).alias("csa_missing_frac"))
        self.clipped_csa_outliers = {"lt_0": n_neg_csa, "gt_1": n_gt1_csa}

        joined = select_inductive_gene_universe(
            ot=ot,
            eq=eq,
            gn=gn,
            obs_tissues=self.obs_tissues,
            ot_columns=[
                "targetId", "symbol", "score_2609", "score_2612",
                "delta", "gwas_cs_2612", "chembl_2612", "clinical_2612", "genetic_2612",
            ],
            max_genes=self.max_genes,
            pan=pan,
            min_gnomad_genes=2500,
        )

    def _build(self, primekg_cache=None, gtex_cache=None, overlay_cache=None) -> None:
        if overlay_cache is not None and overlay_cache.get("max_genes") == self.max_genes:
            ov = overlay_cache
        else:
            ot = pl.read_parquet(self.overlay_dir / "ot_t2d_2609_2612_merged.parquet")
            eq = pl.read_parquet(self.overlay_dir / "eqtl_r8_highpip_edges.parquet")
            pan = pl.read_parquet(self.overlay_dir / "pan_ukbb_t2d_gene_eur_csa.parquet")
            gn = pl.read_parquet(self.overlay_dir / "gnomad_v41_primekg_genes.parquet")

            n_neg_csa = int((pan["csa_missing_frac"] < 0).sum())
            n_gt1_csa = int((pan["csa_missing_frac"] > 1).sum())
            pan = pan.with_columns(pl.col("csa_missing_frac").clip(0.0, 1.0).alias("csa_missing_frac"))
            clipped_csa_outliers = {"lt_0": n_neg_csa, "gt_1": n_gt1_csa}

            universe = select_temporal_gene_universe(
                ot=ot,
                eq=eq,
                gn=gn,
                obs_tissues=self.obs_tissues,
                max_genes=self.max_genes,
                ot_columns=[
                    "targetId", "symbol", "score_2609", "score_2612", "delta",
                    "gwas_cs_2612", "chembl_2612", "clinical_2612", "genetic_2612",
                ],
                pan=pan,
                min_gnomad_genes=2500,
            )
            joined = universe.joined
            gene_ids = universe.gene_ids
            gene_symbols = universe.gene_symbols
            gene_to_idx = universe.gene_to_idx

            csa_miss = np.clip(np.nan_to_num(joined["csa_missing_frac"].to_numpy().astype(np.float32), nan=1.0), 0.0, 1.0)
            score_2609 = np.nan_to_num(joined["score_2609"].to_numpy().astype(np.float32), nan=0.0)
            score_2612 = np.nan_to_num(joined["score_2612"].to_numpy().astype(np.float32), nan=0.0)
            is_new_2612 = (score_2609 == 0.0) & (score_2612 > 0.0)
            has_chembl_2612 = np.nan_to_num(joined["chembl_2612"].to_numpy().astype(np.float32), nan=0.0) > 0.0
            has_clinical_2612 = np.nan_to_num(joined["clinical_2612"].to_numpy().astype(np.float32), nan=0.0) > 0.0
            has_gwas_cs_2612 = np.nan_to_num(joined["gwas_cs_2612"].to_numpy().astype(np.float32), nan=0.0) > 0.0

            gn_cols = ["lof.oe", "lof.pLI", "lof.pNull", "lof.pRec", "lof.oe_ci.upper", "lof.z_score", "mis.oe", "mis.oe_ci.upper", "mis.z_score"]
            eur_cols = ["n_vars_eur", "csa_missing_frac", "max_nlp_eur", "mean_nlp_eur", "n_sig_eur_1e3", "eur_lead_beta", "eur_lead_se", "eur_lead_af_case"]
            feat_base_raw = np.column_stack([joined[c].to_numpy().astype(np.float32) for c in (gn_cols + eur_cols)])

            eq_f = eq.filter(pl.col("gene_id").is_in(gene_ids))
            eq_agg = eq_f.group_by(["gene_id", "tissue"], maintain_order=True).agg([
                pl.col("beta").mean().alias("mean_beta"),
                pl.col("se").mean().alias("mean_se"),
                pl.col("pip").max().alias("max_pip"),
            ])

            sh_eur_b = np.nan_to_num(joined["sh_eur_beta"].to_numpy().astype(np.float32), nan=0.0)
            sh_eur_se = np.maximum(np.nan_to_num(joined["sh_eur_se"].to_numpy().astype(np.float32), nan=1.0), 0.05)
            sh_csa_b = np.nan_to_num(joined["sh_csa_beta"].to_numpy().astype(np.float32), nan=0.0)
            sh_csa_se = np.maximum(np.nan_to_num(joined["sh_csa_se"].to_numpy().astype(np.float32), nan=1.0), 0.05)
            sh_conflict = np.nan_to_num(joined["sh_eur_csa_sign_conflict"].to_numpy().astype(np.int64), nan=0)

            ov = {
                "max_genes": self.max_genes,
                "clipped_csa_outliers": clipped_csa_outliers,
                "joined": joined,
                "gene_ids": gene_ids,
                "gene_symbols": gene_symbols,
                "gene_to_idx": gene_to_idx,
                "csa_miss": csa_miss,
                "score_2609": score_2609,
                "score_2612": score_2612,
                "is_new_2612": is_new_2612,
                "has_chembl_2612": has_chembl_2612,
                "has_clinical_2612": has_clinical_2612,
                "has_gwas_cs_2612": has_gwas_cs_2612,
                "feat_base_raw": feat_base_raw,
                "eq_agg": eq_agg,
                "sh_eur_b": sh_eur_b,
                "sh_eur_se": sh_eur_se,
                "sh_csa_b": sh_csa_b,
                "sh_csa_se": sh_csa_se,
                "sh_conflict": sh_conflict,
                "aligned_esm2_by_id": {},
            }

        self.overlay_cache = ov
        self.clipped_csa_outliers = dict(ov["clipped_csa_outliers"])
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

        pkg = load_primekg_stripped_context(self.primekg_dir, self.gene_symbols) if primekg_cache is None else primekg_cache
        self.primekg_meta = pkg
        if gtex_cache is None:
            gtex_mat, gtex_tissues, t_to_col = load_gtex_v10_matrix(self.gtex_path, self.gene_ids)
        else:
            gtex_mat, gtex_tissues, t_to_col = gtex_cache
        self.gtex_cache = (gtex_mat, gtex_tissues, t_to_col)

        # tr_fit-only GTEx PCA-16 across 68 tissues + gene PCA-8
        tissue_pca_all, self.tissue_pca_params = fit_tissue_pca_zscore(
            gtex_mat, self.tr_fit, n_components=16, seed=self.seed
        )
        gene_expr_pca8, self.gene_pca8_params = fit_apply_pca_zscore(
            gtex_mat, self.tr_fit, n_components=8, seed=self.seed, center=False
        )

        expr_probs = np.maximum(gtex_mat, 0.0)
        expr_denom = expr_probs.sum(axis=1, keepdims=True)
        expr_w = np.where(expr_denom > 1e-6, expr_probs / np.maximum(expr_denom, 1e-6), 1.0 / len(gtex_tissues))
        gene_t_pca16, self.gene_t_pca16_zscore_params = fit_apply_zscore(
            (expr_w @ tissue_pca_all).astype(np.float32), self.tr_fit
        )

        # tr_fit-only ESM-2 650M PCA-32 (0 GB extra VRAM during GNN training!)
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

        csa_miss = np.clip(np.nan_to_num(joined["csa_missing_frac"].to_numpy().astype(np.float32), nan=1.0), 0.0, 1.0)
        csa_med = train_only_median_threshold(csa_miss, self.train_genes)
        self.node_ancestry = np.zeros(self.num_nodes, dtype=np.int64)
        gene_anc, self.csa_miss_threshold = fit_apply_median_threshold(csa_miss, self.tr_fit, op="<=")
        self.node_ancestry[:self.num_genes] = gene_anc
        self.node_ancestry[self.csa_panel_id] = ANC_SAS
        for t in self.heldout_tissues:
            if "islet" in t or "pancreas" in t:
                self.node_ancestry[tissue_to_nid[t]] = ANC_SAS

        # Open Targets 26.09 / 26.12 labels (NEVER in node_features!)
        self.score_2609 = ov["score_2609"].copy()
        self.score_2612 = ov["score_2612"].copy()
        self.is_new_2612 = ov["is_new_2612"].copy()
        self.has_chembl_2612 = ov["has_chembl_2612"].copy()
        self.has_clinical_2612 = ov["has_clinical_2612"].copy()
        self.has_gwas_cs_2612 = ov["has_gwas_cs_2612"].copy()
        self.true_label, self.thr_2612 = fit_apply_quantile_threshold(self.score_2612, self.tr_fit, 0.65, op=">=")
        self.label_2609, self.thr_2609 = fit_apply_quantile_threshold(self.score_2609, self.tr_fit, 0.65, op=">=")

        feat_base_z, self.feat_base_zscore_params = fit_apply_zscore(ov["feat_base_raw"], self.tr_fit)
        pkg_deg_z, self.pkg_deg_zscore_params = fit_apply_zscore(pkg["pkg_deg_feats"], self.tr_fit)

        core_dim = 17 + 6 + 8 + 16 + self.esm2_pca_dim
        self.core_dim = core_dim
        self.feature_dim = core_dim + 5
        self.node_features = np.zeros((self.num_nodes, self.feature_dim), dtype=np.float32)
        self.node_features[:self.num_genes, :17] = feat_base_z
        self.node_features[:self.num_genes, 17:23] = pkg_deg_z
        self.node_features[:self.num_genes, 23:31] = gene_expr_pca8
        self.node_features[:self.num_genes, 31:47] = gene_t_pca16
        if self.esm2_pca_dim > 0:
            self.node_features[:self.num_genes, 47:core_dim] = esm2_pca

        for t_name in self.all_tissues:
            nid = tissue_to_nid[t_name]
            self.node_features[nid, 31:47] = tissue_pca_all[t_to_col[EQTL_TO_GTEX_V10[t_name]]]
            if "FUSION" in t_name or "PISA" in t_name:
                self.node_features[nid, 23] = 0.25
            elif "van_de_Bunt" in t_name:
                self.node_features[nid, 23] = -0.25

        for i in range(self.num_nodes):
            self.node_features[i, core_dim + self.node_type[i]] = 1.0
            self.node_features[i, core_dim + 3] = float(self.node_ancestry[i])

        # Build edges with explicit REL_GENE_CTX = 3 for PrimeKG context (separating causal vs struct!)
        eq_f = eq.filter(pl.col("gene_id").is_in(self.gene_ids))
        eq_agg = eq_f.group_by(["gene_id", "tissue"]).agg([
            pl.col("beta").mean().alias("mean_beta"),
            pl.col("se").mean().alias("mean_se"),
            pl.col("pip").max().alias("max_pip"),
        ]).sort(["gene_id", "tissue"])

        obs_src, obs_dst, obs_rel, obs_anc, obs_sign, obs_beta = [], [], [], [], [], []
        hid_src, hid_dst, hid_rel, hid_anc, hid_sign, hid_beta = [], [], [], [], [], []
        obs_t_set, hid_t_set = set(self.obs_tissues), set(self.heldout_tissues)
        obs_gene_net: Dict[int, float] = {}
        hid_edge_keys, obs_edge_keys = set(), set()

        for row in eq_agg.iter_rows(named=True):
            gid = gene_to_idx[row["gene_id"]]
            t_name = row["tissue"]
            tid = tissue_to_nid[t_name]
            mb, mse = float(row["mean_beta"]), max(float(row["mean_se"]), 0.05)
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

        sh_eur_b = ov["sh_eur_b"]
        sh_eur_se = ov["sh_eur_se"]
        sh_csa_b = ov["sh_csa_b"]
        sh_csa_se = ov["sh_csa_se"]
        sh_conflict = ov["sh_conflict"]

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

        for ga, gb in pkg["ppi_pairs"]:
            obs_src.extend([ga, gb]); obs_dst.extend([gb, ga])
            obs_rel.extend([REL_GENE_GENE, REL_GENE_GENE])
            obs_anc.extend([ANC_EUR, ANC_EUR])
            obs_sign.extend([1.0, 1.0]); obs_beta.extend([0.55, 0.55])

        ctx_genes: Dict[int, List[int]] = {}
        for c_idx, g, _ct in pkg["ctx_edges"]:
            cid = self.ctx_offset + c_idx
            obs_src.append(cid); obs_dst.append(g)
            obs_rel.append(REL_GENE_CTX)  # Explicitly structural unsigned!
            obs_anc.append(ANC_EUR); obs_sign.append(1.0); obs_beta.append(0.45)
            ctx_genes.setdefault(cid, []).append(g)

        self.obs_edges_0 = EdgeArray(
            np.array(obs_src, dtype=np.int64), np.array(obs_dst, dtype=np.int64),
            np.array(obs_rel, dtype=np.int64), np.array(obs_anc, dtype=np.int64),
            np.array(obs_sign, dtype=np.float32), np.array(obs_beta, dtype=np.float32),
        )
        self.obs_edges = self.obs_edges_0.subset(np.arange(len(self.obs_edges_0)))

        for cid, glist in ctx_genes.items():
            self.node_features[cid, :core_dim] = self.node_features[glist, :core_dim].mean(axis=0)
        m_eur = (self.obs_edges_0.src == self.eur_panel_id) & (self.obs_edges_0.dst < self.num_genes)
        if m_eur.sum() > 0:
            self.node_features[self.eur_panel_id, :31] = self.node_features[self.obs_edges_0.dst[m_eur], :31].mean(axis=0)
            if self.esm2_pca_dim > 0:
                self.node_features[self.eur_panel_id, 47:core_dim] = self.node_features[self.obs_edges_0.dst[m_eur], 47:core_dim].mean(axis=0)
        for t_name in self.obs_tissues:
            nid = tissue_to_nid[t_name]
            m_t = (self.obs_edges_0.src == nid) & (self.obs_edges_0.dst < self.num_genes)
            if m_t.sum() > 0:
                self.node_features[nid, :23] = self.node_features[self.obs_edges_0.dst[m_t], :23].mean(axis=0)
                if self.esm2_pca_dim > 0:
                    self.node_features[nid, 47:core_dim] = self.node_features[self.obs_edges_0.dst[m_t], 47:core_dim].mean(axis=0)
        train_mean_23 = self.node_features[self.tr_fit, :23].mean(axis=0)
        for t_name in self.heldout_tissues:
            self.node_features[tissue_to_nid[t_name], :23] = train_mean_23

        obs_deg = np.bincount(self.obs_edges_0.dst, minlength=self.num_nodes).astype(np.float32)
        self.node_features[:, core_dim + 4] = np.log1p(obs_deg) / max(float(np.log1p(obs_deg).max()), 1.0)
        # Raw static count shortcut column: obs_deg (core_dim + 4)
        self.summary_mask_feat_cols: Tuple[int, ...] = (core_dim + 4,)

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
            if int(r) == REL_GENE_DISEASE and int(s) == self.csa_panel_id:
                is_w = bool((sh_conflict[int(d)] == 1) and (bt >= 0.35))
            else:
                is_w = bool((net_obs != 0.0) and (sg * net_obs < 0.0) and (bt >= 0.35))
            q_src.append(int(s)); q_dst.append(int(d)); q_rel.append(int(r)); q_anc.append(int(a))
            q_out.append(1 if sg >= 0 else -1); q_beta.append(float(bt)); q_wit.append(is_w)

        null_ratio = 0.30
        n_null = int(round(len(q_src) * null_ratio / (1.0 - null_ratio)))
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
        self._obs_keys_0 = set(zip(
            self.obs_edges_0.src.tolist(), self.obs_edges_0.dst.tolist(),
            self.obs_edges_0.rel_type.tolist(), self.obs_edges_0.ancestry.tolist(),
        ))
        self._q_keys = list(zip(
            self._q_src.tolist(), self._q_dst.tolist(),
            self._q_rel.tolist(), self._q_anc.tolist(),
        ))
        self._obs_keys_added: set = set()
        self._base_leakage_checked = False
        self.assert_no_leakage(full_check=True)

    def reset_closed_loop(self) -> None:
        self.obs_edges = self.obs_edges_0.subset(np.arange(len(self.obs_edges_0)))
        self._queried_mask = np.zeros(len(self._q_src), dtype=bool)
        self._obs_keys_added.clear()
        self.round_idx = 0
        self.assert_no_leakage()

    def assert_no_leakage(self, full_check: bool = False) -> None:
        if full_check:
            obs_keys = set(zip(
                self.obs_edges.src.tolist(), self.obs_edges.dst.tolist(),
                self.obs_edges.rel_type.tolist(), self.obs_edges.ancestry.tolist(),
            ))
            for i in np.where(~self._queried_mask)[0]:
                key = self._q_keys[int(i)]
                assert key not in obs_keys, f"LEAKAGE DETECTED in T2D v4: {key}"
            if (not self._obs_keys_added) and (not np.any(self._queried_mask)):
                self._base_leakage_checked = True
            return

        if not self._base_leakage_checked:
            obs_keys = self._obs_keys_0 if not self._obs_keys_added else (self._obs_keys_0 | self._obs_keys_added)
            for i in np.where(~self._queried_mask)[0]:
                key = self._q_keys[int(i)]
                assert key not in obs_keys, f"LEAKAGE DETECTED in T2D v4: {key}"
            if (not self._obs_keys_added) and (not np.any(self._queried_mask)):
                self._base_leakage_checked = True
            return

        if self._obs_keys_added:
            for i in np.where(~self._queried_mask)[0]:
                key = self._q_keys[int(i)]
                assert key not in self._obs_keys_added, f"LEAKAGE DETECTED in T2D v4: {key}"

    def get_unmeasured_queries(self) -> QueryPoolMetadata:
        idx = np.where(~self._queried_mask)[0]
        return QueryPoolMetadata(
            query_id=idx.astype(np.int64),
            src=self._q_src[idx].copy(), dst=self._q_dst[idx].copy(),
            rel_type=self._q_rel[idx].copy(), ancestry=self._q_anc[idx].copy(),
            prior_strength=self._q_prior[idx].copy(),
        )

    def get_full_reference_edges(self) -> EdgeArray:
        return self.obs_edges_0.concat(self.full_cand_hidden_edges)

    def query(self, query_ids: np.ndarray) -> Tuple[EdgeArray, dict]:
        query_ids = np.asarray(query_ids, dtype=np.int64)
        assert len(np.unique(query_ids)) == len(query_ids)
        assert not np.any(self._queried_mask[query_ids])
        self._queried_mask[query_ids] = True
        outs, betas, wits = self._oracle_outcome[query_ids], self._oracle_beta[query_ids], self._oracle_is_witness[query_ids]
        nn = outs != 0
        new_edges = EdgeArray(
            src=self._q_src[query_ids[nn]].copy(), dst=self._q_dst[query_ids[nn]].copy(),
            rel_type=self._q_rel[query_ids[nn]].copy(), ancestry=self._q_anc[query_ids[nn]].copy(),
            sign=outs[nn].astype(np.float32), beta=betas[nn].astype(np.float32),
        )
        self.obs_edges = self.obs_edges.concat(new_edges)
        if len(new_edges) > 0:
            self._obs_keys_added.update(zip(
                new_edges.src.tolist(), new_edges.dst.tolist(),
                new_edges.rel_type.tolist(), new_edges.ancestry.tolist(),
            ))
        self.round_idx += 1
        return new_edges, {
            "num_queried": int(len(query_ids)),
            "num_revealed_non_null": int(nn.sum()),
            "num_null": int((~nn).sum()),
            "num_flip_witnesses": int(wits.sum()),
            "outcomes": outs.copy(), "betas": betas.copy(), "is_witness": wits.copy(),
            "dst_genes": self._q_dst[query_ids].copy(),
        }

    def summary(self) -> Dict[str, object]:
        return {
            "seed": self.seed, "num_nodes": self.num_nodes, "num_genes": self.num_genes,
            "esm2_pca_dim": self.esm2_pca_dim, "esm2_coverage": self.esm2_coverage,
            "num_obs_edges_0": len(self.obs_edges_0), "num_oracle_pool_0": int(len(self._q_src)),
            "num_flip_witnesses": int(self._oracle_is_witness.sum()),
            "num_clinical_2612": int(self.has_clinical_2612.sum()),
            "num_chembl_2612": int(self.has_chembl_2612.sum()),
        }


class RealADv4Oracle:
    """AD v4 zero-leakage replay oracle: REL_GENE_CTX separation + train-PCA ESM-2 + clinical_2612."""

    def __init__(
        self,
        ad_overlay_dir: str | Path,
        gnomad_path: str | Path,
        primekg_dir: str | Path,
        gtex_path: str | Path,
        esm2_map: Optional[Dict[str, np.ndarray]] = None,
        esm2_pca_dim: int = 32,
        seed: int = 42,
        max_genes: int = 3600,
        num_candidates: int = 350,
        num_cal_genes: int = 500,
        val_frac: float = 0.2,
        primekg_cache: Optional[dict] = None,
        gtex_cache: Optional[Tuple[np.ndarray, List[str], Dict[str, int]]] = None,
        overlay_cache: Optional[dict] = None,
    ):
        self.ad_overlay_dir = Path(ad_overlay_dir)
        self.gnomad_path = Path(gnomad_path)
        self.primekg_dir = Path(primekg_dir)
        self.gtex_path = Path(gtex_path)
        self.esm2_map = esm2_map
        self.esm2_pca_dim = int(esm2_pca_dim) if esm2_map is not None else 0
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.obs_tissues = list(AD_OBS_TISSUES)
        self.heldout_tissues = list(AD_HELDOUT_TISSUES)
        self.all_tissues = self.obs_tissues + self.heldout_tissues
        self.num_candidates = int(num_candidates)
        self.num_cal_genes = int(num_cal_genes)
        self.val_frac = float(val_frac)
        self.max_genes = int(max_genes)
        self.num_rel_types = 4
        self._build(primekg_cache=primekg_cache, gtex_cache=gtex_cache)

    def _build(self, primekg_cache=None, gtex_cache=None) -> None:
        ot_v4 = self.ad_overlay_dir / "ot_ad_2609_2612_v4.parquet"
        ot = pl.read_parquet(ot_v4 if ot_v4.exists() else (self.ad_overlay_dir / "ot_ad_2609_2612_merged.parquet"))
        self.ot_source_file = ot_v4.name if ot_v4.exists() else "ot_ad_2609_2612_merged.parquet"
        eq = pl.read_parquet(self.ad_overlay_dir / "eqtl_ad_highpip_edges.parquet")
        gn = pl.read_parquet(self.gnomad_path)
        joined = select_inductive_gene_universe(
            ot=ot,
            eq=eq,
            gn=gn,
            obs_tissues=self.obs_tissues,
            ot_columns=[
                "targetId", "symbol", "score_2609", "score_2612",
                "delta", "gwas_cs_2612", "chembl_2612", "clinical_2612", "genetic_2612",
            ],
            max_genes=self.max_genes,
            pan=None,
            min_gnomad_genes=2500,
        )

    def _build(self, primekg_cache=None, gtex_cache=None, overlay_cache=None) -> None:
        obs_t_set, hid_t_set = set(self.obs_tissues), set(self.heldout_tissues)
        if overlay_cache is not None and overlay_cache.get("max_genes") == self.max_genes:
            ov = overlay_cache
        else:
            ot_v4 = self.ad_overlay_dir / "ot_ad_2609_2612_v4.parquet"
            ot = pl.read_parquet(ot_v4 if ot_v4.exists() else (self.ad_overlay_dir / "ot_ad_2609_2612_merged.parquet"))
            ot_source_file = ot_v4.name if ot_v4.exists() else "ot_ad_2609_2612_merged.parquet"
            eq = pl.read_parquet(self.ad_overlay_dir / "eqtl_ad_highpip_edges.parquet")
            gn = pl.read_parquet(self.gnomad_path)
            universe = select_temporal_gene_universe(
                ot=ot,
                eq=eq,
                gn=gn,
                obs_tissues=self.obs_tissues,
                max_genes=self.max_genes,
                ot_columns=[
                    "targetId", "symbol", "score_2609", "score_2612", "delta",
                    "gwas_cs_2612", "chembl_2612", "clinical_2612", "genetic_2612",
                ],
                pan=None,
                min_gnomad_genes=2500,
            )
            joined = universe.joined
            gene_ids = universe.gene_ids
            gene_symbols = universe.gene_symbols
            num_genes = len(gene_ids)
            gene_to_idx = universe.gene_to_idx

            eq_f = eq.filter(pl.col("gene_id").is_in(gene_ids))
            obs_t_counts = np.zeros(num_genes, dtype=np.int64)
            for gid_s, _tn in eq_f.filter(pl.col("tissue").is_in(list(obs_t_set))).select(["gene_id", "tissue"]).unique().iter_rows():
                obs_t_counts[gene_to_idx[gid_s]] += 1

            score_2609 = np.nan_to_num(joined["score_2609"].to_numpy().astype(np.float32), nan=0.0)
            score_2612 = np.nan_to_num(joined["score_2612"].to_numpy().astype(np.float32), nan=0.0)
            is_new_2612 = (score_2609 == 0.0) & (score_2612 > 0.0)
            has_clinical_2612 = np.nan_to_num(joined["clinical_2612"].to_numpy().astype(np.float32), nan=0.0) > 0.0
            has_gwas_cs_2612 = np.nan_to_num(joined["gwas_cs_2612"].to_numpy().astype(np.float32), nan=0.0) > 0.0

            gn_cols = ["lof.oe", "lof.pLI", "lof.pNull", "lof.pRec", "lof.oe_ci.upper", "lof.z_score", "mis.oe", "mis.oe_ci.upper", "mis.z_score"]
            gn_mat = np.column_stack([joined[c].to_numpy().astype(np.float32) for c in gn_cols])
            feat_base_raw = np.column_stack([gn_mat, obs_t_counts.astype(np.float32)])

            eq_agg = eq_f.group_by(["gene_id", "tissue"], maintain_order=True).agg([
                pl.col("beta").mean().alias("mean_beta"),
                pl.col("se").mean().alias("mean_se"),
                pl.col("pip").max().alias("max_pip"),
            ])

            ov = {
                "max_genes": self.max_genes,
                "ot_source_file": ot_source_file,
                "joined": joined,
                "gene_ids": gene_ids,
                "gene_symbols": gene_symbols,
                "gene_to_idx": gene_to_idx,
                "obs_t_counts": obs_t_counts,
                "score_2609": score_2609,
                "score_2612": score_2612,
                "is_new_2612": is_new_2612,
                "has_clinical_2612": has_clinical_2612,
                "has_gwas_cs_2612": has_gwas_cs_2612,
                "feat_base_raw": feat_base_raw,
                "eq_agg": eq_agg,
                "aligned_esm2_by_id": {},
            }

        self.overlay_cache = ov
        self.ot_source_file = ov["ot_source_file"]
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

        pkg = load_primekg_ad_stripped_context(self.primekg_dir, self.gene_symbols) if primekg_cache is None else primekg_cache
        self.primekg_meta = pkg
        if gtex_cache is None:
            gtex_mat, gtex_tissues, t_to_col = load_gtex_v10_matrix(self.gtex_path, self.gene_ids)
        else:
            gtex_mat, gtex_tissues, t_to_col = gtex_cache
        self.gtex_cache = (gtex_mat, gtex_tissues, t_to_col)

        tissue_pca_all, self.tissue_pca_params = fit_tissue_pca_zscore(
            gtex_mat, self.tr_fit, n_components=16, seed=self.seed
        )
        gene_expr_pca8, self.gene_pca8_params = fit_apply_pca_zscore(
            gtex_mat, self.tr_fit, n_components=8, seed=self.seed, center=False
        )

        expr_probs = np.maximum(gtex_mat, 0.0)
        expr_denom = expr_probs.sum(axis=1, keepdims=True)
        expr_w = np.where(expr_denom > 1e-6, expr_probs / np.maximum(expr_denom, 1e-6), 1.0 / len(gtex_tissues))
        gene_t_pca16, self.gene_t_pca16_zscore_params = fit_apply_zscore(
            (expr_w @ tissue_pca_all).astype(np.float32), self.tr_fit
        )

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

        obs_t_set, hid_t_set = set(self.obs_tissues), set(self.heldout_tissues)
        eq_f = eq.filter(pl.col("gene_id").is_in(self.gene_ids))
        self.node_ancestry = np.zeros(self.num_nodes, dtype=np.int64)
        for t in self.heldout_tissues:
            self.node_ancestry[tissue_to_nid[t]] = ANC_SAS

        self.score_2609 = ov["score_2609"].copy()
        self.score_2612 = ov["score_2612"].copy()
        self.is_new_2612 = ov["is_new_2612"].copy()
        # Fixed clinical_2612 (captures clinical_precedence curated + electronic mechanisms!)
        self.has_clinical_2612 = ov["has_clinical_2612"].copy()
        self.has_chembl_2612 = self.has_clinical_2612
        self.has_gwas_cs_2612 = ov["has_gwas_cs_2612"].copy()
        self.true_label, self.thr_2612 = fit_apply_quantile_threshold(self.score_2612, self.tr_fit, 0.65, op=">=")
        self.label_2609, self.thr_2609 = fit_apply_quantile_threshold(self.score_2609, self.tr_fit, 0.65, op=">=")

        feat_base_z, self.feat_base_zscore_params = fit_apply_zscore(ov["feat_base_raw"], self.tr_fit)
        pkg_deg_z, self.pkg_deg_zscore_params = fit_apply_zscore(pkg["pkg_deg_feats"], self.tr_fit)

        core_dim = 10 + 6 + 8 + 16 + self.esm2_pca_dim
        self.core_dim = core_dim
        self.feature_dim = core_dim + 5
        self.node_features = np.zeros((self.num_nodes, self.feature_dim), dtype=np.float32)
        self.node_features[:self.num_genes, :9] = feat_base_z
        self.node_features[:self.num_genes, 9:15] = pkg_deg_z
        self.node_features[:self.num_genes, 15:23] = gene_expr_pca8
        self.node_features[:self.num_genes, 23:39] = gene_t_pca16
        if self.esm2_pca_dim > 0:
            self.node_features[:self.num_genes, 39:core_dim] = esm2_pca

        for t_name in self.all_tissues:
            nid = tissue_to_nid[t_name]
            self.node_features[nid, 23:39] = tissue_pca_all[t_to_col[AD_EQTL_TO_GTEX_V10[t_name]]]
            if "ROSMAP" in t_name:
                self.node_features[nid, 15] = 0.25
            elif "OneK1K" in t_name:
                self.node_features[nid, 15] = -0.25

        for i in range(self.num_nodes):
            self.node_features[i, core_dim + self.node_type[i]] = 1.0
            self.node_features[i, core_dim + 3] = float(self.node_ancestry[i])

        eq_agg = eq_f.group_by(["gene_id", "tissue"]).agg([
            pl.col("beta").mean().alias("mean_beta"),
            pl.col("se").mean().alias("mean_se"),
            pl.col("pip").max().alias("max_pip"),
        ]).sort(["gene_id", "tissue"])

        obs_src, obs_dst, obs_rel, obs_anc, obs_sign, obs_beta = [], [], [], [], [], []
        hid_src, hid_dst, hid_rel, hid_anc, hid_sign, hid_beta = [], [], [], [], [], []
        obs_gene_net: Dict[int, float] = {}
        hid_edge_keys, obs_edge_keys = set(), set()

        for row in eq_agg.iter_rows(named=True):
            gid = gene_to_idx[row["gene_id"]]
            t_name = row["tissue"]
            tid = tissue_to_nid[t_name]
            mb, mse = float(row["mean_beta"]), max(float(row["mean_se"]), 0.05)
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
            obs_rel.append(REL_GENE_CTX)  # Explicitly structural unsigned!
            obs_anc.append(ANC_EUR); obs_sign.append(1.0); obs_beta.append(0.45)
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
                if self.esm2_pca_dim > 0:
                    self.node_features[nid, 40:core_dim] = self.node_features[self.obs_edges_0.dst[m_t], 40:core_dim].mean(axis=0)
        train_mean_16 = self.node_features[self.tr_fit, :16].mean(axis=0)
        for t_name in self.heldout_tissues:
            self.node_features[tissue_to_nid[t_name], :16] = train_mean_16

        obs_deg = np.bincount(self.obs_edges_0.dst, minlength=self.num_nodes).astype(np.float32)
        self.node_features[:, core_dim + 4] = np.log1p(obs_deg) / max(float(np.log1p(obs_deg).max()), 1.0)
        # Raw static count shortcut columns: obs_t_counts (dim 9), node_ancestry (core_dim + 3), obs_deg (core_dim + 4)
        self.summary_mask_feat_cols: Tuple[int, ...] = (9, core_dim + 3, core_dim + 4)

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

        null_ratio = 0.30
        n_null = int(round(len(q_src) * null_ratio / (1.0 - null_ratio)))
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
        self._obs_keys_0 = set(zip(
            self.obs_edges_0.src.tolist(), self.obs_edges_0.dst.tolist(),
            self.obs_edges_0.rel_type.tolist(), self.obs_edges_0.ancestry.tolist(),
        ))
        self._q_keys = list(zip(
            self._q_src.tolist(), self._q_dst.tolist(),
            self._q_rel.tolist(), self._q_anc.tolist(),
        ))
        self._obs_keys_added: set = set()
        self._base_leakage_checked = False
        self.assert_no_leakage(full_check=True)

    def reset_closed_loop(self) -> None:
        self.obs_edges = self.obs_edges_0.subset(np.arange(len(self.obs_edges_0)))
        self._queried_mask = np.zeros(len(self._q_src), dtype=bool)
        self._obs_keys_added.clear()
        self.round_idx = 0
        self.assert_no_leakage()

    def assert_no_leakage(self, full_check: bool = False) -> None:
        if full_check:
            obs_keys = set(zip(
                self.obs_edges.src.tolist(), self.obs_edges.dst.tolist(),
                self.obs_edges.rel_type.tolist(), self.obs_edges.ancestry.tolist(),
            ))
            for i in np.where(~self._queried_mask)[0]:
                key = self._q_keys[int(i)]
                assert key not in obs_keys, f"LEAKAGE DETECTED in AD v4: {key}"
            if (not self._obs_keys_added) and (not np.any(self._queried_mask)):
                self._base_leakage_checked = True
            return

        if not self._base_leakage_checked:
            obs_keys = self._obs_keys_0 if not self._obs_keys_added else (self._obs_keys_0 | self._obs_keys_added)
            for i in np.where(~self._queried_mask)[0]:
                key = self._q_keys[int(i)]
                assert key not in obs_keys, f"LEAKAGE DETECTED in AD v4: {key}"
            if (not self._obs_keys_added) and (not np.any(self._queried_mask)):
                self._base_leakage_checked = True
            return

        if self._obs_keys_added:
            for i in np.where(~self._queried_mask)[0]:
                key = self._q_keys[int(i)]
                assert key not in self._obs_keys_added, f"LEAKAGE DETECTED in AD v4: {key}"

    def get_unmeasured_queries(self) -> QueryPoolMetadata:
        idx = np.where(~self._queried_mask)[0]
        return QueryPoolMetadata(
            query_id=idx.astype(np.int64),
            src=self._q_src[idx].copy(), dst=self._q_dst[idx].copy(),
            rel_type=self._q_rel[idx].copy(), ancestry=self._q_anc[idx].copy(),
            prior_strength=self._q_prior[idx].copy(),
        )

    def get_full_reference_edges(self) -> EdgeArray:
        return self.obs_edges_0.concat(self.full_cand_hidden_edges)

    def query(self, query_ids: np.ndarray) -> Tuple[EdgeArray, dict]:
        query_ids = np.asarray(query_ids, dtype=np.int64)
        assert len(np.unique(query_ids)) == len(query_ids)
        assert not np.any(self._queried_mask[query_ids])
        self._queried_mask[query_ids] = True
        outs, betas, wits = self._oracle_outcome[query_ids], self._oracle_beta[query_ids], self._oracle_is_witness[query_ids]
        nn = outs != 0
        new_edges = EdgeArray(
            src=self._q_src[query_ids[nn]].copy(), dst=self._q_dst[query_ids[nn]].copy(),
            rel_type=self._q_rel[query_ids[nn]].copy(), ancestry=self._q_anc[query_ids[nn]].copy(),
            sign=outs[nn].astype(np.float32), beta=betas[nn].astype(np.float32),
        )
        self.obs_edges = self.obs_edges.concat(new_edges)
        if len(new_edges) > 0:
            self._obs_keys_added.update(zip(
                new_edges.src.tolist(), new_edges.dst.tolist(),
                new_edges.rel_type.tolist(), new_edges.ancestry.tolist(),
            ))
        self.round_idx += 1
        return new_edges, {
            "num_queried": int(len(query_ids)),
            "num_revealed_non_null": int(nn.sum()),
            "num_null": int((~nn).sum()),
            "num_flip_witnesses": int(wits.sum()),
            "outcomes": outs.copy(), "betas": betas.copy(), "is_witness": wits.copy(),
            "dst_genes": self._q_dst[query_ids].copy(),
        }

    def summary(self) -> Dict[str, object]:
        return {
            "seed": self.seed, "num_nodes": self.num_nodes, "num_genes": self.num_genes,
            "esm2_pca_dim": self.esm2_pca_dim, "esm2_coverage": self.esm2_coverage,
            "num_obs_edges_0": len(self.obs_edges_0), "num_oracle_pool_0": int(len(self._q_src)),
            "num_flip_witnesses": int(self._oracle_is_witness.sum()),
            "num_clinical_2612": int(self.has_clinical_2612.sum()),
        }
