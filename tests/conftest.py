"""Shared lightweight synthetic fixtures for CEFW-Act split-integrity and leakage tests."""

from __future__ import annotations

import gzip
from pathlib import Path
from typing import Dict, List

import numpy as np
import polars as pl
import pytest

from cefw_act.data.proxy_replay import HELDOUT_TISSUES_DEFAULT, OBS_TISSUES_DEFAULT
from cefw_act.data.proxy_replay_ad import AD_EQTL_TO_GTEX_V10, AD_HELDOUT_TISSUES, AD_OBS_TISSUES
from cefw_act.data.proxy_replay_v3 import EQTL_TO_GTEX_V10
from cefw_act.data.synthetic_oracle import SyntheticConflictOracle


def _make_gene_table(n_genes: int = 80) -> List[str]:
    return [f"ENSG{10000000000 + i:011d}" for i in range(n_genes)]


def write_synthetic_t2d_bundle(
    root: Path,
    *,
    n_genes: int = 80,
    inject_ot_dup: bool = False,
    inject_pan_dup: bool = False,
    seed: int = 123,
) -> Dict[str, Path]:
    """Create minimal self-contained T2D parquet, PrimeKG, and GTEx v10 fixtures."""
    rng = np.random.default_rng(seed)
    overlay_dir = root / "t2d_overlays"
    primekg_dir = root / "primekg_t2d"
    overlay_dir.mkdir(parents=True, exist_ok=True)
    primekg_dir.mkdir(parents=True, exist_ok=True)

    gene_ids = _make_gene_table(n_genes)
    symbols = [f"GENE{i}" for i in range(n_genes)]

    # Open Targets 26.09 -> 26.12
    score_2609 = rng.uniform(0.0, 0.8, size=n_genes).astype(np.float32)
    score_2609[:10] = 0.0
    score_2612 = np.clip(score_2609 + rng.uniform(-0.05, 0.25, size=n_genes), 0.0, 1.0).astype(np.float32)
    ot_df = pl.DataFrame({
        "targetId": gene_ids,
        "symbol": symbols,
        "score_2609": score_2609,
        "score_2612": score_2612,
        "delta": (score_2612 - score_2609).astype(np.float32),
        "gwas_cs_2612": rng.uniform(0.0, 1.0, size=n_genes).astype(np.float32),
        "chembl_2612": (rng.random(n_genes) < 0.25).astype(np.float32),
        "clinical_2612": (rng.random(n_genes) < 0.30).astype(np.float32),
        "genetic_2612": rng.uniform(0.0, 1.0, size=n_genes).astype(np.float32),
    })
    if inject_ot_dup:
        dup_row = ot_df.head(3).with_columns((pl.col("score_2612") * 0.5).alias("score_2612"))
        ot_df = pl.concat([dup_row, ot_df])
    ot_df.write_parquet(overlay_dir / "ot_t2d_2609_2612_merged.parquet")

    # eQTL Catalogue r8 edges across all 4 obs + 4 heldout tissues
    eq_rows = []
    all_tissues = OBS_TISSUES_DEFAULT + HELDOUT_TISSUES_DEFAULT
    for i, g in enumerate(gene_ids):
        for t_idx, t_name in enumerate(all_tissues):
            if (i + t_idx) % 2 == 0 or t_idx in (0, 4):
                beta = float(rng.normal(0.0, 0.8))
                if abs(beta) < 0.2:
                    beta = 0.45 if (i + t_idx) % 3 == 0 else -0.45
                eq_rows.append({
                    "gene_id": g,
                    "variant": f"chr1_{1000 + (i % 15) * 100}_A_G",
                    "tissue": t_name,
                    "beta": np.float32(beta),
                    "se": np.float32(0.12),
                    "pip": np.float32(0.65),
                    "pvalue": float(1e-6),
                })
    pl.DataFrame(eq_rows).write_parquet(overlay_dir / "eqtl_r8_highpip_edges.parquet")

    # Pan-UKBB EUR / CSA table (include 2 negative csa_missing_frac outliers to exercise clipping)
    csa_miss = rng.uniform(0.0, 1.0, size=n_genes).astype(np.float32)
    csa_miss[0] = -0.25
    csa_miss[1] = 1.15
    pan_df = pl.DataFrame({
        "gene_id": gene_ids,
        "n_vars_eur": rng.integers(1, 50, size=n_genes).astype(np.float32),
        "csa_missing_frac": csa_miss,
        "max_nlp_eur": rng.uniform(0.0, 10.0, size=n_genes).astype(np.float32),
        "mean_nlp_eur": rng.uniform(0.0, 5.0, size=n_genes).astype(np.float32),
        "n_sig_eur_1e3": rng.integers(0, 10, size=n_genes).astype(np.float32),
        "eur_lead_beta": rng.normal(0.0, 0.5, size=n_genes).astype(np.float32),
        "eur_lead_se": rng.uniform(0.05, 0.3, size=n_genes).astype(np.float32),
        "eur_lead_af_case": rng.uniform(0.01, 0.5, size=n_genes).astype(np.float32),
        "sh_eur_beta": rng.normal(0.0, 0.4, size=n_genes).astype(np.float32),
        "sh_eur_se": rng.uniform(0.05, 0.2, size=n_genes).astype(np.float32),
        "sh_csa_beta": rng.normal(0.0, 0.4, size=n_genes).astype(np.float32),
        "sh_csa_se": rng.uniform(0.05, 0.2, size=n_genes).astype(np.float32),
        "sh_eur_csa_sign_conflict": (rng.random(n_genes) < 0.35).astype(np.int64),
    })
    if inject_pan_dup:
        pan_df = pl.concat([pan_df, pan_df.head(2)])
    pan_df.write_parquet(overlay_dir / "pan_ukbb_t2d_gene_eur_csa.parquet")

    # gnomAD v4.1 constraint table
    gn_df = pl.DataFrame({
        "gene_id": gene_ids,
        "gene": symbols,
        "lof.oe": rng.uniform(0.1, 1.2, size=n_genes).astype(np.float32),
        "lof.pLI": rng.uniform(0.0, 1.0, size=n_genes).astype(np.float32),
        "lof.pNull": rng.uniform(0.0, 1.0, size=n_genes).astype(np.float32),
        "lof.pRec": rng.uniform(0.0, 1.0, size=n_genes).astype(np.float32),
        "lof.oe_ci.upper": rng.uniform(0.2, 1.5, size=n_genes).astype(np.float32),
        "lof.z_score": rng.normal(0.0, 2.0, size=n_genes).astype(np.float32),
        "mis.oe": rng.uniform(0.3, 1.2, size=n_genes).astype(np.float32),
        "mis.oe_ci.upper": rng.uniform(0.4, 1.4, size=n_genes).astype(np.float32),
        "mis.z_score": rng.normal(0.0, 2.0, size=n_genes).astype(np.float32),
    })
    gn_path = overlay_dir / "gnomad_v41_primekg_genes.parquet"
    gn_df.write_parquet(gn_path)

    # PrimeKG minimal nodes.csv + edges.csv (includes direct T2D + AD disease nodes to verify stripping)
    nodes_rows = []
    for i, sym in enumerate(symbols):
        nodes_rows.append({"node_index": str(i), "node_type": "gene/protein", "node_name": sym})
    t2d_nid = str(n_genes)
    ad_nid = str(n_genes + 1)
    nodes_rows.append({"node_index": t2d_nid, "node_type": "disease", "node_name": "type 2 diabetes mellitus"})
    nodes_rows.append({"node_index": ad_nid, "node_type": "disease", "node_name": "Alzheimer disease"})
    ctx_ids = []
    for c in range(6):
        cid = str(n_genes + 2 + c)
        ctx_ids.append(cid)
        nodes_rows.append({"node_index": cid, "node_type": "pathway", "node_name": f"Metabolic_Pathway_{c}"})
    pl.DataFrame(nodes_rows).write_csv(primekg_dir / "nodes.csv")

    edge_rows = []
    # Direct T2D and AD edges (must be stripped by loaders!)
    for i in range(10):
        edge_rows.append({"relation": "disease_protein", "display_relation": "associated with", "x_index": t2d_nid, "y_index": str(i)})
        edge_rows.append({"relation": "disease_protein", "display_relation": "associated with", "x_index": ad_nid, "y_index": str(i)})
    # PPI edges
    for i in range(n_genes - 1):
        edge_rows.append({"relation": "protein_protein", "display_relation": "ppi", "x_index": str(i), "y_index": str(i + 1)})
    # Non-target pathway context edges (degree >= 4)
    for c_i, cid in enumerate(ctx_ids):
        for g_i in range(c_i * 6, min(c_i * 6 + 10, n_genes)):
            edge_rows.append({"relation": "pathway_protein", "display_relation": "interacts with", "x_index": cid, "y_index": str(g_i)})
    pl.DataFrame(edge_rows).write_csv(primekg_dir / "edges.csv")

    # GTEx v10 median TPM .gct.gz with 20 tissues (covers all T2D + AD mapped tissues)
    required_gtex_tissues = sorted(set(EQTL_TO_GTEX_V10.values()) | set(AD_EQTL_TO_GTEX_V10.values()))
    extra_tissues = [f"Synthetic_Tissue_{k}" for k in range(20 - len(required_gtex_tissues))]
    gtex_tissues = required_gtex_tissues + extra_tissues
    gtex_path = root / "gtex_v10_synthetic.gct.gz"
    expr = rng.exponential(scale=8.0, size=(n_genes, len(gtex_tissues))).astype(np.float32)
    with gzip.open(gtex_path, "wt") as f:
        f.write("#1.2\n")
        f.write(f"{n_genes}\t{len(gtex_tissues)}\n")
        f.write("Name\tDescription\t" + "\t".join(gtex_tissues) + "\n")
        for i, g in enumerate(gene_ids):
            vals = "\t".join(f"{v:.4f}" for v in expr[i])
            f.write(f"{g}.1\t{symbols[i]}\t{vals}\n")

    return {
        "overlay_dir": overlay_dir,
        "primekg_dir": primekg_dir,
        "gtex_path": gtex_path,
        "gnomad_path": gn_path,
    }


def write_synthetic_ad_bundle(
    root: Path,
    *,
    n_genes: int = 80,
    inject_ot_dup: bool = False,
    seed: int = 456,
) -> Dict[str, Path]:
    """Create minimal self-contained AD parquet, PrimeKG, gnomAD, and GTEx fixtures."""
    base = write_synthetic_t2d_bundle(root, n_genes=n_genes, seed=seed)
    rng = np.random.default_rng(seed + 1)
    ad_dir = root / "ad_overlays"
    ad_dir.mkdir(parents=True, exist_ok=True)

    gene_ids = _make_gene_table(n_genes)
    symbols = [f"GENE{i}" for i in range(n_genes)]

    score_2609 = rng.uniform(0.0, 0.8, size=n_genes).astype(np.float32)
    score_2609[:10] = 0.0
    score_2612 = np.clip(score_2609 + rng.uniform(-0.05, 0.25, size=n_genes), 0.0, 1.0).astype(np.float32)
    ot_ad = pl.DataFrame({
        "targetId": gene_ids,
        "symbol": symbols,
        "score_2609": score_2609,
        "score_2612": score_2612,
        "delta": (score_2612 - score_2609).astype(np.float32),
        "gwas_cs_2612": rng.uniform(0.0, 1.0, size=n_genes).astype(np.float32),
        "chembl_2612": (rng.random(n_genes) < 0.25).astype(np.float32),
        "clinical_2612": (rng.random(n_genes) < 0.30).astype(np.float32),
        "genetic_2612": rng.uniform(0.0, 1.0, size=n_genes).astype(np.float32),
    })
    if inject_ot_dup:
        dup_row = ot_ad.head(3).with_columns((pl.col("score_2612") * 0.5).alias("score_2612"))
        ot_ad = pl.concat([dup_row, ot_ad])
    ot_ad.write_parquet(ad_dir / "ot_ad_2609_2612_merged.parquet")
    ot_ad.write_parquet(ad_dir / "ot_ad_2609_2612_v4.parquet")

    eq_rows = []
    all_tissues = AD_OBS_TISSUES + AD_HELDOUT_TISSUES
    for i, g in enumerate(gene_ids):
        for t_idx, t_name in enumerate(all_tissues):
            if (i + t_idx) % 2 == 0 or t_idx in (0, 4):
                beta = float(rng.normal(0.0, 0.8))
                if abs(beta) < 0.2:
                    beta = 0.45 if (i + t_idx) % 3 == 0 else -0.45
                eq_rows.append({
                    "gene_id": g,
                    "variant": f"chr2_{1000 + (i % 15) * 100}_C_T",
                    "tissue": t_name,
                    "beta": np.float32(beta),
                    "se": np.float32(0.12),
                    "pip": np.float32(0.65),
                    "pvalue": float(1e-6),
                })
    pl.DataFrame(eq_rows).write_parquet(ad_dir / "eqtl_ad_highpip_edges.parquet")

    return {
        "ad_overlay_dir": ad_dir,
        "gnomad_path": base["gnomad_path"],
        "primekg_dir": base["primekg_dir"],
        "gtex_path": base["gtex_path"],
    }


@pytest.fixture
def small_synthetic_oracle() -> SyntheticConflictOracle:
    cfg = {
        "num_genes": 120,
        "num_tissues": 40,
        "num_diseases": 30,
        "num_full_edges": 1200,
        "feature_dim": 20,
        "num_train_genes": 60,
        "num_cal_genes": 30,
        "num_candidates": 30,
        "conflict_candidate_frac": 0.30,
        "null_pool_ratio": 0.35,
    }
    return SyntheticConflictOracle(cfg, seed=42)


@pytest.fixture
def synthetic_t2d_bundle(tmp_path: Path) -> Dict[str, Path]:
    return write_synthetic_t2d_bundle(tmp_path, n_genes=80, seed=123)


@pytest.fixture
def synthetic_ad_bundle(tmp_path: Path) -> Dict[str, Path]:
    return write_synthetic_ad_bundle(tmp_path, n_genes=80, seed=456)
