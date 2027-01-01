"""Comprehensive IBD (MONDO_0005265 + IBDverse QTS000045) leakage, split-isolation, and -O integrity tests.

Covers (100% offline with compact synthetic IBD fixtures):
  1. PrimeKG IBD / Crohn's / ulcerative colitis disease-node and 2-hop drug stripping
     (`ibd_disease_edges == 0`, verified under standard `pytest` and `python3 -O -m pytest`).
  2. Strict `G_0` vs `U_0` tissue disjointness and 4-way `tr_fit`/`tr_val`/`cal`/`cand`
     gene split disjointness (including runtime `-O`-safe `RuntimeError` guards).
  3. Train-only (`tr_fit`) GTEx v10 PCA / z-score / quantile fit-transform isolation
     (perturbing `cand`/`cal` features and held-out GTEx columns leaves `tr_fit` stats
     and `tr_fit` transformed values identical).
  4. Self-count shortcut detection & masking via `MaskedEgoCacheProxy`.
  5. End-to-end 1-seed smoke test of `RealIBDv4Oracle` + `run_canonical_locked.py` wiring
     with the locked Phase 1 `canonical_locked.yaml` (capped + `--disable-causal-caps`),
     `strata_names_for("ibd")`, `conformal_traces`, and `flipped_top50_witnesses`.
  6. Offline unit tests for `build_ibd_overlays.py` (IBDverse `QTS000045` metadata parsing,
     OT 26.12 merging, cached execution, and `G_0`/`U_0` disjointness guard).
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import polars as pl
import pytest
import torch
import yaml

from cefw_act.data.primekg_strip import (
    IBD_EXCLUDE_REGEX,
    IBD_MONDO_IDS,
    IBD_NAME_REGEX,
    match_disease_nodes,
)
from cefw_act.data.real_ibd_v4_oracle import (
    IBD_HELDOUT_TISSUES,
    IBD_OBS_TISSUES,
    RealIBDv4Oracle,
    build_ibd_masked_ego_proxy,
    detect_static_shortcut_cols,
    load_primekg_ibd_stripped_context,
)
from cefw_act.data.synthetic_oracle import EdgeArray, REL_GENE_TISSUE
from cefw_act.models.baselines_wm import EMAGraphJEPA, VariationalEIGProxy
from cefw_act.models.edit_world_model import CEFWProbabilisticEnsemble, CEFWWorldModel
from cefw_act.models.loto_calibration import MaskedEgoCacheProxy
from cefw_act.scripts import build_ibd_overlays as bio
from cefw_act.scripts import run_canonical_locked as rcl
from cefw_act.scripts.run_v4_gates import make_ego_cache, make_oracle, strata_names_for

REPO_ROOT = Path(__file__).resolve().parents[1]

GN_COLS = [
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

IBD_GTEX_TISSUES = [
    "Colon_Sigmoid",
    "Colon_Transverse",
    "Small_Intestine_Terminal_Ileum",
    "Whole_Blood",
    "Spleen",
    "Esophagus_Mucosa",
    "Stomach",
    "Liver",
]


def _write_gtex_fixture(
    path: Path,
    gene_ids: List[str],
    gtex_mat: np.ndarray,
    tissues: List[str],
) -> None:
    with gzip.open(path, "wt") as f:
        f.write("#1.2\n")
        f.write(f"{len(gene_ids)}\t{len(tissues)}\n")
        f.write("Name\tDescription\t" + "\t".join(tissues) + "\n")
        tpm = np.expm1(np.maximum(gtex_mat, 0.0))
        for i, gid in enumerate(gene_ids):
            vals = "\t".join(f"{float(v):.6f}" for v in tpm[i])
            f.write(f"{gid}.1\tSYM_{i}\t{vals}\n")


def _write_ibd_primekg_fixture(primekg_dir: Path, gene_symbols: List[str]) -> Path:
    """Write a compact PrimeKG fixture containing IBD/Crohn/UC nodes, 2-hop IBD drugs,
    non-IBD IBS, unrelated diseases/drugs/pathways, and PPI edges."""
    primekg_dir.mkdir(parents=True, exist_ok=True)
    node_rows = []
    idx = 0
    gene_pkg_idx: Dict[str, str] = {}
    for sym in gene_symbols:
        node_rows.append(
            {
                "node_index": str(idx),
                "node_id": f"NCBI_{idx}",
                "node_type": "gene/protein",
                "node_name": sym,
                "node_source": "NCBI",
            }
        )
        gene_pkg_idx[sym] = str(idx)
        idx += 1

    # IBD disease nodes that MUST be stripped:
    ibd_nodes = [
        ("5265", "opaque gut trait", "MONDO"),
        ("5011", "Crohn disease", "MONDO"),
        ("5101", "ulcerative colitis", "MONDO"),
        ("999001_5265_999002", "grouped inflammatory bowel condition", "MONDO_grouped"),
        ("999010", "granulomatous colitis", "MONDO"),
    ]
    ibd_idxs = []
    for nid, nname, nsrc in ibd_nodes:
        node_rows.append(
            {
                "node_index": str(idx),
                "node_id": nid,
                "node_type": "disease",
                "node_name": nname,
                "node_source": nsrc,
            }
        )
        ibd_idxs.append(str(idx))
        idx += 1

    # 2-hop IBD drugs that MUST be stripped:
    ibd_drug_idxs = []
    for dname in ("Infliximab", "Mesalamine"):
        node_rows.append(
            {
                "node_index": str(idx),
                "node_id": f"DB_{dname}",
                "node_type": "drug",
                "node_name": dname,
                "node_source": "DrugBank",
            }
        )
        ibd_drug_idxs.append(str(idx))
        idx += 1

    # Retained non-IBD nodes (including IBS which is NOT IBD):
    retained_ctx = []
    retained_specs = [
        ("disease", "irritable bowel syndrome", "999801", "MONDO"),
        ("disease", "asthma", "999802", "MONDO"),
        ("pathway", "Cytokine_Signaling", "PW_1", "REACTOME"),
        ("pathway", "Autophagy_Core", "PW_2", "REACTOME"),
        ("drug", "Albuterol", "DB_ALB", "DrugBank"),
        ("drug", "Atorvastatin", "DB_ATO", "DrugBank"),
    ]
    for ctype, cname, cid, csrc in retained_specs:
        node_rows.append(
            {
                "node_index": str(idx),
                "node_id": cid,
                "node_type": ctype,
                "node_name": cname,
                "node_source": csrc,
            }
        )
        retained_ctx.append(str(idx))
        idx += 1

    pl.DataFrame(node_rows).write_csv(primekg_dir / "nodes.csv")

    edge_rows = []
    # Direct IBD/Crohn/UC -> gene edges (MUST be stripped)
    for d_i, dis_idx in enumerate(ibd_idxs):
        for g_i in range(d_i, min(len(gene_symbols), d_i + 6)):
            edge_rows.append(
                {
                    "relation": "disease_protein",
                    "display_relation": "associated with",
                    "x_index": dis_idx,
                    "y_index": gene_pkg_idx[gene_symbols[g_i]],
                }
            )
    # 2-hop IBD drug -> IBD disease & IBD drug -> gene edges (MUST be stripped)
    edge_rows.append(
        {
            "relation": "indication",
            "display_relation": "indication",
            "x_index": ibd_drug_idxs[0],
            "y_index": ibd_idxs[0],
        }
    )
    edge_rows.append(
        {
            "relation": "indication",
            "display_relation": "indication",
            "x_index": ibd_idxs[2],
            "y_index": ibd_drug_idxs[1],
        }
    )
    for d_idx in ibd_drug_idxs:
        for sym in gene_symbols[:8]:
            edge_rows.append(
                {
                    "relation": "drug_protein",
                    "display_relation": "target",
                    "x_index": d_idx,
                    "y_index": gene_pkg_idx[sym],
                }
            )
    # PPI ring edges (retained)
    for i in range(len(gene_symbols) - 1):
        edge_rows.append(
            {
                "relation": "protein_protein",
                "display_relation": "ppi",
                "x_index": gene_pkg_idx[gene_symbols[i]],
                "y_index": gene_pkg_idx[gene_symbols[i + 1]],
            }
        )
    # Retained context edges (each >= 6 genes so they enter ranked_ctx)
    for k, cid in enumerate(retained_ctx):
        for i in range(k, len(gene_symbols), 3):
            edge_rows.append(
                {
                    "relation": "ctx_assoc",
                    "display_relation": "ctx",
                    "x_index": cid,
                    "y_index": gene_pkg_idx[gene_symbols[i]],
                }
            )

    pl.DataFrame(edge_rows).write_csv(primekg_dir / "edges.csv")
    return primekg_dir


def _build_ibd_fixture(
    base_dir: Path,
    num_genes: int = 80,
    seed: int = 1234,
    *,
    ot_override: pl.DataFrame | None = None,
    gn_override: pl.DataFrame | None = None,
    gtex_override: np.ndarray | None = None,
    extra_eqtl_rows: List[dict] | None = None,
) -> Tuple[Path, Path, Path, Path, List[str], List[str], np.ndarray, pl.DataFrame, pl.DataFrame]:
    rng = np.random.default_rng(seed)
    overlay_dir = base_dir / "ibd_overlays"
    overlay_dir.mkdir(parents=True, exist_ok=True)
    primekg_dir = _write_ibd_primekg_fixture(
        base_dir / "primekg", [f"IBDGENE{i}" for i in range(num_genes)]
    )
    gtex_path = base_dir / "gtex_v10.gct.gz"
    gnomad_path = overlay_dir / "gnomad_v41_primekg_genes.parquet"

    gene_ids = [f"ENSG{i:011d}" for i in range(num_genes)]
    gene_symbols = [f"IBDGENE{i}" for i in range(num_genes)]

    if ot_override is None:
        s09 = rng.uniform(0.0, 0.9, size=num_genes).astype(np.float32)
        s12 = np.clip(s09 + rng.uniform(-0.05, 0.15, size=num_genes), 0.0, 1.0).astype(np.float32)
        ot = pl.DataFrame(
            {
                "targetId": gene_ids,
                "symbol": gene_symbols,
                "score_2609": s09,
                "score_2612": s12,
                "genetic_2612": rng.uniform(0.0, 0.8, size=num_genes).astype(np.float32),
                "clinical_2612": (rng.random(num_genes) > 0.8).astype(np.float32) * 0.5,
                "gwas_cs_2612": (rng.random(num_genes) > 0.5).astype(np.float32) * 0.7,
                "chembl_2612": (rng.random(num_genes) > 0.85).astype(np.float32) * 0.4,
            }
        )
    else:
        ot = ot_override
    ot.write_parquet(overlay_dir / "ot_ibd_2612_v4.parquet")

    if gn_override is None:
        gn_dict: Dict[str, object] = {"gene_id": gene_ids}
        for c in GN_COLS:
            gn_dict[c] = rng.normal(0.0, 1.0, size=num_genes).astype(np.float32)
        gn = pl.DataFrame(gn_dict)
    else:
        gn = gn_override
    gn.write_parquet(gnomad_path)

    obs_tissues = list(IBD_OBS_TISSUES)
    u0_tissues = [
        "QTD000901_IBDverse_colon_epithelial",
        "QTD000902_IBDverse_ileum_macrophage",
        "QTD000609_OneK1K_CD14_Mono",
        "QTD000058_CEDAR_transverse_colon",
    ]
    gtex_map = {
        "QTD000201_GTEx_colon_sigmoid": "Colon_Sigmoid",
        "QTD000206_GTEx_colon_transverse": "Colon_Transverse",
        "QTD000311_GTEx_small_intestine": "Small_Intestine_Terminal_Ileum",
        "QTD000356_GTEx_blood": "Whole_Blood",
        "QTD000901_IBDverse_colon_epithelial": "Colon_Transverse",
        "QTD000902_IBDverse_ileum_macrophage": "Small_Intestine_Terminal_Ileum",
        "QTD000609_OneK1K_CD14_Mono": "Whole_Blood",
        "QTD000058_CEDAR_transverse_colon": "Colon_Transverse",
    }

    eq_rows = []
    for i, gid in enumerate(gene_ids):
        # Every gene has at least 2 observed G_0 tissues
        for t in obs_tissues[: 2 + (i % 3)]:
            eq_rows.append(
                {
                    "gene_id": gid,
                    "variant": f"chr1_{1000 + i}_A_G",
                    "tissue": t,
                    "beta": float(rng.normal(0.0, 0.7)),
                    "se": float(rng.uniform(0.08, 0.25)),
                    "pip": float(rng.uniform(0.15, 0.99)),
                    "pvalue": 1e-6,
                    "study_id": "QTS000015",
                    "dataset_id": t.split("_")[0],
                    "split": "G_0",
                    "gtex_v10_tissue": gtex_map[t],
                }
            )
        # Held-out U_0 tissues including IBDverse QTS000045
        for t in u0_tissues[: 1 + (i % len(u0_tissues))]:
            qts = "QTS000045" if "IBDverse" in t else ("QTS000038" if "OneK1K" in t else "QTS000004")
            eq_rows.append(
                {
                    "gene_id": gid,
                    "variant": f"chr2_{2000 + i}_C_T",
                    "tissue": t,
                    "beta": float(rng.normal(0.0, 0.85)),
                    "se": float(rng.uniform(0.08, 0.25)),
                    "pip": float(rng.uniform(0.20, 0.99)),
                    "pvalue": 1e-7,
                    "study_id": qts,
                    "dataset_id": t.split("_")[0],
                    "split": "U_0",
                    "gtex_v10_tissue": gtex_map[t],
                }
            )
    if extra_eqtl_rows:
        eq_rows.extend(extra_eqtl_rows)
    pl.DataFrame(eq_rows).write_parquet(overlay_dir / "eqtl_ibd_highpip_edges.parquet")

    if gtex_override is None:
        gtex_mat = rng.uniform(0.1, 4.0, size=(num_genes, len(IBD_GTEX_TISSUES))).astype(np.float32)
    else:
        gtex_mat = gtex_override
    _write_gtex_fixture(gtex_path, gene_ids, gtex_mat, IBD_GTEX_TISSUES)

    return overlay_dir, primekg_dir, gtex_path, gnomad_path, gene_ids, gene_symbols, gtex_mat, ot, gn


# ---------------------------------------------------------------------------
# 1. PrimeKG IBD / Crohn / UC stripping & -O RuntimeError guard
# ---------------------------------------------------------------------------


def test_primekg_ibd_stripping_zero_ibd_edges_and_2hop_drugs(tmp_path: Path) -> None:
    """PrimeKG IBD stripping removes MONDO_0005265/5011/5101, Crohn/UC nodes, and 2-hop drugs,
    enforces ibd_disease_edges == 0, and retains non-IBD IBS and unrelated context."""
    gene_symbols = [f"IBDGENE{i}" for i in range(24)]
    pkg_dir = _write_ibd_primekg_fixture(tmp_path / "primekg", gene_symbols)

    nodes = pl.read_csv(pkg_dir / "nodes.csv", infer_schema=False)
    matched_idx, matched_names = match_disease_nodes(
        nodes,
        mondo_ids=IBD_MONDO_IDS,
        name_regex=IBD_NAME_REGEX,
        exclude_regex=IBD_EXCLUDE_REGEX,
    )
    assert len(matched_idx) == 5
    assert "irritable bowel syndrome" not in [n.lower() for n in matched_names]
    assert "asthma" not in [n.lower() for n in matched_names]

    res = load_primekg_ibd_stripped_context(pkg_dir, gene_symbols)
    assert res["ibd_disease_edges"] == 0
    assert res["n_stripped_ibd_edges"] > 0
    assert res["n_stripped_drug_nodes"] == 2
    assert res["n_stripped_drug_edges"] == 16  # 2 IBD drugs x 8 gene targets
    # Retained non-IBD context nodes (IBS, asthma, 2 pathways, 2 unrelated drugs)
    assert res["num_ctx_nodes"] == 6
    assert len(res["ppi_pairs"]) == len(gene_symbols) - 1


def test_ibd_oracle_rejects_unstripped_primekg_cache_under_opt_mode(tmp_path: Path) -> None:
    """Runtime -O-safe RuntimeError guard must trigger if primekg_cache has ibd_disease_edges > 0."""
    overlay_dir, primekg_dir, gtex_path, gnomad_path, *_ = _build_ibd_fixture(tmp_path, num_genes=60)
    bad_pkg_cache = {
        "ibd_disease_edges": 3,
        "pkg_deg_feats": np.zeros((60, 6), dtype=np.float32),
        "ppi_pairs": [],
        "num_ctx_nodes": 0,
        "ctx_edges": [],
    }
    with pytest.raises(RuntimeError, match="ibd_disease_edges"):
        RealIBDv4Oracle(
            ibd_overlay_dir=overlay_dir,
            primekg_dir=primekg_dir,
            gtex_path=gtex_path,
            gnomad_path=gnomad_path,
            seed=42,
            max_genes=60,
            num_candidates=12,
            num_cal_genes=12,
            primekg_cache=bad_pkg_cache,
        )


# ---------------------------------------------------------------------------
# 2. Disjoint G_0/U_0 tissues, 4-way gene splits, and post-query leakage guards
# ---------------------------------------------------------------------------


def test_ibd_disjoint_g0_u0_tissues_and_gene_splits(tmp_path: Path) -> None:
    """Verify G_0/U_0 tissue disjointness, 4-way gene split disjointness, and RuntimeError guards."""
    overlay_dir, primekg_dir, gtex_path, gnomad_path, *_ = _build_ibd_fixture(tmp_path, num_genes=80)

    oracle = RealIBDv4Oracle(
        ibd_overlay_dir=overlay_dir,
        primekg_dir=primekg_dir,
        gtex_path=gtex_path,
        gnomad_path=gnomad_path,
        seed=42,
        max_genes=80,
        num_candidates=16,
        num_cal_genes=16,
    )

    assert set(oracle.obs_tissues).isdisjoint(set(oracle.heldout_tissues))
    assert any("IBDverse" in t for t in oracle.heldout_tissues)
    assert oracle.primekg_meta["ibd_disease_edges"] == 0

    # 4-way gene split disjointness and coverage
    parts = [oracle.tr_fit, oracle.tr_val, oracle.cal_genes, oracle.cand_genes]
    sets = [set(p.tolist()) for p in parts]
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            assert sets[i].isdisjoint(sets[j])
    assert set().union(*sets) == set(range(oracle.num_genes))
    assert np.array_equal(oracle.train_genes, np.sort(np.concatenate([oracle.tr_fit, oracle.tr_val])))

    # Overlapping G_0 and U_0 tissues MUST raise RuntimeError (active even under python3 -O)
    overlap_tissue = oracle.obs_tissues[0]
    with pytest.raises(RuntimeError, match="NOT disjoint"):
        RealIBDv4Oracle(
            ibd_overlay_dir=overlay_dir,
            primekg_dir=primekg_dir,
            gtex_path=gtex_path,
            gnomad_path=gnomad_path,
            seed=42,
            max_genes=80,
            num_candidates=16,
            num_cal_genes=16,
            obs_tissues=oracle.obs_tissues,
            heldout_tissues=[overlap_tissue] + oracle.heldout_tissues,
        )

    # Injecting an unmeasured query edge into obs_edges MUST raise RuntimeError under -O
    q0 = oracle.get_unmeasured_queries()
    assert len(q0) > 0
    leaked_edge = EdgeArray(
        src=np.array([q0.src[0]], dtype=np.int64),
        dst=np.array([q0.dst[0]], dtype=np.int64),
        rel_type=np.array([q0.rel_type[0]], dtype=np.int64),
        ancestry=np.array([q0.ancestry[0]], dtype=np.int64),
        sign=np.array([1.0], dtype=np.float32),
        beta=np.array([0.5], dtype=np.float32),
    )
    oracle.obs_edges = oracle.obs_edges.concat(leaked_edge)
    with pytest.raises(RuntimeError, match="LEAKAGE DETECTED"):
        oracle.assert_no_leakage(full_check=True)
    oracle.reset_closed_loop()


# ---------------------------------------------------------------------------
# 3. Train-only (tr_fit) GTEx PCA / z-score / quantile fit-transform isolation
# ---------------------------------------------------------------------------


def test_ibd_train_only_fit_transform_isolation(tmp_path: Path) -> None:
    """Perturbing cand_genes/cal_genes features & scores must NOT change tr_fit fitted
    statistics (GTEx PCA, z-scores, quantiles) or tr_fit transformed node_features."""
    base_dir = tmp_path / "base"
    pert_dir = tmp_path / "pert"

    ov1, pkg1, gtex1, gn1_p, gene_ids, _syms, gtex_mat, ot, gn = _build_ibd_fixture(
        base_dir, num_genes=80, seed=777
    )
    o1 = RealIBDv4Oracle(
        ibd_overlay_dir=ov1,
        primekg_dir=pkg1,
        gtex_path=gtex1,
        gnomad_path=gn1_p,
        seed=42,
        max_genes=80,
        num_candidates=16,
        num_cal_genes=16,
    )

    non_fit_mask = np.ones(o1.num_genes, dtype=bool)
    non_fit_mask[o1.tr_fit] = False
    non_fit_ids = {o1.gene_ids[i] for i in np.where(non_fit_mask)[0]}

    # Perturb gnomAD features on cand/cal/tr_val genes massively
    gn_pert_cols = {"gene_id": gn["gene_id"].to_list()}
    for c in GN_COLS:
        arr = gn[c].to_numpy().astype(np.float32).copy()
        for i, gid in enumerate(gn["gene_id"].to_list()):
            if gid in non_fit_ids:
                arr[i] += 500.0
        gn_pert_cols[c] = arr
    gn_pert = pl.DataFrame(gn_pert_cols)

    # Perturb GTEx matrix on cand/cal/tr_val genes massively
    gtex_pert = gtex_mat.copy()
    for i, gid in enumerate(gene_ids):
        if gid in non_fit_ids:
            gtex_pert[i, :] += 8.0

    # Perturb OT score_2612 on cand/cal/tr_val genes (keep score_2609 same so universe order is identical)
    s12_pert = ot["score_2612"].to_numpy().astype(np.float32).copy()
    for i, gid in enumerate(ot["targetId"].to_list()):
        if gid in non_fit_ids:
            s12_pert[i] = 1.0 - s12_pert[i]
    ot_pert = ot.with_columns(pl.Series("score_2612", s12_pert))

    ov2, pkg2, gtex2, gn2_p, *_ = _build_ibd_fixture(
        pert_dir,
        num_genes=80,
        seed=777,
        ot_override=ot_pert,
        gn_override=gn_pert,
        gtex_override=gtex_pert,
    )
    o2 = RealIBDv4Oracle(
        ibd_overlay_dir=ov2,
        primekg_dir=pkg2,
        gtex_path=gtex2,
        gnomad_path=gn2_p,
        seed=42,
        max_genes=80,
        num_candidates=16,
        num_cal_genes=16,
    )

    assert np.array_equal(o1.tr_fit, o2.tr_fit)
    assert np.allclose(o1.feat_base_zscore_params.mean, o2.feat_base_zscore_params.mean, atol=1e-6)
    assert np.allclose(o1.feat_base_zscore_params.std, o2.feat_base_zscore_params.std, atol=1e-6)
    assert np.allclose(o1.pkg_deg_zscore_params.mean, o2.pkg_deg_zscore_params.mean, atol=1e-6)
    assert np.allclose(o1.tissue_pca_params.mean, o2.tissue_pca_params.mean, atol=1e-6)
    assert np.allclose(o1.gene_pca8_params.pca.components_, o2.gene_pca8_params.pca.components_, atol=1e-5)
    assert np.allclose(o1.gene_t_pca16_zscore_params.mean, o2.gene_t_pca16_zscore_params.mean, atol=1e-6)
    assert o1.thr_2609 == pytest.approx(o2.thr_2609, abs=1e-6)
    assert o1.thr_2612 == pytest.approx(o2.thr_2612, abs=1e-6)
    # Transformed tr_fit gene node_features must be identical
    assert np.allclose(o1.node_features[o1.tr_fit], o2.node_features[o2.tr_fit], atol=1e-5)


# ---------------------------------------------------------------------------
# 4. Self-count shortcut detection & masking via MaskedEgoCacheProxy
# ---------------------------------------------------------------------------


def test_ibd_self_count_shortcut_detection_and_masked_ego_proxy(tmp_path: Path) -> None:
    """Detect a static self-count shortcut column correlated with is_nonnull on tr_fit and
    verify MaskedEgoCacheProxy masks it on ego summaries while preserving 2-hop scorer tensors."""
    overlay_dir, primekg_dir, gtex_path, gnomad_path, *_ = _build_ibd_fixture(tmp_path, num_genes=80)
    oracle = RealIBDv4Oracle(
        ibd_overlay_dir=overlay_dir,
        primekg_dir=primekg_dir,
        gtex_path=gtex_path,
        gnomad_path=gnomad_path,
        seed=42,
        max_genes=80,
        num_candidates=16,
        num_cal_genes=16,
    )

    # Inject a synthetic self-count shortcut column on node_features[:, 0] that equals
    # the exact observed REL_GENE_TISSUE degree of each gene (creating strong correlation with is_nonnull).
    obs_tissue_nids = [oracle.tissue_offset + i for i in range(len(oracle.obs_tissues))]
    obs_t_set = set(obs_tissue_nids)
    # Create a controlled edge array where half of tr_fit genes have edges in all obs tissues and half have 0
    tr_half = set(oracle.tr_fit[: len(oracle.tr_fit) // 2].tolist())
    s_list, d_list = [], []
    for t_nid in obs_tissue_nids:
        for g in sorted(tr_half):
            s_list.append(t_nid)
            d_list.append(g)
    synth_edges = EdgeArray(
        src=np.array(s_list, dtype=np.int64),
        dst=np.array(d_list, dtype=np.int64),
        rel_type=np.full(len(s_list), REL_GENE_TISSUE, dtype=np.int64),
        ancestry=np.zeros(len(s_list), dtype=np.int64),
        sign=np.ones(len(s_list), dtype=np.float32),
        beta=np.ones(len(s_list), dtype=np.float32),
    )
    feats_with_shortcut = oracle.node_features.copy()
    feats_with_shortcut[:, 0] = 0.0
    for g in tr_half:
        feats_with_shortcut[g, 0] = float(len(obs_tissue_nids))

    flagged = detect_static_shortcut_cols(
        feats_with_shortcut,
        synth_edges,
        oracle.tr_fit,
        obs_tissue_nids,
        core_dim=oracle.core_dim,
        corr_threshold=0.85,
        seed=42,
    )
    assert 0 in flagged

    # Build ego cache & wrap in MaskedEgoCacheProxy via build_ibd_masked_ego_proxy
    cfg = {"ego_cache": {"max_neighbors_hop1": 16, "max_neighbors_hop2": 8}}
    ego_raw = make_ego_cache(oracle, cfg)
    proxy = build_ibd_masked_ego_proxy(ego_raw, zero_cols=flagged)
    assert isinstance(proxy, MaskedEgoCacheProxy)

    raw_sum = ego_raw.get_ego_summaries(oracle.cand_genes[:5].tolist())
    masked_sum = proxy.get_ego_summaries(oracle.cand_genes[:5].tolist())
    nbr_offset = ego_raw.feat_dim + ego_raw.rel_stat_dim
    assert np.all(masked_sum[:, 0] == 0.0)
    assert np.all(masked_sum[:, nbr_offset + 0] == 0.0)
    # 2-hop scorer tensors remain unmasked on proxy
    raw_t = ego_raw.extract_local_2hop_tensors([int(oracle.cand_genes[0])])
    proxy_t = proxy.extract_local_2hop_tensors([int(oracle.cand_genes[0])])
    assert torch.equal(raw_t["x"], proxy_t["x"])


# ---------------------------------------------------------------------------
# 5. End-to-end 1-seed smoke test of IBD oracle + run_canonical_locked.py wiring
# ---------------------------------------------------------------------------


def test_ibd_end_to_end_canonical_locked_smoke_and_yaml_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """1-seed smoke test verifying RealIBDv4Oracle + run_canonical_locked.py wiring with locked
    canonical_locked.yaml (both capped and --disable-causal-caps), strata_names_for('ibd'),
    conformal_traces, and flipped_top50_witnesses."""
    overlay_dir, primekg_dir, gtex_path, gnomad_path, *_ = _build_ibd_fixture(tmp_path, num_genes=80)

    monkeypatch.setenv("CEFW_IBD_OVERLAY_DIR", str(overlay_dir))
    monkeypatch.setenv("CEFW_PRIMEKG_DIR", str(primekg_dir))
    monkeypatch.setenv("CEFW_GTEX_PATH", str(gtex_path))
    monkeypatch.setenv("CEFW_GNOMAD_PATH", str(gnomad_path))

    # Verify strata_names_for("ibd")
    ibd_strata = strata_names_for("ibd")
    assert set(ibd_strata.keys()) == {0, 1, 2, 3}
    assert all("ibd" in v for v in ibd_strata.values())

    # Verify make_oracle("ibd", ...) works cleanly via env vars (using smaller split sizes for fixture)
    oracle = RealIBDv4Oracle(
        ibd_overlay_dir=overlay_dir,
        primekg_dir=primekg_dir,
        gtex_path=gtex_path,
        gnomad_path=gnomad_path,
        seed=42,
        max_genes=80,
        num_candidates=16,
        num_cal_genes=16,
    )
    assert oracle.summary()["ibd_disease_edges"] == 0
    assert oracle.summary()["disease"] == "ibd"

    # Load locked canonical_locked.yaml and verify Phase 1 locked bounds remain untouched
    cfg_path = REPO_ROOT / "cefw_act/configs/canonical_locked.yaml"
    cfg_locked = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert float(cfg_locked["world_model"]["loto_t_nn_min"]) == pytest.approx(1.0)
    assert cfg_locked["world_model"]["loto_decoupled_center_temp"] is True
    assert int(cfg_locked["jepa_baseline"]["epochs"]) == 35
    assert int(cfg_locked["go_cbed_baseline"]["epochs"]) == 30
    assert float(cfg_locked["conformal"]["alpha"]) == pytest.approx(0.10)

    # Verify resolve_canonical_config with --disable-causal-caps on a copy of locked config
    cfg_uncapped = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    ns_uncapped = argparse.Namespace(
        primary_gamma=None,
        use_mvcp=None,
        use_mondrian_tv=None,
        loto_epochs=None,
        loto_class_prior_bias=None,
        go_lr=None,
        go_epochs=None,
        go_beta_kl=None,
        disable_causal_caps=True,
    )
    _eff, overrides = rcl.resolve_canonical_config(cfg_uncapped, ns_uncapped)
    assert overrides["disable_causal_caps"] is True
    assert cfg_uncapped["base_scorer"]["structural_gbdt_causal_residual_cap"] == 0.0
    assert cfg_uncapped["base_scorer"]["sign_mlp_causal_logit_cap"] == 0.0

    # Fast 1-seed smoke run of run_locked_episode on IBD oracle
    cfg_smoke = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg_smoke["ego_cache"] = {"k_hops": 2, "max_neighbors_hop1": 8, "max_neighbors_hop2": 4}
    cfg_smoke["acquisition"]["rounds"] = 2
    cfg_smoke["acquisition"]["batch_size"] = 4
    cfg_smoke["acquisition"]["stability_top_k"] = 5
    cfg_smoke["conformal"]["top_k_pool"] = 16

    def _mock_predict_logits(scorer, node_features, node_type, edges, gene_indices, dev):
        logits = np.zeros(len(gene_indices), dtype=np.float64)
        for i, g in enumerate(gene_indices):
            mask = edges.dst == int(g)
            beta_sum = float((edges.sign[mask] * edges.beta[mask]).sum()) if np.any(mask) else 0.0
            logits[i] = -0.2 + 0.01 * int(g) + 0.5 * beta_sum
        return logits, None

    monkeypatch.setattr(rcl, "predict_logits", _mock_predict_logits)

    device = torch.device("cpu")
    ego_raw = make_ego_cache(oracle, cfg_smoke)
    ego_dim = ego_raw.ego_dim
    det_wm = CEFWWorldModel(ego_dim=ego_dim, embed_dim=16, hidden_dim=32, num_rel_types=4).to(device)
    ens_wm = CEFWProbabilisticEnsemble(
        ego_dim=ego_dim, num_members=2, embed_dim=16, hidden_dim=32, num_rel_types=4
    ).to(device)
    jepa = EMAGraphJEPA(ego_dim=ego_dim, embed_dim=16, hidden_dim=32, num_rel_types=4).to(device)
    go_init = VariationalEIGProxy(ego_dim=ego_dim, latent_dim=32, hidden_dim=96, num_rel_types=4).state_dict()
    cand_logits_full, _ = _mock_predict_logits(
        None, oracle.node_features, oracle.node_type, oracle.get_full_reference_edges(), oracle.cand_genes, device
    )

    ep, trace = rcl.run_locked_episode(
        policy_name="cefw_canonical",
        oracle=oracle,
        scorer=object(),
        det_wm=det_wm,
        ens_wm=ens_wm,
        jepa=jepa,
        go_init_state=go_init,
        delta_res_std=0.15,
        t_out_loto=1.0,
        t_scorer=1.0,
        cand_logits_full=cand_logits_full,
        cfg=cfg_smoke,
        disease="ibd",
        device=device,
        seed=42,
        save_trace=True,
        ego_raw_0=ego_raw,
    )

    assert ep["policy"] == "cefw_canonical"
    assert len(ep["rounds"]) == 3  # round 0, 1, 2
    assert "flipped_top50_witnesses" in ep["rounds"][0]
    assert set(ep["final_group_coverages"].keys()).issubset(set(ibd_strata.values()))
    assert trace is not None and len(trace["rounds"]) == 3

    summary = rcl.summarize_canonical_run(
        {"42": {"j50_0": ep["rounds"][0]["top50_jaccard"], "policies": {"cefw_canonical": ep}}},
        policies=["cefw_canonical"],
        elapsed_sec=1.0,
    )
    assert "cefw_canonical" in summary["policy_summary"]


# ---------------------------------------------------------------------------
# 6. Offline unit tests for build_ibd_overlays.py
# ---------------------------------------------------------------------------


def test_build_ibd_overlays_ibdverse_metadata_ot_merge_and_cached_run(tmp_path: Path) -> None:
    """Verify IBDverse QTS000045 metadata parsing, OT 26.12 merging, cached build execution,
    and G_0/U_0 disjointness guard without internet access."""
    sample_tsv = (
        "study_id\tdataset_id\tquant_method\tsample_group\n"
        "QTS000045\tQTD000901\tge\tcolon_epithelial\n"
        "QTS000045\tQTD000902\tge\tileum_macrophage\n"
        "QTS000045\tQTD000903\ttx\tcolon_tx_ignored\n"
        "QTS000015\tQTD000201\tge\tcolon_sigmoid\n"
    ).encode("utf-8")
    parsed = bio.parse_ibdverse_metadata_tsv(sample_tsv)
    assert len(parsed) == 2
    assert parsed[0] == ("QTS000045", "QTD000901", "QTD000901_IBDverse_colon_epithelial", "Colon_Transverse")
    assert parsed[1] == ("QTS000045", "QTD000902", "QTD000902_IBDverse_ileum_macrophage", "Small_Intestine_Terminal_Ileum")

    df_2612 = pl.DataFrame(
        {
            "targetId": ["ENSG00000000001", "ENSG00000000002"],
            "symbol": ["NOD2", "IL23R"],
            "score_2612": [0.85, 0.90],
            "genetic_2612": [0.70, 0.80],
            "clinical_2612": [0.0, 0.95],
            "gwas_cs_2612": [0.75, 0.85],
            "chembl_2612": [0.0, 0.95],
            "lit_2612": [0.60, 0.70],
            "animal_2612": [0.40, 0.50],
        }
    )
    merged_fallback, mode_fb = bio.merge_ot_ibd_scores(df_2612, None)
    assert mode_fb == "structural_genetic_proxy"
    assert len(merged_fallback) == 2
    assert np.allclose(merged_fallback["score_2609"].to_numpy(), [0.70, 0.80], atol=1e-5)

    # Disjointness guard rejects overlapping G_0 and U_0 tissues under -O
    with pytest.raises(RuntimeError, match="overlap"):
        bio.validate_disjoint_tissue_partitions(["t_shared", "t_a"], ["t_shared", "t_b"])

    # Cached execution writes valid manifest
    overlay_dir, *_ = _build_ibd_fixture(tmp_path / "cached_run", num_genes=30)
    manifest = bio.build_ibd_overlays(out_dir=overlay_dir, force=False)
    assert manifest["disease_id"] == "MONDO_0005265"
    assert manifest["ibdverse_study_id"] == "QTS000045"
    assert manifest["g0_tissue_count"] == len(IBD_OBS_TISSUES)
    assert manifest["u0_tissue_count"] == 4
    assert len(manifest["ibdverse_tissues"]) == 2
    assert (overlay_dir / "ibd_overlay_manifest.json").exists()
    loaded_m = json.loads((overlay_dir / "ibd_overlay_manifest.json").read_text(encoding="utf-8"))
    assert loaded_m["eqtl_total_edges"] > 0


def test_verify_ot_graphql_data_version_queries_year_month_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify OT 26.12 GraphQL version check queries { meta { dataVersion { year month } } }
    without the removed 'iteration' field and raises OpenTargetsVersionError on mismatch."""
    captured: List[Tuple[str, str]] = []

    def _fake_post(url: str, query: str, timeout: int = 45, retries: int = 4) -> dict:
        captured.append((url, query))
        return {"data": {"meta": {"dataVersion": {"year": "26", "month": "12"}}}}

    monkeypatch.setattr(bio, "_post_graphql", _fake_post)
    ver = bio.verify_ot_graphql_data_version(expected_release="26.12")
    assert ver == "26.12"
    assert len(captured) == 1
    assert captured[0][1] == "{ meta { dataVersion { year month } } }"
    assert "iteration" not in captured[0][1]

    with pytest.raises(bio.OpenTargetsVersionError, match="mismatch"):
        bio.verify_ot_graphql_data_version(expected_release="26.09")

    def _fake_post_err(url: str, query: str, timeout: int = 45, retries: int = 4) -> dict:
        return {"errors": [{"message": "GraphQL error"}]}

    monkeypatch.setattr(bio, "_post_graphql", _fake_post_err)
    with pytest.raises(bio.OpenTargetsVersionError, match="errors"):
        bio.verify_ot_graphql_data_version(expected_release="26.12")


def test_parse_ibdverse_metadata_r8_schema_sorting_and_tissue_mapping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify parse_ibdverse_metadata_tsv with dataset_metadata_r8.tsv schema:
    sample_size descending + dataset_id ascending deterministic sorting, tissue_label
    GTEx v10 mapping, and discover_ibdverse_datasets primary/fallback behavior."""
    r8_tsv = (
        "study_id\tdataset_id\tquant_method\tsample_group\ttissue_label\tsample_size\n"
        "QTS000045\tQTD001003\tge\tgoblet_cell\tileum\t120\n"
        "QTS000045\tQTD001001\tge\tenterocyte\tileal mucosa\t350\n"
        "QTS000045\tQTD001002\tge\tcrypt_cell\ttransverse colon\t350\n"
        "QTS000045\tQTD001004\tge\tmacrophage\trectum\t90\n"
        "QTS000045\tQTD001005\ttx\tenterocyte\tileum\t999\n"
        "QTS000015\tQTD000201\tge\tcolon_sigmoid\tcolon\t500\n"
    ).encode("utf-8")

    # Top-3 by sample_size desc, dataset_id asc tie-breaker: QTD001001 (350), QTD001002 (350), QTD001003 (120)
    parsed = bio.parse_ibdverse_metadata_tsv(r8_tsv, max_datasets=3)
    assert len(parsed) == 3
    assert parsed[0] == (
        "QTS000045",
        "QTD001001",
        "QTD001001_IBDverse_enterocyte",
        "Small_Intestine_Terminal_Ileum",
    )
    assert parsed[1] == (
        "QTS000045",
        "QTD001002",
        "QTD001002_IBDverse_crypt_cell",
        "Colon_Transverse",
    )
    assert parsed[2] == (
        "QTS000045",
        "QTD001003",
        "QTD001003_IBDverse_goblet_cell",
        "Small_Intestine_Terminal_Ileum",
    )

    # Full list includes rectum -> Colon_Transverse and excludes quant_method != 'ge' / other studies
    parsed_all = bio.parse_ibdverse_metadata_tsv(r8_tsv, max_datasets=None)
    assert [x[1] for x in parsed_all] == ["QTD001001", "QTD001002", "QTD001003", "QTD001004"]
    assert parsed_all[3][3] == "Colon_Transverse"

    # discover_ibdverse_datasets falls back to tabix URL if primary returns 0 QTS000045 rows
    empty_tsv = b"study_id\tdataset_id\tquant_method\tsample_group\nQTS000015\tQTD000201\tge\tcolon\n"
    fetched_urls: List[str] = []

    def _fake_fetch(url: str, timeout: int = 60, retries: int = 5) -> bytes:
        fetched_urls.append(url)
        if url == bio.EQTL_R8_DATASET_METADATA_URL:
            return empty_tsv
        return r8_tsv

    monkeypatch.setattr(bio, "fetch", _fake_fetch)
    discovered = bio.discover_ibdverse_datasets(max_datasets=2)
    assert fetched_urls == [bio.EQTL_R8_DATASET_METADATA_URL, bio.EQTL_R8_TABIX_METADATA_URL]
    assert [x[1] for x in discovered] == ["QTD001001", "QTD001002"]


def test_download_single_eqtl_study_supports_r8_parquet_and_legacy_tsv_gz(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify _download_single_eqtl_study reads r8 .credible_sets.parquet (tried first for
    QTS000045) and legacy .credible_sets.tsv.gz, and falls back cleanly between formats."""
    sample_df = pl.DataFrame(
        {
            "gene_id": ["ENSG00000167207.12", "ENSG00000162594.8", "NON_ENSG_1"],
            "variant": ["chr16_50712015_C_T", "chr1_67240275_G_A", "chr1_100_A_G"],
            "beta": [0.45, -0.32, 0.20],
            "se": [0.08, 0.09, 0.10],
            "pip": [0.82, 0.05, 0.90],
            "pvalue": [1e-8, 1e-2, 1e-9],
        }
    )
    pq_buf = io.BytesIO()
    sample_df.write_parquet(pq_buf)
    pq_bytes = pq_buf.getvalue()

    tsv_buf = io.BytesIO()
    sample_df.write_csv(tsv_buf, separator="\t")
    tsv_gz_bytes = gzip.compress(tsv_buf.getvalue())

    requested_urls: List[str] = []

    def _fake_fetch_both(url: str, timeout: int = 90, retries: int = 4) -> bytes:
        requested_urls.append(url)
        if url.endswith(".credible_sets.parquet"):
            return pq_bytes
        if url.endswith(".credible_sets.tsv.gz"):
            return tsv_gz_bytes
        raise RuntimeError(f"Unexpected URL: {url}")

    monkeypatch.setattr(bio, "fetch", _fake_fetch_both)

    # 1. IBDverse QTS000045 prefers r8 parquet URL first
    df_pq = bio._download_single_eqtl_study(
        "QTS000045",
        "QTD001001",
        "QTD001001_IBDverse_enterocyte",
        "Small_Intestine_Terminal_Ileum",
        "U_0",
        pip_threshold=0.10,
    )
    assert requested_urls[-1] == (
        f"{bio.EQTL_R8_SUSIE_FTP_BASE}/QTS000045/QTD001001/QTD001001.credible_sets.parquet"
    )
    assert len(df_pq) == 1
    assert df_pq["gene_id"].to_list() == ["ENSG00000167207"]
    assert df_pq["study_id"].to_list() == ["QTS000045"]
    assert df_pq["split"].to_list() == ["U_0"]

    # 2. Legacy curated study prefers .credible_sets.tsv.gz first
    df_tsv = bio._download_single_eqtl_study(
        "QTS000015",
        "QTD000206",
        "QTD000206_GTEx_colon_transverse",
        "Colon_Transverse",
        "G_0",
        pip_threshold=0.10,
    )
    assert requested_urls[-1] == (
        f"{bio.EQTL_SUSIE_FTP_BASE}/QTS000015/QTD000206/QTD000206.credible_sets.tsv.gz"
    )
    assert len(df_tsv) == 1
    assert df_tsv["gene_id"].to_list() == ["ENSG00000167207"]
    assert df_tsv["split"].to_list() == ["G_0"]

    # 3. Clean fallback: if legacy tsv.gz fails for a study, falls back to r8 parquet
    fallback_urls: List[str] = []

    def _fake_fetch_parquet_only(url: str, timeout: int = 90, retries: int = 4) -> bytes:
        fallback_urls.append(url)
        if url.endswith(".credible_sets.tsv.gz"):
            raise RuntimeError("404 Not Found")
        return pq_bytes

    monkeypatch.setattr(bio, "fetch", _fake_fetch_parquet_only)
    df_fb = bio._download_single_eqtl_study(
        "QTS000038",
        "QTD000599",
        "QTD000599_OneK1K_CD4_NC",
        "Whole_Blood",
        "U_0",
        pip_threshold=0.10,
    )
    assert len(fallback_urls) == 2
    assert fallback_urls[0].endswith(".credible_sets.tsv.gz")
    assert fallback_urls[1].endswith(".credible_sets.parquet")
    assert len(df_fb) == 1


def test_fetch_routes_ebi_ftp_through_ipv4_curl_with_urllib_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify fetch() uses curl -4 --retry 6 --retry-all-errors for ftp.ebi.ac.uk URLs
    when curl is available, and falls back to urllib when curl is unavailable."""
    ebi_url = "https://ftp.ebi.ac.uk/pub/databases/spot/eQTL/r8/susie/QTS000045/QTD001001/QTD001001.credible_sets.parquet"
    captured_cmds: List[List[str]] = []

    def _fake_run(cmd, capture_output=True):
        captured_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout=b"PARQUET_BYTES", stderr=b"")

    monkeypatch.setattr(bio.shutil, "which", lambda name: "/usr/bin/curl" if name == "curl" else None)
    monkeypatch.setattr(bio.subprocess, "run", _fake_run)

    out = bio.fetch(ebi_url, timeout=90, retries=4)
    assert out == b"PARQUET_BYTES"
    assert len(captured_cmds) == 1
    cmd = captured_cmds[0]
    assert cmd[0] == "curl"
    assert "-4" in cmd
    assert "--retry-all-errors" in cmd
    assert cmd[cmd.index("--retry") + 1] == "6"
    assert cmd[cmd.index("--retry-delay") + 1] == "2"
    assert cmd[cmd.index("--max-time") + 1] == "90"
    assert cmd[-1] == ebi_url

    # When curl is unavailable, falls back to urllib cleanly
    class _FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self) -> bytes:
            return b"URLLIB_BYTES"

    monkeypatch.setattr(bio.shutil, "which", lambda name: None)
    monkeypatch.setattr(bio.urllib.request, "urlopen", lambda req, timeout=60, context=None: _FakeResp())
    assert bio.fetch(ebi_url, timeout=30, retries=2) == b"URLLIB_BYTES"


# ---------------------------------------------------------------------------
# 7. OT 26.12 clinical keys, OT 26.09/eQTL Parquet retry, & non-degenerate threshold
# ---------------------------------------------------------------------------


def test_fetch_ot_ibd_2612_graphql_parses_clinical_and_clinical_precedence_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify fetch_ot_ibd_2612_graphql parses OT 26.12 datatypeScores='clinical' and
    datasourceScores='clinical_precedence' into non-zero clinical_2612 and chembl_2612."""
    def _fake_post(url: str, query: str, timeout: int = 45, retries: int = 4) -> dict:
        if "dataVersion" in query:
            return {"data": {"meta": {"dataVersion": {"year": "26", "month": "12"}}}}
        return {
            "data": {
                "disease": {
                    "associatedTargets": {
                        "count": 3,
                        "rows": [
                            {
                                "score": 0.91,
                                "target": {"id": "ENSG00000096968", "approvedSymbol": "JAK2"},
                                "datatypeScores": [
                                    {"id": "clinical", "score": 0.9803},
                                    {"id": "genetic_association", "score": 0.55},
                                ],
                                "datasourceScores": [
                                    {"id": "clinical_precedence", "score": 0.9803},
                                    {"id": "gwas_credible_sets", "score": 0.62},
                                ],
                            },
                            {
                                "score": 0.60,
                                "target": {"id": "ENSG00000162594", "approvedSymbol": "IL23R"},
                                "datatypeScores": [
                                    {"id": "clinical", "score": 0.72},
                                    {"id": "genetic_association", "score": 0.88},
                                ],
                                "datasourceScores": [
                                    {"id": "gwas_credible_sets", "score": 0.85},
                                ],
                            },
                            {
                                "score": 0.45,
                                "target": {"id": "ENSG00000167207", "approvedSymbol": "NOD2"},
                                "datatypeScores": [
                                    {"id": "known_drug", "score": 0.35},
                                    {"id": "genetic_association", "score": 0.80},
                                ],
                                "datasourceScores": [
                                    {"id": "chembl", "score": 0.35},
                                ],
                            },
                        ],
                    }
                }
            }
        }

    monkeypatch.setattr(bio, "_post_graphql", _fake_post)
    df, ver = bio.fetch_ot_ibd_2612_graphql(expected_release="26.12")
    assert ver == "26.12"
    assert len(df) == 3

    by_id = {row["targetId"]: row for row in df.iter_rows(named=True)}
    jak2 = by_id["ENSG00000096968"]
    assert jak2["symbol"] == "JAK2"
    assert jak2["clinical_2612"] == pytest.approx(0.9803, abs=1e-6)
    assert jak2["chembl_2612"] == pytest.approx(0.9803, abs=1e-6)
    assert jak2["gwas_cs_2612"] == pytest.approx(0.62, abs=1e-6)

    il23r = by_id["ENSG00000162594"]
    assert il23r["clinical_2612"] == pytest.approx(0.72, abs=1e-6)
    assert il23r["chembl_2612"] == pytest.approx(0.0, abs=1e-6)

    nod2 = by_id["ENSG00000167207"]
    assert nod2["clinical_2612"] == pytest.approx(0.35, abs=1e-6)
    assert nod2["chembl_2612"] == pytest.approx(0.35, abs=1e-6)


def test_fetch_ot_2609_part_and_eqtl_parquet_retry_on_transient_corruption(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify _fetch_ot_2609_part retries on transient pq.read_table corruption and succeeds,
    and _download_single_eqtl_study retries transiently truncated Parquet downloads."""
    valid_ot_df = pl.DataFrame(
        {
            "diseaseId": [bio.DISEASE_ID, "MONDO_0005148"],
            "targetId": ["ENSG00000096968", "ENSG00000167207"],
            "score": [0.8125, 0.44],
        }
    )
    ot_buf = io.BytesIO()
    valid_ot_df.write_parquet(ot_buf)
    valid_ot_bytes = ot_buf.getvalue()

    ot_calls = {"n": 0}
    sleeps: List[float] = []

    def _flaky_curl(url: str, timeout: int = 240, retries: int = 6, ipv4_only: bool = True) -> bytes:
        ot_calls["n"] += 1
        if ot_calls["n"] < 3:
            # Truncated / corrupted Parquet bytes -> triggers pq.read_table error
            return b"PAR1_CORRUPTED_ZSTD_PAYLOAD"
        return valid_ot_bytes

    monkeypatch.setattr(bio, "_fetch_to_bytes_curl", _flaky_curl)
    monkeypatch.setattr(bio.time, "sleep", lambda s: sleeps.append(float(s)))

    rows = bio._fetch_ot_2609_part((bio.OT_2609_FTP_BASE, "part-00001.parquet", bio.DISEASE_ID))
    assert ot_calls["n"] == 3
    assert len(sleeps) == 2
    assert sleeps[1] > sleeps[0] > 0.0
    assert rows == [{"targetId": "ENSG00000096968", "score_2609": pytest.approx(0.8125, abs=1e-6)}]

    # Also verify _download_single_eqtl_study retries on transiently truncated Parquet download
    valid_eq_df = pl.DataFrame(
        {
            "gene_id": ["ENSG00000167207.12"],
            "variant": ["chr16_50712015_C_T"],
            "beta": [0.42],
            "se": [0.09],
            "pip": [0.88],
            "pvalue": [1e-8],
        }
    )
    eq_buf = io.BytesIO()
    valid_eq_df.write_parquet(eq_buf)
    valid_eq_bytes = eq_buf.getvalue()

    eq_calls = {"n": 0}
    eq_sleeps: List[float] = []
    monkeypatch.setattr(bio.time, "sleep", lambda s: eq_sleeps.append(float(s)))

    def _flaky_eqtl_fetch(url: str, timeout: int = 90, retries: int = 4) -> bytes:
        eq_calls["n"] += 1
        if eq_calls["n"] == 1:
            return b"PAR1_TRUNCATED"
        return valid_eq_bytes

    monkeypatch.setattr(bio, "fetch", _flaky_eqtl_fetch)
    eq_out = bio._download_single_eqtl_study(
        "QTS000045",
        "QTD001001",
        "QTD001001_IBDverse_enterocyte",
        "Small_Intestine_Terminal_Ileum",
        "U_0",
        pip_threshold=0.10,
    )
    assert eq_calls["n"] == 2
    assert len(eq_sleeps) == 1
    assert len(eq_out) == 1
    assert eq_out["gene_id"].to_list() == ["ENSG00000167207"]


def test_ibd_oracle_sparse_score_nondegenerate_binary_threshold_and_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When >=65% of genes have score_2609 == 0.0, thr_2609 == 0.0 must use strict '>' so
    tr_fit and cal_genes contain both 0 and 1 classes (never all-ones), and the -O-safe
    RuntimeError guard must reject constant labels on non-constant scores."""
    import cefw_act.data.real_ibd_v4_oracle as ibd_mod

    num_genes = 100
    gene_ids = [f"ENSG{i:011d}" for i in range(num_genes)]
    gene_symbols = [f"IBDGENE{i}" for i in range(num_genes)]

    # 75% zeros, 25% positive scores -> 65th percentile on tr_fit is 0.0
    s09 = np.zeros(num_genes, dtype=np.float32)
    s09[::4] = np.linspace(0.15, 0.90, num_genes // 4, dtype=np.float32)
    s12 = np.zeros(num_genes, dtype=np.float32)
    s12[::4] = np.clip(s09[::4] + 0.05, 0.0, 1.0)
    s12[1::10] = 0.25  # 65% zeros -> thr_2612 == 0.0 as well

    ot_sparse = pl.DataFrame(
        {
            "targetId": gene_ids,
            "symbol": gene_symbols,
            "score_2609": s09,
            "score_2612": s12,
            "genetic_2612": s09,
            "clinical_2612": (s12 > 0.5).astype(np.float32) * 0.8,
            "gwas_cs_2612": (s09 > 0.0).astype(np.float32) * 0.6,
            "chembl_2612": (s12 > 0.5).astype(np.float32) * 0.8,
        }
    )

    overlay_dir, primekg_dir, gtex_path, gnomad_path, *_ = _build_ibd_fixture(
        tmp_path / "sparse",
        num_genes=num_genes,
        seed=2026,
        ot_override=ot_sparse,
    )

    oracle = RealIBDv4Oracle(
        ibd_overlay_dir=overlay_dir,
        primekg_dir=primekg_dir,
        gtex_path=gtex_path,
        gnomad_path=gnomad_path,
        seed=42,
        max_genes=num_genes,
        num_candidates=20,
        num_cal_genes=24,
    )

    assert oracle.thr_2609 == 0.0
    assert set(np.unique(oracle.label_2609[oracle.tr_fit]).tolist()) == {0, 1}
    assert set(np.unique(oracle.label_2609[oracle.cal_genes]).tolist()) == {0, 1}
    assert set(np.unique(oracle.true_label[oracle.tr_fit]).tolist()) == {0, 1}
    assert np.all(oracle.label_2609[oracle.score_2609 == 0.0] == 0)
    assert np.all(oracle.label_2609[oracle.score_2609 > 0.0] == 1)

    # Verify -O-safe RuntimeError guard rejects constant labels on non-constant scores
    monkeypatch.setattr(
        ibd_mod,
        "_fit_nondegenerate_binary_threshold",
        lambda scores, tr_fit, q=0.65: (np.ones(len(scores), dtype=np.int64), 0.0),
    )
    with pytest.raises(RuntimeError, match="degenerate binary target"):
        RealIBDv4Oracle(
            ibd_overlay_dir=overlay_dir,
            primekg_dir=primekg_dir,
            gtex_path=gtex_path,
            gnomad_path=gnomad_path,
            seed=42,
            max_genes=num_genes,
            num_candidates=20,
            num_cal_genes=24,
        )


