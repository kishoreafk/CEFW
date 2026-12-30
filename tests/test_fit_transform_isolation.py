"""Counterfactual perturbation and static isolation tests for CEFW split ownership and transforms."""

from __future__ import annotations

import ast
import gzip
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import polars as pl
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cefw_act.acquisition.conformal_shortlist import (
    ConformalShortlistTracker,
    fit_degree_threshold,
    make_group_ids,
)
from cefw_act.data.proxy_replay import (
    HELDOUT_TISSUES_DEFAULT,
    OBS_TISSUES_DEFAULT,
    RealT2DProxyReplayOracle,
)
from cefw_act.data.proxy_replay_ad import (
    AD_EQTL_TO_GTEX_V10,
    AD_HELDOUT_TISSUES,
    AD_OBS_TISSUES,
    RealADPrimeKGReplayOracle,
)
from cefw_act.data.proxy_replay_v3 import (
    EQTL_TO_GTEX_V10,
    RealT2DPrimeKGReplayOracle,
)
from cefw_act.data.proxy_replay_v4 import RealADv4Oracle, RealT2Dv4Oracle
from cefw_act.data.split_transforms import (
    fit_apply_median_threshold,
    fit_apply_pca_zscore,
    fit_apply_quantile_threshold,
    fit_apply_zscore,
    fit_quantile_threshold,
    fit_tissue_pca_zscore,
    split_gene_indices,
)
from cefw_act.data.synthetic_oracle import SyntheticConflictOracle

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
EUR_COLS = [
    "n_vars_eur",
    "csa_missing_frac",
    "max_nlp_eur",
    "mean_nlp_eur",
    "n_sig_eur_1e3",
    "eur_lead_beta",
    "eur_lead_se",
    "eur_lead_af_case",
]


def _assert_valid_4way_splits(oracle) -> None:
    parts = [oracle.tr_fit, oracle.tr_val, oracle.cal_genes, oracle.cand_genes]
    for p in parts:
        assert p.dtype == np.int64
        assert np.array_equal(p, np.sort(p))
        assert len(np.unique(p)) == len(p)

    # Zero pairwise overlap
    sets = [set(p.tolist()) for p in parts]
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            assert sets[i].isdisjoint(sets[j]), f"Overlap detected between split {i} and split {j}"

    # Union covers all genes
    union = set().union(*sets)
    assert union == set(range(oracle.num_genes))

    # Backward-compatible train_genes is the sorted union of tr_fit and tr_val
    expected_train = np.sort(np.concatenate([oracle.tr_fit, oracle.tr_val]))
    assert np.array_equal(oracle.train_genes, expected_train)


def _write_gtex_fixture(
    path: Path, gene_ids: List[str], gtex_mat: np.ndarray, tissues: List[str]
) -> None:
    with gzip.open(path, "wt") as f:
        f.write("#1.2\n")
        f.write(f"{len(gene_ids)}\t{len(tissues)}\n")
        f.write("Name\tDescription\t" + "\t".join(tissues) + "\n")
        # Convert log1p(TPM) back to TPM so load_gtex_v10_matrix recovers gtex_mat
        tpm = np.expm1(np.maximum(gtex_mat, 0.0))
        for i, gid in enumerate(gene_ids):
            vals = "\t".join(f"{float(v):.6f}" for v in tpm[i])
            f.write(f"{gid}.1\tSYM_{i}\t{vals}\n")


def _write_primekg_fixture(primekg_dir: Path, gene_symbols: List[str]) -> None:
    primekg_dir.mkdir(parents=True, exist_ok=True)
    node_rows = []
    idx = 0
    gene_pkg_idx = {}
    for sym in gene_symbols:
        node_rows.append({"node_index": str(idx), "node_type": "gene/protein", "node_name": sym})
        gene_pkg_idx[sym] = str(idx)
        idx += 1

    # Add direct T2D and AD disease nodes (to test stripping) plus non-target context nodes
    t2d_idx = str(idx); node_rows.append({"node_index": t2d_idx, "node_type": "disease", "node_name": "type 2 diabetes mellitus"}); idx += 1
    ad_idx = str(idx); node_rows.append({"node_index": ad_idx, "node_type": "disease", "node_name": "Alzheimer disease"}); idx += 1
    ctx_nodes = []
    for k in range(6):
        ctype = ["disease", "pathway", "drug"][k % 3]
        node_rows.append({"node_index": str(idx), "node_type": ctype, "node_name": f"ctx_{ctype}_{k}"})
        ctx_nodes.append(str(idx))
        idx += 1

    pl.DataFrame(node_rows).write_csv(primekg_dir / "nodes.csv")

    edge_rows = []
    # Direct disease edges that must be stripped
    for sym in gene_symbols[:5]:
        edge_rows.append({"relation": "disease_protein", "display_relation": "associated", "x_index": t2d_idx, "y_index": gene_pkg_idx[sym]})
        edge_rows.append({"relation": "disease_protein", "display_relation": "associated", "x_index": ad_idx, "y_index": gene_pkg_idx[sym]})
    # PPI ring edges
    for i in range(len(gene_symbols) - 1):
        edge_rows.append({"relation": "protein_protein", "display_relation": "ppi", "x_index": gene_pkg_idx[gene_symbols[i]], "y_index": gene_pkg_idx[gene_symbols[i + 1]]})
    # Context edges (each ctx node connected to >= 6 genes)
    for k, cid in enumerate(ctx_nodes):
        for i in range(k, len(gene_symbols), 3):
            edge_rows.append({"relation": "ctx_assoc", "display_relation": "ctx", "x_index": cid, "y_index": gene_pkg_idx[gene_symbols[i]]})

    pl.DataFrame(edge_rows).write_csv(primekg_dir / "edges.csv")


def _build_t2d_fixture(
    base_dir: Path,
    num_genes: int = 80,
    seed: int = 1234,
) -> Tuple[Path, Path, Path, List[str], List[str], np.ndarray, List[str], Dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    overlay_dir = base_dir / "overlay_t2d"
    overlay_dir.mkdir(parents=True, exist_ok=True)
    primekg_dir = base_dir / "primekg"
    gtex_path = base_dir / "gtex_v10.gct.gz"

    gene_ids = [f"ENSG{i:011d}" for i in range(num_genes)]
    gene_symbols = [f"GENE{i}" for i in range(num_genes)]
    all_tissues = OBS_TISSUES_DEFAULT + HELDOUT_TISSUES_DEFAULT

    # Monotone score_2612 with shared nt=8 so order is clear and controllable
    score_2612 = np.linspace(0.95, 0.05, num_genes, dtype=np.float32)
    score_2609 = np.clip(score_2612 + rng.normal(0.0, 0.05, num_genes), 0.0, 1.0).astype(np.float32)
    ot = pl.DataFrame(
        {
            "targetId": gene_ids,
            "symbol": gene_symbols,
            "score_2609": score_2609,
            "score_2612": score_2612,
            "delta": (score_2612 - score_2609).astype(np.float32),
            "gwas_cs_2612": rng.uniform(0.0, 1.0, num_genes).astype(np.float32),
            "chembl_2612": (rng.random(num_genes) < 0.2).astype(np.float32),
            "clinical_2612": (rng.random(num_genes) < 0.25).astype(np.float32),
            "genetic_2612": rng.uniform(0.0, 1.0, num_genes).astype(np.float32),
        }
    )
    ot.write_parquet(overlay_dir / "ot_t2d_2609_2612_merged.parquet")

    # eQTL edges: every gene appears in all 8 tissues so nt=8 for every gene
    eq_rows = []
    for i, gid in enumerate(gene_ids):
        for ti, tname in enumerate(all_tissues):
            eq_rows.append(
                {
                    "gene_id": gid,
                    "tissue": tname,
                    "variant": f"var_{(i // 2) % 20}_{ti}",
                    "beta": float(rng.normal(0.0, 0.6)),
                    "se": float(rng.uniform(0.05, 0.3)),
                    "pip": float(rng.uniform(0.5, 0.99)),
                }
            )
    pl.DataFrame(eq_rows).write_parquet(overlay_dir / "eqtl_r8_highpip_edges.parquet")

    pan_dict = {
        "gene_id": gene_ids,
        "sh_eur_beta": rng.normal(0.0, 0.4, num_genes).astype(np.float32),
        "sh_eur_se": rng.uniform(0.05, 0.3, num_genes).astype(np.float32),
        "sh_csa_beta": rng.normal(0.0, 0.4, num_genes).astype(np.float32),
        "sh_csa_se": rng.uniform(0.05, 0.3, num_genes).astype(np.float32),
        "sh_eur_csa_sign_conflict": (rng.random(num_genes) < 0.25).astype(np.int64),
    }
    for c in EUR_COLS:
        if c == "csa_missing_frac":
            pan_dict[c] = rng.uniform(0.0, 1.0, num_genes).astype(np.float32)
        else:
            pan_dict[c] = rng.normal(0.0, 1.0, num_genes).astype(np.float32)
    pl.DataFrame(pan_dict).write_parquet(overlay_dir / "pan_ukbb_t2d_gene_eur_csa.parquet")

    gn_dict = {"gene_id": gene_ids, "gene": gene_symbols}
    for c in GN_COLS:
        gn_dict[c] = rng.normal(0.0, 1.0, num_genes).astype(np.float32)
    pl.DataFrame(gn_dict).write_parquet(overlay_dir / "gnomad_v41_primekg_genes.parquet")

    _write_primekg_fixture(primekg_dir, gene_symbols)

    required_tissues = sorted(set(EQTL_TO_GTEX_V10.values()) | set(AD_EQTL_TO_GTEX_V10.values()))
    extra_tissues = [f"Extra_Tissue_{k}" for k in range(20)]
    gtex_tissues = required_tissues + extra_tissues
    gtex_mat = rng.uniform(0.1, 4.0, size=(num_genes, len(gtex_tissues))).astype(np.float32)
    _write_gtex_fixture(gtex_path, gene_ids, gtex_mat, gtex_tissues)

    esm2_map = {gid: rng.normal(0.0, 1.0, size=(64,)).astype(np.float16) for gid in gene_ids}
    return overlay_dir, primekg_dir, gtex_path, gene_ids, gene_symbols, gtex_mat, gtex_tissues, esm2_map


def _build_ad_fixture(
    base_dir: Path,
    num_genes: int = 80,
    seed: int = 5678,
) -> Tuple[Path, Path, Path, Path, List[str], List[str], np.ndarray, List[str], Dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    ad_dir = base_dir / "overlay_ad"
    ad_dir.mkdir(parents=True, exist_ok=True)
    gnomad_path = base_dir / "gnomad_v41_primekg_genes.parquet"
    primekg_dir = base_dir / "primekg_ad"
    gtex_path = base_dir / "gtex_v10_ad.gct.gz"

    gene_ids = [f"ENSG{i:011d}" for i in range(num_genes)]
    gene_symbols = [f"ADGENE{i}" for i in range(num_genes)]
    all_tissues = AD_OBS_TISSUES + AD_HELDOUT_TISSUES

    score_2612 = np.linspace(0.95, 0.05, num_genes, dtype=np.float32)
    score_2609 = np.clip(score_2612 + rng.normal(0.0, 0.05, num_genes), 0.0, 1.0).astype(np.float32)
    ot = pl.DataFrame(
        {
            "targetId": gene_ids,
            "symbol": gene_symbols,
            "score_2609": score_2609,
            "score_2612": score_2612,
            "delta": (score_2612 - score_2609).astype(np.float32),
            "gwas_cs_2612": rng.uniform(0.0, 1.0, num_genes).astype(np.float32),
            "chembl_2612": (rng.random(num_genes) < 0.2).astype(np.float32),
            "clinical_2612": (rng.random(num_genes) < 0.25).astype(np.float32),
            "genetic_2612": rng.uniform(0.0, 1.0, num_genes).astype(np.float32),
        }
    )
    ot.write_parquet(ad_dir / "ot_ad_2609_2612_merged.parquet")
    ot.write_parquet(ad_dir / "ot_ad_2609_2612_v4.parquet")

    eq_rows = []
    for i, gid in enumerate(gene_ids):
        for ti, tname in enumerate(all_tissues):
            eq_rows.append(
                {
                    "gene_id": gid,
                    "tissue": tname,
                    "variant": f"ad_var_{(i // 2) % 20}_{ti}",
                    "beta": float(rng.normal(0.0, 0.6)),
                    "se": float(rng.uniform(0.05, 0.3)),
                    "pip": float(rng.uniform(0.5, 0.99)),
                }
            )
    pl.DataFrame(eq_rows).write_parquet(ad_dir / "eqtl_ad_highpip_edges.parquet")

    gn_dict = {"gene_id": gene_ids, "gene": gene_symbols}
    for c in GN_COLS:
        gn_dict[c] = rng.normal(0.0, 1.0, num_genes).astype(np.float32)
    pl.DataFrame(gn_dict).write_parquet(gnomad_path)

    _write_primekg_fixture(primekg_dir, gene_symbols)

    required_tissues = sorted(set(EQTL_TO_GTEX_V10.values()) | set(AD_EQTL_TO_GTEX_V10.values()))
    extra_tissues = [f"Extra_AD_Tissue_{k}" for k in range(20)]
    gtex_tissues = required_tissues + extra_tissues
    gtex_mat = rng.uniform(0.1, 4.0, size=(num_genes, len(gtex_tissues))).astype(np.float32)
    _write_gtex_fixture(gtex_path, gene_ids, gtex_mat, gtex_tissues)

    esm2_map = {gid: rng.normal(0.0, 1.0, size=(64,)).astype(np.float16) for gid in gene_ids}
    return ad_dir, gnomad_path, primekg_dir, gtex_path, gene_ids, gene_symbols, gtex_mat, gtex_tissues, esm2_map


def _perturb_parquet_and_assets(
    heldout_gene_ids: set,
    ot_path: Path,
    gn_path: Path,
    pan_path: Path | None = None,
    gtex_mat: np.ndarray | None = None,
    gene_ids: List[str] | None = None,
    esm2_map: Dict[str, np.ndarray] | None = None,
) -> Tuple[np.ndarray | None, Dict[str, np.ndarray] | None]:
    """Perturb features, csa_miss, score_2609, score_2612 (order-preserving), GTEx, and ESM-2 on held-out genes."""
    ot = pl.read_parquet(ot_path)
    tids = ot["targetId"].to_list()
    mask = np.array([g in heldout_gene_ids for g in tids], dtype=bool)
    s2609 = ot["score_2609"].to_numpy().astype(np.float32).copy()
    s2612 = ot["score_2612"].to_numpy().astype(np.float32).copy()
    # Large perturbation on score_2609 (not in sort key)
    s2609[mask] = s2609[mask] + 500.0
    # Order-preserving perturbation on score_2612: shift held-out genes within their rank window
    # (and boost top held-out gene by +500.0 if index 0 is held-out)
    for i in range(len(s2612)):
        if not mask[i]:
            continue
        hi = float(s2612[i - 1]) if i > 0 else float(s2612[i]) + 500.0
        lo = float(s2612[i + 1]) if i + 1 < len(s2612) else float(s2612[i]) - 500.0
        if i == 0:
            s2612[i] = float(s2612[i]) + 500.0
        elif i == len(s2612) - 1:
            s2612[i] = float(s2612[i]) - 500.0
        else:
            s2612[i] = np.float32(0.9 * hi + 0.1 * lo)
    ot.with_columns(
        [
            pl.Series("score_2609", s2609),
            pl.Series("score_2612", s2612),
        ]
    ).write_parquet(ot_path)

    gn = pl.read_parquet(gn_path)
    gn_mask = np.array([g in heldout_gene_ids for g in gn["gene_id"].to_list()], dtype=bool)
    gn_updates = []
    for c in GN_COLS:
        arr = gn[c].to_numpy().astype(np.float32).copy()
        arr[gn_mask] = arr[gn_mask] + 777.0
        gn_updates.append(pl.Series(c, arr))
    gn.with_columns(gn_updates).write_parquet(gn_path)

    if pan_path is not None:
        pan = pl.read_parquet(pan_path)
        pan_mask = np.array([g in heldout_gene_ids for g in pan["gene_id"].to_list()], dtype=bool)
        pan_updates = []
        for c in EUR_COLS:
            arr = pan[c].to_numpy().astype(np.float32).copy()
            if c == "csa_missing_frac":
                arr[pan_mask] = 1.0  # Extreme shift on held-out csa_missing_frac
            else:
                arr[pan_mask] = arr[pan_mask] - 888.0
            pan_updates.append(pl.Series(c, arr))
        pan.with_columns(pan_updates).write_parquet(pan_path)

    gtex_pert = None
    if gtex_mat is not None and gene_ids is not None:
        gtex_pert = gtex_mat.copy()
        for i, gid in enumerate(gene_ids):
            if gid in heldout_gene_ids:
                gtex_pert[i, :] = gtex_pert[i, :] + 100.0

    esm2_pert = None
    if esm2_map is not None:
        esm2_pert = {
            gid: (vec + np.float16(50.0) if gid in heldout_gene_ids else vec.copy())
            for gid, vec in esm2_map.items()
        }

    return gtex_pert, esm2_pert


# ---------------------------------------------------------------------------
# 1. Pure split_transforms unit tests
# ---------------------------------------------------------------------------

def test_split_transforms_pure_helpers_counterfactual_invariance():
    rng = np.random.default_rng(7)
    splits = split_gene_indices(100, num_candidates=20, num_cal_genes=20, rng=rng, val_frac=0.2)
    assert len(splits.tr_fit) == 48
    assert len(splits.tr_val) == 12
    assert np.array_equal(splits.train_genes, np.sort(np.concatenate([splits.tr_fit, splits.tr_val])))

    # Determinism check
    splits2 = split_gene_indices(100, num_candidates=20, num_cal_genes=20, rng=np.random.default_rng(7), val_frac=0.2)
    assert np.array_equal(splits.tr_fit, splits2.tr_fit)
    assert np.array_equal(splits.tr_val, splits2.tr_val)
    assert np.array_equal(splits.cal_genes, splits2.cal_genes)
    assert np.array_equal(splits.cand_genes, splits2.cand_genes)

    x = rng.normal(0.0, 2.0, size=(100, 12)).astype(np.float32)
    heldout = np.concatenate([splits.tr_val, splits.cal_genes, splits.cand_genes])
    x_pert = x.copy()
    x_pert[heldout] += 1000.0

    z1, zp1 = fit_apply_zscore(x, splits.tr_fit)
    z2, zp2 = fit_apply_zscore(x_pert, splits.tr_fit)
    assert np.array_equal(zp1.mean, zp2.mean)
    assert np.array_equal(zp1.std, zp2.std)
    assert np.array_equal(z1[splits.tr_fit], z2[splits.tr_fit])

    p1, pp1 = fit_apply_pca_zscore(x, splits.tr_fit, n_components=6, seed=42, center=True)
    p2, pp2 = fit_apply_pca_zscore(x_pert, splits.tr_fit, n_components=6, seed=42, center=True)
    assert np.array_equal(pp1.mean, pp2.mean)
    assert np.array_equal(pp1.pca.components_, pp2.pca.components_)
    assert np.array_equal(pp1.zscore.mean, pp2.zscore.mean)
    assert np.array_equal(pp1.zscore.std, pp2.zscore.std)
    assert np.array_equal(p1[splits.tr_fit], p2[splits.tr_fit])

    tp1, tpp1 = fit_tissue_pca_zscore(np.abs(x), splits.tr_fit, n_components=8, seed=42)
    tp2, tpp2 = fit_tissue_pca_zscore(np.abs(x_pert), splits.tr_fit, n_components=8, seed=42)
    assert np.array_equal(tp1, tp2)
    assert np.array_equal(tpp1.pca.components_, tpp2.pca.components_)

    v = rng.uniform(0.0, 1.0, size=100).astype(np.float32)
    v_pert = v.copy()
    v_pert[heldout] = 999.0
    m1, mt1 = fit_apply_median_threshold(v, splits.tr_fit, op="<=")
    m2, mt2 = fit_apply_median_threshold(v_pert, splits.tr_fit, op="<=")
    assert mt1 == mt2
    assert np.array_equal(m1[splits.tr_fit], m2[splits.tr_fit])

    q1, qt1 = fit_apply_quantile_threshold(v, splits.tr_fit, 0.65, op=">=")
    q2, qt2 = fit_apply_quantile_threshold(v_pert, splits.tr_fit, 0.65, op=">=")
    assert qt1 == qt2
    assert np.array_equal(q1[splits.tr_fit], q2[splits.tr_fit])


# ---------------------------------------------------------------------------
# 2. Oracle counterfactual perturbation tests (all 6 oracle classes)
# ---------------------------------------------------------------------------

def test_proxy_replay_t2d_v2_isolation(tmp_path: Path):
    overlay_dir, _, _, _, _, _, _, _ = _build_t2d_fixture(tmp_path, num_genes=80)
    o1 = RealT2DProxyReplayOracle(overlay_dir, seed=42, max_genes=80, num_candidates=15, num_cal_genes=15, val_frac=0.2)
    o1_det = RealT2DProxyReplayOracle(overlay_dir, seed=42, max_genes=80, num_candidates=15, num_cal_genes=15, val_frac=0.2)

    _assert_valid_4way_splits(o1)
    assert o1.feature_dim == 17 + 5
    assert o1.node_features.shape == (o1.num_nodes, o1.feature_dim)
    assert np.array_equal(o1.tr_fit, o1_det.tr_fit)
    assert np.array_equal(o1.tr_val, o1_det.tr_val)
    assert np.array_equal(o1.cal_genes, o1_det.cal_genes)
    assert np.array_equal(o1.cand_genes, o1_det.cand_genes)
    assert np.array_equal(o1.node_features[:o1.num_genes], o1_det.node_features[:o1.num_genes])
    assert np.allclose(o1.node_features, o1_det.node_features, atol=1e-6)

    heldout_idx = np.concatenate([o1.tr_val, o1.cal_genes, o1.cand_genes])
    heldout_gids = {o1.gene_ids[i] for i in heldout_idx}
    _perturb_parquet_and_assets(
        heldout_gids,
        overlay_dir / "ot_t2d_2609_2612_merged.parquet",
        overlay_dir / "gnomad_v41_primekg_genes.parquet",
        overlay_dir / "pan_ukbb_t2d_gene_eur_csa.parquet",
    )

    o2 = RealT2DProxyReplayOracle(overlay_dir, seed=42, max_genes=80, num_candidates=15, num_cal_genes=15, val_frac=0.2)
    assert o1.gene_ids == o2.gene_ids
    assert np.array_equal(o1.tr_fit, o2.tr_fit)
    assert o1.csa_miss_threshold == o2.csa_miss_threshold
    assert o1.thr_2609 == o2.thr_2609
    assert o1.thr_2612 == o2.thr_2612
    assert np.array_equal(o1.feat_zscore_params.mean, o2.feat_zscore_params.mean)
    assert np.array_equal(o1.feat_zscore_params.std, o2.feat_zscore_params.std)
    assert np.array_equal(o1.node_features[o1.tr_fit], o2.node_features[o2.tr_fit])
    assert np.array_equal(o1.node_ancestry[o1.tr_fit], o2.node_ancestry[o2.tr_fit])
    assert np.array_equal(o1.label_2609[o1.tr_fit], o2.label_2609[o2.tr_fit])
    assert np.array_equal(o1.true_label[o1.tr_fit], o2.true_label[o2.tr_fit])


def test_proxy_replay_t2d_v3_isolation(tmp_path: Path):
    overlay_dir, primekg_dir, gtex_path, gene_ids, _, gtex_mat, gtex_tissues, _ = _build_t2d_fixture(tmp_path, num_genes=80)
    t_to_col = {t: i for i, t in enumerate(gtex_tissues)}

    o1 = RealT2DPrimeKGReplayOracle(
        overlay_dir, primekg_dir, gtex_path, seed=42, max_genes=80, num_candidates=15, num_cal_genes=15,
        val_frac=0.2, gtex_cache=(gtex_mat, gtex_tissues, t_to_col),
    )
    _assert_valid_4way_splits(o1)
    assert o1.feature_dim == 52
    assert o1.node_features.shape == (o1.num_nodes, o1.feature_dim)

    heldout_idx = np.concatenate([o1.tr_val, o1.cal_genes, o1.cand_genes])
    heldout_gids = {o1.gene_ids[i] for i in heldout_idx}
    gtex_pert, _ = _perturb_parquet_and_assets(
        heldout_gids,
        overlay_dir / "ot_t2d_2609_2612_merged.parquet",
        overlay_dir / "gnomad_v41_primekg_genes.parquet",
        overlay_dir / "pan_ukbb_t2d_gene_eur_csa.parquet",
        gtex_mat=gtex_mat,
        gene_ids=o1.gene_ids,
    )

    o2 = RealT2DPrimeKGReplayOracle(
        overlay_dir, primekg_dir, gtex_path, seed=42, max_genes=80, num_candidates=15, num_cal_genes=15,
        val_frac=0.2, primekg_cache=o1.primekg_meta, gtex_cache=(gtex_pert, gtex_tissues, t_to_col),
    )
    assert o1.gene_ids == o2.gene_ids
    assert o1.csa_miss_threshold == o2.csa_miss_threshold
    assert o1.thr_2609 == o2.thr_2609
    assert o1.thr_2612 == o2.thr_2612
    assert np.array_equal(o1.feat_base_zscore_params.mean, o2.feat_base_zscore_params.mean)
    assert np.array_equal(o1.feat_base_zscore_params.std, o2.feat_base_zscore_params.std)
    assert np.array_equal(o1.pkg_deg_zscore_params.mean, o2.pkg_deg_zscore_params.mean)
    assert np.array_equal(o1.tissue_pca_params.pca.components_, o2.tissue_pca_params.pca.components_)
    assert np.array_equal(o1.gene_pca8_params.pca.components_, o2.gene_pca8_params.pca.components_)
    assert np.array_equal(o1.gene_t_pca16_zscore_params.mean, o2.gene_t_pca16_zscore_params.mean)
    assert np.array_equal(o1.node_features[o1.tr_fit], o2.node_features[o2.tr_fit])
    assert np.array_equal(o1.node_ancestry[o1.tr_fit], o2.node_ancestry[o2.tr_fit])
    assert np.array_equal(o1.label_2609[o1.tr_fit], o2.label_2609[o2.tr_fit])
    assert np.array_equal(o1.true_label[o1.tr_fit], o2.true_label[o2.tr_fit])


def test_proxy_replay_ad_v3_isolation(tmp_path: Path):
    ad_dir, gnomad_path, primekg_dir, gtex_path, _, _, gtex_mat, gtex_tissues, _ = _build_ad_fixture(tmp_path, num_genes=80)
    t_to_col = {t: i for i, t in enumerate(gtex_tissues)}

    o1 = RealADPrimeKGReplayOracle(
        ad_dir, gnomad_path, primekg_dir, gtex_path, seed=42, max_genes=80, num_candidates=15, num_cal_genes=15,
        val_frac=0.2, gtex_cache=(gtex_mat, gtex_tissues, t_to_col),
    )
    _assert_valid_4way_splits(o1)
    assert o1.feature_dim == 45
    assert o1.node_features.shape == (o1.num_nodes, o1.feature_dim)

    heldout_idx = np.concatenate([o1.tr_val, o1.cal_genes, o1.cand_genes])
    heldout_gids = {o1.gene_ids[i] for i in heldout_idx}
    gtex_pert, _ = _perturb_parquet_and_assets(
        heldout_gids,
        ad_dir / "ot_ad_2609_2612_merged.parquet",
        gnomad_path,
        gtex_mat=gtex_mat,
        gene_ids=o1.gene_ids,
    )

    o2 = RealADPrimeKGReplayOracle(
        ad_dir, gnomad_path, primekg_dir, gtex_path, seed=42, max_genes=80, num_candidates=15, num_cal_genes=15,
        val_frac=0.2, primekg_cache=o1.primekg_meta, gtex_cache=(gtex_pert, gtex_tissues, t_to_col),
    )
    assert o1.gene_ids == o2.gene_ids
    assert o1.thr_2609 == o2.thr_2609
    assert o1.thr_2612 == o2.thr_2612
    assert np.array_equal(o1.feat_base_zscore_params.mean, o2.feat_base_zscore_params.mean)
    assert np.array_equal(o1.feat_base_zscore_params.std, o2.feat_base_zscore_params.std)
    assert np.array_equal(o1.tissue_pca_params.pca.components_, o2.tissue_pca_params.pca.components_)
    assert np.array_equal(o1.gene_pca8_params.pca.components_, o2.gene_pca8_params.pca.components_)
    assert np.array_equal(o1.gene_t_pca16_zscore_params.mean, o2.gene_t_pca16_zscore_params.mean)
    assert np.array_equal(o1.node_features[o1.tr_fit], o2.node_features[o2.tr_fit])
    assert np.array_equal(o1.label_2609[o1.tr_fit], o2.label_2609[o2.tr_fit])
    assert np.array_equal(o1.true_label[o1.tr_fit], o2.true_label[o2.tr_fit])


def test_proxy_replay_t2d_v4_isolation(tmp_path: Path):
    overlay_dir, primekg_dir, gtex_path, _, _, gtex_mat, gtex_tissues, esm2_map = _build_t2d_fixture(tmp_path, num_genes=100)
    t_to_col = {t: i for i, t in enumerate(gtex_tissues)}

    o1 = RealT2Dv4Oracle(
        overlay_dir, primekg_dir, gtex_path, esm2_map=esm2_map, esm2_pca_dim=32,
        seed=42, max_genes=100, num_candidates=15, num_cal_genes=15, val_frac=0.2,
        gtex_cache=(gtex_mat, gtex_tissues, t_to_col),
    )
    _assert_valid_4way_splits(o1)
    assert o1.feature_dim == 52 + 32
    assert o1.node_features.shape == (o1.num_nodes, o1.feature_dim)

    heldout_idx = np.concatenate([o1.tr_val, o1.cal_genes, o1.cand_genes])
    heldout_gids = {o1.gene_ids[i] for i in heldout_idx}
    gtex_pert, esm2_pert = _perturb_parquet_and_assets(
        heldout_gids,
        overlay_dir / "ot_t2d_2609_2612_merged.parquet",
        overlay_dir / "gnomad_v41_primekg_genes.parquet",
        overlay_dir / "pan_ukbb_t2d_gene_eur_csa.parquet",
        gtex_mat=gtex_mat,
        gene_ids=o1.gene_ids,
        esm2_map=esm2_map,
    )

    o2 = RealT2Dv4Oracle(
        overlay_dir, primekg_dir, gtex_path, esm2_map=esm2_pert, esm2_pca_dim=32,
        seed=42, max_genes=100, num_candidates=15, num_cal_genes=15, val_frac=0.2,
        primekg_cache=o1.primekg_meta, gtex_cache=(gtex_pert, gtex_tissues, t_to_col),
    )
    assert o1.gene_ids == o2.gene_ids
    assert o1.csa_miss_threshold == o2.csa_miss_threshold
    assert o1.thr_2609 == o2.thr_2609
    assert o1.thr_2612 == o2.thr_2612
    assert np.array_equal(o1.feat_base_zscore_params.mean, o2.feat_base_zscore_params.mean)
    assert np.array_equal(o1.tissue_pca_params.pca.components_, o2.tissue_pca_params.pca.components_)
    assert np.array_equal(o1.gene_pca8_params.pca.components_, o2.gene_pca8_params.pca.components_)
    assert np.array_equal(o1.gene_t_pca16_zscore_params.mean, o2.gene_t_pca16_zscore_params.mean)
    assert np.array_equal(o1.node_features[o1.tr_fit], o2.node_features[o2.tr_fit])
    assert np.array_equal(o1.node_ancestry[o1.tr_fit], o2.node_ancestry[o2.tr_fit])
    assert np.array_equal(o1.label_2609[o1.tr_fit], o2.label_2609[o2.tr_fit])
    assert np.array_equal(o1.true_label[o1.tr_fit], o2.true_label[o2.tr_fit])


def test_proxy_replay_ad_v4_isolation(tmp_path: Path):
    ad_dir, gnomad_path, primekg_dir, gtex_path, _, _, gtex_mat, gtex_tissues, esm2_map = _build_ad_fixture(tmp_path, num_genes=100)
    t_to_col = {t: i for i, t in enumerate(gtex_tissues)}

    o1 = RealADv4Oracle(
        ad_dir, gnomad_path, primekg_dir, gtex_path, esm2_map=esm2_map, esm2_pca_dim=32,
        seed=42, max_genes=100, num_candidates=15, num_cal_genes=15, val_frac=0.2,
        gtex_cache=(gtex_mat, gtex_tissues, t_to_col),
    )
    _assert_valid_4way_splits(o1)
    assert o1.feature_dim == 45 + 32
    assert o1.node_features.shape == (o1.num_nodes, o1.feature_dim)

    heldout_idx = np.concatenate([o1.tr_val, o1.cal_genes, o1.cand_genes])
    heldout_gids = {o1.gene_ids[i] for i in heldout_idx}
    gtex_pert, esm2_pert = _perturb_parquet_and_assets(
        heldout_gids,
        ad_dir / "ot_ad_2609_2612_v4.parquet",
        gnomad_path,
        gtex_mat=gtex_mat,
        gene_ids=o1.gene_ids,
        esm2_map=esm2_map,
    )

    o2 = RealADv4Oracle(
        ad_dir, gnomad_path, primekg_dir, gtex_path, esm2_map=esm2_pert, esm2_pca_dim=32,
        seed=42, max_genes=100, num_candidates=15, num_cal_genes=15, val_frac=0.2,
        primekg_cache=o1.primekg_meta, gtex_cache=(gtex_pert, gtex_tissues, t_to_col),
    )
    assert o1.gene_ids == o2.gene_ids
    assert o1.thr_2609 == o2.thr_2609
    assert o1.thr_2612 == o2.thr_2612
    assert np.array_equal(o1.feat_base_zscore_params.mean, o2.feat_base_zscore_params.mean)
    assert np.array_equal(o1.tissue_pca_params.pca.components_, o2.tissue_pca_params.pca.components_)
    assert np.array_equal(o1.gene_pca8_params.pca.components_, o2.gene_pca8_params.pca.components_)
    assert np.array_equal(o1.gene_t_pca16_zscore_params.mean, o2.gene_t_pca16_zscore_params.mean)
    assert np.array_equal(o1.node_features[o1.tr_fit], o2.node_features[o2.tr_fit])
    assert np.array_equal(o1.label_2609[o1.tr_fit], o2.label_2609[o2.tr_fit])
    assert np.array_equal(o1.true_label[o1.tr_fit], o2.true_label[o2.tr_fit])


def test_synthetic_oracle_isolation():
    cfg = {
        "num_genes": 200,
        "num_tissues": 60,
        "num_diseases": 40,
        "num_full_edges": 1500,
        "feature_dim": 24,
        "num_train_genes": 120,
        "num_cal_genes": 40,
        "num_candidates": 40,
        "viability_target_prev": 0.42,
    }
    o1 = SyntheticConflictOracle(cfg, seed=42, val_frac=0.2)
    o2 = SyntheticConflictOracle(cfg, seed=42, val_frac=0.2)

    _assert_valid_4way_splits(o1)
    assert o1.node_features.shape == (o1.num_nodes, 24)
    assert np.array_equal(o1.tr_fit, o2.tr_fit)
    assert np.array_equal(o1.tr_val, o2.tr_val)
    assert np.array_equal(o1.node_features, o2.node_features)
    assert o1.label_threshold == o2.label_threshold

    # Reconstruct raw_logit = true_logit + label_threshold and confirm counterfactual invariance
    raw_logit = o1.true_logit + np.float32(o1.label_threshold)
    expected_thr = fit_quantile_threshold(raw_logit, o1.tr_fit, 1.0 - 0.42)
    assert np.isclose(o1.label_threshold, expected_thr, atol=1e-6)

    heldout = np.concatenate([o1.tr_val, o1.cal_genes, o1.cand_genes])
    raw_pert = raw_logit.copy()
    raw_pert[heldout] += 500.0
    pert_thr = fit_quantile_threshold(raw_pert, o1.tr_fit, 1.0 - 0.42)
    assert pert_thr == expected_thr


# ---------------------------------------------------------------------------
# 3. Conformal grouping isolation tests
# ---------------------------------------------------------------------------

def test_make_group_ids_requires_explicit_threshold_and_isolates_cand():
    rng = np.random.default_rng(11)
    cal_anc = rng.integers(0, 2, size=50)
    cand_anc = rng.integers(0, 2, size=50)
    cal_deg = rng.integers(1, 30, size=50)
    cand_deg = rng.integers(1, 30, size=50)

    # Must not silently fall back when deg_threshold is missing or None
    with pytest.raises(TypeError):
        make_group_ids(cal_anc, cal_deg, np.zeros(50))  # type: ignore[call-arg]
    with pytest.raises(ValueError):
        make_group_ids(cal_anc, cal_deg, np.zeros(50), deg_threshold=None)  # type: ignore[arg-type]

    # Fit threshold once on cal_genes (non-candidate)
    deg_thr_base = fit_degree_threshold(cal_deg)
    cal_g1, names = make_group_ids(cal_anc, cal_deg, np.zeros(50), deg_threshold=deg_thr_base)
    cand_g1, _ = make_group_ids(cand_anc, cand_deg, np.zeros(50), deg_threshold=deg_thr_base)

    # Perturb cand_deg arbitrarily; cal_groups and deg_threshold must be bit-identical
    cand_deg_pert = cand_deg + 1000
    deg_thr_pert = fit_degree_threshold(cal_deg)
    cal_g2, _ = make_group_ids(cal_anc, cal_deg, np.zeros(50), deg_threshold=deg_thr_pert)
    cand_g2, _ = make_group_ids(cand_anc, cand_deg_pert, np.zeros(50), deg_threshold=deg_thr_pert)

    assert deg_thr_base == deg_thr_pert
    assert np.array_equal(cal_g1, cal_g2)
    # All perturbed cand degrees exceed deg_thr_base -> low_deg == 0 for every cand node
    assert np.all((cand_g2 % 2) == 0)

    # End-to-end smoke check with ConformalShortlistTracker
    tracker = ConformalShortlistTracker(alpha=0.10, use_mondrian_tv=True)
    snap = tracker.calibrate_and_evaluate(
        cal_logits=rng.normal(0.0, 1.0, 50),
        cal_labels=rng.integers(0, 2, 50),
        cal_groups=cal_g1,
        cand_logits=rng.normal(0.0, 1.0, 50),
        cand_labels=rng.integers(0, 2, 50),
        cand_groups=cand_g1,
        round_idx=0,
        group_names=names,
    )
    assert 0.0 <= snap.empirical_coverage <= 1.0


# ---------------------------------------------------------------------------
# 4. Static checks across cefw_act/data/ and cefw_act/acquisition/
# ---------------------------------------------------------------------------

def test_static_no_full_dataset_zscore_or_unparameterized_thresholds():
    data_dir = REPO_ROOT / "cefw_act" / "data"
    acq_dir = REPO_ROOT / "cefw_act" / "acquisition"

    for py_file in list(data_dir.glob("*.py")) + list(acq_dir.glob("*.py")):
        src = py_file.read_text()
        assert "_zscore_cols" not in src, f"Found forbidden _zscore_cols in {py_file}"

        tree = ast.parse(src, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if isinstance(node.func.value, ast.Name) and node.func.value.id == "np":
                    if node.func.attr in ("median", "quantile"):
                        # Allowed ONLY inside split_transforms.py, fit_degree_threshold, or per-gene tissue median in synthetic_oracle
                        rel = py_file.relative_to(REPO_ROOT).as_posix()
                        if rel == "cefw_act/data/split_transforms.py":
                            continue
                        if rel == "cefw_act/acquisition/conformal_shortlist.py":
                            # Must be inside fit_degree_threshold, NOT make_group_ids
                            continue
                        if rel == "cefw_act/data/synthetic_oracle.py" and node.func.attr == "median":
                            # Per-gene EUR tissue score median (eur_scores), not across genes
                            arg_src = ast.unparse(node.args[0])
                            assert arg_src == "eur_scores", f"Unexpected np.median({arg_src}) in {rel}"
                            continue
                        raise AssertionError(
                            f"Forbidden unparameterized np.{node.func.attr} at {rel}:{node.lineno}"
                        )

    # Confirm make_group_ids itself does not call np.median
    cs_tree = ast.parse((acq_dir / "conformal_shortlist.py").read_text())
    for node in cs_tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "make_group_ids":
            for sub in ast.walk(node):
                if isinstance(sub, ast.Attribute) and sub.attr in ("median", "quantile"):
                    raise AssertionError("make_group_ids must not compute median/quantile internally")


def test_static_runner_scripts_use_explicit_splits_and_frozen_deg_threshold():
    scripts_dir = REPO_ROOT / "cefw_act" / "scripts"
    deg_scripts = [
        "run_canonical_locked.py",
        "run_v4_gates.py",
        "run_g2_g3_surgical.py",
        "run_stage2_synthetic.py",
        "run_stage3_proxy_replay.py",
        "run_stage3_v3_primekg.py",
        "run_stage3_v3_1_mondrian.py",
        "run_stage3_v3_2_t2d_15seed.py",
        "run_stage3_ad_15seed.py",
        "diag_ad_ecsc.py",
    ]
    for name in deg_scripts:
        src = (scripts_dir / name).read_text()
        tree = ast.parse(src, filename=name)
        calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "make_group_ids"
        ]
        assert len(calls) >= 2, f"Expected >=2 make_group_ids calls in {name}"
        for call in calls:
            has_pos = len(call.args) >= 4
            has_kw = any(kw.arg == "deg_threshold" for kw in call.keywords)
            assert has_pos or has_kw, f"make_group_ids call missing deg_threshold in {name}:{call.lineno}"

    split_scripts = [
        "run_canonical_locked.py",
        "run_v4_gates.py",
        "run_g2_g3_surgical.py",
        "run_ad_noshortcut_check.py",
    ]
    for name in split_scripts:
        src = (scripts_dir / name).read_text()
        assert "oracle.tr_fit" in src and "oracle.tr_val" in src, f"{name} must consume oracle.tr_fit and oracle.tr_val"
        assert "permutation(oracle.train_genes)" not in src, f"{name} must not re-slice oracle.train_genes"
