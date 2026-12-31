"""Automated temporal and inductive leakage-audit test suite for all CEFW replay oracles.

Covers:
  - cefw_act/data/proxy_replay_v4.py (RealT2Dv4Oracle, RealADv4Oracle)
  - cefw_act/data/proxy_replay_v3.py (RealT2DPrimeKGReplayOracle, load_primekg_stripped_context)
  - cefw_act/data/proxy_replay_ad.py (RealADPrimeKGReplayOracle, load_primekg_ad_stripped_context)
  - cefw_act/data/proxy_replay.py    (RealT2DProxyReplayOracle)
  - cefw_act/data/inductive_pipeline.py
"""

from __future__ import annotations

import gzip
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import polars as pl
import pytest

from cefw_act.data.inductive_pipeline import (
    aggregate_train_only_node_features,
    cap_primekg_context_edges,
)
from cefw_act.data.proxy_replay import RealT2DProxyReplayOracle
from cefw_act.data.proxy_replay_ad import (
    AD_EQTL_TO_GTEX_V10,
    AD_HELDOUT_TISSUES,
    AD_OBS_TISSUES,
    RealADPrimeKGReplayOracle,
    load_primekg_ad_stripped_context,
)
from cefw_act.data.proxy_replay_v3 import (
    EQTL_TO_GTEX_V10,
    HELDOUT_TISSUES_DEFAULT,
    OBS_TISSUES_DEFAULT,
    RealT2DPrimeKGReplayOracle,
    load_gtex_v10_matrix,
    load_primekg_stripped_context,
)
from cefw_act.data.proxy_replay_v4 import RealADv4Oracle, RealT2Dv4Oracle
from cefw_act.data.synthetic_oracle import EdgeArray, REL_GENE_TISSUE

GN_COLS = [
    "lof.oe", "lof.pLI", "lof.pNull", "lof.pRec", "lof.oe_ci.upper",
    "lof.z_score", "mis.oe", "mis.oe_ci.upper", "mis.z_score",
]

EXTRA_GTEX_TISSUES = [f"GTEx_Extra_Tissue_{i:02d}" for i in range(20)]


def _write_gtex_gct_gz(
    path: Path,
    gene_ids: List[str],
    symbols: List[str],
    tissues: List[str],
    tpm_mat: np.ndarray,
) -> None:
    with gzip.open(path, "wt") as f:
        f.write("#1.2\n")
        f.write(f"{len(gene_ids)}\t{len(tissues)}\n")
        f.write("Name\tDescription\t" + "\t".join(tissues) + "\n")
        for i, (gid, sym) in enumerate(zip(gene_ids, symbols)):
            vals = "\t".join(f"{float(v):.4f}" for v in tpm_mat[i])
            f.write(f"{gid}.1\t{sym}\t{vals}\n")


def _build_synthetic_fixture(
    root: Path,
    disease: str = "t2d",
    n_genes: int = 90,
    seed: int = 123,
    mutate_score_2612: bool = False,
    drop_heldout_eqtl: bool = False,
    perturb_gene_ids: set[str] | None = None,
    perturb_heldout_gtex: bool = False,
) -> Dict[str, object]:
    """Create a complete synthetic overlay + PrimeKG + GTEx + ESM-2 directory."""
    rng = np.random.default_rng(seed)
    overlay_dir = root / "overlay"
    primekg_dir = root / "primekg"
    overlay_dir.mkdir(parents=True, exist_ok=True)
    primekg_dir.mkdir(parents=True, exist_ok=True)
    gtex_path = root / "gtex_v10.gct.gz"

    obs_tissues = OBS_TISSUES_DEFAULT if disease == "t2d" else AD_OBS_TISSUES
    heldout_tissues = HELDOUT_TISSUES_DEFAULT if disease == "t2d" else AD_HELDOUT_TISSUES
    eqtl_to_gtex = EQTL_TO_GTEX_V10 if disease == "t2d" else AD_EQTL_TO_GTEX_V10

    # Shuffle gene creation order so ENSG IDs are not aligned with scores
    gene_ids = [f"ENSG{10000000000 + i:011d}" for i in range(n_genes)]
    symbols = [f"GENE{i:03d}" for i in range(n_genes)]
    perturb_set = set(perturb_gene_ids or ())

    score_2609 = rng.uniform(0.0, 1.0, size=n_genes).astype(np.float64)
    # Give ~25% of genes score_2609 == 0 so new_2612 genes exist
    score_2609[: n_genes // 4] = 0.0
    score_2612 = np.clip(score_2609 + rng.uniform(0.0, 0.5, size=n_genes), 0.0, 1.0)
    if mutate_score_2612:
        # Radically invert score_2612 and create/remove new_2612 targets
        score_2612 = 1.0 - score_2612
        score_2612[0::2] = 0.99
        score_2612[1::2] = 0.0

    # Open Targets parquet (include duplicate rows to verify deterministic dedup)
    ot_df = pl.DataFrame({
        "targetId": gene_ids + [gene_ids[0], gene_ids[5]],
        "symbol": symbols + [symbols[0], symbols[5]],
        "score_2609": np.concatenate([score_2609, [score_2609[0], score_2609[5]]]),
        "score_2612": np.concatenate([score_2612, [score_2612[0], score_2612[5]]]),
        "delta": np.concatenate([score_2612 - score_2609, [0.0, 0.0]]),
        "gwas_cs_2612": np.concatenate([rng.uniform(0.0, 1.0, size=n_genes), [0.0, 0.0]]),
        "chembl_2612": np.concatenate([(rng.random(n_genes) > 0.7).astype(np.float64), [0.0, 0.0]]),
        "clinical_2612": np.concatenate([(rng.random(n_genes) > 0.6).astype(np.float64), [0.0, 0.0]]),
        "genetic_2612": np.concatenate([rng.uniform(0.0, 1.0, size=n_genes), [0.0, 0.0]]),
    })
    if disease == "t2d":
        ot_df.write_parquet(overlay_dir / "ot_t2d_2609_2612_merged.parquet")
    else:
        ot_df.write_parquet(overlay_dir / "ot_ad_2609_2612_merged.parquet")
        ot_df.write_parquet(overlay_dir / "ot_ad_2609_2612_v4.parquet")

    # eQTL parquet: first 80 genes have obs_tissues edges; last 10 genes ONLY have heldout_tissues edges!
    eq_rows = []
    for i, gid in enumerate(gene_ids):
        if i < n_genes - 10:
            n_obs = int(rng.integers(1, len(obs_tissues) + 1))
            chosen_obs = rng.choice(obs_tissues, size=n_obs, replace=False)
            for t in chosen_obs:
                eq_rows.append((gid, f"var_{i % 20}", str(t), float(rng.normal(0.0, 0.6)), 0.1, float(rng.uniform(0.6, 0.99)), 1e-6))
        n_hid = int(rng.integers(1, len(heldout_tissues) + 1))
        chosen_hid = rng.choice(heldout_tissues, size=n_hid, replace=False)
        for t in chosen_hid:
            beta_h = float(rng.normal(0.0, 0.6))
            pip_h = float(rng.uniform(0.6, 0.99))
            if not drop_heldout_eqtl:
                eq_rows.append((gid, f"var_h_{i % 15}", str(t), beta_h, 0.1, pip_h, 1e-6))
    eq_df = pl.DataFrame(
        eq_rows,
        schema=["gene_id", "variant", "tissue", "beta", "se", "pip", "pvalue"],
        orient="row",
    )
    if disease == "t2d":
        eq_df.write_parquet(overlay_dir / "eqtl_r8_highpip_edges.parquet")
    else:
        eq_df.write_parquet(overlay_dir / "eqtl_ad_highpip_edges.parquet")

    # gnomAD parquet
    gn_data: Dict[str, object] = {"gene": symbols, "gene_id": gene_ids}
    for c in GN_COLS:
        vals = rng.normal(0.5, 0.25, size=n_genes).astype(np.float64)
        for i, gid in enumerate(gene_ids):
            if gid in perturb_set:
                vals[i] += 25.0
        gn_data[c] = vals
    gn_df = pl.DataFrame(gn_data)
    gnomad_path = overlay_dir / "gnomad_v41_primekg_genes.parquet"
    gn_df.write_parquet(gnomad_path)

    # Pan-UKBB parquet (for T2D)
    if disease == "t2d":
        csa_miss = rng.uniform(0.0, 1.0, size=n_genes).astype(np.float64)
        csa_miss[0] = -0.1  # test outlier clipping
        pan_data: Dict[str, object] = {
            "gene_id": gene_ids,
            "n_vars_eur": rng.integers(5, 100, size=n_genes).astype(np.float64),
            "csa_missing_frac": csa_miss,
            "max_nlp_eur": rng.uniform(0.5, 10.0, size=n_genes),
            "mean_nlp_eur": rng.uniform(0.1, 3.0, size=n_genes),
            "n_sig_eur_1e3": rng.integers(0, 10, size=n_genes).astype(np.float64),
            "eur_lead_beta": rng.normal(0.0, 0.2, size=n_genes),
            "eur_lead_se": rng.uniform(0.05, 0.3, size=n_genes),
            "eur_lead_af_case": rng.uniform(0.05, 0.5, size=n_genes),
            "sh_eur_beta": rng.normal(0.0, 0.3, size=n_genes),
            "sh_eur_se": rng.uniform(0.05, 0.2, size=n_genes),
            "sh_csa_beta": rng.normal(0.0, 0.3, size=n_genes),
            "sh_csa_se": rng.uniform(0.05, 0.2, size=n_genes),
            "sh_eur_csa_sign_conflict": rng.integers(0, 2, size=n_genes),
        }
        for col in [
            "n_vars_eur", "csa_missing_frac", "max_nlp_eur", "mean_nlp_eur",
            "n_sig_eur_1e3", "eur_lead_beta", "eur_lead_se", "eur_lead_af_case",
        ]:
            arr = np.array(pan_data[col], dtype=np.float64)
            for i, gid in enumerate(gene_ids):
                if gid in perturb_set:
                    arr[i] = 0.99 if col == "csa_missing_frac" else arr[i] + 50.0
            pan_data[col] = arr
        pl.DataFrame(pan_data).write_parquet(overlay_dir / "pan_ukbb_t2d_gene_eur_csa.parquet")

    # PrimeKG nodes.csv + edges.csv (include direct disease node to verify stripping + context nodes)
    node_rows = []
    for i, sym in enumerate(symbols):
        node_rows.append((str(i), sym, "gene/protein"))
    # Direct target disease node (must be stripped)
    target_dis_idx = str(n_genes)
    target_dis_name = "type 2 diabetes mellitus" if disease == "t2d" else "Alzheimer disease"
    node_rows.append((target_dis_idx, target_dis_name, "disease"))
    # 12 non-target context nodes (disease/pathway/drug)
    ctx_ids = []
    ctx_types = ["disease", "pathway", "drug"]
    for c in range(12):
        cid = str(n_genes + 1 + c)
        ctx_ids.append(cid)
        node_rows.append((cid, f"Context_Node_{c}", ctx_types[c % 3]))
    pl.DataFrame(node_rows, schema=["node_index", "node_name", "node_type"], orient="row").write_csv(
        primekg_dir / "nodes.csv"
    )

    edge_rows = []
    # Direct target disease edges (must be stripped)
    for i in range(10):
        edge_rows.append(("disease_protein", "associated with", target_dis_idx, str(i)))
    # PPI edges
    for i in range(n_genes - 1):
        edge_rows.append(("protein_protein", "ppi", str(i), str(i + 1)))
    # Context edges: connect each context node to 18 genes
    for c, cid in enumerate(ctx_ids):
        for g in range(c, n_genes, 5):
            edge_rows.append(("context_rel", "context", cid, str(g)))
    pl.DataFrame(
        edge_rows, schema=["relation", "display_relation", "x_index", "y_index"], orient="row"
    ).write_csv(primekg_dir / "edges.csv")

    # GTEx v10 matrix
    gtex_tissues = sorted(set(eqtl_to_gtex.values())) + EXTRA_GTEX_TISSUES
    tpm_mat = rng.uniform(0.1, 20.0, size=(n_genes, len(gtex_tissues))).astype(np.float32)
    for i, gid in enumerate(gene_ids):
        if gid in perturb_set:
            tpm_mat[i, :] += 500.0
    if perturb_heldout_gtex:
        obs_gtex = {eqtl_to_gtex[t] for t in obs_tissues}
        heldout_only_gtex = {eqtl_to_gtex[t] for t in heldout_tissues} - obs_gtex
        for col_idx, t_name in enumerate(gtex_tissues):
            if t_name in heldout_only_gtex:
                tpm_mat[:, col_idx] = tpm_mat[:, col_idx] * 20.0 + 100.0
    _write_gtex_gct_gz(gtex_path, gene_ids, symbols, gtex_tissues, tpm_mat)

    # ESM-2 lookup
    esm2_map: Dict[str, np.ndarray] = {}
    for gid in gene_ids:
        vec = rng.normal(0.0, 1.0, size=64).astype(np.float16)
        if gid in perturb_set:
            vec = (vec.astype(np.float32) + 40.0).astype(np.float16)
        esm2_map[gid] = vec

    return {
        "overlay_dir": overlay_dir,
        "primekg_dir": primekg_dir,
        "gtex_path": gtex_path,
        "gnomad_path": gnomad_path,
        "esm2_map": esm2_map,
    }


def _make_oracle(kind: str, fx: Dict[str, object], seed: int = 42, max_genes: int = 60, esm2_pca_dim: int = 8):
    common = dict(seed=seed, max_genes=max_genes, num_candidates=10, num_cal_genes=10)
    if kind == "t2d_v4":
        return RealT2Dv4Oracle(
            overlay_dir=fx["overlay_dir"],
            primekg_dir=fx["primekg_dir"],
            gtex_path=fx["gtex_path"],
            esm2_map=fx["esm2_map"],
            esm2_pca_dim=esm2_pca_dim,
            **common,
        )
    if kind == "ad_v4":
        return RealADv4Oracle(
            ad_overlay_dir=fx["overlay_dir"],
            gnomad_path=fx["gnomad_path"],
            primekg_dir=fx["primekg_dir"],
            gtex_path=fx["gtex_path"],
            esm2_map=fx["esm2_map"],
            esm2_pca_dim=esm2_pca_dim,
            **common,
        )
    if kind == "t2d_v3":
        return RealT2DPrimeKGReplayOracle(
            overlay_dir=fx["overlay_dir"],
            primekg_dir=fx["primekg_dir"],
            gtex_path=fx["gtex_path"],
            **common,
        )
    if kind == "ad_v3":
        return RealADPrimeKGReplayOracle(
            ad_overlay_dir=fx["overlay_dir"],
            gnomad_path=fx["gnomad_path"],
            primekg_dir=fx["primekg_dir"],
            gtex_path=fx["gtex_path"],
            **common,
        )
    if kind == "t2d_v1":
        return RealT2DProxyReplayOracle(
            overlay_dir=fx["overlay_dir"],
            **common,
        )
    raise ValueError(kind)


@pytest.mark.parametrize(
    "kind,disease",
    [
        ("t2d_v4", "t2d"),
        ("ad_v4", "ad"),
        ("t2d_v3", "t2d"),
        ("ad_v3", "ad"),
        ("t2d_v1", "t2d"),
    ],
)
def test_score_2612_and_heldout_eqtl_invariance(tmp_path: Path, kind: str, disease: str):
    """Mutating score_2612 or removing held-out tissue eQTL rows must NOT alter universe, PrimeKG edges, or obs features."""
    fx_base = _build_synthetic_fixture(tmp_path / "base", disease=disease)
    fx_2612 = _build_synthetic_fixture(tmp_path / "mut2612", disease=disease, mutate_score_2612=True)
    fx_nohid = _build_synthetic_fixture(tmp_path / "nohid", disease=disease, drop_heldout_eqtl=True)

    o_base = _make_oracle(kind, fx_base)
    o_2612 = _make_oracle(kind, fx_2612)
    o_nohid = _make_oracle(kind, fx_nohid)

    # Canonical ascending Ensembl ID ordering with no duplicates
    assert o_base.gene_ids == sorted(set(o_base.gene_ids))

    for other in (o_2612, o_nohid):
        assert o_base.gene_ids == other.gene_ids
        assert o_base.gene_symbols == other.gene_symbols
        np.testing.assert_array_equal(o_base.train_genes, other.train_genes)
        np.testing.assert_array_equal(o_base.cal_genes, other.cal_genes)
        np.testing.assert_array_equal(o_base.cand_genes, other.cand_genes)
        np.testing.assert_array_equal(o_base.node_features, other.node_features)
        np.testing.assert_array_equal(o_base.node_ancestry, other.node_ancestry)
        np.testing.assert_array_equal(o_base.label_2609, other.label_2609)
        np.testing.assert_array_equal(o_base.obs_edges_0.src, other.obs_edges_0.src)
        np.testing.assert_array_equal(o_base.obs_edges_0.dst, other.obs_edges_0.dst)
        np.testing.assert_array_equal(o_base.obs_edges_0.sign, other.obs_edges_0.sign)
        if hasattr(o_base, "primekg_meta"):
            assert o_base.primekg_meta["ctx_edges"] == other.primekg_meta["ctx_edges"]
            assert o_base.primekg_meta["ppi_pairs"] == other.primekg_meta["ppi_pairs"]


@pytest.mark.parametrize(
    "kind,disease",
    [
        ("t2d_v4", "t2d"),
        ("ad_v4", "ad"),
        ("t2d_v3", "t2d"),
        ("ad_v3", "ad"),
        ("t2d_v1", "t2d"),
    ],
)
def test_cal_and_cand_feature_perturbation_invariance(tmp_path: Path, kind: str, disease: str):
    """Mutating features on cal_genes and cand_genes must NOT change train_genes, obs tissues, EUR panel, or ctx nodes."""
    fx_base = _build_synthetic_fixture(tmp_path / "base", disease=disease)
    o_base = _make_oracle(kind, fx_base)

    # Identify exact cal_genes and cand_genes Ensembl IDs to perturb
    eval_idx = np.concatenate([o_base.cal_genes, o_base.cand_genes])
    eval_gene_ids = {o_base.gene_ids[int(i)] for i in eval_idx}

    fx_mut = _build_synthetic_fixture(tmp_path / "mut_eval", disease=disease, perturb_gene_ids=eval_gene_ids)
    o_mut = _make_oracle(kind, fx_mut)

    assert o_base.gene_ids == o_mut.gene_ids
    np.testing.assert_array_equal(o_base.train_genes, o_mut.train_genes)

    # Train gene features, ancestry, and labels must be bit-identical
    np.testing.assert_array_equal(
        o_base.node_features[o_base.train_genes],
        o_mut.node_features[o_mut.train_genes],
    )
    np.testing.assert_array_equal(
        o_base.node_ancestry[o_base.train_genes],
        o_mut.node_ancestry[o_mut.train_genes],
    )

    # Observed tissue nodes must be bit-identical
    obs_tissue_nids = [o_base.tissue_offset + i for i in range(len(o_base.obs_tissues))]
    np.testing.assert_array_equal(
        o_base.node_features[obs_tissue_nids],
        o_mut.node_features[obs_tissue_nids],
    )

    # Held-out tissue nodes must also be invariant to cal/cand gene perturbations
    hid_tissue_nids = [
        o_base.tissue_offset + len(o_base.obs_tissues) + i
        for i in range(len(o_base.heldout_tissues))
    ]
    np.testing.assert_array_equal(
        o_base.node_features[hid_tissue_nids],
        o_mut.node_features[hid_tissue_nids],
    )

    # EUR panel node (T2D) must be bit-identical
    if hasattr(o_base, "eur_panel_id"):
        np.testing.assert_array_equal(
            o_base.node_features[o_base.eur_panel_id],
            o_mut.node_features[o_mut.eur_panel_id],
        )

    # PrimeKG context nodes (v3/v4/AD) must be bit-identical
    if hasattr(o_base, "ctx_offset") and getattr(o_base, "num_ctx_nodes", 0) > 0:
        ctx_slice = slice(o_base.ctx_offset, o_base.ctx_offset + o_base.num_ctx_nodes)
        np.testing.assert_array_equal(
            o_base.node_features[ctx_slice],
            o_mut.node_features[ctx_slice],
        )


@pytest.mark.parametrize(
    "kind,disease",
    [
        ("t2d_v4", "t2d"),
        ("ad_v4", "ad"),
        ("t2d_v3", "t2d"),
        ("ad_v3", "ad"),
    ],
)
def test_heldout_gtex_column_perturbation_invariance(tmp_path: Path, kind: str, disease: str):
    """Mutating held-out-only GTEx tissue columns must NOT change train genes, observed tissues, EUR panel, or ctx nodes."""
    fx_base = _build_synthetic_fixture(tmp_path / "base", disease=disease)
    fx_gtex = _build_synthetic_fixture(tmp_path / "mut_gtex", disease=disease, perturb_heldout_gtex=True)

    o_base = _make_oracle(kind, fx_base)
    o_gtex = _make_oracle(kind, fx_gtex)

    np.testing.assert_array_equal(
        o_base.node_features[o_base.train_genes],
        o_gtex.node_features[o_gtex.train_genes],
    )
    obs_tissue_nids = [o_base.tissue_offset + i for i in range(len(o_base.obs_tissues))]
    np.testing.assert_array_equal(
        o_base.node_features[obs_tissue_nids],
        o_gtex.node_features[obs_tissue_nids],
    )
    if hasattr(o_base, "eur_panel_id"):
        np.testing.assert_array_equal(
            o_base.node_features[o_base.eur_panel_id],
            o_gtex.node_features[o_gtex.eur_panel_id],
        )
    if hasattr(o_base, "ctx_offset") and getattr(o_base, "num_ctx_nodes", 0) > 0:
        ctx_slice = slice(o_base.ctx_offset, o_base.ctx_offset + o_base.num_ctx_nodes)
        np.testing.assert_array_equal(
            o_base.node_features[ctx_slice],
            o_gtex.node_features[ctx_slice],
        )


@pytest.mark.parametrize(
    "kind,disease,esm2_start",
    [
        ("t2d_v4", "t2d", 47),
        ("ad_v4", "ad", 39),
    ],
)
def test_heldout_tissue_esm2_populated_and_aligned(
    tmp_path: Path, kind: str, disease: str, esm2_start: int
):
    """Held-out tissue ESM-2 slices must be non-zero and aligned with train_genes ESM-2 statistics."""
    fx = _build_synthetic_fixture(tmp_path / "esm2", disease=disease)
    oracle = _make_oracle(kind, fx, esm2_pca_dim=8)
    core_dim = getattr(oracle, "core_dim", oracle.feature_dim - 4)
    assert core_dim - esm2_start == 8

    tr_esm = oracle.node_features[oracle.train_genes, esm2_start:core_dim]
    tr_scale = float(np.std(tr_esm))
    assert tr_scale > 0.1

    for i in range(len(oracle.heldout_tissues)):
        nid = oracle.tissue_offset + len(oracle.obs_tissues) + i
        vec = oracle.node_features[nid, esm2_start:core_dim]
        assert np.all(np.isfinite(vec))
        assert float(np.linalg.norm(vec)) > 1e-4, f"Held-out tissue {i} has zero ESM-2 slice"
        assert float(np.max(np.abs(vec))) <= 6.0


def test_primekg_fair_context_edge_capping(tmp_path: Path):
    """Context edge capping must allocate edges fairly across context nodes without low-index bias."""
    # Direct unit test on cap_primekg_context_edges
    ranked_ctx = [(f"ctx_{c}", list(range(100))) for c in range(10)]
    ctx_type = {f"ctx_{c}": "pathway" for c in range(10)}
    edges = cap_primekg_context_edges(ranked_ctx, ctx_type, max_ctx_edges=100)
    assert len(edges) == 100
    per_ctx = {}
    for c_idx, g, _ct in edges:
        per_ctx.setdefault(c_idx, []).append(g)
    # Every context node receives 10 edges fairly (none starved!)
    assert len(per_ctx) == 10
    for c_idx, glist in per_ctx.items():
        assert len(glist) == 10
        # Evenly strided across [0..99], so max gene index reaches near the top of the range
        assert max(glist) >= 85

    # End-to-end check on both T2D and AD PrimeKG loaders with tight max_ctx_edges
    fx_t2d = _build_synthetic_fixture(tmp_path / "pkg_t2d", disease="t2d")
    symbols = [f"GENE{i:03d}" for i in range(90)]
    pkg_t2d = load_primekg_stripped_context(fx_t2d["primekg_dir"], symbols, max_ctx_edges=60)
    assert len(pkg_t2d["ctx_edges"]) == 60
    assert len({c for c, _, _ in pkg_t2d["ctx_edges"]}) == pkg_t2d["num_ctx_nodes"]

    fx_ad = _build_synthetic_fixture(tmp_path / "pkg_ad", disease="ad")
    pkg_ad = load_primekg_ad_stripped_context(fx_ad["primekg_dir"], symbols, max_ctx_edges=60)
    assert len(pkg_ad["ctx_edges"]) == 60
    assert len({c for c, _, _ in pkg_ad["ctx_edges"]}) == pkg_ad["num_ctx_nodes"]


def test_aggregate_train_only_fallback_when_no_train_neighbor():
    """Nodes connected only to cal/cand genes must fall back to the train_genes mean."""
    num_genes = 6
    core_dim = 4
    # Nodes: 0..5 genes, 6 obs tissue, 7 heldout tissue, 8 eur panel, 9 ctx node
    feats = np.zeros((10, core_dim), dtype=np.float32)
    train_genes = np.array([0, 1, 2], dtype=np.int64)
    feats[train_genes] = np.array([[1, 2, 3, 4], [3, 4, 5, 6], [5, 6, 7, 8]], dtype=np.float32)
    # cal/cand genes have huge extreme values
    feats[3:6] = 999.0

    # Connect obs tissue 6, eur panel 8, and ctx node 9 ONLY to non-train gene 4
    edges = EdgeArray(
        src=np.array([6, 8], dtype=np.int64),
        dst=np.array([4, 4], dtype=np.int64),
        rel_type=np.array([REL_GENE_TISSUE, REL_GENE_TISSUE], dtype=np.int64),
        ancestry=np.array([0, 0], dtype=np.int64),
        sign=np.array([1.0, 1.0], dtype=np.float32),
        beta=np.array([1.0, 1.0], dtype=np.float32),
    )
    aggregate_train_only_node_features(
        node_features=feats,
        obs_edges_0=edges,
        train_genes=train_genes,
        num_genes=num_genes,
        core_dim=core_dim,
        tissue_to_nid={"obs_t": 6, "hid_t": 7},
        obs_tissues=["obs_t"],
        heldout_tissues=["hid_t"],
        tissue_core_end=core_dim,
        ctx_genes={9: [4, 5]},
        eur_panel_id=8,
        eur_core_end=core_dim,
    )
    expected_mean = np.array([3.0, 4.0, 5.0, 6.0], dtype=np.float32)
    np.testing.assert_allclose(feats[6], expected_mean)
    np.testing.assert_allclose(feats[7], expected_mean)
    np.testing.assert_allclose(feats[8], expected_mean)
    np.testing.assert_allclose(feats[9], expected_mean)


@pytest.mark.parametrize("kind,disease", [("t2d_v4", "t2d"), ("ad_v4", "ad")])
def test_multiseed_cache_reuse_invariance(tmp_path: Path, kind: str, disease: str):
    """Reusing primekg_cache and gtex_cache from seed 1 on seed 2 must match a fresh seed 2 build."""
    fx = _build_synthetic_fixture(tmp_path / "cache", disease=disease)
    o_s1 = _make_oracle(kind, fx, seed=42)
    pkg_c = o_s1.primekg_meta
    gtex_c = load_gtex_v10_matrix(fx["gtex_path"], o_s1.gene_ids)

    if kind == "t2d_v4":
        o_s2_cached = RealT2Dv4Oracle(
            overlay_dir=fx["overlay_dir"],
            primekg_dir=fx["primekg_dir"],
            gtex_path=fx["gtex_path"],
            esm2_map=fx["esm2_map"],
            esm2_pca_dim=8,
            seed=123,
            max_genes=60,
            num_candidates=10,
            num_cal_genes=10,
            primekg_cache=pkg_c,
            gtex_cache=gtex_c,
        )
    else:
        o_s2_cached = RealADv4Oracle(
            ad_overlay_dir=fx["overlay_dir"],
            gnomad_path=fx["gnomad_path"],
            primekg_dir=fx["primekg_dir"],
            gtex_path=fx["gtex_path"],
            esm2_map=fx["esm2_map"],
            esm2_pca_dim=8,
            seed=123,
            max_genes=60,
            num_candidates=10,
            num_cal_genes=10,
            primekg_cache=pkg_c,
            gtex_cache=gtex_c,
        )
    o_s2_fresh = _make_oracle(kind, fx, seed=123)

    assert o_s2_cached.gene_ids == o_s2_fresh.gene_ids
    np.testing.assert_array_equal(o_s2_cached.train_genes, o_s2_fresh.train_genes)
    np.testing.assert_array_equal(o_s2_cached.node_features, o_s2_fresh.node_features)
    np.testing.assert_array_equal(o_s2_cached.obs_edges_0.src, o_s2_fresh.obs_edges_0.src)
    np.testing.assert_array_equal(o_s2_cached.obs_edges_0.dst, o_s2_fresh.obs_edges_0.dst)


@pytest.mark.parametrize(
    "kind,disease",
    [
        ("t2d_v4", "t2d"),
        ("ad_v4", "ad"),
        ("t2d_v3", "t2d"),
        ("ad_v3", "ad"),
        ("t2d_v1", "t2d"),
    ],
)
def test_label_quantile_thresholds_are_train_only(tmp_path: Path, kind: str, disease: str):
    """Perturbing score_2609/score_2612 on cal_genes and cand_genes must not shift train_genes labels."""
    fx_base = _build_synthetic_fixture(tmp_path / "q_base", disease=disease)
    o_base = _make_oracle(kind, fx_base, max_genes=200)

    eval_ids = {o_base.gene_ids[int(i)] for i in np.concatenate([o_base.cal_genes, o_base.cand_genes])}

    # Clone fixture and set extreme score_2609/score_2612 on cal/cand genes only
    fx_mut = _build_synthetic_fixture(tmp_path / "q_mut", disease=disease)
    ot_files = (
        ["ot_t2d_2609_2612_merged.parquet"]
        if disease == "t2d"
        else ["ot_ad_2609_2612_merged.parquet", "ot_ad_2609_2612_v4.parquet"]
    )
    for fname in ot_files:
        p = fx_mut["overlay_dir"] / fname
        df = pl.read_parquet(p).with_columns([
            pl.when(pl.col("targetId").is_in(list(eval_ids))).then(10.0).otherwise(pl.col("score_2609")).alias("score_2609"),
            pl.when(pl.col("targetId").is_in(list(eval_ids))).then(10.0).otherwise(pl.col("score_2612")).alias("score_2612"),
        ])
        df.write_parquet(p)

    o_mut = _make_oracle(kind, fx_mut, max_genes=200)
    assert o_base.gene_ids == o_mut.gene_ids
    np.testing.assert_array_equal(o_base.train_genes, o_mut.train_genes)
    np.testing.assert_array_equal(o_base.label_2609[o_base.train_genes], o_mut.label_2609[o_mut.train_genes])
    np.testing.assert_array_equal(o_base.true_label[o_base.train_genes], o_mut.true_label[o_mut.train_genes])

