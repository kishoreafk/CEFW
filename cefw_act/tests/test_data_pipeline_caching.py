"""Unit tests for shared data loader caching, vectorized parsing, and incremental leakage checks."""

from __future__ import annotations

import gzip
from pathlib import Path
from unittest import mock

import numpy as np
import polars as pl
import pytest
import yaml

from cefw_act.data.proxy_replay_ad import load_primekg_ad_stripped_context
from cefw_act.data.proxy_replay_v3 import (
    load_gtex_v10_matrix,
    load_primekg_stripped_context,
    resolve_cache_dir,
)
from cefw_act.data.proxy_replay_v4 import (
    RealADv4Oracle,
    RealT2Dv4Oracle,
    align_esm2_matrix,
    fit_train_only_esm2_pca,
    load_esm2_lookup,
)
from cefw_act.data.synthetic_oracle import EdgeArray

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_ROOT = REPO_ROOT / "cefw_act" / "cache"


def _reference_load_gtex_v10_matrix(gtex_path: Path, target_ensg_ids: list[str]):
    """Original full-line-split GTEx loader used as ground-truth parity reference."""
    id_to_row = {g: i for i, g in enumerate(target_ensg_ids)}
    with gzip.open(gtex_path, "rt") as f:
        _v = f.readline()
        _dims = f.readline()
        hdr = f.readline().rstrip("\n").split("\t")
        tissues = hdr[2:]
        t_mat = np.zeros((len(target_ensg_ids), len(tissues)), dtype=np.float32)
        for line in f:
            parts = line.rstrip("\n").split("\t")
            ensg = parts[0].split(".")[0]
            r_idx = id_to_row.get(ensg)
            if r_idx is None:
                continue
            vals = np.array([float(x) if x else 0.0 for x in parts[2:]], dtype=np.float32)
            t_mat[r_idx] = np.log1p(np.maximum(vals, 0.0))
    return t_mat, tissues, {t: i for i, t in enumerate(tissues)}


def _reference_primekg_deg_and_edges(
    nodes_path: Path,
    edges_path: Path,
    gene_symbols: list[str],
    disease_regex: str,
):
    """Reference un-filtered Python iter_rows PrimeKG parser for exact parity comparison."""
    nodes = pl.read_csv(nodes_path, infer_schema=False)
    dis_df = nodes.filter(
        (pl.col("node_type") == "disease")
        & pl.col("node_name").str.to_lowercase().str.contains(disease_regex)
    )
    dis_idx = set(dis_df["node_index"].to_list())
    pkg_genes = nodes.filter(pl.col("node_type") == "gene/protein")
    sym_to_pkg = {}
    for row in pkg_genes.select(["node_index", "node_name"]).iter_rows():
        if row[1] not in sym_to_pkg:
            sym_to_pkg[row[1]] = row[0]
    universe_pkg_to_gid = {
        sym_to_pkg[sym]: gid for gid, sym in enumerate(gene_symbols) if sym and sym in sym_to_pkg
    }
    universe_pkg_set = set(universe_pkg_to_gid.keys())
    node_type_map = dict(zip(nodes["node_index"].to_list(), nodes["node_type"].to_list()))

    edges = pl.read_csv(edges_path, infer_schema=False)
    edges_clean = edges.filter(
        (~pl.col("x_index").is_in(list(dis_idx))) & (~pl.col("y_index").is_in(list(dis_idx)))
    )
    deg_types = ["gene/protein", "disease", "pathway", "drug", "biological_process", "anatomy"]
    dt_to_col = {t: i for i, t in enumerate(deg_types)}
    pkg_deg_feats = np.zeros((len(gene_symbols), len(deg_types)), dtype=np.float32)
    ppi_pairs = set()
    ctx_adj: dict[str, list[int]] = {}
    ctx_type: dict[str, str] = {}
    for rel, x_id, y_id in edges_clean.select(["relation", "x_index", "y_index"]).iter_rows():
        in_x = x_id in universe_pkg_set
        in_y = y_id in universe_pkg_set
        if not (in_x or in_y):
            continue
        if in_x:
            gx = universe_pkg_to_gid[x_id]
            ty = node_type_map.get(y_id, "")
            if ty in dt_to_col:
                pkg_deg_feats[gx, dt_to_col[ty]] += 1.0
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
            if tx in dt_to_col:
                pkg_deg_feats[gy, dt_to_col[tx]] += 1.0
            if (not in_x) and tx in ("disease", "pathway", "drug"):
                ctx_adj.setdefault(x_id, []).append(gy)
                ctx_type[x_id] = tx

    ranked_ctx = sorted([(k, v) for k, v in ctx_adj.items() if len(v) >= 4], key=lambda kv: -len(kv[1]))
    ctx_edges = []
    for c_idx, (c_pkg, g_list) in enumerate(ranked_ctx):
        for g in sorted(set(g_list)):
            ctx_edges.append((c_idx, g, ctx_type[c_pkg]))
    return np.log1p(pkg_deg_feats), sorted(ppi_pairs), len(ranked_ctx), ctx_edges


def _write_synthetic_gtex(path: Path) -> None:
    lines = [
        "#1.2\n",
        "5\t3\n",
        "Name\tDescription\tLiver\tPancreas\tWhole_Blood\n",
        "ENSG00000001.5\tG1\t0.0\t12.5\t3.25\n",
        "ENSG00000002.1\tG2\t-1.0\t\t100.0\n",
        "ENSG00000003.9\tG3\t4.0\t5.0\t6.0\n",
        "ENSG99999999.2\tUNMATCHED\t50.0\t60.0\t70.0\n",
        "ENSG00000004\tG4\t1.5\t2.5\t0.0\n",
    ]
    with gzip.open(path, "wt") as fh:
        fh.writelines(lines)


def _write_synthetic_primekg(primekg_dir: Path) -> None:
    primekg_dir.mkdir(parents=True, exist_ok=True)
    nodes_df = pl.DataFrame({
        "node_index": ["1", "2", "3", "4", "5", "10", "11", "12", "20", "21", "22", "23", "30"],
        "node_type": [
            "gene/protein", "gene/protein", "gene/protein", "gene/protein", "gene/protein",
            "disease", "disease", "disease",
            "pathway", "drug", "biological_process", "anatomy",
            "gene/protein",
        ],
        "node_name": [
            "G1", "G2", "G3", "G4", "G_OUTSIDE",
            "type 2 diabetes mellitus", "Alzheimer disease", "hypertension",
            "insulin_signaling", "metformin", "glucose_homeostasis", "pancreas_anat",
            "G_OTHER",
        ],
    })
    nodes_df.write_csv(primekg_dir / "nodes.csv")

    edges_df = pl.DataFrame({
        "relation": [
            "protein_protein",
            "protein_protein",
            "protein_protein",
            "disease_protein",
            "disease_protein",
            "disease_protein",
            "disease_protein",
            "disease_protein",
            "disease_protein",
            "pathway_protein",
            "pathway_protein",
            "pathway_protein",
            "pathway_protein",
            "drug_protein",
            "bp_protein",
            "anatomy_protein",
            "protein_protein",  # neither endpoint in universe
        ],
        "display_relation": ["ppi"] * 17,
        "x_index": ["1", "2", "1", "10", "11", "12", "12", "12", "12", "1", "2", "3", "4", "21", "22", "1", "5"],
        "y_index": ["2", "3", "5", "1", "2", "1", "2", "3", "4", "20", "20", "20", "20", "3", "4", "23", "30"],
    })
    edges_df.write_csv(primekg_dir / "edges.csv")


def test_gtex_parsing_exact_parity_and_disk_cache(tmp_path: Path):
    gtex_file = tmp_path / "synthetic.gct.gz"
    _write_synthetic_gtex(gtex_file)
    target_ids = ["ENSG00000001", "ENSG00000002", "ENSG00000004", "ENSG00000005"]

    ref_mat, ref_tissues, ref_map = _reference_load_gtex_v10_matrix(gtex_file, target_ids)
    cache_dir = tmp_path / "disk_cache"
    got_mat, got_tissues, got_map = load_gtex_v10_matrix(gtex_file, target_ids, cache_dir=cache_dir)

    assert np.array_equal(got_mat, ref_mat)
    assert got_tissues == ref_tissues
    assert got_map == ref_map

    # Verify atomic write left no .tmp files and created exactly one .npz cache file
    cache_files = list(cache_dir.iterdir())
    assert len(cache_files) == 1
    assert cache_files[0].suffix == ".npz"

    # Second load must hit the disk cache without opening the gzip source
    with mock.patch("cefw_act.data.proxy_replay_v3.gzip.open", side_effect=AssertionError("should hit cache")):
        cached_mat, cached_tissues, cached_map = load_gtex_v10_matrix(gtex_file, target_ids, cache_dir=cache_dir)
    assert np.array_equal(cached_mat, ref_mat)
    assert cached_tissues == ref_tissues
    assert cached_map == ref_map


def test_gtex_real_file_parity_if_available():
    real_gtex = CACHE_ROOT / "gtex_v10_median_tpm.gct.gz"
    if not real_gtex.exists():
        pytest.skip("Real GTEx file not present")
    sample_ids = ["ENSG00000223972", "ENSG00000227232", "ENSG00000186092", "ENSG00000000003", "ENSG_MISSING"]
    ref_mat, ref_tissues, ref_map = _reference_load_gtex_v10_matrix(real_gtex, sample_ids)
    got_mat, got_tissues, got_map = load_gtex_v10_matrix(real_gtex, sample_ids)
    assert np.array_equal(got_mat, ref_mat)
    assert got_tissues == ref_tissues
    assert got_map == ref_map


def test_primekg_t2d_and_ad_polars_filtering_parity_and_disk_cache(tmp_path: Path):
    pkg_dir = tmp_path / "primekg"
    _write_synthetic_primekg(pkg_dir)
    gene_symbols = ["G1", "G2", "G3", "G4"]
    cache_dir = tmp_path / "pkg_cache"

    # T2D stripped context
    res_t2d = load_primekg_stripped_context(pkg_dir, gene_symbols, cache_dir=cache_dir)
    ref_deg, ref_ppi, ref_nctx, ref_ctx = _reference_primekg_deg_and_edges(
        pkg_dir / "nodes.csv",
        pkg_dir / "edges.csv",
        gene_symbols,
        r"type 2 diabetes|type ii diabetes|diabetes mellitus.*type 2|t2d",
    )
    assert res_t2d["n_stripped_t2d_edges"] == 1
    assert np.array_equal(res_t2d["pkg_deg_feats"], ref_deg)
    assert res_t2d["ppi_pairs"] == ref_ppi
    assert res_t2d["num_ctx_nodes"] == ref_nctx
    assert res_t2d["ctx_edges"] == ref_ctx

    # Disk cache hit on T2D PrimeKG (no CSV read)
    with mock.patch("cefw_act.data.proxy_replay_v3.pl.read_csv", side_effect=AssertionError("should hit cache")):
        res_t2d_cached = load_primekg_stripped_context(pkg_dir, gene_symbols, cache_dir=cache_dir)
    assert np.array_equal(res_t2d_cached["pkg_deg_feats"], ref_deg)
    assert res_t2d_cached["ppi_pairs"] == ref_ppi
    assert res_t2d_cached["ctx_edges"] == ref_ctx

    # AD stripped context
    res_ad = load_primekg_ad_stripped_context(pkg_dir, gene_symbols, cache_dir=cache_dir)
    ref_deg_ad, ref_ppi_ad, ref_nctx_ad, ref_ctx_ad = _reference_primekg_deg_and_edges(
        pkg_dir / "nodes.csv",
        pkg_dir / "edges.csv",
        gene_symbols,
        r"alzheimer",
    )
    assert res_ad["n_stripped_ad_edges"] == 1
    assert np.array_equal(res_ad["pkg_deg_feats"], ref_deg_ad)
    assert res_ad["ppi_pairs"] == ref_ppi_ad
    assert res_ad["num_ctx_nodes"] == ref_nctx_ad
    assert res_ad["ctx_edges"] == ref_ctx_ad

    with mock.patch("cefw_act.data.proxy_replay_ad.pl.read_csv", side_effect=AssertionError("should hit cache")):
        res_ad_cached = load_primekg_ad_stripped_context(pkg_dir, gene_symbols, cache_dir=cache_dir)
    assert np.array_equal(res_ad_cached["pkg_deg_feats"], ref_deg_ad)
    assert res_ad_cached["ppi_pairs"] == ref_ppi_ad


def test_esm2_pca_alignment_reuse_train_only_isolation_and_fallback():
    rng = np.random.default_rng(7)
    gene_ids = [f"ENSG{i:06d}" for i in range(60)]
    esm2_map = {g: rng.standard_normal(48).astype(np.float16) for g in gene_ids[:55]}
    train_genes = np.arange(0, 40, dtype=np.int64)

    out_direct, cov_direct = fit_train_only_esm2_pca(
        gene_ids, train_genes, esm2_map, n_components=8, seed=42, use_gpu=False
    )
    aligned = align_esm2_matrix(gene_ids, esm2_map)
    out_aligned, cov_aligned = fit_train_only_esm2_pca(
        gene_ids, train_genes, esm2_map, n_components=8, seed=42, aligned_esm2=aligned, use_gpu=False
    )
    assert cov_direct == cov_aligned
    assert np.array_equal(out_direct, out_aligned)

    # Strict train-only isolation: perturbing a candidate gene must NOT alter training gene projections
    esm2_perturbed = dict(esm2_map)
    esm2_perturbed[gene_ids[45]] = np.full(48, 999.0, dtype=np.float16)
    out_pert, _ = fit_train_only_esm2_pca(
        gene_ids, train_genes, esm2_perturbed, n_components=8, seed=42, use_gpu=False
    )
    assert np.array_equal(out_direct[train_genes], out_pert[train_genes])

    # Fallback when n_components exceeds matrix rank (small D=6, n_components=12)
    small_map = {g: rng.standard_normal(6).astype(np.float16) for g in gene_ids}
    out_small, cov_small = fit_train_only_esm2_pca(
        gene_ids, train_genes, small_map, n_components=12, seed=42, use_gpu=True
    )
    assert cov_small == 1.0
    assert out_small.shape == (60, 12)
    assert np.all(out_small[:, 6:] == 0.0)


def _make_stub_primekg_for_genes(gene_symbols: list[str]) -> dict:
    n = len(gene_symbols)
    deg = np.zeros((n, 6), dtype=np.float32)
    deg[:, 0] = np.linspace(0.0, 3.0, n, dtype=np.float32)
    ppi = [(i, i + 1) for i in range(0, min(n - 1, 20))]
    ctx_edges = [(0, i, "pathway") for i in range(min(n, 10))]
    return {
        "n_raw_edges": 100,
        "n_stripped_t2d_edges": 1,
        "n_stripped_ad_edges": 1,
        "genes_matched_primekg": n,
        "pkg_deg_feats": deg,
        "ppi_pairs": ppi,
        "num_ctx_nodes": 1,
        "ctx_edges": ctx_edges,
    }


def _assert_oracles_equal(a, b) -> None:
    assert a.gene_ids == b.gene_ids
    assert a.gene_symbols == b.gene_symbols
    assert a.feature_dim == b.feature_dim
    assert a.esm2_coverage == b.esm2_coverage
    assert np.array_equal(a.cand_genes, b.cand_genes)
    assert np.array_equal(a.cal_genes, b.cal_genes)
    assert np.array_equal(a.train_genes, b.train_genes)
    assert np.array_equal(a.node_type, b.node_type)
    assert np.array_equal(a.node_ancestry, b.node_ancestry)
    assert np.allclose(a.node_features, b.node_features, atol=1e-6)
    assert np.array_equal(a.true_label, b.true_label)
    assert np.array_equal(a.label_2609, b.label_2609)
    assert np.array_equal(a.obs_edges_0.src, b.obs_edges_0.src)
    assert np.array_equal(a.obs_edges_0.dst, b.obs_edges_0.dst)
    assert np.array_equal(a.obs_edges_0.rel_type, b.obs_edges_0.rel_type)
    assert np.array_equal(a.obs_edges_0.ancestry, b.obs_edges_0.ancestry)
    assert np.allclose(a.obs_edges_0.sign, b.obs_edges_0.sign)
    assert np.allclose(a.obs_edges_0.beta, b.obs_edges_0.beta)
    assert np.array_equal(a._q_src, b._q_src)
    assert np.array_equal(a._q_dst, b._q_dst)
    assert np.array_equal(a._q_rel, b._q_rel)
    assert np.array_equal(a._q_anc, b._q_anc)
    assert np.array_equal(a._oracle_outcome, b._oracle_outcome)
    assert np.allclose(a._oracle_beta, b._oracle_beta)
    assert np.array_equal(a._oracle_is_witness, b._oracle_is_witness)


def _check_incremental_leakage(oracle) -> None:
    # Base state is clean
    oracle.assert_no_leakage()
    oracle.assert_no_leakage(full_check=True)
    assert oracle._base_leakage_checked is True
    assert len(oracle._obs_keys_added) == 0

    # Query a non-null edge and verify incremental + full checks pass
    non_null_idx = np.where(oracle._oracle_outcome != 0)[0]
    assert len(non_null_idx) >= 2
    q_first = non_null_idx[:1]
    oracle.query(q_first)
    assert len(oracle._obs_keys_added) == 1
    oracle.assert_no_leakage()
    oracle.assert_no_leakage(full_check=True)

    # Inject a leaked unmeasured query key into _obs_keys_added -> incremental check must fail
    leaked_idx = int(non_null_idx[1])
    leaked_key = oracle._q_keys[leaked_idx]
    oracle._obs_keys_added.add(leaked_key)
    with pytest.raises(AssertionError, match="LEAKAGE DETECTED"):
        oracle.assert_no_leakage(full_check=False)

    # Reset clears _obs_keys_added and restores clean state
    oracle.reset_closed_loop()
    assert len(oracle._obs_keys_added) == 0
    oracle.assert_no_leakage()

    # Inject a leaked edge directly into obs_edges -> full_check=True must catch it
    leaked_edge = EdgeArray(
        src=np.array([leaked_key[0]], dtype=np.int64),
        dst=np.array([leaked_key[1]], dtype=np.int64),
        rel_type=np.array([leaked_key[2]], dtype=np.int64),
        ancestry=np.array([leaked_key[3]], dtype=np.int64),
        sign=np.array([1.0], dtype=np.float32),
        beta=np.array([0.5], dtype=np.float32),
    )
    oracle.obs_edges = oracle.obs_edges.concat(leaked_edge)
    with pytest.raises(AssertionError, match="LEAKAGE DETECTED"):
        oracle.assert_no_leakage(full_check=True)
    oracle.reset_closed_loop()


def test_t2d_v4_oracle_overlay_cache_parity_and_leakage():
    overlay_dir = CACHE_ROOT / "faim_overlays"
    gtex_path = CACHE_ROOT / "gtex_v10_median_tpm.gct.gz"
    esm2_dir = CACHE_ROOT / "esm2_650m"
    if not (overlay_dir.exists() and gtex_path.exists()):
        pytest.skip("T2D overlay/GTEx cache files not present")

    esm2_map = load_esm2_lookup(esm2_dir) if esm2_dir.exists() else None
    stub_pkg = _make_stub_primekg_for_genes(["G"] * 1000)

    base = RealT2Dv4Oracle(
        overlay_dir=overlay_dir,
        primekg_dir=CACHE_ROOT / "primekg_meta",
        gtex_path=gtex_path,
        esm2_map=esm2_map,
        esm2_pca_dim=16 if esm2_map is not None else 0,
        seed=42,
        max_genes=1000,
        num_candidates=100,
        num_cal_genes=150,
        primekg_cache=stub_pkg,
    )
    assert hasattr(base, "gtex_cache")
    assert hasattr(base, "overlay_cache")

    # Seed 123: cold vs warm (reusing gtex_cache + overlay_cache)
    cold_123 = RealT2Dv4Oracle(
        overlay_dir=overlay_dir,
        primekg_dir=CACHE_ROOT / "primekg_meta",
        gtex_path=gtex_path,
        esm2_map=esm2_map,
        esm2_pca_dim=16 if esm2_map is not None else 0,
        seed=123,
        max_genes=1000,
        num_candidates=100,
        num_cal_genes=150,
        primekg_cache=stub_pkg,
    )
    with mock.patch("cefw_act.data.proxy_replay_v4.pl.read_parquet", side_effect=AssertionError("should not re-read parquet")):
        warm_123 = RealT2Dv4Oracle(
            overlay_dir=overlay_dir,
            primekg_dir=CACHE_ROOT / "primekg_meta",
            gtex_path=gtex_path,
            esm2_map=esm2_map,
            esm2_pca_dim=16 if esm2_map is not None else 0,
            seed=123,
            max_genes=1000,
            num_candidates=100,
            num_cal_genes=150,
            primekg_cache=stub_pkg,
            gtex_cache=base.gtex_cache,
            overlay_cache=base.overlay_cache,
        )
    _assert_oracles_equal(cold_123, warm_123)

    # oracle_no_esm reusing overlay_cache built with esm2_map
    cold_no_esm = RealT2Dv4Oracle(
        overlay_dir=overlay_dir,
        primekg_dir=CACHE_ROOT / "primekg_meta",
        gtex_path=gtex_path,
        esm2_map=None,
        esm2_pca_dim=0,
        seed=123,
        max_genes=1000,
        num_candidates=100,
        num_cal_genes=150,
        primekg_cache=stub_pkg,
        gtex_cache=base.gtex_cache,
    )
    with mock.patch("cefw_act.data.proxy_replay_v4.pl.read_parquet", side_effect=AssertionError("should not re-read parquet")):
        warm_no_esm = RealT2Dv4Oracle(
            overlay_dir=overlay_dir,
            primekg_dir=CACHE_ROOT / "primekg_meta",
            gtex_path=gtex_path,
            esm2_map=None,
            esm2_pca_dim=0,
            seed=123,
            max_genes=1000,
            num_candidates=100,
            num_cal_genes=150,
            primekg_cache=stub_pkg,
            gtex_cache=base.gtex_cache,
            overlay_cache=base.overlay_cache,
        )
    _assert_oracles_equal(cold_no_esm, warm_no_esm)
    _check_incremental_leakage(warm_123)


def test_ad_v4_oracle_overlay_cache_parity_and_leakage():
    ad_overlay_dir = CACHE_ROOT / "ad_overlays"
    gnomad_path = CACHE_ROOT / "faim_overlays" / "gnomad_v41_primekg_genes.parquet"
    gtex_path = CACHE_ROOT / "gtex_v10_median_tpm.gct.gz"
    if not (ad_overlay_dir.exists() and gnomad_path.exists() and gtex_path.exists()):
        pytest.skip("AD overlay/gnomAD/GTEx cache files not present")

    stub_pkg = _make_stub_primekg_for_genes(["G"] * 1000)
    base = RealADv4Oracle(
        ad_overlay_dir=ad_overlay_dir,
        gnomad_path=gnomad_path,
        primekg_dir=CACHE_ROOT / "primekg_meta",
        gtex_path=gtex_path,
        esm2_map=None,
        esm2_pca_dim=0,
        seed=42,
        max_genes=1000,
        num_candidates=100,
        num_cal_genes=150,
        primekg_cache=stub_pkg,
    )
    assert hasattr(base, "gtex_cache")
    assert hasattr(base, "overlay_cache")

    cold_123 = RealADv4Oracle(
        ad_overlay_dir=ad_overlay_dir,
        gnomad_path=gnomad_path,
        primekg_dir=CACHE_ROOT / "primekg_meta",
        gtex_path=gtex_path,
        esm2_map=None,
        esm2_pca_dim=0,
        seed=123,
        max_genes=1000,
        num_candidates=100,
        num_cal_genes=150,
        primekg_cache=stub_pkg,
    )
    with mock.patch("cefw_act.data.proxy_replay_v4.pl.read_parquet", side_effect=AssertionError("should not re-read parquet")):
        warm_123 = RealADv4Oracle(
            ad_overlay_dir=ad_overlay_dir,
            gnomad_path=gnomad_path,
            primekg_dir=CACHE_ROOT / "primekg_meta",
            gtex_path=gtex_path,
            esm2_map=None,
            esm2_pca_dim=0,
            seed=123,
            max_genes=1000,
            num_candidates=100,
            num_cal_genes=150,
            primekg_cache=stub_pkg,
            gtex_cache=base.gtex_cache,
            overlay_cache=base.overlay_cache,
        )
    _assert_oracles_equal(cold_123, warm_123)
    _check_incremental_leakage(warm_123)


def test_cache_dir_resolution_and_portable_yaml(monkeypatch, tmp_path: Path):
    cfg_path = REPO_ROOT / "cefw_act" / "configs" / "proxy_replay.yaml"
    cfg = yaml.safe_load(cfg_path.read_text())
    assert cfg["data"]["cache_dir"] == "cache/proxy_replay"
    assert "/home/antigravity" not in cfg_path.read_text()

    monkeypatch.delenv("CEFW_CACHE_DIR", raising=False)
    assert resolve_cache_dir(cfg=cfg) == Path("cache/proxy_replay")
    assert resolve_cache_dir() == Path("cache/proxy_replay")

    env_dir = tmp_path / "env_cache"
    monkeypatch.setenv("CEFW_CACHE_DIR", str(env_dir))
    assert resolve_cache_dir(cfg=cfg) == env_dir
    assert resolve_cache_dir(cache_dir=tmp_path / "explicit", cfg=cfg) == tmp_path / "explicit"

    # CEFW_CACHE_DIR automatically activates disk caching in load_gtex_v10_matrix
    gtex_file = tmp_path / "env_test.gct.gz"
    _write_synthetic_gtex(gtex_file)
    load_gtex_v10_matrix(gtex_file, ["ENSG00000001"])
    assert len(list(env_dir.glob("gtex_v10_*.npz"))) == 1
