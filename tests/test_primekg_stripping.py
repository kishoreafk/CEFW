"""Unit tests for PrimeKG MONDO disease-family and 2-hop drug stripping."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np
import polars as pl
import pytest

from cefw_act.data.primekg_strip import (
    AD_MONDO_IDS,
    AD_NAME_REGEX,
    T2D_EXCLUDE_REGEX,
    T2D_MONDO_IDS,
    T2D_NAME_REGEX,
    extract_mondo_tokens,
    match_disease_nodes,
)
from cefw_act.data.proxy_replay_ad import load_primekg_ad_stripped_context
from cefw_act.data.proxy_replay_v3 import load_primekg_stripped_context


def _write_primekg(
    tmp_path: Path,
    nodes_rows: List[Tuple[str, str, str, str, str]],
    edges_rows: List[Tuple[str, str, str, str]],
) -> Path:
    nodes_df = pl.DataFrame(
        nodes_rows,
        schema=["node_index", "node_id", "node_type", "node_name", "node_source"],
        orient="row",
    )
    edges_df = pl.DataFrame(
        edges_rows,
        schema=["relation", "display_relation", "x_index", "y_index"],
        orient="row",
    )
    nodes_df.write_csv(tmp_path / "nodes.csv")
    edges_df.write_csv(tmp_path / "edges.csv")
    return tmp_path


def test_extract_mondo_tokens_handles_grouped_and_padded():
    assert extract_mondo_tokens("5148") == {"5148"}
    assert extract_mondo_tokens("MONDO:0004975") == {"4975"}
    assert extract_mondo_tokens("14488_11027_11072_11363_11955") == {
        "14488",
        "11027",
        "11072",
        "11363",
        "11955",
    }
    assert extract_mondo_tokens("11913_7088_4975_100088") == {
        "11913",
        "7088",
        "4975",
        "100088",
    }
    assert extract_mondo_tokens("") == set()
    assert extract_mondo_tokens(None) == set()


def test_t2d_matcher_mondo_grouped_phenotypes_and_insipidus_guard():
    nodes = pl.DataFrame(
        [
            # Matched by MONDO / MONDO_grouped ID even with opaque node_name
            ("d1", "5148", "disease", "opaque metabolic trait A", "MONDO"),
            ("d2", "14488_11027_11072_11363_11955", "disease", "opaque grouped trait B", "MONDO_grouped"),
            # Matched by expanded phenotype regexes
            ("d3", "999901", "disease", "Noninsulin-dependent diabetes", "MONDO"),
            ("d4", "999902", "disease", "diabetes mellitus (disease)", "MONDO"),
            ("d5", "999903", "disease", "severe insulin resistance syndrome", "MONDO"),
            ("d6", "999904", "disease", "prediabetes syndrome", "MONDO"),
            ("d7", "999905", "disease", "postprandial hyperglycemia", "MONDO"),
            # Must NOT match: diabetes insipidus variants, hyperglycinuria, unrelated
            ("d_keep1", "4782", "disease", "diabetes insipidus", "MONDO"),
            ("d_keep2", "19846_15790", "disease", "central diabetes insipidus", "MONDO_grouped"),
            ("d_keep3", "7677", "disease", "hyperglycinuria (disease)", "MONDO"),
            ("d_keep4", "999999", "disease", "asthma", "MONDO"),
            # Non-disease row with matching text must NOT match
            ("g1", "5148", "gene/protein", "diabetes mellitus gene", "NCBI"),
        ],
        schema=["node_index", "node_id", "node_type", "node_name", "node_source"],
        orient="row",
    )

    matched_idx, _ = match_disease_nodes(
        nodes,
        mondo_ids=T2D_MONDO_IDS,
        name_regex=T2D_NAME_REGEX,
        exclude_regex=T2D_EXCLUDE_REGEX,
    )
    assert matched_idx == {"d1", "d2", "d3", "d4", "d5", "d6", "d7"}


def test_ad_matcher_mondo_grouped_and_related_phenotypes():
    nodes = pl.DataFrame(
        [
            # Matched by MONDO_grouped token 4975 even with opaque node_name
            ("a1", "11913_7088_4975_100088", "disease", "opaque neurodegenerative trait", "MONDO_grouped"),
            # Matched by expanded phenotype regexes
            ("a2", "888801", "disease", "vascular dementia", "MONDO"),
            ("a3", "888802", "disease", "primary tauopathy", "MONDO"),
            ("a4", "888803", "disease", "systemic amyloidosis", "MONDO"),
            ("a5", "888804", "disease", "cerebral amyloid angiopathy", "MONDO"),
            # Must NOT match
            ("a_keep1", "888899", "disease", "rheumatoid arthritis", "MONDO"),
            ("a_keep2", "19463", "disease", "non-amyloid monoclonal immunoglobulin deposition disease", "MONDO"),
        ],
        schema=["node_index", "node_id", "node_type", "node_name", "node_source"],
        orient="row",
    )

    matched_idx, _ = match_disease_nodes(
        nodes,
        mondo_ids=AD_MONDO_IDS,
        name_regex=AD_NAME_REGEX,
    )
    assert matched_idx == {"a1", "a2", "a3", "a4", "a5"}


def test_t2d_loader_strips_2hop_drugs_retains_unrelated_and_is_deterministic(tmp_path: Path):
    gene_symbols = ["G0", "G1", "G2", "G3", "G4"]
    nodes_rows = [
        ("g0", "100", "gene/protein", "G0", "NCBI"),
        ("g1", "101", "gene/protein", "G1", "NCBI"),
        ("g2", "102", "gene/protein", "G2", "NCBI"),
        ("g3", "103", "gene/protein", "G3", "NCBI"),
        ("g4", "104", "gene/protein", "G4", "NCBI"),
        # Stripped diseases: MONDO_grouped + phenotype regex
        ("dis_t2d_grp", "14488_11027_11072_11363_11955", "disease", "grouped metabolic condition", "MONDO_grouped"),
        ("dis_ir", "999903", "disease", "insulin resistance syndrome", "MONDO"),
        # Retained diseases: diabetes insipidus + unrelated disease linked by disease_disease
        ("dis_di", "4782", "disease", "diabetes insipidus", "MONDO"),
        ("dis_unrel", "999999", "disease", "asthma", "MONDO"),
        # 2-hop drugs linked to stripped diseases
        ("drug_metformin", "DB00331", "drug", "Metformin", "DrugBank"),
        ("drug_pio", "DB01132", "drug", "Pioglitazone", "DrugBank"),
        # Unrelated drug and pathway
        ("drug_unrel", "DB99999", "drug", "Albuterol", "DrugBank"),
        ("pw_1", "PW1", "pathway", "Glycolysis", "REACTOME"),
    ]

    edges_rows = [
        # Direct disease -> gene edges (stripped)
        ("disease_protein", "associated with", "dis_t2d_grp", "g0"),
        ("disease_protein", "associated with", "dis_ir", "g1"),
        # disease_disease edge between stripped and unrelated disease:
        # edge is stripped, but dis_unrel itself MUST NOT be stripped (no blind expansion)
        ("disease_disease", "parent-child", "dis_t2d_grp", "dis_unrel"),
        # Drug -> stripped disease edges (both directions)
        ("indication", "indication", "drug_metformin", "dis_t2d_grp"),
        ("indication", "indication", "dis_ir", "drug_pio"),
        # 2-hop stripped drug -> gene edges (4 genes each so they would enter ranked_ctx if leaked!)
        ("drug_protein", "target", "drug_metformin", "g0"),
        ("drug_protein", "target", "drug_metformin", "g1"),
        ("drug_protein", "target", "drug_metformin", "g2"),
        ("drug_protein", "target", "drug_metformin", "g3"),
        ("drug_protein", "target", "drug_pio", "g1"),
        ("drug_protein", "target", "drug_pio", "g2"),
        ("drug_protein", "target", "drug_pio", "g3"),
        ("drug_protein", "target", "drug_pio", "g4"),
        # Unrelated drug -> gene edges (4 genes -> retained in ctx_edges and pkg_deg_feats[:, 3])
        ("drug_protein", "target", "drug_unrel", "g0"),
        ("drug_protein", "target", "drug_unrel", "g2"),
        ("drug_protein", "target", "drug_unrel", "g3"),
        ("drug_protein", "target", "drug_unrel", "g4"),
        # Unrelated disease and diabetes insipidus -> gene edges (4 genes -> retained)
        ("disease_protein", "associated with", "dis_di", "g0"),
        ("disease_protein", "associated with", "dis_di", "g1"),
        ("disease_protein", "associated with", "dis_di", "g2"),
        ("disease_protein", "associated with", "dis_di", "g3"),
        ("disease_protein", "associated with", "dis_unrel", "g0"),
        ("disease_protein", "associated with", "dis_unrel", "g1"),
        ("disease_protein", "associated with", "dis_unrel", "g2"),
        ("disease_protein", "associated with", "dis_unrel", "g3"),
        # Pathway -> gene edges (4 genes -> retained)
        ("pathway_protein", "interacts with", "pw_1", "g0"),
        ("pathway_protein", "interacts with", "pw_1", "g1"),
        ("pathway_protein", "interacts with", "pw_1", "g2"),
        ("pathway_protein", "interacts with", "pw_1", "g3"),
        # PPI edges (retained)
        ("protein_protein", "ppi", "g0", "g1"),
        ("protein_protein", "ppi", "g2", "g4"),
    ]

    pkg_dir = _write_primekg(tmp_path, nodes_rows, edges_rows)

    res1 = load_primekg_stripped_context(pkg_dir, gene_symbols)
    res2 = load_primekg_stripped_context(pkg_dir, gene_symbols)

    # Return schema and shape preserved + new audit keys present
    expected_keys = {
        "n_raw_edges",
        "n_stripped_t2d_edges",
        "t2d_nodes_stripped",
        "n_stripped_drug_nodes",
        "n_stripped_drug_edges",
        "genes_matched_primekg",
        "pkg_deg_feats",
        "ppi_pairs",
        "num_ctx_nodes",
        "ctx_edges",
    }
    assert expected_keys.issubset(res1.keys())
    assert res1["pkg_deg_feats"].shape == (len(gene_symbols), 6)

    # Audit counts: 2 stripped drugs (drug_metformin, drug_pio), 8 stripped drug->gene edges
    assert res1["n_stripped_drug_nodes"] == 2
    assert res1["n_stripped_drug_edges"] == 8
    # Direct disease edges (2 dis->gene + 1 dis->dis + 2 drug->dis = 5) + 8 drug->gene = 13
    assert res1["n_stripped_t2d_edges"] == 13

    # PPI edges retained
    assert res1["ppi_pairs"] == [(0, 1), (2, 4)]

    # G1 only had edges to stripped drugs (drug_metformin, drug_pio), NOT drug_unrel -> drug deg must be 0
    assert res1["pkg_deg_feats"][1, 3] == pytest.approx(0.0)
    # G0, G2, G3, G4 each have exactly 1 edge to drug_unrel -> log1p(1.0)
    for gid in (0, 2, 3, 4):
        assert res1["pkg_deg_feats"][gid, 3] == pytest.approx(np.log1p(1.0))

    # Exactly 4 context nodes retained (dis_di, dis_unrel, drug_unrel, pw_1), all deg=4
    assert res1["num_ctx_nodes"] == 4
    ctx_types = {t for _, _, t in res1["ctx_edges"]}
    assert ctx_types == {"disease", "drug", "pathway"}
    # Only drug_unrel contributes drug ctx_edges (4 edges, none touching G1)
    drug_ctx_edges = [(c, g) for c, g, t in res1["ctx_edges"] if t == "drug"]
    assert len(drug_ctx_edges) == 4
    assert all(g != 1 for _, g in drug_ctx_edges)

    # Deterministic across repeated calls
    assert res1["ctx_edges"] == res2["ctx_edges"]
    assert res1["ppi_pairs"] == res2["ppi_pairs"]
    assert np.array_equal(res1["pkg_deg_feats"], res2["pkg_deg_feats"])

    # Deterministic tie-breaking regardless of edges.csv row order
    rev_dir = tmp_path / "reversed"
    rev_dir.mkdir()
    _write_primekg(rev_dir, nodes_rows, list(reversed(edges_rows)))
    res_rev = load_primekg_stripped_context(rev_dir, gene_symbols)
    assert res1["ctx_edges"] == res_rev["ctx_edges"]


def test_ad_loader_strips_mondo_phenotypes_and_2hop_drugs(tmp_path: Path):
    gene_symbols = ["G0", "G1", "G2", "G3", "G4"]
    nodes_rows = [
        ("g0", "100", "gene/protein", "G0", "NCBI"),
        ("g1", "101", "gene/protein", "G1", "NCBI"),
        ("g2", "102", "gene/protein", "G2", "NCBI"),
        ("g3", "103", "gene/protein", "G3", "NCBI"),
        ("g4", "104", "gene/protein", "G4", "NCBI"),
        # Stripped AD family nodes
        ("dis_ad_grp", "11913_7088_4975_100088", "disease", "grouped neuro condition", "MONDO_grouped"),
        ("dis_tau", "999801", "disease", "primary tauopathy", "MONDO"),
        ("dis_caa", "999802", "disease", "cerebral amyloid angiopathy", "MONDO"),
        # Retained unrelated disease
        ("dis_unrel", "999999", "disease", "psoriasis", "MONDO"),
        # 2-hop AD drugs
        ("drug_donepezil", "DB00843", "drug", "Donepezil", "DrugBank"),
        ("drug_memantine", "DB01043", "drug", "Memantine", "DrugBank"),
        # Retained unrelated drug
        ("drug_unrel", "DB88888", "drug", "Ibuprofen", "DrugBank"),
    ]

    edges_rows = [
        # Direct AD disease -> gene
        ("disease_protein", "associated with", "dis_ad_grp", "g0"),
        ("disease_protein", "associated with", "dis_tau", "g1"),
        # Drug -> AD disease
        ("indication", "indication", "drug_donepezil", "dis_ad_grp"),
        ("indication", "indication", "dis_caa", "drug_memantine"),
        # 2-hop AD drug -> gene edges
        ("drug_protein", "target", "drug_donepezil", "g0"),
        ("drug_protein", "target", "drug_donepezil", "g1"),
        ("drug_protein", "target", "drug_donepezil", "g2"),
        ("drug_protein", "target", "drug_donepezil", "g3"),
        ("drug_protein", "target", "drug_memantine", "g1"),
        ("drug_protein", "target", "drug_memantine", "g2"),
        ("drug_protein", "target", "drug_memantine", "g3"),
        ("drug_protein", "target", "drug_memantine", "g4"),
        # Unrelated drug -> gene edges
        ("drug_protein", "target", "drug_unrel", "g0"),
        ("drug_protein", "target", "drug_unrel", "g2"),
        ("drug_protein", "target", "drug_unrel", "g3"),
        ("drug_protein", "target", "drug_unrel", "g4"),
        # Unrelated disease -> gene edges
        ("disease_protein", "associated with", "dis_unrel", "g0"),
        ("disease_protein", "associated with", "dis_unrel", "g1"),
        ("disease_protein", "associated with", "dis_unrel", "g2"),
        ("disease_protein", "associated with", "dis_unrel", "g3"),
        # PPI edge
        ("protein_protein", "ppi", "g1", "g3"),
    ]

    pkg_dir = _write_primekg(tmp_path, nodes_rows, edges_rows)
    res = load_primekg_ad_stripped_context(pkg_dir, gene_symbols)

    expected_keys = {
        "n_raw_edges",
        "n_stripped_ad_edges",
        "ad_nodes_stripped",
        "n_stripped_drug_nodes",
        "n_stripped_drug_edges",
        "genes_matched_primekg",
        "pkg_deg_feats",
        "ppi_pairs",
        "num_ctx_nodes",
        "ctx_edges",
    }
    assert expected_keys.issubset(res.keys())
    assert res["pkg_deg_feats"].shape == (len(gene_symbols), 6)
    assert res["n_stripped_drug_nodes"] == 2
    assert res["n_stripped_drug_edges"] == 8
    assert res["n_stripped_ad_edges"] == 12
    assert res["ppi_pairs"] == [(1, 3)]

    # G1 had only AD drugs, so drug degree must be 0
    assert res["pkg_deg_feats"][1, 3] == pytest.approx(0.0)
    for gid in (0, 2, 3, 4):
        assert res["pkg_deg_feats"][gid, 3] == pytest.approx(np.log1p(1.0))

    # Only dis_unrel and drug_unrel remain in ctx_edges
    assert res["num_ctx_nodes"] == 2
    drug_ctx_edges = [(c, g) for c, g, t in res["ctx_edges"] if t == "drug"]
    assert len(drug_ctx_edges) == 4
    assert all(g != 1 for _, g in drug_ctx_edges)


def test_real_primekg_nodes_csv_matching():
    nodes_csv = Path(__file__).resolve().parents[1] / "cefw_act" / "cache" / "primekg_meta" / "nodes.csv"
    if not nodes_csv.exists():
        pytest.skip("Cached PrimeKG nodes.csv not present")

    nodes = pl.read_csv(nodes_csv, infer_schema=False)

    t2d_idx, t2d_names = match_disease_nodes(
        nodes,
        mondo_ids=T2D_MONDO_IDS,
        name_regex=T2D_NAME_REGEX,
        exclude_regex=T2D_EXCLUDE_REGEX,
    )
    t2d_lower = [n.lower() for n in t2d_names]
    assert "type 2 diabetes mellitus" in t2d_lower
    assert "diabetes mellitus (disease)" in t2d_lower
    assert "diabetes mellitus, noninsulin-dependent" in t2d_lower
    assert "prediabetes syndrome" in t2d_lower
    assert "hyperglycemia" in t2d_lower
    assert all("diabetes insipidus" not in n for n in t2d_lower)
    assert "28208" in t2d_idx  # MONDO 5148
    assert "95076" in t2d_idx  # MONDO_grouped 14488_11027_11072_11363_11955

    ad_idx, ad_names = match_disease_nodes(
        nodes,
        mondo_ids=AD_MONDO_IDS,
        name_regex=AD_NAME_REGEX,
    )
    ad_lower = [n.lower() for n in ad_names]
    assert "alzheimer disease" in ad_lower
    assert "dementia (disease)" in ad_lower
    assert "tauopathy" in ad_lower
    assert "amyloidosis (disease)" in ad_lower
    assert "cerebral amyloid angiopathy" in ad_lower
    assert "28780" in ad_idx  # MONDO_grouped ..._4975_...
