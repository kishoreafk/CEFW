"""Shared PrimeKG disease-family (MONDO + phenotype) and 2-hop drug stripping helpers.

Prevents both 1-hop related-phenotype leakage and 2-hop disease-indicated
drug -> gene/protein leakage when building PrimeKG context graphs and
structural degree features for T2D and AD replay oracles.
"""

from __future__ import annotations

import re
from typing import Iterable, List, Optional, Set, Tuple

import polars as pl

# Curated unpadded MONDO IDs (as stored in PrimeKG nodes.csv node_id for MONDO
# and underscore-delimited MONDO_grouped rows).
T2D_MONDO_IDS: Set[str] = {
    "5148",   # type 2 diabetes mellitus (MONDO:0005148)
    "5408",   # diabetes mellitus type 2 associated cataract (MONDO:0005408)
    "5443",   # type 2 diabetes nephropathy (MONDO:0005443)
    "5015",   # diabetes mellitus (disease) (MONDO:0005015)
    # diabetes mellitus, noninsulin-dependent (MONDO_grouped: 14488_11027_11072_11363_11955)
    "14488",
    "11027",
    "11072",
    "11363",
    "11955",
    "6920",   # prediabetes syndrome (MONDO:0006920)
    "2909",   # hyperglycemia (MONDO:0002909)
    "5406",   # gestational diabetes (MONDO:0005406)
    "5827",   # lipoatrophic diabetes (MONDO:0005827)
    "15967",  # monogenic diabetes (MONDO:0015967)
    # microvascular complications of diabetes, susceptibility to (MONDO_grouped)
    "65",
    "12963",
    "12962",
    "12966",
    "12969",
    "12970",
    "11386",
    "12971",
}

AD_MONDO_IDS: Set[str] = {
    # Alzheimer disease (MONDO_grouped containing MONDO:0004975)
    "4975",
    "11913",
    "7088",
    "11743",
    "12153",
    "7089",
    "11194",
    "12321",
    "15140",
    "11561",
    "11647",
    "11777",
    "12344",
    "12609",
    "12630",
    "12631",
    "14265",
    "10422",
    "14036",
    "14316",
    "100088",
    "11513",   # Alzheimer disease, familial early-onset, with coexisting amyloid and prion pathology
    "17233",   # familial Alzheimer disease (MONDO_grouped: 17233_100087)
    "100087",
    "11401",   # Alzheimer disease without neurofibrillary tangles
    "10783",   # Alzheimer disease, susceptibility to, mitochondrial
    "1627",    # dementia (disease)
    "5574",    # tauopathy
    "19065",   # amyloidosis (disease)
    "11583",   # cerebral amyloid angiopathy (MONDO_grouped: 11583_5620)
    "5620",
    "17949",   # ABeta amyloidosis (MONDO_grouped: 17949_17947_17946_15033)
    "17947",
    "17946",
    "15033",
    "17945",   # ABetaL34V amyloidosis
    "17948",   # ABetaA21G amyloidosis
    "7488",    # Lewy body dementia
    "17276",   # frontotemporal dementia
    "4648",    # vascular dementia
    "20144",   # cerebrovascular dementia
    "15547",   # genetic dementia
    "43224",   # multi-infarct dementia
    "19976",   # dementia pugilistica
    "8307",    # presenile dementia, Kraepelin type
}

# Expanded lowercase node_name regexes (paired with explicit exclusions where needed).
T2D_NAME_REGEX: str = (
    r"type 2 diabetes|type ii diabetes|diabetes mellitus|"
    r"non-?insulin[- ]dependent|insulin resistan|prediabet|hyperglycemia|\bt2d\b"
)
T2D_EXCLUDE_REGEX: str = r"diabetes insipidus"

AD_NAME_REGEX: str = r"alzheimer|dementia|tauopath|amyloidosis|cerebral amyloid"

# Curated unpadded MONDO IDs for Inflammatory Bowel Disease (IBD), Crohn's disease,
# and ulcerative colitis (as stored in PrimeKG nodes.csv MONDO / MONDO_grouped rows).
IBD_MONDO_IDS: Set[str] = {
    "5265",   # inflammatory bowel disease (MONDO:0005265)
    "5011",   # Crohn disease (MONDO:0005011)
    "5101",   # ulcerative colitis (MONDO:0005101)
    "5102",   # indeterminate colitis (MONDO:0005102)
    "5266",   # inflammatory bowel disease, susceptibility to (MONDO:0005266)
    "5292",   # colitis (MONDO:0005292)
    "5010",   # Crohn ileitis / regional enteritis family
    "5002",   # chronic ulcerative colitis family
    "15473",  # very early onset / pediatric inflammatory bowel disease
    "18499",  # pediatric Crohn disease
    "18500",  # pediatric ulcerative colitis
}

IBD_NAME_REGEX: str = (
    r"inflammatory bowel|\bibd\b|crohn|ulcerative colitis|colitis ulcerosa|"
    r"regional enteritis|enteritis regionalis|granulomatous colitis|"
    r"ileocolitis|pancolitis|proctocolitis"
)
IBD_EXCLUDE_REGEX: str = r"irritable bowel"


def extract_mondo_tokens(node_id: Optional[str]) -> Set[str]:
    """Split a MONDO or MONDO_grouped node_id on '_' into normalized numeric tokens."""
    if not node_id:
        return set()
    tokens: Set[str] = set()
    for raw in str(node_id).split("_"):
        tok = raw.strip()
        if not tok:
            continue
        if tok.upper().startswith("MONDO:"):
            tok = tok[6:]
        tok = tok.lstrip("0") or "0"
        tokens.add(tok)
    return tokens


def match_disease_nodes(
    nodes: pl.DataFrame,
    mondo_ids: Iterable[str],
    name_regex: str,
    exclude_regex: Optional[str] = None,
) -> Tuple[Set[str], List[str]]:
    """Match disease nodes in PrimeKG nodes.csv by MONDO/MONDO_grouped ID or name regex.

    Avoids blind disease_disease graph expansion while catching MONDO IDs,
    underscore-delimited MONDO_grouped IDs, and related phenotype synonyms.

    Returns:
        (matched_node_indices, matched_node_names)
    """
    target_ids = {str(m).strip().lstrip("0") or "0" for m in mondo_ids}
    name_pat = re.compile(name_regex, re.IGNORECASE)
    excl_pat = re.compile(exclude_regex, re.IGNORECASE) if exclude_regex else None

    disease_df = nodes.filter(pl.col("node_type") == "disease")
    has_source = "node_source" in disease_df.columns
    has_node_id = "node_id" in disease_df.columns

    select_cols = ["node_index", "node_name"]
    if has_node_id:
        select_cols.append("node_id")
    if has_source:
        select_cols.append("node_source")

    matched_idx: Set[str] = set()
    matched_names: List[str] = []

    for row in disease_df.select(select_cols).iter_rows():
        node_idx = row[0]
        node_name = row[1] or ""
        col_i = 2
        node_id = row[col_i] if has_node_id else ""
        if has_node_id:
            col_i += 1
        node_source = row[col_i] if has_source else "MONDO"

        mondo_match = False
        if has_node_id and (not has_source or node_source in ("MONDO", "MONDO_grouped")):
            if extract_mondo_tokens(node_id) & target_ids:
                mondo_match = True

        name_lower = node_name.lower()
        name_match = bool(name_pat.search(name_lower))
        if name_match and excl_pat is not None and excl_pat.search(name_lower):
            name_match = False

        if mondo_match or name_match:
            matched_idx.add(node_idx)
            matched_names.append(node_name)

    return matched_idx, matched_names


def strip_disease_and_2hop_drugs(
    edges: pl.DataFrame,
    nodes: pl.DataFrame,
    stripped_disease_idx: Set[str],
    x_col: str,
    y_col: str,
    disease_label: str = "target disease",
) -> Tuple[pl.DataFrame, Set[str], int, int]:
    """Strip all edges touching stripped diseases or 2-hop disease-linked drugs.

    1. Collects every `drug` node index connected to any node in `stripped_disease_idx`.
    2. Removes all edges where `x_col` or `y_col` belongs to either `stripped_disease_idx`
       or the collected `stripped_drug_idx`.
    3. Asserts zero rows in `edges_clean` touch any stripped disease or stripped drug node.

    Returns:
        (edges_clean, stripped_drug_idx, n_stripped_total, n_stripped_drug_edges)
    """
    n_raw = len(edges)
    dis_list = list(stripped_disease_idx)

    drug_list = nodes.filter(pl.col("node_type") == "drug")["node_index"].to_list()

    x_is_dis = pl.col(x_col).is_in(dis_list)
    y_is_dis = pl.col(y_col).is_in(dis_list)
    x_is_drug = pl.col(x_col).is_in(drug_list)
    y_is_drug = pl.col(y_col).is_in(drug_list)

    drugs_from_x = edges.filter(x_is_drug & y_is_dis)[x_col].to_list()
    drugs_from_y = edges.filter(y_is_drug & x_is_dis)[y_col].to_list()
    stripped_drug_idx: Set[str] = set(drugs_from_x) | set(drugs_from_y)

    edges_no_dis = edges.filter((~x_is_dis) & (~y_is_dis))
    stripped_drug_list = list(stripped_drug_idx)
    edges_clean = edges_no_dis.filter(
        (~pl.col(x_col).is_in(stripped_drug_list)) & (~pl.col(y_col).is_in(stripped_drug_list))
    )

    n_stripped_total = n_raw - len(edges_clean)
    n_stripped_drug_edges = len(edges_no_dis) - len(edges_clean)

    stripped_all_list = list(stripped_disease_idx | stripped_drug_idx)
    rem = edges_clean.filter(
        pl.col(x_col).is_in(stripped_all_list) | pl.col(y_col).is_in(stripped_all_list)
    )
    if len(rem) != 0:
        raise RuntimeError(
            f"LEAKAGE: {len(rem)} stripped {disease_label} disease/drug edges remained in PrimeKG!"
        )

    return edges_clean, stripped_drug_idx, n_stripped_total, n_stripped_drug_edges
