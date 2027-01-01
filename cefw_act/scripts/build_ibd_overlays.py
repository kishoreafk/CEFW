"""Build zero-leakage Inflammatory Bowel Disease (MONDO_0005265 + IBDverse QTS000045) open replay bundle.

Sources (100% open-access):
  1. Open Targets Platform 26.12 GraphQL API (https://api.2612.platform.opentargets.org/graphql)
     direct associations for IBD (MONDO_0005265), extracting `clinical_precedence` (ChEMBL /
     clinical trial evidence), `gwas_credible_sets`, and `genetic_association`, paired with
     Open Targets 26.09 FTP direct associations for strict temporal split (or structural
     non-circular `genetic_2612` fallback when `--skip-2609` is specified).
  2. eQTL Catalogue r8 SuSiE fine-mapped credible sets (`pip >= 0.10`) for IBD-relevant
     GI / mucosal / immune / blood studies, specifically including **IBDverse (QTS000045,
     PMID 42236949)** discovered from the official eQTL Catalogue r8 metadata table
     alongside open-access GI/colon/ileum/immune/blood studies (GTEx colon/small intestine/
     whole blood, OneK1K, BLUEPRINT, CEDAR, Schmiedel).
  3. Disjoint `G_0` (observed training tissues) vs. `U_0` (unseen held-out oracle tissues,
     including IBDverse QTS000045 + held-out immune/GI studies) enforced via explicit
     runtime `-O`-safe `RuntimeError` guards.

Writes to `--out-dir` (default: `cefw_act/cache/ibd_overlays/`):
  - `ot_ibd_2612_v4.parquet`
  - `eqtl_ibd_highpip_edges.parquet`
  - `ibd_overlay_manifest.json`
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import gzip
import io
import json
import re
import shutil
import ssl
import subprocess
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import polars as pl
import pyarrow.parquet as pq

from cefw_act.data.split_verifier import assert_unique_keys, deduplicate_by_key

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = ROOT / "cache" / "ibd_overlays"
CTX = ssl.create_default_context()

DISEASE_ID = "MONDO_0005265"
DISEASE_NAME = "inflammatory bowel disease"
IBDVERSE_STUDY_ID = "QTS000045"
IBDVERSE_PMID = "42236949"

OT_2612_GRAPHQL_URL = "https://api.2612.platform.opentargets.org/graphql"
OT_2609_FTP_BASE = (
    "https://ftp.ebi.ac.uk/pub/databases/opentargets/platform/26.09/output/association_overall_direct/"
)
EXPECTED_OT_RELEASE = "26.12"
EQTL_SUSIE_FTP_BASE = "https://ftp.ebi.ac.uk/pub/databases/spot/eQTL/susie"
EQTL_R8_SUSIE_FTP_BASE = "https://ftp.ebi.ac.uk/pub/databases/spot/eQTL/r8/susie"
EQTL_R8_DATASET_METADATA_URL = (
    "https://raw.githubusercontent.com/eQTL-Catalogue/eQTL-Catalogue-resources/master/data_tables/dataset_metadata_r8.tsv"
)
EQTL_R8_TABIX_METADATA_URL = (
    "https://raw.githubusercontent.com/eQTL-Catalogue/eQTL-Catalogue-resources/master/tabix/tabix_ftp_paths.tsv"
)


class OpenTargetsVersionError(RuntimeError):
    """Raised when the Open Targets GraphQL API dataVersion does not match the pinned release."""


# Observed (G_0) open-access GI / blood studies in eQTL Catalogue r8:
# Tuple of (study_id, dataset_id, tissue_label, gtex_v10_tissue)
IBD_G0_STUDIES: List[Tuple[str, str, str, str]] = [
    ("QTS000015", "QTD000201", "QTD000201_GTEx_colon_sigmoid", "Colon_Sigmoid"),
    ("QTS000015", "QTD000206", "QTD000206_GTEx_colon_transverse", "Colon_Transverse"),
    ("QTS000015", "QTD000311", "QTD000311_GTEx_small_intestine", "Small_Intestine_Terminal_Ileum"),
    ("QTS000015", "QTD000356", "QTD000356_GTEx_blood", "Whole_Blood"),
]

# Curated open-access held-out (U_0) immune / GI studies in eQTL Catalogue r8
# (supplemented dynamically by IBDverse QTS000045 datasets discovered from r8 metadata):
IBD_U0_CURATED_STUDIES: List[Tuple[str, str, str, str]] = [
    ("QTS000038", "QTD000609", "QTD000609_OneK1K_CD14_Mono", "Whole_Blood"),
    ("QTS000038", "QTD000599", "QTD000599_OneK1K_CD4_NC", "Whole_Blood"),
    ("QTS000002", "QTD000021", "QTD000021_BLUEPRINT_monocyte", "Whole_Blood"),
    ("QTS000004", "QTD000058", "QTD000058_CEDAR_transverse_colon", "Colon_Transverse"),
    ("QTS000029", "QTD000459", "QTD000459_Schmiedel_Tcell_CD4_naive", "Whole_Blood"),
]


def infer_gtex_v10_tissue(tissue_label: str) -> str:
    """Map an eQTL Catalogue tissue/cell-type label to its nearest GTEx v10 tissue column."""
    low = str(tissue_label).lower()
    if "sigmoid" in low:
        return "Colon_Sigmoid"
    if "colon" in low or "rectum" in low or "rectal" in low:
        return "Colon_Transverse"
    if (
        "ileum" in low
        or "ileal" in low
        or "small_intestine" in low
        or "small intestine" in low
        or "intestin" in low
        or "duoden" in low
        or "jejun" in low
    ):
        return "Small_Intestine_Terminal_Ileum"
    if "gut" in low or "mucosa" in low:
        return "Colon_Transverse"
    if "spleen" in low:
        return "Spleen"
    if "esophag" in low:
        return "Esophagus_Mucosa"
    if "stomach" in low:
        return "Stomach"
    return "Whole_Blood"


def fetch(url: str, timeout: int = 60, retries: int = 5) -> bytes:
    """Fetch raw bytes from an HTTPS URL with deterministic linear backoff.

    For `ftp.ebi.ac.uk`, prefers IPv4 `curl -4` with `--retry-all-errors` to avoid
    intermittent IPv6 `Errno 111 Connection refused` errors, falling back to `urllib`
    only if `curl` is unavailable.
    """
    hostname = (urllib.parse.urlparse(url).hostname or "").lower()
    if hostname == "ftp.ebi.ac.uk" and shutil.which("curl") is not None:
        return _fetch_to_bytes_curl(
            url,
            timeout=timeout,
            retries=max(6, int(retries)),
            ipv4_only=True,
        )

    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "cefw-act/1.0"})
            with urllib.request.urlopen(req, timeout=timeout, context=CTX) as r:
                return r.read()
        except Exception as e:
            if i == retries - 1:
                raise RuntimeError(f"Failed to fetch {url}: {e}") from e
            time.sleep(1.5 * (i + 1))
    raise RuntimeError(f"Failed to fetch {url}")


def _post_graphql(url: str, query: str, timeout: int = 45, retries: int = 4) -> dict:
    """Execute a GraphQL POST query with retry and JSON decoding."""
    body = json.dumps({"query": query}).encode("utf-8")
    for i in range(retries):
        try:
            req = urllib.request.Request(
                url,
                data=body,
                headers={"Content-Type": "application/json", "User-Agent": "cefw-act/1.0"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout, context=CTX) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:
            if i == retries - 1:
                raise RuntimeError(f"GraphQL request failed for {url}: {e}") from e
            time.sleep(1.5 * (i + 1))
    raise RuntimeError(f"GraphQL request failed for {url}")


def _format_ot_data_version(data_version: Any) -> str:
    """Normalize Open Targets GraphQL meta.dataVersion into 'YY.MM' format."""
    if isinstance(data_version, str):
        cleaned = data_version.strip()
        if cleaned:
            return cleaned
    if isinstance(data_version, dict):
        year = data_version.get("year")
        month = data_version.get("month")
        if year is not None and month is not None:
            year_str = str(year).strip()
            month_str = str(month).strip().zfill(2)
            if year_str and month_str:
                return f"{year_str}.{month_str}"
    raise OpenTargetsVersionError(
        f"Invalid or missing Open Targets GraphQL meta.dataVersion payload: {data_version!r}"
    )


def verify_ot_graphql_data_version(
    expected_release: str = EXPECTED_OT_RELEASE,
    url: str = OT_2612_GRAPHQL_URL,
) -> str:
    """Query Open Targets GraphQL meta.dataVersion and fail fast on any release mismatch."""
    payload = _post_graphql(url, "{ meta { dataVersion { year month } } }", timeout=30)
    if payload.get("errors"):
        raise OpenTargetsVersionError(
            f"Open Targets GraphQL meta.dataVersion query returned errors: {payload['errors']}"
        )
    data_version = (payload.get("data") or {}).get("meta", {}).get("dataVersion")
    actual_release = _format_ot_data_version(data_version)
    if expected_release and actual_release != expected_release:
        raise OpenTargetsVersionError(
            f"Open Targets GraphQL meta.dataVersion mismatch: expected '{expected_release}', got '{actual_release}'"
        )
    return actual_release


def fetch_ot_ibd_2612_graphql(
    url: str = OT_2612_GRAPHQL_URL,
    expected_release: str = EXPECTED_OT_RELEASE,
    disease_id: str = DISEASE_ID,
    page_size: int = 500,
) -> Tuple[pl.DataFrame, str]:
    """Fetch Open Targets 26.12 IBD target associations with clinical_precedence & GWAS credible sets."""
    verified_version = verify_ot_graphql_data_version(expected_release=expected_release, url=url)
    print(f"  [OT] Verified Open Targets GraphQL meta.dataVersion == {verified_version}", flush=True)

    rows: List[Dict[str, Any]] = []
    idx = 0
    total: Optional[int] = None
    while True:
        query = (
            f'{{ disease(efoId: "{disease_id}") {{ '
            f'associatedTargets(page: {{index: {idx}, size: {page_size}}}) {{ '
            f'count rows {{ score target {{ id approvedSymbol }} '
            f'datatypeScores {{ id score }} datasourceScores {{ id score }} }} }} }} }}'
        )
        payload = _post_graphql(url, query, timeout=45)
        if payload.get("errors"):
            raise RuntimeError(f"Open Targets GraphQL query errors: {payload['errors']}")
        disease_node = (payload.get("data") or {}).get("disease")
        if disease_node is None:
            raise RuntimeError(f"Open Targets GraphQL returned null disease for {disease_id}")
        at = disease_node["associatedTargets"]
        if total is None:
            total = int(at["count"])
            print(f"  [OT] {disease_id} total associated targets: {total}", flush=True)
        batch = at.get("rows") or []
        if not batch:
            break
        for row in batch:
            dt = {x["id"]: float(x["score"]) for x in (row.get("datatypeScores") or [])}
            ds = {x["id"]: float(x["score"]) for x in (row.get("datasourceScores") or [])}
            chembl_score = max(
                float(ds.get("chembl", 0.0)),
                float(ds.get("clinical_precedence", 0.0)),
            )
            clinical_prec = max(
                float(dt.get("clinical", 0.0)),
                float(dt.get("known_drug", 0.0)),
                float(dt.get("clinical_precedence", 0.0)),
                chembl_score,
            )
            gwas_cs = max(
                float(ds.get("gwas_credible_sets", 0.0)),
                float(ds.get("ot_genetics_portal", 0.0)),
            )
            genetic_score = float(dt.get("genetic_association", 0.0))
            rows.append(
                {
                    "targetId": str(row["target"]["id"]),
                    "symbol": str(row["target"].get("approvedSymbol") or ""),
                    "score_2612": float(row["score"]),
                    "genetic_2612": genetic_score,
                    "clinical_2612": clinical_prec,
                    "gwas_cs_2612": gwas_cs,
                    "chembl_2612": chembl_score,
                    "lit_2612": float(dt.get("literature", 0.0)),
                    "animal_2612": float(dt.get("animal_model", 0.0)),
                }
            )
        idx += 1
        if idx * page_size >= total:
            break

    if not rows:
        raise RuntimeError(f"Open Targets GraphQL returned 0 target rows for {disease_id}")

    df = deduplicate_by_key(
        pl.DataFrame(rows),
        "targetId",
        sort_by=["targetId", "score_2612"],
        descending=[False, True],
        name="ot_ibd_2612",
    )
    print(f"  [OT] Fetched {len(df)} unique IBD targets from OT {verified_version}", flush=True)
    return df, verified_version


def _list_ftp_parquet_parts(base_url: str) -> List[str]:
    html = fetch(base_url, timeout=30).decode(errors="replace")
    return sorted(set(re.findall(r'href="(part-[^"]+\.parquet)"', html)))


def _fetch_to_bytes_curl(
    url: str,
    timeout: int = 240,
    retries: int = 6,
    ipv4_only: bool = True,
) -> bytes:
    cmd = ["curl"]
    if ipv4_only:
        cmd.append("-4")
    cmd.extend(
        [
            "-sSL",
            "--fail",
            "--retry",
            str(int(retries)),
            "--retry-delay",
            "2",
            "--retry-all-errors",
            "--max-time",
            str(int(timeout)),
            url,
        ]
    )
    res = subprocess.run(cmd, capture_output=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"curl failed ({res.returncode}) for {url}: {res.stderr.decode(errors='replace')[:200]}"
        )
    return res.stdout


def _fetch_ot_2609_part(
    args: Tuple[str, str, str],
    max_attempts: int = 4,
    backoff_sec: float = 1.5,
) -> List[dict]:
    base_url, part, disease_id = args
    url = base_url + part
    attempts = max(1, int(max_attempts))
    tbl = None
    last_exc: Optional[Exception] = None
    for attempt in range(attempts):
        try:
            raw = _fetch_to_bytes_curl(url)
            tbl = pq.read_table(io.BytesIO(raw))
            break
        except Exception as exc:
            last_exc = exc
            if attempt == attempts - 1:
                raise RuntimeError(
                    f"Failed to fetch/parse OT 26.09 part {part} after {attempts} attempts: {exc}"
                ) from exc
            time.sleep(float(backoff_sec) * (attempt + 1))
    if tbl is None:
        raise RuntimeError(f"Failed to fetch/parse OT 26.09 part {part}: {last_exc}")
    names = set(tbl.schema.names)
    s_col = "associationScore" if "associationScore" in names else "score"
    df = pl.from_arrow(tbl.select(["diseaseId", "targetId", s_col])).filter(
        pl.col("diseaseId") == disease_id
    )
    if len(df) == 0:
        return []
    return [
        {"targetId": str(r[0]), "score_2609": float(r[1])}
        for r in df.select(["targetId", s_col]).iter_rows()
    ]


def merge_ot_ibd_scores(
    df_2612: pl.DataFrame,
    df_2609: Optional[pl.DataFrame] = None,
) -> Tuple[pl.DataFrame, str]:
    """Deterministically deduplicate and merge OT 26.12 IBD scores with 26.09 (or structural fallback)."""
    df_2612_clean = deduplicate_by_key(
        df_2612,
        "targetId",
        sort_by=["targetId", "score_2612"],
        descending=[False, True],
        name="ot_ibd_2612",
    )

    if df_2609 is not None and len(df_2609) > 0:
        df_2609_clean = deduplicate_by_key(
            df_2609,
            "targetId",
            sort_by=["targetId", "score_2609"],
            descending=[False, True],
            name="ot_ibd_2609",
        )
        merged = df_2612_clean.join(df_2609_clean, on="targetId", how="full", coalesce=True)
        temporal_mode = "ot_2609_ftp"
    else:
        # Non-circular structural fallback: use genetic_2612 (GWAS/genetic evidence only) as
        # the prior-stage score while evaluating against full 26.12 score + clinical_2612.
        merged = df_2612_clean.with_columns(
            pl.col("genetic_2612").fill_null(0.0).cast(pl.Float32).alias("score_2609")
        )
        temporal_mode = "structural_genetic_proxy"

    merged = (
        merged.with_columns(
            [
                pl.col("score_2612").fill_null(0.0).cast(pl.Float32),
                pl.col("score_2609").fill_null(0.0).cast(pl.Float32),
                pl.col("symbol").fill_null(""),
                pl.col("genetic_2612").fill_null(0.0).cast(pl.Float32),
                pl.col("clinical_2612").fill_null(0.0).cast(pl.Float32),
                pl.col("gwas_cs_2612").fill_null(0.0).cast(pl.Float32),
                pl.col("chembl_2612").fill_null(0.0).cast(pl.Float32),
                pl.col("lit_2612").fill_null(0.0).cast(pl.Float32),
                pl.col("animal_2612").fill_null(0.0).cast(pl.Float32),
            ]
        )
        .with_columns((pl.col("score_2612") - pl.col("score_2609")).alias("delta"))
        .sort("targetId")
    )
    assert_unique_keys(merged, "targetId", name="ot_ibd_2612_v4")
    return merged, temporal_mode


def parse_ibdverse_metadata_tsv(
    tsv_bytes: bytes,
    study_id: str = IBDVERSE_STUDY_ID,
    max_datasets: Optional[int] = None,
) -> List[Tuple[str, str, str, str]]:
    """Parse eQTL Catalogue r8 metadata TSV to discover IBDverse QTS000045 ge datasets."""
    df = pl.read_csv(io.BytesIO(tsv_bytes), separator="\t", infer_schema_length=5000)
    required = {"study_id", "dataset_id", "quant_method"}
    missing = required - set(df.columns)
    if missing:
        raise RuntimeError(f"eQTL Catalogue metadata TSV missing required columns: {sorted(missing)}")

    sub = df.filter((pl.col("study_id") == study_id) & (pl.col("quant_method") == "ge"))
    if "sample_size" in sub.columns:
        sub = (
            sub.with_columns(
                pl.col("sample_size")
                .cast(pl.Float64, strict=False)
                .fill_null(-1.0)
                .alias("_sample_size_sort")
            )
            .sort(["_sample_size_sort", "dataset_id"], descending=[True, False])
            .drop("_sample_size_sort")
        )
    else:
        sub = sub.sort("dataset_id")

    label_col = (
        "sample_group"
        if "sample_group" in sub.columns
        else ("tissue_label" if "tissue_label" in sub.columns else None)
    )
    has_tissue_label = "tissue_label" in sub.columns
    out: List[Tuple[str, str, str, str]] = []
    seen_qtd: set[str] = set()
    for row in sub.iter_rows(named=True):
        qtd = str(row["dataset_id"]).strip()
        if not qtd or qtd in seen_qtd:
            continue
        seen_qtd.add(qtd)
        raw_val = row.get(label_col) if label_col else None
        raw_sg = str(raw_val).strip() if raw_val is not None and str(raw_val).strip() else "gut_immune"
        safe_sg = re.sub(r"[^A-Za-z0-9]+", "_", raw_sg).strip("_") or "gut_immune"
        tissue_label = f"{qtd}_IBDverse_{safe_sg}"
        raw_tl_val = row.get("tissue_label") if has_tissue_label else None
        raw_tl = str(raw_tl_val).strip() if raw_tl_val is not None else ""
        gtex_tissue = infer_gtex_v10_tissue(f"{raw_sg} {raw_tl}".strip())
        out.append((study_id, qtd, tissue_label, gtex_tissue))
        if max_datasets is not None and len(out) >= int(max_datasets):
            break
    return out


def discover_ibdverse_datasets(
    metadata_url: str = EQTL_R8_DATASET_METADATA_URL,
    max_datasets: Optional[int] = 8,
    fallback_metadata_url: Optional[str] = EQTL_R8_TABIX_METADATA_URL,
) -> List[Tuple[str, str, str, str]]:
    """Fetch eQTL Catalogue r8 metadata (with tabix fallback) and return IBDverse QTS000045 ge datasets."""
    candidate_urls = [metadata_url]
    if fallback_metadata_url and fallback_metadata_url != metadata_url:
        candidate_urls.append(fallback_metadata_url)

    last_exc: Optional[Exception] = None
    for url in candidate_urls:
        try:
            raw = fetch(url, timeout=45, retries=3)
            datasets = parse_ibdverse_metadata_tsv(
                raw, study_id=IBDVERSE_STUDY_ID, max_datasets=max_datasets
            )
            if datasets:
                print(
                    f"  [eQTL] Discovered {len(datasets)} IBDverse ({IBDVERSE_STUDY_ID}, PMID {IBDVERSE_PMID}) "
                    f"ge datasets from {url}",
                    flush=True,
                )
                return datasets
            print(
                f"  [eQTL] Note: 0 IBDverse ({IBDVERSE_STUDY_ID}) ge datasets found in {url}",
                flush=True,
            )
        except Exception as exc:
            last_exc = exc
            print(
                f"  [eQTL] Warning: could not discover IBDverse {IBDVERSE_STUDY_ID} from {url}: {exc}",
                flush=True,
            )
    if last_exc is not None:
        print(
            f"  [eQTL] Warning: all metadata sources failed for IBDverse {IBDVERSE_STUDY_ID}: {last_exc}",
            flush=True,
        )
    return []


def validate_disjoint_tissue_partitions(
    g0_tissues: Sequence[str],
    u0_tissues: Sequence[str],
) -> None:
    """Enforce non-empty and strictly disjoint G_0 and U_0 tissue partitions (active under -O)."""
    g0_set = set(g0_tissues)
    u0_set = set(u0_tissues)
    if not g0_set:
        raise RuntimeError("IBD overlay integrity error: G_0 observed tissue partition is empty.")
    if not u0_set:
        raise RuntimeError("IBD overlay integrity error: U_0 held-out tissue partition is empty.")
    overlap = sorted(g0_set & u0_set)
    if overlap:
        raise RuntimeError(
            f"LEAKAGE: G_0 and U_0 tissue partitions overlap on {len(overlap)} tissue(s): {overlap}"
        )


def _download_single_eqtl_study(
    qts: str,
    qtd: str,
    tissue_label: str,
    gtex_tissue: str,
    split: str,
    pip_threshold: float = 0.10,
    ftp_base: str = EQTL_SUSIE_FTP_BASE,
    r8_ftp_base: str = EQTL_R8_SUSIE_FTP_BASE,
) -> pl.DataFrame:
    """Download and filter a single eQTL Catalogue r8 SuSiE credible-set file.

    Supports both eQTL Catalogue r8 Parquet (`{r8_ftp_base}/{qts}/{qtd}/{qtd}.credible_sets.parquet`)
    and legacy gzipped TSV (`{ftp_base}/{qts}/{qtd}/{qtd}.credible_sets.tsv.gz`), preferring
    r8 Parquet for IBDverse (`QTS000045`) and falling back cleanly between formats.
    """
    required_cols = ["gene_id", "variant", "beta", "se", "pip", "pvalue"]
    parquet_url = f"{r8_ftp_base}/{qts}/{qtd}/{qtd}.credible_sets.parquet"
    tsv_url = f"{ftp_base}/{qts}/{qtd}/{qtd}.credible_sets.tsv.gz"
    candidates = (
        [("parquet", parquet_url), ("tsv.gz", tsv_url)]
        if qts == IBDVERSE_STUDY_ID
        else [("tsv.gz", tsv_url), ("parquet", parquet_url)]
    )

    df: Optional[pl.DataFrame] = None
    errors: List[str] = []
    max_parquet_attempts = 3
    for fmt, url in candidates:
        parse_attempts = max_parquet_attempts if fmt == "parquet" else 1
        for attempt in range(parse_attempts):
            try:
                raw = fetch(url, timeout=90, retries=4)
            except Exception as exc:
                errors.append(f"{url}: {exc}")
                break
            try:
                if fmt == "parquet":
                    df = pl.read_parquet(io.BytesIO(raw), columns=required_cols)
                else:
                    df = pl.read_csv(
                        io.BytesIO(gzip.decompress(raw)),
                        separator="\t",
                        columns=required_cols,
                        infer_schema_length=5000,
                    )
                break
            except Exception as exc:
                if attempt < parse_attempts - 1:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                errors.append(f"{url}: {exc}")
                break
        if df is not None:
            break

    if df is None:
        raise RuntimeError(
            f"Failed to download eQTL credible sets for {qts}/{qtd}: {'; '.join(errors)}"
        )

    return (
        df.with_columns(
            [
                pl.col("gene_id").cast(pl.Utf8).str.split(".").list.first(),
                pl.col("variant").cast(pl.Utf8),
                pl.col("beta").cast(pl.Float32, strict=False),
                pl.col("se").cast(pl.Float32, strict=False),
                pl.col("pip").cast(pl.Float32, strict=False),
                pl.col("pvalue").cast(pl.Float64, strict=False),
                pl.lit(tissue_label).alias("tissue"),
                pl.lit(qts).alias("study_id"),
                pl.lit(qtd).alias("dataset_id"),
                pl.lit(split).alias("split"),
                pl.lit(gtex_tissue).alias("gtex_v10_tissue"),
            ]
        )
        .filter(
            pl.col("gene_id").str.starts_with("ENSG")
            & pl.col("pip").is_not_null()
            & (pl.col("pip") >= float(pip_threshold))
            & pl.col("beta").is_not_null()
            & pl.col("se").is_not_null()
        )
        .select(
            [
                "gene_id",
                "variant",
                "tissue",
                "beta",
                "se",
                "pip",
                "pvalue",
                "study_id",
                "dataset_id",
                "split",
                "gtex_v10_tissue",
            ]
        )
    )


def build_ot_ibd_overlay(
    out_dir: Path,
    *,
    ot_url: str = OT_2612_GRAPHQL_URL,
    expected_ot_release: str = EXPECTED_OT_RELEASE,
    skip_2609: bool = False,
    force: bool = False,
) -> Tuple[pl.DataFrame, str, str]:
    """Build or load cached `ot_ibd_2612_v4.parquet`."""
    out_p = out_dir / "ot_ibd_2612_v4.parquet"
    if out_p.exists() and not force:
        print(f"  [OT] Using cached {out_p}", flush=True)
        df = pl.read_parquet(out_p)
        assert_unique_keys(df, "targetId", name="ot_ibd_2612_v4_cached")
        return df, expected_ot_release, "cached"

    df_2612, verified_version = fetch_ot_ibd_2612_graphql(
        url=ot_url,
        expected_release=expected_ot_release,
        disease_id=DISEASE_ID,
    )

    df_2609: Optional[pl.DataFrame] = None
    if not skip_2609:
        try:
            parts_09 = _list_ftp_parquet_parts(OT_2609_FTP_BASE)
            print(
                f"  [OT] Streaming OT 26.09 association_overall_direct ({len(parts_09)} parts) for {DISEASE_ID}...",
                flush=True,
            )
            rows_09: List[dict] = []
            with cf.ThreadPoolExecutor(max_workers=2) as ex:
                futs = [
                    ex.submit(_fetch_ot_2609_part, (OT_2609_FTP_BASE, pt, DISEASE_ID))
                    for pt in parts_09
                ]
                for fut in cf.as_completed(futs):
                    rows_09.extend(fut.result())
            if rows_09:
                df_2609 = pl.DataFrame(rows_09)
                print(f"  [OT] Extracted {len(df_2609)} IBD rows from OT 26.09 FTP", flush=True)
        except Exception as exc:
            print(
                f"  [OT] Warning: OT 26.09 FTP unavailable ({exc}); falling back to structural genetic_2612 prior.",
                flush=True,
            )

    merged, temporal_mode = merge_ot_ibd_scores(df_2612, df_2609)
    out_dir.mkdir(parents=True, exist_ok=True)
    merged.write_parquet(out_p)
    print(
        f"  [OT] Saved {out_p}: total={len(merged)}, "
        f"clinical_2612={int((merged['clinical_2612'] > 0).sum())}, "
        f"gwas_cs_2612={int((merged['gwas_cs_2612'] > 0).sum())}, "
        f"mode={temporal_mode}",
        flush=True,
    )
    return merged, verified_version, temporal_mode


def build_eqtl_ibd_overlay(
    out_dir: Path,
    *,
    pip_threshold: float = 0.10,
    max_ibdverse_datasets: Optional[int] = 8,
    metadata_url: str = EQTL_R8_DATASET_METADATA_URL,
    force: bool = False,
) -> pl.DataFrame:
    """Build or load cached `eqtl_ibd_highpip_edges.parquet` with disjoint G_0 / U_0 partitions."""
    out_p = out_dir / "eqtl_ibd_highpip_edges.parquet"
    if out_p.exists() and not force:
        print(f"  [eQTL] Using cached {out_p}", flush=True)
        df = pl.read_parquet(out_p)
        if "split" in df.columns:
            g0_t = df.filter(pl.col("split") == "G_0")["tissue"].unique().to_list()
            u0_t = df.filter(pl.col("split") == "U_0")["tissue"].unique().to_list()
            validate_disjoint_tissue_partitions(g0_t, u0_t)
        return df

    ibdverse_u0 = discover_ibdverse_datasets(
        metadata_url=metadata_url,
        max_datasets=max_ibdverse_datasets,
    )
    g0_plan = list(IBD_G0_STUDIES)
    u0_plan = list(ibdverse_u0) + list(IBD_U0_CURATED_STUDIES)

    validate_disjoint_tissue_partitions(
        [x[2] for x in g0_plan],
        [x[2] for x in u0_plan],
    )

    frames: List[pl.DataFrame] = []
    for split, plan in (("G_0", g0_plan), ("U_0", u0_plan)):
        for qts, qtd, label, gtex_t in plan:
            print(f"  [eQTL/{split}] Downloading {qts}/{qtd} ({label} -> {gtex_t}) ...", flush=True)
            try:
                df_one = _download_single_eqtl_study(
                    qts, qtd, label, gtex_t, split, pip_threshold=pip_threshold
                )
                print(
                    f"    -> {len(df_one)} high-PIP (pip>={pip_threshold}) edges, "
                    f"{df_one['gene_id'].n_unique()} genes",
                    flush=True,
                )
                if len(df_one) > 0:
                    frames.append(df_one)
            except Exception as exc:
                print(f"    -> Warning: skipped {qts}/{qtd} ({label}): {exc}", flush=True)

    if not frames:
        raise RuntimeError("Failed to download any eQTL Catalogue r8 IBD studies.")

    full = pl.concat(frames)
    g0_loaded = sorted(full.filter(pl.col("split") == "G_0")["tissue"].unique().to_list())
    u0_loaded = sorted(full.filter(pl.col("split") == "U_0")["tissue"].unique().to_list())
    validate_disjoint_tissue_partitions(g0_loaded, u0_loaded)

    out_dir.mkdir(parents=True, exist_ok=True)
    full.write_parquet(out_p)
    print(
        f"  [eQTL] Saved {out_p}: {len(full)} total edges | "
        f"G_0={len(g0_loaded)} tissues | U_0={len(u0_loaded)} tissues | "
        f"{full['gene_id'].n_unique()} unique genes",
        flush=True,
    )
    return full


def write_ibd_manifest(
    out_dir: Path,
    ot: pl.DataFrame,
    eq: pl.DataFrame,
    *,
    verified_ot_version: str,
    temporal_mode: str,
    elapsed_sec: float,
) -> dict:
    """Write `ibd_overlay_manifest.json` with study counts, edge counts, and G_0/U_0 partitions."""
    g0_df = eq.filter(pl.col("split") == "G_0") if "split" in eq.columns else eq.head(0)
    u0_df = eq.filter(pl.col("split") == "U_0") if "split" in eq.columns else eq.head(0)
    g0_tissues = sorted(g0_df["tissue"].unique().to_list())
    u0_tissues = sorted(u0_df["tissue"].unique().to_list())
    if g0_tissues and u0_tissues:
        validate_disjoint_tissue_partitions(g0_tissues, u0_tissues)

    ibdverse_tissues = (
        sorted(eq.filter(pl.col("study_id") == IBDVERSE_STUDY_ID)["tissue"].unique().to_list())
        if "study_id" in eq.columns
        else []
    )
    n_overlap = len(set(eq["gene_id"].to_list()) & set(ot["targetId"].to_list()))
    manifest = {
        "disease_id": DISEASE_ID,
        "disease_name": DISEASE_NAME,
        "ibdverse_study_id": IBDVERSE_STUDY_ID,
        "ibdverse_pmid": IBDVERSE_PMID,
        "ot_2612_data_version": verified_ot_version,
        "temporal_split_mode": temporal_mode,
        "ot_total_genes": int(len(ot)),
        "ot_clinical_2612": int((ot["clinical_2612"] > 0.0).sum()),
        "ot_chembl_2612": int((ot["chembl_2612"] > 0.0).sum()),
        "ot_gwas_cs_2612": int((ot["gwas_cs_2612"] > 0.0).sum()),
        "ot_new_2612": int(((ot["score_2609"] == 0.0) & (ot["score_2612"] > 0.0)).sum()),
        "eqtl_total_edges": int(len(eq)),
        "eqtl_unique_genes": int(eq["gene_id"].n_unique()),
        "eqtl_study_count": int(eq["study_id"].n_unique()) if "study_id" in eq.columns else 0,
        "g0_tissue_count": len(g0_tissues),
        "u0_tissue_count": len(u0_tissues),
        "g0_edge_count": int(len(g0_df)),
        "u0_edge_count": int(len(u0_df)),
        "g0_tissues": g0_tissues,
        "u0_tissues": u0_tissues,
        "ibdverse_tissues": ibdverse_tissues,
        "overlap_eqtl_ot_genes": int(n_overlap),
        "elapsed_sec": round(float(elapsed_sec), 2),
    }
    manifest_p = out_dir / "ibd_overlay_manifest.json"
    manifest_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def build_ibd_overlays(
    out_dir: str | Path = DEFAULT_OUT_DIR,
    *,
    ot_url: str = OT_2612_GRAPHQL_URL,
    expected_ot_release: str = EXPECTED_OT_RELEASE,
    pip_threshold: float = 0.10,
    max_ibdverse_datasets: Optional[int] = 8,
    skip_2609: bool = False,
    force: bool = False,
) -> dict:
    """End-to-end deterministic builder for IBD open-access overlays."""
    t0 = time.perf_counter()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    eq = build_eqtl_ibd_overlay(
        out_path,
        pip_threshold=pip_threshold,
        max_ibdverse_datasets=max_ibdverse_datasets,
        force=force,
    )
    ot, verified_version, temporal_mode = build_ot_ibd_overlay(
        out_path,
        ot_url=ot_url,
        expected_ot_release=expected_ot_release,
        skip_2609=skip_2609,
        force=force,
    )
    manifest = write_ibd_manifest(
        out_path,
        ot,
        eq,
        verified_ot_version=verified_version,
        temporal_mode=temporal_mode,
        elapsed_sec=time.perf_counter() - t0,
    )
    print("IBD Overlay Manifest:", json.dumps(manifest, indent=2), flush=True)
    return manifest


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Build open-access IBD (MONDO_0005265 + IBDverse QTS000045) overlays for CEFW."
    )
    ap.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--ot-url", type=str, default=OT_2612_GRAPHQL_URL)
    ap.add_argument("--expected-ot-release", type=str, default=EXPECTED_OT_RELEASE)
    ap.add_argument("--pip-threshold", type=float, default=0.10)
    ap.add_argument("--max-ibdverse-datasets", type=int, default=8)
    ap.add_argument("--skip-2609", action="store_true", default=False)
    ap.add_argument("--force", action="store_true", default=False)
    args = ap.parse_args(argv)

    build_ibd_overlays(
        out_dir=args.out_dir,
        ot_url=args.ot_url,
        expected_ot_release=args.expected_ot_release,
        pip_threshold=args.pip_threshold,
        max_ibdverse_datasets=args.max_ibdverse_datasets,
        skip_2609=args.skip_2609,
        force=args.force,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
