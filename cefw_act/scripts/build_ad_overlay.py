"""Build zero-leakage Alzheimer's Disease (MONDO_0004975) open replay bundle.

Sources (100% open-access):
  1. eQTL Catalogue SuSiE credible sets (8 brain/myeloid studies: 4 observed, 4 held-out)
     - Observed:  QTD000171 (GTEx brain_cortex), QTD000176 (GTEx brain_frontal_cortex),
                  QTD000166 (GTEx brain_cerebellum), QTD000356 (GTEx blood)
     - Held-out:  QTD000434 (ROSMAP DLPFC), QTD000181 (GTEx brain_hippocampus),
                  QTD000146 (GTEx brain_amygdala), QTD000609 (OneK1K CD14_Mono)
  2. Open Targets Platform 26.09 -> 26.12 direct associations for MONDO_0004975
     (scores strictly used as train/cal 26.09 labels and eval 26.12 labels — NEVER features!)
  3. Existing cached gnomad_v41_primekg_genes.parquet (gene symbols + constraint features).

Writes to cache/ad_overlays/:
  - eqtl_ad_highpip_edges.parquet
  - ot_ad_2609_2612_merged.parquet
  - ad_overlay_manifest.json
"""

from __future__ import annotations

import concurrent.futures as cf
import gzip
import io
import json
import re
import ssl
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import polars as pl
import pyarrow.parquet as pq

from cefw_act.data.split_verifier import assert_unique_keys, deduplicate_by_key

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "cache" / "ad_overlays"
OUT.mkdir(parents=True, exist_ok=True)
CTX = ssl.create_default_context()
DISEASE_ID = "MONDO_0004975"
OT_GRAPHQL_URL = "https://api.platform.opentargets.org/api/v4/graphql"
EXPECTED_OT_RELEASE = "26.12"
_LAST_VERIFIED_OT_VERSION: Optional[str] = None


class OpenTargetsVersionError(RuntimeError):
    """Raised when the live Open Targets GraphQL API dataVersion does not match the pinned release."""

AD_EQTL_STUDIES: List[Tuple[str, str, str]] = [
    ("QTS000015", "QTD000171", "QTD000171_GTEx_brain_cortex"),
    ("QTS000015", "QTD000176", "QTD000176_GTEx_brain_frontal_cortex"),
    ("QTS000015", "QTD000166", "QTD000166_GTEx_brain_cerebellum"),
    ("QTS000015", "QTD000356", "QTD000356_GTEx_blood"),
    ("QTS000025", "QTD000434", "QTD000434_ROSMAP_DLPFC"),
    ("QTS000015", "QTD000181", "QTD000181_GTEx_brain_hippocampus"),
    ("QTS000015", "QTD000146", "QTD000146_GTEx_brain_amygdala"),
    ("QTS000038", "QTD000609", "QTD000609_OneK1K_CD14_Mono"),
]


def fetch(url: str, timeout: int = 60, retries: int = 5) -> bytes:
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "cefw-act/1.0"})
            with urllib.request.urlopen(req, timeout=timeout, context=CTX) as r:
                return r.read()
        except Exception as e:
            if i == retries - 1:
                raise RuntimeError(f"Failed {url}: {e}") from e
            time.sleep(1.5 * (i + 1))
    raise RuntimeError(url)


def download_eqtl_ad() -> pl.DataFrame:
    out_p = OUT / "eqtl_ad_highpip_edges.parquet"
    if out_p.exists():
        print(f"Using cached {out_p}")
        return pl.read_parquet(out_p)

    frames = []
    for qts, qtd, label in AD_EQTL_STUDIES:
        url = f"https://ftp.ebi.ac.uk/pub/databases/spot/eQTL/susie/{qts}/{qtd}/{qtd}.credible_sets.tsv.gz"
        print(f"  Downloading {label} ...")
        raw = fetch(url, timeout=90)
        df = pl.read_csv(
            io.BytesIO(gzip.decompress(raw)),
            separator="\t",
            columns=["gene_id", "variant", "beta", "se", "pip", "pvalue"],
            infer_schema_length=5000,
        )
        df = df.with_columns([
            pl.col("gene_id").cast(pl.Utf8).str.split(".").list.first(),
            pl.col("beta").cast(pl.Float32, strict=False),
            pl.col("se").cast(pl.Float32, strict=False),
            pl.col("pip").cast(pl.Float32, strict=False),
            pl.col("pvalue").cast(pl.Float64, strict=False),
            pl.lit(label).alias("tissue"),
        ]).filter(
            pl.col("gene_id").str.starts_with("ENSG")
            & pl.col("pip").is_not_null()
            & (pl.col("pip") >= 0.10)
            & pl.col("beta").is_not_null()
            & pl.col("se").is_not_null()
        ).select(["gene_id", "variant", "tissue", "beta", "se", "pip", "pvalue"])
        print(f"    -> {len(df)} high-PIP (pip>=0.10) edges, {df['gene_id'].n_unique()} genes")
        frames.append(df)

    full = pl.concat(frames)
    full.write_parquet(out_p)
    print(f"Saved {out_p}: {len(full)} total edges across {full['tissue'].n_unique()} tissues, {full['gene_id'].n_unique()} genes")
    return full


def _list_parts(base_url: str) -> List[str]:
    html = fetch(base_url, timeout=30).decode(errors="replace")
    return sorted(set(re.findall(r'href="(part-[^"]+\.parquet)"', html)))


def fetch_to_bytes_curl(url: str) -> bytes:
    import subprocess
    res = subprocess.run(
        ["curl", "-sSL", "--fail", "--retry", "5", "--retry-delay", "2", "--retry-all-errors", "--max-time", "240", url],
        capture_output=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"curl failed ({res.returncode}) for {url}: {res.stderr.decode(errors='replace')[:200]}")
    return res.stdout


def _fetch_ot_part(args: Tuple[str, str, str]) -> List[dict]:
    base_url, part, release = args
    raw = fetch_to_bytes_curl(base_url + part)
    tbl = pq.read_table(io.BytesIO(raw))
    names = set(tbl.schema.names)
    d_col = "diseaseId"
    t_col = "targetId"
    s_col = "associationScore" if "associationScore" in names else "score"
    df = pl.from_arrow(tbl.select([d_col, t_col, s_col])).filter(pl.col(d_col) == DISEASE_ID)
    if len(df) == 0:
        return []
    return [
        {"targetId": str(r[0]), f"score_{release}": float(r[1])}
        for r in df.select([t_col, s_col]).iter_rows()
    ]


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
    url: str = OT_GRAPHQL_URL,
) -> str:
    """Query Open Targets GraphQL meta.dataVersion and fail fast on any release mismatch."""
    query = "{ meta { dataVersion { year month iteration } } }"
    req = urllib.request.Request(
        url,
        data=json.dumps({"query": query}).encode(),
        headers={"Content-Type": "application/json", "User-Agent": "cefw-act/1.0"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30, context=CTX) as r:
        payload = json.loads(r.read().decode())
    if payload.get("errors"):
        raise OpenTargetsVersionError(
            f"Open Targets GraphQL meta.dataVersion query returned errors: {payload['errors']}"
        )
    data_version = (payload.get("data") or {}).get("meta", {}).get("dataVersion")
    actual_release = _format_ot_data_version(data_version)
    if actual_release != expected_release:
        raise OpenTargetsVersionError(
            f"Open Targets GraphQL meta.dataVersion mismatch: expected '{expected_release}', got '{actual_release}'"
        )
    return actual_release


def _record_verified_ot_version_in_manifest(verified_version: str) -> None:
    """Write or update ot_2612_data_version in ad_overlay_manifest.json."""
    manifest_p = OUT / "ad_overlay_manifest.json"
    manifest: Dict[str, Any] = {}
    if manifest_p.exists():
        try:
            manifest = json.loads(manifest_p.read_text())
        except json.JSONDecodeError:
            manifest = {}
    manifest["ot_2612_data_version"] = verified_version
    manifest_p.write_text(json.dumps(manifest, indent=2))


def fetch_ot_2612_graphql_metadata(expected_release: str = EXPECTED_OT_RELEASE) -> pl.DataFrame:
    """Pull exact 26.12 AD target symbols, overall score, datatypeScores, and datasourceScores."""
    global _LAST_VERIFIED_OT_VERSION
    _LAST_VERIFIED_OT_VERSION = None
    verified_version = verify_ot_graphql_data_version(
        expected_release=expected_release,
        url=OT_GRAPHQL_URL,
    )
    _LAST_VERIFIED_OT_VERSION = verified_version
    print(f"  Verified Open Targets GraphQL meta.dataVersion == {verified_version}")

    url = OT_GRAPHQL_URL
    rows = []
    idx = 0
    size = 500
    total = None
    while True:
        query = (
            f'{{ disease(efoId: "{DISEASE_ID}") {{ '
            f'associatedTargets(page: {{index: {idx}, size: {size}}}) {{ '
            f'count rows {{ score target {{ id approvedSymbol }} '
            f'datatypeScores {{ id score }} datasourceScores {{ id score }} }} }} }} }}'
        )
        req = urllib.request.Request(
            url,
            data=json.dumps({"query": query}).encode(),
            headers={"Content-Type": "application/json", "User-Agent": "cefw-act/1.0"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=45, context=CTX) as r:
            payload = json.loads(r.read().decode())
        at = payload["data"]["disease"]["associatedTargets"]
        if total is None:
            total = int(at["count"])
            print(f"  OT 26.12 GraphQL AD total targets: {total}")
        batch = at["rows"]
        if not batch:
            break
        for row in batch:
            dt = {x["id"]: float(x["score"]) for x in (row.get("datatypeScores") or [])}
            ds = {x["id"]: float(x["score"]) for x in (row.get("datasourceScores") or [])}
            rows.append({
                "targetId": row["target"]["id"],
                "symbol": row["target"]["approvedSymbol"] or "",
                "score_2612": float(row["score"]),
                "genetic_2612": dt.get("genetic_association", 0.0),
                "clinical_2612": dt.get("known_drug", 0.0),
                "lit_2612": dt.get("literature", 0.0),
                "animal_2612": dt.get("animal_model", 0.0),
                "gwas_cs_2612": max(ds.get("gwas_credible_sets", 0.0), ds.get("ot_genetics_portal", 0.0)),
                "chembl_2612": ds.get("chembl", 0.0),
            })
        idx += 1
        if idx * size >= total:
            break
    df = pl.DataFrame(rows)
    if len(df) > 0:
        df = df.unique(subset=["targetId"], keep="first", maintain_order=True)
    print(f"  Fetched {len(df)} unique AD targets from OT {verified_version} GraphQL")
    return df


def merge_ot_2609_2612(df_2612: pl.DataFrame, df_2609: pl.DataFrame) -> pl.DataFrame:
    """Deterministically deduplicate df_2612 and df_2609 on targetId, assert uniqueness, and join."""
    df_2612_clean = deduplicate_by_key(
        df_2612,
        "targetId",
        sort_by=["targetId", "score_2612"],
        descending=[False, True],
        name="df_2612",
    )
    df_2609_clean = deduplicate_by_key(
        df_2609,
        "targetId",
        sort_by=["targetId", "score_2609"],
        descending=[False, True],
        name="df_2609",
    )
    assert_unique_keys(df_2612_clean, "targetId", name="df_2612")
    assert_unique_keys(df_2609_clean, "targetId", name="df_2609")
    merged = df_2612_clean.join(df_2609_clean, on="targetId", how="full", coalesce=True).with_columns([
        pl.col("score_2612").fill_null(0.0).cast(pl.Float32),
        pl.col("score_2609").fill_null(0.0).cast(pl.Float32),
        pl.col("symbol").fill_null(""),
        pl.col("genetic_2612").fill_null(0.0).cast(pl.Float32),
        pl.col("clinical_2612").fill_null(0.0).cast(pl.Float32),
        pl.col("lit_2612").fill_null(0.0).cast(pl.Float32),
        pl.col("animal_2612").fill_null(0.0).cast(pl.Float32),
        pl.col("gwas_cs_2612").fill_null(0.0).cast(pl.Float32),
        pl.col("chembl_2612").fill_null(0.0).cast(pl.Float32),
    ]).with_columns((pl.col("score_2612") - pl.col("score_2609")).alias("delta"))
    assert_unique_keys(merged, "targetId", name="ot_ad_merged")
    return merged


def download_ot_ad() -> pl.DataFrame:
    out_p = OUT / "ot_ad_2609_2612_merged.parquet"
    if out_p.exists():
        print(f"Using cached {out_p}")
        return pl.read_parquet(out_p)

    # 1. 26.12 exact metadata via GraphQL (~15s total, includes symbol + chembl + gwas_cs!)
    df_2612 = fetch_ot_2612_graphql_metadata()
    verified_version = _LAST_VERIFIED_OT_VERSION or EXPECTED_OT_RELEASE
    if len(df_2612) > 0:
        df_2612 = df_2612.unique(subset=["targetId"], keep="first", maintain_order=True)

    # 2. 26.09 exact scores from EBI Open Targets 26.09 parquet dump (2 workers + curl retry)
    base_2609 = "https://ftp.ebi.ac.uk/pub/databases/opentargets/platform/26.09/output/association_overall_direct/"
    parts_09 = _list_parts(base_2609)
    print(f"  Streaming OT 26.09 association_overall_direct ({len(parts_09)} parts, curl retry, 2 workers)...")
    rows_09: List[dict] = []
    done = 0
    with cf.ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(_fetch_ot_part, (base_2609, pt, "2609")) for pt in parts_09]
        for fut in cf.as_completed(futs):
            part_rows = fut.result()
            rows_09.extend(part_rows)
            done += 1
            print(f"    part {done}/{len(parts_09)} -> +{len(part_rows)} AD rows", flush=True)
    df_2609 = pl.DataFrame(rows_09)
    print(f"  Extracted {len(df_2609)} AD target rows from OT 26.09 FTP")

    merged = merge_ot_2609_2612(df_2612, df_2609)

    merged.write_parquet(out_p)
    _record_verified_ot_version_in_manifest(verified_version)
    n_new = int(((merged["score_2609"] == 0.0) & (merged["score_2612"] > 0.0)).sum())
    n_ch = int((merged["chembl_2612"] > 0.0).sum())
    n_gw = int((merged["gwas_cs_2612"] > 0.0).sum())
    print(f"Saved {out_p}: total={len(merged)}, new_2612={n_new}, chembl_2612={n_ch}, gwas_cs_2612={n_gw}")
    return merged


def main() -> int:
    t0 = time.perf_counter()
    eq = download_eqtl_ad()
    ot = download_ot_ad()
    n_ov = len(set(eq["gene_id"].to_list()) & set(ot["targetId"].to_list()))
    existing_version = None
    manifest_p = OUT / "ad_overlay_manifest.json"
    if manifest_p.exists():
        try:
            existing_version = json.loads(manifest_p.read_text()).get("ot_2612_data_version")
        except json.JSONDecodeError:
            existing_version = None
    verified_version = _LAST_VERIFIED_OT_VERSION or existing_version or EXPECTED_OT_RELEASE
    manifest = {
        "disease_id": DISEASE_ID,
        "disease_name": "Alzheimer disease",
        "ot_2612_data_version": verified_version,
        "eqtl_edges": len(eq),
        "eqtl_genes": int(eq["gene_id"].n_unique()),
        "eqtl_tissues": sorted(eq["tissue"].unique().to_list()),
        "ot_merged_genes": len(ot),
        "ot_new_2612": int(((ot["score_2609"] == 0.0) & (ot["score_2612"] > 0.0)).sum()),
        "ot_chembl_2612": int((ot["chembl_2612"] > 0.0).sum()),
        "overlap_eqtl_ot": n_ov,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    manifest_p.write_text(json.dumps(manifest, indent=2))
    print("AD Overlay Manifest:", json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
