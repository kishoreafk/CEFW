"""Automated invariance tests for shared temporal universe selection and OT 26.12 version guard."""

from __future__ import annotations

import gzip
import io
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import polars as pl
import pytest

from cefw_act.data.proxy_replay import RealT2DProxyReplayOracle
from cefw_act.data.proxy_replay_ad import (
    AD_EQTL_TO_GTEX_V10,
    AD_HELDOUT_TISSUES,
    AD_OBS_TISSUES,
    RealADPrimeKGReplayOracle,
)
from cefw_act.data.proxy_replay_v3 import (
    EQTL_TO_GTEX_V10,
    HELDOUT_TISSUES_DEFAULT,
    OBS_TISSUES_DEFAULT,
    RealT2DPrimeKGReplayOracle,
)
from cefw_act.data.proxy_replay_v4 import RealADv4Oracle, RealT2Dv4Oracle
from cefw_act.data.universe_selection import select_temporal_gene_universe
from cefw_act.scripts import build_ad_overlay


ALL_GTEX_TISSUES: List[str] = sorted(
    set(EQTL_TO_GTEX_V10.values())
    | set(AD_EQTL_TO_GTEX_V10.values())
    | {f"Extra_Tissue_{i:02d}" for i in range(15)}
)


def _write_synthetic_gtex(path: Path, gene_ids: List[str], seed: int = 7) -> None:
    rng = np.random.default_rng(seed)
    with gzip.open(path, "wt") as f:
        f.write("#1.2\n")
        f.write(f"{len(gene_ids)}\t{len(ALL_GTEX_TISSUES)}\n")
        f.write("Name\tDescription\t" + "\t".join(ALL_GTEX_TISSUES) + "\n")
        for idx, gid in enumerate(gene_ids):
            vals = rng.uniform(0.1, 25.0, size=len(ALL_GTEX_TISSUES))
            f.write(f"{gid}.1\tGENE{idx}\t" + "\t".join(f"{v:.3f}" for v in vals) + "\n")


def _write_synthetic_primekg(primekg_dir: Path, gene_symbols: List[str]) -> None:
    primekg_dir.mkdir(parents=True, exist_ok=True)
    node_rows = []
    sym_to_idx: Dict[str, str] = {}
    nid = 0
    for sym in gene_symbols:
        node_rows.append({"node_index": str(nid), "node_type": "gene/protein", "node_name": sym})
        sym_to_idx[sym] = str(nid)
        nid += 1

    # Add direct T2D & AD disease nodes that must be stripped
    t2d_nid = str(nid); nid += 1
    ad_nid = str(nid); nid += 1
    node_rows.append({"node_index": t2d_nid, "node_type": "disease", "node_name": "type 2 diabetes mellitus"})
    node_rows.append({"node_index": ad_nid, "node_type": "disease", "node_name": "Alzheimer disease"})

    # Add non-target context nodes (pathway / drug / unrelated disease)
    ctx_nids = []
    for c_i, c_type in enumerate(["pathway", "pathway", "drug", "drug", "disease", "disease"]):
        cid = str(nid); nid += 1
        node_rows.append({"node_index": cid, "node_type": c_type, "node_name": f"ctx_{c_type}_{c_i}"})
        ctx_nids.append(cid)

    pl.DataFrame(node_rows).write_csv(primekg_dir / "nodes.csv")

    edge_rows = []
    # Direct disease edges (must be stripped by loaders)
    for sym in gene_symbols[:6]:
        edge_rows.append({"relation": "disease_protein", "display_relation": "associated", "x_index": sym_to_idx[sym], "y_index": t2d_nid})
        edge_rows.append({"relation": "disease_protein", "display_relation": "associated", "x_index": sym_to_idx[sym], "y_index": ad_nid})

    # PPI edges across genes
    for i in range(len(gene_symbols)):
        for j in (i + 1, i + 3, i + 7):
            if j < len(gene_symbols):
                edge_rows.append({
                    "relation": "protein_protein",
                    "display_relation": "ppi",
                    "x_index": sym_to_idx[gene_symbols[i]],
                    "y_index": sym_to_idx[gene_symbols[j]],
                })

    # Context edges (each context node touches >= 8 genes so deg >= 4)
    for c_i, cid in enumerate(ctx_nids):
        for g_i in range(c_i, len(gene_symbols), 3):
            edge_rows.append({
                "relation": "gene_ctx",
                "display_relation": "ctx",
                "x_index": sym_to_idx[gene_symbols[g_i]],
                "y_index": cid,
            })

    pl.DataFrame(edge_rows).write_csv(primekg_dir / "edges.csv")


def _build_synthetic_tables(
    obs_tissues: List[str],
    heldout_tissues: List[str],
    include_pan: bool,
    perturb_future_and_heldout: bool = False,
) -> Tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame | None, List[str], List[str]]:
    # 40 observed-eligible genes + 5 held-out-only genes
    obs_gene_ids = [f"ENSG{10000000000 + i:011d}" for i in range(40)]
    heldout_only_ids = [f"ENSG{20000000000 + i:011d}" for i in range(5)]
    all_gene_ids = obs_gene_ids + heldout_only_ids
    all_symbols = [f"SYM{i:03d}" for i in range(len(all_gene_ids))]

    # Open Targets table:
    # - First 24 genes have positive score_2609
    # - Next 16 genes have score_2609 == 0.0 (candidates for synthetic new_2612 injection)
    # - Last 5 genes are held-out-only genes
    ot_rows = []
    for i, (gid, sym) in enumerate(zip(all_gene_ids, all_symbols)):
        score_09 = float(0.80 - 0.02 * i) if i < 24 else 0.0
        if not perturb_future_and_heldout:
            score_12 = score_09 + (0.05 if i < 24 else 0.0)
        else:
            # Mutate score_2612 aggressively and inject synthetic new_2612 targets on low-ranked genes
            if i < 24:
                score_12 = float(0.01 + 0.02 * i)
            else:
                score_12 = 0.99  # synthetic new_2612 target!
        ot_rows.append({
            "targetId": gid,
            "symbol": sym,
            "score_2609": score_09,
            "score_2612": score_12,
            "delta": score_12 - score_09,
            "gwas_cs_2612": 0.4 if i % 3 == 0 else 0.0,
            "chembl_2612": 0.6 if i % 5 == 0 else 0.0,
            "clinical_2612": 0.6 if i % 5 == 0 else 0.0,
            "genetic_2612": 0.5 if i % 2 == 0 else 0.0,
        })
    ot = pl.DataFrame(ot_rows)

    # eQTL table: observed edges are identical between baseline and perturbed;
    # held-out tissue edges are heavily perturbed in the perturbed run.
    eq_rows = []
    for i, gid in enumerate(obs_gene_ids):
        # Assign 1..3 observed tissues deterministically
        n_obs = 3 if i < 12 else (2 if i < 26 else 1)
        for t_i in range(n_obs):
            t_name = obs_tissues[t_i % len(obs_tissues)]
            eq_rows.append({
                "gene_id": gid,
                "variant": f"chr1_{1000 + (i // 2) * 10}_A_G",
                "tissue": t_name,
                "beta": float(0.4 if (i + t_i) % 2 == 0 else -0.35),
                "se": 0.08,
                "pip": 0.85,
                "pvalue": 1e-6,
            })

        # Held-out tissue edges
        if not perturb_future_and_heldout:
            if i < 20:
                eq_rows.append({
                    "gene_id": gid,
                    "variant": f"chr2_{2000 + i}_C_T",
                    "tissue": heldout_tissues[i % len(heldout_tissues)],
                    "beta": -0.5,
                    "se": 0.09,
                    "pip": 0.9,
                    "pvalue": 1e-7,
                })
        else:
            # Perturb: add ALL 4 held-out tissues to the bottom-ranked genes and remove from top genes
            if i >= 20:
                for t_name in heldout_tissues:
                    for rep in range(3):
                        eq_rows.append({
                            "gene_id": gid,
                            "variant": f"chr2_{5000 + i * 10 + rep}_C_T",
                            "tissue": t_name,
                            "beta": 0.75,
                            "se": 0.07,
                            "pip": 0.95,
                            "pvalue": 1e-8,
                        })

    # Held-out-only genes (exist ONLY in heldout_tissues, never in obs_tissues)
    for j, gid in enumerate(heldout_only_ids):
        tissues_to_add = heldout_tissues if perturb_future_and_heldout else heldout_tissues[:1]
        for t_name in tissues_to_add:
            eq_rows.append({
                "gene_id": gid,
                "variant": f"chr3_{9000 + j}_G_A",
                "tissue": t_name,
                "beta": 0.9,
                "se": 0.05,
                "pip": 0.99,
                "pvalue": 1e-9,
            })
    eq = pl.DataFrame(eq_rows)

    # gnomAD v4.1 table
    gn_rows = []
    for i, (gid, sym) in enumerate(zip(all_gene_ids, all_symbols)):
        gn_rows.append({
            "gene": sym,
            "gene_id": gid,
            "lof.oe": 0.2 + 0.01 * i,
            "lof.pLI": 0.5,
            "lof.pNull": 0.2,
            "lof.pRec": 0.3,
            "lof.oe_ci.upper": 0.5 + 0.01 * i,
            "lof.z_score": 1.0 + 0.05 * i,
            "mis.oe": 0.7,
            "mis.oe_ci.upper": 0.9,
            "mis.z_score": 0.4 + 0.02 * i,
        })
    gn = pl.DataFrame(gn_rows)

    pan = None
    if include_pan:
        pan_rows = []
        for i, gid in enumerate(all_gene_ids):
            pan_rows.append({
                "gene_id": gid,
                "n_vars_eur": float(10 + i),
                "csa_missing_frac": float((i % 10) / 10.0),
                "max_nlp_eur": float(2.0 + 0.1 * i),
                "mean_nlp_eur": float(1.0 + 0.05 * i),
                "n_sig_eur_1e3": float(i % 4),
                "eur_lead_beta": float(0.15 if i % 2 == 0 else -0.15),
                "eur_lead_se": 0.05,
                "eur_lead_af_case": 0.2,
                "sh_eur_beta": float(0.2 if i % 2 == 0 else -0.2),
                "sh_eur_se": 0.06,
                "sh_csa_beta": float(-0.25 if i % 3 == 0 else 0.15),
                "sh_csa_se": 0.07,
                "sh_eur_csa_sign_conflict": int(1 if i % 3 == 0 else 0),
            })
        pan = pl.DataFrame(pan_rows)

    return ot, eq, gn, pan, all_gene_ids, all_symbols


def _assert_edge_arrays_equal(a, b) -> None:
    assert len(a) == len(b)
    edges_a = sorted(
        zip(
            a.src.tolist(),
            a.dst.tolist(),
            a.rel_type.tolist(),
            a.ancestry.tolist(),
            np.round(a.sign, 6).tolist(),
            np.round(a.beta, 6).tolist(),
        )
    )
    edges_b = sorted(
        zip(
            b.src.tolist(),
            b.dst.tolist(),
            b.rel_type.tolist(),
            b.ancestry.tolist(),
            np.round(b.sign, 6).tolist(),
            np.round(b.beta, 6).tolist(),
        )
    )
    assert edges_a == edges_b


def test_universe_selection_excludes_heldout_and_future_and_sorts_canonically() -> None:
    ot_base, eq_base, gn_base, pan_base, _, _ = _build_synthetic_tables(
        OBS_TISSUES_DEFAULT, HELDOUT_TISSUES_DEFAULT, include_pan=True, perturb_future_and_heldout=False
    )
    ot_pert, eq_pert, gn_pert, pan_pert, _, _ = _build_synthetic_tables(
        OBS_TISSUES_DEFAULT, HELDOUT_TISSUES_DEFAULT, include_pan=True, perturb_future_and_heldout=True
    )

    # Also add duplicate targetId rows in ot_pert to verify deduplication
    ot_pert_duped = pl.concat([ot_pert, ot_pert.head(5)])

    ot_cols = ["targetId", "symbol", "score_2609", "score_2612", "gwas_cs_2612", "chembl_2612", "genetic_2612"]
    res_base = select_temporal_gene_universe(
        ot=ot_base, eq=eq_base, gn=gn_base, obs_tissues=OBS_TISSUES_DEFAULT,
        max_genes=25, ot_columns=ot_cols, pan=pan_base, min_gnomad_genes=10,
    )
    res_pert = select_temporal_gene_universe(
        ot=ot_pert_duped, eq=eq_pert, gn=gn_pert, obs_tissues=OBS_TISSUES_DEFAULT,
        max_genes=25, ot_columns=ot_cols, pan=pan_pert, min_gnomad_genes=10,
    )

    assert len(res_base.gene_ids) == 25
    assert res_base.gene_ids == sorted(res_base.gene_ids)
    assert res_base.gene_ids == res_pert.gene_ids
    assert res_base.gene_to_idx == res_pert.gene_to_idx
    assert res_base.gene_to_idx == {g: i for i, g in enumerate(res_base.gene_ids)}
    # Held-out-only genes must never enter the universe
    assert all(not g.startswith("ENSG2") for g in res_base.gene_ids)


@pytest.mark.parametrize("oracle_kind", ["t2d_v4", "t2d_v3", "t2d_legacy"])
def test_t2d_oracles_invariant_to_score_2612_new_2612_and_heldout_tissues(
    tmp_path: Path, oracle_kind: str
) -> None:
    base_dir = tmp_path / "base"
    pert_dir = tmp_path / "pert"
    primekg_dir = tmp_path / "primekg"
    gtex_path = tmp_path / "gtex.gct.gz"
    base_dir.mkdir()
    pert_dir.mkdir()

    ot_b, eq_b, gn_b, pan_b, all_gids, all_syms = _build_synthetic_tables(
        OBS_TISSUES_DEFAULT, HELDOUT_TISSUES_DEFAULT, include_pan=True, perturb_future_and_heldout=False
    )
    ot_p, eq_p, gn_p, pan_p, _, _ = _build_synthetic_tables(
        OBS_TISSUES_DEFAULT, HELDOUT_TISSUES_DEFAULT, include_pan=True, perturb_future_and_heldout=True
    )

    for d, ot, eq, gn, pan in [(base_dir, ot_b, eq_b, gn_b, pan_b), (pert_dir, ot_p, eq_p, gn_p, pan_p)]:
        ot.write_parquet(d / "ot_t2d_2609_2612_merged.parquet")
        eq.write_parquet(d / "eqtl_r8_highpip_edges.parquet")
        gn.write_parquet(d / "gnomad_v41_primekg_genes.parquet")
        assert pan is not None
        pan.write_parquet(d / "pan_ukbb_t2d_gene_eur_csa.parquet")

    _write_synthetic_primekg(primekg_dir, all_syms)
    _write_synthetic_gtex(gtex_path, all_gids)

    common_kwargs = dict(seed=42, max_genes=28, num_candidates=5, num_cal_genes=5)
    if oracle_kind == "t2d_v4":
        o_base = RealT2Dv4Oracle(base_dir, primekg_dir, gtex_path, **common_kwargs)
        o_pert = RealT2Dv4Oracle(pert_dir, primekg_dir, gtex_path, **common_kwargs)
    elif oracle_kind == "t2d_v3":
        o_base = RealT2DPrimeKGReplayOracle(base_dir, primekg_dir, gtex_path, **common_kwargs)
        o_pert = RealT2DPrimeKGReplayOracle(pert_dir, primekg_dir, gtex_path, **common_kwargs)
    else:
        o_base = RealT2DProxyReplayOracle(base_dir, **common_kwargs)
        o_pert = RealT2DProxyReplayOracle(pert_dir, **common_kwargs)

    assert o_base.gene_ids == sorted(o_base.gene_ids)
    assert o_base.gene_ids == o_pert.gene_ids
    assert o_base.gene_to_idx == o_pert.gene_to_idx
    _assert_edge_arrays_equal(o_base.obs_edges_0, o_pert.obs_edges_0)

    if oracle_kind in ("t2d_v4", "t2d_v3"):
        assert len(o_base.primekg_meta["ppi_pairs"]) > 0
        assert len(o_base.primekg_meta["ctx_edges"]) > 0
        assert o_base.primekg_meta["ppi_pairs"] == o_pert.primekg_meta["ppi_pairs"]
        assert o_base.primekg_meta["ctx_edges"] == o_pert.primekg_meta["ctx_edges"]


@pytest.mark.parametrize("oracle_kind", ["ad_v4", "ad_v3"])
def test_ad_oracles_invariant_to_score_2612_new_2612_and_heldout_tissues(
    tmp_path: Path, oracle_kind: str
) -> None:
    base_dir = tmp_path / "base_ad"
    pert_dir = tmp_path / "pert_ad"
    primekg_dir = tmp_path / "primekg_ad"
    gtex_path = tmp_path / "gtex_ad.gct.gz"
    gnomad_path = tmp_path / "gnomad.parquet"
    base_dir.mkdir()
    pert_dir.mkdir()

    ot_b, eq_b, gn_b, _, all_gids, all_syms = _build_synthetic_tables(
        AD_OBS_TISSUES, AD_HELDOUT_TISSUES, include_pan=False, perturb_future_and_heldout=False
    )
    ot_p, eq_p, _, _, _, _ = _build_synthetic_tables(
        AD_OBS_TISSUES, AD_HELDOUT_TISSUES, include_pan=False, perturb_future_and_heldout=True
    )

    gn_b.write_parquet(gnomad_path)
    for d, ot, eq in [(base_dir, ot_b, eq_b), (pert_dir, ot_p, eq_p)]:
        ot.write_parquet(d / "ot_ad_2609_2612_merged.parquet")
        ot.write_parquet(d / "ot_ad_2609_2612_v4.parquet")
        eq.write_parquet(d / "eqtl_ad_highpip_edges.parquet")

    _write_synthetic_primekg(primekg_dir, all_syms)
    _write_synthetic_gtex(gtex_path, all_gids)

    common_kwargs = dict(seed=42, max_genes=28, num_candidates=5, num_cal_genes=5)
    if oracle_kind == "ad_v4":
        o_base = RealADv4Oracle(base_dir, gnomad_path, primekg_dir, gtex_path, **common_kwargs)
        o_pert = RealADv4Oracle(pert_dir, gnomad_path, primekg_dir, gtex_path, **common_kwargs)
    else:
        o_base = RealADPrimeKGReplayOracle(base_dir, gnomad_path, primekg_dir, gtex_path, **common_kwargs)
        o_pert = RealADPrimeKGReplayOracle(pert_dir, gnomad_path, primekg_dir, gtex_path, **common_kwargs)

    assert o_base.gene_ids == sorted(o_base.gene_ids)
    assert o_base.gene_ids == o_pert.gene_ids
    assert o_base.gene_to_idx == o_pert.gene_to_idx
    assert len(o_base.primekg_meta["ppi_pairs"]) > 0
    assert len(o_base.primekg_meta["ctx_edges"]) > 0
    assert o_base.primekg_meta["ppi_pairs"] == o_pert.primekg_meta["ppi_pairs"]
    assert o_base.primekg_meta["ctx_edges"] == o_pert.primekg_meta["ctx_edges"]
    _assert_edge_arrays_equal(o_base.obs_edges_0, o_pert.obs_edges_0)


class _FakeHTTPResponse:
    def __init__(self, payload: dict):
        self._bytes = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._bytes

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


def test_fetch_ot_2612_graphql_metadata_aborts_on_version_mismatch(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def fake_urlopen(req, timeout=None, context=None):
        calls.append(json.loads(req.data.decode("utf-8"))["query"])
        return _FakeHTTPResponse({
            "data": {"meta": {"dataVersion": {"year": "27", "month": "03", "iteration": "0"}}}
        })

    monkeypatch.setattr(build_ad_overlay.urllib.request, "urlopen", fake_urlopen)

    with pytest.raises(build_ad_overlay.OpenTargetsVersionError, match="26.12"):
        build_ad_overlay.fetch_ot_2612_graphql_metadata()

    # Must fail fast on preflight before issuing any associatedTargets pagination query
    assert len(calls) == 1
    assert "dataVersion" in calls[0]


def test_fetch_ot_2612_graphql_metadata_accepts_2612_and_deduplicates(monkeypatch: pytest.MonkeyPatch) -> None:
    responses = iter([
        {"data": {"meta": {"dataVersion": {"year": "26", "month": "12", "iteration": "0"}}}},
        {
            "data": {
                "disease": {
                    "associatedTargets": {
                        "count": 2,
                        "rows": [
                            {
                                "score": 0.8,
                                "target": {"id": "ENSG00000130203", "approvedSymbol": "APOE"},
                                "datatypeScores": [{"id": "genetic_association", "score": 0.7}],
                                "datasourceScores": [{"id": "chembl", "score": 0.5}],
                            },
                            {
                                "score": 0.8,
                                "target": {"id": "ENSG00000130203", "approvedSymbol": "APOE"},
                                "datatypeScores": [{"id": "genetic_association", "score": 0.7}],
                                "datasourceScores": [{"id": "chembl", "score": 0.5}],
                            },
                        ],
                    }
                }
            }
        },
    ])

    def fake_urlopen(req, timeout=None, context=None):
        return _FakeHTTPResponse(next(responses))

    monkeypatch.setattr(build_ad_overlay.urllib.request, "urlopen", fake_urlopen)
    df = build_ad_overlay.fetch_ot_2612_graphql_metadata()
    assert len(df) == 1
    assert df["targetId"].to_list() == ["ENSG00000130203"]
    assert build_ad_overlay._LAST_VERIFIED_OT_VERSION == "26.12"


def test_download_ot_ad_deduplicates_df_2612_and_writes_manifest_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(build_ad_overlay, "OUT", tmp_path)
    monkeypatch.setattr(build_ad_overlay, "_LAST_VERIFIED_OT_VERSION", "26.12")

    # Return duplicated targetId rows from mocked fetch_ot_2612_graphql_metadata
    dup_df_2612 = pl.DataFrame([
        {
            "targetId": "ENSG00000130203",
            "symbol": "APOE",
            "score_2612": 0.9,
            "genetic_2612": 0.8,
            "clinical_2612": 0.4,
            "lit_2612": 0.7,
            "animal_2612": 0.2,
            "gwas_cs_2612": 0.85,
            "chembl_2612": 0.4,
        },
        {
            "targetId": "ENSG00000130203",
            "symbol": "APOE",
            "score_2612": 0.9,
            "genetic_2612": 0.8,
            "clinical_2612": 0.4,
            "lit_2612": 0.7,
            "animal_2612": 0.2,
            "gwas_cs_2612": 0.85,
            "chembl_2612": 0.4,
        },
        {
            "targetId": "ENSG00000142192",
            "symbol": "APP",
            "score_2612": 0.85,
            "genetic_2612": 0.75,
            "clinical_2612": 0.6,
            "lit_2612": 0.8,
            "animal_2612": 0.5,
            "gwas_cs_2612": 0.7,
            "chembl_2612": 0.6,
        },
    ])
    monkeypatch.setattr(build_ad_overlay, "fetch_ot_2612_graphql_metadata", lambda: dup_df_2612)
    monkeypatch.setattr(build_ad_overlay, "_list_parts", lambda _url: ["part-00000.parquet"])
    monkeypatch.setattr(
        build_ad_overlay,
        "_fetch_ot_part",
        lambda _args: [
            {"targetId": "ENSG00000130203", "score_2609": 0.85},
            {"targetId": "ENSG00000142192", "score_2609": 0.80},
        ],
    )

    merged = build_ad_overlay.download_ot_ad()
    assert len(merged) == 2
    assert merged["targetId"].n_unique() == 2

    manifest_path = tmp_path / "ad_overlay_manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text())
    assert manifest["ot_2612_data_version"] == "26.12"


def test_universe_selection_module_has_no_future_or_heldout_references() -> None:
    src = Path(select_temporal_gene_universe.__code__.co_filename).read_text()
    # Inspect code body (excluding docstring) to guarantee no future/held-out tokens in selection logic
    code_body = src.split('"""', 2)[-1]
    assert "score_2612" not in code_body
    assert "new_2612" not in code_body
    assert "heldout_tissues" not in code_body
    assert '"delta"' not in code_body
