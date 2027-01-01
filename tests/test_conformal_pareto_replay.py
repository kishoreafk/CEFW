"""Unit tests for Phase 2 read-only conformal efficiency–coverage Pareto replay & witness extractor."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pytest

from cefw_act.acquisition.conformal_shortlist import ConformalShortlistTracker
from cefw_act.scripts import analyze_conformal_pareto as acp
from cefw_act.scripts.run_v4_gates import strata_names_for


def _build_synthetic_canonical_dataset(
    disease: str,
    seeds: List[int],
    *,
    alpha: float = 0.10,
    tv_gamma: float = 0.80,
    pac_delta: Optional[float] = 0.012,
    adaptive_density_ratio: bool = True,
    n_cal: int = 240,
    n_cand: int = 350,
    n_rounds: int = 5,
) -> Dict[str, Any]:
    """Build a synthetic locked canonical JSON matching run_canonical_locked.py's exact schema."""
    strata_names = strata_names_for(disease)
    tissues = ["pancreas", "liver", "adipose_visceral"] if disease == "t2d" else ["cortex", "hippocampus", "microglia"]
    gene_prefix = "T2D" if disease == "t2d" else "AD"

    per_seed: Dict[str, Any] = {}
    for s_idx, seed in enumerate(seeds):
        rng = np.random.default_rng(seed + (0 if disease == "t2d" else 10_000))
        cal_groups = np.arange(n_cal, dtype=np.int64) % 4
        cand_groups = np.arange(n_cand, dtype=np.int64) % 4
        cal_degrees = rng.integers(1, 20, size=n_cal, dtype=np.int64)
        cand_degrees = rng.integers(1, 20, size=n_cand, dtype=np.int64)

        # Latent signal + binary labels
        cal_signal = rng.normal(0.0, 1.3, size=n_cal)
        cand_signal = rng.normal(0.0, 1.3, size=n_cand)
        cal_probs_true = 1.0 / (1.0 + np.exp(-cal_signal))
        cand_probs_true = 1.0 / (1.0 + np.exp(-cand_signal))
        cal_y = (rng.random(n_cal) < cal_probs_true).astype(np.int64)
        cand_y = (rng.random(n_cand) < cand_probs_true).astype(np.int64)

        cp = ConformalShortlistTracker(
            alpha=alpha,
            eps_min=0.05,
            tv_gamma=tv_gamma,
            use_mvcp=False,
            mvcp_eta=0.08,
            use_mondrian_tv=True,
            adaptive_density_ratio=adaptive_density_ratio,
            pac_delta=pac_delta,
        )
        cp.reset(n_cal)

        trace_rounds: List[Dict[str, Any]] = []
        policy_rounds: List[Dict[str, Any]] = []

        for t in range(n_rounds + 1):
            # Mild shift across rounds so TV-decay and density-ratio weights are non-trivial
            shift = 0.08 * t
            cal_logits = np.round(cal_signal + rng.normal(0.0, 0.25, size=n_cal), 5)
            cand_logits = np.round(cand_signal + shift + rng.normal(0.0, 0.30, size=n_cand), 5)

            cp.update_density_ratio_weights(
                cal_logits,
                cal_groups,
                cand_logits,
                cand_groups,
                round_idx=t,
                cal_degrees=cal_degrees,
                cand_degrees=cand_degrees,
            )
            snap = cp.calibrate_and_evaluate(
                cal_logits,
                cal_y,
                cal_groups,
                cand_logits,
                cand_y,
                cand_groups,
                round_idx=t,
                group_names=strata_names,
                cand_shift_weights=None,
            )

            # Synthetic flipped_top50_witnesses schema matching run_canonical_locked.py
            flips: List[Dict[str, Any]] = []
            if t == 1:
                # Recurring top witness across ALL seeds
                flips.append({
                    "gene_idx": 1001,
                    "gene_id": f"ENSG_{gene_prefix}_0001",
                    "gene_name": f"{gene_prefix}_HUB1",
                    "round": t,
                    "acquired_tissue": tissues[0],
                    "acquired_ancestry": 1,
                    "rank_before": 68,
                    "rank_after": 12,
                    "score_before": 0.41234,
                    "score_after": round(1.25000 + 0.05 * s_idx, 5),
                    "delta_score": round(0.83766 + 0.05 * s_idx, 5),
                })
            if t == 2 and s_idx < 2:
                # Witness appearing in 2 seeds
                flips.append({
                    "gene_idx": 1002,
                    "gene_id": f"ENSG_{gene_prefix}_0002",
                    "gene_name": f"{gene_prefix}_MOD2",
                    "round": t,
                    "acquired_tissue": tissues[1],
                    "acquired_ancestry": 0,
                    "rank_before": 85,
                    "rank_after": 29,
                    "score_before": 0.25000,
                    "score_after": 0.89000,
                    "delta_score": 0.64000,
                })
            if t == 3 and s_idx == 0:
                # Single-seed witness with high delta_score
                flips.append({
                    "gene_idx": 1003,
                    "gene_id": f"ENSG_{gene_prefix}_0003",
                    "gene_name": f"{gene_prefix}_RARE3",
                    "round": t,
                    "acquired_tissue": tissues[2],
                    "acquired_ancestry": 1,
                    "rank_before": 110,
                    "rank_after": 44,
                    "score_before": 0.10000,
                    "score_after": 1.40000,
                    "delta_score": 1.30000,
                })

            trace_rounds.append({
                "round": t,
                "cal_logits": cal_logits.tolist(),
                "cand_logits": cand_logits.tolist(),
                "cal_groups": cal_groups.tolist(),
                "cand_groups": cand_groups.tolist(),
                "cal_degrees": cal_degrees.tolist(),
                "cand_degrees": cand_degrees.tolist(),
                "cal_weights": [round(float(w), 6) for w in cp.cal_weights],
                "queried_dst_genes": [1001, 1002] if t > 0 else [],
                "pi_sel": [0.1, 0.1] if t > 0 else [],
            })

            policy_rounds.append({
                "round": t,
                "cum_queried": t * 30,
                "empirical_coverage": snap.empirical_coverage,
                "shortlist_size": snap.shortlist_size,
                "group_coverages": dict(snap.group_coverages),
                "flipped_top50_witnesses": flips,
            })

        trace = {
            "T_scorer": 1.0,
            "tv_gamma": tv_gamma,
            "cal_gene_ids": list(range(n_cal)),
            "cal_y": cal_y.tolist(),
            "cand_y": cand_y.tolist(),
            "cal_groups": cal_groups.tolist(),
            "cand_groups": cand_groups.tolist(),
            "rounds": trace_rounds,
        }
        if pac_delta is not None:
            trace["pac_delta"] = pac_delta

        per_seed[str(seed)] = {
            "conformal_traces": {"cefw_canonical": trace},
            "policies": {
                "cefw_canonical": {
                    "policy": "cefw_canonical",
                    "rounds": policy_rounds,
                    "final_group_coverages": dict(policy_rounds[-1]["group_coverages"]),
                }
            },
        }

    return {
        "experiment": "canonical_locked_v4",
        "disease": disease,
        "primary_alpha": alpha,
        "primary_gamma": tv_gamma,
        "seeds": seeds,
        "policies": ["cefw_canonical"],
        "per_seed": per_seed,
    }


def test_zero_error_replay_verification_and_tamper_guard() -> None:
    """Assert max_replay_err == 0.0 (<= 1e-12) for both pac_delta=0.012 and pac_delta=0.05,
    and verify strict failure on tampered stored metrics even under python -O."""
    for pac_d in (0.012, 0.05):
        t2d = _build_synthetic_canonical_dataset("t2d", seeds=[42, 123, 2026], pac_delta=pac_d)
        rv = acp.verify_locked_replay("t2d", t2d, strict=True)
        assert rv["passed"] is True
        assert rv["max_replay_err"] == 0.0
        assert rv["max_replay_err"] <= 1e-12
        assert rv["max_cov_err"] == 0.0
        assert rv["max_shortlist_err"] == 0
        assert rv["max_final_group_cov_err"] == 0.0
        assert rv["locked_operating_point"]["pac_delta"] == pytest.approx(pac_d)

    # Tamper with empirical_coverage -> must raise AssertionError (active even under -O)
    t2d_bad_cov = _build_synthetic_canonical_dataset("t2d", seeds=[42], pac_delta=0.012)
    t2d_bad_cov["per_seed"]["42"]["policies"]["cefw_canonical"]["rounds"][1]["empirical_coverage"] += 0.01
    with pytest.raises(AssertionError, match="Zero-Error Replay Verification FAILED"):
        acp.verify_locked_replay("t2d", t2d_bad_cov, strict=True)

    # Tamper with shortlist_size -> must raise AssertionError
    t2d_bad_sl = _build_synthetic_canonical_dataset("t2d", seeds=[42], pac_delta=0.012)
    t2d_bad_sl["per_seed"]["42"]["policies"]["cefw_canonical"]["rounds"][2]["shortlist_size"] += 1
    with pytest.raises(AssertionError, match="Zero-Error Replay Verification FAILED"):
        acp.verify_locked_replay("t2d", t2d_bad_sl, strict=True)

    # Tamper with final_group_coverages -> must raise AssertionError
    t2d_bad_fg = _build_synthetic_canonical_dataset("t2d", seeds=[42], pac_delta=0.012)
    fg = t2d_bad_fg["per_seed"]["42"]["policies"]["cefw_canonical"]["final_group_coverages"]
    first_k = next(iter(fg.keys()))
    fg[first_k] = round(fg[first_k] - 0.02, 4)
    with pytest.raises(AssertionError, match="Zero-Error Replay Verification FAILED"):
        acp.verify_locked_replay("t2d", t2d_bad_fg, strict=True)


def test_pareto_sweep_8_points_monotonicity_and_metrics() -> None:
    """Verify all 8 Pareto grid points (5 nominal + 3 PAC) are evaluated for T2D, AD-NS,
    and Cross-Disease Mean with valid metrics and monotone PAC coverage-shortlist trade-off."""
    t2d = _build_synthetic_canonical_dataset("t2d", seeds=[42, 123, 2026], pac_delta=0.012)
    ad = _build_synthetic_canonical_dataset("ad", seeds=[42, 123, 2026], pac_delta=0.012)

    result = acp.analyze_conformal_pareto({"t2d": t2d, "ad": ad}, strict_replay=True)
    assert result["max_replay_err"] == 0.0

    for key in ("t2d", "ad"):
        rows = result["pareto"][key]
        assert len(rows) == 8
        nom = [r for r in rows if not r["pac_enabled"]]
        pac = [r for r in rows if r["pac_enabled"]]
        assert len(nom) == 5
        assert len(pac) == 3
        assert [r["tv_gamma"] for r in nom] == [1.00, 0.95, 0.85, 0.80, 0.75]
        assert [r["pac_delta"] for r in pac] == [0.10, 0.05, 0.012]
        assert all(r["tv_gamma"] == pytest.approx(0.80) for r in pac)

        for r in rows:
            for field in (
                "marginal_cov",
                "worst_stratum_final_cov",
                "min_cell_cov",
                "mean_shortlist_size",
                "pct_ambiguous",
                "singleton_rate",
            ):
                assert field in r
            assert 0.0 <= r["marginal_cov"] <= 1.0
            assert 0.0 <= r["worst_stratum_final_cov"] <= 1.0
            assert 0.0 <= r["min_cell_cov"] <= r["marginal_cov"] + 1e-9
            assert 0.0 <= r["mean_shortlist_size"] <= 350.0
            assert 0.0 <= r["pct_ambiguous"] <= 100.0
            assert 0.0 <= r["singleton_rate"] <= 100.0
            assert r["pct_ambiguous"] + r["singleton_rate"] <= 100.01

        # Monotonicity from Nominal(gamma=0.80) -> PAC(0.10) -> PAC(0.05) -> PAC(0.012)
        nom_080 = next(r for r in nom if r["tv_gamma"] == pytest.approx(0.80))
        chain = [nom_080] + pac
        sl_chain = [r["mean_shortlist_size"] for r in chain]
        cov_chain = [r["marginal_cov"] for r in chain]
        assert sl_chain == sorted(sl_chain), f"Shortlist size not monotone along PAC chain: {sl_chain}"
        assert cov_chain == sorted(cov_chain), f"Coverage not monotone along PAC chain: {cov_chain}"
        assert sl_chain[-1] > sl_chain[0], "Conservative PAC(0.012) should expand shortlist over Nominal(0.80)"
        assert cov_chain[-1] >= cov_chain[0]

    # Cross-disease mean also has all 8 points and matches mean of T2D and AD-NS
    cdm = result["cross_disease_mean"]
    assert len(cdm) == 8
    for i in range(8):
        expected_sl = round(
            0.5 * (result["pareto"]["t2d"][i]["mean_shortlist_size"] + result["pareto"]["ad"][i]["mean_shortlist_size"]),
            2,
        )
        assert cdm[i]["mean_shortlist_size"] == pytest.approx(expected_sl, abs=0.02)


def test_witness_extraction_ranking_and_cli_outputs(tmp_path: Path) -> None:
    """Verify witness gene extraction/ranking, figure generation, and end-to-end CLI output."""
    t2d = _build_synthetic_canonical_dataset("t2d", seeds=[42, 123, 2026], pac_delta=0.012)
    ad = _build_synthetic_canonical_dataset("ad", seeds=[42, 123, 2026], pac_delta=0.012)

    t2d_p = tmp_path / "canon_t2d_15seed.json"
    ad_p = tmp_path / "canon_ad_15seed.json"
    out_json = tmp_path / "conformal_pareto_replay.json"
    out_md = tmp_path / "conformal_pareto_replay.md"
    out_fig = tmp_path / "fig3_conformal_pareto.png"

    t2d_p.write_text(json.dumps(t2d), encoding="utf-8")
    ad_p.write_text(json.dumps(ad), encoding="utf-8")

    rc = acp.main([
        "--t2d-json", str(t2d_p),
        "--ad-json", str(ad_p),
        "--out-json", str(out_json),
        "--out-md", str(out_md),
        "--out-fig", str(out_fig),
    ])
    assert rc == 0

    # Verify JSON output
    assert out_json.is_file()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["max_replay_err"] == 0.0
    assert len(payload["pareto"]["t2d"]) == 8
    assert len(payload["pareto"]["ad"]) == 8
    assert len(payload["cross_disease_mean"]) == 8

    # Verify witness extraction & frequency ranking for T2D and AD-NS
    for dn, prefix in (("t2d", "T2D"), ("ad", "AD")):
        w = payload["witnesses"][dn]
        assert w["num_seeds"] == 3
        assert w["total_events"] == 6  # 3 + 2 + 1
        assert w["unique_genes"] == 3
        # Top gene must be HUB1 (freq=3), then MOD2 (freq=2), then RARE3 (freq=1)
        assert [g["gene_name"] for g in w["top_genes"]] == [
            f"{prefix}_HUB1",
            f"{prefix}_MOD2",
            f"{prefix}_RARE3",
        ]
        assert [g["frequency_across_seeds"] for g in w["top_genes"]] == [3, 2, 1]

        top_ev = w["top_events"][0]
        for req_key in (
            "gene_id",
            "gene_name",
            "seed",
            "round",
            "acquired_tissue",
            "acquired_ancestry",
            "rank_before",
            "rank_after",
            "score_before",
            "score_after",
            "delta_score",
            "frequency_across_seeds",
        ):
            assert req_key in top_ev
        assert top_ev["gene_name"] == f"{prefix}_HUB1"
        assert top_ev["frequency_across_seeds"] == 3
        assert top_ev["seed"] == 2026  # highest delta_score among freq=3 events

    # Verify Markdown output contains max_replay_err, Pareto tables, and witness tables
    assert out_md.is_file()
    md_text = out_md.read_text(encoding="utf-8")
    assert "max_replay_err" in md_text
    assert "0.000000e+00" in md_text
    assert "Cross-Disease Mean" in md_text
    assert "T2D_HUB1" in md_text
    assert "AD_HUB1" in md_text

    # Verify publication figure is a valid non-empty PNG
    assert out_fig.is_file()
    png_bytes = out_fig.read_bytes()
    assert len(png_bytes) > 10_000
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
