"""Unit & integration tests for unbiased evaluation stats, matched priors, and ensemble calibration."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from scipy.stats import bootstrap, false_discovery_control

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cefw_act.data.synthetic_oracle import EdgeArray, REL_GENE_TISSUE
from cefw_act.scripts.analyze_canonical_locked import (
    _bca_bootstrap_ci,
    apply_multiple_testing_correction,
    bh_fdr_adjust,
    holm_bonferroni_adjust,
    paired_stats,
    summarize_locked,
)
from cefw_act.scripts.compute_v4_rigor_stats import (
    merge_chunks,
    paired_stats as rigor_paired_stats,
    summarize_disease,
)
from cefw_act.models.calibration import fit_loto_outcome_temp_matched
from cefw_act.scripts.eval_g3_conformal_sweep import sweep_disease
from cefw_act.seeding import derive_seed as derive_policy_seed

REPORTS = ROOT / "cefw_act" / "reports"


def test_analyze_canonical_locked_unbiased_coverage_and_76_mtc():
    t2d_data = json.loads((REPORTS / "canon_t2d_15seed.json").read_text())
    ad_data = json.loads((REPORTS / "canon_ad_15seed.json").read_text())

    out = {
        "t2d": summarize_locked("t2d", t2d_data),
        "ad": summarize_locked("ad", ad_data),
    }
    n_tests = apply_multiple_testing_correction(out)
    assert n_tests == 76

    # Acceptance criterion 1: exact unbiased per-seed worst-stratum coverage + legacy preservation
    t2d_can = out["t2d"]["policy_aggregate"]["cefw_canonical"]
    assert t2d_can["mean_per_seed_worst_stratum_cov"] == pytest.approx(0.8735, abs=1e-4)
    assert t2d_can["std_per_seed_worst_stratum_cov"] == pytest.approx(0.0374, abs=1e-4)
    assert t2d_can["worst_stratum_final_cov"] == pytest.approx(0.8995, abs=1e-4)
    assert 0.0 <= t2d_can["frac_seeds_below_0895"] <= 1.0

    ad_can = out["ad"]["policy_aggregate"]["cefw_canonical"]
    assert ad_can["mean_per_seed_worst_stratum_cov"] == pytest.approx(0.8417, abs=1e-4)
    assert ad_can["std_per_seed_worst_stratum_cov"] == pytest.approx(0.0391, abs=1e-4)
    assert ad_can["worst_stratum_final_cov"] == pytest.approx(0.8847, abs=1e-4)
    assert 0.0 <= ad_can["frac_seeds_below_0895"] <= 1.0

    # Check Pareto grid also exposes unbiased per-seed worst-stratum coverage
    for dn in ("t2d", "ad"):
        for row in out[dn]["pareto_grid"]:
            assert "mean_per_seed_worst_stratum_cov" in row
            assert "std_per_seed_worst_stratum_cov" in row
            assert "frac_seeds_below_0895" in row
            assert "worst_stratum_final_cov" in row
            assert row["mean_per_seed_worst_stratum_cov"] <= row["worst_stratum_final_cov"] + 1e-6

    # Acceptance criterion 3: all 76 paired tests emit raw, Holm, BH p-values and BCa 95% CIs
    all_tests = []
    for dn in ("t2d", "ad"):
        all_tests.append(out[dn]["wm_summary"]["delta_r10_vs_jepa"])
        all_tests.append(out[dn]["wm_summary"]["rho_vs_jepa"])
        for comp in out[dn]["paired_cefw_canonical_vs"].values():
            for m_dict in comp.values():
                all_tests.append(m_dict)
    assert len(all_tests) == 76
    for td in all_tests:
        assert "wilcoxon_p" in td
        assert "wilcoxon_p_holm" in td
        assert "wilcoxon_p_bh" in td
        assert td["ci_method"] == "BCa"
        assert td["ci95_lo"] <= td["ci95_hi"]
        assert td["wilcoxon_p"] <= td["wilcoxon_p_bh"] + 1e-6
        assert td["wilcoxon_p_bh"] <= td["wilcoxon_p_holm"] + 1e-6


def test_paired_stats_zero_tolerance_bca_and_mtc_accuracy():
    # Zero-difference within 1e-12 returns p = 1.0
    a = np.linspace(0.1, 0.9, 15)
    b = a + np.linspace(-5e-13, 5e-13, 15)
    res_canon = paired_stats(a, b)
    res_rigor = rigor_paired_stats(a, b)
    assert res_canon["wilcoxon_p"] == 1.0
    assert res_canon["wtl"] == "0/15/0"
    assert res_canon["ci95_lo"] == 0.0 and res_canon["ci95_hi"] == 0.0
    assert res_rigor["wilcoxon_p"] == 1.0
    assert res_rigor["wtl"] == "0/15/0"

    # Cross-check BCa against scipy.stats.bootstrap(method='BCa')
    rng = np.random.default_rng(123)
    diff = rng.exponential(scale=0.1, size=20) - 0.05
    lo, hi = _bca_bootstrap_ci(diff, n_boot=20000, seed=42)
    sci = bootstrap((diff,), np.mean, n_resamples=20000, method="BCa", random_state=np.random.default_rng(42))
    assert lo == pytest.approx(sci.confidence_interval.low, abs=0.005)
    assert hi == pytest.approx(sci.confidence_interval.high, abs=0.005)

    # Cross-check BH-FDR against scipy.stats.false_discovery_control
    p_vals = np.array([0.0001, 0.003, 0.015, 0.04, 0.25, 0.80])
    bh_ours = bh_fdr_adjust(p_vals)
    bh_scipy = false_discovery_control(p_vals, method="bh")
    np.testing.assert_allclose(bh_ours, bh_scipy, atol=1e-12)

    # Verify Holm-Bonferroni manually
    holm_ours = holm_bonferroni_adjust(p_vals)
    expected_holm = np.array([0.0006, 0.015, 0.06, 0.12, 0.50, 0.80])
    np.testing.assert_allclose(holm_ours, expected_holm, atol=1e-12)


def test_eval_g3_conformal_sweep_marks_locked_t2d_fail(tmp_path):
    out_sweep = tmp_path / "sweep.json"
    out_verdict = tmp_path / "verdict.json"
    cmd = [
        sys.executable,
        str(ROOT / "cefw_act/scripts/eval_g3_conformal_sweep.py"),
        "--t2d-json",
        str(REPORTS / "canon_t2d_15seed.json"),
        "--ad-json",
        str(REPORTS / "canon_ad_15seed.json"),
        "--out-sweep",
        str(out_sweep),
        "--out-verdict",
        str(out_verdict),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert proc.returncode == 0
    verdict = json.loads(out_verdict.read_text())
    sweep = json.loads(out_sweep.read_text())
    assert verdict["g3_gate_metric"] == "mean_per_seed_worst_stratum_cov"
    assert verdict["primary_t2d"]["mean_per_seed_worst_stratum_cov"] == pytest.approx(0.8361, abs=1e-4)
    assert verdict["primary_t2d"]["worst_stratum_final_cov"] == pytest.approx(0.8825, abs=1e-4)
    assert verdict["primary_t2d"]["mean_per_seed_worst_stratum_cov"] < verdict["primary_t2d"]["worst_stratum_final_cov"]
    assert verdict["primary_t2d"]["g3_pass"] is False
    assert verdict["primary_t2d_verdict"] == "FAIL"
    assert verdict["primary_ad"]["mean_per_seed_worst_stratum_cov"] == pytest.approx(0.8415, abs=1e-4)
    assert verdict["primary_ad"]["mean_per_seed_worst_stratum_cov"] < verdict["primary_ad"]["worst_stratum_final_cov"]
    assert verdict["primary_ad_verdict"] == "FAIL"
    assert verdict["verdict"] == "FAIL"
    # Verify unbiased gate rejects rows where legacy worst_stratum_final_cov >= 0.895
    # but mean_per_seed_worst_stratum_cov < 0.895
    t2d_rows = sweep["diseases"]["t2d"]["grid_by_policy"]["cefw_canonical"]
    legacy_pass_unbiased_fail = [
        r for r in t2d_rows
        if r["worst_stratum_final_cov"] >= 0.895 and r["mean_per_seed_worst_stratum_cov"] < 0.895
    ]
    assert len(legacy_pass_unbiased_fail) > 0
    assert all(r["g3_pass"] is False for r in legacy_pass_unbiased_fail)


def test_merge_chunks_deduplicates_overlapping_seeds_and_ddof1(tmp_path):
    def make_chunk(seed_list, elapsed=10.0):
        per_seed = {}
        wm_audits = []
        for s in seed_list:
            v = float(s) / 100.0
            wm_audits.append({
                "seed": s,
                "ens_val": {"recall_at_10": 0.8 + v, "spearman_rho": 0.7 + v, "delta_rmse": 0.1, "err_sigma_pearson": 0.4, "err_sigma_spearman": 0.4},
                "jepa_val": {"recall_at_10": 0.2, "spearman_rho": 0.3},
                "det_val": {"delta_rmse": 0.12},
            })
            rounds = [
                {
                    "cum_queried": r * 30,
                    "top50_jaccard": 0.5 + 0.05 * r + v,
                    "top50_kendall_tau": 0.4 + v,
                    "precision_at_50_2612": 0.5,
                    "top50_witness_precision": 0.1,
                    "empirical_coverage": 0.9,
                    "naive_coverage": 0.88,
                    "group_coverages": {"g0": 0.9, "g1": 0.88},
                }
                for r in range(2)
            ]
            ep = {
                "rounds": rounds,
                "aussc_jaccard50": 0.5 + v,
                "aussc_kendall50": 0.4 + v,
                "final_jaccard50": 0.55 + v,
                "final_precision50_2612": 0.5,
                "final_ndcg50_2612": 0.5,
                "final_clinical_hits_at_50": 2,
                "final_new_2612_hits_at_50": 3,
                "final_witness_precision": 0.1,
                "final_top50_witness_precision": 0.1,
                "min_coverage": 0.88,
                "max_coverage": 0.92,
                "mean_coverage": 0.90,
                "mean_under_coverage": 0.0,
                "mean_worst_stratum_under_coverage": 0.02,
                "mean_worst_group_gap": 0.02,
            }
            per_seed[str(s)] = {
                "scorer_metrics": {"val_auroc": 0.6 + v, "val_auprc": 0.5},
                "policies": {"cefw_v4_ecsc_cal": ep, "random": {**ep, "aussc_jaccard50": 0.4}},
            }
        return {
            "gate": "g2",
            "disease": "t2d",
            "beta_nll": 0.3,
            "diversity_rho": 0.5,
            "esm2_pca_dim": 0,
            "seeds": seed_list,
            "elapsed_sec": elapsed,
            "peak_vram_gb": 1.0,
            "peak_rss_gb": 2.0,
            "device": "CPU",
            "world_model_audit": wm_audits,
            "aggregate_by_policy": {
                "cefw_v4_ecsc_cal": {"round_curves": [{"group_coverages_mean": {"g0": 0.9, "g1": 0.88}}, {"group_coverages_mean": {"g0": 0.9, "g1": 0.88}}]},
                "random": {"round_curves": [{"group_coverages_mean": {"g0": 0.9, "g1": 0.88}}, {"group_coverages_mean": {"g0": 0.9, "g1": 0.88}}]},
            },
            "per_seed_results": per_seed,
        }

    c1 = tmp_path / "c1.json"
    c2 = tmp_path / "c2.json"
    out_p = tmp_path / "merged.json"
    c1.write_text(json.dumps(make_chunk([42, 7, 11])))
    c2.write_text(json.dumps(make_chunk([11, 7, 3])))  # Overlapping seeds 7 and 11!

    merged = merge_chunks([c1, c2], out_p)
    assert merged["seeds"] == [3, 7, 11, 42]
    assert len(merged["world_model_audit"]) == 4
    assert [w["seed"] for w in merged["world_model_audit"]] == [3, 7, 11, 42]
    assert sorted(int(k) for k in merged["per_seed_results"].keys()) == [3, 7, 11, 42]

    # Verify ddof=1 std on aussc_jaccard50
    expected_vals = np.array([0.5 + s / 100.0 for s in [3, 7, 11, 42]])
    assert merged["aggregate_by_policy"]["cefw_v4_ecsc_cal"]["aussc_jaccard50_std"] == pytest.approx(
        round(float(np.std(expected_vals, ddof=1)), 4), abs=1e-6
    )

    # Verify summarize_disease uses ddof=1 and emits Holm & BH p-values
    summ = summarize_disease(merged)
    expected_auroc = np.array([0.6 + s / 100.0 for s in [3, 7, 11, 42]])
    assert summ["val_auroc_std"] == pytest.approx(round(float(np.std(expected_auroc, ddof=1)), 4), abs=1e-6)
    for m_dict in summ["paired_vs_baselines"]["random"].values():
        assert "wilcoxon_p_holm" in m_dict
        assert "wilcoxon_p_bh" in m_dict
        assert m_dict["ci_method"] == "BCa"


def test_derive_policy_seed_independent_of_pythonhashseed():
    policies = [
        "random", "entropy", "bald", "jepa", "go_cbed",
        "cefw_disc_amb", "cefw_ecsc_det", "cefw_ecsc_nodiv",
        "cefw_ecsc_raw_taucal", "cefw_canonical",
    ]
    code = (
        "import json, sys; "
        f"sys.path.insert(0, {str(ROOT)!r}); "
        "from cefw_act.seeding import derive_seed as derive_policy_seed; "
        f"pols = {policies!r}; "
        "print(json.dumps({p: derive_policy_seed(42, p) for p in pols}))"
    )
    import os
    env1 = {**os.environ, "PYTHONHASHSEED": "1"}
    env2 = {**os.environ, "PYTHONHASHSEED": "2"}
    r1 = json.loads(subprocess.check_output([sys.executable, "-c", code], env=env1, text=True))
    r2 = json.loads(subprocess.check_output([sys.executable, "-c", code], env=env2, text=True))
    assert r1 == r2
    assert len(set(r1.values())) == len(policies)


def test_proxy_replay_v4_u0_null_fraction_30_percent():
    # Verify both T2D and AD blocks in proxy_replay_v4.py use null_ratio / (1 - null_ratio) with 0.30
    src_text = (ROOT / "cefw_act/data/proxy_replay_v4.py").read_text()
    assert src_text.count("n_null = int(round(len(q_src) * null_ratio / (1.0 - null_ratio)))") == 2
    assert "n_null = int(round(len(q_src) * 0.30))" not in src_text

    # Simulate U_0 null fraction across realistic T2D and AD non-null pool sizes
    for n_pos in (500, 941, 1200, 2500):
        null_ratio = 0.30
        n_null = int(round(n_pos * null_ratio / (1.0 - null_ratio)))
        frac = n_null / (n_pos + n_null)
        assert abs(frac - 0.30) <= 0.005

    # Also verify stale ~40% comment in synthetic_oracle.py is updated to ~30%
    syn_text = (ROOT / "cefw_act/data/synthetic_oracle.py").read_text()
    assert "~40% of train" not in syn_text
    assert "~30% of train force-hidden" in syn_text


def test_fit_loto_outcome_temp_matched_ensemble_and_default_90_epochs():
    cfg = yaml.safe_load((ROOT / "cefw_act/configs/proxy_replay.yaml").read_text())
    assert cfg["world_model"]["epochs"] == 90

    # Build a minimal synthetic oracle & ego cache to test 5-member ensemble LOTO calibration
    rng = np.random.default_rng(7)
    n_genes = 60
    n_tissues = 3
    tissue_offset = n_genes
    ego_dim = 16
    feats = rng.normal(size=(n_genes + n_tissues, ego_dim)).astype(np.float32)

    srcs, dsts, rels, ancs, signs, betas = [], [], [], [], [], []
    for ti in range(n_tissues):
        t_id = tissue_offset + ti
        for g in range(30):
            srcs.append(t_id)
            dsts.append(g)
            rels.append(REL_GENE_TISSUE)
            ancs.append(0)
            signs.append(1.0 if (g + ti) % 2 == 0 else -1.0)
            betas.append(0.5)
    obs = EdgeArray(
        np.array(srcs, dtype=np.int64),
        np.array(dsts, dtype=np.int64),
        np.array(rels, dtype=np.int64),
        np.array(ancs, dtype=np.int64),
        np.array(signs, dtype=np.float32),
        np.array(betas, dtype=np.float32),
    )
    oracle = SimpleNamespace(
        obs_edges_0=obs,
        tissue_offset=tissue_offset,
        obs_tissues=[f"t{i}" for i in range(n_tissues)],
        node_ancestry=np.zeros(n_genes + n_tissues, dtype=np.int64),
    )

    class DummyEgo:
        def __init__(self, f):
            self._f = f
            self.ego_dim = f.shape[1]

        def get_ego_summaries(self, node_ids):
            return self._f[np.asarray(node_ids, dtype=np.int64)]

        def get_masked_summary(self, node_id, skip_src, skip_rel, skip_anc):
            return self._f[int(node_id)]

    ego_wm = DummyEgo(feats)
    allowed = np.arange(n_genes, dtype=np.int64)
    # Test with small embed/hidden dim and full default epochs=90 from proxy_replay.yaml (fast on tiny graph!)
    wm_cfg = {**cfg["world_model"], "embed_dim": 16, "hidden_dim": 32, "ens_batch_size": 128}
    t_opt, audit = fit_loto_outcome_temp_matched(
        oracle,
        ego_wm,
        allowed,
        wm_cfg,
        device=torch.device("cpu"),
        seed=42,
        neg_null_ratio=0.30,
        loto_epochs=None,  # Must default to wm_cfg["epochs"] == 90
        tissue_matched_neg=True,
        num_members=5,
    )
    assert audit["num_members"] == 5
    assert audit["loto_epochs"] == 90
    assert 0.5 <= t_opt <= 15.0
    assert audit["after"]["nll_3c"] <= audit["before"]["nll_3c"] + 1e-4
