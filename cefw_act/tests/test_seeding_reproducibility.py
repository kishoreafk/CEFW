"""Unit tests for deterministic RNG seeding, RNG isolation, and config/path alignment."""

from __future__ import annotations

import argparse
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

from cefw_act.acquisition.witness_policy import score_ecsc_queries
from cefw_act.data.synthetic_oracle import EdgeArray, QueryPoolMetadata
from cefw_act.models.base_scorer import SignedHGTScorer, predict_mc_dropout_probs
from cefw_act.seeding import derive_seed, seed_all

REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_ROOT = REPO_ROOT / "cefw_act"


def test_derive_seed_matches_across_pythonhashseed_subprocesses() -> None:
    code = (
        "from cefw_act.seeding import derive_seed; "
        "print(derive_seed(42, 'cefw_canonical', 3), derive_seed(2026, 'bald', 1))"
    )
    outputs = []
    for hash_seed in ("1", "987654321"):
        env = dict(os.environ)
        env["PYTHONHASHSEED"] = hash_seed
        env["PYTHONPATH"] = str(REPO_ROOT)
        proc = subprocess.run(
            [sys.executable, "-c", code],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )
        outputs.append(proc.stdout.strip())

    assert outputs[0] == outputs[1]
    s1, s2 = [int(tok) for tok in outputs[0].split()]
    assert 0 <= s1 < 2**32
    assert 0 <= s2 < 2**32
    assert s1 != s2
    assert derive_seed(42, "ab", "c") != derive_seed(42, "a", "bc")


def test_seed_all_resets_python_numpy_and_torch_rngs() -> None:
    seed_all(12345)
    py_a = [random.random() for _ in range(4)]
    np_a = np.random.rand(4)
    th_a = torch.rand(4)

    seed_all(12345)
    py_b = [random.random() for _ in range(4)]
    np_b = np.random.rand(4)
    th_b = torch.rand(4)

    assert py_a == py_b
    assert np.allclose(np_a, np_b)
    assert torch.allclose(th_a, th_b)


def test_predict_mc_dropout_probs_preserves_global_torch_rng_state() -> None:
    seed_all(7)
    num_nodes = 12
    in_dim = 8
    model = SignedHGTScorer(in_dim=in_dim, hidden_dim=16, num_heads=2, dropout=0.25)
    node_features = np.random.randn(num_nodes, in_dim).astype(np.float32)
    node_type = np.array([0] * 8 + [1] * 4, dtype=np.int64)
    edges = EdgeArray(
        src=np.array([8, 9, 10, 11, 8, 9], dtype=np.int64),
        dst=np.array([0, 1, 2, 3, 4, 5], dtype=np.int64),
        rel_type=np.zeros(6, dtype=np.int64),
        ancestry=np.zeros(6, dtype=np.int64),
        sign=np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0], dtype=np.float32),
        beta=np.full(6, 0.5, dtype=np.float32),
    )
    node_indices = np.arange(8, dtype=np.int64)
    device = torch.device("cpu")

    # Reference global PyTorch RNG stream without calling predict_mc_dropout_probs
    torch.manual_seed(999)
    expected_after = torch.rand(6)

    # Same starting RNG state, but execute predict_mc_dropout_probs in between
    torch.manual_seed(999)
    mc_a = predict_mc_dropout_probs(
        model, node_features, node_type, edges, node_indices, device, mc_samples=6, seed=derive_seed(42, "bald", 1)
    )
    actual_after = torch.rand(6)

    assert torch.equal(expected_after, actual_after)
    assert not model.training

    # Identical explicit seed reproduces identical MC-dropout draws regardless of global RNG state
    torch.manual_seed(123456)
    mc_b = predict_mc_dropout_probs(
        model, node_features, node_type, edges, node_indices, device, mc_samples=6, seed=derive_seed(42, "bald", 1)
    )
    mc_c = predict_mc_dropout_probs(
        model, node_features, node_type, edges, node_indices, device, mc_samples=6, seed=derive_seed(42, "bald", 2)
    )
    assert np.array_equal(mc_a, mc_b)
    assert not np.array_equal(mc_a, mc_c)


class _DummyEgoCache:
    def get_ego_summaries(self, node_ids: np.ndarray) -> np.ndarray:
        return np.zeros((len(node_ids), 4), dtype=np.float32)


class _DummyEnsembleWM:
    def eval(self) -> None:
        return None

    def predict_batch(self, xv, xu, rt, at, outcome_temp=1.0):
        n = xv.shape[0]
        device = xv.device
        probs = torch.tensor([0.35, 0.30, 0.35], device=device, dtype=torch.float32).unsqueeze(0).repeat(n, 1)
        mu = torch.tensor([-0.6, 0.0, 0.6], device=device, dtype=torch.float32).unsqueeze(0).repeat(n, 1)
        sig = torch.tensor([0.45, 0.0, 0.45], device=device, dtype=torch.float32).unsqueeze(0).repeat(n, 1)
        return probs, mu, sig, None, None


def test_score_ecsc_queries_varies_tau_calibration_draws_with_tau_seed() -> None:
    wm = _DummyEnsembleWM()
    ego_cache = _DummyEgoCache()
    cand_genes = np.arange(20, dtype=np.int64)
    cand_logits = np.linspace(-1.0, 1.0, 20, dtype=np.float32)
    q_per_node = np.full(20, 0.85, dtype=np.float32)
    queries = QueryPoolMetadata(
        query_id=np.arange(20, dtype=np.int64),
        src=np.full(20, 100, dtype=np.int64),
        dst=cand_genes.copy(),
        rel_type=np.zeros(20, dtype=np.int64),
        ancestry=np.zeros(20, dtype=np.int64),
        prior_strength=np.ones(20, dtype=np.float32),
    )
    device = torch.device("cpu")

    sc_default, info_default = score_ecsc_queries(
        wm, ego_cache, queries, cand_genes, cand_logits, q_per_node,
        stability_top_k=5, device=device, use_tau_cal=True, mc_tau_samples=16,
    )
    sc_seed0, info_seed0 = score_ecsc_queries(
        wm, ego_cache, queries, cand_genes, cand_logits, q_per_node,
        stability_top_k=5, device=device, use_tau_cal=True, mc_tau_samples=16, tau_seed=0,
    )
    sc_s1_a, info_s1_a = score_ecsc_queries(
        wm, ego_cache, queries, cand_genes, cand_logits, q_per_node,
        stability_top_k=5, device=device, use_tau_cal=True, mc_tau_samples=16, tau_seed=derive_seed(42, "ecsc", 1),
    )
    sc_s1_b, info_s1_b = score_ecsc_queries(
        wm, ego_cache, queries, cand_genes, cand_logits, q_per_node,
        stability_top_k=5, device=device, use_tau_cal=True, mc_tau_samples=16, tau_seed=derive_seed(42, "ecsc", 1),
    )
    sc_s2, info_s2 = score_ecsc_queries(
        wm, ego_cache, queries, cand_genes, cand_logits, q_per_node,
        stability_top_k=5, device=device, use_tau_cal=True, mc_tau_samples=16, tau_seed=derive_seed(42, "ecsc", 2),
    )

    assert np.array_equal(sc_default, sc_seed0)
    assert info_default["mu_tau_cal"] == info_seed0["mu_tau_cal"]
    assert np.array_equal(sc_s1_a, sc_s1_b)
    assert info_s1_a["mu_tau_cal"] == info_s1_b["mu_tau_cal"]
    assert info_s1_a["mu_tau_cal"] != info_s2["mu_tau_cal"]
    assert not np.array_equal(sc_s1_a, sc_s2)


def test_canonical_config_resolution_respects_yaml_and_cli_overrides() -> None:
    from cefw_act.scripts.run_canonical_locked import resolve_canonical_config

    proxy_cfg = yaml.safe_load((PKG_ROOT / "configs" / "proxy_replay.yaml").read_text())
    canon_cfg = yaml.safe_load((PKG_ROOT / "configs" / "canonical_locked.yaml").read_text())

    # Neither YAML config contains hardcoded /home/antigravity paths
    assert "/home/antigravity" not in str(proxy_cfg["data"]["cache_dir"])
    assert "/home/antigravity" not in str(canon_cfg["data"]["cache_dir"])

    no_cli = argparse.Namespace(
        primary_gamma=None, use_mvcp=None, use_mondrian_tv=None, loto_epochs=None, go_epochs=None
    )
    eff_proxy, ov_proxy = resolve_canonical_config(proxy_cfg, no_cli)
    assert ov_proxy == {}
    assert eff_proxy["tv_gamma"] == 0.95
    assert eff_proxy["use_mvcp"] is True

    eff_canon, ov_canon = resolve_canonical_config(canon_cfg, no_cli)
    assert ov_canon == {}
    assert eff_canon["tv_gamma"] == 0.80
    assert eff_canon["use_mvcp"] is False
    assert eff_canon["use_mondrian_tv"] is True
    assert eff_canon["loto_epochs"] == canon_cfg["world_model"]["loto_epochs"] == 20
    assert eff_canon["go_epochs"] == canon_cfg["go_cbed_baseline"]["epochs"] == 30

    with_cli = argparse.Namespace(
        primary_gamma=0.85, use_mvcp=True, use_mondrian_tv=False, loto_epochs=15, go_epochs=15
    )
    eff_ov, ov = resolve_canonical_config(canon_cfg, with_cli)
    assert eff_ov["tv_gamma"] == 0.85
    assert eff_ov["use_mvcp"] is True
    assert eff_ov["use_mondrian_tv"] is False
    assert eff_ov["loto_epochs"] == 15
    assert eff_ov["go_epochs"] == 15
    assert ov == {
        "primary_gamma": 0.85,
        "use_mvcp": True,
        "use_mondrian_tv": False,
        "loto_epochs": 15,
        "go_epochs": 15,
    }


def test_no_process_salted_hash_or_hardcoded_antigravity_paths_remain() -> None:
    for script_path in (PKG_ROOT / "scripts").glob("*.py"):
        text = script_path.read_text()
        assert "hash(" not in text, f"Found hash() in {script_path}"
        assert "/home/antigravity" not in text, f"Found hardcoded /home/antigravity in {script_path}"

    for cfg_path in (PKG_ROOT / "configs").glob("*.yaml"):
        text = cfg_path.read_text()
        assert "/home/antigravity" not in text, f"Found hardcoded /home/antigravity in {cfg_path}"
