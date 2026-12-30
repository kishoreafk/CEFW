"""Runtime split-disjointness guard tests for models, acquisition modules, and all 11 runners."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
import torch

from cefw_act.acquisition.conformal_shortlist import ConformalShortlistTracker
from cefw_act.acquisition.witness_policy import (
    score_bald_queries,
    score_cefw_act_queries,
    score_ecsc_queries,
    score_entropy_queries,
)
from cefw_act.data.ego_cache import EgoSubgraphCache
from cefw_act.data.synthetic_oracle import QueryPoolMetadata
from cefw_act.models.base_scorer import SignedHGTScorer, train_base_scorer
from cefw_act.models.baselines_wm import (
    EMAGraphJEPA,
    VariationalEIGProxy,
    train_ema_jepa_baseline,
    train_go_cbed_proxy,
)
from cefw_act.models.edit_world_model import (
    CEFWProbabilisticEnsemble,
    CEFWWorldModel,
    train_cefw_ensemble,
    train_cefw_world_model,
)
from cefw_act.models.replay_dataset import build_masked_edge_replay_data


ROOT = Path(__file__).resolve().parents[1]


def test_base_scorer_rejects_overlapping_train_and_val_genes(small_synthetic_oracle):
    oracle = small_synthetic_oracle
    scorer = SignedHGTScorer(in_dim=oracle.feature_dim, hidden_dim=16, num_heads=2)
    tr = oracle.train_genes[:40]
    va_bad = np.concatenate([oracle.train_genes[40:], oracle.train_genes[:1]])
    with pytest.raises(AssertionError, match="split overlap"):
        train_base_scorer(
            scorer,
            oracle.node_features,
            oracle.node_type,
            oracle.obs_edges_0,
            tr,
            va_bad,
            oracle.true_label,
            {"epochs": 2, "lr": 0.01},
            torch.device("cpu"),
        )


def test_replay_dataset_and_world_models_reject_split_overlap(small_synthetic_oracle):
    oracle = small_synthetic_oracle
    device = torch.device("cpu")
    ego = EgoSubgraphCache(
        num_nodes=oracle.num_nodes,
        node_features=oracle.node_features,
        node_type=oracle.node_type,
        node_ancestry=oracle.node_ancestry,
        edges=oracle.obs_edges_0,
        max_neighbors_hop1=8,
        max_neighbors_hop2=16,
    )
    scorer = SignedHGTScorer(in_dim=oracle.feature_dim, hidden_dim=16, num_heads=2)
    scorer.freeze()

    # Overlap between allowed_dst_genes and forbidden_dst_genes (cand_genes) must fail
    bad_allowed = np.concatenate([oracle.train_genes, oracle.cand_genes[:1]])
    with pytest.raises(AssertionError, match="split overlap"):
        build_masked_edge_replay_data(
            oracle.obs_edges_0,
            ego,
            scorer,
            bad_allowed,
            tissue_range=(oracle.tissue_offset, oracle.disease_offset),
            node_ancestry=oracle.node_ancestry,
            device=device,
            seed=42,
            max_pos_edges=40,
            forbidden_dst_genes=oracle.cand_genes,
        )

    # Valid build succeeds
    allowed = np.concatenate([oracle.train_genes, oracle.cal_genes])
    tr_data, va_data = build_masked_edge_replay_data(
        oracle.obs_edges_0,
        ego,
        scorer,
        allowed,
        tissue_range=(oracle.tissue_offset, oracle.disease_offset),
        node_ancestry=oracle.node_ancestry,
        device=device,
        seed=42,
        max_pos_edges=60,
        forbidden_dst_genes=oracle.cand_genes,
    )
    assert len(tr_data["tr_delta_eta"]) > 0
    assert len(va_data["tr_delta_eta"]) > 0

    # World model training guards reject overlapping splits
    wm = CEFWWorldModel(ego_dim=ego.ego_dim, embed_dim=16, hidden_dim=32)
    with pytest.raises(AssertionError, match="split overlap"):
        train_cefw_world_model(
            wm, tr_data, va_data, {"epochs": 1}, device,
            train_genes=oracle.train_genes, val_genes=oracle.train_genes[:5],
        )

    ens = CEFWProbabilisticEnsemble(ego_dim=ego.ego_dim, num_members=2, embed_dim=16, hidden_dim=32, num_rel_types=3)
    with pytest.raises(AssertionError, match="split overlap"):
        train_cefw_ensemble(
            ens, tr_data, va_data, {"ens_epochs": 1}, device,
            train_genes=oracle.train_genes, forbidden_genes=oracle.train_genes[:2],
        )

    jepa = EMAGraphJEPA(ego_dim=ego.ego_dim, embed_dim=16, hidden_dim=32)
    with pytest.raises(AssertionError, match="split overlap"):
        train_ema_jepa_baseline(
            jepa, tr_data, va_data, {"epochs": 1}, device,
            train_genes=oracle.train_genes, val_genes=oracle.train_genes[:3],
        )

    go = VariationalEIGProxy(ego_dim=ego.ego_dim, latent_dim=8, hidden_dim=16)
    tr_ego = ego.get_ego_summaries(oracle.train_genes.tolist())
    with pytest.raises(AssertionError, match="split overlap"):
        train_go_cbed_proxy(
            go, tr_data, tr_ego, oracle.true_label[oracle.train_genes], {"epochs": 1}, device,
            train_genes=oracle.train_genes, forbidden_genes=oracle.train_genes[:1],
        )


def test_acquisition_guards_reject_overlap_and_non_candidate_queries(small_synthetic_oracle):
    oracle = small_synthetic_oracle
    device = torch.device("cpu")
    cp = ConformalShortlistTracker(alpha=0.10)
    cal_n = len(oracle.cal_genes)
    cand_n = len(oracle.cand_genes)

    # Conformal shortlist rejects overlapping cal_genes / cand_genes
    with pytest.raises(AssertionError, match="split overlap"):
        cp.calibrate_and_evaluate(
            cal_logits=np.zeros(cal_n),
            cal_labels=oracle.true_label[oracle.cal_genes],
            cal_groups=np.zeros(cal_n, dtype=np.int64),
            cand_logits=np.zeros(cand_n),
            cand_labels=oracle.true_label[oracle.cand_genes],
            cand_groups=np.zeros(cand_n, dtype=np.int64),
            round_idx=0,
            cal_genes=oracle.cal_genes,
            cand_genes=np.concatenate([oracle.cand_genes[:-1], oracle.cal_genes[:1]]),
        )

    # Witness policy functions reject queries targeting a train gene
    q_valid = oracle.get_unmeasured_queries()
    bad_dst = q_valid.dst.copy()
    bad_dst[0] = int(oracle.train_genes[0])
    q_bad = QueryPoolMetadata(
        query_id=q_valid.query_id,
        src=q_valid.src,
        dst=bad_dst,
        rel_type=q_valid.rel_type,
        ancestry=q_valid.ancestry,
        prior_strength=q_valid.prior_strength,
    )
    cand_logits = np.zeros(cand_n, dtype=np.float32)

    with pytest.raises(AssertionError, match="outside cand_genes"):
        score_entropy_queries(q_bad, oracle.cand_genes, cand_logits)

    with pytest.raises(AssertionError, match="outside cand_genes"):
        score_bald_queries(q_bad, oracle.cand_genes, np.full((4, cand_n), 0.5, dtype=np.float32))

    ego = EgoSubgraphCache(
        num_nodes=oracle.num_nodes,
        node_features=oracle.node_features,
        node_type=oracle.node_type,
        node_ancestry=oracle.node_ancestry,
        edges=oracle.obs_edges_0,
        max_neighbors_hop1=8,
        max_neighbors_hop2=16,
    )
    wm = CEFWWorldModel(ego_dim=ego.ego_dim, embed_dim=16, hidden_dim=32)
    q_per_node = np.full(cand_n, 0.8, dtype=np.float64)
    tk_mask = np.ones(cand_n, dtype=bool)

    with pytest.raises(AssertionError, match="outside cand_genes"):
        score_cefw_act_queries(
            wm, ego, q_bad, oracle.cand_genes, cand_logits, q_per_node, tk_mask, 0.2, device,
            forbidden_genes=oracle.train_genes,
        )

    with pytest.raises(AssertionError, match="outside cand_genes"):
        score_ecsc_queries(wm, ego, q_bad, oracle.cand_genes, cand_logits, q_per_node, 10, device)


def test_all_11_experiment_runners_invoke_shared_split_verifier():
    runners = sorted((ROOT / "cefw_act" / "scripts").glob("run_*.py"))
    assert len(runners) == 11, f"Expected 11 runner scripts, found {len(runners)}"

    for runner in runners:
        src = runner.read_text()
        tree = ast.parse(src, filename=str(runner))
        imported = False
        called = False
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "cefw_act.data.split_verifier":
                if any(alias.name == "verify_oracle_integrity" for alias in node.names):
                    imported = True
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id == "verify_oracle_integrity":
                    called = True
        assert imported, f"{runner.name} does not import verify_oracle_integrity"
        assert called, f"{runner.name} does not call verify_oracle_integrity"
