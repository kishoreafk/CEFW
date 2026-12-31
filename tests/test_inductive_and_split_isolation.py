"""Automated tests for inductive graph masking and three-way split isolation."""

from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cefw_act.data.ego_cache import EgoSubgraphCache
from cefw_act.data.splits import (
    assert_disjoint_replay_splits,
    assert_disjoint_splits,
    split_train_genes_three_way,
)
from cefw_act.data.synthetic_oracle import (
    EdgeArray,
    NODE_DISEASE,
    NODE_GENE,
    NODE_TISSUE,
    REL_GENE_DISEASE,
    REL_GENE_GENE,
    REL_GENE_TISSUE,
    SyntheticConflictOracle,
)
from cefw_act.models.base_scorer import (
    ChannelDecoupledSignedHGT,
    SignedHGTScorer,
    filter_inductive_edges,
    train_base_scorer,
)
from cefw_act.models.edit_world_model import (
    CEFWProbabilisticEnsemble,
    CEFWWorldModel,
    evaluate_cefw_ensemble,
    evaluate_cefw_world_model,
    train_cefw_ensemble,
    train_cefw_world_model,
)
from cefw_act.models.replay_dataset import build_masked_edge_replay_data


def _make_small_graph(seed: int = 7):
    """Build a compact heterogeneous signed graph with explicit cross-split edges."""
    rng = np.random.default_rng(seed)
    n_genes = 60
    n_tissues = 12
    n_diseases = 6
    n_nodes = n_genes + n_tissues + n_diseases
    feat_dim = 16

    node_type = np.concatenate([
        np.full(n_genes, NODE_GENE, dtype=np.int64),
        np.full(n_tissues, NODE_TISSUE, dtype=np.int64),
        np.full(n_diseases, NODE_DISEASE, dtype=np.int64),
    ])
    node_features = rng.normal(0.0, 1.0, size=(n_nodes, feat_dim)).astype(np.float32)
    labels = rng.integers(0, 2, size=n_nodes).astype(np.float32)
    # Ensure both classes appear in every gene split
    for idx in range(0, n_genes, 2):
        labels[idx] = 0.0
        labels[idx + 1] = 1.0

    train_genes = np.arange(0, 24, dtype=np.int64)
    val_genes = np.arange(24, 36, dtype=np.int64)
    cal_genes = np.arange(36, 48, dtype=np.int64)
    cand_genes = np.arange(48, 60, dtype=np.int64)

    srcs, dsts, rels, ancs, signs, betas = [], [], [], [], [], []
    # Dense cross-split gene-gene PPI edges (specifically exercises 1-hop & 2-hop leakage!)
    for g_out in np.concatenate([val_genes, cal_genes, cand_genes]):
        for g_tr in train_genes[:6]:
            srcs.extend([int(g_out), int(g_tr)])
            dsts.extend([int(g_tr), int(g_out)])
            rels.extend([REL_GENE_GENE, REL_GENE_GENE])
            ancs.extend([0, 0])
            signs.extend([1.0, 1.0])
            betas.extend([0.9, 0.9])
        # 2-hop path through tissue context: g_out -> tissue -> g_tr
        t_id = n_genes + (int(g_out) % n_tissues)
        srcs.extend([int(g_out), t_id])
        dsts.extend([t_id, int(train_genes[int(g_out) % len(train_genes)])])
        rels.extend([REL_GENE_TISSUE, REL_GENE_TISSUE])
        ancs.extend([0, 0])
        signs.extend([1.0, -1.0])
        betas.extend([1.2, 1.2])

    # Within-train gene-gene and tissue-gene and disease-gene edges
    for g in range(n_genes):
        t_id = n_genes + (g % n_tissues)
        d_id = n_genes + n_tissues + (g % n_diseases)
        srcs.extend([t_id, d_id])
        dsts.extend([g, g])
        rels.extend([REL_GENE_TISSUE, REL_GENE_DISEASE])
        ancs.extend([g % 2, 0])
        signs.extend([1.0 if g % 2 == 0 else -1.0, 1.0])
        betas.extend([1.0, 0.8])
    for i in range(len(train_genes) - 1):
        srcs.append(int(train_genes[i]))
        dsts.append(int(train_genes[i + 1]))
        rels.append(REL_GENE_GENE)
        ancs.append(0)
        signs.append(1.0)
        betas.append(0.7)

    edges = EdgeArray(
        src=np.array(srcs, dtype=np.int64),
        dst=np.array(dsts, dtype=np.int64),
        rel_type=np.array(rels, dtype=np.int64),
        ancestry=np.array(ancs, dtype=np.int64),
        sign=np.array(signs, dtype=np.float32),
        beta=np.array(betas, dtype=np.float32),
    )
    return {
        "node_features": node_features,
        "node_type": node_type,
        "labels": labels,
        "edges": edges,
        "train_genes": train_genes,
        "val_genes": val_genes,
        "cal_genes": cal_genes,
        "cand_genes": cand_genes,
    }


def _make_small_oracle(seed: int = 42) -> SyntheticConflictOracle:
    cfg = {
        "num_genes": 120,
        "num_tissues": 20,
        "num_diseases": 10,
        "num_full_edges": 1200,
        "feature_dim": 16,
        "num_train_genes": 72,
        "num_cal_genes": 24,
        "num_candidates": 24,
    }
    return SyntheticConflictOracle(cfg, seed=seed)


class TestInductiveGraphMasking:
    def test_filter_inductive_edges_excludes_heldout_genes(self):
        g = _make_small_graph()
        heldout_train = set(
            np.concatenate([g["val_genes"], g["cal_genes"], g["cand_genes"]]).tolist()
        )
        tr_edges = filter_inductive_edges(g["edges"], g["node_type"], g["train_genes"])
        assert len(tr_edges) > 0
        # Zero edges incident to val/cal/cand genes
        assert set(tr_edges.src.tolist()).isdisjoint(heldout_train)
        assert set(tr_edges.dst.tolist()).isdisjoint(heldout_train)
        # Non-gene context nodes (tissue/disease) are preserved
        assert any(g["node_type"][s] != NODE_GENE for s in tr_edges.src)

        # Validation graph allows train_genes U val_genes + context, excludes cal & cand
        heldout_val = set(np.concatenate([g["cal_genes"], g["cand_genes"]]).tolist())
        va_edges = filter_inductive_edges(
            g["edges"], g["node_type"], np.union1d(g["train_genes"], g["val_genes"]),
        )
        assert len(va_edges) > len(tr_edges)
        assert set(va_edges.src.tolist()).isdisjoint(heldout_val)
        assert set(va_edges.dst.tolist()).isdisjoint(heldout_val)

    @pytest.mark.parametrize("model_cls", [SignedHGTScorer, ChannelDecoupledSignedHGT])
    def test_train_base_scorer_gradients_invariant_to_heldout_perturbations(self, model_cls):
        g = _make_small_graph()
        device = torch.device("cpu")
        cfg = {"lr": 0.005, "weight_decay": 0.0005, "epochs": 6}

        def make_model():
            torch.manual_seed(1234)
            if model_cls is SignedHGTScorer:
                return SignedHGTScorer(in_dim=16, hidden_dim=16, num_heads=2, num_rel_types=3, dropout=0.1)
            return ChannelDecoupledSignedHGT(
                in_dim=16, hidden_dim=16, num_heads=2, num_rel_types=3,
                causal_rel_types=(REL_GENE_TISSUE, REL_GENE_DISEASE), dropout=0.1,
            )

        def run_and_capture_grads(features: np.ndarray):
            model = make_model()
            grad_trace = []

            def hook_fn(grad):
                grad_trace.append(grad.detach().cpu().clone())
                return grad

            # Record gradients of first input projection weight and layer weights on every step
            handles = []
            for name, p in model.named_parameters():
                if p.requires_grad:
                    handles.append(p.register_hook(hook_fn))

            torch.manual_seed(999)
            trained_model, _ = train_base_scorer(
                model, features, g["node_type"], g["edges"],
                g["train_genes"], g["val_genes"], g["labels"], cfg, device,
            )
            for h in handles:
                h.remove()
            return grad_trace, trained_model

        feats_base = g["node_features"].copy()
        feats_pert = g["node_features"].copy()
        heldout_all = np.concatenate([g["val_genes"], g["cal_genes"], g["cand_genes"]])
        feats_pert[heldout_all] = feats_pert[heldout_all] * -7.5 + 42.0

        grads_base, _ = run_and_capture_grads(feats_base)
        grads_pert, _ = run_and_capture_grads(feats_pert)

        assert len(grads_base) > 0
        assert len(grads_base) == len(grads_pert)
        for gb, gp in zip(grads_base, grads_pert):
            assert torch.allclose(gb, gp, atol=1e-6, rtol=1e-6), (
                f"Training gradient changed under held-out feature perturbation: "
                f"max_diff={(gb - gp).abs().max().item()}"
            )

    def test_train_base_scorer_rejects_overlapping_splits(self):
        g = _make_small_graph()
        model = SignedHGTScorer(in_dim=16, hidden_dim=16, num_heads=2, num_rel_types=3)
        overlapping_val = np.concatenate([g["train_genes"][:2], g["val_genes"]])
        with pytest.raises((ValueError, AssertionError), match="(?i)split overlap"):
            train_base_scorer(
                model, g["node_features"], g["node_type"], g["edges"],
                g["train_genes"], overlapping_val, g["labels"], {"epochs": 2}, torch.device("cpu"),
            )


class TestThreeWayGeneSplitAndTemperatureScaling:
    def test_three_way_gene_split_deterministic_and_disjoint(self):
        genes = np.arange(100, dtype=np.int64)
        a1, b1, c1 = split_train_genes_three_way(genes, seed=2025)
        a2, b2, c2 = split_train_genes_three_way(genes, seed=2025)

        assert np.array_equal(a1, a2)
        assert np.array_equal(b1, b2)
        assert np.array_equal(c1, c2)
        assert len(a1) > 0 and len(b1) > 0 and len(c1) > 0
        assert len(a1) + len(b1) + len(c1) == len(genes)
        assert np.array_equal(np.sort(np.concatenate([a1, b1, c1])), genes)
        assert_disjoint_splits(tr_fit=a1, tr_val_select=b1, tr_temp_cal=c1)

    def test_assert_disjoint_splits_raises_on_overlap(self):
        with pytest.raises(ValueError, match="Split overlap detected"):
            assert_disjoint_splits(
                tr_fit=np.array([0, 1, 2]),
                tr_val_select=np.array([2, 3, 4]),
                tr_temp_cal=np.array([5, 6]),
            )

    def test_fit_scorer_temperature_uses_only_tr_temp_cal_and_inductive_edges(self):
        from cefw_act.scripts.run_g2_g3_surgical import fit_scorer_temperature

        g = _make_small_graph()
        device = torch.device("cpu")
        tr_fit, tr_val_select, tr_temp_cal = split_train_genes_three_way(
            np.concatenate([g["train_genes"], g["val_genes"]]), seed=77,
        )
        assert_disjoint_splits(tr_fit=tr_fit, tr_val_select=tr_val_select, tr_temp_cal=tr_temp_cal)

        torch.manual_seed(0)
        scorer = SignedHGTScorer(in_dim=16, hidden_dim=16, num_heads=2, num_rel_types=3)
        scorer, _ = train_base_scorer(
            scorer, g["node_features"], g["node_type"], g["edges"],
            tr_fit, tr_val_select, g["labels"], {"epochs": 5}, device,
        )

        oracle_base = SimpleNamespace(
            node_features=g["node_features"].copy(),
            node_type=g["node_type"],
            obs_edges_0=g["edges"],
            label_2609=g["labels"],
            train_genes=np.concatenate([tr_fit, tr_val_select, tr_temp_cal]),
        )
        t1, info1 = fit_scorer_temperature(scorer, oracle_base, tr_temp_cal, device)
        assert info1["n_temp_cal"] == len(tr_temp_cal)
        assert 0.3 <= t1 <= 5.0

        # Perturbing cal_genes and cand_genes must not change T_scorer
        feats_pert = g["node_features"].copy()
        feats_pert[np.concatenate([g["cal_genes"], g["cand_genes"]])] += 100.0
        oracle_pert = SimpleNamespace(
            node_features=feats_pert,
            node_type=g["node_type"],
            obs_edges_0=g["edges"],
            label_2609=g["labels"],
            train_genes=oracle_base.train_genes,
        )
        t2, _ = fit_scorer_temperature(scorer, oracle_pert, tr_temp_cal, device)
        assert np.isclose(t1, t2, atol=1e-6)


class TestThreeWayReplayAndWorldModelCalibrationIsolation:
    def _build_replay_fixture(self, seed: int = 42):
        oracle = _make_small_oracle(seed=seed)
        device = torch.device("cpu")
        tr_fit, tr_val_select, _ = split_train_genes_three_way(oracle.train_genes, seed=seed + 101)

        torch.manual_seed(seed)
        scorer = SignedHGTScorer(
            in_dim=oracle.feature_dim, hidden_dim=16, num_heads=2, num_rel_types=3, dropout=0.1,
        )
        scorer, _ = train_base_scorer(
            scorer, oracle.node_features, oracle.node_type, oracle.obs_edges_0,
            tr_fit, tr_val_select, oracle.true_label, {"epochs": 5}, device,
        )
        ego_cache = EgoSubgraphCache(
            oracle.num_nodes, oracle.node_features, oracle.node_type,
            oracle.node_ancestry, oracle.obs_edges_0,
            num_rel_types=3, max_neighbors_hop1=16, max_neighbors_hop2=12,
        )
        allowed = np.concatenate([oracle.train_genes, oracle.cal_genes])
        tissue_range = (oracle.num_genes, oracle.num_genes + oracle.num_tissues)
        return oracle, scorer, ego_cache, allowed, tissue_range, device

    def test_three_way_replay_split_disjoint_and_flip_aligned(self):
        oracle, scorer, ego_cache, allowed, tissue_range, device = self._build_replay_fixture()
        tr_1, vs_1, vc_1 = build_masked_edge_replay_data(
            oracle.obs_edges_0, ego_cache, scorer, allowed, tissue_range,
            oracle.node_ancestry, device, seed=11, max_pos_edges=200,
            neg_null_ratio=0.35, val_frac=0.15, cal_frac=0.15,
        )
        tr_2, vs_2, vc_2 = build_masked_edge_replay_data(
            oracle.obs_edges_0, ego_cache, scorer, allowed, tissue_range,
            oracle.node_ancestry, device, seed=11, max_pos_edges=200,
            neg_null_ratio=0.35, val_frac=0.15, cal_frac=0.15,
        )
        # Deterministic given seed
        for k in tr_1:
            assert np.array_equal(tr_1[k], tr_2[k])
            assert np.array_equal(vs_1[k], vs_2[k])
            assert np.array_equal(vc_1[k], vc_2[k])

        # Non-empty splits & zero edge overlap across all 3 splits
        for split in (tr_1, vs_1, vc_1):
            assert len(split["cls_outcome"]) > 0
            assert len(split["tr_outcome"]) > 0
        assert_disjoint_replay_splits(train=tr_1, val_select=vs_1, val_cal=vc_1)

        # Every transition edge in a split must correspond to a cls edge in that SAME split
        # (proves counterfactual flips stay aligned with their parent positive edge's split!)
        for split in (tr_1, vs_1, vc_1):
            cls_keys = set(
                zip(split["cls_src"].tolist(), split["cls_dst"].tolist(),
                    split["cls_rel"].tolist(), split["cls_anc"].tolist())
            )
            tr_keys = set(
                zip(split["tr_src"].tolist(), split["tr_dst"].tolist(),
                    split["tr_rel"].tolist(), split["tr_anc"].tolist())
            )
            assert tr_keys.issubset(cls_keys)

        # Backward-compatible 2-way default still returns 2-tuple
        two_way = build_masked_edge_replay_data(
            oracle.obs_edges_0, ego_cache, scorer, allowed, tissue_range,
            oracle.node_ancestry, device, seed=11, max_pos_edges=200,
        )
        assert len(two_way) == 2

    def test_world_model_and_ensemble_report_strictly_on_cal_data(self):
        # Pin single-threaded CPU execution for strict bit-level (atol=1e-6) invariance checks:
        # multi-threaded OpenMP backward reductions across >=4 threads can drift ~1e-4 over 10
        # AdamW epochs even on identical cal_data inputs.
        prev_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            oracle, scorer, ego_cache, allowed, tissue_range, device = self._build_replay_fixture()
            tr_data, val_data, cal_data = build_masked_edge_replay_data(
                oracle.obs_edges_0, ego_cache, scorer, allowed, tissue_range,
                oracle.node_ancestry, device, seed=21, max_pos_edges=240,
                neg_null_ratio=0.35, val_frac=0.20, cal_frac=0.20,
            )
            wm_cfg = {"lr": 0.0025, "weight_decay": 0.001, "epochs": 10, "batch_size": 64}

            # 1. Rejects reusing val_data as cal_data
            wm_bad = CEFWWorldModel(ego_dim=ego_cache.ego_dim, embed_dim=16, hidden_dim=32, num_rel_types=3)
            with pytest.raises(ValueError, match="Replay split reuse detected"):
                train_cefw_world_model(wm_bad, tr_data, val_data, wm_cfg, device, cal_data=val_data)

            # 2. Rejects overlapping edge between val_data and cal_data
            cal_overlap = copy.deepcopy(cal_data)
            cal_overlap["cls_src"][0] = val_data["cls_src"][0]
            cal_overlap["cls_dst"][0] = val_data["cls_dst"][0]
            cal_overlap["cls_rel"][0] = val_data["cls_rel"][0]
            cal_overlap["cls_anc"][0] = val_data["cls_anc"][0]
            with pytest.raises(ValueError, match="Replay edge overlap detected"):
                train_cefw_world_model(wm_bad, tr_data, val_data, wm_cfg, device, cal_data=cal_overlap)

            # 3. Deterministic world model: returned logs match cal_data evaluation exactly
            #    and trained weights do NOT depend on cal_data
            torch.manual_seed(55)
            wm1 = CEFWWorldModel(ego_dim=ego_cache.ego_dim, embed_dim=16, hidden_dim=32, num_rel_types=3)
            wm1, logs1 = train_cefw_world_model(wm1, tr_data, val_data, wm_cfg, device, cal_data=cal_data)
            direct_cal = evaluate_cefw_world_model(wm1, cal_data, device)
            assert logs1["eval_split"] == "cal_data"
            for k in ("delta_res_std", "delta_rmse", "outcome_acc", "spearman_rho", "recall_at_10"):
                assert logs1[k] == direct_cal[k]

            cal_pert = copy.deepcopy(cal_data)
            cal_pert["tr_delta_eta"] = cal_pert["tr_delta_eta"] * 3.0 + 1.5
            torch.manual_seed(55)
            wm2 = CEFWWorldModel(ego_dim=ego_cache.ego_dim, embed_dim=16, hidden_dim=32, num_rel_types=3)
            wm2, logs2 = train_cefw_world_model(wm2, tr_data, val_data, wm_cfg, device, cal_data=cal_pert)
            for p1, p2 in zip(wm1.parameters(), wm2.parameters()):
                assert torch.allclose(p1, p2, atol=1e-6), "cal_data leaked into world-model checkpoint selection!"
            assert logs1["delta_res_std"] != logs2["delta_res_std"]

            # 4. Probabilistic ensemble: rejects overlap, selects on val_data, audits strictly on cal_data
            ens_bad = CEFWProbabilisticEnsemble(
                ego_dim=ego_cache.ego_dim, num_members=2, embed_dim=16, hidden_dim=32, num_rel_types=3,
            )
            with pytest.raises(ValueError, match="Replay split reuse detected"):
                train_cefw_ensemble(ens_bad, tr_data, val_data, wm_cfg, device, base_seed=42, cal_data=val_data)

            torch.manual_seed(88)
            ens1 = CEFWProbabilisticEnsemble(
                ego_dim=ego_cache.ego_dim, num_members=2, embed_dim=16, hidden_dim=32, num_rel_types=3,
            )
            ens1, audit1 = train_cefw_ensemble(
                ens1, tr_data, val_data, wm_cfg, device, base_seed=42, beta_nll=0.3, cal_data=cal_data,
            )
            direct_ens_cal = evaluate_cefw_ensemble(ens1, cal_data, device)
            assert audit1["eval_split"] == "cal_data"
            for k in ("delta_res_std", "err_sigma_pearson", "outcome_acc", "recall_at_10"):
                assert audit1[k] == direct_ens_cal[k]

            torch.manual_seed(88)
            ens2 = CEFWProbabilisticEnsemble(
                ego_dim=ego_cache.ego_dim, num_members=2, embed_dim=16, hidden_dim=32, num_rel_types=3,
            )
            ens2, audit2 = train_cefw_ensemble(
                ens2, tr_data, val_data, wm_cfg, device, base_seed=42, beta_nll=0.3, cal_data=cal_pert,
            )
            for m1, m2 in zip(ens1.members, ens2.members):
                for p1, p2 in zip(m1.parameters(), m2.parameters()):
                    assert torch.allclose(p1, p2, atol=1e-6), "cal_data leaked into ensemble member selection!"
            assert audit1["delta_res_std"] != audit2["delta_res_std"]

            # 5. Backward-compatible defaults (cal_data=None) continue to work for legacy scripts
            wm_legacy = CEFWWorldModel(ego_dim=ego_cache.ego_dim, embed_dim=16, hidden_dim=32, num_rel_types=3)
            _, legacy_logs = train_cefw_world_model(wm_legacy, tr_data, val_data, wm_cfg, device)
            assert legacy_logs["eval_split"] == "val_data"
            assert "delta_res_std" in legacy_logs
        finally:
            torch.set_num_threads(prev_threads)


class TestRunnerScriptsSplitWiring:
    @pytest.mark.parametrize(
        "script_rel",
        [
            "cefw_act/scripts/run_canonical_locked.py",
            "cefw_act/scripts/run_g2_g3_surgical.py",
            "cefw_act/scripts/run_ad_noshortcut_check.py",
        ],
    )
    def test_runner_uses_three_way_splits_and_no_val_reuse(self, script_rel):
        src = (Path(__file__).resolve().parents[1] / script_rel).read_text()
        assert "split_train_genes_three_way" in src
        assert "assert_disjoint_splits" in src
        assert "fit_scorer_temperature(scorer, oracle, tr_temp_cal, device)" in src
        assert "fit_scorer_temperature(scorer, oracle, tr_val, device)" not in src
        assert "cal_frac=0.15" in src
        assert "cal_data=" in src
