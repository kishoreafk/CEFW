"""Unit and multi-seed integration tests for disjoint splits, scheduled training, and calibrated acquisition."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
import yaml

from cefw_act.data.proxy_replay_v4 import CAUSAL_REL_TYPES
from cefw_act.data.synthetic_oracle import SyntheticConflictOracle
from cefw_act.models.base_scorer import (
    ChannelDecoupledSignedHGT,
    partition_train_genes,
    predict_logits,
    predict_mc_dropout_probs,
    train_base_scorer,
)
from cefw_act.models.baselines_wm import EMAGraphJEPA, VariationalEIGProxy
from cefw_act.models.edit_world_model import CEFWProbabilisticEnsemble, CEFWWorldModel
from cefw_act.scripts import run_canonical_locked as rcl
from cefw_act.scripts import run_g2_g3_surgical as surg
from cefw_act.scripts.analyze_canonical_locked import summarize_locked
from cefw_act.scripts.eval_g3_conformal_sweep import replay_trace_config
from cefw_act.scripts.run_v4_gates import make_ego_cache, strata_names_for

ROOT = Path(__file__).resolve().parents[1]


def _make_small_oracle(seed: int = 42):
    """Build a fast synthetic oracle with the fields expected by canonical/surgical runners."""
    oracle = SyntheticConflictOracle(
        {
            "num_genes": 160,
            "num_tissues": 20,
            "num_diseases": 12,
            "num_full_edges": 900,
            "num_candidates": 32,
            "num_cal_genes": 32,
            "num_train_genes": 96,
            "feature_dim": 16,
        },
        seed=seed,
    )
    # Add real-oracle-compatible attributes used by run_locked_episode / run_surgical_episode / fit_scorer_temperature
    oracle.label_2609 = oracle.true_label.copy()
    oracle.score_2612 = oracle.true_label.astype(np.float32)
    oracle.is_new_2612 = np.zeros(oracle.num_nodes, dtype=bool)
    oracle.has_clinical_2612 = np.zeros(oracle.num_nodes, dtype=bool)
    oracle.all_tissues = [f"tissue_{i}" for i in range(oracle.num_tissues)]
    oracle.obs_tissues = oracle.all_tissues[: max(4, oracle.num_tissues // 2)]
    return oracle


def _small_cfg() -> dict:
    return {
        "ego_cache": {"k_hops": 2, "max_neighbors_hop1": 16, "max_neighbors_hop2": 8},
        "base_scorer": {
            "hidden_dim": 16,
            "num_heads": 2,
            "dropout": 0.20,
            "lr": 0.005,
            "lr_schedule": "cosine",
            "lr_min": 0.0002,
            "weight_decay": 0.0005,
            "epochs": 8,
            "batch_size": 16,
            "early_stopping_patience": 4,
            "early_stopping_min_delta": 0.0001,
            "split_fractions": {"fit": 0.65, "es": 0.15, "cal": 0.10, "eval": 0.10},
        },
        "conformal": {
            "alpha": 0.10,
            "eps_min": 0.05,
            "tv_gamma": 0.80,
            "use_mvcp": False,
            "mvcp_eta": 0.08,
            "top_k_pool": 32,
        },
        "acquisition": {
            "rounds": 2,
            "batch_size": 4,
            "eps_greedy": 0.05,
            "temperature": 0.5,
            "stability_top_k": 10,
        },
    }


def test_config_files_declare_schedule_patience_and_split_fractions() -> None:
    for rel_path in ("cefw_act/configs/proxy_replay.yaml", "cefw_act/configs/synthetic.yaml"):
        cfg = yaml.safe_load((ROOT / rel_path).read_text())
        bs = cfg["base_scorer"]
        assert bs["batch_size"] == 256
        assert bs["lr_schedule"] == "cosine"
        assert float(bs["lr_min"]) < float(bs["lr"])
        assert int(bs["early_stopping_patience"]) > 0
        fracs = bs["split_fractions"]
        assert set(fracs.keys()) == {"fit", "es", "cal", "eval"}
        assert all(float(v) > 0.0 for v in fracs.values())
        assert abs(sum(float(v) for v in fracs.values()) - 1.0) < 1e-6


def test_partition_train_genes_disjoint_stratified_and_strictly_inside_train() -> None:
    oracle = _make_small_oracle(seed=42)
    cfg = yaml.safe_load((ROOT / "cefw_act/configs/proxy_replay.yaml").read_text())
    tr_fit, tr_es, tr_cal, tr_eval = partition_train_genes(
        oracle.train_genes,
        oracle.label_2609,
        seed=42,
        split_fractions=cfg["base_scorer"]["split_fractions"],
    )

    splits = [tr_fit, tr_es, tr_cal, tr_eval]
    sets = [set(s.tolist()) for s in splits]

    # All splits non-empty and pairwise disjoint
    assert all(len(s) > 0 for s in sets)
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            assert sets[i].isdisjoint(sets[j]), f"Splits {i} and {j} overlap"

    # Union is exactly oracle.train_genes and never touches cal_genes or cand_genes
    train_set = set(oracle.train_genes.tolist())
    union_set = set().union(*sets)
    assert union_set == train_set
    assert union_set.isdisjoint(set(oracle.cal_genes.tolist()))
    assert union_set.isdisjoint(set(oracle.cand_genes.tolist()))

    # Stratification: each split preserves overall positive prevalence closely
    overall_prev = float(oracle.label_2609[oracle.train_genes].mean())
    for s in splits:
        split_prev = float(oracle.label_2609[s].mean())
        assert abs(split_prev - overall_prev) < 0.12

    # Deterministic given same seed
    tr_fit2, tr_es2, tr_cal2, tr_eval2 = partition_train_genes(
        oracle.train_genes,
        oracle.label_2609,
        seed=42,
        split_fractions=cfg["base_scorer"]["split_fractions"],
    )
    assert np.array_equal(tr_fit, tr_fit2)
    assert np.array_equal(tr_es, tr_es2)
    assert np.array_equal(tr_cal, tr_cal2)
    assert np.array_equal(tr_eval, tr_eval2)


def test_train_base_scorer_minibatch_steps_cosine_lr_and_early_stopping() -> None:
    torch.manual_seed(7)
    np.random.seed(7)
    oracle = _make_small_oracle(seed=7)
    tr_fit, tr_es, _, _ = partition_train_genes(oracle.train_genes, oracle.label_2609, seed=7)
    device = torch.device("cpu")

    # 1) Mini-batch steps > 1 per epoch and cosine LR decay across epochs (patience disabled)
    cfg = {
        "hidden_dim": 16,
        "num_heads": 2,
        "dropout": 0.15,
        "lr": 0.004,
        "lr_schedule": "cosine",
        "lr_min": 0.0002,
        "weight_decay": 0.0005,
        "epochs": 6,
        "batch_size": 16,
        "early_stopping_patience": 0,
    }
    scorer = ChannelDecoupledSignedHGT(
        in_dim=oracle.feature_dim,
        hidden_dim=16,
        num_heads=2,
        num_rel_types=4,
        causal_rel_types=CAUSAL_REL_TYPES,
        dropout=0.15,
    )

    step_lrs = []
    orig_step = torch.optim.AdamW.step

    def spy_step(self, *args, **kwargs):
        step_lrs.append(float(self.param_groups[0]["lr"]))
        return orig_step(self, *args, **kwargs)

    with patch.object(torch.optim.AdamW, "step", spy_step):
        scorer, sm = train_base_scorer(
            scorer,
            oracle.node_features,
            oracle.node_type,
            oracle.obs_edges_0,
            tr_fit,
            tr_es,
            oracle.label_2609,
            cfg,
            device,
        )

    expected_steps_per_epoch = math.ceil(len(tr_fit) / cfg["batch_size"])
    assert expected_steps_per_epoch > 1
    assert sm["epochs_run"] == cfg["epochs"]
    assert sm["optimizer_steps"] == cfg["epochs"] * expected_steps_per_epoch
    assert len(step_lrs) == sm["optimizer_steps"]
    assert sm["lr_final"] < sm["lr_start"]
    # LR decays across epochs (first epoch LR > last epoch LR)
    assert step_lrs[0] > step_lrs[-1]
    assert all(step_lrs[i] >= step_lrs[i + 1] - 1e-12 for i in range(len(step_lrs) - 1))

    # 2) Early stopping triggers before max epochs when patience is small and min_delta is unreachable
    cfg_es = dict(cfg, epochs=20, early_stopping_patience=2, early_stopping_min_delta=10.0)
    scorer_es = ChannelDecoupledSignedHGT(
        in_dim=oracle.feature_dim,
        hidden_dim=16,
        num_heads=2,
        num_rel_types=4,
        causal_rel_types=CAUSAL_REL_TYPES,
        dropout=0.15,
    )
    _, sm_es = train_base_scorer(
        scorer_es,
        oracle.node_features,
        oracle.node_type,
        oracle.obs_edges_0,
        tr_fit,
        tr_es,
        oracle.label_2609,
        cfg_es,
        device,
    )
    assert sm_es["epochs_run"] == 3  # epoch 1 sets best_state, epochs 2 and 3 exhaust patience=2
    assert sm_es["best_epoch"] == 1


def test_fit_scorer_temperature_evaluates_on_tr_eval_not_tr_cal() -> None:
    torch.manual_seed(11)
    np.random.seed(11)
    oracle = _make_small_oracle(seed=11)
    tr_fit, tr_es, tr_cal, tr_eval = partition_train_genes(oracle.train_genes, oracle.label_2609, seed=11)
    device = torch.device("cpu")

    scorer = ChannelDecoupledSignedHGT(
        in_dim=oracle.feature_dim,
        hidden_dim=16,
        num_heads=2,
        num_rel_types=4,
        causal_rel_types=CAUSAL_REL_TYPES,
        dropout=0.15,
    )
    scorer, sm = train_base_scorer(
        scorer,
        oracle.node_features,
        oracle.node_type,
        oracle.obs_edges_0,
        tr_fit,
        tr_es,
        oracle.label_2609,
        _small_cfg()["base_scorer"],
        device,
    )

    # Overlapping tr_cal and tr_eval must be rejected
    with pytest.raises(ValueError, match="disjoint"):
        surg.fit_scorer_temperature(scorer, oracle, tr_cal, tr_cal, device)

    t1, info1 = surg.fit_scorer_temperature(scorer, oracle, tr_cal, tr_eval, device)
    assert info1["n_cal_fit"] == len(tr_cal)
    assert info1["n_cal_eval"] == len(tr_eval)
    # Disjoint tr_es vs tr_eval: val_bce (on tr_es) does not identically equal nll_before (on tr_eval)
    assert sm["val_bce"] != info1["nll_before"]

    # Mutate labels ONLY on tr_eval: T_scorer and cal_fit_* must remain identical,
    # while held-out nll_before / nll_after / ece_after must change.
    orig_eval_y = oracle.label_2609[tr_eval].copy()
    oracle.label_2609[tr_eval] = 1 - orig_eval_y
    try:
        t2, info2 = surg.fit_scorer_temperature(scorer, oracle, tr_cal, tr_eval, device)
    finally:
        oracle.label_2609[tr_eval] = orig_eval_y

    assert math.isclose(t1, t2, rel_tol=1e-9, abs_tol=1e-9)
    assert info1["cal_fit_nll_after"] == info2["cal_fit_nll_after"]
    assert (info1["nll_after"], info1["ece_after"]) != (info2["nll_after"], info2["ece_after"])


def test_run_locked_episode_applies_t_scorer_and_preserves_conformal_lac_monotonicity() -> None:
    torch.manual_seed(23)
    np.random.seed(23)
    oracle = _make_small_oracle(seed=23)
    cfg = _small_cfg()
    device = torch.device("cpu")

    tr_fit, tr_es, _, _ = partition_train_genes(oracle.train_genes, oracle.label_2609, seed=23)
    scorer = ChannelDecoupledSignedHGT(
        in_dim=oracle.feature_dim,
        hidden_dim=16,
        num_heads=2,
        num_rel_types=4,
        causal_rel_types=CAUSAL_REL_TYPES,
        dropout=0.25,
    )
    scorer, _ = train_base_scorer(
        scorer, oracle.node_features, oracle.node_type, oracle.obs_edges_0,
        tr_fit, tr_es, oracle.label_2609, cfg["base_scorer"], device,
    )
    ref_edges = oracle.get_full_reference_edges()
    cand_logits_full, _ = predict_logits(
        scorer, oracle.node_features, oracle.node_type, ref_edges, oracle.cand_genes, device
    )

    ego_0 = make_ego_cache(oracle, cfg)
    det_wm = CEFWWorldModel(ego_dim=ego_0.ego_dim, embed_dim=16, hidden_dim=32, num_rel_types=4).to(device)
    ens_wm = CEFWProbabilisticEnsemble(ego_dim=ego_0.ego_dim, num_members=2, embed_dim=16, hidden_dim=32, num_rel_types=4).to(device)
    jepa = EMAGraphJEPA(ego_dim=ego_0.ego_dim, embed_dim=16, hidden_dim=32, num_rel_types=4).to(device)
    go_model = VariationalEIGProxy(ego_dim=ego_0.ego_dim, latent_dim=32, hidden_dim=96, num_rel_types=4).to(device)
    go_init = {k: v.detach().cpu().clone() for k, v in go_model.state_dict().items()}

    # 1) Entropy policy: changing t_scorer changes logits passed to score_entropy_queries
    entropy_inputs = {}
    orig_entropy = rcl.score_entropy_queries

    def make_entropy_spy(tag):
        entropy_inputs[tag] = []
        def _spy(queries, cand_genes, cand_logits):
            entropy_inputs[tag].append(np.asarray(cand_logits, dtype=np.float64).copy())
            return orig_entropy(queries, cand_genes, cand_logits)
        return _spy

    for tag, t_val in (("t1", 1.0), ("t3", 3.0)):
        with patch.object(rcl, "score_entropy_queries", make_entropy_spy(tag)):
            rcl.run_locked_episode(
                "entropy", oracle, scorer, det_wm, ens_wm, jepa, go_init,
                delta_res_std=0.2, t_out_loto=1.5, t_scorer=t_val,
                cand_logits_full=cand_logits_full, cfg=cfg, disease="t2d",
                device=device, seed=23, zero_cols=None, primary_gamma=0.80, save_trace=False,
            )

    # Round 1 inputs should differ by exact factor of 3.0
    assert np.allclose(entropy_inputs["t1"][0] / 3.0, entropy_inputs["t3"][0], atol=1e-6)

    # 2) BALD policy: changing t_scorer passes temperature=t_scorer and changes MC-dropout probs
    bald_probs = {}
    orig_mc = rcl.predict_mc_dropout_probs

    def make_mc_spy(tag):
        bald_probs[tag] = []
        def _spy(*args, **kwargs):
            assert math.isclose(kwargs.get("temperature", 1.0), 1.0 if tag == "t1" else 3.0)
            torch.manual_seed(999)  # identical dropout mask to isolate temperature effect
            out = orig_mc(*args, **kwargs)
            bald_probs[tag].append(out.copy())
            return out
        return _spy

    for tag, t_val in (("t1", 1.0), ("t3", 3.0)):
        with patch.object(rcl, "predict_mc_dropout_probs", make_mc_spy(tag)):
            rcl.run_locked_episode(
                "bald", oracle, scorer, det_wm, ens_wm, jepa, go_init,
                delta_res_std=0.2, t_out_loto=1.5, t_scorer=t_val,
                cand_logits_full=cand_logits_full, cfg=cfg, disease="t2d",
                device=device, seed=23, zero_cols=None, primary_gamma=0.80, save_trace=False,
            )

    assert not np.allclose(bald_probs["t1"][0], bald_probs["t3"][0], atol=1e-4)

    # 3) Canonical policy: E-CSC receives unscaled logits and conformal replay preserves exact LAC monotonicity
    ecsc_inputs = []
    orig_ecsc = rcl.score_ecsc_queries

    def spy_ecsc(*args, **kwargs):
        # Signature: score_ecsc_queries(ens_wm, ego_wm, queries, cand_genes, cand_logits, ...)
        ecsc_inputs.append(np.asarray(args[4], dtype=np.float64).copy())
        return orig_ecsc(*args, **kwargs)

    with patch.object(rcl, "score_ecsc_queries", spy_ecsc):
        ep, trace = rcl.run_locked_episode(
            "cefw_canonical", oracle, scorer, det_wm, ens_wm, jepa, go_init,
            delta_res_std=0.2, t_out_loto=1.5, t_scorer=2.5,
            cand_logits_full=cand_logits_full, cfg=cfg, disease="t2d",
            device=device, seed=23, zero_cols=None, primary_gamma=0.80, save_trace=True,
        )

    assert trace is not None
    assert math.isclose(trace["T_scorer"], 2.5, abs_tol=1e-5)
    # E-CSC round 1 logits equal raw trace round 0 logits (not divided by T_scorer=2.5)
    assert np.allclose(ecsc_inputs[0], np.array(trace["rounds"][0]["cand_logits"]), atol=1e-4)

    strata = strata_names_for("t2d")
    rep_off = replay_trace_config(trace, strata, use_t_scorer=False, gamma=0.80, alpha_eff=0.10)
    rep_on = replay_trace_config(trace, strata, use_t_scorer=True, gamma=0.80, alpha_eff=0.10)
    for r0, r1, oo in zip(rep_off["rounds"], rep_on["rounds"], ep["rounds"]):
        assert abs(r0["cov"] - oo["empirical_coverage"]) < 1e-6
        assert abs(r0["cov"] - r1["cov"]) < 1e-6
        assert "cand_nll_raw" in oo and "cand_nll_cal" in oo
        assert "cand_ece_raw" in oo and "cand_ece_cal" in oo

    # 4) Surgical episode also scales entropy logits by t_scorer
    surg_inputs = {}
    orig_surg_ent = surg.score_entropy_queries

    def make_surg_spy(tag):
        surg_inputs[tag] = []
        def _spy(queries, cand_genes, cand_logits):
            surg_inputs[tag].append(np.asarray(cand_logits, dtype=np.float64).copy())
            return orig_surg_ent(queries, cand_genes, cand_logits)
        return _spy

    for tag, t_val in (("t1", 1.0), ("t2", 2.0)):
        with patch.object(surg, "score_entropy_queries", make_surg_spy(tag)):
            surg.run_surgical_episode(
                "entropy", {"kind": "entropy"}, oracle, scorer, ens_wm,
                delta_res_std=0.2, cand_logits_full=cand_logits_full,
                cfg=cfg, disease="t2d", device=device, seed=23, t_scorer=t_val, save_trace=False,
            )
    assert np.allclose(surg_inputs["t1"][0] / 2.0, surg_inputs["t2"][0], atol=1e-6)


@pytest.mark.parametrize("disease", ["t2d", "ad"])
def test_multiseed_canonical_schema_compatible_with_analyze_canonical_locked(disease: str) -> None:
    """Multi-seed verification on both disease modes confirms analyze_canonical_locked compatibility."""
    cfg = _small_cfg()
    device = torch.device("cpu")
    seeds = [42, 123]
    policies = ["random", "entropy", "bald", "cefw_canonical"]
    per_seed = {}

    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        oracle = _make_small_oracle(seed=seed)
        tr_fit, tr_es, tr_cal, tr_eval = partition_train_genes(
            oracle.train_genes, oracle.label_2609, seed=seed,
            split_fractions=cfg["base_scorer"]["split_fractions"],
        )
        scorer = ChannelDecoupledSignedHGT(
            in_dim=oracle.feature_dim,
            hidden_dim=16,
            num_heads=2,
            num_rel_types=4,
            causal_rel_types=CAUSAL_REL_TYPES,
            dropout=0.15,
        )
        scorer, sm = train_base_scorer(
            scorer, oracle.node_features, oracle.node_type, oracle.obs_edges_0,
            tr_fit, tr_es, oracle.label_2609, cfg["base_scorer"], device,
        )
        t_scorer, t_scorer_info = surg.fit_scorer_temperature(scorer, oracle, tr_cal, tr_eval, device)
        assert sm["val_bce"] != t_scorer_info["nll_before"]

        ref_edges = oracle.get_full_reference_edges()
        cand_logits_full, _ = predict_logits(
            scorer, oracle.node_features, oracle.node_type, ref_edges, oracle.cand_genes, device
        )
        ego_0 = make_ego_cache(oracle, cfg)
        det_wm = CEFWWorldModel(ego_dim=ego_0.ego_dim, embed_dim=16, hidden_dim=32, num_rel_types=4).to(device)
        ens_wm = CEFWProbabilisticEnsemble(ego_dim=ego_0.ego_dim, num_members=2, embed_dim=16, hidden_dim=32, num_rel_types=4).to(device)
        jepa = EMAGraphJEPA(ego_dim=ego_0.ego_dim, embed_dim=16, hidden_dim=32, num_rel_types=4).to(device)
        go_model = VariationalEIGProxy(ego_dim=ego_0.ego_dim, latent_dim=32, hidden_dim=96, num_rel_types=4).to(device)
        go_init = {k: v.detach().cpu().clone() for k, v in go_model.state_dict().items()}

        pol_res, traces = {}, {}
        for pol in policies:
            ep, tr = rcl.run_locked_episode(
                pol, oracle, scorer, det_wm, ens_wm, jepa, go_init,
                delta_res_std=0.2, t_out_loto=1.2, t_scorer=t_scorer,
                cand_logits_full=cand_logits_full, cfg=cfg, disease=disease,
                device=device, seed=seed, zero_cols=None, primary_gamma=0.80,
                save_trace=(pol in {"cefw_canonical", "entropy", "random"}),
            )
            pol_res[pol] = ep
            if tr is not None:
                traces[pol] = tr

        per_seed[str(seed)] = {
            "split_summary": {
                "n_train_total": int(len(oracle.train_genes)),
                "n_tr_fit": int(len(tr_fit)),
                "n_tr_es": int(len(tr_es)),
                "n_tr_cal": int(len(tr_cal)),
                "n_tr_eval": int(len(tr_eval)),
            },
            "scorer_metrics": sm,
            "t_scorer_info": t_scorer_info,
            "wm_audit": {
                "det_val": {"delta_rmse": 0.2},
                "ens_val": {"recall_at_10": 0.5, "spearman_rho": 0.5, "delta_rmse": 0.2, "err_sigma_pearson": 0.3, "effective_rank": 10.0},
                "jepa_val": {"recall_at_10": 0.2, "spearman_rho": 0.2, "effective_rank": 5.0},
            },
            "loto_audit": {"T_out_loto": 1.2, "before": {"nonnull_auc": 0.7}},
            "u0_audit": {
                "u0_all_raw": {"ece_nn": 0.1, "nll_3c": 0.8},
                "u0_all_Tout": {"ece_nn": 0.05, "nll_3c": 0.7},
                "obs_val_raw": {"nonnull_auc": 0.75},
            },
            "policies": pol_res,
            "conformal_traces": traces,
        }

    artifact = {
        "disease": disease,
        "primary_gamma": 0.80,
        "seeds": seeds,
        "policies": policies,
        "per_seed": per_seed,
    }
    summary = summarize_locked(disease, artifact)
    assert summary["num_seeds"] == len(seeds)
    assert summary["conformal_checks"]["max_replay_err"] == 0.0
    assert summary["conformal_checks"]["max_t_scorer_lac_cov_diff"] == 0.0
    assert summary["conformal_checks"]["ranking_invariance"]["max_top50_order_diffs"] == 0
