"""Unit tests for outcome polish parameter isolation and NLL-aware ensemble checkpointing."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import pytest
import torch
import yaml

from cefw_act.models import edit_world_model as ewm
from cefw_act.models.edit_world_model import (
    CEFWProbabilisticEnsemble,
    CEFWProbabilisticMember,
    CEFWWorldModel,
    _evaluate_prob_member_calibration,
    _train_prob_member,
    evaluate_cefw_world_model,
    outcome_val_to_idx,
    train_cefw_ensemble,
    train_cefw_world_model,
)


def _make_synthetic_replay_data(
    n_cls: int = 64,
    n_tr: int = 64,
    ego_dim: int = 12,
    num_rel_types: int = 4,
    num_ancestries: int = 2,
    seed: int = 0,
) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    cls_xv = rng.normal(0.0, 1.0, size=(n_cls, ego_dim)).astype(np.float32)
    cls_xu = rng.normal(0.0, 1.0, size=(n_cls, ego_dim)).astype(np.float32)
    cls_rel = rng.integers(0, num_rel_types, size=(n_cls,), dtype=np.int64)
    cls_anc = rng.integers(0, num_ancestries, size=(n_cls,), dtype=np.int64)
    # Deterministic signal so outcome classifier can learn during polish
    signal = (cls_xv[:, 0] * cls_xu[:, 0])
    cls_outcome = np.where(signal > 0.35, 1, np.where(signal < -0.35, -1, 0)).astype(np.int64)

    tr_xv = rng.normal(0.0, 1.0, size=(n_tr, ego_dim)).astype(np.float32)
    tr_xu = rng.normal(0.0, 1.0, size=(n_tr, ego_dim)).astype(np.float32)
    tr_rel = rng.integers(0, num_rel_types, size=(n_tr,), dtype=np.int64)
    tr_anc = rng.integers(0, num_ancestries, size=(n_tr,), dtype=np.int64)
    tr_outcome = rng.choice([-1, 0, 1], size=(n_tr,), p=[0.4, 0.2, 0.4]).astype(np.int64)
    tr_delta_eta = np.where(
        tr_outcome == 0,
        0.0,
        tr_outcome.astype(np.float32) * (0.3 + 0.25 * np.abs(tr_xv[:, 1])),
    ).astype(np.float32)
    tr_xv_full = (tr_xv + 0.15 * tr_delta_eta[:, None] * np.sign(tr_xu)).astype(np.float32)

    return {
        "cls_xv": cls_xv,
        "cls_xu": cls_xu,
        "cls_rel": cls_rel,
        "cls_anc": cls_anc,
        "cls_outcome": cls_outcome,
        "tr_xv": tr_xv,
        "tr_xv_full": tr_xv_full,
        "tr_xu": tr_xu,
        "tr_rel": tr_rel,
        "tr_anc": tr_anc,
        "tr_outcome": tr_outcome,
        "tr_delta_eta": tr_delta_eta,
    }


def _clone_frozen_weights(model: CEFWWorldModel) -> Dict[str, torch.Tensor]:
    frozen_prefixes = ("bil_mat", "compat_v.", "compat_u.", "transition.", "delta_head.", "encoder.", "rel_emb.", "anc_emb.", "out_emb.")
    return {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
        if k == "bil_mat" or k.startswith(frozen_prefixes)
    }


def _rollout_outputs(model: CEFWWorldModel, val_data: Dict[str, np.ndarray], device: torch.device):
    model.eval()
    with torch.no_grad():
        txv = torch.from_numpy(val_data["tr_xv"]).to(device)
        txu = torch.from_numpy(val_data["tr_xu"]).to(device)
        trel = torch.from_numpy(val_data["tr_rel"]).to(device)
        tanc = torch.from_numpy(val_data["tr_anc"]).to(device)
        toid = torch.from_numpy(outcome_val_to_idx(val_data["tr_outcome"])).to(device)
        zt_v = model.encode(txv)
        zt_u = model.encode(txu)
        z_prime, delta_hat = model.rollout(zt_v, zt_u, trel, tanc, toid)
        return z_prime.detach().cpu().clone(), delta_hat.detach().cpu().clone()


def test_outcome_polish_freezes_shared_compat_and_preserves_rollout_outputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(7)
    device = torch.device("cpu")
    train_data = _make_synthetic_replay_data(seed=11)
    val_data = _make_synthetic_replay_data(seed=22)

    model = CEFWWorldModel(ego_dim=12, embed_dim=16, hidden_dim=32, num_rel_types=4, num_ancestries=2)
    cfg = {"epochs": 10, "batch_size": 32, "polish_epochs": 20}

    real_eval = evaluate_cefw_world_model
    pre_polish_weights = {}
    pre_polish_rollout = {}
    pre_polish_metrics = {}
    observed_trainable_during_polish = []
    call_count = {"n": 0}

    def wrapped_eval(m, vd, dev, use_amp=True, val_tensors=None):
        call_count["n"] += 1
        res = real_eval(m, vd, dev, use_amp=use_amp, val_tensors=val_tensors)
        if call_count["n"] == 1:
            # First eval is at end of main training (epoch 10)
            pre_polish_weights.update(_clone_frozen_weights(m))
            pre_polish_rollout["out"] = _rollout_outputs(m, vd, dev)
            pre_polish_metrics.update(res)
        else:
            # Subsequent evals happen during outcome polish
            trainable_names = sorted(name for name, p in m.named_parameters() if p.requires_grad)
            observed_trainable_during_polish.append(trainable_names)
            # Force outcome_acc improvement so polish candidate is accepted
            res = dict(res)
            res["outcome_acc"] = round(pre_polish_metrics["outcome_acc"] + 0.05 * (call_count["n"] - 1), 4)
        return res

    monkeypatch.setattr(ewm, "evaluate_cefw_world_model", wrapped_eval)
    trained_model, logs = train_cefw_world_model(model, train_data, val_data, cfg, device)

    assert len(observed_trainable_during_polish) == 2
    expected_trainable = sorted(
        name
        for name, _ in trained_model.named_parameters()
        if name.startswith(("bil_v.", "bil_u.", "outcome_head."))
    )
    for trainable in observed_trainable_during_polish:
        assert trainable == expected_trainable

    # All requires_grad flags must be restored after polish
    assert all(p.requires_grad for p in trained_model.parameters())

    # Frozen shared compat + transition + delta_head weights must be bit-for-bit unchanged
    post_polish_weights = _clone_frozen_weights(trained_model)
    assert set(post_polish_weights.keys()) == set(pre_polish_weights.keys())
    for k in pre_polish_weights:
        assert torch.equal(pre_polish_weights[k], post_polish_weights[k]), f"Weight drifted during polish: {k}"

    # Rollout outputs must be bit-for-bit identical before and after polish
    post_z_prime, post_delta_hat = _rollout_outputs(trained_model, val_data, device)
    pre_z_prime, pre_delta_hat = pre_polish_rollout["out"]
    assert torch.equal(pre_z_prime, post_z_prime)
    assert torch.equal(pre_delta_hat, post_delta_hat)

    # Zero drift on ranking, retrieval, and RMSE
    assert logs["spearman_rho"] == pre_polish_metrics["spearman_rho"]
    assert logs["recall_at_10"] == pre_polish_metrics["recall_at_10"]
    assert logs["delta_rmse"] == pre_polish_metrics["delta_rmse"]


@pytest.mark.parametrize(
    "regressed_metric,delta",
    [
        ("spearman_rho", -0.01),
        ("recall_at_10", -0.01),
        ("delta_rmse", +0.01),
    ],
)
def test_outcome_polish_rejects_regression_on_rho_recall_or_rmse(
    monkeypatch: pytest.MonkeyPatch,
    regressed_metric: str,
    delta: float,
) -> None:
    torch.manual_seed(13)
    device = torch.device("cpu")
    train_data = _make_synthetic_replay_data(seed=31)
    val_data = _make_synthetic_replay_data(seed=32)

    model = CEFWWorldModel(ego_dim=12, embed_dim=16, hidden_dim=32, num_rel_types=4, num_ancestries=2)
    cfg = {"epochs": 10, "batch_size": 32, "polish_epochs": 20}

    real_eval = evaluate_cefw_world_model
    call_count = {"n": 0}
    pre_polish_state = {}
    pre_polish_metrics = {}

    def wrapped_eval(m, vd, dev, use_amp=True, val_tensors=None):
        call_count["n"] += 1
        res = real_eval(m, vd, dev, use_amp=use_amp, val_tensors=val_tensors)
        if call_count["n"] == 1:
            pre_polish_state.update({k: v.detach().cpu().clone() for k, v in m.state_dict().items()})
            pre_polish_metrics.update(res)
            return res
        # Simulate improved outcome_acc alongside a regression in the tested metric
        mutated = dict(pre_polish_metrics)
        mutated["outcome_acc"] = round(pre_polish_metrics["outcome_acc"] + 0.15, 4)
        mutated[regressed_metric] = round(pre_polish_metrics[regressed_metric] + delta, 4)
        return mutated

    monkeypatch.setattr(ewm, "evaluate_cefw_world_model", wrapped_eval)
    trained_model, logs = train_cefw_world_model(model, train_data, val_data, cfg, device)

    # Candidate polish state must be rejected: all weights and logged metrics match pre-polish state
    for k, v in trained_model.state_dict().items():
        assert torch.equal(v.detach().cpu(), pre_polish_state[k]), f"Unexpected polish acceptance on {k}"
    assert logs["outcome_acc"] == pre_polish_metrics["outcome_acc"]
    assert logs[regressed_metric] == pre_polish_metrics[regressed_metric]


def test_proxy_replay_yaml_explicitly_defines_ensemble_keys() -> None:
    cfg_path = Path(__file__).resolve().parents[1] / "cefw_act" / "configs" / "proxy_replay.yaml"
    cfg = yaml.safe_load(cfg_path.read_text())
    wm_cfg = cfg["world_model"]

    assert "ens_epochs" in wm_cfg and isinstance(wm_cfg["ens_epochs"], int) and wm_cfg["ens_epochs"] > 0
    assert "ens_batch_size" in wm_cfg and isinstance(wm_cfg["ens_batch_size"], int) and wm_cfg["ens_batch_size"] > 0
    assert wm_cfg["ens_eval_every"] == 10
    assert "lambda_nll" in wm_cfg and float(wm_cfg["lambda_nll"]) > 0.0
    assert "ens_val_nll_weight" in wm_cfg and float(wm_cfg["ens_val_nll_weight"]) > 0.0


@pytest.mark.parametrize("use_yaml_cfg", [False, True])
def test_prob_member_evaluates_at_epoch_10_and_logs_calibration(
    monkeypatch: pytest.MonkeyPatch,
    use_yaml_cfg: bool,
) -> None:
    device = torch.device("cpu")
    train_data = _make_synthetic_replay_data(seed=41)
    val_data = _make_synthetic_replay_data(seed=42)

    if use_yaml_cfg:
        cfg_path = Path(__file__).resolve().parents[1] / "cefw_act" / "configs" / "proxy_replay.yaml"
        cfg = dict(yaml.safe_load(cfg_path.read_text())["world_model"])
        cfg["ens_epochs"] = 20
        cfg["ens_batch_size"] = 32
    else:
        # Omit ens_eval_every to verify default is 10
        cfg = {"ens_epochs": 20, "ens_batch_size": 32}

    eval_calls = []
    real_cal = _evaluate_prob_member_calibration
    cal_calls = []

    def tracked_eval(m, vd, dev, val_tensors=None):
        eval_calls.append(True)
        return evaluate_cefw_world_model(m, vd, dev, val_tensors=val_tensors)

    def tracked_cal(m, vd, dev, val_tensors=None):
        cal, raw_nll = real_cal(m, vd, dev, val_tensors=val_tensors)
        cal_calls.append((cal, raw_nll))
        return cal, raw_nll

    monkeypatch.setattr(ewm, "evaluate_cefw_world_model", tracked_eval)
    monkeypatch.setattr(ewm, "_evaluate_prob_member_calibration", tracked_cal)

    member = CEFWProbabilisticMember(ego_dim=12, embed_dim=16, hidden_dim=32, num_rel_types=4, num_ancestries=2)
    _, best_logs = _train_prob_member(member, train_data, val_data, cfg, device, member_seed=101, beta_nll=0.5)

    # With ens_epochs=20 and eval_every=10, evaluation must occur at epoch 10 and epoch 20 (2 calls)
    assert len(eval_calls) == 2
    assert len(cal_calls) == 2
    assert best_logs["epoch"] in (10, 20)
    assert "val_nll" in best_logs and np.isfinite(best_logs["val_nll"])
    assert "err_sigma_pearson" in best_logs and np.isfinite(best_logs["err_sigma_pearson"])
    assert "err_sigma_spearman" in best_logs and np.isfinite(best_logs["err_sigma_spearman"])


@pytest.mark.parametrize("better_epoch", [10, 20])
def test_prob_member_selects_lower_nll_checkpoint_when_point_metrics_tie(
    monkeypatch: pytest.MonkeyPatch,
    better_epoch: int,
) -> None:
    device = torch.device("cpu")
    train_data = _make_synthetic_replay_data(seed=51)
    val_data = _make_synthetic_replay_data(seed=52)
    cfg = {"ens_epochs": 20, "ens_batch_size": 32, "ens_eval_every": 10, "ens_val_nll_weight": 0.25}

    tied_point_metrics = {
        "outcome_acc": 0.70,
        "nonnull_auc": 0.80,
        "sign_auc": 0.75,
        "spearman_rho": 0.75,
        "spearman_rho_expected": 0.40,
        "delta_rmse": 0.15,
        "delta_res_std": 0.15,
        "recall_at_10": 0.85,
        "state_recall_at_10": 0.88,
        "effective_rank": 12.0,
        "numerical_rank": 16,
        "embed_std_mean": 0.90,
    }

    eval_step = {"n": 0}
    real_rollout_dist = CEFWProbabilisticMember.rollout_dist
    nll_by_epoch = {}

    def fixed_eval(m, vd, dev, val_tensors=None):
        eval_step["n"] += 1
        return dict(tied_point_metrics)

    def controlled_rollout_dist(self, z_v, z_u, rel_type, ancestry, outcome_idx):
        z_prime, mu, logvar = real_rollout_dist(self, z_v, z_u, rel_type, ancestry, outcome_idx)
        # During eval mode (validation calibration), inject well-calibrated vs poorly-calibrated logvar
        if not self.training:
            curr_epoch = eval_step["n"] * 10
            # Zero error on mu so NLL depends purely on logvar; low logvar (-2.0) vs terrible logvar (2.5)
            # Wait: use realistic constant target error via mu unchanged, and set logvar=-1.0 (good) vs logvar=-6.0 (overconfident huge NLL)
            if curr_epoch == better_epoch:
                logvar = torch.full_like(logvar, -1.0)
            else:
                logvar = torch.full_like(logvar, -6.0)
        return z_prime, mu, logvar

    real_cal = _evaluate_prob_member_calibration

    def record_cal(m, vd, dev, val_tensors=None):
        cal, raw_nll = real_cal(m, vd, dev, val_tensors=val_tensors)
        nll_by_epoch[eval_step["n"] * 10] = raw_nll
        return cal, raw_nll

    monkeypatch.setattr(ewm, "evaluate_cefw_world_model", fixed_eval)
    monkeypatch.setattr(CEFWProbabilisticMember, "rollout_dist", controlled_rollout_dist)
    monkeypatch.setattr(ewm, "_evaluate_prob_member_calibration", record_cal)

    member = CEFWProbabilisticMember(ego_dim=12, embed_dim=16, hidden_dim=32, num_rel_types=4, num_ancestries=2)
    _, best_logs = _train_prob_member(member, train_data, val_data, cfg, device, member_seed=202, beta_nll=0.5)

    other_epoch = 20 if better_epoch == 10 else 10
    assert nll_by_epoch[better_epoch] < nll_by_epoch[other_epoch]
    assert best_logs["epoch"] == better_epoch
    assert best_logs["val_nll"] == round(nll_by_epoch[better_epoch], 4)


def test_train_cefw_ensemble_records_member_epochs_and_val_nll_and_preserves_state_dict() -> None:
    device = torch.device("cpu")
    train_data = _make_synthetic_replay_data(seed=61)
    val_data = _make_synthetic_replay_data(seed=62)
    cfg = {"ens_epochs": 20, "ens_batch_size": 32, "ens_eval_every": 10, "ens_val_nll_weight": 0.25}

    det_model = CEFWWorldModel(ego_dim=12, embed_dim=16, hidden_dim=32, num_rel_types=4, num_ancestries=2)
    prob_member = CEFWProbabilisticMember(ego_dim=12, embed_dim=16, hidden_dim=32, num_rel_types=4, num_ancestries=2)
    # State dict key names remain identical between deterministic and probabilistic models
    assert set(det_model.state_dict().keys()) == set(prob_member.state_dict().keys())
    assert "bil_mat.base" in det_model.state_dict()

    ens = CEFWProbabilisticEnsemble(ego_dim=12, num_members=2, embed_dim=16, hidden_dim=32, num_rel_types=4, num_ancestries=2)
    _, audit = train_cefw_ensemble(ens, train_data, val_data, cfg, device, base_seed=42, beta_nll=0.5)

    assert audit["num_members"] == 2
    assert "member_selected_epochs" in audit
    assert "member_val_nll" in audit
    assert len(audit["member_selected_epochs"]) == 2
    assert len(audit["member_val_nll"]) == 2
    assert all(ep in (10, 20) for ep in audit["member_selected_epochs"])
    assert all(isinstance(v, float) and np.isfinite(v) for v in audit["member_val_nll"])
