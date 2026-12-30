"""Shared Leave-One-Observed-Tissue-Out (LOTO) temperature calibration utilities.

Enforces split-isolation guards so cal_genes and cand_genes can never leak into
outcome-probability temperature calibration.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score

from cefw_act.data.synthetic_oracle import REL_GENE_TISSUE
from cefw_act.models.edit_world_model import (
    CEFWProbabilisticEnsemble,
    CEFWProbabilisticMember,
    compute_vicreg_reg,
    outcome_val_to_idx,
)
from cefw_act.models.split_guards import validate_allowed_genes


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _softmax_np(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    """Softmax over last axis of logits ([..., 3])."""
    z = logits / max(float(temp), 1e-4)
    z = z - np.max(z, axis=-1, keepdims=True)
    ez = np.exp(np.clip(z, -40.0, 40.0))
    return ez / np.maximum(ez.sum(axis=-1, keepdims=True), 1e-12)


def _ens_probs_from_member_logits(logits_m: np.ndarray, temp: float = 1.0) -> np.ndarray:
    """logits_m: [M, N, 3] -> mean softmax probability [N, 3] at temperature `temp`."""
    return _softmax_np(logits_m, temp=temp).mean(axis=0)


def compute_ece(probs: np.ndarray, y_bin: np.ndarray, n_bins: int = 10) -> float:
    probs = np.asarray(probs, dtype=np.float64)
    y_bin = np.asarray(y_bin, dtype=np.float64)
    if len(probs) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        if m.sum() > 0:
            ece += (m.sum() / len(probs)) * abs(float(y_bin[m].mean()) - float(probs[m].mean()))
    return round(float(ece), 4)


def compute_3class_cal_metrics(probs3: np.ndarray, y_idx: np.ndarray) -> dict:
    """y_idx in {0, 1, 2} where 1=null, 0=-1, 2=+1."""
    if len(y_idx) == 0:
        return {"n": 0}
    p = np.clip(probs3.astype(np.float64), 1e-7, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    y_nn = (y_idx != 1).astype(np.int64)
    p_nn = np.clip(p[:, 0] + p[:, 2], 1e-7, 1.0 - 1e-7)
    nll_3c = float(-np.mean(np.log(p[np.arange(len(y_idx)), y_idx])))
    brier_nn = float(np.mean((p_nn - y_nn) ** 2))
    conf = p.max(axis=1)
    acc = (p.argmax(axis=1) == y_idx).astype(np.float64)
    ece_3c = compute_ece(conf, acc, n_bins=10)
    ece_nn = compute_ece(p_nn, y_nn, n_bins=10)
    nn_auc = float(roc_auc_score(y_nn, p_nn)) if len(np.unique(y_nn)) == 2 else None
    nn_mask = y_idx != 1
    sign_auc = None
    if nn_mask.sum() >= 4:
        ys = (y_idx[nn_mask] == 2).astype(np.int64)
        if len(np.unique(ys)) == 2:
            ps = p[nn_mask, 2] / np.maximum(p[nn_mask, 0] + p[nn_mask, 2], 1e-7)
            sign_auc = float(roc_auc_score(ys, ps))
    return {
        "n": int(len(y_idx)),
        "n_nonnull": int(y_nn.sum()),
        "emp_nonnull_rate": round(float(y_nn.mean()), 4),
        "mean_pred_pnn": round(float(p_nn.mean()), 4),
        "mean_pred_pmax": round(float(conf.mean()), 4),
        "acc_3c": round(float(acc.mean()), 4),
        "nll_3c": round(nll_3c, 4),
        "brier_nn": round(brier_nn, 4),
        "ece_nn": ece_nn,
        "ece_3c": ece_3c,
        "nonnull_auc": round(nn_auc, 4) if nn_auc is not None else None,
        "sign_auc": round(sign_auc, 4) if sign_auc is not None else None,
    }


def fit_loto_outcome_temp(
    oracle,
    ego_0,
    allowed_genes: np.ndarray,
    wm_cfg: dict,
    device: torch.device,
    seed: int,
    max_pos_edges: int = 3200,
    neg_null_ratio: float = 0.30,
    loto_epochs: int = 35,
    forbidden_genes: Optional[np.ndarray] = None,
) -> Tuple[float, dict]:
    """Leave-One-Observed-Tissue-Out (LOTO) temperature calibration of h_psi strictly inside G_0.

    Never touches U_0, held-out tissues, cal_genes, or cand_genes. Also measures both plain
    observed-tissue holdout and masked-feature (x_u[:16] = train_mean_16) holdout to mirror
    unseen-study shifts.
    """
    allowed_genes = validate_allowed_genes(
        allowed_genes, forbidden_genes, context="fit_loto_outcome_temp"
    )
    rng = np.random.default_rng(seed + 777)
    allowed_set = set(int(g) for g in allowed_genes)
    obs = oracle.obs_edges_0
    t_lo = oracle.tissue_offset
    n_obs_t = len(oracle.obs_tissues)
    t_hi = t_lo + n_obs_t
    tid_to_name = {t_lo + i: t_name for i, t_name in enumerate(oracle.obs_tissues)}

    cand_idx = [
        i for i in range(len(obs))
        if int(obs.rel_type[i]) == REL_GENE_TISSUE
        and int(obs.dst[i]) in allowed_set
        and t_lo <= int(obs.src[i]) < t_hi
    ]
    rng.shuffle(cand_idx)
    if len(cand_idx) > max_pos_edges:
        cand_idx = cand_idx[:max_pos_edges]
    cand_idx = np.array(cand_idx, dtype=np.int64)

    srcs = obs.src[cand_idx]
    dsts = obs.dst[cand_idx]
    rels = obs.rel_type[cand_idx]
    ancs = obs.ancestry[cand_idx]
    o_pos = np.where(obs.sign[cand_idx] >= 0, 1, -1).astype(np.int64)

    xv_pos = np.stack(
        [ego_0.get_masked_summary(int(d), int(s), int(r), int(a))
         for s, d, r, a in zip(srcs, dsts, rels, ancs)],
        axis=0,
    )
    xv_unmasked_pos = ego_0.get_ego_summaries(dsts.tolist())
    xu_pos = ego_0.get_ego_summaries(srcs.tolist())

    obs_key_set = set(zip(obs.src.tolist(), obs.dst.tolist(), obs.rel_type.tolist(), obs.ancestry.tolist()))
    n_neg = int(round(len(cand_idx) * neg_null_ratio / max(1.0 - neg_null_ratio, 0.1)))
    ns, nd, na = [], [], []
    attempts = 0
    while len(ns) < n_neg and attempts < n_neg * 20:
        attempts += 1
        t_id = int(rng.integers(t_lo, t_hi))
        g_id = int(rng.choice(allowed_genes))
        a_id = int(oracle.node_ancestry[t_id])
        if (t_id, g_id, REL_GENE_TISSUE, a_id) in obs_key_set:
            continue
        obs_key_set.add((t_id, g_id, REL_GENE_TISSUE, a_id))
        ns.append(t_id); nd.append(g_id); na.append(a_id)
    ns = np.array(ns, dtype=np.int64)
    nd = np.array(nd, dtype=np.int64)
    nr = np.full(len(ns), REL_GENE_TISSUE, dtype=np.int64)
    na = np.array(na, dtype=np.int64)
    no = np.zeros(len(ns), dtype=np.int64)
    xv_neg = ego_0.get_ego_summaries(nd.tolist())
    xu_neg = ego_0.get_ego_summaries(ns.tolist())

    # Shortcut diagnostic: how strongly does x_v_masked differ from neg_xv? (checks AD 0.9999 nonnull_auc)
    xv_diff_l2 = float(np.linalg.norm(xv_pos.mean(axis=0) - xv_neg.mean(axis=0)))
    mask_effect_l2 = float(np.linalg.norm(xv_pos - xv_unmasked_pos, axis=1).mean())
    pos_t_dist = {tid_to_name[t_lo + i]: int((srcs == (t_lo + i)).sum()) for i in range(n_obs_t)}
    neg_t_dist = {tid_to_name[t_lo + i]: int((ns == (t_lo + i)).sum()) for i in range(n_obs_t)}

    all_src = np.concatenate([srcs, ns])
    all_xv = np.concatenate([xv_pos, xv_neg], axis=0)
    all_xu = np.concatenate([xu_pos, xu_neg], axis=0)
    all_rel = np.concatenate([rels, nr])
    all_anc = np.concatenate([ancs, na])
    all_y = outcome_val_to_idx(np.concatenate([o_pos, no]))

    # Mirror heldout feature masking (node_features[:16] = train_mean_16) strictly from tr_fit (or train_genes fallback)
    fit_idx = getattr(oracle, "tr_fit", oracle.train_genes)
    train_mean_16 = oracle.node_features[fit_idx, :16].mean(axis=0)
    all_xu_masked16 = all_xu.copy()
    if all_xu_masked16.shape[1] >= 16:
        all_xu_masked16[:, :16] = train_mean_16[None, :]

    # Quick pos vs neg separation check inside ego summaries (top-3 max abs corr dims)
    y_nn_all = (all_y != 1).astype(np.float64)
    corrs_xv = []
    for j in range(all_xv.shape[1]):
        sd = float(all_xv[:, j].std())
        if sd > 1e-6:
            corrs_xv.append((abs(float(np.corrcoef(all_xv[:, j], y_nn_all)[0, 1])), j,
                             float(np.corrcoef(all_xv[:, j], y_nn_all)[0, 1])))
    corrs_xv.sort(reverse=True)
    top_xv_corrs = [{"dim": int(j), "r": round(r, 4)} for _, j, r in corrs_xv[:5]]

    # 4-fold Leave-One-Observed-Tissue-Out
    bs = int(wm_cfg.get("ens_batch_size", 512))
    lr = float(wm_cfg.get("lr", 0.0025))
    wd = float(wm_cfg.get("weight_decay", 0.001))
    var_c = float(wm_cfg.get("vicreg_var_coeff", 2.0))
    cov_c = float(wm_cfg.get("vicreg_cov_coeff", 0.08))

    oof_logits_plain, oof_logits_m16, oof_y, oof_src = [], [], [], []
    per_tissue = {}
    for fi in range(n_obs_t):
        t_hold = t_lo + fi
        tr_m = all_src != t_hold
        va_m = all_src == t_hold
        if tr_m.sum() < 32 or va_m.sum() < 8:
            continue

        torch.manual_seed(seed + 3001 + fi)
        m = CEFWProbabilisticMember(
            ego_dim=ego_0.ego_dim, embed_dim=64, hidden_dim=128, num_rel_types=4
        ).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)

        xv_tr = torch.from_numpy(all_xv[tr_m]).to(device)
        xu_tr = torch.from_numpy(all_xu[tr_m]).to(device)
        rt_tr = torch.from_numpy(all_rel[tr_m]).to(device)
        at_tr = torch.from_numpy(all_anc[tr_m]).to(device)
        yy_tr = torch.from_numpy(all_y[tr_m]).to(device)
        counts = torch.bincount(yy_tr, minlength=3).float().clamp(min=1.0)
        ce_w = (counts.sum() / (3.0 * counts)).to(device)
        steps = max(1, len(xv_tr) // bs)
        for _ in range(loto_epochs):
            m.train()
            for _ in range(steps):
                opt.zero_grad()
                idx = torch.randint(0, len(xv_tr), (min(bs, len(xv_tr)),), device=device)
                zv = m.encode(xv_tr[idx])
                zu = m.encode(xu_tr[idx])
                logits = m.predict_outcome_logits(zv, zu, rt_tr[idx], at_tr[idx])
                loss_ce = F.cross_entropy(logits, yy_tr[idx], weight=ce_w)
                loss_vic, _, _ = compute_vicreg_reg(torch.cat([zv, zu], dim=0), var_coeff=var_c, cov_coeff=cov_c)
                (loss_ce + 0.5 * loss_vic).backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
                opt.step()

        m.eval()
        with torch.no_grad():
            xv_va = torch.from_numpy(all_xv[va_m]).to(device)
            xu_va = torch.from_numpy(all_xu[va_m]).to(device)
            xu_va_m = torch.from_numpy(all_xu_masked16[va_m]).to(device)
            rt_va = torch.from_numpy(all_rel[va_m]).to(device)
            at_va = torch.from_numpy(all_anc[va_m]).to(device)
            l_plain = m.predict_outcome_logits(m.encode(xv_va), m.encode(xu_va), rt_va, at_va).cpu().numpy()
            l_m16 = m.predict_outcome_logits(m.encode(xv_va), m.encode(xu_va_m), rt_va, at_va).cpu().numpy()

        y_va = all_y[va_m]
        oof_logits_plain.append(l_plain)
        oof_logits_m16.append(l_m16)
        oof_y.append(y_va)
        oof_src.append(all_src[va_m])
        per_tissue[tid_to_name[t_hold]] = {
            "plain_raw": compute_3class_cal_metrics(_softmax_np(l_plain, 1.0), y_va),
            "masked16_raw": compute_3class_cal_metrics(_softmax_np(l_m16, 1.0), y_va),
        }

    if not oof_logits_plain:
        return 1.0, {"T_out_loto": 1.0, "status": "insufficient_folds"}

    L_plain = np.concatenate(oof_logits_plain, axis=0)
    L_m16 = np.concatenate(oof_logits_m16, axis=0)
    Y_oof = np.concatenate(oof_y, axis=0)

    def fit_temp_logits(L: np.ndarray) -> float:
        def nll(log_t: float) -> float:
            p = np.clip(_softmax_np(L, float(np.exp(log_t))), 1e-7, 1.0)
            return float(-np.mean(np.log(p[np.arange(len(Y_oof)), Y_oof])))
        res = minimize_scalar(nll, bounds=(np.log(0.5), np.log(15.0)), method="bounded")
        return float(np.exp(res.x))

    t_plain = fit_temp_logits(L_plain)
    t_m16 = fit_temp_logits(L_m16)
    return t_plain, {
        "T_out_loto": round(t_plain, 4),
        "T_out_loto_masked16": round(t_m16, 4),
        "plain_before": compute_3class_cal_metrics(_softmax_np(L_plain, 1.0), Y_oof),
        "plain_after": compute_3class_cal_metrics(_softmax_np(L_plain, t_plain), Y_oof),
        "masked16_before": compute_3class_cal_metrics(_softmax_np(L_m16, 1.0), Y_oof),
        "masked16_after": compute_3class_cal_metrics(_softmax_np(L_m16, t_m16), Y_oof),
        "per_obs_tissue": per_tissue,
        "shortcut_diag": {
            "pos_t_dist": pos_t_dist,
            "neg_t_dist": neg_t_dist,
            "xv_pos_neg_mean_l2": round(xv_diff_l2, 4),
            "xv_mask_effect_l2": round(mask_effect_l2, 4),
            "top_xv_nn_corrs": top_xv_corrs,
        },
    }


def fit_loto_outcome_temp_matched(
    oracle,
    ego_wm,
    allowed_genes: np.ndarray,
    wm_cfg: dict,
    device: torch.device,
    seed: int,
    max_pos_edges: int = 3200,
    neg_null_ratio: float = 0.30,
    loto_epochs: Optional[int] = None,
    tissue_matched_neg: bool = True,
    forbidden_genes: Optional[np.ndarray] = None,
    num_members: int = 5,
) -> Tuple[float, dict]:
    """4-fold Leave-One-Observed-Tissue-Out temperature calibration strictly inside G_0.

    Trains an M-member CEFWProbabilisticEnsemble (matching the deployed 5-member,
    90-epoch world model) with tissue-matched negative sampling (matching
    replay_dataset.py) and averages member softmax probabilities before fitting
    T_out (Guo et al. 2017).
    """
    allowed_genes = validate_allowed_genes(
        allowed_genes, forbidden_genes, context="fit_loto_outcome_temp_matched"
    )
    epochs = int(wm_cfg.get("epochs", 90)) if loto_epochs is None else int(loto_epochs)
    rng = np.random.default_rng(seed + 777)
    allowed_set = set(int(g) for g in allowed_genes)
    obs = oracle.obs_edges_0
    t_lo = oracle.tissue_offset
    n_obs_t = len(oracle.obs_tissues)
    t_hi = t_lo + n_obs_t
    tid_to_name = {t_lo + i: nm for i, nm in enumerate(oracle.obs_tissues)}

    cand_idx = [
        i for i in range(len(obs))
        if int(obs.rel_type[i]) == REL_GENE_TISSUE
        and int(obs.dst[i]) in allowed_set
        and t_lo <= int(obs.src[i]) < t_hi
    ]
    rng.shuffle(cand_idx)
    if len(cand_idx) > max_pos_edges:
        cand_idx = cand_idx[:max_pos_edges]
    cand_idx = np.array(cand_idx, dtype=np.int64)

    srcs = obs.src[cand_idx]
    dsts = obs.dst[cand_idx]
    rels = obs.rel_type[cand_idx]
    ancs = obs.ancestry[cand_idx]
    o_pos = np.where(obs.sign[cand_idx] >= 0, 1, -1).astype(np.int64)

    if hasattr(ego_wm, "get_masked_summaries"):
        xv_pos = ego_wm.get_masked_summaries(dsts, srcs, rels, ancs)
    else:
        xv_pos = np.stack(
            [ego_wm.get_masked_summary(int(d), int(s), int(r), int(a))
             for s, d, r, a in zip(srcs, dsts, rels, ancs)],
            axis=0,
        )
    xu_pos = ego_wm.get_ego_summaries(srcs.tolist())

    obs_key_set = set(zip(obs.src.tolist(), obs.dst.tolist(), obs.rel_type.tolist(), obs.ancestry.tolist()))
    n_neg = int(round(len(cand_idx) * neg_null_ratio / max(1.0 - neg_null_ratio, 0.1)))
    t_choices = np.arange(t_lo, t_hi, dtype=np.int64)
    t_probs = None
    if tissue_matched_neg and len(t_choices) > 0 and len(srcs) > 0:
        t_counts = np.array([int(np.sum(srcs == t)) for t in t_choices], dtype=np.float64)
        if t_counts.sum() > 0:
            t_probs = t_counts / t_counts.sum()

    ns, nd, na = [], [], []
    attempts = 0
    while len(ns) < n_neg and attempts < n_neg * 20:
        attempts += 1
        t_id = int(rng.choice(t_choices, p=t_probs)) if t_probs is not None else int(rng.integers(t_lo, t_hi))
        g_id = int(rng.choice(allowed_genes))
        a_id = int(oracle.node_ancestry[t_id])
        if (t_id, g_id, REL_GENE_TISSUE, a_id) in obs_key_set:
            continue
        obs_key_set.add((t_id, g_id, REL_GENE_TISSUE, a_id))
        ns.append(t_id); nd.append(g_id); na.append(a_id)

    ns = np.array(ns, dtype=np.int64)
    nd = np.array(nd, dtype=np.int64)
    nr = np.full(len(ns), REL_GENE_TISSUE, dtype=np.int64)
    na = np.array(na, dtype=np.int64)
    no = np.zeros(len(ns), dtype=np.int64)
    xv_neg = ego_wm.get_ego_summaries(nd.tolist())
    xu_neg = ego_wm.get_ego_summaries(ns.tolist())

    all_src = np.concatenate([srcs, ns])
    all_xv = np.concatenate([xv_pos, xv_neg], axis=0)
    all_xu = np.concatenate([xu_pos, xu_neg], axis=0)
    all_rel = np.concatenate([rels, nr])
    all_anc = np.concatenate([ancs, na])
    all_y = outcome_val_to_idx(np.concatenate([o_pos, no]))

    bs = int(wm_cfg.get("ens_batch_size", 512))
    lr = float(wm_cfg.get("lr", 0.0025))
    wd = float(wm_cfg.get("weight_decay", 0.001))
    var_c = float(wm_cfg.get("vicreg_var_coeff", 2.0))
    cov_c = float(wm_cfg.get("vicreg_cov_coeff", 0.08))
    embed_dim = int(wm_cfg.get("embed_dim", 64))
    hidden_dim = int(wm_cfg.get("hidden_dim", 128))

    oof_member_logits, oof_y = [], []
    per_tissue = {}
    for fi in range(n_obs_t):
        t_hold = t_lo + fi
        tr_m = all_src != t_hold
        va_m = all_src == t_hold
        if tr_m.sum() < 32 or va_m.sum() < 8:
            continue
        xv_tr = torch.from_numpy(all_xv[tr_m]).to(device)
        xu_tr = torch.from_numpy(all_xu[tr_m]).to(device)
        rt_tr = torch.from_numpy(all_rel[tr_m]).to(device)
        at_tr = torch.from_numpy(all_anc[tr_m]).to(device)
        yy_tr = torch.from_numpy(all_y[tr_m]).to(device)
        counts = torch.bincount(yy_tr, minlength=3).float().clamp(min=1.0)
        ce_w = (counts.sum() / (3.0 * counts)).to(device)

        ens = CEFWProbabilisticEnsemble(
            ego_dim=ego_wm.ego_dim,
            num_members=num_members,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            num_rel_types=4,
        ).to(device)
        for mi, m in enumerate(ens.members):
            member_seed = seed + 3001 + fi * 101 + mi * 1009
            torch.manual_seed(member_seed)
            m_rng = np.random.default_rng(member_seed)
            boot_n = min(len(xv_tr), max(16, int(0.85 * len(xv_tr))))
            boot_idx = torch.from_numpy(m_rng.choice(len(xv_tr), size=boot_n, replace=False)).to(device)
            opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=2e-4)
            steps = max(1, len(boot_idx) // bs)
            for _ in range(epochs):
                m.train()
                for _ in range(steps):
                    opt.zero_grad()
                    idx = boot_idx[torch.randint(0, len(boot_idx), (min(bs, len(boot_idx)),), device=device)]
                    zv = m.encode(xv_tr[idx])
                    zu = m.encode(xu_tr[idx])
                    logits = m.predict_outcome_logits(zv, zu, rt_tr[idx], at_tr[idx])
                    loss_ce = F.cross_entropy(logits, yy_tr[idx], weight=ce_w)
                    loss_vic, _, _ = compute_vicreg_reg(torch.cat([zv, zu], dim=0), var_coeff=var_c, cov_coeff=cov_c)
                    (loss_ce + 0.5 * loss_vic).backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
                    opt.step()
                scheduler.step()
        ens.eval()
        with torch.no_grad():
            l_va_m = ens.predict_outcome_logits_members(
                torch.from_numpy(all_xv[va_m]).to(device),
                torch.from_numpy(all_xu[va_m]).to(device),
                torch.from_numpy(all_rel[va_m]).to(device),
                torch.from_numpy(all_anc[va_m]).to(device),
            ).cpu().numpy()
        y_va = all_y[va_m]
        oof_member_logits.append(l_va_m)
        oof_y.append(y_va)
        per_tissue[tid_to_name[t_hold]] = compute_3class_cal_metrics(_ens_probs_from_member_logits(l_va_m, 1.0), y_va)

    if not oof_member_logits:
        return 1.0, {"T_out_loto": 1.0, "num_members": num_members, "loto_epochs": epochs, "status": "insufficient_folds"}

    L_m = np.concatenate(oof_member_logits, axis=1)
    Y = np.concatenate(oof_y, axis=0)

    def nll(log_t: float) -> float:
        p = np.clip(_ens_probs_from_member_logits(L_m, float(np.exp(log_t))), 1e-7, 1.0)
        return float(-np.mean(np.log(p[np.arange(len(Y)), Y])))

    res = minimize_scalar(nll, bounds=(np.log(0.5), np.log(15.0)), method="bounded")
    t_opt = float(np.exp(res.x))
    return t_opt, {
        "T_out_loto": round(t_opt, 4),
        "num_members": num_members,
        "loto_epochs": epochs,
        "tissue_matched_neg": tissue_matched_neg,
        "pos_t_dist": {tid_to_name[t_lo + i]: int((srcs == (t_lo + i)).sum()) for i in range(n_obs_t)},
        "neg_t_dist": {tid_to_name[t_lo + i]: int((ns == (t_lo + i)).sum()) for i in range(n_obs_t)},
        "before": compute_3class_cal_metrics(_ens_probs_from_member_logits(L_m, 1.0), Y),
        "after": compute_3class_cal_metrics(_ens_probs_from_member_logits(L_m, t_opt), Y),
        "per_obs_tissue": per_tissue,
    }
