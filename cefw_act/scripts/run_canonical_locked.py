"""Single Locked Canonical Benchmark Runner for CEFW-Act v4 (T2D and AD-NS).

Addresses all 3 camera-ready rigor traps in ONE self-contained, reproducible artifact per disease:
  Trap 1 (Single Canonical Variant):
    Runs ONE identical CEFW-Act canonical method on both T2D and AD:
      - Tissue-matched neg_null sampling in replay & LOTO (prevents van_de_Bunt_islet skew on T2D)
      - E-CSC + LOTO T_out + rem_var_only (notau, include_margin=False, rho=0.5, M=5, beta=0.3)
  Trap 2 (Zero Ex-Post alpha Tuning):
    Primary table uses STRICTLY nominal alpha=0.10 with pure TV-decay gamma=0.80.
    Compact per-round conformal traces are saved for ALL 15 seeds so the (gamma, alpha_eff)
    Coverage-Shortlist Pareto Trade-off figure is computed from the exact same locked artifact.
  Trap 3 (Zero Cross-Run Drift / Apples-to-Apples AD-NS):
    ALL 6 main policies (random, entropy, bald, jepa, go_cbed, cefw_canonical) AND core ablations
    (cefw_disc_amb, cefw_ecsc_det, cefw_ecsc_nodiv, cefw_ecsc_raw_taucal) run inside the EXACT
    same RNG-seeded loop on the exact same frozen scorer and clean ego_x representation (on AD,
    the 4 self-count shortcut columns [9, 43, 94, 128] are masked identically for CEFW-Act,
    det_wm, EMA-JEPA, and GO-CBED; frozen scorer & ground-truth delta_eta remain untouched).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import psutil
import torch
import torch.nn.functional as F
import yaml
from scipy.optimize import minimize_scalar
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cefw_act.acquisition.conformal_shortlist import ConformalShortlistTracker, make_group_ids
from cefw_act.acquisition.witness_policy import (
    score_bald_queries,
    score_cefw_act_queries,
    score_ecsc_queries,
    score_entropy_queries,
    score_go_cbed_queries,
    score_jepa_queries,
    select_batch_greedy_diverse,
    select_batch_with_eps_floor,
)
from cefw_act.data.proxy_replay_v3 import load_gtex_v10_matrix
from cefw_act.data.proxy_replay_v4 import CAUSAL_REL_TYPES
from cefw_act.data.synthetic_oracle import REL_GENE_TISSUE
from cefw_act.models.base_scorer import (
    ChannelDecoupledSignedHGT,
    exact_counterfactual_logit_shifts,
    predict_logits,
    predict_mc_dropout_probs,
    train_base_scorer,
)
from cefw_act.models.baselines_wm import (
    EMAGraphJEPA,
    VariationalEIGProxy,
    online_update_go_cbed,
    train_ema_jepa_baseline,
    train_go_cbed_proxy,
)
from cefw_act.models.edit_world_model import (
    CEFWProbabilisticEnsemble,
    CEFWProbabilisticMember,
    CEFWWorldModel,
    compute_vicreg_reg,
    outcome_val_to_idx,
    train_cefw_ensemble,
    train_cefw_world_model,
)
from cefw_act.models.calibration import (
    _sigmoid_np,
    _softmax_np,
    compute_3class_cal_metrics,
)
from cefw_act.models.factorized import compute_observed_support
from cefw_act.models.replay_dataset import build_masked_edge_replay_data
from cefw_act.models.split_guards import validate_gene_splits
from cefw_act.seeding import derive_seed, seed_all
from cefw_act.scripts.run_g2_g3_surgical import (
    audit_u0_per_study,
    fit_scorer_temperature,
)
from cefw_act.scripts.run_v4_gates import (
    jaccard_topk,
    kendall_topk,
    make_ego_cache,
    make_oracle,
    ndcg_at_k,
    precision_at_k,
    strata_names_for,
)

# AD (esm2_pca_dim=0): feat_dim=45, rel_stat_dim=40 -> nbr_mean starts at 85.
# Self-count columns masked identically for ALL world-model/policy encoders on AD:
#   dim 9 = obs_t_counts, dim 43 = node_ancestry (= obs_t_counts <= 1),
#   dim 94 (85+9) and dim 128 (85+43) = their neighbor means.
AD_LEAK_COLS = [9, 43, 94, 128]


class MaskedEgoCacheProxy:
    """Masks self-count shortcut columns strictly in get_ego_summaries/get_masked_summary.

    Shared identically by CEFW-Act, det_wm, EMA-JEPA, and GO-CBED on AD.
    Frozen scorer calls extract_local_2hop_tensors -> forwarded unmasked to _base.
    """

    def __init__(self, base_cache, zero_cols):
        self._base = base_cache
        self._zero_cols = list(zero_cols)

    def __getattr__(self, name):
        return getattr(self._base, name)

    def _mask(self, arr: np.ndarray) -> np.ndarray:
        out = arr.copy()
        out[..., self._zero_cols] = 0.0
        return out

    def get_ego_summaries(self, node_ids):
        return self._mask(self._base.get_ego_summaries(node_ids))

    def get_masked_summary(self, node_id, skip_src, skip_rel, skip_anc):
        return self._mask(self._base.get_masked_summary(node_id, skip_src, skip_rel, skip_anc))

    def get_masked_summaries(self, dst_nodes, src_nodes, rel_types, ancestries):
        return self._mask(self._base.get_masked_summaries(dst_nodes, src_nodes, rel_types, ancestries))

    def get_augmented_summary(self, dst_node, src_node, rel_type, ancestry, sign, beta):
        return self._mask(self._base.get_augmented_summary(dst_node, src_node, rel_type, ancestry, sign, beta))

    def get_augmented_summaries(self, dst_nodes, src_nodes, rel_types, ancestries, signs, betas):
        return self._mask(self._base.get_augmented_summaries(dst_nodes, src_nodes, rel_types, ancestries, signs, betas))

    def clone(self):
        return MaskedEgoCacheProxy(self._base.clone(), self._zero_cols)

    def add_edges(self, new_edges):
        return self._base.add_edges(new_edges)


def _mask_replay_dict(d: dict, zero_cols) -> dict:
    out = {}
    for k, v in d.items():
        if k in ("cls_xv", "cls_xu", "tr_xv", "tr_xv_full", "tr_xu"):
            a = v.copy()
            a[:, zero_cols] = 0.0
            out[k] = a
        else:
            out[k] = v
    return out


def fit_loto_outcome_temp_matched(
    oracle,
    ego_wm,
    allowed_genes: np.ndarray,
    wm_cfg: dict,
    device: torch.device,
    seed: int,
    max_pos_edges: int = 3200,
    neg_null_ratio: float = 0.30,
    loto_epochs: int = 35,
    tissue_matched_neg: bool = True,
) -> Tuple[float, dict]:
    """4-fold Leave-One-Observed-Tissue-Out temperature calibration strictly inside G_0.

    Uses tissue-matched negative sampling (matching replay_dataset.py) so sparse tissues
    such as van_de_Bunt_islet are not flooded with synthetic negatives.
    """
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

    xv_pos = ego_wm.get_masked_summaries(dsts, srcs, rels, ancs)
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

    oof_logits, oof_y = [], []
    per_tissue = {}
    for fi in range(n_obs_t):
        t_hold = t_lo + fi
        tr_m = all_src != t_hold
        va_m = all_src == t_hold
        if tr_m.sum() < 32 or va_m.sum() < 8:
            continue
        torch.manual_seed(seed + 3001 + fi)
        m = CEFWProbabilisticMember(
            ego_dim=ego_wm.ego_dim, embed_dim=64, hidden_dim=128, num_rel_types=4
        ).to(device)
        loto_obs_r, loto_obs_a = compute_observed_support(all_rel[tr_m], all_anc[tr_m], num_rel_types=4, num_ancestries=2)
        m.set_observed_support(loto_obs_r, loto_obs_a)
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
                m.zero_unobserved_residuals()
        m.eval()
        with torch.no_grad():
            l_va = m.predict_outcome_logits(
                m.encode(torch.from_numpy(all_xv[va_m]).to(device)),
                m.encode(torch.from_numpy(all_xu[va_m]).to(device)),
                torch.from_numpy(all_rel[va_m]).to(device),
                torch.from_numpy(all_anc[va_m]).to(device),
            ).cpu().numpy()
        y_va = all_y[va_m]
        oof_logits.append(l_va)
        oof_y.append(y_va)
        per_tissue[tid_to_name[t_hold]] = compute_3class_cal_metrics(_softmax_np(l_va, 1.0), y_va)

    if not oof_logits:
        return 1.0, {"T_out_loto": 1.0, "status": "insufficient_folds"}

    L = np.concatenate(oof_logits, axis=0)
    Y = np.concatenate(oof_y, axis=0)

    def nll(log_t: float) -> float:
        p = np.clip(_softmax_np(L, float(np.exp(log_t))), 1e-7, 1.0)
        return float(-np.mean(np.log(p[np.arange(len(Y)), Y])))

    res = minimize_scalar(nll, bounds=(np.log(0.5), np.log(15.0)), method="bounded")
    t_opt = float(np.exp(res.x))
    return t_opt, {
        "T_out_loto": round(t_opt, 4),
        "tissue_matched_neg": tissue_matched_neg,
        "pos_t_dist": {tid_to_name[t_lo + i]: int((srcs == (t_lo + i)).sum()) for i in range(n_obs_t)},
        "neg_t_dist": {tid_to_name[t_lo + i]: int((ns == (t_lo + i)).sum()) for i in range(n_obs_t)},
        "before": compute_3class_cal_metrics(_softmax_np(L, 1.0), Y),
        "after": compute_3class_cal_metrics(_softmax_np(L, t_opt), Y),
        "per_obs_tissue": per_tissue,
    }


def run_locked_episode(
    policy_name: str,
    oracle,
    scorer,
    det_wm: CEFWWorldModel,
    ens_wm: CEFWProbabilisticEnsemble,
    jepa: EMAGraphJEPA,
    go_init_state: dict,
    delta_res_std: float,
    t_out_loto: float,
    t_scorer: float,
    cand_logits_full: np.ndarray,
    cfg: dict,
    disease: str,
    device: torch.device,
    seed: int,
    zero_cols: Optional[List[int]],
    diversity_rho: float = 0.5,
    primary_gamma: Optional[float] = None,
    use_mvcp: Optional[bool] = None,
    use_mondrian_tv: Optional[bool] = None,
    save_trace: bool = False,
    ego_raw_0=None,
) -> Tuple[dict, Optional[dict]]:
    oracle.reset_closed_loop()
    rng = np.random.default_rng(derive_seed(seed, policy_name))
    ego_raw = make_ego_cache(oracle, cfg)
    ego_wm = MaskedEgoCacheProxy(ego_raw, zero_cols) if zero_cols else ego_raw

    go_model = VariationalEIGProxy(ego_dim=ego_raw.ego_dim, latent_dim=32, hidden_dim=96, num_rel_types=4).to(device)
    go_model.load_state_dict(go_init_state)

    alpha = float(cfg["conformal"]["alpha"])
    eff_gamma = float(cfg["conformal"]["tv_gamma"] if primary_gamma is None else primary_gamma)
    eff_use_mvcp = bool(cfg["conformal"].get("use_mvcp", False) if use_mvcp is None else use_mvcp)
    eff_use_mondrian_tv = bool(cfg["conformal"].get("use_mondrian_tv", True) if use_mondrian_tv is None else use_mondrian_tv)
    cp = ConformalShortlistTracker(
        alpha=alpha, eps_min=cfg["conformal"]["eps_min"], tv_gamma=eff_gamma,
        use_mvcp=eff_use_mvcp, mvcp_eta=cfg["conformal"]["mvcp_eta"], use_mondrian_tv=eff_use_mondrian_tv,
    )
    cp.reset(len(oracle.cal_genes))
    strata_names = strata_names_for(disease)
    obs_deg = np.bincount(oracle.obs_edges.dst, minlength=oracle.num_nodes)
    deg_thresh = float(np.median(obs_deg[oracle.cal_genes])) if len(oracle.cal_genes) > 0 else 0.0
    cal_groups, _ = make_group_ids(oracle.node_ancestry[oracle.cal_genes], obs_deg[oracle.cal_genes], deg_threshold=deg_thresh)
    cand_groups, _ = make_group_ids(oracle.node_ancestry[oracle.cand_genes], obs_deg[oracle.cand_genes], deg_threshold=deg_thresh)

    rounds = int(cfg["acquisition"]["rounds"])
    batch_size = int(cfg["acquisition"]["batch_size"])
    eps_g = float(cfg["acquisition"]["eps_greedy"])
    temp = float(cfg["acquisition"]["temperature"])
    stab_k = int(cfg["acquisition"]["stability_top_k"])
    tot_wit = int(oracle._oracle_is_witness.sum())
    top50_full_set = set(oracle.cand_genes[np.argsort(-cand_logits_full)[:stab_k]].tolist())

    y_2612 = oracle.true_label[oracle.cand_genes]
    s_2612 = oracle.score_2612[oracle.cand_genes]
    new_m = oracle.is_new_2612[oracle.cand_genes]
    clin_m = oracle.has_clinical_2612[oracle.cand_genes]

    cal_logits, _ = predict_logits(scorer, oracle.node_features, oracle.node_type, oracle.obs_edges, oracle.cal_genes, device)
    cand_logits, _ = predict_logits(scorer, oracle.node_features, oracle.node_type, oracle.obs_edges, oracle.cand_genes, device)
    cp.update_density_ratio_weights(
        cal_logits, cal_groups, cand_logits, cand_groups,
        round_idx=0,
        cal_degrees=obs_deg[oracle.cal_genes],
        cand_degrees=obs_deg[oracle.cand_genes],
    )
    snap = cp.calibrate_and_evaluate(
        cal_logits, oracle.label_2609[oracle.cal_genes], cal_groups,
        cand_logits, y_2612, cand_groups,
        round_idx=0, group_names=strata_names, cand_shift_weights=None,
    )

    trace = None
    if save_trace:
        trace = {
            "T_scorer": round(float(t_scorer), 5),
            "tv_gamma": round(float(eff_gamma), 5),
            "cal_gene_ids": oracle.cal_genes.astype(int).tolist(),
            "cal_y": oracle.label_2609[oracle.cal_genes].astype(int).tolist(),
            "cand_y": y_2612.astype(int).tolist(),
            "cal_groups": cal_groups.astype(int).tolist(),
            "cand_groups": cand_groups.astype(int).tolist(),
            "rounds": [{
                "round": 0,
                "cal_logits": [round(float(x), 5) for x in cal_logits],
                "cand_logits": [round(float(x), 5) for x in cand_logits],
                "cal_groups": cal_groups.astype(int).tolist(),
                "cand_groups": cand_groups.astype(int).tolist(),
                "cal_degrees": obs_deg[oracle.cal_genes].astype(int).tolist(),
                "cand_degrees": obs_deg[oracle.cand_genes].astype(int).tolist(),
                "cal_weights": [round(float(x), 6) for x in cp.cal_weights],
                "queried_dst_genes": [],
                "pi_sel": [],
            }],
        }

    cum_q, cum_nn, cum_wit, cum_t50_wit = 0, 0, 0, 0
    logs = []

    def log_r(r_i: int, snap_cur, cl: np.ndarray, surr_corr=None):
        j50 = jaccard_topk(cl, cand_logits_full, k=stab_k)
        kt50 = kendall_topk(cl, cand_logits_full, k=stab_k)
        p50 = precision_at_k(cl, y_2612, k=stab_k)
        ndcg50 = ndcg_at_k(cl, s_2612, k=stab_k)
        top_idx = np.argsort(-cl)[:stab_k]
        p_c = _sigmoid_np(cl)
        target = 1.0 - alpha
        ws_cov = min(snap_cur.group_coverages.values()) if snap_cur.group_coverages else snap_cur.empirical_coverage
        logs.append({
            "round": r_i,
            "cum_queried": cum_q,
            "cum_non_null": cum_nn,
            "cum_witnesses": cum_wit,
            "cum_top50_witnesses": cum_t50_wit,
            "witness_precision": round(cum_wit / max(cum_q, 1), 4),
            "top50_witness_precision": round(cum_t50_wit / max(cum_q, 1), 4),
            "witness_recall": round(cum_wit / max(tot_wit, 1), 4),
            "top50_jaccard": round(j50, 4),
            "top50_kendall_tau": round(kt50, 4),
            "precision_at_50_2612": round(p50, 4),
            "ndcg_at_50_2612": round(ndcg50, 4),
            "new_2612_hits_at_50": int(new_m[top_idx].sum()),
            "clinical_hits_at_50": int(clin_m[top_idx].sum()),
            "auprc_2612": round(float(average_precision_score(y_2612, p_c)), 4),
            "auroc_2612": round(float(roc_auc_score(y_2612, p_c)), 4),
            "empirical_coverage": snap_cur.empirical_coverage,
            "under_coverage": round(max(0.0, target - snap_cur.empirical_coverage), 4),
            "worst_stratum_coverage": round(ws_cov, 4),
            "worst_stratum_under_coverage": round(max(0.0, target - ws_cov), 4),
            "naive_coverage": snap_cur.naive_coverage,
            "tv_coverage": snap_cur.tv_coverage,
            "worst_group_gap": snap_cur.worst_group_gap,
            "group_coverages": snap_cur.group_coverages,
            "shortlist_size": snap_cur.shortlist_size,
            "surrogate_shift_corr": surr_corr,
        })

    log_r(0, snap, cand_logits)

    for t in range(1, rounds + 1):
        queries = oracle.get_unmeasured_queries()
        if len(queries) == 0:
            break
        prev_order = np.argsort(-cand_logits)
        top_k_mask = np.zeros(len(cand_logits), dtype=bool)
        top_k_mask[prev_order[: min(int(cfg["conformal"]["top_k_pool"]), len(cand_logits))]] = True

        if policy_name == "random":
            sc = np.zeros(len(queries), dtype=np.float32)
            local_sel = rng.choice(len(queries), size=min(batch_size, len(queries)), replace=False)
            pi_sel = np.full(len(local_sel), 1.0 / len(queries), dtype=np.float64)
        elif policy_name == "entropy":
            sc = score_entropy_queries(queries, oracle.cand_genes, cand_logits)
            local_sel, pi_sel = select_batch_with_eps_floor(sc, batch_size, eps_g, temp, rng)
        elif policy_name == "bald":
            mc_p = predict_mc_dropout_probs(
                scorer, oracle.node_features, oracle.node_type, oracle.obs_edges, oracle.cand_genes,
                device, mc_samples=8, seed=derive_seed(seed, policy_name, t),
            )
            sc = score_bald_queries(queries, oracle.cand_genes, mc_p)
            local_sel, pi_sel = select_batch_with_eps_floor(sc, batch_size, eps_g, temp, rng)
        elif policy_name == "jepa":
            sc = score_jepa_queries(jepa, ego_wm, queries, device)
            local_sel, pi_sel = select_batch_with_eps_floor(sc, batch_size, eps_g, temp, rng)
        elif policy_name == "go_cbed":
            sc, _ = score_go_cbed_queries(go_model, ego_wm, queries, device)
            local_sel, pi_sel = select_batch_with_eps_floor(sc, batch_size, eps_g, temp, rng)
        elif policy_name == "cefw_disc_amb":
            sc, _ = score_cefw_act_queries(
                det_wm, ego_wm, queries, oracle.cand_genes, cand_logits,
                snap.q_per_node, top_k_mask, delta_res_std=delta_res_std, device=device,
            )
            local_sel, pi_sel = select_batch_with_eps_floor(sc, batch_size, eps_g, temp, rng)
        elif policy_name == "cefw_ecsc_det":
            sc, _ = score_ecsc_queries(
                det_wm, ego_wm, queries, oracle.cand_genes, cand_logits,
                snap.q_per_node, stability_top_k=stab_k, device=device, fallback_sigma=delta_res_std,
                include_margin=False, use_tau_cal=False, use_rem_var_only=True, outcome_temp=t_out_loto,
                tau_seed=derive_seed(seed, policy_name, t),
            )
            local_sel, pi_sel = select_batch_greedy_diverse(
                sc, queries.dst, batch_size, eps_g, temp, rng, diversity_rho=diversity_rho
            )
        elif policy_name == "cefw_ecsc_nodiv":
            sc, _ = score_ecsc_queries(
                ens_wm, ego_wm, queries, oracle.cand_genes, cand_logits,
                snap.q_per_node, stability_top_k=stab_k, device=device, fallback_sigma=delta_res_std,
                include_margin=False, use_tau_cal=False, use_rem_var_only=True, outcome_temp=t_out_loto,
                tau_seed=derive_seed(seed, policy_name, t),
            )
            local_sel, pi_sel = select_batch_with_eps_floor(sc, batch_size, eps_g, temp, rng)
        elif policy_name == "cefw_ecsc_raw_taucal":
            sc, _ = score_ecsc_queries(
                ens_wm, ego_wm, queries, oracle.cand_genes, cand_logits,
                snap.q_per_node, stability_top_k=stab_k, device=device, fallback_sigma=delta_res_std,
                include_margin=False, use_tau_cal=True, use_rem_var_only=False, outcome_temp=1.0,
                tau_seed=derive_seed(seed, policy_name, t),
            )
            local_sel, pi_sel = select_batch_greedy_diverse(
                sc, queries.dst, batch_size, eps_g, temp, rng, diversity_rho=diversity_rho
            )
        elif policy_name == "cefw_canonical":
            # SINGLE UNIFIED CANONICAL VARIANT across BOTH T2D and AD:
            # M=5 beta-NLL + E-CSC (no discrete margin) + LOTO T_out + rem_var_only (notau) + rho=0.5
            sc, _ = score_ecsc_queries(
                ens_wm, ego_wm, queries, oracle.cand_genes, cand_logits,
                snap.q_per_node, stability_top_k=stab_k, device=device, fallback_sigma=delta_res_std,
                include_margin=False, use_tau_cal=False, use_rem_var_only=True, outcome_temp=t_out_loto,
                tau_seed=derive_seed(seed, policy_name, t),
            )
            local_sel, pi_sel = select_batch_greedy_diverse(
                sc, queries.dst, batch_size, eps_g, temp, rng, diversity_rho=diversity_rho
            )
        else:
            raise ValueError(f"Unknown policy: {policy_name}")

        sel_scores = sc[local_sel]
        extra_sel = [
            (int(queries.src[i]), int(queries.rel_type[i]), int(queries.ancestry[i]),
             float(oracle._oracle_outcome[queries.query_id[i]]), float(oracle._oracle_beta[queries.query_id[i]]))
            if oracle._oracle_outcome[queries.query_id[i]] != 0 else None
            for i in local_sel
        ]
        # True shift evaluated on UNMASKED frozen scorer (ego_raw)
        true_shifts = exact_counterfactual_logit_shifts(
            scorer, ego_raw, queries.dst[local_sel].tolist(), extra_edges=extra_sel, device=device, batch_size=64
        )
        surr_corr = None
        if np.std(sel_scores) > 1e-8 and np.std(np.abs(true_shifts)) > 1e-8:
            sr = spearmanr(sel_scores, np.abs(true_shifts)).statistic
            surr_corr = round(0.0 if np.isnan(sr) else float(sr), 4)

        pre_xv = ego_wm.get_ego_summaries(queries.dst[local_sel].tolist()) if policy_name == "go_cbed" else None
        pre_xu = ego_wm.get_ego_summaries(queries.src[local_sel].tolist()) if policy_name == "go_cbed" else None

        sel_qids = queries.query_id[local_sel]
        new_edges, info = oracle.query(sel_qids)
        ego_raw.add_edges(new_edges)
        cum_q += info["num_queried"]
        cum_nn += info["num_revealed_non_null"]
        cum_wit += info["num_flip_witnesses"]
        cum_t50_wit += sum(
            1 for w, d in zip(info["is_witness"], info["dst_genes"])
            if w and int(d) in top50_full_set
        )
        if policy_name == "go_cbed":
            online_update_go_cbed(
                go_model, pre_xv, pre_xu,
                queries.rel_type[local_sel], queries.ancestry[local_sel], info["outcomes"],
                steps=8, device=device,
            )

        obs_deg = np.bincount(oracle.obs_edges.dst, minlength=oracle.num_nodes)
        deg_thresh = float(np.median(obs_deg[oracle.cal_genes])) if len(oracle.cal_genes) > 0 else 0.0
        cal_groups, _ = make_group_ids(oracle.node_ancestry[oracle.cal_genes], obs_deg[oracle.cal_genes], deg_threshold=deg_thresh)
        cand_groups, _ = make_group_ids(oracle.node_ancestry[oracle.cand_genes], obs_deg[oracle.cand_genes], deg_threshold=deg_thresh)
        cal_logits, _ = predict_logits(scorer, oracle.node_features, oracle.node_type, oracle.obs_edges, oracle.cal_genes, device)
        cand_logits, _ = predict_logits(scorer, oracle.node_features, oracle.node_type, oracle.obs_edges, oracle.cand_genes, device)
        cp.update_density_ratio_weights(
            cal_logits, cal_groups, cand_logits, cand_groups,
            round_idx=t,
            cal_degrees=obs_deg[oracle.cal_genes],
            cand_degrees=obs_deg[oracle.cand_genes],
        )
        snap = cp.calibrate_and_evaluate(
            cal_logits, oracle.label_2609[oracle.cal_genes], cal_groups,
            cand_logits, y_2612, cand_groups,
            round_idx=t, group_names=strata_names, cand_shift_weights=None,
        )
        log_r(t, snap, cand_logits, surr_corr=surr_corr)

        if trace is not None:
            trace["rounds"].append({
                "round": t,
                "cal_logits": [round(float(x), 5) for x in cal_logits],
                "cand_logits": [round(float(x), 5) for x in cand_logits],
                "cal_groups": cal_groups.astype(int).tolist(),
                "cand_groups": cand_groups.astype(int).tolist(),
                "cal_degrees": obs_deg[oracle.cal_genes].astype(int).tolist(),
                "cand_degrees": obs_deg[oracle.cand_genes].astype(int).tolist(),
                "cal_weights": [round(float(x), 6) for x in cp.cal_weights],
                "queried_dst_genes": [int(x) for x in info["dst_genes"]],
                "pi_sel": [round(float(x), 6) for x in pi_sel],
            })

    j_curve = [x["top50_jaccard"] for x in logs]
    kt_curve = [x["top50_kendall_tau"] for x in logs]
    p50_curve = [x["precision_at_50_2612"] for x in logs]
    ndcg_curve = [x["ndcg_at_50_2612"] for x in logs]
    cov_curve = [x["empirical_coverage"] for x in logs]
    ep = {
        "policy": policy_name,
        "rounds": logs,
        "aussc_jaccard50": round(float(np.mean(j_curve)), 4),
        "aussc_kendall50": round(float(np.mean(kt_curve)), 4),
        "aussc_precision50_2612": round(float(np.mean(p50_curve)), 4),
        "aussc_ndcg50_2612": round(float(np.mean(ndcg_curve)), 4),
        "final_jaccard50": j_curve[-1],
        "final_kendall50": kt_curve[-1],
        "final_precision50_2612": p50_curve[-1],
        "final_ndcg50_2612": ndcg_curve[-1],
        "final_new_2612_hits_at_50": logs[-1]["new_2612_hits_at_50"],
        "final_clinical_hits_at_50": logs[-1]["clinical_hits_at_50"],
        "final_witness_precision": logs[-1]["witness_precision"],
        "final_top50_witness_precision": logs[-1]["top50_witness_precision"],
        "final_witness_recall": logs[-1]["witness_recall"],
        "min_coverage": round(float(min(cov_curve)), 4),
        "max_coverage": round(float(max(cov_curve)), 4),
        "mean_coverage": round(float(np.mean(cov_curve)), 4),
        "final_coverage": cov_curve[-1],
        "mean_under_coverage": round(float(np.mean([x["under_coverage"] for x in logs])), 4),
        "mean_worst_stratum_under_coverage": round(float(np.mean([x["worst_stratum_under_coverage"] for x in logs])), 4),
        "final_group_coverages": logs[-1]["group_coverages"],
        "mean_shortlist_size": round(float(np.mean([x["shortlist_size"] for x in logs])), 2),
        "min_naive_coverage": round(float(min(x["naive_coverage"] for x in logs)), 4),
    }
    return ep, trace


def resolve_canonical_config(cfg: dict, args: argparse.Namespace) -> Tuple[dict, dict]:
    """Resolve effective canonical parameters from YAML config with explicit CLI overrides."""
    conformal_cfg = cfg.get("conformal", {})
    wm_cfg = cfg.get("world_model", {})
    go_cfg = cfg.get("go_cbed_baseline", {})

    resolved = {
        "tv_gamma": float(conformal_cfg.get("tv_gamma", 0.80)),
        "use_mvcp": bool(conformal_cfg.get("use_mvcp", False)),
        "use_mondrian_tv": bool(conformal_cfg.get("use_mondrian_tv", True)),
        "loto_epochs": int(wm_cfg.get("loto_epochs", 35)),
        "go_lr": float(go_cfg.get("lr", 0.003)),
        "go_epochs": int(go_cfg.get("epochs", 30)),
        "go_beta_kl": float(go_cfg.get("beta_kl", 0.05)),
    }
    overrides = {}
    if getattr(args, "primary_gamma", None) is not None:
        resolved["tv_gamma"] = float(args.primary_gamma)
        overrides["primary_gamma"] = resolved["tv_gamma"]
    if getattr(args, "use_mvcp", None) is not None:
        resolved["use_mvcp"] = bool(args.use_mvcp)
        overrides["use_mvcp"] = resolved["use_mvcp"]
    if getattr(args, "use_mondrian_tv", None) is not None:
        resolved["use_mondrian_tv"] = bool(args.use_mondrian_tv)
        overrides["use_mondrian_tv"] = resolved["use_mondrian_tv"]
    if getattr(args, "loto_epochs", None) is not None:
        resolved["loto_epochs"] = int(args.loto_epochs)
        overrides["loto_epochs"] = resolved["loto_epochs"]
    if getattr(args, "go_epochs", None) is not None:
        resolved["go_epochs"] = int(args.go_epochs)
        overrides["go_epochs"] = resolved["go_epochs"]
    return resolved, overrides


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "cefw_act/configs/canonical_locked.yaml"))
    ap.add_argument("--disease", choices=["t2d", "ad"], required=True)
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--out-name", required=True)
    ap.add_argument("--beta-nll", type=float, default=0.3)
    ap.add_argument("--diversity-rho", type=float, default=0.5)
    ap.add_argument("--primary-gamma", type=float, default=None)
    ap.add_argument("--use-mvcp", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--use-mondrian-tv", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--loto-epochs", type=int, default=None)
    ap.add_argument("--go-epochs", type=int, default=None)
    args = ap.parse_args()

    cfg_path = Path(args.config)
    cfg = yaml.safe_load(cfg_path.read_text())
    eff, overrides = resolve_canonical_config(cfg, args)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    disease = args.disease
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    zero_cols = AD_LEAK_COLS if disease == "ad" else None

    policies = [
        "random", "entropy", "bald", "jepa", "go_cbed",
        "cefw_disc_amb", "cefw_ecsc_det", "cefw_ecsc_nodiv",
        "cefw_ecsc_raw_taucal", "cefw_canonical",
    ]
    trace_pols = {"cefw_canonical", "entropy", "random"}

    print(
        f"\n=== [LOCKED CANONICAL] disease={disease.upper()} seeds={seeds} mask_cols={zero_cols} "
        f"config={cfg_path} tissue_matched_neg=True primary_gamma={eff['tv_gamma']} "
        f"use_mvcp={eff['use_mvcp']} use_mondrian_tv={eff['use_mondrian_tv']} "
        f"loto_epochs={eff['loto_epochs']} go_epochs={eff['go_epochs']} "
        f"alpha={cfg['conformal']['alpha']} device={device} ===",
        flush=True,
    )
    if overrides:
        print(f"  [CLI OVERRIDES] {overrides}", flush=True)
    t0 = time.perf_counter()

    seed_all(seeds[0])
    base_o = make_oracle(disease, seeds[0], None, 0, None, None)
    pkg_c = base_o.primekg_meta
    gtex_c = base_o.gtex_cache
    ov_c = base_o.overlay_cache

    per_seed = {}
    for si, seed in enumerate(seeds):
        ts = time.perf_counter()
        seed_all(seed)

        oracle = base_o if seed == seeds[0] else make_oracle(disease, seed, None, 0, pkg_c, gtex_c)
        ego_raw_0 = make_ego_cache(oracle, cfg, device=device)
        ego_wm_0 = MaskedEgoCacheProxy(ego_raw_0, zero_cols) if zero_cols else ego_raw_0

        scorer = ChannelDecoupledSignedHGT(
            in_dim=oracle.feature_dim, hidden_dim=cfg["base_scorer"]["hidden_dim"],
            num_heads=cfg["base_scorer"]["num_heads"], num_rel_types=4,
            causal_rel_types=CAUSAL_REL_TYPES, dropout=cfg["base_scorer"]["dropout"],
        )
        tr_rng = np.random.default_rng(seed + 101)
        tr_perm = tr_rng.permutation(oracle.train_genes)
        n_fit = int(len(tr_perm) * 0.8)
        tr_fit, tr_val = tr_perm[:n_fit], tr_perm[n_fit:]
        scorer, sm = train_base_scorer(
            scorer, oracle.node_features, oracle.node_type, oracle.obs_edges_0,
            tr_fit, tr_val, oracle.label_2609, cfg["base_scorer"], device,
        )
        t_scorer, t_scorer_info = fit_scorer_temperature(scorer, oracle, tr_val, device)

        ref_edges = oracle.get_full_reference_edges()
        cand_logits_full, _ = predict_logits(scorer, oracle.node_features, oracle.node_type, ref_edges, oracle.cand_genes, device)
        cand_logits_0, _ = predict_logits(scorer, oracle.node_features, oracle.node_type, oracle.obs_edges_0, oracle.cand_genes, device)
        j50_0 = jaccard_topk(cand_logits_0, cand_logits_full, 50)

        allowed = np.concatenate([oracle.train_genes, oracle.cal_genes])
        obs_rels, obs_ancs = compute_observed_support(oracle.obs_edges_0, num_rel_types=4, num_ancestries=2)
        # Build exact true delta_eta targets using UNMASKED scorer + ego_raw_0, with multi-relation + TISSUE-MATCHED neg_null!
        tr_raw, va_raw = build_masked_edge_replay_data(
            oracle.obs_edges_0, ego_raw_0, scorer, allowed,
            tissue_range=(oracle.tissue_offset, oracle.tissue_offset + len(oracle.obs_tissues)),
            node_ancestry=oracle.node_ancestry, device=device, seed=seed,
            max_pos_edges=4000, neg_null_ratio=0.30, target_rel_types=CAUSAL_REL_TYPES,
            tissue_matched_neg=True,
        )
        # On AD, mask the 4 self-count columns identically for ALL world-model/policy baselines
        tr_wm = _mask_replay_dict(tr_raw, zero_cols) if zero_cols else tr_raw
        va_wm = _mask_replay_dict(va_raw, zero_cols) if zero_cols else va_raw

        # LOTO T_out strictly inside G_0 with matching tissue-matched neg_null
        t_out_loto, loto_audit = fit_loto_outcome_temp_matched(
            oracle, ego_wm_0, allowed, cfg["world_model"], device,
            seed=seed, loto_epochs=eff["loto_epochs"], tissue_matched_neg=True,
        )

        # Train ALL world models & baselines inside the exact same seed loop on identical tr_wm / va_wm
        det_wm = CEFWWorldModel(ego_dim=ego_raw_0.ego_dim, embed_dim=64, hidden_dim=128, num_rel_types=4)
        det_wm, det_val = train_cefw_world_model(
            det_wm, tr_wm, va_wm, cfg["world_model"], device,
            observed_rels=obs_rels, observed_ancestries=obs_ancs,
        )

        ens_wm = CEFWProbabilisticEnsemble(ego_dim=ego_raw_0.ego_dim, num_members=5, embed_dim=64, hidden_dim=128, num_rel_types=4)
        ens_wm, ens_val = train_cefw_ensemble(
            ens_wm, tr_wm, va_wm, cfg["world_model"], device, base_seed=seed, beta_nll=args.beta_nll,
            observed_rels=obs_rels, observed_ancestries=obs_ancs,
        )

        jepa = EMAGraphJEPA(ego_dim=ego_raw_0.ego_dim, embed_dim=64, hidden_dim=128, num_rel_types=4)
        jepa, jepa_val = train_ema_jepa_baseline(
            jepa, tr_wm, va_wm, cfg["jepa_baseline"], device,
            observed_rels=obs_rels, observed_ancestries=obs_ancs,
        )

        go_model = VariationalEIGProxy(ego_dim=ego_raw_0.ego_dim, latent_dim=32, hidden_dim=96, num_rel_types=4)
        go_model = train_go_cbed_proxy(
            go_model, tr_wm, ego_wm_0.get_ego_summaries(oracle.train_genes.tolist()),
            oracle.label_2609[oracle.train_genes],
            {"lr": eff["go_lr"], "epochs": eff["go_epochs"], "beta_kl": eff["go_beta_kl"]}, device,
            observed_rels=obs_rels, observed_ancestries=obs_ancs,
        )
        go_init = {k: v.detach().cpu().clone() for k, v in go_model.state_dict().items()}

        # Read-only U_0 calibration audit
        u0_audit = audit_u0_per_study(ens_wm, ego_wm_0, oracle, scorer, va_wm, t_out_loto, device)

        pol_res, traces = {}, {}
        for pol in policies:
            ep, tr = run_locked_episode(
                pol, oracle, scorer, det_wm, ens_wm, jepa, go_init,
                delta_res_std=max(det_val["delta_res_std"], 0.15),
                t_out_loto=t_out_loto, t_scorer=t_scorer,
                cand_logits_full=cand_logits_full, cfg=cfg, disease=disease,
                device=device, seed=seed, zero_cols=zero_cols,
                diversity_rho=args.diversity_rho, primary_gamma=eff["tv_gamma"],
                use_mvcp=eff["use_mvcp"], use_mondrian_tv=eff["use_mondrian_tv"],
                save_trace=(pol in trace_pols),
                ego_raw_0=ego_raw_0,
            )
            pol_res[pol] = ep
            if tr is not None:
                traces[pol] = tr

        cc = pol_res["cefw_canonical"]
        ee = pol_res["entropy"]
        rr = pol_res["random"]
        rt = pol_res["cefw_ecsc_raw_taucal"]
        print(
            f"  [{disease.upper()} {si+1}/{len(seeds)} s={seed:4d} {time.perf_counter()-ts:.1f}s] "
            f"valAUC={sm['val_auroc']:.3f} T_out={t_out_loto:.2f} loto_nnAUC={loto_audit['before'].get('nonnull_auc')} "
            f"u0_ECE={u0_audit['u0_all_raw']['ece_nn']:.3f}->{u0_audit['u0_all_Tout']['ece_nn']:.3f} | "
            f"CAN={cc['aussc_jaccard50']:.3f} raw={rt['aussc_jaccard50']:.3f} ent={ee['aussc_jaccard50']:.3f} "
            f"rnd={rr['aussc_jaccard50']:.3f} jepa={pol_res['jepa']['aussc_jaccard50']:.3f} go={pol_res['go_cbed']['aussc_jaccard50']:.3f} | "
            f"t50W={cc['final_top50_witness_precision']:.3f}/{ee['final_top50_witness_precision']:.3f} "
            f"dR10={ens_val['recall_at_10']:.3f}/{jepa_val['recall_at_10']:.3f} cov={cc['mean_coverage']:.3f}",
            flush=True,
        )
        per_seed[str(seed)] = {
            "scorer_metrics": sm,
            "t_scorer_info": t_scorer_info,
            "j50_0": round(float(j50_0), 4),
            "oracle_summary": oracle.summary(),
            "wm_audit": {"det_val": det_val, "ens_val": ens_val, "jepa_val": jepa_val},
            "loto_audit": loto_audit,
            "u0_audit": u0_audit,
            "policies": pol_res,
            "conformal_traces": traces,
        }

    elapsed = time.perf_counter() - t0
    vram_gb = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if torch.cuda.is_available() else 0.0
    rss_gb = psutil.Process(os.getpid()).memory_info().rss / (1024 ** 3)
    out = {
        "experiment": "canonical_locked_v4",
        "canonical_variant": "E-CSC (include_margin=False) + LOTO T_out (tissue_matched_neg=True) + rem_var_only (notau) + rho=0.5 + M=5 beta=0.3",
        "disease": disease,
        "masked_cols": zero_cols,
        "tissue_matched_neg": True,
        "config_path": str(cfg_path),
        "cli_overrides": overrides,
        "primary_alpha": float(cfg["conformal"]["alpha"]),
        "primary_gamma": eff["tv_gamma"],
        "use_mvcp": eff["use_mvcp"],
        "use_mondrian_tv": eff["use_mondrian_tv"],
        "loto_epochs": eff["loto_epochs"],
        "go_epochs": eff["go_epochs"],
        "seeds": seeds,
        "policies": policies,
        "elapsed_sec": round(elapsed, 2),
        "peak_vram_gb": round(vram_gb, 4),
        "peak_rss_gb": round(rss_gb, 4),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU-only",
        "per_seed": per_seed,
    }
    out_p = ROOT / "cefw_act/reports" / args.out_name
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out))
    print(f"Saved {out_p} ({out_p.stat().st_size / 1024:.1f} KB) in {elapsed:.1f}s | VRAM={vram_gb:.4f} GB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
