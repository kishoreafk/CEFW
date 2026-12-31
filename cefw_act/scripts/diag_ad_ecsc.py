"""Fast G2 diagnostic: Top-K tau_K calibration, multi-edge rollout & margin ablation on AD & T2D."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cefw_act.acquisition.conformal_shortlist import (
    ConformalShortlistTracker,
    fit_degree_threshold,
    make_group_ids,
)
from cefw_act.acquisition.witness_policy import (
    score_ecsc_queries,
    score_entropy_queries,
    select_batch_greedy_diverse,
    select_batch_with_eps_floor,
)
from cefw_act.data.proxy_replay_v3 import load_gtex_v10_matrix
from cefw_act.data.proxy_replay_v4 import CAUSAL_REL_TYPES
from cefw_act.data.split_verifier import verify_oracle_integrity
from cefw_act.models.base_scorer import ChannelDecoupledSignedHGT, predict_logits, train_base_scorer
from cefw_act.models.edit_world_model import CEFWProbabilisticEnsemble, train_cefw_ensemble
from cefw_act.models.replay_dataset import build_masked_edge_replay_data
from cefw_act.models.split_guards import validate_gene_splits
from cefw_act.reproducibility import make_policy_rng
from cefw_act.seeding import derive_seed, seed_all
from cefw_act.scripts.run_v4_gates import jaccard_topk, make_ego_cache, make_oracle, strata_names_for


def main() -> int:
    with open(ROOT / "cefw_act" / "configs" / "proxy_replay.yaml") as f:
        cfg = yaml.safe_load(f)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [42, 123, 2026]
    policies = [
        "entropy",
        "ecsc",
        "ecsc_nomargin",
        "ecsc_taucal",
        "ecsc_taucal_rem",
        "ecsc_rem_only",
        "ecsc_sym_flip",
    ]
    out = {}
    for disease in ["ad", "t2d"]:
        print(f"\n=== [DIAG] {disease.upper()} seeds={seeds} ===", flush=True)
        seed_all(seeds[0])
        base_o = make_oracle(disease, seeds[0], None, 0, None, None)
        pkg_c = base_o.primekg_meta
        gtex_c = base_o.gtex_cache
        ov_c = base_o.overlay_cache
        pol_scores = {p: [] for p in policies}
        pol_r1 = {p: [] for p in policies}
        pol_t50w = {p: [] for p in policies}

        for seed in seeds:
            seed_all(seed)
            oracle = base_o if seed == seeds[0] else make_oracle(disease, seed, None, 0, pkg_c, gtex_c)
            verify_oracle_integrity(
                oracle, train_fit_genes=oracle.tr_fit, val_genes=oracle.tr_val, context=f"diag_ad_ecsc:{disease}:seed={seed}"
            )
            ego_0 = make_ego_cache(oracle, cfg)
            scorer = ChannelDecoupledSignedHGT(
                in_dim=oracle.feature_dim, hidden_dim=cfg["base_scorer"]["hidden_dim"],
                num_heads=cfg["base_scorer"]["num_heads"], num_rel_types=4,
                causal_rel_types=CAUSAL_REL_TYPES, dropout=cfg["base_scorer"]["dropout"],
            )
            scorer, sm = train_base_scorer(
                scorer, oracle.node_features, oracle.node_type, oracle.obs_edges_0,
                oracle.tr_fit, oracle.tr_val, oracle.label_2609, cfg["base_scorer"], device,
            )
            ref_edges = oracle.get_full_reference_edges()
            c_full, _ = predict_logits(scorer, oracle.node_features, oracle.node_type, ref_edges, oracle.cand_genes, device)
            c_0, _ = predict_logits(scorer, oracle.node_features, oracle.node_type, oracle.obs_edges_0, oracle.cand_genes, device)
            tau_0 = float(np.sort(c_0)[-50])
            tau_full = float(np.sort(c_full)[-50])
            p_50_0 = float(1.0 / (1.0 + np.exp(-tau_0)))
            print(f"  [s={seed}] valAUC={sm['val_auroc']:.3f} tau_50_0={tau_0:.3f} (p={p_50_0:.3f}) -> tau_50_full={tau_full:.3f} (dTau={tau_full-tau_0:+.3f}) J50_0={jaccard_topk(c_0, c_full, 50):.3f}", flush=True)

            validate_gene_splits(oracle.train_genes, oracle.cal_genes, oracle.cand_genes)
            allowed = oracle.tr_fit
            forbidden_genes = np.concatenate([oracle.cal_genes, oracle.cand_genes])
            tr_data, va_data = build_masked_edge_replay_data(
                oracle.obs_edges_0, ego_0, scorer, allowed,
                tissue_range=(oracle.tissue_offset, oracle.tissue_offset + len(oracle.obs_tissues)),
                node_ancestry=oracle.node_ancestry, device=device, seed=seed, max_pos_edges=4000, neg_null_ratio=0.30,
                forbidden_genes=forbidden_genes,
            )
            ens = CEFWProbabilisticEnsemble(ego_dim=ego_0.ego_dim, num_members=5, embed_dim=64, hidden_dim=128, num_rel_types=4)
            ens, _ = train_cefw_ensemble(ens, tr_data, va_data, cfg["world_model"], device, base_seed=seed, beta_nll=0.3)
            top50_full_set = set(oracle.cand_genes[np.argsort(-c_full)[:50]].tolist())

            for pol in policies:
                oracle.reset_closed_loop()
                rng = make_policy_rng(seed, pol)
                ego_c = make_ego_cache(oracle, cfg)
                cp = ConformalShortlistTracker(alpha=0.10, eps_min=0.05, tv_gamma=0.95, use_mvcp=False, use_mondrian_tv=True)
                cp.reset(len(oracle.cal_genes))
                obs_deg_0 = np.bincount(oracle.obs_edges.dst, minlength=oracle.num_nodes)
                deg_thr = fit_degree_threshold(obs_deg_0[oracle.cal_genes])
                cal_g, _ = make_group_ids(
                    oracle.node_ancestry[oracle.cal_genes], obs_deg_0[oracle.cal_genes], deg_threshold=deg_thr
                )
                cand_g, _ = make_group_ids(
                    oracle.node_ancestry[oracle.cand_genes], obs_deg_0[oracle.cand_genes], deg_threshold=deg_thr
                )
                cal_l, _ = predict_logits(scorer, oracle.node_features, oracle.node_type, oracle.obs_edges, oracle.cal_genes, device)
                cand_l, _ = predict_logits(scorer, oracle.node_features, oracle.node_type, oracle.obs_edges, oracle.cand_genes, device)
                cp.update_density_ratio_weights(cal_l, cal_g, cand_l, cand_g, 0, cal_degrees=obs_deg_0[oracle.cal_genes], cand_degrees=obs_deg_0[oracle.cand_genes])
                snap = cp.calibrate_and_evaluate(cal_l, oracle.label_2609[oracle.cal_genes], cal_g, cand_l, oracle.true_label[oracle.cand_genes], cand_g, 0, strata_names_for(disease))
                j_curve = [jaccard_topk(cand_l, c_full, 50)]
                cum_q, cum_tw = 0, 0
                for t in range(1, 6):
                    q = oracle.get_unmeasured_queries()
                    if pol == "entropy":
                        sc = score_entropy_queries(q, oracle.cand_genes, cand_l)
                        sel, pi = select_batch_with_eps_floor(sc, 30, 0.05, 0.5, rng)
                    elif pol == "ecsc":
                        sc, info_d = score_ecsc_queries(ens, ego_c, q, oracle.cand_genes, cand_l, snap.q_per_node, 50, device, include_margin=True, tau_seed=derive_seed(seed, pol, t))
                        sel, pi = select_batch_greedy_diverse(sc, q.dst, 30, 0.05, 0.5, rng, diversity_rho=0.5)
                    elif pol == "ecsc_nomargin":
                        sc, info_d = score_ecsc_queries(ens, ego_c, q, oracle.cand_genes, cand_l, snap.q_per_node, 50, device, include_margin=False, tau_seed=derive_seed(seed, pol, t))
                        sel, pi = select_batch_greedy_diverse(sc, q.dst, 30, 0.05, 0.5, rng, diversity_rho=0.5)
                    elif pol == "ecsc_taucal":
                        sc, info_d = score_ecsc_queries(ens, ego_c, q, oracle.cand_genes, cand_l, snap.q_per_node, 50, device, include_margin=True, use_tau_cal=True, use_rem_rollout=False, tau_seed=derive_seed(seed, pol, t))
                        if t == 1 and seed == 42:
                            print(f"    [tau_cal r1] tau_0={info_d['tau_k_0']:.3f} mu_tau_cal={info_d['mu_tau_cal']:.3f} sd_tau_cal={info_d['sd_tau_cal']:.3f} (true_tau_full={tau_full:.3f})", flush=True)
                        sel, pi = select_batch_greedy_diverse(sc, q.dst, 30, 0.05, 0.5, rng, diversity_rho=0.5)
                    elif pol == "ecsc_taucal_rem":
                        sc, info_d = score_ecsc_queries(ens, ego_c, q, oracle.cand_genes, cand_l, snap.q_per_node, 50, device, include_margin=True, use_tau_cal=True, use_rem_rollout=True, tau_seed=derive_seed(seed, pol, t))
                        sel, pi = select_batch_greedy_diverse(sc, q.dst, 30, 0.05, 0.5, rng, diversity_rho=0.5)
                    elif pol == "ecsc_rem_only":
                        sc, info_d = score_ecsc_queries(ens, ego_c, q, oracle.cand_genes, cand_l, snap.q_per_node, 50, device, include_margin=True, use_tau_cal=False, use_rem_rollout=True, tau_seed=derive_seed(seed, pol, t))
                        sel, pi = select_batch_greedy_diverse(sc, q.dst, 30, 0.05, 0.5, rng, diversity_rho=0.5)
                    elif pol == "ecsc_sym_flip":
                        # Expected absolute probability of crossing tau_k (|P(in_after)-P(in_0)|) using calibrated tau_k
                        sc_raw, info_d = score_ecsc_queries(ens, ego_c, q, oracle.cand_genes, cand_l, snap.q_per_node, 50, device, include_margin=False, use_tau_cal=True, use_rem_rollout=True, tau_seed=derive_seed(seed, pol, t))
                        # Weight by gene's current proximity + predicted shift magnitude (pure EV of rank change)
                        g2p = {int(g): i for i, g in enumerate(oracle.cand_genes)}
                        ev = np.array([float(np.sum(info_d["pred_probs"][i] * np.abs(info_d["pred_mu"][i]))) for i in range(len(q))], dtype=np.float32)
                        sc = sc_raw + 0.5 * ev * np.array([np.exp(-0.5 * ((cand_l[g2p[int(d)]] - info_d["mu_tau_cal"]) / 0.6) ** 2) for d in q.dst], dtype=np.float32)
                        sel, pi = select_batch_greedy_diverse(sc, q.dst, 30, 0.05, 0.5, rng, diversity_rho=0.5)
                    ne, info = oracle.query(q.query_id[sel])
                    ego_c.add_edges(ne)
                    cum_q += info["num_queried"]
                    cum_tw += sum(1 for w, d in zip(info["is_witness"], info["dst_genes"]) if w and int(d) in top50_full_set)
                    obs_deg = np.bincount(oracle.obs_edges.dst, minlength=oracle.num_nodes)
                    deg_thresh = float(np.median(obs_deg[oracle.cal_genes])) if len(oracle.cal_genes) > 0 else 0.0
                    cal_g, _ = make_group_ids(oracle.node_ancestry[oracle.cal_genes], obs_deg[oracle.cal_genes], deg_threshold=deg_thresh)
                    cand_g, _ = make_group_ids(oracle.node_ancestry[oracle.cand_genes], obs_deg[oracle.cand_genes], deg_threshold=deg_thresh)
                    cal_l, _ = predict_logits(scorer, oracle.node_features, oracle.node_type, oracle.obs_edges, oracle.cal_genes, device)
                    cand_l, _ = predict_logits(scorer, oracle.node_features, oracle.node_type, oracle.obs_edges, oracle.cand_genes, device)
                    cp.update_density_ratio_weights(cal_l, cal_g, cand_l, cand_g, t, cal_degrees=obs_deg[oracle.cal_genes], cand_degrees=obs_deg[oracle.cand_genes])
                    snap = cp.calibrate_and_evaluate(cal_l, oracle.label_2609[oracle.cal_genes], cal_g, cand_l, oracle.true_label[oracle.cand_genes], cand_g, t, strata_names_for(disease))
                    j_curve.append(jaccard_topk(cand_l, c_full, 50))
                pol_scores[pol].append(float(np.mean(j_curve)))
                pol_r1[pol].append(j_curve[1])
                pol_t50w[pol].append(cum_tw / max(cum_q, 1))
        out[disease] = {}
        print(f"  --- {disease.upper()} MEAN (n=3) ---", flush=True)
        for pol in sorted(policies, key=lambda p: -np.mean(pol_scores[p])):
            out[disease][pol] = {
                "aussc_j50": round(float(np.mean(pol_scores[pol])), 4),
                "per_seed": [round(x, 4) for x in pol_scores[pol]],
                "r1_j50": round(float(np.mean(pol_r1[pol])), 4),
                "t50w": round(float(np.mean(pol_t50w[pol])), 4),
            }
            print(f"    {pol:18s} AUSSC_J={np.mean(pol_scores[pol]):.4f} {np.round(pol_scores[pol],3).tolist()} | r1={np.mean(pol_r1[pol]):.4f} | t50W={np.mean(pol_t50w[pol]):.4f}", flush=True)

    (ROOT / "cefw_act" / "reports" / "g2_diag_taucal.json").write_text(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
