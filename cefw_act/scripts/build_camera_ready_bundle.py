"""Reproducible Camera-Ready Bundle Generator (Phase 4 — Anti-Goodhart Closure).

Generates:
  1. <out-dir>/camera_ready_summary.json
  2. <out-dir>/camera_ready_tables.md
  3. <out-dir>/figures/fig1_acquisition_dualview.png   (300 DPI)
  4. <out-dir>/figures/fig2_anticollapse_and_nrmse.png (300 DPI)
  5. <out-dir>/figures/fig3_conformal_pareto.png       (300 DPI)
  6. <out-dir>/figures/fig4_blind_ibd_generalization.png (300 DPI)

By default, uses the exact verified locked Kaggle Dual-T4 (15 seeds) and
Phase 2 CPU conformal Pareto replay payload so that running:
    python3 -m cefw_act.scripts.build_camera_ready_bundle
regenerates all 6 artifacts deterministically with zero external network or
Kaggle dependency.

Optional CLI flags (--t2d-capped, --t2d-uncapped, --ad-capped, --ad-uncapped,
--ibd-capped, --ibd-uncapped, --pareto-json, --out-dir) allow re-aggregating
directly from raw Kaggle JSONs on disk.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

POLICY_ORDER: Tuple[str, ...] = (
    "random",
    "entropy",
    "bald",
    "go_cbed",
    "jepa",
    "cefw_canonical",
)

POLICY_LABELS: Dict[str, str] = {
    "cefw_canonical": "CEFW",
    "entropy": "Entropy",
    "bald": "BALD",
    "go_cbed": "GO-CBED",
    "jepa": "EMA-JEPA",
    "random": "Random",
}

# Colorblind-safe Okabe-Ito-inspired palette
POLICY_STYLES: Dict[str, Dict[str, Any]] = {
    "cefw_canonical": {
        "color": "#0072B2",  # rich blue
        "marker": "o",
        "linestyle": "-",
        "linewidth": 2.4,
        "markersize": 5.8,
        "zorder": 6,
    },
    "entropy": {
        "color": "#D55E00",  # vermillion
        "marker": "s",
        "linestyle": "--",
        "linewidth": 2.0,
        "markersize": 5.0,
        "zorder": 5,
    },
    "bald": {
        "color": "#009E73",  # bluish green
        "marker": "^",
        "linestyle": "-.",
        "linewidth": 1.65,
        "markersize": 4.8,
        "zorder": 4,
    },
    "go_cbed": {
        "color": "#CC79A7",  # reddish purple
        "marker": "D",
        "linestyle": ":",
        "linewidth": 1.65,
        "markersize": 4.4,
        "zorder": 3,
    },
    "jepa": {
        "color": "#E69F00",  # amber/orange
        "marker": "v",
        "linestyle": (0, (3, 1.5, 1, 1.5)),
        "linewidth": 1.65,
        "markersize": 4.6,
        "zorder": 3,
    },
    "random": {
        "color": "#666666",  # neutral dark gray
        "marker": "x",
        "linestyle": ":",
        "linewidth": 1.5,
        "markersize": 5.0,
        "zorder": 2,
    },
}


def get_default_locked_payload() -> Dict[str, Any]:
    """Return the exact verified Kaggle Dual-T4 and Phase 2 replay payload."""
    t2d_pareto = [
        {
            "label": "Nominal (gamma=1.00)",
            "pac_enabled": False,
            "tv_gamma": 1.00,
            "pac_delta": None,
            "marginal_cov": 0.9051,
            "worst_stratum_final_cov": 0.8885,
            "min_cell_cov": 0.8657,
            "mean_shortlist_size": 184.86,
            "pct_ambiguous": 50.19,
            "singleton_rate": 49.81,
            "n_cand": 350,
        },
        {
            "label": "Nominal (gamma=0.95)",
            "pac_enabled": False,
            "tv_gamma": 0.95,
            "pac_delta": None,
            "marginal_cov": 0.9065,
            "worst_stratum_final_cov": 0.8913,
            "min_cell_cov": 0.8714,
            "mean_shortlist_size": 186.43,
            "pct_ambiguous": 50.66,
            "singleton_rate": 49.34,
            "n_cand": 350,
        },
        {
            "label": "Nominal (gamma=0.85)",
            "pac_enabled": False,
            "tv_gamma": 0.85,
            "pac_delta": None,
            "marginal_cov": 0.9094,
            "worst_stratum_final_cov": 0.8941,
            "min_cell_cov": 0.8686,
            "mean_shortlist_size": 189.21,
            "pct_ambiguous": 51.56,
            "singleton_rate": 48.44,
            "n_cand": 350,
        },
        {
            "label": "Nominal (gamma=0.80)",
            "pac_enabled": False,
            "tv_gamma": 0.80,
            "pac_delta": None,
            "marginal_cov": 0.9109,
            "worst_stratum_final_cov": 0.9008,
            "min_cell_cov": 0.8686,
            "mean_shortlist_size": 191.14,
            "pct_ambiguous": 52.17,
            "singleton_rate": 47.83,
            "n_cand": 350,
        },
        {
            "label": "Nominal (gamma=0.75)",
            "pac_enabled": False,
            "tv_gamma": 0.75,
            "pac_delta": None,
            "marginal_cov": 0.9118,
            "worst_stratum_final_cov": 0.9014,
            "min_cell_cov": 0.8686,
            "mean_shortlist_size": 192.62,
            "pct_ambiguous": 52.64,
            "singleton_rate": 47.36,
            "n_cand": 350,
        },
        {
            "label": "PAC (delta=0.1, gamma=0.80)",
            "pac_enabled": True,
            "tv_gamma": 0.80,
            "pac_delta": 0.1,
            "marginal_cov": 0.9613,
            "worst_stratum_final_cov": 0.9586,
            "min_cell_cov": 0.9229,
            "mean_shortlist_size": 266.62,
            "pct_ambiguous": 75.41,
            "singleton_rate": 24.59,
            "n_cand": 350,
        },
        {
            "label": "PAC (delta=0.05, gamma=0.80)",
            "pac_enabled": True,
            "tv_gamma": 0.80,
            "pac_delta": 0.05,
            "marginal_cov": 0.9668,
            "worst_stratum_final_cov": 0.9634,
            "min_cell_cov": 0.9343,
            "mean_shortlist_size": 277.30,
            "pct_ambiguous": 78.61,
            "singleton_rate": 21.39,
            "n_cand": 350,
        },
        {
            "label": "PAC (delta=0.012, gamma=0.80)",
            "pac_enabled": True,
            "tv_gamma": 0.80,
            "pac_delta": 0.012,
            "marginal_cov": 0.9763,
            "worst_stratum_final_cov": 0.9713,
            "min_cell_cov": 0.9543,
            "mean_shortlist_size": 294.83,
            "pct_ambiguous": 83.78,
            "singleton_rate": 16.22,
            "n_cand": 350,
        },
    ]

    ad_pareto = [
        {
            "label": "Nominal (gamma=1.00)",
            "pac_enabled": False,
            "tv_gamma": 1.00,
            "pac_delta": None,
            "marginal_cov": 0.8970,
            "worst_stratum_final_cov": 0.8843,
            "min_cell_cov": 0.8400,
            "mean_shortlist_size": 225.92,
            "pct_ambiguous": 61.97,
            "singleton_rate": 38.03,
            "n_cand": 350,
        },
        {
            "label": "Nominal (gamma=0.95)",
            "pac_enabled": False,
            "tv_gamma": 0.95,
            "pac_delta": None,
            "marginal_cov": 0.8977,
            "worst_stratum_final_cov": 0.8872,
            "min_cell_cov": 0.8457,
            "mean_shortlist_size": 226.62,
            "pct_ambiguous": 62.20,
            "singleton_rate": 37.80,
            "n_cand": 350,
        },
        {
            "label": "Nominal (gamma=0.85)",
            "pac_enabled": False,
            "tv_gamma": 0.85,
            "pac_delta": None,
            "marginal_cov": 0.8986,
            "worst_stratum_final_cov": 0.8913,
            "min_cell_cov": 0.8514,
            "mean_shortlist_size": 227.89,
            "pct_ambiguous": 62.60,
            "singleton_rate": 37.40,
            "n_cand": 350,
        },
        {
            "label": "Nominal (gamma=0.80)",
            "pac_enabled": False,
            "tv_gamma": 0.80,
            "pac_delta": None,
            "marginal_cov": 0.8988,
            "worst_stratum_final_cov": 0.8932,
            "min_cell_cov": 0.8514,
            "mean_shortlist_size": 228.28,
            "pct_ambiguous": 62.72,
            "singleton_rate": 37.28,
            "n_cand": 350,
        },
        {
            "label": "Nominal (gamma=0.75)",
            "pac_enabled": False,
            "tv_gamma": 0.75,
            "pac_delta": None,
            "marginal_cov": 0.8993,
            "worst_stratum_final_cov": 0.8947,
            "min_cell_cov": 0.8514,
            "mean_shortlist_size": 228.89,
            "pct_ambiguous": 62.90,
            "singleton_rate": 37.10,
            "n_cand": 350,
        },
        {
            "label": "PAC (delta=0.1, gamma=0.80)",
            "pac_enabled": True,
            "tv_gamma": 0.80,
            "pac_delta": 0.1,
            "marginal_cov": 0.9302,
            "worst_stratum_final_cov": 0.9245,
            "min_cell_cov": 0.8943,
            "mean_shortlist_size": 261.81,
            "pct_ambiguous": 73.18,
            "singleton_rate": 26.82,
            "n_cand": 350,
        },
        {
            "label": "PAC (delta=0.05, gamma=0.80)",
            "pac_enabled": True,
            "tv_gamma": 0.80,
            "pac_delta": 0.05,
            "marginal_cov": 0.9344,
            "worst_stratum_final_cov": 0.9285,
            "min_cell_cov": 0.8971,
            "mean_shortlist_size": 266.44,
            "pct_ambiguous": 74.60,
            "singleton_rate": 25.40,
            "n_cand": 350,
        },
        {
            "label": "PAC (delta=0.012, gamma=0.80)",
            "pac_enabled": True,
            "tv_gamma": 0.80,
            "pac_delta": 0.012,
            "marginal_cov": 0.9458,
            "worst_stratum_final_cov": 0.9448,
            "min_cell_cov": 0.9171,
            "mean_shortlist_size": 277.88,
            "pct_ambiguous": 78.17,
            "singleton_rate": 21.83,
            "n_cand": 350,
        },
    ]

    cross_disease_pareto = _compute_pareto_cross_disease_mean(t2d_pareto, ad_pareto)

    return {
        "schema_version": "camera_ready_bundle_v1",
        "provenance": {
            "phase1_commit": "main@e73824e",
            "phase1_pr": "#72",
            "phase2_commit": "main@8aaa17f",
            "phase2_pr": "#73",
            "phase3_commit": "main@3e1d0f2",
            "phase3_prs": "#74-#76",
            "locked_config": "cefw_act/configs/canonical_locked.yaml",
            "jepa_baseline_epochs": 35,
            "go_cbed_baseline_epochs": 30,
            "world_model_epochs": 30,
            "loto_t_nn_min": 1.0,
            "conformal_alpha": 0.10,
            "blind_ibd_hyperparameter_edits": 0,
            "n_seeds": 15,
            "n_rounds": 6,
            "hardware": "Kaggle Dual-T4 (2x NVIDIA T4)",
        },
        "runs": {
            "t2d_capped": {
                "run_id": "t2d_capped",
                "disease": "T2D",
                "regime": "Capped",
                "phase": "Phase 1 locked",
                "commit": "main@e73824e",
                "causal_caps_disabled": False,
                "elapsed_sec": 1291.34,
                "cefw_standalone_elapsed_sec": 1081.57,
                "base_val_auroc": 0.7400,
                "base_val_auroc_std": None,
                "round0_j50_mean": 0.7711,
                "round0_j50_std": 0.0617,
                "wm": {
                    "delta_rmse": 0.0674,
                    "delta_true_std": 0.1624,
                    "delta_nrmse": 0.4176,
                    "ens_r10": 0.9222,
                    "jepa_r10": 0.6413,
                    "delta_r10": 0.2809,
                    "r10_wtl": "15/0/0",
                },
                "u0_ece": {
                    "raw_3c": 0.0421,
                    "cal_3c": 0.0356,
                    "raw_nn": 0.0357,
                    "cal_nn": 0.0367,
                    "loto_t_nn": None,
                },
                "min_cell_cov": 0.9713,
                "per_seed_min_cov": 0.9543,
                "group_coverages": {
                    "CSA_depleted_high_deg": 0.9836,
                    "CSA_depleted_low_deg": 0.9713,
                    "CSA_covered_high_deg": 0.9897,
                    "CSA_covered_low_deg": 0.9771,
                },
                "paired_cefw_vs_entropy": {
                    "mean_diff": 0.0469,
                    "t_p": 9.21e-5,
                    "wilcoxon_p": 0.00189,
                    "wins": 12,
                    "ties": 1,
                    "losses": 2,
                    "wtl": "12W/1T/2L",
                },
                "policies": {
                    "random": {
                        "aussc_mean": 0.7716,
                        "aussc_std": 0.0496,
                        "final_j50_mean": 0.7703,
                        "final_j50_std": 0.0501,
                        "t50w": 2.87,
                        "sl_size": 287.22,
                        "rounds_mean": [0.7711, 0.7752, 0.7791, 0.7682, 0.7658, 0.7703],
                        "rounds_std": [0.0639, 0.0626, 0.0586, 0.0508, 0.0463, 0.0518],
                    },
                    "entropy": {
                        "aussc_mean": 0.7515,
                        "aussc_std": 0.0498,
                        "final_j50_mean": 0.7158,
                        "final_j50_std": 0.0510,
                        "t50w": 5.60,
                        "sl_size": 292.22,
                        "rounds_mean": [0.7711, 0.7856, 0.7688, 0.7382, 0.7296, 0.7158],
                        "rounds_std": [0.0639, 0.0617, 0.0614, 0.0616, 0.0528, 0.0528],
                    },
                    "bald": {
                        "aussc_mean": 0.7616,
                        "aussc_std": 0.0579,
                        "final_j50_mean": 0.7542,
                        "final_j50_std": 0.0581,
                        "t50w": 2.80,
                        "sl_size": 287.35,
                        "rounds_mean": [0.7711, 0.7669, 0.7608, 0.7585, 0.7584, 0.7542],
                        "rounds_std": [0.0639, 0.0634, 0.0662, 0.0622, 0.0605, 0.0602],
                    },
                    "go_cbed": {
                        "aussc_mean": 0.7677,
                        "aussc_std": 0.0579,
                        "final_j50_mean": 0.7662,
                        "final_j50_std": 0.0514,
                        "t50w": 0.73,
                        "sl_size": 284.97,
                        "rounds_mean": [0.7711, 0.7690, 0.7690, 0.7667, 0.7643, 0.7662],
                        "rounds_std": [0.0639, 0.0639, 0.0639, 0.0613, 0.0563, 0.0532],
                    },
                    "jepa": {
                        "aussc_mean": 0.7583,
                        "aussc_std": 0.0581,
                        "final_j50_mean": 0.7484,
                        "final_j50_std": 0.0622,
                        "t50w": 4.00,
                        "sl_size": 290.51,
                        "rounds_mean": [0.7711, 0.7587, 0.7608, 0.7565, 0.7541, 0.7484],
                        "rounds_std": [0.0639, 0.0639, 0.0651, 0.0620, 0.0568, 0.0644],
                    },
                    "cefw_canonical": {
                        "aussc_mean": 0.7984,
                        "aussc_std": 0.0497,
                        "final_j50_mean": 0.8250,
                        "final_j50_std": 0.0662,
                        "t50w": 3.40,
                        "sl_size": 294.83,
                        "rounds_mean": [0.7711, 0.8005, 0.8062, 0.7959, 0.7919, 0.8250],
                        "rounds_std": [0.0639, 0.0598, 0.0470, 0.0552, 0.0593, 0.0685],
                    },
                },
            },
            "t2d_uncapped": {
                "run_id": "t2d_uncapped",
                "disease": "T2D",
                "regime": "Uncapped",
                "phase": "Phase 1 locked",
                "commit": "main@e73824e",
                "causal_caps_disabled": True,
                "elapsed_sec": 1235.52,
                "cefw_standalone_elapsed_sec": 1044.19,
                "base_val_auroc": 0.7219,
                "base_val_auroc_std": None,
                "round0_j50_mean": 0.7899,
                "round0_j50_std": 0.0591,
                "wm": {
                    "delta_rmse": 0.0966,
                    "delta_true_std": 0.1542,
                    "delta_nrmse": 0.6331,
                    "ens_r10": 0.9126,
                    "jepa_r10": 0.6438,
                    "delta_r10": 0.2688,
                    "r10_wtl": "15/0/0",
                },
                "u0_ece": {
                    "raw_3c": 0.0366,
                    "cal_3c": 0.0356,
                    "raw_nn": 0.0372,
                    "cal_nn": 0.0397,
                    "loto_t_nn": None,
                },
                "min_cell_cov": 0.9676,
                "per_seed_min_cov": None,
                "group_coverages": {},
                "paired_cefw_vs_entropy": {
                    "mean_diff": 0.0405,
                    "t_p": 4.09e-4,
                    "wilcoxon_p": 0.000854,
                    "wins": 14,
                    "ties": 0,
                    "losses": 1,
                    "wtl": "14W/0T/1L",
                },
                "policies": {
                    "random": {
                        "aussc_mean": 0.7875,
                        "aussc_std": 0.0588,
                        "final_j50_mean": 0.7917,
                        "final_j50_std": 0.0547,
                        "t50w": 3.07,
                        "sl_size": 292.87,
                        "rounds_mean": [0.7899, 0.7859, 0.7839, 0.7837, 0.7897, 0.7917],
                        "rounds_std": [0.0612, 0.0643, 0.0670, 0.0649, 0.0583, 0.0566],
                    },
                    "entropy": {
                        "aussc_mean": 0.8033,
                        "aussc_std": 0.0581,
                        "final_j50_mean": 0.8226,
                        "final_j50_std": 0.0610,
                        "t50w": 5.27,
                        "sl_size": 294.77,
                        "rounds_mean": [0.7899, 0.7879, 0.7991, 0.8092, 0.8113, 0.8226],
                        "rounds_std": [0.0612, 0.0641, 0.0703, 0.0593, 0.0591, 0.0631],
                    },
                    "bald": {
                        "aussc_mean": 0.7931,
                        "aussc_std": 0.0574,
                        "final_j50_mean": 0.7898,
                        "final_j50_std": 0.0586,
                        "t50w": 2.73,
                        "sl_size": 294.79,
                        "rounds_mean": [0.7899, 0.7986, 0.8007, 0.7922, 0.7874, 0.7898],
                        "rounds_std": [0.0612, 0.0644, 0.0634, 0.0643, 0.0558, 0.0606],
                    },
                    "go_cbed": {
                        "aussc_mean": 0.7877,
                        "aussc_std": 0.0579,
                        "final_j50_mean": 0.7878,
                        "final_j50_std": 0.0599,
                        "t50w": 0.53,
                        "sl_size": 292.81,
                        "rounds_mean": [0.7899, 0.7876, 0.7855, 0.7877, 0.7877, 0.7878],
                        "rounds_std": [0.0612, 0.0594, 0.0588, 0.0607, 0.0607, 0.0620],
                    },
                    "jepa": {
                        "aussc_mean": 0.7937,
                        "aussc_std": 0.0551,
                        "final_j50_mean": 0.8000,
                        "final_j50_std": 0.0507,
                        "t50w": 3.87,
                        "sl_size": 294.45,
                        "rounds_mean": [0.7899, 0.7941, 0.7941, 0.7879, 0.7961, 0.8000],
                        "rounds_std": [0.0612, 0.0597, 0.0612, 0.0644, 0.0590, 0.0525],
                    },
                    "cefw_canonical": {
                        "aussc_mean": 0.8438,
                        "aussc_std": 0.0548,
                        "final_j50_mean": 0.9059,
                        "final_j50_std": 0.0652,
                        "t50w": 4.20,
                        "sl_size": 295.81,
                        "rounds_mean": [0.7899, 0.8026, 0.8312, 0.8560, 0.8774, 0.9059],
                        "rounds_std": [0.0612, 0.0593, 0.0603, 0.0603, 0.0682, 0.0675],
                    },
                },
            },
            "ad_capped": {
                "run_id": "ad_capped",
                "disease": "AD-NS",
                "regime": "Capped",
                "phase": "Phase 1 locked",
                "commit": "main@e73824e",
                "causal_caps_disabled": False,
                "elapsed_sec": 995.13,
                "cefw_standalone_elapsed_sec": 836.33,
                "base_val_auroc": 0.6603,
                "base_val_auroc_std": None,
                "round0_j50_mean": 0.9414,
                "round0_j50_std": 0.0404,
                "wm": {
                    "delta_rmse": 0.0414,
                    "delta_true_std": 0.0755,
                    "delta_nrmse": 0.5171,
                    "ens_r10": 0.9932,
                    "jepa_r10": 0.8558,
                    "delta_r10": 0.1374,
                    "r10_wtl": "15/0/0",
                },
                "u0_ece": {
                    "raw_3c": 0.0683,
                    "cal_3c": 0.0668,
                    "raw_nn": 0.0673,
                    "cal_nn": 0.0678,
                    "loto_t_nn": None,
                },
                "min_cell_cov": 0.9448,
                "per_seed_min_cov": 0.9171,
                "group_coverages": {
                    "cov_high_deg": 0.9448,
                    "cov_low_deg": 0.9529,
                },
                "paired_cefw_vs_entropy": {
                    "mean_diff": 0.0167,
                    "t_p": 0.00596,
                    "wilcoxon_p": 0.00664,
                    "wins": 10,
                    "ties": 4,
                    "losses": 1,
                    "wtl": "10W/4T/1L",
                },
                "policies": {
                    "random": {
                        "aussc_mean": 0.9534,
                        "aussc_std": 0.0345,
                        "final_j50_mean": 0.9639,
                        "final_j50_std": 0.0325,
                        "t50w": 1.87,
                        "sl_size": 279.28,
                        "rounds_mean": [0.9414, 0.9438, 0.9538, 0.9564, 0.9614, 0.9639],
                        "rounds_std": [0.0418, 0.0394, 0.0358, 0.0378, 0.0353, 0.0337],
                    },
                    "entropy": {
                        "aussc_mean": 0.9701,
                        "aussc_std": 0.0266,
                        "final_j50_mean": 0.9948,
                        "final_j50_std": 0.0133,
                        "t50w": 3.60,
                        "sl_size": 279.87,
                        "rounds_mean": [0.9414, 0.9516, 0.9663, 0.9793, 0.9870, 0.9948],
                        "rounds_std": [0.0418, 0.0456, 0.0286, 0.0287, 0.0239, 0.0138],
                    },
                    "bald": {
                        "aussc_mean": 0.9647,
                        "aussc_std": 0.0245,
                        "final_j50_mean": 0.9818,
                        "final_j50_std": 0.0240,
                        "t50w": 2.87,
                        "sl_size": 279.09,
                        "rounds_mean": [0.9414, 0.9537, 0.9662, 0.9714, 0.9740, 0.9818],
                        "rounds_std": [0.0418, 0.0349, 0.0247, 0.0230, 0.0240, 0.0248],
                    },
                    "go_cbed": {
                        "aussc_mean": 0.9526,
                        "aussc_std": 0.0347,
                        "final_j50_mean": 0.9614,
                        "final_j50_std": 0.0341,
                        "t50w": 2.27,
                        "sl_size": 278.23,
                        "rounds_mean": [0.9414, 0.9462, 0.9511, 0.9564, 0.9590, 0.9614],
                        "rounds_std": [0.0418, 0.0370, 0.0332, 0.0375, 0.0391, 0.0353],
                    },
                    "jepa": {
                        "aussc_mean": 0.9508,
                        "aussc_std": 0.0334,
                        "final_j50_mean": 0.9586,
                        "final_j50_std": 0.0261,
                        "t50w": 1.60,
                        "sl_size": 279.70,
                        "rounds_mean": [0.9414, 0.9463, 0.9513, 0.9513, 0.9562, 0.9586],
                        "rounds_std": [0.0418, 0.0392, 0.0386, 0.0386, 0.0317, 0.0270],
                    },
                    "cefw_canonical": {
                        "aussc_mean": 0.9868,
                        "aussc_std": 0.0093,
                        "final_j50_mean": 1.0000,
                        "final_j50_std": 0.0000,
                        "t50w": 2.87,
                        "sl_size": 277.88,
                        "rounds_mean": [0.9414, 0.9818, 0.9974, 1.0000, 1.0000, 1.0000],
                        "rounds_std": [0.0418, 0.0248, 0.0101, 0.0000, 0.0000, 0.0000],
                    },
                },
            },
            "ad_uncapped": {
                "run_id": "ad_uncapped",
                "disease": "AD-NS",
                "regime": "Uncapped",
                "phase": "Phase 1 locked",
                "commit": "main@e73824e",
                "causal_caps_disabled": True,
                "elapsed_sec": 976.38,
                "cefw_standalone_elapsed_sec": 826.29,
                "base_val_auroc": 0.6591,
                "base_val_auroc_std": None,
                "round0_j50_mean": 0.9190,
                "round0_j50_std": 0.0390,
                "wm": {
                    "delta_rmse": 0.0445,
                    "delta_true_std": 0.0837,
                    "delta_nrmse": 0.5077,
                    "ens_r10": 0.9927,
                    "jepa_r10": 0.8558,
                    "delta_r10": 0.1369,
                    "r10_wtl": "15/0/0",
                },
                "u0_ece": {
                    "raw_3c": 0.0660,
                    "cal_3c": 0.0644,
                    "raw_nn": 0.0708,
                    "cal_nn": 0.0711,
                    "loto_t_nn": None,
                },
                "min_cell_cov": 0.9459,
                "per_seed_min_cov": None,
                "group_coverages": {},
                "paired_cefw_vs_entropy": {
                    "mean_diff": 0.0243,
                    "t_p": 0.00259,
                    "wilcoxon_p": 0.00177,
                    "wins": 14,
                    "ties": 0,
                    "losses": 1,
                    "wtl": "14W/0T/1L",
                },
                "policies": {
                    "random": {
                        "aussc_mean": 0.9309,
                        "aussc_std": 0.0354,
                        "final_j50_mean": 0.9437,
                        "final_j50_std": 0.0353,
                        "t50w": 1.87,
                        "sl_size": 281.42,
                        "rounds_mean": [0.9190, 0.9214, 0.9313, 0.9313, 0.9387, 0.9437],
                        "rounds_std": [0.0404, 0.0394, 0.0398, 0.0398, 0.0365, 0.0366],
                    },
                    "entropy": {
                        "aussc_mean": 0.9561,
                        "aussc_std": 0.0285,
                        "final_j50_mean": 0.9872,
                        "final_j50_std": 0.0299,
                        "t50w": 3.67,
                        "sl_size": 279.71,
                        "rounds_mean": [0.9190, 0.9337, 0.9561, 0.9638, 0.9769, 0.9872],
                        "rounds_std": [0.0404, 0.0371, 0.0281, 0.0304, 0.0347, 0.0310],
                    },
                    "bald": {
                        "aussc_mean": 0.9488,
                        "aussc_std": 0.0260,
                        "final_j50_mean": 0.9792,
                        "final_j50_std": 0.0240,
                        "t50w": 2.73,
                        "sl_size": 280.63,
                        "rounds_mean": [0.9190, 0.9259, 0.9408, 0.9588, 0.9690, 0.9792],
                        "rounds_std": [0.0404, 0.0261, 0.0239, 0.0336, 0.0328, 0.0248],
                    },
                    "go_cbed": {
                        "aussc_mean": 0.9387,
                        "aussc_std": 0.0291,
                        "final_j50_mean": 0.9611,
                        "final_j50_std": 0.0243,
                        "t50w": 2.20,
                        "sl_size": 278.82,
                        "rounds_mean": [0.9190, 0.9238, 0.9360, 0.9462, 0.9462, 0.9611],
                        "rounds_std": [0.0404, 0.0364, 0.0330, 0.0364, 0.0364, 0.0252],
                    },
                    "jepa": {
                        "aussc_mean": 0.9335,
                        "aussc_std": 0.0361,
                        "final_j50_mean": 0.9563,
                        "final_j50_std": 0.0337,
                        "t50w": 1.80,
                        "sl_size": 280.55,
                        "rounds_mean": [0.9190, 0.9215, 0.9265, 0.9363, 0.9412, 0.9563],
                        "rounds_std": [0.0404, 0.0418, 0.0440, 0.0409, 0.0366, 0.0348],
                    },
                    "cefw_canonical": {
                        "aussc_mean": 0.9804,
                        "aussc_std": 0.0141,
                        "final_j50_mean": 0.9974,
                        "final_j50_std": 0.0098,
                        "t50w": 3.20,
                        "sl_size": 279.08,
                        "rounds_mean": [0.9190, 0.9766, 0.9948, 0.9974, 0.9974, 0.9974],
                        "rounds_std": [0.0404, 0.0246, 0.0138, 0.0101, 0.0101, 0.0101],
                    },
                },
            },
            "ibd_capped": {
                "run_id": "ibd_capped",
                "disease": "Blind IBD",
                "regime": "Capped",
                "phase": "Phase 3 Blind Single-Shot",
                "commit": "main@3e1d0f2",
                "causal_caps_disabled": False,
                "elapsed_sec": 924.38,
                "cefw_standalone_elapsed_sec": 765.94,
                "base_val_auroc": 0.7012,
                "base_val_auroc_std": 0.0383,
                "round0_j50_mean": 0.8735,
                "round0_j50_std": 0.0404,
                "wm": {
                    "delta_rmse": 0.0543,
                    "delta_true_std": 0.1052,
                    "delta_nrmse": 0.5132,
                    "ens_r10": 0.9692,
                    "jepa_r10": 0.7636,
                    "delta_r10": 0.2057,
                    "r10_wtl": "15/0/0",
                },
                "u0_ece": {
                    "raw_3c": 0.1008,
                    "cal_3c": 0.1029,
                    "raw_nn": 0.0936,
                    "cal_nn": 0.0950,
                    "loto_t_nn": 1.0469,
                },
                "min_cell_cov": 0.9209,
                "per_seed_min_cov": None,
                "group_coverages": {
                    "ibd_cov_high_deg": 0.9209,
                    "ibd_cov_low_deg": 0.9328,
                },
                "paired_cefw_vs_entropy": {
                    "mean_diff": 0.0366,
                    "t_p": 7.39e-4,
                    "wilcoxon_p": 0.00147,
                    "wins": 13,
                    "ties": 2,
                    "losses": 0,
                    "wtl": "13W/2T/0L",
                },
                "per_seed_cefw_minus_entropy": [
                    {"seed": 1, "diff": 0.0382},
                    {"seed": 2, "diff": 0.0547},
                    {"seed": 3, "diff": 0.0748},
                    {"seed": 5, "diff": 0.0622},
                    {"seed": 7, "diff": 0.0},
                    {"seed": 11, "diff": 0.0121},
                    {"seed": 13, "diff": 0.0133},
                    {"seed": 17, "diff": 0.0489},
                    {"seed": 19, "diff": 0.0535},
                    {"seed": 23, "diff": 0.0109},
                    {"seed": 29, "diff": 0.0},
                    {"seed": 42, "diff": 0.1106},
                    {"seed": 99, "diff": 0.0118},
                    {"seed": 123, "diff": 0.0571},
                    {"seed": 2026, "diff": 0.0002},
                ],
                "policies": {
                    "random": {
                        "aussc_mean": 0.8802,
                        "aussc_std": 0.0373,
                        "final_j50_mean": 0.8876,
                        "final_j50_std": 0.0395,
                        "t50w": 3.80,
                        "sl_size": 274.57,
                        "rounds_mean": [0.8735, 0.8761, 0.8783, 0.8804, 0.8851, 0.8876],
                        "rounds_std": [0.0418, 0.0461, 0.0434, 0.0364, 0.0371, 0.0409],
                    },
                    "entropy": {
                        "aussc_mean": 0.9028,
                        "aussc_std": 0.0356,
                        "final_j50_mean": 0.9437,
                        "final_j50_std": 0.0357,
                        "t50w": 5.27,
                        "sl_size": 273.76,
                        "rounds_mean": [0.8735, 0.8854, 0.8883, 0.9023, 0.9239, 0.9437],
                        "rounds_std": [0.0418, 0.0436, 0.0547, 0.0475, 0.0417, 0.0369],
                    },
                    "bald": {
                        "aussc_mean": 0.8977,
                        "aussc_std": 0.0364,
                        "final_j50_mean": 0.9214,
                        "final_j50_std": 0.0391,
                        "t50w": 6.53,
                        "sl_size": 273.30,
                        "rounds_mean": [0.8735, 0.8806, 0.8899, 0.9069, 0.9141, 0.9214],
                        "rounds_std": [0.0418, 0.0431, 0.0374, 0.0436, 0.0405, 0.0405],
                    },
                    "go_cbed": {
                        "aussc_mean": 0.8776,
                        "aussc_std": 0.0313,
                        "final_j50_mean": 0.8827,
                        "final_j50_std": 0.0344,
                        "t50w": 2.40,
                        "sl_size": 273.40,
                        "rounds_mean": [0.8735, 0.8758, 0.8779, 0.8778, 0.8781, 0.8827],
                        "rounds_std": [0.0418, 0.0395, 0.0311, 0.0284, 0.0371, 0.0356],
                    },
                    "jepa": {
                        "aussc_mean": 0.8819,
                        "aussc_std": 0.0414,
                        "final_j50_mean": 0.8928,
                        "final_j50_std": 0.0493,
                        "t50w": 2.13,
                        "sl_size": 273.80,
                        "rounds_mean": [0.8735, 0.8805, 0.8783, 0.8831, 0.8831, 0.8928],
                        "rounds_std": [0.0418, 0.0406, 0.0432, 0.0444, 0.0444, 0.0510],
                    },
                    "cefw_canonical": {
                        "aussc_mean": 0.9394,
                        "aussc_std": 0.0283,
                        "final_j50_mean": 0.9819,
                        "final_j50_std": 0.0277,
                        "t50w": 5.47,
                        "sl_size": 273.21,
                        "rounds_mean": [0.8735, 0.9043, 0.9463, 0.9613, 0.9691, 0.9819],
                        "rounds_std": [0.0418, 0.0386, 0.0395, 0.0325, 0.0359, 0.0287],
                    },
                },
            },
            "ibd_uncapped": {
                "run_id": "ibd_uncapped",
                "disease": "Blind IBD",
                "regime": "Uncapped",
                "phase": "Phase 3 Blind Single-Shot",
                "commit": "main@3e1d0f2",
                "causal_caps_disabled": True,
                "elapsed_sec": 919.19,
                "cefw_standalone_elapsed_sec": 767.81,
                "base_val_auroc": 0.6992,
                "base_val_auroc_std": 0.0398,
                "round0_j50_mean": 0.8388,
                "round0_j50_std": 0.0702,
                "wm": {
                    "delta_rmse": 0.0525,
                    "delta_true_std": 0.1081,
                    "delta_nrmse": 0.4951,
                    "ens_r10": 0.9703,
                    "jepa_r10": 0.7636,
                    "delta_r10": 0.2067,
                    "r10_wtl": "15/0/0",
                },
                "u0_ece": {
                    "raw_3c": 0.0975,
                    "cal_3c": 0.1031,
                    "raw_nn": 0.0977,
                    "cal_nn": 0.0999,
                    "loto_t_nn": None,
                },
                "min_cell_cov": 0.9303,
                "per_seed_min_cov": None,
                "group_coverages": {
                    "ibd_cov_high_deg": 0.9303,
                    "ibd_cov_low_deg": 0.9364,
                },
                "paired_cefw_vs_entropy": {
                    "mean_diff": 0.0313,
                    "t_p": 0.00135,
                    "wilcoxon_p": 0.000854,
                    "wins": 12,
                    "ties": 0,
                    "losses": 3,
                    "wtl": "12W/0T/3L",
                },
                "per_seed_cefw_minus_entropy": [
                    {"seed": 1, "diff": -0.0171},
                    {"seed": 2, "diff": 0.0439},
                    {"seed": 3, "diff": 0.0196},
                    {"seed": 5, "diff": 0.024},
                    {"seed": 7, "diff": 0.0242},
                    {"seed": 11, "diff": -0.0125},
                    {"seed": 13, "diff": 0.0387},
                    {"seed": 17, "diff": 0.0246},
                    {"seed": 19, "diff": -0.0119},
                    {"seed": 23, "diff": 0.07},
                    {"seed": 29, "diff": 0.0303},
                    {"seed": 42, "diff": 0.0457},
                    {"seed": 99, "diff": 0.0949},
                    {"seed": 123, "diff": 0.0498},
                    {"seed": 2026, "diff": 0.0447},
                ],
                "policies": {
                    "random": {
                        "aussc_mean": 0.8524,
                        "aussc_std": 0.0590,
                        "final_j50_mean": 0.8673,
                        "final_j50_std": 0.0540,
                        "t50w": 4.40,
                        "sl_size": 276.28,
                        "rounds_mean": [0.8388, 0.8407, 0.8514, 0.8559, 0.8606, 0.8673],
                        "rounds_std": [0.0727, 0.0691, 0.0603, 0.0575, 0.0599, 0.0559],
                    },
                    "entropy": {
                        "aussc_mean": 0.8735,
                        "aussc_std": 0.0649,
                        "final_j50_mean": 0.9081,
                        "final_j50_std": 0.0626,
                        "t50w": 5.67,
                        "sl_size": 277.03,
                        "rounds_mean": [0.8388, 0.8552, 0.8700, 0.8823, 0.8868, 0.9081],
                        "rounds_std": [0.0727, 0.0799, 0.0618, 0.0715, 0.0692, 0.0648],
                    },
                    "bald": {
                        "aussc_mean": 0.8673,
                        "aussc_std": 0.0604,
                        "final_j50_mean": 0.8912,
                        "final_j50_std": 0.0617,
                        "t50w": 5.73,
                        "sl_size": 276.89,
                        "rounds_mean": [0.8388, 0.8495, 0.8652, 0.8771, 0.8818, 0.8912],
                        "rounds_std": [0.0727, 0.0652, 0.0607, 0.0639, 0.0646, 0.0638],
                    },
                    "go_cbed": {
                        "aussc_mean": 0.8522,
                        "aussc_std": 0.0608,
                        "final_j50_mean": 0.8632,
                        "final_j50_std": 0.0613,
                        "t50w": 2.67,
                        "sl_size": 275.70,
                        "rounds_mean": [0.8388, 0.8429, 0.8539, 0.8561, 0.8586, 0.8632],
                        "rounds_std": [0.0727, 0.0675, 0.0624, 0.0604, 0.0641, 0.0634],
                    },
                    "jepa": {
                        "aussc_mean": 0.8520,
                        "aussc_std": 0.0645,
                        "final_j50_mean": 0.8587,
                        "final_j50_std": 0.0638,
                        "t50w": 2.47,
                        "sl_size": 278.29,
                        "rounds_mean": [0.8388, 0.8476, 0.8521, 0.8565, 0.8584, 0.8587],
                        "rounds_std": [0.0727, 0.0706, 0.0700, 0.0675, 0.0616, 0.0661],
                    },
                    "cefw_canonical": {
                        "aussc_mean": 0.9048,
                        "aussc_std": 0.0561,
                        "final_j50_mean": 0.9492,
                        "final_j50_std": 0.0467,
                        "t50w": 7.20,
                        "sl_size": 277.02,
                        "rounds_mean": [0.8388, 0.8826, 0.9012, 0.9199, 0.9370, 0.9492],
                        "rounds_std": [0.0727, 0.0758, 0.0699, 0.0588, 0.0554, 0.0484],
                    },
                },
            },
        },
        "phase2_pareto": {
            "max_replay_err": 0.0,
            "seeds": 15,
            "rounds": 5,
            "alpha": 0.10,
            "recommended_operating_points": {
                "tight_nominal": "Nominal (gamma=0.80)",
                "conservative_pac": "PAC (delta=0.012, gamma=0.80)",
            },
            "t2d": t2d_pareto,
            "ad": ad_pareto,
            "cross_disease_mean": cross_disease_pareto,
        },
        "witness_case_studies": {
            "t2d": {
                "disease": "T2D",
                "total_events": 51,
                "unique_genes": 39,
                "recurrent_genes": ["PDE1C", "ABO", "LPL", "VIPR2"],
                "recurrent_freq": "2/15 seeds",
                "notable_flips": [],
            },
            "ad": {
                "disease": "AD-NS",
                "total_events": 43,
                "unique_genes": 30,
                "recurrent_genes": ["WNT10B", "NDUFA12", "TUFM"],
                "recurrent_freq": "3/15 seeds",
                "notable_flips": [
                    {
                        "gene": "BACE2",
                        "rank_before": 114,
                        "rank_after": 44,
                        "delta_score": 0.6069,
                        "acquired_tissue": "QTD000434_ROSMAP_DLPFC",
                    }
                ],
            },
            "ibd": {
                "disease": "Blind IBD",
                "total_events": 82,
                "unique_genes": 53,
                "recurrent_genes": [
                    {"gene": "CNR1", "freq": "4/15 seeds", "tissue": "QTD000834_IBDverse_Naive_B"},
                    {"gene": "CCL3L3", "freq": "3/15 seeds", "tissue": "QTD000826_IBDverse_CD8_TRM_TRGC2"},
                    {"gene": "PLD1", "freq": "2/15 seeds", "tissue": "IBDverse/immune"},
                    {"gene": "BST1", "freq": "2/15 seeds", "tissue": "IBDverse/immune"},
                    {"gene": "IFNLR1", "freq": "2/15 seeds", "tissue": "IBDverse/immune"},
                    {"gene": "EPHA1", "freq": "2/15 seeds", "tissue": "IBDverse/immune"},
                ],
                "notable_flips": [
                    {
                        "gene": "WFS1",
                        "rank_before": 80,
                        "rank_after": 33,
                        "delta_score": 0.8259,
                        "acquired_tissue": "QTD000021_BLUEPRINT_monocyte",
                    },
                    {
                        "gene": "MYH11",
                        "rank_before": 49,
                        "rank_after": 108,
                        "delta_score": -0.7413,
                        "acquired_tissue": "QTD000836_IBDverse_Plasma_B_CD38int",
                    },
                    {
                        "gene": "PRKCA",
                        "rank_before": 17,
                        "rank_after": 44,
                        "delta_score": -0.6550,
                        "acquired_tissue": "QTD000826_IBDverse_CD8_TRM_TRGC2",
                    },
                ],
            },
        },
        "ibd_overlay_manifest": {
            "disease_id": "MONDO_0005265",
            "study_id": "QTS000045",
            "pmid": "42236949",
            "temporal_split_mode": "ot_2609_ftp",
            "ot_2612_data_version": "26.12",
            "ot_total_genes": 8742,
            "ot_clinical_2612": 270,
            "ot_chembl_2612": 270,
            "ot_gwas_cs_2612": 2254,
            "ot_new_2612": 3101,
            "eqtl_total_edges": 88843,
            "eqtl_unique_genes": 12635,
            "g0_tissue_count": 4,
            "g0_edge_count": 40611,
            "g0_tissues": ["GTEx colon_sigmoid", "GTEx colon_transverse", "GTEx small_intestine", "GTEx blood"],
            "u0_tissue_count": 10,
            "u0_edge_count": 48232,
            "u0_tissues_description": "8 IBDverse QTS000045 single-cell types + BLUEPRINT monocyte + OneK1K CD14 Mono",
            "overlap_eqtl_ot_genes": 4353,
            "primekg_edges_removed": 825322,
            "primekg_ibd_nodes_stripped": 28,
            "primekg_2hop_drugs_stripped": 386,
            "ibd_disease_edges_remaining": 0,
        },
    }


def _compute_pareto_cross_disease_mean(
    t2d_rows: Sequence[Dict[str, Any]],
    ad_rows: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Compute cross-disease mean rows across matching Pareto operating points."""
    out: List[Dict[str, Any]] = []
    for r_t, r_a in zip(t2d_rows, ad_rows):
        out.append({
            "label": r_t["label"],
            "pac_enabled": bool(r_t["pac_enabled"]),
            "tv_gamma": float(r_t["tv_gamma"]),
            "pac_delta": r_t["pac_delta"],
            "marginal_cov": round(0.5 * (float(r_t["marginal_cov"]) + float(r_a["marginal_cov"])), 4),
            "worst_stratum_final_cov": round(
                0.5 * (float(r_t["worst_stratum_final_cov"]) + float(r_a["worst_stratum_final_cov"])), 4
            ),
            "min_cell_cov": round(0.5 * (float(r_t["min_cell_cov"]) + float(r_a["min_cell_cov"])), 4),
            "mean_shortlist_size": round(
                0.5 * (float(r_t["mean_shortlist_size"]) + float(r_a["mean_shortlist_size"])), 2
            ),
            "pct_ambiguous": round(0.5 * (float(r_t["pct_ambiguous"]) + float(r_a["pct_ambiguous"])), 2),
            "singleton_rate": round(0.5 * (float(r_t["singleton_rate"]) + float(r_a["singleton_rate"])), 2),
            "n_cand": int(r_t.get("n_cand", 350)),
        })
    return out


def _extract_run_from_kaggle_json(path: Path, template: Dict[str, Any]) -> Dict[str, Any]:
    """Re-aggregate a run dictionary from a raw Kaggle canonical JSON file on disk."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    run = copy.deepcopy(template)

    if "elapsed_sec" in raw:
        run["elapsed_sec"] = round(float(raw["elapsed_sec"]), 2)
    tb = raw.get("timing_breakdown") or (raw.get("summary") or {}).get("timing_breakdown") or {}
    if "cefw_standalone_elapsed_sec" in tb:
        run["cefw_standalone_elapsed_sec"] = round(float(tb["cefw_standalone_elapsed_sec"]), 2)
    if "causal_caps_disabled" in raw:
        run["causal_caps_disabled"] = bool(raw["causal_caps_disabled"])

    summary = raw.get("summary") or {}
    if "round0_jaccard50_mean" in summary:
        run["round0_j50_mean"] = round(float(summary["round0_jaccard50_mean"]), 4)
    if "round0_jaccard50_std" in summary:
        run["round0_j50_std"] = round(float(summary["round0_jaccard50_std"]), 4)

    wm_sum = summary.get("wm_audit_summary") or {}
    if wm_sum:
        for src_k, dst_k in (
            ("ens_delta_rmse", "delta_rmse"),
            ("ens_delta_true_std", "delta_true_std"),
            ("ens_delta_nrmse", "delta_nrmse"),
            ("ens_recall_at_10", "ens_r10"),
            ("jepa_recall_at_10", "jepa_r10"),
            ("delta_r10_vs_jepa", "delta_r10"),
        ):
            if src_k in wm_sum:
                run["wm"][dst_k] = round(float(wm_sum[src_k]), 4)

    paired = summary.get("paired_cefw_vs_entropy") or {}
    if paired:
        w = int(paired.get("wins", run["paired_cefw_vs_entropy"]["wins"]))
        t = int(paired.get("ties", run["paired_cefw_vs_entropy"]["ties"]))
        lo = int(paired.get("losses", run["paired_cefw_vs_entropy"]["losses"]))
        run["paired_cefw_vs_entropy"] = {
            "mean_diff": round(float(paired.get("mean_diff", run["paired_cefw_vs_entropy"]["mean_diff"])), 4),
            "t_p": float(paired.get("t_pvalue", run["paired_cefw_vs_entropy"]["t_p"])),
            "wilcoxon_p": float(paired.get("wilcoxon_pvalue", run["paired_cefw_vs_entropy"]["wilcoxon_p"])),
            "wins": w,
            "ties": t,
            "losses": lo,
            "wtl": f"{w}W/{t}T/{lo}L",
        }

    per_seed = raw.get("per_seed") or {}
    if isinstance(per_seed, dict) and per_seed:
        seed_items = sorted(per_seed.items(), key=lambda kv: int(kv[0]) if str(kv[0]).isdigit() else str(kv[0]))
        aurocs = [
            float(sr["base_val_auroc"])
            for _, sr in seed_items
            if isinstance(sr, dict) and "base_val_auroc" in sr
        ]
        if aurocs:
            run["base_val_auroc"] = round(float(np.mean(aurocs)), 4)
            if len(aurocs) > 1:
                run["base_val_auroc_std"] = round(float(np.std(aurocs)), 4)

        pol_summary = summary.get("policy_summary") or {}
        for pol in POLICY_ORDER:
            eps = [
                sr["policies"][pol]
                for _, sr in seed_items
                if isinstance(sr, dict) and isinstance(sr.get("policies"), dict) and pol in sr["policies"]
            ]
            if not eps:
                continue
            pol_dict = run["policies"][pol]
            if pol in pol_summary:
                ps = pol_summary[pol]
                pol_dict["aussc_mean"] = round(float(ps["aussc_jaccard50_mean"]), 4)
                pol_dict["aussc_std"] = round(float(ps["aussc_jaccard50_std"]), 4)
                pol_dict["final_j50_mean"] = round(float(ps["final_jaccard50_mean"]), 4)
                pol_dict["final_j50_std"] = round(float(ps["final_jaccard50_std"]), 4)
                pol_dict["t50w"] = round(float(ps["cum_top50_witnesses_mean"]), 2)
                pol_dict["sl_size"] = round(float(ps["mean_shortlist_size_mean"]), 2)
            # Extract per-round Jaccard@50 curves if present
            round_lists: List[List[float]] = []
            for ep in eps:
                rounds = ep.get("rounds") or []
                if rounds and "jaccard50" in rounds[0]:
                    j0 = float(ep.get("j50_0", run["round0_j50_mean"]))
                    if len(rounds) == 5:
                        round_lists.append([j0] + [float(r["jaccard50"]) for r in rounds])
                    elif len(rounds) == 6:
                        round_lists.append([float(r["jaccard50"]) for r in rounds])
            if round_lists and len({len(rl) for rl in round_lists}) == 1:
                arr = np.asarray(round_lists, dtype=np.float64)
                pol_dict["rounds_mean"] = [round(float(x), 4) for x in np.mean(arr, axis=0)]
                ddof = 1 if arr.shape[0] > 1 else 0
                pol_dict["rounds_std"] = [round(float(x), 4) for x in np.std(arr, axis=0, ddof=ddof)]

        # Extract per-seed CEFW - Entropy diffs if both policies exist
        diffs_list: List[Dict[str, Any]] = []
        for sk, sr in seed_items:
            pols = sr.get("policies") if isinstance(sr, dict) else None
            if isinstance(pols, dict) and "cefw_canonical" in pols and "entropy" in pols:
                diff_val = float(pols["cefw_canonical"]["aussc_jaccard50"]) - float(
                    pols["entropy"]["aussc_jaccard50"]
                )
                diffs_list.append({
                    "seed": int(sk) if str(sk).isdigit() else sk,
                    "diff": round(diff_val, 4),
                })
        if diffs_list and "per_seed_cefw_minus_entropy" in run:
            run["per_seed_cefw_minus_entropy"] = diffs_list

    return run


def _apply_pareto_json_override(payload: Dict[str, Any], pareto_path: Path) -> None:
    """Override Phase 2 Pareto payload from a raw Phase 2 replay JSON file."""
    raw = json.loads(pareto_path.read_text(encoding="utf-8"))
    p2 = payload["phase2_pareto"]
    if "max_replay_err" in raw:
        p2["max_replay_err"] = float(raw["max_replay_err"])
    pareto_block = raw.get("pareto") or {}
    if "t2d" in pareto_block:
        p2["t2d"] = pareto_block["t2d"]
    if "ad" in pareto_block:
        p2["ad"] = pareto_block["ad"]
    if "cross_disease_mean" in raw and raw["cross_disease_mean"]:
        p2["cross_disease_mean"] = raw["cross_disease_mean"]
    elif "t2d" in p2 and "ad" in p2:
        p2["cross_disease_mean"] = _compute_pareto_cross_disease_mean(p2["t2d"], p2["ad"])


def _format_p(p: float) -> str:
    if p < 1e-3:
        return f"{p:.2e}"
    return f"{p:.5f}"


def _format_p_short(p: float) -> str:
    if p < 1e-3:
        return f"{p:.5f}"
    return f"{p:.5f}"


def render_camera_ready_tables(payload: Dict[str, Any]) -> str:
    """Render reports/camera_ready_tables.md matching all Phase 4 requirements."""
    prov = payload["provenance"]
    runs = payload["runs"]
    pareto = payload["phase2_pareto"]
    witnesses = payload["witness_case_studies"]
    ibd_m = payload["ibd_overlay_manifest"]

    lines: List[str] = []
    lines.append("# CEFW Camera-Ready Scientific Closure — Verified Tables & Audit")
    lines.append("")
    lines.append("## 1. Provenance & Anti-Goodhart Lock")
    lines.append("")
    lines.append(
        "All benchmark metrics below are frozen under **Anti-Goodhart Scientific Closure** "
        "(zero iterative tuning on T2D/AD-NS, matched neural baseline epoch budgets, non-sharpening "
        "out-of-distribution LOTO bounds, and single-shot blind external validation on IBD with **zero** "
        "hyperparameter edits):"
    )
    lines.append("")
    lines.append(f"- **Phase 1 (Anti-Goodhart Lock & Capped/Uncapped Dual-T4 Closure)**: `{prov['phase1_commit']}` (PR {prov['phase1_pr']})")
    lines.append(f"- **Phase 2 (Read-Only Conformal Pareto Replay & Witness Audit)**: `{prov['phase2_commit']}` (PR {prov['phase2_pr']})")
    lines.append(f"- **Phase 3 (Single-Shot Blind External Validation on IBD)**: `{prov['phase3_commit']}` (PRs {prov['phase3_prs']})")
    lines.append(
        f"- **Matched Baseline Budgets**: `jepa_baseline.epochs={prov['jepa_baseline_epochs']}`, "
        f"`go_cbed_baseline.epochs={prov['go_cbed_baseline_epochs']}`, "
        f"`world_model.epochs={prov['world_model_epochs']}`"
    )
    lines.append(
        f"- **Non-Sharpening LOTO & Conformal Lock**: `loto_t_nn_min={prov['loto_t_nn_min']}`, "
        f"`conformal.alpha={prov['conformal_alpha']:.2f}` (`{prov['locked_config']}`)"
    )
    lines.append(
        f"- **Blind External Generalization**: **0 hyperparameter edits** on IBD "
        f"(`{ibd_m['disease_id']}` + IBDverse `{ibd_m['study_id']}`, PMID `{ibd_m['pmid']}`, "
        f"temporal split `{ibd_m['temporal_split_mode']}` -> OT `{ibd_m['ot_2612_data_version']}`, "
        f"`{ibd_m['primekg_edges_removed']:,}` PrimeKG IBD edges stripped across "
        f"`{ibd_m['primekg_ibd_nodes_stripped']}` IBD nodes and `{ibd_m['primekg_2hop_drugs_stripped']}` 2-hop drugs; "
        f"`ibd_disease_edges = {ibd_m['ibd_disease_edges_remaining']}`)."
    )
    lines.append("")

    # Table 1
    lines.append("## 2. Table 1 — Cross-Disease 6-Policy Acquisition Benchmark (15-Seed Dual-T4, Capped & Uncapped)")
    lines.append("")
    lines.append(
        "| Disease & Regime | Base AUROC | Round-0 J@50 | Random | Entropy | BALD | GO-CBED | EMA-JEPA | "
        "**CEFW AUSSC** | **CEFW Final J@50** | **Paired CEFW − Entropy** (Mean, Wilcoxon *p*, W/T/L) | "
        "t50W | SL Size | Min Cell Cov | Standalone / Full Runtime |"
    )
    lines.append(
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    )

    run_order = [
        ("t2d_capped", "**T2D** (Capped)"),
        ("t2d_uncapped", "**T2D** (Uncapped)"),
        ("ad_capped", "**AD-NS** (Capped)"),
        ("ad_uncapped", "**AD-NS** (Uncapped)"),
        ("ibd_capped", "**Blind IBD** (Capped)"),
        ("ibd_uncapped", "**Blind IBD** (Uncapped)"),
    ]
    for rk, label in run_order:
        r = runs[rk]
        p = r["policies"]
        pr = r["paired_cefw_vs_entropy"]
        auroc_str = (
            f"`{r['base_val_auroc']:.4f} ± {r['base_val_auroc_std']:.4f}`"
            if r.get("base_val_auroc_std") is not None
            else f"`{r['base_val_auroc']:.4f}`"
        )
        r0_str = f"`{r['round0_j50_mean']:.4f} ± {r['round0_j50_std']:.4f}`"
        cefw = p["cefw_canonical"]
        paired_str = f"**`+{pr['mean_diff']:.4f}`** (*p*={pr['wilcoxon_p']:.5g}, `{pr['wtl']}`)"
        rt_str = f"`{r['cefw_standalone_elapsed_sec']:.2f}s` / `{r['elapsed_sec']:.2f}s`"
        lines.append(
            f"| {label} | {auroc_str} | {r0_str} | "
            f"`{p['random']['aussc_mean']:.4f}` | `{p['entropy']['aussc_mean']:.4f}` | "
            f"`{p['bald']['aussc_mean']:.4f}` | `{p['go_cbed']['aussc_mean']:.4f}` | "
            f"`{p['jepa']['aussc_mean']:.4f}` | "
            f"**`{cefw['aussc_mean']:.4f} ± {cefw['aussc_std']:.4f}`** | "
            f"**`{cefw['final_j50_mean']:.4f} ± {cefw['final_j50_std']:.4f}`** | "
            f"{paired_str} | `{cefw['t50w']:.2f}` | `{cefw['sl_size']:.2f}` | "
            f"`{r['min_cell_cov']:.4f}` | {rt_str} |"
        )
    lines.append("")

    # Detailed 6-policy per-run subtable for full transparency
    lines.append("### Table 1b — Full 6-Policy Metrics (`AUSSC`, `Final J@50`, `t50W`, `SL Size`)")
    lines.append("")
    lines.append("| Run | Policy | AUSSC J@50 (`mean ± std`) | Final J@50 (`mean ± std`) | `t50W` | `SL Size` |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: |")
    for rk, label in run_order:
        r = runs[rk]
        for pol in POLICY_ORDER:
            pm = r["policies"][pol]
            pname = f"**`{POLICY_LABELS[pol]}`**" if pol == "cefw_canonical" else f"`{POLICY_LABELS[pol]}`"
            aussc_s = f"`{pm['aussc_mean']:.4f} ± {pm['aussc_std']:.4f}`"
            fj_s = f"`{pm['final_j50_mean']:.4f} ± {pm['final_j50_std']:.4f}`"
            if pol == "cefw_canonical":
                aussc_s = f"**{aussc_s}**"
                fj_s = f"**{fj_s}**"
            lines.append(
                f"| {label} | {pname} | {aussc_s} | {fj_s} | `{pm['t50w']:.2f}` | `{pm['sl_size']:.2f}` |"
            )
    lines.append("")

    # Table 2
    lines.append("## 3. Table 2 — Counterfactual World-Model Accuracy, Anti-Collapse & Calibration")
    lines.append("")
    lines.append(
        "| Disease & Regime | `delta_rmse` | `std(Δη_true)` | **`delta_nRMSE`** | "
        "**CEFW R@10** | EMA-JEPA (35ep) R@10 | **`ΔR@10` (W/T/L)** | "
        "$U_0$ ECE$_{3c}$ (raw -> LOTO-cal) | $U_0$ ECE$_{nn}$ (raw -> LOTO-cal) |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for rk, label in run_order:
        r = runs[rk]
        wm = r["wm"]
        ece = r["u0_ece"]
        lines.append(
            f"| {label} | `{wm['delta_rmse']:.4f}` | `{wm['delta_true_std']:.4f}` | "
            f"**`{wm['delta_nrmse']:.4f}`** | **`{wm['ens_r10']:.4f}`** | `{wm['jepa_r10']:.4f}` | "
            f"**`+{wm['delta_r10']:.4f}`** (`{wm['r10_wtl']}`) | "
            f"`{ece['raw_3c']:.4f}` -> `{ece['cal_3c']:.4f}` | "
            f"`{ece['raw_nn']:.4f}` -> `{ece['cal_nn']:.4f}` |"
        )
    lines.append("")

    # Table 3
    lines.append(
        f"## 4. Table 3 — Phase 2 Read-Only Conformal Efficiency–Coverage Pareto Sweep "
        f"(`max_replay_err = {pareto['max_replay_err']:.6e}`)"
    )
    lines.append("")
    lines.append(
        "Read-only CPU replay over locked Phase 1 traces (`15 seeds × 5 rounds`, "
        f"`max_replay_err = {pareto['max_replay_err']:.6e}`). Recommended operating points: "
        "**Tight Nominal (`gamma=0.80`)** vs. **Conservative PAC (`delta=0.012, gamma=0.80`)**."
    )
    lines.append("")
    for title, rows in (
        ("T2D", pareto["t2d"]),
        ("AD-NS", pareto["ad"]),
        ("Cross-Disease Mean", pareto["cross_disease_mean"]),
    ):
        lines.append(f"### {title}")
        lines.append("")
        lines.append(
            "| Operating Point | PAC | $\\gamma$ | $\\delta$ | Marginal Cov | Worst-Stratum Final Cov | "
            "Min Cell Cov | Mean SL Size (/350) | % Ambiguous | Singleton Rate |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for row in rows:
            is_rec = row["label"] in (
                pareto["recommended_operating_points"]["tight_nominal"],
                pareto["recommended_operating_points"]["conservative_pac"],
            )
            tag = ""
            if row["label"] == pareto["recommended_operating_points"]["tight_nominal"]:
                tag = " *(Tight Nominal)*"
            elif row["label"] == pareto["recommended_operating_points"]["conservative_pac"]:
                tag = " *(Conservative PAC)*"
            lbl = f"**{row['label']}**{tag}" if is_rec else row["label"]
            pac_s = "Yes" if row["pac_enabled"] else "No"
            d_s = f"{row['pac_delta']:g}" if row["pac_delta"] is not None else "—"
            lines.append(
                f"| {lbl} | {pac_s} | `{row['tv_gamma']:.2f}` | `{d_s}` | "
                f"`{row['marginal_cov']:.4f}` | `{row['worst_stratum_final_cov']:.4f}` | "
                f"`{row['min_cell_cov']:.4f}` | `{row['mean_shortlist_size']:.2f}` | "
                f"`{row['pct_ambiguous']:.2f}%` | `{row['singleton_rate']:.2f}%` |"
            )
        lines.append("")

    # Table 4
    lines.append("## 5. Table 4 — Top-50 Witness Gene Case Studies")
    lines.append("")
    lines.append(
        "| Disease | Witness Events / Unique Genes | Recurrent Top-50 Flip Witnesses | Largest Single-Seed Rank / Score Flips |"
    )
    lines.append("| :--- | :---: | :--- | :--- |")
    t2d_w = witnesses["t2d"]
    ad_w = witnesses["ad"]
    ibd_w = witnesses["ibd"]
    lines.append(
        f"| **T2D** | `{t2d_w['total_events']}` events / `{t2d_w['unique_genes']}` unique genes | "
        f"`PDE1C`, `ABO`, `LPL`, `VIPR2` (`2/15` seeds) | — |"
    )
    lines.append(
        f"| **AD-NS** | `{ad_w['total_events']}` events / `{ad_w['unique_genes']}` unique genes | "
        f"`WNT10B`, `NDUFA12`, `TUFM` (`3/15` seeds) | "
        f"**`BACE2`**: rank `114 -> 44`, `ΔScore = +0.6069` via `QTD000434_ROSMAP_DLPFC` |"
    )
    lines.append(
        f"| **Blind IBD** | `{ibd_w['total_events']}` events / `{ibd_w['unique_genes']}` unique genes | "
        f"`CNR1` (`4/15`, `QTD000834_IBDverse_Naive_B`), `CCL3L3` (`3/15`, `QTD000826_IBDverse_CD8_TRM_TRGC2`), "
        f"`PLD1`/`BST1`/`IFNLR1`/`EPHA1` (`2/15`) | "
        f"**`WFS1`** (`80 -> 33`, `+0.8259` via `QTD000021_BLUEPRINT_monocyte`); "
        f"**`MYH11`** (`49 -> 108`, `-0.7413` via `QTD000836_IBDverse_Plasma_B_CD38int`); "
        f"**`PRKCA`** (`17 -> 44`, `-0.6550` via `QTD000826_IBDverse_CD8_TRM_TRGC2`) |"
    )
    lines.append("")

    # Section 6: Honest Limitations
    lines.append("## 6. Honest Limitations & External Generalization Audit")
    lines.append("")
    lines.append(
        "- **Bulk-to-Single-Cell Calibration Shift on Blind IBD**: On single-shot blind external validation "
        f"(`{ibd_m['disease_id']}` + IBDverse `{ibd_m['study_id']}`, PMID `{ibd_m['pmid']}`), "
        "CEFW's held-out tissue calibration error is **`U0 ECE_3c = 0.1029`** (raw `0.1008`; uncapped `0.1031` / raw `0.0975`), "
        "which is higher than T2D (`0.0356`) and AD-NS (`0.0668`). This is an expected and transparently reported "
        "consequence of a **cross-technology domain shift**: the observed training graph $G_0$ consists of 4 bulk GTEx "
        f"tissues (`{ibd_m['g0_edge_count']:,}` edges: colon sigmoid, colon transverse, small intestine, blood), whereas "
        f"the held-out query pool $U_0$ consists primarily of single-cell immune eQTLs (`{ibd_m['u0_edge_count']:,}` edges "
        "across 8 IBDverse `QTS000045` single-cell types + BLUEPRINT monocyte + OneK1K CD14 Mono)."
    )
    lines.append(
        "- **Safety Guarantees Under Technology Shift**: Despite this bulk-to-single-cell shift, the Phase 1 "
        "non-sharpening LOTO bound (`loto_t_nn_min = 1.0`) remains strictly conservative (**`LOTO T_nn = 1.0469`**), "
        "preventing over-confident probability sharpening, and PAC-Mondrian conformal prediction preserves valid "
        "worst-stratum finite-sample coverage (**`min_cell_cov = 0.9209 >= 0.90`** capped; **`0.9303 >= 0.90`** uncapped) "
        "while CEFW still outperforms Entropy across 15 seeds (`+0.0366`, Wilcoxon `p = 0.00147`, `13W/2T/0L` capped; "
        "`+0.0313`, Wilcoxon `p = 0.000854`, `12W/0T/3L` uncapped)."
    )
    lines.append("")

    return "\n".join(lines)


def _apply_pub_rcparams() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "savefig.dpi": 300,
    })


def _plot_policy_curves(
    ax: plt.Axes,
    run: Dict[str, Any],
    title: str,
    *,
    show_ylabel: bool = True,
    show_xlabel: bool = True,
    callout_loc: str = "lower right",
) -> None:
    rounds = np.arange(6, dtype=np.int64)
    for pol in ("cefw_canonical", "entropy", "bald", "go_cbed", "jepa", "random"):
        pm = run["policies"][pol]
        mean = np.asarray(pm["rounds_mean"], dtype=np.float64)
        std = np.asarray(pm["rounds_std"], dtype=np.float64)
        st = POLICY_STYLES[pol]
        ax.plot(
            rounds,
            mean,
            label=POLICY_LABELS[pol],
            color=st["color"],
            marker=st["marker"],
            linestyle=st["linestyle"],
            linewidth=st["linewidth"],
            markersize=st["markersize"],
            zorder=st["zorder"],
        )
        if pol in ("cefw_canonical", "entropy"):
            ax.fill_between(
                rounds,
                np.clip(mean - std, 0.0, 1.02),
                np.clip(mean + std, 0.0, 1.02),
                color=st["color"],
                alpha=0.14 if pol == "cefw_canonical" else 0.10,
                linewidth=0.0,
                zorder=1,
            )

    pr = run["paired_cefw_vs_entropy"]
    wp_str = f"{pr['wilcoxon_p']:.5f}" if pr["wilcoxon_p"] >= 1e-4 else f"{pr['wilcoxon_p']:.2e}"
    callout = (
        f"CEFW − Entropy: +{pr['mean_diff']:.4f}\n"
        f"Wilcoxon p = {wp_str}\n"
        f"Seeds: {pr['wtl']}"
    )
    if callout_loc == "lower right":
        xy = (0.97, 0.04)
        ha, va = "right", "bottom"
    elif callout_loc == "upper left":
        xy = (0.03, 0.96)
        ha, va = "left", "top"
    else:
        xy = (0.97, 0.04)
        ha, va = "right", "bottom"

    ax.text(
        xy[0],
        xy[1],
        callout,
        transform=ax.transAxes,
        ha=ha,
        va=va,
        fontsize=8.0,
        fontweight="bold",
        color="#1a252f",
        bbox=dict(
            boxstyle="round,pad=0.32",
            facecolor="#f8fafc",
            edgecolor="#0072B2",
            linewidth=0.9,
            alpha=0.94,
        ),
        zorder=8,
    )

    ax.set_title(title, pad=8)
    ax.set_xticks(rounds)
    ax.set_xticklabels([f"R{i}" for i in rounds])
    if show_xlabel:
        ax.set_xlabel("Active Acquisition Round")
    if show_ylabel:
        ax.set_ylabel("Top-50 Jaccard@50 (mean ± 1 std)")


def make_fig1_acquisition_dualview(payload: Dict[str, Any], out_path: Path) -> None:
    """Fig 1: 2x2 grid — T2D Capped/Uncapped (top) and AD-NS Capped/Uncapped (bottom)."""
    _apply_pub_rcparams()
    runs = payload["runs"]
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.6), dpi=300)

    specs = [
        (0, 0, "t2d_capped", "(a) T2D — Locked Capped (Round-0 J@50 = 0.7711)", (0.64, 0.92), "lower left"),
        (0, 1, "t2d_uncapped", "(b) T2D — Uncapped Ablation (Round-0 J@50 = 0.7899)", (0.70, 0.99), "upper left"),
        (1, 0, "ad_capped", "(c) AD-NS — Locked Capped (Round-0 J@50 = 0.9414)", (0.895, 1.015), "lower right"),
        (1, 1, "ad_uncapped", "(d) AD-NS — Uncapped Ablation (Round-0 J@50 = 0.9190)", (0.875, 1.015), "lower right"),
    ]

    for row, col, rk, title, ylim, cloc in specs:
        ax = axes[row, col]
        _plot_policy_curves(
            ax,
            runs[rk],
            title,
            show_ylabel=(col == 0),
            show_xlabel=(row == 1),
            callout_loc="lower right" if cloc == "lower right" else ("upper left" if cloc == "upper left" else "lower right"),
        )
        if cloc == "lower left":
            # Reposition callout for (a) so it avoids the declining Entropy curve on the right
            for txt in list(ax.texts):
                txt.set_position((0.03, 0.04))
                txt.set_ha("left")
                txt.set_va("bottom")
        ax.set_ylim(*ylim)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=6,
        frameon=True,
        framealpha=0.95,
        edgecolor="#cbd5e1",
        fontsize=9.0,
    )
    fig.suptitle(
        "Cross-Disease 6-Policy Active Acquisition (15-Seed Dual-T4, Matched 35/30 Baseline Budgets)",
        fontsize=12.6,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.905))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def make_fig2_anticollapse_and_nrmse(payload: Dict[str, Any], out_path: Path) -> None:
    """Fig 2: 1x2 — Left: Recall@10 (CEFW vs 35-ep EMA-JEPA); Right: delta_nRMSE (Capped vs Uncapped)."""
    _apply_pub_rcparams()
    runs = payload["runs"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 5.2), dpi=300)

    diseases = ["T2D", "AD-NS", "Blind IBD"]
    capped_keys = ["t2d_capped", "ad_capped", "ibd_capped"]
    uncapped_keys = ["t2d_uncapped", "ad_uncapped", "ibd_uncapped"]
    x = np.arange(len(diseases))
    w = 0.34

    # Left panel: Recall@10 (Capped)
    cefw_r10 = [runs[k]["wm"]["ens_r10"] for k in capped_keys]
    jepa_r10 = [runs[k]["wm"]["jepa_r10"] for k in capped_keys]
    delta_r10 = [runs[k]["wm"]["delta_r10"] for k in capped_keys]

    b1 = ax1.bar(x - w / 2, cefw_r10, width=w, color="#0072B2", edgecolor="#00446b", linewidth=0.8, label="CEFW Ensemble")
    b2 = ax1.bar(x + w / 2, jepa_r10, width=w, color="#E69F00", edgecolor="#8c6000", linewidth=0.8, label="EMA-JEPA (35 ep)")

    for i, (r_c, r_j, dr) in enumerate(zip(cefw_r10, jepa_r10, delta_r10)):
        ax1.text(x[i] - w / 2, r_c + 0.012, f"{r_c:.4f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#00446b")
        ax1.text(x[i] + w / 2, r_j + 0.012, f"{r_j:.4f}", ha="center", va="bottom", fontsize=8.0, color="#7a5200")
        top_y = max(r_c, r_j) + 0.068
        ax1.text(
            x[i],
            top_y,
            f"ΔR@10 = +{dr:.4f}\n(15/0/0 wins)",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
            color="#0b3c5d",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#f0f7fc", edgecolor="#0072B2", lw=0.7),
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(diseases)
    ax1.set_ylim(0.0, 1.22)
    ax1.set_ylabel("Representation Retrieval Recall@10")
    ax1.set_title("(a) Anti-Collapse World-Model Retrieval (Capped)")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.94)

    # Right panel: delta_nRMSE (Capped vs Uncapped)
    cap_nrmse = [runs[k]["wm"]["delta_nrmse"] for k in capped_keys]
    unc_nrmse = [runs[k]["wm"]["delta_nrmse"] for k in uncapped_keys]

    ax2.bar(x - w / 2, cap_nrmse, width=w, color="#009E73", edgecolor="#005e44", linewidth=0.8, label="Locked Capped")
    ax2.bar(x + w / 2, unc_nrmse, width=w, color="#CC79A7", edgecolor="#7a3e5f", linewidth=0.8, label="Uncapped (--disable-causal-caps)")

    for i, (ck, uk) in enumerate(zip(capped_keys, uncapped_keys)):
        cwm = runs[ck]["wm"]
        uwm = runs[uk]["wm"]
        ax2.text(
            x[i] - w / 2 - 0.03,
            cwm["delta_nrmse"] + 0.015,
            f"{cwm['delta_nrmse']:.4f}\nRMSE {cwm['delta_rmse']:.4f}\nσ {cwm['delta_true_std']:.4f}",
            ha="center",
            va="bottom",
            fontsize=6.6,
            color="#004d38",
            fontweight="bold",
        )
        ax2.text(
            x[i] + w / 2 + 0.03,
            uwm["delta_nrmse"] + 0.015,
            f"{uwm['delta_nrmse']:.4f}\nRMSE {uwm['delta_rmse']:.4f}\nσ {uwm['delta_true_std']:.4f}",
            ha="center",
            va="bottom",
            fontsize=6.6,
            color="#662e4d",
            fontweight="bold",
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels(diseases)
    ax2.set_ylim(0.0, 0.82)
    ax2.set_ylabel(r"Scale-Normalized $\delta\mathrm{-nRMSE} = \mathrm{RMSE} / \mathrm{std}(\Delta\eta_{\mathrm{true}})$")
    ax2.set_title("(b) Counterfactual Shift Error (Capped vs. Uncapped)")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.94)

    fig.suptitle(
        "World-Model Anti-Collapse Retrieval & Scale-Normalized Counterfactual Accuracy (15 Seeds)",
        fontsize=12.4,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def make_fig3_conformal_pareto(payload: Dict[str, Any], out_path: Path) -> None:
    """Fig 3: 1x2 — T2D (left) and AD-NS (right) Phase 2 conformal efficiency-coverage Pareto frontier."""
    _apply_pub_rcparams()
    pareto = payload["phase2_pareto"]
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.6), dpi=300)

    panels = [
        ("t2d", "(a) Type 2 Diabetes (T2D)"),
        ("ad", "(b) Alzheimer's Disease (AD-NS)"),
    ]

    for idx, (dn, title) in enumerate(panels):
        ax = axes[idx]
        rows = pareto[dn]
        nom_rows = sorted([r for r in rows if not r["pac_enabled"]], key=lambda r: -float(r["tv_gamma"]))
        pac_rows = sorted([r for r in rows if r["pac_enabled"]], key=lambda r: -float(r["pac_delta"]))

        nom_x = [r["mean_shortlist_size"] for r in nom_rows]
        nom_ws = [r["worst_stratum_final_cov"] for r in nom_rows]
        nom_mg = [r["marginal_cov"] for r in nom_rows]

        pac_x = [r["mean_shortlist_size"] for r in pac_rows]
        pac_ws = [r["worst_stratum_final_cov"] for r in pac_rows]
        pac_mg = [r["marginal_cov"] for r in pac_rows]

        ax.plot(
            nom_x, nom_ws, color="#0072B2", linestyle="-", marker="o", markersize=6.0, linewidth=2.2,
            label="Nominal Mondrian+TV (Worst-Stratum Final Cov)", zorder=4,
        )
        ax.plot(
            nom_x, nom_mg, color="#0072B2", linestyle="--", marker="o", markersize=4.5, linewidth=1.4, alpha=0.68,
            label="Nominal Mondrian+TV (Marginal Cov)", zorder=3,
        )
        ax.plot(
            pac_x, pac_ws, color="#D55E00", linestyle="-", marker="D", markersize=6.0, linewidth=2.2,
            label=r"PAC-Mondrian ($\gamma=0.80$, Worst-Stratum Final Cov)", zorder=5,
        )
        ax.plot(
            pac_x, pac_mg, color="#D55E00", linestyle=":", marker="D", markersize=4.5, linewidth=1.4, alpha=0.68,
            label=r"PAC-Mondrian ($\gamma=0.80$, Marginal Cov)", zorder=3,
        )

        # Annotate nominal gamma endpoints
        for r in nom_rows:
            g = round(float(r["tv_gamma"]), 2)
            if g == 1.00:
                ax.annotate(
                    "γ=1.00",
                    xy=(r["mean_shortlist_size"], r["worst_stratum_final_cov"]),
                    xytext=(-6, -15),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7.6,
                    color="#004c78",
                )
            elif g == 0.75:
                ax.annotate(
                    "γ=0.75",
                    xy=(r["mean_shortlist_size"], r["worst_stratum_final_cov"]),
                    xytext=(14, 7),
                    textcoords="offset points",
                    ha="left",
                    fontsize=7.6,
                    color="#004c78",
                )

        # Annotate PAC deltas
        pac_offsets = [(-10, -14, "right"), (-4, 10, "center"), (0, 10, "center")]
        for i_pt, r in enumerate(pac_rows):
            dx, dy, ha = pac_offsets[min(i_pt, len(pac_offsets) - 1)]
            ax.annotate(
                f"δ={r['pac_delta']:g}",
                xy=(r["mean_shortlist_size"], r["worst_stratum_final_cov"]),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                fontsize=7.6,
                color="#8c3b00",
            )

        # Highlight recommended operating points
        tight_nom = next(r for r in nom_rows if abs(float(r["tv_gamma"]) - 0.80) < 1e-6)
        cons_pac = next(r for r in pac_rows if abs(float(r["pac_delta"]) - 0.012) < 1e-6)

        ax.scatter(
            [tight_nom["mean_shortlist_size"]],
            [tight_nom["worst_stratum_final_cov"]],
            s=190, marker="*", color="#009E73", edgecolor="#004d38", linewidth=0.9, zorder=7,
            label=r"Tight Nominal ($\gamma=0.80$)",
        )
        ax.annotate(
            f"Tight Nominal (γ=0.80)\nSL={tight_nom['mean_shortlist_size']:.1f}, WS={tight_nom['worst_stratum_final_cov']:.4f}",
            xy=(tight_nom["mean_shortlist_size"], tight_nom["worst_stratum_final_cov"]),
            xytext=(18, -36) if dn == "t2d" else (12, -38),
            textcoords="offset points",
            fontsize=7.6,
            fontweight="bold",
            color="#004d38",
            arrowprops=dict(arrowstyle="->", color="#009E73", lw=1.1),
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#009E73", lw=0.8, alpha=0.95),
            zorder=8,
        )

        ax.scatter(
            [cons_pac["mean_shortlist_size"]],
            [cons_pac["worst_stratum_final_cov"]],
            s=190, marker="*", color="#E69F00", edgecolor="#7a5200", linewidth=0.9, zorder=7,
            label=r"Conservative PAC ($\delta=0.012$)",
        )
        ax.annotate(
            f"Conservative PAC (δ=0.012)\nSL={cons_pac['mean_shortlist_size']:.1f}, WS={cons_pac['worst_stratum_final_cov']:.4f}",
            xy=(cons_pac["mean_shortlist_size"], cons_pac["worst_stratum_final_cov"]),
            xytext=(-132, -88) if dn == "t2d" else (-130, -86),
            textcoords="offset points",
            fontsize=7.6,
            fontweight="bold",
            color="#7a5200",
            arrowprops=dict(arrowstyle="->", color="#cc8800", lw=1.1),
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#cc8800", lw=0.8, alpha=0.95),
            zorder=8,
        )

        ax.axhline(0.90, color="#2c3e50", linestyle="--", linewidth=1.2, label="Nominal target 0.90", zorder=2)

        # Zero-error replay badge
        ax.text(
            0.03,
            0.96,
            f"max_replay_err = {pareto['max_replay_err']:.1f}\n({pareto['seeds']} seeds × {pareto['rounds']} rounds)",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=7.8,
            fontweight="bold",
            color="#1a252f",
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#f8fafc", edgecolor="#64748b", lw=0.8, alpha=0.94),
            zorder=8,
        )

        all_x = nom_x + pac_x
        all_y = nom_ws + nom_mg + pac_ws + pac_mg + [0.90]
        x_span = max(max(all_x) - min(all_x), 15.0)
        ax.set_xlim(min(all_x) - 0.14 * x_span, max(all_x) + 0.14 * x_span)
        ax.set_ylim(min(all_y) - 0.035, min(1.015, max(all_y) + 0.025))
        ax.set_xlabel("Mean Shortlist Size / 350")
        ax.set_ylabel("Empirical Coverage")
        ax.set_title(title, pad=8)
        ax.legend(loc="lower right", frameon=True, framealpha=0.93, fontsize=7.0)

    fig.suptitle(
        r"Phase 2 Read-Only Conformal Efficiency–Coverage Pareto Frontier ($\alpha = 0.10$)",
        fontsize=12.4,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def make_fig4_blind_ibd_generalization(payload: Dict[str, Any], out_path: Path) -> None:
    """Fig 4: 1x3 — Single-Shot Blind External Validation on IBD (MONDO_0005265 + IBDverse QTS000045)."""
    _apply_pub_rcparams()
    runs = payload["runs"]
    ibd_c = runs["ibd_capped"]
    ibd_u = runs["ibd_uncapped"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.4, 5.2), dpi=300)

    # Panel A: IBD Capped
    _plot_policy_curves(
        ax1,
        ibd_c,
        "(a) Blind IBD — Capped (0 HP Edits)",
        show_ylabel=True,
        show_xlabel=True,
        callout_loc="lower right",
    )
    ax1.set_ylim(0.825, 1.02)

    # Panel B: IBD Uncapped
    _plot_policy_curves(
        ax2,
        ibd_u,
        "(b) Blind IBD — Uncapped (0 HP Edits)",
        show_ylabel=False,
        show_xlabel=True,
        callout_loc="lower right",
    )
    ax2.set_ylim(0.76, 1.015)

    # Panel C: Per-seed paired CEFW - Entropy bar plot (15 seeds, Capped vs Uncapped)
    cap_diffs = ibd_c["per_seed_cefw_minus_entropy"]
    unc_diffs = ibd_u["per_seed_cefw_minus_entropy"]
    seeds = [str(d["seed"]) for d in cap_diffs]
    vals_c = [float(d["diff"]) for d in cap_diffs]
    vals_u = [float(d["diff"]) for d in unc_diffs]
    x = np.arange(len(seeds))
    w = 0.38

    ax3.axhline(0.0, color="#2c3e50", linewidth=1.0, zorder=2)
    ax3.bar(x - w / 2, vals_c, width=w, color="#0072B2", edgecolor="#00446b", linewidth=0.6, label="Capped (13W/2T/0L)", zorder=4)
    ax3.bar(x + w / 2, vals_u, width=w, color="#009E73", edgecolor="#005e44", linewidth=0.6, label="Uncapped (12W/0T/3L)", zorder=4)
    ax3.set_xticks(x)
    ax3.set_xticklabels(seeds, rotation=45, ha="right", fontsize=7.6)
    ax3.set_xlabel("Seed")
    ax3.set_ylabel("Paired AUSSC Diff (CEFW − Entropy)")
    ax3.set_title("(c) Per-Seed Paired CEFW − Entropy")
    ax3.set_ylim(-0.032, 0.162)
    ax3.legend(loc="upper left", frameon=True, framealpha=0.93, fontsize=7.6)

    # Honest calibration shift inset
    ece_c = ibd_c["u0_ece"]
    cal_text = (
        "Bulk -> scRNA Shift Audit\n"
        f"U0 ECE_3c = {ece_c['cal_3c']:.4f}\n"
        f"LOTO T_nn = {ece_c['loto_t_nn']:.4f}\n"
        f"min_cell_cov = {ibd_c['min_cell_cov']:.4f}"
    )
    ax3.text(
        0.97,
        0.96,
        cal_text,
        transform=ax3.transAxes,
        ha="right",
        va="top",
        fontsize=7.3,
        fontweight="bold",
        color="#5c2b00",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#fff8ee", edgecolor="#E69F00", lw=0.9, alpha=0.95),
        zorder=8,
    )

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.35, 0.93),
        ncol=6,
        frameon=True,
        framealpha=0.95,
        edgecolor="#cbd5e1",
        fontsize=8.3,
    )
    fig.suptitle(
        "Single-Shot Blind External Validation on IBD (MONDO_0005265 + IBDverse QTS000045, PMID 42236949)",
        fontsize=12.2,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.875))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def build_camera_ready_bundle(
    out_dir: Path,
    *,
    t2d_capped: Optional[Path] = None,
    t2d_uncapped: Optional[Path] = None,
    ad_capped: Optional[Path] = None,
    ad_uncapped: Optional[Path] = None,
    ibd_capped: Optional[Path] = None,
    ibd_uncapped: Optional[Path] = None,
    pareto_json: Optional[Path] = None,
) -> Dict[str, Path]:
    """Build all 6 camera-ready bundle artifacts under out_dir and return their paths."""
    payload = get_default_locked_payload()

    overrides: Sequence[Tuple[str, Optional[Path]]] = (
        ("t2d_capped", t2d_capped),
        ("t2d_uncapped", t2d_uncapped),
        ("ad_capped", ad_capped),
        ("ad_uncapped", ad_uncapped),
        ("ibd_capped", ibd_capped),
        ("ibd_uncapped", ibd_uncapped),
    )
    for run_key, json_path in overrides:
        if json_path is not None:
            payload["runs"][run_key] = _extract_run_from_kaggle_json(
                json_path, payload["runs"][run_key]
            )

    if pareto_json is not None:
        _apply_pareto_json_override(payload, pareto_json)

    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    summary_path = out_dir / "camera_ready_summary.json"
    tables_path = out_dir / "camera_ready_tables.md"
    fig1_path = fig_dir / "fig1_acquisition_dualview.png"
    fig2_path = fig_dir / "fig2_anticollapse_and_nrmse.png"
    fig3_path = fig_dir / "fig3_conformal_pareto.png"
    fig4_path = fig_dir / "fig4_blind_ibd_generalization.png"

    summary_path.write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )
    tables_path.write_text(
        render_camera_ready_tables(payload),
        encoding="utf-8",
    )

    make_fig1_acquisition_dualview(payload, fig1_path)
    make_fig2_anticollapse_and_nrmse(payload, fig2_path)
    make_fig3_conformal_pareto(payload, fig3_path)
    make_fig4_blind_ibd_generalization(payload, fig4_path)

    return {
        "summary_json": summary_path,
        "tables_md": tables_path,
        "fig1": fig1_path,
        "fig2": fig2_path,
        "fig3": fig3_path,
        "fig4": fig4_path,
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate deterministic CEFW Phase 4 camera-ready summary, tables, and 300-DPI figures."
    )
    parser.add_argument("--t2d-capped", type=Path, default=None, help="Optional raw Kaggle JSON for T2D Capped.")
    parser.add_argument("--t2d-uncapped", type=Path, default=None, help="Optional raw Kaggle JSON for T2D Uncapped.")
    parser.add_argument("--ad-capped", type=Path, default=None, help="Optional raw Kaggle JSON for AD-NS Capped.")
    parser.add_argument("--ad-uncapped", type=Path, default=None, help="Optional raw Kaggle JSON for AD-NS Uncapped.")
    parser.add_argument("--ibd-capped", type=Path, default=None, help="Optional raw Kaggle JSON for Blind IBD Capped.")
    parser.add_argument("--ibd-uncapped", type=Path, default=None, help="Optional raw Kaggle JSON for Blind IBD Uncapped.")
    parser.add_argument("--pareto-json", type=Path, default=None, help="Optional Phase 2 conformal Pareto JSON.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "reports",
        help="Output directory for camera-ready artifacts (default: reports/).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    outputs = build_camera_ready_bundle(
        args.out_dir,
        t2d_capped=args.t2d_capped,
        t2d_uncapped=args.t2d_uncapped,
        ad_capped=args.ad_capped,
        ad_uncapped=args.ad_uncapped,
        ibd_capped=args.ibd_capped,
        ibd_uncapped=args.ibd_uncapped,
        pareto_json=args.pareto_json,
    )
    for k, p in outputs.items():
        print(f"[camera-ready] wrote {k}: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
