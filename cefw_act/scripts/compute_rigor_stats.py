"""Compute paired Wilcoxon p-values, paired bootstrap 95% CIs, and W/T/L counts.

Also outputs Stage 2 uncensored rJ75 alongside rJ90, global-vs-top50 witness
waste ratios, and sparse-v2 vs dense-v3.1 perturbation-density stats.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def paired_stats(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 42) -> Dict[str, object]:
    """Exact paired difference (a - b): mean, 95% bootstrap CI, Wilcoxon p (2-sided), W/T/L."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])

    wins = int(np.sum(diff > 1e-9))
    ties = int(np.sum(np.abs(diff) <= 1e-9))
    losses = int(np.sum(diff < -1e-9))

    if np.all(np.abs(diff) <= 1e-12):
        p_two = 1.0
        p_gt = 0.5
    else:
        p_two = float(wilcoxon(diff, alternative="two-sided", zero_method="wilcox").pvalue)
        p_gt = float(wilcoxon(diff, alternative="greater", zero_method="wilcox").pvalue)

    return {
        "n": n,
        "mean_a": round(float(np.mean(a)), 4),
        "std_a": round(float(np.std(a)), 4),
        "mean_b": round(float(np.mean(b)), 4),
        "std_b": round(float(np.std(b)), 4),
        "diff_mean": round(float(np.mean(diff)), 4),
        "ci95_lo": round(float(ci_lo), 4),
        "ci95_hi": round(float(ci_hi), 4),
        "wilcoxon_p_two_sided": round(p_two, 6),
        "wilcoxon_p_greater": round(p_gt, 6),
        "wtl": f"{wins}/{ties}/{losses}",
    }


def analyze_stage3(path: Path, label: str) -> Dict[str, object]:
    d = json.loads(path.read_text())
    seeds = [str(s) for s in d["seeds"]] if "seeds" in d else list(d["per_seed_results"].keys())
    ps = d["per_seed_results"]
    baselines = ["entropy", "random", "bald", "jepa", "go_cbed"]

    metrics = [
        ("aussc_jaccard50", "AUSSC_J50"),
        ("aussc_kendall50", "AUSSC_KT50"),
        ("final_jaccard50", "Final_J50"),
        ("final_kendall50", "Final_KT50"),
        ("final_top50_witness_precision", "Top50_Wit_Prec"),
        ("final_witness_precision", "Global_Wit_Prec"),
        ("final_precision50_2612", "P@50_2612"),
        ("final_ndcg50_2612", "NDCG@50_2612"),
        ("mean_worst_stratum_under_coverage", "Worst_Stratum_UCov"),
        ("mean_under_coverage", "Marginal_UCov"),
    ]

    out: Dict[str, object] = {"label": label, "n_seeds": len(seeds), "comparisons": {}, "wm_audit": {}, "off_shortlist_ratio": {}}
    first_ep = ps[seeds[0]]["policies"]["cefw_act"]
    for mk, mlabel in metrics:
        if mk not in first_ep:
            continue
        a = np.array([ps[s]["policies"]["cefw_act"][mk] for s in seeds], dtype=np.float64)
        out["comparisons"][mlabel] = {}
        for bl in baselines:
            b = np.array([ps[s]["policies"][bl][mk] for s in seeds], dtype=np.float64)
            out["comparisons"][mlabel][bl] = paired_stats(a, b)

    # Anti-collapse WM paired stats (CEFW vs EMA Graph-JEPA)
    wm = d["world_model_audit"]
    for wk, wlabel in [("recall_at_10", "delta_R@10"), ("spearman_rho", "spearman_rho"), ("outcome_acc", "outcome_acc"), ("effective_rank", "effective_rank")]:
        va = np.array([w["cefw_val"][wk] for w in wm], dtype=np.float64)
        vb = np.array([w["jepa_val"][wk] for w in wm], dtype=np.float64)
        out["wm_audit"][wlabel] = paired_stats(va, vb)

    # Off-shortlist waste ratio (global witness prec / top-50 witness prec)
    for pol in ["cefw_act", "entropy", "random", "bald", "jepa", "go_cbed"]:
        gw = float(np.mean([ps[s]["policies"][pol]["final_witness_precision"] for s in seeds]))
        tw = float(np.mean([ps[s]["policies"][pol]["final_top50_witness_precision"] for s in seeds]))
        out["off_shortlist_ratio"][pol] = {
            "global_wit": round(gw, 4),
            "top50_wit": round(tw, 4),
            "global_over_top50": round(gw / max(tw, 1e-6), 2),
        }

    # Worst-stratum under-coverage vs naive (matched per seed)
    if "mean_csa_dep_low_under_coverage" in first_ep:
        dep_low = np.array([ps[s]["policies"]["cefw_act"]["mean_csa_dep_low_under_coverage"] for s in seeds])
        out["csa_dep_low_under_cov_mean"] = round(float(dep_low.mean()), 4)
    if "mean_worst_stratum_under_coverage" in first_ep:
        ws = np.array([ps[s]["policies"]["cefw_act"]["mean_worst_stratum_under_coverage"] for s in seeds])
        out["worst_stratum_under_cov_mean"] = round(float(ws.mean()), 4)
    return out


def analyze_stage2() -> Dict[str, object]:
    s2 = json.loads((REPORTS / "stage2_results.json").read_text())
    ps = s2["per_seed_results"]
    res = {}
    for pol in ["cefw_act", "bald", "entropy", "jepa", "go_cbed", "random"]:
        r75, r80, r90, j0, jf = [], [], [], [], []
        for sk, sv in ps.items():
            rds = sv["policies"][pol]["rounds"]
            j0.append(rds[0]["top50_jaccard"])
            jf.append(rds[-1]["top50_jaccard"])
            r75.append(next((x["round"] for x in rds if x["top50_jaccard"] >= 0.75), 11))
            r80.append(next((x["round"] for x in rds if x["top50_jaccard"] >= 0.80), 11))
            r90.append(next((x["round"] for x in rds if x["top50_jaccard"] >= 0.90), 11))
        res[pol] = {
            "j0_mean": round(float(np.mean(j0)), 4),
            "j_final_mean": round(float(np.mean(jf)), 4),
            "rJ75_per_seed": r75,
            "rJ75_mean": round(float(np.mean(r75)), 2),
            "rJ80_per_seed": r80,
            "rJ90_per_seed": r90,
        }
    return res


def main() -> int:
    summary = {"stage2_thresholds": analyze_stage2()}
    targets = [
        ("t2d_15seed", REPORTS / "stage3_v3_2_t2d_results.json"),
        ("ad_15seed", REPORTS / "stage3_ad_15seed_results.json"),
        ("t2d_v3_1_5seed", REPORTS / "stage3_v3_1_results.json"),
    ]
    for name, p in targets:
        if p.exists():
            summary[name] = analyze_stage3(p, name)

    out_p = REPORTS / "rigor_stats_summary.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print(f"Wrote {out_p}")
    print("\n=== Stage 2 rJ75 / rJ80 / rJ90 ===")
    for pol, v in summary["stage2_thresholds"].items():
        print(f"  {pol:8s}: rJ75={v['rJ75_per_seed']} (mean={v['rJ75_mean']:.2f}) | rJ80={v['rJ80_per_seed']} | rJ90={v['rJ90_per_seed']} | Jfin={v['j_final_mean']:.3f}")
    for name, _ in targets:
        if name not in summary:
            continue
        sec = summary[name]
        print(f"\n=== {name} (n={sec['n_seeds']} seeds) ===")
        for mlabel, bl_map in sec["comparisons"].items():
            if mlabel in ("AUSSC_J50", "AUSSC_KT50", "Top50_Wit_Prec", "P@50_2612", "NDCG@50_2612", "Worst_Stratum_UCov"):
                print(f"  [{mlabel}]")
                for bl in ("entropy", "random", "jepa", "go_cbed", "bald"):
                    st = bl_map[bl]
                    print(f"    vs {bl:7s}: Δ={st['diff_mean']:+.4f} CI95=[{st['ci95_lo']:+.4f}, {st['ci95_hi']:+.4f}] p2={st['wilcoxon_p_two_sided']:.5f} W/T/L={st['wtl']}")
        print("  [WM Anti-Collapse vs EMA-JEPA]")
        for wk, st in sec["wm_audit"].items():
            print(f"    {wk:15s}: {st['mean_a']:.4f} vs {st['mean_b']:.4f} (Δ={st['diff_mean']:+.4f}, CI95=[{st['ci95_lo']:+.4f}, {st['ci95_hi']:+.4f}], p2={st['wilcoxon_p_two_sided']:.6f}, W/T/L={st['wtl']})")
        print("  [Off-Shortlist Ratio global/top50]")
        for pol, rv in sec["off_shortlist_ratio"].items():
            print(f"    {pol:8s}: global={rv['global_wit']:.4f} / top50={rv['top50_wit']:.4f} = {rv['global_over_top50']:.2f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
