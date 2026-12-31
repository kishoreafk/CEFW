"""Paired statistical tests (Wilcoxon, 10k bootstrap 95% CIs, W/T/L) for CEFW-Act v4 results."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cefw_act.provenance import build_provenance, check_provenance_files

REPORTS = ROOT / "reports"


def _safe_std(vals, ddof: int = 1) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size <= ddof:
        return 0.0
    return float(np.std(arr, ddof=ddof))


def _bca_bootstrap_ci(
    diff: np.ndarray,
    n_boot: int = 10000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Efron (1987) bias-corrected and accelerated (BCa) bootstrap confidence interval."""
    x = np.asarray(diff, dtype=np.float64)
    n = len(x)
    theta_hat = float(x.mean()) if n > 0 else 0.0
    if n < 2 or np.all(np.abs(x - x[0]) <= 1e-12):
        return theta_hat, theta_hat
    rng = np.random.default_rng(seed)
    bm = x[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
    if np.all(np.abs(bm - bm[0]) <= 1e-12):
        return float(bm[0]), float(bm[0])
    prop_less = float(np.mean(bm < theta_hat))
    prop_less = min(max(prop_less, 1.0 / (n_boot + 1)), n_boot / (n_boot + 1))
    z0 = float(norm.ppf(prop_less))

    jack = (x.sum() - x) / float(n - 1)
    d_jack = jack.mean() - jack
    denom = 6.0 * (float(np.sum(d_jack ** 2)) ** 1.5)
    acc = float(np.sum(d_jack ** 3)) / denom if denom > 1e-15 else 0.0

    adj_probs = []
    for q in (alpha / 2.0, 1.0 - alpha / 2.0):
        z_q = float(norm.ppf(q))
        adj_denom = 1.0 - acc * (z0 + z_q)
        if abs(adj_denom) < 1e-12:
            adj_p = q
        else:
            adj_p = float(norm.cdf(z0 + (z0 + z_q) / adj_denom))
        adj_probs.append(min(max(adj_p, 0.0), 1.0))
    lo, hi = np.quantile(bm, adj_probs)
    return float(lo), float(hi)


def holm_bonferroni_adjust(p_values: np.ndarray) -> np.ndarray:
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    if m == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(p, kind="mergesort")
    p_sorted = p[order]
    adj_sorted = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * p_sorted))
    adj = np.empty(m, dtype=np.float64)
    adj[order] = adj_sorted
    return adj


def bh_fdr_adjust(p_values: np.ndarray) -> np.ndarray:
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    if m == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(p, kind="mergesort")
    p_sorted = p[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    raw_bh = p_sorted * (m / ranks)
    adj_sorted = np.minimum(1.0, np.minimum.accumulate(raw_bh[::-1])[::-1])
    adj = np.empty(m, dtype=np.float64)
    adj[order] = adj_sorted
    return adj


def apply_multiple_testing_correction(summary_by_disease: dict) -> int:
    """Apply Holm-Bonferroni (FWER) and BH-FDR across all paired Wilcoxon tests."""
    test_dicts = []
    for s in summary_by_disease.values():
        wa = s.get("world_model_audit", {})
        for v in wa.values():
            if isinstance(v, dict) and "wilcoxon_p" in v:
                test_dicts.append(v)
        for comp in s.get("paired_vs_baselines", {}).values():
            for m_dict in comp.values():
                if isinstance(m_dict, dict) and "wilcoxon_p" in m_dict:
                    test_dicts.append(m_dict)
    if not test_dicts:
        return 0
    raw_p = np.array([float(d["wilcoxon_p"]) for d in test_dicts], dtype=np.float64)
    p_holm = holm_bonferroni_adjust(raw_p)
    p_bh = bh_fdr_adjust(raw_p)
    for d, ph, pb in zip(test_dicts, p_holm, p_bh):
        d["wilcoxon_p_holm"] = round(float(ph), 6)
        d["wilcoxon_p_bh"] = round(float(pb), 6)
    return len(test_dicts)


def paired_stats(a: np.ndarray, b: np.ndarray, seed: int = 42, n_boot: int = 10000) -> dict:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    mean_d = float(np.mean(diff))
    ci_lo, ci_hi = _bca_bootstrap_ci(diff, n_boot=n_boot, seed=seed)
    wins = int(np.sum(diff > 1e-12))
    ties = int(np.sum(np.abs(diff) <= 1e-12))
    losses = int(np.sum(diff < -1e-12))
    if np.all(np.abs(diff) <= 1e-12):
        p_val = 1.0
    else:
        diff_clean = np.where(np.abs(diff) <= 1e-12, 0.0, diff)
        p_val = float(wilcoxon(diff_clean, alternative="two-sided", zero_method="wilcox").pvalue)
    return {
        "n": int(len(diff)),
        "mean_a": round(float(np.mean(a)), 4),
        "mean_b": round(float(np.mean(b)), 4),
        "mean_diff": round(mean_d, 4),
        "ci95": [round(ci_lo, 4), round(ci_hi, 4)],
        "ci_method": "BCa",
        "wilcoxon_p": round(p_val, 6),
        "wtl": f"{wins}/{ties}/{losses}",
    }


def merge_chunks(chunk_paths: list[Path], out_path: Path) -> dict:
    chunks = [json.loads(p.read_text()) for p in chunk_paths]
    base = chunks[0]
    all_seeds_by_id: dict[int, dict] = {}
    wm_audits_by_id: dict[int, dict] = {}
    elapsed = 0.0
    vram = 0.0
    rss = 0.0
    for ch in chunks:
        elapsed += float(ch["elapsed_sec"])
        vram = max(vram, float(ch["peak_vram_gb"]))
        rss = max(rss, float(ch["peak_rss_gb"]))
        ch_seeds = ch["seeds"]
        ch_wm = ch["world_model_audit"]
        for s_raw, wa in zip(ch_seeds, ch_wm):
            sid = int(wa["seed"]) if isinstance(wa, dict) and "seed" in wa else int(s_raw)
            wm_audits_by_id[sid] = wa
        for s_key, s_val in ch["per_seed_results"].items():
            all_seeds_by_id[int(s_key)] = s_val

    seeds = sorted(all_seeds_by_id.keys())
    all_seeds = {str(s): all_seeds_by_id[s] for s in seeds}
    wm_audits = [wm_audits_by_id[s] for s in seeds if s in wm_audits_by_id]

    policies = list(base["aggregate_by_policy"].keys())
    T = len(base["aggregate_by_policy"][policies[0]]["round_curves"]) - 1
    g_names = list(base["aggregate_by_policy"][policies[0]]["round_curves"][0]["group_coverages_mean"].keys())
    agg = {}
    for pol in policies:
        eps = [all_seeds[str(s)]["policies"][pol] for s in seeds]
        rc = []
        for r_i in range(T + 1):
            rows = [e["rounds"][r_i] for e in eps]
            rc.append({
                "round": r_i,
                "cum_queried": rows[0]["cum_queried"],
                "top50_jaccard_mean": round(float(np.mean([x["top50_jaccard"] for x in rows])), 4),
                "top50_kendall_mean": round(float(np.mean([x["top50_kendall_tau"] for x in rows])), 4),
                "precision_at_50_2612_mean": round(float(np.mean([x["precision_at_50_2612"] for x in rows])), 4),
                "top50_witness_precision_mean": round(float(np.mean([x["top50_witness_precision"] for x in rows])), 4),
                "coverage_mean": round(float(np.mean([x["empirical_coverage"] for x in rows])), 4),
                "naive_coverage_mean": round(float(np.mean([x["naive_coverage"] for x in rows])), 4),
                "group_coverages_mean": {
                    gn: round(float(np.mean([x["group_coverages"][gn] for x in rows if gn in x["group_coverages"]])), 4)
                    for gn in g_names
                },
            })
        agg[pol] = {
            "aussc_jaccard50_mean": round(float(np.mean([e["aussc_jaccard50"] for e in eps])), 4),
            "aussc_jaccard50_std": round(_safe_std([e["aussc_jaccard50"] for e in eps], ddof=1), 4),
            "aussc_kendall50_mean": round(float(np.mean([e["aussc_kendall50"] for e in eps])), 4),
            "final_jaccard50_mean": round(float(np.mean([e["final_jaccard50"] for e in eps])), 4),
            "final_precision50_2612_mean": round(float(np.mean([e["final_precision50_2612"] for e in eps])), 4),
            "final_ndcg50_2612_mean": round(float(np.mean([e["final_ndcg50_2612"] for e in eps])), 4),
            "final_clinical_hits_at_50_mean": round(float(np.mean([e["final_clinical_hits_at_50"] for e in eps])), 2),
            "final_new_2612_hits_at_50_mean": round(float(np.mean([e["final_new_2612_hits_at_50"] for e in eps])), 2),
            "final_witness_precision_mean": round(float(np.mean([e["final_witness_precision"] for e in eps])), 4),
            "final_top50_witness_precision_mean": round(float(np.mean([e["final_top50_witness_precision"] for e in eps])), 4),
            "min_coverage_all_seeds": round(float(min(e["min_coverage"] for e in eps)), 4),
            "max_coverage_all_seeds": round(float(max(e["max_coverage"] for e in eps)), 4),
            "mean_coverage_all_seeds": round(float(np.mean([e["mean_coverage"] for e in eps])), 4),
            "mean_under_coverage": round(float(np.mean([e["mean_under_coverage"] for e in eps])), 4),
            "mean_worst_stratum_under_coverage": round(float(np.mean([e["mean_worst_stratum_under_coverage"] for e in eps])), 4),
            "mean_worst_group_gap": round(float(np.mean([e["mean_worst_group_gap"] for e in eps])), 4),
            "final_group_coverages_mean": rc[-1]["group_coverages_mean"],
            "round_curves": rc,
        }

    merged = {
        "gate": base["gate"],
        "disease": base["disease"],
        "beta_nll": base["beta_nll"],
        "diversity_rho": base["diversity_rho"],
        "esm2_pca_dim": base["esm2_pca_dim"],
        "seeds": seeds,
        "elapsed_sec": round(elapsed, 2),
        "peak_vram_gb": round(vram, 4),
        "peak_rss_gb": round(rss, 4),
        "device": base["device"],
        "world_model_audit": wm_audits,
        "aggregate_by_policy": agg,
        "per_seed_results": all_seeds,
    }
    out_path.write_text(json.dumps(merged, indent=2))
    return merged


def summarize_disease(res: dict, target: str = "cefw_v4_ecsc_cal") -> dict:
    seeds = [str(s) for s in res["seeds"]]
    if target not in res["aggregate_by_policy"]:
        target = "cefw_v4_ecsc"
    baselines = [
        "random", "entropy", "entropy_div", "bald", "jepa", "go_cbed",
        "cefw_v4_disc_amb", "cefw_v4_ecsc_det", "cefw_v4_ecsc_nodiv", "cefw_v4_ecsc",
    ]
    baselines = [b for b in baselines if b != target]
    metrics = [
        "aussc_jaccard50", "aussc_kendall50", "final_jaccard50",
        "final_top50_witness_precision", "final_precision50_2612", "final_ndcg50_2612",
    ]
    comps = {}
    for b in baselines:
        if b not in res["aggregate_by_policy"]:
            continue
        comps[b] = {}
        for m in metrics:
            a_v = np.array([res["per_seed_results"][s]["policies"][target][m] for s in seeds], dtype=np.float64)
            b_v = np.array([res["per_seed_results"][s]["policies"][b][m] for s in seeds], dtype=np.float64)
            comps[b][m] = paired_stats(a_v, b_v)

    wa = res["world_model_audit"]
    ac = {
        "ens_delta_r10_vs_jepa": paired_stats(
            np.array([x["ens_val"]["recall_at_10"] for x in wa]),
            np.array([x["jepa_val"]["recall_at_10"] for x in wa]),
        ),
        "ens_rho_vs_jepa": paired_stats(
            np.array([x["ens_val"]["spearman_rho"] for x in wa]),
            np.array([x["jepa_val"]["spearman_rho"] for x in wa]),
        ),
        "ens_rmse_vs_det": paired_stats(
            np.array([x["ens_val"]["delta_rmse"] for x in wa]),
            np.array([x["det_val"]["delta_rmse"] for x in wa]),
        ),
        "err_sigma_pearson_mean": round(float(np.mean([x["ens_val"]["err_sigma_pearson"] for x in wa])), 4),
        "err_sigma_spearman_mean": round(float(np.mean([x["ens_val"]["err_sigma_spearman"] for x in wa])), 4),
    }
    sm = [res["per_seed_results"][s]["scorer_metrics"] for s in seeds]
    out_summary = {
        "disease": res["disease"],
        "n_seeds": len(seeds),
        "val_auroc_mean": round(float(np.mean([x["val_auroc"] for x in sm])), 4),
        "val_auroc_std": round(_safe_std([x["val_auroc"] for x in sm], ddof=1), 4),
        "val_auprc_mean": round(float(np.mean([x["val_auprc"] for x in sm])), 4),
        "world_model_audit": ac,
        "paired_vs_baselines": comps,
    }
    apply_multiple_testing_correction({res["disease"]: out_summary})
    return out_summary


def main() -> int:
    if len(sys.argv) < 2:
        print(
            "Usage: compute_v4_rigor_stats.py merge <out.json> <c1.json> ... "
            "| stats <t2d.json> <ad.json> "
            "| --check-provenance [summary.json ...]"
        )
        return 1
    cmd = sys.argv[1]
    if cmd == "--check-provenance":
        target_paths = (
            [Path(p) for p in sys.argv[2:]]
            if len(sys.argv) > 2
            else [REPORTS / "v4_rigor_stats_summary.json"]
        )
        ok, errs_map = check_provenance_files(target_paths)
        for path_str, errs in errs_map.items():
            if errs:
                print(f"[FAIL] {path_str}:", file=sys.stderr)
                for msg in errs[:10]:
                    print(f"  - {msg}", file=sys.stderr)
                if len(errs) > 10:
                    print(f"  ... and {len(errs) - 10} more error(s)", file=sys.stderr)
            else:
                print(f"[PASS] {path_str}")
        return 0 if ok else 1
    if cmd == "merge":
        out = Path(sys.argv[2])
        chunks = [Path(x) for x in sys.argv[3:]]
        merged = merge_chunks(chunks, out)
        print(f"Merged {len(chunks)} chunks -> {out} ({len(merged['seeds'])} seeds, {merged['elapsed_sec']:.1f}s)")
    elif cmd == "stats":
        summary = {}
        input_paths = [Path(p_str) for p_str in sys.argv[2:]]
        for p in input_paths:
            d = json.loads(p.read_text())
            s = summarize_disease(d)
            summary[d["disease"]] = s
        apply_multiple_testing_correction(summary)
        for d_name, s in summary.items():
            if d_name == "provenance" or not isinstance(s, dict):
                continue
            print(f"\n=== {d_name.upper()} ({s['n_seeds']} seeds) valAUC={s['val_auroc_mean']:.4f} ===")
            print("  WM:", s["world_model_audit"])
            for b, bm in s["paired_vs_baselines"].items():
                aj = bm["aussc_jaccard50"]
                tw = bm["final_top50_witness_precision"]
                p50 = bm["final_precision50_2612"]
                print(
                    f"  vs {b:18s} | AUSSC_J {aj['mean_a']:.4f} vs {aj['mean_b']:.4f} (d={aj['mean_diff']:+.4f}, p={aj['wilcoxon_p']:.5f}, bh={aj['wilcoxon_p_bh']:.5f}, {aj['wtl']}) | "
                    f"t50W {tw['mean_a']:.4f} vs {tw['mean_b']:.4f} (p={tw['wilcoxon_p']:.5f}, bh={tw['wilcoxon_p_bh']:.5f}) | "
                    f"P@50 {p50['mean_a']:.4f} vs {p50['mean_b']:.4f} (p={p50['wilcoxon_p']:.5f}, bh={p50['wilcoxon_p_bh']:.5f})"
                )
        summary["provenance"] = build_provenance(
            script_name="cefw_act/scripts/compute_v4_rigor_stats.py",
            input_files=input_paths,
        )
        out_p = REPORTS / "v4_rigor_stats_summary.json"
        out_p.write_text(json.dumps(summary, indent=2))
        print(f"\nSaved {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
