# CEFW-Act — Counterfactual Edge-Flip World Model with Calibrated Witness Acquisition

Complete code, configurations, open-data overlays, experimental JSON artifacts, publication figures, executed Kaggle T4 notebooks, and full research report for **CEFW-Act** across Synthetic, Type 2 Diabetes (T2D), and Alzheimer's Disease (`MONDO_0004975`, `AD-NS`) benchmarks.

## Start Here
- **Full report:** `reports/final_cefw_report.md` (Section 11 contains the single locked canonical 30-seed reference for Table 1 [T2D] and Table 2 [AD-NS], nominal $\alpha = 0.10, \gamma = 0.80$, plus the Coverage–Shortlist Pareto appendix).
- **Headline figure:** `reports/v4_canonical_locked_summary.png`
- **All other key figures:**
  - `reports/v4_surgical_g2_g3.png` — AD $h_\psi$ self-count shortcut audit & G3 recovery
  - `reports/v4_pillar_ablation_curves.png` — v4 stepwise pillar ablations
  - `reports/v4_coverage_and_clinical.png` — Mondrian+TV coverage & boundary witness efficiency
  - `reports/cefw_cross_disease_rigor.png` — Prior 15-seed v3.2 T2D + AD rigor figures
  - `reports/acquisition_curves.png`, `reports/coverage_drift.png`, `reports/jepa_collapse_audit.png` — Synthetic Stage 2
  - `reports/stage3_proxy_replay.png`, `reports/stage3_v3_comparison.png`, `reports/stage3_v3_1_comparison.png` — Stage 3 ablations

## Directory Layout
```text
cefw_act/
├── README.md
├── requirements.txt
├── configs/                 # YAML configs (synthetic & proxy replay)
├── data/                    # Synthetic oracle, 2-hop ego cache, T2D/AD/v4 proxy replay oracles
├── models/                  # ChannelDecoupledSignedHGT, CEFW world model + M=5 beta-NLL ensemble,
│                            # EMA Graph-JEPA & GO-CBED baselines, tissue-matched replay dataset
├── acquisition/             # Non-exchangeable Mondrian+TV / MVCP conformal shortlist & E-CSC policy
├── scripts/                 # Stage 1-3, v4 gates, surgical audit, canonical locked runner & plotters
├── reports/                 # final_cefw_report.md, diagnoses, verdicts, all JSON logs & PNG figures
├── cache/                   # Compact open-data overlays included for offline inspection:
│   ├── faim_overlays/       # T2D OT 26.09->26.12, eQTL r8 SuSiE edges, Pan-UKBB EUR/CSA, gnomAD v4.1
│   ├── ad_overlays/         # AD OT 26.09->26.12 (incl. v4 26.12 refresh), AD eQTL 8 brain/myeloid studies
│   ├── esm2_650m/           # Precomputed UniProt reviewed human ESM-2 650M float16 embeddings (7,700x1280)
│   ├── primekg_meta/        # PrimeKG nodes.csv + README.txt (see note below for edges.csv)
│   └── gtex_v10_median_tpm.gct.gz  # GTEx v10 median TPM (68 tissues)
└── kaggle_*/                # Notebook definitions & executed Kaggle Tesla T4 logs/notebooks
```

## External Data Note (No Secrets Included)
- `kaggle.json` and any credentials are **deliberately excluded** from this archive.
- PrimeKG `edges.csv` (~900 MB raw) is not bundled to keep the archive compact; download it from the open Harvard Dataverse release (`https://doi.org/10.7910/DVN/IXA7BM`, CC0 1.0) or the Kaggle mirror `huynhnhuthuyk18hcm/primekg` and place it alongside `cache/primekg_meta/nodes.csv`.
- All other compact open-data overlays (eQTL Catalogue r8, Open Targets `26.09 -> 26.12`, Pan-UKBB EUR/CSA, gnomAD v4.1, GTEx v10 median TPM, and ESM-2 650M human embeddings) are bundled directly under `cache/`.

## Key Canonical Result Artifacts
- `reports/canon_t2d_15seed.json` — Locked 15-seed T2D artifact (all 10 policies + conformal traces, `0.2687 GB` VRAM)
- `reports/canon_ad_15seed.json` — Locked 15-seed AD-NS artifact (all 10 policies + symmetric `[9, 43, 94, 128]` mask + conformal traces, `0.2537 GB` VRAM)
- `reports/canonical_locked_summary.json` — Aggregated Tables 1–2, paired Wilcoxon / 10k bootstrap CIs, replay & `T_scorer` invariance checks, and Appendix Pareto grid

## Reproducing Analysis Locally (CPU, Seconds)
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Recompute Tables 1-2, paired statistics, Pareto sweep, and canonical figure from locked JSONs:
python scripts/analyze_canonical_locked.py

# Recompute surgical G2 audit, G3 conformal sweep, and surgical 2x2 figure:
python scripts/analyze_g2_surgical.py
python scripts/eval_g3_conformal_sweep.py
python scripts/generate_surgical_figures.py
```

## Re-Running the Locked Canonical Benchmark (GPU Recommended, ~25 min/disease on Tesla T4)
```bash
export CEFW_OVERLAY_DIR=$PWD/cache/faim_overlays
export CEFW_AD_OVERLAY_DIR=$PWD/cache/ad_overlays
export CEFW_PRIMEKG_DIR=/path/to/primekg   # folder containing nodes.csv and edges.csv
export CEFW_GTEX_PATH=$PWD/cache/gtex_v10_median_tpm.gct.gz
export CEFW_ESM2_DIR=$PWD/cache/esm2_650m

python scripts/run_canonical_locked.py --disease t2d --seeds 42,123,2026 --out-name canon_t2d_check.json
python scripts/run_canonical_locked.py --disease ad  --seeds 42,123,2026 --out-name canon_ad_check.json
```
*(Or use `scripts/make_canonical_kaggle_nb.py` to package chunked Kaggle Tesla T4 notebooks.)*
