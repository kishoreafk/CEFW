# CEFW — Causal Edit-Flow World Model

> **Anti-Goodhart Scientific Closure (`main@3e1d0f2`)**: **Iterative T2D/AD-NS hyperparameter tuning is permanently halted.** All locked results below reflect **Phase 1** (`main@e73824e`, PR #72: non-sharpening LOTO `loto_t_nn_min=1.0`, matched neural baseline budgets `jepa=35` / `go_cbed=30`, Capped + Uncapped 15-seed Dual-T4 closure), **Phase 2** (`main@8aaa17f`, PR #73: zero-error read-only conformal Pareto replay `max_replay_err = 0.0` & Top-50 witness audit), **Phase 3** (`main@3e1d0f2`, PRs #74–#76: single-shot blind external validation on **Inflammatory Bowel Disease [IBD]** with **zero hyperparameter edits**), and **Phase 4** (reproducible camera-ready bundle & figures under [`reports/`](reports/camera_ready_tables.md)).

**CEFW** (*Causal Edit-Flow World Model*) is a zero-leakage active experimental design and counterfactual world-modeling framework for **multi-tissue and cross-ancestry functional genomics (eQTL/GWAS) active evidence acquisition**, evaluated on locked 15-seed **Type 2 Diabetes (T2D)** and **Alzheimer's Disease / Neurodegeneration (AD-NS)** benchmarks and validated single-shot on **Blind Inflammatory Bowel Disease (IBD: `MONDO_0005265` + IBDverse `QTS000045`, PMID 42236949)** to inform downstream wet-lab (e.g., CRISPR/perturbation) validation.

Given an observed multi-tissue biological graph $G_0$ (PrimeKG + GTEx/eQTL/Open Targets overlays), CEFW:
1. Scores candidate disease genes with a calibrated structural/graph base scorer (`SignedHGTScorer` + `SIGN-MLP` + `StructuralGBDT`).
2. Predicts counterfactual edge-edit outcomes ($o \in \{-1, 0, +1\}$) and scorer logit shifts ($\Delta\eta$) on held-out tissues ($U_0$) using a 5-member probabilistic world-model ensemble with **non-sharpening Leave-One-Tissue-Out (LOTO)** decoupled calibration (`loto_t_nn_min = 1.0`).
3. Selects high-value functional genomics eQTL/tissue queries via **Expected Conformal-Shortlist Crossing (E-CSC)** active acquisition with submodular gene-diversity batching and **PAC / Mondrian conformal shortlist coverage** guarantees.

---

## Camera-Ready Live Dashboard (Phases 1–3, 15-Seed Dual-T4)

All numbers below match [`reports/camera_ready_summary.json`](reports/camera_ready_summary.json) and [`reports/camera_ready_tables.md`](reports/camera_ready_tables.md) verbatim under matched baseline budgets (`jepa_baseline.epochs=35`, `go_cbed_baseline.epochs=30`, `world_model.epochs=30`), non-sharpening LOTO (`loto_t_nn_min=1.0`), and **0 hyperparameter edits** on Blind IBD.

### 1. Cross-Disease Acquisition, World Model, Runtime & Calibration Summary

| Disease & Regime | Commit | Base AUROC | Round-0 J@50 | $\Delta\eta$ RMSE (`std`) | **`delta_nRMSE`** | CEFW R@10 vs. JEPA (35ep) (`ΔR@10`, W/T/L) | $U_0$ ECE$_{3c}$ *(raw)* | `min_cell_cov` | **CEFW AUSSC** | **CEFW Final J@50** | **Paired CEFW − Entropy** (Wilcoxon *p*, W/T/L) | Standalone / Full Runtime |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **T2D — Capped** | `e73824e` | `0.7400` | `0.7711 ± 0.0617` | `0.0674` (`0.1624`) | **`0.4176`** | `0.9222` vs. `0.6413` (**`+0.2809`**, `15/0/0`) | `0.0356` *(`0.0421`)* | `0.9713` | **`0.7984 ± 0.0497`** | **`0.8250 ± 0.0662`** | **`+0.0469`** (*p*=`0.00189`, `12W/1T/2L`) | `1081.57s` / `1291.34s` |
| **T2D — Uncapped** | `e73824e` | `0.7219` | `0.7899 ± 0.0591` | `0.0966` (`0.1542`) | **`0.6331`** | `0.9126` vs. `0.6438` (**`+0.2688`**, `15/0/0`) | `0.0356` *(`0.0366`)* | `0.9676` | **`0.8438 ± 0.0548`** | **`0.9059 ± 0.0652`** | **`+0.0405`** (*p*=`0.000854`, `14W/0T/1L`) | `1044.19s` / `1235.52s` |
| **AD-NS — Capped** | `e73824e` | `0.6603` | `0.9414 ± 0.0404` | `0.0414` (`0.0755`) | **`0.5171`** | `0.9932` vs. `0.8558` (**`+0.1374`**, `15/0/0`) | `0.0668` *(`0.0683`)* | `0.9448` | **`0.9868 ± 0.0093`** | **`1.0000 ± 0.0000`** | **`+0.0167`** (*p*=`0.00664`, `10W/4T/1L`) | `836.33s` / `995.13s` |
| **AD-NS — Uncapped** | `e73824e` | `0.6591` | `0.9190 ± 0.0390` | `0.0445` (`0.0837`) | **`0.5077`** | `0.9927` vs. `0.8558` (**`+0.1369`**, `15/0/0`) | `0.0644` *(`0.0660`)* | `0.9459` | **`0.9804 ± 0.0141`** | **`0.9974 ± 0.0098`** | **`+0.0243`** (*p*=`0.00177`, `14W/0T/1L`) | `826.29s` / `976.38s` |
| **Blind IBD — Capped** *(0 HP edits)* | `3e1d0f2` | `0.7012 ± 0.0383` | `0.8735 ± 0.0404` | `0.0543` (`0.1052`) | **`0.5132`** | `0.9692` vs. `0.7636` (**`+0.2057`**, `15/0/0`) | `0.1029` *(`0.1008`)* | `0.9209` | **`0.9394 ± 0.0283`** | **`0.9819 ± 0.0277`** | **`+0.0366`** (*p*=`0.00147`, `13W/2T/0L`) | `765.94s` / `924.38s` |
| **Blind IBD — Uncapped** *(0 HP edits)* | `3e1d0f2` | `0.6992 ± 0.0398` | `0.8388 ± 0.0702` | `0.0525` (`0.1081`) | **`0.4951`** | `0.9703` vs. `0.7636` (**`+0.2067`**, `15/0/0`) | `0.1031` *(`0.0975`)* | `0.9303` | **`0.9048 ± 0.0561`** | **`0.9492 ± 0.0467`** | **`+0.0313`** (*p*=`0.000854`, `12W/0T/3L`) | `767.81s` / `919.19s` |

> **Honest Blind IBD Calibration Audit**: Blind IBD exhibits a higher held-out calibration error (`U0 ECE_3c = 0.1029`, raw `0.1008`) than T2D (`0.0356`) and AD-NS (`0.0668`) because $G_0$ is composed of bulk GTEx tissues (`40,611` edges across 4 tissues) while $U_0$ consists primarily of single-cell IBDverse `QTS000045` immune eQTLs (`48,232` edges across 10 cell types). Non-sharpening LOTO stays conservative (`LOTO T_nn = 1.0469`), and PAC-Mondrian preserves valid coverage (`min_cell_cov = 0.9209 >= 0.90`).

### 2. Full 6-Policy Comparison (Locked Capped & Uncapped, 15 Seeds)

| Disease & Regime | Round-0 J@50 | Random (AUSSC / SL) | Entropy (AUSSC / SL) | BALD (AUSSC / SL) | GO-CBED (AUSSC / SL) | EMA-JEPA (AUSSC / SL) | **CEFW (AUSSC / Final J@50 / SL)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **T2D (Capped)** | `0.7711` | `0.7716` / `287.22` | `0.7515` / `292.22` | `0.7616` / `287.35` | `0.7677` / `284.97` | `0.7583` / `290.51` | **`0.7984`** / **`0.8250`** / `294.83` |
| **T2D (Uncapped)** | `0.7899` | `0.7875` / `292.87` | `0.8033` / `294.77` | `0.7931` / `294.79` | `0.7877` / `292.81` | `0.7937` / `294.45` | **`0.8438`** / **`0.9059`** / `295.81` |
| **AD-NS (Capped)** | `0.9414` | `0.9534` / `279.28` | `0.9701` / `279.87` | `0.9647` / `279.09` | `0.9526` / `278.23` | `0.9508` / `279.70` | **`0.9868`** / **`1.0000`** / `277.88` |
| **AD-NS (Uncapped)** | `0.9190` | `0.9309` / `281.42` | `0.9561` / `279.71` | `0.9488` / `280.63` | `0.9387` / `278.82` | `0.9335` / `280.55` | **`0.9804`** / **`0.9974`** / `279.08` |
| **Blind IBD (Capped)** | `0.8735` | `0.8802` / `274.57` | `0.9028` / `273.76` | `0.8977` / `273.30` | `0.8776` / `273.40` | `0.8819` / `273.80` | **`0.9394`** / **`0.9819`** / `273.21` |
| **Blind IBD (Uncapped)** | `0.8388` | `0.8524` / `276.28` | `0.8735` / `277.03` | `0.8673` / `276.89` | `0.8522` / `275.70` | `0.8520` / `278.29` | **`0.9048`** / **`0.9492`** / `277.02` |

### 3. Phase 2 Read-Only Conformal Efficiency–Coverage Pareto (`max_replay_err = 0.0`)

Verified via exact read-only CPU replay over locked Phase 1 traces (`15 seeds × 5 rounds`, `max_replay_err = 0.000000e+00`, full 8-point tables in [`reports/camera_ready_tables.md`](reports/camera_ready_tables.md)):

| Recommended Operating Point | Disease | Marginal Cov | Worst-Stratum Final Cov | Min Cell Cov | Mean SL Size (/350) | % Ambiguous | Singleton Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tight Nominal (`gamma=0.80`)** | T2D | `0.9109` | `0.9008` | `0.8686` | `191.14` | `52.17%` | `47.83%` |
| **Tight Nominal (`gamma=0.80`)** | AD-NS | `0.8988` | `0.8932` | `0.8514` | `228.28` | `62.72%` | `37.28%` |
| **Conservative PAC (`delta=0.012, gamma=0.80`)** | T2D | `0.9763` | `0.9713` | `0.9543` | `294.83` | `83.78%` | `16.22%` |
| **Conservative PAC (`delta=0.012, gamma=0.80`)** | AD-NS | `0.9458` | `0.9448` | `0.9171` | `277.88` | `78.17%` | `21.83%` |

---

## Camera-Ready Figures (`reports/figures/`)

All four 300-DPI figures are deterministically generated via `python3 -m cefw_act.scripts.build_camera_ready_bundle`:

### Figure 1 — Cross-Disease 6-Policy Acquisition (T2D & AD-NS, Capped vs. Uncapped)
![Figure 1: Cross-Disease 6-Policy Active Acquisition](reports/figures/fig1_acquisition_dualview.png)

### Figure 2 — Anti-Collapse World-Model Retrieval (`Recall@10`) & Scale-Normalized `delta_nRMSE`
![Figure 2: Anti-Collapse Retrieval and Counterfactual Shift Error](reports/figures/fig2_anticollapse_and_nrmse.png)

### Figure 3 — Phase 2 Read-Only Conformal Efficiency–Coverage Pareto Frontier (`max_replay_err = 0.0`)
![Figure 3: Conformal Efficiency-Coverage Pareto Frontier](reports/figures/fig3_conformal_pareto.png)

### Figure 4 — Single-Shot Blind External Validation on IBD (`MONDO_0005265` + IBDverse `QTS000045`)
![Figure 4: Single-Shot Blind External Validation on IBD](reports/figures/fig4_blind_ibd_generalization.png)

---

## Documentation & Artifacts

- **Camera-Ready Tables & Audit**: [`reports/camera_ready_tables.md`](reports/camera_ready_tables.md) — Provenance lock, Tables 1–4 (including Top-50 witness gene case studies), and honest bulk-to-scRNA calibration audit.
- **Machine-Readable Summary Payload**: [`reports/camera_ready_summary.json`](reports/camera_ready_summary.json) — All 6 verified 15-seed runs, Phase 2 Pareto frontier, witness case studies, and IBD overlay integrity manifest.
- **Full Results & Architecture History**: [`docs/RESULTS_AND_ARCHITECTURE_HISTORY.md`](docs/RESULTS_AND_ARCHITECTURE_HISTORY.md) — Complete Camera-Ready Scientific Closure (Phases 1–4), v1–v25 trajectory, Stage 1 & Stage 2 verification gates, and zero-leakage architecture.
- **Locked Canonical Config**: [`cefw_act/configs/canonical_locked.yaml`](cefw_act/configs/canonical_locked.yaml) (frozen; zero edits across Phases 2–4).
- **Kaggle Dual-T4 Evaluation Notebooks**:
  - T2D 15-Seed Canonical Benchmark: [`cefw-canonical-t2d-15-seed-t4x2`](https://www.kaggle.com/code/kishore00afk/cefw-canonical-t2d-15-seed-t4x2)
  - AD-NS 15-Seed Canonical Benchmark: [`cefw-canonical-ad-ns-15-seed-t4x2`](https://www.kaggle.com/code/kishore00afk/cefw-canonical-ad-ns-15-seed-t4x2)

---

## Quick Start: Reproducing Bundle, Tests & Evaluation

```bash
# 1. Regenerate all camera-ready artifacts (summary JSON, tables MD, 4x 300-DPI PNGs) deterministically
python3 -m cefw_act.scripts.build_camera_ready_bundle

# 2. Syntax & import check
python3 -m compileall -q cefw_act tests

# 3. Run full test suite (thread-capped for deterministic CPU execution)
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -m pytest -q --strict-markers

# 4. Run zero-leakage, camera-ready & split-integrity guards under Python -O mode
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -O -m pytest -q \
  tests/test_camera_ready_guards.py \
  tests/test_ibd_oracle_leakage.py \
  tests/test_inductive_and_split_isolation.py \
  tests/test_models_and_acquisition_guards.py \
  tests/test_split_guards_and_replay_isolation.py \
  tests/test_split_verifier.py \
  tests/test_temporal_universe_and_version_guard.py \
  tests/test_track1b_leakage_isolation.py

# 5. Run locked 15-seed Dual-T4 canonical benchmark (requires dataset overlays & CUDA GPUs)
PYTHONPATH=. python3 cefw_act/scripts/run_canonical_locked.py \
  --config cefw_act/configs/canonical_locked.yaml \
  --disease t2d --seeds 42,123,2026 --out-name canon_t2d.json --num-gpus 2
```
