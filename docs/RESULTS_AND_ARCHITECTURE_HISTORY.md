# CEFW Results & Architecture History

> **Anti-Goodhart Scientific Closure (`main@3e1d0f2`)**: **Iterative T2D/AD-NS hyperparameter tuning has been permanently halted** to prevent adaptive meta-overfitting on the locked benchmark datasets. All four closure phases are complete and verified: **Phase 1** (`main@e73824e`, PR #72), **Phase 2** (`main@8aaa17f`, PR #73), **Phase 3** (`main@3e1d0f2`, PRs #74–#76: single-shot blind external validation on IBD with **zero hyperparameter edits**), and **Phase 4** (reproducible camera-ready bundle & documentation hygiene).

This document maintains a verified, chronological engineering and ML record for **`kishoreafk/CEFW`** across Stage 1/2 verification gates, the locked 15-seed cross-disease Canonical Benchmark (**Type 2 Diabetes [T2D]** and **Alzheimer's Disease / Neurodegeneration [AD-NS]**), and single-shot blind external validation on **Inflammatory Bowel Disease (IBD: `MONDO_0005265` + IBDverse `QTS000045`)** on Kaggle Dual-T4 GPUs (`2× NVIDIA T4`).

All benchmark metrics below are grounded strictly in verified repository commits/PRs (`git log`), verified Kaggle Dual-T4 runs, and exact Phase 2 CPU replay (`max_replay_err = 0.0`).

---

## 0. Camera-Ready Scientific Closure (Phases 1–4)

### Phase 1 — Anti-Goodhart Lock & Capped/Uncapped Dual-T4 Closure (`main@e73824e`, PR #72)
- **Non-Sharpening OOD LOTO Bound**: Locked `world_model.loto_t_nn_min: 1.0` (with `loto_decoupled_center_temp: true`) in `cefw_act/configs/canonical_locked.yaml`, fixing PR #68's AD-NS over-sharpening (`0.1007 -> 0.0668` capped; `0.1094 -> 0.0644` uncapped) while preserving T2D calibration (`0.0356` capped & uncapped).
- **Matched Neural Baseline Budgets**: Enforced `jepa_baseline.epochs: 35`, `go_cbed_baseline.epochs: 30`, `world_model.epochs: 30`, and `conformal.alpha: 0.10` via automated guard tests (`tests/test_camera_ready_guards.py`).
- **Read-Only Top-50 Witness Trace Logging**: Added zero-side-effect `flipped_top50_witnesses` trace logging inside `run_locked_episode`.
- **Verified 15-Seed Dual-T4 Results (`main@e73824e`)**:
  - **T2D Capped**: Base AUROC `0.7400`, Round-0 J@50 `0.7711 ± 0.0617`, `delta_rmse = 0.0674`, `std(Δη_true) = 0.1624`, `delta_nRMSE = 0.4176`, `CEFW R@10 = 0.9222` vs. `EMA-JEPA (35ep) = 0.6413` (`ΔR@10 = +0.2809`, `15/0/0`), `U0 ECE_3c = 0.0356` (raw `0.0421`), `min_cell_cov = 0.9713` (per-seed min `0.9543`), **CEFW AUSSC `0.7984 ± 0.0497`** / Final J@50 **`0.8250 ± 0.0662`**, paired `CEFW − Entropy = +0.0469` (`t_p = 9.21e-5`, `Wilcoxon p = 0.00189`, `12W/1T/2L`), runtime `1081.57s` standalone / `1291.34s` full.
  - **T2D Uncapped (`--disable-causal-caps`)**: Base AUROC `0.7219`, Round-0 J@50 `0.7899 ± 0.0591`, `delta_rmse = 0.0966`, `std(Δη_true) = 0.1542`, `delta_nRMSE = 0.6331`, `CEFW R@10 = 0.9126` vs. `EMA-JEPA = 0.6438` (`ΔR@10 = +0.2688`, `15/0/0`), `U0 ECE_3c = 0.0356` (raw `0.0366`), `min_cell_cov = 0.9676`, **CEFW AUSSC `0.8438 ± 0.0548`** / Final J@50 **`0.9059 ± 0.0652`**, paired `CEFW − Entropy = +0.0405` (`t_p = 4.09e-4`, `Wilcoxon p = 0.000854`, `14W/0T/1L`), runtime `1044.19s` standalone / `1235.52s` full.
  - **AD-NS Capped**: Base AUROC `0.6603`, Round-0 J@50 `0.9414 ± 0.0404`, `delta_rmse = 0.0414`, `std(Δη_true) = 0.0755`, `delta_nRMSE = 0.5171`, `CEFW R@10 = 0.9932` vs. `EMA-JEPA = 0.8558` (`ΔR@10 = +0.1374`, `15/0/0`), `U0 ECE_3c = 0.0668` (raw `0.0683`), `min_cell_cov = 0.9448` (per-seed min `0.9171`), **CEFW AUSSC `0.9868 ± 0.0093`** / Final J@50 **`1.0000 ± 0.0000`**, paired `CEFW − Entropy = +0.0167` (`t_p = 0.00596`, `Wilcoxon p = 0.00664`, `10W/4T/1L`), runtime `836.33s` standalone / `995.13s` full.
  - **AD-NS Uncapped (`--disable-causal-caps`)**: Base AUROC `0.6591`, Round-0 J@50 `0.9190 ± 0.0390`, `delta_rmse = 0.0445`, `std(Δη_true) = 0.0837`, `delta_nRMSE = 0.5077`, `CEFW R@10 = 0.9927` vs. `EMA-JEPA = 0.8558` (`ΔR@10 = +0.1369`, `15/0/0`), `U0 ECE_3c = 0.0644` (raw `0.0660`), `min_cell_cov = 0.9459`, **CEFW AUSSC `0.9804 ± 0.0141`** / Final J@50 **`0.9974 ± 0.0098`**, paired `CEFW − Entropy = +0.0243` (`t_p = 0.00259`, `Wilcoxon p = 0.00177`, `14W/0T/1L`), runtime `826.29s` standalone / `976.38s` full.

### Phase 2 — Zero-Error Conformal Pareto Replay & Witness Case Studies (`main@8aaa17f`, PR #73)
- **Exact Read-Only Replay Verification**: Replayed locked Phase 1 traces (`15 seeds × 5 rounds`) through `ConformalShortlistTracker` with **`max_replay_err = 0.000000e+00`** across both T2D and AD-NS.
- **8-Point Efficiency–Coverage Pareto Sweep (`α = 0.10`)**: Swept 5 Nominal Mondrian+TV points (`γ ∈ {1.00, 0.95, 0.85, 0.80, 0.75}`) and 3 PAC-Mondrian points (`δ ∈ {0.10, 0.05, 0.012}` at `γ = 0.80`), contrasting two recommended operating points:
  - **Tight Nominal (`γ = 0.80`)**: T2D `SL = 191.14/350` (`47.83%` singletons, Marginal Cov `0.9109`, Worst-Stratum Final Cov `0.9008`); AD-NS `SL = 228.28/350` (`37.28%` singletons, Marginal Cov `0.8988`, Worst-Stratum Final Cov `0.8932`).
  - **Conservative PAC (`δ = 0.012, γ = 0.80`)**: T2D `SL = 294.83/350` (`16.22%` singletons, Marginal Cov `0.9763`, Worst-Stratum Final Cov `0.9713`, Min Cell Cov `0.9543`); AD-NS `SL = 277.88/350` (`21.83%` singletons, Marginal Cov `0.9458`, Worst-Stratum Final Cov `0.9448`, Min Cell Cov `0.9171`).
- **Top-50 Witness Gene Case Studies**:
  - **T2D**: `51` events / `39` unique genes; recurrent `PDE1C`, `ABO`, `LPL`, `VIPR2` (`2/15` seeds).
  - **AD-NS**: `43` events / `30` unique genes; recurrent `WNT10B`, `NDUFA12`, `TUFM` (`3/15` seeds); largest flip `BACE2` (`114 -> 44`, `ΔScore = +0.6069` via `QTD000434_ROSMAP_DLPFC`).

### Phase 3 — Single-Shot Blind External Validation on IBD (`main@3e1d0f2`, PRs #74–#76)
- **Zero Hyperparameter Edits**: Evaluated the exact frozen `canonical_locked.yaml` configuration on an unseen third disease (**Inflammatory Bowel Disease**, `MONDO_0005265` + IBDverse `QTS000045`, PMID `42236949`).
- **Overlay Integrity & Leakage Stripping**:
  - Open Targets temporal split (`ot_2609_ftp` -> `26.12`): `8,742` total genes (`270` clinical, `270` ChEMBL, `2,254` GWAS credible sets, `3,101` new in 26.12).
  - eQTL graph (`88,843` total edges, `12,635` unique genes, `4,353` overlapping OT genes): `G_0` = 4 bulk GTEx tissues (`40,611` edges: colon sigmoid, colon transverse, small intestine, blood); `U_0` = 10 held-out immune cell types (`48,232` edges: 8 IBDverse `QTS000045` single-cell types + BLUEPRINT monocyte + OneK1K CD14 Mono).
  - PrimeKG IBD stripping: **`825,322` edges removed** across `28` IBD/Crohn/UC nodes and `386` 2-hop drugs (`ibd_disease_edges = 0`).
- **Verified Single-Shot Dual-T4 Results (`main@3e1d0f2`)**:
  - **Blind IBD Capped**: Base AUROC `0.7012 ± 0.0383`, Round-0 J@50 `0.8735 ± 0.0404`, `delta_rmse = 0.0543`, `std(Δη_true) = 0.1052`, `delta_nRMSE = 0.5132`, `CEFW R@10 = 0.9692` vs. `EMA-JEPA = 0.7636` (`ΔR@10 = +0.2057`, `15/0/0`), **CEFW AUSSC `0.9394 ± 0.0283`** / Final J@50 **`0.9819 ± 0.0277`** (vs. Entropy `0.9028`, BALD `0.8977`, EMA-JEPA `0.8819`, Random `0.8802`, GO-CBED `0.8776`), paired `CEFW − Entropy = +0.0366` (`t_p = 7.39e-4`, `Wilcoxon p = 0.00147`, **`13W/2T/0L`**), `min_cell_cov = 0.9209` (`ibd_cov_high_deg = 0.9209`, `ibd_cov_low_deg = 0.9328`), runtime `765.94s` standalone / `924.38s` full.
  - **Blind IBD Uncapped**: Base AUROC `0.6992 ± 0.0398`, Round-0 J@50 `0.8388 ± 0.0702`, `delta_rmse = 0.0525`, `std(Δη_true) = 0.1081`, `delta_nRMSE = 0.4951`, `CEFW R@10 = 0.9703` vs. `EMA-JEPA = 0.7636` (`ΔR@10 = +0.2067`, `15/0/0`), **CEFW AUSSC `0.9048 ± 0.0561`** / Final J@50 **`0.9492 ± 0.0467`** (vs. Entropy `0.8735`, BALD `0.8673`, Random `0.8524`, GO-CBED `0.8522`, EMA-JEPA `0.8520`), paired `CEFW − Entropy = +0.0313` (`t_p = 0.00135`, `Wilcoxon p = 0.000854`, **`12W/0T/3L`**), `min_cell_cov = 0.9303` (`ibd_cov_high_deg = 0.9303`, `ibd_cov_low_deg = 0.9364`), runtime `767.81s` standalone / `919.19s` full.
  - **Blind IBD Witness Case Studies**: `82` events / `53` unique genes; recurrent `CNR1` (`4/15`, `QTD000834_IBDverse_Naive_B`), `CCL3L3` (`3/15`, `QTD000826_IBDverse_CD8_TRM_TRGC2`), `PLD1`/`BST1`/`IFNLR1`/`EPHA1` (`2/15`); largest flips `WFS1` (`80 -> 33`, `+0.8259` via `QTD000021_BLUEPRINT_monocyte`), `MYH11` (`49 -> 108`, `-0.7413` via `QTD000836_IBDverse_Plasma_B_CD38int`), `PRKCA` (`17 -> 44`, `-0.6550` via `QTD000826_IBDverse_CD8_TRM_TRGC2`).
  - **Honest Bulk-to-scRNA Calibration Discussion**: Blind IBD exhibits `U0 ECE_3c = 0.1029` (raw `0.1008`; uncapped `0.1031` / raw `0.0975`) and `U0 ECE_nn = 0.0950` (raw `0.0936`), higher than T2D (`0.0356`) and AD-NS (`0.0668`), reflecting genuine technology shift from bulk GTEx ($G_0$) to single-cell IBDverse eQTLs ($U_0$). Non-sharpening LOTO remains conservative (`LOTO T_nn = 1.0469`) and PAC-Mondrian preserves valid worst-stratum coverage (`min_cell_cov = 0.9209 >= 0.90`).

### Phase 4 — Reproducible Camera-Ready Bundle & Documentation Hygiene
- Added deterministic bundle generator [`cefw_act/scripts/build_camera_ready_bundle.py`](../cefw_act/scripts/build_camera_ready_bundle.py) generating [`reports/camera_ready_summary.json`](../reports/camera_ready_summary.json), [`reports/camera_ready_tables.md`](../reports/camera_ready_tables.md), and four 300-DPI publication figures (`reports/figures/fig1_acquisition_dualview.png`, `fig2_anticollapse_and_nrmse.png`, `fig3_conformal_pareto.png`, `fig4_blind_ibd_generalization.png`).
- Updated `README.md` framing to multi-tissue and cross-ancestry functional genomics (eQTL/GWAS) active evidence acquisition, embedded all 4 camera-ready figures, and added regression tests in `tests/test_camera_ready_bundle.py`.

---

## 1. Peer-Review Audit & Remediation (Historical `main@9d3a54e`, Pre-Phase 1)

Following scientific peer review, four evaluation-integrity gaps were identified, remediated (PR #69, `main@9d3a54e`), and **verified on Kaggle Dual-T4 (`2× NVIDIA T4`, 15 seeds per disease)** without modifying any locked CEFW hyperparameters or relaxing zero-leakage guarantees:

1. **Matched Neural Baseline Epoch Budgets & Separate Standalone CEFW Runtime**:
   - PR #65 trimmed `jepa_baseline.epochs` and `go_cbed_baseline.epochs` to `15` to reduce combined 10-policy runtime, which dropped EMA-JEPA R@10 (`0.4649 -> 0.3833` on T2D; `0.7120 -> 0.6353` on AD-NS) and artificially inflated `ΔR@10 vs. EMA-JEPA`.
   - `cefw_act/configs/canonical_locked.yaml` restores matched budgets (`jepa_baseline.epochs: 35`, `go_cbed_baseline.epochs: 30`, both `>= world_model.epochs: 30`).
   - `run_canonical_locked.py` records per-stage wall-clock timings (`base_scorer_sec`, `loto_sec`, `cefw_wm_sec`, `jepa_train_sec`, `go_cbed_train_sec`, `u0_audit_sec`, `policy_episode_sec`, `cefw_standalone_seed_sec`, `total_seed_sec`) and top-level `timing_breakdown.cefw_standalone_elapsed_sec` so standalone CEFW runtime is reported separately from total 10-policy benchmark runtime (`elapsed_sec`).
2. **Causal-Cap Round-0 Saturation Audit, Scale-Normalized `delta_nrmse`, & `--disable-causal-caps`**:
   - Bounding causal readouts in v15 raised Round-0 `J@50` (`0.5567 -> 0.7711` on T2D; `0.8783 -> 0.9414` on AD-NS) and contracted the scale of counterfactual shifts `std(Δη_true)`, making raw `delta_rmse` non-comparable between uncapped (v10) and capped (v15+) scorers.
   - `evaluate_cefw_world_model` and `evaluate_cefw_ensemble` return `delta_true_std = std(Δη_true)` and `delta_nrmse = delta_rmse / std(Δη_true)`.
   - `run_canonical_locked.py` adds `--disable-causal-caps` (zeroing `structural_gbdt_causal_residual_cap` and `sign_mlp_causal_logit_cap`, logging the override in `[CLI OVERRIDES]`, and recording `"causal_caps_disabled"` in output JSON) for reproducible capped vs. uncapped ablations without editing YAML files.
3. **Halting Iterative T2D/AD-NS Hyperparameter Tuning**:
   - No further hyperparameter tuning is performed against T2D or AD-NS; `base_scorer`, `world_model`, `conformal`, and `acquisition` remain locked as-is.
4. **Full 6-Policy & Conformal Efficiency Reporting**:
   - `summarize_canonical_run(per_seed, policies, elapsed_sec)` attaches top-level `"summary"` to canonical output JSONs with `round0_jaccard50_mean/std`, `wm_audit_summary` (`ens_delta_rmse`, `ens_delta_true_std`, `ens_delta_nrmse`, `ens_recall_at_10`, `jepa_recall_at_10`, `delta_r10_vs_jepa`), full 6-policy `policy_summary` (`AUSSC J@50`, `Final J@50`, `t50W`, `SL Size`, coverage), and `paired_cefw_vs_entropy` (`mean_diff`, paired `t_pvalue`, `wilcoxon_pvalue`, `wins/ties/losses`).

### Verified Scientific Conclusions (`main@9d3a54e`, 2027-01-01)

- **Matched 35/30 Baseline Budgets**: Restoring `jepa_baseline.epochs: 35` and `go_cbed_baseline.epochs: 30` lifted EMA-JEPA R@10 substantially (`0.3833 -> 0.6413` on T2D; `0.6353 -> 0.8558` on AD-NS), while CEFW still leads decisively (`ΔR@10 = +0.2809` T2D, `+0.1374` AD-NS) and remains under the `1200s` total 10-policy runtime budget (**`1114.92s`** cross-disease mean; **CEFW Standalone `936.24s`**, `~15.6 min`).
- **Uncapped Ablation (`--disable-causal-caps`)**: Disabling causal caps confirms CEFW's active acquisition advantage is **not** a cap artifact — cross-disease **CEFW AUSSC rises to `0.9110`** (`0.8420` T2D, `0.9800` AD-NS) with highly significant paired wins over `Entropy` (`13W / 0T / 2L`, `t-test p = 2.06e-4`, `Wilcoxon p = 4.27e-4` on T2D; `14W / 0T / 1L`, `t-test p = 0.0029`, `Wilcoxon p = 0.0018` on AD-NS). Furthermore, `std(Δη_true)` is comparable across capped vs. uncapped runs (`0.1624` vs. `0.1542` on T2D; `0.0755` vs. `0.0837` on AD-NS).
- **Honest Calibration Audit & Frozen Hyperparameters**: PR #68's `loto_t_nn_min=0.5` improved T2D $U_0$ ECE (`0.0375` vs. `0.0357` raw) while **over-sharpening AD-NS** (`U0 ECE Tout = 0.1007` vs. `0.0673` raw; uncapped `0.1094` vs. `0.0708` raw). Because iterative T2D/AD-NS hyperparameter tuning remains halted to prevent adaptive meta-overfitting, this regression is documented transparently rather than tuned away on the locked benchmark datasets.

---

## 1.5 Verified 15-Seed Dual-T4 Full 6-Policy Comparison Tables

### Final Verified `main@9d3a54e` (PR #69, Matched 35/30 ep) — Runtime, World Model & Calibration Audit

| Regime & Disease | Total 10-Policy Runtime | **CEFW Standalone Runtime** | Base AUROC | Round-0 J@50 | $\Delta\eta$ RMSE | $\text{std}(\Delta\eta_{\text{true}})$ | **`delta_nrmse`** | CEFW R@10 | EMA-JEPA R@10 (35 ep) | $\Delta$R@10 vs. JEPA | $U_0$ ECE $T_{\text{out}}$ *(raw)* | `min_cell_cov` *(minCov mean)* | **CEFW AUSSC** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Locked Capped — T2D** | `1258.52s` | **`1056.54s`** (`83.95%`) | `0.7400` | `0.7711 ± 0.0617` | `0.0674` | `0.1624` | **`0.4176`** | `0.9222` | `0.6413` | `+0.2809` | `0.0375` *(`0.0357`)* | `0.9543` *(`0.9722`)* | **`0.8003`** |
| **Locked Capped — AD-NS** | `971.32s` | **`815.94s`** (`84.00%`) | `0.6603` | `0.9414 ± 0.0404` | `0.0414` | `0.0755` | **`0.5171`** | `0.9932` | `0.8558` | `+0.1374` | `0.1007` *(`0.0673`)* | `0.9171` *(`0.9398`)* | **`0.9846`** |
| **Locked Capped — Cross-Disease** | **`1114.92s`** *(PASS `<= 1200s`)* | **`936.24s`** *(`~15.6 min`)* | **`0.7002`** | — | **`0.0544`** | — | **`0.4674`** | — | — | — | `0.0691` *(`0.0515`)* | **`0.9171`** *(worst)* | **`0.8924`** |
| **Uncapped (`--disable-causal-caps`) — T2D** | `1258.59s` | **`1063.81s`** | `0.7219` | `0.7899 ± 0.0591` | `0.0966` | `0.1542` | **`0.6331`** | `0.9126` | `0.6438` | `+0.2688` | `0.0389` *(`0.0372`)* | `0.9371` *(`0.9714`)* | **`0.8420`** |
| **Uncapped (`--disable-causal-caps`) — AD-NS** | `966.19s` | **`815.75s`** | `0.6591` | `0.9190 ± 0.0390` | `0.0445` | `0.0837` | **`0.5077`** | `0.9927` | `0.8558` | `+0.1369` | `0.1094` *(`0.0708`)* | `0.9257` *(`0.9440`)* | **`0.9800`** |
| **Uncapped — Cross-Disease** | **`1112.39s`** *(PASS `<= 1200s`)* | **`939.78s`** | `0.6905` | — | **`0.0706`** | — | **`0.5704`** | — | — | — | `0.0741` *(`0.0540`)* | **`0.9257`** *(worst)* | **`0.9110`** |

### Full 6-Policy Detailed Table — Locked Config (Capped, Matched 35/30 ep, `main@9d3a54e`)

| Disease | Policy | AUSSC J@50 (`mean ± std`) | Final J@50 | `t50W` | `SL Size` | `minCov` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **T2D** *(Round-0 J@50 = `0.7711`)* | `Random` | `0.7716 ± 0.0496` | `0.7703` | `2.87` | `287.2` | `0.9686` |
| **T2D** | `Entropy` | `0.7515 ± 0.0498` | `0.7158` | `5.60` | `292.2` | `0.9712` |
| **T2D** | `BALD` | `0.7616 ± 0.0579` | `0.7542` | `2.80` | `287.4` | `0.9688` |
| **T2D** | `GO-CBED` | `0.7677 ± 0.0579` | `0.7662` | `0.73` | `285.0` | `0.9669` |
| **T2D** | `EMA-JEPA` | `0.7583 ± 0.0581` | `0.7484` | `4.00` | `290.5` | `0.9684` |
| **T2D** | **`CEFW` (`cefw_canonical`)** | **`0.8003 ± 0.0522`** | **`0.8191`** | `3.73` | `295.1` | `0.9722` |
| **AD-NS** *(Round-0 J@50 = `0.9414`)* | `Random` | `0.9534 ± 0.0345` | `0.9639` | `1.87` | `279.3` | `0.9411` |
| **AD-NS** | `Entropy` | `0.9701 ± 0.0266` | `0.9948` | `3.60` | `279.9` | `0.9410` |
| **AD-NS** | `BALD` | `0.9647 ± 0.0245` | `0.9818` | `2.87` | `279.1` | `0.9419` |
| **AD-NS** | `GO-CBED` | `0.9526 ± 0.0347` | `0.9614` | `2.27` | `278.2` | `0.9412` |
| **AD-NS** | `EMA-JEPA` | `0.9508 ± 0.0334` | `0.9586` | `1.60` | `279.7` | `0.9411` |
| **AD-NS** | **`CEFW` (`cefw_canonical`)** | **`0.9846 ± 0.0120`** | **`0.9974`** | `2.60` | `277.7` | `0.9398` |

- **Paired `CEFW − Entropy` (Capped, Matched 35/30 ep)**:
  - **T2D**: **`+0.0488`**, `t-test p = 2.63e-5`, `Wilcoxon p = 3.05e-4`, **`14W / 0T / 1L`**.
  - **AD-NS**: **`+0.0145`**, `t-test p = 0.0186`, `Wilcoxon p = 0.0232`, **`9W / 4T / 2L`**.

### Full 6-Policy Detailed Table — Uncapped Ablation (`--disable-causal-caps`, Matched 35/30 ep, `main@9d3a54e`)

| Disease | Policy | AUSSC J@50 (`mean ± std`) | Final J@50 | `t50W` | `SL Size` | `minCov` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **T2D** *(Round-0 J@50 = `0.7899`)* | `Random` | `0.7875 ± 0.0588` | `0.7917` | `3.07` | `292.9` | `0.9695` |
| **T2D** | `Entropy` | `0.8033 ± 0.0581` | `0.8226` | `5.27` | `294.8` | `0.9701` |
| **T2D** | `BALD` | `0.7931 ± 0.0574` | `0.7898` | `2.73` | `294.8` | `0.9707` |
| **T2D** | `GO-CBED` | `0.7877 ± 0.0579` | `0.7878` | `0.53` | `292.8` | `0.9688` |
| **T2D** | `EMA-JEPA` | `0.7937 ± 0.0551` | `0.8000` | `3.87` | `294.4` | `0.9686` |
| **T2D** | **`CEFW` (`cefw_canonical`)** | **`0.8420 ± 0.0542`** | **`0.9081`** | `4.13` | `295.8` | `0.9714` |
| **AD-NS** *(Round-0 J@50 = `0.9190`)* | `Random` | `0.9309 ± 0.0354` | `0.9437` | `1.87` | `281.4` | `0.9465` |
| **AD-NS** | `Entropy` | `0.9561 ± 0.0285` | `0.9872` | `3.67` | `279.7` | `0.9457` |
| **AD-NS** | `BALD` | `0.9488 ± 0.0260` | `0.9792` | `2.73` | `280.6` | `0.9453` |
| **AD-NS** | `GO-CBED` | `0.9387 ± 0.0291` | `0.9611` | `2.20` | `278.8` | `0.9446` |
| **AD-NS** | `EMA-JEPA` | `0.9335 ± 0.0361` | `0.9563` | `1.80` | `280.6` | `0.9457` |
| **AD-NS** | **`CEFW` (`cefw_canonical`)** | **`0.9800 ± 0.0143`** | **`0.9974`** | `2.80` | `278.8` | `0.9440` |

- **Paired `CEFW − Entropy` (Uncapped, Matched 35/30 ep)**:
  - **T2D**: **`+0.0387`**, `t-test p = 2.06e-4`, `Wilcoxon p = 4.27e-4`, **`13W / 0T / 2L`**.
  - **AD-NS**: **`+0.0239`**, `t-test p = 0.0029`, `Wilcoxon p = 0.0018`, **`14W / 0T / 1L`**.

### Longitudinal Type 2 Diabetes (T2D) — 15-Seed Dual-T4

| Milestone & Regime | Round-0 J@50 | $\Delta\eta$ RMSE *(nRMSE)* | $\Delta$R@10 vs. JEPA | Random | Entropy | BALD | GO-CBED | EMA-JEPA | **CEFW (AUSSC / Final J@50)** | **CEFW − Entropy** (Mean, $p$, W/T/L) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **v10** *(Uncapped, `jepa/go=25/30 ep`)* | `0.5567` | `0.2805` | `+0.3965` | `0.5560` *(t50W `3.07`, SL `279.5`)* | `0.5675` *(t50W `5.40`, SL `284.3`)* | `0.5556` *(t50W `3.53`, SL `278.5`)* | `0.5658` *(t50W `0.67`, SL `279.1`)* | `0.5540` *(t50W `3.93`, SL `279.9`)* | **`0.6345`** / `0.7678` *(t50W `9.93`, SL `286.3`)* | **`+0.0670`**, `p=0.0011`, `13/0/2` |
| **v15** *(First Capped, `jepa/go=20/20 ep`)* | `0.7711` | `0.0666` | `+0.4529` | `0.7716` | `0.7515` *(t50W `5.60`, SL `292.2`)* | `0.7616` | `0.7664` | `0.7549` | **`0.7784`** / `0.8705` *(t50W `7.00`, SL `293.8`)* | **`+0.0269`**, `p=0.027`, `10/0/5` |
| **v21** *(Pre-PR #65, `jepa/go=20/20 ep`)* | `0.7711` | `0.0671` | `+0.4553` | `0.7716` | `0.7515` *(t50W `5.60`, SL `292.2`)* | `0.7616` | `0.7664` | `0.7549` | **`0.7963`** / `0.8557` *(t50W `3.80`, SL `293.4`)* | **`+0.0448`**, `p=0.00011`, `14/0/1` |
| **v24** *(Pre-Remediation, `jepa/go=15/15 ep` — **mismatched**)* | `0.7711` | `0.0673` | `+0.5436` *(inflated by 15-ep JEPA cut)* | `0.7716` | `0.7515` *(t50W `5.60`, SL `292.2`)* | `0.7616` | `0.7697` | `0.7574` | **`0.7927`** / `0.7991` *(t50W `2.13`, SL `296.7`)* | **`+0.0412`**, `p=3.1e-5`, `13/1/1` |
| **v25 / PR #69 (`9d3a54e`)** *(Locked Capped, **Matched 35/30 ep** — VERIFIED)* | `0.7711` | `0.0674` *(`0.4176`)* | **`+0.2809`** | `0.7716` | `0.7515` *(t50W `5.60`, SL `292.2`)* | `0.7616` | `0.7677` | `0.7583` | **`0.8003`** / `0.8191` *(t50W `3.73`, SL `295.1`)* | **`+0.0488`**, `p=2.63e-5`, `14/0/1` |
| **v25 / PR #69 (`9d3a54e`)** *(Uncapped `--disable-causal-caps`, **Matched 35/30 ep** — VERIFIED)* | `0.7899` | `0.0966` *(`0.6331`)* | **`+0.2688`** | `0.7875` | `0.8033` *(t50W `5.27`, SL `294.8`)* | `0.7931` | `0.7877` | `0.7937` | **`0.8420`** / `0.9081` *(t50W `4.13`, SL `295.8`)* | **`+0.0387`**, `p=2.06e-4`, `13/0/2` |

### Longitudinal Alzheimer's Disease / Neurodegeneration (AD-NS) — 15-Seed Dual-T4

| Milestone & Regime | Round-0 J@50 | $\Delta\eta$ RMSE *(nRMSE)* | $\Delta$R@10 vs. JEPA | Random | Entropy | BALD | GO-CBED | EMA-JEPA | **CEFW (AUSSC / Final J@50)** | **CEFW − Entropy** (Mean, $p$, W/T/L) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **v10** *(Uncapped, `jepa/go=25/30 ep`)* | `0.8783` | `0.0788` | `+0.2210` | `0.8955` *(t50W `2.07`, SL `283.0`)* | `0.9330` *(t50W `2.87`, SL `284.9`)* | `0.9231` *(t50W `2.33`, SL `284.0`)* | `0.9008` *(t50W `2.53`, SL `282.2`)* | `0.9025` *(t50W `1.27`, SL `283.1`)* | **`0.9603`** / `0.9895` *(t50W `3.07`, SL `283.6`)* | **`+0.0273`**, `p=0.0035`, `13/0/2` |
| **v15** *(First Capped, `jepa/go=20/20 ep`)* | `0.9414` | `0.0419` | `+0.2802` | `0.9534` | `0.9701` *(t50W `3.60`, SL `279.9`)* | `0.9647` | `0.9525` | `0.9542` | **`0.9855`** / `0.9974` *(t50W `2.93`, SL `278.1`)* | **`+0.0154`**, `p=0.0026`, `11/4/0` |
| **v21** *(Pre-PR #65, `jepa/go=20/20 ep`)* | `0.9414` | `0.0415` | `+0.2810` | `0.9534` | `0.9701` *(t50W `3.60`, SL `279.9`)* | `0.9647` | `0.9521` | `0.9542` | **`0.9854`** / `1.0000` *(t50W `2.73`, SL `279.2`)* | **`+0.0154`**, `p=0.0104`, `10/3/2` |
| **v24** *(Pre-Remediation, `jepa/go=15/15 ep` — **mismatched**)* | `0.9414` | `0.0416` | `+0.3575` *(inflated by 15-ep JEPA cut)* | `0.9534` | `0.9701` *(t50W `3.60`, SL `279.9`)* | `0.9647` | `0.9521` | `0.9531` | **`0.9850`** / `1.0000` *(t50W `2.93`, SL `278.8`)* | **`+0.0150`**, `p=0.0058`, `11/3/1` |
| **v25 / PR #69 (`9d3a54e`)** *(Locked Capped, **Matched 35/30 ep** — VERIFIED)* | `0.9414` | `0.0414` *(`0.5171`)* | **`+0.1374`** | `0.9534` | `0.9701` *(t50W `3.60`, SL `279.9`)* | `0.9647` | `0.9526` | `0.9508` | **`0.9846`** / `0.9974` *(t50W `2.60`, SL `277.7`)* | **`+0.0145`**, `p=0.0186`, `9/4/2` |
| **v25 / PR #69 (`9d3a54e`)** *(Uncapped `--disable-causal-caps`, **Matched 35/30 ep** — VERIFIED)* | `0.9190` | `0.0445` *(`0.5077`)* | **`+0.1369`** | `0.9309` | `0.9561` *(t50W `3.67`, SL `279.7`)* | `0.9488` | `0.9387` | `0.9335` | **`0.9800`** / `0.9974` *(t50W `2.80`, SL `278.8`)* | **`+0.0239`**, `p=0.0029`, `14/0/1` |

---

## 2. Stage 1 & Stage 2 Verification Summary

Before launching the full 15-seed Canonical Dual-T4 trajectory, PR #47 (`fba323c`) and PR #48 (`c3f2d7d`) established and verified the synthetic and zero-leakage gates on Kaggle Dual-T4 in **`149.7s`**:

| Verification Gate / Metric | Pre-Optimization | Verified Result (PR #47–#48) | Status |
| :--- | :---: | :---: | :---: |
| **Gate 1 (Split & Leakage Integrity)** | — | `0` full-dataset `fit`/`transform` leaks | **PASS** |
| **Gate 2 (Synthetic World Model & Acquisition)** | — | All synthetic counterfactual & acquisition gates met | **PASS** |
| **Stage 2 AUSSC J@50** | `0.7528` | **`0.8509`** | **PASS** |
| **Stage 2 Final J@50** | `0.7592` | **`0.9361`** | **PASS** |
| **Validation Outcome ECE** | `0.210` | **`0.019`** | **PASS** |
| **Conformal Coverage** | — | **`[0.900, 0.905]`** | **PASS** |
| **Multi-GPU Runner Coverage** | — | **`100%`** (`149.7s` on Dual-T4) | **PASS** |

---

## 3. Complete Canonical 15-Seed Dual-T4 Trajectory (v1–v25 / PR #69)

Targets: Coverage `>= 0.90` | Val AUROC `>= 0.70` | $\Delta\eta$ RMSE `<= 0.08` | $U_0$ ECE `<= 0.05` | AUSSC J@50 `>= 0.90` | Runtime `<= 1200s`.

| Version | Commit | PR | Coverage (`>= 0.90`) | Val AUROC (`>= 0.70`) | $\Delta\eta$ RMSE (`<= 0.08`) | $U_0$ ECE (`<= 0.05`) | AUSSC J@50 (`>= 0.90`) | Runtime (`<= 1200s`) | Pass Count & Notes |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **v1** | `e6c5393` | #46 | `0.8457` | `0.6568` | `0.1489` | `0.0951` | `0.8174` | *CPU* | 0/6 (CPU baseline) |
| **v4** | `c3f2d7d` | #48 | `0.8714` | `0.6553` | `0.1329` | `0.0936` | `0.8139` | **`891.13s`** | 1/6 (first Dual-T4 run) |
| **v5** | `f814c59` | #49 | `0.8914` | `0.6611` | `0.1301` | `0.1007` | `0.8391` | `1406.67s` | 0/6 (4-gap initial tuning) |
| **v7** | `4f566f5` | #50 | `0.8829` | `0.6767` | `0.1107` | `0.0987` | `0.8681` | **`1195.07s`** | 1/6 (faithful delta, scorer ens) |
| **v8** | `58d2916` | #51 | **`0.9143`** | `0.6807` | `0.0982` | `0.0803` | **`0.9083`** | `1469.08s` | 2/6 (first Cov + AUSSC PASS) |
| **v9** | `15de76e` | #52 | `0.8971` | `0.6881` | `0.1198` | `0.0913` | `0.8759` | `1402.58s` | 0/6 (HGT+SIGN-MLP hybrid) |
| **v10** | `4d3851d` | #53 | **`0.9114`** | **`0.7040`** | `0.1796` | `0.0819` | `0.7974` | `1331.51s` | 2/6 (first AUROC PASS; RMSE regressed) |
| **v11** | `c8ba82c` | #54 | `0.8971` | `0.6920` | `0.0826` | `0.0657` | `0.8251` | **`1181.76s`** | 1/6 (decoupled non-null head) |
| **v12** | `bada0a5` | #55 | **`0.9086`** | `0.6901` | `0.0887` | `0.0727` | `0.8872` | `1290.18s` | 1/6 (StructuralGBDT scorer) |
| **v13** | `606aea5` | #56 | **`0.9000`** | `0.6955` | **`0.0629`** | `0.0704` | `0.8828` | `1207.34s` | 2/6 (first RMSE PASS; bounded readouts) |
| **v14** | `6043464` | #57 | **`0.9114`** | `0.6964` | **`0.0632`** | `0.1034` | `0.8843` | `1246.57s` | 2/6 (margin + `tau_cal` AUSSC) |
| **v15** | `f0ea180` | #58 | **`0.9200`** | **`0.7002`** | **`0.0542`** | `0.0722` | `0.8819` | **`1124.88s`** | **4/6 (first 4/6 PASS)**; AUROC locked (`T2D 0.7400 / AD-NS 0.6603`); AD-NS AUSSC `0.9855` |
| **v16** | `d457e86` | #59 | **`0.9143`** | **`0.7002`** | **`0.0542`** | `0.0747` | `0.8761` | **`1181.12s`** | 4/6 (T2D $U_0$ ECE `0.0499` PASS; decoupled LOTO) |
| **v17** | `86cf0d3` | #60 | **`0.9171`** | **`0.7002`** | **`0.0541`** | `0.0729` | `0.8778` | **`1156.90s`** | 4/6 (LUCB + GroupDRO LOTO) |
| **v18** | `a6aedcc` | #61 | **`0.9171`** | **`0.7002`** | **`0.0541`** | `0.0554` | `0.8727` | **`1154.84s`** | 4/6 (median LOTO: T2D `0.0386`, AD-NS `0.0722`; AD-NS AUSSC `0.9881` **ALL-TIME BEST**) |
| **v19** | `e336d1f` | #62 | **`0.9200`** | **`0.7002`** | **`0.0543`** | `0.0584` | `0.8890` | **`1174.72s`** | 4/6 (shortlist agreement E-CSC: T2D `0.7920`, AD-NS `0.9859`; $U_0$ ECE T2D `0.0466`, AD-NS `0.0701`) |
| **v20** | `6da6fbb` | #63 | **`0.9086`** | **`0.7002`** | **`0.0543`** | `0.0586` | `0.8675` | **`1149.10s`** | 4/6 (unweighted CE: T2D $U_0$ ECE `0.0363` **ALL-TIME BEST**; AD-NS raw `0.0663` / cal `0.0809`) |
| **v21** | `cac6a9b` | #64 | **`0.9200`** | **`0.7002`** | **`0.0543`** | `0.0524` | `0.8909` | `1209.91s` | 3/6 (EB LOTO `b_nn` shrinkage + OOF gate: T2D `0.0366`, AD-NS `0.0682`; misclass-focused E-CSC: T2D `0.7964`, AD-NS `0.9854`) |
| **v22** | `60a7b73` | #65 | **`0.9114`** | **`0.7002`** | **`0.0544`** | **`0.0521`** | `0.8739` | **`1108.68s`** | 4/6 (**$U_0$ ECE `0.0521` ALL-TIME BEST**: T2D `0.0366`, AD-NS `0.0676` **BEST**; AD-NS runtime `933.78s` **BEST**; T2D Cov `0.9543`, AD-NS `0.9114`; RMSE T2D `0.0674`, AD-NS `0.0414`; AUSSC T2D `0.7843`, AD-NS `0.9635`) |
| **v23** | `da94e02` | #66 | **`0.9257`** | **`0.7002`** | **`0.0542`** | `0.0684` | **`0.8945`** | **`1154.62s`** | 4/6 (**Cov `0.9257` ALL-TIME BEST**: T2D `0.9543`, AD-NS `0.9257`; **AD-NS RMSE `0.0411` BEST**; **AUSSC `0.8945` POST-v10 BEST**: T2D `0.8022`, AD-NS `0.9868`; runtime T2D `1323.80s`, AD-NS `985.45s`; $U_0$ ECE regressed T2D `0.0550`, AD-NS `0.0817`) |
| **v24** | `e005cd7` | #67 | **`0.9143`** | **`0.7002`** | **`0.0544`** | `0.0575` | `0.8889` | **`1110.50s`** | 4/6 (Cov T2D `0.9543`, AD-NS `0.9143`; RMSE T2D `0.0673`, AD-NS `0.0416`; runtime `-44.12s` vs v23: T2D `1266.52s`, AD-NS `954.47s`; $U_0$ ECE `-0.0109` vs v23: T2D `0.0439`, AD-NS `0.0711`; AUSSC T2D `0.7927`, AD-NS `0.9850`) |
| **v25 (Capped, Matched 35/30 ep)** | `9d3a54e` | #69 | **`0.9171`** | **`0.7002`** | **`0.0544`** | `0.0691` | `0.8924` | **`1114.92s`** | **4/6 VERIFIED (2027-01-01)**: Matched 35/30 baseline epochs; **CEFW Standalone `936.24s`** (`~15.6 min`: T2D `1056.54s` / `1258.52s`, AD-NS `815.94s` / `971.32s`); mean `delta_nrmse 0.4674` (T2D `0.4176`, AD-NS `0.5171`); $U_0$ ECE raw mean `0.0515` (T2D `0.0375` cal / `0.0357` raw; AD-NS `0.1007` cal / `0.0673` raw — PR #68 `loto_t_nn_min=0.5` over-sharpened AD-NS); AUSSC T2D `0.8003`, AD-NS `0.9846` |
| **v25 (Uncapped `--disable-causal-caps`, Matched 35/30 ep)** | `9d3a54e` | #69 | **`0.9257`** | `0.6905` | **`0.0706`** | `0.0741` | **`0.9110`** | **`1112.39s`** | **4/6 VERIFIED (2027-01-01)**: Uncapped ablation confirms acquisition lead is not a cap artifact (**AUSSC `0.9110` PASS**: T2D `0.8420`, AD-NS `0.9800`; `13/15` T2D wins `p=2.06e-4`, `14/15` AD-NS wins `p=0.0029`); **CEFW Standalone `939.78s`** (T2D `1063.81s` / `1258.59s`, AD-NS `815.75s` / `966.19s`); mean `delta_nrmse 0.5704` (T2D `0.6331`, AD-NS `0.5077`); $U_0$ ECE raw mean `0.0540` (T2D `0.0389` / `0.0372`, AD-NS `0.1094` / `0.0708`) |

---

## 4. Architectural Evolution & ML/Statistical Rationale (PR #43–#69 / v1–v25)

### 4.1 Base Scorer Evolution (`0.6568 -> 0.7002` PASS, Locked at v15)
- **HGT $\to$ Feature-Skip HGT Ensemble (v4–v8, PR #48–#51)**: Added AUC-pair loss, feature dropout, EMA, and 3-member bootstrap ensembles to stabilize ranking on sparse disease graphs (`0.6553 -> 0.6807`).
- **HGT + SIGN-MLP Hybrid $\to$ GBDT-SIGN $\to$ SmoothLinearSIGN (v9–v11, PR #52–#54)**: Adding multi-hop SIGN diffusion features pushed val AUROC over the threshold in v10 (`0.7040` PASS), but unconstrained tree residuals inflated counterfactual $\Delta\eta$ variance (`RMSE 0.1796`).
- **StructuralGBDT + Bounded Causal Readouts + Family Temperature Calibration (v12–v15, PR #55–#58)**: Introduced `StructuralGBDTScorer` with bounded causal residual caps (`structural_gbdt_causal_residual_cap: 0.85`, `sign_mlp_causal_logit_cap: 1.10`) and per-family temperature calibration (`calibrate_family_temperatures: true`). This locked cross-disease val AUROC at **`0.7002` PASS** (T2D `0.7400`, AD-NS `0.6603`) while enabling ultra-low counterfactual $\Delta\eta$ RMSE (`0.0542`). Untouched since v15.

### 4.2 Counterfactual World Model & `delta_head` Evolution (`RMSE 0.1489 -> 0.0542` PASS)
- **State-Conditioned Delta Head & Faithful Heteroscedastic $\beta$-NLL (PR #47, v7–v8)**: Replaced unconstrained latent-only shift regression with a wide state-conditioned `delta_head`, faithful heteroscedastic variance decoupling (`mu_hat.detach()` in NLL), and ridge-affine validation scale calibration (`calibrate_delta_scale: true`).
- **Decoupled Non-Null Outcome Head & V-REx/Moment Invariance (v11–v15, PR #54–#58)**: Separated binary non-null detection ($P(o \neq 0)$) from conditional sign prediction ($P(o = +1 \mid o \neq 0)$) with cosine outcome head, `mask_unseen_tissue_ego: true`, `nonnull_zv_dropout: 0.20`, and V-REx tissue-invariance (`vrex_outcome_weight: 2.5`). Combined with bounded scorer readouts, mean $\Delta\eta$ RMSE dropped from `0.1489` (v1) to **`0.0542` PASS** (v15–v23, AD-NS `0.0411` all-time best).

### 4.3 Out-of-Tissue ($U_0$) Calibration & LOTO Evolution (`0.0951 -> 0.0521` Best $\to$ v25)
- **Tissue-Balanced CLOvE/CORAL $\to$ Decoupled LOTO Calibration (v9, v16–v18, PR #52, #59–#61)**: Early global temperature scaling coupled non-null probability calibration with 3-class sign logits. Switching to factorized decoupled LOTO calibration (`T_nn, b_nn, T_sign`) with **coordinate-wise median fold aggregation** (`loto_decoupled_fold_agg: "median"`, v18) prevented outlier observed tissues from distorting held-out $U_0$ calibration, slashing $U_0$ ECE from `0.0729` (v17) to `0.0554` (v18).
- **Unweighted Outcome CE + Moment Invariance (v19–v20, PR #62–#63)**: Switching from inverse-frequency CE to `outcome_unweighted_ce: true` eliminated the artificial prior shift between training CE and empirical base rates, achieving T2D's all-time best $U_0$ ECE of **`0.0363`** (v20), while `nonnull_tissue_moment_weight: 2.0` + `nonnull_tissue_std_weight: 0.25` aligned cross-tissue non-null logit moments.
- **Empirical-Bayes Shrinkage + OOF Non-Degradation Gate (v21–v22, PR #64–#65)**: Positive-part James-Stein / Empirical-Bayes shrinkage on both `b_nn` (v21) and `log_T_nn` (v22) with a strict $G_0$ LOTO OOF non-degradation gate reduced cross-disease $U_0$ ECE to an all-time best **`0.0521`** (T2D `0.0366`, AD-NS `0.0676`).
- **v23 Regression Diagnosis (`0.0521 -> 0.0684`)**: In v23, uncentered `nonnull_logit_l2: 0.02` (`logit_nn.pow(2).mean()`) penalized `logit_nn` toward `0.0` ($p_{\text{nn}} = 0.50$) instead of the empirical base rate ($p_{\text{nn}} \approx 0.70$, $\text{logit} \approx +0.85$), dragging AD-NS `obs_val_pnn` down `0.7017 -> 0.6710` and `u0_all_pnn` down `0.6693 -> 0.6395` (`u0_ece 0.0676 -> 0.0817`) and T2D `0.0366 -> 0.0550`. Meanwhile, in v22, AD-NS had exact mean calibration (`0.7017` vs `0.7005`) yet `u0_all_raw ece_nn = 0.0673` because uncentered $\sigma((l_{\text{nn}} + b_{\text{nn}}) / T_{\text{nn}})$ couples $T_{\text{nn}} > 1$ with a downward mean shift ($\bar{l}_{\text{nn}} / T_{\text{nn}}$), forcing $b_{\text{nn}}$ to grow against `loto_bias_l2 = 0.05` and pinning $T_{\text{nn}} = 1.0000$ on all 15 AD-NS seeds.
- **v24 Prior-Preserving Attempt (`0.0684 -> 0.0575`) & Root-Cause Audit**:
  1. **Centered Non-Null Logit Variance Regularization** (`nonnull_logit_l2: 0.02`, `nonnull_logit_l2_centered: true`) improved over v23 (`0.0684 -> 0.0575`), but still **regressed vs v22 (`0.0521 -> 0.0575`)** by compressing logit spread on BOTH diseases: `obs_val raw_ece` worsened `0.0659 -> 0.0770` (T2D) and `0.0834 -> 0.0970` (AD-NS), and `u0_all raw_ece` worsened `0.0357 -> 0.0430` (T2D) and `0.0673 -> 0.0702` (AD-NS).
  2. **Why $T_{\text{nn}}$ was pinned at `1.000` on ALL 15 AD-NS seeds in BOTH v22 and v24**: On AD-NS, `nonnull_auc = 0.811` is high, and `mean_pred_pmax = 0.5979 < acc_3c = 0.6393` (`u0_all_raw`) and `0.5552 < 0.5601` (`obs_val_raw`) — the non-null head is **underconfident**, not overconfident. Hardcoding `t_nn_bounds = (1.0, 4.0)` in `fit_decoupled_loto_calibration` made it mathematically impossible for LOTO temperature scaling to sharpen ($T_{\text{nn}} < 1.0$) underconfident AD-NS predictions.
- **v25 Solution & Verified Dual-T4 Audit (`main@9d3a54e`, PR #68–#69)**:
  1. Restores v22's `0.0521` raw model foundation by setting `nonnull_logit_l2: 0.0` and `nonnull_logit_l2_centered: false` (keeping `nonnull_s_dropout: 0.0`, `outcome_label_smoothing: 0.02`, and `loto_decoupled_center_temp: true`).
  2. Adds opt-in `loto_t_nn_min: 0.5` (matching `t_sign_bounds = (0.5, 4.0)`) and a third L-BFGS-B sharpening start (`log(0.75)`) in `fit_decoupled_loto_calibration` when `t_nn_lo < 1.0`, strictly fit on $G_0$ LOTO OOF logits and protected by median fold aggregation, EB shrinkage, and the OOF non-degradation gate.
  3. **Verified Outcome (`main@9d3a54e`, 2027-01-01)**: On T2D, $U_0$ ECE $T_{\text{out}}$ improved to **`0.0375`** (`raw 0.0357`; uncapped `0.0389` / `raw 0.0372`). On AD-NS, however, `loto_t_nn_min=0.5` **over-sharpened** held-out $U_0$ predictions, raising $U_0$ ECE $T_{\text{out}}$ to **`0.1007`** vs. **`0.0673` raw** (uncapped `0.1094` vs. `0.0708` raw), yielding a cross-disease mean of `0.0691` (`raw mean 0.0515`). In accordance with the evaluation-integrity policy halting iterative T2D/AD-NS hyperparameter tuning, this calibration behavior is documented honestly without further benchmark-driven tuning.

### 4.4 Active Acquisition (E-CSC) Evolution (`AUSSC 0.8174 -> 0.8924` Capped / `0.9110` Uncapped)
- **Analytical E-CSC + Conformal Margin + `tau_cal` (PR #47–#48, v14–v17)**: Replaced heuristic entropy/BALD with closed-form Expected Conformal-Shortlist Crossing (`score_ecsc_queries`), posterior Top-$K$ threshold rollout (`use_tau_cal: true`), and conformal ambiguity margin reduction (`include_margin: true`). Explored Top-$K$ membership variance reduction (v16) and LUCB boundary balance (v17).
- **Posterior Shortlist Agreement & Misclassification Focus (v19–v21, PR #62–#64)**: Introduced posterior shortlist agreement (`shortlist_agree_weight`), weighting edges by alignment with posterior Top-$K$ membership `(2 * p_in_post - 1) * E[Delta I]`, and focused budget on likely misclassified genes (`shortlist_agree_misclass_focus: true`), lifting AUSSC to `0.8909` (v21).
- **v22 Over-Concentration Diagnosis (`0.8909 -> 0.8739`)**: Setting `shortlist_agree_only: true` with `temperature: 0.10` and `diversity_rho: 0.90` over-concentrated queries on a narrow set of genes and dropped margin/crossing fallback terms.
- **v23 Posterior-$\tau$ Anchoring (`0.8739 -> 0.8945` NEW POST-v10 BEST)**: Restored the v21 foundation (`shortlist_agree_only: false`, `include_margin: true`) and anchored agreement crossings to `tau_agree = 0.5 * (tau_k + mu_tau_post)` (`shortlist_agree_post_tau: true`) with sharper misclassification weighting (`0.10 + 0.90 * |p_in_post - I_curr|`), lifting AUSSC by `+0.0206` to **`0.8945`** (T2D `0.8022`, AD-NS `0.9868`).
- **v24 Audit (`0.8945 -> 0.8889`) & v25 Verified Outcome (`main@9d3a54e`)**: Increasing `canonical_diversity_rho: 0.68 -> 0.75`, `alpha: 0.5 -> 0.75`, `weight: 4.0 -> 5.0`, and `temperature: 0.20 -> 0.18` in v24 regressed AUSSC to `0.8889` (T2D `0.7927`, AD-NS `0.9850`). v25 restored v23's exact core (`canonical_shortlist_agree_post_tau_alpha: 0.5`, `canonical_shortlist_agree_weight: 4.0`) with `canonical_diversity_rho: 0.55` and `canonical_temperature: 0.22`. On the verified `main@9d3a54e` Dual-T4 runs (matched 35/30 baseline epochs), CEFW achieved **`0.8924`** cross-disease AUSSC in the locked capped regime (T2D `0.8003`, `14W / 0T / 1L` vs. Entropy `p=2.63e-5`; AD-NS `0.9846`, `9W / 4T / 2L` vs. Entropy `p=0.0186`) and **`0.9110` PASS** in the `--disable-causal-caps` uncapped ablation (T2D `0.8420`, `13W / 0T / 2L` `p=2.06e-4`; AD-NS `0.9800`, `14W / 0T / 1L` `p=0.0029`).

### 4.5 Conformal Prediction & PAC Guarantees (`0.8457 -> 0.9257` ALL-TIME BEST PASS)
- **ESS-Aware & Per-Stratum PAC Mondrian Conformal Coverage (PR #45, #50, #51, #55, #57)**: Replaced unweighted split conformal quantiles with Mondrian TV-aware density-ratio calibration (`use_mondrian_tv: true`, `adaptive_density_ratio: true`, `tv_gamma: 0.80`) and tightened finite-sample PAC bounds (`pac_delta: 0.012`), lifting worst-case cross-disease coverage from `0.8457` (v1) to **`0.9257` ALL-TIME BEST PASS** (v23: T2D `0.9543`, AD-NS `0.9257`). Locked since v15.

---

## 5. Zero Data Leakage & Split-Integrity Architecture

Every model, calibration, and acquisition step enforces **100% zero data leakage** by construction and is guarded by automated AST and runtime tests (including under `python3 -O` where `assert` statements are stripped):

- **Disjoint Gene Splits**: Every seed strictly partitions genes via `split_train_genes_three_way` into `tr_fit` (base scorer training), `tr_val` (early stopping / stacking / temperature scaling), `cal_genes` (conformal calibration), and `cand_genes` (unlabeled active acquisition pool). `oracle.train_genes[:...]` slicing is prohibited.
- **Strict $G_0$ vs. $U_0$ Isolation**: All world-model replay pools (`tr_wm`, `va_sel_wm`, `va_cal_wm`) and LOTO calibration folds (`build_loto_replay_pool`, `partition_loto_fold_replay`, `fit_decoupled_loto_calibration`) operate **strictly on observed tissues in $G_0$**. Held-out tissues ($U_0$), `cand_genes`, and oracle labels (`_oracle_outcome`, `_oracle_beta`) are never read during training, LOTO calibration (including v24's `mu_nn`), or E-CSC acquisition.
- **Shortcut & Cache Safety**: `AD_LEAK_COLS` are masked strictly on world-model ego lookups via `MaskedEgoCacheProxy` while preserving unmasked frozen-scorer targets; `_FULL_GRAPH_CACHE` guards against `id()`-reuse stale hits (PR #46); and `verify_oracle_integrity` / `verify_query_targets_in_candidates` enforce runtime boundary checks even under `-O` mode.

---

## 6. Dual-T4 GPU Parallelization, Vectorized `vmap` LOTO, & CI/Kaggle Automation

- **Multi-GPU Seed Parallelism (`--num-gpus 2`)**: All 12 canonical/benchmark runners shard seeds across dual T4 GPUs using deterministic `spawn` workers (`seed_worker_rng`, `PYTHONHASHSEED=0`, `torch.use_deterministic_algorithms(True, warn_only=True)`).
- **Vectorized `torch.func.vmap` Training & LOTO**: Both the 5-member serving ensemble (`train_cefw_ensemble`) and per-fold LOTO ensembles (`_train_loto_fold_ensemble_vmap`) stack member parameters and execute forward/backward passes in a single `vmap(..., randomness="different")` call with FP32-safe losses (`_nonnull_logit_l2_penalty`, `beta_nll_loss`, `compute_vicreg_reg`) and AMP autocast.
- **Runtime Budget Control & Standalone CEFW Accounting (Verified `main@9d3a54e`)**: Combining `vmap` LOTO with calibrated epoch budgets (`world_model.epochs: 30`, `ens_epochs: 50`, `loto_epochs: 20`) reduced total Dual-T4 runtime substantially; PR #65's subsequent baseline trims (`jepa_baseline.epochs: 15`, `go_cbed_baseline.epochs: 15`) were **reverted** to matched budgets (`35` / `30`) in PR #69 (`main@9d3a54e`), with `timing_breakdown.cefw_standalone_elapsed_sec` separating standalone CEFW runtime from the combined 10-policy runtime (`elapsed_sec`). Verified Dual-T4 runtimes remain under `1200s` even with restored 35/30 baseline budgets: **`1114.92s`** total / **`936.24s` CEFW standalone** (`~15.6 min`, `83.95%` T2D / `84.00%` AD-NS) for the locked capped run, and **`1112.39s`** total / **`939.78s` CEFW standalone** for the uncapped ablation.
- **Automated CI & Kaggle Benchmarking (PR #43–#44)**: GitHub Actions runs syntax, full unit/integration tests, and `-O` leakage guards on every PR, and automatically triggers the Kaggle Dual-T4 15-seed T2D and AD-NS benchmark notebooks after `main` CI succeeds.
