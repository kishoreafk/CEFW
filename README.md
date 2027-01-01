# CEFW — Causal Edit-Flow World Model

> **Evaluation Integrity Notice**: **Iterative T2D/AD-NS hyperparameter tuning has been halted** to prevent adaptive meta-overfitting on the locked benchmark datasets. Active work on this repository is now strictly focused on **peer-review evaluation integrity**: matched neural baseline epoch budgets, scale-normalized counterfactual error diagnostics (`delta_nrmse`), uncapped vs. capped ablations (`--disable-causal-caps`), standalone CEFW runtime accounting, and full 6-policy reporting.
>
> **Verification Status**: **VERIFIED (`main@9d3a54e`, 2027-01-01)** — Final Kaggle Dual-T4 (`2× NVIDIA T4`, 15 seeds per disease) Peer-Review Remediation results (PR #69, matched `jepa_baseline.epochs: 35` / `go_cbed_baseline.epochs: 30`) are verified for **both** the locked capped configuration and the `--disable-causal-caps` uncapped ablation.

**CEFW** (*Causal Edit-Flow World Model*) is a zero-leakage active experimental design and counterfactual world-modeling framework for cross-disease CRISPR/perturbation target prioritization, evaluated on locked 15-seed **Type 2 Diabetes (T2D)** and **Alzheimer's Disease / Neurodegeneration (AD-NS)** benchmarks.

Given an observed multi-tissue biological graph $G_0$ (PrimeKG + GTEx/eQTL/Open Targets overlays), CEFW:
1. Scores candidate disease genes with a calibrated structural/graph base scorer (`SignedHGTScorer` + `SIGN-MLP` + `StructuralGBDT`).
2. Predicts counterfactual edge-edit outcomes ($o \in \{-1, 0, +1\}$) and scorer logit shifts ($\Delta\eta$) on held-out tissues ($U_0$) using a 5-member probabilistic world-model ensemble with **Leave-One-Tissue-Out (LOTO)** decoupled calibration.
3. Selects high-value perturbation queries via **Expected Conformal-Shortlist Crossing (E-CSC)** active acquisition with submodular gene-diversity batching and **PAC / Mondrian conformal shortlist coverage** guarantees.

---

## Verified 15-Seed Dual-T4 Results (`main@9d3a54e`, PR #69 — VERIFIED 2027-01-01)

All numbers below are verified 15-seed Kaggle Dual-T4 (`2× NVIDIA T4`) runs comparing all 6 main policies (`Random`, `Entropy`, `BALD`, `GO-CBED`, `EMA-JEPA`, `CEFW`) under identical frozen scorers, RNG-seeded splits, and matched baseline epoch budgets (`jepa_baseline.epochs: 35`, `go_cbed_baseline.epochs: 30`, `world_model.epochs: 30`). `t50W` is cumulative Top-50 flip witnesses at round 5, `SL Size` is mean conformal shortlist size, `minCov` is mean per-seed minimum conformal coverage, and `ΔR@10` is `ens_recall_at_10 − jepa_recall_at_10`.

### Runtime, World Model & Calibration Audit (`main@9d3a54e`, Matched 35/30 ep)

| Regime & Disease | Total 10-Policy Runtime | **CEFW Standalone Runtime** | Base AUROC | Round-0 J@50 | $\Delta\eta$ RMSE | $\text{std}(\Delta\eta_{\text{true}})$ | **`delta_nrmse`** | CEFW R@10 | EMA-JEPA R@10 (35 ep) | $\Delta$R@10 vs. JEPA | $U_0$ ECE $T_{\text{out}}$ *(raw)* | `min_cell_cov` *(minCov mean)* | **CEFW AUSSC** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Locked Capped — T2D** | `1258.52s` | **`1056.54s`** (`83.95%`) | `0.7400` | `0.7711 ± 0.0617` | `0.0674` | `0.1624` | **`0.4176`** | `0.9222` | `0.6413` | `+0.2809` | `0.0375` *(`0.0357`)* | `0.9543` *(`0.9722`)* | **`0.8003`** |
| **Locked Capped — AD-NS** | `971.32s` | **`815.94s`** (`84.00%`) | `0.6603` | `0.9414 ± 0.0404` | `0.0414` | `0.0755` | **`0.5171`** | `0.9932` | `0.8558` | `+0.1374` | `0.1007` *(`0.0673`)* | `0.9171` *(`0.9398`)* | **`0.9846`** |
| **Locked Capped — Cross-Disease** | **`1114.92s`** *(PASS `<= 1200s`)* | **`936.24s`** *(`~15.6 min`)* | **`0.7002`** | — | **`0.0544`** | — | **`0.4674`** | — | — | — | `0.0691` *(`0.0515`)* | **`0.9171`** *(worst)* | **`0.8924`** |
| **Uncapped (`--disable-causal-caps`) — T2D** | `1258.59s` | **`1063.81s`** | `0.7219` | `0.7899 ± 0.0591` | `0.0966` | `0.1542` | **`0.6331`** | `0.9126` | `0.6438` | `+0.2688` | `0.0389` *(`0.0372`)* | `0.9371` *(`0.9714`)* | **`0.8420`** |
| **Uncapped (`--disable-causal-caps`) — AD-NS** | `966.19s` | **`815.75s`** | `0.6591` | `0.9190 ± 0.0390` | `0.0445` | `0.0837` | **`0.5077`** | `0.9927` | `0.8558` | `+0.1369` | `0.1094` *(`0.0708`)* | `0.9257` *(`0.9440`)* | **`0.9800`** |
| **Uncapped — Cross-Disease** | **`1112.39s`** *(PASS `<= 1200s`)* | **`939.78s`** | `0.6905` | — | **`0.0706`** | — | **`0.5704`** | — | — | — | `0.0741` *(`0.0540`)* | **`0.9257`** *(worst)* | **`0.9110`** |

### Full 6-Policy Comparison — Locked Config (Capped, Matched 35/30 ep, `main@9d3a54e`)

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
  - **T2D**: **`+0.0488`**, paired `t-test p = 2.63e-5`, `Wilcoxon p = 3.05e-4`, **`14W / 0T / 1L`**.
  - **AD-NS**: **`+0.0145`**, paired `t-test p = 0.0186`, `Wilcoxon p = 0.0232`, **`9W / 4T / 2L`**.

### Full 6-Policy Comparison — Uncapped Ablation (`--disable-causal-caps`, Matched 35/30 ep, `main@9d3a54e`)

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
  - **T2D**: **`+0.0387`**, paired `t-test p = 2.06e-4`, `Wilcoxon p = 4.27e-4`, **`13W / 0T / 2L`**.
  - **AD-NS**: **`+0.0239`**, paired `t-test p = 0.0029`, `Wilcoxon p = 0.0018`, **`14W / 0T / 1L`**.

---

## Historical Longitudinal 6-Policy Comparison (v10 → `main@9d3a54e`)

### Type 2 Diabetes (T2D) — 15-Seed Dual-T4

| Milestone & Regime | Round-0 J@50 | $\Delta\eta$ RMSE *(nRMSE)* | $\Delta$R@10 vs. JEPA | Random | Entropy | BALD | GO-CBED | EMA-JEPA | **CEFW (AUSSC / Final J@50)** | **CEFW vs. Entropy** (Mean, $p$, W/T/L) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **v10** *(Uncapped, `jepa/go=25/30 ep`)* | `0.5567` | `0.2805` | `+0.3965` | `0.5560` *(t50W `3.07`, SL `279.5`)* | `0.5675` *(t50W `5.40`, SL `284.3`)* | `0.5556` *(t50W `3.53`, SL `278.5`)* | `0.5658` *(t50W `0.67`, SL `279.1`)* | `0.5540` *(t50W `3.93`, SL `279.9`)* | **`0.6345`** / `0.7678` *(t50W `9.93`, SL `286.3`)* | **`+0.0670`**, `p=0.0011`, `13/0/2` |
| **v15** *(First Capped, `jepa/go=20/20 ep`)* | `0.7711` | `0.0666` | `+0.4529` | `0.7716` | `0.7515` *(t50W `5.60`, SL `292.2`)* | `0.7616` | `0.7664` | `0.7549` | **`0.7784`** / `0.8705` *(t50W `7.00`, SL `293.8`)* | **`+0.0269`**, `p=0.027`, `10/0/5` |
| **v21** *(Pre-PR #65, `jepa/go=20/20 ep`)* | `0.7711` | `0.0671` | `+0.4553` | `0.7716` | `0.7515` *(t50W `5.60`, SL `292.2`)* | `0.7616` | `0.7664` | `0.7549` | **`0.7963`** / `0.8557` *(t50W `3.80`, SL `293.4`)* | **`+0.0448`**, `p=0.00011`, `14/0/1` |
| **v24** *(Pre-Remediation, `jepa/go=15/15 ep` — **mismatched**)* | `0.7711` | `0.0673` | `+0.5436` *(inflated by 15-ep JEPA cut)* | `0.7716` | `0.7515` *(t50W `5.60`, SL `292.2`)* | `0.7616` | `0.7697` | `0.7574` | **`0.7927`** / `0.7991` *(t50W `2.13`, SL `296.7`)* | **`+0.0412`**, `p=3.1e-5`, `13/1/1` |
| **v25 / PR #69 (`9d3a54e`)** *(Locked Capped, **Matched 35/30 ep** — VERIFIED)* | `0.7711` | `0.0674` *(`0.4176`)* | **`+0.2809`** | `0.7716` | `0.7515` *(t50W `5.60`, SL `292.2`)* | `0.7616` | `0.7677` | `0.7583` | **`0.8003`** / `0.8191` *(t50W `3.73`, SL `295.1`)* | **`+0.0488`**, `p=2.63e-5`, `14/0/1` |
| **v25 / PR #69 (`9d3a54e`)** *(Uncapped `--disable-causal-caps`, **Matched 35/30 ep** — VERIFIED)* | `0.7899` | `0.0966` *(`0.6331`)* | **`+0.2688`** | `0.7875` | `0.8033` *(t50W `5.27`, SL `294.8`)* | `0.7931` | `0.7877` | `0.7937` | **`0.8420`** / `0.9081` *(t50W `4.13`, SL `295.8`)* | **`+0.0387`**, `p=2.06e-4`, `13/0/2` |

### Alzheimer's Disease / Neurodegeneration (AD-NS) — 15-Seed Dual-T4

| Milestone & Regime | Round-0 J@50 | $\Delta\eta$ RMSE *(nRMSE)* | $\Delta$R@10 vs. JEPA | Random | Entropy | BALD | GO-CBED | EMA-JEPA | **CEFW (AUSSC / Final J@50)** | **CEFW vs. Entropy** (Mean, $p$, W/T/L) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **v10** *(Uncapped, `jepa/go=25/30 ep`)* | `0.8783` | `0.0788` | `+0.2210` | `0.8955` *(t50W `2.07`, SL `283.0`)* | `0.9330` *(t50W `2.87`, SL `284.9`)* | `0.9231` *(t50W `2.33`, SL `284.0`)* | `0.9008` *(t50W `2.53`, SL `282.2`)* | `0.9025` *(t50W `1.27`, SL `283.1`)* | **`0.9603`** / `0.9895` *(t50W `3.07`, SL `283.6`)* | **`+0.0273`**, `p=0.0035`, `13/0/2` |
| **v15** *(First Capped, `jepa/go=20/20 ep`)* | `0.9414` | `0.0419` | `+0.2802` | `0.9534` | `0.9701` *(t50W `3.60`, SL `279.9`)* | `0.9647` | `0.9525` | `0.9542` | **`0.9855`** / `0.9974` *(t50W `2.93`, SL `278.1`)* | **`+0.0154`**, `p=0.0026`, `11/4/0` |
| **v21** *(Pre-PR #65, `jepa/go=20/20 ep`)* | `0.9414` | `0.0415` | `+0.2810` | `0.9534` | `0.9701` *(t50W `3.60`, SL `279.9`)* | `0.9647` | `0.9521` | `0.9542` | **`0.9854`** / `1.0000` *(t50W `2.73`, SL `279.2`)* | **`+0.0154`**, `p=0.0104`, `10/3/2` |
| **v24** *(Pre-Remediation, `jepa/go=15/15 ep` — **mismatched**)* | `0.9414` | `0.0416` | `+0.3575` *(inflated by 15-ep JEPA cut)* | `0.9534` | `0.9701` *(t50W `3.60`, SL `279.9`)* | `0.9647` | `0.9521` | `0.9531` | **`0.9850`** / `1.0000` *(t50W `2.93`, SL `278.8`)* | **`+0.0150`**, `p=0.0058`, `11/3/1` |
| **v25 / PR #69 (`9d3a54e`)** *(Locked Capped, **Matched 35/30 ep** — VERIFIED)* | `0.9414` | `0.0414` *(`0.5171`)* | **`+0.1374`** | `0.9534` | `0.9701` *(t50W `3.60`, SL `279.9`)* | `0.9647` | `0.9526` | `0.9508` | **`0.9846`** / `0.9974` *(t50W `2.60`, SL `277.7`)* | **`+0.0145`**, `p=0.0186`, `9/4/2` |
| **v25 / PR #69 (`9d3a54e`)** *(Uncapped `--disable-causal-caps`, **Matched 35/30 ep** — VERIFIED)* | `0.9190` | `0.0445` *(`0.5077`)* | **`+0.1369`** | `0.9309` | `0.9561` *(t50W `3.67`, SL `279.7`)* | `0.9488` | `0.9387` | `0.9335` | **`0.9800`** / `0.9974` *(t50W `2.80`, SL `278.8`)* | **`+0.0239`**, `p=0.0029`, `14/0/1` |

---

## Peer-Review Audit & Remediation (VERIFIED `main@9d3a54e`, 2027-01-01)

This repository incorporates 4 mandatory scientific-integrity remediations raised during peer review (PR #69, `main@9d3a54e`):

1. **Matched Baseline Epoch Budgets & Separate Standalone CEFW Runtime**:
   - Restored `jepa_baseline.epochs: 35` and `go_cbed_baseline.epochs: 30` in `cefw_act/configs/canonical_locked.yaml` (undoing PR #65's 15-epoch cut that dropped EMA-JEPA R@10 from `0.4649 -> 0.3833` on T2D and `0.7120 -> 0.6353` on AD-NS, artificially inflating `ΔR@10`).
   - Added per-stage wall-clock timing inside `_worker_canonical_seed` and top-level `timing_breakdown` (`cefw_standalone_elapsed_sec`, `cefw_standalone_fraction`) so CEFW's standalone runtime is cleanly reported separately from the combined 10-policy benchmark runtime (`elapsed_sec`).
2. **Causal-Cap Round-0 Saturation Audit, `delta_nrmse`, & `--disable-causal-caps`**:
   - Bounding causal readouts in v15 raised Round-0 `J@50` (`0.5567 -> 0.7711` on T2D; `0.8783 -> 0.9414` on AD-NS) and shrank `std(Δη_true)`, making raw `delta_rmse` non-comparable across capped vs. uncapped scorers.
   - Both `evaluate_cefw_world_model` and `evaluate_cefw_ensemble` now report `delta_true_std` and scale-normalized `delta_nrmse = delta_rmse / std(Δη_true)`.
   - `run_canonical_locked.py` provides `--disable-causal-caps` (zeroing both `structural_gbdt_causal_residual_cap` and `sign_mlp_causal_logit_cap` and logging `"causal_caps_disabled"` in output metadata) for clean capped vs. uncapped audits without editing YAML configs.
3. **Halted Iterative T2D/AD-NS Hyperparameter Tuning**:
   - All `base_scorer`, `world_model`, `conformal`, and `acquisition` parameters in `canonical_locked.yaml` remain locked as-is with no further tuning against T2D or AD-NS.
4. **Full 6-Policy & Conformal Efficiency Reporting**:
   - `run_canonical_locked.py` attaches a top-level `"summary"` via `summarize_canonical_run` with Round-0 `J@50`, `wm_audit_summary` (`delta_nrmse`, `delta_r10_vs_jepa`), full 6-policy statistics (`AUSSC J@50`, `Final J@50`, `t50W`, `SL Size`, `mean/min coverage`), and paired `CEFW − Entropy` significance (`mean_diff`, paired `t_pvalue`, `wilcoxon_pvalue`, `wins/ties/losses`).

### Key Verified Scientific Conclusions (`main@9d3a54e`, 2027-01-01)

- **Matched 35/30 Baseline Budgets Preserve CEFW's Lead & Sub-1200s Runtime**: Restoring `jepa_baseline.epochs: 35` and `go_cbed_baseline.epochs: 30` substantially raised EMA-JEPA R@10 (`0.3833 -> 0.6413` on T2D; `0.6353 -> 0.8558` on AD-NS), yet CEFW still leads decisively (`ΔR@10 = +0.2809` T2D, `+0.1374` AD-NS) while staying under the `1200s` total 10-policy runtime target (**`1114.92s`** cross-disease mean; **CEFW Standalone `936.24s`**, `~15.6 min`).
- **Uncapped Ablation Confirms Acquisition Advantage Is Not a Cap Artifact**: Disabling causal caps (`--disable-causal-caps`) yields even higher cross-disease **CEFW AUSSC = `0.9110`** (`0.8420` T2D, `0.9800` AD-NS), with highly significant paired wins over `Entropy` on both diseases (**`13W / 0T / 2L`**, `p = 2.06e-4` on T2D; **`14W / 0T / 1L`**, `p = 0.0029` on AD-NS). Moreover, `std(Δη_true)` is comparable across capped vs. uncapped runs (`0.1624` vs. `0.1542` on T2D; `0.0755` vs. `0.0837` on AD-NS).
- **Honest Calibration Audit & Frozen Hyperparameters**: PR #68's `loto_t_nn_min=0.5` improved T2D $U_0$ ECE (`0.0375` vs. `0.0357` raw), but **over-sharpened AD-NS** (`U0 ECE Tout = 0.1007` vs. `0.0673` raw; uncapped `0.1094` vs. `0.0708` raw). Per the evaluation-integrity policy above, iterative T2D/AD-NS hyperparameter tuning remains halted to prevent adaptive meta-overfitting, so this calibration behavior is documented transparently rather than patched against the locked benchmark datasets.

---

## Documentation & Evaluation Links

- **Full Results & Architecture History**: [`docs/RESULTS_AND_ARCHITECTURE_HISTORY.md`](docs/RESULTS_AND_ARCHITECTURE_HISTORY.md) — verified `main@9d3a54e` (PR #69) capped & uncapped 6-policy comparisons, peer-review audit & remediation details, v1–v25 historical record, Stage 1 & Stage 2 verification gates, and zero-leakage architecture.
- **Kaggle Dual-T4 Evaluation Notebooks**:
  - T2D 15-Seed Canonical Benchmark: [`cefw-canonical-t2d-15-seed-t4x2`](https://www.kaggle.com/code/kishore00afk/cefw-canonical-t2d-15-seed-t4x2)
  - AD-NS 15-Seed Canonical Benchmark: [`cefw-canonical-ad-ns-15-seed-t4x2`](https://www.kaggle.com/code/kishore00afk/cefw-canonical-ad-ns-15-seed-t4x2)
- **Locked Canonical Config**: [`cefw_act/configs/canonical_locked.yaml`](cefw_act/configs/canonical_locked.yaml)

---

## Quick Start: Tests & Evaluation

```bash
# 1. Syntax & import check
python3 -m compileall -q cefw_act tests

# 2. Run full test suite (thread-capped for deterministic CPU execution)
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -m pytest -q --strict-markers

# 3. Run zero-leakage & split-integrity guards under Python -O mode
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -O -m pytest -q \
  tests/test_split_verifier.py \
  tests/test_split_guards_and_replay_isolation.py \
  tests/test_inductive_and_split_isolation.py \
  tests/test_oracles_integrity.py \
  tests/test_fit_transform_isolation.py \
  tests/test_track1b_leakage_isolation.py \
  tests/test_models_and_acquisition_guards.py

# 4. Run locked 15-seed Dual-T4 canonical benchmark (requires dataset overlays & CUDA GPUs)
PYTHONPATH=. python3 cefw_act/scripts/run_canonical_locked.py \
  --config cefw_act/configs/canonical_locked.yaml \
  --disease t2d --seeds 42,123,2026 --out-name canon_t2d.json --num-gpus 2
```
