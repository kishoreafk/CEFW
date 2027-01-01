# CEFW Results & Architecture History

This document maintains a verified, chronological engineering and ML record for **`kishoreafk/CEFW`** across Stage 1/2 verification gates and the locked 15-seed cross-disease Canonical Benchmark (**Type 2 Diabetes [T2D]** and **Alzheimer's Disease / Neurodegeneration [AD-NS]**) on Kaggle Dual-T4 GPUs (`2× NVIDIA T4`).

All benchmark metrics below are grounded strictly in verified repository commits/PRs (`git log`) and verified Kaggle Dual-T4 runs.

---

## 1. Peer-Review Audit & Remediation Status

> **Policy Notice**: **Iterative T2D/AD-NS hyperparameter tuning has been halted after v24** (`e005cd7`, PR #67) to prevent adaptive meta-overfitting on the two primary benchmark diseases. All v25 tuning changes (`loto_t_nn_min`, `diversity_rho: 0.55`, `canonical_temperature: 0.22`, etc.) have been reverted.

Following internal peer review, four mandatory scientific-integrity and evaluation remediations have been implemented:

1. **Matched Baseline Epoch Budgets Restored (`35 / 30`) + Standalone CEFW Runtime Separated**:
   - Restored `jepa_baseline.epochs: 35` and `go_cbed_baseline.epochs: 30` in `cefw_act/configs/canonical_locked.yaml`, undoing PR #65's cut to `15/15` (which had dropped EMA-JEPA R@10 from `0.4649 -> 0.3833` on T2D and `0.7120 -> 0.6353` on AD-NS, inflating $\Delta\text{R@10}$ vs. EMA-JEPA in v22–v24).
   - Instrumented `_worker_canonical_seed` in `cefw_act/scripts/run_canonical_locked.py` with per-stage wall-clock timings (`base_scorer_sec`, `cefw_wm_sec`, `loto_sec`, `jepa_train_sec`, `go_cbed_train_sec`, `u0_audit_sec`, and `policy_episode_sec[pol]`) and aggregated a top-level `timing_breakdown` dict containing **`cefw_standalone_elapsed_sec`** (GPU-pool-scaled wall-clock runtime attributable to CEFW alone) and `cefw_standalone_seed_sec`, while preserving top-level `elapsed_sec` for backward compatibility.
2. **Causal-Cap & Round-0 Saturation Audit (`v10` Uncapped vs. `v15–v24` Capped)**:
   - Introducing `structural_gbdt_causal_residual_cap: 0.85` and `sign_mlp_causal_logit_cap: 1.10` in v15 bounded counterfactual $\Delta\eta$ magnitudes (lifting Round-0 `j50_0` from `0.5567 -> 0.7711` on T2D and `0.8783 -> 0.9414` on AD-NS, while lowering raw `ens_rmse` from `0.2805 -> 0.0666` on T2D and `0.0788 -> 0.0419` on AD-NS).
   - To ensure scale-invariant counterfactual accuracy reporting and clean capped vs. uncapped ablations, `evaluate_cefw_world_model` and `evaluate_cefw_ensemble` now report both `delta_true_std` ($\text{std}(\Delta\eta_{\text{true}})$) and `delta_nrmse` ($\text{RMSE} / \max(\text{std}(\Delta\eta_{\text{true}}), 10^{-8})$), and `run_canonical_locked.py` now supports `--disable-causal-caps` (zeroing both caps without editing configs and recording `"causal_caps_disabled"` in output JSON metadata).
3. **Iterative T2D/AD-NS Tuning Halted**:
   - Hyperparameter iteration on T2D and AD-NS is frozen after v24 to prevent adaptive meta-overfitting.
4. **Full 6-Policy + `t50W` + `SL Size` + Paired Stats Reporting Standard Adopted**:
   - `run_canonical_locked.py` now writes a top-level `summary` block containing `round0_jaccard50_mean`, `wm_audit_summary` (`ens_delta_rmse`, `ens_delta_true_std`, `ens_delta_nrmse`, `ens_recall_at_10`, `jepa_recall_at_10`, `delta_r10_vs_jepa`), `policy_summary` across all evaluated policies (including `cum_top50_witnesses` [`t50W`] and `mean_shortlist_size` [`SL Size`]), and `paired_cefw_vs_entropy` (`mean_diff`, paired `ttest_rel` p-value, Wilcoxon signed-rank p-value, and `wins/ties/losses`).

---

## 2. Verified 15-Seed Dual-T4 Full 6-Policy Comparison Tables

The tables below replace CEFW-only headline summaries with full 6-policy comparisons (`Random`, `Entropy`, `BALD`, `GO-CBED`, `EMA-JEPA`, `CEFW`) across key architectural milestones: **v10** (uncapped), **v15** (first capped), **v21** (pre-PR #65), and **v24** (latest pre-remediation, explicitly flagged for PR #65's mismatched `15/15` baseline epoch budget). *(Note: v23's cross-disease CEFW headline metrics are preserved in Section 4 below; its full 6-policy breakdown shared the same `15/15` baseline epoch budget as v24.)*

### 2.1 Type 2 Diabetes (T2D, 15 Seeds)

| Version (Baseline Epochs / Regime) | `j50_0` | `ens_rmse` | $\Delta\text{R@10}$ vs. JEPA | Random | Entropy (`t50W` / `SL`) | BALD | GO-CBED | EMA-JEPA | **CEFW** (`t50W` / `SL`) | Paired `CEFW − Entropy` (`p`, `W/T/L`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **v10** (`25/30 ep`, Uncapped) | `0.5567` | `0.2805` | `+0.3965` | `0.5560` | `0.5675` (`5.40` / `284.3`) | `0.5556` | `0.5658` | `0.5540` | **`0.6345`** (`9.93` / `286.3`) | **`+0.0670`** (`p=0.0011`, `13/0/2`) |
| **v15** (`20/20 ep`, First Capped) | `0.7711` | `0.0666` | `+0.4529` | `0.7716` | `0.7515` (`5.60` / `292.2`) | `0.7616` | `0.7664` | `0.7549` | **`0.7784`** (`7.00` / `293.8`) | **`+0.0269`** (`p=0.027`, `10/0/5`) |
| **v21** (`20/20 ep`, Pre-PR #65) | `0.7711` | `0.0671` | `+0.4553` | `0.7716` | `0.7515` (`5.60` / `292.2`) | `0.7616` | `0.7664` | `0.7549` | **`0.7963`** (`3.80` / `293.4`) | **`+0.0448`** (`p=0.00011`, `14/0/1`) |
| **v24** (`15/15 ep`*, Pre-Remediation) | `0.7711` | `0.0673` | `+0.5436`* | `0.7716` | `0.7515` (`5.60` / `292.2`) | `0.7616` | `0.7697` | `0.7574` | **`0.7927`** (`2.13` / `296.7`) | **`+0.0412`** (`p=3.1e-5`, `13/1/1`) |

### 2.2 Alzheimer's Disease / Neurodegeneration (AD-NS, 15 Seeds)

| Version (Baseline Epochs / Regime) | `j50_0` | `ens_rmse` | $\Delta\text{R@10}$ vs. JEPA | Random | Entropy (`t50W` / `SL`) | BALD | GO-CBED | EMA-JEPA | **CEFW** (`t50W` / `SL`) | Paired `CEFW − Entropy` (`p`, `W/T/L`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **v10** (`25/30 ep`, Uncapped) | `0.8783` | `0.0788` | `+0.2210` | `0.8955` | `0.9330` (`2.87` / `284.9`) | `0.9231` | `0.9008` | `0.9025` | **`0.9603`** (`3.07` / `283.6`) | **`+0.0273`** (`p=0.0035`, `13/0/2`) |
| **v15** (`20/20 ep`, First Capped) | `0.9414` | `0.0419` | `+0.2802` | `0.9534` | `0.9701` (`3.60` / `279.9`) | `0.9647` | `0.9525` | `0.9542` | **`0.9855`** (`2.93` / `278.1`) | **`+0.0154`** (`p=0.0026`, `11/4/0`) |
| **v21** (`20/20 ep`, Pre-PR #65) | `0.9414` | `0.0415` | `+0.2810` | `0.9534` | `0.9701` (`3.60` / `279.9`) | `0.9647` | `0.9521` | `0.9542` | **`0.9854`** (`2.73` / `279.2`) | **`+0.0154`** (`p=0.0104`, `10/3/2`) |
| **v24** (`15/15 ep`*, Pre-Remediation) | `0.9414` | `0.0416` | `+0.3575`* | `0.9534` | `0.9701` (`3.60` / `279.9`) | `0.9647` | `0.9521` | `0.9531` | **`0.9850`** (`2.93` / `278.8`) | **`+0.0150`** (`p=0.0058`, `11/3/1`) |

*\*Flagged as mismatched baseline budget: PR #65 cut `jepa_baseline.epochs` and `go_cbed_baseline.epochs` to `15`, which dropped EMA-JEPA R@10 (`0.4649 -> 0.3833` on T2D; `0.7120 -> 0.6353` on AD-NS) and inflated $\Delta\text{R@10}$. Matched budgets (`35/30`) are restored for the upcoming clean verification run.*

---

## 3. Stage 1 & Stage 2 Verification Summary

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

## 4. Historical Canonical 15-Seed Dual-T4 Trajectory (v1–v24, Pre-Remediation)

Targets (internal engineering gates): Coverage `>= 0.90` | Val AUROC `>= 0.70` | $\Delta\eta$ RMSE `<= 0.08` | $U_0$ ECE `<= 0.05` | AUSSC J@50 `>= 0.90` | Harness Runtime `<= 1200s`.
Note that v22–v24 ran with PR #65's mismatched `15/15` baseline epoch budget (now reverted to `35/30`).

| Version | Commit | PR | Coverage (`>= 0.90`) | Val AUROC (`>= 0.70`) | $\Delta\eta$ RMSE (`<= 0.08`) | $U_0$ ECE (`<= 0.05`) | CEFW AUSSC J@50 | Harness Runtime | Notes |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **v1** | `e6c5393` | #46 | `0.8457` | `0.6568` | `0.1489` | `0.0951` | `0.8174` | *CPU* | CPU baseline (`jepa/go=35/30 ep`) |
| **v4** | `c3f2d7d` | #48 | `0.8714` | `0.6553` | `0.1329` | `0.0936` | `0.8139` | **`891.13s`** | First Dual-T4 run |
| **v5** | `f814c59` | #49 | `0.8914` | `0.6611` | `0.1301` | `0.1007` | `0.8391` | `1406.67s` | 4-gap initial tuning |
| **v7** | `4f566f5` | #50 | `0.8829` | `0.6767` | `0.1107` | `0.0987` | `0.8681` | **`1195.07s`** | Faithful delta, scorer ens |
| **v8** | `58d2916` | #51 | **`0.9143`** | `0.6807` | `0.0982` | `0.0803` | **`0.9083`** | `1469.08s` | First Cov + AUSSC PASS |
| **v9** | `15de76e` | #52 | `0.8971` | `0.6881` | `0.1198` | `0.0913` | `0.8759` | `1402.58s` | HGT+SIGN-MLP hybrid |
| **v10** | `4d3851d` | #53 | **`0.9114`** | **`0.7040`** | `0.1796` | `0.0819` | `0.7974` | `1331.51s` | Uncapped (`25/30 ep`); strong CEFW−Entropy (`+0.0670` T2D, `+0.0273` AD-NS) |
| **v11** | `c8ba82c` | #54 | `0.8971` | `0.6920` | `0.0826` | `0.0657` | `0.8251` | **`1181.76s`** | Decoupled non-null head |
| **v12** | `bada0a5` | #55 | **`0.9086`** | `0.6901` | `0.0887` | `0.0727` | `0.8872` | `1290.18s` | StructuralGBDT scorer |
| **v13** | `606aea5` | #56 | **`0.9000`** | `0.6955` | **`0.0629`** | `0.0704` | `0.8828` | `1207.34s` | Bounded readouts |
| **v14** | `6043464` | #57 | **`0.9114`** | `0.6964` | **`0.0632`** | `0.1034` | `0.8843` | `1246.57s` | Margin + `tau_cal` AUSSC |
| **v15** | `f0ea180` | #58 | **`0.9200`** | **`0.7002`** | **`0.0542`** | `0.0722` | `0.8819` | **`1124.88s`** | First capped (`20/20 ep`); AUROC locked (`T2D 0.7400 / AD-NS 0.6603`); `j50_0` jumped to `0.7711 / 0.9414` |
| **v16** | `d457e86` | #59 | **`0.9143`** | **`0.7002`** | **`0.0542`** | `0.0747` | `0.8761` | **`1181.12s`** | Decoupled LOTO |
| **v17** | `86cf0d3` | #60 | **`0.9171`** | **`0.7002`** | **`0.0541`** | `0.0729` | `0.8778` | **`1156.90s`** | LUCB + GroupDRO LOTO |
| **v18** | `a6aedcc` | #61 | **`0.9171`** | **`0.7002`** | **`0.0541`** | `0.0554` | `0.8727` | **`1154.84s`** | Median LOTO (T2D `0.0386`, AD-NS `0.0722`) |
| **v19** | `e336d1f` | #62 | **`0.9200`** | **`0.7002`** | **`0.0543`** | `0.0584` | `0.8890` | **`1174.72s`** | Shortlist agreement E-CSC |
| **v20** | `6da6fbb` | #63 | **`0.9086`** | **`0.7002`** | **`0.0543`** | `0.0586` | `0.8675` | **`1149.10s`** | Unweighted outcome CE |
| **v21** | `cac6a9b` | #64 | **`0.9200`** | **`0.7002`** | **`0.0543`** | `0.0524` | `0.8909` | `1209.91s` | Pre-PR #65 (`20/20 ep`); EB LOTO `b_nn` shrinkage + misclass-focused E-CSC |
| **v22** | `60a7b73` | #65 | **`0.9114`** | **`0.7002`** | **`0.0544`** | **`0.0521`** | `0.8739` | **`1108.68s`** | *Mismatched `15/15` baseline epochs*; EB LOTO `log_T_nn` shrinkage |
| **v23** | `da94e02` | #66 | **`0.9257`** | **`0.7002`** | **`0.0542`** | `0.0684` | **`0.8945`** | **`1154.62s`** | *Mismatched `15/15` baseline epochs*; Cov `0.9257` (T2D `0.9543`, AD-NS `0.9257`); CEFW AUSSC T2D `0.8022`, AD-NS `0.9868` |
| **v24** | `e005cd7` | #67 | **`0.9143`** | **`0.7002`** | **`0.0544`** | `0.0575` | `0.8889` | **`1110.50s`** | *Mismatched `15/15` baseline epochs*; latest pre-remediation run (tuning halted after v24) |

---

## 5. Architectural Evolution & ML/Statistical Rationale (PR #43–#67 / v1–v24)

### 5.1 Base Scorer Evolution & Causal-Cap Audit
- **HGT $\to$ Feature-Skip HGT Ensemble (v4–v8, PR #48–#51)**: Added AUC-pair loss, feature dropout, EMA, and 3-member bootstrap ensembles to stabilize ranking on sparse disease graphs (`0.6553 -> 0.6807`).
- **HGT + SIGN-MLP Hybrid $\to$ GBDT-SIGN $\to$ SmoothLinearSIGN (v9–v11, PR #52–#54)**: Adding multi-hop SIGN diffusion features pushed val AUROC to `0.7040` in v10, with uncapped counterfactual shifts (`ens_rmse = 0.2805` T2D, `0.0788` AD-NS) and large active-learning headroom (`j50_0 = 0.5567` T2D, `0.8783` AD-NS; `CEFW − Entropy = +0.0670` T2D, `+0.0273` AD-NS).
- **StructuralGBDT + Bounded Causal Readouts (v12–v15, PR #55–#58)**: Introduced `StructuralGBDTScorer` with `structural_gbdt_causal_residual_cap: 0.85`, `sign_mlp_causal_logit_cap: 1.10`, and per-family temperature calibration (`calibrate_family_temperatures: true`), locking val AUROC at `0.7002`. Peer review highlighted that capping causal residuals shrinks $\text{std}(\Delta\eta_{\text{true}})$ and raises Round-0 `j50_0` (`0.7711` T2D, `0.9414` AD-NS); accordingly, `delta_nrmse` and `--disable-causal-caps` are now built into the runner for transparent capped vs. uncapped evaluation.

### 5.2 Counterfactual World Model & `delta_head` Evolution
- **State-Conditioned Delta Head & Faithful Heteroscedastic $\beta$-NLL (PR #47, v7–v8)**: Replaced unconstrained latent-only shift regression with a wide state-conditioned `delta_head`, faithful heteroscedastic variance decoupling (`mu_hat.detach()` in NLL), and ridge-affine validation scale calibration (`calibrate_delta_scale: true`).
- **Decoupled Non-Null Outcome Head & V-REx/Moment Invariance (v11–v15, PR #54–#58)**: Separated binary non-null detection ($P(o \neq 0)$) from conditional sign prediction ($P(o = +1 \mid o \neq 0)$) with cosine outcome head, `mask_unseen_tissue_ego: true`, `nonnull_zv_dropout: 0.20`, and V-REx tissue-invariance (`vrex_outcome_weight: 2.5`).

### 5.3 Out-of-Tissue ($U_0$) Calibration & LOTO Evolution
- **Decoupled LOTO Calibration + Median Fold Aggregation + EB Shrinkage (v16–v24, PR #59–#67)**: Factorized decoupled LOTO calibration (`T_nn, b_nn, T_sign`) with coordinate-wise median fold aggregation (`loto_decoupled_fold_agg: "median"`), unweighted outcome CE, and Empirical-Bayes shrinkage with a $G_0$ OOF non-degradation gate reduced cross-disease $U_0$ ECE from `0.0951` (v1) to `0.0521–0.0575` (v22–v24).

### 5.4 Active Acquisition (E-CSC) & Conformal Shortlist Guarantees
- **Analytical E-CSC + Posterior Shortlist Agreement (v14–v24)**: Replaced heuristic entropy/BALD with closed-form Expected Conformal-Shortlist Crossing (`score_ecsc_queries`), posterior Top-$K$ threshold rollout (`use_tau_cal: true`), conformal ambiguity margin reduction (`include_margin: true`), and posterior shortlist agreement (`shortlist_agree_post_tau: true`).
- **ESS-Aware & Per-Stratum PAC Mondrian Conformal Coverage (PR #45, #50, #51, #55, #57)**: Mondrian TV-aware density-ratio calibration (`use_mondrian_tv: true`, `adaptive_density_ratio: true`, `tv_gamma: 0.80`) with finite-sample PAC bounds (`pac_delta: 0.012`) maintained worst-case cross-disease coverage above `0.90` (`0.9143–0.9257`) while keeping mean shortlist sizes (`SL Size`) tightly matched to baselines (`~278–297` genes).

---

## 6. Zero Data Leakage & Split-Integrity Architecture

Every model, calibration, and acquisition step enforces **100% zero data leakage** by construction and is guarded by automated AST and runtime tests (including under `python3 -O` where `assert` statements are stripped):

- **Disjoint Gene Splits**: Every seed strictly partitions genes via `split_train_genes_three_way` into `tr_fit` (base scorer training), `tr_val` (early stopping / stacking / temperature scaling), `cal_genes` (conformal calibration), and `cand_genes` (unlabeled active acquisition pool). `oracle.train_genes[:...]` slicing is prohibited.
- **Strict $G_0$ vs. $U_0$ Isolation**: All world-model replay pools (`tr_wm`, `va_sel_wm`, `va_cal_wm`) and LOTO calibration folds (`build_loto_replay_pool`, `partition_loto_fold_replay`, `fit_decoupled_loto_calibration`) operate **strictly on observed tissues in $G_0$**. Held-out tissues ($U_0$), `cand_genes`, and oracle labels (`_oracle_outcome`, `_oracle_beta`) are never read during training, LOTO calibration, or E-CSC acquisition.
- **Shortcut & Cache Safety**: `AD_LEAK_COLS` are masked strictly on world-model ego lookups via `MaskedEgoCacheProxy` while preserving unmasked frozen-scorer targets; `_FULL_GRAPH_CACHE` guards against `id()`-reuse stale hits (PR #46); and `verify_oracle_integrity` / `verify_query_targets_in_candidates` enforce runtime boundary checks even under `-O` mode.

---

## 7. Dual-T4 GPU Parallelization, Vectorized `vmap` LOTO, & Runtime Attribution

- **Multi-GPU Seed Parallelism (`--num-gpus 2`)**: All 12 canonical/benchmark runners shard seeds across dual T4 GPUs using deterministic `spawn` workers (`seed_worker_rng`, `PYTHONHASHSEED=0`, `torch.use_deterministic_algorithms(True, warn_only=True)`).
- **Vectorized `torch.func.vmap` Training & LOTO**: Both the 5-member serving ensemble (`train_cefw_ensemble`) and per-fold LOTO ensembles (`_train_loto_fold_ensemble_vmap`) stack member parameters and execute forward/backward passes in a single `vmap(..., randomness="different")` call with FP32-safe losses and AMP autocast.
- **Separated Standalone CEFW Runtime vs. Multi-Policy Harness**: Rather than trimming neural baseline epochs (which was reverted from `15/15` back to `35/30`), `run_canonical_locked.py` now records per-stage wall-clock timings and reports `timing_breakdown.cefw_standalone_elapsed_sec` (base scorer + CEFW world model + LOTO + `cefw_canonical` episode, scaled by `num_devices_used`) alongside full harness `elapsed_sec`.
- **Automated CI & Kaggle Benchmarking (PR #43–#44)**: GitHub Actions runs syntax, full unit/integration tests, and `-O` leakage guards on every PR, and automatically triggers the Kaggle Dual-T4 15-seed T2D and AD-NS benchmark notebooks after `main` CI succeeds.
