# CEFW — Causal Edit-Flow World Model

**CEFW** (*Causal Edit-Flow World Model*) is a zero-leakage active experimental design and counterfactual world-modeling framework for cross-disease CRISPR/perturbation target prioritization, evaluated on locked 15-seed **Type 2 Diabetes (T2D)** and **Alzheimer's Disease / Neurodegeneration (AD-NS)** benchmarks.

Given an observed multi-tissue biological graph $G_0$ (PrimeKG + GTEx/eQTL/Open Targets overlays), CEFW:
1. Scores candidate disease genes with a calibrated structural/graph base scorer (`SignedHGTScorer` + `SIGN-MLP` + `StructuralGBDT`).
2. Predicts counterfactual edge-edit outcomes ($o \in \{-1, 0, +1\}$) and scorer logit shifts ($\Delta\eta$) on held-out tissues ($U_0$) using a 5-member probabilistic world-model ensemble with **Leave-One-Tissue-Out (LOTO)** decoupled calibration.
3. Selects high-value perturbation queries via **Expected Conformal-Shortlist Crossing (E-CSC)** active acquisition with submodular gene-diversity batching and **PAC / Mondrian conformal shortlist coverage** guarantees.

---

## Peer-Review Audit & Remediation Status

> **Policy Notice**: **Iterative T2D/AD-NS hyperparameter tuning has been halted after v24** (`e005cd7`, PR #67) to prevent adaptive meta-overfitting on the two primary benchmark diseases. All v25 tuning changes have been reverted, and the repository has pivoted to **Peer-Review Remediation & Evaluation Integrity**.

Four mandatory scientific-integrity fixes have been implemented prior to the clean verification run:
1. **Matched Baseline Epoch Budgets Restored (`35 / 30`) & Standalone CEFW Runtime Separated**: Restored `jepa_baseline.epochs: 35` and `go_cbed_baseline.epochs: 30` in `cefw_act/configs/canonical_locked.yaml` (undoing PR #65's cut to `15/15`, which dropped EMA-JEPA R@10 from `0.4649 -> 0.3833` on T2D and `0.7120 -> 0.6353` on AD-NS and inflated $\Delta\text{R@10}$). Added per-stage timings and GPU-pool-scaled **`cefw_standalone_elapsed_sec`** in `timing_breakdown` so CEFW runtime is reported separately from the 10-policy benchmark harness.
2. **Causal-Cap & Round-0 Saturation Audit (`v10` Uncapped vs. `v15–v24` Capped)**: Added scale-normalized RMSE (`delta_nrmse = delta_rmse / std(Δη_true)`) and `delta_true_std` to `evaluate_cefw_world_model` / `evaluate_cefw_ensemble`, plus a `--disable-causal-caps` CLI diagnostic flag in `run_canonical_locked.py` so capped vs. uncapped ablations can be audited cleanly without modifying locked configs.
3. **Iterative T2D/AD-NS Hyperparameter Tuning Halted**: No further CEFW hyperparameters are tuned against T2D or AD-NS.
4. **Full 6-Policy + `t50W` + `SL Size` + Paired Stats Reporting Standard Adopted**: `run_canonical_locked.py` now emits a top-level `summary` block with Round-0 J@50 (`j50_0`), world-model audit metrics (`ens_delta_rmse`, `ens_delta_true_std`, `ens_delta_nrmse`, `delta_r10_vs_jepa`), full 6-policy statistics (`aussc_jaccard50`, `final_jaccard50`, `cum_top50_witnesses` [`t50W`], `final_top50_witness_precision`, `mean_shortlist_size` [`SL Size`], `mean_coverage`, `min_coverage`), and paired `CEFW − Entropy` significance tests (`ttest_rel`, Wilcoxon, `W/T/L`).

---

## Verified 15-Seed Dual-T4 Full 6-Policy Comparison Tables

All numbers below are verified 15-seed Kaggle Dual-T4 means on **AUSSC J@50** across all 6 main policies (`Random`, `Entropy`, `BALD`, `GO-CBED`, `EMA-JEPA`, `CEFW`), alongside Round-0 `j50_0`, world-model `ens_rmse` & $\Delta\text{R@10}$ vs. EMA-JEPA, top-50 witness count (`t50W`), mean conformal shortlist size (`SL Size`), and paired `CEFW − Entropy` statistics.

### Type 2 Diabetes (T2D, 15 Seeds)

| Version (Baseline Epochs / Regime) | `j50_0` | `ens_rmse` | $\Delta\text{R@10}$ vs. JEPA | Random | Entropy (`t50W` / `SL`) | BALD | GO-CBED | EMA-JEPA | **CEFW** (`t50W` / `SL`) | Paired `CEFW − Entropy` (`p`, `W/T/L`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **v10** (`25/30 ep`, Uncapped) | `0.5567` | `0.2805` | `+0.3965` | `0.5560` | `0.5675` (`5.40` / `284.3`) | `0.5556` | `0.5658` | `0.5540` | **`0.6345`** (`9.93` / `286.3`) | **`+0.0670`** (`p=0.0011`, `13/0/2`) |
| **v15** (`20/20 ep`, First Capped) | `0.7711` | `0.0666` | `+0.4529` | `0.7716` | `0.7515` (`5.60` / `292.2`) | `0.7616` | `0.7664` | `0.7549` | **`0.7784`** (`7.00` / `293.8`) | **`+0.0269`** (`p=0.027`, `10/0/5`) |
| **v21** (`20/20 ep`, Pre-PR #65) | `0.7711` | `0.0671` | `+0.4553` | `0.7716` | `0.7515` (`5.60` / `292.2`) | `0.7616` | `0.7664` | `0.7549` | **`0.7963`** (`3.80` / `293.4`) | **`+0.0448`** (`p=0.00011`, `14/0/1`) |
| **v24** (`15/15 ep`*, Pre-Remediation) | `0.7711` | `0.0673` | `+0.5436`* | `0.7716` | `0.7515` (`5.60` / `292.2`) | `0.7616` | `0.7697` | `0.7574` | **`0.7927`** (`2.13` / `296.7`) | **`+0.0412`** (`p=3.1e-5`, `13/1/1`) |

### Alzheimer's Disease / Neurodegeneration (AD-NS, 15 Seeds)

| Version (Baseline Epochs / Regime) | `j50_0` | `ens_rmse` | $\Delta\text{R@10}$ vs. JEPA | Random | Entropy (`t50W` / `SL`) | BALD | GO-CBED | EMA-JEPA | **CEFW** (`t50W` / `SL`) | Paired `CEFW − Entropy` (`p`, `W/T/L`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **v10** (`25/30 ep`, Uncapped) | `0.8783` | `0.0788` | `+0.2210` | `0.8955` | `0.9330` (`2.87` / `284.9`) | `0.9231` | `0.9008` | `0.9025` | **`0.9603`** (`3.07` / `283.6`) | **`+0.0273`** (`p=0.0035`, `13/0/2`) |
| **v15** (`20/20 ep`, First Capped) | `0.9414` | `0.0419` | `+0.2802` | `0.9534` | `0.9701` (`3.60` / `279.9`) | `0.9647` | `0.9525` | `0.9542` | **`0.9855`** (`2.93` / `278.1`) | **`+0.0154`** (`p=0.0026`, `11/4/0`) |
| **v21** (`20/20 ep`, Pre-PR #65) | `0.9414` | `0.0415` | `+0.2810` | `0.9534` | `0.9701` (`3.60` / `279.9`) | `0.9647` | `0.9521` | `0.9542` | **`0.9854`** (`2.73` / `279.2`) | **`+0.0154`** (`p=0.0104`, `10/3/2`) |
| **v24** (`15/15 ep`*, Pre-Remediation) | `0.9414` | `0.0416` | `+0.3575`* | `0.9534` | `0.9701` (`3.60` / `279.9`) | `0.9647` | `0.9521` | `0.9531` | **`0.9850`** (`2.93` / `278.8`) | **`+0.0150`** (`p=0.0058`, `11/3/1`) |

*\*Flagged as mismatched baseline budget: PR #65 trimmed `jepa_baseline.epochs` and `go_cbed_baseline.epochs` to `15`, which artificially inflated $\Delta\text{R@10}$ vs. EMA-JEPA. Matched budgets (`35/30`) are now restored in `canonical_locked.yaml`.*

---

## Documentation & Evaluation Links

- **Full Results & Architecture History**: [`docs/RESULTS_AND_ARCHITECTURE_HISTORY.md`](docs/RESULTS_AND_ARCHITECTURE_HISTORY.md) — Peer-Review Audit & Remediation Status, full 6-policy comparison tables (`v10`, `v15`, `v21`, `v23`, `v24`), complete v1–v24 trajectory, Stage 1 & Stage 2 verification gates, zero-leakage guarantees, and Dual-T4 GPU / `vmap` engineering.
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
  --disease t2d --seeds 42,123,2026 --out-name canonical_t2d.json --num-gpus 2

# 5. Optional uncapped causal-cap diagnostic ablation (zeroes base_scorer causal caps without editing YAML)
PYTHONPATH=. python3 cefw_act/scripts/run_canonical_locked.py \
  --config cefw_act/configs/canonical_locked.yaml \
  --disease t2d --seeds 42,123,2026 --out-name canonical_t2d_uncapped.json --num-gpus 2 \
  --disable-causal-caps
```
