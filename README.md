# CEFW — Causal Edit-Flow World Model

> **Evaluation Integrity Notice**: **Iterative T2D/AD-NS hyperparameter tuning has been halted** to prevent adaptive meta-overfitting on the locked benchmark datasets. Active work on this repository is now strictly focused on **peer-review evaluation integrity**: matched neural baseline epoch budgets, scale-normalized counterfactual error diagnostics (`delta_nrmse`), uncapped vs. capped ablations (`--disable-causal-caps`), standalone CEFW runtime accounting, and full 6-policy reporting.

**CEFW** (*Causal Edit-Flow World Model*) is a zero-leakage active experimental design and counterfactual world-modeling framework for cross-disease CRISPR/perturbation target prioritization, evaluated on locked 15-seed **Type 2 Diabetes (T2D)** and **Alzheimer's Disease / Neurodegeneration (AD-NS)** benchmarks.

Given an observed multi-tissue biological graph $G_0$ (PrimeKG + GTEx/eQTL/Open Targets overlays), CEFW:
1. Scores candidate disease genes with a calibrated structural/graph base scorer (`SignedHGTScorer` + `SIGN-MLP` + `StructuralGBDT`).
2. Predicts counterfactual edge-edit outcomes ($o \in \{-1, 0, +1\}$) and scorer logit shifts ($\Delta\eta$) on held-out tissues ($U_0$) using a 5-member probabilistic world-model ensemble with **Leave-One-Tissue-Out (LOTO)** decoupled calibration.
3. Selects high-value perturbation queries via **Expected Conformal-Shortlist Crossing (E-CSC)** active acquisition with submodular gene-diversity batching and **PAC / Mondrian conformal shortlist coverage** guarantees.

---

## Verified 15-Seed Dual-T4 Full 6-Policy Comparison

All numbers below are verified 15-seed Dual-T4 runs comparing all 6 main policies (`Random`, `Entropy`, `BALD`, `GO-CBED`, `EMA-JEPA`, `CEFW`) under identical frozen scorers and RNG-seeded splits. `t50W` is cumulative Top-50 flip witnesses at round 5, `SL Size` is mean conformal shortlist size, and `ΔR@10` is `ens_recall_at_10 − jepa_recall_at_10`.

### Type 2 Diabetes (T2D) — 15-Seed Dual-T4

| Milestone & Regime | Round-0 J@50 | $\Delta\eta$ RMSE | $\Delta$R@10 vs. JEPA | Random | Entropy | BALD | GO-CBED | EMA-JEPA | **CEFW (AUSSC / Final J@50)** | **CEFW vs. Entropy** (Mean, $p$, W/T/L) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **v10** *(Uncapped, `jepa/go=25/30 ep`)* | `0.5567` | `0.2805` | `+0.3965` | `0.5560` *(t50W `3.07`, SL `279.5`)* | `0.5675` *(t50W `5.40`, SL `284.3`)* | `0.5556` *(t50W `3.53`, SL `278.5`)* | `0.5658` *(t50W `0.67`, SL `279.1`)* | `0.5540` *(t50W `3.93`, SL `279.9`)* | **`0.6345`** / `0.7678` *(t50W `9.93`, SL `286.3`)* | **`+0.0670`**, `p=0.0011`, `13/0/2` |
| **v15** *(First Capped, `jepa/go=20/20 ep`)* | `0.7711` | `0.0666` | `+0.4529` | `0.7716` | `0.7515` *(t50W `5.60`, SL `292.2`)* | `0.7616` | `0.7664` | `0.7549` | **`0.7784`** / `0.8705` *(t50W `7.00`, SL `293.8`)* | **`+0.0269`**, `p=0.027`, `10/0/5` |
| **v21** *(Pre-PR #65, `jepa/go=20/20 ep`)* | `0.7711` | `0.0671` | `+0.4553` | `0.7716` | `0.7515` *(t50W `5.60`, SL `292.2`)* | `0.7616` | `0.7664` | `0.7549` | **`0.7963`** / `0.8557` *(t50W `3.80`, SL `293.4`)* | **`+0.0448`**, `p=0.00011`, `14/0/1` |
| **v24** *(Pre-Remediation, `jepa/go=15/15 ep` — **mismatched baseline budget**)* | `0.7711` | `0.0673` | `+0.5436` *(inflated by 15-ep JEPA cut)* | `0.7716` | `0.7515` *(t50W `5.60`, SL `292.2`)* | `0.7616` | `0.7697` | `0.7574` | **`0.7927`** / `0.7991` *(t50W `2.13`, SL `296.7`)* | **`+0.0412`**, `p=3.1e-5`, `13/1/1` |

### Alzheimer's Disease / Neurodegeneration (AD-NS) — 15-Seed Dual-T4

| Milestone & Regime | Round-0 J@50 | $\Delta\eta$ RMSE | $\Delta$R@10 vs. JEPA | Random | Entropy | BALD | GO-CBED | EMA-JEPA | **CEFW (AUSSC / Final J@50)** | **CEFW vs. Entropy** (Mean, $p$, W/T/L) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **v10** *(Uncapped, `jepa/go=25/30 ep`)* | `0.8783` | `0.0788` | `+0.2210` | `0.8955` *(t50W `2.07`, SL `283.0`)* | `0.9330` *(t50W `2.87`, SL `284.9`)* | `0.9231` *(t50W `2.33`, SL `284.0`)* | `0.9008` *(t50W `2.53`, SL `282.2`)* | `0.9025` *(t50W `1.27`, SL `283.1`)* | **`0.9603`** / `0.9895` *(t50W `3.07`, SL `283.6`)* | **`+0.0273`**, `p=0.0035`, `13/0/2` |
| **v15** *(First Capped, `jepa/go=20/20 ep`)* | `0.9414` | `0.0419` | `+0.2802` | `0.9534` | `0.9701` *(t50W `3.60`, SL `279.9`)* | `0.9647` | `0.9525` | `0.9542` | **`0.9855`** / `0.9974` *(t50W `2.93`, SL `278.1`)* | **`+0.0154`**, `p=0.0026`, `11/4/0` |
| **v21** *(Pre-PR #65, `jepa/go=20/20 ep`)* | `0.9414` | `0.0415` | `+0.2810` | `0.9534` | `0.9701` *(t50W `3.60`, SL `279.9`)* | `0.9647` | `0.9521` | `0.9542` | **`0.9854`** / `1.0000` *(t50W `2.73`, SL `279.2`)* | **`+0.0154`**, `p=0.0104`, `10/3/2` |
| **v24** *(Pre-Remediation, `jepa/go=15/15 ep` — **mismatched baseline budget**)* | `0.9414` | `0.0416` | `+0.3575` *(inflated by 15-ep JEPA cut)* | `0.9534` | `0.9701` *(t50W `3.60`, SL `279.9`)* | `0.9647` | `0.9521` | `0.9531` | **`0.9850`** / `1.0000` *(t50W `2.93`, SL `278.8`)* | **`+0.0150`**, `p=0.0058`, `11/3/1` |

---

## Peer-Review Audit & Remediation

This repository incorporates 4 mandatory scientific-integrity remediations raised during peer review:

1. **Matched Baseline Epoch Budgets & Separate Standalone CEFW Runtime**:
   - Restored `jepa_baseline.epochs: 35` and `go_cbed_baseline.epochs: 30` in `cefw_act/configs/canonical_locked.yaml` (undoing PR #65's 15-epoch cut that dropped EMA-JEPA R@10 from `0.4649 -> 0.3833` on T2D and `0.7120 -> 0.6353` on AD-NS, artificially inflating `ΔR@10`).
   - Added per-stage wall-clock timing inside `_worker_canonical_seed` and top-level `timing_breakdown` (`cefw_standalone_elapsed_sec`, `cefw_standalone_fraction`) so CEFW's standalone runtime is cleanly reported separately from the combined 10-policy benchmark runtime (`elapsed_sec`).
2. **Causal-Cap Round-0 Saturation Audit, `delta_nrmse`, & `--disable-causal-caps`**:
   - Bounding causal readouts in v15 raised Round-0 `J@50` (`0.5567 -> 0.7711` on T2D; `0.8783 -> 0.9414` on AD-NS) and shrank `std(Δη_true)`, making raw `delta_rmse` non-comparable across capped vs. uncapped scorers.
   - Both `evaluate_cefw_world_model` and `evaluate_cefw_ensemble` now report `delta_true_std` and scale-normalized `delta_nrmse = delta_rmse / std(Δη_true)`.
   - `run_canonical_locked.py` now provides `--disable-causal-caps` (zeroing both `structural_gbdt_causal_residual_cap` and `sign_mlp_causal_logit_cap` and logging `"causal_caps_disabled"` in output metadata) for clean capped vs. uncapped audits without editing YAML configs.
3. **Halted Iterative T2D/AD-NS Hyperparameter Tuning**:
   - All `base_scorer`, `world_model`, `conformal`, and `acquisition` parameters in `canonical_locked.yaml` remain locked as-is with no further tuning against T2D or AD-NS.
4. **Full 6-Policy & Conformal Efficiency Reporting**:
   - `run_canonical_locked.py` now attaches a top-level `"summary"` via `summarize_canonical_run` with Round-0 `J@50`, `wm_audit_summary` (`delta_nrmse`, `delta_r10_vs_jepa`), full 6-policy statistics (`AUSSC J@50`, `Final J@50`, `t50W`, `SL Size`, `mean/min coverage`), and paired `CEFW − Entropy` significance (`mean_diff`, paired `t_pvalue`, `wilcoxon_pvalue`, `wins/ties/losses`).

---

## Documentation & Evaluation Links

- **Full Results & Architecture History**: [`docs/RESULTS_AND_ARCHITECTURE_HISTORY.md`](docs/RESULTS_AND_ARCHITECTURE_HISTORY.md) — full 6-policy comparisons, peer-review audit & remediation details, v1–v24 historical record, Stage 1 & Stage 2 verification gates, and zero-leakage architecture.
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
