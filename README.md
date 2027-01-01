# CEFW — Causal Edit-Flow World Model

**CEFW** (*Causal Edit-Flow World Model*) is a zero-leakage active experimental design and counterfactual world-modeling framework for cross-disease CRISPR/perturbation target prioritization, evaluated on locked 15-seed **Type 2 Diabetes (T2D)** and **Alzheimer's Disease / Neurodegeneration (AD-NS)** benchmarks.

Given an observed multi-tissue biological graph $G_0$ (PrimeKG + GTEx/eQTL/Open Targets overlays), CEFW:
1. Scores candidate disease genes with a calibrated structural/graph base scorer (`SignedHGTScorer` + `SIGN-MLP` + `StructuralGBDT`).
2. Predicts counterfactual edge-edit outcomes ($o \in \{-1, 0, +1\}$) and scorer logit shifts ($\Delta\eta$) on held-out tissues ($U_0$) using a 5-member probabilistic world-model ensemble with **Leave-One-Tissue-Out (LOTO)** decoupled calibration.
3. Selects high-value perturbation queries via **Expected Conformal-Shortlist Crossing (E-CSC)** active acquisition with submodular gene-diversity batching and **PAC / Mondrian conformal shortlist coverage** guarantees.

---

## Live Canonical 15-Seed Dual-T4 Dashboard

> **Current Status**: **4 / 6 PASS** verified on Kaggle Dual-T4 (`v24`, commit `e005cd7`, PR #67). **v25** (this branch) targets **6 / 6 PASS** by (1) reverting `nonnull_logit_l2` (`0.02 -> 0.0`) to restore v22's `0.0521` raw model foundation and unlocking **centered LOTO sharpening (`loto_t_nn_min: 0.5`)** for underconfident AD-NS predictions (previously pinned at `T_nn = 1.000` on all 15 seeds), and (2) restoring v23's `0.8945` posterior-$\tau$ E-CSC core (`alpha=0.5, weight=4.0`) while continuing the monotonic diversity/temperature sweet spot (`canonical_diversity_rho: 0.55`, `canonical_temperature: 0.22`).

| Metric | Target | v1 Baseline (`e6c5393`) | v24 Verified (`e005cd7`) | All-Time Best (Version) | Remaining Gap | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Conformal Coverage** (`min(T2D, AD-NS)`) | `>= 0.90` | `0.8457` | **`0.9143`** *(T2D `0.9543`, AD-NS `0.9143`)* | **`0.9257`** *(v23)* | `0.0000` *(+0.0143 margin)* | **PASS** |
| **Base Scorer Val AUROC** (`mean`) | `>= 0.70` | `0.6568` | **`0.7002`** *(T2D `0.7400`, AD-NS `0.6603`)* | `0.7040` *(v10)* / `0.7002` *(locked v15+)* | `0.0000` *(+0.0002 margin)* | **PASS** |
| **World-Model $\Delta\eta$ RMSE** (`mean`) | `<= 0.08` | `0.1489` | **`0.0544`** *(T2D `0.0673`, AD-NS `0.0416`)* | `0.0541` *(v17/v18)* | `0.0000` *(-0.0256 margin)* | **PASS** |
| **Dual-T4 Mean Runtime** (`mean`) | `<= 1200s` | *CPU* (`891.13s` v4) | **`1110.50s`** *(T2D `1266.52s`, AD-NS `954.47s`)* | `1108.68s` *(v22; AD-NS `933.78s`)* | `0.00s` *(-89.50s margin)* | **PASS** |
| **Cross-Disease $U_0$ Outcome ECE** (`mean`) | `<= 0.05` | `0.0951` | `0.0575` *(T2D `0.0439`, AD-NS `0.0711`)* | **`0.0521`** *(v22: T2D `0.0366`, AD-NS `0.0676`)* | `+0.0075` *(+0.0021 vs v22 best)* | **v25 Target 1** |
| **Canonical AUSSC J@50** (`mean`) | `>= 0.90` | `0.8174` | `0.8889` *(T2D `0.7927`, AD-NS `0.9850`)* | `0.9083` *(v8)* / **`0.8945`** *(v23 post-v10)* | `-0.0111` *(-0.0055 vs v23 best)* | **v25 Target 2** |

---

## Documentation & Evaluation Links

- **Full Results & Architecture History**: [`docs/RESULTS_AND_ARCHITECTURE_HISTORY.md`](docs/RESULTS_AND_ARCHITECTURE_HISTORY.md) — complete v1–v25 metric trajectory, Stage 1 & Stage 2 verification gates, architectural rationale (PR #43–#68), zero-leakage guarantees, and Dual-T4 GPU / `vmap` engineering.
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
  --disease t2d --num-seeds 15 --num-gpus 2
```
