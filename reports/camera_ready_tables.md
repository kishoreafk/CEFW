# CEFW Camera-Ready Scientific Closure — Verified Tables & Audit

## 1. Provenance & Anti-Goodhart Lock

All benchmark metrics below are frozen under **Anti-Goodhart Scientific Closure** (zero iterative tuning on T2D/AD-NS, matched neural baseline epoch budgets, non-sharpening out-of-distribution LOTO bounds, and single-shot blind external validation on IBD with **zero** hyperparameter edits):

- **Phase 1 (Anti-Goodhart Lock & Capped/Uncapped Dual-T4 Closure)**: `main@e73824e` (PR #72)
- **Phase 2 (Read-Only Conformal Pareto Replay & Witness Audit)**: `main@8aaa17f` (PR #73)
- **Phase 3 (Single-Shot Blind External Validation on IBD)**: `main@3e1d0f2` (PRs #74-#76)
- **Matched Baseline Budgets**: `jepa_baseline.epochs=35`, `go_cbed_baseline.epochs=30`, `world_model.epochs=30`
- **Non-Sharpening LOTO & Conformal Lock**: `loto_t_nn_min=1.0`, `conformal.alpha=0.10` (`cefw_act/configs/canonical_locked.yaml`)
- **Blind External Generalization**: **0 hyperparameter edits** on IBD (`MONDO_0005265` + IBDverse `QTS000045`, PMID `42236949`, temporal split `ot_2609_ftp` -> OT `26.12`, `825,322` PrimeKG IBD edges stripped across `28` IBD nodes and `386` 2-hop drugs; `ibd_disease_edges = 0`).

## 2. Table 1 — Cross-Disease 6-Policy Acquisition Benchmark (15-Seed Dual-T4, Capped & Uncapped)

| Disease & Regime | Base AUROC | Round-0 J@50 | Random | Entropy | BALD | GO-CBED | EMA-JEPA | **CEFW AUSSC** | **CEFW Final J@50** | **Paired CEFW − Entropy** (Mean, Wilcoxon *p*, W/T/L) | t50W | SL Size | Min Cell Cov | Standalone / Full Runtime |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **T2D** (Capped) | `0.7400` | `0.7711 ± 0.0617` | `0.7716` | `0.7515` | `0.7616` | `0.7677` | `0.7583` | **`0.7984 ± 0.0497`** | **`0.8250 ± 0.0662`** | **`+0.0469`** (*p*=0.00189, `12W/1T/2L`) | `3.40` | `294.83` | `0.9713` | `1081.57s` / `1291.34s` |
| **T2D** (Uncapped) | `0.7219` | `0.7899 ± 0.0591` | `0.7875` | `0.8033` | `0.7931` | `0.7877` | `0.7937` | **`0.8438 ± 0.0548`** | **`0.9059 ± 0.0652`** | **`+0.0405`** (*p*=0.000854, `14W/0T/1L`) | `4.20` | `295.81` | `0.9676` | `1044.19s` / `1235.52s` |
| **AD-NS** (Capped) | `0.6603` | `0.9414 ± 0.0404` | `0.9534` | `0.9701` | `0.9647` | `0.9526` | `0.9508` | **`0.9868 ± 0.0093`** | **`1.0000 ± 0.0000`** | **`+0.0167`** (*p*=0.00664, `10W/4T/1L`) | `2.87` | `277.88` | `0.9448` | `836.33s` / `995.13s` |
| **AD-NS** (Uncapped) | `0.6591` | `0.9190 ± 0.0390` | `0.9309` | `0.9561` | `0.9488` | `0.9387` | `0.9335` | **`0.9804 ± 0.0141`** | **`0.9974 ± 0.0098`** | **`+0.0243`** (*p*=0.00177, `14W/0T/1L`) | `3.20` | `279.08` | `0.9459` | `826.29s` / `976.38s` |
| **Blind IBD** (Capped) | `0.7012 ± 0.0383` | `0.8735 ± 0.0404` | `0.8802` | `0.9028` | `0.8977` | `0.8776` | `0.8819` | **`0.9394 ± 0.0283`** | **`0.9819 ± 0.0277`** | **`+0.0366`** (*p*=0.00147, `13W/2T/0L`) | `5.47` | `273.21` | `0.9209` | `765.94s` / `924.38s` |
| **Blind IBD** (Uncapped) | `0.6992 ± 0.0398` | `0.8388 ± 0.0702` | `0.8524` | `0.8735` | `0.8673` | `0.8522` | `0.8520` | **`0.9048 ± 0.0561`** | **`0.9492 ± 0.0467`** | **`+0.0313`** (*p*=0.000854, `12W/0T/3L`) | `7.20` | `277.02` | `0.9303` | `767.81s` / `919.19s` |

### Table 1b — Full 6-Policy Metrics (`AUSSC`, `Final J@50`, `t50W`, `SL Size`)

| Run | Policy | AUSSC J@50 (`mean ± std`) | Final J@50 (`mean ± std`) | `t50W` | `SL Size` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **T2D** (Capped) | `Random` | `0.7716 ± 0.0496` | `0.7703 ± 0.0501` | `2.87` | `287.22` |
| **T2D** (Capped) | `Entropy` | `0.7515 ± 0.0498` | `0.7158 ± 0.0510` | `5.60` | `292.22` |
| **T2D** (Capped) | `BALD` | `0.7616 ± 0.0579` | `0.7542 ± 0.0581` | `2.80` | `287.35` |
| **T2D** (Capped) | `GO-CBED` | `0.7677 ± 0.0579` | `0.7662 ± 0.0514` | `0.73` | `284.97` |
| **T2D** (Capped) | `EMA-JEPA` | `0.7583 ± 0.0581` | `0.7484 ± 0.0622` | `4.00` | `290.51` |
| **T2D** (Capped) | **`CEFW`** | **`0.7984 ± 0.0497`** | **`0.8250 ± 0.0662`** | `3.40` | `294.83` |
| **T2D** (Uncapped) | `Random` | `0.7875 ± 0.0588` | `0.7917 ± 0.0547` | `3.07` | `292.87` |
| **T2D** (Uncapped) | `Entropy` | `0.8033 ± 0.0581` | `0.8226 ± 0.0610` | `5.27` | `294.77` |
| **T2D** (Uncapped) | `BALD` | `0.7931 ± 0.0574` | `0.7898 ± 0.0586` | `2.73` | `294.79` |
| **T2D** (Uncapped) | `GO-CBED` | `0.7877 ± 0.0579` | `0.7878 ± 0.0599` | `0.53` | `292.81` |
| **T2D** (Uncapped) | `EMA-JEPA` | `0.7937 ± 0.0551` | `0.8000 ± 0.0507` | `3.87` | `294.45` |
| **T2D** (Uncapped) | **`CEFW`** | **`0.8438 ± 0.0548`** | **`0.9059 ± 0.0652`** | `4.20` | `295.81` |
| **AD-NS** (Capped) | `Random` | `0.9534 ± 0.0345` | `0.9639 ± 0.0325` | `1.87` | `279.28` |
| **AD-NS** (Capped) | `Entropy` | `0.9701 ± 0.0266` | `0.9948 ± 0.0133` | `3.60` | `279.87` |
| **AD-NS** (Capped) | `BALD` | `0.9647 ± 0.0245` | `0.9818 ± 0.0240` | `2.87` | `279.09` |
| **AD-NS** (Capped) | `GO-CBED` | `0.9526 ± 0.0347` | `0.9614 ± 0.0341` | `2.27` | `278.23` |
| **AD-NS** (Capped) | `EMA-JEPA` | `0.9508 ± 0.0334` | `0.9586 ± 0.0261` | `1.60` | `279.70` |
| **AD-NS** (Capped) | **`CEFW`** | **`0.9868 ± 0.0093`** | **`1.0000 ± 0.0000`** | `2.87` | `277.88` |
| **AD-NS** (Uncapped) | `Random` | `0.9309 ± 0.0354` | `0.9437 ± 0.0353` | `1.87` | `281.42` |
| **AD-NS** (Uncapped) | `Entropy` | `0.9561 ± 0.0285` | `0.9872 ± 0.0299` | `3.67` | `279.71` |
| **AD-NS** (Uncapped) | `BALD` | `0.9488 ± 0.0260` | `0.9792 ± 0.0240` | `2.73` | `280.63` |
| **AD-NS** (Uncapped) | `GO-CBED` | `0.9387 ± 0.0291` | `0.9611 ± 0.0243` | `2.20` | `278.82` |
| **AD-NS** (Uncapped) | `EMA-JEPA` | `0.9335 ± 0.0361` | `0.9563 ± 0.0337` | `1.80` | `280.55` |
| **AD-NS** (Uncapped) | **`CEFW`** | **`0.9804 ± 0.0141`** | **`0.9974 ± 0.0098`** | `3.20` | `279.08` |
| **Blind IBD** (Capped) | `Random` | `0.8802 ± 0.0373` | `0.8876 ± 0.0395` | `3.80` | `274.57` |
| **Blind IBD** (Capped) | `Entropy` | `0.9028 ± 0.0356` | `0.9437 ± 0.0357` | `5.27` | `273.76` |
| **Blind IBD** (Capped) | `BALD` | `0.8977 ± 0.0364` | `0.9214 ± 0.0391` | `6.53` | `273.30` |
| **Blind IBD** (Capped) | `GO-CBED` | `0.8776 ± 0.0313` | `0.8827 ± 0.0344` | `2.40` | `273.40` |
| **Blind IBD** (Capped) | `EMA-JEPA` | `0.8819 ± 0.0414` | `0.8928 ± 0.0493` | `2.13` | `273.80` |
| **Blind IBD** (Capped) | **`CEFW`** | **`0.9394 ± 0.0283`** | **`0.9819 ± 0.0277`** | `5.47` | `273.21` |
| **Blind IBD** (Uncapped) | `Random` | `0.8524 ± 0.0590` | `0.8673 ± 0.0540` | `4.40` | `276.28` |
| **Blind IBD** (Uncapped) | `Entropy` | `0.8735 ± 0.0649` | `0.9081 ± 0.0626` | `5.67` | `277.03` |
| **Blind IBD** (Uncapped) | `BALD` | `0.8673 ± 0.0604` | `0.8912 ± 0.0617` | `5.73` | `276.89` |
| **Blind IBD** (Uncapped) | `GO-CBED` | `0.8522 ± 0.0608` | `0.8632 ± 0.0613` | `2.67` | `275.70` |
| **Blind IBD** (Uncapped) | `EMA-JEPA` | `0.8520 ± 0.0645` | `0.8587 ± 0.0638` | `2.47` | `278.29` |
| **Blind IBD** (Uncapped) | **`CEFW`** | **`0.9048 ± 0.0561`** | **`0.9492 ± 0.0467`** | `7.20` | `277.02` |

## 3. Table 2 — Counterfactual World-Model Accuracy, Anti-Collapse & Calibration

| Disease & Regime | `delta_rmse` | `std(Δη_true)` | **`delta_nRMSE`** | **CEFW R@10** | EMA-JEPA (35ep) R@10 | **`ΔR@10` (W/T/L)** | $U_0$ ECE$_{3c}$ (raw -> LOTO-cal) | $U_0$ ECE$_{nn}$ (raw -> LOTO-cal) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **T2D** (Capped) | `0.0674` | `0.1624` | **`0.4176`** | **`0.9222`** | `0.6413` | **`+0.2809`** (`15/0/0`) | `0.0421` -> `0.0356` | `0.0357` -> `0.0367` |
| **T2D** (Uncapped) | `0.0966` | `0.1542` | **`0.6331`** | **`0.9126`** | `0.6438` | **`+0.2688`** (`15/0/0`) | `0.0366` -> `0.0356` | `0.0372` -> `0.0397` |
| **AD-NS** (Capped) | `0.0414` | `0.0755` | **`0.5171`** | **`0.9932`** | `0.8558` | **`+0.1374`** (`15/0/0`) | `0.0683` -> `0.0668` | `0.0673` -> `0.0678` |
| **AD-NS** (Uncapped) | `0.0445` | `0.0837` | **`0.5077`** | **`0.9927`** | `0.8558` | **`+0.1369`** (`15/0/0`) | `0.0660` -> `0.0644` | `0.0708` -> `0.0711` |
| **Blind IBD** (Capped) | `0.0543` | `0.1052` | **`0.5132`** | **`0.9692`** | `0.7636` | **`+0.2057`** (`15/0/0`) | `0.1008` -> `0.1029` | `0.0936` -> `0.0950` |
| **Blind IBD** (Uncapped) | `0.0525` | `0.1081` | **`0.4951`** | **`0.9703`** | `0.7636` | **`+0.2067`** (`15/0/0`) | `0.0975` -> `0.1031` | `0.0977` -> `0.0999` |

## 4. Table 3 — Phase 2 Read-Only Conformal Efficiency–Coverage Pareto Sweep (`max_replay_err = 0.000000e+00`)

Read-only CPU replay over locked Phase 1 traces (`15 seeds × 5 rounds`, `max_replay_err = 0.000000e+00`). Recommended operating points: **Tight Nominal (`gamma=0.80`)** vs. **Conservative PAC (`delta=0.012, gamma=0.80`)**.

### T2D

| Operating Point | PAC | $\gamma$ | $\delta$ | Marginal Cov | Worst-Stratum Final Cov | Min Cell Cov | Mean SL Size (/350) | % Ambiguous | Singleton Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Nominal (gamma=1.00) | No | `1.00` | `—` | `0.9051` | `0.8885` | `0.8657` | `184.86` | `50.19%` | `49.81%` |
| Nominal (gamma=0.95) | No | `0.95` | `—` | `0.9065` | `0.8913` | `0.8714` | `186.43` | `50.66%` | `49.34%` |
| Nominal (gamma=0.85) | No | `0.85` | `—` | `0.9094` | `0.8941` | `0.8686` | `189.21` | `51.56%` | `48.44%` |
| **Nominal (gamma=0.80)** *(Tight Nominal)* | No | `0.80` | `—` | `0.9109` | `0.9008` | `0.8686` | `191.14` | `52.17%` | `47.83%` |
| Nominal (gamma=0.75) | No | `0.75` | `—` | `0.9118` | `0.9014` | `0.8686` | `192.62` | `52.64%` | `47.36%` |
| PAC (delta=0.1, gamma=0.80) | Yes | `0.80` | `0.1` | `0.9613` | `0.9586` | `0.9229` | `266.62` | `75.41%` | `24.59%` |
| PAC (delta=0.05, gamma=0.80) | Yes | `0.80` | `0.05` | `0.9668` | `0.9634` | `0.9343` | `277.30` | `78.61%` | `21.39%` |
| **PAC (delta=0.012, gamma=0.80)** *(Conservative PAC)* | Yes | `0.80` | `0.012` | `0.9763` | `0.9713` | `0.9543` | `294.83` | `83.78%` | `16.22%` |

### AD-NS

| Operating Point | PAC | $\gamma$ | $\delta$ | Marginal Cov | Worst-Stratum Final Cov | Min Cell Cov | Mean SL Size (/350) | % Ambiguous | Singleton Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Nominal (gamma=1.00) | No | `1.00` | `—` | `0.8970` | `0.8843` | `0.8400` | `225.92` | `61.97%` | `38.03%` |
| Nominal (gamma=0.95) | No | `0.95` | `—` | `0.8977` | `0.8872` | `0.8457` | `226.62` | `62.20%` | `37.80%` |
| Nominal (gamma=0.85) | No | `0.85` | `—` | `0.8986` | `0.8913` | `0.8514` | `227.89` | `62.60%` | `37.40%` |
| **Nominal (gamma=0.80)** *(Tight Nominal)* | No | `0.80` | `—` | `0.8988` | `0.8932` | `0.8514` | `228.28` | `62.72%` | `37.28%` |
| Nominal (gamma=0.75) | No | `0.75` | `—` | `0.8993` | `0.8947` | `0.8514` | `228.89` | `62.90%` | `37.10%` |
| PAC (delta=0.1, gamma=0.80) | Yes | `0.80` | `0.1` | `0.9302` | `0.9245` | `0.8943` | `261.81` | `73.18%` | `26.82%` |
| PAC (delta=0.05, gamma=0.80) | Yes | `0.80` | `0.05` | `0.9344` | `0.9285` | `0.8971` | `266.44` | `74.60%` | `25.40%` |
| **PAC (delta=0.012, gamma=0.80)** *(Conservative PAC)* | Yes | `0.80` | `0.012` | `0.9458` | `0.9448` | `0.9171` | `277.88` | `78.17%` | `21.83%` |

### Cross-Disease Mean

| Operating Point | PAC | $\gamma$ | $\delta$ | Marginal Cov | Worst-Stratum Final Cov | Min Cell Cov | Mean SL Size (/350) | % Ambiguous | Singleton Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Nominal (gamma=1.00) | No | `1.00` | `—` | `0.9011` | `0.8864` | `0.8528` | `205.39` | `56.08%` | `43.92%` |
| Nominal (gamma=0.95) | No | `0.95` | `—` | `0.9021` | `0.8892` | `0.8585` | `206.53` | `56.43%` | `43.57%` |
| Nominal (gamma=0.85) | No | `0.85` | `—` | `0.9040` | `0.8927` | `0.8600` | `208.55` | `57.08%` | `42.92%` |
| **Nominal (gamma=0.80)** *(Tight Nominal)* | No | `0.80` | `—` | `0.9049` | `0.8970` | `0.8600` | `209.71` | `57.45%` | `42.55%` |
| Nominal (gamma=0.75) | No | `0.75` | `—` | `0.9056` | `0.8981` | `0.8600` | `210.75` | `57.77%` | `42.23%` |
| PAC (delta=0.1, gamma=0.80) | Yes | `0.80` | `0.1` | `0.9458` | `0.9415` | `0.9086` | `264.22` | `74.30%` | `25.70%` |
| PAC (delta=0.05, gamma=0.80) | Yes | `0.80` | `0.05` | `0.9506` | `0.9460` | `0.9157` | `271.87` | `76.60%` | `23.39%` |
| **PAC (delta=0.012, gamma=0.80)** *(Conservative PAC)* | Yes | `0.80` | `0.012` | `0.9610` | `0.9581` | `0.9357` | `286.36` | `80.97%` | `19.02%` |

## 5. Table 4 — Top-50 Witness Gene Case Studies

| Disease | Witness Events / Unique Genes | Recurrent Top-50 Flip Witnesses | Largest Single-Seed Rank / Score Flips |
| :--- | :---: | :--- | :--- |
| **T2D** | `51` events / `39` unique genes | `PDE1C`, `ABO`, `LPL`, `VIPR2` (`2/15` seeds) | — |
| **AD-NS** | `43` events / `30` unique genes | `WNT10B`, `NDUFA12`, `TUFM` (`3/15` seeds) | **`BACE2`**: rank `114 -> 44`, `ΔScore = +0.6069` via `QTD000434_ROSMAP_DLPFC` |
| **Blind IBD** | `82` events / `53` unique genes | `CNR1` (`4/15`, `QTD000834_IBDverse_Naive_B`), `CCL3L3` (`3/15`, `QTD000826_IBDverse_CD8_TRM_TRGC2`), `PLD1`/`BST1`/`IFNLR1`/`EPHA1` (`2/15`) | **`WFS1`** (`80 -> 33`, `+0.8259` via `QTD000021_BLUEPRINT_monocyte`); **`MYH11`** (`49 -> 108`, `-0.7413` via `QTD000836_IBDverse_Plasma_B_CD38int`); **`PRKCA`** (`17 -> 44`, `-0.6550` via `QTD000826_IBDverse_CD8_TRM_TRGC2`) |

## 6. Honest Limitations & External Generalization Audit

- **Bulk-to-Single-Cell Calibration Shift on Blind IBD**: On single-shot blind external validation (`MONDO_0005265` + IBDverse `QTS000045`, PMID `42236949`), CEFW's held-out tissue calibration error is **`U0 ECE_3c = 0.1029`** (raw `0.1008`; uncapped `0.1031` / raw `0.0975`), which is higher than T2D (`0.0356`) and AD-NS (`0.0668`). This is an expected and transparently reported consequence of a **cross-technology domain shift**: the observed training graph $G_0$ consists of 4 bulk GTEx tissues (`40,611` edges: colon sigmoid, colon transverse, small intestine, blood), whereas the held-out query pool $U_0$ consists primarily of single-cell immune eQTLs (`48,232` edges across 8 IBDverse `QTS000045` single-cell types + BLUEPRINT monocyte + OneK1K CD14 Mono).
- **Safety Guarantees Under Technology Shift**: Despite this bulk-to-single-cell shift, the Phase 1 non-sharpening LOTO bound (`loto_t_nn_min = 1.0`) remains strictly conservative (**`LOTO T_nn = 1.0469`**), preventing over-confident probability sharpening, and PAC-Mondrian conformal prediction preserves valid worst-stratum finite-sample coverage (**`min_cell_cov = 0.9209 >= 0.90`** capped; **`0.9303 >= 0.90`** uncapped) while CEFW still outperforms Entropy across 15 seeds (`+0.0366`, Wilcoxon `p = 0.00147`, `13W/2T/0L` capped; `+0.0313`, Wilcoxon `p = 0.000854`, `12W/0T/3L` uncapped).
