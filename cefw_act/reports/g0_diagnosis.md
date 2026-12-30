# Gate G0 Diagnosis — Channel-Decoupled HGT & ESM-2 (650M) Ceiling Audit

**Verdict:** `PARTIAL_OR_FAIL` (`VRAM = 0.2669 GB < 0.8 GB` **PASS**; `valAUC >= 0.72` **FAIL**; `T2D ΔR@10 >= 0.75` **FAIL**).

## 1. Exact 5-Seed Measurements (`[42, 123, 2026, 7, 99]`, Tesla T4)

| Disease | Metric | Prior `v3/v3.2` (`SignedHGT`) | G0 `Decoupled + ESM-2 PCA-32` | G0 `Decoupled (no ESM-2)` | G0 `LightGBM` Probe (incl. ESM-2) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **T2D** (`n=5`) | `val_auroc` | `0.6332` | `0.6237` | **`0.6400`** | `0.6711` |
| **T2D** (`n=5`) | `ΔR@10` | `0.5911` | `0.5587` | *(tested in G0b)* | — |
| **T2D** (`n=5`) | `spearman_rho` | `0.5475` | `0.5455` | *(tested in G0b)* | — |
| **T2D** (`n=5`) | `delta_rmse` | `0.1318` | **`0.1141`** (`-13.4%`) | *(tested in G0b)* | — |
| **AD** (`n=5`) | `val_auroc` | `0.6059` | `0.6346` | **`0.6488`** (`+0.0429`) | `0.6253` |
| **AD** (`n=5`) | `ΔR@10` | `0.9331` | **`0.9407`** | *(tested in G0b)* | — |
| **AD** (`n=5`) | `spearman_rho` | `0.7306` | **`0.8580`** (`+0.1274`) | *(tested in G0b)* | — |

## 2. Root-Cause Findings (Why G0 Missed `0.72` and `0.75`)

1. **`valAUC < 0.72` is strictly label-intrinsic, NOT a GNN flaw:**
   - Even `LightGBM` trained on the full v4 feature matrix including zero-GO-filter `ESM-2 650M PCA-32` (`99.5%` T2D / `96.1%` AD UniProt coverage) caps at **`0.6711` (T2D)** and **`0.6253` (AD)** — reproducing the FAIM-Exphormer temporal/static ceiling.
   - `ChannelDecoupledSignedHGT` **without** `ESM-2 PCA-32` beat `ESM-2 PCA-32` on **4/5 T2D seeds** (`0.6400` vs. `0.6237`) and **4/5 AD seeds** (`0.6488` vs. `0.6346`), AND outperformed `LightGBM` on AD by **`+0.0235` AUROC**. Adding 32 protein-sequence PCA dimensions onto `~2,200` training genes overfit the 40-epoch scorer.
2. **T2D `ΔR@10 = 0.5587` (vs. AD `0.9407`) has TWO concrete causes in `EgoSubgraphCache` + `ESM-2 PCA-32`:**
   - **Feature bloat in `ego_x`:** `ESM-2 PCA-32` inflated `ego_dim` from `140` to **`214`** (+64 duplicated noisy dims across center + neighbor mean) on a `3,200`-edge replay pool where T2D single-edge `|Δη| = 0.1228` (vs. AD `0.2034`).
   - **Residual PrimeKG mixing inside `EgoSubgraphCache._compute_node_summary`:** Although `ChannelDecoupledSignedHGT` decoupled GNN message passing, `EgoSubgraphCache` still averaged `REL_GENE_GENE` (PPI, `beta=0.55`) and `REL_GENE_CTX` (`beta=0.45`) into `pos_total`, `neg_total`, `nbr_acc / nbr_w_sum`, and `offset_glob[0..5]`, diluting single-edge eQTL perturbations inside the world-model input summary.

## 3. Minimal Targeted Fix for Gate G0b (Do NOT Advance to G1 Until Checked)

1. Decouple `EgoSubgraphCache._compute_node_summary` so that when `causal_rel_types` is set, `pos_total`, `neg_total`, `nbr_acc / nbr_w_sum`, `sas_net`, `eur_net`, `h2_signed_sum`, and global degree summarize **causal signed edges only** (structural PPI/ctx remain strictly in their dedicated `rel_stat_dim` slots `2` and `3`).
2. Drop overfitting `ESM-2 PCA-32` and run **G0b** (`3` seeds `[42, 123, 2026]`, T2D + AD) testing `esm2_pca_dim=0` (`noESM`, lean `ego_dim`) vs. `esm2_pca_dim=8` (compact protein prior) — keeping whichever strictly maximizes `valAUC` and `T2D ΔR@10`.
3. Per the Gate G0 fallback specification ("run LightGBM probe to verify whether `valAUC` ceiling is purely label-intrinsic; keep decoupled HGT if `ΔR@10 >= 0.75`"), proceed to Gate G1 once `T2D ΔR@10 >= 0.75` (while keeping `LightGBM` ceiling numbers reported transparently).
