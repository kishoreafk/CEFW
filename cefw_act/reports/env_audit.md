# CEFW-Act Environment & Data Endpoint Audit

**Date:** 2026-12-27  
**Workspace:** `/home/antigravity/cefw_act`  
**Python Environment:** `/home/antigravity/cefw_act/.venv/bin/python` (CPython 3.12.16 via `uv`)

## 1. Hardware Audit

| Resource | Measured Value | Spec Target / Note |
|---|---|---|
| GPU / CUDA | **None** (`nvidia-smi` not found; `torch.cuda.is_available() == False`) | Target mentions 16 GB T4/P100; this sandbox is **CPU-only**. All models auto-select CUDA when available, and Stage 1–3 benchmarks here record peak process **RSS RAM** honestly alongside N/A VRAM. |
| CPU | 4 vCPU, Intel(R) Xeon(R) CPU @ 2.30 GHz (x86_64, AVX2) | Sufficient for Stage 1–2 and bounded Stage 3 proxy replay |
| RAM | **15 GiB** total (15 GiB available) + 8.0 GiB swap | Spec assumes 30 GB; Stage 3 replay will use memory-efficient bounded subgraphs to stay well below 10 GB RSS |
| Disk | 98 GiB overlay (`/home/antigravity`), **85 GiB free** | Ample for cached open-access datasets and reports |

## 2. Installed Python Packages (`cefw_act/.venv`)

- Initial `torch==2.16.0+cpu` + `torch_geometric==2.8.1` failed on import (`AttributeError: module 'torch.jit' has no attribute 'script'`).
- Fixed cleanly by pinning:
  - `torch==2.6.0+cpu`
  - `torch_geometric==2.6.1`
  - `numpy==2.5.5`
  - `scipy==1.18.1`
  - `scikit-learn==1.10.0`
  - `pandas==3.1.2`
  - `polars==2.2.0`
  - `pyarrow==27.0.0`
  - `matplotlib==3.11.2`
  - `pyyaml==6.0.5`
  - `networkx==3.7`
  - `psutil==7.2.2`, `requests==2.28.1`, `tqdm==4.66.5`
- `torch_scatter`: **Not installed** (not required — `SignedHGTScorer` uses native pure-PyTorch `index_add_` / `scatter_`, ensuring full CPU & CUDA portability without compiled wheel issues).

## 3. Existing Workspace Asset Audit

- Checked `/home/antigravity` and `/shared`.
- **No prior FAIM-Exphormer Stage 3 data bundle is present on this VM** (clean workspace at conversation start).
- Therefore, Stage 1 & Stage 2 run on the deterministic synthetic signed-conflict oracle (`data/synthetic_oracle.py`), and Stage 3 fetches open-access biomedical data directly from verified live endpoints below (no fabricated data or reused unverified files).

## 4. Open Dataset Endpoint Connectivity

| Endpoint | HTTP / Probe Status | Notes |
|---|---|---|
| `https://pypi.org/simple/` | **200 OK** | Package installation working |
| `https://api.platform.opentargets.org/graphql` | **200 OK** | Live API reports `Open Targets platform API 26.12.0` (`dataVersion: 26.12`) |
| `https://ftp.ebi.ac.uk/pub/databases/opentargets/platform/` | **200 OK** | Verified releases include both `26.09/` and `26.12/` |
| `https://www.ebi.ac.uk/eqtl/` | **200 OK** | Note: legacy REST `/api/v2/datasets` returns deprecation notice redirecting to FTP |
| `https://ftp.ebi.ac.uk/pub/databases/spot/eQTL/r8/susie/` | **200 OK** | Release 8 SuSiE credible sets accessible (`QTS000001/` …); one transient connection reset observed on `/r8/` root probe |
| `https://pan.ukbb.broadinstitute.org/downloads/` | **200 OK** | Manifests live at `https://pan-ukb-us-east-1.s3.amazonaws.com/sumstats_release/phenotype_manifest.tsv.bgz` |
| `https://github.com/OpenBioLink/OpenBioLink` | **200 OK** | Repo reachable (GitHub unauthenticated REST API rate-limited from shared IP, raw/git reachable) |
| `https://github.com/mims-harvard/primekg` | **200 OK** | README notes PrimeKG superseded by OptimusKG; code repo reachable |
| `https://dataverse.harvard.edu/api/access/datafile/6180620` | **403 Forbidden** | Blocked by AWS ELB from this VM egress IP (both HEAD and ranged GET); Stage 3 should use OpenBioLink or Open Targets 26.09→26.12 + eQTL Catalogue r8 + Pan-UKBB directly (and/or OptimusKG/alternative mirror if reachable) |
