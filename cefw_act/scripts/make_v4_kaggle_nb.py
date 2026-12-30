"""Build a lightweight Kaggle T4 notebook bundling cefw_act source + running run_v4_gates.py."""

from __future__ import annotations

import argparse
import base64
import io
import json
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CODE_FILES = [
    "multi_gpu.py",
    "configs/proxy_replay.yaml",
    "configs/synthetic.yaml",
    "data/__init__.py",
    "data/synthetic_oracle.py",
    "data/ego_cache.py",
    "data/proxy_replay_v3.py",
    "data/proxy_replay_ad.py",
    "data/proxy_replay_v4.py",
    "models/__init__.py",
    "models/base_scorer.py",
    "models/edit_world_model.py",
    "models/baselines_wm.py",
    "models/replay_dataset.py",
    "acquisition/__init__.py",
    "acquisition/conformal_shortlist.py",
    "acquisition/witness_policy.py",
    "scripts/run_v4_gates.py",
]


def pack_cefw_tar_b64() -> str:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for rel in CODE_FILES:
            p = ROOT / rel
            if not p.exists():
                continue
            tf.add(str(p), arcname=f"cefw_act/{rel}")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--nb-name", default="run_v4_gate.ipynb")
    ap.add_argument("--cmd-args", required=True, help="CLI args passed to run_v4_gates.py")
    ap.add_argument("--out-json", required=True, help="Filename written in reports/")
    ap.add_argument("--machine-shape", default="NvidiaTeslaT4X2",
                    help="Kaggle machine_shape (default: NvidiaTeslaT4X2; use NvidiaTeslaT4 for single T4)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    b64 = pack_cefw_tar_b64()

    cell_0 = f'''import base64, io, os, subprocess, sys, tarfile, glob, urllib.request, torch
n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
print(f"CUDA available: {{torch.cuda.is_available()}} | device_count={{n_gpus}} | cpus={{os.cpu_count()}}")
for i in range(n_gpus):
    props = torch.cuda.get_device_properties(i)
    print(f"  cuda:{{i}} -> {{props.name}} ({{props.total_memory / 1e9:.2f}} GB VRAM)")
work = "/kaggle/working/proj"
os.makedirs(work, exist_ok=True)
raw = base64.b64decode("{b64}")
with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
    tf.extractall(work)
# Ensure __init__.py exists at package root
open(os.path.join(work, "cefw_act", "__init__.py"), "a").close()
os.makedirs(os.path.join(work, "cefw_act", "reports"), exist_ok=True)

# Download GTEx v10 median TPM (8.5 MB) once if missing
gtex_p = "/kaggle/working/gtex_v10_median_tpm.gct.gz"
if not os.path.exists(gtex_p):
    hits = glob.glob("/kaggle/input/**/gtex_v10_median_tpm.gct.gz", recursive=True)
    if hits:
        gtex_p = hits[0]
    else:
        url = "https://storage.googleapis.com/adult-gtex/bulk-gex/v10/rna-seq/GTEx_Analysis_v10_RNASeQCv2.4.2_gene_median_tpm.gct.gz"
        print("Downloading GTEx v10 median TPM ...")
        urllib.request.urlretrieve(url, gtex_p)
print("GTEx path:", gtex_p, os.path.getsize(gtex_p), "bytes")
print("Bundle bytes:", len(raw))
'''

    cell_1 = f'''import glob, os, shutil, subprocess, sys
work = "/kaggle/working/proj"
def find_dir(pattern):
    hits = sorted(glob.glob(f"/kaggle/input/**/{{pattern}}", recursive=True))
    assert hits, f"Missing {{pattern}} under /kaggle/input/"
    return os.path.dirname(hits[0])

ov = find_dir("eqtl_r8_highpip_edges.parquet")
ad_ov_src = find_dir("eqtl_ad_highpip_edges.parquet")
ad_v4_hits = sorted(glob.glob("/kaggle/input/**/ot_ad_2609_2612_v4.parquet", recursive=True))
ad_ov = "/kaggle/working/ad_ov"
os.makedirs(ad_ov, exist_ok=True)
for fn in ["eqtl_ad_highpip_edges.parquet", "ot_ad_2609_2612_merged.parquet"]:
    dst = os.path.join(ad_ov, fn)
    src = os.path.join(ad_ov_src, fn)
    if os.path.exists(src) and not os.path.exists(dst):
        os.symlink(src, dst)
if ad_v4_hits and not os.path.exists(os.path.join(ad_ov, "ot_ad_2609_2612_v4.parquet")):
    os.symlink(ad_v4_hits[0], os.path.join(ad_ov, "ot_ad_2609_2612_v4.parquet"))
pk = find_dir("edges.csv")
esm = find_dir("esm2_650m_embeddings.npy")
gtex_p = "/kaggle/working/gtex_v10_median_tpm.gct.gz"
if not os.path.exists(gtex_p):
    gtex_p = glob.glob("/kaggle/input/**/gtex_v10_median_tpm.gct.gz", recursive=True)[0]

env = os.environ.copy()
env["CEFW_OVERLAY_DIR"] = ov
env["CEFW_AD_OVERLAY_DIR"] = ad_ov
env["CEFW_PRIMEKG_DIR"] = pk
env["CEFW_GTEX_PATH"] = gtex_p
env["CEFW_ESM2_DIR"] = esm
env["PYTHONUNBUFFERED"] = "1"
print("ENV:", {{k: env[k] for k in ["CEFW_OVERLAY_DIR", "CEFW_AD_OVERLAY_DIR", "CEFW_PRIMEKG_DIR", "CEFW_ESM2_DIR"]}})
print("AD_OV files:", os.listdir(ad_ov))

cmd = [sys.executable, "-u", os.path.join(work, "cefw_act/scripts/run_v4_gates.py")] + {args.cmd_args.split()!r}
proc = subprocess.Popen(cmd, env=env, cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in proc.stdout:
    print(line, end="", flush=True)
rc = proc.wait()
print("EXIT CODE:", rc)
assert rc == 0, f"run_v4_gates.py failed with rc={{rc}}"

src_j = os.path.join(work, "cefw_act/reports", "{args.out_json}")
dst_j = os.path.join("/kaggle/working", "{args.out_json}")
shutil.copy2(src_j, dst_j)
print("COPIED RESULT:", dst_j, os.path.getsize(dst_j), "bytes")
'''

    nb = {
        "cells": [
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell_0.splitlines(keepends=True)},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell_1.splitlines(keepends=True)},
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    nb_path = out_dir / args.nb_name
    nb_path.write_text(json.dumps(nb, indent=2))
    meta = {
        "id": "kishore00afk/cefw-act-stage-3-v3-primekg-t4",
        "title": "CEFW-Act Stage 3 v3 PrimeKG T4",
        "code_file": args.nb_name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "machine_shape": args.machine_shape,
        "dataset_sources": [
            "kishore00afk/faim-t2d-open-overlays",
            "huynhnhuthuyk18hcm/primekg",
            "kishore00afk/cefw-ad-open-overlays",
            "kishore00afk/cefw-ad-2612-refresh",
            "kishore00afk/cefw-esm2-650m-human",
        ],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Built {nb_path} ({len(b64)} b64 chars, {nb_path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
