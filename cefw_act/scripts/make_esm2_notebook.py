"""Build length-balanced sharded Kaggle T4 ESM-2 (650M) extraction notebooks for T2D+AD genes.

Zero GO-annotation bias, zero Open Targets label leakage:
  - Streams canonical reviewed human Swiss-Prot sequences from rest.uniprot.org
  - Matches all unique T2D + AD gene IDs/symbols mounted from Kaggle datasets
  - Sorts by sequence length, then takes records[shard_idx::num_shards] so every shard
    has identical token-load and completes comfortably in ~3.5-4.5 min on a Tesla T4.
  - Uses facebook/esm2_t33_650M_UR50D (fp16, MAX_TOKENS=16384, max 1022 aa).
"""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build(shard_idx: int, num_shards: int, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cell_1 = f'''import glob, io, json, os, time, urllib.request
import numpy as np
import polars as pl
import torch

SHARD_IDX = {shard_idx}
NUM_SHARDS = {num_shards}
print(f"ESM-2 Shard {{SHARD_IDX}}/{{NUM_SHARDS}} | CUDA:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0),
          f"VRAM={{torch.cuda.get_device_properties(0).total_memory/1e9:.2f}} GB")

def find_file(pattern):
    hits = sorted(glob.glob(f"/kaggle/input/**/{{pattern}}", recursive=True))
    assert hits, f"Could not find {{pattern}} under /kaggle/input/"
    return hits[0]

t2d_ot = pl.read_parquet(find_file("ot_t2d_2609_2612_merged.parquet"))
t2d_eq = pl.read_parquet(find_file("eqtl_r8_highpip_edges.parquet"))
t2d_pan = pl.read_parquet(find_file("pan_ukbb_t2d_gene_eur_csa.parquet"))
ad_ot = pl.read_parquet(find_file("ot_ad_2609_2612_merged.parquet"))
ad_eq = pl.read_parquet(find_file("eqtl_ad_highpip_edges.parquet"))

t2d_g = set(t2d_ot["targetId"].to_list()) & set(t2d_eq["gene_id"].to_list()) & set(t2d_pan["gene_id"].to_list())
ad_g = set(ad_ot["targetId"].to_list()) & set(ad_eq["gene_id"].to_list())
union_g = sorted(t2d_g | ad_g)
sym_map = dict(zip(t2d_ot["targetId"].to_list(), t2d_ot["symbol"].to_list()))
sym_map.update(dict(zip(ad_ot["targetId"].to_list(), ad_ot["symbol"].to_list())))

t0 = time.perf_counter()
url = "https://rest.uniprot.org/uniprotkb/stream?query=organism_id:9606+AND+reviewed:true&format=tsv&fields=accession,gene_primary,gene_synonym,length,sequence"
req = urllib.request.Request(url, headers={{"User-Agent": "cefw-act/1.0"}})
raw = urllib.request.urlopen(req, timeout=120).read()
uni = pl.read_csv(io.BytesIO(raw), separator="\\t", infer_schema=False)
print(f"Downloaded UniProt reviewed human proteome: {{len(uni)}} rows in {{time.perf_counter()-t0:.1f}}s")

p_map = {{}}
for row in uni.iter_rows(named=True):
    gp = (row["Gene Names (primary)"] or "").strip()
    seq = (row["Sequence"] or "").strip().upper()
    if gp and seq:
        if gp not in p_map or len(seq) > len(p_map[gp][1]):
            p_map[gp] = (row["Entry"], seq)

syn_map = {{}}
for row in uni.iter_rows(named=True):
    syns = (row["Gene Names (synonym)"] or "").split()
    seq = (row["Sequence"] or "").strip().upper()
    for s in syns:
        if s and s not in p_map and seq:
            if s not in syn_map or len(seq) > len(syn_map[s][1]):
                syn_map[s] = (row["Entry"], seq)

all_records = []
n_trunc = 0
for gid in union_g:
    sym = (sym_map.get(gid) or "").strip()
    hit = p_map.get(sym) or syn_map.get(sym)
    if hit is None:
        continue
    acc, seq = hit
    orig_len = len(seq)
    trunc = orig_len > 1022
    if trunc:
        n_trunc += 1
        seq = seq[:1022]
    all_records.append({{
        "gene_id": gid,
        "symbol": sym,
        "uniprot_acc": acc,
        "orig_len": orig_len,
        "used_len": len(seq),
        "truncated": trunc,
        "seq": seq,
    }})

all_records.sort(key=lambda r: (r["used_len"], r["gene_id"]))
records = all_records[SHARD_IDX::NUM_SHARDS]
print(f"Total matched={{len(all_records)}}/{{len(union_g)}} (trunc={{n_trunc}}) | Shard {{SHARD_IDX}}={{len(records)}} proteins")
'''

    cell_2 = r'''import transformers
from transformers import AutoTokenizer, AutoModel

MODEL_ID = "facebook/esm2_t33_650M_UR50D"
print(f"transformers={transformers.__version__} | Loading {MODEL_ID} ...")
t0 = time.perf_counter()
tok = AutoTokenizer.from_pretrained(MODEL_ID)
try:
    model = AutoModel.from_pretrained(MODEL_ID, dtype=torch.float16, add_pooling_layer=False)
except TypeError:
    model = AutoModel.from_pretrained(MODEL_ID, torch_dtype=torch.float16, add_pooling_layer=False)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device).eval()
print(f"Loaded model in {time.perf_counter()-t0:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB")

MAX_TOKENS = 16384
MAX_BS = 48
batches = []
cur = []
for i, r in enumerate(records):
    L = r["used_len"] + 2
    if cur and ((len(cur) + 1) * L > MAX_TOKENS or len(cur) >= MAX_BS):
        batches.append(cur)
        cur = [i]
    else:
        cur.append(i)
if cur:
    batches.append(cur)
print(f"Built {len(batches)} batches for {len(records)} proteins")

hidden_dim = model.config.hidden_size
embs = np.zeros((len(records), hidden_dim), dtype=np.float16)
t_inf = time.perf_counter()
done = 0
total_toks = 0
cls_id, eos_id, pad_id = tok.cls_token_id, tok.eos_token_id, tok.pad_token_id

with torch.inference_mode():
    for bi, idxs in enumerate(batches):
        seqs = [records[k]["seq"] for k in idxs]
        enc = tok(seqs, return_tensors="pt", padding=True, truncation=True, max_length=1024)
        input_ids = enc["input_ids"].to(device, non_blocking=True)
        attn_mask = enc["attention_mask"].to(device, non_blocking=True)
        out = model(input_ids=input_ids, attention_mask=attn_mask)
        hs = out.last_hidden_state.float()
        aa_mask = (input_ids != cls_id) & (input_ids != eos_id) & (input_ids != pad_id)
        aa_f = aa_mask.unsqueeze(-1).float()
        pooled = (hs * aa_f).sum(dim=1) / aa_f.sum(dim=1).clamp(min=1.0)
        embs[idxs] = pooled.cpu().numpy().astype(np.float16)
        done += len(idxs)
        total_toks += int(aa_mask.sum().item())
        if (bi + 1) % 25 == 0 or bi == len(batches) - 1:
            dt = time.perf_counter() - t_inf
            print(f"  [{done:4d}/{len(records)}] batch {bi+1}/{len(batches)} | {total_toks/max(dt,1e-3):.0f} tok/s | elapsed={dt:.1f}s", flush=True)

assert not np.isnan(embs.astype(np.float32)).any(), "NaNs!"
assert not np.isinf(embs.astype(np.float32)).any(), "Infs!"
norms = np.linalg.norm(embs.astype(np.float32), axis=1)
assert float(norms.min()) > 0.1, f"Degenerate norm: {norms.min()}"

order = np.argsort([r["gene_id"] for r in records])
embs = embs[order]
meta_df = pl.DataFrame([{k: v for k, v in records[i].items() if k != "seq"} for i in order])
emb_out = f"/kaggle/working/esm2_650m_s{SHARD_IDX}.npy"
meta_out = f"/kaggle/working/esm2_650m_s{SHARD_IDX}.parquet"
np.save(emb_out, embs)
meta_df.write_parquet(meta_out)
print(f"SAVED SHARD {SHARD_IDX}: shape={embs.shape}, norm=[{norms.min():.2f},{norms.mean():.2f},{norms.max():.2f}], inf={time.perf_counter()-t_inf:.1f}s, VRAM={torch.cuda.max_memory_allocated()/1e9:.2f} GB")
'''

    nb = {
        "cells": [
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell_1.splitlines(keepends=True)},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell_2.splitlines(keepends=True)},
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    nb_file = f"extract_esm2_s{shard_idx}.ipynb"
    (out_dir / nb_file).write_text(json.dumps(nb, indent=2))
    meta = {
        "id": "kishore00afk/cefw-act-stage-3-v3-primekg-t4",
        "title": "CEFW-Act Stage 3 v3 PrimeKG T4",
        "code_file": nb_file,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [
            "kishore00afk/faim-t2d-open-overlays",
            "kishore00afk/cefw-ad-open-overlays",
        ],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Wrote {out_dir / nb_file}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=2)
    ap.add_argument("--out-dir", type=str, default=str(ROOT / "kaggle_esm2_extract"))
    args = ap.parse_args()
    build(args.shard_idx, args.num_shards, Path(args.out_dir))
