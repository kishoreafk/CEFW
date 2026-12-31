"""Build Kaggle dual-T4 (or single-T4/sharded) ESM-2 (650M) extraction notebooks for T2D+AD genes.

Zero GO-annotation bias, zero Open Targets label leakage:
  - Streams canonical reviewed human Swiss-Prot sequences from rest.uniprot.org
  - Matches all unique T2D + AD gene IDs/symbols mounted from Kaggle datasets
  - Sorts by sequence length so interleaved shards (all_records[0::2] and all_records[1::2])
    have identical token-load.
  - Default (--num-shards 1, machine_shape=NvidiaTeslaT4X2): detects 2 T4 GPUs, runs
    all_records[0::2] on cuda:0 and all_records[1::2] on cuda:1 concurrently via spawned
    worker processes, and merges outputs sorted by gene_id into a single
    esm2_650m_embeddings.npy + esm2_650m_meta.parquet with NaN/Inf/norm assertions.
  - Cleanly falls back to in-process single-GPU/CPU execution when <=1 GPU is visible or
    when explicit manual sharding (--num-shards > 1) is requested.
  - Uses facebook/esm2_t33_650M_UR50D (fp16, MAX_TOKENS=16384, max 1022 aa).
"""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build(
    shard_idx: int,
    num_shards: int,
    out_dir: Path,
    machine_shape: str = "NvidiaTeslaT4X2",
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cell_1 = f'''import glob, io, json, os, time, urllib.request
import numpy as np
import polars as pl
import torch

SHARD_IDX = {shard_idx}
NUM_SHARDS = {num_shards}
n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
print(f"ESM-2 Shard {{SHARD_IDX}}/{{NUM_SHARDS}} | CUDA={{torch.cuda.is_available()}} | device_count={{n_gpus}} | cpus={{os.cpu_count()}}")
for i in range(n_gpus):
    props = torch.cuda.get_device_properties(i)
    print(f"  cuda:{{i}} -> {{props.name}} (VRAM={{props.total_memory/1e9:.2f}} GB)")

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
print(f"Total matched={{len(all_records)}}/{{len(union_g)}} (trunc={{n_trunc}}) | Active records={{len(records)}} proteins")
'''

    cell_2 = r'''import gc, os, shutil, sys, tempfile, time, traceback
import numpy as np
import polars as pl
import torch
import torch.multiprocessing as mp
import transformers
from transformers import AutoTokenizer, AutoModel

MODEL_ID = "facebook/esm2_t33_650M_UR50D"
MAX_TOKENS = 16384
MAX_BS = 48

_WORKER_CODE = """import os, time, traceback
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


def run_esm2_shard(rank, device_str, shard_records, model_id, max_tokens, max_bs, num_workers, out_dir, result_q):
    try:
        threads = max(1, (os.cpu_count() or 1) // max(1, int(num_workers)))
        torch.set_num_threads(threads)
        device = torch.device(device_str)
        if device.type == "cuda":
            torch.cuda.set_device(device)
            torch.cuda.reset_peak_memory_stats(device)

        t0 = time.perf_counter()
        tok = AutoTokenizer.from_pretrained(model_id)
        try:
            model = AutoModel.from_pretrained(model_id, dtype=torch.float16, add_pooling_layer=False)
        except TypeError:
            model = AutoModel.from_pretrained(model_id, torch_dtype=torch.float16, add_pooling_layer=False)
        model = model.to(device).eval()
        load_dt = time.perf_counter() - t0
        alloc_gb = (torch.cuda.memory_allocated(device) / 1e9) if device.type == "cuda" else 0.0
        print(f"[Worker {rank} | {device_str}] Loaded {model_id} in {load_dt:.1f}s | threads={threads} | VRAM={alloc_gb:.2f} GB", flush=True)

        batches = []
        cur = []
        for i, r in enumerate(shard_records):
            L = r["used_len"] + 2
            if cur and ((len(cur) + 1) * L > max_tokens or len(cur) >= max_bs):
                batches.append(cur)
                cur = [i]
            else:
                cur.append(i)
        if cur:
            batches.append(cur)
        print(f"[Worker {rank} | {device_str}] Built {len(batches)} batches for {len(shard_records)} proteins", flush=True)

        hidden_dim = model.config.hidden_size
        embs = np.zeros((len(shard_records), hidden_dim), dtype=np.float16)
        t_inf = time.perf_counter()
        done = 0
        total_toks = 0
        cls_id, eos_id, pad_id = tok.cls_token_id, tok.eos_token_id, tok.pad_token_id

        with torch.inference_mode():
            for bi, idxs in enumerate(batches):
                seqs = [shard_records[k]["seq"] for k in idxs]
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
                    print(f"  [Worker {rank} | {device_str}] [{done:4d}/{len(shard_records)}] batch {bi+1}/{len(batches)} | {total_toks/max(dt,1e-3):.0f} tok/s | elapsed={dt:.1f}s", flush=True)

        npy_path = os.path.join(out_dir, f"esm2_shard_{rank}.npy")
        np.save(npy_path, embs)
        peak_gb = (torch.cuda.max_memory_allocated(device) / 1e9) if device.type == "cuda" else 0.0
        result_q.put({
            "ok": True,
            "rank": rank,
            "device": device_str,
            "npy_path": npy_path,
            "meta_rows": [{k: v for k, v in r.items() if k != "seq"} for r in shard_records],
            "peak_vram_gb": round(float(peak_gb), 4),
            "elapsed_sec": round(float(time.perf_counter() - t_inf), 2),
        })
    except BaseException as exc:
        result_q.put({
            "ok": False,
            "rank": rank,
            "device": device_str,
            "error": repr(exc),
            "traceback": traceback.format_exc(),
        })
"""


def _extract_in_process(active_records, device):
    print(f"transformers={transformers.__version__} | Loading {MODEL_ID} on {device} ...", flush=True)
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    try:
        model = AutoModel.from_pretrained(MODEL_ID, dtype=torch.float16, add_pooling_layer=False)
    except TypeError:
        model = AutoModel.from_pretrained(MODEL_ID, torch_dtype=torch.float16, add_pooling_layer=False)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
    model = model.to(device).eval()
    vram_alloc = (torch.cuda.memory_allocated(device) / 1e9) if device.type == "cuda" else 0.0
    print(f"Loaded model in {time.perf_counter()-t0:.1f}s | VRAM={vram_alloc:.2f} GB", flush=True)

    batches = []
    cur = []
    for i, r in enumerate(active_records):
        L = r["used_len"] + 2
        if cur and ((len(cur) + 1) * L > MAX_TOKENS or len(cur) >= MAX_BS):
            batches.append(cur)
            cur = [i]
        else:
            cur.append(i)
    if cur:
        batches.append(cur)
    print(f"Built {len(batches)} batches for {len(active_records)} proteins", flush=True)

    hidden_dim = model.config.hidden_size
    embs = np.zeros((len(active_records), hidden_dim), dtype=np.float16)
    t_inf = time.perf_counter()
    done = 0
    total_toks = 0
    cls_id, eos_id, pad_id = tok.cls_token_id, tok.eos_token_id, tok.pad_token_id

    with torch.inference_mode():
        for bi, idxs in enumerate(batches):
            seqs = [active_records[k]["seq"] for k in idxs]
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
                print(f"  [{done:4d}/{len(active_records)}] batch {bi+1}/{len(batches)} | {total_toks/max(dt,1e-3):.0f} tok/s | elapsed={dt:.1f}s", flush=True)

    peak_gb = (torch.cuda.max_memory_allocated(device) / 1e9) if device.type == "cuda" else 0.0
    meta_rows = [{k: v for k, v in r.items() if k != "seq"} for r in active_records]
    return embs, meta_rows, {str(device): round(float(peak_gb), 4)}, time.perf_counter() - t_inf


n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
t_total = time.perf_counter()

if NUM_SHARDS == 1 and n_gpus >= 2 and len(all_records) >= 2:
    print(f"Dual-GPU mode enabled: splitting {len(all_records)} proteins across cuda:0 (0::2) and cuda:1 (1::2)", flush=True)
    # Warm HuggingFace cache once in parent without loading 650M model weights into host RAM
    print(f"transformers={transformers.__version__} | Warming local cache for {MODEL_ID} ...", flush=True)
    _t_warm = time.perf_counter()
    try:
        from huggingface_hub import snapshot_download
        snapshot_download(
            repo_id=MODEL_ID,
            allow_patterns=["*.json", "*.txt", "*.safetensors", "*.bin", "*.model", "*.py"],
        )
    except Exception:
        from transformers import AutoConfig
        _warm_tok = AutoTokenizer.from_pretrained(MODEL_ID)
        _warm_cfg = AutoConfig.from_pretrained(MODEL_ID)
        del _warm_tok, _warm_cfg
    gc.collect()
    print(f"HF cache warm in {time.perf_counter()-_t_warm:.1f}s", flush=True)

    tmp_dir = tempfile.mkdtemp(prefix="esm2_dual_t4_")
    worker_mod_path = os.path.join(tmp_dir, "_esm2_dual_worker.py")
    with open(worker_mod_path, "w", encoding="utf-8") as f:
        f.write(_WORKER_CODE)

    prev_pypath = os.environ.get("PYTHONPATH", "")
    os.environ["PYTHONPATH"] = f"{tmp_dir}:{prev_pypath}" if prev_pypath else tmp_dir
    if tmp_dir not in sys.path:
        sys.path.insert(0, tmp_dir)

    import importlib
    worker_mod = importlib.import_module("_esm2_dual_worker")
    ctx = mp.get_context("spawn")
    result_q = ctx.Queue()
    shards = [all_records[0::2], all_records[1::2]]
    devices = ["cuda:0", "cuda:1"]
    procs = []
    try:
        for rank in range(2):
            p = ctx.Process(
                target=worker_mod.run_esm2_shard,
                args=(rank, devices[rank], shards[rank], MODEL_ID, MAX_TOKENS, MAX_BS, 2, tmp_dir, result_q),
                daemon=False,
            )
            p.start()
            procs.append(p)

        shard_results = {}
        while len(shard_results) < 2:
            try:
                msg = result_q.get(timeout=5.0)
            except Exception:
                for p in procs:
                    if not p.is_alive() and p.exitcode not in (0, None):
                        raise RuntimeError(f"ESM-2 worker process exited unexpectedly with code {p.exitcode}")
                continue
            if not msg.get("ok"):
                raise RuntimeError(
                    f"ESM-2 worker rank={msg.get('rank')} ({msg.get('device')}) failed: "
                    f"{msg.get('error')}\n{msg.get('traceback', '')}"
                )
            shard_results[msg["rank"]] = msg

        for p in procs:
            p.join(timeout=30.0)

        emb_parts = []
        meta_rows = []
        per_gpu_vram = {}
        for rank in (0, 1):
            sr = shard_results[rank]
            emb_parts.append(np.load(sr["npy_path"]))
            meta_rows.extend(sr["meta_rows"])
            per_gpu_vram[sr["device"]] = sr["peak_vram_gb"]

        embs = np.concatenate(emb_parts, axis=0)
        inf_sec = time.perf_counter() - t_total
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
                p.join(timeout=5.0)
        shutil.rmtree(tmp_dir, ignore_errors=True)
else:
    device = torch.device("cuda:0" if n_gpus >= 1 else "cpu")
    embs, meta_rows, per_gpu_vram, inf_sec = _extract_in_process(records, device)

assert not np.isnan(embs.astype(np.float32)).any(), "NaNs!"
assert not np.isinf(embs.astype(np.float32)).any(), "Infs!"
norms = np.linalg.norm(embs.astype(np.float32), axis=1)
assert float(norms.min()) > 0.1, f"Degenerate norm: {norms.min()}"

order = np.argsort([r["gene_id"] for r in meta_rows])
embs = embs[order]
meta_df = pl.DataFrame([meta_rows[i] for i in order])

if NUM_SHARDS == 1:
    emb_out = "/kaggle/working/esm2_650m_embeddings.npy"
    meta_out = "/kaggle/working/esm2_650m_meta.parquet"
else:
    emb_out = f"/kaggle/working/esm2_650m_s{SHARD_IDX}.npy"
    meta_out = f"/kaggle/working/esm2_650m_s{SHARD_IDX}.parquet"

np.save(emb_out, embs)
meta_df.write_parquet(meta_out)
print(
    f"SAVED {emb_out}: shape={embs.shape}, norm=[{norms.min():.2f},{norms.mean():.2f},{norms.max():.2f}], "
    f"wall={inf_sec:.1f}s, peak_vram_gb={per_gpu_vram}",
    flush=True,
)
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
    nb_file = "extract_esm2.ipynb" if num_shards == 1 else f"extract_esm2_s{shard_idx}.ipynb"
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
        "machine_shape": machine_shape,
        "dataset_sources": [
            "kishore00afk/faim-t2d-open-overlays",
            "kishore00afk/cefw-ad-open-overlays",
        ],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Wrote {out_dir / nb_file} (machine_shape={machine_shape}, num_shards={num_shards})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1,
                    help="Number of manual notebook shards (default: 1 = merged dual-T4 mode)")
    ap.add_argument("--machine-shape", type=str, default="NvidiaTeslaT4X2",
                    help="Kaggle machine_shape (default: NvidiaTeslaT4X2)")
    ap.add_argument("--out-dir", type=str, default=str(ROOT / "kaggle_esm2_extract"))
    args = ap.parse_args()
    build(args.shard_idx, args.num_shards, Path(args.out_dir), machine_shape=args.machine_shape)
