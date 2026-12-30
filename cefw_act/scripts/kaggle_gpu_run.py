#!/usr/bin/env python3
"""Run a Kaggle notebook on GPU through the interactive-session path (what the web editor uses).

The CLI `kaggle kernels push` starts a *batch* session, which on Kaggle's shared GPU pool can sit in
QUEUED for a long time. The web editor instead creates an *interactive* session, which is allocated
from a different pool and normally starts in seconds. This script does the same thing from the CLI:

  1. uploads the notebook + kernel-metadata.json (quick save: push without queueing a batch run)
  2. creates an interactive session (GPU / CPU / TPU per metadata or --accelerator)
  3. executes the notebook's code cells over the Jupyter websocket, streaming output
  4. writes the executed notebook next to the source (outputs filled in)
  5. optionally uploads the executed notebook back to Kaggle as a version (--save-version)
  6. optionally downloads files (--save-files) and/or pickled variables (--save-vars) from the session
  7. cancels the session so it stops consuming your weekly GPU quota

It reads the same `kernel-metadata.json` as `kaggle kernels push`, so every setting works:
dataset_sources, kernel_sources, competition_sources, model_sources, enable_gpu, enable_tpu,
enable_internet, machine_shape, docker_image, is_private, title, language, kernel_type.

Usage:
  python3 kaggle_gpu_run.py --dir path/to/kernel_dir          # push + run interactively
  python3 kaggle_gpu_run.py --dir . --save-version            # also save results as a Kaggle version
  python3 kaggle_gpu_run.py --dir . --save-files              # download /kaggle/working -> dir/output/
  python3 kaggle_gpu_run.py --dir . --save-files /kaggle/working/model.pt --save-vars
  python3 kaggle_gpu_run.py --dir . --accelerator NvidiaTeslaT4X2   # dual T4 (also: t4x2, dual-t4)
  python3 kaggle_gpu_run.py --dir . --accelerator NvidiaTeslaT4     # single T4 (also: t4)
  python3 kaggle_gpu_run.py --dir . --accelerator cpu               # CPU session (no accelerator)
  python3 kaggle_gpu_run.py --dir . --dataset owner/slug      # override datasets (repeatable)
  python3 kaggle_gpu_run.py --dir . --title "My Run 42"       # name the notebook on Kaggle
  python3 kaggle_gpu_run.py --dir . --slug my-run-42          # set the URL slug (and the name)
  python3 kaggle_gpu_run.py --dir . --out-name run42.ipynb    # name the local executed notebook
  python3 kaggle_gpu_run.py --dir . --title "My Run 42" --sync-metadata   # rename + remember it
  python3 kaggle_gpu_run.py --dir . --keep-session            # leave session running
"""
import argparse
import json
import os
import re
import sys
import time
import uuid

import requests
import websocket

from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.common.types.operations_service import GetOperationRequest
from kagglesdk.kernels.types.kernels_api_service import (
    ApiCancelKernelSessionRequest,
    ApiCreateKernelSessionRequest,
    ApiSaveKernelRequest,
)
from kagglesdk.kernels.types.kernels_enums import KernelExecutionType


def log(msg):
    print(msg, flush=True)


def load_meta(d):
    with open(os.path.join(d, "kernel-metadata.json"), encoding="utf-8-sig") as f:
        return json.load(f)


def slugify(text):
    """Turn a display title into a valid Kaggle kernel slug."""
    s = re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")
    return (s[:50].rstrip("-")) or "notebook"


def resolve_naming(meta, title=None, slug=None, username=None):
    """Fill meta['id'] (owner/slug) and meta['title'] (display name).

    Precedence: CLI --title/--slug > kernel-metadata.json > derived from each other.
    So a notebook can be named from the command line without touching the metadata file.
    """
    kid = str(meta.get("id") or "").strip()
    owner, _, cur_slug = kid.partition("/")
    owner = owner or (username or meta.get("username") or "")
    if slug:
        cur_slug = str(slug).strip().strip("/")
    disp = str(title or meta.get("title") or "").strip()
    if not cur_slug and disp:
        cur_slug = slugify(disp)
    if not cur_slug:
        raise SystemExit("no notebook name: set 'id' in kernel-metadata.json, or pass --title/--slug")
    if not owner:
        raise SystemExit("no Kaggle username: set 'id' to 'owner/slug' in kernel-metadata.json")
    meta["id"] = f"{owner}/{cur_slug}"
    meta["title"] = disp or cur_slug.replace("-", " ")
    return meta


def load_notebook(d, meta):
    """Return (notebook_dict, is_notebook). For script kernels, wrap the .py in one cell."""
    code_file = meta.get("code_file", "")
    path = os.path.join(d, code_file)
    if meta.get("kernel_type") == "notebook" or code_file.endswith(".ipynb"):
        with open(path, encoding="utf-8") as f:
            return json.load(f), True
    with open(path, encoding="utf-8") as f:
        src = f.read()
    nb = {
        "cells": [{"cell_type": "code", "execution_count": None, "metadata": {},
                   "outputs": [], "source": src.splitlines(keepends=True)}],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4, "nbformat_minor": 5,
    }
    return nb, False


def quick_save(api, meta, nb):
    """Upload the notebook without queueing a batch run (equivalent to `kaggle kernels push --no-run`).

    Returns (version_number, ref, url). Kaggle derives a notebook's URL slug from its display title,
    so `ref` is the authoritative id after the save and can differ from the slug that was requested.
    """
    req = ApiSaveKernelRequest()
    req.slug = meta["id"]
    req.new_title = meta.get("title", meta["id"].split("/")[-1].replace("-", " "))
    req.text = json.dumps(nb)
    req.language = meta.get("language", "python")
    req.kernel_type = meta.get("kernel_type", "notebook")
    req.is_private = bool(meta.get("is_private", True))
    req.enable_gpu = bool(meta.get("enable_gpu", True))
    req.enable_tpu = bool(meta.get("enable_tpu", False))
    req.enable_internet = bool(meta.get("enable_internet", False))
    for field, key in (("dataset_data_sources", "dataset_sources"),
                       ("kernel_data_sources", "kernel_sources"),
                       ("competition_data_sources", "competition_sources"),
                       ("model_data_sources", "model_sources")):
        vals = meta.get(key) or []
        if vals:
            setattr(req, field, vals)
    if meta.get("machine_shape"):
        req.machine_shape = meta["machine_shape"]
    if meta.get("docker_image"):
        req.docker_image = meta["docker_image"]
    req.kernel_execution_type = KernelExecutionType.QUICK_SAVE
    with api.build_kaggle_client() as k:
        r = k.kernels.kernels_api_client.save_kernel(req)
        err = getattr(r, "error", "")
        if err:
            raise RuntimeError(f"save failed: {err}")
        return (getattr(r, "version_number", None),
                str(getattr(r, "ref", "") or ""),
                str(getattr(r, "url", "") or ""))


def owner_slug(*candidates):
    """Extract 'owner/slug' from a kernel ref ('/code/owner/slug') or notebook URL."""
    for text in candidates:
        parts = [p for p in str(text or "").split("/") if p]
        if len(parts) >= 2:
            return "/".join(parts[-2:])
    return ""


def sync_metadata(d, meta):
    """Write the resolved id/title back into kernel-metadata.json so the next run targets the same notebook."""
    path = os.path.join(d, "kernel-metadata.json")
    with open(path, encoding="utf-8-sig") as f:
        cur = json.load(f)
    cur["id"] = meta["id"]
    cur["title"] = meta["title"]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cur, f, indent=2)
        f.write("\n")
    return path


MACHINE_SHAPE_ALIASES = {
    "t4x2": "NvidiaTeslaT4X2",
    "dual-t4": "NvidiaTeslaT4X2",
    "dual_t4": "NvidiaTeslaT4X2",
    "2xt4": "NvidiaTeslaT4X2",
    "nvidiateslat4x2": "NvidiaTeslaT4X2",
    "t4": "NvidiaTeslaT4",
    "t4x1": "NvidiaTeslaT4",
    "single-t4": "NvidiaTeslaT4",
    "single_t4": "NvidiaTeslaT4",
    "nvidiateslat4": "NvidiaTeslaT4",
    "p100": "NvidiaTeslaP100",
    "nvidiateslap100": "NvidiaTeslaP100",
    "l4": "NvidiaL4X1",
    "l4x1": "NvidiaL4X1",
    "nvidial4x1": "NvidiaL4X1",
}


def normalize_machine_shape(shape):
    """Normalize friendly accelerator aliases (e.g. 't4x2', 'dual-t4') to Kaggle machine_shape names."""
    s = str(shape or "").strip()
    if not s:
        return ""
    return MACHINE_SHAPE_ALIASES.get(s.lower(), s)


def resolve_shape(meta, accelerator):
    """Pick the machine_shape for the session: CLI flag > metadata > defaults from enable_gpu/tpu."""
    if accelerator:
        if accelerator.strip().lower() in ("cpu", "none", "off"):
            return ""
        return normalize_machine_shape(accelerator)
    if meta.get("machine_shape"):
        return normalize_machine_shape(meta["machine_shape"])
    if meta.get("enable_tpu"):
        return "TpuV5E8"
    if meta.get("enable_gpu", True):
        return "NvidiaTeslaT4X2"
    return ""


def create_session(api, meta, accelerator, retries=8):
    """Create an interactive session and return (session_id, jupyter_url). Retries on 429."""
    shape = resolve_shape(meta, accelerator)
    for attempt in range(retries):
        req = ApiCreateKernelSessionRequest()
        req.slug = meta["id"]
        req.language = meta.get("language", "python")
        req.kernel_type = meta.get("kernel_type", "notebook")
        if shape:
            req.machine_shape = shape
        req.enable_internet = bool(meta.get("enable_internet", False))
        if meta.get("docker_image"):
            req.docker_image = meta["docker_image"]
        with api.build_kaggle_client() as k:
            try:
                r = k.kernels.kernels_api_client.create_kernel_session(req)
            except Exception as e:  # noqa: BLE001
                resp = getattr(e, "response", None)
                code = getattr(resp, "status_code", None)
                body = resp.text if resp is not None else str(e)
                if code == 429:
                    wait = 30 * (attempt + 1)
                    log(f"  rate-limited (429), waiting {wait}s: {body[:120]}")
                    time.sleep(wait)
                    continue
                raise RuntimeError(f"create session failed: {code} {body[:300]}") from e
            md = r.metadata if isinstance(r.metadata, dict) else {}
            sid = md.get("kernelSessionId")
            op_name = r.name
            for _ in range(90):
                time.sleep(2)
                g = GetOperationRequest()
                g.name = op_name
                op = k.common.operations_client.get_operation(g)
                if op.done:
                    resp = op.response if isinstance(op.response, dict) else {}
                    url = resp.get("jupyterUrl")
                    if not url:
                        raise RuntimeError(f"session finished without jupyterUrl: {resp}")
                    return sid, url
            raise RuntimeError("timed out waiting for interactive session allocation")
    raise RuntimeError("still rate-limited after retries")


def execute_notebook(url, nb, timeout=3600):
    """Run every code cell over the Jupyter websocket. Returns (outputs_by_cell, error)."""
    base = url.rstrip("/")
    s = requests.Session()
    kid = None
    for _ in range(60):
        ks = s.get(base + "/api/kernels", timeout=20).json()
        if isinstance(ks, list) and ks:
            kid = ks[0]["id"]
            break
        time.sleep(2)
    if not kid:
        raise RuntimeError("no Jupyter kernel found in interactive session")
    # NB: the kernel stays in state "starting" until a client connects, so connect first and
    # send kernel_info_request to confirm it is alive.
    ws = websocket.create_connection(
        base.replace("https://", "wss://") + f"/api/kernels/{kid}/channels",
        timeout=120, header=["Origin: https://www.kaggle.com"])
    info_id = str(uuid.uuid4())
    ws.send(json.dumps({"header": {"msg_id": info_id, "username": "kaggle", "session": str(uuid.uuid4()),
                                   "msg_type": "kernel_info_request", "version": "5.3"},
                        "parent_header": {}, "metadata": {}, "content": {}}))
    t0 = time.time()
    while time.time() - t0 < 120:
        m = json.loads(ws.recv())
        if m.get("msg_type") == "kernel_info_reply":
            break
    else:
        ws.close()
        raise RuntimeError("interactive kernel did not answer kernel_info_request")
    ws.settimeout(timeout)
    results = {}
    error = None
    try:
        for i, cell in enumerate(nb["cells"]):
            if cell.get("cell_type") != "code":
                continue
            src = "".join(cell.get("source", [])) if isinstance(cell.get("source"), list) else cell.get("source", "")
            if not src.strip():
                continue
            log(f"[cell {i}] running ({len(src)} chars)")
            mid = str(uuid.uuid4())
            ws.send(json.dumps({
                "header": {"msg_id": mid, "username": "kaggle", "session": str(uuid.uuid4()),
                           "msg_type": "execute_request", "version": "5.3"},
                "parent_header": {}, "metadata": {},
                "content": {"code": src, "silent": False, "store_history": False,
                            "user_expressions": {}, "allow_stdin": False}}))
            outs, t0, idle = [], time.time(), False
            while time.time() - t0 < timeout:
                try:
                    m = json.loads(ws.recv())
                except Exception as e:  # noqa: BLE001
                    error = f"websocket closed: {e}"
                    break
                if m.get("parent_header", {}).get("msg_id") != mid:
                    continue
                mt = m.get("msg_type")
                if mt == "stream":
                    txt = m["content"]["text"]
                    sys.stdout.write(txt)
                    sys.stdout.flush()
                    outs.append({"output_type": "stream", "name": m["content"].get("name", "stdout"),
                                 "text": txt})
                elif mt in ("execute_result", "display_data"):
                    data = m["content"].get("data", {})
                    txt = data.get("text/plain", "")
                    if txt:
                        log(f"[cell {i}] result: {txt[:400]}")
                    outs.append({"output_type": mt, "data": data,
                                 "metadata": m["content"].get("metadata", {})})
                elif mt == "error":
                    error = f"{m['content'].get('ename')}: {m['content'].get('evalue')}"
                    log(f"[cell {i}] ERROR {error}")
                    outs.append({"output_type": "error", "ename": m["content"].get("ename"),
                                 "evalue": m["content"].get("evalue"),
                                 "traceback": m["content"].get("traceback", [])})
                elif mt == "status" and m["content"].get("execution_state") == "idle":
                    idle = True
                    log(f"[cell {i}] done in {time.time() - t0:.1f}s")
                    break
            results[i] = outs
            if error:
                break
    finally:
        ws.close()
    return results, error


def cancel_session(api, sid):
    req = ApiCancelKernelSessionRequest()
    req.kernel_session_id = int(sid)
    with api.build_kaggle_client() as k:
        k.kernels.kernels_api_client.cancel_kernel_session(req)


def save_version(api, meta, nb):
    """Upload the executed notebook (with outputs) as a new Kaggle version."""
    return quick_save(api, meta, nb)


def jupyter_exec(url, code, timeout=600):
    """Run a snippet in the already-running interactive kernel. Returns (stdout_text, error)."""
    base = url.rstrip("/")
    s = requests.Session()
    ks = s.get(base + "/api/kernels", timeout=20).json()
    if not isinstance(ks, list) or not ks:
        raise RuntimeError("no Jupyter kernel found in interactive session")
    kid = ks[0]["id"]
    ws = websocket.create_connection(
        base.replace("https://", "wss://") + f"/api/kernels/{kid}/channels",
        timeout=120, header=["Origin: https://www.kaggle.com"])
    out, error = [], None
    try:
        mid = str(uuid.uuid4())
        ws.send(json.dumps({
            "header": {"msg_id": mid, "username": "kaggle", "session": str(uuid.uuid4()),
                       "msg_type": "execute_request", "version": "5.3"},
            "parent_header": {}, "metadata": {},
            "content": {"code": code, "silent": False, "store_history": False,
                        "user_expressions": {}, "allow_stdin": False}}))
        ws.settimeout(timeout)
        t0 = time.time()
        while time.time() - t0 < timeout:
            m = json.loads(ws.recv())
            if m.get("parent_header", {}).get("msg_id") != mid:
                continue
            mt = m.get("msg_type")
            if mt == "stream":
                out.append(m["content"]["text"])
            elif mt == "error":
                error = f"{m['content'].get('ename')}: {m['content'].get('evalue')}"
            elif mt == "status" and m["content"].get("execution_state") == "idle":
                break
    finally:
        ws.close()
    return "".join(out), error


VAR_PICKLE_SNIPPET = r'''
import pickle, types
_skip = (types.ModuleType, types.FunctionType, types.BuiltinFunctionType, types.MethodType, type)
_reserved = {'In', 'Out', 'get_ipython', 'exit', 'quit', 'open', 'display'}
_saved, _failed = {}, []
for _k, _v in list(globals().items()):
    if _k.startswith('_') or _k in _reserved or isinstance(_v, _skip):
        continue
    try:
        pickle.dumps(_v)
        _saved[_k] = _v
    except Exception:
        _failed.append(_k)
with open('/kaggle/working/kaggle_vars.pkl', 'wb') as _f:
    pickle.dump(_saved, _f)
print('VARS_SAVED=' + ','.join(sorted(_saved)))
print('VARS_SKIPPED=' + ','.join(sorted(_failed)))
'''

EXPORT_SNIPPET = r'''
import os, zipfile, json
_paths = __PATHS__
_zipdir = '/kaggle/working/_kaggle_exports'
os.makedirs(_zipdir, exist_ok=True)
_zip = os.path.join(_zipdir, 'export.zip')
_count = 0
with zipfile.ZipFile(_zip, 'w', zipfile.ZIP_DEFLATED) as _z:
    for _p in _paths:
        if os.path.isfile(_p):
            _z.write(_p, arcname=os.path.basename(_p)); _count += 1
        elif os.path.isdir(_p):
            for _root, _dirs, _files in os.walk(_p):
                _dirs[:] = [d for d in _dirs if d != '_kaggle_exports']
                for _fn in _files:
                    _fp = os.path.join(_root, _fn)
                    _z.write(_fp, arcname=os.path.relpath(_fp, _p.rstrip('/'))); _count += 1
        else:
            print('EXPORT_MISSING=' + _p)
print('EXPORT_FILES=%d' % _count)
print('EXPORT_BYTES=%d' % os.path.getsize(_zip))
'''


def export_outputs(url, paths, out_dir, timeout=600):
    """Zip the given session paths, download the archive, and extract it under out_dir."""
    import base64
    import shutil
    import zipfile

    code = EXPORT_SNIPPET.replace("__PATHS__", json.dumps(paths))
    stdout, err = jupyter_exec(url, code, timeout=timeout)
    if err:
        raise RuntimeError(f"export failed in session: {err}")
    log("  " + "  ".join(line for line in stdout.strip().splitlines() if line.startswith("EXPORT")))
    base = url.rstrip("/")
    r = requests.get(base + "/api/contents/_kaggle_exports/export.zip", params={"content": "1"}, timeout=300)
    if r.status_code != 200:
        raise RuntimeError(f"download failed: HTTP {r.status_code} {r.text[:200]}")
    payload = r.json()
    raw = base64.b64decode(payload["content"])
    os.makedirs(out_dir, exist_ok=True)
    tmp_zip = os.path.join(out_dir, "_export.zip")
    with open(tmp_zip, "wb") as f:
        f.write(raw)
    with zipfile.ZipFile(tmp_zip) as z:
        z.extractall(out_dir)
        names = z.namelist()
    os.remove(tmp_zip)
    return names, len(raw)


def download_vars(url, out_dir, timeout=300):
    """Pickle top-level notebook variables in the session and download the pickle."""
    stdout, err = jupyter_exec(url, VAR_PICKLE_SNIPPET, timeout=timeout)
    if err:
        raise RuntimeError(f"saving variables failed: {err}")
    base = url.rstrip("/")
    r = requests.get(base + "/api/contents/kaggle_vars.pkl", params={"content": "1"}, timeout=300)
    if r.status_code != 200:
        raise RuntimeError(f"vars download failed: HTTP {r.status_code} {r.text[:200]}")
    raw = __import__("base64").b64decode(r.json()["content"])
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "kaggle_vars.pkl")
    with open(path, "wb") as f:
        f.write(raw)
    return path, stdout.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=".", help="folder with kernel-metadata.json")
    ap.add_argument("--accelerator", default=None,
                    help="machine shape, e.g. NvidiaTeslaT4X2 (or t4x2/dual-t4), NvidiaTeslaT4 (or t4), NvidiaL4X1, or 'cpu'")
    ap.add_argument("--dataset", action="append", default=None,
                    help="dataset source owner/slug (repeatable); overrides dataset_sources in metadata")
    ap.add_argument("--save-version", action="store_true",
                    help="upload the executed notebook back to Kaggle as a version (outputs included)")
    ap.add_argument("--save-files", nargs="?", action="append", const="/kaggle/working", default=None,
                    metavar="PATH",
                    help="download files/dirs from the session (repeatable; bare flag = /kaggle/working)")
    ap.add_argument("--save-vars", action="store_true",
                    help="pickle the notebook's top-level variables and download kaggle_vars.pkl")
    ap.add_argument("--out-dir", default=None,
                    help="local folder for downloaded files (default: <dir>/output)")
    ap.add_argument("--title", "--name", dest="title", default=None,
                    help="Kaggle notebook display name (overrides 'title' in kernel-metadata.json)")
    ap.add_argument("--slug", default=None,
                    help="existing notebook slug to save into (Kaggle always derives the URL slug from the title)")
    ap.add_argument("--out-name", default=None,
                    help="filename for the executed notebook written locally (default: <source>-executed.ipynb)")
    ap.add_argument("--sync-metadata", action="store_true",
                    help="write the resolved id/title back into kernel-metadata.json after uploading")
    ap.add_argument("--keep-session", action="store_true", help="do not cancel the session at the end")
    ap.add_argument("--no-upload", action="store_true", help="skip the initial upload, run the server copy")
    ap.add_argument("--timeout", type=int, default=3600, help="per-cell timeout in seconds")
    args = ap.parse_args()

    d = os.path.abspath(args.dir)
    meta = load_meta(d)
    if args.dataset:
        meta["dataset_sources"] = args.dataset

    api = KaggleApi()
    api.authenticate()
    meta = resolve_naming(meta, title=args.title, slug=args.slug,
                          username=api.config_values.get("username"))

    nb, is_nb = load_notebook(d, meta)
    shape = resolve_shape(meta, args.accelerator) or "CPU"
    log(f"notebook: {meta['title']!r}  ({meta['id']})  type={meta.get('kernel_type')}  "
        f"runtime={shape}  internet={bool(meta.get('enable_internet'))}  "
        f"datasets={meta.get('dataset_sources') or []}")

    t_all = time.time()
    if not args.no_upload:
        t0 = time.time()
        ver, ref, nb_url = quick_save(api, meta, nb)
        actual = owner_slug(nb_url, ref)
        if actual and actual != meta["id"]:
            log(f"note: Kaggle set the notebook id to {actual} (the URL slug follows the title)")
            meta["id"] = actual
        log(f"uploaded version {ver} in {time.time() - t0:.1f}s (no queue)"
            + (f"  {nb_url}" if nb_url else ""))
        if args.sync_metadata:
            log(f"kernel-metadata.json updated -> id={meta['id']} title={meta['title']!r}")
            sync_metadata(d, meta)

    t0 = time.time()
    sid, url = create_session(api, meta, args.accelerator)
    log(f"interactive session {sid} allocated in {time.time() - t0:.1f}s")

    t0 = time.time()
    results, error = execute_notebook(url, nb, timeout=args.timeout)
    log(f"execution finished in {time.time() - t0:.1f}s" + (f" with error: {error}" if error else ""))

    if is_nb:
        for i, cell in enumerate(nb["cells"]):
            if i in results:
                cell["outputs"] = results[i]
                cell["execution_count"] = cell.get("execution_count") or 1
        stem = os.path.splitext(os.path.basename(meta.get("code_file", "notebook.ipynb")))[0]
        out_name = args.out_name or (stem + "-executed.ipynb")
        if not out_name.endswith(".ipynb"):
            out_name += ".ipynb"
        out_path = os.path.join(d, out_name)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(nb, f, indent=1)
        log(f"executed notebook written to {out_path}")
        if args.save_version:
            t0 = time.time()
            ver, _ref, _url = save_version(api, meta, nb)
            log(f"saved executed notebook as Kaggle version {ver} in {time.time() - t0:.1f}s")
    elif args.save_version:
        log("--save-version skipped: script kernels have no notebook outputs to save")

    # Pull files / variables out of the live session before it is cancelled.
    out_dir = os.path.abspath(args.out_dir) if args.out_dir else os.path.join(d, "output")
    if args.save_files:
        t0 = time.time()
        try:
            names, nbytes = export_outputs(url, args.save_files, out_dir)
            log(f"downloaded {len(names)} file(s), {nbytes / 1024:.0f} KB -> {out_dir} in {time.time() - t0:.1f}s")
        except Exception as e:  # noqa: BLE001
            log(f"warning: file export failed: {str(e)[:300]}")
    if args.save_vars:
        t0 = time.time()
        try:
            path, info = download_vars(url, out_dir)
            for line in info.splitlines():
                if line.startswith("VARS_"):
                    log("  " + line)
            log(f"variables pickled -> {path} in {time.time() - t0:.1f}s")
        except Exception as e:  # noqa: BLE001
            log(f"warning: variable save failed: {str(e)[:300]}")

    if not args.keep_session:
        try:
            cancel_session(api, sid)
            log(f"session {sid} cancelled (quota stops accruing)")
        except Exception as e:  # noqa: BLE001
            log(f"warning: could not cancel session {sid}: {str(e)[:200]}")

    log(f"total wall time: {time.time() - t_all:.1f}s")
    sys.exit(1 if error else 0)


if __name__ == "__main__":
    main()
