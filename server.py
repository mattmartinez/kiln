#!/usr/bin/env python3
"""KILN — End-to-End Agentic LoRA Distillation Command Center (127.0.0.1:3030).

Monitors and orchestrates all 6 stages of custom Qwen4-35B-A3B LoRA creation:
  01. HARVEST  — Polyglot Oct-Dec 2026 OSS PR harvesting & offline 1/2->2/2 verification
  02. COLLECT  — Parallel air-gapped Kimi K3.1 Pro / DeepSeek teacher trajectory collection
  03. CURATE   — Qwen4 chat_template SFT export, loss-mask X-ray & contamination lock
  04. G4 KILN  — Google Colab G4 (RTX PRO 6000 96G) race/waterfall provisioning & BF16 LoRA training
  05. PATCH    — 40-layer / 250-pair Qwen4 Basalt MXFP8 adapter patching & SHA-256 verification
  06. EXAM     — Locked-out 6-bug post-cutoff swe26 leaderboard & regression verification

Zero external Python dependencies (pure stdlib ThreadingHTTPServer + SSE).
"""
from __future__ import annotations

import argparse
import csv
import datetime
import fnmatch
import glob
import hashlib
import http.client
import http.server
import json
import math
import os
import pathlib
import re
import shlex
import shutil
import signal
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.parse

import runpod_gpu
import runs

HERE = pathlib.Path(__file__).resolve().parent
DEFAULT_BENCH = pathlib.Path(os.environ.get("KILN_BENCH_DIR", str(pathlib.Path.home() / "bench")))
BUNDLED_SWE26 = HERE / "bench" / "swe26"
_env_swe26 = os.environ.get("KILN_SWE26_DIR", "").strip()
if _env_swe26:
    SWE26_DIR = pathlib.Path(_env_swe26).expanduser()
elif (DEFAULT_BENCH / "swe26").exists():
    SWE26_DIR = DEFAULT_BENCH / "swe26"
else:
    SWE26_DIR = BUNDLED_SWE26
BUNDLED_SREGYM = HERE / "bench" / "sregym"
_env_sregym = os.environ.get("KILN_SREGYM_DIR", "").strip()
if _env_sregym:
    SREGYM_DIR = pathlib.Path(_env_sregym).expanduser()
elif (DEFAULT_BENCH / "sregym").exists():
    SREGYM_DIR = DEFAULT_BENCH / "sregym"
else:
    SREGYM_DIR = BUNDLED_SREGYM
TRAIN_DIR = pathlib.Path(os.environ.get("KILN_TRAIN_DIR", str(DEFAULT_BENCH / "swe26-train")))
COLABLLM_SCRIPTS = pathlib.Path(os.environ.get("KILN_COLAB_SCRIPTS", str(pathlib.Path.home() / "ColabLLM" / "scripts")))
COLAB_BIN = pathlib.Path(os.environ.get("KILN_COLAB_BIN", str(pathlib.Path.home() / ".local" / "bin" / "colab")))
COLAB_PY = pathlib.Path(os.environ.get("KILN_COLAB_PY", str(pathlib.Path.home() / ".local" / "share" / "uv" / "tools" / "google-colab-cli" / "bin" / "python")))
EXTERNAL_LOG_GLOB = os.environ.get("KILN_EXTERNAL_LOG_GLOB", "").strip()

STATE_DIR = pathlib.Path(os.environ.get("KILN_STATE_DIR", str(pathlib.Path.home() / ".local" / "state" / "kiln")))
TRAIN_STATE_ROOT = pathlib.Path(os.environ.get("SWE26_TRAIN_OUT_ROOT", str(pathlib.Path.home() / ".local" / "state" / "llm-eval" / "swe26-train")))
VAL_STATE_ROOT = pathlib.Path(os.environ.get("SWE26_VAL_OUT_ROOT", str(pathlib.Path.home() / ".local" / "state" / "llm-eval" / "swe26-val")))
SWE26_STATE_ROOT = pathlib.Path(os.environ.get("SWE26_OUT_ROOT", str(pathlib.Path.home() / ".local" / "state" / "llm-eval" / "swe26")))
SWE26_CACHE_DIR = pathlib.Path(os.environ.get("SWE26_CACHE", str(pathlib.Path.home() / ".cache" / "swe26"))).expanduser()
_env_sregym_repo = os.environ.get("SREGYM_REPO", "").strip()
SREGYM_REPO = pathlib.Path(_env_sregym_repo).expanduser() if _env_sregym_repo else None
_env_sregym_out = os.environ.get("SREGYM_OUT_ROOT", "").strip()
if _env_sregym_out:
    SREGYM_OUT_ROOT = pathlib.Path(_env_sregym_out).expanduser()
elif SREGYM_REPO is not None and (SREGYM_REPO / "results").exists():
    SREGYM_OUT_ROOT = SREGYM_REPO / "results"
else:
    SREGYM_OUT_ROOT = pathlib.Path.home() / ".local" / "state" / "llm-eval" / "sregym"
ADAPTERS_DIR = STATE_DIR / "adapters"
LOGS_DIR = STATE_DIR / "logs"

MANIFEST_PATH = TRAIN_DIR / "train_manifest.json"
TRAIN_RESULTS_PATH = TRAIN_DIR / "train_results.jsonl"
VAL_MANIFEST_PATH = TRAIN_DIR / "swe26_val_tasks.json"
VAL_RESULTS_PATH = TRAIN_DIR / "swe26_val_results.jsonl"
SWE26_RESULTS_PATH = SWE26_DIR / "results.jsonl"
SWE26_FLAVORS_PATH = SWE26_DIR / "flavors.json"
SWE26_MANIFEST_PATH = SWE26_DIR / "manifest.json"
SREGYM_RESULTS_PATH = pathlib.Path(
    os.environ.get("SREGYM_RESULTS", str(SREGYM_DIR / "results.jsonl"))
).expanduser()
SREGYM_MANIFEST_PATH = SREGYM_DIR / "manifest.json"


def _unique_existing_paths(*paths: pathlib.Path) -> list[pathlib.Path]:
    """Return distinct existing paths ordered oldest-mtime first so newest writes win."""
    found: list[tuple[int, pathlib.Path]] = []
    seen: set[str] = set()
    for p in paths:
        try:
            st = p.stat()
            key = str(p.resolve())
        except OSError:
            continue
        if key not in seen:
            seen.add(key)
            found.append((st.st_mtime_ns, p))
    found.sort(key=lambda item: item[0])
    return [p for _, p in found]


def _swe26_results_paths() -> list[pathlib.Path]:
    return _unique_existing_paths(SWE26_RESULTS_PATH, BUNDLED_SWE26 / "results.jsonl")


def _sregym_results_paths() -> list[pathlib.Path]:
    return _unique_existing_paths(SREGYM_RESULTS_PATH, BUNDLED_SREGYM / "results.jsonl")


SWE26_CORE_TASKS = [
    "swe26_sympy_cse",
    "swe26_sympy_polycyclic",
    "swe26_sympy_heurisch",
    "swe26_nx_arborescence",
    "swe26_mypy_narrow_lkv",
    "swe26_django_annot_transform",
]
SWE26_BAD_ROWS = 0  # rows skipped by the last read


def _read_swe26_rows() -> list[dict]:
    """Read and deduplicate swe26 JSONL rows across configured and bundled results files."""
    global SWE26_BAD_ROWS
    bad = 0
    dedup: dict[tuple[str, str, str], dict] = {}
    for path in _swe26_results_paths():
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for ln in lines:
            if not ln.strip():
                continue
            try:
                r = json.loads(ln)
                k = (str(r["model"] or ""), str(r["run"] or ""), str(r["task"] or ""))
            except (ValueError, KeyError, TypeError):
                bad += 1  # a half-written line, or a row that names no model, run, or task
                continue
            if not all(k):
                bad += 1
                continue
            if k in dedup:
                del dedup[k]
            dedup[k] = r
    SWE26_BAD_ROWS = bad
    return list(dedup.values())


SFT_JSONL_PATH = pathlib.Path(
    os.environ.get("KILN_SFT_JSONL", str(TRAIN_DIR / "sft_kimi_polyglot.jsonl"))
).expanduser()
EXPORT_MODEL_FILTER = os.environ.get("KILN_MODEL_FILTER", "kimi-k3.1-pro")
TEACHER_TAG = os.environ.get("KILN_TEACHER_TAG") or (
    "fable52" if "fable" in SFT_JSONL_PATH.name.lower() else "kimi31"
)

COMPUTE_LOCK = threading.Lock()
TRAIN_HISTORY = STATE_DIR / "last-training.json"
IDLE_SETTINGS = STATE_DIR / "idle-settings.json"
# CLI targets, not a claim of current capacity. Rates come from ColabLLM.
DEVICES = {
    "T4:st": 16, "T4:hm": 16, "L4:st": 24, "A100:st": 40,
    "A100:hm": 80, "G4:st": 96, "H100:st": 80, "V5E1:st": 16, "V6E1:st": 32,
}
TRAIN_DEVICES = ("G4:st", "H100:st", "A100:hm")


def _model_control(action: str, payload: dict | None = None) -> dict:
    conn = http.client.HTTPConnection("127.0.0.1", 3020, timeout=20 if payload else 2)
    try:
        conn.request("GET" if payload is None else "POST", "/control/" + action,
                     None if payload is None else json.dumps(payload), {"Content-Type": "application/json"})
        return json.load(conn.getresponse())
    except (OSError, http.client.HTTPException, ValueError):
        return {}
    finally:
        conn.close()


def _compute_state() -> dict:
    # Never proxy raw controller state: it contains keys, tunnel addresses and logs.
    s = _model_control("status")
    rates = s.get("vm_cu_rates", {})
    devices = [{"id": key, "memory": gb, "rate": rates.get(key, {}).get("cu_per_hour"),
                "train": key in TRAIN_DEVICES} for key, gb in DEVICES.items()]
    recipes = []
    for r in s.get("recipes", []):
        device = f"{r['accelerator']}:{r['shape']}"
        if r.get("runnable") and device in DEVICES:
            recipes.append({"id": r["id"], "device": device, "model": r["model"], "short": r["short"],
                            "verified": r["verified"], "eta": r["eta_min"],
                            "context": r.get("facts", {}).get("context", {}).get("v")})
    stage = s.get("stage", "offline")
    active = stage in ("requesting", "uploading", "bootstrapping", "loading", "ready", "stopping")
    note = s.get("note")
    return {"devices": devices, "recipes": recipes, "stage": stage, "selected": s.get("selected"),
            "active": active, "progress": round(float(s.get("progress") or 0.0), 1),
            "note": note.get("k") if isinstance(note, dict) else None,
            "idle": s.get("idle_stop_min"), "idle_left": s.get("idle_left_s"),
            "connected": s.get("colab", {}).get("stage") == "connected" and not s.get("fake"),
            "busy": bool(active or s.get("ledger_open") or s.get("downing") or s.get("coupling")
                         or s.get("confirm") or any(r["status"] == "running" for r in s.get("vm_requests", [])))}


_COLABLLM_REDACT_RE = re.compile(
    r"https?://\S+|\b(?:sk-|hf_|gh[pousr]_|github_pat_|rpa_)\S+|\b(?:token|key|nbh)=\S+", re.I
)


def _colabllm_log_events(max_lines: int = 80) -> list[dict]:
    s = _model_control("status")
    raw = s.get("log_tail")
    if not isinstance(raw, list):
        return []
    out = []
    for item in raw[-max_lines:]:
        line = _COLABLLM_REDACT_RE.sub("[redacted]", str(item)).strip()
        if not line:
            continue
        kind = "log"
        if any(k in line.lower() for k in ("ready", "rc=0", "loaded", "attached")):
            kind = "ok"
        elif any(k in line.lower() for k in ("err", "fail", "timeout", "warn")):
            kind = "warn"
        elif any(k in line.lower() for k in ("stage=", "loading", "uploading", "request", "boot")):
            kind = "accent"
        out.append({"kind": kind, "text": line[:260]})
    return out

def _save_state(path: pathlib.Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    tmp.replace(path)


def _read_state(path: pathlib.Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _export_sft_cmd() -> list[str]:
    return [
        sys.executable, str(TRAIN_DIR / "export_sft.py"),
        "--out", str(SFT_JSONL_PATH),
        "--results", str(TRAIN_RESULTS_PATH),
        "--model-filter", EXPORT_MODEL_FILTER,
    ]


def _missing_tools() -> dict[str, list[str]]:
    groups = {
        "harvest": [TRAIN_DIR / "harvest.py"],
        "collect": [TRAIN_DIR / "collect.py"],
        "pack": [TRAIN_DIR / "export_sft.py"],
        "gpu": [COLABLLM_SCRIPTS / "colab_vm.py", COLABLLM_SCRIPTS / "restore.py", COLAB_PY],
        "qwen4": [TRAIN_DIR / "train_lora.py", COLAB_BIN],
        "inkling": [TRAIN_DIR / "train_lora_inkling.py", COLAB_BIN],
        "qwen4_trainer": [TRAIN_DIR / "train_lora.py"],
        "inkling_trainer": [TRAIN_DIR / "train_lora_inkling.py"],
    }
    missing = {}
    for name, paths in groups.items():
        for path in paths:
            if not path.is_file() or not os.access(path, os.X_OK if path in (COLAB_PY, COLAB_BIN) else os.R_OK):
                missing.setdefault(name, []).append("Colab Python" if path == COLAB_PY else path.name)
    for tool in ("ssh", "scp"):
        if not shutil.which(tool):
            missing.setdefault("runpod", []).append(tool)
    return missing


def _validate_control(path: str, body: dict) -> None:
    # Local training scripts can supply file paths to the runner, not the web client.
    if path == "/api/train/start" and any(k in body for k in ("dataset_path", "simpo_dataset", "run_label", "revision")):
        raise ValueError("Local training option")
    if path == "/api/runpod/key":
        if body.get("clear") is True:
            return
        key = body.get("api_key")
        if not isinstance(key, str) or not 16 <= len(key.strip()) <= 256 or any(ch.isspace() for ch in key.strip()):
            raise ValueError("Invalid RunPod API key")
        return
    if path in ("/api/train/start", "/api/collect/start", "/api/colab/request", "/api/colab/model", "/api/runpod/request"):
        if body.get("confirm_billing") is not True:
            raise ValueError("Billing confirmation required")
    if path in ("/api/colab/terminate", "/api/colab/model/stop", "/api/runpod/terminate", "/api/runs/stop") and body.get("confirm_terminate") is not True:
        raise ValueError("Termination confirmation required")
    for key in ("session", "endpoint", "run", "label", "thinking", "model", "pod_id", "name"):
        if key in body and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", str(body[key])):
            raise ValueError(f"Invalid {key}")
    if "since" in body:
        time.strptime(body["since"], "%Y-%m-%d")
    for key in ("auto_stop", "watchdog_enabled", "all", "clear", "include_stopped", "allow_low_balance"):
        if key in body and type(body[key]) is not bool:
            raise ValueError(f"Invalid {key}")
    for key, limit in {"retries": 500, "backoff": 300, "workers": 128, "epochs": 100,
                       "max_seq_len": 131072, "rank": 1024, "alpha": 4096, "grad_accum": 1024,
                       "per_repo": 10000, "min_lines": 1000000, "idle_timeout_min": 240,
                       "min_ram_gb": 2048, "disk_gb": 500, "volume_gb": 2000}.items():
        if key in body and (type(body[key]) is not int or not 1 <= body[key] <= limit):
            raise ValueError(f"Invalid {key}")
    if "stop_after_hours" in body:
        hrs = body["stop_after_hours"]
        if type(hrs) not in (float, int) or not math.isfinite(hrs) or not 0.5 <= float(hrs) <= 24.0:
            raise ValueError("Invalid stop_after_hours")
    if "max_total_usd" in body:
        budget = body["max_total_usd"]
        if type(budget) not in (float, int) or not math.isfinite(budget) or budget < 0.01:
            raise ValueError("Invalid budget")
    if "lr" in body:
        rate = str(body["lr"])
        if not re.fullmatch(r"(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?", rate) or not 0 < float(rate) <= 1:
            raise ValueError("Invalid learning rate")
    if path.startswith("/api/runpod/"):
        if path == "/api/runpod/request":
            gpu_id = body.get("gpu_id", "WATERFALL")
            if gpu_id != "WATERFALL" and gpu_id not in runpod_gpu.RUNPOD_GPU_BY_ID:
                raise ValueError("Invalid RunPod GPU")
            if body.get("cloud", "SECURE") not in ("SECURE", "COMMUNITY"):
                raise ValueError("Invalid RunPod cloud")
            image = body.get("image", runpod_gpu.RUNPOD_DEFAULT_IMAGE)
            if not isinstance(image, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/-]{1,180}", image):
                raise ValueError("Invalid container image")
        return
    if "backend" in body and body["backend"] not in ("colab", "runpod"):
        raise ValueError("Invalid compute backend")
    if body.get("shape", "st") not in ("st", "hm"):
        raise ValueError("Invalid GPU shape")
    if path in ("/api/colab/request", "/api/colab/model"):
        acc = body.get("accelerator", "WATERFALL")
        shape = body.get("shape", "hm" if acc == "A100" else "st")
        if f"{acc}:{shape}" not in DEVICES and not (path == "/api/colab/request" and acc == "WATERFALL" and shape == "st"):
            raise ValueError("Invalid accelerator or shape")
        if path == "/api/colab/model" and not isinstance(body.get("recipe"), str):
            raise ValueError("Missing recipe")
    elif body.get("backend", "colab") != "runpod" and body.get("accelerator", "G4") not in ("G4", "A100", "H100"):
        raise ValueError("Invalid training accelerator")
    if body.get("base_model", "Qwen/Qwen4-35B-A3B") not in ("Qwen/Qwen4-35B-A3B", "thinkingmachines/Inkling-2-Mini"):
        raise ValueError("Invalid student model")

STATE_DIR.mkdir(parents=True, exist_ok=True)
ADAPTERS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)

# Managed background subprocesses started from the UI
PROCS_LOCK = threading.Lock()
PROCS: dict[str, dict] = {}

# Cached Colab CU & sessions probe (refreshed asynchronously / on-demand every 20s)
COLAB_CACHE_LOCK = threading.Lock()
COLAB_CHECK_LOCK = threading.Lock()  # one check at a time; never taken while holding another lock
COLAB_CACHE: dict = {
    "ts": 0.0,            # last check, good or not
    "check_started": 0.0,
    "read_at": None,      # last good reading; everything below comes from it
    "balance": None,
    "rate_per_hour": 0.0,
    "assignments": [],
    "sessions": [],
    "box_info": None,
    "vm_first_seen": None,
    "idle_since": None,
    "idle_timeout_min": 10,
    "watchdog_enabled": True,
    "watchdog_last_action": None,
    "active_gpu_work": False,
    "balance_error": None,
    "error": None,
}
_SAVED_IDLE = _read_state(IDLE_SETTINGS)
for _k in ("idle_timeout_min", "watchdog_enabled"):
    if _k in _SAVED_IDLE:
        COLAB_CACHE[_k] = _SAVED_IDLE[_k]

# Cached RunPod Pods & balance probe (refreshed asynchronously / on-demand every 15s)
RUNPOD_CACHE_LOCK = threading.Lock()
RUNPOD_CHECK_LOCK = threading.Lock()
RUNPOD_TELEMETRY: set[str] = set()  # pods that have reported GPU load at least once
RUNPOD_CACHE: dict = {
    "ts": 0.0,
    "check_started": 0.0,
    "read_at": None,
    "configured": False,
    "key_source": None,
    "balance_usd": None,
    "billing_mode": None,
    "rate_per_hour_usd": 0.0,
    "pods": [],
    "gpus": runpod_gpu.RUNPOD_GPUS,
    "disk_prices": {"running_usd": runpod_gpu.DISK_RUNNING_USD, "stopped_usd": runpod_gpu.VOLUME_STOPPED_USD,
                    "hours": runpod_gpu.HOURS_PER_MONTH},  # USD per GB per month
    "default_image": runpod_gpu.RUNPOD_DEFAULT_IMAGE,
    "ssh_key_ready": False,
    "vm_first_seen": None,
    "idle_since": None,
    "idle_timeout_min": int(_SAVED_IDLE.get("runpod_idle_timeout_min", 10)),
    "watchdog_enabled": bool(_SAVED_IDLE.get("runpod_watchdog_enabled", True)),
    "watchdog_last_action": None,
    "active_gpu_work": False,
    "balance_error": None,
    "error": None,
}

# Parsed live G4 / RunPod training metrics
TRAIN_METRICS_LOCK = threading.Lock()
LOSS_RE = re.compile(
    r"ep=(\d+)/(\d+)\s+step=\s*(\d+)/(\d+)\s+loss=([0-9.]+)\s+gnorm=([0-9.]+)\s+lr=([0-9.eE+-]+)\s+vram_(?:peak|pk)=([0-9.]+)GB(?:\s+tok_s=(\d+))?\s+elapsed=(\d+)s(?:\s+eta=(\d+)s)?"
)
MICRO_RE = re.compile(
    r"MICRO\s+ep=(\d+)/(\d+)\s+micro=(\d+/\d+)\s+step=(\d+)/(\d+)\s+lesson=(\S+)\s+lang=(\S+)\s+tokens=(\d+)\s+tok_s=(\d+)\s+vram=([0-9.]+)/([0-9.]+)GB\s+util=(\d+)\s+temp=(\d+)\s+loss=([0-9.]+)"
)
SIMPO_RE = re.compile(
    r"(SIMPO|DPO)\]?\s+(?:ep=\d+/\d+\s+)?step=\s*(\d+)/(\d+)\s+loss=([0-9.]+)\s+margin=([+-]?[0-9.]+)\s+(?:dw=\S+\s+dl=\S+\s+)?"
    r"(?:pref_)?acc=([0-9.]+)%\s+gnorm=([0-9.]+)(?:\s+lr=\S+)?(?:\s+vram_peak=([0-9.]+)GB)?"
)
FETCH_RE = re.compile(
    r"Fetching\s+\d+\s+files:\s*(\d+)%\|[^|]*\|\s*(\d+/\d+)(?:\s*\[[^<\]]*<([^,\]]+))?"
)
LOAD_RE = re.compile(
    r"Loading\s+(?:weights|checkpoint shards):\s*(\d+)%\|[^|]*\|\s*(\d+/\d+)(?:\s*\[[^<\]]*<([^,\]]+))?"
)


def _new_train_metrics(**overrides) -> dict:
    base = {
        "status": "idle",
        "external": False,
        "provider": "colab",
        "pod_id": None,
        "gpu_name": None,
        "cost_per_hour_usd": None,
        "base_model": None,
        "run_title": None,
        "stage": "sft",
        "pref_mode": None,
        "phase": "Idle",
        "phase_detail": "",
        "phase_eta": None,
        "progress_pct": None,
        "endpoint": None,
        "dataset": None,
        "pref_dataset": None,
        "started_at": None,
        "log_file": str(LOGS_DIR / "g4-train.log"),
        "log_source": "g4_train",
        "log_age_s": None,
        "points": [],  # [{step, epoch, total_steps, loss, gnorm, lr, vram_gb, tok_s, elapsed_s, eta_s}]
        "vram_peak_gb": 0.0,
        "vram_total_gb": 95.0,
        "ram_ple_gb": 41.0,
        "tok_s": 0,
        "gpu_util": None,
        "gpu_temp": None,
        "current_lesson": None,
        "current_lang": None,
        "current_micro": None,
        "current_step": 0,
        "total_steps": 0,
        "simpo_step": 0,
        "simpo_total_steps": 0,
        "simpo_loss": None,
        "simpo_margin": None,
        "simpo_pref_acc": None,
        "simpo_gnorm": None,
        "eta_s": None,
        "last_loss": None,
        "last_line": "",
        "output_adapter": None,
    }
    base.update(overrides)
    return base


TRAIN_METRICS: dict = _new_train_metrics()
TRAIN_METRICS.update(_read_state(TRAIN_HISTORY))
_EXT_TRAIN_CACHE: dict[str, dict] = {}


def _apply_train_line(metrics: dict, line: str) -> None:
    s = line.strip()
    if not s:
        return
    s_clean = re.sub(r"^\[\d{2}:\d{2}:\d{2}\]\s*", "", s)
    metrics["last_line"] = runpod_gpu.KEY_REDACT_RE.sub("[redacted]", s)[:200]
    ep_m = re.search(r"(?:attached to live assignment|Adopting live Colab [^(]+\()\s*([A-Za-z0-9._-]+)", s_clean)
    if ep_m:
        metrics["endpoint"] = ep_m.group(1)
    rp_att = re.search(r"Attaching to already-running RunPod pod\s+([A-Za-z0-9_-]+)", s_clean)
    if rp_att:
        metrics.update({"provider": "runpod", "pod_id": rp_att.group(1), "endpoint": rp_att.group(1),
                        "phase": "Connecting to RunPod pod", "phase_detail": rp_att.group(1), "phase_eta": None, "progress_pct": 2})
    rp_prov = re.search(r"PROVISIONED\s+pod_id=([A-Za-z0-9_-]+)\s*\|\s*gpu=([^|]+)\|\s*cloud=([A-Z]+)\s*\|\s*cost=([0-9.]+)", s_clean)
    if rp_prov:
        metrics.update({"provider": "runpod", "pod_id": rp_prov.group(1), "endpoint": rp_prov.group(1),
                        "gpu_name": rp_prov.group(2).strip(), "cost_per_hour_usd": float(rp_prov.group(4)),
                        "phase": "Provisioned RunPod pod", "phase_detail": rp_prov.group(2).strip(), "progress_pct": 4})
    rp_poll = re.search(r"poll=\d+\s+status=([A-Z]+)\s+cost=([0-9.]+)", s_clean)
    if rp_poll:
        metrics["provider"] = "runpod"
        metrics["cost_per_hour_usd"] = float(rp_poll.group(2))
    det_gpu = re.search(r"Detected GPU:\s+(.+?)\s*\(([0-9.]+)\s*GB\s*VRAM\)", s_clean)
    if det_gpu:
        metrics["gpu_name"] = det_gpu.group(1).strip()
        metrics["vram_total_gb"] = float(det_gpu.group(2))
    if re.search(r"===\s*\[0/5\]", s_clean):
        metrics.update({"provider": "colab", "phase": "Adopting Colab session", "phase_detail": "", "phase_eta": None, "progress_pct": 2})
    elif re.search(r"===\s*\[1/6\]\s*Provisioning RunPod", s_clean):
        metrics.update({"provider": "runpod", "phase": "Provisioning RunPod pod", "phase_detail": "", "phase_eta": None, "progress_pct": 2})
    elif re.search(r"===\s*\[2/6\]\s*Waiting for pod", s_clean):
        metrics.update({"provider": "runpod", "phase": "Waiting for RunPod SSH", "phase_detail": "", "phase_eta": None, "progress_pct": 5})
    elif "SSH_READY!" in s_clean:
        metrics.update({"provider": "runpod", "phase": "RunPod SSH connected", "progress_pct": 6})
    elif "[restore] box:" in s_clean:
        metrics.update({"phase": "Connected to Colab GPU", "progress_pct": 5})
    elif re.search(r"===\s*\[\d+/\d+\]\s*(?:Installing|Verifying GPU)", s_clean):
        metrics.update({"phase": "Installing packages", "phase_detail": "", "phase_eta": None, "progress_pct": 8})
    elif re.search(r"===\s*\[\d+/\d+\]\s*Uploading", s_clean):
        metrics.update({"phase": "Uploading trainer & dataset", "phase_detail": "", "phase_eta": None, "progress_pct": 12})
    elif re.search(r"===\s*\[\d+/\d+\]\s*Downloading", s_clean):
        metrics.update({"phase": "Downloading adapters", "phase_detail": "", "phase_eta": None, "progress_pct": 98})
    elif re.search(r"===\s*\[CLEANUP\]", s_clean):
        metrics.update({"phase": "Terminating RunPod pod", "phase_detail": "", "phase_eta": None, "progress_pct": 99})
    run_m = re.search(r"===\s*\[\d+/\d+\]\s*Running\s+(.+?)(?:\s*\(|\s*===)", s_clean)
    if run_m:
        title = run_m.group(1).strip()
        metrics["run_title"] = title
        metrics["phase"] = "Starting training"
        if not metrics.get("base_model"):
            if "inkling" in title.lower():
                metrics["base_model"] = "thinkingmachines/Inkling-2-Mini"
                metrics["ram_ple_gb"] = 0.0
            elif "qwen" in title.lower():
                metrics["base_model"] = "Qwen/Qwen4-35B-A3B"
                metrics["ram_ple_gb"] = 41.0
    tok_m = re.search(r"Loading tokenizer for\s+([^\s(]+)", s_clean)
    if tok_m:
        bm = tok_m.group(1).strip()
        metrics["base_model"] = bm
        metrics["ram_ple_gb"] = 0.0 if "inkling" in bm.lower() else 41.0
        metrics.update({"phase": "Loading tokenizer", "phase_detail": bm, "phase_eta": None, "progress_pct": 15})
    ds_m = re.search(r"Prepared\s+(\d+)\s+.*?\bwindows from\s+(\S+)", s_clean)
    if ds_m:
        metrics["dataset"] = ds_m.group(2)
        metrics.update({"phase": "Dataset ready", "phase_detail": f"{ds_m.group(1)} windows", "phase_eta": None, "progress_pct": 18})
    pf_m = re.search(r"Prepared\s+(\d+)\s+.*?\bpairs from\s+(\S+)", s_clean)
    if pf_m:
        metrics["pref_dataset"] = pf_m.group(2)
    elif re.search(r"^Loading\s+\S+.*(?:BF16|into host RAM)", s_clean):
        metrics.update({"phase": "Loading model weights", "phase_detail": "Fetching / loading checkpoint", "phase_eta": None, "progress_pct": 20})
    fm = FETCH_RE.search(s_clean)
    if fm:
        eta = (fm.group(3) or "").strip()
        metrics.update({
            "phase": "Downloading model files",
            "progress_pct": int(fm.group(1)),
            "phase_detail": f"{fm.group(2)} files",
            "phase_eta": None if eta in ("", "?") else eta,
        })
    lm = LOAD_RE.search(s_clean)
    if lm:
        eta = (lm.group(3) or "").strip()
        metrics.update({
            "phase": "Loading model weights",
            "progress_pct": int(lm.group(1)),
            "phase_detail": f"{lm.group(2)} tensors",
            "phase_eta": None if eta in ("", "?") else eta,
        })
    if "Model placed cleanly!" in s_clean or s_clean.startswith("Injected "):
        metrics.update({"phase": "Model loaded on GPU", "phase_eta": None, "progress_pct": 100})
    ad_m = re.search(r"^ADAPTER_READY\s+(.+)$", s_clean)
    if ad_m:
        metrics["output_adapter"] = ad_m.group(1).strip().split(" | ", 1)[0].strip()
        metrics.update({"phase": "Adapter ready", "progress_pct": 99})
    if "Precomputing frozen Stage-1 reference log-probs" in s_clean:
        metrics.update({"stage": "dpo", "pref_mode": "dpo", "phase": "Caching DPO reference log-probs", "phase_detail": "", "phase_eta": None, "progress_pct": 5})
    st2_m = re.search(r"STAGE 2:\s*(?:Inkling\s+)?(SimPO|DPO)", s_clean, re.I)
    if st2_m:
        mode = st2_m.group(1).lower()
        label = "DPO" if mode == "dpo" else "SimPO"
        metrics.update({"stage": mode, "pref_mode": mode, "phase": f"Starting Stage 2 {label}", "phase_detail": "", "phase_eta": None, "progress_pct": 0})
    mm = MICRO_RE.search(s_clean)
    if mm:
        step_n, step_tot = int(mm.group(4)), int(mm.group(5))
        metrics["stage"] = "sft"
        metrics["phase"] = "Training LoRA (SFT)"
        metrics["phase_detail"] = f"Step {step_n}/{step_tot}"
        metrics["phase_eta"] = None
        if step_tot:
            metrics["progress_pct"] = round(100.0 * max(0, step_n - 1) / step_tot, 1)
        metrics["current_epoch"] = int(mm.group(1))
        metrics["total_epochs"] = int(mm.group(2))
        metrics["current_micro"] = mm.group(3)
        metrics["current_step"] = step_n
        metrics["total_steps"] = step_tot
        metrics["current_lesson"] = mm.group(6)
        metrics["current_lang"] = mm.group(7)
        metrics["tok_s"] = int(mm.group(9))
        metrics["vram_peak_gb"] = max(metrics["vram_peak_gb"], float(mm.group(10)))
        metrics["vram_total_gb"] = float(mm.group(11))
        metrics["gpu_util"] = int(mm.group(12))
        metrics["gpu_temp"] = int(mm.group(13))
        metrics["last_loss"] = float(mm.group(14))
    m = LOSS_RE.search(s_clean)
    if m:
        metrics["stage"] = "sft"
        pt = {
            "epoch": int(m.group(1)),
            "total_epochs": int(m.group(2)),
            "step": int(m.group(3)),
            "total_steps": int(m.group(4)),
            "loss": float(m.group(5)),
            "gnorm": float(m.group(6)),
            "lr": float(m.group(7)),
            "vram_gb": float(m.group(8)),
            "tok_s": int(m.group(9)) if m.group(9) else metrics.get("tok_s", 0),
            "elapsed_s": int(m.group(10)),
            "eta_s": int(m.group(11)) if m.group(11) else None,
        }
        metrics["points"].append(pt)
        metrics["vram_peak_gb"] = max(metrics["vram_peak_gb"], pt["vram_gb"])
        metrics["current_epoch"] = pt["epoch"]
        metrics["total_epochs"] = pt["total_epochs"]
        metrics["current_step"] = pt["step"]
        metrics["total_steps"] = pt["total_steps"]
        metrics["phase"] = "Training LoRA (SFT)"
        metrics["phase_detail"] = f"Step {pt['step']}/{pt['total_steps']}"
        metrics["phase_eta"] = None
        if pt["total_steps"]:
            metrics["progress_pct"] = round(100.0 * pt["step"] / pt["total_steps"], 1)
        if pt["tok_s"]:
            metrics["tok_s"] = pt["tok_s"]
        if pt["eta_s"] is not None:
            metrics["eta_s"] = pt["eta_s"]
        metrics["last_loss"] = pt["loss"]
    sm = SIMPO_RE.search(s_clean)
    if sm:
        mode = sm.group(1).lower()
        label = "DPO" if mode == "dpo" else "SimPO"
        s_step, s_tot = int(sm.group(2)), int(sm.group(3))
        metrics["stage"] = mode
        metrics["pref_mode"] = mode
        metrics["phase"] = f"Training {label}"
        metrics["phase_detail"] = f"Step {s_step}/{s_tot}"
        metrics["phase_eta"] = None
        if s_tot:
            metrics["progress_pct"] = round(100.0 * s_step / s_tot, 1)
        metrics["simpo_step"] = s_step
        metrics["simpo_total_steps"] = s_tot
        metrics["simpo_loss"] = float(sm.group(4))
        metrics["simpo_margin"] = float(sm.group(5))
        metrics["simpo_pref_acc"] = float(sm.group(6))
        metrics["simpo_gnorm"] = float(sm.group(7))
        metrics["vram_peak_gb"] = max(metrics["vram_peak_gb"], float(sm.group(8) or 0))
    if "G4 FOUNDRY JOB COMPLETE" in s_clean or "RUNPOD FOUNDRY JOB COMPLETE" in s_clean:
        metrics.update({"status": "completed", "phase": "Complete", "phase_eta": None, "progress_pct": 100, "eta_s": 0})


def _train_log_candidates() -> list[tuple[str, pathlib.Path]]:
    """Return candidate training logs (provider, path), including external RunPod logs."""
    found: list[tuple[str, pathlib.Path]] = []
    seen: set[pathlib.Path] = set()
    for p in sorted(LOGS_DIR.glob("runpod*-train.log"), key=lambda x: x.stat().st_mtime if x.exists() else 0, reverse=True):
        rp = p.resolve()
        if rp not in seen and p.is_file():
            seen.add(rp)
            found.append(("runpod", p))
    for prov, p in (("runpod", LOGS_DIR / "runpod-train.log"), ("colab", LOGS_DIR / "g4-train.log")):
        rp = p.resolve()
        if rp not in seen and p.is_file():
            seen.add(rp)
            found.append((prov, p))
    return found


def _script_train_line(m: dict, line: str) -> None:
    """Recorded scripts can log sparse numeric samples instead of KILN's SFT lines."""
    s = re.sub(r"^\[\d{2}:\d{2}:\d{2}\]\s*", "", line.strip())
    if len(s) > 4096:
        return
    if s.startswith("[PHASE "):
        goal = re.search(r"\bup to (\d{1,9}) steps\b", s)
        if goal:
            m.update(total_steps=int(goal[1]), phase="Starting training", phase_detail="",
                     progress_pct=None, phase_eta=None, capture=None, tok_s=0)
        elif m["points"] and "download" in s.lower():
            m.update(phase="Downloading results", phase_detail="", phase_eta=None, progress_pct=None)
    elif s.startswith(("[CAPTURE]", "[TRAIN]")):
        memory = re.search(r"\bVRAM=(\d{1,6}(?:\.\d+)?) GB\b", s)
        if memory:
            m["vram_peak_gb"] = max(m["vram_peak_gb"], float(memory[1]))
        if s.startswith("[CAPTURE]"):
            m.update(phase="Capturing sequences", phase_detail="", progress_pct=None, phase_eta=None)
    elif cap := re.match(r"^\[(\d{1,9})/(\d{1,9})\].*\btot=(\d+(?:\.\d+)?[KMB]?) tok \((\d{1,12}) tok/s\)", s):
        done, total = int(cap[1]), int(cap[2])
        if 0 < done <= total:
            m.update(phase="Capturing sequences", phase_detail=f"{done}/{total} sequences", phase_eta=None,
                     capture={"done": done, "total": total, "tokens": cap[3]}, tok_s=int(cap[4]),
                     progress_pct=round(100 * done / total, 1))
    elif result := re.fullmatch(r"\[STEP (\d{1,9})( EMA)?\] unseen_tree16=([\d.]+) \(([+-]?[\d.]+%)\) \| swe26_tree16=([\d.]+) \(([+-]?[\d.]+%)\)", s):
        m["evaluation"] = {"step": int(result[1]), "ema": bool(result[2]), "unseen": result[3],
                           "unseen_change": result[4], "swe26": result[5], "swe26_change": result[6]}
    elif s.startswith("{") and "loss" in s and "step" in s:
        # Accept JSON and the flat, single-quoted numeric dicts printed by Python.
        try:
            row = json.loads(s.replace("'", '"'))
        except (ValueError, RecursionError):
            return

        def number(key):
            v = row.get(key)
            return v if type(v) in (int, float) and abs(v) < 1e30 else None

        step, loss = number("step"), number("loss")
        if type(step) is not int or step <= 0 or loss is None or step < m["current_step"]:
            return
        total = number("total_steps") or m["total_steps"]
        if type(total) is not int or total < step:
            total = 0
        point = dict(step=step, total_steps=total, loss=loss, lr=number("lr"), gnorm=number("gnorm"),
                     elapsed_s=number("sec"), train_chain=number("train_chain"))
        if m["points"] and m["points"][-1]["step"] == step:
            m["points"].pop()
        m["points"].append(point)
        m.update(stage="script", phase="Training", phase_detail=f"Step {step}/{total}" if total else f"Step {step}",
                 phase_eta=None, progress_pct=round(100 * step / total, 1) if total else None,
                 current_step=step, total_steps=total, last_loss=loss, capture=None)


def _parse_external_train_log(provider: str, log_path: pathlib.Path) -> tuple[float, dict] | None:
    try:
        st = log_path.stat()
    except OSError:
        return None
    key = str(log_path)
    sig = (st.st_mtime_ns, st.st_size)
    with TRAIN_METRICS_LOCK:
        cached = _EXT_TRAIN_CACHE.get(key)
        if not cached or cached["sig"] != sig:
            raw = log_path.read_bytes()[-2_000_000:].decode("utf-8", errors="replace").replace("\r", "\n")
            lines = [ln for ln in raw.splitlines() if ln.strip()]
            start_idx = None
            for idx, ln in enumerate(lines):
                if re.search(r"===\s*\[(?:0/5|1/6)\]", ln):
                    start_idx = idx
            if start_idx is None:
                for idx, ln in enumerate(lines):
                    if re.search(r"===\s*\[1/5\]", ln):
                        start_idx = idx
            run_lines = lines[start_idx or 0:]
            log_src = "runpod_train" if provider == "runpod" else "g4_train"
            parsed = _new_train_metrics(
                external=True,
                provider=provider,
                started_at=st.st_mtime,
                log_file=str(log_path),
                log_source=log_src,
            )
            if provider == "script":  # the defaults describe KILN's own Qwen4 runs
                parsed.update(vram_total_gb=None, ram_ple_gb=0.0)
            for ln in run_lines:
                _apply_train_line(parsed, ln)
                if provider == "script":
                    _script_train_line(parsed, ln)
            tail_lines = run_lines[-15:]
            complete = any(
                ("G4 FOUNDRY JOB COMPLETE" in ln or "RUNPOD FOUNDRY JOB COMPLETE" in ln)
                for ln in tail_lines
            ) or (
                bool(parsed.get("output_adapter"))
                and any("[POST-CLEANUP]" in ln for ln in tail_lines)
            )
            failed = (not complete) and any(
                ("FAILED" in ln or "Traceback (most recent call last):" in ln
                 or "CUDA out of memory" in ln or "RuntimeError:" in ln)
                for ln in tail_lines
            )
            cached = {"sig": sig, "parsed": parsed, "complete": complete, "failed": failed}
            _EXT_TRAIN_CACHE[key] = cached
        parsed = dict(cached["parsed"])
        parsed["points"] = list(cached["parsed"]["points"])
        complete = cached["complete"]
        failed = cached["failed"]

    age_s = max(0.0, time.time() - st.st_mtime)
    if complete:
        status = "completed"
    elif failed:
        status = "error"
    else:
        proc_alive = False
        if age_s <= 900:
            if parsed.get("provider") == "runpod":
                pod_id = parsed.get("pod_id") or ""
                proc_alive = bool(_proc_running("runpod")) or (bool(pod_id) and bool(_proc_running(pod_id)))
            else:
                proc_alive = bool(_proc_running("colab exec -s kiln-g4"))
        if age_s <= 210 or proc_alive:
            status = "running"
        elif parsed.get("output_adapter"):
            status = "completed"
        elif parsed["points"] or parsed.get("base_model") or parsed.get("run_title") or parsed.get("simpo_step"):
            status = "stopped"
        else:
            status = "idle"
    parsed["status"] = status
    parsed["external"] = True
    parsed["log_age_s"] = int(age_s)
    return st.st_mtime, parsed


def _eta_from_points(points: list[dict]) -> int | None:
    """Seconds left at the pace logged so far, for a script that prints no estimate of its own."""
    timed = [p for p in points if p.get("elapsed_s") is not None and p.get("step") is not None and p.get("total_steps")]
    if len(timed) < 2 or timed[-1]["step"] <= timed[0]["step"]:
        return None
    first, last = timed[0], timed[-1]
    if last["elapsed_s"] <= first["elapsed_s"] or last["step"] >= last["total_steps"]:
        return None
    pace = (last["elapsed_s"] - first["elapsed_s"]) / (last["step"] - first["step"])
    return max(0, int(pace * (last["total_steps"] - last["step"])))


def _run_training(rec: dict) -> tuple[float, dict] | None:
    """Training metrics from a recorded run's log. How the run ended comes from the record, not from the log."""
    res = _parse_external_train_log("script", pathlib.Path(rec["log"])) if rec["log"] else None
    if res is None:
        return None
    m = res[1]
    m.update(status={"running": "running", "done": "completed", "failed": "error"}.get(rec["status"], "stopped"),
             run_id=rec["id"], run_title=rec["name"], base_model=m["base_model"] or rec["model"],
             started_at=runs.epoch(rec["started"]), log_source=f"run:{rec['id']}", engine_name=rec["engine"].get("name"))
    ended = runs.epoch(rec["ended"])
    if ended and m["started_at"]:
        m["run_elapsed_s"] = max(0, ended - m["started_at"])
    if rec["pod_id"]:
        m.update(provider="runpod", pod_id=rec["pod_id"])
    if rec["status"] == "running":
        m["phase"] = "Starting" if m["phase"] == "Idle" else m["phase"]
        if m["eta_s"] is None and m["phase"] != "Downloading results":
            m["eta_s"] = _eta_from_points(m["points"])
    return res


def _read_train_state() -> dict:
    """Return live training metrics from managed process or active/recent external Colab/RunPod logs."""
    with PROCS_LOCK:
        managed_running = any(
            bool(PROCS.get(k) and PROCS[k]["proc"].poll() is None)
            for k in ("runpod_train", "g4_train")
        )
    if managed_running:
        with TRAIN_METRICS_LOCK:
            out = dict(TRAIN_METRICS)
            out["points"] = list(TRAIN_METRICS.get("points") or [])
            out["external"] = False
            return out

    ext_items: list[tuple[float, dict]] = []
    for prov, path in _train_log_candidates():
        res = _parse_external_train_log(prov, path)
        if res is not None:
            ext_items.append(res)
    # KILN's own runs are in the logs above already.
    recorded = [r for r in runs.load_all() if r["kind"] == "train" and r["source"] != "kiln" and not runs.is_queued(r)]
    ext_items += filter(None, map(_run_training, recorded[:3]))

    with TRAIN_METRICS_LOCK:
        mem = dict(TRAIN_METRICS)
        mem["points"] = list(TRAIN_METRICS.get("points") or [])
        mem["external"] = False

    running_ext = [item for item in ext_items if item[1]["status"] == "running"]
    if running_ext:
        running_ext.sort(key=lambda item: item[0], reverse=True)
        return running_ext[0][1]
    if ext_items:
        ext_items.sort(key=lambda item: item[0], reverse=True)
        log_mtime, parsed = ext_items[0]
        if mem.get("status") == "idle" or log_mtime >= (mem.get("started_at") or 0):
            return parsed
    return mem

def _proc_running(cmd_substr: str) -> list[dict]:
    """Detect running local processes (both UI-launched and terminal-launched)."""
    out = []
    try:
        p = subprocess.run(["ps", "-eo", "pid,ppid,etime,pcpu,pmem,args"], capture_output=True, text=True, timeout=3)
        for ln in p.stdout.splitlines()[1:]:
            if cmd_substr in ln and "kiln/server.py" not in ln and "ps -eo" not in ln:
                parts = ln.strip().split(None, 5)
                if len(parts) >= 6:
                    proc = {"pid": int(parts[0]), "ppid": int(parts[1]), "etime": parts[2], "cpu": parts[3], "mem": parts[4]}
                    if cmd_substr.endswith(("collect.py", "run_swe26_val.py")):
                        # Extract only runner options, before truncation. A launch is not a model observation.
                        options = dict(re.findall(r"(?:^|\s)--(model|label|run|limit-secs)(?:=|\s+)([^\s]+)", parts[5]))
                        proc.update(options)
                    elif cmd_substr in ("swe26/run.sh", "sregym/run.sh", "main.py"):
                        proc["cmd"] = parts[5][:500]
                    elif cmd_substr != "run_train.sh":
                        proc["cmd"] = parts[5][:180]
                    out.append(proc)
    except Exception:
        pass
    return out


IDLE_BLIND_S = 60  # the most idle time one gap between readings can add


def _idle_since(prev: float | None, busy: bool | None, now: float, read_at: float | None) -> float | None:
    """Move the idle clock after a check. `busy` is None when the check couldn't tell.

    A failed check used to restart the clock, so a flaky provider kept an idle GPU alive. Now the clock
    holds its place. A long gap adds at most IDLE_BLIND_S, because nobody saw what the GPU did meanwhile.
    """
    if busy:
        return None
    if busy is None:
        return prev
    if prev is None:
        return now
    return prev + max(0.0, now - (read_at or now) - IDLE_BLIND_S)


def _idle_view(cache: dict, now: float) -> dict:
    """Copy a provider cache and add the uptime and the idle countdown."""
    out = dict(cache)
    first, idle = out.get("vm_first_seen"), out.get("idle_since")
    seen = min(now, (out.get("read_at") or now) + IDLE_BLIND_S)
    out["uptime_s"] = int(now - first) if first else 0
    out["idle_s"] = max(0, int(seen - idle)) if idle else 0
    out["idle_remaining_s"] = (max(0, int(out["idle_timeout_min"] * 60 - out["idle_s"]))
                               if idle and out["watchdog_enabled"] else None)
    return out


def _idle_limit_reached(st: dict) -> bool:
    """True when a fresh reading shows the GPU idle past its limit. Never true on a failed check."""
    return bool(not st.get("error") and st.get("watchdog_enabled") and st.get("active_gpu_work") is False
                and st.get("idle_remaining_s") is not None and st["idle_remaining_s"] <= 0)


def _read_colab_balance() -> tuple[float | None, float]:
    """Return (compute units left, units per hour). Raises when a tool is installed but gives no answer."""
    if COLAB_PY.exists() and (COLABLLM_SCRIPTS / "colab_ccu.py").exists():
        r = subprocess.run([str(COLAB_PY), str(COLABLLM_SCRIPTS / "colab_ccu.py")], capture_output=True, text=True, timeout=12)
        d = json.loads(next(ln[4:] for ln in r.stdout.splitlines() if ln.startswith("CCU ")))
        return d.get("balance"), float(d.get("rate_per_hour") or 0.0)
    if COLAB_BIN.exists():
        r = subprocess.run([str(COLAB_BIN), "usage"], capture_output=True, text=True, timeout=12)
        m = re.search(r"Current balance:\s*([0-9.]+)", r.stdout)
        if not m:
            raise ValueError("no balance in colab usage")
        m2 = re.search(r"Usage rate:\s*([0-9.]+)", r.stdout)
        return float(m.group(1)), float(m2.group(1)) if m2 else 0.0
    return None, 0.0


def _read_colab_sessions() -> tuple[list[str], list[dict]]:
    """Return (assignment labels, sessions). Raises when the list can't be read."""
    assignments: list[str] = []
    sessions: list[dict] = []
    if COLAB_PY.exists():
        probe_code = (
            "import json\n"
            "from colab_cli.common import state\n"
            "names = {}\n"
            "try:\n"
            "    for name, s in state.store.list().items(): names.setdefault(s.endpoint, []).append(name)\n"
            "except Exception as e: print(f'NO_NAMES {type(e).__name__}: {e}')\n"
            "out = []\n"
            "for a in state.client.list_assignments():\n"
            "    acc = getattr(getattr(a, 'accelerator', None), 'value', '?')\n"
            "    shp = getattr(getattr(a, 'machine_shape', None), 'name', '?')\n"
            "    out.append(dict(acc=acc, shape=shp, endpoint=a.endpoint, names=names.get(a.endpoint, [])))\n"
            "print('LIVE_ASSIGN ' + json.dumps(out))\n"
        )
        r = subprocess.run([str(COLAB_PY), "-c", probe_code], capture_output=True, text=True, timeout=15)
        for ln in r.stdout.splitlines():
            if ln.startswith("NO_NAMES "):
                print(f"[colab] could not read session names: {ln.removeprefix('NO_NAMES ')}", flush=True)
        data = next(ln.removeprefix("LIVE_ASSIGN ") for ln in r.stdout.splitlines() if ln.startswith("LIVE_ASSIGN "))
        for a in json.loads(data):
            shape = "hm" if "HIGH" in a["shape"] else "st"
            sessions.append({"device": f"{a['acc']}:{shape}", "endpoint": a["endpoint"], "names": a["names"]})
            assignments.append(f"{a['acc']} ({a['shape']}) · {a['endpoint']}")
    elif COLAB_BIN.exists():
        r = subprocess.run([str(COLAB_BIN), "sessions"], capture_output=True, text=True, timeout=12)
        r.check_returncode()  # a failed command prints no sessions, which is not the same as having none
        for ln in r.stdout.splitlines():
            s = ln.strip()
            if not s or s.startswith("[colab]") or s.startswith("Name") or s.startswith("---"):
                continue
            if "m-s-" in s or "gpu" in s.lower() or "tpu" in s.lower() or "g4" in s.lower() or "a100" in s.lower():
                assignments.append(s)
    return assignments, sessions


RUN_QUIET_S = 3600.0  # a run that has written nothing for this long stops holding its VM, so a hung job can't bill forever


def _colab_holders(sessions: list[dict]) -> dict[str, dict]:
    """The live run on each VM, by endpoint. A run's command tells which VM it is on: by endpoint, or the way the `colab` command does.

    Of several runs on one VM, the one that wrote last counts, so a hung run can't hide a working one. A queued run counts
    only when it is alone there."""
    live = [r for r in runs.load_all() if r["status"] == "running" and r["kind"] != "pod" and r["command"]]
    held = {}
    for s in sessions:
        ways = [rf"(?<![\w-]){re.escape(s['endpoint'])}(?![\w-])"]
        ways += [rf"(?<!\S)(?:-s ?|--session[ =])'?{re.escape(n)}(?![\w.-])" for n in s.get("names") or []]
        if len(sessions) == 1:
            ways.append(r"(?<![\w-])colab [a-z]")  # with no session named, `colab` takes the only VM
        on_it = [r for r in live if any(re.search(w, r["command"]) for w in ways)]
        if on_it:
            held[s["endpoint"]] = max(on_it, key=lambda r: (not runs.is_queued(r), runs.last_write(r)))
    return held


def _refresh_colab_cache(force: bool = False) -> dict:
    """Check Colab. A failed check keeps the last reading and sets `error`; a failed balance sets only `balance_error`."""
    asked = time.time()
    with COLAB_CHECK_LOCK:
        now = time.time()
        with COLAB_CACHE_LOCK:
            # A check that started after this call was made already answers it.
            if COLAB_CACHE["check_started"] > asked or (not force and now - COLAB_CACHE["ts"] < 20.0):
                return _idle_view(COLAB_CACHE, now)
            last = dict(COLAB_CACHE)
        err = balance_err = None
        balance, rate = last["balance"], last["rate_per_hour"]
        try:
            balance, rate = _read_colab_balance()
        except (OSError, ValueError, StopIteration, subprocess.SubprocessError) as exc:
            balance_err = "Could not read the Colab balance"
            print(f"[colab] balance check failed: {type(exc).__name__}: {exc}", flush=True)
        assignments, sessions = last["assignments"], last["sessions"]
        try:
            assignments, sessions = _read_colab_sessions()
        except (OSError, ValueError, KeyError, TypeError, StopIteration, subprocess.SubprocessError) as exc:
            err = "Unable to list Colab sessions"
            print(f"[colab] session check failed: {type(exc).__name__}: {exc}", flush=True)
        if not assignments:
            rate = 0.0

        # Parse latest hardware box probe line from colab-vm.log or g4-train.log
        box_info = None
        for lf in (LOGS_DIR / "g4-train.log", LOGS_DIR / "colab-vm.log"):
            if lf.exists():
                try:
                    for ln in reversed(lf.read_text(encoding="utf-8", errors="replace").splitlines()[-80:]):
                        if "[restore] box:" in ln:
                            box_info = ln.split("[restore] box:", 1)[1].strip()
                            break
                except Exception:
                    pass
            if box_info:
                break

        with PROCS_LOCK:
            busy = any((PROCS.get(k) and PROCS[k]["proc"].poll() is None) for k in ("g4_train", "colab_vm"))
        if not busy:
            tr = _read_train_state()
            busy = tr.get("status") == "running" and tr.get("provider") != "runpod"
        why = "KILN job" if busy else "nothing running"
        held = _colab_holders(sessions)
        sessions = [{**s, "run_id": held[s["endpoint"]]["id"] if s["endpoint"] in held else None} for s in sessions]
        for run in held.values():
            quiet = time.time() - runs.last_write(run)
            why = f"run {run['id']}" + (f" has written nothing for {quiet / 60:.0f} min" if quiet >= RUN_QUIET_S else "")
            if quiet < RUN_QUIET_S:
                busy = True
                break
        if assignments and (busy != last["active_gpu_work"] or not last["assignments"]):
            print(f"[colab] VM {'in use' if busy else 'idle'}: {why}", flush=True)

        done = time.time()
        with COLAB_CACHE_LOCK:
            c = COLAB_CACHE
            if err:
                c["idle_since"] = _idle_since(c["idle_since"], True if busy else None, done, c["read_at"])
            else:
                c["idle_since"] = _idle_since(c["idle_since"], busy, done, c["read_at"]) if assignments else None
                c["vm_first_seen"] = (c["vm_first_seen"] or done) if assignments else None
                c["read_at"] = done
            c.update({
                "ts": done,
                "check_started": now,
                "balance": balance,
                "balance_error": balance_err,
                "rate_per_hour": rate,
                "assignments": assignments,
                "sessions": sessions,
                "box_info": box_info if assignments else None,
                "error": err,
                "active_gpu_work": busy,
            })
            return _idle_view(c, done)


def _terminate_all_colab_vms() -> str:
    outs = []
    if COLAB_PY.exists():
        term_code = (
            "from colab_cli.common import state\n"
            "for a in list(state.client.list_assignments()):\n"
            "    print('TERMINATING', a.endpoint)\n"
            "    state.client.unassign(a.endpoint)\n"
        )
        p1 = subprocess.run([str(COLAB_PY), "-c", term_code], capture_output=True, text=True, timeout=25)
        outs.append((p1.stdout + "\n" + p1.stderr).strip())
    if COLAB_BIN.exists():
        p2 = subprocess.run([str(COLAB_BIN), "stop", "--all"], capture_output=True, text=True, timeout=25)
        outs.append((p2.stdout + "\n" + p2.stderr).strip())
    return "\n".join(x for x in outs if x)


def _colab_idle_watchdog_loop() -> None:
    """Keep the Colab reading fresh, and release VMs that stay idle past `idle_timeout_min`."""
    while True:
        time.sleep(20)
        try:
            st = _refresh_colab_cache(force=False)
            if not st.get("assignments") or not _idle_limit_reached(st) or _compute_state()["busy"]:
                continue
            msg = f"Auto-released idle Colab GPU after {st['idle_timeout_min']}m inactivity at {time.strftime('%H:%M:%S')}"
            print(f"[watchdog] {msg}", flush=True)
            _terminate_all_colab_vms()
            with COLAB_CACHE_LOCK:
                COLAB_CACHE["watchdog_last_action"] = msg
            _refresh_colab_cache(force=True)
        except Exception as e:
            print(f"[watchdog] err: {type(e).__name__}: {e}", flush=True)


def _forget_runpod_reading() -> None:
    """Drop the last reading. Another key can mean another account."""
    RUNPOD_TELEMETRY.clear()
    with RUNPOD_CACHE_LOCK:
        RUNPOD_CACHE.update({
            "ts": time.time(), "read_at": None, "configured": False, "key_source": None, "balance_usd": None,
            "balance_error": None, "billing_mode": None, "rate_per_hour_usd": 0.0, "pods": [],
            "vm_first_seen": None, "idle_since": None, "active_gpu_work": False, "error": None,
        })


def _runpod_busy(pods: list[dict], fresh: bool) -> bool | None:
    """True when something is using the pods, False when they sit idle, None when this check can't tell."""
    with PROCS_LOCK:
        if any((PROCS.get(k) and PROCS[k]["proc"].poll() is None) for k in ("runpod_train", "runpod_vm")):
            return True
    tr = _read_train_state()
    if tr.get("status") == "running" and tr.get("provider") == "runpod":
        return True
    live = [p for p in pods if p.get("status") in runpod_gpu.ACTIVE_STATES]
    held = {r["pod_id"] for r in runs.load_all() if r["status"] == "running" and r["kind"] != "pod"}
    if any(p.get("id") in held for p in live):
        return True  # its GPU can sit at 0% while the run downloads a model or uploads data
    for p in live:
        host = (p.get("ssh_direct") or {}).get("host") or ""
        if (p.get("id") and _proc_running(p["id"])) or (host and _proc_running(host)):
            return True
    if not fresh:
        return None
    unknown = False
    for p in live:
        load = p.get("runtime")
        if load is not None:
            RUNPOD_TELEMETRY.add(p["id"])
            if (load.get("gpu_util") or 0) >= 10:
                return True
        elif p.get("partial") or p["id"] in RUNPOD_TELEMETRY:
            unknown = True  # it reported load before, so this is a gap in the data and not a pod starting up
        else:
            return True
        if p.get("status") != "RUNNING":
            return True
    return None if unknown else False


def _refresh_runpod_cache(force: bool = False) -> dict:
    """Check RunPod. A failed check keeps the last reading and sets `error`; a failed balance sets only `balance_error`."""
    asked = time.time()
    with RUNPOD_CHECK_LOCK:
        api_key, key_source = runpod_gpu.resolve_api_key(STATE_DIR)
        ssh_ready = runpod_gpu.find_ssh_keypair(STATE_DIR) is not None
        if not api_key:
            _forget_runpod_reading()
        now = time.time()
        with RUNPOD_CACHE_LOCK:
            RUNPOD_CACHE["ssh_key_ready"] = ssh_ready
            if not api_key or RUNPOD_CACHE["check_started"] > asked or (
                    not force and RUNPOD_CACHE["configured"] and now - RUNPOD_CACHE["ts"] < 15.0):
                return _idle_view(RUNPOD_CACHE, now)
            last_pods = list(RUNPOD_CACHE["pods"])
        try:
            res = runpod_gpu.fetch_account_state(api_key)
        except Exception as exc:  # an unexpected reply shape must not look like an empty account
            res = {"ok": False, "error": f"RunPod check failed ({type(exc).__name__})"}
        ok = bool(res["ok"])
        if not ok:
            print(f"[runpod] check failed: {res['error']}", flush=True)
        elif res.get("balance_error"):
            print(f"[runpod] {res['balance_error']}", flush=True)
        pods = res["pods"] if ok else last_pods
        busy = _runpod_busy(pods, fresh=ok)
        running = any(p.get("status") == "RUNNING" for p in pods)
        live = any(p.get("status") in runpod_gpu.ACTIVE_STATES for p in pods)

        done = time.time()
        with RUNPOD_CACHE_LOCK:
            c = RUNPOD_CACHE
            c.update({"ts": done, "check_started": now, "configured": True, "key_source": key_source, "error": res["error"]})
            if ok:
                c["idle_since"] = _idle_since(c["idle_since"], busy, done, c["read_at"]) if running else None
                c["vm_first_seen"] = (c["vm_first_seen"] or done) if live else None
                c["pods"] = pods
                c["rate_per_hour_usd"] = round(sum(runpod_gpu.hourly_cost(p) for p in pods), 4)
                c["balance_error"] = res.get("balance_error")
                if res["balance_usd"] is not None:
                    c["balance_usd"] = res["balance_usd"]
                c["billing_mode"] = res["billing_mode"] or c["billing_mode"]
                if busy is not None:
                    c["read_at"] = done
            else:
                c["idle_since"] = _idle_since(c["idle_since"], True if busy else None, done, c["read_at"])
            c["active_gpu_work"] = busy
            view = _idle_view(c, done)
        if ok:
            try:
                _record_pods(pods, done)
            except (OSError, ValueError) as exc:
                print(f"[runs] could not record pod cost: {type(exc).__name__}: {exc}", flush=True)
        return view


def _record_pods(pods: list[dict], now: float) -> None:
    """Add each pod's cost since the last check to the run that holds it. A pod no run holds gets a record of its own.

    Every hour of a pod lands in one record, so a pod left behind by a finished run shows up by itself.
    """
    now = float(int(now))  # records keep whole seconds
    known = [r for r in runs.load_all() if r["pod_id"]]
    with PROCS_LOCK:
        renting = bool(PROCS.get("runpod_vm") and PROCS["runpod_vm"]["proc"].poll() is None)
    for p in pods:
        pid = p["id"]
        mine = [r for r in known if r["pod_id"] == pid]
        live = [r for r in mine if r["status"] == "running"]
        holder = next((r for r in live if r["kind"] != "pod"), None)
        own = next((r for r in live if r["kind"] == "pod"), None)
        counted = max((runs.epoch(r["pod_counted_until"]) or 0.0 for r in mine), default=0.0)
        if not counted:
            # First sight. A stopped pod's running time is unknown, so its cost counts from here.
            born = runs.epoch(p.get("created_at")) if p.get("status") in runpod_gpu.ACTIVE_STATES else None
            counted = min(born or now, now)
        if holder and own:
            runs.finish(own["id"], None, status="done", ended=runs.iso(counted))
        if not holder and not own:
            if renting:
                continue  # the request may still link this pod to a run; nothing is lost, the cost counts from its creation
            own = runs.create(kind="pod", name=p.get("name") or pid, source="kiln", pod_id=pid, started=runs.iso(counted),
                              settings={"gpu": p.get("gpu_short"), "cloud": p.get("cloud"), "volume_gb": p.get("volume_gb")})
            print(f"[runs] pod {pid} belongs to no run, recording it as {own['id']}", flush=True)
        cost = runpod_gpu.hourly_cost(p) * max(0.0, now - counted) / 3600
        runs.update((holder or own)["id"], lambda r: {"pod_cost_usd": round((r["pod_cost_usd"] or 0.0) + cost, 6), "pod_counted_until": runs.iso(now)})
    here = {p["id"] for p in pods}
    for r in known:
        if r["kind"] == "pod" and r["status"] == "running" and r["pod_id"] not in here:
            runs.finish(r["id"], None, status="done", ended=r["pod_counted_until"])


def _runpod_shortfall(body: dict, rp: dict) -> str | None:
    """Say why the balance can't carry this launch to its stop time. None means it can."""
    if rp.get("billing_mode") not in (None, "PREPAID"):
        return None
    balance = rp.get("balance_usd")
    if balance is None:
        return "KILN could not read the RunPod balance, so it can't tell whether the money lasts until the stop time."
    hours = float(body.get("stop_after_hours") or 4.0)
    rate = float(rp.get("rate_per_hour_usd") or 0.0) + runpod_gpu.launch_rate(
        str(body.get("gpu_id") or "WATERFALL"), str(body.get("cloud") or "SECURE"),
        int(body.get("disk_gb") or 50), int(body.get("volume_gb") or 140))
    if balance >= rate * hours:
        return None
    lasts = int(60 * balance / rate)
    return (f"The ${balance:.2f} balance lasts about {lasts // 60} h {lasts % 60:02d} min at ${rate:.2f} an hour. "
            f"This launch needs ${rate * hours:.2f} to reach its {hours:g} h stop time. "
            "At a $0 balance RunPod deletes the pod and the files on it.")


def _runpod_idle_watchdog_loop() -> None:
    """Keep the RunPod reading fresh, and delete running pods that stay idle past `idle_timeout_min`."""
    while True:
        time.sleep(15)
        try:
            # Look twice: the second check is live and decides.
            if not _idle_limit_reached(_refresh_runpod_cache(force=False)):
                continue
            fresh = _refresh_runpod_cache(force=True)
            api_key, _ = runpod_gpu.resolve_api_key(STATE_DIR)
            if not api_key or not _idle_limit_reached(fresh):
                continue
            terminated = []
            for p in fresh["pods"]:
                if p.get("status") != "RUNNING" or not p.get("id"):
                    continue
                ok, code, _detail = runpod_gpu.terminate_pod(api_key, p["id"])
                print(f"[runpod-watchdog] terminate {p['id']}: {'ok' if ok else 'FAILED'} (HTTP {code})", flush=True)
                if ok:
                    terminated.append(p["id"])
            if terminated:
                _mark_pods_gone(terminated)
                msg = f"Auto-terminated idle RunPod pod(s) {', '.join(terminated)} after {fresh['idle_timeout_min']}m inactivity at {time.strftime('%H:%M:%S')}"
                print(f"[runpod-watchdog] {msg}", flush=True)
                with RUNPOD_CACHE_LOCK:
                    RUNPOD_CACHE["watchdog_last_action"] = msg
                _refresh_runpod_cache(force=True)
        except Exception as e:
            print(f"[runpod-watchdog] err: {type(e).__name__}: {e}", flush=True)


def _mark_pods_gone(ids: list[str]) -> None:
    """Drop deleted pods from the last reading, in case the next check fails and that reading stays on screen."""
    with RUNPOD_CACHE_LOCK:
        c = RUNPOD_CACHE
        c["pods"] = [p for p in c["pods"] if p.get("id") not in ids]
        c["rate_per_hour_usd"] = round(sum(runpod_gpu.hourly_cost(p) for p in c["pods"]), 4)
        if not any(p.get("status") == "RUNNING" for p in c["pods"]):
            c["idle_since"] = None
        if not any(p.get("status") in runpod_gpu.ACTIVE_STATES for p in c["pods"]):
            c["vm_first_seen"] = None


PROVIDER_WAIT_S = 12  # the longest a page request waits for a live check


def _providers_state(wait: bool) -> tuple[dict, dict]:
    """Return (colab, runpod). The watchdog loops do the checking, so a slow provider can't hold up the page.

    With `wait`, or before the first reading, run both checks now and wait a bounded time for them.
    """
    def pending() -> bool:
        return not (COLAB_CACHE["ts"] and RUNPOD_CACHE["ts"])
    if wait or pending():
        checks = [threading.Thread(target=fn, kwargs={"force": wait}, daemon=True)
                  for fn in (_refresh_colab_cache, _refresh_runpod_cache)]
        deadline = time.monotonic() + PROVIDER_WAIT_S
        for t in checks:
            t.start()
        for t in checks:
            t.join(max(0.0, deadline - time.monotonic()))
    now = time.time()
    with COLAB_CACHE_LOCK:
        colab = _idle_view(COLAB_CACHE, now)
    with RUNPOD_CACHE_LOCK:
        runpod = _idle_view(RUNPOD_CACHE, now)
    for st in (colab, runpod):
        if not st["ts"]:
            st["error"] = "Still waiting for the first check"
    if not runpod["ts"]:
        key, runpod["key_source"] = runpod_gpu.resolve_api_key(STATE_DIR)
        runpod["configured"] = bool(key)
    return colab, runpod


_LAST_GOOD: dict[str, object] = {}
_SECTION_LOGGED: dict[str, str] = {}


def _section(errors: dict, name: str, read, empty):
    """Read one part of /api/state. A failure keeps that part's last good value and is reported by name."""
    try:
        value = read()
    except Exception as exc:
        errors[name] = f"{type(exc).__name__}: {exc}"[:200]
        if _SECTION_LOGGED.get(name) != errors[name]:
            _SECTION_LOGGED[name] = errors[name]
            print(f"[state] {name} failed: {errors[name]}\n{traceback.format_exc()}", flush=True)
        return _LAST_GOOD.get(name, empty)
    if _SECTION_LOGGED.pop(name, None):
        print(f"[state] {name} reads again", flush=True)
    _LAST_GOOD[name] = value
    return value


# What each part of /api/state looks like with nothing recorded.
EMPTY_SECTIONS: dict[str, object] = {
    "missing": {},
    "rig": {"gpu": None, "gpus": [], "ram_used_gb": 0.0, "ram_total_gb": 0.0},
    "compute": {"devices": [], "recipes": [], "stage": "offline", "selected": None, "active": False, "progress": 0.0,
                "note": None, "idle": None, "idle_left": None, "connected": False, "busy": False},
    "harvest": {"total": 0, "by_lang": {}, "by_repo": [], "excluded_eval_prs": 0, "active": False, "procs": [], "tasks": []},
    "collect": {"total_runs": 0, "passed_runs": 0, "pass_rate": 0.0, "total_cost_usd": 0.0, "avg_cost_usd": 0.0,
                "total_out_tokens": 0, "total_think_chars": 0, "by_lang": {},
                "proxy": {"file": None, "ok_200": 0, "retries": 0, "finals": 0}, "active": False, "procs": [],
                "requested_models": [], "active_workers": [], "recent_results": []},
    "curate": {"sft_path": str(SFT_JSONL_PATH), "sft_exists": False, "sft_size_mb": 0.0, "exported_count": 0,
               "by_lang": {}, "tok_bins": {}, "total_tokens": 0, "total_think_tokens": 0, "items": [],
               "eval_overlap": {"status": "unchecked", "reason": "The packed dataset could not be read."}, "eval_lock_ok": False},
    "patch": {"adapters": [], "architecture": {}},
    "exam": {"core_tasks": [], "leaderboard": [], "suites_sig": "", "suites": [], "live": None, "validation": None, "sregym": None},
    "runs": {"sig": "", "total": 0, "live": []},
}


def _pack_scores(path: pathlib.Path, ref: str, rows: dict) -> None:
    """Only join completed arms from this invocation. The partial file is rewritten in place."""
    try:
        if path.stat().st_size > 16_000_000:
            return
        card = _read_state(path)
    except (OSError, ValueError, RecursionError):
        return
    if not isinstance(card, dict) or not isinstance(card.get("arms"), dict):
        return
    if ref and card.get("ref_sha256") and not str(card["ref_sha256"]).startswith(ref):
        return

    def mean(data, key):
        pair = data.get(key) if isinstance(data, dict) else None
        v = pair[0] if isinstance(pair, list) and pair else None
        return v if type(v) in (int, float) and 0 <= v < 1e10 else None

    for name, row in rows.items():
        arm = card["arms"].get(name)
        if not isinstance(arm, dict) or row.get("failed"):
            continue
        for key in ("kld", "top1_pct"):
            value = mean(arm.get("overall"), key)
            if value is not None:
                row[key] = value
        curve = arm.get("paired_depth_curve")
        if isinstance(curve, dict):
            for depth in ("8000", "64000", "128000", "250000"):
                value = mean(curve.get(depth), "kld")
                if value is not None:
                    row["depth"][depth] = value


def _pack_sweep(rec: dict) -> dict | None:
    """Read the latest Basalt sweep. dt is cumulative within each arm, including only uncached conversations."""
    log = pathlib.Path(rec["log"])
    try:
        with log.open("rb") as stream:
            data = stream.read(2_000_000).decode("utf-8", "replace")
    except OSError:
        return None
    start = data.rfind("EVAL_START ")
    if start >= 0:
        data = data[start:]
    header = re.search(r"^EVAL_START .*?convs=(\d{1,6}) arms=(\d{1,6})", data, re.M)
    ref = re.search(r"\bref_sha=([0-9a-f]+)", data)
    total = int(header[2]) if header else (rec.get("progress") or {}).get("of")
    if not isinstance(total, int) or total < 1:
        total = None
    convs = int(header[1]) if header else None
    rows, durations = {}, []
    current, done, cached, dt, number = "", 0, 0, 0.0, 0
    for raw in data.splitlines():
        line = raw.strip()
        if match := re.match(r"=== ARM: ([\w.-]+)", line):
            current, done, cached, dt = match[1], 0, 0, 0.0
            number += 1
        elif match := re.match(r"\[ready\] .*?\(running (\d{1,6})/(\d{1,6}) convs", line):
            convs = int(match[2])
            cached = done = max(0, convs - int(match[1]))
        elif match := re.match(r"([\w.-]+)\s+\[\s*(\d{1,6})/(\d{1,6})\] conv .*?dt=(\d{1,8}(?:\.\d+)?)s", line):
            if match[1] == current:
                done, convs, dt = cached + int(match[2]), cached + int(match[3]), float(match[4])
        elif match := re.match(r"RESULT ([\w.-]+)\s+\(\s*\d+ convs\): KLD=(\d{1,8}(?:\.\d+)?).*?top1=(\d{1,3}(?:\.\d+)?)%", line):
            name = match[1]
            rows[name] = {"name": name, "kld": float(match[2]), "top1_pct": float(match[3]), "depth": {}}
            if name == current and not cached and dt and done == convs:
                durations.append(dt)
        elif line.startswith("paired_depth:") and current in rows:
            for depth, value in re.findall(r"\b(8000|64000|128000|250000)=(\d{1,8}(?:\.\d+)?)", line):
                rows[current]["depth"][depth] = float(value)
        elif match := re.match(r"FAILED ([\w.-]+):", line):
            if current != match[1]:
                current, done, dt = match[1], 0, 0.0
                number += 1
            rows[current] = {"name": current, "failed": True, "depth": {}}
    if not number:
        return None
    if rec["out_dir"]:
        folder = pathlib.Path(rec["out_dir"])
        _pack_scores(folder / "scorecard_v1.partial.json", ref[1] if ref else "", rows)
        if "WROTE " in data or rec["status"] != "running":
            _pack_scores(folder / "scorecard_v1.json", ref[1] if ref else "", rows)
    eta = None
    if durations and total and number <= total and rec["status"] == "running":
        pace = sum(durations) / len(durations)
        remaining = 0 if current in rows else max(0, pace - dt)
        eta = round((total - number) * pace + remaining) or None
    return {"arm": current, "number": number, "total": total, "done": done, "convs": convs,
            "eta_s": eta, "scores": list(rows.values()), "failed": sum(bool(r.get("failed")) for r in rows.values())}


def _process_started(rec: dict) -> float | None:
    """When the recorded process started. `kiln start --pid` can attach hours after the job was launched.

    None for a run that had to wait, because its process is older than its work."""
    proc = rec.get("process")
    if rec["queued"] or not proc or not proc.get("started") or not hasattr(time, "CLOCK_BOOTTIME"):
        return None
    identity = runs.process_identity(os.getpid())
    if not identity or identity["boot"] != proc.get("boot"):
        return None
    return round(time.time() - time.clock_gettime(time.CLOCK_BOOTTIME)) + proc["started"] / os.sysconf("SC_CLK_TCK")


# The count, then the item's name: what follows up to a wide gap or the first name=value.
_COUNTER_RE = re.compile(r"\[\s*(\d{1,6})/(\d{1,6})\]\s*(?:\w+=\S+\s+)*((?:(?!\s\s|\s\w+=).){0,80})")
_SECONDS_RE = re.compile(r"\b[A-Za-z_]+=(\d{1,7}(?:\.\d+)?)s\b")
PACE_ITEMS = 5  # an estimate goes by this many of the latest items, because a queue can get slower partway
_COUNT_SEEN: dict[str, tuple[int, float]] = {}  # run id -> (its count, when KILN first saw that count)


def _log_counter(path: pathlib.Path) -> dict | None:
    """The count a job prints itself, such as `DONE [52/82] name gen=384.3s`, or None.

    `items` has [name, seconds] for each count, with None where the line gives no time. `round` goes up when the
    count starts over, so one pass of several never looks like the whole job.
    """
    try:
        with path.open("rb") as stream:
            stream.seek(max(0, path.stat().st_size - 2_000_000))
            lines = stream.read().decode("utf-8", "replace").splitlines()
    except OSError:
        return None
    done = of = most = 0
    rounds, items = 1, []
    for line in lines:
        match = _COUNTER_RE.search(line)
        if not match or not 1 <= int(match[1]) <= int(match[2]) or int(match[2]) < 2:
            continue
        n, total = int(match[1]), int(match[2])
        if n < done:
            if n > 1:
                return None  # item numbers out of order, so this is not a count
            # A longer count after a short one is the real work after some setup.
            rounds, items = (1 if total > most else rounds + 1), []
        took = [float(s) for s in _SECONDS_RE.findall(line)]
        if n != done or not items:
            items.append([runs.redact(match[3].strip()), None])
        if took:
            items[-1][1] = round(sum(took), 1)
        done, of, most = n, total, max(most, total)
    if not of:
        return None
    if len(items) > 1 and items[-1][1] is None and items[-2][1] is not None:
        done, items = done - 1, items[:-1]  # the others say how long they took, so the last one still runs
    return {"done": done, "of": of, "round": rounds, "items": items}


def _run_count(rec: dict) -> dict | None:
    """How many items a run has done: what its script reports, or else what its log counts.

    Many scripts report 0 at the start and nothing after that, and some end before they report the last item. So a log
    that counts further to the same total wins over a report of 0, and over any report once the run has ended well."""
    said, reported = rec["progress"] or {}, None
    if isinstance(said.get("done"), int) and isinstance(said.get("of"), int):
        reported = {"done": said["done"], "of": said["of"], "round": 1, "items": []}
    if not rec["log"] or (reported and reported["done"] and rec["status"] != "done"):
        return reported
    found = _log_counter(pathlib.Path(rec["log"]))
    if found and (not reported or (found["of"] == reported["of"] and found["done"] > reported["done"])):
        return found
    return reported


def _run_outlook(rec: dict) -> dict:
    """How far a live run is and how long it still needs. A part the job doesn't tell stays None."""
    out = {"counter": None, "pace": None, "eta_s": None}
    found = _run_count(rec)
    if not found:
        return out
    done, left = found["done"], found["of"] - found["done"]
    out["counter"] = {k: found[k] for k in ("done", "of", "round")}
    now = time.time()
    if _COUNT_SEEN.get(rec["id"], (None,))[0] != done:
        _COUNT_SEEN[rec["id"]] = (done, now)
    began = runs.epoch(rec["started"]) or now
    if not re.fullmatch(r"-?\S*?(?:ba|z|fi|da)?sh(?: -\w+)*", rec["command"] or ""):  # a terminal can be days old
        began = min(began, _process_started(rec) or now)
    took = [secs for _, secs in found["items"]]
    # Times that add up to more than the run has lasted are running totals, or items side by side. They set no pace.
    if len(took) >= PACE_ITEMS and None not in took and sum(took) <= now - began:
        out["pace"] = found["items"]
    if left < 1 or found["round"] > 1:
        return out
    if out["pace"]:
        each = sum(took[-PACE_ITEMS:]) / PACE_ITEMS
        out["eta_s"] = round(max(left * each - (now - _COUNT_SEEN[rec["id"]][1]), (left - 1) * each))
    elif done >= 2:
        out["eta_s"] = round((now - began) / done * left)
    return out


def _run_view(rec: dict) -> dict:
    """One run as the page lists it."""
    rows = runs.read_rows(rec) if rec["results"] else []
    view = {k: rec[k] for k in ("id", "kind", "name", "model", "exam", "status", "queued", "started", "ended", "exit", "settings",
                                "engine", "pod_id", "progress", "source", "parent")}
    view["score"] = runs.score(rec, rows) or rec["score"]
    view["cost_usd"] = runs.total_cost(rec, rows)
    view["has_log"] = _run_log(rec) is not None
    live = rec["status"] == "running"
    if live:
        proc = rec["process"] or {}
        view.update(_run_outlook(rec), wrote_at=runs.last_write(rec), pid=proc.get("pid") if proc.get("started") else None)
    elif rec["log"] and (rec["progress"] or {}).get("done") is not None:
        try:
            # A log that grew after the run ended has the count of a later run.
            if os.stat(rec["log"]).st_mtime <= (runs.epoch(rec["ended"]) or 0) + 60 and (count := _run_count(rec)):
                view["progress"] = {**rec["progress"], "done": count["done"], "of": count["of"]}
        except OSError:
            pass  # the log is gone, so the report is all there is
    if runs.is_queued(rec):
        view.update(status="queued", counter=None, pace=None, eta_s=None)
        return view  # it has done no work yet, so what a shared log says is about an earlier run
    if rec["log"] and (pathlib.Path(rec["log"]).name == "eval_v1_packs.log" or rec["source"] == "eval_v1_packs.py"):
        view["sweep"] = _pack_sweep(rec)
        if view["sweep"]:
            started = _process_started(rec)
            if started:
                view["process_started"] = started
            if live:
                view.update(counter=None, pace=None, eta_s=view["sweep"]["eta_s"])
    if rec["kind"] == "train":
        parsed = _run_training(rec)
        if parsed and (parsed[1]["points"] or parsed[1]["simpo_step"]):
            m = parsed[1]
            view["training"] = {"step": m["simpo_step"] or m["current_step"], "of": m["simpo_total_steps"] or m["total_steps"],
                                "loss": m["simpo_loss"] if m["simpo_loss"] is not None else m["last_loss"], "stage": m["stage"]}
            if live:
                view.update(counter=None, pace=None, eta_s=m["eta_s"])
    return view


def _run_log(rec: dict) -> pathlib.Path | None:
    """The run's log, or for an exam without one the session it wrote last."""
    if rec["log"]:
        path = pathlib.Path(rec["log"])
        return path if path.is_file() else None
    if rec["kind"] != "exam" or not rec["out_dir"]:
        return None
    return max(pathlib.Path(rec["out_dir"]).glob("*/stdout.jsonl"), key=lambda p: p.stat().st_mtime, default=None)


def _stop_run(run_id: str) -> dict:
    """Stop a recorded job on this machine, whoever started it."""
    print(f"[runs] stop asked for {run_id}", flush=True)
    try:
        left = runs.stop(run_id)
    except (OSError, ValueError) as exc:
        print(f"[runs] did not stop {run_id}: {exc}", flush=True)
        return {"ok": False, "error": str(exc)}
    if left:
        print(f"[runs] {run_id} got the stop signal, still there: pid {', '.join(map(str, left))}", flush=True)
        return {"ok": False, "error": f"The job got the stop signal, but process {left[0]} is still running. It may be saving its work, so check again in a minute."}
    print(f"[runs] stopped {run_id}", flush=True)
    return {"ok": True, "message": "Job stopped."}


def _read_runs_state() -> dict:
    """The live runs in full. `sig` changes when the finished ones do, so the page knows when to ask for the list again."""
    records = runs.load_all()
    known = [[r[k] for k in ("id", "status", "ended", "name", "model", "exam", "score", "cost_usd", "pod_cost_usd")] for r in records if r["status"] != "running"]
    live = [_run_view(r) for r in records if r["status"] == "running"]
    live.sort(key=lambda view: view["status"] == "queued")  # what works comes first, then what waits
    return {"sig": hashlib.sha256(json.dumps(known).encode()).hexdigest()[:12], "total": len(records), "live": live}


def _run_detail(run_id: str) -> dict | None:
    rec = runs.load(run_id)
    if rec is None:
        return None
    out = _run_view(rec)
    out.update({k: rec[k] for k in ("command", "cwd", "log", "results", "out_dir")})
    out["rows"] = [{
        **{k: r.get(k) for k in ("task", "run", "model", "passed", "score", "of", "timed_out", "secs", "turns", "tools", "out_tokens", "cost_usd")},
        "has_trace": _row_trace(r, rec) is not None,
    } for r in runs.read_rows(rec)]
    out["children"] = [r["id"] for r in runs.load_all() if r["parent"] == run_id]
    return out


def _row_dirs(row: dict, rec: dict | None = None) -> list[pathlib.Path]:
    """Candidate task folders behind a result row: explicit workdir, run out_dir, or swe26 state root."""
    name = re.sub(r"[/: ]", "-", str(row.get("model") or "")) + f"_{row.get('run')}"
    places = [pathlib.Path(row["workdir"])] if row.get("workdir") else []
    if rec and rec["out_dir"]:
        places.append(pathlib.Path(rec["out_dir"]) / str(row["task"]))
    places.append(SWE26_STATE_ROOT / name / str(row["task"]))
    return places


def _row_trace(row: dict, rec: dict | None = None) -> pathlib.Path | None:
    """The recorded session behind a result row: in the folder the row names, or where run.sh puts it."""
    return next((d / "stdout.jsonl" for d in _row_dirs(row, rec) if (d / "stdout.jsonl").is_file()), None)


_CHECK_COUNTS_CACHE: dict[tuple[str, int, int], dict | None] = {}
_SWE26_MANIFEST_CACHE: tuple[str, int, int, dict] | None = None
_LIVE_TEST_LOCK = threading.Lock()
_LIVE_TEST_RUN_LOCK = threading.Lock()
_LIVE_TEST_CACHE: dict[str, dict] = {}
_TASK_BASELINE_CACHE: dict[str, tuple[int, int]] = {}
_SHADOW_SKIP_DIRS = frozenset({"__pycache__", ".git", ".pytest_cache", ".mypy_cache", ".check", ".tox", ".venv", "node_modules"})
_LIVE_TEST_TIMEOUT_S = 45
_LIVE_TEST_SCAN_INTERVAL_S = 3.0
_LIVE_TEST_IDLE_RESCAN_S = 8.0
_LIVE_TEST_COOLDOWN_S = 4.0


def _parse_test_output_counts(text: str, allow_pass: bool = False) -> dict | None:
    """Extract subtest pass/total counts from SymPy, Django unittest, or pytest output."""
    if not text:
        return None
    flat = re.sub(r"[|\r\n]+", " ", text)
    sym_matches = list(re.finditer(r"tests finished:\s*(.+?)(?:\bin\s+[\d.]+\s+seconds\b|$)", flat, re.IGNORECASE))
    for m_sym in reversed(sym_matches):
        seg = m_sym.group(1)
        mp = re.search(r"\b(\d+)\s+passed\b", seg)
        mf = re.search(r"\b(\d+)\s+failed\b", seg)
        me = re.search(r"\b(\d+)\s+exceptions?\b", seg)
        if mp or mf or me:
            p = int(mp.group(1)) if mp else 0
            f = int(mf.group(1)) if mf else 0
            e = int(me.group(1)) if me else 0
            if p + f + e > 0 and (allow_pass or (f + e) > 0):
                return {"passed": p, "total": p + f + e}

    ran_matches = list(re.finditer(r"\bRan\s+(\d+)\s+tests?\b", flat))
    for m_ran in reversed(ran_matches):
        ran = int(m_ran.group(1))
        if ran <= 0:
            continue
        after = flat[m_ran.end():]
        m_fail = re.search(r"\bFAILED\s*\(([^)]+)\)", after)
        if m_fail:
            inside = m_fail.group(1)
            nf = int(m.group(1)) if (m := re.search(r"\bfailures?=(\d+)", inside)) else 0
            ne = int(m.group(1)) if (m := re.search(r"\berrors?=(\d+)", inside)) else 0
            if (nf + ne) > 0:
                return {"passed": max(0, ran - nf - ne), "total": ran}
        elif allow_pass and re.search(r"(?:^|\s)OK(?:\s|\(|$)", after):
            return {"passed": ran, "total": ran}

    chunks = [ln.strip() for ln in re.split(r"[\r\n|]+", text) if ln.strip()]
    for ln in reversed(chunks):
        m_py = re.search(
            r"(?:^|=+\s*)([^=]*?\b\d+\s+(?:passed|failed|errors?)\b[^=]*?)\s+in\s+[\d.]+s(?:\s*\([^)]*\))?(?:\s*=+|\s*$)",
            ln,
        )
        if not m_py:
            continue
        seg = m_py.group(1)
        mp = re.search(r"\b(\d+)\s+passed\b", seg)
        mf = re.search(r"\b(\d+)\s+failed\b", seg)
        me = re.search(r"\b(\d+)\s+errors?\b", seg)
        if mp or mf or me:
            p = int(mp.group(1)) if mp else 0
            f = int(mf.group(1)) if mf else 0
            e = int(me.group(1)) if me else 0
            if p + f + e > 0 and (allow_pass or (f + e) > 0):
                return {"passed": p, "total": p + f + e}
    return None


def _parse_check_counts(text: str) -> dict | None:
    """Extract failing test pass/total counts from a check.txt summary line (SymPy, Django unittest, pytest)."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    target = next((ln for ln in lines if ln.startswith("FAIL  fail_to_pass")), None)
    if target is None:
        target = next((ln for ln in lines if ln.startswith("FAIL  pass_to_pass")), None)
    if target is None:
        return None
    return _parse_test_output_counts(target, allow_pass=False)


def _swe26_task_spec(task_id: str) -> dict | None:
    """Load the swe26 task spec (test_files, test_cmd, pythonpath) from manifest.json."""
    global _SWE26_MANIFEST_CACHE
    mpath = SWE26_MANIFEST_PATH if SWE26_MANIFEST_PATH.is_file() else (BUNDLED_SWE26 / "manifest.json")
    try:
        st = mpath.stat()
    except OSError:
        return None
    if _SWE26_MANIFEST_CACHE is None or _SWE26_MANIFEST_CACHE[:3] != (str(mpath), st.st_mtime_ns, st.st_size):
        try:
            data = json.loads(mpath.read_text(encoding="utf-8"))
        except Exception:
            return None
        tasks = data.get("tasks") if isinstance(data, dict) else None
        _SWE26_MANIFEST_CACHE = (str(mpath), st.st_mtime_ns, st.st_size, tasks if isinstance(tasks, dict) else {})
    spec = _SWE26_MANIFEST_CACHE[3].get(task_id)
    return spec if isinstance(spec, dict) else None


def _workspace_fingerprint(proj: pathlib.Path, test_files: set[str], ref_mtime_ns: int) -> tuple[str, set[str]]:
    """Digest non-vendor workspace files and note files modified since task start."""
    h = hashlib.blake2b(digest_size=16)
    modified: set[str] = set()
    entries: list[tuple[str, int, int]] = []
    for cur, dirs, files in os.walk(proj):
        rel = os.path.relpath(cur, proj)
        dirs[:] = sorted(d for d in dirs if d not in _SHADOW_SKIP_DIRS and not (rel == "." and d == ".vendor"))
        for f in sorted(files):
            r_str = f if rel == "." else f"{rel}/{f}"
            if r_str in test_files:
                continue
            full = os.path.join(cur, f)
            try:
                st = os.lstat(full)
            except OSError:
                continue
            entries.append((r_str, st.st_mtime_ns, st.st_size))
            if st.st_mtime_ns >= ref_mtime_ns:
                modified.add(r_str)
    for r_str, mtime_ns, size in entries:
        h.update(f"{r_str}\0{mtime_ns}\0{size}\n".encode("utf-8", errors="surrogateescape"))
    return h.hexdigest(), modified


def _build_shadow_workspace(
    proj: pathlib.Path,
    post_dir: pathlib.Path,
    test_files: list[str],
    modified_rels: set[str],
    dst: pathlib.Path,
) -> None:
    """Create an isolated shadow copy of proj with hidden tests_post overlaid, never mutating proj."""
    test_set = set(test_files)
    dst.mkdir(parents=True, exist_ok=True)
    same_dev = os.stat(proj).st_dev == os.stat(dst).st_dev
    for cur, dirs, files in os.walk(proj):
        rel = os.path.relpath(cur, proj)
        out_dir = dst if rel == "." else dst / rel
        out_dir.mkdir(parents=True, exist_ok=True)
        keep_dirs: list[str] = []
        for d in dirs:
            if d in _SHADOW_SKIP_DIRS:
                continue
            if rel == "." and d == ".vendor":
                os.symlink(os.path.join(cur, d), out_dir / d)
                continue
            keep_dirs.append(d)
        dirs[:] = keep_dirs
        for f in files:
            r_str = f if rel == "." else f"{rel}/{f}"
            if r_str in test_set:
                continue
            src_f = os.path.join(cur, f)
            dst_f = out_dir / f
            try:
                if os.path.islink(src_f):
                    os.symlink(os.readlink(src_f), dst_f)
                elif same_dev and r_str not in modified_rels:
                    os.link(src_f, dst_f)
                else:
                    shutil.copy2(src_f, dst_f)
            except OSError:
                if os.path.exists(src_f):
                    shutil.copy2(src_f, dst_f)
    for rel in test_files:
        dst_f = dst / rel
        dst_f.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(post_dir / rel, dst_f)


def _shadow_parent_dir(task_dir: pathlib.Path) -> pathlib.Path:
    """Prefer a hidden scratch dir on the same filesystem as task_dir (outside omp's sandbox) for fast hardlinks."""
    cand = task_dir.parent.parent / ".kiln-shadow"
    try:
        cand.mkdir(parents=True, exist_ok=True)
        if os.access(cand, os.W_OK):
            # Prune stale shadow dirs left behind by an abrupt server kill (>10m old)
            cutoff = time.time() - 600
            for child in cand.iterdir():
                if child.name.startswith("p-"):
                    try:
                        if child.stat().st_mtime < cutoff:
                            shutil.rmtree(child, ignore_errors=True)
                    except OSError:
                        pass
            return cand
    except OSError:
        pass
    return pathlib.Path(tempfile.gettempdir())


def _run_hidden_suite(
    proj: pathlib.Path,
    post_dir: pathlib.Path,
    spec: dict,
    modified_rels: set[str],
    shadow_parent: pathlib.Path,
    timeout_s: int = _LIVE_TEST_TIMEOUT_S,
) -> tuple[str, dict | None, str | None]:
    """Run hidden tests_post in an isolated shadow directory. Returns (status, counts, error_line)."""
    test_files = list(spec.get("test_files") or [])
    if not test_files or not all((post_dir / rel).is_file() for rel in test_files):
        return "error", None, "Hidden test files unavailable"
    tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix="p-", dir=str(shadow_parent)))
    try:
        root = tmp_dir / "proj"
        _build_shadow_workspace(proj, post_dir, test_files, modified_rels, root)
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        pypath = spec.get("pythonpath") or [".vendor", "."]
        env["PYTHONPATH"] = os.pathsep.join(str(root / p) for p in pypath)
        django_label = spec.get("use_django_runtests")
        test_cmd = spec.get("test_cmd")
        if django_label:
            cmd = [sys.executable, "-B", "tests/runtests.py", str(django_label), "--parallel=1", "-v", "1"]
        elif isinstance(test_cmd, list) and len(test_cmd) >= 2:
            cmd = [sys.executable, "-B", *map(str, test_cmd[1:])]
        else:
            return "error", None, "Task manifest missing test_cmd"

        def _preexec() -> None:
            os.setsid()
            try:
                os.nice(10)
            except OSError:
                pass

        proc = subprocess.Popen(
            cmd,
            cwd=str(root),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            preexec_fn=_preexec,
        )
        try:
            stdout, stderr = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                proc.kill()
            proc.communicate()
            return "timeout", None, f"Hidden tests timed out after {timeout_s}s"
        out = (stdout + "\n" + stderr).strip()
        counts = _parse_test_output_counts(out, allow_pass=True)
        if counts:
            status = "pass" if (proc.returncode == 0 and counts["passed"] >= counts["total"]) else "fail"
            return status, counts, None
        tail = " | ".join(ln.strip() for ln in out.splitlines()[-4:] if ln.strip())[:200]
        return "error", None, tail or f"Test runner exited {proc.returncode}"
    except Exception as exc:
        return "error", None, str(exc)[:200]
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _snapshot_live_test_entry(entry: dict, now: float) -> dict:
    passed = entry.get("passed")
    total = entry.get("total")
    baseline = entry.get("baseline")
    delta = (passed - baseline) if (passed is not None and baseline is not None) else None
    finished = entry.get("last_finished_at") or 0.0
    return {
        "passed": passed,
        "total": total,
        "baseline": baseline,
        "best": entry.get("best"),
        "delta": delta,
        "status": entry.get("status") or "checking",
        "checking": bool(entry.get("checking")),
        "edits": int(entry.get("edits") or 0),
        "history": [dict(pt) for pt in (entry.get("history") or [])],
        "checked_age_s": max(0, int(now - finished)) if finished else None,
        "error": entry.get("error"),
    }


def _run_live_subtest_probe(
    key: str,
    task_dir: pathlib.Path,
    task_id: str,
    spec: dict,
    post_dir: pathlib.Path,
    tools: int,
) -> None:
    if not _LIVE_TEST_RUN_LOCK.acquire(blocking=False):
        with _LIVE_TEST_LOCK:
            if entry := _LIVE_TEST_CACHE.get(key):
                entry["in_flight"] = False
        return
    try:
        if (task_dir / "check.txt").exists():
            return
        proj = task_dir / "proj"
        if not proj.is_dir():
            return
        try:
            ref_ns = task_dir.stat().st_ctime_ns - 5_000_000_000
        except OSError:
            ref_ns = 0
        test_set = set(spec.get("test_files") or [])
        fp, modified = _workspace_fingerprint(proj, test_set, ref_ns)
        now = time.time()
        with _LIVE_TEST_LOCK:
            entry = _LIVE_TEST_CACHE.get(key)
            if entry is None:
                return
            entry["last_scan_at"] = now
            entry["last_scan_tools"] = tools
            entry["edits"] = len(modified)
            if entry.get("last_fp") == fp and entry.get("last_finished_at"):
                entry["checking"] = False
                return
            if entry.get("last_finished_at") and (now - entry["last_finished_at"]) < _LIVE_TEST_COOLDOWN_S:
                return
            entry["checking"] = True

        shadow_parent = _shadow_parent_dir(task_dir)

        # If attaching mid-run after edits already exist, fetch the clean unpatched baseline once per task_id.
        template_proj = SWE26_CACHE_DIR / "tasks" / task_id / "project"
        baseline_val = _TASK_BASELINE_CACHE.get(task_id)
        if baseline_val is None and modified and template_proj.is_dir():
            _, b_counts, _ = _run_hidden_suite(template_proj, post_dir, spec, set(), shadow_parent)
            if b_counts:
                baseline_val = (b_counts["passed"], b_counts["total"])
                _TASK_BASELINE_CACHE[task_id] = baseline_val

        status, counts, err = _run_hidden_suite(proj, post_dir, spec, modified, shadow_parent)
        done_at = time.time()
        if counts and not modified and task_id not in _TASK_BASELINE_CACHE:
            baseline_val = (counts["passed"], counts["total"])
            _TASK_BASELINE_CACHE[task_id] = baseline_val

        with _LIVE_TEST_LOCK:
            entry = _LIVE_TEST_CACHE.get(key)
            if entry is None:
                return
            entry["last_fp"] = fp
            entry["last_finished_at"] = done_at
            entry["last_scan_at"] = done_at
            entry["checking"] = False
            entry["edits"] = len(modified)
            if baseline_val is not None:
                entry["baseline"] = baseline_val[0]
                if entry.get("total") is None:
                    entry["total"] = baseline_val[1]
            if counts:
                p, tot = counts["passed"], counts["total"]
                entry["passed"] = p
                entry["total"] = tot
                entry["status"] = status
                entry["error"] = None
                if entry.get("baseline") is None:
                    entry["baseline"] = p
                prev_best = entry.get("best")
                entry["best"] = p if prev_best is None else max(prev_best, p)
                hist = entry.setdefault("history", [])
                if not hist and entry["baseline"] is not None and entry["baseline"] != p:
                    hist.append({"passed": entry["baseline"], "total": tot})
                if not hist or hist[-1]["passed"] != p or hist[-1]["total"] != tot:
                    hist.append({"passed": p, "total": tot})
                    if len(hist) > 24:
                        del hist[:-24]
            else:
                entry["status"] = status
                entry["error"] = err
                if status == "error":
                    entry["passed"] = None
    finally:
        with _LIVE_TEST_LOCK:
            if entry := _LIVE_TEST_CACHE.get(key):
                entry["in_flight"] = False
                entry["checking"] = False
        _LIVE_TEST_RUN_LOCK.release()


def _probe_live_subtests(task_dir: pathlib.Path, task_id: str, tools: int) -> dict | None:
    """Return cached live hidden-test counts for an active swe26 worker and trigger a background shadow check if needed."""
    proj = task_dir / "proj"
    if not proj.is_dir() or (task_dir / "check.txt").exists():
        return None
    spec = _swe26_task_spec(task_id)
    if not spec:
        return None
    post_dir = SWE26_CACHE_DIR / "tasks" / task_id / "check" / "tests_post"
    test_files = list(spec.get("test_files") or [])
    if not test_files or not post_dir.is_dir() or not all((post_dir / rel).is_file() for rel in test_files):
        return None

    now = time.time()
    key = str(task_dir)
    should_spawn = False
    with _LIVE_TEST_LOCK:
        # Evict finished or stale entries so the cache stays bounded
        if len(_LIVE_TEST_CACHE) > 24:
            for k in list(_LIVE_TEST_CACHE):
                if k != key and not _LIVE_TEST_CACHE[k].get("in_flight"):
                    if (now - _LIVE_TEST_CACHE[k].get("last_seen_at", 0.0)) > 3600:
                        _LIVE_TEST_CACHE.pop(k, None)
        entry = _LIVE_TEST_CACHE.get(key)
        if entry is None:
            base = _TASK_BASELINE_CACHE.get(task_id)
            entry = {
                "passed": None,
                "total": base[1] if base else None,
                "baseline": base[0] if base else None,
                "best": None,
                "status": "checking",
                "checking": True,
                "edits": 0,
                "history": [],
                "error": None,
                "last_fp": None,
                "last_scan_at": 0.0,
                "last_scan_tools": -1,
                "last_finished_at": 0.0,
                "last_seen_at": now,
                "in_flight": False,
            }
            _LIVE_TEST_CACHE[key] = entry
            should_spawn = True
        else:
            entry["last_seen_at"] = now
            if not entry.get("in_flight"):
                since_scan = now - (entry.get("last_scan_at") or 0.0)
                if entry.get("last_finished_at") == 0.0:
                    should_spawn = since_scan >= 1.0
                elif since_scan >= _LIVE_TEST_SCAN_INTERVAL_S and (
                    tools != entry.get("last_scan_tools") or since_scan >= _LIVE_TEST_IDLE_RESCAN_S
                ):
                    should_spawn = True
        if should_spawn:
            entry["in_flight"] = True
        snap = _snapshot_live_test_entry(entry, now)

    if should_spawn:
        threading.Thread(
            target=_run_live_subtest_probe,
            args=(key, task_dir, task_id, spec, post_dir, tools),
            daemon=True,
        ).start()
    return snap


def _row_test_counts(row: dict, rec: dict | None = None) -> dict | None:
    """Read pass/total subtest counts from check.txt beside a failed result row."""
    chk = next((d / "check.txt" for d in _row_dirs(row, rec) if (d / "check.txt").is_file()), None)
    if chk is None:
        return None
    try:
        st = chk.stat()
    except OSError:
        return None
    key = (str(chk), st.st_mtime_ns, st.st_size)
    if key in _CHECK_COUNTS_CACHE:
        return _CHECK_COUNTS_CACHE[key]
    try:
        counts = _parse_check_counts(chk.read_text(encoding="utf-8", errors="replace"))
    except OSError:
        counts = None
    _CHECK_COUNTS_CACHE[key] = counts
    return counts


def _exam_records() -> list[dict]:
    return [r for r in runs.load_all() if r["kind"] == "exam" and r["results"]]


def _exam_tier(model: str, engine: str | None = None) -> str:
    """Whose model it is. The teacher may appear in a local student's adapter suffix, so only the start counts.

    A cost above zero proves nothing: local runs can carry a placeholder price.
    """
    family = model.lower().rsplit("/", 1)[-1].split("-", 1)[0]
    if family in ("claude", "gpt", "gemini", "fable", "astra", "neon"):
        return "FRONTIER"
    hosted = bool(engine) and not engine.lower().startswith(("basalt", "llama.cpp"))
    return "OPEN" if hosted or "/" in model or family in ("kimi", "deepseek") else "LOCAL"


def _exams_sig() -> str:
    """Changes when any exam result does. It costs a few file stats, so the page can ask on every refresh."""
    records = _exam_records()
    files = {*_swe26_results_paths(), SWE26_FLAVORS_PATH, VAL_RESULTS_PATH, VAL_MANIFEST_PATH, SWE26_MANIFEST_PATH, *(p for r in records for p in runs.result_files(r))}
    seen = [[r[k] for k in ("id", "status", "exam", "name", "model", "tasks")] for r in records]
    for path in sorted(map(str, files)):
        try:
            st = os.stat(path)
            seen.append([path, st.st_mtime_ns, st.st_size])
        except OSError:
            pass
    return hashlib.sha256(json.dumps(seen).encode()).hexdigest()[:12]


def _flavor(model: str, flavors: dict) -> str:
    """The name flavors.json gives a model. Its keys are model names or patterns such as "muse-*", and the first match wins."""
    return next((str(name) for pattern, name in flavors.items() if fnmatch.fnmatchcase(model, pattern)), "")


_EXAMS_CACHE: dict = {"sig": None, "suites": []}
_EXAM_ROW_FIELDS = ("passed", "timed_out", "score", "of", "pass_to_pass", "fail_to_pass", "secs", "turns", "tools", "out_tokens",
                    "cost_usd", "list_price_usd", "tool_mix")
_EXAM_SETTINGS = ("thinking", "context", "time_limit_s", "extra_prompt")


def _read_exams() -> dict:
    """Every exam with results: its tasks, and what each run did on each of them. Partial runs are included."""
    sig = _exams_sig()
    if _EXAMS_CACHE["sig"] == sig:
        return dict(_EXAMS_CACHE)
    val = _read_state(VAL_MANIFEST_PATH)
    flavors = _read_state(SWE26_FLAVORS_PATH)
    meta = {**_load_manifest_tasks(), **(_read_state(SWE26_MANIFEST_PATH).get("tasks") or {}), **(val.get("tasks") or {})}
    # These two have a fixed task list. Any other exam covers whatever its records name.
    exams = {"swe26": (list(SWE26_CORE_TASKS), [(r, None) for r in _read_swe26_rows()]),
             "swe26-val": (list(val.get("task_ids") or []), [(r, None) for r in runs.read_jsonl(str(VAL_RESULTS_PATH))])}
    fixed = {name for name, (tasks, _) in exams.items() if tasks}
    for rec in reversed(_exam_records()):  # oldest first, so a newer result wins
        name = rec["exam"] or "other"
        tasks, rows = exams.setdefault(name, ([], []))
        mine = runs.read_rows(rec)
        if name not in fixed:
            tasks += [t for t in (rec["tasks"] or [r["task"] for r in mine]) if t not in tasks]
        rows += [(r, rec) for r in mine]
    suites = []
    for name, (tasks, rows) in exams.items():
        found: dict[tuple[str, str], dict] = {}
        for row, rec in rows:
            if row["task"] not in tasks or row.get("passed") is None:
                continue
            key = tuple(str(row.get(k) or (rec or {}).get(k2) or "") for k, k2 in (("model", "model"), ("run", "name")))
            run = found.setdefault(key, {"model": key[0], "run": key[1], "tier": "LOCAL", "record": None, "live": False,
                                         "ended": None, "settings": {}, "engine": None, "tasks": {}})
            if rec:
                run.update(record=rec["id"], live=rec["status"] == "running", engine=rec["engine"] if rec["engine"]["name"] else None)
                run["ended"] = rec["ended"]
            for k in _EXAM_SETTINGS:
                value = row.get(k) if row.get(k) is not None else (rec or {}).get("settings", {}).get(k)
                if value is not None:
                    run["settings"][k] = value
            detail = {k: row[k] for k in _EXAM_ROW_FIELDS if row.get(k) is not None}
            if _row_trace(row, rec):
                detail["has_trace"] = True
            if not detail.get("passed"):
                counts = _row_test_counts(row, rec)
                if counts:
                    detail["tests"] = counts
            run["tasks"][row["task"]] = detail
        for run in found.values():
            run["tier"] = _exam_tier(run["model"], (run["engine"] or {}).get("name"))
            run["flavor"] = _flavor(run["model"], flavors)
        if found:
            suites.append({"id": name, "tasks": [{"id": t, **{k: (meta.get(t) or {}).get(k) for k in ("repo", "pr", "lang")},
                                                  "title": (meta.get(t) or {}).get("pr_title") or (meta.get(t) or {}).get("title")} for t in tasks],
                           "runs": list(found.values())})
    _EXAMS_CACHE.update(sig=sig, suites=suites)
    return dict(_EXAMS_CACHE)


def _train_section() -> dict:
    tm = dict(_read_train_state())
    tm["lesson_filmstrip"] = _lesson_filmstrip(tm.get("current_lesson"), tm.get("dataset") or "")
    return tm


def _read_state_payload(wait: bool = False) -> dict:
    """Build /api/state. Each part fails on its own, so one bad row or a dead provider can't blank the page."""
    errors: dict[str, str] = {}
    colab, runpod = _providers_state(wait)
    with PROCS_LOCK:
        managed = {
            k: {"running": v["proc"].poll() is None, "pid": v["proc"].pid, "started_at": v["started_at"],
                "exit": v["proc"].poll(), "endpoint": v.get("endpoint")}
            for k, v in PROCS.items()
        }
    readers = {
        "missing": _missing_tools, "rig": _read_local_rig, "compute": _compute_state, "harvest": _read_harvest_state,
        "collect": _read_collect_state, "curate": _read_curate_state, "patch": _read_adapters_state,
        "exam": lambda: _read_swe26_state(errors), "runs": _read_runs_state,
    }
    out = {"ts": time.time(), "colab": colab, "runpod": runpod, "managed": managed}
    for name, read in readers.items():
        out[name] = _section(errors, name, read, EMPTY_SECTIONS[name])
    out["train"] = _section(errors, "train", _train_section, {**_new_train_metrics(), "lesson_filmstrip": None})
    out["errors"] = errors
    return out


def _read_harvest_state() -> dict:
    by_lang: dict[str, int] = {"java": 0, "python": 0, "go": 0, "rust": 0}
    by_repo: dict[str, int] = {}
    recent: list[dict] = []
    total = 0
    excluded_cnt = 0
    if MANIFEST_PATH.exists():
        try:
            m = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
            excluded_cnt = len(m.get("excluded_eval_prs") or [])
            tasks = m.get("tasks") or {}
            total = len(tasks)
            items = []
            for tid, s in tasks.items():
                lg = s.get("lang", "?")
                by_lang[lg] = by_lang.get(lg, 0) + 1
                rp = s.get("repo", "?")
                by_repo[rp] = by_repo.get(rp, 0) + 1
                items.append({
                    "id": tid,
                    "lang": lg,
                    "repo": rp,
                    "pr": s.get("pr"),
                    "pr_url": s.get("pr_url"),
                    "merged_at": (s.get("merged_at") or "")[:10],
                    "files": len(s.get("src_files") or []),
                    "lines": s.get("src_changed_lines") or 0,
                    "issue": s.get("issue_number"),
                    "title": s.get("title") or "",
                })
            # Sort newest merged first
            items.sort(key=lambda x: (x["merged_at"], x["lines"]), reverse=True)
            recent = items
        except Exception:
            pass
    active_procs = _script_running("swe26-train/harvest.py")
    return {
        "total": total,
        "by_lang": by_lang,
        "by_repo": sorted(by_repo.items(), key=lambda kv: -kv[1]),
        "excluded_eval_prs": excluded_cnt,
        "active": len(active_procs) > 0,
        "procs": active_procs,
        "tasks": recent,
    }


def _load_manifest_tasks() -> dict:
    if MANIFEST_PATH.exists():
        try:
            return json.loads(MANIFEST_PATH.read_text(encoding="utf-8")).get("tasks") or {}
        except Exception:
            pass
    return {}


def _tool_to_phase(tool_name: str) -> str:
    t = (tool_name or "").lower()
    if t in ("read",):
        return "Reading code"
    if t in ("grep", "glob", "find"):
        return "Searching codebase"
    if t in ("edit", "write"):
        return "Editing files"
    if t in ("bash",):
        return "Running a command"
    if t in ("todo",):
        return "Planning steps"
    return f"Using {tool_name}" if tool_name else "Waiting for teacher"


def _teacher_id(msg: dict) -> str:
    """Use the assistant's own identity, never tool payloads or a student model."""
    model = msg.get("model")
    if msg.get("role") != "assistant" or not isinstance(model, str) or not model.strip():
        return ""
    model = model.strip()
    provider = msg.get("provider")
    if isinstance(provider, str) and provider and not model.startswith(provider + "/"):
        return f"{provider}/{model}"
    return model


_LOCAL_LLM_PROBE_CACHE: dict[tuple[str, str], tuple[float, dict | None]] = {}
_CLOUD_PROXY_CACHE: dict[str, tuple[float, bool]] = {}
_MODELS_YML_URL_CACHE: dict[str, tuple[int, str]] = {}


def _worker_base_url(task_dir: pathlib.Path) -> str:
    """Extract baseUrl from an active omp worker's models.yml (cached by mtime)."""
    myml = task_dir / "state" / "home" / ".omp" / "agent" / "models.yml"
    try:
        st = myml.stat()
    except OSError:
        return ""
    key = str(myml)
    cached = _MODELS_YML_URL_CACHE.get(key)
    if cached and cached[0] == st.st_mtime_ns:
        return cached[1]
    url = ""
    try:
        for ln in myml.read_text(encoding="utf-8", errors="replace").splitlines():
            m = re.match(r"^\s*baseUrl\s*:\s*['\"]?([^'\"\s#]+)['\"]?", ln)
            if m:
                url = m.group(1).strip()
                break
    except OSError:
        pass
    _MODELS_YML_URL_CACHE[key] = (st.st_mtime_ns, url)
    return url


def _probe_local_llm_speed(task_dir: pathlib.Path, worker_model: str = "") -> dict | None:
    """Best-effort short-timeout probe of a local Basalt server's /metrics and /status."""
    base_url = _worker_base_url(task_dir)
    if not base_url:
        return None
    parsed = urllib.parse.urlparse(base_url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme not in ("http", "https") or host not in ("127.0.0.1", "localhost", "::1"):
        return None
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    origin = f"{parsed.scheme}://{host}:{port}"
    known = _CLOUD_PROXY_CACHE.get(origin)
    if not known or time.time() > known[0]:
        known = _CLOUD_PROXY_CACHE[origin] = (time.time() + 60, runs.cloud_provider(base_url) is not None)
    if known[1]:
        return None  # a cloud provider behind a local proxy has no speed to report, and the proxy logs every stray request
    expected_model = worker_model.split("/", 1)[1] if "/" in worker_model else worker_model
    cache_key = (origin, expected_model.lower())
    now = time.time()
    cached = _LOCAL_LLM_PROBE_CACHE.get(cache_key)
    if cached and now < cached[0]:
        return dict(cached[1]) if cached[1] is not None else None

    def _get_json(path: str) -> dict | None:
        conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
        conn = conn_cls(host, port, timeout=0.4)
        try:
            conn.request("GET", path, headers={"Accept": "application/json"})
            resp = conn.getresponse()
            if resp.status != 200:
                return None
            raw = resp.read(262144)
            obj = json.loads(raw.decode("utf-8", errors="replace"))
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None
        finally:
            conn.close()

    metrics = _get_json("/metrics")
    status = _get_json("/status")
    if not metrics and not status:
        _LOCAL_LLM_PROBE_CACHE[cache_key] = (now + 5.0, None)
        return None

    srv_model = ""
    if isinstance(metrics, dict) and isinstance(metrics.get("engine"), dict):
        srv_model = str(metrics["engine"].get("model") or "")
    if not srv_model and isinstance(status, dict):
        srv_model = str(status.get("model") or "")
    if expected_model and srv_model and expected_model.lower() != srv_model.lower():
        _LOCAL_LLM_PROBE_CACHE[cache_key] = (now + 2.0, None)
        return None

    live_tok_s: float | None = None
    mean_tok_s: float | None = None
    last_tok_s: float | None = None
    prefill_tok_s: float | None = None
    srv_phase = ""

    if isinstance(status, dict):
        for k in ("tokens_per_s", "tok_s"):
            v = status.get(k)
            if isinstance(v, (int, float)) and v > 0:
                live_tok_s = float(v)
                break
        vm = status.get("tokens_per_s_mean")
        if isinstance(vm, (int, float)) and vm > 0:
            mean_tok_s = float(vm)
        if status.get("phase"):
            srv_phase = str(status["phase"])

    if isinstance(metrics, dict):
        lv = metrics.get("live") if isinstance(metrics.get("live"), dict) else {}
        if live_tok_s is None and isinstance(lv.get("tok_s"), (int, float)) and lv["tok_s"] > 0:
            live_tok_s = float(lv["tok_s"])
        if isinstance(lv.get("prefill_tok_s_mean"), (int, float)) and lv["prefill_tok_s_mean"] > 0:
            prefill_tok_s = float(lv["prefill_tok_s_mean"])
        if not srv_phase and lv.get("phase"):
            srv_phase = str(lv["phase"])
        reqs = metrics.get("requests") if isinstance(metrics.get("requests"), list) else []
        tot_out = 0.0
        tot_dec_s = 0.0
        for r in reqs:
            if not isinstance(r, dict):
                continue
            dt = r.get("decode_tok_s")
            ot = r.get("output_tokens")
            if isinstance(dt, (int, float)) and dt > 0:
                if last_tok_s is None:
                    last_tok_s = float(dt)
                if isinstance(ot, (int, float)) and ot > 0:
                    tot_out += float(ot)
                    tot_dec_s += float(ot) / float(dt)
        if mean_tok_s is None and tot_out > 0 and tot_dec_s > 0:
            mean_tok_s = tot_out / tot_dec_s

    if live_tok_s is None and mean_tok_s is None and last_tok_s is None:
        _LOCAL_LLM_PROBE_CACHE[cache_key] = (now + 2.0, None)
        return None

    chosen = live_tok_s if live_tok_s is not None else (mean_tok_s if mean_tok_s is not None else last_tok_s)
    res = {
        "decode_tok_s": round(chosen, 1) if chosen is not None else None,
        "decode_live": live_tok_s is not None,
        "decode_mean_tok_s": round(mean_tok_s, 1) if mean_tok_s is not None else None,
        "decode_last_tok_s": round(last_tok_s, 1) if last_tok_s is not None else None,
        "prefill_tok_s": round(prefill_tok_s, 0) if prefill_tok_s is not None else None,
        "server_phase": srv_phase or None,
    }
    _LOCAL_LLM_PROBE_CACHE[cache_key] = (now + 1.5, res)
    return dict(res)


def _scan_active_workers(manifest_tasks: dict | None = None, state_root: pathlib.Path | None = None) -> list[dict]:
    """Scan a state root (swe26-train or swe26-val) for live actively-running omp task containers."""
    workers = []
    root = state_root if state_root is not None else TRAIN_STATE_ROOT
    if not root.exists():
        return workers
    mtasks = manifest_tasks if manifest_tasks is not None else _load_manifest_tasks()
    now = time.time()
    # Find task dirs whose stdout.jsonl was modified recently and lacks check.txt
    for run_dir in sorted(root.iterdir(), key=lambda p: p.stat().st_mtime if p.is_dir() else 0, reverse=True):
        if not run_dir.is_dir():
            continue
        for tdir in sorted(run_dir.iterdir()):
            if not tdir.is_dir():
                continue
            j = tdir / "stdout.jsonl"
            chk = tdir / "check.txt"
            if not j.exists() or chk.exists():
                continue
            st = j.stat()
            if (now - st.st_mtime) > 900:
                continue
            model = effort = ""
            phase = "Waiting for teacher"
            open_tools = {}
            turns = 0
            tools = 0
            out_tok = 0
            cost = 0.0
            last_think = ""
            last_tool = ""
            last_tool_args = ""
            try:
                stream = j.open(encoding="utf-8", errors="replace")
            except OSError:
                continue
            with stream:
                for ln in stream:
                    if not ln.strip():
                        continue
                    try:
                        ev = json.loads(ln)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(ev, dict):
                        continue
                    tp = ev.get("type", "")
                    if tp in ("message_start", "message_end", "turn_end"):
                        msg = ev.get("message")
                        if not isinstance(msg, dict):
                            continue
                        teacher = _teacher_id(msg)
                        if teacher:
                            model = teacher
                            controls = msg.get("requestControls")
                            level = controls.get("effort") if isinstance(controls, dict) else None
                            next_effort = level.get("topLevel") if isinstance(level, dict) else level
                            if isinstance(next_effort, str) and next_effort:
                                effort = next_effort
                            if tp == "message_start":
                                phase = "Generating response"
                    if tp == "turn_end":
                        turns += 1
                        phase = "Turn complete"
                        u = msg.get("usage")
                        if isinstance(u, dict):
                            try:
                                out_tok += int(u.get("output") or 0)
                                c = u.get("cost")
                                if isinstance(c, dict):
                                    cost += float(c.get("total") or 0)
                            except (TypeError, ValueError, OverflowError):
                                pass
                        for b in (msg.get("content") or []):
                            if isinstance(b, dict) and b.get("type") == "thinking":
                                th = (b.get("thinking") or "").strip()
                                if th:
                                    last_think = th[-260:]
                    elif tp == "message_update":
                        ae = ev.get("assistantMessageEvent")
                        if not isinstance(ae, dict):
                            continue
                        if ae.get("type") == "text_delta":
                            phase = "Writing response"
                        if ae.get("type") == "thinking_delta":
                            phase = "Thinking"
                            d = ae.get("delta") or ""
                            if d:
                                last_think = (last_think + d)[-260:]
                    elif tp == "tool_execution_start":
                        tools += 1
                        last_tool = ev.get("toolName") or ev.get("name") or ""
                        last_tool_args = str(ev.get("args") or "")[:120]
                        open_tools[ev.get("toolCallId")] = last_tool
                    elif tp == "tool_execution_end":
                        open_tools.pop(ev.get("toolCallId"), None)
                        phase = "Tool finished"
                    elif tp == "turn_start":
                        phase = "Waiting for teacher"
                    elif tp == "agent_end":
                        phase = "Agent finished"
            if not isinstance(effort, str):
                effort = ""
            parts = tdir.name.split("_")
            lang = parts[1] if len(parts) > 2 else "?"
            elapsed = max(0, int(now - tdir.stat().st_ctime))
            eff_tok_s = round(out_tok / elapsed, 1) if (out_tok > 0 and elapsed > 0) else None
            probe = _probe_local_llm_speed(tdir, model) if state_root is not None else None  # exams only
            live_tests = _probe_live_subtests(tdir, tdir.name, tools) if state_root is not None else None
            spec = mtasks.get(tdir.name) or {}
            repo_full = spec.get("repo") or ""
            repo_short = repo_full.split("/")[-1] if "/" in repo_full else repo_full
            workers.append({
                "task": tdir.name,
                "run": run_dir.name,
                "lang": spec.get("lang") or lang,
                "repo": repo_short,
                "pr": spec.get("pr"),
                "title": (spec.get("title") or tdir.name)[:100],
                "model": model,
                "effort": effort,
                "phase": _tool_to_phase(next(reversed(open_tools.values()))) if open_tools else phase,
                "turns": turns,
                "tools": tools,
                "out_tokens": out_tok,
                "eff_tok_s": eff_tok_s,
                "decode_tok_s": probe.get("decode_tok_s") if probe else None,
                "decode_live": bool(probe.get("decode_live")) if probe else False,
                "decode_mean_tok_s": probe.get("decode_mean_tok_s") if probe else None,
                "decode_last_tok_s": probe.get("decode_last_tok_s") if probe else None,
                "prefill_tok_s": probe.get("prefill_tok_s") if probe else None,
                "server_phase": probe.get("server_phase") if probe else None,
                "live_tests": live_tests,
                "cost_usd": round(cost, 4),
                "bytes": st.st_size,
                "age_s": int(now - st.st_mtime),
                "elapsed_s": elapsed,
                "last_tool": last_tool,
                "last_tool_args": last_tool_args,
                "last_think": last_think,
                "stdout_path": str(j),
            })
    workers.sort(key=lambda w: w["age_s"])
    return workers


def _read_collect_state() -> dict:
    mtasks = _load_manifest_tasks()
    rows = []
    if TRAIN_RESULTS_PATH.exists():
        for ln in TRAIN_RESULTS_PATH.read_text(encoding="utf-8", errors="replace").splitlines():
            if not ln.strip():
                continue
            try:
                r = json.loads(ln)
                spec = mtasks.get(r.get("task", "")) or {}
                repo_full = spec.get("repo") or ""
                r["repo"] = repo_full.split("/")[-1] if "/" in repo_full else repo_full
                r["pr"] = spec.get("pr")
                r["title"] = (spec.get("title") or r.get("task") or "")[:96]
                rows.append(r)
            except Exception:
                pass

    passed = [r for r in rows if r.get("passed")]
    total_cost = sum(float(r.get("cost_usd") or 0.0) for r in rows)
    total_out = sum(int(r.get("out_tokens") or 0) for r in rows)
    total_think_ch = sum(int(r.get("think_chars") or 0) for r in rows)
    by_lang: dict[str, dict] = {}
    for r in rows:
        lg = r.get("lang", "?")
        d = by_lang.setdefault(lg, {"total": 0, "passed": 0, "cost": 0.0, "out_tokens": 0})
        d["total"] += 1
        if r.get("passed"):
            d["passed"] += 1
        d["cost"] = round(d["cost"] + float(r.get("cost_usd") or 0.0), 4)
        d["out_tokens"] += int(r.get("out_tokens") or 0)

    # Latest proxy stats
    proxy_stats = {"file": None, "ok_200": 0, "retries": 0, "finals": 0}
    plogs = sorted(TRAIN_STATE_ROOT.glob("proxy-*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
    if plogs:
        pl = plogs[0]
        txt = pl.read_text(encoding="utf-8", errors="replace")
        proxy_stats = {
            "file": pl.name,
            "ok_200": txt.count("OK 200 POST"),
            "retries": txt.count("RETRY_"),
            "finals": txt.count("FINAL_"),
        }

    active_workers = _scan_active_workers(mtasks)
    collectors = _script_running(str(TRAIN_DIR / "collect.py"))
    train_sh_procs = _script_running("run_train.sh")
    if train_sh_procs:
        # Exams run their tasks with this script too: the validation, and any exam with a record. That is no recording.
        live = {r["process"]["pid"]: r for r in runs.load_all() if r["status"] == "running" and r["process"]}
        live |= {p["pid"]: {"id": "validation", "kind": "exam", "process": runs.process_identity(p["pid"])} for p in _script_running("run_swe26_val.py")}
        exams = {r["id"] for r in live.values() if r["kind"] == "exam"}
        train_sh_procs = [p for p in train_sh_procs if _local_gpu_process(p["pid"], live).get("run_id") not in exams]
    active_procs = collectors + train_sh_procs
    for worker in active_workers:
        if worker["model"]:
            continue
        # The runner names directories <sanitized label>_<run>. Never borrow a sibling's model.
        matches = {p["model"] for p in collectors if p.get("model") and p.get("label") and p.get("run")
                   and worker["run"] == re.sub(r"[/: ]", "-", p["label"]) + "_" + p["run"]}
        if len(matches) == 1:
            worker["requested_model"] = matches.pop()
    return {
        "total_runs": len(rows),
        "passed_runs": len(passed),
        "pass_rate": round(100.0 * len(passed) / max(1, len(rows)), 1),
        "total_cost_usd": round(total_cost, 3),
        "avg_cost_usd": round(total_cost / max(1, len(rows)), 3),
        "total_out_tokens": total_out,
        "total_think_chars": total_think_ch,
        "by_lang": by_lang,
        "proxy": proxy_stats,
        "active": len(active_procs) > 0 or len(active_workers) > 0,
        "procs": active_procs[:6],
        "requested_models": sorted({p["model"] for p in collectors if p.get("model")}),
        "active_workers": active_workers,
        "recent_results": list(reversed(rows[-60:])),
    }


def _eval_overlap(items: list[dict]) -> dict:
    """Compare packed lessons with the swe26 exam manifest by repository and PR number.

    This is an exact identity check. It does not detect similar code, cover another
    benchmark, or vouch for a dataset packed elsewhere.
    """
    try:
        tasks = json.loads((SWE26_DIR / "manifest.json").read_text(encoding="utf-8")).get("tasks") or {}
    except Exception:
        return {"status": "unchecked", "reason": "The swe26 manifest could not be read, so packed lessons were not compared with exam PRs."}
    exam: set[tuple[str, int]] = set()
    for spec in (tasks.values() if isinstance(tasks, dict) else tasks):
        try:
            exam.add((str(spec["repo"]).strip().lower(), int(spec["pr"])))
        except Exception:
            continue
    if not exam:
        return {"status": "unchecked", "reason": "The swe26 manifest lists no repository and PR pairs to compare against."}
    pairs: dict[tuple[str, int], str] = {}
    unidentified = 0
    for it in items:
        try:
            repo = str(it["repo"]).strip().lower()
            key = (repo, int(it["pr"]))
        except Exception:
            unidentified += 1
            continue
        if not repo or repo == "none":
            unidentified += 1
            continue
        pairs.setdefault(key, it.get("id", ""))
    matches = [{"repo": repo, "pr": pr, "id": lesson} for (repo, pr), lesson in sorted(pairs.items()) if (repo, pr) in exam]
    return {"status": "checked", "suite": "swe26", "checked": len(pairs), "exam_prs": len(exam),
            "unidentified": unidentified, "matches": matches}


def _read_curate_state() -> dict:
    sft_exists = SFT_JSONL_PATH.exists()
    exported_cnt = 0
    by_lang: dict[str, int] = {}
    tok_bins = {"<16K": 0, "16-32K": 0, "32-48K": 0, "48K+": 0}
    total_think_tok = 0
    total_tokens = 0
    items = []
    if sft_exists:
        for ln in SFT_JSONL_PATH.read_text(encoding="utf-8", errors="replace").splitlines():
            if not ln.strip():
                continue
            try:
                rec = json.loads(ln)
                rec["id"]
            except (ValueError, KeyError, TypeError):
                continue
            exported_cnt += 1
            lg = rec.get("lang", "?")
            by_lang[lg] = by_lang.get(lg, 0) + 1
            st = rec.get("stats") or {}
            tk = int(st.get("approx_tokens") or 0)
            total_tokens += tk
            total_think_tok += int(st.get("think_chars") or 0) // 4
            if tk < 16384:
                tok_bins["<16K"] += 1
            elif tk < 32768:
                tok_bins["16-32K"] += 1
            elif tk < 49152:
                tok_bins["32-48K"] += 1
            else:
                tok_bins["48K+"] += 1
            items.append({
                "id": rec["id"],
                "lang": lg,
                "repo": rec.get("repo"),
                "pr": rec.get("pr"),
                "turns": st.get("num_assistant_turns", 0),
                "tools": st.get("num_tool_calls", 0),
                "approx_tokens": tk,
                "think_tokens": int(st.get("think_chars") or 0) // 4,
            })
    overlap = _eval_overlap(items)
    return {
        "sft_path": str(SFT_JSONL_PATH),
        "sft_exists": sft_exists,
        "sft_size_mb": round(SFT_JSONL_PATH.stat().st_size / 1e6, 2) if sft_exists else 0.0,
        "exported_count": exported_cnt,
        "by_lang": by_lang,
        "tok_bins": tok_bins,
        "total_tokens": total_tokens,
        "total_think_tokens": total_think_tok,
        "items": items,
        "eval_overlap": overlap,
        "eval_lock_ok": overlap["status"] == "checked" and not overlap["matches"],
    }


def _read_adapters_state() -> dict:
    adapters = []
    for base in (ADAPTERS_DIR, TRAIN_DIR / "out"):
        if not base.exists():
            continue
        for f in sorted(base.rglob("adapter_bf16.safetensors")):
            adapters.append({
                "name": f.parent.name,
                "path": str(f),
                "size_mb": round(f.stat().st_size / 1e6, 1),
                "mtime": int(f.stat().st_mtime),
            })
    return {
        "adapters": adapters,
        "architecture": {
            "total_layers": 40,
            "gdn_layers": 30,
            "full_attn_layers": 10,
            "shared_expert_layers": 40,
            "lora_pairs": 250,
            "lora_tensors": 500,
            "ple_layer": 1,
            "ple_params_b": 20.5,
            "rank": 32,
            "alpha": 32,
        },
    }


def _read_swe26_state(errors: dict | None = None) -> dict:
    errors = {} if errors is None else errors
    rows = _read_swe26_rows()
    if SWE26_BAD_ROWS:
        n = SWE26_BAD_ROWS
        errors["exam.rows"] = f"Skipped {n} result row{'s' if n > 1 else ''} with no readable model, run, and task"
    core_tasks = SWE26_CORE_TASKS
    by_run: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        by_run.setdefault((r["model"], r["run"]), []).append(r)

    aa_map = {
        "claude-fable-5-2-high": 65,
        "gpt-6.3-astra-high": 64,
        "gemini-4-neon-high": 62,
        "gemini-4-neon-xhigh": 62,
        "kimi-k3.1-pro-max": 47,
        "deepseek-v4.1-flash-1214-low": 41,
        "deepseek-v4.1-flash-1214-max-1h": 41,
        "deepseek-v4.1-flash-1214-high": 41,
        "deepseek-v4.1-flash-1214-medium": 41,
        "deepseek-v4.1-flash-1214-xhigh": 41,
        "qwen4-35b-mxfp8": 25,
        "qwen4-35b-vanilla-mxfp8": 25,
        "qwen4-35b-stock-pi070": 25,
    }
    board = []
    for (model, run), sub in by_run.items():
        # A retry replaces a case, not a missing test. Compare and charge
        # the same six observations, regardless of other tasks in the file.
        by_t = {r["task"]: r for r in sub if r["task"] in core_tasks}
        if len(by_t) != len(core_tasks) or any(r.get("passed") is None for r in by_t.values()):
            continue
        cases = by_t.values()
        solved = sum(bool(r["passed"]) for r in cases)
        tier = _exam_tier(model)
        out_tok_sum = sum(int(r["out_tokens"]) for r in cases) if all(r.get("out_tokens") is not None for r in cases) else None
        secs_sum = sum(int(r.get("secs") or 0) for r in cases)
        board.append({
            "model": model,
            "run": run,
            "tier": tier,
            "aa": aa_map.get(model),
            "solved": solved,
            "total": len(core_tasks),
            "turns": sum(int(r.get("turns") or 0) for r in cases),
            "tools": sum(int(r.get("tools") or 0) for r in cases),
            "out_tokens": out_tok_sum,
            "secs": secs_sum,
            "tok_s": round(out_tok_sum / secs_sum, 1) if (out_tok_sum is not None and secs_sum > 0) else None,
            "cost_usd": round(sum(float(r["cost_usd"]) for r in cases), 2) if all(r.get("cost_usd") is not None for r in cases) else None,
            "tasks": {t: bool(by_t[t]["passed"]) for t in core_tasks},
        })
    board.sort(key=lambda x: (-x["solved"], -(x["aa"] or 0), x["out_tokens"] if x["out_tokens"] is not None else math.inf))
    exams = _read_exams()
    return {
        "core_tasks": core_tasks,
        "leaderboard": board,
        "suites_sig": exams["sig"],
        "suites": [{"id": s["id"], "tasks": len(s["tasks"]), "runs": len(s["runs"])} for s in exams["suites"]],
        "live": _section(errors, "exam.live", lambda: _read_swe26_live_state(rows, core_tasks), None),
        "validation": _section(errors, "exam.validation", _read_validation_state, None),
        "sregym": _section(errors, "exam.sregym", _read_sregym_state, None),
    }


def _read_proc_cmdline(pid: int) -> list[str]:
    try:
        raw = pathlib.Path(f"/proc/{pid}/cmdline").read_bytes()
        parts = [p.decode("utf-8", errors="replace") for p in raw.split(b"\x00")]
        while parts and parts[-1] == "":
            parts.pop()
        return parts
    except OSError:
        return []


def _read_proc_env_var(pid: int, name: str) -> str:
    prefix = (name + "=").encode("utf-8")
    try:
        raw = pathlib.Path(f"/proc/{pid}/environ").read_bytes()
        for entry in raw.split(b"\x00"):
            if entry.startswith(prefix):
                return entry[len(prefix):].decode("utf-8", errors="replace").strip()
    except OSError:
        pass
    return ""


def _script_running(script: str) -> list[dict]:
    """The processes that run this script. A search or an editor only names the file, so it doesn't count."""
    return [p for p in _proc_running(script) if _parse_script_proc(p, script)]


def _parse_script_proc(proc: dict, script: str) -> tuple[int, list[str]] | None:
    """Return (script_index, argv) only for a process that runs this script (never a bash -c wrapper)."""
    pid = int(proc.get("pid") or 0)
    argv = _read_proc_cmdline(pid) if pid > 0 else []
    if not argv:
        try:
            argv = shlex.split(proc.get("cmd") or "")
        except Exception:
            argv = (proc.get("cmd") or "").split()
    if not argv:
        return None
    base0 = os.path.basename(argv[0])
    if argv[0] == script or argv[0].endswith("/" + script):
        return 0, argv
    if (base0 in ("bash", "sh", "dash", "zsh") or base0.startswith("python")) and len(argv) >= 2:
        # Skip shell wrappers like `bash -c '... swe26/run.sh ...'`
        i = 1
        while i < len(argv) and argv[i].startswith("-"):
            if argv[i] in ("-c", "-lc", "-ec", "-euo"):
                if "c" in argv[i]:
                    return None
                i += 2 if argv[i] == "-o" else 1
            elif argv[i] in ("-o", "-W", "-X"):
                i += 2
            else:
                if "c" in argv[i]:
                    return None
                i += 1
        if i < len(argv) and (argv[i] == script or argv[i].endswith("/" + script)):
            return i, argv
    return None


_SWE26_CHECK_CACHE: dict[str, tuple[int, int, int, int, dict]] = {}


def _read_swe26_task_fallback(task_dir: pathlib.Path) -> dict | None:
    """Read completed swe26 task outcome directly from check.txt + stdout.jsonl if JSONL was not flushed."""
    cpath = task_dir / "check.txt"
    try:
        cst = cpath.stat()
    except OSError:
        return None
    if cst.st_size <= 0:
        return None
    jpath = task_dir / "stdout.jsonl"
    try:
        jst = jpath.stat()
        jm, js = jst.st_mtime_ns, jst.st_size
    except OSError:
        jm, js = 0, 0
    key = str(task_dir)
    cached = _SWE26_CHECK_CACHE.get(key)
    if cached and cached[:4] == (cst.st_mtime_ns, cst.st_size, jm, js):
        return dict(cached[4])
    try:
        chk = cpath.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    p2p = "PASS  pass_to_pass" in chk
    f2p = "PASS  fail_to_pass" in chk
    has_marker = ("pass_to_pass" in chk) or ("fail_to_pass" in chk)
    m_score = re.search(r"SCORE\s+(\d+)/(\d+)", chk)
    if has_marker:
        passed = p2p and f2p
    elif m_score:
        passed = int(m_score.group(2)) > 0 and int(m_score.group(1)) >= int(m_score.group(2))
    else:
        return None
    turns = tools = out_tok = 0
    first_ts: float | None = None
    if js > 0:
        try:
            with jpath.open("r", encoding="utf-8", errors="replace") as fh:
                for ln in fh:
                    if first_ts is None and '"timestamp"' in ln:
                        try:
                            ev0 = json.loads(ln)
                            ts_s = ev0.get("timestamp")
                            if isinstance(ts_s, str):
                                first_ts = datetime.datetime.fromisoformat(ts_s.replace("Z", "+00:00")).timestamp()
                            elif isinstance(ts_s, (int, float)):
                                first_ts = float(ts_s) / (1000.0 if float(ts_s) > 1e12 else 1.0)
                        except Exception:
                            pass
                    if '"turn_end"' in ln:
                        turns += 1
                        try:
                            ev = json.loads(ln)
                            if ev.get("type") == "turn_end":
                                out_tok += int(((ev.get("message") or {}).get("usage") or {}).get("output") or 0)
                        except Exception:
                            pass
                    elif '"tool_execution_start"' in ln:
                        tools += 1
        except OSError:
            pass
    secs = None
    if first_ts is not None:
        end_t = (jm / 1e9) if jm else cst.st_mtime
        if end_t >= first_ts:
            secs = int(round(end_t - first_ts))
    rec = {
        "passed": passed,
        "turns": turns or None,
        "tools": tools or None,
        "out_tokens": out_tok or None,
        "secs": secs,
        "timed_out": False,
    }
    _SWE26_CHECK_CACHE[key] = (cst.st_mtime_ns, cst.st_size, jm, js, rec)
    return dict(rec)


def _resolve_swe26_run_dir(model: str, run: str, active_worker: dict | None, root: pathlib.Path = SWE26_STATE_ROOT) -> str:
    if active_worker and active_worker.get("run"):
        return str(active_worker["run"])
    if model and run:
        cand = f"{model}_{run}"
        if (root / cand).is_dir():
            return cand
    if run and root.is_dir():
        suffix = "_" + run
        matches = [d for d in root.iterdir() if d.is_dir() and d.name.endswith(suffix)]
        if matches:
            matches.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            return matches[0].name
    return f"{model}_{run}"


def _swe26_processes() -> list[tuple[dict, int, list[str]]]:
    """Running swe26/run.sh processes as (process, index of run.sh, argv), the one to show first."""
    found = [(p, *parsed) for p in _proc_running("swe26/run.sh") if (parsed := _parse_script_proc(p, "swe26/run.sh")) is not None]
    # Prefer the deepest matching child process (not a parent of another matching process), highest PID first
    parent_pids = {p.get("ppid") for p, _, _ in found}
    found.sort(key=lambda item: (item[0].get("pid") in parent_pids, -(item[0].get("pid") or 0)))
    return found


def _swe26_run_env(pid: int, name: str) -> str:
    """A path setting of a running exam. A relative one is relative to where the run was started."""
    value = _read_proc_env_var(pid, name)
    return str((_read_proc_cwd(pid) or HERE) / value) if value else ""


def _exam_roots() -> list[pathlib.Path]:
    """Folders with exam sessions: the default one, and wherever running and recorded runs keep theirs."""
    live = [_swe26_run_env(int(p["pid"]), "SWE26_OUT_ROOT") for p, _, _ in _swe26_processes()]
    recorded = [os.path.dirname(r["out_dir"]) for r in runs.load_all() if r["kind"] == "exam" and r["out_dir"]]
    return [pathlib.Path(p) for p in dict.fromkeys([str(SWE26_STATE_ROOT), *live, *recorded]) if p]


def _read_swe26_live_state(rows: list[dict], core_tasks: list[str]) -> dict | None:
    """Detect active or partial 6-bug swe26 final-exam runs from swe26/run.sh + SWE26_STATE_ROOT + results.jsonl."""
    swe_parsed = _swe26_processes()
    root, own_label = SWE26_STATE_ROOT, ""
    if swe_parsed:
        # A run can send its work and results elsewhere. Its own environment says where.
        pid = int(swe_parsed[0][0]["pid"])
        own_label = _read_proc_env_var(pid, "SWE26_MODEL_LABEL")
        root = pathlib.Path(_swe26_run_env(pid, "SWE26_OUT_ROOT") or root)
        own_results = _swe26_run_env(pid, "SWE26_RESULTS")
        if own_results and pathlib.Path(own_results) not in _swe26_results_paths():
            rows = [*rows, *runs.read_jsonl(own_results)]

    swe_meta: dict[str, dict] = {}
    if SWE26_MANIFEST_PATH.exists():
        try:
            sm = json.loads(SWE26_MANIFEST_PATH.read_text(encoding="utf-8"))
            for tid, spec in (sm.get("tasks") or {}).items():
                swe_meta[tid] = {
                    "repo": spec.get("repo") or "",
                    "pr": spec.get("pr"),
                    "lang": spec.get("lang") or "python",
                    "title": spec.get("pr_title") or spec.get("title") or tid,
                }
        except Exception:
            pass

    active_workers = _scan_active_workers(swe_meta, state_root=root)

    # Group swe26/results.jsonl rows by (model, run), latest entry per task wins
    by_run: dict[tuple[str, str], dict[str, dict]] = {}
    run_order: list[tuple[str, str]] = []
    for r in rows:
        key = (str(r.get("model") or ""), str(r.get("run") or ""))
        if not key[1]:
            continue
        if key not in by_run:
            by_run[key] = {}
            run_order.append(key)
        by_run[key][str(r.get("task") or "")] = r

    # Parse actual swe26/run.sh <model_arg> <run_name> [task1 ...]
    valid_tasks = set(core_tasks) | set(swe_meta.keys())
    proc_model = ""
    proc_run = ""
    proc_tasks: list[str] = []
    proc_etime = ""
    if swe_parsed:
        proc, ridx, toks = swe_parsed[0]
        proc_etime = proc.get("etime") or ""
        rest = toks[ridx + 1:]
        proc_model = own_label or (rest[0] if rest and rest[0] != "auto" else "")
        if len(rest) >= 2:
            proc_run = rest[1]
        if len(rest) >= 3:
            seen_t: set[str] = set()
            for t in rest[2:]:
                if t in valid_tasks and t not in seen_t:
                    proc_tasks.append(t)
                    seen_t.add(t)

    # Exams can run side by side in one folder. Show the activity of the run that is named here, not of its neighbor.
    if proc_run:
        active_workers = [w for w in active_workers if str(w.get("run") or "").endswith("_" + proc_run)]
    others = [toks[ridx + 2] for _, ridx, toks in swe_parsed if len(toks) > ridx + 2 and toks[ridx + 2] != proc_run]
    active_worker = active_workers[0] if active_workers else None
    is_active = bool(swe_parsed or active_worker)

    # Infer model/run if launched with `auto`
    active_model = proc_model
    active_run = proc_run
    if active_worker:
        wrun = active_worker.get("run") or ""
        if active_run and wrun.endswith("_" + active_run):
            active_model = active_model or wrun[: -(len(active_run) + 1)]
        elif "_" in wrun and not active_run:
            m_part, r_part = wrun.split("_", 1)
            active_model = active_model or m_part
            active_run = active_run or r_part
        if not active_model and active_worker.get("model"):
            wm = str(active_worker["model"])
            active_model = wm.split("/", 1)[1] if "/" in wm else wm
    if active_run and not active_model:
        for mk, rk in reversed(run_order):
            if rk == active_run and mk:
                active_model = mk
                break

    # Decide focus run: active run first, else a partial (< 6/6) latest run in results.jsonl
    focus_key: tuple[str, str] | None = None
    if is_active and (active_run or active_model):
        matched = next((k for k in reversed(run_order) if k[1] == active_run), None) if active_run else None
        focus_key = matched or (active_model, active_run)
    elif run_order:
        last_k = run_order[-1]
        done_core = sum(1 for t in core_tasks if t in by_run[last_k] and by_run[last_k][t].get("passed") is not None)
        if 0 < done_core < len(core_tasks):
            focus_key = last_k

    if not focus_key:
        return None

    focus_map = by_run.get(focus_key, {})
    task_order = list(proc_tasks) if proc_tasks else list(core_tasks)

    # Pick best completed 6/6 baseline:
    # 1) Most recent prior run of the exact same model
    # 2) Highest-scoring same-family baseline/vanilla/stock run
    # 3) Highest-scoring same-family run (e.g. best muse-glimmer 5/6)
    # 4) Highest-scoring local run, else highest-scoring run overall
    focus_model_l = (focus_key[0] or "").lower()
    family = focus_model_l.split("-", 1)[0]
    complete_keys = [
        k for k in run_order
        if k != focus_key and all(t in by_run[k] and by_run[k][t].get("passed") is not None for t in core_tasks)
    ]

    def _solved_cnt(k: tuple[str, str]) -> int:
        return sum(1 for t in core_tasks if by_run[k].get(t, {}).get("passed"))

    def _pick_best(cands: list[tuple[str, str]], prefer_recent: bool = False) -> tuple[str, str] | None:
        if not cands:
            return None
        if prefer_recent:
            return cands[-1]
        return max(enumerate(cands), key=lambda item: (_solved_cnt(item[1]), item[0]))[1]

    same_model = [k for k in complete_keys if focus_model_l and k[0].lower() == focus_model_l]
    same_family = [k for k in complete_keys if family and (k[0].lower() == family or k[0].lower().startswith(family + "-"))]
    same_family_base = [k for k in same_family if any(w in (k[0] + " " + k[1]).lower() for w in ("baseline", "vanilla", "stock"))]
    non_local = ("claude", "gpt", "gemini", "fable", "astra", "neon", "kimi", "deepseek")
    local_runs = [k for k in complete_keys if k[0].lower().split("-", 1)[0] not in non_local]
    base_key = (
        _pick_best(same_model, prefer_recent=True)
        or _pick_best(same_family_base)
        or _pick_best(same_family)
        or _pick_best(local_runs)
        or _pick_best(complete_keys)
    )
    base_map = by_run.get(base_key, {}) if base_key else {}

    active_tid = active_worker["task"] if active_worker else ""
    run_dir_name = _resolve_swe26_run_dir(focus_key[0], focus_key[1], active_worker, root)
    task_rows = []
    passed_cnt = 0
    failed_cnt = 0
    base_same_passed = 0
    for tid in task_order:
        rec = focus_map.get(tid)
        if (not rec or rec.get("passed") is None) and not (is_active and tid == active_tid):
            fb = _read_swe26_task_fallback(root / run_dir_name / tid)
            if fb is not None:
                rec = fb
        brec = base_map.get(tid)
        spec = swe_meta.get(tid) or {}
        repo_full = spec.get("repo") or ""
        repo_short = repo_full.split("/")[-1] if "/" in repo_full else repo_full
        if rec and rec.get("passed") is not None:
            st = "pass" if rec.get("passed") else "fail"
            if rec.get("passed"):
                passed_cnt += 1
            else:
                failed_cnt += 1
            if brec and brec.get("passed"):
                base_same_passed += 1
        elif is_active and tid == active_tid:
            st = "running"
        else:
            st = "queued"
        trace_path = root / run_dir_name / tid / "stdout.jsonl"
        t_secs = rec.get("secs") if rec else (active_worker["elapsed_s"] if st == "running" and active_worker else None)
        t_out = rec.get("out_tokens") if rec else (active_worker["out_tokens"] if st == "running" and active_worker else None)
        t_eff = round(float(t_out) / float(t_secs), 1) if (t_out and t_secs and float(t_secs) > 0) else None
        t_tests = None
        if st == "fail" and rec:
            t_tests = _row_test_counts({**rec, "task": tid, "workdir": str(root / run_dir_name / tid)})
        task_rows.append({
            "id": tid,
            "repo": repo_short,
            "pr": spec.get("pr"),
            "title": (spec.get("title") or tid)[:96],
            "status": st,
            "secs": t_secs,
            "turns": rec.get("turns") if rec else (active_worker["turns"] if st == "running" and active_worker else None),
            "tools": rec.get("tools") if rec else (active_worker["tools"] if st == "running" and active_worker else None),
            "out_tokens": t_out,
            "tok_s": t_eff,
            "decode_tok_s": active_worker.get("decode_tok_s") if (st == "running" and active_worker) else None,
            "decode_live": bool(active_worker.get("decode_live")) if (st == "running" and active_worker) else False,
            "live_tests": active_worker.get("live_tests") if (st == "running" and active_worker) else None,
            "tests": t_tests,
            "timed_out": bool(rec.get("timed_out")) if rec else False,
            "baseline_passed": bool(brec.get("passed")) if brec else None,
            "has_trace": bool(rec and trace_path.exists()),
        })

    return {
        "active": is_active,
        "suite": "swe26",
        "log_prefix": "exam",
        "model": focus_key[0] or (active_worker.get("model") if active_worker else ""),
        "run": focus_key[1],
        "others": sorted(set(others)),  # exams running at the same time
        "etime": proc_etime,
        "total": len(task_order),
        "done": passed_cnt + failed_cnt,
        "passed": passed_cnt,
        "failed": failed_cnt,
        "baseline": {
            "model": base_key[0],
            "run": base_key[1],
            "passed": sum(1 for t in core_tasks if base_map.get(t, {}).get("passed")),
            "done": len(core_tasks),
            "same_passed": base_same_passed,
        } if base_key else None,
        "active_worker": active_worker,
        "tasks": task_rows,
    }


def _read_validation_state() -> dict | None:
    """Read live and recorded swe26-val (18-bug held-out validation panel) exam runs."""
    val_procs = _script_running("run_swe26_val.py")
    val_task_ids: list[str] = []
    val_meta: dict[str, dict] = {}
    if VAL_MANIFEST_PATH.exists():
        try:
            vm = json.loads(VAL_MANIFEST_PATH.read_text(encoding="utf-8"))
            val_task_ids = list(vm.get("task_ids") or [])
            val_meta = dict(vm.get("tasks") or {})
        except Exception:
            pass
    mtasks = _load_manifest_tasks()
    for tid, spec in val_meta.items():
        if tid not in mtasks:
            mtasks[tid] = spec

    active_workers = _scan_active_workers(mtasks, state_root=VAL_STATE_ROOT)
    rows: list[dict] = []
    if VAL_RESULTS_PATH.exists():
        for ln in VAL_RESULTS_PATH.read_text(encoding="utf-8", errors="replace").splitlines():
            if not ln.strip():
                continue
            try:
                rows.append(json.loads(ln))
            except Exception:
                pass

    if not val_procs and not active_workers and not rows:
        return None

    # Group recorded rows by (model, run), latest entry per task wins
    by_run: dict[tuple[str, str], dict[str, dict]] = {}
    run_order: list[tuple[str, str]] = []
    for r in rows:
        key = (str(r.get("model") or ""), str(r.get("run") or ""))
        if not key[1]:
            continue
        if key not in by_run:
            by_run[key] = {}
            run_order.append(key)
        by_run[key][str(r.get("task") or "")] = r

    active_model = val_procs[0].get("model") if val_procs else ""
    active_run = val_procs[0].get("run") if val_procs else ""
    active_etime = val_procs[0].get("etime") if val_procs else ""
    active_worker = active_workers[0] if active_workers else None
    if not active_run and active_worker:
        # Infer from workdir name <model>_<run>
        wrun = active_worker.get("run") or ""
        if "_" in wrun:
            active_model, active_run = wrun.split("_", 1)
    is_active = bool(val_procs or active_worker)

    # Pick focus run: active run first, else latest run in swe26_val_results.jsonl
    focus_key = (active_model, active_run) if is_active and active_run else (run_order[-1] if run_order else ("", ""))
    focus_map = by_run.get(focus_key, {})

    # Pick baseline run for apples-to-apples delta (prefer run with "baseline" in name, else previous completed run)
    other_keys = [k for k in run_order if k != focus_key]
    base_key = next((k for k in reversed(other_keys) if "baseline" in k[1].lower()), other_keys[-1] if other_keys else None)
    base_map = by_run.get(base_key, {}) if base_key else {}

    task_order = val_task_ids or sorted(set(focus_map.keys()) | set(base_map.keys()))
    active_tid = active_worker["task"] if active_worker else ""
    task_rows = []
    passed_cnt = 0
    failed_cnt = 0
    base_same_passed = 0
    for tid in task_order:
        rec = focus_map.get(tid)
        brec = base_map.get(tid)
        spec = val_meta.get(tid) or mtasks.get(tid) or {}
        repo_full = spec.get("repo") or ""
        repo_short = repo_full.split("/")[-1] if "/" in repo_full else repo_full
        if rec:
            st = "pass" if rec.get("passed") else "fail"
            if rec.get("passed"):
                passed_cnt += 1
            else:
                failed_cnt += 1
            if brec and brec.get("passed"):
                base_same_passed += 1
        elif is_active and tid == active_tid:
            st = "running"
        else:
            st = "queued"
        t_secs = rec.get("secs") if rec else (active_worker["elapsed_s"] if st == "running" and active_worker else None)
        t_out = rec.get("out_tokens") if rec else (active_worker["out_tokens"] if st == "running" and active_worker else None)
        t_eff = round(float(t_out) / float(t_secs), 1) if (t_out and t_secs and float(t_secs) > 0) else None
        task_rows.append({
            "id": tid,
            "repo": repo_short,
            "pr": spec.get("pr"),
            "title": (spec.get("title") or tid)[:96],
            "status": st,
            "secs": t_secs,
            "turns": rec.get("turns") if rec else (active_worker["turns"] if st == "running" and active_worker else None),
            "tools": rec.get("tools") if rec else (active_worker["tools"] if st == "running" and active_worker else None),
            "out_tokens": t_out,
            "tok_s": t_eff,
            "decode_tok_s": active_worker.get("decode_tok_s") if (st == "running" and active_worker) else None,
            "decode_live": bool(active_worker.get("decode_live")) if (st == "running" and active_worker) else False,
            "timed_out": bool(rec.get("timed_out")) if rec else False,
            "baseline_passed": bool(brec.get("passed")) if brec else None,
            "has_trace": bool(rec and rec.get("workdir")),
        })

    runs_summary = []
    seen_keys = list(run_order)
    if focus_key[1] and focus_key not in by_run:
        seen_keys.append(focus_key)
    for k in reversed(seen_keys):
        rmap = by_run.get(k, {})
        runs_summary.append({
            "model": k[0],
            "run": k[1],
            "passed": sum(1 for r in rmap.values() if r.get("passed")),
            "done": len(rmap),
            "total": len(task_order),
            "active": is_active and k == focus_key,
        })

    return {
        "active": is_active,
        "suite": "swe26-val",
        "log_prefix": "val",
        "model": focus_key[0] or (active_worker.get("model") if active_worker else ""),
        "run": focus_key[1],
        "etime": active_etime,
        "total": len(task_order),
        "done": passed_cnt + failed_cnt,
        "passed": passed_cnt,
        "failed": failed_cnt,
        "baseline": {
            "model": base_key[0],
            "run": base_key[1],
            "passed": sum(1 for r in base_map.values() if r.get("passed")),
            "done": len(base_map),
            "same_passed": base_same_passed,
        } if base_key else None,
        "active_worker": active_worker,
        "tasks": task_rows,
        "runs": runs_summary,
    }


def _read_proc_cwd(pid: int) -> pathlib.Path | None:
    try:
        return pathlib.Path(os.readlink(f"/proc/{pid}/cwd"))
    except OSError:
        return None


def _sregym_to_bool(val: object) -> bool | None:
    if isinstance(val, bool):
        return val
    if val is None:
        return None
    s = str(val).strip().lower()
    if s in ("true", "1", "yes", "pass"):
        return True
    if s in ("false", "0", "no", "fail"):
        return False
    return None


def _sregym_to_float(val: object) -> float | None:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.lower() in ("none", "nan", "n/a"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _sregym_to_int(val: object) -> int | None:
    f = _sregym_to_float(val)
    return int(round(f)) if f is not None else None


def _sregym_clean_model(model: str) -> str:
    m = (model or "").strip()
    for prefix in ("openai/", "litellm/"):
        if m.startswith(prefix):
            return m[len(prefix):]
    return m


def _sregym_tier(model: str) -> str:
    family = (model or "").lower().split("-", 1)[0].split("/", 1)[-1]
    if family in ("claude", "gpt", "gemini", "fable", "astra", "neon"):
        return "FRONTIER"
    if family in ("kimi", "deepseek"):
        return "OPEN"
    return "LOCAL"


def _parse_sregym_run_proc(proc: dict) -> tuple[str, int, list[str]] | None:
    """Return ('run_sh'|'main_py', script_idx, argv) for an actual SREGym process, never a bash -c wrapper."""
    pid = int(proc.get("pid") or 0)
    argv = _read_proc_cmdline(pid) if pid > 0 else []
    if not argv:
        try:
            argv = shlex.split(proc.get("cmd") or "")
        except Exception:
            argv = (proc.get("cmd") or "").split()
    if not argv:
        return None
    base0 = os.path.basename(argv[0])
    # Direct execution of bench/sregym/run.sh
    if argv[0] == "sregym/run.sh" or argv[0].endswith("/sregym/run.sh"):
        return "run_sh", 0, argv
    if base0 in ("bash", "sh", "dash", "zsh") and len(argv) >= 2:
        i = 1
        while i < len(argv) and argv[i].startswith("-"):
            if argv[i] == "-o":
                i += 2
            elif "c" in argv[i]:
                return None
            else:
                i += 1
        if i < len(argv) and (argv[i] == "sregym/run.sh" or argv[i].endswith("/sregym/run.sh")):
            return "run_sh", i, argv
        return None
    # Direct python execution of SREGym/main.py
    if "python" in base0.lower() or base0 == "uv":
        for i, tok in enumerate(argv[1:], start=1):
            if tok == "main.py" or tok.endswith("/main.py"):
                tail = argv[i + 1:]
                cwd = _read_proc_cwd(pid) if pid > 0 else None
                is_sregym_path = "sregym" in tok.lower() or (cwd is not None and (cwd / "sregym" / "conductor" / "problem_sets.py").exists())
                has_sregym_flag = any(
                    f in tail for f in ("--internet-access", "--judge-backend", "--stages")
                ) or ("--suite" in tail and any("sregym" in t.lower() for t in tail))
                if is_sregym_path or has_sregym_flag:
                    return "main_py", i, argv
                break
    return None


def _detect_sregym_proc() -> dict | None:
    """Detect active bench/sregym/run.sh or SREGym/main.py processes (preferring deepest child)."""
    matches: list[tuple[str, dict, int, list[str]]] = []
    seen_pids: set[int] = set()
    for substr in ("sregym/run.sh", "main.py"):
        for p in _proc_running(substr):
            pid = int(p.get("pid") or 0)
            if pid in seen_pids:
                continue
            parsed = _parse_sregym_run_proc(p)
            if parsed is not None:
                seen_pids.add(pid)
                matches.append((parsed[0], p, parsed[1], parsed[2]))
    if not matches:
        return None

    parent_pids = {p.get("ppid") for _, p, _, _ in matches}
    matches.sort(key=lambda item: (item[0] != "main_py", item[1].get("pid") in parent_pids, -(item[1].get("pid") or 0)))

    info: dict = {
        "active": True,
        "pid": 0,
        "etime": "",
        "model": "",
        "run": "",
        "agent": "stratus",
        "profile": "",
        "judge_model": "",
        "suite": "",
        "problems": [],
        "results_root": None,
    }
    # Merge outer run.sh metadata first, then let inner main.py fill/refine CLI flags
    run_sh = next((m for m in matches if m[0] == "run_sh"), None)
    main_py = next((m for m in matches if m[0] == "main_py"), None)

    if run_sh:
        _, p, idx, argv = run_sh
        pid = int(p.get("pid") or 0)
        info["pid"] = pid
        info["etime"] = p.get("etime") or ""
        rest = argv[idx + 1:]
        if len(rest) >= 1 and rest[0] != "auto":
            info["model"] = _sregym_clean_model(rest[0])
        if len(rest) >= 2:
            info["run"] = rest[1]
        if len(rest) >= 3:
            info["problems"] = [t for t in rest[2:] if not t.startswith("-")]
        if pid > 0:
            lbl = _read_proc_env_var(pid, "SREGYM_MODEL_LABEL")
            if lbl:
                info["model"] = lbl
            info["profile"] = _read_proc_env_var(pid, "SREGYM_PROFILE") or info["profile"]
            info["agent"] = _read_proc_env_var(pid, "SREGYM_AGENT") or info["agent"]
            out_env = _read_proc_env_var(pid, "SREGYM_OUT_ROOT")
            repo_env = _read_proc_env_var(pid, "SREGYM_REPO")
            if out_env and pathlib.Path(out_env).expanduser().is_dir():
                info["results_root"] = pathlib.Path(out_env).expanduser()
            elif repo_env and (pathlib.Path(repo_env).expanduser() / "results").is_dir():
                info["results_root"] = pathlib.Path(repo_env).expanduser() / "results"

    if main_py:
        _, p, idx, argv = main_py
        pid = int(p.get("pid") or 0)
        info["pid"] = pid
        info["etime"] = info["etime"] or (p.get("etime") or "")
        tail = argv[idx + 1:]
        i = 0
        while i < len(tail):
            a = tail[i]
            nxt = tail[i + 1] if i + 1 < len(tail) else ""
            if a == "--model" and nxt:
                info["model"] = info["model"] or _sregym_clean_model(nxt)
                i += 2
            elif a.startswith("--model="):
                info["model"] = info["model"] or _sregym_clean_model(a.split("=", 1)[1])
                i += 1
            elif a == "--judge-model" and nxt:
                info["judge_model"] = _sregym_clean_model(nxt)
                i += 2
            elif a.startswith("--judge-model="):
                info["judge_model"] = _sregym_clean_model(a.split("=", 1)[1])
                i += 1
            elif a == "--agent" and nxt:
                info["agent"] = nxt
                i += 2
            elif a.startswith("--agent="):
                info["agent"] = a.split("=", 1)[1]
                i += 1
            elif a == "--profile" and nxt:
                info["profile"] = nxt
                i += 2
            elif a.startswith("--profile="):
                info["profile"] = a.split("=", 1)[1]
                i += 1
            elif a == "--suite" and nxt:
                info["suite"] = nxt
                i += 2
            elif a.startswith("--suite="):
                info["suite"] = a.split("=", 1)[1]
                i += 1
            elif a == "--problem" and nxt:
                if nxt not in info["problems"]:
                    info["problems"].append(nxt)
                i += 2
            elif a.startswith("--problem="):
                pv = a.split("=", 1)[1]
                if pv not in info["problems"]:
                    info["problems"].append(pv)
                i += 1
            else:
                i += 1
        cwd = _read_proc_cwd(pid) if pid > 0 else None
        if cwd and (cwd / "results").is_dir():
            info["results_root"] = cwd / "results"
        elif idx < len(argv) and "/" in argv[idx]:
            cand_res = pathlib.Path(argv[idx]).resolve().parent / "results"
            if cand_res.is_dir():
                info["results_root"] = cand_res
    return info


def _sregym_result_roots(active_proc: dict | None = None) -> list[pathlib.Path]:
    roots: list[pathlib.Path] = []
    cands = []
    if active_proc and active_proc.get("results_root"):
        cands.append(pathlib.Path(active_proc["results_root"]))
    cands.append(SREGYM_OUT_ROOT)
    if SREGYM_REPO is not None:
        cands.append(SREGYM_REPO / "results")
    seen: set[str] = set()
    for c in cands:
        try:
            if c.exists() and c.is_dir():
                key = str(c.resolve())
                if key not in seen:
                    seen.add(key)
                    roots.append(c)
        except OSError:
            pass
    return roots


def _read_sregym_manifest() -> tuple[list[str], dict[str, dict]]:
    core: list[str] = []
    meta: dict[str, dict] = {}
    if SREGYM_MANIFEST_PATH.exists():
        try:
            sm = json.loads(SREGYM_MANIFEST_PATH.read_text(encoding="utf-8"))
            core = list(sm.get("core_problems") or [])
            meta = dict(sm.get("problems") or {})
        except Exception:
            pass
    return core, meta


_SREGYM_OMP_CACHE: dict[str, tuple[int, int, dict]] = {}


def _parse_sregym_omp_jsonl(path: pathlib.Path) -> dict:
    """Fast cached summary of an SREGym omp.jsonl stream (steps, tools, tokens, last activity)."""
    try:
        st = path.stat()
    except OSError:
        return {}
    key = str(path)
    cached = _SREGYM_OMP_CACHE.get(key)
    if cached and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
        return dict(cached[2])
    steps = tools = in_tok = cached_tok = out_tok = reas_tok = 0
    cost_sum = 0.0
    has_cost = False
    last_think = ""
    last_tool = ""
    model = ""
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for ln in fh:
                if '"turn_end"' in ln:
                    try:
                        ev = json.loads(ln)
                    except Exception:
                        continue
                    if ev.get("type") != "turn_end":
                        continue
                    steps += 1
                    m = ev.get("message") or {}
                    if not model and m.get("model"):
                        model = str(m["model"])
                    u = m.get("usage") or {}
                    inp = int(u.get("input") or 0)
                    cr = int(u.get("cacheRead") or 0)
                    cw = int(u.get("cacheWrite") or 0)
                    in_tok += inp + cr + cw
                    cached_tok += cr
                    out_tok += int(u.get("output") or 0)
                    reas_tok += int(u.get("reasoningTokens") or 0)
                    c = u.get("cost")
                    if isinstance(c, dict) and c.get("total") is not None:
                        cost_sum += float(c["total"])
                        has_cost = True
                elif '"tool_execution_start"' in ln:
                    try:
                        ev = json.loads(ln)
                    except Exception:
                        continue
                    if ev.get("type") == "tool_execution_start":
                        tools += 1
                        tn = ev.get("toolName") or ev.get("name") or ""
                        if tn:
                            last_tool = str(tn)
                elif '"message_end"' in ln:
                    try:
                        ev = json.loads(ln)
                    except Exception:
                        continue
                    if ev.get("type") != "message_end":
                        continue
                    m = ev.get("message") or {}
                    if m.get("role") == "assistant":
                        if not model and m.get("model"):
                            model = str(m["model"])
                        for b in (m.get("content") or []):
                            if isinstance(b, dict) and b.get("type") == "thinking" and b.get("thinking"):
                                last_think = str(b["thinking"]).strip()[-240:]
    except OSError:
        return {}
    res = {
        "steps": steps or None,
        "tools": tools or None,
        "in_tokens": in_tok or None,
        "cached_tokens": cached_tok if in_tok else None,
        "out_tokens": out_tok or None,
        "reasoning_tokens": reas_tok if out_tok else None,
        "cost_usd": round(cost_sum, 4) if has_cost else None,
        "last_think": last_think,
        "last_tool": last_tool,
        "model": model,
        "age_s": max(0, int(time.time() - st.st_mtime)),
    }
    _SREGYM_OMP_CACHE[key] = (st.st_mtime_ns, st.st_size, res)
    return dict(res)


def _find_sregym_runtime_dir(run_dir: pathlib.Path, agent: str) -> pathlib.Path | None:
    """Return newest readable .runtime/<agent>/anon_* directory for an in-flight SREGym problem."""
    rt = run_dir / ".runtime" / agent
    try:
        if not rt.is_dir():
            return None
        cands = [d for d in rt.iterdir() if d.is_dir()]
        if not cands:
            return None
        cands.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return cands[0]
    except OSError:
        return None


def _parse_sregym_problem_dir(
    pdir: pathlib.Path,
    run_id: str,
    agent: str,
    csv_rec: dict | None,
    manifest_meta: dict[str, dict],
    is_live_run: bool = False,
) -> dict:
    pid = pdir.name
    spec = manifest_meta.get(pid) or {}
    rec = dict(csv_rec or {})
    if not rec:
        for cp in (
            pdir / f"{pid}_{agent}_results.csv",
            pdir / f"_running_{pid}_{agent}_results.csv",
        ):
            if cp.exists():
                try:
                    with cp.open("r", encoding="utf-8", errors="replace", newline="") as fh:
                        cr = list(csv.DictReader(fh))
                        if cr:
                            rec = cr[-1]
                            break
                except OSError:
                    pass

    # Parse phases_attempt*.jsonl
    phases: list[dict] = []
    phase_files = sorted(pdir.glob("phases_attempt*.jsonl"), key=lambda p: p.name)
    if phase_files:
        try:
            for ln in phase_files[-1].read_text(encoding="utf-8", errors="replace").splitlines():
                if ln.strip():
                    try:
                        phases.append(json.loads(ln))
                    except Exception:
                        pass
        except OSError:
            pass

    current_phase = ""
    phase_active = False
    phase_elapsed_s = None
    last_wall = None
    raw_model = ""
    raw_judge = ""
    ts = ""
    phases_done: list[str] = []
    for ev in phases:
        if not raw_model and ev.get("model"):
            raw_model = str(ev["model"])
        if not raw_judge and ev.get("judge_model"):
            raw_judge = str(ev["judge_model"])
        if ev.get("ts"):
            ts = str(ev["ts"])
        if ev.get("wall") is not None:
            last_wall = float(ev["wall"])
        if ev.get("event") == "end" and ev.get("phase"):
            ph = str(ev["phase"])
            if ph not in phases_done:
                phases_done.append(ph)
    if phases:
        last_ev = phases[-1]
        current_phase = str(last_ev.get("phase") or "")
        if last_ev.get("event") == "start":
            phase_active = True
            if last_ev.get("wall") is not None:
                phase_elapsed_s = max(0, int(time.time() - float(last_ev["wall"])))

    # Parse run_*/trajectory.json, stratus_usage.jsonl, omp.jsonl, and live .runtime/<agent>/anon_*
    run_dirs = sorted([d for d in pdir.glob("run_*") if d.is_dir()], key=lambda p: p.name)
    steps = tools = in_tok = cached_tok = out_tok = reas_tok = None
    cost_usd = None
    last_think = ""
    last_tool = ""
    age_s = None
    has_trace = False
    has_log = bool(phase_files)
    if run_dirs:
        rdir = run_dirs[-1]
        traj_path = rdir / "trajectory.json"
        if traj_path.exists() and os.access(traj_path, os.R_OK):
            has_trace = True
            try:
                traj = json.loads(traj_path.read_text(encoding="utf-8", errors="replace"))
                fm = traj.get("final_metrics") or {}
                extra = fm.get("extra") or {}
                in_tok = _sregym_to_int(fm.get("total_prompt_tokens"))
                out_tok = _sregym_to_int(fm.get("total_completion_tokens"))
                cached_tok = _sregym_to_int(fm.get("total_cached_tokens"))
                reas_tok = _sregym_to_int(extra.get("reasoning_tokens"))
                cost_usd = _sregym_to_float(fm.get("total_cost_usd"))
                stages = ((traj.get("extra") or {}).get("sregym") or {}).get("stages") or []
                if stages:
                    steps = sum(int(s.get("num_steps") or 0) for s in stages)
                elif fm.get("total_steps") is not None:
                    steps = _sregym_to_int(fm.get("total_steps"))
                if not raw_model:
                    for st in traj.get("steps") or []:
                        me = (st.get("metrics") or {}).get("extra") or {}
                        mn = me.get("model_name") or me.get("model")
                        if mn:
                            raw_model = str(mn)
                            break
            except Exception:
                pass
        usage_path = rdir / "stratus_usage.jsonl"
        if in_tok is None and usage_path.exists() and os.access(usage_path, os.R_OK):
            try:
                it = ot = ct = rt = cnt = 0
                csum = 0.0
                has_c = False
                for ln in usage_path.read_text(encoding="utf-8", errors="replace").splitlines():
                    if not ln.strip():
                        continue
                    ev = json.loads(ln)
                    cnt += 1
                    it += int(ev.get("input_tokens") or 0)
                    ot += int(ev.get("output_tokens") or 0)
                    ct += int((ev.get("input_token_details") or {}).get("cache_read") or 0)
                    rt += int((ev.get("output_token_details") or {}).get("reasoning") or 0)
                    if ev.get("cost_usd") is not None:
                        csum += float(ev["cost_usd"])
                        has_c = True
                    if not raw_model and ev.get("model"):
                        raw_model = str(ev["model"])
                if cnt:
                    in_tok, out_tok, cached_tok, reas_tok = it, ot, ct, rt
                    steps = steps or cnt
                    if has_c:
                        cost_usd = round(csum, 4)
            except Exception:
                pass
        omp_path = rdir / "omp.jsonl"
        if in_tok is None and omp_path.exists() and os.access(omp_path, os.R_OK):
            om = _parse_sregym_omp_jsonl(omp_path)
            if om:
                steps = steps or om.get("steps")
                tools = om.get("tools")
                in_tok = om.get("in_tokens")
                cached_tok = om.get("cached_tokens")
                out_tok = om.get("out_tokens")
                reas_tok = om.get("reasoning_tokens")
                if cost_usd is None:
                    cost_usd = om.get("cost_usd")
                last_think = om.get("last_think") or ""
                last_tool = om.get("last_tool") or ""
                age_s = om.get("age_s")
                if not raw_model and om.get("model"):
                    raw_model = str(om["model"])
        if (rdir / "omp.jsonl").exists() or (rdir / "driver.log").exists() or list(rdir.glob("sregym_*.log")):
            has_log = True
    elif is_live_run or phase_active:
        # Check live staging dir .runtime/<agent>/anon_* when readable (omp / non-Stratus / Stratus mid-run)
        rt_dir = _find_sregym_runtime_dir(pdir.parent.parent, agent)
        if rt_dir is not None:
            rt_omp = rt_dir / "omp.jsonl"
            rt_usage = rt_dir / "stratus_usage.jsonl"
            if rt_omp.exists() and os.access(rt_omp, os.R_OK):
                om = _parse_sregym_omp_jsonl(rt_omp)
                if om:
                    steps = om.get("steps")
                    tools = om.get("tools")
                    in_tok = om.get("in_tokens")
                    cached_tok = om.get("cached_tokens")
                    out_tok = om.get("out_tokens")
                    reas_tok = om.get("reasoning_tokens")
                    cost_usd = om.get("cost_usd")
                    last_think = om.get("last_think") or ""
                    last_tool = om.get("last_tool") or ""
                    age_s = om.get("age_s")
                has_log = True
            elif rt_usage.exists() and os.access(rt_usage, os.R_OK):
                try:
                    it = ot = ct = rt_c = cnt = 0
                    for ln in rt_usage.read_text(encoding="utf-8", errors="replace").splitlines():
                        if not ln.strip():
                            continue
                        ev = json.loads(ln)
                        cnt += 1
                        it += int(ev.get("input_tokens") or 0)
                        ot += int(ev.get("output_tokens") or 0)
                        ct += int((ev.get("input_token_details") or {}).get("cache_read") or 0)
                        rt_c += int((ev.get("output_token_details") or {}).get("reasoning") or 0)
                    if cnt:
                        steps, in_tok, out_tok, cached_tok, reas_tok = cnt, it, ot, ct, rt_c
                        age_s = max(0, int(time.time() - rt_usage.stat().st_mtime))
                except Exception:
                    pass
                has_log = True
            elif (rt_dir / "driver.log").exists() or list(rt_dir.glob("sregym_*.log")):
                has_log = True

    diag_passed = _sregym_to_bool(rec.get("Diagnosis.success"))
    if diag_passed is None:
        diag_passed = _sregym_to_bool(rec.get("Diagnosis.judgment"))
    diag_score = _sregym_to_float(rec.get("Diagnosis.accuracy"))
    if diag_score is None:
        diag_score = _sregym_to_float(rec.get("Diagnosis.composite_score"))
    if diag_score is not None and 0.0 < diag_score <= 1.0:
        diag_score = round(diag_score * 100.0, 2)
    elif diag_score is not None:
        diag_score = round(diag_score, 2)

    mit_passed = _sregym_to_bool(rec.get("Mitigation.success"))
    mit_reason = (rec.get("Mitigation.reason") or "").strip()
    if not mit_reason and mit_passed is False:
        mit_reason = (rec.get("Mitigation.failure_class") or "").strip()

    ttl_s = _sregym_to_float(rec.get("TTL"))
    ttm_s = _sregym_to_float(rec.get("TTM"))
    phase_secs = 0.0
    has_secs = False
    for k, v in rec.items():
        if k.startswith("phase.") and k.endswith(".duration_s"):
            fv = _sregym_to_float(v)
            if fv is not None:
                phase_secs += fv
                has_secs = True
    if not has_secs and phases:
        walls = [float(e["wall"]) for e in phases if e.get("wall") is not None]
        if len(walls) >= 2:
            phase_secs = max(0.0, max(walls) - min(walls))
            has_secs = True
        elif len(walls) == 1 and phase_active:
            phase_secs = max(0.0, time.time() - walls[0])
            has_secs = True

    run_status = (rec.get("run_status") or "").strip()
    if not run_status:
        if phase_active or is_live_run:
            run_status = "running"
        elif phases and phases[-1].get("phase") == "cleanup" and phases[-1].get("event") == "end":
            run_status = "complete"
        elif diag_passed is not None or mit_passed is not None:
            run_status = "complete"
        else:
            run_status = "partial"

    is_running_problem = run_status == "running" or (is_live_run and phase_active)
    if is_running_problem:
        status = "running"
    elif diag_passed is True and mit_passed is True:
        status = "pass"
    elif diag_passed is True or mit_passed is True:
        status = "partial"
    elif diag_passed is False or mit_passed is False or run_status in ("complete", "error", "failed"):
        status = "fail"
    else:
        status = "queued"

    if cost_usd is None and raw_model.startswith("openai/"):
        cost_usd = 0.0

    profile = (rec.get("deployment_profile") or "").strip() or "svelte"
    if not ts:
        try:
            ts = datetime.datetime.fromtimestamp(pdir.stat().st_mtime, tz=datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        except OSError:
            ts = ""

    return {
        "id": pid,
        "label": spec.get("label") or pid.replace("_", " "),
        "app": spec.get("app") or "",
        "category": spec.get("category") or "",
        "summary": spec.get("summary") or "",
        "status": status,
        "phase": current_phase,
        "phase_active": phase_active,
        "phase_elapsed_s": phase_elapsed_s,
        "phases_done": phases_done,
        "last_wall": last_wall,
        "model": _sregym_clean_model(raw_model),
        "judge_model": _sregym_clean_model(raw_judge),
        "profile": profile,
        "diagnosis_passed": diag_passed,
        "diagnosis_score": diag_score,
        "mitigation_passed": mit_passed,
        "mitigation_reason": mit_reason or None,
        "ttl_s": round(ttl_s, 1) if ttl_s is not None else None,
        "ttm_s": round(ttm_s, 1) if ttm_s is not None else None,
        "secs": round(phase_secs, 1) if has_secs else None,
        "steps": steps,
        "tools": tools,
        "in_tokens": in_tok,
        "cached_tokens": cached_tok,
        "out_tokens": out_tok,
        "reasoning_tokens": reas_tok,
        "cost_usd": round(cost_usd, 4) if cost_usd is not None else None,
        "last_think": last_think or None,
        "last_tool": last_tool or None,
        "age_s": age_s,
        "run_status": run_status,
        "ts": ts,
        "has_trace": has_trace,
        "has_log": has_log,
        "log_key": f"sregym:{run_id}/{agent}/{pid}" if has_log else None,
        "artifacts_dir": f"{run_id}/{agent}/{pid}",
    }


def _scan_sregym_run_dir(
    run_dir: pathlib.Path,
    manifest_meta: dict[str, dict],
    is_live_run: bool = False,
) -> list[dict]:
    """Scan one SREGym results/<ts>/ directory and return one run summary dict per agent."""
    out: list[dict] = []
    try:
        agent_dirs = [d for d in sorted(run_dir.iterdir()) if d.is_dir() and not d.name.startswith(".")]
    except OSError:
        return out
    run_id = run_dir.name
    for agent_dir in agent_dirs:
        agent = agent_dir.name
        csv_by_p: dict[str, dict] = {}
        all_csv = run_dir / f"{agent}_ALL_results.csv"
        if all_csv.exists():
            try:
                with all_csv.open("r", encoding="utf-8", errors="replace", newline="") as fh:
                    for rec in csv.DictReader(fh):
                        pid = (rec.get("problem_id") or "").strip()
                        if pid:
                            csv_by_p[pid] = rec
            except OSError:
                pass
        try:
            pdirs = [d for d in sorted(agent_dir.iterdir()) if d.is_dir() and not d.name.startswith(".")]
        except OSError:
            continue
        if not pdirs:
            continue
        tasks = [
            _parse_sregym_problem_dir(pdir, run_id, agent, csv_by_p.get(pdir.name), manifest_meta, is_live_run=is_live_run)
            for pdir in pdirs
        ]
        model = next((t["model"] for t in tasks if t.get("model")), "") or "unknown"
        judge_model = next((t["judge_model"] for t in tasks if t.get("judge_model")), "") or model
        profile = next((t["profile"] for t in tasks if t.get("profile")), "") or "svelte"
        ts = max((t.get("ts") or "" for t in tasks), default="")
        out.append({
            "run_dir_name": run_id,
            "model": model,
            "run": run_id,
            "agent": agent,
            "profile": profile,
            "judge_model": judge_model,
            "ts": ts,
            "tasks": tasks,
        })
    return out


def _summarize_sregym_run(
    run_meta: dict,
    task_map: dict[str, dict],
    core_problems: list[str],
    manifest_meta: dict[str, dict],
    total_override: int | None = None,
) -> dict:
    # Build ordered task list: core_problems first (if any recorded or full suite), plus any extra problems
    extra_ids = [pid for pid in task_map if pid not in core_problems]
    ordered_ids = [pid for pid in core_problems if pid in task_map] + extra_ids
    tasks = [task_map[pid] for pid in ordered_ids]

    done_tasks = [t for t in tasks if t.get("status") in ("pass", "partial", "fail")]
    diag_passed = sum(1 for t in done_tasks if t.get("diagnosis_passed") is True)
    mit_passed = sum(1 for t in done_tasks if t.get("mitigation_passed") is True)
    both_passed = sum(1 for t in done_tasks if t.get("diagnosis_passed") is True and t.get("mitigation_passed") is True)
    ttls = [float(t["ttl_s"]) for t in done_tasks if t.get("ttl_s") is not None]
    ttms = [float(t["ttm_s"]) for t in done_tasks if t.get("ttm_s") is not None]
    secs_vals = [float(t["secs"]) for t in done_tasks if t.get("secs") is not None]
    steps_vals = [int(t["steps"]) for t in tasks if t.get("steps") is not None]
    in_vals = [int(t["in_tokens"]) for t in tasks if t.get("in_tokens") is not None]
    cached_vals = [int(t["cached_tokens"]) for t in tasks if t.get("cached_tokens") is not None]
    out_vals = [int(t["out_tokens"]) for t in tasks if t.get("out_tokens") is not None]
    reas_vals = [int(t["reasoning_tokens"]) for t in tasks if t.get("reasoning_tokens") is not None]
    cost_vals = [float(t["cost_usd"]) for t in tasks if t.get("cost_usd") is not None]
    statuses = {t.get("run_status") for t in tasks if t.get("run_status")}
    run_status = "running" if "running" in statuses else ("complete" if done_tasks and all(t.get("run_status") == "complete" for t in done_tasks) else "partial")

    model = run_meta.get("model") or "unknown"
    is_active = bool(run_meta.get("active"))
    if is_active:
        run_status = "running"
    return {
        "model": model,
        "run": run_meta.get("run") or "unknown",
        "agent": run_meta.get("agent") or "stratus",
        "profile": run_meta.get("profile") or "svelte",
        "judge_model": run_meta.get("judge_model") or model,
        "tier": _sregym_tier(model),
        "active": is_active,
        "attempted": len(done_tasks),
        "total": total_override if total_override is not None else (len(core_problems) or len(tasks)),
        "diag_passed": diag_passed,
        "mit_passed": mit_passed,
        "both_passed": both_passed,
        "ttl_avg_s": round(sum(ttls) / len(ttls), 1) if ttls else None,
        "ttm_avg_s": round(sum(ttms) / len(ttms), 1) if ttms else None,
        "secs": round(sum(secs_vals), 1) if secs_vals else None,
        "steps": sum(steps_vals) if steps_vals else None,
        "in_tokens": sum(in_vals) if in_vals else None,
        "cached_tokens": sum(cached_vals) if cached_vals else None,
        "out_tokens": sum(out_vals) if out_vals else None,
        "reasoning_tokens": sum(reas_vals) if reas_vals else None,
        "cost_usd": round(sum(cost_vals), 4) if cost_vals else None,
        "run_status": run_status,
        "ts": run_meta.get("ts") or "",
        "tasks": tasks,
    }


def _read_sregym_state() -> dict:
    """Read SREGym benchmark leaderboard and live/partial run status."""
    core_problems, manifest_meta = _read_sregym_manifest()
    active_proc = _detect_sregym_proc()
    result_roots = _sregym_result_roots(active_proc)

    def _artifact_flags(artifacts_dir: str) -> tuple[bool, bool, str | None]:
        if not artifacts_dir or "/" not in artifacts_dir:
            return False, False, None
        parts = artifacts_dir.strip("/").split("/")
        if len(parts) != 3 or any(p in ("", ".", "..") for p in parts):
            return False, False, None
        for root in result_roots:
            cand = root / parts[0] / parts[1] / parts[2]
            if cand.is_dir():
                rdirs = sorted([d for d in cand.glob("run_*") if d.is_dir()], key=lambda p: p.name)
                has_trace = bool(rdirs and (rdirs[-1] / "trajectory.json").exists() and os.access(rdirs[-1] / "trajectory.json", os.R_OK))
                has_log = bool(
                    list(cand.glob("phases_attempt*.jsonl"))
                    or (rdirs and (
                        (rdirs[-1] / "omp.jsonl").exists()
                        or (rdirs[-1] / "driver.log").exists()
                        or list(rdirs[-1].glob("sregym_*.log"))
                    ))
                )
                return has_trace, has_log, (f"sregym:{artifacts_dir}" if has_log else None)
        return False, False, None

    # 1. Read normalized rows across configured and bundled SREGym results.jsonl files
    grouped: dict[tuple[str, str, str, str], dict] = {}
    recorded_dir_agents: set[tuple[str, str]] = set()
    for sregym_res in _sregym_results_paths():
        for ln in sregym_res.read_text(encoding="utf-8", errors="replace").splitlines():
            if not ln.strip():
                continue
            try:
                r = json.loads(ln)
            except Exception:
                continue
            pid = str(r.get("problem") or "").strip()
            if not pid:
                continue
            model = _sregym_clean_model(str(r.get("model") or "unknown"))
            run = str(r.get("run") or "unknown")
            agent = str(r.get("agent") or "stratus")
            profile = str(r.get("profile") or "svelte")
            key = (model, run, agent, profile)
            entry = grouped.setdefault(key, {
                "meta": {
                    "model": model,
                    "run": run,
                    "agent": agent,
                    "profile": profile,
                    "judge_model": _sregym_clean_model(str(r.get("judge_model") or model)),
                    "ts": str(r.get("ts") or ""),
                },
                "tasks": {},
            })
            if str(r.get("ts") or "") > entry["meta"]["ts"]:
                entry["meta"]["ts"] = str(r.get("ts") or "")
            spec = manifest_meta.get(pid) or {}
            diag_ok = _sregym_to_bool(r.get("diagnosis_passed"))
            mit_ok = _sregym_to_bool(r.get("mitigation_passed"))
            rstat = str(r.get("run_status") or "complete")
            if rstat == "running":
                status = "running"
            elif diag_ok is True and mit_ok is True:
                status = "pass"
            elif diag_ok is True or mit_ok is True:
                status = "partial"
            else:
                status = "fail"
            art_dir = str(r.get("artifacts_dir") or "")
            if art_dir and "/" in art_dir:
                aparts = art_dir.strip("/").split("/")
                if len(aparts) >= 2:
                    recorded_dir_agents.add((aparts[0], aparts[1]))
            has_trace, has_log, log_key = _artifact_flags(art_dir)
            entry["tasks"][pid] = {
                "id": pid,
                "label": spec.get("label") or pid.replace("_", " "),
                "app": spec.get("app") or "",
                "category": spec.get("category") or "",
                "summary": spec.get("summary") or "",
                "status": status,
                "phase": "cleanup" if rstat == "complete" else rstat,
                "phase_active": rstat == "running",
                "diagnosis_passed": diag_ok,
                "diagnosis_score": _sregym_to_float(r.get("diagnosis_score")),
                "mitigation_passed": mit_ok,
                "mitigation_reason": r.get("mitigation_reason"),
                "ttl_s": _sregym_to_float(r.get("ttl_s")),
                "ttm_s": _sregym_to_float(r.get("ttm_s")),
                "secs": _sregym_to_float(r.get("secs")),
                "steps": _sregym_to_int(r.get("steps")),
                "in_tokens": _sregym_to_int(r.get("in_tokens")),
                "cached_tokens": _sregym_to_int(r.get("cached_tokens")),
                "out_tokens": _sregym_to_int(r.get("out_tokens")),
                "reasoning_tokens": _sregym_to_int(r.get("reasoning_tokens")),
                "cost_usd": _sregym_to_float(r.get("cost_usd")),
                "run_status": rstat,
                "ts": str(r.get("ts") or ""),
                "has_trace": has_trace,
                "has_log": has_log,
                "log_key": log_key,
                "artifacts_dir": art_dir or None,
            }

    # 2. Scan SREGym results/<ts>/ directories directly (picks up live runs + uningested runs)
    scanned_runs: list[tuple[float, dict]] = []
    for root in result_roots:
        try:
            rdirs = sorted(
                [d for d in root.iterdir() if d.is_dir() and not d.name.startswith(".")],
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
        except OSError:
            continue
        for idx, rdir in enumerate(rdirs[:20]):
            is_newest_live = bool(active_proc and idx == 0)
            for srun in _scan_sregym_run_dir(rdir, manifest_meta, is_live_run=is_newest_live):
                try:
                    mtime = rdir.stat().st_mtime
                except OSError:
                    mtime = 0.0
                scanned_runs.append((mtime, srun))

    scanned_runs.sort(key=lambda item: item[0], reverse=True)

    # Identify the active live scanned run BEFORE building the leaderboard so we merge it
    # into the named run (suppressing any stray timestamp-folder ghost row like 1220_1853).
    live_srun = None
    if active_proc:
        ap_agent = active_proc.get("agent") or ""
        ap_probs = set(active_proc.get("problems") or [])
        for _, srun in scanned_runs:
            if (srun["run_dir_name"], srun["agent"]) in recorded_dir_agents:
                continue
            if ap_agent and srun["agent"] != ap_agent:
                continue
            if any(t.get("phase_active") for t in srun["tasks"]) or (ap_probs and any(t["id"] in ap_probs for t in srun["tasks"])):
                live_srun = srun
                break
        if live_srun is None:
            for _, srun in scanned_runs:
                if (srun["run_dir_name"], srun["agent"]) not in recorded_dir_agents and (not ap_agent or srun["agent"] == ap_agent):
                    live_srun = srun
                    break
    elif scanned_runs:
        cand = scanned_runs[0][1]
        if any(t.get("phase_active") and t.get("last_wall") and (time.time() - float(t["last_wall"])) < 1800 for t in cand["tasks"]):
            live_srun = cand

    recent_active_phase = bool(
        live_srun and any(
            t.get("phase_active") and t.get("last_wall") and (time.time() - float(t["last_wall"])) < 1800
            for t in live_srun["tasks"]
        )
    )
    is_live_active = bool(active_proc or recent_active_phase)

    live_key: tuple[str, str, str, str] | None = None
    if is_live_active:
        ap = active_proc or {}
        live_model = ap.get("model") or (live_srun["model"] if live_srun else "unknown")
        live_run = ap.get("run") or (live_srun["run"] if live_srun else "live")
        live_agent = ap.get("agent") or (live_srun["agent"] if live_srun else "stratus")
        live_profile = ap.get("profile") or (live_srun["profile"] if live_srun else "svelte") or "svelte"
        live_judge = ap.get("judge_model") or (live_srun["judge_model"] if live_srun else "") or live_model
        live_key = (live_model, live_run, live_agent, live_profile)

        # Merge live_srun tasks into grouped[live_key] so already-ingested problems from
        # results.jsonl stay unified with the active batch and no ghost timestamp row appears.
        entry = grouped.setdefault(live_key, {
            "meta": {
                "model": live_model,
                "run": live_run,
                "agent": live_agent,
                "profile": live_profile,
                "judge_model": live_judge,
                "ts": (live_srun["ts"] if live_srun else ""),
            },
            "tasks": {},
        })
        entry["meta"]["active"] = True
        if live_srun:
            if live_srun["ts"] > (entry["meta"].get("ts") or ""):
                entry["meta"]["ts"] = live_srun["ts"]
            for t in live_srun["tasks"]:
                prev = entry["tasks"].get(t["id"])
                if prev is None or t.get("status") == "running" or t.get("phase_active") or prev.get("status") == "running":
                    entry["tasks"][t["id"]] = t

    for _, srun in scanned_runs:
        if srun is live_srun and live_key is not None:
            continue
        dir_key = (srun["run_dir_name"], srun["agent"])
        if dir_key in recorded_dir_agents:
            continue
        # Skip empty/incomplete un-ingested scratch dirs with 0 finished tasks and no open phase
        has_any_done = any(t.get("status") in ("pass", "partial", "fail") for t in srun["tasks"])
        if not has_any_done:
            continue
        key = (srun["model"], srun["run"], srun["agent"], srun["profile"])
        if key not in grouped:
            grouped[key] = {
                "meta": {
                    "model": srun["model"],
                    "run": srun["run"],
                    "agent": srun["agent"],
                    "profile": srun["profile"],
                    "judge_model": srun["judge_model"],
                    "ts": srun["ts"],
                },
                "tasks": {t["id"]: t for t in srun["tasks"]},
            }

    leaderboard = [
        _summarize_sregym_run(v["meta"], v["tasks"], core_problems, manifest_meta)
        for v in grouped.values()
        if v["tasks"]
    ]
    leaderboard.sort(key=lambda x: (
        not x.get("active", False),
        -x["both_passed"],
        -x["mit_passed"],
        -x["diag_passed"],
        -x["attempted"],
        x["out_tokens"] if x["out_tokens"] is not None else math.inf,
    ))

    # 3. Build unified live object merging already-ingested problems + active batch problems
    live_obj = None
    if is_live_active and live_key is not None:
        ap = active_proc or {}
        merged_tmap = dict(grouped.get(live_key, {}).get("tasks") or {})
        ap_problems = list(ap.get("problems") or [])
        union_ids = set(merged_tmap.keys()) | set(ap_problems)
        if not ap_problems:
            target_problems = list(core_problems) + [pid for pid in merged_tmap if pid not in core_problems]
        else:
            # Preserve canonical sregym-lite ordering across already-done + remaining batch problems
            target_problems = [pid for pid in core_problems if pid in union_ids]
            for pid in list(merged_tmap.keys()) + ap_problems:
                if pid not in target_problems:
                    target_problems.append(pid)

        ordered_live_tasks = []
        current_problem = ""
        current_phase = ""
        phase_elapsed_s = None
        phases_done: list[str] = []
        live_log_key = None
        for pid in target_problems:
            if pid in merged_tmap:
                t = merged_tmap[pid]
                ordered_live_tasks.append(t)
                if t.get("status") == "running" or t.get("phase_active"):
                    current_problem = pid
                    current_phase = t.get("phase") or "running"
                    phase_elapsed_s = t.get("phase_elapsed_s")
                    phases_done = list(t.get("phases_done") or [])
                    live_log_key = t.get("log_key") or live_log_key
            else:
                spec = manifest_meta.get(pid) or {}
                ordered_live_tasks.append({
                    "id": pid,
                    "label": spec.get("label") or pid.replace("_", " "),
                    "app": spec.get("app") or "",
                    "category": spec.get("category") or "",
                    "summary": spec.get("summary") or "",
                    "status": "queued",
                    "phase": "",
                    "diagnosis_passed": None,
                    "diagnosis_score": None,
                    "mitigation_passed": None,
                    "mitigation_reason": None,
                    "ttl_s": None,
                    "ttm_s": None,
                    "secs": None,
                    "steps": None,
                    "in_tokens": None,
                    "cached_tokens": None,
                    "out_tokens": None,
                    "reasoning_tokens": None,
                    "cost_usd": None,
                    "run_status": "queued",
                    "has_trace": False,
                    "has_log": False,
                    "log_key": None,
                })
        if not current_problem and live_srun and live_srun["tasks"]:
            last_t = live_srun["tasks"][-1]
            current_problem = last_t["id"]
            current_phase = last_t.get("phase") or "starting"
            phase_elapsed_s = last_t.get("phase_elapsed_s")
            phases_done = list(last_t.get("phases_done") or [])
            live_log_key = last_t.get("log_key")
        done_cnt = sum(1 for t in ordered_live_tasks if t["status"] in ("pass", "partial", "fail"))
        diag_ok = sum(1 for t in ordered_live_tasks if t.get("diagnosis_passed") is True)
        mit_ok = sum(1 for t in ordered_live_tasks if t.get("mitigation_passed") is True)
        both_ok = sum(1 for t in ordered_live_tasks if t.get("diagnosis_passed") is True and t.get("mitigation_passed") is True)
        done_tasks_live = [t for t in ordered_live_tasks if t["status"] in ("pass", "partial", "fail")]
        ttls = [float(t["ttl_s"]) for t in done_tasks_live if t.get("ttl_s") is not None]
        ttms = [float(t["ttm_s"]) for t in done_tasks_live if t.get("ttm_s") is not None]
        live_obj = {
            "suite": "sregym",
            "active": True,
            "model": live_key[0],
            "run": live_key[1],
            "agent": live_key[2],
            "profile": live_key[3],
            "judge_model": grouped[live_key]["meta"].get("judge_model") or live_key[0],
            "etime": ap.get("etime") or "",
            "done": done_cnt,
            "attempted": done_cnt,
            "total": len(ordered_live_tasks),
            "passed": both_ok,
            "failed": max(0, done_cnt - both_ok),
            "diag_passed": diag_ok,
            "mit_passed": mit_ok,
            "both_passed": both_ok,
            "ttl_avg_s": round(sum(ttls) / len(ttls), 1) if ttls else None,
            "ttm_avg_s": round(sum(ttms) / len(ttms), 1) if ttms else None,
            "current_problem": current_problem,
            "current_phase": current_phase or "initializing",
            "phase_elapsed_s": phase_elapsed_s,
            "phases_done": phases_done,
            "log_key": live_log_key,
            "ts": grouped[live_key]["meta"].get("ts") or "",
            "tasks": ordered_live_tasks,
        }

    return {
        "suite": "sregym",
        "core_problems": core_problems,
        "problems": manifest_meta,
        "leaderboard": leaderboard,
        "live": live_obj,
    }


def _local_gpu_process(pid: int, active: dict) -> dict:
    """Match a worker to the nearest recorded ancestor. Never expose a full command line."""
    app = {"pid": pid, "name": "Unknown process"}
    parent = pid
    for _ in range(12):
        if parent <= 1:
            break
        proc = pathlib.Path("/proc") / str(parent)
        try:
            stat = (proc / "stat").read_text(errors="replace")
            name = stat.split("(", 1)[1].rsplit(")", 1)[0]
            if parent == pid:
                app["name"] = runs.redact(name)
            if name.startswith("python") and "script" not in app:
                try:
                    with (proc / "cmdline").open("rb") as stream:
                        args = stream.read(4096).split(b"\0")[1:]
                    for arg in args:
                        if arg in (b"-c", b"-m") or not arg.startswith(b"-"):
                            base = pathlib.Path(os.fsdecode(arg)).name
                            if re.fullmatch(r"[\w.-]{1,100}\.py", base):
                                app["script"] = runs.redact(base)
                            break
                except OSError:
                    pass
            record = active.get(parent)
            if record and runs.is_alive(record["process"]):
                app["run_id"] = record["id"]
                break
            parent = int(stat.rsplit(")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):
            break
    return app


def _gpu_processes(devices: dict) -> None:
    # nvidia-smi's process_name may contain every command argument. Read the short name from proc instead.
    result = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_gpu_memory", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=3,
    )
    if result.returncode:
        return
    active = {r["process"]["pid"]: r for r in runs.load_all() if r["status"] == "running" and r.get("process")}
    for gpu in devices.values():
        gpu["apps"] = []
    for line in result.stdout.splitlines():
        fields = [s.strip() for s in line.split(",")]
        if len(fields) != 3 or fields[0] not in devices or not fields[1].isdigit():
            continue
        app = _local_gpu_process(int(fields[1]), active)
        app["vram_mb"] = int(fields[2]) if fields[2].isdigit() else None
        devices[fields[0]]["apps"].append(app)
    for gpu in devices.values():
        gpu["apps"].sort(key=lambda a: ("run_id" not in a, -int(a["vram_mb"] or 0), a["pid"]))


def _read_local_rig() -> dict:
    gpu = None
    gpus, devices = [], {}
    try:
        p = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,index,uuid", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3,
        )
        if p.returncode == 0 and p.stdout.strip():
            for ln in p.stdout.strip().splitlines():
                parts = [x.strip() for x in ln.split(",")]
                if len(parts) >= 5:
                    gpus.append({
                        "name": parts[0].replace("NVIDIA GeForce ", ""),
                        "vram_used_mb": int(float(parts[1])),
                        "vram_total_mb": int(float(parts[2])),
                        "util": int(float(parts[3])),
                        "temp": int(round(float(parts[4]))),
                    })
                    if len(parts) >= 7:
                        gpus[-1]["index"] = int(parts[5])
                        devices[parts[6]] = gpus[-1]
            if gpus:
                # Prefer primary inference GPU (highest VRAM, e.g. RTX 5070 Ti)
                gpu = max(gpus, key=lambda g: g["vram_total_mb"])
            if devices:
                _gpu_processes(devices)
    except Exception:
        pass
    mem_used_gb = mem_tot_gb = 0.0
    try:
        mi = {}
        for ln in pathlib.Path("/proc/meminfo").read_text().splitlines():
            k, v = ln.split(":", 1)
            mi[k] = int(v.strip().split()[0])
        mem_tot_gb = round(mi["MemTotal"] / (1024 * 1024), 1)
        mem_used_gb = round((mi["MemTotal"] - mi["MemAvailable"]) / (1024 * 1024), 1)
    except Exception:
        pass
    return {"gpu": gpu, "gpus": gpus, "ram_used_gb": mem_used_gb, "ram_total_gb": mem_tot_gb}


def _parse_atif_trace(traj_path: pathlib.Path, task_id: str, meta: dict | None = None) -> dict:
    """Convert an SREGym ATIF-v1.7 trajectory.json into KILN's standard trace dialog record."""
    traj = json.loads(traj_path.read_text(encoding="utf-8", errors="replace"))
    decoder = json.JSONDecoder()
    msgs = []
    stage_starts = {
        int(s.get("first_step") or 0): str(s.get("stage") or "")
        for s in (((traj.get("extra") or {}).get("sregym") or {}).get("stages") or [])
        if s.get("first_step")
    }
    for st in (traj.get("steps") or []):
        step_id = int(st.get("step_id") or 0)
        if step_id in stage_starts:
            msgs.append({
                "role": "system",
                "name": f"stage · {stage_starts[step_id]}",
                "content": f"--- Stage: {stage_starts[step_id]} (step {step_id}) ---",
            })
        src = str(st.get("source") or "user")
        raw_msg = st.get("message")
        msg_text = raw_msg if isinstance(raw_msg, str) else json.dumps(raw_msg, ensure_ascii=False)
        if src in ("system", "user"):
            msgs.append({"role": src, "content": msg_text[:6000]})
        else:
            thinking = ""
            body = msg_text.strip()
            if body.startswith("{"):
                try:
                    obj, end_idx = decoder.raw_decode(body)
                    if isinstance(obj, dict) and obj.get("type") == "thinking":
                        thinking = str(obj.get("thinking") or "").strip()
                        body = body[end_idx:].strip()
                except Exception:
                    pass
            tcs = []
            call_names: dict[str, str] = {}
            for tc in (st.get("tool_calls") or []):
                cid = str(tc.get("tool_call_id") or "")
                fname = str(tc.get("function_name") or tc.get("name") or "tool")
                if cid:
                    call_names[cid] = fname
                tcs.append({
                    "id": cid,
                    "type": "function",
                    "function": {"name": fname, "arguments": tc.get("arguments")},
                })
            m_extra = (st.get("metrics") or {}).get("extra") or {}
            mname = _sregym_clean_model(str(m_extra.get("model_name") or m_extra.get("model") or ""))
            msgs.append({
                "role": "assistant",
                "model": mname,
                "reasoning_content": thinking,
                "content": body[:6000],
                "tool_calls": tcs,
            })
            for obs in ((st.get("observation") or {}).get("results") or []):
                cid = str(obs.get("source_call_id") or "")
                content = str(obs.get("content") or "").strip()
                msgs.append({
                    "role": "tool",
                    "name": call_names.get(cid, "tool"),
                    "tool_call_id": cid,
                    "content": (content or "(empty output)")[:6000],
                })
    fm = traj.get("final_metrics") or {}
    return {
        "source": "sregym_atif",
        "meta": {**(meta or {}), "schema_version": traj.get("schema_version"), "final_metrics": fm},
        "record": {"id": task_id, "lang": "kubernetes", "suite": "sregym", "messages": msgs},
    }


def _find_sregym_trajectory(problem_id: str, run: str = "", model: str = "") -> tuple[pathlib.Path, dict] | None:
    roots = _sregym_result_roots(_detect_sregym_proc())
    for sregym_res in reversed(_sregym_results_paths()):
        for ln in reversed(sregym_res.read_text(encoding="utf-8", errors="replace").splitlines()):
            if not ln.strip():
                continue
            try:
                r = json.loads(ln)
            except Exception:
                continue
            if r.get("problem") != problem_id:
                continue
            if (run and r.get("run") != run) or (model and _sregym_clean_model(str(r.get("model") or "")) != _sregym_clean_model(model)):
                continue
            art = str(r.get("artifacts_dir") or "").strip("/")
            parts = art.split("/") if art else []
            if len(parts) == 3 and not any(p in ("", ".", "..") for p in parts):
                for root in roots:
                    pdir = root / parts[0] / parts[1] / parts[2]
                    if pdir.is_dir():
                        rdirs = sorted([d for d in pdir.glob("run_*") if d.is_dir()], key=lambda p: p.name)
                        if rdirs and (rdirs[-1] / "trajectory.json").exists():
                            return rdirs[-1] / "trajectory.json", r
    for root in roots:
        try:
            run_cands = [root / run] if (run and "/" not in run and run not in (".", "..") and (root / run).is_dir()) else sorted(
                [d for d in root.iterdir() if d.is_dir() and not d.name.startswith(".")],
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
        except OSError:
            continue
        for rdir in run_cands[:20]:
            try:
                agents = [d for d in sorted(rdir.iterdir()) if d.is_dir() and not d.name.startswith(".")]
            except OSError:
                continue
            for adir in agents:
                pdir = adir / problem_id
                if not pdir.is_dir():
                    continue
                sub = sorted([d for d in pdir.glob("run_*") if d.is_dir()], key=lambda p: p.name)
                if sub and (sub[-1] / "trajectory.json").exists():
                    return sub[-1] / "trajectory.json", {"run": rdir.name, "agent": adir.name, "problem": problem_id}
    return None


def _read_trace_detail(task_id: str, run: str = "", model: str = "", suite: str = "") -> dict:
    """Return full raw turn-by-turn <think>, tool calls, tool outputs, and Qwen4 loss-mask preview."""
    if suite == "sregym":
        hit = _find_sregym_trajectory(task_id, run=run, model=model)
        if hit:
            return _parse_atif_trace(hit[0], task_id, hit[1])
        return {"error": f"SREGym trajectory for {task_id} not found"}
    # An attempt is specific to a teacher and batch. A packed lesson can be a different attempt.
    clean_tid = re.sub(r"#w\d+$", "", task_id)
    base_id = clean_tid.split("__", 1)[0]
    if not (run or model):
        candidates = []
        ds_name = (_read_train_state().get("dataset") or "").strip()
        if ds_name:
            ds_path = pathlib.Path(ds_name) if "/" in ds_name else (TRAIN_DIR / ds_name)
            if ds_path.exists():
                candidates.append(ds_path)
        if SFT_JSONL_PATH.exists() and SFT_JSONL_PATH not in candidates:
            candidates.append(SFT_JSONL_PATH)
        for ds_path in candidates:
            for ln in ds_path.read_text(encoding="utf-8", errors="replace").splitlines():
                if not ln.strip():
                    continue
                try:
                    rec = json.loads(ln)
                    if rec.get("id") in (task_id, clean_tid, base_id):
                        rec["id"] = clean_tid
                        return {"source": "sft_jsonl", "record": rec}
                except Exception:
                    pass
    def _parse_stdout_trace(j: pathlib.Path, meta: dict) -> dict:
        msgs = []
        for jl in j.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                ev = json.loads(jl)
            except Exception:
                continue
            if ev.get("type") != "message_end":
                continue
            m = ev.get("message") or {}
            role = m.get("role")
            if role == "user":
                txt = "\n".join(b.get("text", "") for b in (m.get("content") or []) if isinstance(b, dict) and b.get("type") == "text")
                msgs.append({"role": "user", "content": txt})
            elif role == "assistant":
                th = "\n".join(b.get("thinking", "") for b in (m.get("content") or []) if isinstance(b, dict) and b.get("type") == "thinking")
                tx = "\n".join(b.get("text", "") for b in (m.get("content") or []) if isinstance(b, dict) and b.get("type") == "text")
                tcs = [
                    {"id": b.get("id"), "type": "function", "function": {"name": b.get("name"), "arguments": b.get("arguments")}}
                    for b in (m.get("content") or []) if isinstance(b, dict) and b.get("type") == "toolCall"
                ]
                msgs.append({"role": "assistant", "model": _teacher_id(m), "reasoning_content": th, "content": tx, "tool_calls": tcs})
            elif role == "toolResult":
                txt = "\n".join(b.get("text", "") for b in (m.get("content") or []) if isinstance(b, dict) and b.get("type") == "text")
                msgs.append({"role": "tool", "name": m.get("toolName"), "tool_call_id": m.get("toolCallId"), "content": txt[:6000]})
        return {"source": "raw_workdir", "meta": meta, "record": {"id": task_id, "lang": meta.get("lang") or "python", "messages": msgs}}

    if run:
        for rec in _exam_records():
            for r in runs.read_rows(rec):
                if r["task"] in (task_id, base_id) and r.get("run") == run and model in ("", r.get("model")):
                    j = _row_trace(r, rec)
                    if j is not None:
                        return _parse_stdout_trace(j, r)
    for res_path in (*reversed(_swe26_results_paths()), VAL_RESULTS_PATH, TRAIN_RESULTS_PATH):
        if not res_path.exists():
            continue
        for ln in reversed(res_path.read_text(encoding="utf-8", errors="replace").splitlines()):
            if not ln.strip():
                continue
            try:
                r = json.loads(ln)
            except Exception:
                continue
            if (run and r.get("run") != run) or (model and r.get("model") != model):
                continue
            if r.get("task") in (task_id, base_id):
                j = _row_trace(r)
                if j is not None:
                    return _parse_stdout_trace(j, r)
    if run:
        run_dir = _resolve_swe26_run_dir(model, run, None)
        cand = SWE26_STATE_ROOT / run_dir / base_id / "stdout.jsonl"
        if cand.exists():
            return _parse_stdout_trace(cand, {"model": model, "run": run, "task": base_id, "lang": "python"})
    hit = _find_sregym_trajectory(task_id, run=run, model=model)
    if hit:
        return _parse_atif_trace(hit[0], task_id, hit[1])
    return {"error": f"Task {task_id} not found"}


_FILMSTRIP_CACHE: dict[tuple[str, int, str], dict | None] = {}
_PRIVATE_PATH_RE = re.compile(r"/(?:home|Users)/[^/\s\"'<>]+")


def _extract_filmstrip_from_record(rec: dict, spec: dict, passed_result: dict | None, sample: bool = False) -> dict | None:
    """Build a three-frame lesson strip (failing test, teacher patch, passing test), or None if evidence is incomplete."""
    tid = rec.get("id") or ""
    base = re.sub(r"#w\d+$", "", tid).split("__", 1)[0]
    test_files = spec.get("post_test_files") or spec.get("test_files") or []
    if not test_files:
        return None
    tf = str(test_files[0])
    tf_parts = tf.split("/")
    test_name = "/".join(tf_parts[-2:]) if len(tf_parts) > 1 else tf

    src_set = set(spec.get("src_files") or [])
    msgs = rec.get("messages") or []
    best_patch = None
    seen_edit = False
    fail_detail = None
    pass_detail = None

    def _clean_line(s: str, limit: int = 120) -> str:
        s = re.sub(r"\s+", " ", s.strip())
        if _PRIVATE_PATH_RE.search(s):
            return ""
        return s[:limit]

    def _dedent_diff(raw_lines: list[str]) -> list[str]:
        bodies = [l[2:] for l in raw_lines]
        indents = [len(b) - len(b.lstrip(" ")) for b in bodies if b.strip()]
        trim = min(indents) if indents else 0
        return [f"{l[0]} {l[2 + trim:].rstrip()[:72]}" for l in raw_lines]

    for idx, msg in enumerate(msgs):
        if msg.get("role") != "assistant":
            continue
        for tc in msg.get("tool_calls") or []:
            fn = (tc.get("function") or {}).get("name")
            args = (tc.get("function") or {}).get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = {}
            if fn == "edit" and isinstance(args, dict):
                seen_edit = True
                if any(k in args for k in ("old_string", "new_string", "oldText", "newText")):
                    p = str(args.get("path") or "")
                    if not p or p.startswith("/tmp/"):
                        continue
                    old = [l.rstrip().replace("\t", "  ") for l in str(args.get("old_string") or args.get("oldText") or "").splitlines() if l.strip()]
                    new = [l.rstrip().replace("\t", "  ") for l in str(args.get("new_string") or args.get("newText") or "").splitlines() if l.strip()]
                    old_set, new_set = set(old), set(new)
                    rem = [l for l in old if l not in new_set][:2]
                    add = [l for l in new if l not in old_set][:4]
                    lines = _dedent_diff([f"- {l}" for l in rem] + [f"+ {l}" for l in add])
                    if lines:
                        score = (
                            1 if p in src_set else 0,
                            0 if any(x in p.lower() for x in ("test", "doc")) else 1,
                            1 if (rem and add) else 0,
                            min(len(lines), 5),
                        )
                        if best_patch is None or score > best_patch[0]:
                            best_patch = (score, p, lines[:5])
                elif isinstance(args.get("input"), str):
                    cur_file = ""
                    diff_lines = []
                    for ln in args["input"].splitlines():
                        hm = re.match(r"^\[([^\]#]+)(?:#[^\]]+)?\]$", ln.strip())
                        if hm:
                            cur_file = hm.group(1)
                            continue
                        if not cur_file or cur_file.startswith("/tmp/"):
                            continue
                        if ln.startswith(("+", "-")) and ln[1:].strip():
                            body = ln[1:].strip()
                            if body.startswith((".. [", '"""', "'''", "http://", "https://")):
                                continue
                            diff_lines.append(f"{ln[0]} {ln[1:].rstrip().replace(chr(9), '  ')}")
                    if cur_file and diff_lines:
                        has_code = any(not l[2:].strip().startswith(("#", "//", "*")) for l in diff_lines)
                        score = (
                            1 if cur_file in src_set else 0,
                            0 if any(x in cur_file.lower() for x in ("test", "doc")) else 1,
                            1 if has_code else 0,
                            min(len(diff_lines), 5),
                        )
                        if best_patch is None or score > best_patch[0]:
                            best_patch = (score, cur_file, _dedent_diff(diff_lines[:5]))
            elif fn == "bash" and isinstance(args, dict):
                out = ""
                for m2 in msgs[idx + 1:idx + 10]:
                    if m2.get("role") == "tool" and (not tc.get("id") or m2.get("tool_call_id") == tc.get("id")):
                        out = str(m2.get("content") or "")
                        break
                lines = [l.strip() for l in out.splitlines() if l.strip()]
                if not seen_edit and not fail_detail:
                    for l in lines:
                        if re.search(r"\b(FAILED|FAIL:|AssertionError|panic:|Error:\s+\S|assert\b)", l) and not l.startswith(("fatal: not a git", "jshell>")):
                            cl = _clean_line(l)
                            if cl:
                                fail_detail = cl
                                break
                elif seen_edit:
                    for l in reversed(lines):
                        if re.search(r"(\d+\s+passed|^ok\s+|\bPASS\b|test result: ok|BUILD SUCCESS|^OK(\s*\(|$))", l):
                            cl = _clean_line(l)
                            if cl:
                                pass_detail = cl
                                break

    if not best_patch:
        return None
    if not fail_detail:
        parent = str(spec.get("parent_commit") or "")[:8]
        if parent and spec.get("post_test_files"):
            fail_detail = f"Fails on parent commit {parent}"
        else:
            return None
    if not pass_detail:
        if passed_result and passed_result.get("fail_to_pass") and passed_result.get("pass_to_pass"):
            pass_detail = "Regression and existing tests passed (2/2)"
        else:
            return None

    return {
        "id": base,
        "title": str(spec.get("title") or base),
        "lang": str(spec.get("lang") or rec.get("lang") or ""),
        "test": test_name,
        "fail": fail_detail,
        "patch_file": best_patch[1],
        "patch_lines": best_patch[2],
        "pass": pass_detail,
        "sample": bool(sample),
    }


def _lesson_filmstrip(task_id: str | None, ds_name: str = "") -> dict | None:
    """Return cached 3-frame lesson filmstrip for the active lesson (or sample packed lesson when idle)."""
    candidates = []
    if ds_name:
        p = pathlib.Path(ds_name) if "/" in ds_name else (TRAIN_DIR / ds_name)
        if p.exists():
            candidates.append(p)
    if SFT_JSONL_PATH.exists() and SFT_JSONL_PATH not in candidates:
        candidates.append(SFT_JSONL_PATH)
    if not candidates:
        return None
    ds_path = candidates[0]
    try:
        mtime_ns = ds_path.stat().st_mtime_ns
    except OSError:
        return None

    clean_tid = re.sub(r"#w\d+$", "", task_id or "").strip()
    base_id = clean_tid.split("__", 1)[0] if clean_tid else ""
    cache_key = (str(ds_path), mtime_ns, base_id or "__sample__")
    if cache_key in _FILMSTRIP_CACHE:
        return _FILMSTRIP_CACHE[cache_key]

    mtasks = _load_manifest_tasks()
    passed_map: dict[str, dict] = {}
    if TRAIN_RESULTS_PATH.exists():
        for ln in TRAIN_RESULTS_PATH.read_text(encoding="utf-8", errors="replace").splitlines():
            if not ln.strip():
                continue
            try:
                r = json.loads(ln)
            except Exception:
                continue
            if r.get("passed") and r.get("task"):
                passed_map[str(r["task"])] = r

    result = None
    try:
        with ds_path.open("r", encoding="utf-8", errors="replace") as fh:
            for ln in fh:
                if not ln.strip():
                    continue
                if base_id and base_id not in ln:
                    continue
                try:
                    rec = json.loads(ln)
                except Exception:
                    continue
                rec_id = str(rec.get("id") or "")
                rec_base = re.sub(r"#w\d+$", "", rec_id).split("__", 1)[0]
                if base_id and rec_id not in (task_id, clean_tid, base_id) and rec_base != base_id:
                    continue
                spec = mtasks.get(rec_base) or {}
                fs = _extract_filmstrip_from_record(rec, spec, passed_map.get(rec_base), sample=(not base_id))
                if fs:
                    result = fs
                    break
                if base_id:
                    break
    except OSError:
        result = None

    if len(_FILMSTRIP_CACHE) > 256:
        _FILMSTRIP_CACHE.clear()
    _FILMSTRIP_CACHE[cache_key] = result
    return result


def _open_record(fields: dict, cmd: list[str], pid: int) -> tuple[str | None, object]:
    """Record a job KILN started. Returns the run id and its log, or nothing: a full disk must not stop the job."""
    try:
        run_id = runs.create(**fields, source="kiln", command=shlex.join(cmd), process=runs.process_identity(pid))["id"]
        log = runs.runs_dir() / run_id / "run.log"
        fh = open(os.open(log, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8")
        runs.update(run_id, log=str(log))
    except (OSError, ValueError) as exc:
        print(f"[runs] could not record {fields.get('name')}: {type(exc).__name__}: {exc}", flush=True)
        return None, None
    print(f"[runs] recording {run_id}", flush=True)
    return run_id, fh


def _start_managed(name: str, cmd: list[str], log_path: pathlib.Path, env: dict | None = None, on_line=None, on_exit=None,
                   record: dict | None = None) -> dict:
    """Start a background job. `record` describes it for the run history: kind, name, model, settings, and so on."""
    with PROCS_LOCK:
        prev = PROCS.get(name)
        if prev and prev["proc"].poll() is None:
            return {"ok": False, "error": f"{name} is already running (pid {prev['proc'].pid})"}
        log_path.parent.mkdir(parents=True, exist_ok=True)
        lf = log_path.open("w", encoding="utf-8")
        if name == "colab_vm":
            lf.write("Starting GPU request. Waiting for Colab capacity...\n")
            lf.flush()
        elif name == "runpod_vm":
            lf.write("Starting RunPod pod request...\n")
            lf.flush()
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
            env=env or dict(os.environ),
        )
        PROCS[name] = {"proc": proc, "log_path": str(log_path), "started_at": time.time(), "cmd": " ".join(cmd)}
    run_id, run_log = _open_record(record, cmd, proc.pid) if record else (None, None)

    def _pump():
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                lf.write(line)
                lf.flush()
                if run_log:
                    run_log.write(line)
                    run_log.flush()
                if on_line:
                    try:
                        on_line(line)
                    except Exception:
                        pass
        finally:
            rc = proc.wait()
            lf.close()
            if run_id:
                run_log.close()
                try:
                    print(f"[runs] {run_id} {runs.finish(run_id, rc)['status']} (exit {rc})", flush=True)
                except (OSError, ValueError) as exc:
                    print(f"[runs] could not close {run_id}: {type(exc).__name__}: {exc}", flush=True)
            if on_exit:
                try:
                    on_exit(rc)
                except Exception:
                    pass

    threading.Thread(target=_pump, daemon=True).start()
    return {"ok": True, "pid": proc.pid, "log_path": str(log_path)}


def _stop_managed(name: str) -> dict:
    with PROCS_LOCK:
        info = PROCS.get(name)
        if not info or info["proc"].poll() is not None:
            return {"ok": False, "error": f"{name} not running"}
        os.killpg(info["proc"].pid, signal.SIGTERM)
        return {"ok": True, "terminated_pid": info["proc"].pid}


def _request_gpu(body: dict) -> dict:
    acc = body.get("accelerator", "WATERFALL")
    if acc == "WATERFALL":
        targets = [{"accelerator": key.split(":")[0], "variant": "GPU", "shape": key.split(":")[1]}
                   for key in TRAIN_DEVICES]
        target = ["--targets-json", json.dumps(targets)]
    else:
        target = ["--accelerator", acc, "--shape", body.get("shape", "hm" if acc == "A100" else "st")]
    cmd = [str(COLAB_PY), str(HERE / "request_gpu.py"), str(COLABLLM_SCRIPTS), *target,
           "--retries", str(body.get("retries", 1)), "--backoff", str(body.get("backoff", 10)),
           "--max-backoff", "45", "--backoff-mode", "exponential"]

    def allocated(line):
        if line.startswith("REQ_OK "):
            with PROCS_LOCK:
                PROCS["colab_vm"]["endpoint"] = json.loads(line[7:])["endpoint"]
            _refresh_colab_cache(force=True)

    return _start_managed("colab_vm", cmd, LOGS_DIR / "colab-vm.log", on_line=allocated,
                          on_exit=lambda rc: _refresh_colab_cache(force=True))


def _request_runpod(body: dict) -> dict:
    cmd = [
        sys.executable, "-u", str(HERE / "runpod_gpu.py"), "request",
        "--gpu-id", str(body.get("gpu_id") or "WATERFALL"),
        "--cloud", str(body.get("cloud") or "SECURE"),
        "--image", str(body.get("image") or runpod_gpu.RUNPOD_DEFAULT_IMAGE),
        "--min-ram-gb", str(int(body.get("min_ram_gb") or 96)),
        "--disk-gb", str(int(body.get("disk_gb") or 50)),
        "--volume-gb", str(int(body.get("volume_gb") or 140)),
        "--stop-after-hours", str(float(body.get("stop_after_hours") or 4.0)),
        "--retries", str(int(body.get("retries") or 1)),
        "--backoff", str(int(body.get("backoff") or 10)),
    ]
    if body.get("name"):
        cmd += ["--name", str(body["name"])]
    env = {**os.environ, "KILN_RUN_ID": body["run_id"]} if body.get("run_id") else None

    def on_line(line: str) -> None:
        if line.startswith("REQ_OK "):
            try:
                info = json.loads(line[7:])
                with PROCS_LOCK:
                    if "runpod_vm" in PROCS:
                        PROCS["runpod_vm"]["endpoint"] = info.get("endpoint")
            except Exception:
                pass
            _refresh_runpod_cache(force=True)
        elif "SSH_READY!" in line or line.startswith("RUNPOD_READY "):
            _refresh_runpod_cache(force=True)

    return _start_managed("runpod_vm", cmd, LOGS_DIR / "runpod-vm.log", env=env, on_line=on_line,
                          on_exit=lambda rc: _refresh_runpod_cache(force=True))


def _launch_runpod_training(cfg: dict, rp_state: dict | None = None) -> dict:
    """Upload trainer + dataset to an active RunPod pod via SSH/SCP, run LoRA training, download adapter."""
    if rp_state is None:
        rp_state = _refresh_runpod_cache(force=True)
    if not rp_state.get("configured"):
        return {"ok": False, "error": "Connect your RunPod API key before starting RunPod training."}
    if rp_state.get("error"):
        return {"ok": False, "error": rp_state["error"]}
    running_pods = [p for p in (rp_state.get("pods") or []) if p.get("status") == "RUNNING"]
    wanted_id = str(cfg.get("pod_id") or "").strip()
    candidates = [p for p in running_pods if not wanted_id or p["id"] == wanted_id]
    if len(candidates) != 1:
        return {"ok": False, "error": "Select one running RunPod pod before starting training."}
    pod = candidates[0]

    if not SFT_JSONL_PATH.exists():
        subprocess.run(_export_sft_cmd(), check=False)
    if not SFT_JSONL_PATH.exists():
        return {"ok": False, "error": f"No exported {SFT_JSONL_PATH.name} yet"}

    base_model_raw = str(cfg.get("base_model") or "Qwen/Qwen4-35B-A3B").strip()
    is_inkling = "inkling" in base_model_raw.lower()
    base_model = (
        base_model_raw if ("/" in base_model_raw) else ("nokeepai/Inkling-2-Mini-Unbound" if is_inkling else "Qwen/Qwen4-35B-A3B")
    )
    revision = str(cfg.get("revision") or "").strip()
    rslora = bool(cfg.get("rslora", False))
    dataset_override = str(cfg.get("dataset_path") or "").strip()
    local_dataset = pathlib.Path(dataset_override) if dataset_override else SFT_JSONL_PATH
    if not local_dataset.exists():
        return {"ok": False, "error": f"Dataset not found: {local_dataset}"}
    simpo_override = str(cfg.get("simpo_dataset") or "").strip()
    local_simpo = pathlib.Path(simpo_override) if simpo_override and pathlib.Path(simpo_override).exists() else None
    local_trainer = TRAIN_DIR / ("train_lora_inkling.py" if is_inkling else "train_lora.py")
    max_seq = int(cfg.get("max_seq_len", 4096 if is_inkling else 16384))
    epochs = int(cfg.get("epochs", 1 if is_inkling else 2))
    lr = str(cfg.get("lr") or "5e-5")
    rank = int(cfg.get("rank") or 32)
    alpha = int(cfg.get("alpha") or (64 if is_inkling else 32))
    grad_accum = int(cfg.get("grad_accum", 8 if is_inkling else 4))
    auto_stop = bool(cfg.get("auto_stop", False))
    run_label = str(cfg.get("run_label") or "").strip()
    tag_prefix = run_label or (f"inkling2-{TEACHER_TAG}" if is_inkling else f"qwen4-{TEACHER_TAG}")
    run_tag = time.strftime(f"{tag_prefix}-runpod-%Y%m%d-%H%M")
    out_local = ADAPTERS_DIR / run_tag
    out_local.mkdir(parents=True, exist_ok=True)
    log_path = LOGS_DIR / "runpod-train.log"

    cmd = [
        sys.executable, "-u", str(HERE / "runpod_gpu.py"), "train",
        "--pod-id", pod["id"],
        "--trainer", str(local_trainer),
        "--dataset", str(local_dataset),
        "--output-dir", str(out_local),
        "--base-model", base_model,
        "--max-seq-len", str(max_seq),
        "--epochs", str(epochs),
        "--lr", lr,
        "--rank", str(rank),
        "--alpha", str(alpha),
        "--grad-accum", str(grad_accum),
    ]
    if local_simpo:
        cmd += ["--pref-dataset", str(local_simpo)]
    if revision:
        cmd += ["--revision", revision]
    if rslora:
        cmd += ["--rslora"]
    if auto_stop:
        cmd += ["--auto-stop"]

    with TRAIN_METRICS_LOCK:
        TRAIN_METRICS.clear()
        TRAIN_METRICS.update(_new_train_metrics(
            status="running",
            external=False,
            provider="runpod",
            pod_id=pod["id"],
            endpoint=pod["id"],
            gpu_name=pod.get("gpu_short") or pod.get("gpu_id"),
            cost_per_hour_usd=pod.get("cost_per_hour"),
            base_model=base_model,
            ram_ple_gb=0.0 if is_inkling else 41.0,
            dataset=str(local_dataset),
            log_file=str(log_path),
            log_source="runpod_train",
            started_at=time.time(),
            last_line=f"Launching RunPod BF16 LoRA pipeline on {pod['id']}...",
            output_adapter=str(out_local / "adapter_bf16.safetensors"),
        ))

    def _on_line(line: str) -> None:
        with TRAIN_METRICS_LOCK:
            _apply_train_line(TRAIN_METRICS, line)

    def _on_exit(rc: int) -> None:
        with TRAIN_METRICS_LOCK:
            if TRAIN_METRICS.get("status") == "running":
                TRAIN_METRICS["status"] = "completed" if rc == 0 else "error"
            _save_state(TRAIN_HISTORY, TRAIN_METRICS)
        _refresh_runpod_cache(force=True)

    return _start_managed("runpod_train", cmd, log_path, on_line=_on_line, on_exit=_on_exit, record={
        "kind": "train", "name": run_tag, "model": base_model, "out_dir": str(out_local), "pod_id": pod["id"],
        "settings": {"dataset": str(local_dataset), "max_seq_len": max_seq, "epochs": epochs, "lr": lr, "rank": rank,
                     "alpha": alpha, "grad_accum": grad_accum, "rslora": rslora}})


def _start_compute(path: str, body: dict) -> dict:
    if path == "/api/runpod/request":
        with PROCS_LOCK:
            if any(k in PROCS and PROCS[k]["proc"].poll() is None for k in ("runpod_vm", "runpod_train")):
                return {"ok": False, "error": "A RunPod pod request or training run is already in progress."}
        rp = _refresh_runpod_cache(force=True)
        if not rp.get("configured"):
            return {"ok": False, "error": "Connect your RunPod API key first."}
        if rp.get("error"):
            return {"ok": False, "error": rp["error"]}
        shortfall = _runpod_shortfall(body, rp)
        if shortfall:
            allowed = body.get("allow_low_balance") is True
            print(f"[runpod] launch {'allowed' if allowed else 'refused'}: {shortfall}", flush=True)
            if not allowed:
                return {"ok": False, "error": shortfall, "needs": "allow_low_balance"}
        return _request_runpod(body)

    if path == "/api/train/start" and body.get("backend") == "runpod":
        with PROCS_LOCK:
            if any(k in PROCS and PROCS[k]["proc"].poll() is None for k in ("runpod_vm", "runpod_train", "g4_train")):
                return {"ok": False, "error": "A GPU request or training run is already in progress."}
        if _read_train_state().get("status") == "running":
            return {"ok": False, "error": "An external training run is already active."}
        return _launch_runpod_training(body)

    with PROCS_LOCK:
        if any(k in PROCS and PROCS[k]["proc"].poll() is None for k in ("colab_vm", "g4_train", "runpod_train")):
            return {"ok": False, "error": "A GPU request or training run is already in progress."}
    if path == "/api/train/start" and _read_train_state().get("status") == "running":
        return {"ok": False, "error": "An external training run is already active."}
    compute = _compute_state()
    if compute["busy"]:
        return {"ok": False, "error": "Finish the current ColabLLM session or pending request first."}
    account = _refresh_colab_cache(force=True)
    if account["error"]:
        return {"ok": False, "error": "Could not verify Colab sessions. Refresh before retrying."}
    if path == "/api/colab/request":
        if account["assignments"]:
            return {"ok": False, "error": "A VM is already assigned. Manage it before requesting another."}
        return _request_gpu(body)

    if path == "/api/train/start":
        return _launch_g4_training(body, account)
    endpoint = body.get("endpoint")
    session = next((s for s in account["sessions"] if s["endpoint"] == endpoint), None)

    device = f"{body['accelerator']}:{body.get('shape', 'hm' if body['accelerator'] == 'A100' else 'st')}"
    if not compute["connected"] or not any(r["id"] == body["recipe"] and r["device"] == device
                                           for r in compute["recipes"]):
        return {"ok": False, "error": "Check ColabLLM and select a compatible model."}
    if (endpoint and (not session or session["device"] != device)) or (not endpoint and account["assignments"]):
        return {"ok": False, "error": "Colab assignments changed. Review the session before starting."}
    result = _model_control("select", {"recipe": body["recipe"], "endpoint": endpoint, "confirm": True})
    if not result.get("ok"):
        return {"ok": False, "error": "Insufficient compute units." if result.get("code") == "budget"
                else "Launch not confirmed. Check ColabLLM before retrying."}
    return {"ok": True, "message": "Model launch accepted"}


def _launch_g4_training(cfg: dict, account: dict | None = None) -> dict:
    """Upload sft_kimi_polyglot.jsonl + train_lora.py to live Colab G4, run training, stream loss, download adapter."""
    if account is None:
        account = _refresh_colab_cache(force=True)
    candidates = [s for s in account["sessions"] if not cfg.get("endpoint") or cfg["endpoint"] == s["endpoint"]]
    if len(candidates) != 1 or candidates[0]["device"] not in TRAIN_DEVICES:
        return {"ok": False, "error": "Training requires a G4, H100 or A100 High-RAM session."}
    machine = candidates[0]
    accelerator, shape = machine["device"].split(":")
    if not SFT_JSONL_PATH.exists():
        # Auto-export first
        subprocess.run(_export_sft_cmd(), check=False)
    if not SFT_JSONL_PATH.exists():
        return {"ok": False, "error": f"No exported {SFT_JSONL_PATH.name} yet"}

    session = (cfg.get("session") or "kiln-g4").strip()
    base_model_raw = str(cfg.get("base_model") or "Qwen/Qwen4-35B-A3B").strip()
    is_inkling = "inkling" in base_model_raw.lower()
    base_model = (
        base_model_raw if ("/" in base_model_raw) else ("nokeepai/Inkling-2-Mini-Unbound" if is_inkling else "Qwen/Qwen4-35B-A3B")
    )
    revision = str(cfg.get("revision") or "").strip()
    rslora = bool(cfg.get("rslora", False))
    dataset_override = str(cfg.get("dataset_path") or "").strip()
    local_dataset = pathlib.Path(dataset_override) if dataset_override else SFT_JSONL_PATH
    if not local_dataset.exists():
        return {"ok": False, "error": f"Dataset not found: {local_dataset}"}
    simpo_override = str(cfg.get("simpo_dataset") or "").strip()
    local_simpo = pathlib.Path(simpo_override) if simpo_override and pathlib.Path(simpo_override).exists() else None
    local_trainer = TRAIN_DIR / ("train_lora_inkling.py" if is_inkling else "train_lora.py")
    remote_trainer = "/content/train_lora_inkling.py" if is_inkling else "/content/train_lora.py"
    remote_out = "/content/out-inkling" if is_inkling else "/content/out-qwen4"
    max_seq = int(cfg.get("max_seq_len", 4096 if is_inkling else 16384))
    epochs = int(cfg.get("epochs", 1 if is_inkling else 2))
    lr = str(cfg.get("lr") or "5e-5")
    rank = int(cfg.get("rank") or 32)
    alpha = int(cfg.get("alpha") or (64 if is_inkling else 32))
    grad_accum = int(cfg.get("grad_accum", 8 if is_inkling else 4))
    auto_stop = bool(cfg.get("auto_stop", False))
    run_label = str(cfg.get("run_label") or "").strip()
    tag_prefix = run_label or (f"inkling2-{TEACHER_TAG}" if is_inkling else f"qwen4-{TEACHER_TAG}")
    run_tag = time.strftime(f"{tag_prefix}-%Y%m%d-%H%M")
    out_local = ADAPTERS_DIR / run_tag
    out_local.mkdir(parents=True, exist_ok=True)
    log_path = LOGS_DIR / "g4-train.log"

    # Write remote Python runner scripts locally so `colab exec -s <session> --timeout 0 -f <file>` works reliably
    prep_py = STATE_DIR / "g4_step1_prep.py"
    prep_py.write_text(
        "import os, shutil, subprocess, sys\n"
        "os.environ['HF_XET_HIGH_PERFORMANCE'] = '1'\n"
        "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '-U', "
        "'transformers>=5.27.1', 'safetensors', 'accelerate', 'huggingface_hub', 'sentencepiece', 'tiktoken', 'xgrammar'])\n"
        "free_gb = shutil.disk_usage('/content').free / (1024**3)\n"
        "import torch, transformers\n"
        "print(f'GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB | disk_free={free_gb:.1f} GB | transformers={transformers.__version__}', flush=True)\n",
        encoding="utf-8",
    )
    remote_dataset = f"/content/{local_dataset.name}"
    remote_simpo = f"/content/{local_simpo.name}" if local_simpo else ""
    extra_cmd = []
    if revision:
        extra_cmd += ["--revision", revision]
    if rslora:
        extra_cmd += ["--rslora"]
    if local_simpo:
        extra_cmd += ["--simpo-dataset", remote_simpo]
    train_exec_py = STATE_DIR / "g4_step3_train.py"
    train_exec_py.write_text(
        "import os, subprocess, sys\n"
        "env = dict(os.environ)\n"
        "env['HF_XET_HIGH_PERFORMANCE'] = '1'\n"
        "env['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'\n"
        f"cmd = [sys.executable, '-u', {remote_trainer!r}, "
        f"'--base-model', {base_model!r}, "
        f"'--dataset', {remote_dataset!r}, "
        f"'--output-dir', {remote_out!r}, "
        f"'--max-seq-len', '{max_seq}', "
        f"'--epochs', '{epochs}', "
        f"'--lr', {lr!r}, "
        f"'--rank', '{rank}', "
        f"'--alpha', '{alpha}', "
        f"'--grad-accum', '{grad_accum}'] + {extra_cmd!r}\n"
        "p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)\n"
        "for line in p.stdout:\n"
        "    print(line, end='', flush=True)\n"
        "sys.exit(p.wait())\n",
        encoding="utf-8",
    )

    colab_py = str(COLAB_PY if COLAB_PY.exists() else sys.executable)
    restore_py = COLABLLM_SCRIPTS / "restore.py"
    # Bind training to the reviewed assignment, never whichever VM is listed first.
    adopt_block = shlex.join([colab_py, str(restore_py), "-n", session, "--endpoint", machine["endpoint"],
                              "--accelerator", accelerator, "--shape", shape, "--min-vram-gib", "70"]) + "\n"

    finish = ('echo "Stopping Colab session"; "$COLAB" stop -s "$SESSION"' if auto_stop
              else 'echo "Keeping Colab VM alive (auto_stop=false)"')
    quote = shlex.quote
    simpo_upload = f'"$COLAB" upload -s "$SESSION" {quote(str(local_simpo))} {quote(remote_simpo)}\n' if local_simpo else ""
    script = f"""#!/usr/bin/env bash
set -euo pipefail
COLAB={quote(str(COLAB_BIN))}
SESSION={quote(session)}
echo "=== [0/5] Adopting / verifying Colab {accelerator} session ($SESSION) ==="
{adopt_block}
echo "=== [1/5] Installing transformers/safetensors/accelerate on Colab {accelerator} ==="
"$COLAB" exec -s "$SESSION" --timeout 0 -f {quote(str(prep_py))}
echo "=== [2/5] Uploading {local_trainer.name} + {local_dataset.name} ==="
"$COLAB" upload -s "$SESSION" {quote(str(local_trainer))} {remote_trainer}
"$COLAB" upload -s "$SESSION" {quote(str(local_dataset))} {quote(remote_dataset)}
{simpo_upload}echo "=== [3/5] Running BF16 LoRA training ({base_model} rev={revision or 'main'} | r={rank}, alpha={alpha}, rslora={rslora}, max_seq={max_seq}, epochs={epochs}, lr={lr}, ga={grad_accum}) ==="
"$COLAB" exec -s "$SESSION" --timeout 0 -f {quote(str(train_exec_py))}
echo "=== [4/5] Downloading finished adapter_bf16.safetensors + PEFT files ==="
OUT={quote(str(out_local))}
"$COLAB" download -s "$SESSION" {remote_out}/adapter_bf16.safetensors "$OUT/adapter_bf16.safetensors"
"$COLAB" download -s "$SESSION" {remote_out}/adapter_model.safetensors "$OUT/adapter_model.safetensors"
"$COLAB" download -s "$SESSION" {remote_out}/adapter_config.json "$OUT/adapter_config.json"
"$COLAB" download -s "$SESSION" {remote_out}/sft_final/adapter_bf16.safetensors "$OUT/sft_final_adapter_bf16.safetensors" || true
"$COLAB" download -s "$SESSION" {remote_out}/epoch_1/adapter_bf16.safetensors "$OUT/epoch1_adapter_bf16.safetensors" || true
"$COLAB" download -s "$SESSION" {remote_out}/epoch_2/adapter_bf16.safetensors "$OUT/epoch2_adapter_bf16.safetensors" || true
echo "ADAPTER_READY $OUT/adapter_bf16.safetensors"
{finish}
echo "=== G4 FOUNDRY JOB COMPLETE ==="
"""
    runner = STATE_DIR / "run_g4_train.sh"
    runner.write_text(script, encoding="utf-8")
    os.chmod(runner, 0o755)

    with TRAIN_METRICS_LOCK:
        TRAIN_METRICS.clear()
        TRAIN_METRICS.update(_new_train_metrics(
            status="running",
            external=False,
            base_model=base_model,
            ram_ple_gb=0.0 if is_inkling else 41.0,
            dataset=str(local_dataset),
            started_at=time.time(),
            last_line="Launching G4 BF16 LoRA pipeline...",
            output_adapter=str(out_local / "adapter_bf16.safetensors"),
        ))

    def _on_line(line: str) -> None:
        with TRAIN_METRICS_LOCK:
            _apply_train_line(TRAIN_METRICS, line)
    def _on_exit(rc: int) -> None:
        with TRAIN_METRICS_LOCK:
            if TRAIN_METRICS.get("status") == "running":
                TRAIN_METRICS["status"] = "completed" if rc == 0 else "error"
            _save_state(TRAIN_HISTORY, TRAIN_METRICS)

    return _start_managed("g4_train", [str(runner)], log_path, on_line=_on_line, on_exit=_on_exit, record={
        "kind": "train", "name": run_tag, "model": base_model, "out_dir": str(out_local),
        "settings": {"dataset": str(local_dataset), "max_seq_len": max_seq, "epochs": epochs, "lr": lr, "rank": rank,
                     "alpha": alpha, "grad_accum": grad_accum, "rslora": rslora}})


_MICRO_LESSON = re.compile(r"\bMICRO\s.*?\bstep=\s*(\d+)/\d+\s+lesson=(\S+)")


def _lesson_steps(path: pathlib.Path | None, lesson_id: str) -> list[int]:
    """Steps whose microbatches included a lesson, read from the whole training log."""
    base = re.sub(r"#w\d+$", "", lesson_id).split("__", 1)[0]
    steps: set[int] = set()
    if not path or not base:
        return []
    try:
        with path.open(encoding="utf-8", errors="replace") as fh:
            for ln in fh:
                m = _MICRO_LESSON.search(ln)
                if m and re.sub(r"#w\d+$", "", m.group(2)).split("__", 1)[0] == base:
                    steps.add(int(m.group(1)))
    except OSError:
        return []
    return sorted(steps)


def _resolve_log_source(source: str) -> pathlib.Path | None:
    if source.startswith("run:"):
        rec = runs.load(source[4:])
        return _run_log(rec) if rec else None
    if source == "harvest":
        # Check UI harvest log first, then optional external task log glob
        ui_log = LOGS_DIR / "harvest.log"
        if ui_log.exists():
            return ui_log
        if EXTERNAL_LOG_GLOB:
            cands = sorted(glob.glob(os.path.expanduser(EXTERNAL_LOG_GLOB)), key=os.path.getmtime, reverse=True)
            for c in cands[:8]:
                try:
                    head = pathlib.Path(c).read_text(errors="replace")[:400]
                    if "already-verified train tasks" in head or "swe26-train/harvest" in head or "Cloning" in head:
                        return pathlib.Path(c)
                except Exception:
                    pass
        return None
    if source == "collect_proxy":
        plogs = sorted(TRAIN_STATE_ROOT.glob("proxy-*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
        return plogs[0] if plogs else None
    if source == "collect_batch":
        ui_log = LOGS_DIR / "collect.log"
        if ui_log.exists():
            return ui_log
        if EXTERNAL_LOG_GLOB:
            cands = sorted(glob.glob(os.path.expanduser(EXTERNAL_LOG_GLOB)), key=os.path.getmtime, reverse=True)
            for c in cands[:8]:
                try:
                    head = pathlib.Path(c).read_text(errors="replace")[:300]
                    if "Collecting " in head and "budget_cap=" in head:
                        return pathlib.Path(c)
                except Exception:
                    pass
        return None
    if source == "train":
        lf = _read_train_state().get("log_file")
        if lf:
            p = pathlib.Path(lf)
            if p.exists():
                return p
        cands = _train_log_candidates()
        return cands[0][1] if cands else None
    if source == "runpod_train":
        rp_logs = [p for prov, p in _train_log_candidates() if prov == "runpod"]
        if rp_logs:
            rp_logs.sort(key=lambda x: x.stat().st_mtime if x.exists() else 0, reverse=True)
            return rp_logs[0]
        return None
    if source == "runpod_vm":
        p = LOGS_DIR / "runpod-vm.log"
        return p if p.exists() else None
    if source == "g4_train":
        p = LOGS_DIR / "g4-train.log"
        return p if p.exists() else None
    if source == "colab_vm":
        p = LOGS_DIR / "colab-vm.log"
        return p if p.exists() else None
    if source.startswith("worker:"):
        # Stream specific task stdout.jsonl formatted cleanly
        tid = source.split(":", 1)[1]
        for w in _scan_active_workers():
            if f"{w['run']}/{w['task']}" == tid:
                return pathlib.Path(w["stdout_path"])
    if source.startswith("exam:"):
        run_seg, _, task_seg = source.split(":", 1)[1].partition("/")
        for root in _exam_roots():
            cand = root / run_seg / task_seg / "stdout.jsonl"
            if run_seg and task_seg and cand.exists() and root.resolve() in cand.resolve().parents:
                return cand
    if source.startswith("val:"):
        tid = source.split(":", 1)[1]
        for w in _scan_active_workers(state_root=VAL_STATE_ROOT):
            if f"{w['run']}/{w['task']}" == tid:
                return pathlib.Path(w["stdout_path"])
        if "/" in tid:
            run_seg, task_seg = tid.split("/", 1)
            cand = VAL_STATE_ROOT / run_seg / task_seg / "stdout.jsonl"
            if cand.exists() and VAL_STATE_ROOT in cand.resolve().parents:
                return cand
    if source.startswith("sregym:"):
        tid = source.split(":", 1)[1].strip("/")
        parts = tid.split("/")
        if len(parts) == 3 and not any(p in ("", ".", "..") for p in parts):
            for root in _sregym_result_roots(_detect_sregym_proc()):
                pdir = root / parts[0] / parts[1] / parts[2]
                try:
                    resolved = pdir.resolve()
                    if not resolved.is_dir() or root.resolve() not in resolved.parents:
                        continue
                except OSError:
                    continue
                rdirs = sorted([d for d in resolved.glob("run_*") if d.is_dir()], key=lambda p: p.name)
                if rdirs:
                    omp_log = rdirs[-1] / "omp.jsonl"
                    if omp_log.exists() and os.access(omp_log, os.R_OK):
                        return omp_log
                    drv = rdirs[-1] / "driver.log"
                    if drv.exists() and os.access(drv, os.R_OK):
                        return drv
                    slogs = sorted(rdirs[-1].glob("sregym_*.log"), key=lambda p: p.stat().st_mtime)
                    if slogs and os.access(slogs[-1], os.R_OK):
                        return slogs[-1]
                # Check live staging dir .runtime/<agent>/anon_* when readable (omp / non-Stratus mid-run)
                rt_dir = _find_sregym_runtime_dir(resolved.parent.parent, parts[1])
                if rt_dir is not None:
                    for cand_name in ("omp.jsonl", "driver.log"):
                        cpath = rt_dir / cand_name
                        if cpath.exists() and os.access(cpath, os.R_OK):
                            return cpath
                    rt_slogs = sorted(rt_dir.glob("sregym_*.log"), key=lambda p: p.stat().st_mtime)
                    if rt_slogs and os.access(rt_slogs[-1], os.R_OK):
                        return rt_slogs[-1]
                pfiles = sorted(resolved.glob("phases_attempt*.jsonl"), key=lambda p: p.name)
                if pfiles and os.access(pfiles[-1], os.R_OK):
                    return pfiles[-1]
    return None


_RAW_TAIL_CACHE: dict[tuple[str, int], tuple[int, int, list[dict]]] = {}


def _format_raw_tail(path: pathlib.Path, source: str, max_lines: int = 80) -> list[dict]:
    """Return structured log events from a raw log or omp stdout.jsonl / omp.jsonl."""
    if not path or not path.exists():
        return []
    out = []
    if path.name in ("stdout.jsonl", "omp.jsonl"):
        try:
            st = path.stat()
        except OSError:
            return []
        ckey = (str(path), max_lines)
        cached = _RAW_TAIL_CACHE.get(ckey)
        if cached and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
            return list(cached[2])
        live_think = ""
        live_text = ""
        try:
            with path.open("r", encoding="utf-8", errors="replace") as fh:
                for ln in fh:
                    if '"message_end"' in ln:
                        live_think = ""
                        live_text = ""
                        try:
                            ev = json.loads(ln)
                        except Exception:
                            continue
                        if ev.get("type") != "message_end":
                            continue
                        m = ev.get("message") or {}
                        r = m.get("role")
                        if r == "assistant":
                            for b in (m.get("content") or []):
                                if not isinstance(b, dict):
                                    continue
                                bt = b.get("type")
                                if bt == "thinking":
                                    th = (b.get("thinking") or "").strip()
                                    if th:
                                        out.append({"kind": "think", "text": f"THINK {th[-360:]}"})
                                elif bt == "toolCall":
                                    out.append({"kind": "tool", "text": f"{b.get('name')}({json.dumps(b.get('arguments') or {})[:180]})"})
                                elif bt == "text":
                                    tx = (b.get("text") or "").strip()
                                    if tx:
                                        out.append({"kind": "text", "text": f"ANSWER {tx[-320:]}"})
                        elif r == "toolResult":
                            tx = "\n".join(b.get("text", "") for b in (m.get("content") or []) if isinstance(b, dict) and b.get("type") == "text")
                            out.append({"kind": "result", "text": f"[{m.get('toolName')}] {tx.strip()[:220]}"})
                    elif '"thinking_delta"' in ln:
                        try:
                            d = ((json.loads(ln).get("assistantMessageEvent") or {}).get("delta") or "")
                            if d:
                                live_think = (live_think + d)[-360:]
                        except Exception:
                            pass
                    elif '"text_delta"' in ln:
                        try:
                            d = ((json.loads(ln).get("assistantMessageEvent") or {}).get("delta") or "")
                            if d:
                                live_text = (live_text + d)[-320:]
                        except Exception:
                            pass
        except OSError:
            return []
        if live_think.strip():
            out.append({"kind": "think", "text": f"THINK {live_think.strip()}"})
        if live_text.strip():
            out.append({"kind": "text", "text": f"ANSWER {live_text.strip()}"})
        res = out[-max_lines:]
        _RAW_TAIL_CACHE[ckey] = (st.st_mtime_ns, st.st_size, res)
        return list(res)
        if live_think.strip():
            out.append({"kind": "think", "text": f"THINK {live_think.strip()}"})
        if live_text.strip():
            out.append({"kind": "text", "text": f"ANSWER {live_text.strip()}"})
        return out[-max_lines:]
    elif path.name.startswith("phases_attempt") and path.suffix == ".jsonl":
        try:
            for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
                if not ln.strip():
                    continue
                ev = json.loads(ln)
                ts_s = str(ev.get("ts") or "")
                hhmm = ts_s[11:19] if len(ts_s) >= 19 else ""
                phase = ev.get("phase") or "phase"
                kind = ev.get("event") or ""
                dur = f" ({float(ev['duration_s']):.1f}s)" if ev.get("duration_s") is not None else ""
                outcome = f" · {ev['outcome']}" if ev.get("outcome") else ""
                prefix = f"[{hhmm}] " if hhmm else ""
                out.append({"kind": "phase", "text": f"{prefix}{phase} {kind}{outcome}{dur}"})
        except Exception:
            return []
        return out[-max_lines:]
    else:
        with path.open("rb") as stream:
            stream.seek(max(0, path.stat().st_size - 65536))
            raw = stream.read(65536).decode("utf-8", errors="replace").replace("\r", "\n")
        raw_lines = [l.strip() for l in raw.splitlines() if l.strip() and not any(x in l for x in ("Receiving objects:", "Resolving deltas:", "Counting objects:", "Compressing objects:"))]
        lines = []
        for l in raw_lines:
            bar_m = re.match(r"^(Fetching \d+ files:|Loading weights:|Loading checkpoint shards:)", l)
            if bar_m and lines and lines[-1].startswith(bar_m.group(1)):
                lines[-1] = l
            else:
                lines.append(l)
        for l in lines[-max_lines:]:
            l = runs.redact(l)
            kind = "log"
            if ("VERIFIED" in l or "PASS" in l or "OK 200" in l or "ADAPTER_READY" in l
                    or l.startswith("[SAVED]") or l.startswith("[colab]")
                    or "SSH_READY" in l or "PROVISIONED " in l or "RUNPOD_READY" in l
                    or "[downloaded]" in l or "[uploaded]" in l):
                kind = "ok"
            elif "FAIL" in l or "ERR" in l or "RETRY" in l:
                kind = "warn"
            elif ("===" in l or "ep=" in l or l.startswith("SIMPO ") or l.startswith("DPO ")
                  or l.startswith("Fetching ") or l.startswith("Loading weights:")
                  or l.startswith("Loading checkpoint shards:")):
                kind = "accent"
            out.append({"kind": kind, "text": l if l.startswith("REQ_") else l[:260]})
        return out


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class FoundryHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _json(self, code: int, payload: dict):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _calling_run(self) -> str | None:
        """The run whose process sent this request, when `kiln run` started it."""
        pid = runs.socket_owner(self.client_address[1], listening=False)
        run_id = runs.process_env(pid, "KILN_RUN_ID") if pid else None
        return run_id if run_id and runs.load(run_id) else None

    def _trusted_host(self) -> bool:
        address, port = self.connection.getsockname()[:2]
        hosts = {address}
        if address.startswith("127."):
            hosts.add("localhost")
        return self.headers.get("Host") in {f"{host}:{port}" for host in hosts}

    def _answer(self, handle):
        """Run one request. An unexpected error becomes a 500 with its name, not a dropped connection."""
        try:
            handle()
        except (BrokenPipeError, ConnectionResetError):
            pass  # the browser left
        except Exception as exc:
            print(f"[http] {self.command} {self.path.split('?')[0]} failed\n{traceback.format_exc()}", flush=True)
            self._json(500, {"ok": False, "error": f"KILN hit an unexpected error ({type(exc).__name__}). See the service log."})

    def do_GET(self):
        self._answer(self._get)

    def do_POST(self):
        self._answer(self._post)

    def _get(self):
        if not self._trusted_host():
            return self._json(403, {"error": "Use the console's local address"})
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path in ("/", "/index.html"):
            html = (HERE / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Security-Policy", "frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
            self.send_header("Content-Length", str(len(html)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(html)
            return

        if path == "/api/state":
            # `refresh=1` is what scripts send, `force_colab=1` what the page sends. Both ask for a live check.
            wait = any(qs.get(k, ["0"])[0] == "1" for k in ("refresh", "force_colab"))
            self._json(200, _read_state_payload(wait))
            return

        if path == "/api/exams":
            self._json(200, _read_exams())
            return

        if path == "/api/runs":
            self._json(200, {**_read_runs_state(), "runs": [_run_view(r) for r in runs.load_all()]})
            return

        if path.startswith("/api/runs/"):
            detail = _run_detail(urllib.parse.unquote(path[len("/api/runs/"):]))
            self._json(200 if detail else 404, detail or {"error": "No such run"})
            return

        if path == "/api/logs":
            src = qs.get("source", ["collect_batch"])[0]
            if src == "colabllm":
                self._json(200, {"source": src, "path": "http://127.0.0.1:3020/control/status", "events": _colabllm_log_events(max_lines=90)})
                return
            p = _resolve_log_source(src)
            events = _format_raw_tail(p, src, max_lines=90) if p else []
            self._json(200, {"source": src, "path": str(p) if p else None, "events": events})
            return

        if path == "/api/lesson/steps":
            src = qs.get("source", ["g4_train"])[0]
            lesson = qs.get("id", [""])[0]
            self._json(200, {"id": lesson, "source": src, "steps": _lesson_steps(_resolve_log_source(src), lesson)})
            return

        if path.startswith("/api/trace/"):
            tid = urllib.parse.unquote(path[len("/api/trace/"):])
            self._json(200, _read_trace_detail(tid, qs.get("run", [""])[0], qs.get("model", [""])[0], qs.get("suite", [""])[0]))
            return

        if path == "/api/stream":
            # Server-Sent Events live stream of state heartbeat + selected raw log
            src = qs.get("source", ["collect_batch"])[0]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            try:
                last_sig = ""
                for _ in range(180):
                    p = _resolve_log_source(src)
                    evs = _format_raw_tail(p, src, max_lines=70) if p else []
                    sig = f"{p}:{len(evs)}:{evs[-1]['text'][:40] if evs else ''}"
                    if sig != last_sig:
                        last_sig = sig
                        payload = json.dumps({"source": src, "path": str(p) if p else None, "events": evs})
                        self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    time.sleep(1.5)
            except (BrokenPipeError, ConnectionResetError):
                pass
            return

        self._json(404, {"error": "not found"})

    def _post(self):
        if (not self._trusted_host() or self.headers.get("Origin") != "http://" + self.headers["Host"]
                or self.headers.get("X-Kiln-Control") != "1"):
            return self._json(403, {"ok": False, "error": "Use the local KILN console"})
        if self.headers.get_content_type() != "application/json":
            return self._json(415, {"ok": False, "error": "Expected JSON"})
        path = urllib.parse.urlsplit(self.path).path
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 16384:
                raise ValueError
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise ValueError
            _validate_control(path, body)
        except (ValueError, TypeError, OverflowError, RecursionError):
            return self._json(400, {"ok": False, "error": "Check action settings and required confirmation."})
        model = "inkling" if body.get("base_model") == "thinkingmachines/Inkling-2-Mini" else "qwen4"
        is_runpod_train = path == "/api/train/start" and body.get("backend") == "runpod"
        needs = {"/api/harvest/start": "harvest", "/api/collect/start": "collect",
                 "/api/export/run": "pack", "/api/colab/request": "gpu",
                 "/api/runpod/request": "runpod",
                 "/api/train/start": (model + "_trainer") if is_runpod_train else model}
        missing = _missing_tools()
        required = list(missing.get(needs.get(path), []))
        if is_runpod_train:
            required += missing.get("runpod", [])
        elif path in ("/api/train/start", "/api/colab/model"):
            required += missing.get("gpu", [])
        if path == "/api/train/start" and not SFT_JSONL_PATH.is_file():
            required += missing.get("pack", [])
        if required:
            return self._json(409, {"ok": False, "error": "Setup required: " + ", ".join(required)})
        try:
            self._control(path, body)
        except (OSError, subprocess.SubprocessError):
            self._json(502, {"ok": False, "error": "Could not run the local tool. Check setup and logs."})

    def _control(self, path: str, body: dict):

        if path == "/api/export/run":
            p = subprocess.run(_export_sft_cmd(), capture_output=True, text=True, timeout=120)
            if p.returncode:
                print(p.stderr, file=sys.stderr)
                return self._json(422, {"ok": False, "error": "Packing failed. Check the server terminal."})
            self._json(200, {"ok": True, "message": "Packed verified lessons", "curate": _read_curate_state()})
            return

        if path == "/api/harvest/start":
            per_repo = int(body.get("per_repo") or 20)
            min_lines = int(body.get("min_lines") or 25)
            workers = int(body.get("workers") or 2)
            since = str(body.get("since") or "2026-10-15")
            cmd = [
                sys.executable, str(TRAIN_DIR / "harvest.py"),
                "--per-repo", str(per_repo), "--min-lines", str(min_lines),
                "--since", since, "--workers", str(workers),
            ]
            self._json(200, _start_managed("harvest", cmd, LOGS_DIR / "harvest.log", record={
                "kind": "harvest", "name": "harvest", "settings": {"per_repo": per_repo, "min_lines": min_lines, "since": since}}))
            return

        if path == "/api/harvest/stop":
            self._json(200, _stop_managed("harvest"))
            return

        if path == "/api/collect/start":
            model = str(body.get("model") or "kimi-k3.1-pro")
            label = str(body.get("label") or f"{model}-max")
            run_name = str(body.get("run") or time.strftime("foundry-%Y%m%d-%H%M"))
            workers = int(body.get("workers") or 6)
            budget = float(body.get("max_total_usd") or 20.0)
            cmd = [
                sys.executable, str(TRAIN_DIR / "collect.py"),
                "--model", model, "--label", label, "--run", run_name,
                "--thinking", str(body.get("thinking") or "max"),
                "--workers", str(workers),
                "--max-total-usd", f"{budget:.2f}",
            ]
            if "deepseek" in model.lower():
                cmd += ["--cost-in", "0.08", "--cost-out", "0.24", "--cost-cache-read", "0.006", "--cost-cache-write", "0.08", "--strip-old-reasoning"]
            self._json(200, _start_managed("collect", cmd, LOGS_DIR / "collect.log", record={
                "kind": "collect", "name": run_name, "model": label, "results": [str(TRAIN_RESULTS_PATH)],
                "settings": {"thinking": str(body.get("thinking") or "max"), "workers": workers, "budget_usd": budget}}))
            return

        if path == "/api/collect/stop":
            self._json(200, _stop_managed("collect"))
            return

        if path in ("/api/colab/request", "/api/colab/model", "/api/train/start", "/api/runpod/request"):
            body["run_id"] = self._calling_run()  # never the caller's word for it
            with COMPUTE_LOCK:
                result = _start_compute(path, body)
            return self._json(200 if result["ok"] else 409, result)

        if path == "/api/runpod/key":
            if body.get("clear") is True:
                removed = runpod_gpu.clear_api_key(STATE_DIR)
                _forget_runpod_reading()
                _refresh_runpod_cache(force=True)
                self._json(200, {"ok": True, "configured": bool(runpod_gpu.resolve_api_key(STATE_DIR)[0]),
                                 "message": "Saved RunPod key cleared." if removed else "No saved RunPod key file to remove."})
                return
            key = str(body.get("api_key") or "").strip()
            code, resp = runpod_gpu.api_call(key, "GET", "/pods", timeout=20)
            if code != 200 or not isinstance(resp, dict):
                return self._json(401, {"ok": False, "error": f"RunPod rejected this API key (HTTP {code}). Check the token and permissions."})
            runpod_gpu.save_api_key(key, STATE_DIR)
            _forget_runpod_reading()
            rp = _refresh_runpod_cache(force=True)
            self._json(200, {"ok": True, "configured": True,
                             "message": f"RunPod connected ({len(rp.get('pods') or [])} pod(s)). Key saved locally with 0600 permissions."})
            return

        if path == "/api/runpod/request/stop":
            self._json(200, _stop_managed("runpod_vm"))
            return

        if path == "/api/runpod/watchdog":
            with RUNPOD_CACHE_LOCK:
                if "idle_timeout_min" in body:
                    RUNPOD_CACHE["idle_timeout_min"] = max(1, min(240, int(body["idle_timeout_min"])))
                if "watchdog_enabled" in body:
                    RUNPOD_CACHE["watchdog_enabled"] = bool(body["watchdog_enabled"])
                if RUNPOD_CACHE.get("idle_since"):
                    RUNPOD_CACHE["idle_since"] = time.time()
                res = {
                    "ok": True,
                    "idle_timeout_min": RUNPOD_CACHE["idle_timeout_min"],
                    "watchdog_enabled": RUNPOD_CACHE["watchdog_enabled"],
                    "message": f"RunPod idle auto-stop {'enabled (' + str(RUNPOD_CACHE['idle_timeout_min']) + ' min)' if RUNPOD_CACHE['watchdog_enabled'] else 'disabled'}",
                }
                saved = _read_state(IDLE_SETTINGS)
                saved["runpod_idle_timeout_min"] = res["idle_timeout_min"]
                saved["runpod_watchdog_enabled"] = res["watchdog_enabled"]
                _save_state(IDLE_SETTINGS, saved)
            self._json(200, res)
            return

        if path == "/api/runpod/terminate":
            api_key, _ = runpod_gpu.resolve_api_key(STATE_DIR)
            if not api_key:
                return self._json(409, {"ok": False, "error": "RunPod API key not configured."})
            pod_id = str(body.get("pod_id") or "").strip()
            if pod_id:
                ok, code, detail = runpod_gpu.terminate_pod(api_key, pod_id)
                if ok:
                    _mark_pods_gone([pod_id])
                _refresh_runpod_cache(force=True)
                if not ok:
                    return self._json(502, {"ok": False, "error": f"Failed to terminate pod {pod_id} (HTTP {code})."})
                self._json(200, {"ok": True, "message": f"Pod {pod_id} termination requested (HTTP {code}). Verify billing in RunPod."})
                return
            if body.get("all") is True:
                rp = _refresh_runpod_cache(force=True)
                if rp.get("error"):
                    return self._json(502, {"ok": False, "error": f"KILN can't list your pods right now, so nothing was deleted. {rp['error']}"})
                # A stopped pod can hold files someone kept on purpose, so deleting those takes its own flag.
                states = runpod_gpu.ACTIVE_STATES + (runpod_gpu.STOPPED_STATES if body.get("include_stopped") is True else ())
                ids = [p["id"] for p in rp["pods"] if p.get("status") in states]
                failed_ids = []
                for pid in ids:
                    ok, _code, _detail = runpod_gpu.terminate_pod(api_key, pid)
                    if not ok:
                        failed_ids.append(pid)
                _mark_pods_gone([pid for pid in ids if pid not in failed_ids])
                _refresh_runpod_cache(force=True)
                if failed_ids:
                    return self._json(502, {"ok": False, "error": f"Could not terminate: {', '.join(failed_ids)}"})
                self._json(200, {"ok": True, "message": f"Terminated {len(ids)} RunPod pod(s). Verify billing in RunPod."})
                return
            return self._json(400, {"ok": False, "error": "Specify pod_id or all: true."})

        if path == "/api/colab/model/stop":
            with COMPUTE_LOCK:
                compute = _compute_state()
                if not compute["active"] or not body.get("recipe") or compute["selected"] != body["recipe"]:
                    return self._json(409, {"ok": False, "error": "Model session changed. Refresh first."})
                if not _model_control("stop", {"reason": "manual"}).get("ok"):
                    return self._json(502, {"ok": False, "error": "Check shutdown in ColabLLM."})
            return self._json(200, {"ok": True, "message": "Stopping model and VM. Verify billing in Colab."})

        if path == "/api/colab/request/stop":
            self._json(200, _stop_managed("colab_vm"))
            return

        if path == "/api/colab/watchdog":
            with COLAB_CACHE_LOCK:
                if "idle_timeout_min" in body:
                    COLAB_CACHE["idle_timeout_min"] = max(1, min(240, int(body["idle_timeout_min"])))
                if "watchdog_enabled" in body:
                    COLAB_CACHE["watchdog_enabled"] = bool(body["watchdog_enabled"])
                # Reset idle clock when user updates timeout
                if COLAB_CACHE.get("idle_since"):
                    COLAB_CACHE["idle_since"] = time.time()
                res = {
                    "ok": True,
                    "idle_timeout_min": COLAB_CACHE["idle_timeout_min"],
                    "watchdog_enabled": COLAB_CACHE["watchdog_enabled"],
                    "message": f"Idle auto-stop {'enabled (' + str(COLAB_CACHE['idle_timeout_min']) + ' min)' if COLAB_CACHE['watchdog_enabled'] else 'disabled'}",
                }
                saved = _read_state(IDLE_SETTINGS)
                saved["idle_timeout_min"] = res["idle_timeout_min"]
                saved["watchdog_enabled"] = res["watchdog_enabled"]
                _save_state(IDLE_SETTINGS, saved)
            self._json(200, res)
            return

        if path == "/api/colab/terminate":
            ep = str(body.get("endpoint") or "").strip()
            if ep:
                if not COLAB_PY.is_file() or not (COLABLLM_SCRIPTS / "colab_vm.py").is_file():
                    return self._json(409, {"ok": False, "error": "Colab tools unavailable"})
                p = subprocess.run([str(COLAB_PY), str(COLABLLM_SCRIPTS / "colab_vm.py"), "terminate", "--endpoint", ep], capture_output=True, text=True, timeout=25)
                if p.returncode:
                    return self._json(502, {"ok": False, "error": "Termination failed. Check Colab."})
            else:
                if not (COLAB_BIN.is_file() or COLAB_PY.is_file()):
                    return self._json(409, {"ok": False, "error": "Colab tools unavailable"})
                _terminate_all_colab_vms()
            _refresh_colab_cache(force=True)
            self._json(200, {"ok": True, "message": "Shutdown requested. Verify billing in Colab."})
            return

        if path == "/api/runs/stop":
            result = _stop_run(str(body.get("run") or ""))
            return self._json(200 if result["ok"] else 409, result)

        if path == "/api/train/stop":
            with PROCS_LOCK:
                rp_running = bool(PROCS.get("runpod_train") and PROCS["runpod_train"]["proc"].poll() is None)
            self._json(200, _stop_managed("runpod_train" if rp_running else "g4_train"))
            return

        self._json(404, {"error": "unknown endpoint"})


def main() -> None:
    ap = argparse.ArgumentParser(description="KILN — End-to-End Agentic LoRA Distillation Command Center")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=3030)
    args = ap.parse_args()
    for stage, tools in _missing_tools().items():
        print(f"Setup required for {stage}: {', '.join(tools)}. See README.", file=sys.stderr)

    # Take the first Colab and RunPod readings, then keep checking. The same loops stop idle GPUs.
    threading.Thread(target=_refresh_colab_cache, kwargs={"force": True}, daemon=True).start()
    threading.Thread(target=_colab_idle_watchdog_loop, daemon=True).start()
    threading.Thread(target=_refresh_runpod_cache, kwargs={"force": True}, daemon=True).start()
    threading.Thread(target=_runpod_idle_watchdog_loop, daemon=True).start()

    srv = ThreadingHTTPServer((args.host, args.port), FoundryHandler)
    print(f"KILN Command Center listening on http://{args.host}:{args.port}/", flush=True)

    def _sig(*_):
        threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)
    try:
        srv.serve_forever()
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
