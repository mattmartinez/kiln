#!/usr/bin/env python3
"""Pure-stdlib RunPod REST API v2 backend and CLI runner for KILN.

Supports listing/inspecting pods, checking prepaid balance, provisioning GPU pods
with direct SSH + a server-side stopAt time, terminating pods, and running LoRA
training jobs over SSH/SCP with zero third-party Python dependencies.
"""
from __future__ import annotations

import argparse
import datetime
import http.client
import json
import os
import pathlib
import re
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

API_BASE = "https://api.runpod.io/v2"
RUNPOD_DEFAULT_IMAGE = "runpod/pytorch:3.1.0-cu1281-torch2121-ubuntu2404"
RUNPOD_MIN_CUDA = "12.8"

# Curated 80-96 GB GPU catalog for RunPod Pods.
# Pricing values are reference estimates; live billing rate always comes from GET /v2/pods/{id}.
RUNPOD_GPUS: list[dict] = [
    {
        "id": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
        "short": "RTX PRO 6000 Blackwell Server",
        "memory": 96,
        "min_ram": 96,
        "secure_usd": 2.69,
        "community_usd": 1.69,
        "train": True,
    },
    {
        "id": "NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
        "short": "RTX PRO 6000 Blackwell Workstation",
        "memory": 96,
        "min_ram": 96,
        "secure_usd": 2.79,
        "community_usd": 1.89,
        "train": True,
    },
    {
        "id": "NVIDIA A100-SXM4-80GB",
        "short": "A100 SXM4 80GB",
        "memory": 80,
        "min_ram": 96,
        "secure_usd": 2.19,
        "community_usd": 1.39,
        "train": True,
    },
    {
        "id": "NVIDIA H100 80GB HBM3",
        "short": "H100 80GB HBM3",
        "memory": 80,
        "min_ram": 96,
        "secure_usd": 2.99,
        "community_usd": 2.39,
        "train": True,
    },
    {
        "id": "NVIDIA H100 NVL",
        "short": "H100 NVL",
        "memory": 94,
        "min_ram": 96,
        "secure_usd": 3.19,
        "community_usd": 2.59,
        "train": True,
    },
]

RUNPOD_GPU_BY_ID: dict[str, dict] = {g["id"]: g for g in RUNPOD_GPUS}
RUNPOD_WATERFALL_IDS: tuple[str, ...] = (
    "NVIDIA RTX PRO 6000 Blackwell Server Edition",
    "NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
    "NVIDIA A100-SXM4-80GB",
    "NVIDIA H100 80GB HBM3",
    "NVIDIA H100 NVL",
)

# Pod states in the v2 API. TERMINATED pods are gone and cost nothing.
ACTIVE_STATES = ("PROVISIONING", "STARTING", "RUNNING")
STOPPED_STATES = ("EXITED", "ERROR")
# USD per GB per month. A stopped pod keeps its volume and pays double for it.
DISK_RUNNING_USD = 0.10
VOLUME_STOPPED_USD = 0.20
HOURS_PER_MONTH = 720  # what RunPod's bills come out to

KEY_REDACT_RE = re.compile(r"\brpa_[A-Za-z0-9_-]{8,}\b")


def hourly_cost(pod: dict) -> float:
    """What a pod costs right now, disks included. RunPod reports the compute rate even when the pod is stopped."""
    volume = float(pod.get("volume_gb") or 0)
    if pod.get("status") in ACTIVE_STATES:
        disks = float(pod.get("disk_gb") or 0) + volume
        return float(pod.get("cost_per_hour") or 0.0) + disks * DISK_RUNNING_USD / HOURS_PER_MONTH
    if pod.get("status") in STOPPED_STATES:
        return volume * VOLUME_STOPPED_USD / HOURS_PER_MONTH
    return 0.0


def launch_rate(gpu_id: str, cloud: str, disk_gb: int, volume_gb: int) -> float:
    """Highest hourly cost a launch can end up with, including its disks. Auto may land on any GPU in its list."""
    ids = RUNPOD_WATERFALL_IDS if gpu_id == "WATERFALL" else (gpu_id,)
    price = max(RUNPOD_GPU_BY_ID[i]["community_usd" if cloud == "COMMUNITY" else "secure_usd"] for i in ids)
    return price + (disk_gb + volume_gb) * DISK_RUNNING_USD / HOURS_PER_MONTH


def default_state_dir() -> pathlib.Path:
    return pathlib.Path(os.environ.get("KILN_STATE_DIR", str(pathlib.Path.home() / ".local" / "state" / "kiln")))


def _read_key_file(path: pathlib.Path) -> str:
    try:
        if path.is_file():
            return path.read_text(encoding="utf-8").strip()
    except OSError:
        pass
    return ""


def resolve_api_key(state_dir: pathlib.Path | None = None) -> tuple[str, str | None]:
    """Return (api_key, source_label) without ever printing the key."""
    for env_name in ("KILN_RUNPOD_API_KEY", "RUNPOD_API_KEY"):
        val = (os.environ.get(env_name) or "").strip()
        if val:
            return val, f"env:{env_name}"
    for env_file in ("KILN_RUNPOD_KEY_FILE", "RUNPOD_API_KEY_FILE"):
        p = (os.environ.get(env_file) or "").strip()
        if p:
            val = _read_key_file(pathlib.Path(p).expanduser())
            if val:
                return val, f"file:{env_file}"
    sdir = state_dir or default_state_dir()
    for path, label in (
        (sdir / "runpod-api-key", "state"),
        (pathlib.Path.home() / ".config" / "kiln" / "runpod-api-key", "config"),
    ):
        val = _read_key_file(path)
        if val:
            return val, label
    return "", None


def save_api_key(api_key: str, state_dir: pathlib.Path | None = None) -> pathlib.Path:
    sdir = state_dir or default_state_dir()
    sdir.mkdir(parents=True, exist_ok=True)
    target = sdir / "runpod-api-key"
    tmp = sdir / ".runpod-api-key.tmp"
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(api_key.strip() + "\n")
    except Exception:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    os.chmod(tmp, 0o600)
    tmp.replace(target)
    return target


def clear_api_key(state_dir: pathlib.Path | None = None) -> bool:
    sdir = state_dir or default_state_dir()
    target = sdir / "runpod-api-key"
    if target.exists():
        target.unlink()
        return True
    return False


def find_ssh_keypair(state_dir: pathlib.Path | None = None) -> tuple[pathlib.Path, pathlib.Path] | None:
    """Locate an existing SSH private/public keypair for RunPod direct SSH."""
    sdir = state_dir or default_state_dir()
    candidates: list[pathlib.Path] = []
    env_key = (os.environ.get("KILN_RUNPOD_SSH_KEY") or "").strip()
    if env_key:
        candidates.append(pathlib.Path(env_key).expanduser())
    candidates.extend([
        sdir / "runpod_ed25519",
        pathlib.Path.home() / ".ssh" / "runpod_v3_ephemeral_ed25519",
        pathlib.Path.home() / ".ssh" / "id_ed25519",
    ])
    for priv in candidates:
        pub = pathlib.Path(str(priv) + ".pub")
        if priv.is_file() and pub.is_file():
            return priv, pub
    return None


def ensure_ssh_keypair(state_dir: pathlib.Path | None = None) -> tuple[pathlib.Path, pathlib.Path]:
    found = find_ssh_keypair(state_dir)
    if found:
        return found
    sdir = state_dir or default_state_dir()
    sdir.mkdir(parents=True, exist_ok=True)
    priv = sdir / "runpod_ed25519"
    pub = pathlib.Path(str(priv) + ".pub")
    subprocess.run(
        ["ssh-keygen", "-t", "ed25519", "-N", "", "-C", "kiln-runpod", "-f", str(priv)],
        check=True,
        capture_output=True,
        text=True,
    )
    os.chmod(priv, 0o600)
    return priv, pub


def api_call(api_key: str, method: str, path: str, body: dict | None = None, timeout: int = 25) -> tuple[int, dict | str]:
    """Return (HTTP status, body). Status 0 means no answer arrived, so a change may or may not have happened."""
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {
        "Authorization": f"Bearer {api_key}",
        "User-Agent": "kiln-runpod/1.0",
    }
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(f"{API_BASE}{path}", data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                return resp.status, json.loads(raw) if raw.strip() else {}
            except ValueError:
                return resp.status, raw
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            return exc.code, json.loads(raw) if raw.strip() else {}
        except ValueError:
            return exc.code, KEY_REDACT_RE.sub("[redacted]", raw)
    except (OSError, http.client.HTTPException) as exc:
        # Covers refused and dropped connections, timeouts, and replies cut short.
        return 0, str(getattr(exc, "reason", None) or exc) or type(exc).__name__


def _sanitize_pod(raw: dict) -> dict:
    gpu = raw.get("gpu") if isinstance(raw.get("gpu"), dict) else {}
    ssh = raw.get("ssh") if isinstance(raw.get("ssh"), dict) else {}
    direct = ssh.get("direct") if isinstance(ssh.get("direct"), dict) else None
    proxy = ssh.get("proxy") if isinstance(ssh.get("proxy"), dict) else None
    runtime = raw.get("runtime") if isinstance(raw.get("runtime"), dict) else None
    rt_out = None
    if runtime:
        gpus_rt = runtime.get("gpus") if isinstance(runtime.get("gpus"), list) else []
        rt_out = {
            "uptime_s": runtime.get("uptime"),
            "cpu_util": (runtime.get("cpu") or {}).get("util") if isinstance(runtime.get("cpu"), dict) else None,
            "mem_util": (runtime.get("memory") or {}).get("util") if isinstance(runtime.get("memory"), dict) else None,
            "gpu_util": max((int(g.get("util") or 0) for g in gpus_rt if isinstance(g, dict)), default=None),
            "gpu_mem_util": max((int(g.get("memoryUtil") or 0) for g in gpus_rt if isinstance(g, dict)), default=None),
        }
    gpu_id = str(gpu.get("id") or "")
    cat = RUNPOD_GPU_BY_ID.get(gpu_id)
    cost = raw.get("cost")
    try:
        cost_f = round(float(cost), 4) if cost is not None else None
    except (TypeError, ValueError):
        cost_f = None
    mounts = raw.get("mounts") if isinstance(raw.get("mounts"), dict) else {}
    persistent = mounts.get("persistent") if isinstance(mounts.get("persistent"), dict) else {}
    pod = {
        "id": str(raw.get("id") or ""),
        "name": str(raw.get("name") or raw.get("id") or ""),
        "status": str(raw.get("status") or "UNKNOWN"),
        "cloud": str(raw.get("cloud") or ""),
        "cost_per_hour": cost_f,
        "datacenter": str(raw.get("dataCenterId") or ""),
        "gpu_id": gpu_id,
        "gpu_short": cat["short"] if cat else gpu_id,
        "gpu_count": int(gpu.get("count") or 1),
        "gpu_vram_gb": cat["memory"] if cat else None,
        "ram_gb": gpu.get("memory"),
        "vcpu_count": gpu.get("vcpuCount"),
        "image": str(raw.get("image") or ""),
        "disk_gb": raw.get("disk"),
        "volume_gb": persistent.get("size"),
        "volume_path": persistent.get("path"),
        "created_at": raw.get("createdAt"),
        "started_at": raw.get("startedAt"),
        "stop_at": raw.get("stopAt"),
        "ssh_direct": (
            {
                "host": str(direct["host"]),
                "port": int(direct["port"]),
                "username": str(direct.get("username") or "root"),
                "command": str(direct.get("command") or f"ssh {direct.get('username') or 'root'}@{direct['host']} -p {direct['port']}"),
            }
            if direct and direct.get("host") and direct.get("port")
            else None
        ),
        "ssh_proxy": (
            {
                "command": str(proxy.get("command") or ""),
            }
            if proxy and proxy.get("command")
            else None
        ),
        "runtime": rt_out,
        "trainable": True,
    }
    pod["hourly_usd"] = round(hourly_cost(pod), 6) if cost_f is not None or pod["status"] in STOPPED_STATES else None
    return pod


def fetch_account_state(api_key: str) -> dict:
    """Query GET /v2/pods, GET /v2/pods/{id} for each pod, and GET /v2/billing/balance."""
    code, resp = api_call(api_key, "GET", "/pods", timeout=20)
    if code != 200 or not isinstance(resp, dict):
        detail = ""
        if isinstance(resp, dict):
            detail = str(resp.get("detail") or resp.get("title") or resp.get("error") or "")
        elif isinstance(resp, str):
            detail = resp[:140]
        return {
            "ok": False,
            "error": (f"RunPod API error (HTTP {code})" if code else "RunPod did not answer") + (f": {detail}" if detail else ""),
            "pods": [],
            "balance_usd": None,
            "billing_mode": None,
        }
    raw_pods = resp.get("pods") if isinstance(resp.get("pods"), list) else []
    pods: list[dict] = []
    for item in raw_pods:
        if not isinstance(item, dict) or not item.get("id") or item.get("status") == "TERMINATED":
            continue
        pid = str(item["id"])
        # Past the eighth pod, show what the list says instead of making a call for each.
        dcode, detail = api_call(api_key, "GET", f"/pods/{pid}", timeout=15) if len(pods) < 8 else (0, "")
        if dcode == 200 and isinstance(detail, dict) and detail.get("id"):
            pods.append(_sanitize_pod(detail))
        else:
            # The list has no telemetry. Say so, or a failed lookup looks like a busy pod.
            pods.append({**_sanitize_pod(item), "partial": True})

    balance_usd = None
    billing_mode = None
    balance_error = None
    bcode, bresp = api_call(api_key, "GET", "/billing/balance", timeout=15)
    if bcode == 200 and isinstance(bresp, dict):
        amt = bresp.get("balanceAmount")
        try:
            balance_usd = round(float(amt), 2) if amt is not None else None
        except (TypeError, ValueError):
            balance_usd = None
        billing_mode = bresp.get("billingMode")
    if balance_usd is None:
        balance_error = f"Balance check failed (HTTP {bcode})" if bcode != 200 else "RunPod sent no balance"

    return {
        "ok": True,
        "error": None,
        "pods": pods,
        "balance_usd": balance_usd,
        "balance_error": balance_error,
        "billing_mode": billing_mode,
    }


def terminate_pod(api_key: str, pod_id: str, retries: int = 4) -> tuple[bool, int, str]:
    last_code = 0
    last_msg = ""
    for attempt in range(1, retries + 1):
        code, resp = api_call(api_key, "DELETE", f"/pods/{pod_id}", timeout=25)
        last_code = code
        last_msg = resp if isinstance(resp, str) else json.dumps(resp)[:160]
        if code in (200, 202, 204, 404):
            return True, code, "terminated" if code != 404 else "already terminated"
        if attempt < retries:
            time.sleep(2)
    return False, last_code, last_msg


def _ssh_base_args(priv_key: pathlib.Path, host: str, port: int, user: str = "root") -> list[str]:
    return [
        "-i", str(priv_key),
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "IdentitiesOnly=yes",
        "-o", "BatchMode=yes",
        "-o", "ServerAliveInterval=30",
        "-o", "ServerAliveCountMax=6",
        "-o", "ConnectTimeout=15",
        "-p", str(port),
        f"{user}@{host}",
    ]


def _run_ssh(priv_key: pathlib.Path, host: str, port: int, remote_cmd: str, user: str = "root", check: bool = True) -> int:
    cmd = ["ssh", *_ssh_base_args(priv_key, host, port, user), remote_cmd]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if check and rc != 0:
        raise RuntimeError(f"Remote SSH command failed (rc={rc})")
    return rc


def _scp_upload(priv_key: pathlib.Path, host: str, port: int, local_path: pathlib.Path, remote_path: str, user: str = "root") -> None:
    cmd = [
        "scp",
        "-i", str(priv_key),
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "IdentitiesOnly=yes",
        "-o", "BatchMode=yes",
        "-P", str(port),
        str(local_path),
        f"{user}@{host}:{remote_path}",
    ]
    subprocess.run(cmd, check=True)


def _scp_download(priv_key: pathlib.Path, host: str, port: int, remote_path: str, local_path: pathlib.Path,
                  user: str = "root", required: bool = True) -> bool:
    cmd = [
        "scp",
        "-i", str(priv_key),
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "IdentitiesOnly=yes",
        "-o", "BatchMode=yes",
        "-P", str(port),
        f"{user}@{host}:{remote_path}",
        str(local_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        if required:
            raise RuntimeError(f"Failed downloading {remote_path}: {res.stderr.strip()}")
        print(f"  [optional-skip] {remote_path}", flush=True)
        return False
    sz = local_path.stat().st_size if local_path.exists() else 0
    print(f"  [downloaded] {local_path.name} ({sz / 1e6:.2f} MB)", flush=True)
    return True


def _wait_for_pod_ssh(api_key: str, pod_id: str, priv_key: pathlib.Path, max_polls: int = 90) -> tuple[str, int, str]:
    ssh_host = ""
    ssh_port = 0
    ssh_user = "root"
    for poll in range(1, max_polls + 1):
        code, pod = api_call(api_key, "GET", f"/pods/{pod_id}", timeout=20)
        if code == 200 and isinstance(pod, dict):
            status = pod.get("status")
            direct = (pod.get("ssh") or {}).get("direct")
            if poll == 1 or poll % 4 == 0 or (status == "RUNNING" and direct):
                print(
                    f"  poll={poll} status={status} cost={pod.get('cost')} direct={direct}",
                    flush=True,
                )
            if status == "RUNNING" and isinstance(direct, dict) and direct.get("host") and direct.get("port"):
                ssh_host = str(direct["host"])
                ssh_port = int(direct["port"])
                ssh_user = str(direct.get("username") or "root")
                break
            if status in ("EXITED", "ERROR", "TERMINATED"):
                raise RuntimeError(f"Pod {pod_id} entered terminal status {status}")
        time.sleep(5)
    if not ssh_host or not ssh_port:
        raise RuntimeError(f"Timed out waiting for direct SSH on RunPod pod {pod_id}")

    print(f"  Direct SSH endpoint: {ssh_user}@{ssh_host}:{ssh_port} — waiting for sshd...", flush=True)
    for _ in range(36):
        res = subprocess.run(
            ["ssh", *_ssh_base_args(priv_key, ssh_host, ssh_port, ssh_user), "echo SSH_READY"],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0 and "SSH_READY" in res.stdout:
            print("  SSH_READY!", flush=True)
            return ssh_host, ssh_port, ssh_user
        time.sleep(5)
    raise RuntimeError(f"SSH did not become reachable at {ssh_host}:{ssh_port}")


def _pod_ids(api_key: str, name: str | None = None) -> set[str] | None:
    """Ids of the account's pods, or None when the list can't be read."""
    code, resp = api_call(api_key, "GET", "/pods", timeout=20)
    if code != 200 or not isinstance(resp, dict) or not isinstance(resp.get("pods"), list):
        return None
    return {str(p["id"]) for p in resp["pods"] if isinstance(p, dict) and p.get("id") and (name is None or p.get("name") == name)}


def _find_unanswered_pod(api_key: str, name: str, known: set[str]) -> tuple[bool, str | None]:
    """After a launch got no answer, look for the pod it may have created. Returns (list was readable, pod id)."""
    readable = False
    for _ in range(4):
        time.sleep(5)
        ids = _pod_ids(api_key, name)
        if ids is None:
            continue
        readable = True
        new = sorted(ids - known)
        if new:
            return True, new[0]
    return readable, None


def _link_to_run(pod_id: str) -> None:
    """Book the pod to the run that asked for it. KILN's server and `kiln run` both pass its id in KILN_RUN_ID."""
    run_id = os.environ.get("KILN_RUN_ID")
    if not run_id:
        return
    import runs
    try:
        runs.update(run_id, pod_id=pod_id)
        print(f"  Linked to run {run_id}", flush=True)
    except (OSError, ValueError) as exc:
        print(f"  Could not link this pod to run {run_id}: {exc}", flush=True)


def _cmd_request(args: argparse.Namespace) -> int:
    api_key, _ = resolve_api_key()
    if not api_key:
        print("ERROR: RunPod API key is not configured.", flush=True)
        return 2
    priv_key, pub_key_path = ensure_ssh_keypair()
    pub_key = pub_key_path.read_text(encoding="utf-8").strip()

    if args.gpu_id == "WATERFALL":
        targets = [(gid, args.cloud) for gid in RUNPOD_WATERFALL_IDS]
    else:
        targets = [(args.gpu_id, args.cloud)]

    stop_at = (
        datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=args.stop_after_hours)
    ).strftime("%Y-%m-%dT%H:%M:%SZ")
    pod_name = args.name or time.strftime("kiln-pod-%Y%m%d-%H%M")
    print(f"=== [1/2] Provisioning RunPod GPU pod (cloud={args.cloud}, stopAt={stop_at}) ===", flush=True)

    known = _pod_ids(api_key)
    if known is None:
        print("FAILED: RunPod did not list your pods, so KILN did not launch one. Try again.", flush=True)
        return 1
    pod_id = None
    for attempt in range(1, args.retries + 1):
        for idx, (gid, cloud) in enumerate(targets):
            cat = RUNPOD_GPU_BY_ID.get(gid)
            short = cat["short"] if cat else gid
            print(
                "REQ_ATTEMPT " + json.dumps({
                    "provider": "runpod",
                    "accelerator": short,
                    "gpu_id": gid,
                    "cloud": cloud,
                    "attempt": attempt,
                    "max_attempts": args.retries,
                    "target_idx": idx,
                    "target_total": len(targets),
                }),
                flush=True,
            )
            payload = {
                "name": pod_name,
                "cloud": cloud,
                "image": args.image,
                "disk": args.disk_gb,
                "mounts": {
                    "persistent": {"size": args.volume_gb, "path": "/workspace"},
                },
                "ports": ["22/tcp"],
                "startSsh": True,
                "stopAt": stop_at,
                "restarts": {"policy": "NEVER"},
                "gpu": {
                    "id": gid,
                    "count": 1,
                    "minCudaVersion": RUNPOD_MIN_CUDA,
                    "minRamPerGpu": args.min_ram_gb,
                },
                "env": {
                    "PUBLIC_KEY": pub_key,
                    "HF_HOME": "/workspace/hf_cache",
                    "HF_XET_HIGH_PERFORMANCE": "1",
                },
            }
            code, resp = api_call(api_key, "POST", "/pods", payload, timeout=45)
            if code == 0:
                # No answer is not a refusal. Launching again could rent a second pod.
                print(f"  No answer to the launch ({resp}). Checking whether a pod was created...", flush=True)
                readable, found = _find_unanswered_pod(api_key, pod_name, known)
                if found:
                    code, resp = 201, {"id": found, "cost": None, "dataCenterId": None}
                    dcode, detail = api_call(api_key, "GET", f"/pods/{found}", timeout=20)
                    if dcode == 200 and isinstance(detail, dict):
                        resp = detail
                elif not readable:
                    print("FAILED: RunPod stopped answering during the launch. A pod may exist and be billing. Check your pods before you retry.", flush=True)
                    return 1
            if code in (200, 201) and isinstance(resp, dict) and resp.get("id"):
                pod_id = str(resp["id"])
                _link_to_run(pod_id)
                print(
                    f"PROVISIONED pod_id={pod_id} | gpu={gid} | cloud={cloud} | cost={resp.get('cost')} | dc={resp.get('dataCenterId')}",
                    flush=True,
                )
                print(
                    "REQ_OK " + json.dumps({
                        "provider": "runpod",
                        "accelerator": short,
                        "gpu_id": gid,
                        "cloud": cloud,
                        "endpoint": pod_id,
                        "cost": resp.get("cost"),
                        "datacenter": resp.get("dataCenterId"),
                        "attempt": attempt,
                        "max_attempts": args.retries,
                    }),
                    flush=True,
                )
                break
            err_text = str(resp.get("detail") or resp.get("title") or resp) if isinstance(resp, dict) else str(resp)
            delay = min(30, args.backoff * attempt) if (attempt < args.retries or idx + 1 < len(targets)) else 0
            print(
                "REQ_WAIT " + json.dumps({
                    "provider": "runpod",
                    "accelerator": short,
                    "gpu_id": gid,
                    "cloud": cloud,
                    "status": code,
                    "error": KEY_REDACT_RE.sub("[redacted]", err_text)[:180],
                    "delay_s": delay if idx + 1 == len(targets) and attempt < args.retries else 0,
                    "attempt": attempt,
                    "max_attempts": args.retries,
                    "target_idx": idx,
                    "target_total": len(targets),
                }),
                flush=True,
            )
        if pod_id:
            break
        if attempt < args.retries:
            time.sleep(min(30, args.backoff * attempt))

    if not pod_id:
        print("FAILED: Unable to provision any requested RunPod GPU.", flush=True)
        return 1

    print(f"=== [2/2] Waiting for pod {pod_id} RUNNING + direct SSH mapping ===", flush=True)
    host, port, user = _wait_for_pod_ssh(api_key, pod_id, priv_key)
    print(f"RUNPOD_READY pod_id={pod_id} ssh=ssh {user}@{host} -p {port}", flush=True)
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    api_key, _ = resolve_api_key()
    if not api_key:
        print("ERROR: RunPod API key is not configured.", flush=True)
        return 2
    priv_key, _ = ensure_ssh_keypair()
    pod_id = args.pod_id.strip()
    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    local_trainer = pathlib.Path(args.trainer)
    local_dataset = pathlib.Path(args.dataset)
    local_pref = pathlib.Path(args.pref_dataset) if args.pref_dataset else None
    is_inkling = "inkling" in args.base_model.lower()
    remote_trainer = "/workspace/train_lora_inkling.py" if is_inkling else "/workspace/train_lora.py"
    remote_dataset = f"/workspace/{local_dataset.name}"
    remote_pref = f"/workspace/{local_pref.name}" if local_pref else ""
    remote_out = "/workspace/out-inkling" if is_inkling else "/workspace/out-qwen4"
    t_start = time.time()

    def _on_signal(signum, _frame):
        print(f"Received signal {signum}; stopping RunPod training controller.", flush=True)
        sys.exit(128 + signum)

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    print(f"=== [1/6] Attaching to already-running RunPod pod {pod_id} ===", flush=True)
    print(f"=== [2/6] Waiting for pod {pod_id} RUNNING + direct SSH mapping ===", flush=True)
    host, port, user = _wait_for_pod_ssh(api_key, pod_id, priv_key)

    print("=== [3/6] Verifying GPU/RAM/Disk & installing exact training dependencies ===", flush=True)
    # Lessons learned: uninstall pre-installed `kernels` and enforce use_kernels=False via sitecustomize
    # so model.train() does not exhaust Hugging Face anonymous rate limits on shared RunPod IPs.
    setup_cmd = (
        "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader && "
        "free -h | head -n 2 && df -h /workspace && "
        f"mkdir -p /workspace/hf_cache {remote_out} /workspace/.kiln_py && "
        "cat <<'PYEOF' > /workspace/.kiln_py/sitecustomize.py\n"
        "try:\n"
        "    import transformers.modeling_utils as _mu\n"
        "    _orig_fp = _mu.PreTrainedModel.from_pretrained.__func__\n"
        "    @classmethod\n"
        "    def _kiln_fp(cls, *a, **kw):\n"
        "        kw.setdefault('use_kernels', False)\n"
        "        m = _orig_fp(cls, *a, **kw)\n"
        "        if hasattr(m, 'set_use_kernels'):\n"
        "            try:\n"
        "                m.set_use_kernels(False)\n"
        "            except Exception:\n"
        "                pass\n"
        "        return m\n"
        "    _mu.PreTrainedModel.from_pretrained = _kiln_fp\n"
        "except Exception:\n"
        "    pass\n"
        "PYEOF\n"
        "PY=$(for c in /opt/venv/bin/python /usr/local/bin/python3 /usr/bin/python3 $(which python3); do "
        "  [ -x \"$c\" ] && \"$c\" -c 'import torch' 2>/dev/null && { echo \"$c\"; break; }; done) && "
        "echo \"Using PY=$PY\" && echo \"$PY\" > /workspace/.train_py && "
        "\"$PY\" -m pip uninstall --break-system-packages -y kernels >/dev/null 2>&1 || true; "
        "\"$PY\" -m pip install --break-system-packages -q -U "
        "'transformers>=5.27.1' safetensors accelerate huggingface_hub hf_xet flash-linear-attention sentencepiece tiktoken xgrammar && "
        "\"$PY\" -c 'import torch, transformers; print(\"TORCH=\", torch.__version__, \"CUDA=\", torch.cuda.is_available(), \"TRANSFORMERS=\", transformers.__version__); assert torch.cuda.is_available(), \"CUDA unavailable on host\"'"
    )
    _run_ssh(priv_key, host, port, setup_cmd, user=user)

    print(f"=== [4/6] Uploading {local_trainer.name} + {local_dataset.name} ===", flush=True)
    uploads = [(local_trainer, remote_trainer), (local_dataset, remote_dataset)]
    if local_pref and local_pref.is_file():
        uploads.append((local_pref, remote_pref))
    for lf, rf in uploads:
        _scp_upload(priv_key, host, port, lf, rf, user=user)
        print(f"  [uploaded] {lf.name} ({lf.stat().st_size / 1e6:.2f} MB)", flush=True)

    train_args = [
        remote_trainer,
        "--base-model", args.base_model,
        "--dataset", remote_dataset,
        "--output-dir", remote_out,
        "--max-seq-len", str(args.max_seq_len),
        "--epochs", str(args.epochs),
        "--lr", str(args.lr),
        "--rank", str(args.rank),
        "--alpha", str(args.alpha),
        "--grad-accum", str(args.grad_accum),
    ]
    if args.revision:
        train_args += ["--revision", args.revision]
    if args.rslora:
        train_args += ["--rslora"]
    if remote_pref:
        train_args += ["--simpo-dataset", remote_pref]

    import shlex
    quoted_args = " ".join(shlex.quote(a) for a in train_args)
    print(
        f"=== [5/6] Running {args.base_model} training on RunPod (r={args.rank}, alpha={args.alpha}, max_seq={args.max_seq_len}, epochs={args.epochs}, lr={args.lr}, ga={args.grad_accum}) ===",
        flush=True,
    )
    remote_train_cmd = (
        "HF_HOME=/workspace/hf_cache HF_XET_HIGH_PERFORMANCE=1 "
        "PYTORCH_ALLOC_CONF=expandable_segments:True "
        "PYTHONPATH=/workspace/.kiln_py:${PYTHONPATH:-} "
        f"\"$(cat /workspace/.train_py)\" -u {quoted_args}"
    )
    _run_ssh(priv_key, host, port, remote_train_cmd, user=user)

    print("=== [6/6] Downloading finished adapter checkpoints ===", flush=True)
    _scp_download(priv_key, host, port, f"{remote_out}/adapter_bf16.safetensors", out_dir / "adapter_bf16.safetensors", user=user, required=True)
    _scp_download(priv_key, host, port, f"{remote_out}/adapter_model.safetensors", out_dir / "adapter_model.safetensors", user=user, required=True)
    _scp_download(priv_key, host, port, f"{remote_out}/adapter_config.json", out_dir / "adapter_config.json", user=user, required=True)
    _scp_download(priv_key, host, port, f"{remote_out}/sft_final/adapter_bf16.safetensors", out_dir / "sft_final_adapter_bf16.safetensors", user=user, required=False)
    _scp_download(priv_key, host, port, f"{remote_out}/epoch_1/adapter_bf16.safetensors", out_dir / "epoch1_adapter_bf16.safetensors", user=user, required=False)
    _scp_download(priv_key, host, port, f"{remote_out}/epoch_2/adapter_bf16.safetensors", out_dir / "epoch2_adapter_bf16.safetensors", user=user, required=False)

    elapsed_min = (time.time() - t_start) / 60.0
    print(f"ADAPTER_READY {out_dir / 'adapter_bf16.safetensors'} | total_wall={elapsed_min:.1f} min", flush=True)

    if args.auto_stop:
        print(f"=== [CLEANUP] Immediately terminating RunPod pod {pod_id} ===", flush=True)
        ok, code, detail = terminate_pod(api_key, pod_id)
        print(f"  DELETE /pods/{pod_id} -> HTTP {code} ({detail})", flush=True)
        time.sleep(2)
        c2, r2 = api_call(api_key, "GET", "/pods", timeout=15)
        rem = len(r2.get("pods") or []) if isinstance(r2, dict) else -1
        print(f"  [POST-CLEANUP] GET /v2/pods -> HTTP {c2}, active_pods={rem}", flush=True)
    else:
        print(f"Keeping RunPod pod {pod_id} alive (auto_stop=false)", flush=True)

    print("=== RUNPOD FOUNDRY JOB COMPLETE ===", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="KILN RunPod REST API v2 runner")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_req = sub.add_parser("request", help="Provision a RunPod GPU pod and wait for direct SSH")
    p_req.add_argument("--gpu-id", default="WATERFALL")
    p_req.add_argument("--cloud", choices=("SECURE", "COMMUNITY"), default="SECURE")
    p_req.add_argument("--image", default=RUNPOD_DEFAULT_IMAGE)
    p_req.add_argument("--min-ram-gb", type=int, default=96)
    p_req.add_argument("--disk-gb", type=int, default=50)
    p_req.add_argument("--volume-gb", type=int, default=140)
    p_req.add_argument("--stop-after-hours", type=float, default=4.0)
    p_req.add_argument("--retries", type=int, default=1)
    p_req.add_argument("--backoff", type=int, default=10)
    p_req.add_argument("--name", default="")

    p_tr = sub.add_parser("train", help="Run LoRA training on an active RunPod pod over SSH")
    p_tr.add_argument("--pod-id", required=True)
    p_tr.add_argument("--trainer", required=True)
    p_tr.add_argument("--dataset", required=True)
    p_tr.add_argument("--pref-dataset", default="")
    p_tr.add_argument("--output-dir", required=True)
    p_tr.add_argument("--base-model", required=True)
    p_tr.add_argument("--max-seq-len", type=int, default=16384)
    p_tr.add_argument("--epochs", type=int, default=2)
    p_tr.add_argument("--lr", default="5e-5")
    p_tr.add_argument("--rank", type=int, default=32)
    p_tr.add_argument("--alpha", type=int, default=32)
    p_tr.add_argument("--grad-accum", type=int, default=4)
    p_tr.add_argument("--revision", default="")
    p_tr.add_argument("--rslora", action="store_true")
    p_tr.add_argument("--auto-stop", action="store_true")

    args = parser.parse_args()
    if args.cmd == "request":
        return _cmd_request(args)
    if args.cmd == "train":
        return _cmd_train(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
