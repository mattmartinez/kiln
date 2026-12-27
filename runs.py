#!/usr/bin/env python3
"""Run records for KILN: one folder per run, whoever starts it.

Each run gets `runs/<id>/run.json` in KILN's state folder. KILN's page reads these records, and any script
can write them with the `kiln` command:

    kiln run -- python3 train.py          record a command from start to finish, with its output
    id=$(kiln start --name my-run)        record the steps yourself
    kiln set "$id" --done 3 --of 6
    kiln end "$id" --exit 0
    kiln add --exam swe26 --results x.jsonl    record a run that already finished
    kiln list

Standard library only. A record is a plain JSON file, so other tools can read it without KILN.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime
import fcntl
import glob
import http.client
import ipaddress
import json
import os
import pathlib
import re
import shlex
import signal
import subprocess
import sys
import time
import urllib.parse

from runpod_gpu import default_state_dir

KINDS = ("exam", "train", "collect", "harvest", "pod", "other")
STATUSES = ("running", "done", "failed", "stopped", "lost")
LOST_AFTER_S = 10  # a process can end just before its own `kiln end` lands

_SECRET_RES = (
    re.compile(r"\b(?:sk-|rpa_|hf_|gh[pousr]_|github_pat_|xox[abp]-|AIza)[A-Za-z0-9_-]{8,}"),
    re.compile(r"(?i)(?<=bearer )[A-Za-z0-9._~+/=-]{8,}"),
    re.compile(r"(?i)(?<![A-Za-z0-9])(?P<name>[A-Za-z0-9_-]*(?:api[_-]?key|token|secret|password)(?:=|\s+)['\"]?)(?P<value>[^\s'\"/$-][^\s'\"]{5,})"),
)


def redact(text: str) -> str:
    """Hide API keys, tokens, and passwords."""
    text = _SECRET_RES[0].sub("[redacted]", text)
    text = _SECRET_RES[1].sub("[redacted]", text)
    return _SECRET_RES[2].sub(lambda m: m["name"] + "[redacted]", text)


def now_iso() -> str:
    return iso(time.time())


def iso(ts: float) -> str:
    return datetime.datetime.fromtimestamp(ts, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def epoch(value: str | None) -> float | None:
    """Seconds since 1970 for an ISO 8601 time, or None. A time without a zone counts as local."""
    try:
        return datetime.datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


# --- The record -------------------------------------------------------------------------------------------------

def runs_dir() -> pathlib.Path:
    return default_state_dir() / "runs"


def _blank() -> dict:
    return {
        "v": 1,
        "id": "",
        "kind": "other",
        "name": "",
        "model": None,
        "exam": None,
        "tasks": [],
        "status": "running",
        "started": now_iso(),
        "ended": None,
        "queued": None,     # when a run that had to wait was queued; `started` is then the end of its wait
        "exit": None,
        "command": None,
        "cwd": None,
        "log": None,
        "results": [],      # result files, one JSON row per task; globs allowed
        "out_dir": None,    # where the run writes its work: task folders for an exam, the adapter for training
        "settings": {},     # thinking, context, time_limit_s, extra_prompt, and anything else worth comparing
        "engine": {"name": None, "version": None, "build": None},
        "pod_id": None,
        "pod_cost_usd": None,       # what the pod cost while this run held it, up to pod_counted_until
        "pod_counted_until": None,
        "cost_usd": None,           # everything else the run spent, such as API calls
        "score": None,      # {"solved", "done", "of", "timeouts"} for an exam
        "progress": None,   # {"done", "of", "note"}
        "source": None,     # what wrote the record: kiln, run.sh, or the name a script gives
        "parent": None,     # the run that started this one
        "process": None,    # {"pid", "started", "boot"}: tells a live run from one that died
    }


def _folder(run_id: str) -> pathlib.Path:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,120}", run_id or ""):
        raise ValueError(f"not a run id: {run_id!r}")
    return runs_dir() / run_id


def _write(folder: pathlib.Path, rec: dict) -> None:
    tmp = folder / ".run.json.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(rec, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    os.replace(tmp, folder / "run.json")


@contextlib.contextmanager
def _locked(folder: pathlib.Path):
    fd = os.open(folder, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def _checked(fields: dict) -> dict:
    """Refuse a field or value the record doesn't have, so a typo can't hide data."""
    unknown = set(fields) - set(_blank())
    if unknown:
        raise ValueError(f"unknown record field: {', '.join(sorted(unknown))}")
    if fields.get("kind", "other") not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}")
    if fields.get("status", "running") not in STATUSES:
        raise ValueError(f"status must be one of {', '.join(STATUSES)}")
    if fields.get("command"):
        fields["command"] = redact(fields["command"])
    return fields


def create(**fields) -> dict:
    """Write a new record and return it."""
    rec = {**_blank(), **_checked(fields)}
    started = epoch(rec["started"])
    if started is None:
        raise ValueError(f"not a time: {rec['started']!r}")
    label = "-".join(str(v) for v in (rec["model"], rec["name"]) if v) or rec["kind"]
    slug = re.sub(r"[^A-Za-z0-9._]+", "-", label).strip("-.")[:80] or "run"
    base = time.strftime("%Y%m%d-%H%M%S-", time.localtime(started)) + slug
    runs_dir().mkdir(parents=True, exist_ok=True, mode=0o700)
    for n in range(1, 1000):
        folder = runs_dir() / (base if n == 1 else f"{base}.{n}")
        try:
            folder.mkdir(mode=0o700)
            break
        except FileExistsError:
            continue
    else:
        raise OSError(f"too many runs named {base}")
    rec["id"] = folder.name
    _write(folder, rec)
    return rec


def _read(folder: str) -> dict | None:
    try:
        with open(folder + "/run.json", encoding="utf-8") as fh:
            rec = json.load(fh)
    except (OSError, ValueError):
        return None
    return {**_blank(), **rec} if isinstance(rec, dict) else None


def load(run_id: str) -> dict | None:
    with contextlib.suppress(ValueError):  # not a run id
        return _read(str(_folder(run_id)))
    return None


def update(run_id: str, change=None, **fields) -> dict:
    """Change a record. `change` gets the current record and returns more fields, under the same lock.

    `settings`, `engine`, and `progress` are merged, so two writers can each add their own part.
    A run that leaves the queue starts at that moment, so the wait is no part of its time.
    """
    folder = _folder(run_id)
    if not folder.is_dir():
        raise FileNotFoundError(f"no run {run_id}")
    with _locked(folder):
        rec = load(run_id)
        if rec is None:
            raise ValueError(f"the record of {run_id} can't be read")
        unstarted = is_queued(rec) and not rec["queued"] and not rec["progress"].get("done")
        for name, value in _checked({**fields, **((change(rec) or {}) if change else {})}).items():
            merge = name in ("settings", "engine", "progress") and isinstance(value, dict) and isinstance(rec[name], dict)
            rec[name] = {**rec[name], **value} if merge else value
        if unstarted and rec["status"] == "running" and not is_queued(rec):
            rec.update(queued=rec["started"], started=now_iso())
        _write(folder, rec)
    return rec


def status_for_exit(code: int | None) -> str:
    if code is None:
        return "lost"
    if code == 0:
        return "done"
    return "stopped" if code < 0 or code in (129, 130, 137, 143) else "failed"


def finish(run_id: str, code: int | None, status: str | None = None, ended: str | None = None) -> dict:
    """Close a record, and keep its score and cost in it in case the result files go away."""
    def close(rec: dict) -> dict:
        rows = read_rows(rec)
        out = {"exit": code, "status": status or status_for_exit(code), "ended": ended or now_iso(),
               "score": score(rec, rows) or rec["score"]}
        if rec["cost_usd"] is None:
            out["cost_usd"] = rows_cost(rows)
        if not rec["tasks"] and rows:
            out["tasks"] = [r["task"] for r in rows]
        return out
    return update(run_id, close)


# --- Is it still running? ---------------------------------------------------------------------------------------

def process_identity(pid: int) -> dict | None:
    """Enough to recognize this exact process later. A pid alone can be reused."""
    stat = pathlib.Path(f"/proc/{pid}/stat")
    if not pathlib.Path("/proc/self/stat").exists():  # macOS
        return {"pid": pid, "started": None, "boot": None}
    try:
        fields = stat.read_text().rsplit(")", 1)[1].split()
        boot = pathlib.Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except (OSError, IndexError):
        return None
    return None if fields[0] == "Z" else {"pid": pid, "started": int(fields[19]), "boot": boot}


def is_alive(identity: dict | None) -> bool:
    if not identity or not identity.get("pid"):
        return False
    if identity.get("started") is not None:
        return process_identity(int(identity["pid"])) == identity
    try:
        os.kill(int(identity["pid"]), 0)
    except OSError as exc:
        return isinstance(exc, PermissionError)
    return True


def is_queued(rec: dict) -> bool:
    """A live run that waits for its turn. Only its script knows that, and says so with a note that starts with `Queued:`."""
    note = rec["progress"].get("note") if isinstance(rec["progress"], dict) else None
    return rec["status"] == "running" and str(note).partition(":")[0] == "Queued"


def last_write(rec: dict) -> float:
    """When the run last wrote something KILN can see."""
    times = [epoch(rec["started"]) or 0.0]
    for path in (rec["log"], *result_files(rec), _folder(rec["id"]) / "run.json"):
        with contextlib.suppress(OSError, TypeError):
            times.append(os.stat(path).st_mtime)
    return max(times)


def close_if_dead(rec: dict) -> dict:
    """A run whose process is gone gets the status `lost`: it ended, and nothing reported how."""
    if rec["status"] != "running" or not rec["process"] or is_alive(rec["process"]):
        return rec
    last = last_write(rec)
    if time.time() - last < LOST_AFTER_S:
        return rec
    with contextlib.suppress(OSError, ValueError):
        return finish(rec["id"], None, ended=iso(last))
    return rec


def _started_by(pid: int) -> list[dict]:
    """Every process that this one started, and those that they started."""
    children: dict[int, list[int]] = {}
    for stat in glob.glob("/proc/[0-9]*/stat"):
        with contextlib.suppress(OSError, IndexError, ValueError):
            parent = int(pathlib.Path(stat).read_text().rsplit(")", 1)[1].split()[1])
            children.setdefault(parent, []).append(int(stat.split("/")[2]))
    found, queue = [], [pid]
    while queue:
        more = children.pop(queue.pop(), [])
        found += more
        queue += more
    return [identity for identity in map(process_identity, found) if identity]


def stop(run_id: str, patience_s: float = 5.0) -> list[int]:
    """End a live run and everything it started. Returns the pids that are still there.

    The recorded process gets the signal first, so a script can clean up and `kiln run` can note how it ended.
    What it leaves behind, such as a model server, gets the signal after that.
    """
    rec = load(run_id)
    if rec is None or rec["status"] != "running":
        raise ValueError("That run has already ended.")
    main = rec["process"]
    if not main or main.get("started") is None:
        raise ValueError("The record doesn't identify one process, so KILN can't stop this run.")
    if not is_alive(main):
        raise ValueError("That run has already ended.")
    rest = _started_by(main["pid"])
    if os.getpid() in (main["pid"], *(p["pid"] for p in rest)):
        raise ValueError("KILN itself runs inside that process, so it won't stop it.")

    def end(group: list[dict]) -> list[int]:
        for proc in filter(is_alive, group):
            with contextlib.suppress(OSError):
                os.kill(proc["pid"], signal.SIGTERM)
        give_up = time.monotonic() + patience_s
        while any(map(is_alive, group)) and time.monotonic() < give_up:
            time.sleep(0.05)
        return [proc["pid"] for proc in group if is_alive(proc)]

    left = end([main]) or end(rest)
    if not left:
        # `kiln run` closes its own record. Wait for that, so the exit code it saw isn't lost.
        give_up = time.monotonic() + 1
        while load(run_id)["status"] == "running" and time.monotonic() < give_up:
            time.sleep(0.05)
        if load(run_id)["status"] == "running":
            finish(run_id, None, status="stopped")
        else:
            update(run_id, status="stopped")
    return left


# --- Results ----------------------------------------------------------------------------------------------------

_ROWS_CACHE: dict[str, tuple[tuple[int, int], list[dict]]] = {}


def result_files(rec: dict) -> list[str]:
    out: list[str] = []
    for pattern in rec["results"] or []:
        out += [pattern] if os.path.exists(pattern) else sorted(glob.glob(pattern))
    return list(dict.fromkeys(out))


def read_jsonl(path: str) -> list[dict]:
    """Rows of a JSON Lines file that name a task. A half-written or foreign line is skipped."""
    try:
        st = os.stat(path)
        cached = _ROWS_CACHE.get(path)
        if cached and cached[0] == (st.st_mtime_ns, st.st_size):
            return cached[1]
        lines = pathlib.Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    rows = []
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and row.get("task"):
            rows.append(row)
    _ROWS_CACHE[path] = ((st.st_mtime_ns, st.st_size), rows)
    return rows


def read_rows(rec: dict) -> list[dict]:
    """This run's result rows, one per task. The last row for a task wins."""
    files = result_files(rec)
    found = [row for path in files for row in read_jsonl(path)]
    mine = [r for r in found if r.get("kiln_run") == rec["id"]]
    if not mine:
        found = [r for r in found if not r.get("kiln_run")]
        mine = [r for r in found if r.get("run") == rec["name"] and rec["model"] in (None, r.get("model"))]
    if not mine and len({(r.get("run"), r.get("model")) for r in found}) == 1:
        # One run, under a name of its own. It is this one only if this run wrote the file.
        started = epoch(rec["started"]) or 0.0
        if all(os.path.getmtime(path) >= started for path in files if os.path.exists(path)):
            mine = found
    by_task = {}
    for row in mine:
        by_task.pop(row["task"], None)
        by_task[row["task"]] = row
    return list(by_task.values())


def score(rec: dict, rows: list[dict]) -> dict | None:
    done = [r for r in rows if r.get("passed") is not None]
    if not done:
        return None
    return {"solved": sum(bool(r["passed"]) for r in done), "done": len(done),
            "of": max(len(rec["tasks"]), len(done)), "timeouts": sum(bool(r.get("timed_out")) for r in done)}


def rows_cost(rows: list[dict]) -> float | None:
    costs = [r.get("cost_usd") for r in rows]
    if not costs or any(not isinstance(c, (int, float)) for c in costs):
        return None
    return round(sum(costs), 4)


def total_cost(rec: dict, rows: list[dict]) -> float | None:
    """What the run spent, as recorded or as its result rows report it, plus its pod."""
    spent = rec["cost_usd"] if rec["cost_usd"] is not None else rows_cost(rows)
    known = [cost for cost in (spent, rec["pod_cost_usd"]) if cost is not None]
    return round(sum(known), 6) if known else None


# --- Which engine served it -------------------------------------------------------------------------------------

def socket_owner(port: int, listening: bool) -> int | None:
    """Pid of this user's process that holds a local TCP port, as the server or as the client of a connection."""
    inode = None
    for table in ("/proc/net/tcp", "/proc/net/tcp6"):
        with contextlib.suppress(OSError):
            for line in pathlib.Path(table).read_text().splitlines()[1:]:
                f = line.split()
                if int(f[1].rsplit(":", 1)[1], 16) == port and (f[3] == "0A") == listening and f[9] != "0":
                    inode = f"socket:[{f[9]}]"
    if inode is None:
        return None
    for proc in glob.glob("/proc/[0-9]*"):
        with contextlib.suppress(OSError):
            for fd in os.listdir(proc + "/fd"):
                with contextlib.suppress(OSError):
                    if os.readlink(f"{proc}/fd/{fd}") == inode:
                        return int(proc.rsplit("/", 1)[1])
    return None


def process_env(pid: int, name: str) -> str | None:
    with contextlib.suppress(OSError):
        for item in pathlib.Path(f"/proc/{pid}/environ").read_bytes().split(b"\0"):
            if item.startswith(name.encode() + b"="):
                return item.split(b"=", 1)[1].decode("utf-8", errors="replace")
    return None


def process_command(pid: int) -> list[str]:
    with contextlib.suppress(OSError):
        return [a.decode("utf-8", errors="replace") for a in pathlib.Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")[:-1]]
    return []


def _is_provider(host: str) -> bool:
    """A public name means a cloud provider. An IP address or a local name is someone's own server, which can be asked."""
    try:
        ipaddress.ip_address(host)
        return False
    except ValueError:
        return "." in host and not host.endswith((".local", ".lan", ".internal", ".ts.net"))


def _provider_name(host: str) -> str:
    """openrouter.ai gives openrouter, and api.anthropic.com gives anthropic."""
    return host.lower().split(".")[-2]


def cloud_provider(base_url: str) -> str | None:
    """The cloud provider behind a model server's address, or None for a server of your own.

    An air-gap proxy on this machine names the provider it forwards to on its command line. It is never sent a request.
    """
    try:
        url = urllib.parse.urlsplit(base_url)
        host, port = url.hostname or "", url.port or (443 if url.scheme == "https" else 80)
    except ValueError:
        return None
    if host and _is_provider(host):
        return _provider_name(host)
    if host in ("127.0.0.1", "localhost", "::1"):
        for arg in process_command(socket_owner(port, listening=True) or 0):
            upstream = urllib.parse.urlsplit(arg).hostname if arg.startswith(("http://", "https://")) else None
            if upstream and _is_provider(upstream):
                return _provider_name(upstream)
    return None


def _ask(url: urllib.parse.SplitResult, path: str, key: str) -> dict | None:
    conn_type = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
    conn = conn_type(url.hostname, url.port, timeout=3)
    try:
        conn.request("GET", path, headers={"Accept": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})})
        resp = conn.getresponse()
        data = json.loads(resp.read(4 << 20)) if resp.status == 200 else None
        return data if isinstance(data, dict) else None
    except (OSError, ValueError, http.client.HTTPException):
        return None
    finally:
        conn.close()


def detect_engine(base_url: str, key: str = "") -> dict:
    """Ask the server at `base_url` what it is. A part it doesn't state stays None.

    Call this only for a server a run is using: the daily model server starts, and takes the GPU, on its first connection.
    """
    unknown = {"name": None, "version": None, "build": None}
    try:
        url = urllib.parse.urlsplit(base_url)
        if not url.hostname or url.scheme not in ("http", "https") or url.port == 0:
            return unknown
    except ValueError:
        return unknown
    provider = cloud_provider(base_url)
    if provider:
        return {**unknown, "name": provider}
    build = (_ask(url, "/metrics", key) or {}).get("build")
    if isinstance(build, dict) and build.get("version"):
        return {"name": "basalt", "version": build["version"], "build": build.get("commit")}
    props = _ask(url, "/props", key) or {}
    if isinstance(props.get("basalt"), dict):
        return {"name": "basalt", "version": props["basalt"].get("version"), "build": None}
    said = re.fullmatch(r"(b\d+)-([0-9a-f]+)", str(props.get("build_info") or ""))
    return {"name": "llama.cpp", "version": said[1], "build": said[2]} if said else unknown


def _provider_in(models_yml: str) -> tuple[str, str]:
    """(base URL, key) of the first provider in an omp models file. A key written as `!cat <file>` is read from there."""
    try:
        text = pathlib.Path(models_yml).read_text(encoding="utf-8")
    except OSError:
        return "", ""
    url = re.search(r"^\s*baseUrl:\s*['\"]?([^'\"\s#]+)", text, re.M)
    key = re.search(r"^\s*apiKey:\s*(?:\"([^\"]*)\"|'([^']*)'|(\S+))", text[url.end():] if url else "", re.M)
    value = next((g for g in key.groups() if g), "") if key else ""
    if value.startswith("!"):
        parts = shlex.split(value[1:])
        value = ""
        if len(parts) == 2 and parts[0] == "cat":
            with contextlib.suppress(OSError):
                value = pathlib.Path(parts[1]).read_text(encoding="utf-8").strip()
    return (url.group(1) if url else ""), value


def _engine_now(settings: dict) -> dict | None:
    """What serves this run right now, or None when the run doesn't say where its model is."""
    base_url, key = settings.get("base_url") or "", os.environ.get("SWE26_API_KEY", "")
    if settings.get("models_yml"):
        base_url, key = _provider_in(settings["models_yml"])
    return detect_engine(base_url, key) if base_url else None


def _agreed(before: dict, after: dict) -> dict:
    """One engine from two readings. Where they differ, more than one served the run, so that part is unknown."""
    if before["name"] and after["name"] and before["name"] != after["name"]:
        return _blank()["engine"]
    return {part: before[part] or after[part] if not (before[part] and after[part]) or before[part] == after[part] else None
            for part in before}


# --- The kiln command -------------------------------------------------------------------------------------------

def _value(text: str):
    """`262144` and `true` keep their type. Anything else is text."""
    if re.fullmatch(r"-?\d+(\.\d+)?|true|false|null", text):
        return json.loads(text)
    return text


def _tasks_in(path: str) -> list[str]:
    data = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    tasks = data.get("tasks") if isinstance(data, dict) else data
    names = [t.get("id") or t.get("task") if isinstance(t, dict) else t for t in tasks]
    if not names or not all(isinstance(n, str) for n in names):
        raise ValueError(f"{path} has no list of task names")
    return names


def _fields(args: argparse.Namespace) -> dict:
    """Record fields from command options. Options that weren't given are left out."""
    out = {k: getattr(args, k) for k in ("kind", "name", "model", "exam", "source") if getattr(args, k) is not None}
    if args.exam:
        out.setdefault("kind", "exam")
    if args.task or args.tasks_file:
        out["tasks"] = list(dict.fromkeys([*(args.task or []), *(_tasks_in(args.tasks_file) if args.tasks_file else [])]))
    if args.results:
        out["results"] = [os.path.abspath(os.path.expanduser(p)) for p in args.results]
    for option in ("out_dir", "log"):
        if getattr(args, option):
            out[option] = os.path.abspath(os.path.expanduser(getattr(args, option)))
    settings = {}
    for item in args.setting or []:
        name, eq, value = item.partition("=")
        if not eq or not name:
            raise ValueError(f"--setting needs name=value, not {item!r}")
        settings[name] = _value(value) if value else None
    for option in ("base_url", "models_yml"):
        if getattr(args, option):
            settings[option] = getattr(args, option)
    if settings:
        out["settings"] = settings
    if args.engine:
        out["engine"] = {"name": args.engine, "version": None, "build": None}
    if args.pod:
        out["pod_id"] = args.pod
    if args.cost is not None:
        out["cost_usd"] = args.cost
    progress = {k: getattr(args, k) for k in ("done", "of", "note") if getattr(args, k) is not None}
    if progress:
        out["progress"] = progress
    return out


def _say(text: str) -> None:
    print(f"kiln: {text}", file=sys.stderr, flush=True)


def _guess_kind(command: list[str]) -> str:
    """A label for the list, from the name of the script. `--kind` overrides it."""
    names = " ".join(os.path.basename(part).lower() for part in command[:4])
    for word, kind in (("train", "train"), ("eval", "exam"), ("exam", "exam"), ("bench", "exam"),
                       ("collect", "collect"), ("mine", "collect"), ("harvest", "harvest")):
        if word in names:
            return kind
    return "other"


def _caller() -> int:
    """The script that ran this command. In `id=$(kiln start)` the parent can be a short-lived copy of its shell."""
    pid = os.getppid()
    with contextlib.suppress(OSError, IndexError, ValueError):
        while True:
            parent = int(pathlib.Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1])
            if parent <= 1 or process_command(parent) != process_command(pid):
                break
            pid = parent
    return pid


def _cmd_start(args: argparse.Namespace) -> int:
    fields = _fields(args)
    pid = args.pid or _caller()
    fields.setdefault("cwd", os.getcwd())
    fields["process"] = process_identity(pid)
    if not fields["process"]:
        raise ValueError(f"no running process {pid}")
    fields["command"] = shlex.join(process_command(pid)) or None
    if "engine" not in fields:
        fields["engine"] = _engine_now(fields.get("settings", {})) or _blank()["engine"]
    outer = load(os.environ["KILN_RUN_ID"]) if os.environ.get("KILN_RUN_ID") else None
    if outer and outer["process"] == fields["process"]:
        # `kiln run` started this very process, so the run already has a record.
        rec = update(outer["id"], **{k: v for k, v in fields.items() if k != "command"})
    else:
        rec = create(**fields, parent=outer["id"] if outer else None)
    _say(f"recording {rec['id']}")
    print(rec["id"])
    return 0


def _cmd_set(args: argparse.Namespace) -> int:
    update(args.id, **_fields(args))
    return 0


def _cmd_end(args: argparse.Namespace) -> int:
    fields = _fields(args)
    if fields:
        update(args.id, **fields)
    _close(args.id, args.exit, args.status)
    return 0


def _close(run_id: str, code: int | None, status: str | None = None) -> None:
    rec = load(run_id)
    if rec is None:
        raise FileNotFoundError(f"no run {run_id}")
    engine = _engine_now(rec["settings"])
    if engine:
        update(run_id, lambda r: {"engine": _agreed(r["engine"], engine)})
    rec = finish(run_id, code, status)
    took = (epoch(rec["ended"]) or 0) - (epoch(rec["started"]) or 0)
    result = f", {rec['score']['solved']} of {rec['score']['of']} solved" if rec["score"] else ""
    _say(f"{run_id} {rec['status']}{'' if code is None else f' with exit {code}'} after {_span(took)}{result}")


def _cmd_add(args: argparse.Namespace) -> int:
    """Record a run that already finished. Names, tasks, and times come from its files when they aren't given."""
    fields = _fields(args)
    probe = {**_blank(), **fields, "started": iso(0)}
    rows = read_rows(probe)
    if fields.get("results") and not rows:
        raise ValueError("those results hold no rows for one run. Name it with --name and --model")
    if rows:
        fields.setdefault("kind", "exam")
        fields.setdefault("name", rows[-1].get("run") or "")
        fields.setdefault("model", rows[-1].get("model"))
        fields.setdefault("tasks", [r["task"] for r in rows])
    files = [p for p in (*result_files(probe), fields.get("log")) if p and os.path.exists(p)]
    ended = epoch(args.ended) if args.ended else max((os.stat(p).st_mtime for p in files), default=None)
    if ended is None:
        raise ValueError("give --ended, or a log or result file to take the time from")
    started = epoch(args.started) if args.started else ended - sum(float(r.get("secs") or 0) for r in rows)
    if started is None or started > ended:
        raise ValueError("the start time must be before the end time")
    rec = create(**fields, started=iso(started))
    finish(rec["id"], args.exit, args.status or ("done" if args.exit is None else None), ended=iso(ended))
    print(rec["id"])
    return 0


def _span(secs: float) -> str:
    mins = int(secs // 60)
    return f"{mins // 60}h {mins % 60:02d}m" if mins >= 60 else f"{mins}m {int(secs % 60):02d}s"


def _cmd_list(args: argparse.Namespace) -> int:
    for rec in load_all()[: args.limit]:
        start = epoch(rec["started"]) or 0
        took = (epoch(rec["ended"]) or time.time()) - start
        rows = read_rows(rec)
        got, cost = score(rec, rows) or rec["score"], total_cost(rec, rows)
        print("  ".join((
            time.strftime("%b %d %H:%M", time.localtime(start)), f"{rec['kind']:<7}", f"{'queued' if is_queued(rec) else rec['status']:<7}",
            f"{got['solved']} of {got['of']}".rjust(8) if got else " " * 8, _span(took).rjust(8),
            (f"${cost:.2f}" if cost else "-").rjust(8), rec["id"])))
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    """Run a command, keep its output in the run folder, and show that output here."""
    command = args.command
    if not command:
        _say("put the command after --, as in: kiln run -- python3 train.py")
        return 2
    fields = _fields(args)
    fields.setdefault("kind", _guess_kind(command))
    fields.setdefault("name", pathlib.Path(next((c for c in command if c.endswith((".py", ".sh"))), command[0])).stem)
    fields.setdefault("source", "kiln run")
    fields.setdefault("cwd", os.getcwd())
    rec = create(**fields, command=shlex.join(command), parent=os.environ.get("KILN_RUN_ID") or None)
    folder = _folder(rec["id"])
    log = folder / "run.log"
    env = {**os.environ, "KILN_RUN_ID": rec["id"], "KILN_RUN_DIR": str(folder), "PYTHONUNBUFFERED": "1"}
    # The command writes to the log itself. If this wrapper dies, the job and its log go on.
    fd = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    child = None

    def forward(signum, _frame):
        if child:
            with contextlib.suppress(OSError):
                child.send_signal(signum)
    # Ctrl+C reaches the command by itself. The wrapper only has to outlive it, to record how it ended.
    signal.signal(signal.SIGINT, lambda *_: None)
    signal.signal(signal.SIGTERM, forward)
    if signal.getsignal(signal.SIGHUP) != signal.SIG_IGN:  # under nohup, stay deaf to it
        signal.signal(signal.SIGHUP, forward)
    try:
        child = subprocess.Popen(command, stdout=fd, stderr=subprocess.STDOUT, env=env)
    except OSError as exc:
        _say(f"could not start {command[0]}: {exc.strerror}")
        finish(rec["id"], 127)
        return 127
    finally:
        os.close(fd)
    update(rec["id"], log=str(log), process=process_identity(child.pid))
    _say(f"recording {rec['id']}, log {log}")

    settings, engine_known, next_look = fields.get("settings", {}), bool(args.engine), time.monotonic() + 5
    with open(log, "rb") as out:
        echo = True
        while True:
            done = child.poll() is not None  # before the read, so the last output isn't missed
            data = out.read(65536)
            if data and echo:
                try:
                    sys.stdout.buffer.write(data)
                    sys.stdout.buffer.flush()
                except OSError:
                    echo = False  # the terminal is gone; the job isn't
                    os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
            if not engine_known and settings and time.monotonic() > next_look:
                # The command may start its own model server, so keep asking until one answers.
                engine, next_look = _engine_now(settings), time.monotonic() + 30
                if engine and engine["name"]:
                    engine_known = True
                    update(rec["id"], engine=engine)
            if not data:
                if done:
                    break
                time.sleep(0.2)
    code = child.returncode
    _close(rec["id"], code)
    return code if code >= 0 else 128 - code


def load_all() -> list[dict]:
    """Every record, newest first."""
    out = []
    with contextlib.suppress(OSError):
        for entry in os.scandir(runs_dir()):
            rec = _read(entry.path) if entry.is_dir() and not entry.name.startswith(".") else None
            if rec:
                out.append(close_if_dead(rec))
    out.sort(key=lambda r: (r["started"], r["id"]), reverse=True)
    return out


def _parser() -> argparse.ArgumentParser:
    about = argparse.ArgumentParser(add_help=False)
    about.add_argument("--kind", choices=KINDS)
    about.add_argument("--name", help="run name, as the result rows have it")
    about.add_argument("--model", help="model label, as the result rows have it")
    about.add_argument("--exam", help="exam name, such as swe26. Runs of one exam can be compared")
    about.add_argument("--task", action="append", help="a task this run covers. Repeat it for more")
    about.add_argument("--tasks-file", help="JSON file with the exam's task list")
    about.add_argument("--results", action="append", help="JSON Lines file with one row per task. Globs work")
    about.add_argument("--out-dir", help="folder with the run's work")
    about.add_argument("--log", help="log file, when the command writes its own")
    about.add_argument("--setting", action="append", metavar="NAME=VALUE", help="thinking, context, time_limit_s, extra_prompt, or your own")
    about.add_argument("--base-url", help="model server the run uses. KILN asks it for its engine and build")
    about.add_argument("--models-yml", help="omp models file to take the model server and its key from")
    about.add_argument("--engine", help="engine or cloud provider, when there is no server to ask")
    about.add_argument("--pod", help="RunPod pod the run uses")
    about.add_argument("--cost", type=float, help="cost in USD. KILN adds the cost of a live run's pod by itself")
    about.add_argument("--done", type=int, help="steps or tasks finished")
    about.add_argument("--of", type=int, help="steps or tasks in total")
    about.add_argument("--note", help="what the run is doing now. Start it with 'Queued:' while the run waits for its turn")
    about.add_argument("--source", help="what writes this record")

    ap = argparse.ArgumentParser(prog="kiln", description="Record runs so KILN can show them.")
    sub = ap.add_subparsers(dest="cmd", required=True, metavar="command")

    def add(name: str, handler, text: str, takes_id: bool = False) -> argparse.ArgumentParser:
        p = sub.add_parser(name, parents=[about], help=text, description=text)
        p.set_defaults(handler=handler)
        if takes_id:
            p.add_argument("id")
        return p

    add("run", _cmd_run, "Run a command and record it: kiln run [options] -- command")
    add("start", _cmd_start, "Start a record and print its id").add_argument("--pid", type=int, help="process to watch (default: the caller)")
    add("set", _cmd_set, "Update a record", takes_id=True)
    for p in (add("end", _cmd_end, "Finish a record", takes_id=True), add("add", _cmd_add, "Record a run that already finished")):
        p.add_argument("--exit", type=int, help="exit code")
        p.add_argument("--status", choices=STATUSES[1:])
        if p.prog.endswith(" add"):
            p.add_argument("--started", help="ISO 8601 time")
            p.add_argument("--ended", help="ISO 8601 time")
    p = sub.add_parser("list", help="List runs, newest first")
    p.set_defaults(handler=_cmd_list)
    p.add_argument("--limit", type=int, default=30)
    return ap


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    cut = argv.index("--") if "--" in argv else len(argv)
    args = _parser().parse_args(argv[:cut])
    args.command = argv[cut + 1:]
    try:
        return args.handler(args)
    except (OSError, ValueError) as exc:
        _say(str(exc))
        return 1


if __name__ == "__main__":
    sys.exit(main())
