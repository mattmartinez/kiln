#!/usr/bin/env python3
"""Build and self-verify the offline swe26 real-OSS frontier benchmark suite.

Reads pinned commits and task specs from manifest.json, builds clean .git-stripped
offline checkouts (with pure-Python dependencies vendored under project/.vendor/)
into ~/.cache/swe26/tasks/, and verifies that every task scores:
  - parent commit (unpatched): SCORE 1/2 (pass_to_pass PASS, fail_to_pass FAIL)
  - gold PR patch:             SCORE 2/2 (both PASS)

Usage:
  python3 build.py                   # build & verify all 6 core tasks
  python3 build.py --all             # include stretch tasks (e.g. swe26_sympy_subs)
  python3 build.py swe26_sympy_cse   # build & verify specific task(s)
  python3 build.py --skip-verify     # build without running gold/parent verification
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List

HERE = Path(__file__).resolve().parent
MANIFEST = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
CACHE = Path(os.environ.get("SWE26_CACHE", str(Path.home() / ".cache" / "swe26")))
REPOS = CACHE / "repos"
TASKS_OUT = CACHE / "tasks"


def ensure_vendor(vendor_name: str) -> Path:
    vdir = CACHE / vendor_name
    if vdir.exists() and any(vdir.iterdir()):
        return vdir
    pkgs = MANIFEST["vendor_packages"][vendor_name]
    vdir.mkdir(parents=True, exist_ok=True)
    uv = shutil.which("uv")
    if uv:
        cmd = [uv, "pip", "install", "--python", sys.executable, "--target", str(vdir), *pkgs]
    else:
        cmd = [sys.executable, "-m", "pip", "install", "--target", str(vdir), *pkgs]
    print(f"[vendor] Populating {vdir} with {pkgs}", flush=True)
    subprocess.check_call(cmd)
    return vdir


def ensure_commit(repo: str, sha: str) -> Path:
    REPOS.mkdir(parents=True, exist_ok=True)
    rdir = REPOS / repo.replace("/", "__")
    if not rdir.exists():
        print(f"[git] Cloning {repo} (blobless) into {rdir}", flush=True)
        subprocess.check_call(
            ["git", "clone", "--filter=blob:none", "--no-checkout", f"https://github.com/{repo}.git", str(rdir)]
        )
    rc = subprocess.run(["git", "cat-file", "-e", f"{sha}^1"], cwd=rdir, capture_output=True).returncode
    if rc != 0:
        print(f"[git] Fetching {repo}@{sha[:10]}", flush=True)
        subprocess.check_call(["git", "fetch", "--depth=2", "origin", sha], cwd=rdir)
    return rdir


def make_check_py(spec: dict) -> str:
    pypath = spec.get("pythonpath", [".vendor", "."])
    django_label = spec.get("use_django_runtests")
    test_cmd = spec.get("test_cmd")
    test_files = spec["test_files"]
    return f'''"""Hidden verifier for real 2026 OSS task: PASS_TO_PASS (pre-PR tests) + FAIL_TO_PASS (post-PR tests)."""
import os, shutil, subprocess, sys
from pathlib import Path

ROOT = Path(os.path.abspath(os.getcwd()))
CHK = Path(__file__).resolve().parent
TEST_FILES = {test_files!r}
PYPATH = {pypath!r}
DJANGO_LABEL = {django_label!r}
TEST_CMD = {test_cmd!r}

def run_suite(variant: str) -> tuple[bool, str]:
    src_dir = CHK / f"tests_{{variant}}"
    for rel in TEST_FILES:
        dst = ROOT / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_dir / rel, dst)

    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(str(ROOT / p) for p in PYPATH)
    if DJANGO_LABEL:
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        cmd = [sys.executable, "-B", "tests/runtests.py", DJANGO_LABEL, "--parallel=1", "-v", "1"]
    else:
        cmd = [sys.executable, *TEST_CMD[1:]]
    try:
        p = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=240)
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT after 240s"
    out = (p.stdout + "\\n" + p.stderr).strip()
    return p.returncode == 0, out

results = []
for label, variant in (("pass_to_pass (existing module tests)", "pre"), ("fail_to_pass (hidden PR regression tests)", "post")):
    ok, out = run_suite(variant)
    results.append(ok)
    if ok:
        print(f"PASS  {{label}}", flush=True)
    else:
        tail = " | ".join(ln.strip() for ln in out.splitlines()[-6:] if ln.strip())[:240]
        print(f"FAIL  {{label}} :: {{tail}}", flush=True)

print(f"SCORE {{sum(results)}}/{{len(results)}}", flush=True)
'''


def export_commit(rdir: Path, sha: str, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    p1 = subprocess.Popen(["git", "archive", sha], cwd=rdir, stdout=subprocess.PIPE)
    p2 = subprocess.Popen(["tar", "-x", "-C", str(dest)], stdin=p1.stdout)
    assert p1.stdout is not None
    p1.stdout.close()
    rc2 = p2.wait()
    rc1 = p1.wait()
    if rc1 != 0 or rc2 != 0:
        raise RuntimeError(f"git archive failed for {rdir} {sha}: {rc1}, {rc2}")


def verify_task(tid: str, tdir: Path, rdir: Path, mc: str, src_files: List[str]) -> bool:
    def run_chk(proj: Path) -> tuple[str, str]:
        chk_dst = proj / ".check"
        if chk_dst.exists():
            shutil.rmtree(chk_dst)
        shutil.copytree(tdir / "check", chk_dst)
        p = subprocess.run(
            [sys.executable, "-B", ".check/check.py"],
            cwd=str(proj),
            capture_output=True,
            text=True,
            timeout=300,
        )
        out = p.stdout + p.stderr
        lines = [ln for ln in out.splitlines() if ln.startswith("SCORE ")]
        return (lines[-1] if lines else f"ERR(rc={p.returncode})"), out

    with tempfile.TemporaryDirectory() as tmp:
        unpatched = Path(tmp) / "parent"
        shutil.copytree(tdir / "project", unpatched, symlinks=True)
        s_pre, out_pre = run_chk(unpatched)

        patched = Path(tmp) / "gold"
        shutil.copytree(tdir / "project", patched, symlinks=True)
        for sf in src_files:
            content = subprocess.check_output(["git", "show", f"{mc}:{sf}"], cwd=rdir)
            dst = patched / sf
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(content)
        s_gold, out_gold = run_chk(patched)

    ok = s_pre == "SCORE 1/2" and s_gold == "SCORE 2/2"
    status = "VERIFIED OK" if ok else "VERIFY FAILED"
    print(f"[{status}] {tid}: parent={s_pre} | gold={s_gold}", flush=True)
    if not ok:
        print("  -- parent out --\n" + out_pre[-600:])
        print("  -- gold out --\n" + out_gold[-600:])
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description="Build and self-verify swe26 offline OSS tasks.")
    ap.add_argument("tasks", nargs="*", help="Specific task IDs to build (default: core suite)")
    ap.add_argument("--all", action="store_true", help="Include stretch tasks")
    ap.add_argument("--skip-verify", action="store_true", help="Skip parent/gold check verification")
    args = ap.parse_args()

    if args.tasks:
        selected = args.tasks
    elif args.all:
        selected = MANIFEST["core_tasks"] + MANIFEST["stretch_tasks"]
    else:
        selected = MANIFEST["core_tasks"]

    TASKS_OUT.mkdir(parents=True, exist_ok=True)
    all_ok = True
    for tid in selected:
        if tid not in MANIFEST["tasks"]:
            print(f"Unknown task: {tid}", file=sys.stderr)
            sys.exit(2)
        spec = MANIFEST["tasks"][tid]
        rdir = ensure_commit(spec["repo"], spec["merge_commit"])
        vdir = ensure_vendor(spec["vendor"])
        par = spec["parent_commit"]
        mc = spec["merge_commit"]
        tdir = TASKS_OUT / tid
        if tdir.exists():
            shutil.rmtree(tdir)

        proj = tdir / "project"
        export_commit(rdir, par, proj)
        shutil.copytree(vdir, proj / ".vendor")
        if spec["repo"] == "sympy/sympy":
            (proj / "sympy" / "_version.py").write_text(
                '__commit_id__ = None\n__version__ = "1.15.0.dev0"\n', encoding="utf-8"
            )
        for p in proj.rglob("*"):
            if p.is_symlink() and not p.exists():
                p.unlink()
        (proj / "TASK.md").write_text(spec["task_md"], encoding="utf-8")

        chk = tdir / "check"
        for variant, sha in (("pre", par), ("post", mc)):
            for tf in spec["test_files"]:
                raw = subprocess.check_output(["git", "show", f"{sha}:{tf}"], cwd=rdir)
                out_f = chk / f"tests_{variant}" / tf
                out_f.parent.mkdir(parents=True, exist_ok=True)
                out_f.write_bytes(raw)
        (chk / "check.py").write_text(make_check_py(spec), encoding="utf-8")

        if args.skip_verify:
            print(f"[BUILT] {tid}", flush=True)
        else:
            src_files = [
                f for f in spec["files"]
                if f.endswith(".py")
                and f not in spec["test_files"]
                and not f.startswith(("testing/", "tests/"))
                and "/tests/" not in f
            ]
            ok = verify_task(tid, tdir, rdir, mc, src_files)
            all_ok = all_ok and ok

    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
