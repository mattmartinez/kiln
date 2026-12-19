#!/usr/bin/env python3
"""Print a clean side-by-side scorecard from swe26/results.jsonl."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser(description="Summarize swe26 benchmark runs.")
    ap.add_argument("results", nargs="?", default=str(HERE / "results.jsonl"))
    ap.add_argument("--by-task", action="store_true", help="Show per-task breakdown")
    args = ap.parse_args()

    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    core_tasks = manifest["core_tasks"]

    rows = [
        json.loads(line)
        for line in Path(args.results).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    groups: dict[tuple[str, str], dict[str, dict]] = defaultdict(dict)
    for r in rows:
        groups[(r["model"], r["run"])][r["task"]] = r

    print("\n=== SWE26 Summary (6 Core Post-Cutoff 2026 OSS Tasks) ===")
    print(f"{'Model':26s} | {'Run':20s} | {'Solved':8s} | {'Turns':6s} | {'Tools':6s} | {'OutTok':8s} | {'Wall(s)':7s} | {'Cost':6s}")
    print("-" * 104)
    for (model, run), tmap in groups.items():
        core_rows = [tmap[t] for t in core_tasks if t in tmap]
        solved = sum(1 for r in core_rows if r["passed"])
        n = len(core_rows)
        turns = sum(r["turns"] for r in core_rows)
        tools = sum(r["tools"] for r in core_rows)
        out_tok = sum(r["out_tokens"] for r in core_rows)
        secs = sum(r["secs"] for r in core_rows)
        cost = sum(r["cost_usd"] for r in core_rows)
        print(f"{model:26s} | {run:20s} | {solved}/{n} ({100*solved//max(n,1):3d}%) | {turns:6d} | {tools:6d} | {out_tok:8d} | {secs:7d} | ${cost:5.2f}")

    if args.by_task:
        print("\n=== Per-Task Breakdown ===")
        cols = list(groups.keys())
        hdr = f"{'Task':30s} | " + " | ".join(f"{m[:23]:23s}" for m, _ in cols)
        print(hdr)
        print("-" * len(hdr))
        for t in core_tasks:
            cells = []
            for key in cols:
                r = groups[key].get(t)
                if not r:
                    cells.append(f"{'-':23s}")
                else:
                    tag = "PASS" if r["passed"] else "FAIL"
                    extra = f"${r['cost_usd']:.2f}" if r["cost_usd"] else f"{r['secs']}s"
                    cells.append(f"{tag} {r['score']}/{r['of']} ({r['turns']}t,{extra})"[:23].ljust(23))
            print(f"{t:30s} | " + " | ".join(cells))


if __name__ == "__main__":
    main()
