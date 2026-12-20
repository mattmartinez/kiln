#!/usr/bin/env python3
"""Summarize and ingest SREGym benchmark results for KILN.

Usage:
  # Print leaderboard summary from bench/sregym/results.jsonl
  python3 bench/sregym/report.py [results.jsonl]

  # Normalize a SREGym results/<timestamp>/ directory into results.jsonl
  python3 bench/sregym/report.py --ingest <run_dir> [--run <name>] [--model <label>] [--out <results.jsonl>]
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import pathlib
import sys


HERE = pathlib.Path(__file__).resolve().parent


def _to_bool(val: object) -> bool | None:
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


def _to_float(val: object) -> float | None:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.lower() in ("none", "nan", "n/a"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _to_int(val: object) -> int | None:
    f = _to_float(val)
    return int(round(f)) if f is not None else None


def _strip_provider_prefix(model: str) -> str:
    m = (model or "").strip()
    for prefix in ("openai/", "litellm/"):
        if m.startswith(prefix):
            return m[len(prefix):]
    return m


def _read_phases(problem_dir: pathlib.Path) -> list[dict]:
    files = sorted(problem_dir.glob("phases_attempt*.jsonl"), key=lambda p: p.name)
    if not files:
        return []
    events = []
    for ln in files[-1].read_text(encoding="utf-8", errors="replace").splitlines():
        if not ln.strip():
            continue
        try:
            events.append(json.loads(ln))
        except Exception:
            pass
    return events


def _read_trajectory_metrics(problem_dir: pathlib.Path) -> dict:
    run_dirs = sorted(
        [d for d in problem_dir.glob("run_*") if d.is_dir()],
        key=lambda p: p.name,
    )
    out = {
        "steps": None,
        "in_tokens": None,
        "cached_tokens": None,
        "out_tokens": None,
        "reasoning_tokens": None,
        "cost_usd": None,
        "model": None,
    }
    if not run_dirs:
        return out
    rdir = run_dirs[-1]
    traj_path = rdir / "trajectory.json"
    if traj_path.exists():
        try:
            traj = json.loads(traj_path.read_text(encoding="utf-8", errors="replace"))
            fm = traj.get("final_metrics") or {}
            extra = fm.get("extra") or {}
            out["in_tokens"] = _to_int(fm.get("total_prompt_tokens"))
            out["out_tokens"] = _to_int(fm.get("total_completion_tokens"))
            out["cached_tokens"] = _to_int(fm.get("total_cached_tokens"))
            out["reasoning_tokens"] = _to_int(extra.get("reasoning_tokens"))
            out["cost_usd"] = _to_float(fm.get("total_cost_usd"))
            stages = ((traj.get("extra") or {}).get("sregym") or {}).get("stages") or []
            if stages:
                out["steps"] = sum(int(s.get("num_steps") or 0) for s in stages)
            elif fm.get("total_steps") is not None:
                out["steps"] = _to_int(fm.get("total_steps"))
            for st in traj.get("steps") or []:
                m_extra = (st.get("metrics") or {}).get("extra") or {}
                mname = m_extra.get("model_name") or m_extra.get("model")
                if mname:
                    out["model"] = str(mname)
                    break
        except Exception:
            pass
    usage_path = rdir / "stratus_usage.jsonl"
    if out["in_tokens"] is None and usage_path.exists():
        try:
            in_t = out_t = cache_t = reas_t = 0
            cost_sum = 0.0
            has_cost = False
            cnt = 0
            for ln in usage_path.read_text(encoding="utf-8", errors="replace").splitlines():
                if not ln.strip():
                    continue
                ev = json.loads(ln)
                cnt += 1
                in_t += int(ev.get("input_tokens") or 0)
                out_t += int(ev.get("output_tokens") or 0)
                cache_t += int((ev.get("input_token_details") or {}).get("cache_read") or 0)
                reas_t += int((ev.get("output_token_details") or {}).get("reasoning") or 0)
                if ev.get("cost_usd") is not None:
                    cost_sum += float(ev["cost_usd"])
                    has_cost = True
                if not out["model"] and ev.get("model"):
                    out["model"] = str(ev["model"])
            if cnt:
                out["in_tokens"] = in_t
                out["out_tokens"] = out_t
                out["cached_tokens"] = cache_t
                out["reasoning_tokens"] = reas_t
                out["steps"] = out["steps"] or cnt
                if has_cost:
                    out["cost_usd"] = round(cost_sum, 4)
        except Exception:
            pass
    return out


def parse_sregym_run_dir(
    run_dir: pathlib.Path,
    run_name: str = "",
    model_override: str = "",
    cost_override: float | None = None,
) -> list[dict]:
    """Parse all problems inside one SREGym results/<ts>/ directory into normalized rows."""
    run_dir = run_dir.resolve()
    run_id = run_name.strip() or run_dir.name
    rows: list[dict] = []

    # Discover agent subdirs (e.g. stratus/, claudecode/, codex/)
    agent_dirs = [d for d in sorted(run_dir.iterdir()) if d.is_dir() and not d.name.startswith(".")]
    for agent_dir in agent_dirs:
        agent = agent_dir.name
        all_csv = run_dir / f"{agent}_ALL_results.csv"
        csv_by_problem: dict[str, dict] = {}
        if all_csv.exists():
            try:
                with all_csv.open("r", encoding="utf-8", errors="replace", newline="") as fh:
                    for rec in csv.DictReader(fh):
                        pid = (rec.get("problem_id") or "").strip()
                        if pid:
                            csv_by_problem[pid] = rec
            except Exception:
                pass

        prob_dirs = [d for d in sorted(agent_dir.iterdir()) if d.is_dir() and not d.name.startswith(".")]
        seen_problems: set[str] = set()
        for pdir in prob_dirs:
            pid = pdir.name
            seen_problems.add(pid)
            rec = csv_by_problem.get(pid)
            if rec is None:
                cands = [
                    pdir / f"{pid}_{agent}_results.csv",
                    pdir / f"_running_{pid}_{agent}_results.csv",
                ]
                for cp in cands:
                    if cp.exists():
                        try:
                            with cp.open("r", encoding="utf-8", errors="replace", newline="") as fh:
                                cr = list(csv.DictReader(fh))
                                if cr:
                                    rec = cr[-1]
                                    break
                        except Exception:
                            pass
            rec = rec or {}
            phases = _read_phases(pdir)
            tmetrics = _read_trajectory_metrics(pdir)

            raw_model = model_override.strip() or next((e.get("model") for e in phases if e.get("model")), None) or tmetrics.get("model") or ""
            model = _strip_provider_prefix(str(raw_model))
            raw_judge = next((e.get("judge_model") for e in phases if e.get("judge_model")), None) or ""
            judge_model = _strip_provider_prefix(str(raw_judge))

            diag_passed = _to_bool(rec.get("Diagnosis.success"))
            if diag_passed is None:
                diag_passed = _to_bool(rec.get("Diagnosis.judgment"))
            diag_score = _to_float(rec.get("Diagnosis.accuracy"))
            if diag_score is None:
                diag_score = _to_float(rec.get("Diagnosis.composite_score"))
            if diag_score is not None and diag_score <= 1.0 and diag_score > 0.0:
                diag_score = round(diag_score * 100.0, 2)
            elif diag_score is not None:
                diag_score = round(diag_score, 2)

            mit_passed = _to_bool(rec.get("Mitigation.success"))
            mit_reason = (rec.get("Mitigation.reason") or "").strip()
            if not mit_reason and mit_passed is False:
                mit_reason = (rec.get("Mitigation.failure_class") or "").strip()

            ttl_s = _to_float(rec.get("TTL"))
            ttm_s = _to_float(rec.get("TTM"))
            phase_secs = 0.0
            has_phase_secs = False
            for k, v in rec.items():
                if k.startswith("phase.") and k.endswith(".duration_s"):
                    fv = _to_float(v)
                    if fv is not None:
                        phase_secs += fv
                        has_phase_secs = True
            if not has_phase_secs and phases:
                starts = [float(e["wall"]) for e in phases if e.get("wall") is not None]
                if len(starts) >= 2:
                    phase_secs = max(0.0, max(starts) - min(starts))
                    has_phase_secs = True
            secs = round(phase_secs, 1) if has_phase_secs else None

            ts = ""
            if phases:
                ts = str(phases[-1].get("ts") or phases[0].get("ts") or "")
            if not ts:
                ts = datetime.datetime.fromtimestamp(pdir.stat().st_mtime, tz=datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

            profile = (rec.get("deployment_profile") or "").strip() or "svelte"
            run_status = (rec.get("run_status") or "").strip()
            if not run_status:
                if phases and phases[-1].get("phase") == "cleanup" and phases[-1].get("event") == "end":
                    run_status = "complete"
                else:
                    run_status = "running"

            cost_val = cost_override if cost_override is not None else tmetrics.get("cost_usd")
            if cost_val is None and str(raw_model).startswith("openai/"):
                cost_val = 0.0

            rows.append({
                "suite": "sregym",
                "ts": ts,
                "model": model or "unknown",
                "run": run_id,
                "agent": agent,
                "profile": profile,
                "judge_model": judge_model or model or "unknown",
                "problem": pid,
                "diagnosis_passed": diag_passed,
                "diagnosis_score": diag_score,
                "mitigation_passed": mit_passed,
                "mitigation_reason": mit_reason or None,
                "ttl_s": round(ttl_s, 1) if ttl_s is not None else None,
                "ttm_s": round(ttm_s, 1) if ttm_s is not None else None,
                "secs": secs,
                "steps": tmetrics.get("steps"),
                "in_tokens": tmetrics.get("in_tokens"),
                "cached_tokens": tmetrics.get("cached_tokens"),
                "out_tokens": tmetrics.get("out_tokens"),
                "reasoning_tokens": tmetrics.get("reasoning_tokens"),
                "cost_usd": round(float(cost_val), 4) if cost_val is not None else None,
                "run_status": run_status,
                "artifacts_dir": f"{run_dir.name}/{agent}/{pid}",
            })
    return rows


def ingest_run(run_dir: pathlib.Path, out_path: pathlib.Path, run_name: str = "", model: str = "", force: bool = False) -> int:
    rows = parse_sregym_run_dir(run_dir, run_name=run_name, model_override=model)
    if not rows:
        print(f"No SREGym problem results found in {run_dir}", file=sys.stderr)
        return 0
    existing_keys: set[tuple[str, str, str]] = set()
    if out_path.exists() and not force:
        for ln in out_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not ln.strip():
                continue
            try:
                r = json.loads(ln)
                existing_keys.add((str(r.get("model") or ""), str(r.get("run") or ""), str(r.get("problem") or "")))
            except Exception:
                pass
    out_path.parent.mkdir(parents=True, exist_ok=True)
    added = 0
    with out_path.open("a", encoding="utf-8") as fh:
        for row in rows:
            key = (row["model"], row["run"], row["problem"])
            if not force and key in existing_keys:
                continue
            fh.write(json.dumps(row) + "\n")
            existing_keys.add(key)
            added += 1
    print(f"Ingested {added} SREGym row(s) from {run_dir.name} into {out_path}")
    return added


def print_summary(res_path: pathlib.Path) -> None:
    if not res_path.exists():
        print(f"No results yet at {res_path}")
        return
    rows = []
    for ln in res_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if ln.strip():
            try:
                rows.append(json.loads(ln))
            except Exception:
                pass
    if not rows:
        print(f"No results yet at {res_path}")
        return
    by_run: dict[tuple[str, str, str, str], dict[str, dict]] = {}
    for r in rows:
        key = (
            str(r.get("model") or "unknown"),
            str(r.get("run") or "unknown"),
            str(r.get("agent") or "stratus"),
            str(r.get("profile") or "svelte"),
        )
        by_run.setdefault(key, {})[str(r.get("problem") or "")] = r

    print("\n=== SREGym Summary (Diagnosis / Mitigation) ===")
    print(f"{'Model':34s} | {'Run':16s} | {'Prof':6s} | {'Diag':6s} | {'Mit':6s} | {'Both':6s} | {'OutTok':8s} | {'Cost':6s}")
    print("-" * 108)
    for (model, run, _agent, profile), pmap in by_run.items():
        items = list(pmap.values())
        n = len(items)
        diag_ok = sum(1 for r in items if r.get("diagnosis_passed") is True)
        mit_ok = sum(1 for r in items if r.get("mitigation_passed") is True)
        both_ok = sum(1 for r in items if r.get("diagnosis_passed") is True and r.get("mitigation_passed") is True)
        out_tok = sum(int(r.get("out_tokens") or 0) for r in items)
        costs = [float(r["cost_usd"]) for r in items if r.get("cost_usd") is not None]
        cost_s = f"${sum(costs):5.2f}" if costs else "   n/a"
        print(f"{model[:34]:34s} | {run[:16]:16s} | {profile[:6]:6s} | {diag_ok:2d}/{n:<3d} | {mit_ok:2d}/{n:<3d} | {both_ok:2d}/{n:<3d} | {out_tok:8d} | {cost_s}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize or ingest SREGym benchmark results.")
    parser.add_argument("results", nargs="?", default=str(HERE / "results.jsonl"), help="Path to SREGym results.jsonl")
    parser.add_argument("--ingest", type=str, default=None, help="Ingest a SREGym results/<timestamp>/ run directory")
    parser.add_argument("--run", type=str, default="", help="Run name label when ingesting")
    parser.add_argument("--model", type=str, default="", help="Override model label when ingesting")
    parser.add_argument("--out", type=str, default=None, help="Destination JSONL path when ingesting")
    parser.add_argument("--force", action="store_true", help="Append even if (model, run, problem) already exists")
    args = parser.parse_args()
    if args.ingest:
        dest = pathlib.Path(args.out or args.results).expanduser()
        ingest_run(pathlib.Path(args.ingest).expanduser(), dest, run_name=args.run, model=args.model, force=args.force)
        return 0
    print_summary(pathlib.Path(args.results).expanduser())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
