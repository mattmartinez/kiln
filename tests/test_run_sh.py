"""bench/swe26/run.sh end to end, with a stand-in for the sandbox and a fake model server."""
import json
import os
import pathlib
import platform
import shutil
import subprocess
import sys
import unittest

from tests import support
from tests.test_runs import BASALT, KILN, FakeServer, wait_for
import runs

RUN_SH = os.environ.get("TEST_RUN_SH") or str(pathlib.Path(runs.__file__).parent / "bench" / "swe26" / "run.sh")
TASKS = ["swe26_sympy_cse", "swe26_sympy_heurisch"]
SESSION = [{"type": "tool_execution_start", "toolName": "bash"},
           {"type": "turn_end", "message": {"usage": {"output": 100, "cost": {"total": 0.25}}}}]


@unittest.skipUnless(platform.system() == "Linux", "the stand-in covers the Linux sandbox")
class RunSh(unittest.TestCase):
    def setUp(self):
        shutil.rmtree(runs.runs_dir(), ignore_errors=True)
        self.dir = support.TMP / "run_sh" / self._testMethodName
        self.bin = self.dir / "bin"
        self.bin.mkdir(parents=True)
        for task in TASKS:
            for sub in ("project", "check"):
                (self.dir / "cache" / "tasks" / task / sub).mkdir(parents=True)
            (self.dir / "cache" / "tasks" / task / "project" / "TASK.md").write_text("Fix the bug.")
            solved = "PASS" if task == TASKS[0] else "FAIL"
            (self.dir / "cache" / "tasks" / task / "check" / "check.py").write_text(
                f"print('PASS  pass_to_pass'); print('{solved}  fail_to_pass'); print('SCORE {2 if solved == 'PASS' else 1}/2')")
        self.stub("omp", "echo omp/9.9.9")
        self.stub("sudo", "".join(f"echo '{json.dumps(e)}'\n" for e in SESSION))
        self.stub("kiln", f'exec "{sys.executable}" "{KILN}" "$@"')
        self.server = FakeServer({**BASALT, "/v1/models": {"data": [{"id": "qwen4", "meta": {"n_ctx": 196608}}]}})
        self.addCleanup(self.server.close)

    def stub(self, name: str, body: str) -> None:
        path = self.bin / name
        path.write_text(f"#!/usr/bin/env bash\n{body}\n")
        path.chmod(0o755)

    def env(self, **more) -> dict:
        return {**os.environ, "PATH": f"{self.bin}:/usr/bin:/bin", "SWE26_CACHE": str(self.dir / "cache"), "SWE26_OUT_ROOT": str(self.dir / "out"),
                "SWE26_RESULTS": str(self.dir / "results.jsonl"), "SWE26_BASE_URL": self.server.url, **more}

    def run_sh(self, *args, **env) -> subprocess.CompletedProcess:
        return subprocess.run(["bash", RUN_SH, *args], env=self.env(**env), capture_output=True, text=True, timeout=60)

    def rows(self) -> list[dict]:
        return [json.loads(line) for line in (self.dir / "results.jsonl").read_text().splitlines()]

    def test_a_finished_exam(self):
        done = self.run_sh("auto", "r1", *TASKS, SWE26_THINKING="high", SWE26_LIMIT="900", SWE26_EXTRA_PROMPT="Think first.\nThen act.")
        self.assertEqual(done.returncode, 0, done.stderr)
        (rec,) = runs.load_all()
        self.assertEqual((rec["kind"], rec["exam"], rec["name"], rec["model"], rec["source"]), ("exam", "swe26", "r1", "qwen4", "run.sh"))
        self.assertEqual((rec["status"], rec["exit"], rec["tasks"]), ("done", 0, TASKS))
        self.assertEqual(rec["score"], {"solved": 1, "done": 2, "of": 2, "timeouts": 0})
        self.assertEqual(rec["cost_usd"], 0.5)
        self.assertEqual(rec["engine"], {"name": "basalt", "version": "0.11.0", "build": "7c289c3fae"})
        self.assertEqual({k: rec["settings"][k] for k in ("thinking", "context", "time_limit_s", "extra_prompt", "omp_version")},
                         {"thinking": "high", "context": 196608, "time_limit_s": 900, "extra_prompt": "Think first.\nThen act.", "omp_version": "9.9.9"})
        self.assertEqual(rec["out_dir"], str(self.dir / "out" / "qwen4_r1"))
        row = self.rows()[0]
        self.assertEqual({k: row[k] for k in ("kiln_run", "thinking", "context", "time_limit_s", "extra_prompt", "workdir")},
                         {"kiln_run": rec["id"], "thinking": "high", "context": 196608, "time_limit_s": 900, "extra_prompt": "Think first.\nThen act.",
                          "workdir": str(self.dir / "out" / "qwen4_r1" / TASKS[0])})
        self.assertIsNotNone(runs.epoch(row["ended"]))

    def test_without_kiln_nothing_changes(self):
        (self.bin / "kiln").unlink()
        done = self.run_sh("qwen4", "r1", TASKS[0])
        self.assertEqual((done.returncode, done.stderr), (0, ""))
        self.assertEqual(runs.load_all(), [])
        self.assertNotIn("kiln_run", self.rows()[0])
        self.assertIsNone(self.rows()[0]["thinking"])

    def test_a_broken_kiln_does_not_stop_the_exam(self):
        self.stub("kiln", "echo no >&2; exit 1")
        self.assertEqual(self.run_sh("qwen4", "r1", TASKS[0]).returncode, 0)
        self.assertEqual(len(self.rows()), 1)

    def test_a_refused_run_is_failed(self):
        self.run_sh("qwen4", "r1", TASKS[0])
        again = self.run_sh("qwen4", "r1", TASKS[0])
        self.assertEqual(again.returncode, 1)
        self.assertEqual([(r["status"], r["exit"]) for r in runs.load_all()], [("failed", 1), ("done", 0)])

    def test_a_killed_run_is_stopped_and_not_done(self):
        self.stub("sudo", "sleep 3")
        proc = subprocess.Popen(["bash", RUN_SH, "qwen4", "r1", *TASKS], env=self.env(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        rec = wait_for(lambda: next(iter(runs.load_all()), None))
        self.assertEqual((rec["status"], rec["process"]["pid"]), ("running", proc.pid))
        wait_for(lambda: (self.dir / "out" / "qwen4_r1" / TASKS[0] / "stdout.jsonl").exists())
        proc.terminate()
        proc.wait(10)
        rec = runs.load(rec["id"])
        self.assertEqual((rec["status"], rec["exit"]), ("stopped", None))


if __name__ == "__main__":
    unittest.main()
