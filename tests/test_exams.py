"""What 05 Compare reads: every exam, every run of it, and what each run did on each task."""
import json
from unittest import mock

from tests.support import server
from tests.test_server_runs import RunCase
from tests.test_state import CORE, ROW
import runs


class Exams(RunCase):
    def suites(self) -> dict:
        return {s["id"]: s for s in server._read_exams()["suites"]}

    def record(self, name="r2", rows=(), **fields):
        path = self.dir / f"{name}-{len(runs.load_all())}.jsonl"
        path.write_text("".join(json.dumps({**ROW, "run": name, **r}) + "\n" for r in rows))
        return runs.create(**{"kind": "exam", "exam": "swe26", "name": name, "model": "m", "results": [str(path)], **fields})

    def test_an_unfinished_run_is_there_and_a_stretch_task_is_not(self):
        self.write(*self.run_rows(), {**ROW, "run": "probe", "task": CORE[0]}, {**ROW, "run": "stretch", "task": "swe26_sympy_subs"})
        suite = self.suites()["swe26"]
        self.assertEqual([t["id"] for t in suite["tasks"]], CORE)
        self.assertEqual({r["run"]: len(r["tasks"]) for r in suite["runs"]}, {"r1": 6, "probe": 1})

    def test_recorded_results_join_their_exam_wherever_the_file_is(self):
        self.write(*self.run_rows())
        rec = self.record(rows=[{"task": CORE[0], "passed": False, "timed_out": True, "score": 0, "tool_mix": None}], settings={"thinking": "high", "context": 1048576},
                          engine={"name": "openrouter"}, model="m")
        found = {r["run"]: r for r in self.suites()["swe26"]["runs"]}
        self.assertEqual((found["r2"]["record"], found["r2"]["live"], found["r2"]["tier"]), (rec["id"], True, "OPEN"))
        self.assertEqual(found["r2"]["settings"], {"thinking": "high", "context": 1048576})
        self.assertEqual(found["r2"]["tasks"][CORE[0]], {"passed": False, "timed_out": True, "score": 0, "secs": 10, "turns": 1, "tools": 1, "out_tokens": 100, "cost_usd": 0.0})
        self.assertEqual((found["r1"]["record"], found["r1"]["tier"]), (None, "LOCAL"))

    def test_an_exam_of_your_own_covers_the_tasks_its_runs_name(self):
        self.record("a", [{"task": "x"}, {"task": "y"}], exam="muse-20", tasks=["x", "y", "z"])
        self.record("b", [{"task": "w"}], exam="muse-20")
        suite = self.suites()["muse-20"]
        self.assertEqual({t["id"] for t in suite["tasks"]}, {"w", "x", "y", "z"})
        self.assertEqual({r["run"]: sorted(r["tasks"]) for r in suite["runs"]}, {"a": ["x", "y"], "b": ["w"]})

    def test_a_task_run_again_shows_the_newer_result(self):
        self.record("a", [{"task": CORE[0], "passed": False}], started="2026-12-01T00:00:00Z")
        self.record("a", [{"task": CORE[0], "passed": True}], started="2026-12-02T00:00:00Z")
        (run,) = self.suites()["swe26"]["runs"]
        self.assertTrue(run["tasks"][CORE[0]]["passed"])

    def test_a_model_shows_the_flavor_you_name(self):
        self.write(*self.run_rows())
        first = server._exams_sig()
        path = self.dir / "flavors.json"
        path.write_text(json.dumps({"other": "Wrong", ROW["model"][:2] + "*": "Mine", "*": "Too late"}))
        with mock.patch.object(server, "SWE26_FLAVORS_PATH", path):
            self.assertNotEqual(first, server._exams_sig())
            self.assertEqual({r["flavor"] for r in self.suites()["swe26"]["runs"]}, {"Mine"})

    def test_the_page_can_tell_when_results_changed(self):
        self.write(*self.run_rows())
        first = server._read_swe26_state()["suites_sig"]
        self.assertEqual((server._read_exams()["sig"], server._exams_sig()), (first, first))
        self.write(*self.run_rows(), {**ROW, "run": "r3", "task": CORE[0]})
        second = server._exams_sig()
        self.assertNotEqual(first, second)
        self.assertEqual(len(self.suites()["swe26"]["runs"]), 2)
        rec = self.record(rows=[{"task": CORE[0]}])
        third = server._exams_sig()
        runs.finish(rec["id"], 0)
        self.assertEqual(len({first, second, third, server._exams_sig()}), 4)

    def test_tiers(self):
        for model, engine, tier in (("claude-opus-5-6-high", None, "FRONTIER"), ("anthropic/claude-opus-5-6", "openrouter", "FRONTIER"),
                                    ("kimi-k3.1-pro-max", None, "OPEN"), ("glm-5.4-uncensored-high", "silk", "OPEN"), ("mistralai/mistral-5-flash", None, "OPEN"),
                                    ("qwen4-35b-unbound13-fable52-v1", None, "LOCAL"), ("muse-glimmer-1.5-30b", "basalt", "LOCAL"), ("qwen4-35b", "llama.cpp", "LOCAL"),
                                    ("muse-glimmer-1.5-30b", "Basalt v0.12.0 (33497cf2d7)", "LOCAL")):
            self.assertEqual(server._exam_tier(model, engine), tier, model)

    def test_a_local_run_with_a_placeholder_price_stays_local(self):
        self.write(*self.run_rows(cost_usd=0.02))
        self.assertEqual(self.suites()["swe26"]["runs"][0]["tier"], "LOCAL")

    def test_bad_rows_hide_nothing(self):
        self.write(*self.run_rows(), "{half", '{"model": "m"}\n', {**ROW, "run": "later", "task": CORE[0], "passed": None})
        (run,) = self.suites()["swe26"]["runs"]
        self.assertEqual(len(run["tasks"]), 6)

    def test_failed_check_counts_are_extracted_from_check_txt(self):
        out_dir = self.dir / "out"
        (out_dir / CORE[0]).mkdir(parents=True)
        (out_dir / CORE[0] / "check.txt").write_text(
            "PASS  pass_to_pass\nFAIL  fail_to_pass (hidden PR regression tests) :: tests finished: 182 passed, 1 failed, 44 skipped, in 0.9s\nSCORE 1/2\n"
        )
        (out_dir / CORE[1]).mkdir(parents=True)
        (out_dir / CORE[1] / "check.txt").write_text(
            "PASS  pass_to_pass\nFAIL  fail_to_pass :: tests finished: 179 passed, 3 failed, | 1 exceptions, in 0.9s\nSCORE 1/2\n"
        )
        (out_dir / CORE[5]).mkdir(parents=True)
        (out_dir / CORE[5] / "check.txt").write_text(
            "PASS  pass_to_pass\nFAIL  fail_to_pass :: Ran 102 tests in 0.08s | FAILED (failures=3, skipped=3)\nSCORE 1/2\n"
        )
        self.record(
            "counts",
            [
                {"task": CORE[0], "passed": False, "score": 1},
                {"task": CORE[1], "passed": False, "score": 1},
                {"task": CORE[2], "passed": True, "score": 2},
                {"task": CORE[5], "passed": False, "score": 1},
            ],
            out_dir=str(out_dir),
        )
        tasks = self.suites()["swe26"]["runs"][0]["tasks"]
        self.assertEqual(tasks[CORE[0]]["tests"], {"passed": 182, "total": 183})
        self.assertEqual(tasks[CORE[1]]["tests"], {"passed": 179, "total": 183})
        self.assertEqual(tasks[CORE[5]]["tests"], {"passed": 99, "total": 102})
        self.assertNotIn("tests", tasks[CORE[2]])

    def test_parser_handles_pytest_quiet_and_passing_suites(self):
        self.assertEqual(
            server._parse_check_counts("PASS  pass_to_pass\nFAIL  fail_to_pass :: 2 failed, 32 passed in 3.26s\nSCORE 1/2\n"),
            {"passed": 32, "total": 34},
        )
        self.assertEqual(
            server._parse_test_output_counts("2 failed, 120 passed, 8278 deselected in 3.74s\n", allow_pass=True),
            {"passed": 120, "total": 122},
        )
        self.assertEqual(
            server._parse_test_output_counts("122 passed, 8278 deselected in 3.47s\n", allow_pass=True),
            {"passed": 122, "total": 122},
        )
        self.assertEqual(
            server._parse_test_output_counts("tests finished: 183 passed, 44 skipped, 8 expected to fail, in 0.92 seconds\n", allow_pass=True),
            {"passed": 183, "total": 183},
        )
        self.assertEqual(
            server._parse_test_output_counts("Ran 102 tests in 0.09s\n\nOK (skipped=3)\n", allow_pass=True),
            {"passed": 102, "total": 102},
        )

    def test_live_shadow_subtests_hill_climb_without_touching_workspace(self):
        import os
        import time

        tid = "swe26_demo_climb"
        cache_dir = self.dir / "swe26-cache"
        tcache = cache_dir / "tasks" / tid
        (tcache / "project").mkdir(parents=True)
        (tcache / "check" / "tests_post").mkdir(parents=True)
        (tcache / "project" / "mod.py").write_text("SCORE = 1\n", encoding="utf-8")
        (tcache / "project" / "test_mod.py").write_text("VISIBLE = True\n", encoding="utf-8")
        (tcache / "check" / "tests_post" / "test_mod.py").write_text(
            "import mod\n"
            "s = int(mod.SCORE)\n"
            "tot = 3\n"
            "if s >= tot:\n"
            "    print(f'tests finished: {tot} passed, in 0.01 seconds')\n"
            "else:\n"
            "    print(f'tests finished: {s} passed, {tot - s} failed, in 0.01 seconds')\n"
            "    raise SystemExit(1)\n",
            encoding="utf-8",
        )
        manifest_path = self.dir / "manifest.json"
        manifest_path.write_text(json.dumps({
            "tasks": {
                tid: {
                    "test_files": ["test_mod.py"],
                    "pythonpath": ["."],
                    "test_cmd": ["python3", "test_mod.py"],
                    "use_django_runtests": None,
                }
            }
        }), encoding="utf-8")

        task_dir = self.dir / "out" / "run1" / tid
        proj = task_dir / "proj"
        proj.mkdir(parents=True)
        (proj / "mod.py").write_text("SCORE = 1\n", encoding="utf-8")
        (proj / "test_mod.py").write_text("VISIBLE = True\n", encoding="utf-8")
        # Backdate template copy so unmodified files look older than task_dir creation
        old = time.time() - 3600
        os.utime(proj / "mod.py", (old, old))
        os.utime(proj / "test_mod.py", (old, old))
        (task_dir / "stdout.jsonl").write_text("{}\n", encoding="utf-8")

        orig_cache, orig_manifest = server.SWE26_CACHE_DIR, server.SWE26_MANIFEST_PATH
        orig_scan, orig_cool = server._LIVE_TEST_SCAN_INTERVAL_S, server._LIVE_TEST_COOLDOWN_S
        server.SWE26_CACHE_DIR = cache_dir
        server.SWE26_MANIFEST_PATH = manifest_path
        server._SWE26_MANIFEST_CACHE = None
        server._LIVE_TEST_SCAN_INTERVAL_S = 0.0
        server._LIVE_TEST_COOLDOWN_S = 0.0
        server._LIVE_TEST_CACHE.clear()
        server._TASK_BASELINE_CACHE.pop(tid, None)
        try:
            def wait_for(want_passed, want_status, tools):
                deadline = time.time() + 5.0
                snap = None
                while time.time() < deadline:
                    snap = server._probe_live_subtests(task_dir, tid, tools)
                    if snap and not snap["checking"] and snap["passed"] == want_passed and snap["status"] == want_status:
                        return snap
                    time.sleep(0.05)
                self.fail(f"Timed out waiting for ({want_passed}, {want_status}), got {snap}")

            s1 = wait_for(1, "fail", tools=1)
            self.assertEqual((s1["passed"], s1["total"], s1["baseline"], s1["delta"]), (1, 3, 1, 0))
            self.assertEqual((proj / "test_mod.py").read_text(encoding="utf-8"), "VISIBLE = True\n")
            self.assertFalse((proj / ".check").exists())

            (proj / "mod.py").write_text("SCORE = 2\n", encoding="utf-8")
            s2 = wait_for(2, "fail", tools=2)
            self.assertEqual((s2["passed"], s2["delta"], s2["best"]), (2, 1, 2))
            self.assertEqual([h["passed"] for h in s2["history"]], [1, 2])

            (proj / "mod.py").write_text("SCORE = 3\n", encoding="utf-8")
            s3 = wait_for(3, "pass", tools=3)
            self.assertEqual((s3["passed"], s3["delta"], s3["best"]), (3, 2, 3))
            self.assertEqual([h["passed"] for h in s3["history"]], [1, 2, 3])

            (proj / "mod.py").write_text("def broken(:\n", encoding="utf-8")
            s4 = wait_for(None, "error", tools=4)
            self.assertEqual((s4["total"], s4["best"]), (3, 3))
            self.assertTrue(s4["error"])

            (task_dir / "check.txt").write_text("SCORE 2/2\n", encoding="utf-8")
            self.assertIsNone(server._probe_live_subtests(task_dir, tid, tools=5))
        finally:
            server.SWE26_CACHE_DIR = orig_cache
            server.SWE26_MANIFEST_PATH = orig_manifest
            server._SWE26_MANIFEST_CACHE = None
            server._LIVE_TEST_SCAN_INTERVAL_S = orig_scan
            server._LIVE_TEST_COOLDOWN_S = orig_cool
            server._LIVE_TEST_CACHE.clear()
            server._TASK_BASELINE_CACHE.pop(tid, None)

    def test_the_route(self):
        self.write(*self.run_rows())
        port = self.serve()
        status, body = self.get(port, "/api/exams")
        self.assertEqual((status, body["sig"], [s["id"] for s in body["suites"]]), (200, self.get(port)[1]["exam"]["suites_sig"], ["swe26"]))
