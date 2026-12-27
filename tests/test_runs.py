"""Run records: the files, the `kiln` command, and what KILN says about the engine that served a run."""
import http.server
import json
import os
import pathlib
import signal
import stat
import subprocess
import sys
import threading
import time
import unittest
from unittest import mock

from tests import support  # noqa: F401  (points KILN at an empty state folder)
import runs

KILN = str(pathlib.Path(runs.__file__).resolve())


def kiln(*args, **kw) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, KILN, *args], capture_output=True, text=True, timeout=30, **kw)


def wait_for(check, seconds: float = 10):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        value = check()
        if value:
            return value
        time.sleep(0.05)
    raise AssertionError("timed out")


def newest() -> dict:
    return runs.load_all()[0]


class Clean(unittest.TestCase):
    def setUp(self):
        for folder in runs.runs_dir().glob("*"):
            for f in folder.iterdir():
                f.unlink()
            folder.rmdir()
        self.dir = support.TMP / "work" / self.id()
        self.dir.mkdir(parents=True)

    def rows(self, name: str, *rows: dict) -> str:
        path = self.dir / name
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return str(path)


def row(run: str, task: str, passed: bool = True, **more) -> dict:
    return {"run": run, "model": "m", "task": task, "passed": passed, "secs": 60, "cost_usd": 0.5, **more}


class Records(Clean):
    def test_two_runs_in_the_same_second_get_their_own_folder(self):
        a, b = (runs.create(name="x", started="2026-12-24T10:00:00Z") for _ in range(2))
        self.assertNotEqual(a["id"], b["id"])
        self.assertEqual(len(runs.load_all()), 2)

    def test_files_are_private(self):
        folder = runs.runs_dir() / runs.create(name="x")["id"]
        self.assertEqual(stat.S_IMODE(folder.stat().st_mode), 0o700)
        self.assertEqual(stat.S_IMODE((folder / "run.json").stat().st_mode), 0o600)

    def test_a_typo_is_refused(self):
        with self.assertRaises(ValueError):
            runs.create(name="x", modle="m")
        with self.assertRaises(ValueError):
            runs.update("../../etc", name="x")

    def test_settings_and_progress_are_merged(self):
        run_id = runs.create(name="x", settings={"thinking": "high"}, progress={"done": 1, "of": 6})["id"]
        runs.update(run_id, settings={"context": 4096}, progress={"done": 2})
        rec = runs.load(run_id)
        self.assertEqual(rec["settings"], {"thinking": "high", "context": 4096})
        self.assertEqual(rec["progress"], {"done": 2, "of": 6})

    def test_parallel_writers_lose_nothing(self):
        run_id = runs.create(name="x")["id"]
        threads = [threading.Thread(target=runs.update, args=(run_id,), kwargs={"settings": {f"k{i}": i}}) for i in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(len(runs.load(run_id)["settings"]), 20)

    def test_secrets_never_reach_the_record(self):
        key = "k" * 20
        for command in (f"x --api-key {key}", f"API_KEY={key} x", f"X_TOKEN='{key}' x", f"curl -H 'Authorization: Bearer {key}'",
                        f"x sk-{key}", f"x rpa_{key}", f"x --password={key}"):
            self.assertNotIn(key, runs.create(name="x", command=command)["command"], command)
        plain = "bash run.sh --max-tokens 65536 --key-file /home/me/key --token-budget 5000"
        self.assertEqual(runs.create(name="x", command=plain)["command"], plain)

    def test_a_reused_pid_is_not_the_same_process(self):
        me = runs.process_identity(os.getpid())
        self.assertTrue(runs.is_alive(me))
        self.assertFalse(runs.is_alive({**me, "started": me["started"] - 1}))
        self.assertFalse(runs.is_alive({**me, "boot": "another boot"}))

    def test_a_run_whose_process_died_is_closed_as_lost(self):
        child = subprocess.Popen(["sleep", "30"])
        rec = runs.create(name="x", process=runs.process_identity(child.pid))
        self.assertEqual(newest()["status"], "running")
        child.kill()
        child.wait()
        self.assertEqual(newest()["status"], "running", "its own `kiln end` may still be on the way")
        old = time.time() - 60
        os.utime(runs.runs_dir() / rec["id"] / "run.json", (old, old))
        path = runs.runs_dir() / rec["id"] / "run.json"
        data = json.loads(path.read_text())
        data["started"] = runs.iso(old - 60)
        path.write_text(json.dumps(data))
        os.utime(path, (old, old))
        rec = newest()
        self.assertEqual((rec["status"], rec["exit"]), ("lost", None))
        self.assertAlmostEqual(runs.epoch(rec["ended"]), old, delta=2)


class Queue(Clean):
    """A run that waits for its turn. Its script says so in its note."""
    QUEUED, LATER = "2026-12-24T10:00:00Z", "2026-12-24T16:00:00Z"

    def waiting(self, note: str = "Queued: starts when the sweep ends", **progress) -> str:
        return runs.create(name="x", started=self.QUEUED, progress={"note": note, **progress})["id"]

    def later(self, run_id: str, **fields) -> tuple:
        with mock.patch.object(runs, "now_iso", lambda: self.LATER):
            rec = runs.update(run_id, **fields)
        return rec["queued"], rec["started"]

    def test_only_a_note_that_starts_with_queued_says_that_a_run_waits(self):
        for note, waits in (("Queued: starts when the sweep ends", True), ("Queued", True), ("Running: two tries", False),
                            ("Queued 34 tasks", False), ("queued: 5, running: 2", False), ("", False), (None, False)):
            self.assertEqual(runs.is_queued(runs.load(self.waiting(note))), waits, note)
        for progress in (None, [], ["Queued"]):
            self.assertFalse(runs.is_queued(runs.create(name="x", progress=progress)), progress)

    def test_the_wait_is_no_part_of_its_time(self):
        run_id = self.waiting(done=0, of=34)
        self.assertEqual(self.later(run_id, settings={"context": 4096}), (None, self.QUEUED), "it still waits")
        self.assertEqual(self.later(run_id, progress={"note": "Running: two tries"}), (self.QUEUED, self.LATER))
        self.later(run_id, progress={"note": "Queued: waits for the GPU again"})
        with mock.patch.object(runs, "now_iso", lambda: "2026-12-24T20:00:00Z"):
            self.assertEqual(runs.update(run_id, progress={"note": "Running"})["started"], self.LATER, "only the first wait moves the start")

    def test_a_run_that_did_some_work_or_ends_in_the_queue_keeps_its_start(self):
        self.assertEqual(self.later(self.waiting(done=12, of=34), progress={"note": "Running"}), (None, self.QUEUED))
        run_id = self.waiting()
        runs.finish(run_id, 143)
        rec = runs.load(run_id)
        self.assertEqual((rec["status"], rec["queued"], rec["started"], runs.is_queued(rec)), ("stopped", None, self.QUEUED, False))

    def test_the_command_ends_the_wait_and_the_list_shows_it(self):
        run_id = self.waiting(done=0, of=34)
        self.assertIn(" queued ", kiln("list").stdout)
        done = kiln("set", run_id, "--note", "Running: two tries")
        self.assertEqual((done.returncode, done.stderr), (0, ""))
        self.assertIn(" running ", kiln("list").stdout)
        self.assertAlmostEqual(runs.epoch(runs.load(run_id)["started"]), time.time(), delta=10)

    def test_a_queued_run_whose_process_died_is_lost(self):
        child, old = subprocess.Popen(["sleep", "30"]), time.time() - 60
        rec = runs.create(name="x", started=runs.iso(old), process=runs.process_identity(child.pid), progress={"note": "Queued: waits"})
        self.assertTrue(runs.is_queued(newest()))
        child.kill()
        child.wait()
        os.utime(runs.runs_dir() / rec["id"] / "run.json", (old, old))
        self.assertEqual(newest()["status"], "lost")


class Results(Clean):
    def test_a_shared_file_gives_each_run_its_own_rows(self):
        path = self.rows("r.jsonl", row("a", "t1"), row("a", "t2", False, timed_out=True), row("b", "t1"), row("a", "t1", False))
        a, b, c = (runs.create(name=n, model="m", results=[path]) for n in "abc")
        self.assertEqual(runs.score(a, runs.read_rows(a)), {"solved": 0, "done": 2, "of": 2, "timeouts": 1})
        self.assertEqual(len(runs.read_rows(b)), 1)
        self.assertEqual(runs.read_rows(c), [])

    def test_a_new_run_does_not_inherit_the_last_runs_rows(self):
        path = self.rows("r.jsonl", row("a", "t1"))
        old = time.time() - 100
        os.utime(path, (old, old))
        rec = runs.create(name="b", model="m", results=[path])
        self.assertEqual(runs.read_rows(rec), [])

    def test_a_file_the_run_wrote_counts_under_any_name(self):
        rec = runs.create(name="run_step5_eval", started=runs.iso(time.time() - 60), results=[str(self.dir / "*.jsonl")])
        self.rows("r.jsonl", row("v2-r1", "t1"), row("v2-r1", "t2"))
        self.assertEqual(len(runs.read_rows(rec)), 2)

    def test_the_record_keeps_its_score_when_the_file_goes_away(self):
        path = self.rows("r.jsonl", row("a", "t1"), row("a", "t2", False))
        rec = runs.create(name="a", model="m", results=[path], tasks=["t1", "t2", "t3"])
        runs.finish(rec["id"], 0)
        os.unlink(path)
        rec = newest()
        self.assertEqual(rec["score"], {"solved": 1, "done": 2, "of": 3, "timeouts": 0})
        self.assertEqual((rec["status"], rec["cost_usd"]), ("done", 1.0))

    def test_broken_lines_are_skipped(self):
        path = self.dir / "r.jsonl"
        path.write_text('{"task": "t1", "run": "a", "model": "m", "passed": true}\n[1]\n{"task": "t2", "ru')
        self.assertEqual(len(runs.read_rows(runs.create(name="a", model="m", results=[str(path)]))), 1)


class Command(Clean):
    def test_run_keeps_the_output_and_the_exit_code(self):
        done = kiln("run", "--", sys.executable, "-c", "import os; print('hello', os.environ['KILN_RUN_ID']); raise SystemExit(3)")
        rec = newest()
        self.assertEqual(done.returncode, 3)
        self.assertIn(f"hello {rec['id']}", done.stdout)
        self.assertIn("hello", pathlib.Path(rec["log"]).read_text())
        self.assertEqual((rec["status"], rec["exit"]), ("failed", 3))
        self.assertIsNotNone(rec["ended"])

    def test_run_names_the_kind_after_the_script(self):
        for name, kind in (("run_step4_train_v2.py", "train"), ("run_step5_eval_v2.py", "exam"), ("step3_mine.py", "collect"), ("x.py", "other")):
            (self.dir / name).write_text("")
            kiln("run", "--", sys.executable, str(self.dir / name))
            self.assertEqual(newest()["kind"], kind, name)
            self.assertEqual(newest()["name"], name[:-3])
            for folder in runs.runs_dir().glob("*"):
                for f in folder.iterdir():
                    f.unlink()
                folder.rmdir()

    def test_an_exam_name_makes_it_an_exam(self):
        # The rows name no run and no model, so both come from the options.
        rows = self.dir / "out.jsonl"
        code = f"import json; print(json.dumps({{'task': 't1', 'passed': True}}), file=open({str(rows)!r}, 'w'))"
        done = kiln("run", "--exam", "mine", "--name", "s1", "--model", "m", "--results", str(rows), "--", sys.executable, "-c", code)
        self.assertEqual(done.returncode, 0, done.stderr)
        rec = newest()
        self.assertEqual((rec["kind"], rec["exam"], rec["score"]["solved"]), ("exam", "mine", 1))
        kiln("run", "--exam", "mine", "--kind", "other", "--", "true")
        self.assertEqual(newest()["kind"], "other")

    def test_a_missing_command_is_reported_and_recorded(self):
        done = kiln("run", "--", "no-such-command-here")
        self.assertEqual((done.returncode, newest()["status"]), (127, "failed"))
        self.assertEqual(kiln("run", "echo").returncode, 2)

    def start_wrapped(self, script: str, *prefix) -> tuple[subprocess.Popen, dict]:
        proc = subprocess.Popen([*prefix, sys.executable, KILN, "run", "--", "bash", "-c", script],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        self.addCleanup(proc.wait)
        rec = wait_for(lambda: next((r for r in runs.load_all() if r["process"]), None))
        return proc, rec

    def test_a_stop_reaches_the_command(self):
        proc, rec = self.start_wrapped("trap 'echo bye; exit 143' TERM; echo ready; while :; do sleep 0.1; done")
        wait_for(lambda: "ready" in pathlib.Path(rec["log"]).read_text())
        proc.terminate()
        self.assertEqual(proc.wait(10), 143)
        self.assertEqual(newest()["status"], "stopped")
        self.assertIn("bye", pathlib.Path(rec["log"]).read_text())

    def test_the_job_outlives_its_wrapper(self):
        proc, rec = self.start_wrapped("for i in 1 2 3 4 5 6 7 8 9 10; do echo line $i; sleep 0.1; done")
        wait_for(lambda: "line 1" in pathlib.Path(rec["log"]).read_text())
        proc.kill()
        proc.wait()
        self.assertEqual(newest()["status"], "running")
        wait_for(lambda: "line 10" in pathlib.Path(rec["log"]).read_text())

    def test_nohup_still_holds(self):
        proc, rec = self.start_wrapped("echo ready; sleep 1; echo survived", "nohup")
        wait_for(lambda: "ready" in pathlib.Path(rec["log"]).read_text())
        os.killpg(proc.pid, signal.SIGHUP)
        self.assertEqual(proc.wait(10), 0)
        self.assertIn("survived", pathlib.Path(rec["log"]).read_text())

    def script(self, text: str) -> str:
        path = self.dir / "run.sh"
        path.write_text(f"#!/usr/bin/env bash\nset -uo pipefail\nkiln() {{ '{sys.executable}' '{KILN}' \"$@\"; }}\n{text}")
        return str(path)

    def test_start_watches_the_script_and_not_its_subshell(self):
        path = self.script('id=$(kiln start --name a --model m)\necho "$id $$"\nsleep 1\nkiln end "$id" --exit 0\n')
        proc = subprocess.Popen(["bash", path], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        run_id, pid = proc.stdout.readline().split()
        self.assertEqual(runs.load(run_id)["process"]["pid"], int(pid))
        self.assertEqual(runs.load(run_id)["command"], f"bash {path}")
        proc.communicate(timeout=20)
        self.assertEqual(runs.load(run_id)["status"], "done")

    def test_a_wrapped_script_that_records_itself_has_one_record(self):
        path = self.script('id=$(kiln start --kind exam --name a --pid $$)\nkiln end "$id" --exit 0\n')
        self.assertEqual(kiln("run", "--", "bash", path).returncode, 0)
        self.assertEqual([(r["name"], r["kind"], r["status"]) for r in runs.load_all()], [("a", "exam", "done")])

    def test_a_driver_that_starts_runs_becomes_their_parent(self):
        inner = self.script('id=$(kiln start --name inner --pid $$)\nkiln end "$id" --exit 0\n')
        self.assertEqual(kiln("run", "--name", "outer", "--", "bash", "-c", f"bash {inner}; true").returncode, 0)
        found = {r["name"]: r for r in runs.load_all()}
        self.assertEqual(found["inner"]["parent"], found["outer"]["id"])

    def test_add_reads_the_run_from_its_rows(self):
        path = self.rows("r.jsonl", row("old", "t1"), row("old", "t2", False))
        ended = time.time() - 3600
        os.utime(path, (ended, ended))
        done = kiln("add", "--exam", "swe26", "--results", path)
        self.assertEqual(done.returncode, 0, done.stderr)
        rec = runs.load(done.stdout.strip())
        self.assertEqual((rec["kind"], rec["name"], rec["model"], rec["exam"], rec["status"]), ("exam", "old", "m", "swe26", "done"))
        self.assertAlmostEqual(runs.epoch(rec["ended"]) - runs.epoch(rec["started"]), 120, delta=2)
        self.assertEqual(rec["score"]["solved"], 1)

    def test_add_refuses_to_guess_between_two_runs(self):
        path = self.rows("r.jsonl", row("a", "t1"), row("b", "t1"))
        self.assertEqual(kiln("add", "--results", path).returncode, 1)
        self.assertEqual(kiln("add", "--results", path, "--name", "b", "--model", "m").returncode, 0)


class FakeServer:
    """Answers GET requests from a table and counts them."""

    def __init__(self, answers: dict, key: str = ""):
        seen = self.seen = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                seen.append(self.path)
                ok = not key or self.headers.get("Authorization") == f"Bearer {key}"
                answer = answers.get(self.path) if ok else None
                body = json.dumps(answer).encode()
                self.send_response(200 if answer is not None else 401 if not ok else 404)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_):
                pass
        self.http = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.http.serve_forever, args=(0.02,), daemon=True).start()
        self.url = f"http://127.0.0.1:{self.http.server_port}/v1"

    def close(self):
        self.http.shutdown()
        self.http.server_close()


BASALT = {"/metrics": {"build": {"version": "0.11.0", "commit": "7c289c3fae"}}, "/props": {"basalt": {"version": "0.11.0"}}}


class Engine(Clean):
    def serve(self, answers: dict, key: str = "") -> FakeServer:
        server = FakeServer(answers, key)
        self.addCleanup(server.close)
        return server

    def test_what_each_server_says_about_itself(self):
        for answers, expected in (
            (BASALT, ("basalt", "0.11.0", "7c289c3fae")),
            ({"/props": {"basalt": {"version": "0.9.0"}, "build_info": "basalt 0.9.0"}}, ("basalt", "0.9.0", None)),
            ({"/props": {"build_info": "b7412-85c40c9b0"}}, ("llama.cpp", "b7412", "85c40c9b0")),
            ({"/props": {"build_info": "something else"}}, (None, None, None)),
            ({}, (None, None, None)),
        ):
            got = runs.detect_engine(self.serve(answers).url)
            self.assertEqual((got["name"], got["version"], got["build"]), expected)

    def test_no_server_is_not_a_guess(self):
        for url in ("http://127.0.0.1:9/v1", "", "not a url", "http://127.0.0.1:notaport/v1"):
            self.assertEqual(runs.detect_engine(url), {"name": None, "version": None, "build": None})

    def test_a_cloud_provider_is_named_and_never_asked(self):
        self.assertEqual(runs.detect_engine("https://api.anthropic.com/v1"), {"name": "anthropic", "version": None, "build": None})
        self.assertEqual(runs.detect_engine("https://openrouter.ai/api/v1")["name"], "openrouter")

    def test_a_local_proxy_counts_as_the_provider_behind_it(self):
        code = ("import http.server, sys\n"
                "class H(http.server.BaseHTTPRequestHandler):\n"
                "    def do_GET(self): print('asked', flush=True); self.send_error(403)\n"
                "s = http.server.HTTPServer(('127.0.0.1', 0), H); print(s.server_port, flush=True); s.serve_forever()")
        proxy = subprocess.Popen([sys.executable, "-c", code, "https://openrouter.ai/api/v1", "/some/key"],
                                 stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        port = proxy.stdout.readline().strip()
        self.assertEqual(runs.detect_engine(f"http://127.0.0.1:{port}/v1"), {"name": "openrouter", "version": None, "build": None})
        proxy.kill()
        self.assertEqual(proxy.communicate()[0], "", "the proxy got no request")

    def test_the_daily_server_is_asked_with_its_own_key(self):
        server = self.serve(BASALT, key="hunter2hunter2")
        (self.dir / "key").write_text("hunter2hunter2\n")
        yml = self.dir / "models.yml"
        yml.write_text(f'providers:\n  local:\n    baseUrl: {server.url}\n    apiKey: "!cat {self.dir}/key"\n    api: openai-completions\n'
                       '  cloud:\n    baseUrl: "https://api.example.com/v1"\n    apiKey: "other"\n')
        done = kiln("start", "--name", "x", "--models-yml", str(yml), "--pid", str(os.getpid()))
        rec = runs.load(done.stdout.strip())
        self.assertEqual(rec["engine"], {"name": "basalt", "version": "0.11.0", "build": "7c289c3fae"})
        self.assertNotIn("hunter2", json.dumps(rec) + done.stderr)

    def test_a_build_that_changed_during_the_run_is_unknown(self):
        first = self.serve(BASALT)
        run_id = kiln("start", "--name", "x", "--base-url", first.url, "--pid", str(os.getpid())).stdout.strip()
        self.assertEqual(runs.load(run_id)["engine"]["build"], "7c289c3fae")
        other = self.serve({"/metrics": {"build": {"version": "0.11.0", "commit": "ffffffffff"}}})
        runs.update(run_id, settings={"base_url": other.url})
        kiln("end", run_id, "--exit", "0")
        self.assertEqual(runs.load(run_id)["engine"], {"name": "basalt", "version": "0.11.0", "build": None})

    def test_a_server_that_is_gone_at_the_end_keeps_the_first_reading(self):
        server = FakeServer(BASALT)
        run_id = kiln("start", "--name", "x", "--base-url", server.url, "--pid", str(os.getpid())).stdout.strip()
        server.close()
        kiln("end", run_id, "--exit", "0")
        self.assertEqual(runs.load(run_id)["engine"]["build"], "7c289c3fae")


if __name__ == "__main__":
    unittest.main()
