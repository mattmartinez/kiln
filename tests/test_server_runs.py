"""Run records inside the server: who pays for a pod, KILN's own jobs, live exams, and the routes the page reads."""
import http.client
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time
from unittest import mock

from tests.support import FAILED_CHECK, TMP, Clock, account, pod, runpod_gpu, server
from tests.test_runs import KILN, wait_for
from tests.test_state import StateCase
import runs

RATE = 2.69 + 140 * 0.10 / 720


class RunCase(StateCase):
    def setUp(self):
        super().setUp()
        shutil.rmtree(runs.runs_dir(), ignore_errors=True)
        for job in server.PROCS.values():
            if job["proc"].stdout:
                job["proc"].stdout.close()
        server.PROCS.clear()
        self.dir = TMP / "work" / self.id()
        self.dir.mkdir(parents=True)

    def child(self, *command, **kw) -> subprocess.Popen:
        proc = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **kw)
        self.addCleanup(proc.wait)
        self.addCleanup(proc.kill)
        return proc

    def live_run(self, **fields) -> dict:
        return runs.create(process=runs.process_identity(self.child("sleep", "60").pid), **fields)


class LocalWork(RunCase):
    def test_gpu_uuid_and_ancestor_link_a_child_to_its_run(self):
        worker = self.child("sleep", "60")
        wait_for(lambda: server._local_gpu_process(worker.pid, {})["name"] == "sleep")  # a new process keeps its parent's name for a moment
        parent = runs.create(name="local evaluation", process=runs.process_identity(os.getpid()))
        devices = {"GPU-b": {}, "GPU-a": {}}
        result = subprocess.CompletedProcess([], 0, f"GPU-a, {worker.pid}, 12000\nGPU-b, 99999999, [N/A]\nunknown, 3, 5\n")
        with mock.patch.object(server.subprocess, "run", return_value=result):
            server._gpu_processes(devices)
        a, b = devices["GPU-a"]["apps"][0], devices["GPU-b"]["apps"][0]
        self.assertEqual((a["run_id"], a["name"], a["vram_mb"]), (parent["id"], "sleep", 12000))
        self.assertIsNone(b["vram_mb"])
        self.assertNotIn("run_id", b)
        self.assertNotIn("command", a)
        # A different process with the same pid is not the recorded job.
        parent["process"]["started"] -= 1
        self.assertNotIn("run_id", server._local_gpu_process(worker.pid, {os.getpid(): parent}))

    def test_unrecorded_python_work_exposes_only_the_script_basename(self):
        script = self.dir / "work.py"
        script.write_text("import time; time.sleep(60)")
        child = self.child(sys.executable, str(script), "--private-value")
        wait_for(lambda: server._local_gpu_process(child.pid, {}).get("script") == script.name)
        app = server._local_gpu_process(child.pid, {})
        self.assertNotIn("run_id", app)
        self.assertNotIn(str(self.dir), str(app))
        self.assertNotIn("--private-value", str(app))

    def test_sweep_log_fallback_progress_and_partial_then_final_scores(self):
        log = self.dir / "eval_v1_packs.log"
        log.write_text("""EVAL_START ref_sha=abc convs=47 arms=15
=== ARM: int8 (max_ctx=262144) ===
    int8   [ 1/47] conv 00 len= 11405 dt=10.2s
    int8   [47/47] conv 46 len=247158 dt=3000.0s
  RESULT int8    (47 convs): KLD=0.03066 (sess_se=0.00137) top1=95.33%  PPLr=1.0297
    paired_depth: 8000=0.03438 64000=0.03387 128000=0.03464 250000=0.03391
=== ARM: nvfp4 (max_ctx=262144) ===
  FAILED nvfp4: engine exited
=== ARM: fp16 (max_ctx=262144) ===
  [ready] fp16 loaded in 7.8s (running 47/47 convs, max_ctx=262144)
    fp16   [ 2/47] conv 01 len= 62307 dt=38.0s
""")
        rec = self.live_run(kind="exam", log=str(log), out_dir=str(self.dir))
        partial = self.dir / "scorecard_v1.partial.json"
        final = self.dir / "scorecard_v1.json"
        partial.write_text('{"arms":{')
        def card(kld):
            return json.dumps({"ref_sha256": "abcdef", "arms": {"int8": {"overall": {"kld": [kld, 0.01],
                "top1_pct": [95.3278, 1]}, "paired_depth_curve": {"8000": {"kld": [0.034377, 0.03]}}}, "old": {}}})
        final.write_text(card(0.8))
        s = server._run_view(rec)["sweep"]
        self.assertEqual((s["number"], s["total"], s["arm"], s["done"], s["convs"]), (3, 15, "fp16", 2, 47))
        self.assertEqual((s["failed"], s["eta_s"]), (1, 13 * 3000 - 38))
        self.assertEqual(s["scores"][0]["kld"], 0.03066)
        self.assertEqual(s["scores"][0]["depth"]["250000"], 0.03391)
        partial.write_text(card(0.030655))
        scores = server._run_detail(rec["id"])["sweep"]["scores"]
        self.assertEqual(len(scores), 2)
        self.assertEqual((scores[0]["kld"], scores[0]["top1_pct"], scores[0]["depth"]["8000"]), (0.030655, 95.3278, 0.034377))
        final.write_text(card(0.030654))
        runs.finish(rec["id"], 1)
        s = server._run_detail(rec["id"])["sweep"]
        self.assertEqual(s["scores"][0]["kld"], 0.030654)
        self.assertIsNone(s["eta_s"])

    def test_sweep_resume_and_unknown_target(self):
        log = self.dir / "eval_v1_packs.log"
        log.write_text("""EVAL_START ref_sha=aaa convs=47 arms=10
=== ARM: old ===
EVAL_START ref_sha=bbb
=== ARM: resumed ===
  [ready] resumed loaded in 7.8s (running 7/47 convs, max_ctx=262144)
  resumed [ 2/7] conv 12 len= 200 dt=4.2s
""")
        s = server._run_view(self.live_run(log=str(log)))["sweep"]
        self.assertEqual((s["number"], s["done"], s["convs"]), (1, 42, 47))
        self.assertIsNone(s["total"])
        self.assertIsNone(s["eta_s"])


class Outlook(RunCase):
    """How far a live job is, read from the count that it prints."""

    def outlook(self, log: str, minutes: float = 600, **fields) -> dict:
        path = self.dir / "job.log"
        path.write_text(log)
        rec = self.live_run(name="job", log=str(path), started=runs.iso(time.time() - minutes * 60), **fields)
        view = server._run_view(rec)
        return {k: view[k] for k in ("counter", "pace", "eta_s")}

    @staticmethod
    def items(*secs: float, of: int = 10) -> str:
        return "".join(f"CONV_DONE [{n}/{of}] idx={n:02d} audit-{n}   slice=high  tot= 9 gen={s - 1:.1f}s ext=1.0s eta=3.0m\n" for n, s in enumerate(secs, 1))

    def test_a_count_with_times_gives_the_pace_and_the_time_left(self):
        got = self.outlook("LOADED [model]\n" + self.items(60, 60, 60, 600, 600, 600, 600, 600) + "BUDGET_CHECK pulled=8\n")
        self.assertEqual(got["counter"], {"done": 8, "of": 10, "round": 1})
        self.assertEqual((len(got["pace"]), got["pace"][0], got["pace"][-1]), (8, ["audit-1", 60.0], ["audit-8", 600.0]))
        self.assertEqual(got["eta_s"], 2 * 600)  # the latest five, not the average of all

    def test_the_estimate_counts_down_between_items_and_never_past_the_next_one(self):
        clock = Clock()
        log = self.dir / "job.log"
        log.write_text(self.items(600, 600, 600, 600, 600))
        rec = self.live_run(name="job", log=str(log), started=runs.iso(clock.now - 36000))
        with mock.patch.object(server, "time", clock):
            left = []
            for wait in (0, 200, 5000):
                clock.now += wait
                left.append(server._run_outlook(rec)["eta_s"])
        self.assertEqual(left, [3000, 2800, 2400])

    def test_times_that_are_running_totals_set_no_pace(self):
        got = self.outlook("".join(f"int8 [{n}/10] conv {n:02d} len= 9 dt={n * 60}.0s\n" for n in range(1, 7)), minutes=7)
        self.assertIsNone(got["pace"])
        self.assertAlmostEqual(got["eta_s"], 7 * 60 / 6 * 4, delta=5)

    def test_an_item_that_has_only_started_is_not_done(self):
        got = self.outlook(self.items(60, 60, 60, 60, 60) + "START [6/10] audit-6\n")
        self.assertEqual((got["counter"]["done"], len(got["pace"])), (5, 5))

    def test_one_pass_of_several_is_not_the_whole_job(self):
        one = "".join(f"[{n}/4] conv\n" for n in range(1, 5))
        got = self.outlook(one * 2 + "[1/4] conv\n[2/4] conv\n")
        self.assertEqual((got["counter"], got["eta_s"]), ({"done": 2, "of": 4, "round": 3}, None))
        after_setup = self.outlook("[1/3] fetch\n[2/3] build\n[3/3] load\n[1/80] item\n[2/80] item\n")
        self.assertEqual(after_setup["counter"], {"done": 2, "of": 80, "round": 1})
        self.assertIsNotNone(after_setup["eta_s"])

    def test_a_log_without_a_count_says_nothing(self):
        nothing = {"counter": None, "pace": None, "eta_s": None}
        for log in ("", "Fetching 24 files:  33%|###| 8/24 [00:20<00:00]\n", "[17/82] task\n[12/82] task\n", "[90/82] x\n[0/82] y\n"):
            self.assertEqual(self.outlook(log), nothing, log)
        self.assertEqual(self.outlook("[1/10] first\n")["eta_s"], None)  # one item is no pace

    def test_what_the_job_reports_itself_comes_first(self):
        got = self.outlook("[3/4] stage\n", minutes=60, progress={"done": 6, "of": 9, "note": "arm 7"})
        self.assertEqual(got["counter"], {"done": 6, "of": 9, "round": 1})
        self.assertAlmostEqual(got["eta_s"], 1800, delta=5)

    def test_a_report_that_stays_at_0_gives_way_to_the_log(self):
        said = {"done": 0, "of": 9, "note": "two tries"}
        self.assertEqual(self.outlook("[ 3/9] W1 task  PASS 960s\n", progress=said)["counter"], {"done": 3, "of": 9, "round": 1})
        self.assertEqual(self.outlook("[3/4] shard\n", progress=said)["counter"], {"done": 0, "of": 9, "round": 1})
        images = self.outlook("[9/9] image\n", progress={**said, "done": 2})  # setup with the same total says nothing about the work
        self.assertEqual(images["counter"], {"done": 2, "of": 9, "round": 1})

    def test_a_run_that_ended_keeps_its_last_count(self):
        log = self.dir / "job.log"

        def ended(said: int, code: int = 0, written: float = 0) -> dict:
            log.write_text("[7/9] a\n[8/9] b\n[9/9] c\n")
            rec = self.live_run(name="job", log=str(log), progress={"done": said, "of": 9, "note": "two tries"})
            rec = runs.finish(rec["id"], code)
            os.utime(log, (time.time() + written,) * 2)
            return server._run_view(rec)["progress"]
        self.assertEqual(ended(0), {"done": 9, "of": 9, "note": "two tries"})
        self.assertEqual(ended(0, code=1)["done"], 9)
        self.assertEqual(ended(8)["done"], 9)  # it ended before it could report the last item
        self.assertEqual(ended(8, code=1)["done"], 8)
        self.assertEqual(ended(0, written=3600)["done"], 0)  # a later run writes to the same log
        rec = runs.load_all()[0]
        log.unlink()
        self.assertEqual(server._run_view(rec)["progress"], rec["progress"])

    def test_a_finished_run_has_no_outlook(self):
        rec = self.live_run(name="job")
        runs.finish(rec["id"], 0)
        self.assertNotIn("eta_s", server._run_view(runs.load(rec["id"])))


class Queued(RunCase):
    """A job that waits for its turn."""
    WAITS = {"done": 0, "of": 34, "note": "Queued: starts when the sweep ends"}

    def live(self) -> list[tuple]:
        return [(r["name"], r["status"]) for r in server._read_state_payload()["runs"]["live"]]

    def test_it_shows_as_queued_below_the_runs_at_work_until_its_note_changes(self):
        self.live_run(name="sweep", started=runs.iso(time.time() - 7200))
        waits = self.live_run(name="next", started=runs.iso(time.time() - 3600), progress=self.WAITS)
        self.assertEqual(self.live(), [("sweep", "running"), ("next", "queued")])
        subprocess.run([sys.executable, KILN, "set", waits["id"], "--note", "Running: two tries"], check=True)
        self.assertEqual(self.live(), [("next", "running"), ("sweep", "running")])

    def test_a_log_it_shares_shows_an_earlier_runs_work_and_not_its_own(self):
        log = self.dir / "train.log"
        log.write_text(MUSE_LOG + "[3/9] shard\n")
        rec = self.live_run(kind="train", name="next", log=str(log), progress={"note": "Queued"})
        view = server._run_view(rec)
        self.assertEqual((view["status"], view["counter"], view["pace"], view["eta_s"], "training" in view), ("queued", None, None, None, False))
        self.assertNotEqual(server._read_train_state()["status"], "running")

    def test_its_finish_time_leaves_out_the_wait(self):
        now, me = time.time(), runs.process_identity(os.getpid())
        older = {**me, "started": me["started"] - 6 * 3600 * os.sysconf("SC_CLK_TCK")}  # it was there for the whole wait
        rec = runs.create(name="job", process=older, queued=runs.iso(now - 6 * 3600), started=runs.iso(now - 3600), progress={"done": 6, "of": 9})
        self.assertAlmostEqual(server._run_view(rec)["eta_s"], 1800, delta=5)
        self.assertGreater(server._run_view({**rec, "queued": None})["eta_s"], 10000)


class Recording(RunCase):
    """02 Record is at work only while its scripts run for a recording."""

    def setUp(self):
        super().setUp()
        self.script = str(self.dir / "run_train.sh")
        pathlib.Path(self.script).write_text("( sleep 60; true )\n")  # the real one also does part of its work in a copy of its shell

    def recording(self, *command: str) -> bool:
        """What KILN says while this command runs. The process list has the command and everything that it started."""
        proc = self.child(*command)
        tree = lambda: [proc.pid, *(c["pid"] for c in runs._started_by(proc.pid))]
        self.addCleanup(lambda: [os.kill(pid, 9) for pid in tree()[1:]])
        wait_for(lambda: any(server._read_proc_cmdline(pid)[:1] in (["sleep"], ["tail"]) for pid in tree()))
        listed = [{"pid": pid, "ppid": 1, "etime": "00:05"} for pid in tree()]
        with mock.patch.object(server, "_proc_running", lambda what: listed if what.endswith(("run_train.sh", "collect.py", "run_swe26_val.py")) else []):
            return server._read_collect_state()["active"]

    def python(self, name: str) -> str:
        """A script that runs its arguments as a command."""
        path = self.dir / name
        path.write_text("import subprocess, sys\nsubprocess.run(sys.argv[1:])\n")
        return str(path)

    def test_only_a_process_that_runs_the_script_counts(self):
        self.assertTrue(self.recording("bash", self.script, "teacher", "batch-1", "task"))
        self.assertFalse(self.recording("bash", "-c", "sleep 60; grep model run_train.sh"))
        self.assertFalse(self.recording("tail", "-f", self.script))
        collect = self.python("collect.py")
        with mock.patch.object(server, "TRAIN_DIR", self.dir):
            self.assertTrue(self.recording(sys.executable, "-u", collect, "sleep", "60"))
            self.assertFalse(self.recording("tail", "-f", collect))

    def test_an_exam_that_uses_the_script_is_no_recording(self):
        self.assertFalse(self.recording(sys.executable, self.python("run_swe26_val.py"), "bash", self.script, "student", "s1", "task"))
        job = runs.create(kind="exam", name="hard tasks", process=runs.process_identity(os.getpid()))
        self.assertFalse(self.recording("bash", self.script, "student", "s1", "task"))
        runs.update(job["id"], kind="collect")
        self.assertTrue(self.recording("bash", self.script, "teacher", "s1", "task"))


class Stopping(RunCase):
    """A job stops only when its process is certainly the recorded one, and what it started goes with it."""

    # A job that starts a model server and dies without closing it, as a script does on SIGTERM.
    JOB = "import subprocess, sys, time\nprint(subprocess.Popen(['sleep', '60']).pid, flush=True)\ntime.sleep(60)\n"

    def job(self, *wrap, **kw) -> tuple[subprocess.Popen, int]:
        script = self.dir / "job.py"
        script.write_text(self.JOB)
        proc = subprocess.Popen([*wrap, sys.executable, str(script)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, **kw)
        self.addCleanup(proc.stdout.close)
        self.addCleanup(proc.wait)
        self.addCleanup(proc.kill)
        server_pid = int(proc.stdout.readline())
        self.addCleanup(lambda: subprocess.run(["kill", str(server_pid)], stderr=subprocess.DEVNULL))
        return proc, server_pid

    def test_an_attached_job_and_its_model_server_both_end(self):
        proc, server_pid = self.job()
        rec = runs.create(name="sweep", process=runs.process_identity(proc.pid))
        bystander = self.child("sleep", "60")
        self.assertEqual(server._stop_run(rec["id"]), {"ok": True, "message": "Job stopped."})
        self.assertIsNone(runs.process_identity(server_pid))
        self.assertIsNone(bystander.poll())
        self.assertEqual(runs.load(rec["id"])["status"], "stopped")
        self.assertIn("already ended", server._stop_run(rec["id"])["error"])

    def test_kiln_run_notes_how_its_command_ended(self):
        proc, server_pid = self.job(sys.executable, KILN, "run", "--")
        (rec,) = runs.load_all()
        self.assertTrue(server._stop_run(rec["id"])["ok"])
        proc.wait(10)
        rec = runs.load(rec["id"])
        self.assertEqual((rec["status"], rec["exit"]), ("stopped", -15))
        self.assertIsNone(runs.process_identity(server_pid))

    def test_a_job_that_is_slow_to_close_keeps_its_children_and_its_record(self):
        proc = subprocess.Popen(["bash", "-c", "trap '' TERM; sleep 60 & echo ready; wait; wait"], stdout=subprocess.PIPE, text=True)
        self.addCleanup(proc.stdout.close)
        self.addCleanup(proc.wait)
        self.addCleanup(proc.kill)
        proc.stdout.readline()
        rec = runs.create(name="saving", process=runs.process_identity(proc.pid))
        (child,) = runs._started_by(proc.pid)
        self.addCleanup(os.kill, child["pid"], 9)
        self.assertEqual(runs.stop(rec["id"], patience_s=0.3), [proc.pid])
        self.assertTrue(runs.is_alive(child))
        self.assertEqual(runs.load(rec["id"])["status"], "running")

    def test_a_reused_pid_and_kiln_itself_are_left_alone(self):
        other = self.child("sleep", "60")
        identity = runs.process_identity(other.pid)
        for process in ({**identity, "started": identity["started"] - 1}, None, runs.process_identity(os.getpid())):
            rec = runs.create(name="x", process=process)
            self.assertFalse(server._stop_run(rec["id"])["ok"])
        self.assertFalse(server._stop_run("nope")["ok"])
        self.assertFalse(server._stop_run("../../etc")["ok"])
        self.assertIsNone(other.poll())

    def test_the_route_needs_a_confirmation(self):
        port = self.serve()
        rec = self.live_run(name="x")

        def post(**body):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
            conn.request("POST", "/api/runs/stop", json.dumps(body), {"Origin": f"http://127.0.0.1:{port}", "X-Kiln-Control": "1", "Content-Type": "application/json"})
            return conn.getresponse().status
        self.assertEqual(post(run=rec["id"]), 400)
        self.assertEqual(runs.load(rec["id"])["status"], "running")
        self.assertEqual(post(run=rec["id"], confirm_terminate=True), 200)
        self.assertEqual(runs.load(rec["id"])["status"], "stopped")
        self.assertEqual(post(run=rec["id"], confirm_terminate=True), 409)


class PodCost(RunCase):
    def setUp(self):
        super().setUp()
        self.clock = Clock()
        patcher = mock.patch.object(server, "time", self.clock)
        patcher.start()
        self.addCleanup(patcher.stop)

    def pass_time(self, minutes: float, *pods, step_s: int = 15):
        for _ in range(int(minutes * 60 / step_s)):
            self.clock.now += step_s
            server._record_pods([dict(p) for p in pods], self.clock.now)

    def test_a_pod_no_run_claims_still_shows_its_cost(self):
        self.clock.now += 3600
        born = runs.iso(self.clock.now - 1800)
        self.pass_time(30, pod(created_at=born))
        self.pass_time(1)
        (rec,) = runs.load_all()
        self.assertEqual((rec["kind"], rec["status"], rec["started"]), ("pod", "done", born))
        self.assertAlmostEqual(rec["pod_cost_usd"], RATE, places=2)  # half an hour before KILN saw it, and half an hour after

    def test_the_run_that_rents_a_pod_pays_for_it(self):
        run = self.live_run(kind="train", name="muse", pod_id="podaaaa1111")
        self.pass_time(60, pod())
        (rec,) = runs.load_all()
        self.assertEqual(rec["id"], run["id"])
        self.assertAlmostEqual(rec["pod_cost_usd"], RATE, delta=0.02)

    def test_a_pod_left_behind_gets_its_own_record_and_nothing_counts_twice(self):
        run = self.live_run(kind="train", name="muse", pod_id="podaaaa1111")
        born = runs.iso(self.clock.now)
        self.pass_time(30, pod(created_at=born))
        runs.finish(run["id"], 0)
        self.pass_time(30, pod(created_at=born))
        self.pass_time(1)
        found = {r["kind"]: r for r in runs.load_all()}
        self.assertAlmostEqual(found["train"]["pod_cost_usd"], RATE / 2, delta=0.001)
        self.assertAlmostEqual(found["pod"]["pod_cost_usd"], RATE / 2, delta=0.001)
        self.assertEqual(found["pod"]["status"], "done")

    def test_a_restart_of_kiln_leaves_no_gap(self):
        born = runs.iso(self.clock.now)
        self.pass_time(10, pod(created_at=born))
        self.clock.now += 40 * 60  # KILN was down
        self.pass_time(10, pod(created_at=born))
        self.assertAlmostEqual(sum(r["pod_cost_usd"] for r in runs.load_all()), RATE, delta=0.001)

    def test_a_stopped_pod_costs_its_volume(self):
        self.pass_time(60, pod(status="EXITED", runtime=None, created_at=runs.iso(self.clock.now - 864000)))
        self.assertAlmostEqual(runs.load_all()[0]["pod_cost_usd"], 28 / 720, delta=0.001)

    def test_a_run_with_a_pod_and_api_spend_costs_both(self):
        results = self.dir / "r.jsonl"
        results.write_text(json.dumps({"run": "mine", "model": "m", "task": "t1", "passed": True, "cost_usd": 0.75}) + "\n")
        run = self.live_run(kind="collect", name="mine", model="m", pod_id="podaaaa1111", results=[str(results)])
        self.pass_time(60, pod())
        self.assertAlmostEqual(server._run_view(runs.load(run["id"]))["cost_usd"], RATE + 0.75, delta=0.02)
        runs.finish(run["id"], 0)
        runs.finish(run["id"], 0)  # a script and its wrapper can both report the end
        results.unlink()
        self.assertAlmostEqual(server._run_view(runs.load(run["id"]))["cost_usd"], RATE + 0.75, delta=0.02)

    def test_a_failed_check_closes_nothing(self):
        with mock.patch.object(runpod_gpu, "resolve_api_key", return_value=("k" * 20, "state")), \
                mock.patch.object(runpod_gpu, "fetch_account_state", side_effect=[account(pod()), FAILED_CHECK, account()]):
            for expected in ("running", "running", "done"):
                self.clock.now += 20
                server._refresh_runpod_cache(force=True)
                self.assertEqual(runs.load_all()[0]["status"], expected)

    def test_a_pod_held_by_a_live_run_is_in_use(self):
        run = self.live_run(kind="train", name="muse", pod_id="podaaaa1111")
        self.assertTrue(server._runpod_busy([pod()], fresh=True))
        runs.finish(run["id"], 0)
        self.assertFalse(server._runpod_busy([pod()], fresh=True))


class RentedByARun(RunCase):
    def test_a_script_under_kiln_run_gets_its_pod_linked(self):
        """The whole path: a wrapped script posts to KILN, KILN's request job rents the pod, and the run is told which."""
        port = self.serve()
        script = self.dir / "train.py"
        script.write_text(
            "import http.client, json, sys\n"
            f"c = http.client.HTTPConnection('127.0.0.1', {port})\n"
            "c.request('POST', '/api/runpod/request', json.dumps({'confirm_billing': True}),\n"
            f"          {{'Origin': 'http://127.0.0.1:{port}', 'X-Kiln-Control': '1', 'Content-Type': 'application/json'}})\n"
            "print(c.getresponse().read().decode())\n")
        seen = []

        def start(name, cmd, log_path, env=None, **_):
            seen.append((env or {}).get("KILN_RUN_ID"))
            return {"ok": True}
        with mock.patch.object(server, "_start_managed", start), \
                mock.patch.object(server, "_missing_tools", dict), \
                mock.patch.object(server, "_refresh_runpod_cache", return_value={"configured": True, "error": None, "balance_usd": 99.0, "rate_per_hour_usd": 0.0}):
            subprocess.run([sys.executable, KILN, "run", "--", sys.executable, str(script)], capture_output=True, timeout=30)
            subprocess.run([sys.executable, str(script)], capture_output=True, timeout=30)
        (rec,) = runs.load_all()
        self.assertEqual(seen, [rec["id"], None])

    def test_the_request_job_writes_the_pod_into_the_run(self):
        run = runs.create(name="muse")
        with mock.patch.dict(os.environ, KILN_RUN_ID=run["id"]):
            runpod_gpu._link_to_run("podaaaa1111")
        self.assertEqual(runs.load(run["id"])["pod_id"], "podaaaa1111")
        with mock.patch.dict(os.environ, KILN_RUN_ID="gone"):
            runpod_gpu._link_to_run("podaaaa1111")  # a missing record must not fail a paid launch


class KilnJobs(RunCase):
    def test_a_job_kiln_starts_is_recorded_with_its_log(self):
        done = []
        server._start_managed("collect", ["bash", "-c", "echo one; echo two; exit 4"], self.dir / "x.log", on_exit=done.append,
                              record={"kind": "collect", "name": "foundry-1", "model": "kimi"})
        wait_for(lambda: done)
        (rec,) = runs.load_all()
        self.assertEqual((rec["kind"], rec["status"], rec["exit"], rec["source"]), ("collect", "failed", 4, "kiln"))
        self.assertEqual(pathlib.Path(rec["log"]).read_text(), "one\ntwo\n")
        self.assertEqual((self.dir / "x.log").read_text(), "one\ntwo\n")

    def test_a_job_runs_without_its_record(self):
        done = []
        with mock.patch.object(runs, "create", side_effect=OSError("disk full")):
            answer = server._start_managed("collect", ["true"], self.dir / "x.log", on_exit=done.append, record={"kind": "collect", "name": "x"})
        self.assertTrue(answer["ok"])
        wait_for(lambda: done == [0])


MUSE_LOG = """[SFT-TRAIN] 189 windows (split=55, skipped=0) | tokens=4,074,082
[SFT] ep=1/2 step=  7/95 loss=0.3709 gnorm=3.76 lr=8.89e-05 vram_pk=82.7GB elapsed=822s
[SFT] ep=1/2 step=  8/95 loss=0.5632 gnorm=2.04 lr=1.00e-04 vram_pk=82.7GB elapsed=900s
"""


class Training(RunCase):
    def test_recorded_capture_then_sparse_training_and_evaluation(self):
        log = self.dir / "train.log"
        log.write_text("""Loading weights: 100%|####| 1436/1436 [00:00<00:00, 5550.58it/s]
[CAPTURE] Target ready on CUDA (VRAM=56.25 GB, out_mult=0.196116)
  [65/103] train_case len=20480 asst= 3124 tot=1.33M tok (2401 tok/s)
""")
        rec = self.live_run(kind="train", name="smoke", log=str(log))
        t = server._run_training(rec)[1]
        self.assertEqual(t["capture"], {"done": 65, "total": 103, "tokens": "1.33M"})
        self.assertEqual((t["current_step"], t["tok_s"], t["vram_peak_gb"]), (0, 2401, 56.25))
        with log.open("a") as f:
            f.write("""[PHASE 2.3] Starting smoke training (up to 800 steps / 35 min cap, eval every 100 steps)...
[TRAIN] Drafter ready: VRAM=11.75 GB
{'step': 180, 'loss': 1.9041, 'train_chain': 8.659, 'lr': 9.65e-05, 'sec': 330.5}
{'step': 200, 'loss': 1.9423, 'train_chain': 8.53, 'lr': 0.0001033, 'sec': 364.5}
[STEP 200 EMA] unseen_tree16=7.899 (+2.96%) | swe26_tree16=7.135 (+4.08%)
""")
        t = server._run_training(rec)[1]
        self.assertEqual((t["phase"], t["current_step"], t["total_steps"], t["progress_pct"]), ("Training", 200, 800, 25))
        self.assertEqual((t["capture"], t["tok_s"], t["vram_peak_gb"], t["eta_s"]), (None, 0, 56.25, 1020))
        self.assertEqual([p["loss"] for p in t["points"]], [1.9041, 1.9423])
        self.assertEqual(t["points"][0]["lr"], 9.65e-05)
        self.assertEqual(t["evaluation"]["swe26_change"], "+4.08%")
        self.assertTrue(t["evaluation"]["ema"])
        self.assertEqual(server._run_view(rec)["training"]["step"], 200)

    def test_numeric_samples_without_a_goal_or_reliable_duration(self):
        m = server._new_train_metrics(progress_pct=100)
        for line in ('{"step":5,"loss":2}', '{"step":5,"loss":1.5}', '{"step":6,"loss":NaN}',
                     '{"step":7,"loss":1e999}', "{'step':8,'loss': 'unknown'}", "{'step':9,'loss':"):
            server._script_train_line(m, line)
        self.assertEqual((len(m["points"]), m["current_step"], m["last_loss"]), (1, 5, 1.5))
        self.assertEqual((m["progress_pct"], m["eta_s"], m["total_steps"]), (None, None, 0))

    def test_a_recorded_script_feeds_the_training_view(self):
        log = self.dir / "train.log"
        log.write_text(MUSE_LOG)
        run = self.live_run(kind="train", name="muse-v2", model="meta-models/Muse-Glimmer-1.5-30B", log=str(log), pod_id="podaaaa1111")
        t = server._read_train_state()
        self.assertEqual((t["status"], t["provider"], t["base_model"], t["run_title"]), ("running", "runpod", "meta-models/Muse-Glimmer-1.5-30B", "muse-v2"))
        self.assertEqual((t["current_step"], t["total_steps"], t["last_loss"], t["vram_peak_gb"]), (8, 95, 0.5632, 82.7))
        self.assertEqual((t["vram_total_gb"], t["ram_ple_gb"], t["log_source"]), (None, 0.0, f"run:{run['id']}"))
        view = server._run_view(runs.load(run["id"]))
        self.assertEqual(view["training"], {"step": 8, "of": 95, "loss": 0.5632, "stage": "sft"})
        self.assertEqual(t["eta_s"], (900 - 822) * 87)  # the log states no estimate, so 87 more steps at its pace
        runs.finish(run["id"], 1)
        after = server._read_train_state()
        self.assertEqual((after["status"], after["eta_s"]), ("error", None))

    def test_a_pace_needs_two_timed_steps(self):
        point = {"step": 4, "total_steps": 10, "elapsed_s": 100}
        for points in ([], [point], [point, point], [point, {**point, "step": 5, "elapsed_s": None}]):
            self.assertIsNone(server._eta_from_points(points))
        self.assertEqual(server._eta_from_points([point, {**point, "step": 6, "elapsed_s": 160}]), 120)

    def test_the_muse_preference_line_is_read(self):
        m = server._new_train_metrics()
        server._apply_train_line(m, "[DPO] ep=1/1 step=  3/40 loss=0.6012 margin=+0.1204 dw=+0.0100 dl=-0.1104 acc=75% gnorm=1.20 lr=1.00e-05")
        self.assertEqual((m["stage"], m["simpo_step"], m["simpo_total_steps"], m["simpo_loss"], m["simpo_margin"], m["simpo_pref_acc"]), ("dpo", 3, 40, 0.6012, 0.1204, 75.0))
        server._apply_train_line(m, "SIMPO step=  4/40 loss=0.5000 margin=+0.2000 pref_acc=80.0% gnorm=1.10 vram_peak=80.1GB")
        self.assertEqual((m["stage"], m["simpo_step"], m["vram_peak_gb"]), ("simpo", 4, 80.1))


class LiveExam(RunCase):
    """An exam that keeps its work and results in its own folder, like the runs through OpenRouter."""

    def session(self, run: str) -> pathlib.Path:
        task = self.root / f"mistral-5-flash-or-high_{run}" / "swe26_sympy_heurisch"
        task.mkdir(parents=True)
        (task / "stdout.jsonl").write_text(json.dumps({"type": "message_end", "message": {"role": "assistant", "content": [{"type": "text", "text": "on it"}]}}) + "\n")
        return task

    def setUp(self):
        super().setUp()
        self.root = self.dir / "swe26"
        self.task = self.session("or-1")
        self.results = self.dir / "own.jsonl"
        self.results.write_text(json.dumps({"suite": "swe26", "run": "or-1", "model": "mistral-5-flash-or-high", "task": "swe26_sympy_cse", "passed": True, "secs": 5}) + "\n")
        script = self.dir / "bench" / "swe26" / "run.sh"
        script.parent.mkdir(parents=True)
        script.write_text("#!/usr/bin/env bash\nsleep 60 & wait\n")
        self.script, self.listed = script, []
        patcher = mock.patch.object(server, "_proc_running", lambda what: self.listed if what == "swe26/run.sh" else [])
        patcher.start()
        self.addCleanup(patcher.stop)
        self.start("or-1")

    def start(self, run: str):
        proc = self.child("bash", str(self.script), "mistralai/mistral-5-flash", run, "swe26_sympy_cse", "swe26_sympy_heurisch",
                          env={**os.environ, "SWE26_OUT_ROOT": str(self.root), "SWE26_RESULTS": str(self.results),
                               "SWE26_MODEL_LABEL": "mistral-5-flash-or-high"})
        wait_for(lambda: server._read_proc_env_var(proc.pid, "SWE26_OUT_ROOT"))
        self.listed.append({"pid": proc.pid, "ppid": 1, "etime": "00:05", "cmd": "bash swe26/run.sh"})

    def test_the_panel_follows_the_run_to_its_own_folder(self):
        live = server._read_swe26_live_state([], ["swe26_sympy_cse", "swe26_sympy_heurisch"])
        self.assertEqual((live["model"], live["run"], live["done"], live["passed"], live["total"]), ("mistral-5-flash-or-high", "or-1", 1, 1, 2))
        self.assertEqual({t["id"]: t["status"] for t in live["tasks"]}, {"swe26_sympy_cse": "pass", "swe26_sympy_heurisch": "running"})

    def test_exams_side_by_side_are_not_mixed_up(self):
        self.session("or-2")
        self.start("or-2")
        for newer in ("or-1", "or-2"):  # whichever wrote last, the panel stays with the run it names
            os.utime(self.root / f"mistral-5-flash-or-high_{newer}", (time.time() + 5, time.time() + 5))
            live = server._read_swe26_live_state([], ["swe26_sympy_cse", "swe26_sympy_heurisch"])
            other = "or-1" if live["run"] == "or-2" else "or-2"
            self.assertEqual((live["active_worker"]["run"], live["others"]), ("mistral-5-flash-or-high_" + live["run"], [other]))

    def test_its_session_log_opens(self):
        source = "exam:mistral-5-flash-or-high_or-1/swe26_sympy_heurisch"
        self.assertEqual(server._resolve_log_source(source), self.task / "stdout.jsonl")
        self.assertIsNone(server._resolve_log_source("exam:../../../etc/passwd"))
        self.assertIsNone(server._resolve_log_source("exam:"))


class Routes(RunCase):
    def test_list_detail_and_log(self):
        port = self.serve()
        path = self.dir / "r.jsonl"
        work = self.dir / "work" / "t1"
        work.mkdir(parents=True)
        (work / "stdout.jsonl").write_text(json.dumps({"type": "message_end", "message": {"role": "user", "content": [{"type": "text", "text": "fix it"}]}}) + "\n")
        path.write_text(json.dumps({"run": "a", "model": "m", "task": "t1", "passed": True, "secs": 9, "cost_usd": 0.25, "workdir": str(work)}) + "\n")
        log = self.dir / "x.log"
        log.write_text("loading\nusing rpa_" + "a" * 30 + "\n")
        run = runs.create(kind="exam", exam="swe26", name="a", model="m", results=[str(path)], tasks=["t1", "t2"], log=str(log))
        runs.finish(run["id"], 0)
        _, listing = self.get(port, "/api/runs")
        self.assertEqual([(r["id"], r["score"]["solved"], r["cost_usd"]) for r in listing["runs"]], [(run["id"], 1, 0.25)])
        _, detail = self.get(port, "/api/runs/" + run["id"])
        self.assertEqual({k: detail["rows"][0][k] for k in ("task", "run", "model")}, {"task": "t1", "run": "a", "model": "m"})
        self.assertTrue(detail["rows"][0]["has_trace"])
        _, trace = self.get(port, "/api/trace/t1?run=a&model=m&suite=swe26")
        self.assertEqual(trace["record"]["messages"][0]["content"], "fix it")
        _, lines = self.get(port, "/api/logs?source=run:" + run["id"])
        self.assertEqual([e["text"] for e in lines["events"]], ["loading", "using [redacted]"])
        for bad in ("/api/runs/nope", "/api/runs/..%2F..%2Fetc"):
            self.assertEqual(self.get(port, bad)[0], 404)

    def test_the_state_carries_live_runs_and_says_when_the_list_changed(self):
        run = self.live_run(name="a")
        first = server._read_state_payload()["runs"]
        self.assertEqual(([r["id"] for r in first["live"]], first["total"]), ([run["id"]], 1))
        self.assertEqual(server._read_state_payload()["runs"]["sig"], first["sig"])
        runs.finish(run["id"], 0)
        after = server._read_state_payload()["runs"]
        self.assertEqual((after["live"], after["total"]), ([], 1))
        self.assertNotEqual(after["sig"], first["sig"])

    def test_one_broken_record_hides_nothing(self):
        good = runs.create(name="a")
        for name, text in (("b", "{"), ("c", "[]"), ("d", '{"id": "d"}')):
            (runs.runs_dir() / name).mkdir()
            (runs.runs_dir() / name / "run.json").write_text(text)
        st = server._read_state_payload()
        self.assertNotIn("runs", st["errors"])
        self.assertIn(good["id"], [r["id"] for r in st["runs"]["live"]])
