"""Money and billing: readings that survive a failed check, idle shutdown, stopped pods, and the balance guard."""
import http.client
import io
import json
import os
import pathlib
import subprocess
import sys
import textwrap
import unittest
from contextlib import redirect_stdout
from unittest import mock

from tests.support import FAILED_CHECK, TMP, Clock, account, pod, runpod_gpu, server


class ProviderCase(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        for target, name, value in (
            (server, "time", self.clock),
            (server, "_proc_running", lambda *_: []),
            (server, "_read_train_state", lambda: {"status": "idle"}),
            (server, "_compute_state", lambda: {"busy": False}),
            (runpod_gpu, "resolve_api_key", lambda *_: ("fake", "state")),
        ):
            patcher = mock.patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        out = redirect_stdout(io.StringIO())
        out.__enter__()
        self.addCleanup(out.__exit__, None, None, None)
        server._forget_runpod_reading()
        server.RUNPOD_CACHE.update(idle_timeout_min=10, watchdog_enabled=True, ts=0.0, check_started=0.0)
        server.COLAB_CACHE.update(ts=0.0, check_started=0.0, read_at=None, balance=None, rate_per_hour=0.0, assignments=[], sessions=[],
                                  vm_first_seen=None, idle_since=None, idle_timeout_min=10, watchdog_enabled=True, error=None)

    def runpod(self, answer, minutes=0.0):
        """Move the clock, then run one RunPod check that gets `answer`."""
        self.clock.now += minutes * 60
        with mock.patch.object(runpod_gpu, "fetch_account_state", lambda _key: json.loads(json.dumps(answer))):
            return server._refresh_runpod_cache(force=True)


class RunPodIdleTimer(ProviderCase):
    def test_failed_check_keeps_the_reading_and_the_clock(self):
        self.runpod(account(pod()))
        self.runpod(account(pod()), 1)
        st = self.runpod(FAILED_CHECK, 1)
        self.assertEqual([p["id"] for p in st["pods"]], ["podaaaa1111"])
        self.assertEqual((st["rate_per_hour_usd"], st["balance_usd"]), (2.7094, 50.0))
        self.assertIn("502", st["error"])
        self.assertEqual(st["idle_s"], 120)

    def test_failed_check_never_counts_as_idle_time_reached(self):
        self.runpod(account(pod()))
        for _ in range(12):
            self.runpod(account(pod()), 1)
        st = self.runpod(FAILED_CHECK, 1)
        self.assertEqual(st["idle_remaining_s"], 0)
        self.assertFalse(server._idle_limit_reached(st))
        self.assertTrue(server._idle_limit_reached(self.runpod(account(pod()), 0.1)))

    def test_long_outage_adds_at_most_a_minute(self):
        self.runpod(account(pod()))
        self.runpod(FAILED_CHECK, 1)
        st = self.runpod(account(pod()), 180)
        self.assertEqual(st["idle_s"], 60)

    def test_missing_telemetry_holds_the_clock_but_a_new_pod_counts_as_busy(self):
        self.assertTrue(self.runpod(account(pod(runtime=None)))["active_gpu_work"])
        self.runpod(account(pod()), 1)
        self.runpod(account(pod()), 1)
        for gap in (pod(runtime=None), pod(runtime=None, partial=True)):
            st = self.runpod(account(gap), 0.5)
            self.assertIsNone(st["active_gpu_work"])
            self.assertGreaterEqual(st["idle_s"], 60)
            self.assertFalse(server._idle_limit_reached(st))

    def test_gpu_load_resets_the_clock(self):
        self.runpod(account(pod()))
        self.assertIsNone(self.runpod(account(pod(runtime={"gpu_util": 55})), 5)["idle_since"])

    def drive_watchdog(self, answer, minutes):
        """Run the real loop until `minutes` have passed. Returns when each pod was deleted."""
        self.clock.stop_after_s = minutes * 60
        deleted = []
        def fetch(_key):
            return json.loads(json.dumps(account() if deleted else answer(self.clock.minutes)))
        def terminate(_key, pod_id):
            deleted.append((pod_id, round(self.clock.minutes, 1)))
            return True, 200, "ok"
        with mock.patch.object(runpod_gpu, "fetch_account_state", fetch), mock.patch.object(runpod_gpu, "terminate_pod", terminate):
            with self.assertRaises(SystemExit):
                server._runpod_idle_watchdog_loop()
        return deleted

    def test_watchdog_deletes_an_idle_pod(self):
        # Until v0.4.0 the loop read "0 seconds left" as "no countdown" and never deleted anything.
        (deleted,) = self.drive_watchdog(lambda _m: account(pod()), 30)
        self.assertEqual(deleted[0], "podaaaa1111")
        self.assertTrue(10 <= deleted[1] <= 11, deleted)

    def test_watchdog_survives_a_failed_check_every_eight_minutes(self):
        (deleted,) = self.drive_watchdog(lambda m: FAILED_CHECK if m % 8 < 0.25 else account(pod()), 30)
        self.assertTrue(10 <= deleted[1] <= 12, deleted)

    def test_watchdog_leaves_busy_stopped_and_unreadable_pods_alone(self):
        self.assertEqual(self.drive_watchdog(lambda _m: account(pod(runtime={"gpu_util": 90})), 40), [])
        self.clock.now = self.clock.start
        self.assertEqual(self.drive_watchdog(lambda _m: account(pod(status="EXITED", runtime=None)), 40), [])
        self.clock.now = self.clock.start
        self.assertEqual(self.drive_watchdog(lambda m: account(pod()) if m < 5 else FAILED_CHECK, 40), [])


class RunPodBilling(ProviderCase):
    def test_stopped_pod_costs_its_volume(self):
        st = self.runpod(account(pod(status="EXITED", runtime=None)))
        self.assertAlmostEqual(st["rate_per_hour_usd"], 28 / 720, places=4)  # $28 a month
        self.assertIsNone(st["vm_first_seen"])

    def test_provisioning_pod_is_billing(self):
        self.assertEqual(self.runpod(account(pod(status="PROVISIONING", runtime=None)))["rate_per_hour_usd"], 2.7094)

    def test_each_pod_says_what_it_costs_now(self):
        raw = {"id": "podaaaa1111", "status": "RUNNING", "cost": 2.69, "disk": 60, "mounts": {"persistent": {"size": 180}}}
        cost = {status: runpod_gpu._sanitize_pod({**raw, "status": status})["hourly_usd"] for status in ("RUNNING", "EXITED")}
        self.assertAlmostEqual(cost["RUNNING"], 2.69 + 24 / 720, places=5)
        self.assertAlmostEqual(cost["EXITED"] * runpod_gpu.HOURS_PER_MONTH, 36.0, places=2)  # RunPod still reports the GPU's rate
        self.assertIsNone(runpod_gpu._sanitize_pod({**raw, "cost": None})["hourly_usd"])

    def test_the_page_gets_the_disk_prices(self):
        self.assertEqual(self.runpod(account())["disk_prices"], {"running_usd": 0.10, "stopped_usd": 0.20, "hours": 720})

    def test_the_estimate_matches_a_real_bill(self):
        # What RunPod charged for a pod with a 60 GB disk and a 180 GB volume, counted by the millisecond.
        rate = runpod_gpu.hourly_cost(pod(disk_gb=60, volume_gb=180))
        self.assertAlmostEqual(rate * 10_010_082 / 3_600_000, 7.5784, delta=0.01)

    def test_failed_balance_keeps_the_last_balance(self):
        self.runpod(account(pod(), balance=7.73))
        st = self.runpod(account(pod(), balance=None), 1)
        self.assertEqual(st["balance_usd"], 7.73)
        self.assertTrue(st["balance_error"])
        self.assertIsNone(st["error"])

    def test_deleted_pod_leaves_the_reading_at_once(self):
        self.runpod(account(pod(), pod(id="podbbbb2222", status="EXITED")))
        server._mark_pods_gone(["podaaaa1111"])
        self.assertEqual([p["id"] for p in server.RUNPOD_CACHE["pods"]], ["podbbbb2222"])
        self.assertAlmostEqual(server.RUNPOD_CACHE["rate_per_hour_usd"], 28 / 720, places=4)

    def launch(self, body, balance, *pods, mode="PREPAID"):
        rp = self.runpod({**account(*pods, balance=balance), "billing_mode": mode})
        return server._runpod_shortfall({"gpu_id": "NVIDIA RTX PRO 6000 Blackwell Server Edition", "cloud": "SECURE", **body}, rp)

    def test_balance_guard(self):
        self.assertIn("$7.73", self.launch({"stop_after_hours": 4}, 7.73))
        self.assertIsNone(self.launch({"stop_after_hours": 2.5}, 7.73))
        self.assertIsNone(self.launch({"stop_after_hours": 4}, 11.0))
        self.assertIsNone(self.launch({"stop_after_hours": 4, "cloud": "COMMUNITY"}, 7.73))

    def test_balance_guard_counts_pods_already_billing(self):
        self.assertIsNotNone(self.launch({"stop_after_hours": 4}, 11.0, pod()))

    def test_balance_guard_prices_auto_by_its_dearest_gpu(self):
        self.assertIsNotNone(self.launch({"stop_after_hours": 4, "gpu_id": "WATERFALL"}, 11.0))

    def test_balance_guard_with_an_unknown_balance(self):
        server.RUNPOD_CACHE["balance_usd"] = None
        self.assertIn("could not read", self.launch({}, None))
        self.assertIsNone(self.launch({}, None, mode="POSTPAID"))

    def test_request_needs_an_explicit_override(self):
        body = {"gpu_id": "WATERFALL", "confirm_billing": True, "stop_after_hours": 4}
        with mock.patch.object(runpod_gpu, "fetch_account_state", lambda _k: account(balance=1.0)), \
                mock.patch.object(server, "_request_runpod", lambda _b: {"ok": True}):
            refused = server._start_compute("/api/runpod/request", body)
            self.assertEqual((refused["ok"], refused["needs"]), (False, "allow_low_balance"))
            self.clock.now += 60
            self.assertTrue(server._start_compute("/api/runpod/request", {**body, "allow_low_balance": True})["ok"])
        with self.assertRaises(ValueError):
            server._validate_control("/api/runpod/request", {**body, "allow_low_balance": "yes"})


class RunPodClient(unittest.TestCase):
    def test_lost_connections_become_status_0(self):
        for error in (http.client.RemoteDisconnected("gone"), TimeoutError("slow"), ConnectionResetError(), http.client.IncompleteRead(b"")):
            with mock.patch("urllib.request.urlopen", side_effect=error):
                code, text = runpod_gpu.api_call("k", "GET", "/pods")
            self.assertEqual(code, 0)
            self.assertTrue(text)

    def launch(self, answers):
        """Run the launch command against scripted API answers. Returns (exit code, output, launches sent)."""
        posts = []
        def call(_key, method, path, body=None, timeout=0):
            if method == "POST":
                posts.append(body)
            step = answers[(method, path)]
            return step.pop(0) if isinstance(step, list) else step
        args = mock.Mock(gpu_id="WATERFALL", cloud="SECURE", stop_after_hours=1.0, image="img", disk_gb=50, volume_gb=100,
                         min_ram_gb=96, retries=2, backoff=1)
        args.name = "job"
        key = mock.Mock()
        key.read_text.return_value = "ssh-ed25519 test"
        out = io.StringIO()
        with mock.patch.object(runpod_gpu, "api_call", call), mock.patch.object(runpod_gpu, "resolve_api_key", lambda *_: ("k", "env")), \
                mock.patch.object(runpod_gpu, "ensure_ssh_keypair", lambda *_: (key, key)), mock.patch.object(runpod_gpu.time, "sleep"), \
                mock.patch.object(runpod_gpu, "_wait_for_pod_ssh", lambda *_: ("host", 22, "root")), redirect_stdout(out):
            code = runpod_gpu._cmd_request(args)
        return code, out.getvalue(), len(posts)

    def test_lost_launch_answer_adopts_the_pod_it_created(self):
        code, text, posts = self.launch({
            ("GET", "/pods"): [(200, {"pods": [{"id": "old", "name": "job"}]}), (200, {"pods": [{"id": "old", "name": "job"}, {"id": "new1", "name": "job"}]})],
            ("POST", "/pods"): (0, "dropped"),
            ("GET", "/pods/new1"): (200, {"id": "new1", "cost": 2.69}),
        })
        self.assertEqual((code, posts), (0, 1))
        self.assertIn("PROVISIONED pod_id=new1", text)

    def test_lost_launch_answer_stops_when_the_account_is_unreadable(self):
        code, text, posts = self.launch({
            ("GET", "/pods"): [(200, {"pods": []})] + [(0, "down")] * 4,
            ("POST", "/pods"): (0, "dropped"),
        })
        self.assertEqual((code, posts), (1, 1))
        self.assertIn("may exist and be billing", text)

    def test_refused_launch_still_tries_the_next_gpu(self):
        code, _text, posts = self.launch({
            ("GET", "/pods"): (200, {"pods": []}),
            ("POST", "/pods"): [(503, {"detail": "no stock"}), (201, {"id": "p2", "cost": 2.79})],
        })
        self.assertEqual((code, posts), (0, 2))


class ColabReading(ProviderCase):
    def colab(self, sessions, balance=(80.0, 9.0), minutes=0.0):
        self.clock.now += minutes * 60
        def answer(value):
            def read():
                if isinstance(value, Exception):
                    raise value
                return value
            return read
        with mock.patch.object(server, "_read_colab_sessions", answer(sessions)), mock.patch.object(server, "_read_colab_balance", answer(balance)):
            return server._refresh_colab_cache(force=True)

    LIVE = (["G4 (STANDARD) · vm-1"], [{"device": "G4:st", "endpoint": "vm-1"}])

    def test_failed_session_list_keeps_the_vm_and_the_clock(self):
        self.colab(self.LIVE)
        self.colab(self.LIVE, minutes=1)
        st = self.colab(subprocess.TimeoutExpired("colab", 15), minutes=1)
        self.assertEqual(st["sessions"][0]["endpoint"], "vm-1")
        self.assertEqual((st["rate_per_hour"], st["idle_s"]), (9.0, 120))
        self.assertTrue(st["error"])
        self.assertFalse(server._idle_limit_reached(st))

    def test_failed_balance_does_not_block_the_session_list(self):
        self.colab(self.LIVE)
        st = self.colab(self.LIVE, balance=ValueError("no output"), minutes=1)
        self.assertEqual((st["balance"], st["rate_per_hour"], st["error"]), (80.0, 9.0, None))
        self.assertTrue(st["balance_error"])

    def test_failed_colab_command_is_not_an_empty_account(self):
        failed = subprocess.CompletedProcess(["colab"], 1, "", "not signed in")
        with mock.patch.object(server, "COLAB_BIN", mock.Mock(exists=lambda: True)), mock.patch.object(server.subprocess, "run", lambda *a, **k: failed):
            with self.assertRaises(subprocess.CalledProcessError):
                server._read_colab_sessions()

    def test_watchdog_releases_an_idle_vm_despite_failed_checks(self):
        self.clock.stop_after_s = 30 * 60
        released = []
        def sessions():
            if released:
                return [], []
            if self.clock.minutes % 8 < 0.4:
                raise OSError("colab hiccup")
            return self.LIVE
        with mock.patch.object(server, "_read_colab_sessions", sessions), mock.patch.object(server, "_read_colab_balance", lambda: (80.0, 9.0)), \
                mock.patch.object(server, "_terminate_all_colab_vms", lambda: released.append(self.clock.minutes)):
            with self.assertRaises(SystemExit):
                server._colab_idle_watchdog_loop()
        self.assertEqual(len(released), 1)
        self.assertTrue(10 <= released[0] <= 12, released)

    def run_on(self, command, **fields):
        """A live run record, gone again when the test ends."""
        rec = server.runs.create(kind="other", name="job", command=command, **fields)
        self.addCleanup(server.runs.finish, rec["id"], 0)
        return rec["id"]

    def test_a_live_run_that_names_the_vm_holds_it(self):
        # The idle clock once ran for hours while a `kiln run` job used the VM.
        run_id = self.run_on("python3 job.py --endpoint vm-1 --max-cu 95")
        with mock.patch.object(server.runs, "last_write", lambda _r: self.clock.now):
            self.colab(self.LIVE)
            st = self.colab(self.LIVE, minutes=300)
            self.assertEqual((st["active_gpu_work"], st["idle_since"], st["idle_remaining_s"]), (True, None, None))
            self.assertEqual(st["sessions"][0]["run_id"], run_id)
            server.runs.finish(run_id, 0)
            self.colab(self.LIVE, minutes=1)
            st = self.colab(self.LIVE, minutes=1)
        self.assertEqual((st["active_gpu_work"], st["idle_s"], st["sessions"][0]["run_id"]), (False, 60, None))

    def test_only_the_named_vm_is_held(self):
        for command in ("python3 job.py --endpoint vm-10", "python3 job.py --endpoint my-vm-1", "python3 job.py"):
            run_id = self.run_on(command)
            with mock.patch.object(server.runs, "last_write", lambda _r: self.clock.now):
                st = self.colab(self.LIVE)
            self.assertEqual((st["active_gpu_work"], st["sessions"][0]["run_id"]), (False, None), command)
            server.runs.finish(run_id, 0)

    def test_a_run_can_name_the_vm_the_way_the_colab_command_does(self):
        labels, (vm,) = self.LIVE
        named, other = {**vm, "names": ["kiln-g4", "big"]}, {"device": "A100:hm", "endpoint": "vm-2", "names": ["two"]}
        for command, sessions, held in (
            ("colab exec -s kiln-g4 -f train.py", [named, other], True),
            ("sh -c 'cd /work && colab exec --session=big'", [named, other], True),
            ("colab upload -skiln-g4 a.py /content/a.py", [named, other], True),
            ("colab exec -s 'my vm' -f job.py", [{**vm, "names": ["my vm"]}, other], True),
            ("colab exec -s kiln-g40 -f job.py", [named, other], False),
            ("python3 big.py --tag big", [named, other], False),
            ("ls --dirs kiln-g4", [named, other], False),
            # `colab` takes the only VM when no session is named, and refuses when there are two
            ("colab exec -f job.py", [named], True),
            ("/usr/bin/colab run --gpu G4 job.py", [named], True),
            ("colab exec -f job.py", [named, other], False),
            ("python3 run_colab smoke.py", [named], False),
        ):
            run_id = self.run_on(command)
            with mock.patch.object(server.runs, "last_write", lambda _r: self.clock.now):
                st = self.colab((labels, sessions))
            self.assertEqual((st["active_gpu_work"], [s["run_id"] for s in st["sessions"]]), (held, [run_id if held else None, None][:len(sessions)]), command)
            server.runs.finish(run_id, 0)

    def test_a_hung_run_does_not_hide_a_working_one(self):
        hung, works = self.run_on("python3 probe.py vm-1"), self.run_on("python3 job.py vm-1")
        for quiet in (hung, works):  # whichever KILN lists first
            with mock.patch.object(server.runs, "last_write", lambda r: self.clock.now - (7200 if r["id"] == quiet else 5)):
                st = self.colab(self.LIVE)
            self.assertEqual((st["active_gpu_work"], st["sessions"][0]["run_id"]), (True, works if quiet == hung else hung))

    def test_a_queued_run_holds_the_vm_and_never_hides_the_one_at_work(self):
        waits = self.run_on("python3 next.py vm-1", progress={"note": "Queued: starts when job.py ends"})
        with mock.patch.object(server.runs, "last_write", lambda r: self.clock.now - (5 if r["id"] == waits else 600)):
            st = self.colab(self.LIVE)
            self.assertEqual((st["active_gpu_work"], st["sessions"][0]["run_id"]), (True, waits))
            works = self.run_on("python3 job.py vm-1")
            st = self.colab(self.LIVE, minutes=1)
            self.assertEqual((st["active_gpu_work"], st["sessions"][0]["run_id"]), (True, works))

    def test_the_colab_cli_tells_which_names_a_vm_has(self):
        fake = TMP / "fake-cli" / "colab_cli"
        fake.mkdir(parents=True, exist_ok=True)
        source = """
            from types import SimpleNamespace as N
            vm = lambda endpoint: N(endpoint=endpoint, accelerator=N(value="A100"), machine_shape=N(name="HIGH_RAM"))
            def names():
                %s
            state = N(client=N(list_assignments=lambda: [vm("vm-1"), vm("vm-2")]), store=N(list=names))
        """
        for body, want in (('return {"kiln-g4": N(endpoint="vm-1"), "big": N(endpoint="vm-1"), "old": N(endpoint="vm-0")}', [["kiln-g4", "big"], []]),
                           ('raise OSError("locked")', [[], []])):  # without names KILN still sees the VMs
            (fake / "common.py").write_text(textwrap.dedent(source % body))
            with mock.patch.object(server, "COLAB_PY", pathlib.Path(sys.executable)), mock.patch.dict(os.environ, PYTHONPATH=str(fake.parent), PYTHONDONTWRITEBYTECODE="1"):
                labels, sessions = server._read_colab_sessions()
            self.assertEqual([(s["device"], s["endpoint"]) for s in sessions], [("A100:hm", "vm-1"), ("A100:hm", "vm-2")])
            self.assertEqual([s["names"] for s in sessions], want)

    def test_a_run_gone_quiet_for_an_hour_lets_the_clock_start(self):
        run_id, spoke = self.run_on("python3 job.py --endpoint vm-1"), self.clock.now
        with mock.patch.object(server.runs, "last_write", lambda _r: spoke):
            self.assertTrue(self.colab(self.LIVE, minutes=59)["active_gpu_work"])
            self.colab(self.LIVE, minutes=1)
            st = self.colab(self.LIVE, minutes=1)
        self.assertEqual((st["active_gpu_work"], st["idle_s"]), (False, 60))
        self.assertEqual(st["sessions"][0]["run_id"], run_id)  # the page still says which run is on it

    def watch(self, minutes, last_write):
        """Run the real watchdog loop for `minutes`. Returns when it released the VM."""
        self.clock.stop_after_s, released = minutes * 60, []
        with mock.patch.object(server, "_read_colab_sessions", lambda: ([], []) if released else self.LIVE), \
                mock.patch.object(server, "_read_colab_balance", lambda: (80.0, 9.0)), \
                mock.patch.object(server.runs, "last_write", last_write), \
                mock.patch.object(server, "_terminate_all_colab_vms", lambda: released.append(self.clock.minutes)):
            with self.assertRaises(SystemExit):
                server._colab_idle_watchdog_loop()
        return released

    def test_watchdog_leaves_a_working_run_alone_and_releases_a_hung_one(self):
        self.run_on("python3 job.py --endpoint vm-1")
        self.assertEqual(self.watch(200, lambda _r: self.clock.now), [])
        self.clock.now = start = self.clock.start
        server.COLAB_CACHE.update(ts=0.0, check_started=0.0, read_at=None, idle_since=None, assignments=[], sessions=[], active_gpu_work=False)
        (released,) = self.watch(200, lambda _r: start)
        self.assertTrue(70 <= released <= 72, released)  # an hour of silence, then the 10 minute limit


if __name__ == "__main__":
    unittest.main()
