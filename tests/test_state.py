"""The page state: one bad row, file, or provider must not take down the rest."""
import http.client
import io
import json
import threading
import time
import unittest
from contextlib import redirect_stdout
from unittest import mock

from tests.support import runpod_gpu, server

ROW = {"suite": "swe26", "model": "m", "run": "r1", "passed": True, "secs": 10, "turns": 1, "tools": 1, "out_tokens": 100, "cost_usd": 0.0}
CORE = ["swe26_sympy_cse", "swe26_sympy_polycyclic", "swe26_sympy_heurisch", "swe26_nx_arborescence",
        "swe26_mypy_narrow_lkv", "swe26_django_annot_transform"]


class StateCase(unittest.TestCase):
    def setUp(self):
        self.out = redirect_stdout(io.StringIO())
        self.log = self.out.__enter__()
        self.addCleanup(self.out.__exit__, None, None, None)
        for name, value in (("_proc_running", lambda *_: []), ("_read_local_rig", lambda: server.EMPTY_SECTIONS["rig"]),
                            ("_model_control", lambda *_: {})):
            patcher = mock.patch.object(server, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        server._LAST_GOOD.clear()
        server._SECTION_LOGGED.clear()
        for cache in (server.COLAB_CACHE, server.RUNPOD_CACHE):
            cache["ts"] = 0.0
            cache["check_started"] = 0.0
        self.addCleanup(server.SWE26_RESULTS_PATH.unlink, missing_ok=True)

    def write(self, *rows):
        server.SWE26_RESULTS_PATH.write_text("".join(r if isinstance(r, str) else json.dumps(r) + "\n" for r in rows))

    def run_rows(self, **changes):
        return [{**ROW, "task": t, **changes} for t in CORE]

    def serve(self):
        srv = server.ThreadingHTTPServer(("127.0.0.1", 0), server.FoundryHandler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        return srv.server_address[1]

    def get(self, port, path="/api/state"):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        conn.request("GET", path)
        answer = conn.getresponse()
        return answer.status, json.loads(answer.read())


class Isolation(StateCase):
    def test_empty_sections_match_what_the_readers_return(self):
        for name, read in {"compute": server._compute_state, "harvest": server._read_harvest_state, "collect": server._read_collect_state,
                           "curate": server._read_curate_state, "patch": server._read_adapters_state}.items():
            self.assertEqual(set(read()), set(server.EMPTY_SECTIONS[name]), name)
        self.assertLessEqual(set(server.EMPTY_SECTIONS["exam"]), set(server._read_swe26_state()))

    def test_unusable_rows_are_skipped_and_counted(self):
        self.write(*self.run_rows(), {"run": "r1", "task": CORE[0]}, {**ROW, "task": None}, '{"model": "m", "ru', "\n")
        st = server._read_state_payload()
        self.assertEqual([(r["model"], r["solved"]) for r in st["exam"]["leaderboard"]], [("m", 6)])
        self.assertIn("Skipped 3 result rows", st["errors"]["exam.rows"])

    def test_failing_part_keeps_its_last_good_value(self):
        self.write(*self.run_rows())
        self.assertEqual(server._read_state_payload()["errors"], {})
        with mock.patch.object(server, "_read_swe26_rows", side_effect=RuntimeError("disk gone")), \
                mock.patch.object(server, "_read_harvest_state", side_effect=KeyError("tasks")):
            st = server._read_state_payload()
            server._read_state_payload()
        self.assertEqual(st["exam"]["leaderboard"][0]["solved"], 6)
        self.assertEqual(st["harvest"]["total"], 0)
        self.assertEqual(st["errors"], {"exam": "RuntimeError: disk gone", "harvest": "KeyError: 'tasks'"})
        self.assertEqual(self.log.getvalue().count("exam failed"), 1)  # logged once, not on every poll

    def test_broken_live_panel_leaves_the_results(self):
        self.write(*self.run_rows())
        with mock.patch.object(server, "_read_sregym_state", side_effect=ValueError("bad catalog")):
            st = server._read_state_payload()
        self.assertEqual((len(st["exam"]["leaderboard"]), st["exam"]["sregym"]), (1, None))
        self.assertIn("exam.sregym", st["errors"])


class SlowProviders(StateCase):
    def test_hung_runpod_does_not_hold_up_a_poll(self):
        release = threading.Event()
        self.addCleanup(release.set)
        def hang(_key):
            release.wait(20)
            return {"ok": False, "error": "RunPod did not answer", "pods": []}
        with mock.patch.object(runpod_gpu, "resolve_api_key", lambda *_: ("fake", "state")), \
                mock.patch.object(runpod_gpu, "fetch_account_state", hang), mock.patch.object(server, "PROVIDER_WAIT_S", 0.3):
            port = self.serve()
            code, st = self.get(port, "/api/state?refresh=1")
            self.assertEqual((code, st["runpod"]["configured"]), (200, True))
            self.assertIn("first check", st["runpod"]["error"])
            server.COLAB_CACHE["ts"] = server.RUNPOD_CACHE["ts"] = time.time()  # both have been read once
            began = time.monotonic()
            self.assertEqual(self.get(port)[0], 200)
            self.assertLess(time.monotonic() - began, 0.25)
            release.set()
            with server.RUNPOD_CHECK_LOCK:
                pass

    def test_refresh_asks_for_a_live_check_and_polls_do_not(self):
        checks = []
        with mock.patch.object(server, "_refresh_runpod_cache", lambda force: checks.append(("runpod", force))), \
                mock.patch.object(server, "_refresh_colab_cache", lambda force: checks.append(("colab", force))):
            server.COLAB_CACHE["ts"] = server.RUNPOD_CACHE["ts"] = time.time()
            port = self.serve()
            self.get(port)
            self.assertEqual(checks, [])
            for query in ("refresh=1", "force_colab=1"):
                checks.clear()
                self.get(port, "/api/state?" + query)
                self.assertEqual(sorted(checks), [("colab", True), ("runpod", True)])

    def test_unexpected_error_is_answered_not_dropped(self):
        with mock.patch.object(server, "_read_state_payload", side_effect=RuntimeError("boom")):
            code, body = self.get(self.serve())
        self.assertEqual(code, 500)
        self.assertIn("RuntimeError", body["error"])


class DeletingPods(StateCase):
    def post(self, port, path, body):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        origin = f"http://127.0.0.1:{port}"
        conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json", "X-Kiln-Control": "1", "Origin": origin})
        answer = conn.getresponse()
        return answer.status, json.loads(answer.read())

    def test_delete_all_spares_stopped_pods_unless_asked(self):
        pods = [{"id": "run1", "status": "RUNNING"}, {"id": "new1", "status": "PROVISIONING"}, {"id": "kept1", "status": "EXITED"}]
        reading = {"error": None, "pods": pods}
        with mock.patch.object(runpod_gpu, "resolve_api_key", lambda *_: ("fake", "state")), \
                mock.patch.object(server, "_refresh_runpod_cache", lambda force: reading):
            port = self.serve()
            for extra, want in (({}, ["run1", "new1"]), ({"include_stopped": True}, ["run1", "new1", "kept1"])):
                deleted = []
                with mock.patch.object(runpod_gpu, "terminate_pod", lambda _k, pid: (deleted.append(pid) or True, 200, "ok")):
                    code, body = self.post(port, "/api/runpod/terminate", {"all": True, "confirm_terminate": True, **extra})
                self.assertEqual((code, body["ok"], deleted), (200, True, want))
            reading["error"] = "RunPod did not answer"
            code, body = self.post(port, "/api/runpod/terminate", {"all": True, "confirm_terminate": True})
            self.assertEqual(code, 502)
            self.assertIn("nothing was deleted", body["error"])


if __name__ == "__main__":
    unittest.main()
