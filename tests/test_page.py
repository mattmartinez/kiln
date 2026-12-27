"""The page's own arithmetic in index.html: training readouts, the GPU list, and exam comparisons."""
import json
import os
import pathlib
import re
import shutil
import subprocess
import unittest

PAGE = (pathlib.Path(__file__).resolve().parent.parent / "index.html").read_text(encoding="utf-8")
MATH = PAGE[PAGE.index("/* exam math:"):PAGE.index("/* end exam math */")]
VIEWS = PAGE[PAGE.index("function examViews("):PAGE.index("// Every exam and every run")]
GPUS = PAGE[PAGE.index("/* gpu rows:"):PAGE.index("/* end gpu rows */")]
TASKS = ["a", "b", "c", "d", "e", "f"]


def run(label: str, passed: str, name: str = "", **settings) -> dict:
    """One exam run. `passed` has a letter for each task it ran: a capital for solved."""
    return {"model": label, "run": name or label, "settings": settings,
            "tasks": {c.lower(): {"passed": c.isupper(), "secs": 60, "timed_out": c.islower()} for c in passed}}


@unittest.skipUnless(shutil.which("node"), "needs node")
class TrainingSummary(unittest.TestCase):
    def summary(self, **fields):
        source = PAGE[PAGE.index("function trainSummary("):PAGE.index("$('train-tabs').onclick")]
        script = """
            const state={ts:200}, num=String, spanText=s=>s+'s', vramText=String;
            const t=JSON.parse(require('fs').readFileSync(0,'utf8'));
        """ + source + "console.log(JSON.stringify(trainSummary(t,t.points?.at(-1),false,null)));"
        data = dict(status="running", started_at=100, log_age_s=5, **fields)
        return dict(json.loads(subprocess.check_output(["node", "-e", script], input=json.dumps(data), text=True)))

    def test_before_loss_and_during_capture(self):
        self.assertEqual(self.summary(progress_pct=100), {"Elapsed": "100s", "Last output": "5s ago"})
        capture = self.summary(capture={"done": 70, "total": 103, "tokens": "1.43M"}, tok_s=2400)
        self.assertEqual(capture["Sequences captured"], "70 / 103")
        self.assertNotIn("Completed steps", capture)

    def test_sparse_updates_use_reported_steps_and_an_optional_target(self):
        samples = [{"step": 20, "loss": 2.5}, {"step": 40, "loss": 2.1}]
        metrics = self.summary(stage="script", points=samples, total_steps=800, eta_s=900)
        self.assertEqual(metrics, {"Completed steps": "40 / 800", "Latest loss": "2.1000",
                                   "Elapsed": "100s", "Est. to step 800": "900s"})
        self.assertEqual(self.summary(points=samples)["Completed steps"], "40")


def helper(name: str) -> str:
    """One small function the way the page defines it."""
    text = PAGE[re.search(rf"^(?:const|function) {name}\b", PAGE, re.M).start():]
    first = text.split("\n", 1)[0]
    return text[:re.search(r"^}.*$", text, re.M).end()] if first.endswith("{") else first


@unittest.skipUnless(shutil.which("node"), "needs node")
class RunsPage(unittest.TestCase):
    def read(self, *live: dict) -> dict:
        script = "\n".join(map(helper, ["num", "plural", "jobOf", "runCounts", "runResult"])) + """
            const podIsStopped=()=>false, live=JSON.parse(require('fs').readFileSync(0,'utf8')), {rail,title}=runCounts(live);
            console.log(JSON.stringify({rail,title,results:live.map(runResult)}));
        """
        return dict(json.loads(subprocess.check_output(["node", "-e", script], input=json.dumps(live), text=True)))

    def test_a_queued_run_is_counted_apart_and_says_what_it_waits_for(self):
        works = {"kind": "exam", "status": "running", "counter": {"done": 3, "of": 9, "round": 1}, "progress": {"note": "arm 3"}}
        waits = {"kind": "exam", "status": "queued", "counter": None, "progress": {"done": 0, "of": 34, "note": "Queued: starts when the sweep ends"}}
        pod = {"kind": "pod", "status": "running"}
        got = self.read(works, works, waits)
        self.assertEqual((got["rail"], got["title"]), ("2 live", "2 runs in progress, 1 queued"))
        self.assertEqual(got["results"][1:], ["3 of 9 · arm 3", "0 of 34 · Starts when the sweep ends"])
        self.assertEqual(self.read(waits), {"rail": "1 queued", "title": "1 run queued", "results": got["results"][2:]})
        self.assertEqual(self.read({**waits, "progress": {"note": "Queued"}})["results"], ["—"])
        self.assertEqual([self.read(*live)["title"] for live in ([works, pod], [pod], [])], ["1 run in progress", "Runs", "Runs"])

    def test_a_job_and_the_runs_it_started_count_as_one(self):
        exam, sweep = ({"id": name, "kind": "exam", "status": "running"} for name in ("exam", "sweep"))
        worker, waits = {**exam, "id": "worker", "parent": "exam"}, {"status": "queued", "progress": {"note": "Queued"}}
        got = self.read(worker, worker, exam, sweep)
        self.assertEqual((got["rail"], got["title"]), ("2 live", "2 runs in progress"))
        self.assertEqual(self.read(worker, sweep)["title"], "2 runs in progress")  # its job has ended
        self.assertEqual(self.read({**worker, **waits}, exam)["title"], "1 run in progress")
        self.assertEqual(self.read(worker, {**exam, **waits})["title"], "1 run in progress, 1 queued")  # it works, its job still waits
        self.assertEqual(self.read(worker, {**exam, "kind": "pod"})["title"], "1 run in progress")

    def test_the_other_exams_leave_out_the_workers_of_this_one(self):
        def others(*live: dict, run: str, seen: tuple = ()) -> list:
            script = "\n".join(map(helper, ["jobOf", "alsoRunning"])) + """
                const [live,exam]=JSON.parse(require('fs').readFileSync(0,'utf8')), state={runs:{live}};
                console.log(JSON.stringify(alsoRunning(exam)));
            """
            return list(json.loads(subprocess.check_output(["node", "-e", script], input=json.dumps([live, {"run": run, "others": seen}]), text=True)))
        exam, sweep = ({"id": name, "name": name, "kind": "exam", "status": "running"} for name in ("exam", "sweep"))
        one, two = ({**exam, "id": name, "name": name, "parent": "exam"} for name in ("one", "two"))
        self.assertEqual(others(one, two, exam, sweep, run="one", seen=("two",)), ["sweep"])
        self.assertEqual(others(one, two, exam, run="unrecorded", seen=("one", "two", "elsewhere")), ["exam", "elsewhere"])
        # A script that is no exam itself can start several, and each of them is one.
        self.assertEqual(others(one, two, {**exam, "kind": "other"}, run="one", seen=("two",)), ["two"])


HELPERS = "\n".join(map(helper, ["clock", "shortDur", "num", "money", "plural", "usdRate", "staleSince", "deviceName", "providerName", "onColab", "modelName",
                                 "runKinds", "runTitle", "podStates", "isActive", "podRate", "monthly"]))
NOW = 1798318800  # Saturday December 26, 2026, 3:00 PM in Chicago
HOUR = 3600


def gpu_state(**parts) -> dict:
    """What /api/state says about GPUs: two of your own, both providers connected, and nothing rented."""
    colab = {"balance": 500, "rate_per_hour": 0, "assignments": [], "sessions": [], "error": None, "read_at": NOW, "idle_remaining_s": None, "watchdog_enabled": True}
    runpod = {"configured": True, "balance_usd": 40, "rate_per_hour_usd": 0, "pods": [], "error": None, "read_at": NOW, "idle_remaining_s": None, "watchdog_enabled": True}
    gpus = [{"index": 0, "name": "RTX 2080 Ti", "vram_used_mb": 3072, "vram_total_mb": 11264, "util": 4, "temp": 40, "apps": []},
            {"index": 1, "name": "RTX 5070 Ti", "vram_used_mb": 1024, "vram_total_mb": 16384, "util": 0, "temp": 35, "apps": []}]
    return {"colab": {**colab, **parts.get("colab", {})}, "runpod": {**runpod, **parts.get("runpod", {})}, "rig": {"gpus": parts.get("gpus", gpus)}, "managed": parts.get("managed", {}),
            "compute": {}, "train": {"status": "idle"}, "missing": {}, "runs": {"live": parts.get("runs", [])}}


def job(**fields) -> dict:
    return {"id": "run-1", "kind": "job", "name": "Long job (85 sessions)", "started": "2026-12-26T18:00:00Z", "wrote_at": NOW - 5, "eta_s": 2 * HOUR,
            "counter": {"done": 30, "of": 40, "round": 1}, **fields}


def vm(**fields) -> dict:
    return {"rate_per_hour": 13.1, "sessions": [{"device": "A100:hm", "endpoint": "gpu-a100", "run_id": "run-1"}], "assignments": ["A100"], **fields}


def pod(**fields) -> dict:
    return {"id": "pod-1", "status": "RUNNING", "gpu_short": "RTX PRO 6000 Blackwell Server", "gpu_vram_gb": 96, "hourly_usd": 2.71, "stop_at": "2026-12-26T22:00:00Z", "runtime": {"uptime_s": 60}, **fields}


@unittest.skipUnless(shutil.which("node"), "needs node")
class GpuList(unittest.TestCase):
    def read(self, state: dict) -> dict:
        """The rows, the page title, and what each row says about its end."""
        script = HELPERS + "\nconst rpState=()=>({disk_prices:{hours:720}});\n" + GPUS + """
            const state=JSON.parse(require('fs').readFileSync(0,'utf8')), at=%d;
            const rows=gpuRows(state,at);
            console.log(JSON.stringify({rows:rows.map(r=>({...r,when:gpuWhen(r,at),facts:gpuFacts(r,state,at)})),head:gpuHeadline(rows,at),stale:gpuHeadline(rows,at,true)}));
        """ % (NOW * 1000)
        env = {**os.environ, "TZ": "America/Chicago", "LC_ALL": "en_US.UTF-8"}
        done = subprocess.run(["node", "-e", script], input=json.dumps(state), capture_output=True, text=True, timeout=30, env=env)
        self.assertEqual(done.returncode, 0, done.stderr)
        return json.loads(done.stdout.replace("\u202f", " ").replace("\u00a0", " "))

    def test_what_bills_comes_first_and_currencies_stay_apart(self):
        got = self.read(gpu_state(colab=vm(), runpod={"pods": [pod()], "rate_per_hour_usd": 2.71}, runs=[job(), job(id="run-2", pod_id="pod-1", eta_s=HOUR // 2)]))
        self.assertEqual([r["name"] for r in got["rows"]], ["A100", "RTX PRO 6000, 96 GB", "RTX 5070 Ti", "RTX 2080 Ti"])
        self.assertEqual([(r["cost"], r["credit"]) for r in got["rows"][:3]], [("13.1 CU/hr", "500 CU left"), ("$2.71/hr", "$40.00 left"), ("Local", "")])
        self.assertEqual(got["head"]["title"], "2 jobs running, nothing needs you")
        self.assertEqual(got["stale"]["title"], "2 jobs running")

    def test_a_job_shows_its_count_and_its_end(self):
        got = self.read(gpu_state(colab=vm(), runs=[job()]))
        row = got["rows"][0]
        self.assertEqual((row["job"]["title"], row["job"]["pct"], row["job"]["note"]), ("Long job", 75, "30 of 40"))
        self.assertEqual(row["when"], ["2h 0m left", "about 5:00 PM", False])
        self.assertEqual(got["head"]["sub"], "The A100 finishes about 5:00 PM.")
        self.assertIn("Idle stop waits for this job.", row["facts"])
        # One pass of several is not the whole job, so it gets no share.
        again = self.read(gpu_state(colab=vm(), runs=[job(counter={"done": 3, "of": 40, "round": 2}, eta_s=None)]))
        self.assertEqual((again["rows"][0]["job"]["pct"], again["rows"][0]["job"]["note"]), (None, "3 of 40, round 2"))
        self.assertEqual(again["head"]["title"], "1 job running")

    def test_a_pod_that_stops_before_its_job_ends_is_the_headline(self):
        state = gpu_state(runpod={"pods": [pod()], "rate_per_hour_usd": 2.71}, runs=[job(pod_id="pod-1")])
        got = self.read(state)
        self.assertEqual(got["head"]["title"], "The RTX PRO 6000 stops before its job is done")
        self.assertEqual(got["head"]["sub"], "RunPod stops it at 4:00 PM. The job needs until about 5:00 PM.")
        self.assertEqual(got["rows"][0]["when"], ["2h 0m left", "▲ stops 4:00 PM", True])
        # The balance can end it earlier than its stop time.
        state["runpod"]["balance_usd"] = 1.355
        got = self.read(state)
        self.assertIn("The balance lasts until about 3:30 PM.", got["head"]["sub"])
        self.assertEqual(got["rows"][0]["when"][1], "▲ balance ends 3:30 PM")

    def test_a_quiet_job_warns_and_says_when_the_vm_goes(self):
        got = self.read(gpu_state(colab=vm(idle_remaining_s=2 * HOUR), runs=[job(wrote_at=NOW - 72 * 60)]))
        self.assertEqual(got["head"]["title"], "The A100 job has written nothing for 1h 12m")
        self.assertIn("releases it at 5:00 PM", got["head"]["sub"])
        self.assertEqual(got["rows"][0]["when"], ["—", "▲ quiet for 1h 12m", True])

    def test_a_queued_job_is_not_a_running_one(self):
        waits = job(status="queued", counter=None, eta_s=None, progress={"done": 0, "of": 34, "note": "Queued: starts when the upload ends"})
        got = self.read(gpu_state(colab=vm(), runs=[waits]))
        row = got["rows"][0]
        self.assertEqual((row["job"]["title"], row["job"]["pct"], row["job"]["note"], row["when"]), ("Long job", None, "Queued: starts when the upload ends", ["", "", False]))
        self.assertEqual((got["head"]["title"], got["head"]["sub"]), ("The A100 is billing while its job waits", "Queued: starts when the upload ends."))
        # After an hour without output the server lets go of the VM, so the page says when it goes.
        late = self.read(gpu_state(colab=vm(idle_remaining_s=HOUR), runs=[{**waits, "wrote_at": NOW - 72 * 60}]))
        self.assertEqual((late["head"]["title"], late["head"]["sub"]), ("The A100 is billing while its job waits", "KILN releases it at 4:00 PM."))
        self.assertEqual(late["rows"][0]["when"], ["—", "▲ idle stop 4:00 PM", True])
        # A training that KILN runs on that VM is the job, whatever waits for it.
        state = gpu_state(colab=vm(), runs=[waits])
        state["train"] = {"status": "running", "provider": "colab", "base_model": "acme/student-30b", "points": [{"step": 10}], "total_steps": 40, "eta_s": HOUR, "started_at": NOW - HOUR, "log_age_s": 5}
        got = self.read(state)
        self.assertEqual((got["rows"][0]["run"], got["rows"][0]["job"]["pct"], got["head"]["title"]), (None, 25, "1 job running, nothing needs you"))

    def test_the_page_and_the_server_agree_on_quiet(self):
        server = (pathlib.Path(__file__).resolve().parent.parent / "server.py").read_text(encoding="utf-8")
        self.assertEqual(float(re.search(r"^const QUIET_S=(\d+);", GPUS, re.M)[1]), float(re.search(r"^RUN_QUIET_S\b[^=]*=\s*([\d.]+)", server, re.M)[1]))

    def test_a_rented_gpu_without_a_job(self):
        got = self.read(gpu_state(colab=vm(sessions=[{"device": "A100:hm", "endpoint": "gpu-a100", "run_id": None}], idle_remaining_s=HOUR)))
        self.assertEqual((got["head"]["title"], got["head"]["sub"]), ("The A100 is billing with no job on it", "KILN releases it at 4:00 PM."))
        stopped = self.read(gpu_state(runpod={"pods": [pod(status="EXITED", hourly_usd=0.0389)], "rate_per_hour_usd": 0.0389}))
        self.assertEqual(stopped["head"]["title"], "1 stopped pod still costs $28.01 a month")

    def test_a_failed_check_is_never_nothing_rented(self):
        got = self.read(gpu_state(colab={"error": "timed out", "read_at": None, "balance": None}))
        row = next(r for r in got["rows"] if r["provider"] == "colab")
        self.assertEqual((row["cost"], row["idle"]), ("—", "Check failed, so KILN can’t tell what is rented."))
        self.assertEqual(got["head"]["title"], "KILN can’t reach Colab")
        # One missed check keeps the last answer with its time, and drops the assurance.
        old = self.read(gpu_state(colab=vm(error="timed out", read_at=NOW - 60), runs=[job()]))
        self.assertEqual((old["head"]["title"], old["rows"][0]["credit"]), ("1 job running", "as of 2:59 PM"))

    def test_nothing_rented(self):
        got = self.read(gpu_state())
        self.assertEqual((got["head"]["title"], got["head"]["sub"]), ("No jobs running", "Nothing is rented, so nothing is billing."))
        self.assertEqual([r["idle"] for r in got["rows"]][2:], ["Nothing rented, nothing billing."] * 2)
        failed = self.read(gpu_state(managed={"runpod_vm": {"running": False, "exit": 1, "started_at": NOW - 60}}))
        self.assertIn("The last RunPod request failed.", failed["head"]["sub"])
        off = self.read(gpu_state(runpod={"configured": False, "balance_usd": None}))
        self.assertEqual(next(r for r in off["rows"] if r["provider"] == "runpod")["idle"], "Not connected. Add an API key to rent.")


@unittest.skipUnless(shutil.which("node"), "needs node")
class ExamMath(unittest.TestCase):
    def js(self, code: str, **values):
        """Run page code with `values` in scope, and return what its last expression gives."""
        names = ",".join(values)
        script = f"{MATH}\n{VIEWS}\nconst {{{names}}}=JSON.parse(require('fs').readFileSync(0,'utf8'));const T={json.dumps(TASKS)};console.log(JSON.stringify({code}));"
        done = subprocess.run(["node", "-e", script], input=json.dumps(values), capture_output=True, text=True, timeout=30)
        self.assertEqual(done.returncode, 0, done.stderr)
        return json.loads(done.stdout)

    def groups(self, *runs) -> dict:
        return dict(self.js("groupRuns(runs).map(g=>[g.label,g.runs.map(r=>r.run)])", runs=runs))

    def test_repeats_are_found_by_label(self):
        found = self.groups(
            run("muse-a40-r1", "A"), run("muse-a40-r2", "A"), run("muse-a40-r3", "A"),
            run("base-exam20-high", "A"), run("base-exam20-r2-high", "A"),  # the first run often has no number
            run("same-label", "A", "monday"), run("same-label", "a", "tuesday"),
            run("dpo-s20", "A"), run("dpo-s25", "A"),  # step 20 and step 25, not runs 20 and 25
            run("lonely-model-s1", "A"), run("deepseek-r1", "A"), run("deepseek-r2", "A"))
        self.assertEqual({label: len(names) for label, names in found.items()}, {
            "muse-a40": 3, "base-exam20-high": 2, "same-label": 2, "dpo-s20": 1, "dpo-s25": 1, "lonely-model-s1": 1, "deepseek-r1": 1, "deepseek-r2": 1})

    def test_different_settings_are_different_setups(self):
        self.assertEqual(self.js("groupRuns(runs).length", runs=[run("m-x", "A", "1", time_limit_s=1200), run("m-x", "A", "2", time_limit_s=3600)]), 2)
        self.assertEqual(self.js("groupRuns(runs).length", runs=[run("m-x-r1", "A", thinking="low"), run("m-x-r2", "A", thinking="high")]), 2)
        # An older run recorded no settings. It joins the one setup there is.
        joined = self.js("groupRuns(runs).map(g=>[g.runs.length,g.settings])", runs=[run("m-x", "A", "old"), run("m-x", "A", "new", thinking="high", context=None)])
        self.assertEqual(joined, [[2, {"thinking": "high", "context": None}]])

    def test_a_group_scores_how_often_it_solves_each_task(self):
        entry = self.js("(({solved,done,total,whole,timeouts,secs})=>({solved,done,total,whole,timeouts,secs}))(examEntry(runs,T))",
                        runs=[run("m", "ABCdef", "1"), run("m", "ABcdef", "2"), run("m", "D", "3")])
        self.assertAlmostEqual(entry["solved"], 1 + 1 + 0.5 + 1 / 3)
        self.assertEqual((len(entry["done"]), entry["total"], entry["whole"], entry["timeouts"], entry["secs"]), (6, 6, [3, 2], 7, 360))

    def test_one_task_run_many_times_does_not_outweigh_the_rest(self):
        steady = [run(f"m{n}", "ABCDEF", str(k)) for n in range(4) for k in range(2)]
        coin = [run("coin", "A" if k % 2 else "a", str(k)) for k in range(20)]
        noise = self.js("rerunNoise(groupRuns(runs),T)", runs=steady + coin)
        self.assertEqual(noise["repeats"], 4 * 6 + 19)
        self.assertAlmostEqual(noise["rate"], (10 + 1) / (43 + 2))  # by pairs of runs it would be 101 of 216

    def test_no_repeats_means_no_verdict_on_chance(self):
        self.assertIsNone(self.js("rerunNoise(groupRuns(runs),T).rate", runs=[run("a", "ABC"), run("b", "abc")]))
        out = self.js("compareEntries(examEntry([a],T),examEntry([b],T),T,{rate:null})", a=run("a", "ABCdef"), b=run("b", "abcdef"))
        self.assertEqual((out["delta"], out["better"], out["worse"], out["odds"]), (3, ["a", "b", "c"], [], None))

    def compare(self, a, b, rate=0.27) -> dict:
        return self.js("compareEntries(examEntry(a,T),examEntry(b,T),T,{rate:%s})" % rate, a=a, b=b)

    def test_a_small_gap_is_chance_and_a_big_one_is_not(self):
        best = [run("a", "ABCDEF")]
        self.assertGreater(self.compare(best, [run("b", "ABCDEf")])["odds"], 0.6)
        self.assertGreater(self.compare(best, [run("b", "ABCDef")])["odds"], 0.2)
        self.assertLess(self.compare(best, [run("b", "ABCdef")])["odds"], 0.05)
        self.assertEqual(self.compare(best, best)["odds"], 1)

    def test_more_runs_make_the_same_gap_clearer(self):
        a, b = run("a", "ABCDEF"), run("b", "ABCDef")
        odds = [self.compare([a] * n, [b] * n)["odds"] for n in (1, 2, 3)]
        self.assertEqual(odds, sorted(odds, reverse=True))
        self.assertLess(odds[2], 0.05)

    def test_failed_test_counts_aggregate_across_repeats(self):
        r1 = run("m", "aBCDEF", "1")
        r2 = run("m", "aBCDEF", "2")
        r3 = run("m", "ABCDEF", "3")
        r1["tasks"]["a"]["tests"] = {"passed": 180, "total": 183}
        r2["tasks"]["a"]["tests"] = {"passed": 182, "total": 183}
        got = self.js(
            "({agg:examEntry(allMiss,T).cells.get('a').tests,"
            "single:sideText(examEntry([allMiss[0]],T).cells.get('a')),"
            "allMiss:sideText(examEntry(allMiss,T).cells.get('a')),"
            "oneMiss:sideText(examEntry([allMiss[0],passRun],T).cells.get('a')),"
            "twoMiss:sideText(examEntry([...allMiss,passRun],T).cells.get('a'))})",
            allMiss=[r1, r2],
            passRun=r3,
        )
        self.assertEqual(got["agg"], {"min": 180, "max": 182, "total": 183})
        self.assertEqual(got["single"], "Ran out of time, 180 of 183 tests pass")
        self.assertEqual(got["allMiss"], "Solved 0 of 2, 2 ran out of time, misses pass 180 to 182 of 183 tests")
        self.assertEqual(got["oneMiss"], "Solved 1 of 2, 1 ran out of time, the miss passes 180 of 183 tests")
        self.assertEqual(got["twoMiss"], "Solved 1 of 3, 2 ran out of time, misses pass 180 to 182 of 183 tests")

    def test_a_single_try_says_why_it_missed(self):
        tries = [{"passed": True}, {"timed_out": True, "fail_to_pass": False}, {"fail_to_pass": False, "pass_to_pass": True}, {"fail_to_pass": False, "pass_to_pass": False}, {"pass_to_pass": False}, {}]
        self.assertEqual(self.js("tries.map(tryText)", tries=tries),
                         ["Solved", "Ran out of time", "Fix incomplete", "Fix incomplete, broke other tests", "Broke other tests", "Missed"])

    def test_live_exam_opens_on_activity_and_respects_a_selected_view(self):
        self.assertEqual(self.js("['','tasks','board'].map(v=>examViews(v,{active:true},false,3).view)"), ["activity", "tasks", "activity"])
        self.assertEqual(self.js("examViews('',{active:false},false,3).view"), "tasks")

    def test_views_without_a_pair(self):
        self.assertEqual(self.js("examViews('board',null,false,1)"), {"view": "tasks", "views": {"activity": False, "tasks": True, "board": False}})
        self.assertEqual(self.js("['','board'].map(v=>examViews(v,null,true,null).view)"), ["tasks", "board"])
        self.assertEqual(self.js("examViews('tasks',{active:false},false,null).view"), "activity")

    def headline(self, a, b=None, rate=0.27) -> list:
        code = "(()=>{const x=examEntry(a,T),y=b&&examEntry(b,T);x.name='A';const h=compareHeadline(x,y,y&&compareEntries(x,y,T,{rate:%s}),T.length);return [h.title,h.sub];})()" % json.dumps(rate)
        return self.js(code, a=a, b=b)

    def test_the_title_is_the_verdict(self):
        best, worst = [run("a", "ABCDEF")], [run("b", "abcdef")]
        self.assertEqual(self.headline(best, worst)[0], "Candidate solves 6 more")
        self.assertEqual(self.headline(worst, best)[0], "Candidate solves 6 fewer")
        title, sub = self.headline(best, [run("b", "ABCDEf")])
        self.assertEqual(title, "No clear difference")
        self.assertRegex(sub, r"^Candidate solved 6 of 6\. Baseline solved 5 of 6\. Two runs of one model differ by that much about \d times in 10\.$")
        # Without repeats nobody knows what chance does, so the title says what happened and claims no more.
        self.assertEqual(self.headline(best, worst, None)[0], "Candidate solved 6 more")
        self.assertIn("can’t tell whether that is chance", self.headline(best, worst, None)[1])
        self.assertEqual(self.headline(best, best)[0], "Same result on every task")

    def test_the_title_names_what_was_compared(self):
        self.assertIn("Only the 2 tasks both ran count, out of 6.", self.headline([run("a", "ABc")], [run("b", "aB")])[1])
        self.assertEqual(self.headline([run("a", "A")], [run("b", "B")])[0], "These two share no task")
        self.assertEqual(self.headline([run("a", "ABc")]), ["A solved 2 of 3", "This exam has one run. It stopped after 3 of 6 tasks. Run it on another model to compare."])

    def test_the_grid_fits_or_scrolls_and_never_hides_a_name(self):
        for width in (340, 752, 1100, 1900):
            for tasks in (6, 20, 97):
                size = self.js(f"gridSize({width},{tasks},30)")
                edge = 54 if size["narrow"] else 300 if size["wide"] else 122
                self.assertGreaterEqual(size["cell"], 8, (width, tasks))
                self.assertGreaterEqual(size["name"], 130 if size["narrow"] else 200, (width, tasks))
                self.assertGreaterEqual(size["name"] + size["cell"] * tasks + edge, width, (width, tasks))
                self.assertLess(size["bar"], size["cell"], (width, tasks))

    def test_a_cell_shows_every_repeat_or_their_share(self):
        tries = [{"passed": True}, {"passed": False, "timed_out": True}, {"passed": False}, {"passed": False}]
        self.assertEqual(self.js("cellParts(tries,37)", tries=tries), [["solved", 1], ["late", 1], ["missed", 1], ["missed", 1]])
        self.assertEqual(self.js("cellParts(tries,10)", tries=tries), [["solved", 0.25], ["missed", 0.75]])
        self.assertEqual(self.js("[cutMiddle('short',9),cutMiddle('a-very-long-model-name',11).length]"), ["short", 11])

    def test_only_shared_tasks_count(self):
        out = self.compare([run("a", "ABc")], [run("b", "abCDEF")])
        self.assertEqual((out["shared"], out["delta"], out["better"], out["worse"]), (["a", "b", "c"], 1, ["a", "b"], ["c"]))
        self.assertEqual(self.compare([run("a", "A")], [run("b", "B")])["shared"], [])


if __name__ == "__main__":
    unittest.main()
