"""Import KILN against an empty temporary home, so a test can never reach a real account, log, or key."""
import atexit
import os
import pathlib
import shutil
import tempfile
import time

TMP = pathlib.Path(tempfile.mkdtemp(prefix="kiln-tests-"))
atexit.register(shutil.rmtree, TMP, ignore_errors=True)
for name in list(os.environ):
    if name.startswith(("KILN_", "SWE26_", "SREGYM_", "RUNPOD_")):
        del os.environ[name]
os.environ.update({
    "HOME": str(TMP / "home"),
    "KILN_STATE_DIR": str(TMP / "state"),
    "KILN_BENCH_DIR": str(TMP / "bench"),
    "KILN_SWE26_DIR": str(TMP / "bench" / "swe26"),
    "KILN_COLAB_PY": str(TMP / "no-colab-python"),
    "KILN_COLAB_BIN": str(TMP / "no-colab"),
    "SWE26_OUT_ROOT": str(TMP / "out" / "swe26"),
    "SWE26_VAL_OUT_ROOT": str(TMP / "out" / "val"),
    "SWE26_TRAIN_OUT_ROOT": str(TMP / "out" / "train"),
})
(TMP / "home").mkdir()
(TMP / "bench" / "swe26").mkdir(parents=True)

import runpod_gpu  # noqa: E402
import server  # noqa: E402

assert str(server.STATE_DIR).startswith(str(TMP))
runpod_gpu.API_BASE = "http://127.0.0.1:9/never"
server.BUNDLED_SWE26 = TMP / "no-bundle"


class Clock:
    """Stands in for the `time` module inside server.py. `sleep` moves it forward at once."""

    def __init__(self, stop_after_s: float | None = None):
        self.start = self.now = 1_800_000_000.0
        self.stop_after_s = stop_after_s

    def __getattr__(self, name):
        return getattr(time, name)

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds
        if self.stop_after_s is not None and self.minutes * 60 > self.stop_after_s:
            raise SystemExit  # leaves a watchdog's endless loop

    @property
    def minutes(self) -> float:
        return (self.now - self.start) / 60


def pod(**changes) -> dict:
    """One idle pod as `runpod_gpu._sanitize_pod` returns it."""
    return {"id": "podaaaa1111", "name": "test", "status": "RUNNING", "cost_per_hour": 2.69, "volume_gb": 140,
            "runtime": {"gpu_util": 0}, "ssh_direct": None, "stop_at": None, "created_at": None, **changes}


def account(*pods, balance: float | None = 50.0) -> dict:
    return {"ok": True, "error": None, "pods": [dict(p) for p in pods], "balance_usd": balance,
            "balance_error": None if balance is not None else "Balance check failed (HTTP 500)", "billing_mode": "PREPAID"}


FAILED_CHECK = {"ok": False, "error": "RunPod API error (HTTP 502)", "pods": [], "balance_usd": None, "billing_mode": None}
