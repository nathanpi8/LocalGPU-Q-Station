"""Test helpers.

The daemon runs in a thread with FakeBackend instead of a real GPU backend, so
the scheduler can be tested on any machine, with or without a GPU, and while
the real GPU is busy. Test jobs are CPU-only scripts in tests/jobs and get
CUDA_VISIBLE_DEVICES="" so they can never touch a real GPU.
"""
from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

import pytest

from gpuq import cli, db
from gpuq.daemon import Daemon, parse_args

JOBS = Path(__file__).resolve().parent / "jobs"


class FakeBackend:
    vendor = "fake"

    def __init__(self, total_mb: int = 8192, util: int = 0, display=False) -> None:
        self.name = f"FakeGPU {total_mb} MB"
        self.total_mb = total_mb
        self.util = util
        self.display = display
        self.external_mb = 300  # desktop / other apps
        self.daemon = None

    def read(self):
        running = self.daemon.running if self.daemon else {}
        used = self.external_mb + sum(r.budget_mb for r in running.values())
        return max(0, self.total_mb - used), (self.util if running else 0)

    def process_mem(self):
        return {}

    def job_env(self):
        return {"CUDA_VISIBLE_DEVICES": ""}

    def display_active(self):
        return self.display

    def close(self):
        pass


class Runner:
    """A daemon on a FakeBackend, running in a background thread."""

    def __init__(self, *extra: str, util: int = 0, total_mb: int = 8192, display=False) -> None:
        args = parse_args(["--settle", "0.3", "--grace", "2", "--tick", "0.1", "--profile-interval", "0.5",
                           "--retry-backoff", "0", "--allow-sleep", "--buffer-mb", "512", *extra])
        self.backend = FakeBackend(total_mb, util, display)
        self.d = Daemon(args, backend=self.backend)
        self.backend.daemon = self.d
        self.t = threading.Thread(target=self.d.run, daemon=True)

    def start(self) -> "Runner":
        self.t.start()
        return self

    def ctrl_c(self) -> None:
        self.d.stop_count += 1

    def join(self, timeout: float = 60) -> None:
        self.t.join(timeout)
        assert not self.t.is_alive(), "daemon did not exit in time"

    def cleanup(self) -> None:
        for r in list(self.d.running.values()):
            db.kill_tree(r.pid)
        if self.t.is_alive():
            self.d.stop_count += 2
            self.t.join(15)


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("GPUQ_HOME", str(tmp_path / "gpuq_home"))
    monkeypatch.delenv("GPUQ_DB", raising=False)
    monkeypatch.delenv("GPUQ_CKPT_ROOT", raising=False)
    return tmp_path / "gpuq_home"


@pytest.fixture
def runners():
    made: list[Runner] = []

    def make(*extra, **kw) -> Runner:
        r = Runner(*extra, **kw)
        made.append(r)
        return r

    yield make
    for r in made:
        r.cleanup()


def submit(*args: str, cwd: Path = JOBS) -> int:
    """Run `gpuq <args>` in-process from `cwd`; return the new job id."""
    old = os.getcwd()
    os.chdir(cwd)
    try:
        assert cli.main(list(args)) == 0
    finally:
        os.chdir(old)
    return db.connect().execute("SELECT MAX(id) FROM jobs").fetchone()[0]


def job(jid: int):
    return db.connect().execute("SELECT * FROM jobs WHERE id=?", (jid,)).fetchone()


def log_text(jid: int) -> str:
    p = db.log_path(jid)
    return p.read_text(encoding="utf-8", errors="replace") if p.exists() else ""


def wait_until(pred, timeout: float = 30.0, what: str = "condition") -> None:
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return
        time.sleep(0.05)
    raise AssertionError(f"timed out waiting for {what}")


PY = sys.executable
