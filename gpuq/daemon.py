"""LocalGPU-Q-Station scheduler daemon for one GPU.

Start it in a terminal (nothing runs until you do):
    gpuq-daemon                         # or: python gpu_daemon.py
    gpuq-daemon --exit-when-empty       # overnight sweep, stop when the queue is empty

Loop (every --tick seconds):
    1. reap finished workers: DONE / PREEMPTED / OOM re-queue / retry with backoff / FAILED
    2. handle cancel requests and preempt timeouts
    3. profile peak VRAM per job (every --profile-interval seconds)
    4. dual-gate packer: launch at most one job, or preempt for a high-priority job

Ctrl+C once  = drain: no new launches, preemptible jobs checkpoint and re-queue,
               non-preemptible jobs finish normally, then exit.
Ctrl+C twice = force: kill everything still running, re-queue it, exit.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import psutil

from . import db
from .backends import BackendError, open_backend
from .power import KeepAwake

IS_WINDOWS = os.name == "nt"
# STATUS_CONTROL_C_EXIT on Windows; -SIGINT / 130 on POSIX.
CTRL_C_EXIT_CODES = {0xC000013A, -int(signal.SIGINT), 130}
# Out-of-memory markers in a job's log (PyTorch CUDA + ROCm, cuBLAS, cuDNN, raw CUDA).
OOM_RE = re.compile(
    r"(CUDA|HIP) out of memory|OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED|"
    r"CUDNN_STATUS_ALLOC_FAILED|cudaErrorMemoryAllocation|hipErrorOutOfMemory"
)
OOM_MAX_BUMPS = 3  # after this many OOM re-queues, the job gets the whole GPU

# Folder that holds the `gpuq` package. Jobs get it on PYTHONPATH so
# `import gpuq.worker` works in a plain clone. Skipped when gpuq is pip-installed
# (site-packages must not leak into a job that may use another interpreter).
_PKG_PARENT = Path(__file__).resolve().parent.parent
_INJECT_PYTHONPATH = not any(p in ("site-packages", "dist-packages") for p in _PKG_PARENT.parts)

log = logging.getLogger("gpuq")


def _no_retry_reason(max_retries: int) -> str:
    return "retries off (--max-retries 0)" if max_retries <= 0 else f"all {max_retries} retries used"


# ================================================================ process handles ===
class _WinProcHandle:
    """Keeps a Windows process handle open so we can read the exit code of a
    process we did not start (re-attached after a daemon restart)."""

    SYNCHRONIZE = 0x00100000
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    WAIT_TIMEOUT = 0x102

    def __init__(self, pid: int) -> None:
        import ctypes
        from ctypes import wintypes

        self._ct = ctypes
        self._k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self._k32.OpenProcess.restype = wintypes.HANDLE
        self._k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        self._k32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        self._k32.WaitForSingleObject.restype = wintypes.DWORD
        self._k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        self._k32.CloseHandle.argtypes = [wintypes.HANDLE]
        self._dword = wintypes.DWORD
        self.h = self._k32.OpenProcess(self.SYNCHRONIZE | self.PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not self.h:
            raise OSError(f"OpenProcess({pid}) failed: {ctypes.get_last_error()}")

    def poll(self) -> Optional[int]:
        if self._k32.WaitForSingleObject(self.h, 0) == self.WAIT_TIMEOUT:
            return None
        code = self._dword()
        self._k32.GetExitCodeProcess(self.h, self._ct.byref(code))
        return int(code.value)

    def close(self) -> None:
        if self.h:
            self._k32.CloseHandle(self.h)
            self.h = None


@dataclass
class Running:
    job_id: int
    pid: int
    priority: int
    preemptible: bool
    budget_mb: int
    exclusive: bool
    ckpt_dir: Path
    started: float
    popen: Optional[subprocess.Popen] = None  # set when this daemon started the job
    win_handle: Optional[_WinProcHandle] = None  # set when re-attached on Windows
    psproc: Optional[psutil.Process] = None  # set when re-attached elsewhere
    log_fh: Optional[object] = None
    log_offset: int = 0  # where this attempt starts in the log (for OOM scan)
    stop_reason: Optional[str] = None  # preempt | shutdown | cancel | killed
    stop_deadline: Optional[float] = None
    hard_killed: bool = False
    peak_mb: int = 0
    warned_over_budget: bool = False

    def poll(self) -> tuple[bool, Optional[int]]:
        """(exited, exit_code). exit_code is None if it cannot be known."""
        if self.popen is not None:
            code = self.popen.poll()
            return code is not None, code
        if self.win_handle is not None:
            code = self.win_handle.poll()
            return code is not None, code
        if self.psproc is not None:
            try:
                if self.psproc.is_running() and self.psproc.status() != psutil.STATUS_ZOMBIE:
                    return False, None
            except psutil.NoSuchProcess:
                pass
            return True, None
        return True, None

    def close(self) -> None:
        if self.log_fh is not None:
            try:
                self.log_fh.close()
            except Exception:
                pass
            self.log_fh = None
        if self.win_handle is not None:
            self.win_handle.close()
            self.win_handle = None


def _read_tail(path: Path, offset: int, max_bytes: int = 65536) -> str:
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            end = fh.tell()
            start = max(offset, end - max_bytes)
            fh.seek(start)
            return fh.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


# ================================================================ daemon ============
class Daemon:
    def __init__(self, args: argparse.Namespace, backend=None) -> None:
        self.args = args
        self.conn = db.connect()
        self.running: dict[int, Running] = {}
        self.stop_count = 0
        self.draining = False
        self.forced = False
        self.last_launch = 0.0
        self.last_profile = 0.0
        self.preempt_target: Optional[int] = None
        self.preempt_target_since = 0.0
        self._last_wait_msg = ""
        self._warned_no_util = False

        if backend is None:
            try:
                backend = open_backend(args.backend, args.gpu_index)
            except BackendError as e:
                sys.exit(f"gpuq-daemon: {e}")
        self.gpu = backend

        if args.buffer_mb is None:
            # A GPU that drives a monitor shares VRAM with the desktop, browser,
            # video calls...; those grow after our jobs start. Keep more back.
            display = self.gpu.display_active()
            self.buffer_mb = 1024 if (display or (display is None and IS_WINDOWS)) else 512
            self._buffer_why = ("display GPU" if display else
                                "unknown display state on Windows" if display is None and IS_WINDOWS
                                else "headless GPU")
        else:
            self.buffer_mb = args.buffer_mb
            self._buffer_why = "--buffer-mb"
        self.capacity_mb = self.gpu.total_mb - self.buffer_mb
        if self.capacity_mb <= 0:
            sys.exit(f"gpuq-daemon: buffer {self.buffer_mb} MB >= GPU memory {self.gpu.total_mb} MB")
        self.awake = KeepAwake(enabled=not args.allow_sleep)

    # ---- lifecycle -----------------------------------------------------------------
    def claim_singleton(self) -> None:
        if db.daemon_alive(self.conn, max_heartbeat_age=30.0):
            sys.exit(f"Another gpuq daemon is already running on this queue "
                     f"(pid {db.meta_get(self.conn, 'daemon_pid')}).")
        me = psutil.Process()
        with db.transaction(self.conn):
            db.meta_set(self.conn, "daemon_pid", me.pid)
            db.meta_set(self.conn, "daemon_create_time", me.create_time())
            db.meta_set(self.conn, "heartbeat", time.time())
            db.meta_set(self.conn, "gpu_name", self.gpu.name)
            db.meta_set(self.conn, "gpu_total_mb", self.gpu.total_mb)

    def release_singleton(self) -> None:
        with db.transaction(self.conn):
            db.meta_set(self.conn, "daemon_pid", None)
            db.meta_set(self.conn, "heartbeat", None)

    def on_signal(self, signum, frame) -> None:  # noqa: ARG002
        self.stop_count += 1

    # ---- A. startup healer ---------------------------------------------------------
    def heal(self) -> None:
        rows = self.conn.execute("SELECT * FROM jobs WHERE status='RUNNING'").fetchall()
        for row in rows:
            jid = row["id"]
            proc = db.process_matches(row["pid"], row["pid_create_time"])
            if proc is not None:
                self._reattach(row, proc)
                continue
            if row["retries"] < row["max_retries"]:
                retries = row["retries"] + 1
                # No backoff: the machine rebooted or crashed, the job did nothing wrong.
                self.conn.execute(
                    "UPDATE jobs SET status='PENDING', pid=NULL, retries=?, not_before=NULL, last_error=? WHERE id=?",
                    (retries, f"process lost (crash/reboot/terminal closed); retry {retries}/{row['max_retries']}", jid))
                log.info("heal: job %d process gone -> PENDING (retry %d/%d)", jid, retries, row["max_retries"])
            else:
                why = _no_retry_reason(row["max_retries"])
                self.conn.execute(
                    "UPDATE jobs SET status='FAILED', pid=NULL, finished_at=?, last_error=? WHERE id=?",
                    (time.time(), f"process lost; {why}", jid))
                log.info("heal: job %d process gone -> FAILED (%s)", jid, why)

    def _reattach(self, row, proc: psutil.Process) -> None:
        jid = row["id"]
        budget, exclusive = self.budget_for(row)
        r = Running(job_id=jid, pid=proc.pid, priority=row["priority"], preemptible=bool(row["preemptible"]),
                    budget_mb=budget, exclusive=exclusive, ckpt_dir=Path(row["ckpt_dir"]),
                    started=row["started_at"] or time.time(), peak_mb=row["peak_vram_mb"] or 0)
        try:
            r.log_offset = db.log_path(jid).stat().st_size
        except OSError:
            pass
        if IS_WINDOWS:
            try:
                r.win_handle = _WinProcHandle(proc.pid)
            except OSError:
                r.psproc = proc
        else:
            r.psproc = proc  # exit code of a non-child is not readable on POSIX
        self.running[jid] = r
        log.info("heal: job %d still alive (pid %d) -> re-attached. Stop requests use the flag file only.",
                 jid, proc.pid)

    # ---- helpers -------------------------------------------------------------------
    def budget_for(self, row) -> tuple[int, bool]:
        """(budget MB, exclusive). No estimate, or estimate >= capacity -> whole GPU."""
        est = row["est_vram_mb"]
        if est is None or est >= self.capacity_mb:
            return self.capacity_mb, True
        return int(est), False

    def _say_wait(self, msg: str) -> None:
        if msg != self._last_wait_msg:
            self._last_wait_msg = msg
            if msg:
                log.info("wait: %s", msg)

    # ---- launch --------------------------------------------------------------------
    def launch(self, row, budget: int, exclusive: bool) -> None:
        jid = row["id"]
        cur = self.conn.execute(
            "UPDATE jobs SET status='RUNNING', started_at=?, exit_code=NULL, pid=NULL "
            "WHERE id=? AND status IN ('PENDING','PREEMPTED') AND cancel_requested=0",
            (time.time(), jid))
        if cur.rowcount == 0:
            return  # cancelled meanwhile

        ckpt = Path(row["ckpt_dir"] or db.job_dir(jid))
        ckpt.mkdir(parents=True, exist_ok=True)
        (ckpt / "PREEMPT").unlink(missing_ok=True)

        cmd = json.loads(row["cmd"])
        env = os.environ.copy()
        env.update(self.gpu.job_env())
        env.update(json.loads(row["env"] or "{}"))  # the user's --env wins
        env.update({
            "JOB_ID": str(jid),
            "JOB_CKPT_DIR": str(ckpt),
            "JOB_PREEMPT_FLAG": str(ckpt / "PREEMPT"),
            "JOB_VRAM_MB": str(budget),
            "PYTHONUNBUFFERED": "1",
        })
        if _INJECT_PYTHONPATH:
            env["PYTHONPATH"] = str(_PKG_PARENT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        if exclusive:
            env.pop("JOB_VRAM_FRACTION", None)
        else:
            env["JOB_VRAM_FRACTION"] = f"{min(1.0, budget / self.gpu.total_mb):.4f}"

        log_fh = open(db.log_path(jid), "ab", buffering=0)
        attempt = (f"retry {row['retries']}/{row['max_retries']}, preempted {row['preempt_count']}x, "
                   f"oom {row['oom_count']}x")
        log_fh.write(f"\n===== gpuq launch {time.strftime('%Y-%m-%d %H:%M:%S')} job {jid} ({attempt}) "
                     f"budget {budget} MB{' (whole GPU)' if exclusive else ''} =====\n".encode())
        log_offset = log_fh.tell()

        kwargs = dict(cwd=row["cwd"], env=env, stdout=log_fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        if IS_WINDOWS:
            flags = subprocess.CREATE_NEW_PROCESS_GROUP
            if self.args.detach_jobs:
                flags |= subprocess.CREATE_NO_WINDOW  # own hidden console: survives closing this terminal
            kwargs["creationflags"] = flags
        else:
            kwargs["start_new_session"] = True  # terminal Ctrl+C does not reach the job
        try:
            popen = subprocess.Popen(cmd, **kwargs)
        except OSError as e:
            log_fh.write(f"gpuq: launch failed: {e}\n".encode())
            log_fh.close()
            self.conn.execute("UPDATE jobs SET status='FAILED', finished_at=?, last_error=? WHERE id=?",
                              (time.time(), f"launch failed: {e}", jid))
            log.error("job %d launch failed: %s", jid, e)
            return

        try:
            ctime = psutil.Process(popen.pid).create_time()
        except psutil.NoSuchProcess:
            ctime = None
        self.conn.execute("UPDATE jobs SET pid=?, pid_create_time=? WHERE id=?", (popen.pid, ctime, jid))
        self.running[jid] = Running(job_id=jid, pid=popen.pid, priority=row["priority"],
                                    preemptible=bool(row["preemptible"]), budget_mb=budget,
                                    exclusive=exclusive, ckpt_dir=ckpt, started=time.time(),
                                    popen=popen, log_fh=log_fh, log_offset=log_offset,
                                    peak_mb=row["peak_vram_mb"] or 0)
        self.last_launch = time.time()
        self._say_wait("")
        log.info("launch job %d pid %d  pri %d  budget %s MB%s  %s", jid, popen.pid, row["priority"], budget,
                 " (whole GPU)" if exclusive else "", " ".join(cmd))

    # ---- stop / kill -------------------------------------------------------------
    def request_stop(self, r: Running, reason: str) -> None:
        """Ask a worker to checkpoint and exit. Escalates to kill after --grace seconds."""
        r.stop_reason = reason
        r.stop_deadline = time.time() + self.args.grace
        try:
            (r.ckpt_dir / "PREEMPT").write_text(reason)
        except OSError:
            pass
        sent = "flag file"
        if r.popen is not None and not (IS_WINDOWS and self.args.detach_jobs):
            try:
                if IS_WINDOWS:
                    r.popen.send_signal(signal.CTRL_BREAK_EVENT)  # reaches the job's process group
                    sent = "CTRL_BREAK + flag file"
                else:
                    os.kill(r.pid, signal.SIGTERM)  # main process only; DataLoader workers untouched
                    sent = "SIGTERM + flag file"
            except (OSError, ProcessLookupError) as e:
                sent = f"flag file (signal failed: {e})"
        log.info("stop job %d (%s): %s, kill in %.0fs if still alive", r.job_id, reason, sent, self.args.grace)

    def hard_kill(self, r: Running, why: str) -> None:
        r.hard_killed = True
        log.warning("kill job %d (pid %d): %s", r.job_id, r.pid, why)
        db.kill_tree(r.pid)

    # ---- 1. reap -------------------------------------------------------------------
    def reap(self) -> None:
        for jid, r in list(self.running.items()):
            exited, code = r.poll()
            if exited:
                self.finalize(r, code)
                del self.running[jid]

    def _oom_new_budget(self, row, peak_mb: int) -> Optional[int]:
        """Budget for the next try after an OOM, or None for the whole GPU."""
        if row["oom_count"] + 1 >= OOM_MAX_BUMPS:
            return None
        est = row["est_vram_mb"]
        new = max(est * 1.3, peak_mb * 1.15)
        new = int(math.ceil(new / 64.0) * 64)
        return None if new >= self.capacity_mb else new

    def finalize(self, r: Running, code: Optional[int]) -> None:
        r.close()
        row = self.conn.execute("SELECT * FROM jobs WHERE id=?", (r.job_id,)).fetchone()
        now = time.time()
        reason = r.stop_reason
        if reason is None and self.draining and code in CTRL_C_EXIT_CODES:
            reason = "killed"  # job died from the console Ctrl+C itself; not a crash

        status, err = None, None
        retries, preempts, ooms = row["retries"], row["preempt_count"], row["oom_count"]
        est, not_before = row["est_vram_mb"], None

        if reason == "cancel" or row["cancel_requested"]:
            status, err = db.CANCELLED, "cancelled by user"
        elif reason in ("preempt", "shutdown"):
            # Exit 0 or 75 after a stop request means "checkpointed". A timeout kill also
            # re-queues: the job resumes from its last good (atomic) checkpoint.
            status = db.PREEMPTED
            preempts += 1 if reason == "preempt" else 0
            err = (f"{reason}: killed before it exited; resumes from last checkpoint" if r.hard_killed
                   else f"{reason}: checkpointed (exit {code})")
        elif reason == "killed":
            status, err = db.PENDING, "killed during daemon shutdown; resumes from last checkpoint"
        elif code == 0:
            status = db.DONE
        elif code == db.PREEMPT_EXIT_CODE:
            status, err = db.PREEMPTED, "worker exited with preempt code 75"
        elif not r.exclusive and OOM_RE.search(_read_tail(db.log_path(r.job_id), r.log_offset)):
            # Out of memory with a budget below the whole GPU: give it more, no retry used.
            ooms += 1
            est = self._oom_new_budget(row, r.peak_mb)
            status = db.PENDING
            err = (f"out of memory at {r.budget_mb} MB; re-queued with "
                   f"{str(est) + ' MB' if est is not None else 'the whole GPU'}")
        else:
            what = f"exit code {code}" if code is not None else "exit code unknown (re-attached process)"
            if retries < row["max_retries"]:
                retries += 1  # `retries` counts retries granted, so it never exceeds max_retries
                status = db.PENDING
                delay = self.args.retry_backoff * (4 ** (retries - 1)) if self.args.retry_backoff > 0 else 0
                not_before = now + delay if delay else None
                err = f"{what}; retry {retries}/{row['max_retries']}" + (f" in {delay:.0f}s" if delay else "")
            else:
                status, err = db.FAILED, f"{what}; {_no_retry_reason(row['max_retries'])}"

        final = status in db.FINAL
        self.conn.execute(
            "UPDATE jobs SET status=?, pid=NULL, exit_code=?, last_error=?, retries=?, preempt_count=?, "
            "oom_count=?, est_vram_mb=?, not_before=?, peak_vram_mb=MAX(peak_vram_mb, ?), finished_at=? "
            "WHERE id=?",
            (status, code, err, retries, preempts, ooms, est, not_before, r.peak_mb,
             now if final else None, r.job_id))
        log.info("exit job %d code %s -> %s%s  (peak %s MB, %0.0fs)", r.job_id, code, status,
                 f" [{err}]" if err else "", r.peak_mb or "?", now - r.started)

    # ---- 2. cancel + timeouts ------------------------------------------------------
    def handle_cancels_and_timeouts(self) -> None:
        if self.running:
            ids = [row["id"] for row in self.conn.execute(
                "SELECT id FROM jobs WHERE cancel_requested=1 AND status='RUNNING'")]
            for jid in ids:
                r = self.running.get(jid)
                if r is not None and r.stop_reason != "cancel":
                    r.stop_reason = "cancel"
                    self.hard_kill(r, "cancel requested")
        now = time.time()
        for r in self.running.values():
            if r.stop_deadline and now > r.stop_deadline and not r.hard_killed:
                self.hard_kill(r, f"did not exit within {self.args.grace:.0f}s of stop request")

    # ---- D. telemetry --------------------------------------------------------------
    def profile(self) -> None:
        if not self.running:
            return
        try:
            gpu_map = self.gpu.process_mem()
        except Exception:
            gpu_map = {}
        for r in self.running.values():
            cur = 0
            if gpu_map:
                pids = {r.pid}
                try:
                    pids |= {c.pid for c in psutil.Process(r.pid).children(recursive=True)}
                except psutil.NoSuchProcess:
                    pass
                cur = sum(gpu_map.get(p, 0) for p in pids)
            try:
                cur = max(cur, int((r.ckpt_dir / "vram_peak_mb.txt").read_text().strip() or 0))
            except (OSError, ValueError):
                pass
            if cur > r.peak_mb:
                r.peak_mb = cur
                self.conn.execute("UPDATE jobs SET peak_vram_mb=MAX(peak_vram_mb, ?) WHERE id=?", (cur, r.job_id))
            if not r.exclusive and r.peak_mb > r.budget_mb and not r.warned_over_budget:
                r.warned_over_budget = True
                log.warning("job %d peak %d MB is over its budget %d MB; raise --vram next time",
                            r.job_id, r.peak_mb, r.budget_mb)

    # ---- B. dual-gate packer + C. preemption ---------------------------------------
    def schedule(self, free_mb: int, util: Optional[int]) -> None:
        now = time.time()
        if self.draining:
            return
        if now - self.last_launch < self.args.settle:
            return  # let the last launch allocate its GPU context before measuring again

        pending = self.conn.execute(
            "SELECT * FROM jobs WHERE status IN ('PENDING','PREEMPTED') AND cancel_requested=0 "
            "AND (not_before IS NULL OR not_before <= ?) ORDER BY priority DESC, id ASC", (now,)).fetchall()
        if not pending:
            self.preempt_target = None
            self._say_wait("")
            return

        # While we free VRAM for a high-priority job, only that job may use it.
        if self.preempt_target is not None:
            target = [p for p in pending if p["id"] == self.preempt_target]
            stopping = any(r.stop_reason == "preempt" for r in self.running.values())
            expired = not stopping and now - self.preempt_target_since > max(60.0, self.args.grace * 2)
            if not target or expired:
                self.preempt_target = None
            else:
                pending = target

        ledger = sum(r.budget_mb for r in self.running.values())
        n_run = len(self.running)
        avail = min(self.capacity_mb - ledger, free_mb)
        if util is None and not self._warned_no_util:
            self._warned_no_util = True
            log.warning("this GPU does not report utilization; the compute gate is off")
        compute_blocked = n_run >= 1 and util is not None and util >= self.args.sm_threshold

        if not compute_blocked:
            for row in pending:
                budget, exclusive = self.budget_for(row)
                fits = (n_run == 0) if exclusive else (budget <= avail)
                if fits:
                    if self.preempt_target == row["id"]:
                        self.preempt_target = None
                    self.launch(row, budget, exclusive)
                    return

        top = pending[0]
        top_budget, top_excl = self.budget_for(top)
        if compute_blocked:
            why = f"GPU util {util}% >= {self.args.sm_threshold}% with {n_run} job(s) running"
        else:
            need = "whole GPU (needs 0 running)" if top_excl else f"{top_budget} MB"
            why = f"job {top['id']} needs {need}, available {avail} MB (free {free_mb}, ledger {ledger})"
        self._say_wait(why)
        self.try_preempt(top, top_budget, top_excl, compute_blocked, ledger, free_mb)

    def try_preempt(self, top, budget: int, exclusive: bool, compute_blocked: bool,
                    ledger: int, free_mb: int) -> None:
        if self.args.no_preempt or top["priority"] < self.args.preempt_min_priority:
            return
        if any(r.stop_reason for r in self.running.values()):
            return  # one preemption at a time; wait for it to finish
        pool = [r for r in self.running.values()
                if r.preemptible and r.priority < top["priority"] and not r.stop_reason]
        # Lowest priority first; among equals, the newest (least work lost).
        pool.sort(key=lambda r: (r.priority, -r.started))
        if not pool:
            return

        if exclusive or compute_blocked:
            if len(pool) != len(self.running):
                return  # a non-preemptible or higher-priority job would still be running
            chosen = pool
        else:
            chosen, freed = [], 0
            for v in pool:
                chosen.append(v)
                freed += v.budget_mb
                if min(self.capacity_mb - (ledger - freed), free_mb + freed) >= budget:
                    break
            else:
                return  # even stopping every candidate would not make room

        log.info("preempt: job %d (pri %d) needs room; stopping %s", top["id"], top["priority"],
                 ", ".join(f"job {v.job_id} (pri {v.priority})" for v in chosen))
        for v in chosen:
            self.request_stop(v, "preempt")
        self.preempt_target = top["id"]
        self.preempt_target_since = time.time()

    # ---- E. shutdown ---------------------------------------------------------------
    def begin_drain(self) -> None:
        self.draining = True
        log.info("Ctrl+C: draining. No new launches. Press Ctrl+C again to force-kill.")
        for r in self.running.values():
            if r.stop_reason:
                continue
            if r.preemptible:
                self.request_stop(r, "shutdown")
            else:
                log.info("drain: job %d is not preemptible; waiting for it to finish", r.job_id)

    def force_stop(self) -> None:
        self.forced = True
        log.warning("Ctrl+C again: force-killing %d job(s)", len(self.running))
        for r in self.running.values():
            if not r.hard_killed:
                if r.stop_reason is None:
                    r.stop_reason = "killed"
                self.hard_kill(r, "force stop")

    # ---- main loop -----------------------------------------------------------------
    def run(self) -> int:
        self.claim_singleton()
        if threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGINT, self.on_signal)
            if IS_WINDOWS and hasattr(signal, "SIGBREAK"):
                signal.signal(signal.SIGBREAK, self.on_signal)
            else:
                signal.signal(signal.SIGTERM, self.on_signal)

        log.info("LocalGPU-Q-Station daemon on %s [%s]: %d MB total, %d MB schedulable "
                 "(buffer %d MB: %s), util gate %d%%, settle %.0fs, preempt pri >= %d%s",
                 self.gpu.name, getattr(self.gpu, "vendor", "?"), self.gpu.total_mb, self.capacity_mb,
                 self.buffer_mb, self._buffer_why, self.args.sm_threshold, self.args.settle,
                 self.args.preempt_min_priority, " (preemption OFF)" if self.args.no_preempt else "")
        log.info("queue %s | job folders %s", db.db_path(), db.ckpt_root())
        self.heal()

        try:
            while True:
                if self.stop_count >= 1 and not self.draining:
                    self.begin_drain()
                if self.stop_count >= 2 and not self.forced:
                    self.force_stop()

                self.reap()
                self.handle_cancels_and_timeouts()
                now = time.time()
                if now - self.last_profile >= self.args.profile_interval:
                    self.last_profile = now
                    self.profile()
                free_mb, util = self.gpu.read()
                self.schedule(free_mb, util)
                self.awake.set(bool(self.running))
                with db.transaction(self.conn):
                    db.meta_set(self.conn, "heartbeat", time.time())
                    db.meta_set(self.conn, "gpu_free_mb", free_mb)
                    db.meta_set(self.conn, "gpu_util", util)

                if self.draining and not self.running:
                    log.info("drain complete")
                    break
                if self.args.exit_when_empty and not self.running:
                    left = self.conn.execute(
                        "SELECT COUNT(*) FROM jobs WHERE status IN ('PENDING','PREEMPTED','RUNNING','SUBMITTING')"
                    ).fetchone()[0]
                    if left == 0:
                        log.info("--exit-when-empty: queue is empty, exiting")
                        break
                time.sleep(self.args.tick)
        finally:
            self.awake.close()
            self.release_singleton()
            self.gpu.close()
        return 0


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="gpuq-daemon", description="LocalGPU-Q-Station scheduler daemon (one GPU).")
    p.add_argument("--backend", default="auto", choices=["auto", "nvidia", "amd"],
                   help="GPU vendor API (default auto: NVIDIA, then AMD)")
    p.add_argument("--gpu-index", type=int, default=0, help="GPU to schedule (default 0)")
    p.add_argument("--buffer-mb", type=int, default=None,
                   help="VRAM never given to jobs (default: 1024 if the GPU drives a display, else 512)")
    p.add_argument("--sm-threshold", type=int, default=60,
                   help="Block new launches while GPU util >= this %% and a job runs (default 60)")
    p.add_argument("--settle", type=float, default=15.0,
                   help="Seconds between launches, so readings include the new job (default 15)")
    p.add_argument("--grace", type=float, default=15.0,
                   help="Seconds a worker gets to checkpoint before it is killed (default 15)")
    p.add_argument("--preempt-min-priority", type=int, default=5,
                   help="Only jobs with priority >= this can preempt others (default 5)")
    p.add_argument("--no-preempt", action="store_true", help="Never preempt")
    p.add_argument("--retry-backoff", type=float, default=30.0,
                   help="Seconds before the 1st crash retry; x4 each next retry. 0 = retry at once (default 30)")
    p.add_argument("--allow-sleep", action="store_true",
                   help="Do not keep the computer awake while jobs run")
    p.add_argument("--exit-when-empty", action="store_true", help="Exit when nothing is pending or running")
    p.add_argument("--detach-jobs", action="store_true",
                   help="Windows: give jobs their own hidden console so closing this terminal does not "
                        "kill them. Stop requests then use the flag file only.")
    p.add_argument("--tick", type=float, default=1.0, help="Loop period in seconds (default 1.0)")
    p.add_argument("--profile-interval", type=float, default=2.0, help="VRAM profiling period (default 2.0)")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    db.home().mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout),
                  logging.FileHandler(db.daemon_log_path(), encoding="utf-8")],
    )
    return Daemon(args).run()


if __name__ == "__main__":
    sys.exit(main())
