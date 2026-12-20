"""Scheduler behaviour on a FakeBackend with CPU-only jobs."""
import os
import subprocess
import time

import psutil

from conftest import JOBS, PY, job, log_text, submit, wait_until
from gpuq import db


def running(jid):
    return job(jid)["status"] == "RUNNING"


def test_compute_gate_preempts_low_priority_and_resumes(home, runners):
    a = submit("dummy.py", "--vram", "3000", "--preemptible", "--", "4", "0")
    r = runners("--exit-when-empty", util=80).start()
    wait_until(lambda: running(a), what="A running")
    time.sleep(0.8)
    c = submit("dummy.py", "--vram", "1000", "--priority", "10", "--", "1", "0")
    r.join()
    assert job(c)["status"] == "DONE"
    assert job(a)["status"] == "DONE" and job(a)["preempt_count"] == 1
    assert job(c)["finished_at"] < job(a)["finished_at"]
    assert "preempted at t=" in log_text(a)
    resumed = [l for l in log_text(a).splitlines() if l.startswith("start t=")][-1]
    assert float(resumed.split("t=")[1].split()[0]) > 0  # resumed from the checkpoint
    assert "cuda_visible=''" in log_text(a)  # test jobs never see a real GPU


def test_memory_gate_and_kill_after_grace(home, runners):
    e = submit("stubborn.py", "--vram", "3000", "--preemptible")
    f = submit("dummy.py", "--vram", "3000", "--", "4", "0")
    g = submit("dummy.py", "--vram", "3000", "--", "0.5", "0")
    r = runners("--exit-when-empty").start()
    wait_until(lambda: running(e) and running(f), what="E and F running")
    time.sleep(0.8)
    assert job(g)["status"] == "PENDING"  # 6000 used of 7680: no room for 3000 more
    h = submit("dummy.py", "--vram", "3000", "--priority", "10", "--", "0.5", "0")
    wait_until(lambda: job(h)["status"] == "DONE", what="H done")
    assert job(e)["preempt_count"] == 1
    assert "killed before it exited" in (job(e)["last_error"] or "") or job(e)["status"] == "RUNNING"
    wait_until(lambda: running(e), what="E relaunched")
    from gpuq import cli
    cli.main(["cancel", str(e)])
    r.join()
    assert job(e)["status"] == "CANCELLED"
    assert job(f)["status"] == "DONE" and job(g)["status"] == "DONE"


def test_exclusive_job_runs_alone(home, runners):
    x = submit("dummy.py", "--", "1.5", "0")  # no --vram, no history -> whole GPU
    y = submit("dummy.py", "--vram", "500", "--", "0.2", "0")
    r = runners("--exit-when-empty").start()
    wait_until(lambda: running(x), what="X running")
    time.sleep(0.8)
    assert job(y)["status"] == "PENDING"
    r.join()
    assert job(x)["finished_at"] <= job(y)["started_at"]


def test_crash_retry_with_backoff(home, runners):
    j = submit("dummy.py", "--vram", "100", "--max-retries", "2", "--", "0.1", "1")
    t0 = time.time()
    r = runners("--exit-when-empty", "--retry-backoff", "1").start()
    wait_until(lambda: job(j)["retries"] == 1, what="first crash")
    assert job(j)["not_before"] > time.time() - 0.5
    r.join()
    row = job(j)
    assert row["status"] == "FAILED" and row["retries"] == 2  # retries granted, never above max
    assert "all 2 retries used" in row["last_error"]
    assert time.time() - t0 >= 5  # waited 1 s, then 4 s


def test_no_retries_fails_at_once(home, runners):
    j = submit("dummy.py", "--vram", "100", "--max-retries", "0", "--", "0.1", "1")
    r = runners("--exit-when-empty").start()
    r.join()
    row = job(j)
    assert row["status"] == "FAILED" and row["retries"] == 0 and row["exit_code"] == 1
    assert "retries off" in row["last_error"]


def test_oom_requeues_with_bigger_budget(home, runners):
    j = submit("dummy.py", "--vram", "1000", "--", "0.1", "0", "--oom-below", "1500")
    r = runners("--exit-when-empty").start()
    r.join()
    row = job(j)
    assert row["status"] == "DONE"
    assert row["retries"] == 0 and row["oom_count"] == 2
    assert row["est_vram_mb"] == 1792  # 1000 -> 1344 -> 1792


def test_oom_third_time_gets_whole_gpu(home, runners):
    j = submit("dummy.py", "--vram", "200", "--", "0.1", "0", "--oom-below", "7000")
    r = runners("--exit-when-empty").start()
    r.join()
    row = job(j)
    assert row["status"] == "DONE" and row["oom_count"] == 3 and row["est_vram_mb"] is None


def test_ctrl_c_drain(home, runners):
    p = submit("dummy.py", "--vram", "2000", "--preemptible", "--", "30", "0")
    n = submit("dummy.py", "--vram", "2000", "--", "2", "0")
    r = runners().start()
    wait_until(lambda: running(p) and running(n), what="both running")
    r.ctrl_c()
    r.join()
    assert job(p)["status"] == "PREEMPTED"
    assert job(n)["status"] == "DONE"


def test_double_ctrl_c_force(home, runners):
    j = submit("dummy.py", "--vram", "2000", "--", "60", "0")
    r = runners().start()
    wait_until(lambda: running(j), what="running")
    r.ctrl_c()
    time.sleep(0.5)
    r.ctrl_c()
    r.join()
    row = job(j)
    assert row["status"] == "PENDING" and row["retries"] == 0
    assert "killed during daemon shutdown" in row["last_error"]


def test_healer_reattaches_live_process_and_requeues_lost_one(home, runners):
    conn = db.connect()
    live = db.insert_job(conn, cmd=[PY, "dummy.py", "1.5", "3"], cwd=str(JOBS), est_vram_mb=500,
                         priority=1, preemptible=False, max_retries=3)
    ghost = db.insert_job(conn, cmd=[PY, "dummy.py", "0.1", "0"], cwd=str(JOBS), est_vram_mb=500,
                          priority=1, preemptible=False, max_retries=3)
    env = dict(os.environ, JOB_ID=str(live), JOB_CKPT_DIR=str(db.job_dir(live)),
               PYTHONPATH=str(JOBS.parent.parent), CUDA_VISIBLE_DEVICES="")
    proc = subprocess.Popen([PY, "dummy.py", "1.5", "3"], cwd=str(JOBS), env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ctime = psutil.Process(proc.pid).create_time()
    conn.execute("UPDATE jobs SET status='RUNNING', pid=?, pid_create_time=? WHERE id=?", (proc.pid, ctime, live))
    conn.execute("UPDATE jobs SET status='RUNNING', pid=999999, pid_create_time=1.0 WHERE id=?", (ghost,))

    # Long backoff: the crashed job must not relaunch (and clear exit_code) before we look.
    r = runners("--no-preempt", "--retry-backoff", "60").start()
    wait_until(lambda: job(live)["retries"] == 1, what="re-attached job exit recorded")
    proc.wait(5)
    if os.name == "nt":
        assert job(live)["exit_code"] == 3  # real exit code of a process we did not start
    assert "process lost" in (job(ghost)["last_error"] or "") or job(ghost)["status"] == "DONE"
    wait_until(lambda: job(ghost)["status"] == "DONE", what="ghost re-run")
    r.ctrl_c()
    r.ctrl_c()
    r.join()


def test_only_one_daemon_per_queue(home, runners):
    import pytest
    first = runners().start()
    wait_until(lambda: db.daemon_alive(db.connect()), what="first daemon up")
    second = runners()
    with pytest.raises(SystemExit):
        second.d.claim_singleton()
    first.ctrl_c()
    first.join()


def test_buffer_follows_display(home, runners):
    assert runners(display=True).d.buffer_mb == 512  # tests pass --buffer-mb 512 explicitly
    from gpuq.daemon import Daemon, parse_args
    from conftest import FakeBackend
    args = parse_args(["--allow-sleep"])
    assert Daemon(args, backend=FakeBackend(display=True)).buffer_mb == 1024
    assert Daemon(args, backend=FakeBackend(display=False)).buffer_mb == 512
