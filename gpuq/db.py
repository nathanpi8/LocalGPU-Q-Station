"""Shared SQLite state for LocalGPU-Q-Station.

The database is the only shared state between the CLI (any number of
terminals) and the daemon (one process per queue). WAL mode lets readers and
one writer work at the same time; busy_timeout makes short write collisions
wait instead of failing.

Paths are read from the environment at call time:
    GPUQ_HOME       base folder (default: your home folder)
    GPUQ_DB         database file (default: <GPUQ_HOME>/.gpu_queue.db)
    GPUQ_CKPT_ROOT  job folders  (default: <GPUQ_HOME>/.gpu_checkpoints)
"""
from __future__ import annotations

import json
import os
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional

# Exit code a worker uses to say "I saved a checkpoint because I was asked to stop".
PREEMPT_EXIT_CODE = 75

# Job states.
SUBMITTING = "SUBMITTING"  # row exists, code snapshot still being copied; not launchable
PENDING = "PENDING"
RUNNING = "RUNNING"
PREEMPTED = "PREEMPTED"  # checkpointed and waiting to resume; launchable like PENDING
DONE = "DONE"
FAILED = "FAILED"
CANCELLED = "CANCELLED"
LAUNCHABLE = (PENDING, PREEMPTED)
FINAL = (DONE, FAILED, CANCELLED)


def home() -> Path:
    return Path(os.environ.get("GPUQ_HOME") or Path.home())


def db_path() -> Path:
    return Path(os.environ.get("GPUQ_DB") or home() / ".gpu_queue.db")


def ckpt_root() -> Path:
    return Path(os.environ.get("GPUQ_CKPT_ROOT") or home() / ".gpu_checkpoints")


def daemon_log_path() -> Path:
    return home() / ".gpu_queue_daemon.log"


def job_dir(job_id: int) -> Path:
    return ckpt_root() / f"job_{job_id}"


def log_path(job_id: int) -> Path:
    return job_dir(job_id) / f"job_{job_id}.log"


SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    name             TEXT,
    cmd              TEXT    NOT NULL,             -- JSON argument array
    cwd              TEXT    NOT NULL,
    env              TEXT    NOT NULL DEFAULT '{}', -- JSON dict of extra env vars
    est_vram_mb      INTEGER,                      -- NULL = needs the whole GPU
    peak_vram_mb     INTEGER NOT NULL DEFAULT 0,
    priority         INTEGER NOT NULL DEFAULT 1,
    preemptible      INTEGER NOT NULL DEFAULT 0,
    status           TEXT    NOT NULL DEFAULT 'PENDING',
    pid              INTEGER,
    pid_create_time  REAL,                         -- guards against PID reuse
    retries          INTEGER NOT NULL DEFAULT 0,
    max_retries      INTEGER NOT NULL DEFAULT 3,
    preempt_count    INTEGER NOT NULL DEFAULT 0,
    ckpt_dir         TEXT,
    exit_code        INTEGER,
    last_error       TEXT,
    cancel_requested INTEGER NOT NULL DEFAULT 0,
    submitted_at     REAL,
    started_at       REAL,
    finished_at      REAL
);
CREATE INDEX IF NOT EXISTS idx_jobs_sched ON jobs(status, priority DESC, id ASC);
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT
);
"""

# Columns added after the first schema. connect() adds any that are missing.
MIGRATIONS = {
    "not_before": "REAL",                          # earliest launch time (crash backoff)
    "oom_count": "INTEGER NOT NULL DEFAULT 0",     # OOM crashes that raised the budget
    "git_commit": "TEXT",
    "git_dirty": "INTEGER",
    "snapshot_dir": "TEXT",                        # frozen copy of the code, if --snapshot
}


def connect(path: Optional[Path] = None) -> sqlite3.Connection:
    """Open the queue database in autocommit mode, WAL on, schema up to date."""
    path = Path(path or db_path())
    path.parent.mkdir(parents=True, exist_ok=True)
    # check_same_thread=False: the daemon may run its loop in a worker thread (tests).
    # Each connection is still used by one thread at a time.
    conn = sqlite3.connect(str(path), timeout=5.0, isolation_level=None, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=5000")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.executescript(SCHEMA)
    have = {r["name"] for r in conn.execute("PRAGMA table_info(jobs)")}
    for col, decl in MIGRATIONS.items():
        if col not in have:
            try:
                conn.execute(f"ALTER TABLE jobs ADD COLUMN {col} {decl}")
            except sqlite3.OperationalError:
                pass  # another process added it at the same moment
    return conn


@contextmanager
def transaction(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """BEGIN IMMEDIATE ... COMMIT. Takes the write lock up front, so no deadlock."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    else:
        conn.execute("COMMIT")


def insert_job(
    conn: sqlite3.Connection,
    *,
    cmd: list,
    cwd: str,
    est_vram_mb: Optional[int],
    priority: int,
    preemptible: bool,
    max_retries: int,
    name: Optional[str] = None,
    env: Optional[dict] = None,
    status: str = PENDING,
) -> int:
    with transaction(conn):
        cur = conn.execute(
            """INSERT INTO jobs (name, cmd, cwd, env, est_vram_mb, priority, preemptible,
                                 max_retries, status, submitted_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (name, json.dumps(cmd), cwd, json.dumps(env or {}), est_vram_mb, priority,
             1 if preemptible else 0, max_retries, status, time.time()),
        )
        job_id = int(cur.lastrowid)
        conn.execute("UPDATE jobs SET ckpt_dir=? WHERE id=?", (str(job_dir(job_id)), job_id))
    return job_id


def meta_get(conn: sqlite3.Connection, key: str) -> Optional[str]:
    row = conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return row["value"] if row else None


def meta_set(conn: sqlite3.Connection, key: str, value) -> None:
    conn.execute(
        "INSERT INTO meta(key, value) VALUES(?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (key, None if value is None else str(value)),
    )


def process_matches(pid: Optional[int], create_time: Optional[float]):
    """Return a psutil.Process if `pid` is alive AND is the same process we started.

    Operating systems reuse PIDs (Windows very quickly), so pid_exists() alone
    can match a stranger. The create time tells them apart.
    """
    if not pid:
        return None
    import psutil

    try:
        proc = psutil.Process(int(pid))
        if create_time is not None and abs(proc.create_time() - float(create_time)) > 1.0:
            return None
        if proc.status() == psutil.STATUS_ZOMBIE:
            return None
        return proc
    except (psutil.NoSuchProcess, psutil.AccessDenied, ValueError):
        return None


def kill_tree(pid: int) -> None:
    """Hard-kill a process and all its children (DataLoader workers etc.)."""
    import psutil

    try:
        parent = psutil.Process(int(pid))
    except psutil.NoSuchProcess:
        return
    try:
        procs = parent.children(recursive=True) + [parent]
    except psutil.NoSuchProcess:
        procs = [parent]
    for p in procs:
        try:
            p.kill()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(procs, timeout=5)


def daemon_alive(conn: sqlite3.Connection, max_heartbeat_age: float = 10.0) -> bool:
    pid = meta_get(conn, "daemon_pid")
    ctime = meta_get(conn, "daemon_create_time")
    beat = meta_get(conn, "heartbeat")
    if not pid or not beat:
        return False
    if time.time() - float(beat) > max_heartbeat_age:
        return False
    return process_matches(int(pid), float(ctime) if ctime else None) is not None
