"""LocalGPU-Q-Station command line. Never touches the GPU.

Submit:
    gpuq train.py --vram 3000 --priority 1 --preemptible -- --lr 1e-4
    gpuq probe.py --vram 1500 --priority 10 --name probe-l12
    gpuq train.py --snapshot              # freeze the code now; later edits do not affect the job
    gpuq train.py                         # no --vram: reuse past peak, else whole GPU

Manage:
    gpuq status [-a] [ID]
    gpuq cancel ID [ID ...]
    gpuq requeue ID [ID ...]
    gpuq logs ID [-f] [-n 50]

(`python submit.py ...` from a clone is the same as `gpuq ...`.)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

from . import db

SUBCOMMANDS = ("status", "cancel", "requeue", "logs")

# --snapshot copies these files. Data, checkpoints and environments are skipped.
SNAPSHOT_SUFFIXES = {".py", ".pyx", ".yaml", ".yml", ".json", ".toml", ".cfg", ".ini",
                     ".txt", ".sh", ".ps1", ".bat", ".jinja", ".j2"}
SNAPSHOT_SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "env", ".env", "node_modules",
                      "wandb", "mlruns", "outputs", "checkpoints", "data", "datasets",
                      ".mypy_cache", ".pytest_cache", ".ipynb_checkpoints", "build", "dist"}
SNAPSHOT_MAX_FILE = 2 * 1024 * 1024
SNAPSHOT_MAX_TOTAL = 100 * 1024 * 1024
SNAPSHOT_MAX_FILES = 5000


# ---------------------------------------------------------------- git + snapshot --
def _git(args: list[str], cwd: Path) -> Optional[str]:
    if not shutil.which("git"):
        return None
    try:
        out = subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout if out.returncode == 0 else None


def git_info(path: Path) -> Optional[dict]:
    top = _git(["rev-parse", "--show-toplevel"], path)
    if not top:
        return None
    root = Path(top.strip())
    commit = (_git(["rev-parse", "HEAD"], root) or "").strip() or None
    dirty = bool((_git(["status", "--porcelain"], root) or "").strip())
    return {"root": root, "commit": commit, "dirty": dirty}


def _code_files(root: Path, in_git: bool) -> list[Path]:
    rels: list[str] = []
    listed = _git(["ls-files", "-co", "--exclude-standard"], root) if in_git else None
    if listed is not None:
        rels = [l for l in listed.splitlines() if l]
    else:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in SNAPSHOT_SKIP_DIRS and not d.startswith(".")]
            for f in filenames:
                rels.append(os.path.relpath(os.path.join(dirpath, f), root))
    out = []
    for rel in rels:
        p = Path(rel)
        if p.suffix.lower() not in SNAPSHOT_SUFFIXES:
            continue
        if any(part in SNAPSHOT_SKIP_DIRS for part in p.parts[:-1]):
            continue
        full = root / p
        if full.is_file() and full.stat().st_size <= SNAPSHOT_MAX_FILE:
            out.append(p)
    return out


def make_snapshot(script: Path, cwd: Path, dest: Path, git: Optional[dict]) -> Path:
    """Copy the code around `script` into `dest`. Return the script path inside it.

    Root: the git repo if there is one, else the script's folder.
    """
    root = git["root"] if git else script.parent
    try:
        rel_script = script.relative_to(root)
    except ValueError:
        raise SystemExit(f"--snapshot: {script} is not inside {root}")
    files = _code_files(root, git is not None)
    total = sum((root / f).stat().st_size for f in files)
    if len(files) > SNAPSHOT_MAX_FILES or total > SNAPSHOT_MAX_TOTAL:
        raise SystemExit(f"--snapshot: {len(files)} files / {total // (1024 * 1024)} MB under {root} is too "
                         f"much. Run from a smaller folder or a git repo with a .gitignore.")
    if rel_script not in files:
        files.append(rel_script)
    for rel in files:
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / rel, target)
    return dest / rel_script


# ---------------------------------------------------------------- submit ----------
def resolve_command(name: str, cwd: Path) -> tuple[str, str]:
    """Absolute path of a non-.py command, plus a note for the user ('' if none).

    The daemon starts jobs later, from its own folder and environment. On Windows,
    a bare name is resolved there with the CreateProcess search order (System32
    before PATH), and a relative path from the daemon's folder, not the job's.
    Resolving now, in the submitter's shell, runs what the user would run.
    """
    p = Path(name)
    if p.is_absolute():
        return name, ("" if p.exists() else f"{name} does not exist (yet)")
    if "/" in name or os.sep in name:  # relative path such as ./run.sh or scripts/run.sh: from --cwd
        full = (cwd / p).resolve()
        return (str(full), "") if full.exists() else (name, f"{name} not found in {cwd}")
    found = shutil.which(name)
    if not found:
        return name, f"{name} not found on PATH; the daemon will look for it when the job starts"
    note = ""
    if os.name == "nt" and Path(found).stem.lower() == "bash" and "system32" in found.lower():
        note = (f"bash resolves to {found} (WSL). For Git Bash pass its full path, e.g. "
                f'"C:\\Program Files\\Git\\bin\\bash.exe"')
    return found, note


def auto_vram(conn, cmd: list[str]) -> Optional[int]:
    """Estimate from the newest finished run of the same command (peak * 1.15)."""
    rows = conn.execute(
        "SELECT cmd, peak_vram_mb FROM jobs WHERE status='DONE' AND peak_vram_mb > 0 "
        "ORDER BY id DESC LIMIT 200"
    ).fetchall()

    def key(c):  # interpreter + script name, ignoring snapshot paths
        return [Path(x).name for x in c[:2]]

    exact = [r for r in rows if json.loads(r["cmd"])[2:] == cmd[2:] and key(json.loads(r["cmd"])) == key(cmd)]
    same_script = [r for r in rows if key(json.loads(r["cmd"])) == key(cmd)]
    pick = (exact or same_script or [None])[0]
    if pick is None:
        return None
    return int(math.ceil(pick["peak_vram_mb"] * 1.15 / 64.0) * 64)


def cmd_submit(argv: list[str]) -> int:
    if "--" in argv:
        i = argv.index("--")
        ours, passthrough = argv[:i], argv[i + 1:]
    else:
        ours, passthrough = argv, []

    p = argparse.ArgumentParser(
        prog="gpuq",
        description="Queue a GPU job. Options after `--` go to your script.",
        epilog="Subcommands: status, cancel, requeue, logs  (gpuq status -h)",
    )
    p.add_argument("script", help="Python script (.py) or executable to run")
    p.add_argument("--vram", type=int, default=None, metavar="MB",
                   help="VRAM budget in MB, incl. ~400 MB CUDA context. Omit: reuse past peak, else whole GPU")
    p.add_argument("--priority", type=int, default=1, help="Higher runs first (default 1)")
    p.add_argument("--preemptible", action="store_true",
                   help="Job can checkpoint and pause on request (uses gpuq.worker)")
    p.add_argument("--max-retries", type=int, default=3, help="Crash retries (default 3)")
    p.add_argument("--name", default=None, help="Label shown in status")
    p.add_argument("--python", default=None, metavar="EXE",
                   help="Interpreter for .py scripts (default: the one running gpuq)")
    p.add_argument("--snapshot", action="store_true",
                   help="Copy the code now and run the copy, so later edits do not change this job")
    p.add_argument("--args", default=None, dest="args_str",
                   help='Script arguments as one string, e.g. --args "--lr 1e-4 --bs 32"')
    p.add_argument("--env", action="append", default=[], metavar="KEY=VAL",
                   help="Extra environment variable for the job (repeatable)")
    p.add_argument("--cwd", default=None, help="Working directory (default: current)")
    args, unknown = p.parse_known_args(ours)

    script_args = list(unknown)
    if args.args_str:
        script_args += shlex.split(args.args_str, posix=(os.name != "nt"))
    script_args += passthrough

    env = {}
    for kv in args.env:
        if "=" not in kv:
            p.error(f"--env needs KEY=VAL, got {kv!r}")
        k, v = kv.split("=", 1)
        env[k] = v

    cwd = Path(args.cwd or os.getcwd()).resolve()
    is_py = args.script.lower().endswith(".py")
    script_path = (cwd / args.script).resolve()
    if is_py and not script_path.exists():
        print(f"warning: {args.script} not found in {cwd}", file=sys.stderr)
    if args.snapshot and not (is_py and script_path.exists()):
        p.error("--snapshot needs an existing .py script")

    python = args.python or sys.executable
    exe_note = ""
    if is_py:
        cmd = [python, args.script, *script_args]
    else:
        exe, exe_note = resolve_command(args.script, cwd)
        cmd = [exe, *script_args]
    conn = db.connect()

    vram = args.vram
    vram_note = ""
    if vram is None:
        vram = auto_vram(conn, cmd)
        vram_note = (" (auto: past peak x1.15)" if vram is not None
                     else " (no --vram and no history: job takes the whole GPU)")

    git = git_info(script_path.parent if is_py else cwd)
    job_id = db.insert_job(
        conn, cmd=cmd, cwd=str(cwd), est_vram_mb=vram, priority=args.priority,
        preemptible=args.preemptible, max_retries=args.max_retries, name=args.name, env=env,
        status=db.SUBMITTING if args.snapshot else db.PENDING,
    )
    jdir = db.job_dir(job_id)
    snap_dir = None
    try:
        if git:
            conn.execute("UPDATE jobs SET git_commit=?, git_dirty=? WHERE id=?",
                         (git["commit"], int(git["dirty"]), job_id))
            if git["dirty"]:
                diff = _git(["diff", "HEAD"], git["root"])
                if diff:
                    jdir.mkdir(parents=True, exist_ok=True)
                    (jdir / "git.diff").write_text(diff, encoding="utf-8")
        if args.snapshot:
            snap_dir = jdir / "snapshot"
            new_script = make_snapshot(script_path, cwd, snap_dir, git)
            cmd[1] = str(new_script)
            conn.execute("UPDATE jobs SET cmd=?, snapshot_dir=?, status='PENDING' WHERE id=?",
                         (json.dumps(cmd), str(snap_dir), job_id))
    except BaseException:
        conn.execute("UPDATE jobs SET status='FAILED', last_error='submit failed', finished_at=? WHERE id=?",
                     (time.time(), job_id))
        raise

    print(f"Queued job {job_id}")
    print(f"  cmd       : {' '.join(cmd)}")
    print(f"  cwd       : {cwd}")
    print(f"  vram      : {str(vram) + ' MB' if vram is not None else 'whole GPU'}{vram_note}")
    print(f"  priority  : {args.priority}   preemptible: {'yes' if args.preemptible else 'no'}")
    if git:
        print(f"  git       : {(git['commit'] or 'no commits')[:10]}{' + uncommitted changes (saved git.diff)' if git['dirty'] else ''}")
    if snap_dir:
        print(f"  snapshot  : {snap_dir}")
    print(f"  job dir   : {jdir}")
    if unknown:
        print(f"  note      : passed unknown options to the script: {' '.join(unknown)}")
    if exe_note:
        print(f"  note      : {exe_note}")
    if not db.daemon_alive(conn):
        print("  daemon    : NOT running. Start it with: gpuq-daemon   (or python gpu_daemon.py)")
    return 0


# ---------------------------------------------------------------- status ----------
def _fmt_dur(sec: Optional[float]) -> str:
    if sec is None or sec < 0:
        return "-"
    sec = int(sec)
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"


def _short_cmd(cmd_json: str, width: int = 48) -> str:
    cmd = json.loads(cmd_json)
    if cmd and Path(cmd[0]).name.lower().startswith("python"):
        cmd = [Path(cmd[1]).name, *cmd[2:]] if len(cmd) > 1 else []
    s = " ".join(cmd)
    return s if len(s) <= width else s[: width - 3] + "..."


def cmd_status(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="gpuq status")
    p.add_argument("id", nargs="?", type=int, help="Show one job in detail")
    p.add_argument("-a", "--all", action="store_true", help="Include all finished jobs")
    p.add_argument("-n", type=int, default=10, help="Finished jobs to show (default 10)")
    args = p.parse_args(argv)
    conn = db.connect()

    if args.id is not None:
        row = conn.execute("SELECT * FROM jobs WHERE id=?", (args.id,)).fetchone()
        if not row:
            print(f"No job {args.id}")
            return 1
        for k in row.keys():
            v = row[k]
            if (k.endswith("_at") or k == "not_before") and v:
                v = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(v))
            print(f"{k:17}: {v}")
        print(f"{'log':17}: {db.log_path(args.id)}")
        return 0

    alive = db.daemon_alive(conn)
    if alive:
        gpu = db.meta_get(conn, "gpu_name") or "?"
        free, util, total = (db.meta_get(conn, k) for k in ("gpu_free_mb", "gpu_util", "gpu_total_mb"))
        util_s = f"{util}%" if util not in (None, "None") else "n/a"
        print(f"Daemon: RUNNING (pid {db.meta_get(conn, 'daemon_pid')}) | {gpu} | free {free}/{total} MB | util {util_s}")
    else:
        beat = db.meta_get(conn, "heartbeat")
        print("Daemon: STOPPED" + (f" (last heartbeat {_fmt_dur(time.time() - float(beat))} ago)" if beat else ""))

    active = conn.execute(
        "SELECT * FROM jobs WHERE status IN ('RUNNING','PENDING','PREEMPTED','SUBMITTING') "
        "ORDER BY CASE status WHEN 'RUNNING' THEN 0 ELSE 1 END, priority DESC, id ASC"
    ).fetchall()
    limit = "" if args.all else f"LIMIT {int(args.n)}"
    done = conn.execute(
        f"SELECT * FROM jobs WHERE status IN ('DONE','FAILED','CANCELLED') ORDER BY id DESC {limit}"
    ).fetchall()

    hdr = (f"{'ID':>4}  {'STATUS':10} {'PRI':>3} {'PRE':3} {'EST MB':>7} {'PEAK MB':>7} "
           f"{'TRY':>5} {'PID':>6} {'TIME':>7}  NAME / CMD")
    print(hdr)
    print("-" * len(hdr))
    now = time.time()
    for r in list(active) + list(done):
        est = str(r["est_vram_mb"]) if r["est_vram_mb"] is not None else "ALL"
        peak = str(r["peak_vram_mb"]) if r["peak_vram_mb"] else "-"
        if r["status"] == "RUNNING":
            t = _fmt_dur(now - (r["started_at"] or now))
        elif r["status"] in db.FINAL and r["started_at"] and r["finished_at"]:
            t = _fmt_dur(r["finished_at"] - r["started_at"])
        else:
            t = _fmt_dur(now - (r["submitted_at"] or now))
        status = r["status"] + ("*" if r["cancel_requested"] and r["status"] == "RUNNING" else "")
        warn = ""
        if r["est_vram_mb"] and r["peak_vram_mb"] and r["peak_vram_mb"] > r["est_vram_mb"]:
            warn = "  [peak > est]"
        label = (r["name"] + ": " if r["name"] else "") + _short_cmd(r["cmd"])
        print(f"{r['id']:>4}  {status:10} {r['priority']:>3} {'yes' if r['preemptible'] else 'no':3} "
              f"{est:>7} {peak:>7} {r['retries']:>2}/{r['max_retries']:<2} {r['pid'] or '-':>6} {t:>7}  {label}{warn}")
        notes = []
        if r["last_error"] and r["status"] in ("FAILED", "PENDING", "PREEMPTED"):
            notes.append(r["last_error"])
        if r["status"] in db.LAUNCHABLE and r["not_before"] and r["not_before"] > now:
            notes.append(f"next try in {_fmt_dur(r['not_before'] - now)}")
        if notes:
            print(f"{'':6}{' | '.join(notes)}")
    if not active and not done:
        print("(queue is empty)")
    return 0


# ---------------------------------------------------------------- cancel ----------
def cmd_cancel(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="gpuq cancel")
    p.add_argument("ids", nargs="+", type=int)
    args = p.parse_args(argv)
    conn = db.connect()
    alive = db.daemon_alive(conn)
    rc = 0
    for jid in args.ids:
        row = conn.execute("SELECT * FROM jobs WHERE id=?", (jid,)).fetchone()
        if not row:
            print(f"{jid}: no such job")
            rc = 1
            continue
        st = row["status"]
        if st in db.LAUNCHABLE or st == db.SUBMITTING:
            cur = conn.execute(
                "UPDATE jobs SET status='CANCELLED', finished_at=? "
                "WHERE id=? AND status IN ('PENDING','PREEMPTED','SUBMITTING')",
                (time.time(), jid))
            if cur.rowcount:
                print(f"{jid}: cancelled (was {st})")
                continue
            # The daemon launched it between our read and our write.
            row = conn.execute("SELECT * FROM jobs WHERE id=?", (jid,)).fetchone()
            st = row["status"]
        if st == db.RUNNING:
            conn.execute("UPDATE jobs SET cancel_requested=1 WHERE id=?", (jid,))
            if alive:
                print(f"{jid}: cancel requested; the daemon will kill it within ~1 s")
            else:
                proc = db.process_matches(row["pid"], row["pid_create_time"])
                if proc is not None:
                    db.kill_tree(proc.pid)
                conn.execute("UPDATE jobs SET status='CANCELLED', pid=NULL, finished_at=? WHERE id=?",
                             (time.time(), jid))
                print(f"{jid}: daemon not running; killed pid {row['pid']} and cancelled")
        else:
            print(f"{jid}: already {st}")
    return rc


def cmd_requeue(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="gpuq requeue",
                                description="Put FAILED/CANCELLED/DONE jobs back to PENDING (retries reset).")
    p.add_argument("ids", nargs="+", type=int)
    args = p.parse_args(argv)
    conn = db.connect()
    for jid in args.ids:
        cur = conn.execute(
            "UPDATE jobs SET status='PENDING', retries=0, cancel_requested=0, pid=NULL, not_before=NULL, "
            "exit_code=NULL, last_error=NULL, finished_at=NULL "
            "WHERE id=? AND status IN ('FAILED','CANCELLED','DONE')", (jid,))
        print(f"{jid}: {'requeued' if cur.rowcount else 'not requeued (not finished, or no such job)'}")
    return 0


# ---------------------------------------------------------------- logs ------------
def cmd_logs(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="gpuq logs")
    p.add_argument("id", type=int)
    p.add_argument("-f", "--follow", action="store_true", help="Keep printing new lines (Ctrl+C to stop)")
    p.add_argument("-n", type=int, default=50, help="Last N lines (default 50)")
    args = p.parse_args(argv)
    path = db.log_path(args.id)
    if not path.exists():
        print(f"No log yet: {path}")
        return 1
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        lines = fh.readlines()
        sys.stdout.write("".join(lines[-args.n:]))
        if not args.follow:
            return 0
        try:
            while True:
                line = fh.readline()
                if line:
                    sys.stdout.write(line)
                    sys.stdout.flush()
                else:
                    time.sleep(0.5)
        except KeyboardInterrupt:
            return 0


def main(argv: Optional[list[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    if argv[0] in SUBCOMMANDS:
        return {"status": cmd_status, "cancel": cmd_cancel,
                "requeue": cmd_requeue, "logs": cmd_logs}[argv[0]](argv[1:])
    return cmd_submit(argv)


if __name__ == "__main__":
    sys.exit(main())
