import json
import shutil
import subprocess

import pytest

from conftest import PY, job, submit
from gpuq import cli


def test_submit_parses_options_and_passthrough(home):
    jid = submit("dummy.py", "--vram", "1000", "--priority", "3", "--name", "x", "--foo", "--", "--bar", "1")
    r = job(jid)
    assert json.loads(r["cmd"]) == [PY, "dummy.py", "--foo", "--bar", "1"]
    assert (r["est_vram_mb"], r["priority"], r["name"], r["status"]) == (1000, 3, "x", "PENDING")


def test_submit_args_string_python_and_env(home):
    jid = submit("dummy.py", "--args", "--lr 1e-4 --bs 32", "--python", "mypython", "--env", "A=1")
    r = job(jid)
    assert json.loads(r["cmd"]) == ["mypython", "dummy.py", "--lr", "1e-4", "--bs", "32"]
    assert json.loads(r["env"]) == {"A": "1"}


def test_no_vram_means_whole_gpu_then_learns_from_history(home):
    first = submit("dummy.py", "1", "0")
    assert job(first)["est_vram_mb"] is None
    from gpuq import db
    db.connect().execute("UPDATE jobs SET status='DONE', peak_vram_mb=1000 WHERE id=?", (first,))
    second = submit("dummy.py", "1", "0")
    assert job(second)["est_vram_mb"] == 1152  # ceil(1000 * 1.15 / 64) * 64


def test_non_py_command_is_stored_as_absolute_path(home, tmp_path):
    from pathlib import Path
    script = tmp_path / "scripts" / "run.sh"
    script.parent.mkdir()
    script.write_text("exit 0\n")
    for name in ("scripts/run.sh", "./scripts/run.sh"):
        jid = submit(name, "--vram", "100", cwd=tmp_path)
        assert json.loads(job(jid)["cmd"])[0] == str(script.resolve())

    bare = Path(PY).name  # some interpreter on PATH, or the note path if there is none
    if shutil.which(bare):
        jid = submit(bare, "--vram", "100", "--", "-c", "pass")
        assert Path(json.loads(job(jid)["cmd"])[0]).is_absolute()

    jid = submit("no-such-command-xyz", "--vram", "100")
    assert json.loads(job(jid)["cmd"])[0] == "no-such-command-xyz"  # left to the daemon


def test_cancel_and_requeue_pending(home):
    jid = submit("dummy.py", "--vram", "100", "--", "1", "0")
    assert cli.main(["cancel", str(jid)]) == 0
    assert job(jid)["status"] == "CANCELLED"
    assert cli.main(["requeue", str(jid)]) == 0
    assert job(jid)["status"] == "PENDING"


def test_status_runs(home, capsys):
    submit("dummy.py", "--vram", "100", "--", "1", "0")
    assert cli.main(["status"]) == 0
    assert "Daemon: STOPPED" in capsys.readouterr().out


def test_snapshot_freezes_code(home, tmp_path, runners):
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "helper.py").write_text("VERSION = 1\n")
    (proj / "main.py").write_text("import helper\nprint('VERSION', helper.VERSION, flush=True)\n")
    jid = submit("main.py", "--vram", "100", "--snapshot", cwd=proj)
    (proj / "helper.py").write_text("VERSION = 2\n")  # edit after submit

    r = runners("--exit-when-empty").start()
    r.join()
    from conftest import log_text
    assert job(jid)["status"] == "DONE"
    assert "VERSION 1" in log_text(jid)
    assert job(jid)["snapshot_dir"]


@pytest.mark.skipif(not shutil.which("git"), reason="git not installed")
def test_git_commit_and_diff_recorded(home, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    run = lambda *a: subprocess.run(["git", *a], cwd=repo, check=True, capture_output=True)
    run("init", "-q")
    run("config", "user.email", "t@example.com")
    run("config", "user.name", "t")
    (repo / "train.py").write_text("print(1)\n")
    run("add", ".")
    run("commit", "-qm", "init")
    (repo / "train.py").write_text("print(2)\n")
    jid = submit("train.py", "--vram", "100", cwd=repo)
    r = job(jid)
    assert len(r["git_commit"]) == 40 and r["git_dirty"] == 1
    from gpuq import db
    assert "print(2)" in (db.job_dir(jid) / "git.diff").read_text()
