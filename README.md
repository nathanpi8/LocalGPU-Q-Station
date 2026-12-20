# LocalGPU-Q-Station

A local job queue for one GPU. Submit training runs and experiments from any terminal. One daemon decides what runs on the GPU and when.

- **Packs jobs by VRAM and load.** A job starts only if its VRAM budget fits and the GPU is not already busy with compute.
- **Priorities and preemption.** A high-priority job can pause a low-priority one. The low-priority job saves a checkpoint, steps aside, and resumes later.
- **Crash recovery.** After a crash, a reboot or a power loss, jobs go back to the queue and resume from their last checkpoint.
- **Out-of-memory handling.** A job that runs out of GPU memory goes back to the queue with a bigger budget. This does not use one of its retries.
- **Reproducible runs.** Each job records its git commit and any uncommitted changes. `--snapshot` freezes the code at submit time.
- **No cluster, no service.** One SQLite file and two commands. Nothing runs until you start the daemon.

Works with any NVIDIA GPU (through NVML) on Windows and Linux. AMD ROCm support is experimental.

---

## Install

```bash
git clone https://github.com/nathanpi8/LocalGPU-Q-Station.git
cd LocalGPU-Q-Station
pip install .            # gives the `gpuq` and `gpuq-daemon` commands
```

Install it into **the same Python environment your training scripts use**. By default, a `.py` job runs with the Python that ran `gpuq`. To use another interpreter for a job, pass `--python`.

Without installing, use the scripts in the clone: `python submit.py ...` is the same as `gpuq ...`, and `python gpu_daemon.py ...` is the same as `gpuq-daemon ...`. Run `pip install -r requirements.txt` first.

Requirements: Python 3.9+, `psutil`, and one of these:

| GPU | Needs | Status |
|---|---|---|
| NVIDIA (any CUDA GPU) | NVIDIA driver + `nvidia-ml-py` (installed with the package) | Supported |
| AMD (ROCm 6+) | The `amdsmi` Python package that matches your ROCm version | Experimental, not yet tested on hardware |
| Apple MPS, Intel | No usable memory and utilization API | Not supported |

## Quick start

```bash
# Terminal A: start the scheduler
gpuq-daemon

# Terminal B: submit jobs
gpuq train.py --vram 6000 --priority 1 --preemptible -- --lr 1e-4
gpuq probe.py --vram 1500 --priority 10 --name probe-l12

# Watch
gpuq status
gpuq logs 1 -f
```

Stop the daemon with **Ctrl+C**. Preemptible jobs save a checkpoint and go back to the queue. Other jobs finish first. Press **Ctrl+C again** to kill everything that is still running and put it back in the queue.

For an overnight sweep, submit the jobs first, then start `gpuq-daemon --exit-when-empty`. The daemon exits when the queue is empty, so on an empty queue it exits at once. While jobs run, it also keeps the computer from going to sleep.

---

## Architecture

```mermaid
flowchart TB
    subgraph T["Any terminal"]
        S["gpuq (CLI)<br/>submit / status / cancel / requeue / logs"]
    end
    DB[("~/.gpu_queue.db<br/>SQLite WAL, busy_timeout 5 s")]
    subgraph D["gpuq-daemon (one process, 1 s loop)"]
        H["A. Startup healer<br/>PID + create-time check"]
        R["Reaper<br/>DONE / PREEMPTED / OOM re-queue / retry with backoff"]
        P["B. Dual-gate packer<br/>VRAM ledger + free VRAM, GPU util < 60%"]
        X["C. Preemptor<br/>signal + PREEMPT flag file, kill after grace"]
        M["D. Profiler<br/>peak VRAM every 2 s"]
        B["GPU backend<br/>NVML (NVIDIA) / amdsmi (AMD)"]
    end
    W1["Job: train.py<br/>preemptible, low priority"]
    W2["Job: probe.py<br/>high priority"]
    GPU["GPU (shared VRAM + compute)"]
    FS["~/.gpu_checkpoints/job_ID/<br/>latest.pt, job_ID.log, PREEMPT, snapshot/"]

    S -- "INSERT / UPDATE" --> DB
    DB <-- "poll / update" --> D
    H --> P
    P -- "start (own process group)" --> W1 & W2
    X -. "stop request" .-> W1
    W1 & W2 --> GPU
    W1 & W2 <--> FS
    B -. "read-only queries" .-> GPU
```

The CLI never touches the GPU. The daemon only reads from the GPU through the vendor API. It never allocates GPU memory and never creates a CUDA context.

Job lifecycle:

```mermaid
stateDiagram-v2
    [*] --> PENDING: gpuq submit
    PENDING --> RUNNING: packer launches
    PREEMPTED --> RUNNING: packer launches (resume from latest.pt)
    RUNNING --> DONE: exit 0
    RUNNING --> PREEMPTED: stop request (preempt / Ctrl+C), or exit 75
    RUNNING --> PENDING: out of memory (bigger budget)
    RUNNING --> PENDING: crash, retries left (after backoff)
    RUNNING --> FAILED: crash, no retries left
    RUNNING --> CANCELLED: gpuq cancel
    PENDING --> CANCELLED: gpuq cancel
    FAILED --> PENDING: gpuq requeue
```

### Code

| File | Job |
|---|---|
| [gpuq/cli.py](gpuq/cli.py) | `gpuq`: submit, `status`, `cancel`, `requeue`, `logs`, git record, `--snapshot` |
| [gpuq/daemon.py](gpuq/daemon.py) | `gpuq-daemon`: healer, packer, preemptor, profiler, OOM and retry handling, shutdown |
| [gpuq/backends.py](gpuq/backends.py) | GPU telemetry: `NvidiaBackend` (NVML), `AmdBackend` (amdsmi) |
| [gpuq/worker.py](gpuq/worker.py) | Hook for your scripts: VRAM cap, stop request, atomic checkpoint, VRAM report |
| [gpuq/db.py](gpuq/db.py) | SQLite schema, migrations, paths, process helpers |
| [gpuq/power.py](gpuq/power.py) | Keeps the computer awake while jobs run |
| [examples/train_example.py](examples/train_example.py) | A small preemptible training job |

### Files on disk

| Path | Content |
|---|---|
| `~/.gpu_queue.db` | The queue (all job state) |
| `~/.gpu_queue_daemon.log` | Daemon log |
| `~/.gpu_checkpoints/job_<id>/latest.pt` | Checkpoint the job resumes from |
| `~/.gpu_checkpoints/job_<id>/job_<id>.log` | stdout + stderr of every attempt (appended) |
| `~/.gpu_checkpoints/job_<id>/PREEMPT` | Exists while the daemon asks the job to stop |
| `~/.gpu_checkpoints/job_<id>/vram_peak_mb.txt` | Peak VRAM the job reports itself |
| `~/.gpu_checkpoints/job_<id>/git.diff` | Uncommitted changes at submit time |
| `~/.gpu_checkpoints/job_<id>/snapshot/` | Frozen copy of the code (`--snapshot`) |

Set `GPUQ_HOME` to move all of it. One `GPUQ_HOME` is one queue.

---

## How it works

### A. Startup healer

When the daemon starts, it checks every job marked RUNNING:

- **Process still alive** (same PID and same create time): the daemon re-attaches and keeps tracking it. On Windows it can read the real exit code later. On Linux the exit code of a process it did not start is unknown, so the job counts as a crash and resumes from its checkpoint.
- **Process gone** (crash, power loss, reboot, terminal closed): the job uses one retry and goes back to PENDING at once, with no backoff. It resumes from `latest.pt`.

### B. Dual-gate packer

```
schedulable = total VRAM - buffer
available   = min(schedulable - sum(budgets of running jobs), free VRAM reported by the driver)
```

1. **Memory gate.** A job fits if `budget <= available`. Taking the smaller of the two values also covers VRAM used by programs outside the queue.
2. **Compute gate.** If a queued job is running and GPU utilization is 60% or more (`--sm-threshold`), nothing new starts. Two compute-bound trainings on one GPU are not faster together.
3. **Order.** Jobs are scanned by `priority DESC, id ASC`. The first job that fits starts. A small job can start before a large job that does not fit yet.
4. **Settle time.** After a launch, the packer waits 15 s (`--settle`). The new job then has its context and first allocations, so the next readings are real.

**Buffer.** The default buffer is 1024 MB if the GPU drives a display, and 512 MB on a headless GPU. On a display GPU, the desktop, browser and video calls share VRAM with your jobs, and they can grow after a job starts.

**Jobs without `--vram`.** The CLI uses `1.15 × peak` from the newest finished run of the same script. With no history, the job gets the **whole GPU**: it starts only when nothing else runs, and nothing starts next to it.

### C. Preemption

A pending job with priority **≥ 5** (`--preempt-min-priority`) can stop running jobs that are `--preemptible` and have a **lower** priority:

1. The daemon picks victims: lowest priority first. Among equal priority, it picks the newest one, which loses the least work.
2. It writes `PREEMPT` into the victim's job folder and sends a signal: `CTRL_BREAK_EVENT` on Windows, `SIGTERM` on Linux.
3. The job saves `latest.pt` and exits with code 75 (exit 0 also works).
4. If the job has not exited after 15 s (`--grace`), the daemon kills it and its child processes. It resumes from its last good checkpoint.
5. The victim becomes PREEMPTED. Only the high-priority job can use the freed VRAM. The victim runs again later, when it fits.

Jobs with equal priority never preempt each other.

### D. VRAM cap and profiling

- Each job gets `JOB_VRAM_FRACTION = budget / total VRAM`. `gpuq.worker.Job()` calls `torch.cuda.set_per_process_memory_fraction(...)`. A job that grows past its budget then gets its own out-of-memory error and does not crash the job next to it.
- Every 2 s the daemon records the peak VRAM of each job. It takes the larger of two sources: per-process VRAM from the driver, and the job's own report (`torch.cuda.max_memory_reserved`). Many setups give no per-process VRAM (Windows WDDM, WSL2), so the job's own report is often the only source. `gpuq status` marks jobs whose peak is above their budget.

### E. Failures

| Event | Result |
|---|---|
| Out of memory ("CUDA out of memory", `OutOfMemoryError`, cuBLAS/HIP allocation errors in the log) | Back to PENDING with `max(budget × 1.3, peak × 1.15)` MB. No retry used. After 3 OOMs the job gets the whole GPU. A further OOM counts as a normal crash |
| Crash (any other non-zero exit) | Retry after 30 s, then 2 min, then 8 min (`--retry-backoff`, ×4 each time). FAILED after `--max-retries` |
| Process lost (reboot, power loss) | Retry at once on the next daemon start |
| Command cannot start | FAILED at once |

### F. Lifecycle controls

| Action | Result |
|---|---|
| Ctrl+C once | Drain. No new launches. Preemptible jobs save a checkpoint and become PREEMPTED. Other jobs finish. Then the daemon exits |
| Ctrl+C twice | Kill all running jobs and their child processes. They go back to the queue. The daemon exits |
| `--exit-when-empty` | Exit when nothing is pending or running |
| Jobs running | The computer does not go to sleep. Windows: `SetThreadExecutionState`. Linux: `systemd-inhibit`. macOS: `caffeinate`. Use `--allow-sleep` to turn this off |
| Start the daemon again | The healer re-queues or re-attaches jobs. They resume from their checkpoints |

---

## `gpuq` reference

```bash
gpuq SCRIPT [options] [-- script args...]
```

| Option | Default | Meaning |
|---|---|---|
| `--vram MB` | past peak × 1.15, else whole GPU | VRAM budget. Include ~400 MB for the CUDA context |
| `--priority N` | 1 | Higher runs first. 5 or more can preempt |
| `--preemptible` | off | The job can save a checkpoint and pause (needs the worker hook) |
| `--max-retries N` | 3 | Restarts after a crash. 0 = fail on the first crash |
| `--name TEXT` | none | Label in `status` |
| `--python EXE` | the Python running `gpuq` | Interpreter for `.py` scripts |
| `--snapshot` | off | Copy the code now and run the copy (see below) |
| `--args "..."` | none | Script arguments as one string (alternative to `--`) |
| `--env KEY=VAL` | none | Extra environment variable (repeat for more) |
| `--cwd DIR` | current folder | Working folder of the job |

Options before `--` go to `gpuq`. Everything after `--` goes to your script. Options that `gpuq` does not know also go to the script.

**Commands that are not `.py` scripts** (a shell script, a binary) are stored as an absolute path at submit time. A bare name such as `bash` is looked up on your PATH now, and a relative path such as `scripts/run.sh` is taken from `--cwd`. The job then runs the same program as your shell would, whatever the daemon's folder and PATH are. For a shell script, give the interpreter and put the script after `--`:

```bash
gpuq "C:\Program Files\Git\bin\bash.exe" --cwd C:\work\proj -- scripts/run_all.sh   # Windows, Git Bash
gpuq bash --cwd ~/proj -- scripts/run_all.sh                                          # Linux
```

```bash
gpuq status            # active jobs + last 10 finished, GPU free VRAM and utilization
gpuq status -a         # all jobs
gpuq status 12         # every field of job 12
gpuq logs 12 -f        # follow the log
gpuq cancel 12 13      # cancel pending jobs, or kill running ones
gpuq requeue 12        # FAILED/CANCELLED/DONE back to PENDING, retries reset
```

**Reproducibility.** If the script is in a git repo, the job records the commit. It also records whether there were uncommitted changes, and saves them as `git.diff` in the job folder.

**`--snapshot`.** A queued job normally runs your script as it is **when it starts**, not as it was when you submitted it. If you edit the code while the job waits, the job runs your edits. `--snapshot` copies the code at submit time and runs that copy:

- **What is copied:** in a git repo, the tracked and untracked-but-not-ignored code and config files. Outside git, the script's folder.
- **What is skipped:** data, checkpoints, virtual environments, and files over 2 MB.
- **Where the job runs:** in the original working folder, so relative data paths still work. Imports of modules next to the script come from the copy.
- **Not frozen:** packages installed with `pip install -e`.

## `gpuq-daemon` reference

| Option | Default | Meaning |
|---|---|---|
| `--backend` | `auto` | `auto` (NVIDIA, then AMD), `nvidia`, or `amd` |
| `--gpu-index` | 0 | GPU to schedule |
| `--buffer-mb` | 1024 with display, else 512 | VRAM never given to jobs |
| `--sm-threshold` | 60 | Compute gate, in % |
| `--settle` | 15 | Seconds between launches |
| `--grace` | 15 | Seconds a job gets to save a checkpoint before it is killed |
| `--preempt-min-priority` | 5 | Lowest priority that can preempt |
| `--no-preempt` | off | Never preempt |
| `--retry-backoff` | 30 | Seconds before the first crash retry (×4 each time, 0 = at once) |
| `--allow-sleep` | off | Do not keep the computer awake |
| `--exit-when-empty` | off | Exit when the queue is empty |
| `--detach-jobs` | off | Windows: jobs get their own hidden console. Closing the daemon terminal does not kill them. Stop requests then use only the flag file |

Only one daemon can run per queue (per `GPUQ_HOME`).

---

## Make your script queue-aware

### Option 1: the hook module (recommended)

```python
from gpuq.worker import Job, dataloader_worker_init

job = Job()                      # VRAM cap + stop handler + VRAM report
state = job.load()               # None on a fresh start
start = 0
if state:
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    start = state["step"]

loader = DataLoader(ds, num_workers=4, persistent_workers=True,
                    worker_init_fn=dataloader_worker_init)

for step in range(start, total_steps):
    ...
    if step % 1000 == 0:
        job.save({...})          # regular checkpoints protect against crashes and power loss
    if job.preempt_requested:
        job.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step + 1})
        job.exit_preempted()     # exit code 75
```

- `job.save()` is atomic: it writes `latest.pt.tmp` and then renames it. A kill during a save does not corrupt `latest.pt`.
- The hook works with CUDA and ROCm builds of PyTorch.
- When you run the script by hand, without the daemon, the hook still works. Checkpoints go to `./checkpoints` and there is no VRAM cap.
- In a clone without `pip install`, the daemon puts the repo on the job's `PYTHONPATH`, so `import gpuq.worker` still works.

See [examples/train_example.py](examples/train_example.py).

### Option 2: no import

```python
import os, signal, sys, torch

CKPT_DIR = os.environ.get("JOB_CKPT_DIR", "./checkpoints")
os.makedirs(CKPT_DIR, exist_ok=True)
CKPT_FILE = os.path.join(CKPT_DIR, "latest.pt")
FLAG = os.path.join(CKPT_DIR, "PREEMPT")

if "JOB_VRAM_FRACTION" in os.environ:
    torch.cuda.set_per_process_memory_fraction(float(os.environ["JOB_VRAM_FRACTION"]), 0)

preempt = False
def _on_stop(signum, frame):
    global preempt
    preempt = True
signal.signal(signal.SIGBREAK if os.name == "nt" else signal.SIGTERM, _on_stop)

start_step = 0
if os.path.exists(CKPT_FILE):
    state = torch.load(CKPT_FILE, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"]); optimizer.load_state_dict(state["optimizer"])
    start_step = state["step"]

# In the training loop:
# if preempt or os.path.exists(FLAG):
#     torch.save({...}, CKPT_FILE + ".tmp"); os.replace(CKPT_FILE + ".tmp", CKPT_FILE)
#     sys.exit(75)
```

### Environment each job gets

| Variable | Value |
|---|---|
| `JOB_ID` | Job id |
| `JOB_CKPT_DIR` | `~/.gpu_checkpoints/job_<id>` |
| `JOB_PREEMPT_FLAG` | `<JOB_CKPT_DIR>/PREEMPT` |
| `JOB_VRAM_MB` | Budget in MB |
| `JOB_VRAM_FRACTION` | Budget / total VRAM (not set for whole-GPU jobs) |
| `CUDA_VISIBLE_DEVICES` + `CUDA_DEVICE_ORDER=PCI_BUS_ID` | NVIDIA: the scheduled GPU |
| `HIP_VISIBLE_DEVICES` | AMD: the scheduled GPU |
| `PYTHONUNBUFFERED=1` | Live logs |

---

## Platform notes

### Windows

- **A GPU that drives your monitor (consumer cards, WDDM mode).** The desktop and apps share VRAM with your jobs, so the default buffer is 1024 MB. When VRAM is full, the NVIDIA driver can move memory to system RAM ("Sysmem Fallback"). You then get no out-of-memory error, only a very slow job. To get a clean OOM instead, set **NVIDIA Control Panel → Manage 3D settings → CUDA - Sysmem Fallback Policy → Prefer No Sysmem Fallback** (driver 536.40 or later). The queue then re-queues the job with a bigger budget.
- **Per-process VRAM is not available in WDDM mode.** Peak VRAM comes only from jobs that use `gpuq.worker.Job()`.
- **`bash` in PowerShell or cmd is WSL.** `C:\Windows\System32\bash.exe` comes before Git Bash. `gpuq` prints a note when `bash` resolves there. For Git Bash, give its full path: `"C:\Program Files\Git\bin\bash.exe"`.
- **Closing the daemon terminal kills running jobs**, because they share its console. On the next start they resume from their checkpoints. Use `--detach-jobs` to keep them alive.
- **CTRL_BREAK reaches only processes on the daemon's console.** That is why the daemon also writes the `PREEMPT` file. Jobs re-attached after a restart, `--detach-jobs` jobs, and a daemon without a console use only the file.
- **DataLoader workers share the job's process group** and also get CTRL_BREAK. Without a handler they die before the main process can save. Use `worker_init_fn=dataloader_worker_init` and `persistent_workers=True` in preemptible jobs.

### Linux

- Jobs start in their own session, so Ctrl+C in the daemon terminal does not reach them. Stop requests send `SIGTERM` to the job's main process only.
- Keep-awake uses `systemd-inhibit`. Without systemd, a warning is logged once.

### WSL2

The daemon works inside WSL2 with the Windows NVIDIA driver. NVML in WSL2 often gives no per-process VRAM and sometimes no utilization. Without utilization, the compute gate turns off and a warning is logged. A daemon inside WSL2 manages only WSL2 jobs, and a Windows daemon manages only Windows jobs. For each daemon, the other side's GPU use counts as outside usage.

### AMD (experimental)

`--backend amd` uses `amdsmi` (ROCm 6+). It reads VRAM, `gfx_activity` as utilization, and per-process VRAM where ROCm reports it. The amdsmi API has changed between ROCm releases. This backend is written defensively but is **not yet tested on hardware**. Reports are welcome.

### More than one GPU

One daemon schedules one GPU. For several GPUs, run one queue per GPU:

```bash
GPUQ_HOME=~/gpuq0 gpuq-daemon --gpu-index 0
GPUQ_HOME=~/gpuq1 gpuq-daemon --gpu-index 1
GPUQ_HOME=~/gpuq1 gpuq train.py --vram 20000
```

---

## Tests

```bash
pip install ".[test]"
pytest
```

The scheduler tests run the daemon on a fake GPU backend with CPU-only jobs. They work on any machine and do not need a free GPU. One test makes a read-only NVML query when an NVIDIA GPU is present, and it is skipped otherwise. The whole suite takes about 30 s.

## Known limits

- **A job that finishes at the same moment as a stop request** is marked PREEMPTED, not DONE. It runs again, loads its final checkpoint, and exits at once. This is safer than the reverse error, which would lose work.
- **The VRAM cap covers only PyTorch's allocator.** The CUDA/HIP context (~300-500 MB) is outside it. Include it in `--vram`.
- **Small jobs can start before a large job.** A large or whole-GPU job at equal priority waits until enough VRAM is free.
- **One GPU per daemon.** See "More than one GPU" above.

## License

[MIT](LICENSE)
