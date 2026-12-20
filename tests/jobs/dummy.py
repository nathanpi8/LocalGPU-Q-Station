"""CPU-only test job. Never touches a GPU.

    dummy.py SECONDS EXIT_CODE [--oom-below MB]

Counts up to SECONDS, resuming from a JSON "checkpoint". On a stop request it
saves and exits 75. With --oom-below, it prints a CUDA OOM message and exits 1
when its budget (JOB_VRAM_MB) is below MB.
"""
import argparse
import json
import os
import sys
import time

from gpuq.worker import Job

p = argparse.ArgumentParser()
p.add_argument("seconds", type=float)
p.add_argument("exit_code", type=int)
p.add_argument("--oom-below", type=int, default=0)
a = p.parse_args()

job = Job(apply_vram_cap=False, report_vram=False, flag_check_interval=0.1)
budget = int(os.environ.get("JOB_VRAM_MB", "0"))
if a.oom_below and budget < a.oom_below:
    print(f"torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 512.00 MiB (budget {budget})", flush=True)
    sys.exit(1)

state_f = job.ckpt_dir / "state.json"
t = json.loads(state_f.read_text())["t"] if state_f.exists() else 0.0
print(f"start t={t:.1f} budget={budget} cuda_visible={os.environ.get('CUDA_VISIBLE_DEVICES')!r}", flush=True)
while t < a.seconds:
    time.sleep(0.1)
    t += 0.1
    if job.preempt_requested:
        state_f.write_text(json.dumps({"t": t}))
        print(f"preempted at t={t:.1f}", flush=True)
        job.exit_preempted()
print("finish", flush=True)
sys.exit(a.exit_code)
