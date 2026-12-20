"""Minimal preemptible training job for LocalGPU-Q-Station.

    gpuq examples/train_example.py --vram 1200 --priority 1 --preemptible -- --steps 20000

It trains a small MLP on random data, saves a checkpoint every --ckpt-every
steps, and on a stop request saves and exits with code 75 so the daemon
re-queues it. On restart it resumes from latest.pt.
"""
import argparse
import time

import torch
from torch import nn

from gpuq.worker import Job  # on PYTHONPATH when launched by the daemon


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--ckpt-every", type=int, default=500)
    args = p.parse_args()

    job = Job()  # applies JOB_VRAM_FRACTION, installs the stop handler, reports peak VRAM
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = nn.Sequential(nn.Linear(1024, 4096), nn.GELU(), nn.Linear(4096, 1024)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    start = 0
    state = job.load()
    if state:
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        start = state["step"]
        print(f"resumed from step {start}", flush=True)

    def snapshot(step: int) -> dict:
        return {"model": model.state_dict(), "optimizer": opt.state_dict(), "step": step}

    t0 = time.time()
    for step in range(start, args.steps):
        x = torch.randn(256, 1024, device=device)
        loss = (model(x) - x).pow(2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        if (step + 1) % args.ckpt_every == 0:
            job.save(snapshot(step + 1))
            print(f"step {step + 1} loss {loss.item():.4f} ({time.time() - t0:.0f}s)", flush=True)

        if job.preempt_requested:
            job.save(snapshot(step + 1))
            print(f"preempted at step {step + 1}; checkpoint saved", flush=True)
            job.exit_preempted()

    job.save(snapshot(args.steps))
    print("done", flush=True)


if __name__ == "__main__":
    main()
