"""Worker-side hook for LocalGPU-Q-Station jobs.

    from gpuq.worker import Job

    job = Job()                          # VRAM cap + stop signal + peak-VRAM reporter
    state = job.load()                   # None on a fresh start
    start = state["step"] if state else 0
    if state:
        model.load_state_dict(state["model"]); opt.load_state_dict(state["optimizer"])

    for step in range(start, total_steps):
        ...train one step...
        if job.preempt_requested:
            job.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "step": step + 1})
            job.exit_preempted()         # exit code 75 -> daemon re-queues the job

The daemon puts this package on PYTHONPATH, so the import works for queued
jobs even when LocalGPU-Q-Station is not pip-installed. The hook also works when
you run the script by hand (no daemon): checkpoints go to ./checkpoints and
no cap is applied.

How a stop request arrives (either is enough):
  * CTRL_BREAK_EVENT (Windows) / SIGTERM (Linux, macOS) -> signal handler sets a flag.
  * The file <JOB_CKPT_DIR>/PREEMPT appears. This path works when the signal
    cannot be delivered (daemon re-attached after a restart, --detach-jobs,
    daemon without a console).

Works with CUDA and ROCm builds of PyTorch (ROCm uses the torch.cuda API).
"""
from __future__ import annotations

import os
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional

PREEMPT_EXIT_CODE = 75
_STOP_SIGNAL = getattr(signal, "SIGBREAK", None) if os.name == "nt" else signal.SIGTERM
_MB = 1024 * 1024


class Job:
    def __init__(
        self,
        ckpt_dir: Optional[str] = None,
        apply_vram_cap: bool = True,
        report_vram: bool = True,
        flag_check_interval: float = 1.0,
    ) -> None:
        self.id = os.environ.get("JOB_ID")
        self.under_queue = self.id is not None
        self.ckpt_dir = Path(ckpt_dir or os.environ.get("JOB_CKPT_DIR", "./checkpoints"))
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_file = self.ckpt_dir / "latest.pt"
        self._flag = Path(os.environ.get("JOB_PREEMPT_FLAG", str(self.ckpt_dir / "PREEMPT")))
        self._signalled = False
        self._flag_interval = flag_check_interval
        self._last_flag_check = 0.0

        if _STOP_SIGNAL is not None and threading.current_thread() is threading.main_thread():
            signal.signal(_STOP_SIGNAL, self._on_signal)

        if apply_vram_cap:
            self._apply_vram_cap()
        if report_vram and self.under_queue:
            threading.Thread(target=self._report_vram_loop, name="gpuq-vram", daemon=True).start()

    # ---- stop request -------------------------------------------------------------
    def _on_signal(self, signum, frame) -> None:  # noqa: ARG002
        self._signalled = True

    @property
    def preempt_requested(self) -> bool:
        """True once the daemon asked this job to checkpoint and exit.

        Cheap to call every step: the flag file is checked at most once per second.
        """
        if self._signalled:
            return True
        now = time.monotonic()
        if now - self._last_flag_check >= self._flag_interval:
            self._last_flag_check = now
            if self._flag.exists():
                self._signalled = True
        return self._signalled

    def exit_preempted(self) -> None:
        sys.stdout.flush()
        sys.stderr.flush()
        sys.exit(PREEMPT_EXIT_CODE)

    # ---- checkpoints --------------------------------------------------------------
    def load(self, map_location: Any = "cpu") -> Optional[dict]:
        """Load latest.pt, or return None if there is no checkpoint yet."""
        if not self.ckpt_file.exists():
            return None
        import torch

        try:
            # weights_only=False: this is our own file, and it may hold RNG state etc.
            return torch.load(self.ckpt_file, map_location=map_location, weights_only=False)
        except TypeError:  # torch < 1.13 has no weights_only argument
            return torch.load(self.ckpt_file, map_location=map_location)

    def save(self, state: dict) -> Path:
        """Atomic save: write latest.pt.tmp, then rename over latest.pt.

        A kill during torch.save() leaves the old checkpoint intact.
        """
        import torch

        tmp = self.ckpt_file.with_name(self.ckpt_file.name + ".tmp")
        torch.save(state, tmp)
        os.replace(tmp, self.ckpt_file)
        return self.ckpt_file

    def checkpoint_and_exit(self, state: dict) -> None:
        self.save(state)
        self.exit_preempted()

    # ---- VRAM ---------------------------------------------------------------------
    def _apply_vram_cap(self) -> None:
        frac = os.environ.get("JOB_VRAM_FRACTION")
        if not frac:
            return
        try:
            import torch
        except ImportError:
            return
        if torch.cuda.is_available():
            # Caps PyTorch's caching allocator. The CUDA/HIP context (~300-500 MB) is outside it.
            torch.cuda.set_per_process_memory_fraction(float(frac), 0)

    def _report_vram_loop(self) -> None:
        """Write torch's peak reserved memory to a file the daemon reads.

        Many setups cannot report per-process VRAM (Windows WDDM, WSL2), so this
        is the reliable source there.
        """
        out = self.ckpt_dir / "vram_peak_mb.txt"
        while True:
            time.sleep(2.0)
            try:
                torch = sys.modules.get("torch")
                if torch is None or not torch.cuda.is_initialized():
                    continue
                mb = int(torch.cuda.max_memory_reserved(0) // _MB)
                tmp = out.with_name(out.name + ".tmp")
                tmp.write_text(str(mb))
                os.replace(tmp, out)
            except Exception:
                pass


def dataloader_worker_init(_worker_id: int) -> None:
    """Pass as DataLoader(worker_init_fn=...) in preemptible jobs.

    On Windows, DataLoader worker processes share the job's process group, so
    CTRL_BREAK hits them too and kills them before the main process can save.
    This makes them ignore the stop signal; the main process handles it.
    """
    if _STOP_SIGNAL is not None:
        signal.signal(_STOP_SIGNAL, signal.SIG_IGN)
    if hasattr(signal, "SIGINT"):
        signal.signal(signal.SIGINT, signal.SIG_IGN)
