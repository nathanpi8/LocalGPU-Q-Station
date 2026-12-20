"""GPU telemetry backends. All queries are read-only: the daemon never
allocates memory or creates a CUDA/HIP context on the GPU.

A backend gives the daemon five things:
    name, total_mb              -- fixed facts about the GPU
    read() -> (free_mb, util)   -- free VRAM, and SM/GFX utilization in % (None if unknown)
    process_mem() -> {pid: mb}  -- per-process VRAM (may be empty: WDDM, WSL2, some AMD)
    job_env() -> dict           -- env vars that pin a job to this GPU
    display_active() -> bool?   -- True if the GPU drives a monitor (None if unknown)

Supported:
    nvidia  any NVIDIA GPU with a driver that ships NVML (pip install nvidia-ml-py)
    amd     AMD GPUs with ROCm 6+ and the amdsmi Python package (experimental)
"""
from __future__ import annotations

from typing import Optional

MB = 1024 * 1024


class BackendError(RuntimeError):
    pass


class NvidiaBackend:
    vendor = "nvidia"

    def __init__(self, index: int = 0) -> None:
        try:
            import pynvml
        except ImportError as e:
            raise BackendError("pynvml not found (pip install nvidia-ml-py)") from e
        self.nv = pynvml
        self.index = index
        try:
            pynvml.nvmlInit()
        except pynvml.NVMLError as e:
            raise BackendError(f"NVML init failed (no NVIDIA driver?): {e}") from e
        count = pynvml.nvmlDeviceGetCount()
        if not 0 <= index < count:
            raise BackendError(f"NVIDIA GPU index {index} not found ({count} GPU(s))")
        self.h = pynvml.nvmlDeviceGetHandleByIndex(index)
        name = pynvml.nvmlDeviceGetName(self.h)
        self.name = name.decode() if isinstance(name, bytes) else str(name)
        self.total_mb = int(pynvml.nvmlDeviceGetMemoryInfo(self.h).total // MB)
        self._util_supported = True

    def read(self) -> tuple[int, Optional[int]]:
        free = int(self.nv.nvmlDeviceGetMemoryInfo(self.h).free // MB)
        util: Optional[int] = None
        if self._util_supported:
            try:
                util = int(self.nv.nvmlDeviceGetUtilizationRates(self.h).gpu)
            except self.nv.NVMLError:
                self._util_supported = False  # e.g. some WSL2 / vGPU setups
        return free, util

    def process_mem(self) -> dict[int, int]:
        out: dict[int, int] = {}
        for fn_name in ("nvmlDeviceGetComputeRunningProcesses", "nvmlDeviceGetGraphicsRunningProcesses"):
            fn = getattr(self.nv, fn_name, None)
            if fn is None:
                continue
            try:
                procs = fn(self.h)
            except self.nv.NVMLError:
                continue
            for p in procs:
                used = getattr(p, "usedGpuMemory", None)  # None under WDDM
                if used is not None:
                    out[int(p.pid)] = max(out.get(int(p.pid), 0), int(used // MB))
        return out

    def job_env(self) -> dict[str, str]:
        # NVML numbers GPUs in PCI bus order; make CUDA use the same order.
        return {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(self.index)}

    def display_active(self) -> Optional[bool]:
        try:
            return bool(self.nv.nvmlDeviceGetDisplayActive(self.h))
        except Exception:
            return None

    def close(self) -> None:
        try:
            self.nv.nvmlShutdown()
        except Exception:
            pass


class AmdBackend:
    """AMD ROCm through amdsmi. EXPERIMENTAL: written against the ROCm 6.x API,
    not yet tested on hardware. Field names changed between ROCm releases, so
    every read is defensive."""

    vendor = "amd"

    def __init__(self, index: int = 0) -> None:
        try:
            import amdsmi
        except ImportError as e:
            raise BackendError("amdsmi not found (ships with ROCm 6+; pip install amdsmi)") from e
        self.a = amdsmi
        self.index = index
        try:
            amdsmi.amdsmi_init()
            handles = amdsmi.amdsmi_get_processor_handles()
        except Exception as e:
            raise BackendError(f"amdsmi init failed: {e}") from e
        if not 0 <= index < len(handles):
            raise BackendError(f"AMD GPU index {index} not found ({len(handles)} GPU(s))")
        self.h = handles[index]
        self.name = "AMD GPU"
        try:
            info = amdsmi.amdsmi_get_gpu_asic_info(self.h)
            self.name = info.get("market_name") or self.name
        except Exception:
            pass
        self.total_mb = int(self._vram()[0])

    def _vram(self) -> tuple[float, float]:
        v = self.a.amdsmi_get_gpu_vram_usage(self.h)  # MB
        return float(v["vram_total"]), float(v["vram_used"])

    def read(self) -> tuple[int, Optional[int]]:
        total, used = self._vram()
        util: Optional[int] = None
        try:
            act = self.a.amdsmi_get_gpu_activity(self.h)
            g = act.get("gfx_activity")
            if isinstance(g, (int, float)):
                util = int(g)
        except Exception:
            pass
        return int(total - used), util

    def process_mem(self) -> dict[int, int]:
        out: dict[int, int] = {}
        try:
            procs = self.a.amdsmi_get_gpu_process_list(self.h)
        except Exception:
            return out
        for p in procs or []:
            try:
                info = p if isinstance(p, dict) else self.a.amdsmi_get_gpu_process_info(self.h, p)
                pid = int(info["pid"])
                mem = info.get("memory_usage", {}).get("vram_mem")
                if mem is None:
                    mem = info.get("mem", 0)
                out[pid] = int(mem) // MB
            except Exception:
                continue
        return out

    def job_env(self) -> dict[str, str]:
        return {"HIP_VISIBLE_DEVICES": str(self.index)}

    def display_active(self) -> Optional[bool]:
        return None

    def close(self) -> None:
        try:
            self.a.amdsmi_shut_down()
        except Exception:
            pass


BACKENDS = {"nvidia": NvidiaBackend, "amd": AmdBackend}


def open_backend(kind: str = "auto", index: int = 0):
    """Open the requested backend. 'auto' tries NVIDIA, then AMD."""
    if kind != "auto":
        if kind not in BACKENDS:
            raise BackendError(f"unknown backend {kind!r}; choose auto, {', '.join(BACKENDS)}")
        return BACKENDS[kind](index)
    errors = []
    for name, cls in BACKENDS.items():
        try:
            return cls(index)
        except BackendError as e:
            errors.append(f"{name}: {e}")
    raise BackendError("no supported GPU found.\n  " + "\n  ".join(errors))
