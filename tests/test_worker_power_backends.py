import pytest

from gpuq.power import KeepAwake
from gpuq.worker import Job


def test_worker_sees_flag_file(tmp_path, monkeypatch):
    monkeypatch.setenv("JOB_CKPT_DIR", str(tmp_path))
    monkeypatch.delenv("JOB_PREEMPT_FLAG", raising=False)
    monkeypatch.delenv("JOB_ID", raising=False)
    job = Job(apply_vram_cap=False, report_vram=False, flag_check_interval=0)
    assert not job.preempt_requested
    (tmp_path / "PREEMPT").write_text("preempt")
    assert job.preempt_requested


def test_keep_awake_toggles_without_error():
    k = KeepAwake(enabled=True)
    k.set(True)
    k.set(False)
    assert not k.active


def test_nvidia_backend_read_only():
    """Read-only NVML query on a real NVIDIA GPU, if there is one. No allocation."""
    from gpuq.backends import BackendError, NvidiaBackend
    try:
        b = NvidiaBackend(0)
    except BackendError as e:
        pytest.skip(f"no NVIDIA GPU / NVML: {e}")
    try:
        free, util = b.read()
        assert b.total_mb > 0 and 0 <= free <= b.total_mb
        assert util is None or 0 <= util <= 100
        assert isinstance(b.process_mem(), dict)
        assert b.job_env()["CUDA_VISIBLE_DEVICES"] == "0"
    finally:
        b.close()
