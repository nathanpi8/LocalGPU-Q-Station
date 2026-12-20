"""Keep the computer awake while jobs run, and allow sleep again when idle.

Windows: SetThreadExecutionState (must be called from the daemon's loop thread).
Linux:   a `systemd-inhibit ... sleep infinity` child process, if systemd is present.
macOS:   a `caffeinate -i` child process.
Failures are logged once and ignored: keeping awake is a convenience.
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
from typing import Optional

log = logging.getLogger("gpuq")

_ES_CONTINUOUS = 0x80000000
_ES_SYSTEM_REQUIRED = 0x00000001


class KeepAwake:
    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self.active = False
        self._proc: Optional[subprocess.Popen] = None
        self._warned = False

    def set(self, want: bool) -> None:
        if not self.enabled or want == self.active:
            return
        try:
            if os.name == "nt":
                import ctypes

                flags = _ES_CONTINUOUS | (_ES_SYSTEM_REQUIRED if want else 0)
                if not ctypes.windll.kernel32.SetThreadExecutionState(flags):
                    raise OSError("SetThreadExecutionState failed")
            elif want:
                cmd = None
                if sys.platform == "darwin" and shutil.which("caffeinate"):
                    cmd = ["caffeinate", "-i"]
                elif shutil.which("systemd-inhibit"):
                    cmd = ["systemd-inhibit", "--what=sleep:idle", "--who=gpuq",
                           "--why=GPU jobs running", "--mode=block", "sleep", "infinity"]
                if cmd is None:
                    raise OSError("no caffeinate or systemd-inhibit found")
                self._proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            elif self._proc is not None:
                self._proc.terminate()
                self._proc.wait(5)
                self._proc = None
            self.active = want
            log.info("keep-awake %s", "ON (jobs running)" if want else "OFF (idle)")
        except Exception as e:
            if not self._warned:
                self._warned = True
                log.warning("keep-awake not available: %s", e)
            self.enabled = False

    def close(self) -> None:
        self.set(False)
