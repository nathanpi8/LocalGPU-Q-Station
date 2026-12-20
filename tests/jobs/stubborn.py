"""Test job that ignores stop requests, so the daemon must kill it."""
import os
import signal
import time

sig = getattr(signal, "SIGBREAK", None) if os.name == "nt" else signal.SIGTERM
if sig is not None:
    signal.signal(sig, lambda *a: print("stop signal ignored", flush=True))
print("stubborn started", flush=True)
time.sleep(120)
