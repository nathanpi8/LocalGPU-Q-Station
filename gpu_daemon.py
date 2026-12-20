"""Run the LocalGPU-Q-Station daemon from a clone without installing: python gpu_daemon.py ...
Same as the `gpuq-daemon` command after `pip install .`"""
import sys

from gpuq.daemon import main

if __name__ == "__main__":
    sys.exit(main())
