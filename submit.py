"""Run the LocalGPU-Q-Station CLI from a clone without installing: python submit.py ...
Same as the `gpuq` command after `pip install .`"""
import sys

from gpuq.cli import main

if __name__ == "__main__":
    sys.exit(main())
