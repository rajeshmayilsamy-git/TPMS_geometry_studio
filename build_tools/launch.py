"""Entry point of the packed program."""
import multiprocessing
import sys

from tpms_portable.__main__ import main

if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main() or 0)
