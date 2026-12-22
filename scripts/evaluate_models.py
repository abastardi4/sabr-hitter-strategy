"""Thin entry point for the run package stage."""

import sys
from sabr_strategy.cli import main

if __name__ == "__main__":
    main(["run", *sys.argv[1:]])
