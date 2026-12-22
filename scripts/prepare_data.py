"""Thin entry point for the prepare package stage."""

import sys
from sabr_strategy.cli import main

if __name__ == "__main__":
    main(["prepare", *sys.argv[1:]])
