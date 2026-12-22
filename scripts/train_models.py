"""Thin entry point for the fit package stage."""

import sys
from sabr_strategy.cli import main

if __name__ == "__main__":
    main(["fit", *sys.argv[1:]])
