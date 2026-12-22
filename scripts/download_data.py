"""Thin entry point for the acquire package stage."""

import sys
from sabr_strategy.cli import main

if __name__ == "__main__":
    main(["acquire", *sys.argv[1:]])
