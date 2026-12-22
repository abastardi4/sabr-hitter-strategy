"""Thin entry point for the render package stage."""

import sys
from sabr_strategy.cli import main

if __name__ == "__main__":
    main(["render", *sys.argv[1:]])
