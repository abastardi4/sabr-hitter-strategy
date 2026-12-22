"""Compatibility entry point for pure report rendering."""

from .visualization.report import render


def build_report(root, run_id="strategy-v5"):
    return render(root, run_id)
