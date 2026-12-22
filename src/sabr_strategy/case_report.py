"""Compatibility entry point for the current static research report."""

from .visualization.report import render


def build_case_report(root, run_id="strategy-v5"):
    return render(root, run_id)
