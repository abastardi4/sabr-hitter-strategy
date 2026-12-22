#!/usr/bin/env python3
"""Acquire pinned official histories and validate canonical baseball tables."""

from __future__ import annotations
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sabr_strategy.data import (
    acquire_retrosheet,
    acquire_player_crosswalk,
    acquire_rule_metadata,
    create_input_catalog,
    prepare_histories,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--years", type=int, nargs="+", default=list(range(2015, 2026)))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--acquire-only", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument(
        "--metadata-dir",
        type=Path,
        help="Retained official raw event ZIPs, used only for rule/substitution metadata",
    )
    parser.add_argument(
        "--crosswalk-commit", help="Immutable Chadwick commit SHA; download ID crosswalk"
    )
    parser.add_argument("--crosswalk-only", action="store_true")
    parser.add_argument(
        "--verify-rule-metadata",
        action="store_true",
        help="Verify retained raw-event archives; no acquisition URL is inferred",
    )
    parser.add_argument(
        "--expected-input-catalog",
        type=Path,
        help="Require pinned rule-archive hashes; fail if the public release changed",
    )
    args = parser.parse_args()
    args.root = args.root.resolve()
    if args.verify_rule_metadata:
        acquire_rule_metadata(
            args.root, workers=args.workers, expected_catalog=args.expected_input_catalog
        )
    if args.crosswalk_only or args.crosswalk_commit:
        acquire_player_crosswalk(args.root, workers=args.workers, commit=args.crosswalk_commit)
    if args.crosswalk_only:
        return
    if not args.prepare_only:
        acquire_retrosheet(args.root, args.years, workers=args.workers)
    if not args.acquire_only:
        metadata = args.metadata_dir or args.root / "data/raw/retrosheet_rules"
        if not list(metadata.glob("*.zip")):
            parser.error("--metadata-dir must contain the retained official rule/event archives")
        prepare_histories(args.root, args.years, metadata_dir=metadata)
    create_input_catalog(args.root)


if __name__ == "__main__":
    main()
