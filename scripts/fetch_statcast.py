#!/usr/bin/env python3
"""Download a fresh Statcast extract; preserved releases remain hash identified."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2024-03-15")
    parser.add_argument("--end", default="2025-11-01")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Choose a new release path: {args.output}")
    from pybaseball import statcast

    frame = statcast(start_dt=args.start, end_dt=args.end, parallel=False, verbose=True)
    if frame.empty:
        raise ValueError("Statcast returned no observations")
    key = ["game_pk", "at_bat_number", "pitch_number"]
    if frame[key].isna().any().any() or frame.duplicated(key).any():
        raise ValueError("Source pitch identifiers are missing or duplicated")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(args.output, index=False, compression="zstd")
    record = {
        "source": "MLB Baseball Savant via pybaseball 2.2.7",
        "query": {"start_dt": args.start, "end_dt": args.end, "parallel": False},
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "rows": len(frame),
        "columns": list(frame.columns),
        "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "release_note": "Upstream tracking and scoring revisions can change fresh extracts; this file defines its own release.",
    }
    args.output.with_suffix(args.output.suffix + ".json").write_text(
        json.dumps(record, indent=2) + "\n"
    )
    print(json.dumps({"rows": len(frame), "sha256": record["sha256"]}, indent=2))


if __name__ == "__main__":
    main()
