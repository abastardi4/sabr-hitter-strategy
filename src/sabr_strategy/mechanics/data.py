"""Create a hash-identified league mechanics input without inventing provenance."""

from pathlib import Path
import pandas as pd
from ..data import sha256_file, atomic_json, atomic_parquet

FIELDS = "game_pk game_date game_type at_bat_number pitch_number batter description balls strikes stand p_throws pitch_type plate_x plate_z sz_top sz_bot release_speed pfx_x pfx_z bat_speed swing_length attack_angle launch_speed launch_angle bb_type".split()


def prepare_mechanics(source, output):
    source, output = Path(source), Path(output)
    if output.exists():
        raise FileExistsError("Choose a new input release path")
    frame = pd.read_parquet(source, columns=FIELDS)
    frame = frame[frame.game_type.eq("R")].copy()
    frame["game_date"] = pd.to_datetime(frame.game_date)
    frame = frame[frame.game_date.dt.year.isin([2024, 2025])]
    key = ["game_pk", "at_bat_number", "pitch_number"]
    if frame[key].isna().any().any() or frame.duplicated(key).any():
        raise ValueError("Missing or duplicate pitch identity")
    if not frame.strikes.isin([0, 1, 2]).all() or not frame.balls.isin([0, 1, 2, 3]).all():
        raise ValueError("invalid pre-pitch count")
    frame = frame.sort_values(key).reset_index(drop=True)
    atomic_parquet(frame, output, compression="zstd")
    receipt = {
        "population": "all_batters_regular_season_2024_2025",
        "source_archive_sha256": sha256_file(source),
        "source_query": None,
        "retrieved_at_utc": None,
        "provenance_status": "Preserved local Statcast archive; original query and acquisition date unknown.",
        "output_sha256": sha256_file(output),
        "rows": len(frame),
        "columns": list(frame),
        "rows_by_year": {
            str(k): int(v) for k, v in frame.groupby(frame.game_date.dt.year).size().items()
        },
        "missing_fraction": frame.isna().mean().to_dict(),
    }
    atomic_json(output.with_suffix(".json"), receipt)
    return receipt
