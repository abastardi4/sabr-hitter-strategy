"""Versioned pitch snapshots and identity-checked game/turn linkage.

Linkage may inspect observed outcomes to verify record identity. Those fields
are never model predictors or eligibility inputs. The opportunity population
comes from verified turn starts, including starts without a matched pitch row.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .data import atomic_json, atomic_parquet, sha256_file

PITCH_COLUMNS = [
    "game_pk",
    "game_date",
    "game_type",
    "home_team",
    "away_team",
    "at_bat_number",
    "pitch_number",
    "batter",
    "pitcher",
    "inning_topbot",
    "inning",
    "outs_when_up",
    "on_1b",
    "on_2b",
    "on_3b",
    "bat_score",
    "fld_score",
    "home_score",
    "away_score",
    "post_home_score",
    "post_away_score",
    "events",
    "description",
    "balls",
    "strikes",
    "stand",
    "p_throws",
    "pitch_type",
    "release_speed",
    "plate_x",
    "plate_z",
    "sz_top",
    "sz_bot",
    "pfx_x",
    "pfx_z",
    "release_spin_rate",
    "bat_speed",
    "swing_length",
    "attack_angle",
    "launch_speed",
    "launch_angle",
    "bb_type",
    "hc_x",
    "hc_y",
]
TEAM_ALIASES = {
    "LAA": "ANA",
    "LAD": "LAN",
    "SD": "SDN",
    "SF": "SFN",
    "TB": "TBA",
    "KC": "KCA",
    "CWS": "CHA",
    "CHC": "CHN",
    "STL": "SLN",
    "WSH": "WAS",
    "NYY": "NYA",
    "NYM": "NYN",
    "AZ": "ARI",
    "ATH": "OAK",
}


def club(code: str) -> str:
    value = str(code).upper()
    return TEAM_ALIASES.get(value, value)


def prepare_pitch_snapshot(root: Path, source: Path, cohort: dict[str, int]) -> dict:
    """Preserve every regular-season cohort pitch in an explicit column extract."""
    fields = set(pq.read_schema(source).names)
    missing = set(PITCH_COLUMNS) - fields
    if missing:
        raise ValueError(f"Missing required pitch columns: {sorted(missing)}")
    d = pd.read_parquet(source, columns=PITCH_COLUMNS)
    key = ["game_pk", "at_bat_number", "pitch_number"]
    if d[key].isna().any().any() or d.duplicated(key).any():
        raise ValueError("Source pitch key must be complete and unique")
    source_rows = len(d)
    d["game_date"] = pd.to_datetime(d.game_date, errors="raise").dt.normalize()
    types = {str(k): int(v) for k, v in d.game_type.value_counts().items()}
    regular = d[d.game_type.eq("R")].copy()
    if not len(regular):
        raise ValueError("No regular-season pitch observations")
    games = regular.groupby("game_pk", as_index=False).agg(
        game_date=("game_date", "first"),
        home_team=("home_team", "first"),
        away_team=("away_team", "first"),
        final_home_score=("post_home_score", "max"),
        final_away_score=("post_away_score", "max"),
        source_pitch_rows=("pitch_number", "size"),
    )
    games["home_club"] = games.home_team.map(club)
    games["away_club"] = games.away_team.map(club)
    output = root / "data/processed"
    output.mkdir(parents=True, exist_ok=True)
    games.to_csv(output / "statcast_games.csv", index=False)
    names = {int(v): k for k, v in cohort.items()}
    pitches = regular[regular.batter.isin(names)].copy()
    pitches["hitter_name"] = pitches.batter.map(names)
    pitches["year"] = pitches.game_date.dt.year.astype("int16")
    pitches = pitches.sort_values(key).reset_index(drop=True)
    coverage = pd.crosstab(pitches.batter, pitches.year)
    if (
        set(coverage.index.astype(int)) != set(names)
        or not {2024, 2025} <= set(coverage.columns)
        or (coverage[[2024, 2025]] <= 0).any().any()
    ):
        raise ValueError("All 27 case hitters must have both source seasons")
    files = []
    for year, frame in pitches.groupby("year"):
        path = output / f"pitches_{int(year)}.parquet"
        atomic_parquet(frame.reset_index(drop=True), path)
        files.append(
            {"path": str(path.relative_to(root)), "rows": len(frame), "sha256": sha256_file(path)}
        )
    record = {
        "schema_version": "1.0",
        "prepared_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "MLB Baseball Savant / Statcast provided source extract",
        "source_filename": source.name,
        "source_sha256": sha256_file(source),
        "source_rows": source_rows,
        "source_game_type_rows": types,
        "upstream_original_query": None,
        "upstream_query_note": "Original query parameters are not embedded in the supplied source. Included filtered snapshots and hashes define the training release; fetch_statcast.py records queries for fresh releases.",
        "filters": {
            "game_type": "R",
            "batter_ids": sorted(names),
            "drop_event_rows": False,
            "deduplication": "Fail on duplicate compound pitch keys; never keep an arbitrary row.",
        },
        "retained_columns": list(pitches.columns),
        "regular_source_rows": len(regular),
        "cohort_pitch_rows": len(pitches),
        "cohort_nonnull_event_rows": int(pitches.events.notna().sum()),
        "files": files,
        "date_range": [str(pitches.game_date.min().date()), str(pitches.game_date.max().date())],
    }
    atomic_json(output / "pitch_provenance.json", record)
    return record


def _result(value: str) -> str:
    mapping = {
        "strikeout_safe": "strikeout",
        "strikeout_double_play": "strikeout",
        "home_run": "home_run",
        "walk": "walk",
        "intent_walk": "intentional_walk",
        "hit_by_pitch": "hit_by_pitch",
        "catcher_interf": "interference",
        "field_out": "out",
        "force_out": "out",
        "sac_fly_double_play": "sac_fly",
        "grounded_into_double_play": "grounded_into_double_play",
        "double_play": "other_double_play",
        "field_error": "reached_on_error",
        "fielders_choice_out": "fielders_choice",
        "sac_bunt_double_play": "sac_bunt",
    }
    return mapping.get(str(value), str(value))


def compatible_result(source, official):
    """Verify compatible scoring taxonomies without changing either source."""
    if str(source) == "double_play":
        return str(official) in {"other_double_play", "grounded_into_double_play"}
    return _result(source) == _result(official)


def link_pitch_histories(root: Path, years=(2024, 2025)) -> dict:
    """Link games with clubs/date/scores, then monotone batter/inning turn identity."""
    p = root / "data/processed"
    games = pd.read_parquet(p / "games.parquet")
    games = games[games.game_type.eq("regular")].copy()
    games["home_club"] = games.home_team.map(club)
    games["away_club"] = games.away_team.map(club)
    sg = pd.read_csv(p / "statcast_games.csv", parse_dates=["game_date"])
    cross = pd.read_csv(p / "player_crosswalk.csv", dtype={"retro_id": str, "mlbam_id": "int64"})
    ids = cross.set_index("retro_id").mlbam_id
    config = json.loads((root / "config.json").read_text())
    cohort = {int(v): k for k, v in config["cohort"].items()}
    turns = pd.concat([pd.read_parquet(p / f"turns_{y}.parquet") for y in years], ignore_index=True)
    turns["batter_mlbam"] = turns.batter_id.map(ids).astype("Int64")
    turns["pitcher_mlbam"] = turns.pitcher_id.map(ids).astype("Int64")
    turns["final_batter_mlbam"] = turns.final_batter_id.map(ids).astype("Int64")
    turns["hitter_name"] = turns.batter_mlbam.map(cohort)
    cohort_turns = turns[turns.batter_mlbam.isin(cohort) & turns.game_id.isin(games.game_id)].copy()
    if set(cohort_turns.batter_mlbam.astype(int)) != set(cohort):
        raise ValueError("The ID crosswalk must retain every case hitter")
    games_by_clubs = {key: frame for key, frame in games.groupby(["home_club", "away_club"])}
    links = []
    for row in sg.itertuples(index=False):
        candidates = games_by_clubs.get((row.home_club, row.away_club))
        if candidates is None:
            candidates = games.iloc[0:0]
        date = pd.Timestamp(row.game_date).normalize()
        candidates = candidates[
            (pd.to_datetime(candidates.game_start_date).dt.normalize().eq(date))
            | (pd.to_datetime(candidates.completion_date).dt.normalize().eq(date))
        ]
        same_score = candidates[
            candidates.reference_home_score.eq(row.final_home_score)
            & candidates.reference_away_score.eq(row.final_away_score)
        ]
        if len(same_score) == 1:
            game = same_score.iloc[0]
            links.append(
                {
                    "game_pk": int(row.game_pk),
                    "game_id": game.game_id,
                    "game_link_status": "matched"
                    if game.accepted
                    else "quarantined_reference_game",
                    "reference_game_accepted": bool(game.accepted),
                    "candidate_games": len(candidates),
                    "date": str(date.date()),
                    "reference_score_verified": True,
                }
            )
        else:
            links.append(
                {
                    "game_pk": int(row.game_pk),
                    "game_id": None,
                    "game_link_status": "ambiguous_game"
                    if len(same_score) > 1
                    else "unmatched_game_or_score",
                    "reference_game_accepted": False,
                    "candidate_games": len(candidates),
                    "date": str(date.date()),
                    "reference_score_verified": False,
                }
            )
    game_links = pd.DataFrame(links)
    available = pd.concat(
        [pd.to_datetime(games.game_start_date), pd.to_datetime(games.completion_date)], axis=1
    ).max(axis=1)
    game_links["analysis_game_date"] = game_links.game_id.map(
        pd.Series(available.to_numpy(), index=games.game_id)
    )
    if game_links.loc[game_links.game_id.notna(), "game_id"].duplicated().any():
        raise ValueError("Multiple Statcast games mapped to one Retrosheet game")
    game_links.to_csv(p / "game_linkage.csv", index=False)
    turn_links = []
    t_by_game = {
        gid: frame.sort_values("turn_number") for gid, frame in cohort_turns.groupby("game_id")
    }
    all_t_by_game = {
        gid: frame.sort_values("turn_number") for gid, frame in turns.groupby("game_id")
    }
    for year in years:
        pitch = pd.read_parquet(p / f"pitches_{year}.parquet")
        pitch = pitch.drop(
            columns=[
                c
                for c in [
                    "game_id",
                    "game_link_status",
                    "reference_game_accepted",
                    "analysis_game_date",
                    "turn_id",
                    "turn_link_status",
                    "first_pitch_vs_turn_start_mismatch",
                ]
                if c in pitch
            ]
        )
        pitch = pitch.merge(
            game_links[
                [
                    "game_pk",
                    "game_id",
                    "game_link_status",
                    "reference_game_accepted",
                    "analysis_game_date",
                ]
            ],
            on="game_pk",
            how="left",
            validate="many_to_one",
        )
        # first() skips nulls, so use actual first rows for start-state fields.
        first_rows = pitch.sort_values(
            ["game_pk", "at_bat_number", "pitch_number"]
        ).drop_duplicates(["game_pk", "at_bat_number"], keep="first")
        last_rows = pitch.sort_values(["game_pk", "at_bat_number", "pitch_number"]).drop_duplicates(
            ["game_pk", "at_bat_number"], keep="last"
        )
        terminal = last_rows.set_index(["game_pk", "at_bat_number"])
        for game_pk, opportunities in first_rows.groupby("game_pk", sort=True):
            previous = 0
            for row in opportunities.sort_values("at_bat_number").itertuples(index=False):
                available = t_by_game.get(row.game_id, cohort_turns.iloc[0:0])
                bottom = int(str(row.inning_topbot) == "Bot")
                available = available[
                    (available.turn_number > previous)
                    & available.inning.eq(int(row.inning))
                    & available.bottom.eq(bottom)
                    & available.batter_mlbam.eq(int(row.batter))
                ]
                end = terminal.loc[(game_pk, row.at_bat_number)]
                source_event = str(end.events) if pd.notna(end.events) else ""
                compatible = (
                    available[
                        available.primary_outcome.map(
                            lambda value: compatible_result(source_event, value)
                        )
                    ]
                    if source_event
                    else available
                )
                if len(compatible):
                    available = compatible
                replacement = False
                if not len(available):
                    candidates = all_t_by_game.get(row.game_id, turns.iloc[0:0])
                    candidates = candidates[
                        (candidates.turn_number > previous)
                        & candidates.inning.eq(int(row.inning))
                        & candidates.bottom.eq(bottom)
                        & candidates.final_batter_mlbam.eq(int(row.batter))
                        & ~candidates.batter_mlbam.eq(int(row.batter))
                    ]
                    if source_event:
                        candidates = candidates[
                            candidates.primary_outcome.map(
                                lambda value: compatible_result(source_event, value)
                            )
                        ]
                    if len(candidates) == 1:
                        available = candidates
                        replacement = True
                status = "unmatched_turn"
                official_id = None
                official_n = None
                mismatch = None
                outcome_match = None
                if len(available):
                    # Ordered sequence is the tie-breaker, never a name-only join.
                    official = available.iloc[0]
                    previous = int(official.turn_number)
                    official_id = official.turn_id
                    official_n = previous
                    base = (
                        int(pd.notna(row.on_1b))
                        + 2 * int(pd.notna(row.on_2b))
                        + 4 * int(pd.notna(row.on_3b))
                    )
                    home_diff = int(row.home_score) - int(row.away_score)
                    mismatch = bool(
                        base != official.bases
                        or int(row.outs_when_up) != official.outs
                        or home_diff != official.score_diff
                    )
                    outcome_match = compatible_result(source_event, official.primary_outcome)
                    status = (
                        "matched"
                        if outcome_match or (not bool(official.completes_pa))
                        else "outcome_disagreement"
                    )
                    if not source_event and bool(official.batter_substitution):
                        status = "matched_initial_batter_segment"
                        outcome_match = None
                    if replacement:
                        status = "matched_replacement_batter_segment"
                turn_links.append(
                    {
                        "game_pk": int(game_pk),
                        "at_bat_number": int(row.at_bat_number),
                        "game_id": row.game_id,
                        "turn_id": official_id,
                        "turn_number": official_n,
                        "batter_mlbam": int(row.batter),
                        "turn_link_status": status,
                        "first_pitch_vs_turn_start_mismatch": mismatch,
                        "outcome_verified": outcome_match,
                        "source_event": source_event,
                        "reference_game_accepted": bool(row.reference_game_accepted)
                        if pd.notna(row.reference_game_accepted)
                        else False,
                    }
                )
        own_links = pd.DataFrame(turn_links)
        own_links = own_links[own_links.game_pk.isin(pitch.game_pk.unique())]
        pitch = pitch.merge(
            own_links[
                [
                    "game_pk",
                    "at_bat_number",
                    "turn_id",
                    "turn_link_status",
                    "first_pitch_vs_turn_start_mismatch",
                ]
            ],
            on=["game_pk", "at_bat_number"],
            how="left",
            validate="many_to_one",
        )
        atomic_parquet(pitch, p / f"pitches_{year}.parquet")
    links = pd.DataFrame(turn_links)
    if links.loc[links.turn_id.notna(), "turn_id"].duplicated().any():
        raise ValueError("Multiple pitch PAs map to one official turn")
    links.to_csv(p / "turn_linkage.csv", index=False)
    linked = links[links.turn_id.notna()]
    cohort_turns = cohort_turns.merge(
        linked[
            [
                "turn_id",
                "game_pk",
                "at_bat_number",
                "turn_link_status",
                "first_pitch_vs_turn_start_mismatch",
            ]
        ],
        on="turn_id",
        how="left",
        validate="one_to_one",
    )
    cohort_turns["pitch_linked"] = cohort_turns.turn_link_status.isin(
        ["matched", "matched_initial_batter_segment"]
    )
    snapshots = pd.concat(
        [pd.read_parquet(p / f"pitches_{year}.parquet") for year in years], ignore_index=True
    )
    evidence = whole_turn_pitch_evidence(cohort_turns, snapshots)
    cohort_turns = cohort_turns.drop(
        columns=[c for c in evidence if c != "turn_id" and c in cohort_turns]
    ).merge(evidence, on="turn_id", validate="one_to_one")
    cohort_turns["pitchless_intentional_walk"] = cohort_turns.administrative_only_ibb
    atomic_parquet(cohort_turns, p / "cohort_turns.parquet")
    audit = []
    for year in years:
        events = pd.read_parquet(p / f"events_{year}.parquet")
        audit.append(events[events.turn_id.isin(cohort_turns.turn_id)])
    audit = pd.concat(audit, ignore_index=True).merge(
        cohort_turns[
            [
                "turn_id",
                "batter_mlbam",
                "pitcher_mlbam",
                "hitter_name",
                "pitch_linked",
                "game_pk",
                "at_bat_number",
            ]
        ],
        on="turn_id",
        how="left",
        validate="many_to_one",
    )
    atomic_parquet(audit, p / "event_audit.parquet")
    record = {
        "schema_version": "1.0",
        "identity_method": "Pinned RetroID/MLBAM crosswalk; normalized clubs/date/reference final scores; ordered batter/inning/half and outcome identity verification.",
        "eligibility_source": "Verified official turn-start population, independent of terminal pitch matching.",
        "game_status_counts": game_links.game_link_status.value_counts().to_dict(),
        "pitch_turn_status_counts": links.turn_link_status.value_counts().to_dict(),
        "first_pitch_vs_turn_start_mismatches": int(
            links.first_pitch_vs_turn_start_mismatch.eq(True).sum()
        ),
        "cohort_turn_starts": len(cohort_turns),
        "eligible_cohort_turn_starts": int(cohort_turns.eligible_start.sum()),
        "eligible_starts_without_matched_pitch": int(
            (cohort_turns.eligible_start & ~cohort_turns.pitch_linked).sum()
        ),
        "cohort_hitters": int(cohort_turns.batter_mlbam.nunique()),
        "all_starts_retained_when_unlinked": True,
    }
    atomic_json(p / "linkage_validation.json", record)
    provenance_file = p / "pitch_provenance.json"
    provenance = json.loads(provenance_file.read_text())
    for item in provenance["files"]:
        item.setdefault("column_extract_sha256", item["sha256"])
        item["sha256"] = sha256_file(root / item["path"])
        item["linkage_fields_added"] = True
    atomic_json(provenance_file, provenance)
    return record


def whole_turn_pitch_evidence(turns, pitches):
    """Retrospective whole-turn evidence; never use this to select a turn.

    Typed nonadministrative pitches with speed establish tracked evidence.
    All linked rows must be administrative to establish administrative-only.
    Missing or mixed untyped evidence remains unknown, including absent links.
    """
    valid = pitches.loc[pitches.reference_game_accepted.eq(True) & pitches.game_type.eq("R")].copy()
    key = ["game_pk", "at_bat_number", "pitch_number"]
    if valid.duplicated(key).any():
        raise ValueError("duplicate pitch keys")
    valid["administrative"] = valid.description.isin(["automatic_ball", "automatic_strike"])
    valid["tracked"] = (
        (~valid.administrative) & valid.pitch_type.notna() & valid.release_speed.notna()
    )
    counts = valid.groupby("turn_id").agg(
        linked_pitch_rows=("description", "size"),
        administrative_rows=("administrative", "sum"),
        tracked_pitch_rows=("tracked", "sum"),
    )
    result = turns[["turn_id"]].merge(counts, on="turn_id", how="left", validate="one_to_one")
    result["whole_turn_pitch_evidence"] = np.select(
        [
            result.tracked_pitch_rows.gt(0),
            result.linked_pitch_rows.gt(0)
            & result.administrative_rows.eq(result.linked_pitch_rows),
        ],
        ["tracked_pitch", "administrative_only"],
        default="unresolved",
    )
    result["administrative_only_ibb"] = pd.Series(pd.NA, index=result.index, dtype="boolean")
    ibb = turns.set_index("turn_id").iw.reindex(result.turn_id).eq(1).to_numpy()
    result.loc[~ibb, "administrative_only_ibb"] = False
    result.loc[
        ibb & result.whole_turn_pitch_evidence.eq("administrative_only"), "administrative_only_ibb"
    ] = True
    result.loc[
        ibb & result.whole_turn_pitch_evidence.eq("tracked_pitch"), "administrative_only_ibb"
    ] = False
    return result
