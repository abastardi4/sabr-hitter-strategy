"""Pinned official play acquisition and explicit, validated baseball histories.

The Retrosheet parsed play release supplies state transitions. This module never
parses event strings to infer outs or runner destinations. Raw event archives are
used only for scheduling, substitution, runner-adjustment and source metadata.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import shutil
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import requests

SOURCE_BASE = "https://www.retrosheet.org"
PRIMARY_RESULTS = [
    "single",
    "double",
    "triple",
    "hr",
    "sh",
    "sf",
    "hbp",
    "walk",
    "k",
    "xi",
    "roe",
    "fc",
    "othout",
    "noout",
]
REQUIRED_PLAY_COLUMNS = {
    "gid",
    "pn",
    "event",
    "inning",
    "top_bot",
    "vis_home",
    "score_v",
    "score_h",
    "outs_pre",
    "outs_post",
    "runs",
    "pa",
    "batter",
    "pitcher",
    "lp",
    "date",
    "gametype",
    "br1_pre",
    "br2_pre",
    "br3_pre",
    "br1_post",
    "br2_post",
    "br3_post",
    "run_b",
    "run1",
    "run2",
    "run3",
    "k_safe",
    *PRIMARY_RESULTS,
}
NUMERIC_PLAY_COLUMNS = {
    "pn",
    "inning",
    "top_bot",
    "vis_home",
    "score_v",
    "score_h",
    "outs_pre",
    "outs_post",
    "runs",
    "pa",
    "ab",
    "lp",
    "balls",
    "strikes",
    "bip",
    "bunt",
    "ground",
    "fly",
    "line",
    "iw",
    "gdp",
    "othdp",
    "tp",
    "k_safe",
    *PRIMARY_RESULTS,
    *["po" + str(i) for i in range(10)],
    *["brout" + x for x in ["_b", "1", "2", "3"]],
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def atomic_parquet(frame: pd.DataFrame, path: Path, *, compression="snappy", **kwargs) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    frame.to_parquet(temp, index=False, compression=compression, **kwargs)
    temp.replace(path)


def download_source(url: str, destination: Path, *, retries: int = 3) -> dict:
    """Fetch with verified TLS; preserve HTTP provenance and ZIP integrity.

    A cached file requires its sidecar hash to match. Existing unmanifested files
    are an error. There is no unverified-TLS or alternate-source fallback.
    """
    sidecar = destination.with_suffix(destination.suffix + ".json")
    if destination.exists():
        if not sidecar.exists():
            raise ValueError(f"Unmanifested existing input: {destination}")
        record = json.loads(sidecar.read_text())
        if record["source_url"] != url or record["sha256"] != sha256_file(destination):
            raise ValueError(f"Cached source hash/URL mismatch: {destination}")
        return record
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            with requests.get(url, stream=True, timeout=(30, 180)) as response:
                response.raise_for_status()
                with temporary.open("wb") as stream:
                    for block in response.iter_content(1024 * 1024):
                        stream.write(block)
                if destination.suffix.lower() == ".zip":
                    with zipfile.ZipFile(temporary) as archive:
                        if archive.testzip() is not None:
                            raise ValueError(f"Corrupt ZIP: {url}")
                        members = [
                            {"name": item.filename, "bytes": item.file_size}
                            for item in archive.infolist()
                        ]
                else:
                    members = []
                record = {
                    "source_url": url,
                    "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
                    "http_last_modified": response.headers.get("Last-Modified"),
                    "http_etag": response.headers.get("ETag"),
                    "bytes": temporary.stat().st_size,
                    "sha256": sha256_file(temporary),
                    "members": members,
                    "attempt": attempt,
                }
                temporary.replace(destination)
                atomic_json(sidecar, record)
                return record
        except requests.RequestException, zipfile.BadZipFile, OSError:
            temporary.unlink(missing_ok=True)
            if attempt == retries:
                raise
            time.sleep(min(2**attempt, 8))
    raise RuntimeError("Unreachable acquisition state")


def acquire_retrosheet(root: Path, years: Iterable[int], *, workers: int = 4) -> dict:
    tasks = []
    for year in sorted(set(years)):
        for kind, suffix, url in [
            ("plays", "plays", f"{SOURCE_BASE}/downloads/plays/{year}plays.zip"),
            ("gamelogs", "gamelogs", f"{SOURCE_BASE}/gamelogs/gl{year}.zip"),
        ]:
            tasks.append((year, kind, url, root / "data/raw/retrosheet" / f"{year}_{suffix}.zip"))
    records = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {
            pool.submit(download_source, url, path): (year, kind, path)
            for year, kind, url, path in tasks
        }
        for job in as_completed(jobs):
            year, kind, path = jobs[job]
            record = job.result()
            records.append(
                {"year": year, "kind": kind, "path": str(path.relative_to(root)), **record}
            )
            print(f"Acquired {year} {kind}: {record['bytes']:,} bytes", flush=True)
    old_path = root / "data/raw/retrosheet/provenance_manifest.json"
    existing = json.loads(old_path.read_text())["sources"] if old_path.exists() else []
    combined = {(r["year"], r["kind"]): r for r in existing + records}
    manifest = {
        "schema_version": "1.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "sources": sorted(combined.values(), key=lambda r: (r["year"], r["kind"])),
    }
    atomic_json(root / "data/raw/retrosheet/provenance_manifest.json", manifest)
    return manifest


def read_official_plays(path: Path, *, allow_collisions: bool = False) -> pd.DataFrame:
    with zipfile.ZipFile(path) as archive:
        members = [n for n in archive.namelist() if n.lower().endswith("plays.csv")]
        if len(members) != 1:
            raise ValueError(f"Expected one parsed-play CSV: {path}")
        with archive.open(members[0]) as stream:
            frame = pd.read_csv(stream, dtype="string[pyarrow]", keep_default_na=False)
    missing = REQUIRED_PLAY_COLUMNS - set(frame)
    if missing:
        raise ValueError(f"Official parsed-play schema missing {sorted(missing)}")
    for col in NUMERIC_PLAY_COLUMNS & set(frame):
        # Unknown counts are permitted; required state/count/flag data are not.
        numeric = pd.to_numeric(frame[col].replace("", pd.NA), errors="coerce")
        if col not in {"balls", "strikes"} and numeric.isna().any():
            raise ValueError(f"Missing/non-numeric required official field {col}")
        frame[col] = numeric.astype("Int16")
    if frame.duplicated(["gid", "pn"]).any() and not allow_collisions:
        raise ValueError("Duplicate official (gid,pn) keys")
    frame["source_member"] = members[0]
    frame["source_row"] = np.arange(2, len(frame) + 2)
    frame["source_archive_sha256"] = sha256_file(path)
    return frame.sort_values(["gid", "pn"], kind="stable").reset_index(drop=True)


def read_gamelogs(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as archive:
        members = [n for n in archive.namelist() if n.lower().endswith(".txt")]
        if len(members) != 1:
            raise ValueError(f"Expected one game-log TXT: {path}")
        raw = pd.read_csv(
            archive.open(members[0]), header=None, dtype="string[pyarrow]", keep_default_na=False
        )
    if raw.shape[1] != 161:
        raise ValueError(f"Unexpected game-log field count {raw.shape[1]}")
    out = pd.DataFrame(
        {
            "game_id": raw[6] + raw[0] + raw[1],
            "game_start_date": pd.to_datetime(raw[0], format="%Y%m%d"),
            "game_number": raw[1],
            "away_team": raw[3],
            "home_team": raw[6],
            "reference_away_score": pd.to_numeric(raw[9]),
            "reference_home_score": pd.to_numeric(raw[10]),
            "reference_outs": pd.to_numeric(raw[11]),
            "completion_info": raw[13],
            "forfeit_info": raw[14],
            "protest_info": raw[15],
            "site": raw[16],
            "reference_away_linescore": raw[19],
            "reference_home_linescore": raw[20],
            "additional_info": raw[159],
            "acquisition_info": raw[160],
        }
    )
    out["completion_date"] = pd.to_datetime(
        out["completion_info"].str[:8], format="%Y%m%d", errors="coerce"
    ).fillna(out["game_start_date"])
    out["reference_home_bats_first"] = out["additional_info"].str.contains("HTBF", regex=False)
    for side, offset in [("away", 0), ("home", 28)]:
        out[f"reference_{side}_pa"] = sum(
            pd.to_numeric(raw[c + offset], errors="raise") for c in [21, 27, 28, 29, 30, 36]
        )
    out["source_archive_sha256"] = sha256_file(path)
    if out.game_id.duplicated().any():
        raise ValueError("Duplicate official game-log game IDs")
    return out


def read_event_metadata(path: Path) -> tuple[dict, list[dict]]:
    """Read CSV metadata, substitutions and automatic placements, never play notation."""
    games: dict = {}
    changes: list[dict] = []
    digest = sha256_file(path)
    with zipfile.ZipFile(path) as archive:
        for member in sorted(archive.namelist()):
            if not member.upper().endswith((".EVA", ".EVN")):
                continue
            gid = None
            last_play = 0
            for line, row in enumerate(
                csv.reader(io.StringIO(archive.read(member).decode("utf-8-sig"))), start=1
            ):
                if not row:
                    continue
                kind = row[0]
                if kind == "id":
                    gid = row[1]
                    last_play = 0
                    current_pitchers = {}
                    pending_np = []
                    if gid in games:
                        raise ValueError(f"Duplicate raw event game {gid}")
                    games[gid] = {
                        "metadata_source_sha256": digest,
                        "metadata_source_member": member,
                    }
                elif gid and kind == "info" and len(row) >= 3:
                    games[gid][row[1]] = row[2]
                elif gid and kind in {"start", "sub", "radj", "presadj"}:
                    changes.append(
                        {
                            "game_id": gid,
                            "after_raw_play": last_play,
                            "record_type": kind,
                            "record": row[1:],
                            "source_member": member,
                            "source_line": line,
                        }
                    )
                    if kind in {"start", "sub"} and len(row) >= 6 and row[5] == "1":
                        current_pitchers[int(row[3])] = row[1]
                elif gid and kind == "play" and len(row) >= 7:
                    # Align substitutions on substantive-play ordinal, not pn: parsed files retain only some raw NP metadata rows.
                    if row[6] != "NP":
                        for index in pending_np:
                            changes[index]["next_raw_batter"] = row[3]
                            changes[index]["next_raw_event"] = row[6]
                        pending_np.clear()
                        last_play += 1
                    else:
                        changes.append(
                            {
                                "game_id": gid,
                                "after_raw_play": last_play,
                                "record_type": "np",
                                "record": row[1:],
                                "pitcher_id": current_pitchers.get(1 - int(row[2]), ""),
                                "source_member": member,
                                "source_line": line,
                            }
                        )
                        pending_np.append(len(changes) - 1)
                    games[gid]["raw_play_count"] = last_play
    return games, changes


def _occupied(frame: pd.DataFrame, suffix: str) -> pd.Series:
    return sum(
        (frame[f"br{i}_{suffix}"].ne("").astype("int8") * (1 << (i - 1)) for i in range(1, 4))
    )


def primary_outcomes(frame: pd.DataFrame) -> pd.Series:
    """Preserve exclusive official PA classes and safe K/intentional walk distinctions."""
    labels = {
        "single": "single",
        "double": "double",
        "triple": "triple",
        "hr": "home_run",
        "sh": "sac_bunt",
        "sf": "sac_fly",
        "hbp": "hit_by_pitch",
        "walk": "walk",
        "k": "strikeout",
        "xi": "interference",
        "roe": "reached_on_error",
        "fc": "fielders_choice",
        "othout": "out",
        "noout": "other_safe",
    }
    result = pd.Series("non_pa", index=frame.index, dtype="string")
    for col, label in labels.items():
        result.loc[frame[col].eq(1)] = label
    result.loc[frame["k_safe"].eq(1)] = "strikeout_safe"
    result.loc[frame["iw"].eq(1)] = "intentional_walk"
    # Multiple-play flags describe the joint transition, not a replacement for
    # exclusive scoring outcomes: a K+CS double play is still a strikeout, and
    # a sacrifice fly with a runner retired is still a sacrifice fly.
    ordinary_out = result.isin(["out", "fielders_choice"])
    result.loc[ordinary_out & frame["gdp"].eq(1)] = "grounded_into_double_play"
    result.loc[ordinary_out & frame["tp"].eq(1)] = "triple_play"
    result.loc[ordinary_out & frame["othdp"].eq(1) & ~frame.gdp.eq(1) & ~frame.tp.eq(1)] = (
        "other_double_play"
    )
    return result


def contact_types(frame: pd.DataFrame) -> pd.Series:
    """Use hit-trajectory metadata only for official balls put into play."""
    mapped = frame.hittype.map(
        {
            "G": "ground_ball",
            "L": "line_drive",
            "F": "fly_ball",
            "P": "popup",
            "BG": "bunt_ground",
            "BP": "bunt_popup",
            "BL": "bunt_line",
        }
    ).fillna("unknown")
    return mapped.where(frame.bip.eq(1), "unknown")


def annotate_entry_identities(events: pd.DataFrame, changes: list[dict]) -> pd.DataFrame:
    """Recover identities hidden by a within-turn substitution in parsed plays.

    A raw NP record supplies administrative batter/count/pitcher metadata, never
    outs, runner movement or inferred transitions. Only an NP with evidence of
    an already-started count/pitch sequence overrides the next official record.
    """
    import re

    lookup = {}
    for change in changes:
        record = change["record"]
        if change["record_type"] != "np" or len(record) < 6:
            continue
        inning, side, batter, count, pitches, _ = record[:6]
        started = (count not in {"", "00", "??"}) or bool(
            re.search(r"[BCFHIKLMOPQRSTUVXY]", pitches)
        )
        if started and change.get("next_raw_batter") and change.get("next_raw_event"):
            # Parsed and supplied event archives may be different revisions.
            # Match the actual next event identity, not an unchecked ordinal.
            key = (
                change["game_id"],
                int(inning),
                int(side),
                change["next_raw_batter"],
                change["next_raw_event"],
            )
            lookup.setdefault(
                key,
                (
                    batter,
                    change.get("pitcher_id", ""),
                    change["source_member"],
                    change["source_line"],
                    count,
                ),
            )
    d = events.copy()
    keys = list(zip(d.game_id, d.inning, d.batting_is_home, d.batter_id, d.event))
    key_counts = pd.Series(keys, dtype=object).value_counts()
    recovered = [lookup.get(key) if key_counts[key] == 1 else None for key in keys]
    d["entry_batter_id"] = [r[0] if r else batter for r, batter in zip(recovered, d.batter_id)]
    d["entry_pitcher_id"] = [
        r[1] if r and r[1] else pitcher for r, pitcher in zip(recovered, d.pitcher_id)
    ]
    d["entry_identity_source"] = [
        "raw_np_started_count" if r else "official_parsed_play" for r in recovered
    ]
    d["entry_identity_source_member"] = [r[2] if r else "" for r in recovered]
    d["entry_identity_source_line"] = [r[3] if r else 0 for r in recovered]
    d["pre_substitution_count"] = [r[4] if r else "" for r in recovered]
    return d


def canonical_events(
    raw: pd.DataFrame, logs: pd.DataFrame, metadata: dict, changes: list[dict]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Canonicalize official states and quarantine whole games on unexplained errors.

    Non-primary game types are preserved and explicitly ineligible; they are not
    falsely reported as failed regular-season reconciliations.
    """
    d = raw.copy()
    d["game_id"] = d.gid
    d["play_id"] = d.pn.astype("int32")
    d["game_date"] = pd.to_datetime(d.date, format="%Y%m%d", errors="raise")
    d["year"] = d.gid.str[3:7].astype("int16")
    d["bottom"] = d.top_bot.astype("int8")
    d["batting_is_home"] = d.vis_home.astype("int8")
    d["score_diff"] = (d.score_h - d.score_v).astype("int16")
    d["outs"] = d.outs_pre.astype("int8")
    d["outs_after"] = d.outs_post.astype("int8")
    d["outs_on_play"] = (d.outs_after - d.outs).astype("int8")
    d["bases"] = _occupied(d, "pre").astype("int8")
    d["bases_after"] = _occupied(d, "post").astype("int8")
    d["home_score_after"] = (d.score_h + d.runs * d.batting_is_home).astype("int16")
    d["away_score_after"] = (d.score_v + d.runs * (1 - d.batting_is_home)).astype("int16")
    d["score_diff_after"] = (d.home_score_after - d.away_score_after).astype("int16")
    d["home_pa"] = d.pa * d.batting_is_home
    d["away_pa"] = d.pa * (1 - d.batting_is_home)
    d["batter_id"] = d.batter
    d["pitcher_id"] = d.pitcher
    d["bats"] = d.bathand
    d["throws"] = d.pithand
    d["completes_pa"] = d.pa.eq(1)
    d["is_metadata_event"] = d.event.eq("NP")
    d["is_state_event"] = ~d.is_metadata_event
    d = annotate_entry_identities(d, changes)
    d["primary_outcome"] = primary_outcomes(d)
    d["contact_type"] = contact_types(d)
    d["third_out_force"] = (
        d.event.str.contains(r"/FO(?:/|\.|$)", regex=True)
        & d.outs.eq(2)
        & d.outs_after.eq(3)
        & d.primary_outcome.eq("fielders_choice")
    )
    # Explicit fielding batter outs have an official initiating fielder, unlike safe third strikes.
    d["batter_out_before_first"] = (
        d.outs.eq(2)
        & d.outs_after.eq(3)
        & d.ground.eq(1)
        & d.primary_outcome.eq("out")
        & d.event.str.match(r"^[1-9]+(?:/[^.]*)?(?:\.|$)")
    )
    d["third_out_rule_verified"] = d.third_out_force | d.batter_out_before_first
    game_ids = d.game_id.drop_duplicates().tolist()
    first_by_game = d.drop_duplicates("game_id").set_index("game_id")
    game_rows = []
    for gid in game_ids:
        meta = metadata.get(gid)
        first = first_by_game.loc[gid]
        record = {
            "game_id": gid,
            "game_type": first.gametype,
            "scheduled": int(meta.get("innings", "9")) if meta else 9,
            "automatic_runner": bool(meta and meta.get("tiebreaker") == "2"),
            "home_bats_first": bool(first.batting_is_home != first.bottom),
            "metadata_present": meta is not None,
            "metadata_source_sha256": meta.get("metadata_source_sha256", "") if meta else "",
            "home_team": (meta or {}).get("hometeam", gid[:3]),
            "away_team": (meta or {}).get(
                "visteam", first.batteam if first.vis_home == 0 else first.pitteam
            ),
        }
        game_rows.append(record)
    games = pd.DataFrame(game_rows).merge(
        logs, on="game_id", how="left", suffixes=("", "_reference"), validate="one_to_one"
    )
    # Both club identity and chronological half are preserved independently.
    summary = d.groupby("game_id", sort=False).agg(
        observed_home_score=("home_score_after", "last"),
        observed_away_score=("away_score_after", "last"),
        observed_outs=("outs_on_play", "sum"),
        n_plays=("play_id", "size"),
        n_completed_pa=("completes_pa", "sum"),
        last_outs=("outs_after", "last"),
        last_bottom=("bottom", "last"),
        last_inning=("inning", "last"),
        last_batting_is_home=("batting_is_home", "last"),
        last_event_date=("game_date", "last"),
        observed_home_pa=("home_pa", "sum"),
        observed_away_pa=("away_pa", "sum"),
    )
    games = games.merge(summary, on="game_id", validate="one_to_one")
    games["home_win"] = pd.Series(pd.NA, index=games.index, dtype="Int8")
    decided = games.reference_home_score.notna() & games.reference_home_score.ne(
        games.reference_away_score
    )
    games.loc[decided, "home_win"] = (
        games.loc[decided, "reference_home_score"] > games.loc[decided, "reference_away_score"]
    ).astype("int8")
    games["rule_regime"] = (
        np.where(games.automatic_runner, "automatic_runner", "empty_base_extras")
        + np.where(games.scheduled.eq(7), "_scheduled_7", "_scheduled_9")
        + np.where(games.home_bats_first, "_home_bats_first", "")
    )
    fields = [
        "game_id",
        "scheduled",
        "automatic_runner",
        "home_bats_first",
        "rule_regime",
        "home_win",
        "home_team",
        "away_team",
        "game_start_date",
        "completion_date",
        "reference_home_score",
        "reference_away_score",
    ]
    d = d.merge(games[fields], on="game_id", validate="many_to_one")
    exceptions: list[dict] = []

    def flag(mask, reason):
        for row in d.loc[np.asarray(mask, dtype=bool), ["game_id", "play_id"]].itertuples(
            index=False
        ):
            exceptions.append(
                {"game_id": row.game_id, "play_id": int(row.play_id), "reason": reason}
            )

    flag((d[PRIMARY_RESULTS].sum(axis=1) != d.pa).to_numpy(), "nonexclusive_primary_result")
    flag(
        (
            (~d.outs.between(0, 2) & d.is_state_event)
            | ~d.outs_after.between(0, 3)
            | d.outs_on_play.lt(0)
        ).to_numpy(),
        "invalid_outs",
    )
    flag(
        (~d.bottom.isin([0, 1]) | ~d.batting_is_home.isin([0, 1])).to_numpy(),
        "invalid_batting_side",
    )
    flag(
        (d.batting_is_home != (d.bottom ^ d.home_bats_first.astype("int8"))).to_numpy(),
        "home_batting_order_discontinuity",
    )
    flag(
        (
            d.runs.lt(0) | d.runs.gt(d[["br1_pre", "br2_pre", "br3_pre"]].ne("").sum(axis=1) + d.pa)
        ).to_numpy(),
        "impossible_runs",
    )
    scored_count = d[["run_b", "run1", "run2", "run3"]].ne("").sum(axis=1)
    flag(scored_count.ne(d.runs).to_numpy(), "run_identifier_count")
    pre_n = d[["br1_pre", "br2_pre", "br3_pre"]].ne("").sum(axis=1)
    post_n = d[["br1_post", "br2_post", "br3_post"]].ne("").sum(axis=1)
    lob_n = d[["lob_id1", "lob_id2", "lob_id3"]].ne("").sum(axis=1)
    stranded = pre_n + d.pa - d.runs - d.outs_on_play
    terminal_clearing = d.outs_after.eq(3) | (~d.game_id.eq(d.game_id.shift(-1)) & post_n.eq(0))
    d["stranded_count"] = np.where(terminal_clearing, stranded, 0)
    d["official_lob_identity_count"] = lob_n
    d["lob_identity_incomplete"] = d.outs_after.eq(3) & stranded.ne(lob_n)
    flag(
        (
            (~terminal_clearing & (pre_n + d.pa != post_n + d.runs + d.outs_on_play))
            | (terminal_clearing & (stranded.lt(0) | post_n.ne(0)))
        ).to_numpy(),
        "runner_count_conservation",
    )
    for suffix in ["pre", "post"]:
        c = [f"br{i}_{suffix}" for i in range(1, 4)]
        duplicate = (
            (d[c[0]].ne("") & d[c[0]].eq(d[c[1]]))
            | (d[c[0]].ne("") & d[c[0]].eq(d[c[2]]))
            | (d[c[1]].ne("") & d[c[1]].eq(d[c[2]]))
        )
        flag(duplicate.to_numpy(), f"duplicate_runner_{suffix}")
    for run_col in ["run_b", "run1", "run2", "run3"]:
        identity_ok = (
            d[run_col].eq("")
            | d[run_col].eq(d.batter)
            | d[run_col].eq(d.br1_pre)
            | d[run_col].eq(d.br2_pre)
            | d[run_col].eq(d.br3_pre)
        )
        flag((~identity_ok).to_numpy(), "unaccounted_scoring_runner")
    grouped = d.groupby("game_id", sort=False)
    prev_h = grouped.home_score_after.shift(1)
    prev_v = grouped.away_score_after.shift(1)
    not_first = grouped.cumcount().gt(0)
    flag((not_first & (d.score_h.ne(prev_h) | d.score_v.ne(prev_v))).to_numpy(), "score_continuity")
    prev_inning = grouped.inning.shift(1)
    prev_bottom = grouped.bottom.shift(1)
    same_half = not_first & d.inning.eq(prev_inning) & d.bottom.eq(prev_bottom)
    flag((same_half & d.outs.ne(grouped.outs_after.shift(1))).to_numpy(), "outs_continuity")
    first_half = d.is_state_event & ~d.loc[d.is_state_event].duplicated(
        ["game_id", "inning", "bottom"]
    ).reindex(d.index, fill_value=False)
    flag((first_half & d.outs.ne(0)).to_numpy(), "half_start_outs")
    expected_start = np.where(d.automatic_runner & d.inning.gt(d.scheduled), 2, 0)
    flag((first_half & d.bases.ne(expected_start)).to_numpy(), "half_start_automatic_runner")
    # Pinch-runner substitutions can legitimately change identity at the same base.
    substitution_keys = {
        (c["game_id"], int(c["after_raw_play"]))
        for c in changes
        if c["record_type"] == "sub" and len(c["record"]) >= 5 and c["record"][4] == "12"
    }
    prior_play = (
        d.is_state_event.astype("int32").groupby(d.game_id, sort=False).cumsum()
        - d.is_state_event.astype("int32")
    ).astype(int)
    has_pr = pd.Series(
        [(gid, pn) in substitution_keys for gid, pn in zip(d.game_id, prior_play)], index=d.index
    ) & d.bases.eq(grouped.bases_after.shift(1))
    mismatch = pd.Series(False, index=d.index)
    for i in range(1, 4):
        mismatch |= d[f"br{i}_pre"].ne(grouped[f"br{i}_post"].shift(1).fillna(""))
    placement_ids: dict[tuple, set] = {}
    for change in changes:
        if (
            change["record_type"] == "radj"
            and len(change["record"]) >= 2
            and change["record"][1] == "2"
        ):
            placement_ids.setdefault((change["game_id"], int(change["after_raw_play"])), set()).add(
                change["record"][0]
            )
    for change in changes:
        key = (change["game_id"], int(change["after_raw_play"]))
        if (
            key in placement_ids
            and change["record_type"] == "sub"
            and len(change["record"]) >= 5
            and change["record"][4] == "12"
        ):
            placement_ids[key].add(change["record"][0])
    has_placement = pd.Series(
        [
            runner in placement_ids.get((gid, pn), set())
            for gid, pn, runner in zip(d.game_id, prior_play, d.br2_pre)
        ],
        index=d.index,
    )
    has_placement &= (
        d.automatic_runner
        & d.inning.gt(d.scheduled)
        & d.outs.eq(0)
        & d.bases.eq(2)
        & grouped.bases_after.shift(1).eq(0)
    )
    d["automatic_runner_placed_between_records"] = same_half & mismatch & has_placement
    flag((same_half & mismatch & ~has_pr & ~has_placement).to_numpy(), "runner_identity_continuity")
    # Preserve every known legitimate identity-change location for audit.
    d["runner_substitution_between_plays"] = same_half & mismatch & has_pr
    d["is_half_start"] = first_half
    first_actual_game = d.is_state_event & ~d.loc[d.is_state_event].duplicated("game_id").reindex(
        d.index, fill_value=False
    )
    flag(
        (
            first_actual_game
            & (
                d.inning.ne(1)
                | d.bottom.ne(0)
                | d.outs.ne(0)
                | d.bases.ne(0)
                | d.score_h.ne(0)
                | d.score_v.ne(0)
            )
        ).to_numpy(),
        "incomplete_game_start",
    )
    # NP metadata can separate halves; validate progression on substantive plays.
    actual = d[d.is_state_event]
    actual_prev = actual.groupby("game_id", sort=False)
    ap_inning = actual_prev.inning.shift(1)
    ap_bottom = actual_prev.bottom.shift(1)
    boundary = ap_inning.notna() & (actual.inning.ne(ap_inning) | actual.bottom.ne(ap_bottom))
    ordered = (ap_bottom.eq(0) & actual.bottom.eq(1) & actual.inning.eq(ap_inning)) | (
        ap_bottom.eq(1) & actual.bottom.eq(0) & actual.inning.eq(ap_inning + 1)
    )
    boundary_bad = boundary & (~ordered | actual_prev.outs_after.shift(1).ne(3))
    flag(boundary_bad.reindex(d.index, fill_value=False).to_numpy(), "illegal_half_progression")
    bad_by_game: dict[str, set[str]] = {}
    for error in exceptions:
        bad_by_game.setdefault(error["game_id"], set()).add(error["reason"])
    reasons = []
    for g in games.itertuples(index=False):
        errors = set(bad_by_game.get(g.game_id, set()))
        if g.game_type != "regular":
            errors.add("outside_primary_game_type")
        else:
            if not g.metadata_present:
                errors.add("missing_rule_metadata")
            if pd.isna(g.reference_home_score):
                errors.add("missing_game_log")
            else:
                if (
                    g.observed_home_score != g.reference_home_score
                    or g.observed_away_score != g.reference_away_score
                ):
                    errors.add("final_score_mismatch")
                if g.observed_outs != g.reference_outs:
                    errors.add("final_outs_mismatch")
                if (
                    g.observed_home_pa != g.reference_home_pa
                    or g.observed_away_pa != g.reference_away_pa
                ):
                    errors.add("completed_pa_count_mismatch")
                if g.home_team != g.home_team_reference or g.away_team != g.away_team_reference:
                    errors.add("club_identity_mismatch")
                if g.home_bats_first != g.reference_home_bats_first:
                    errors.add("home_bats_first_reference_mismatch")
                if g.reference_home_score == g.reference_away_score:
                    errors.add("tied_game")
                if g.forfeit_info:
                    errors.add("forfeit_or_no_decision")
        reasons.append(";".join(sorted(errors)))
    games["quarantine_reason"] = reasons
    games["accepted"] = games.quarantine_reason.eq("")
    games["quarantined"] = ~games.accepted & games.game_type.eq("regular")
    walkoff = (
        games.last_bottom.eq(1)
        & games.last_inning.ge(games.scheduled)
        & games.last_outs.lt(3)
        & games.last_batting_is_home.eq(games.home_win)
    )
    normal_end = games.last_outs.eq(3) & games.last_inning.ge(games.scheduled)
    games["terminal_type"] = np.select(
        [
            games.home_win.isna().to_numpy(dtype=bool),
            walkoff.fillna(False).to_numpy(dtype=bool),
            normal_end.to_numpy(dtype=bool)
            & games.last_inning.gt(games.scheduled).to_numpy(dtype=bool),
            normal_end.to_numpy(dtype=bool),
        ],
        ["tied_or_unresolved", "walk_off", "extra_inning_end", "regulation_end"],
        default="called_game",
    )
    games["suspended_then_completed"] = games.completion_date.gt(games.game_start_date)
    d = d.merge(
        games[["game_id", "accepted", "quarantine_reason", "terminal_type"]],
        on="game_id",
        validate="many_to_one",
    )
    last_game = ~d.game_id.eq(d.game_id.shift(-1))
    last_half = last_game | ~d.inning.eq(d.inning.shift(-1)) | ~d.bottom.eq(d.bottom.shift(-1))
    d["ends_half"] = last_half
    d["ends_game"] = last_game
    d["termination_type"] = np.where(
        last_game, d.terminal_type, np.where(last_half, "third_out", "live")
    )
    return d, games, pd.DataFrame(exceptions, columns=["game_id", "play_id", "reason"])


def build_turns(events: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Partition all plays into turns without filtering on eventual completion.

    A turn continues through non-PA events and batter substitutions; it resolves
    at official PA completion or a half/game ending. IDs never use outcome class.
    """
    d = events.sort_values(["game_id", "play_id"], kind="stable").copy()
    previous_completes = d.completes_pa.shift(1, fill_value=False).astype(bool)
    starts = (
        ~d.game_id.eq(d.game_id.shift(1))
        | ~d.inning.eq(d.inning.shift(1))
        | ~d.bottom.eq(d.bottom.shift(1))
        | previous_completes
    )
    d["turn_number"] = starts.groupby(d.game_id, sort=False).cumsum().astype("int32")
    d["turn_id"] = d.game_id + ":" + d.turn_number.astype(str).str.zfill(3)
    group = d.groupby("turn_id", sort=False)
    first_any = group.head(1).copy().set_index("turn_id", drop=False)
    # NP records are administrative snapshots and may precede mandatory runner placement.
    # The legal decision state is the first substantive pre-play state, while NP
    # records remain linked components. Metadata-only groups are retained/ineligible.
    substantive = d[d.is_state_event]
    first_live = substantive.groupby("turn_id", sort=False).head(1).set_index("turn_id", drop=False)
    last_live = substantive.groupby("turn_id", sort=False).tail(1).set_index("turn_id", drop=False)
    first = pd.concat([first_live, first_any.loc[~first_any.index.isin(first_live.index)]]).reindex(
        first_any.index
    )
    last_any = group.tail(1).copy().set_index("turn_id", drop=False)
    last = pd.concat([last_live, last_any.loc[~last_any.index.isin(last_live.index)]]).reindex(
        first_any.index
    )
    keep = [
        "turn_id",
        "game_id",
        "turn_number",
        "game_date",
        "year",
        "inning",
        "bottom",
        "batting_is_home",
        "score_diff",
        "outs",
        "bases",
        "scheduled",
        "automatic_runner",
        "home_bats_first",
        "rule_regime",
        "home_win",
        "home_team",
        "away_team",
        "game_start_date",
        "completion_date",
        "site",
        "batter_id",
        "pitcher_id",
        "bats",
        "throws",
        "lp",
        "score_h",
        "score_v",
        "accepted",
        "quarantine_reason",
        "play_id",
        "br1_pre",
        "br2_pre",
        "br3_pre",
        "source_archive_sha256",
    ]
    turns = first[keep].rename(columns={"play_id": "first_play_id"}).copy()
    turns["parsed_first_batter_id"] = turns.batter_id
    turns["parsed_first_pitcher_id"] = turns.pitcher_id
    for col in [
        "entry_identity_source",
        "entry_identity_source_member",
        "entry_identity_source_line",
        "pre_substitution_count",
    ]:
        turns[col] = first[col]
    turns["batter_id"] = first.entry_batter_id
    turns["pitcher_id"] = first.entry_pitcher_id
    turns["bats"] = turns.bats.where(turns.batter_id.eq(turns.parsed_first_batter_id), "U")
    turns["throws"] = turns.throws.where(turns.pitcher_id.eq(turns.parsed_first_pitcher_id), "U")
    for col in [
        "outs_after",
        "bases_after",
        "score_diff_after",
        "home_score_after",
        "away_score_after",
        "primary_outcome",
        "contact_type",
        "completes_pa",
        "termination_type",
        "ends_half",
        "ends_game",
        "br1_post",
        "br2_post",
        "br3_post",
        "k_safe",
        "iw",
        "gdp",
        "othdp",
        "tp",
        "third_out_force",
        "batter_out_before_first",
    ]:
        turns[col] = last[col]
    turns["last_play_id"] = last.play_id
    turns["final_batter_id"] = last.batter_id
    turns["credited_batter_id"] = last.batter_id
    turns["last_pitcher_id"] = last.pitcher_id
    turns["n_component_plays"] = group.size()
    # An empty administrative NP can name a lineup placeholder who never faced
    # a pitch; do not treat that snapshot as a within-turn batter appearance.
    identities = pd.concat(
        [
            substantive[["turn_id", "batter_id"]],
            substantive[["turn_id", "entry_batter_id"]].rename(
                columns={"entry_batter_id": "batter_id"}
            ),
            turns[["turn_id", "batter_id"]].reset_index(drop=True),
        ],
        ignore_index=True,
    )
    turns["n_batter_identities"] = (
        identities.groupby("turn_id").batter_id.nunique().reindex(turns.index)
    )
    turns["batter_substitution"] = turns.n_batter_identities.gt(1)
    turns["credit_identity_verified"] = ~turns.batter_substitution
    turns.loc[turns.batter_substitution, "credited_batter_id"] = pd.NA
    turns["metadata_only"] = ~turns.index.isin(first_live.index)
    turns["runs"] = group.runs.sum().astype("int16")
    turns["last_play_runs"] = last.runs
    turns["intervening_runs"] = turns.runs - turns.last_play_runs
    # Ordered nonterminal components identify the first winning runner event
    # when replaying an uncensored turn in a walk-off context.
    prefixes = {}
    candidates = set(turns.loc[turns.intervening_runs.gt(0), "turn_id"])
    for tid, part in substantive[substantive.turn_id.isin(candidates)].groupby(
        "turn_id", sort=False
    ):
        cumulative = 0
        rows = []
        for event in part.iloc[:-1].itertuples(index=False):
            cumulative += int(event.runs)
            rows.append(
                [
                    cumulative,
                    int(event.outs_after),
                    int(event.bases_after),
                    bool(event.completes_pa),
                    bool(event.third_out_force),
                    bool(event.batter_out_before_first),
                    int(event.runs),
                ]
            )
        prefixes[tid] = json.dumps(rows, separators=(",", ":"))
    turns["prior_components_json"] = turns.turn_id.map(prefixes).fillna("[]")
    turns["outs_on_turn"] = turns.outs_after - turns.outs
    turns["starts_with_non_pa_event"] = ~first.completes_pa
    turns["pitch_sequence"] = group.pitches.agg(lambda x: " / ".join(str(v) for v in x))
    turns["final_segment_pitchless_ibb"] = turns.iw.eq(1) & last.nump.eq("0")
    numeric_counts = pd.to_numeric(d.nump, errors="coerce")
    any_pitch = numeric_counts.gt(0).groupby(d.turn_id).any().reindex(turns.index)
    all_known = numeric_counts.notna().groupby(d.turn_id).all().reindex(turns.index)
    turns["pitch_count_known"] = all_known
    turns["pitchless_intentional_walk"] = (
        (turns.iw.eq(1) & ~any_pitch)
        .astype("boolean")
        .mask(turns.iw.eq(1) & ~all_known & ~any_pitch)
    )
    turns["pitch_evidence_scope"] = "whole_turn_retrosheet_components"
    turns["eligible_start"] = turns.accepted & turns.outs.between(0, 2) & ~turns.metadata_only
    # Retain every opportunity in the evaluation population; do not attribute
    # a replacement batter's response to the hitter who started the turn.
    turns["hoa_estimation_eligible"] = (
        turns.eligible_start
        & ~turns.batter_substitution
        & turns.batter_id.eq(turns.final_batter_id)
    )
    # Later no-choice/termination information stays diagnostic, never eligibility.
    turns["exclusion_reason"] = np.where(turns.eligible_start, "", turns.quarantine_reason)
    turns["component_play_ids"] = group.play_id.agg(lambda x: ",".join(str(int(v)) for v in x))
    turns["entry_count_known"] = (
        True  # a turn starts at zero balls/strikes, irrespective of the ending pitch count
    )
    turns["decision_balls"] = 0
    turns["decision_strikes"] = 0
    turns["next_turn_id"] = turns.groupby("game_id", sort=False).turn_id.shift(-1)
    return turns.reset_index(drop=True), d


def prepare_histories(root: Path, years: Iterable[int], *, metadata_dir: Path) -> dict:
    output = root / "data/processed"
    output.mkdir(parents=True, exist_ok=True)
    metadata: dict = {}
    changes: list[dict] = []
    metadata_sources = []
    retained_dir = root / "data/raw/retrosheet_rules"
    retained_dir.mkdir(parents=True, exist_ok=True)
    if metadata_dir.resolve() != retained_dir.resolve():
        for original in sorted(metadata_dir.glob("*.zip")):
            target = retained_dir / original.name
            if target.exists() and sha256_file(target) != sha256_file(original):
                raise ValueError(f"Conflicting pinned rule archive {target.name}")
            if not target.exists():
                shutil.copyfile(original, target)
    for path in sorted(retained_dir.glob("*.zip")):
        games, updates = read_event_metadata(path)
        collision = set(metadata) & set(games)
        if collision:
            raise ValueError(
                f"Duplicate metadata game IDs across input archives: {sorted(collision)[:5]}"
            )
        metadata.update(games)
        changes.extend(updates)
        metadata_sources.append(
            {
                "path": str(path.relative_to(root)),
                "source_url": None,
                "format_reference": SOURCE_BASE + "/eventfile.htm",
                "retrieved_at_utc": None,
                "provenance_note": "Retained supplied event-format archive; original retrieval URL and date are not recorded. Filename does not establish a download endpoint. Bytes preserved unchanged.",
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
                "games": len(games),
            }
        )
    all_games = []
    flows = []
    all_exceptions = []
    for year in sorted(set(years), reverse=True):
        print(f"Preparing official {year} histories", flush=True)
        raw_path = root / "data/raw/retrosheet" / f"{year}_plays.zip"
        raw = read_official_plays(raw_path, allow_collisions=True)
        atomic_parquet(raw, output / f"plays_raw_{year}.parquet")
        collision_games = set(raw.loc[raw.duplicated(["gid", "pn"], keep=False), "gid"])
        collisions = raw[raw.gid.isin(collision_games)].copy()
        atomic_parquet(collisions, output / f"source_collision_records_{year}.parquet")
        canonical_input = raw[~raw.gid.isin(collision_games)].copy()
        logs = read_gamelogs(root / "data/raw/retrosheet" / f"{year}_gamelogs.zip")
        events, games, exceptions = canonical_events(canonical_input, logs, metadata, changes)
        if collision_games:
            excluded = logs[logs.game_id.isin(collision_games)].copy()
            excluded["game_type"] = "regular"
            excluded["accepted"] = False
            excluded["quarantined"] = True
            excluded["quarantine_reason"] = "raw_duplicate_play_key"
            excluded["n_plays"] = excluded.game_id.map(collisions.groupby("gid").size())
            excluded["source_collision_rows"] = excluded.n_plays
            games = pd.concat([games, excluded], ignore_index=True)
            extra_errors = pd.DataFrame(
                {
                    "game_id": list(collision_games),
                    "play_id": -1,
                    "reason": "raw_duplicate_play_key",
                }
            )
            exceptions = pd.concat([exceptions, extra_errors], ignore_index=True)
        turns, events = build_turns(events)
        atomic_parquet(events, output / f"events_{year}.parquet")
        atomic_parquet(turns, output / f"turns_{year}.parquet")
        atomic_parquet(games, output / f"games_{year}.parquet")
        atomic_parquet(exceptions, output / f"event_exceptions_{year}.parquet")
        all_games.append(games)
        all_exceptions.append(exceptions)
        for stage, frame, key in [
            ("source_plays", raw, "gid"),
            ("primary_regular_plays", raw[raw.gametype.eq("regular")], "gid"),
            ("accepted_plays", events[events.accepted], "game_id"),
            ("all_turn_starts", turns, "game_id"),
            ("accepted_turn_starts", turns[turns.eligible_start], "game_id"),
        ]:
            flows.append(
                {"year": year, "stage": stage, "rows": len(frame), "games": frame[key].nunique()}
            )
        print(
            f"{year}: {int(games.accepted.sum())}/{int(games.game_type.eq('regular').sum())} regular games accepted; {int(turns.eligible_start.sum()):,} starts; exceptions {len(exceptions):,}",
            flush=True,
        )
    return refresh_data_summaries(root, metadata_sources=metadata_sources)


def refresh_data_summaries(root: Path, *, metadata_sources: list[dict] | None = None) -> dict:
    """Reconstruct release-wide counts from every completed annual product.

    Reading annual products, rather than merging an earlier summary CSV, makes
    counts reproducible after interrupted or separately batched preparation.
    Source counts include preserved conflicting records; accepted counts do not.
    """
    output = root / "data/processed"
    game_paths = sorted(output.glob("games_*.parquet"))
    if not game_paths:
        raise FileNotFoundError("No prepared game tables")
    complete_games = pd.concat([pd.read_parquet(f) for f in game_paths], ignore_index=True)
    atomic_parquet(complete_games, output / "games.parquet")
    complete_games.to_csv(output / "game_audit.csv", index=False)
    flows = []
    source_counts = []
    outcome_counts = []
    for path in game_paths:
        year = int(path.stem.split("_")[-1])
        raw = pd.read_parquet(
            output / f"plays_raw_{year}.parquet",
            columns=["gid", "gametype", "pa", *PRIMARY_RESULTS],
        )
        events = pd.read_parquet(
            output / f"events_{year}.parquet",
            columns=["game_id", "gametype", "accepted", "primary_outcome"],
        )
        turns = pd.read_parquet(
            output / f"turns_{year}.parquet", columns=["game_id", "eligible_start"]
        )
        for stage, frame, key in [
            ("source_plays", raw, "gid"),
            ("primary_regular_plays", raw[raw.gametype.eq("regular")], "gid"),
            ("accepted_plays", events[events.accepted], "game_id"),
            ("all_turn_starts", turns, "game_id"),
            ("accepted_turn_starts", turns[turns.eligible_start], "game_id"),
        ]:
            flows.append(
                {"year": year, "stage": stage, "rows": len(frame), "games": frame[key].nunique()}
            )
        for game_type, group in raw.groupby("gametype", sort=True):
            source_counts.append(
                {
                    "year": year,
                    "game_type": game_type,
                    "rows": len(group),
                    "games": group.gid.nunique(),
                    "completed_pa": int(group.pa.sum()),
                    **{col: int(group[col].sum()) for col in PRIMARY_RESULTS},
                }
            )
        counts = (
            events.groupby(["gametype", "accepted", "primary_outcome"], dropna=False)
            .size()
            .rename("rows")
            .reset_index()
        )
        counts.insert(0, "year", year)
        outcome_counts.append(counts)
    pd.DataFrame(flows).sort_values(["year", "stage"]).to_csv(
        output / "sample_flow.csv", index=False
    )
    pd.DataFrame(source_counts).to_csv(output / "source_primary_flag_counts.csv", index=False)
    pd.concat(outcome_counts, ignore_index=True).to_csv(
        output / "primary_outcome_counts.csv", index=False
    )
    reasons = (
        complete_games.loc[~complete_games.accepted, "quarantine_reason"]
        .str.split(";")
        .explode()
        .value_counts()
        .to_dict()
    )
    previous = output / "data_validation.json"
    if metadata_sources is None:
        metadata_sources = (
            json.loads(previous.read_text()).get("metadata_sources", [])
            if previous.exists()
            else []
        )
    summary = {
        "schema_version": "1.0",
        "prepared_at_utc": datetime.now(timezone.utc).isoformat(),
        "metadata_sources": metadata_sources,
        "years": [int(p.stem.split("_")[-1]) for p in game_paths],
        "n_games": len(complete_games),
        "regular_games": int(complete_games.game_type.eq("regular").sum()),
        "accepted_games": int(complete_games.accepted.sum()),
        "quarantined_regular_games": int(complete_games.quarantined.sum()),
        "exclusion_reason_game_counts": {str(k): int(v) for k, v in reasons.items()},
        "source_definitions": {
            "parsed_plays": SOURCE_BASE + "/downloads/plays.html",
            "gamelogs": SOURCE_BASE + "/gamelogs/glfields.txt",
            "metadata": SOURCE_BASE + "/eventfile.htm",
        },
    }
    atomic_json(output / "data_validation.json", summary)
    return summary


def load_turns(
    root: Path,
    *,
    years: Iterable[int] | None = None,
    accepted_only: bool = True,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    paths = sorted((root / "data/processed").glob("turns_*.parquet"))
    if years is not None:
        wanted = set(years)
        paths = [f for f in paths if int(f.stem.split("_")[-1]) in wanted]
    if not paths:
        raise FileNotFoundError("No prepared official turn tables")
    extra = (
        ["eligible_start"]
        if accepted_only and columns is not None and "eligible_start" not in columns
        else []
    )
    frame = pd.concat(
        [pd.read_parquet(f, columns=None if columns is None else columns + extra) for f in paths],
        ignore_index=True,
    )
    if accepted_only:
        frame = frame[frame.eligible_start].copy()
    return frame if columns is None else frame[columns]


def acquire_player_crosswalk(root: Path, *, workers: int = 4, commit: str | None = None) -> dict:
    """Pin one Chadwick commit, require one-to-one linked Retro/MLBAM IDs."""
    raw = root / "data/raw/chadwick"
    raw.mkdir(parents=True, exist_ok=True)
    commit_path = raw / "commit.json"
    if commit_path.exists():
        info = json.loads(commit_path.read_text())
    elif commit is not None:
        if len(commit) != 40 or any(c not in "0123456789abcdef" for c in commit):
            raise ValueError("Crosswalk commit must be an immutable 40-character SHA")
        info = {
            "commit": commit,
            "commit_date": None,
            "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_url": "https://github.com/chadwickbureau/register.git",
            "resolution": "Explicit immutable Git commit; branch resolved with git ls-remote",
        }
        atomic_json(commit_path, info)
    else:
        response = requests.get(
            "https://api.github.com/repos/chadwickbureau/register/commits/master", timeout=60
        )
        response.raise_for_status()
        payload = response.json()
        info = {
            "commit": payload["sha"],
            "commit_date": payload["commit"]["committer"]["date"],
            "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_url": response.url,
        }
        atomic_json(commit_path, info)
    commit = info["commit"]
    records = []

    def job(shard):
        path = raw / f"people-{shard}.csv"
        return path, download_source(
            f"https://raw.githubusercontent.com/chadwickbureau/register/{commit}/data/people-{shard}.csv",
            path,
        )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(job, shard) for shard in "0123456789abcdef"]):
            path, record = future.result()
            records.append({"path": str(path.relative_to(root)), **record})
    frames = [
        pd.read_csv(raw / f"people-{s}.csv", dtype="string", keep_default_na=False)
        for s in "0123456789abcdef"
    ]
    people = pd.concat(frames, ignore_index=True)
    linked = people[people.key_retro.ne("") & people.key_mlbam.ne("")].copy()
    linked = linked.rename(columns={"key_retro": "retro_id", "key_mlbam": "mlbam_id"})
    if linked.retro_id.duplicated().any() or linked.mlbam_id.duplicated().any():
        conflicts = linked[linked.retro_id.duplicated(False) | linked.mlbam_id.duplicated(False)]
        conflicts.to_csv(raw / "identity_conflicts.csv", index=False)
        raise ValueError("Chadwick player crosswalk is not one-to-one; inspect explicit conflicts")
    linked["mlbam_id"] = pd.to_numeric(linked.mlbam_id, errors="raise").astype("int64")
    keep = [
        "retro_id",
        "mlbam_id",
        "key_uuid",
        "name_first",
        "name_last",
        "name_given",
        "mlb_played_first",
        "mlb_played_last",
    ]
    linked = linked[[c for c in keep if c in linked]].sort_values("retro_id")
    destination = root / "data/processed/player_crosswalk.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    linked.to_csv(destination, index=False)
    manifest = {
        **info,
        "license": "Open Data Commons Attribution License 1.0",
        "attribution": "Chadwick Baseball Bureau Persons Register",
        "duplicate_policy": "Fail on any duplicate linked RetroID or MLBAM ID; no name matching or arbitrary winner.",
        "linked_rows": len(linked),
        "output_sha256": sha256_file(destination),
        "sources": sorted(records, key=lambda x: x["path"]),
    }
    atomic_json(raw / "provenance_manifest.json", manifest)
    return manifest


def acquire_rule_metadata(
    root: Path, *, workers: int = 3, expected_catalog: Path | None = None
) -> dict:
    """Verify and register the retained rule archives without inferring URLs.

    These supplied files have unknown original acquisition provenance. Missing
    archives must be restored from the hash-identified release, not fetched
    from a URL guessed from a possibly renamed archive.
    """
    names = [f"{year}eve.zip" for year in range(2015, 2020)] + ["2020seve.zip"]
    folder = root / "data/raw/retrosheet_rules"
    folder.mkdir(parents=True, exist_ok=True)
    expected = {}
    if expected_catalog is not None:
        catalog = json.loads(expected_catalog.read_text())
        expected = {item["path"]: item["sha256"] for item in catalog["inputs"]}
    records = []

    def job(name):
        path = folder / name
        sidecar = path.with_suffix(path.suffix + ".json")
        if not path.is_file():
            raise FileNotFoundError(
                f"Restore the retained hash-identified archive: {path}; original download URL is unknown"
            )
        digest = sha256_file(path)
        if sidecar.exists() and json.loads(sidecar.read_text()).get("sha256") != digest:
            raise ValueError(f"Retained archive hash disagrees with its receipt: {path}")
        with zipfile.ZipFile(path) as archive:
            if archive.testzip() is not None:
                raise ValueError(f"Corrupt retained archive: {path}")
        record = {
            "source_url": None,
            "retrieved_at_utc": None,
            "http_last_modified": None,
            "http_etag": None,
            "bytes": path.stat().st_size,
            "sha256": digest,
            "format_reference": f"{SOURCE_BASE}/eventfile.htm",
            "provenance_note": "Retained supplied raw-event archive; original retrieval URL and time are unknown. The format reference is not an acquisition URL.",
        }
        atomic_json(sidecar, record)
        relative = str(path.relative_to(root))
        if relative in expected and record["sha256"] != expected[relative]:
            raise ValueError(
                f"Source release changed for {relative}; restore the pinned release or explicitly version a new build"
            )
        return {"path": relative, **record}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(job, name) for name in names]):
            records.append(future.result())
    manifest = {"schema_version": "1.0", "sources": sorted(records, key=lambda r: r["path"])}
    atomic_json(folder / "provenance_manifest.json", manifest)
    return manifest


def create_input_catalog(root: Path) -> dict:
    """Write a portable release inventory without personal absolute paths."""
    entries = []
    for path in sorted((root / "data/raw").rglob("*")):
        if not path.is_file() or path.name.endswith((".part", ".tmp")):
            continue
        # Raw JSON (for example, an authoritative schedule response) is an
        # input too. Exclude provenance wrappers rather than every JSON file.
        if (
            path.name in {"commit.json", "provenance_manifest.json"}
            or path.name.endswith((".csv.json", ".zip.json"))
            or (path.suffix == ".json" and path.with_suffix("").is_file())
        ):
            continue
        sidecar = path.with_suffix(path.suffix + ".json")
        record = json.loads(sidecar.read_text()) if sidecar.exists() else {}
        entry = {
            "path": str(path.relative_to(root)),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
            "source_url": record.get("source_url"),
            "retrieved_at_utc": record.get("retrieved_at_utc"),
            "http_last_modified": record.get("http_last_modified"),
        }
        if "retrosheet_rules" in path.parts:
            entry["source_url"] = None
            entry["format_reference"] = f"{SOURCE_BASE}/eventfile.htm"
            entry["provenance_note"] = (
                "Retained source release; original retrieval URL and time are unknown. The recorded hash identifies the exact input."
            )
        entries.append(entry)
    catalog = {
        "schema_version": "1.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "immutable_crosswalk_commit": json.loads(
            (root / "data/raw/chadwick/commit.json").read_text()
        )["commit"]
        if (root / "data/raw/chadwick/commit.json").exists()
        else None,
        "mutable_source_policy": "Require catalogued SHA-256 for exact reconstruction; a newer source release requires a separately versioned build.",
        "inputs": entries,
    }
    atomic_json(root / "data/input_catalog.json", catalog)
    return catalog
