"""Contrast a final-play flag with linked pitch records. Do not use realized information for eligibility."""

from pathlib import Path
import os
import numpy as np
import pandas as pd


def main():
    global \
        a, \
        admin, \
        b, \
        cohort, \
        f, \
        g, \
        label, \
        mask, \
        out, \
        p, \
        row, \
        rows, \
        short, \
        t, \
        tables, \
        tracked, \
        year
    out = (
        Path(
            os.environ.get(
                "SABR_CASE_ROOT", str(Path(__file__).resolve().parents[3] / "work/case_study")
            )
        )
        / "output"
    )
    short = (
        set(pd.read_csv(out / "thirty_starts.csv").turn_id)
        if (out / "thirty_starts.csv").exists()
        else set()
    )
    cohort = pd.read_parquet("data/processed/cohort_turns.parquet")
    rows = []
    tables = []
    for year in (2024, 2025):
        t = cohort[cohort.accepted & cohort.eligible_start & cohort.year.eq(year)].copy()
        assert t.turn_id.is_unique
        p = pd.read_parquet(f"data/processed/pitches_{year}.parquet")
        assert not p.duplicated(["game_pk", "at_bat_number", "pitch_number"]).any()
        p = p.loc[p.reference_game_accepted.eq(True) & p.game_type.eq("R")].sort_values(
            ["turn_id", "pitch_number"]
        )
        p["admin"] = p.description.isin(["automatic_ball", "automatic_strike"])
        p["tracked"] = ~p.admin & p.pitch_type.notna() & p.release_speed.notna()
        g = p.groupby("turn_id").agg(
            n=("description", "size"),
            admin=("admin", "sum"),
            tracked=("tracked", "sum"),
            speeds=("release_speed", lambda x: " ".join((str(z) for z in x.dropna()))),
            labels=("description", " ".join),
            name=("hitter_name", "first"),
        )
        a = t.loc[
            t.iw.eq(1),
            [
                "year",
                "turn_id",
                "pitchless_intentional_walk",
                "n_component_plays",
                "pitch_sequence",
                "batter_id",
            ],
        ].join(g, on="turn_id")
        a["evidence"] = np.select(
            [a.tracked.gt(0), a.n.gt(0) & a.admin.eq(a.n)],
            ["tracked_pitch", "administrative_only"],
            default="unresolved",
        )
        a["flag_conflict"] = a.pitchless_intentional_walk & a.evidence.eq("tracked_pitch")
        a["in_thirty"] = a.turn_id.isin(short)
        a["strict_sequence"] = a.pitch_sequence.str.fullmatch("V+", na=False)
        tables.append(a)
        for label, mask in [("all", a.turn_id.notna()), ("in_thirty", a.in_thirty)]:
            if label == "in_thirty" and year == 2024:
                continue
            b = a[mask]
            f = b.pitchless_intentional_walk
            tracked = b.evidence.eq("tracked_pitch")
            admin = b.evidence.eq("administrative_only")
            row = dict(
                year=year,
                subset=label,
                starts=len(t) if label == "all" else len(short),
                linked=t.turn_id.isin(g.index).sum()
                if label == "all"
                else len(short & set(g.index)),
                intentional_walks=len(b),
                flagged=f.sum(),
                prior_pitches=(tracked & f).sum(),
                prior_pitches_with_type_and_speed=b.loc[tracked & f, "tracked"].sum(),
                admin_only=admin.sum(),
                unresolved=(~(tracked | admin)).sum(),
                unflagged_admin=(admin & ~f).sum(),
                multi_play_conflicts=(b.n_component_plays.gt(1) & tracked & f).sum(),
                strict_v_only=b.strict_sequence.sum(),
                strict_v_tracked=(b.strict_sequence & tracked).sum(),
                strict_v_admin_missed=(~b.strict_sequence & admin).sum(),
            )
            rows.append(row)
    pd.DataFrame(rows).to_csv(out / "pitchless_summary.csv", index=False)
    pd.concat(tables).to_csv(out / "walk_links.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))
