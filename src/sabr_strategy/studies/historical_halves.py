"""Independent case baseline. Construct labels directly from prior plays with no sabr_strategy model code."""

from pathlib import Path
import os
import numpy as np
import pandas as pd


def main():
    global cache, cols, diff, gap, group, h, half, out, root, rows, t, types, y
    root = Path(
        os.environ.get(
            "SABR_CASE_ROOT", str(Path(__file__).resolve().parents[3] / "work/case_study")
        )
    )
    cache = root / "work"
    cache.mkdir(exist_ok=True)
    out = root / "output"
    cols = "turn_id game_id game_date completion_date year turn_number batter_id inning bottom score_diff home_bats_first outs bases scheduled automatic_runner home_win runs intervening_runs outs_after ends_half primary_outcome contact_type hoa_estimation_eligible accepted eligible_start".split()
    types = ["ground_ball", "fly_ball", "line_drive", "popup"]
    rows = []
    for y in range(2015, 2026):
        t = pd.read_parquet(f"data/processed/turns_{y}.parquet", columns=cols)
        t = (
            t[t.accepted & t.eligible_start & ~t.home_bats_first]
            .sort_values(["game_id", "turn_number"])
            .reset_index(drop=True)
        )
        assert not t.duplicated(["game_id", "turn_number"]).any()
        assert pd.to_datetime(t.game_date).dt.year.eq(y).all()
        assert (
            t.completion_date.dropna().empty
            or pd.to_datetime(t.completion_date.dropna()).dt.year.max() <= y
        )
        assert t.runs.ge(0).all()
        group = ["game_id", "inning", "bottom"]
        h = t.groupby(group, sort=False)
        t["complete"] = h.outs_after.transform("last").eq(3)
        t["remaining"] = (h.runs.transform("sum") - h.runs.cumsum() + t.runs).astype(int)
        t["first_scores_multiple_on_hr"] = (
            (t.primary_outcome.eq("home_run") & t.intervening_runs.eq(0) & t.runs.gt(1))
            .astype("Float64")
            .where(t.runs.gt(0))
        )
        t["multiple_at_first_score"] = (
            t.groupby(group, sort=False).first_scores_multiple_on_hr.bfill().fillna(0).astype(int)
        )
        t["any_run"] = t.remaining.ge(1).astype(int)
        t["one"] = t.remaining.eq(1).astype(int)
        t["one_if_tied_last"] = t.any_run * (1 - t.multiple_at_first_score)
        t["win"] = np.where(t.bottom.eq(1), t.home_win, 1 - t.home_win)
        t["margin"] = np.where(t.bottom.eq(1), t.score_diff, -t.score_diff)
        t["end_margin"] = t.margin + t.remaining
        t["fair"] = t.contact_type.isin(types) & ~t.primary_outcome.eq("home_run")
        t["group"] = np.select(
            [
                t.primary_outcome.eq("strikeout"),
                t.primary_outcome.eq("home_run"),
                t.fair,
                t.primary_outcome.eq("walk"),
                t.primary_outcome.eq("intentional_walk"),
            ],
            ["K", "HR", "C", "BB", "IBB"],
            default="other",
        )
        t["cell"] = (t.outs * 8 + t.bases).astype(int)
        t["donor_half"] = t.inning.lt(t.scheduled) & t.complete
        half = t.groupby(group, sort=False).agg(
            start=("score_diff", "first"), runs=("runs", "sum"), last=("bottom", "last")
        )
        diff = half.groupby(level=0).start.shift(-1) - half.start
        gap = diff - (2 * half["last"] - 1) * half.runs
        assert gap.dropna().eq(0).all()
        rows.append(
            dict(
                year=y,
                starts=len(t),
                games=t.game_id.nunique(),
                complete_nonfinal=t.donor_half.sum(),
                scoreboard_links=gap.notna().sum(),
                scoreboard_errors=gap.dropna().ne(0).sum(),
                pre_final_excluded=(t.inning.lt(t.scheduled) & ~t.complete).sum(),
                extra_games=t.loc[t.inning.gt(t.scheduled), "game_id"].nunique(),
            )
        )
        t.drop(
            columns=[
                "first_scores_multiple_on_hr",
                "game_date",
                "completion_date",
                "turn_number",
                "accepted",
                "eligible_start",
                "home_bats_first",
                "multiple_at_first_score",
            ]
        ).to_parquet(cache / f"halves_{y}.parquet", index=False)
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(out / "half_inputs.csv", index=False)
