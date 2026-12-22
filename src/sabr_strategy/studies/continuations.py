"""Evaluate archived win forecasts and the earlier-season stationary reference on identical held-out starts."""

import gc
from pathlib import Path
import os
from types import SimpleNamespace
import numpy as np
import pandas as pd
from sabr_strategy.models import (
    STATE_COLUMNS,
    JointTransitionModel,
    available_dates,
    state_from_row,
)
from sabr_strategy.pipeline import Reference, load_model_turns


def calculate(year):
    tr = load_model_turns(".", range(2015, year))
    t = load_model_turns(".", [year])
    assert available_dates(tr).max() < t.game_date.min()
    assert not set(tr.game_id) & set(t.game_id)
    ref = Reference(SimpleNamespace(transitions=JointTransitionModel().fit(tr)))
    del tr
    gc.collect()
    wp = (
        pd.read_parquet(f"results/win_predictions_{year}.parquet")
        .set_index("turn_id")
        .loc[t.turn_id]
    )
    assert wp.index.is_unique and wp.model_name.eq("tree").all()
    assert pd.to_datetime(wp.training_cutoff).max() < t.game_date.min()
    assert np.array_equal(t.home_win, wp.observed_home_win)
    states = list(STATE_COLUMNS)
    p = {}
    for record in t[states].drop_duplicates().to_dict("records"):
        p[tuple((record[k] for k in states))] = ref.league_win.estimate(
            state_from_row(record)
        ).probability
    pl = np.array([p[key] for key in t[states].itertuples(index=False, name=None)])
    pt = wp.p_home_win.to_numpy()
    y = t.home_win.to_numpy().astype(bool)
    eps = np.finfo(float).eps

    def losses(prob):
        return (-np.log(np.clip(np.where(y, prob, 1 - prob), eps, 1 - eps)), (y - prob) ** 2)

    assert ((pl >= 0) & (pl <= 1) & (pt >= 0) & (pt <= 1)).all()
    masks = {
        "all": np.ones(len(t), bool),
        "late_close": (t.inning >= 8) & t.score_diff.abs().le(3),
        "extras": t.inning.gt(t.scheduled),
        "two_outs": t.outs.eq(2),
        "double_play_opportunity": t.outs.le(1) & (t.bases & 1 > 0),
        "last_tied_third_one_out": (t.inning >= t.scheduled)
        & t.bottom.eq(1)
        & t.score_diff.eq(0)
        & t.outs.eq(1)
        & (t.bases & 4 > 0)
        & ~t.home_bats_first,
    }
    reference = pd.read_csv("results/continuation_comparison.csv").set_index(
        ["population", "model"]
    )
    for k, ix in masks.items():
        ix = np.asarray(ix, bool)
        g, count = pd.factorize(t.game_id[ix])
        row = dict(year=year, population=k, n=int(ix.sum()), games=len(count))
        for loss, a, b in zip(["log_loss", "brier"], losses(pl), losses(pt), strict=True):
            d = (b - a)[ix]
            v = np.bincount(g, weights=d - d.mean())
            se = np.sqrt(len(v) / (len(v) - 1) * (v @ v)) / len(d)
            row.update(
                {
                    loss + "_league": a[ix].mean(),
                    loss + "_tree": b[ix].mean(),
                    loss + "_delta": d.mean(),
                    loss + "_lo": d.mean() - 1.96 * se,
                    loss + "_hi": d.mean() + 1.96 * se,
                }
            )
            if year == 2025 and k != "last_tied_third_one_out":
                for model, z in [("stationary_league_reference", a), ("frozen_challenger", b)]:
                    np.testing.assert_allclose(
                        z[ix].mean(), reference.loc[(k, model), loss], rtol=0, atol=1e-10
                    )
        rows.append(row)
        print(year, k, row["log_loss_delta"], row["log_loss_lo"], row["log_loss_hi"], flush=True)
    for obj in (ref.league_win, ref.half):
        for name in dir(obj):
            attr = getattr(obj, name)
            if hasattr(attr, "cache_clear"):
                attr.cache_clear()


def main():
    global out, rows, year
    out = (
        Path(
            os.environ.get(
                "SABR_CASE_ROOT", str(Path(__file__).resolve().parents[3] / "work/case_study")
            )
        )
        / "output"
    )
    rows = []
    for year in (2024, 2025):
        calculate(year)
        gc.collect()
        pd.DataFrame(rows).to_csv(out / "paired_win.csv", index=False)
