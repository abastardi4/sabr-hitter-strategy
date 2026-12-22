"""Check transport of historical run sequences into late states. No observed class enters pre-turn forecasts.
Includes both independent baselines and archived models for 2025. All scenario columns are associative.
"""

from pathlib import Path
import os
import numpy as np
import pandas as pd


def price(frame, name, event):
    ix = pd.MultiIndex.from_arrays([frame.cell, np.broadcast_to(event, (len(frame),))])
    return lookup.loc[ix, name].to_numpy()


def stats(frame, state, population, method, metric, actual, new, ref=None):
    assert len(new) == len(frame) and np.isfinite(new).all()
    if ref is None:
        ref = np.full(len(frame), np.nan)
    new = np.array(new)
    ref = np.array(ref)
    y = np.asarray(actual, dtype=float)
    games, unique = pd.factorize(frame.game_id)

    def limits(delta):
        m = delta.mean()
        v = np.bincount(games, weights=delta - m)
        se = np.sqrt(len(v) / (len(v) - 1) * (v @ v)) / len(delta) if len(v) > 1 else np.nan
        return (m, m - 1.96 * se, m + 1.96 * se)

    err = limits(new - y)
    sq = limits((new - y) ** 2 - (ref - y) ** 2)
    return dict(
        state=state,
        group=population,
        method=method,
        outcome=metric,
        n=len(y),
        games=len(unique),
        observed=y.mean(),
        forecast=new.mean(),
        error=err[0],
        error_lo=err[1],
        error_hi=err[2],
        brier=np.square(new - y).mean(),
        ref_brier=np.square(ref - y).mean(),
        brier_delta=sq[0],
        brier_lo=sq[1],
        brier_hi=sq[2],
    )


def main():
    global \
        b, \
        baseline, \
        cache, \
        comp, \
        cond, \
        est, \
        f, \
        group, \
        i, \
        ix, \
        k, \
        label, \
        lookup, \
        metric, \
        one, \
        out, \
        personal, \
        pooled, \
        pre, \
        prices, \
        profile, \
        r, \
        r3, \
        root, \
        rows, \
        shape, \
        spec, \
        state, \
        t, \
        test, \
        tr, \
        typ, \
        v, \
        wp, \
        year, \
        yr
    root = Path(
        os.environ.get(
            "SABR_CASE_ROOT", str(Path(__file__).resolve().parents[3] / "work/case_study")
        )
    )
    cache = root / "work"
    out = root / "output"
    prices = pd.read_csv(out / "event_prices.csv").query("era=='full'").copy()
    prices["cell"] = 8 * prices.outs + prices.bases
    lookup = prices.set_index(["cell", "event"])
    t = pd.read_parquet(cache / "halves_2025.parquet")
    assert t.year.eq(2025).all()
    wp = pd.read_parquet("results/win_predictions_2025.parquet").set_index("turn_id").loc[t.turn_id]
    assert np.array_equal(t.home_win, wp.observed_home_win)
    t["tree"] = np.where(t.bottom == 1, wp.p_home_win, 1 - wp.p_home_win)
    t["state"] = np.select(
        [(t.inning >= t.scheduled) & t.bottom.eq(1) & t.margin.eq(-k) for k in (0, 1, 2)]
        + [(t.scheduled == 9) & t.inning.eq(i) & t.bottom.eq(0) & t.margin.eq(0) for i in (3, 9)],
        ["home_down_0", "home_down_1", "home_down_2", "away_tied_top_3", "away_tied_top_9"],
        default="other",
    )
    rows = []
    for state, b in t[t.state.ne("other")].groupby("state"):
        one = "one_if_tied_last" if state == "home_down_0" else "state_one"
        r3 = (b.outs == 1) & (b.bases & 4 > 0)
        for label, ix in [
            ("all", b.turn_id.notna()),
            ("R3_1out", r3),
            ("K", b.group.eq("K")),
            ("HR", b.group.eq("HR")),
            ("C", b.group.eq("C")),
            ("R3_1out_K", r3 & b.group.eq("K")),
            ("R3_1out_C", r3 & b.group.eq("C")),
            ("R3_1out_IBB", r3 & b.group.eq("IBB")),
        ]:
            f = b[ix]
            if len(f) == 0:
                continue
            pre = label in ("all", "R3_1out")
            k = "all" if pre else label.split("_")[-1]
            if k == "IBB":
                continue
            for metric, spec in [("any_run", "state_any"), ("one", one), ("win", state)]:
                baseline = f.tree if pre and metric == "win" else None
                rows.append(
                    stats(
                        f,
                        state,
                        label,
                        "start" if pre else "conditional_on_event",
                        metric,
                        f[metric],
                        price(f, spec, k),
                        baseline,
                    )
                )
    pd.DataFrame(rows).to_csv(out / "transport_validation.csv", index=False)
    profile = pd.read_csv(out / "profile_estimates.csv")
    typ = ["ground_ball", "fly_ball", "line_drive", "popup"]
    r = []
    for year in (2024, 2025):
        est = profile[profile.forecast_year.eq(year)].set_index("batter_id")
        tr = pd.concat(
            [
                pd.read_parquet(
                    cache / f"halves_{yr}.parquet",
                    columns=[
                        "cell",
                        "donor_half",
                        "group",
                        "contact_type",
                        "one",
                        "any_run",
                        "remaining",
                    ],
                )
                for yr in range(2015, year)
            ],
            ignore_index=True,
        )
        tr = tr[tr.donor_half & tr.group.eq("C")]
        test = pd.read_parquet(cache / f"halves_{year}.parquet")
        f = test[
            test.donor_half
            & test.group.eq("C")
            & test.batter_id.isin(est.index)
            & test.hoa_estimation_eligible
        ]
        for metric in ["one", "any_run", "remaining"]:
            cond = (
                tr.groupby(["cell", "contact_type"])[metric]
                .mean()
                .unstack()
                .loc[f.cell, typ]
                .to_numpy()
            )
            pooled = tr.groupby("cell")[metric].mean().loc[f.cell].to_numpy()
            shape = est.loc[f.batter_id, ["posterior_" + k for k in typ]].to_numpy()
            group = est[["posterior_" + k for k in typ]].mean().to_numpy()
            personal = (cond * shape).sum(axis=1)
            for comp, v in [("league_state", pooled), ("equal_hitter", cond @ group)]:
                r.append(stats(f, year, comp, "prior_shape", metric, f[metric], personal, v))
    v = pd.DataFrame(r).rename(
        columns={
            "state": "year",
            "group": "reference",
            "brier": "mse",
            "ref_brier": "ref_mse",
            "brier_delta": "mse_delta",
            "brier_lo": "mse_lo",
            "brier_hi": "mse_hi",
        }
    )
    v.to_csv(out / "shape_to_runs.csv", index=False)
    print(
        v[["year", "reference", "outcome", "n", "mse_delta", "mse_lo", "mse_hi"]]
        .round(7)
        .to_string(index=False)
    )
