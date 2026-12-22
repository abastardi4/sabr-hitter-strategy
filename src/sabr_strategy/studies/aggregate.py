"""Aggregate paired one-season comparisons and check transfer of hitter-specific descriptive swing differences."""

from pathlib import Path
import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def pool(t):
    assert len(t) == 7
    summary = {"n": t.n.sum()}
    for met in ["log", "brier"]:
        for col in ["base", "new", "delta"]:
            summary[met + "_" + col] = np.average(t[met + "_" + col], weights=t.n)
        summary[met + "_better_years"] = int((t[met + "_delta"] < 0).sum())
        summary[met + "_upper_below_zero_years"] = int((t[met + "_hi"] < 0).sum())
    return summary


def main():
    global \
        a, \
        b, \
        col, \
        e, \
        events, \
        group, \
        h, \
        l, \
        m, \
        method, \
        name, \
        out, \
        pairs, \
        pred, \
        q, \
        r, \
        ref, \
        s, \
        summary, \
        t, \
        transfer, \
        v, \
        var, \
        x, \
        y
    out = (
        Path(
            os.environ.get(
                "SABR_CASE_ROOT", str(Path(__file__).resolve().parents[3] / "work/case_study")
            )
        )
        / "output"
    )
    r = pd.read_csv(out / "rolling_scores.csv")
    pairs = pd.read_csv(out / "variant_pairs.csv")
    summary = []
    events = []
    for (group, v), t in r.groupby(["group", "variant"]):
        summary.append(dict(group=group, reference=0, candidate=v, **pool(t)))
        for col in t:
            if not col.endswith("_observed"):
                continue
            name = col.removesuffix("_observed")
            q = t[name + "_brier_delta"]
            events.append(
                dict(
                    group=group,
                    candidate=v,
                    event=name,
                    n=t.n.sum(),
                    observed=t[col].sum(),
                    original=t[name + "_base"].sum(),
                    recalibrated=t[name + "_new"].sum(),
                    brier_change=np.average(q, weights=t.n),
                    better_years=(q < 0).sum(),
                )
            )
    for (group, l, h), t in pairs.groupby(["group", "reference", "candidate"]):
        summary.append(dict(group=group, reference=l, candidate=h, **pool(t)))
    s = pd.DataFrame(summary)
    s.to_csv(out / "pooled_scores.csv", index=False)
    pd.DataFrame(events).to_csv(out / "family_scores.csv", index=False)
    m = pd.read_csv(out / "matched_swing_diagnostics.csv")
    a = m[m.year.eq(2024)].set_index("hitter").sort_index()
    b = m[m.year.eq(2025)].set_index("hitter").sort_index()
    assert a.index.equals(b.index) and len(a) == 27
    transfer = []
    for var in ["miss_diff", "inplay_diff", "foul_or_tip_diff", "ev_diff"]:
        x = a[var].to_numpy()
        y = b[var].to_numpy()
        assert np.isfinite(x).all() and np.isfinite(y).all()
        for method, pred in [
            ("zero", np.zeros(len(x))),
            ("pooled_2024", np.full(len(x), x.mean())),
            ("own_2024", x),
        ]:
            e = abs(y - pred)
            ref = abs(y - x.mean())
            transfer.append(
                dict(
                    metric=var,
                    forecast=method,
                    players=len(x),
                    avg_2024=x.mean(),
                    avg_2025=y.mean(),
                    spearman_24_vs_25=spearmanr(x, y).statistic,
                    mae=e.mean(),
                    rmse=np.sqrt(np.mean(e**2)),
                    smaller_error_than_pool=int((e < ref).sum()),
                    larger_error_than_pool=int((e > ref).sum()),
                )
            )
    pd.DataFrame(transfer).to_csv(out / "hitter_transfer.csv", index=False)
    print(s[s.group.isin(["league", "fixed_hitters"])].round(7).to_string(index=False))
    print(pd.DataFrame(transfer).round(5).to_string(index=False))
