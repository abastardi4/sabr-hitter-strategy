"""Exploratory temporal calibration challenger. Train offsets on archived 2024 predictions only.
Run from the project root. The design was informed by a retrospective review, including 2025.
No fitting of offsets on 2025. Do not use results as fresh prospective evidence.
"""

import argparse
from pathlib import Path
import os
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax


def design(t):
    last = (t.inning >= t.scheduled) & t.bottom.eq(1) & t.score_diff.eq(0)
    lclose = (t.inning >= 8) & t.score_diff.abs().le(1)
    third = t.bases & 4 > 0
    opened = t.bases & 1 == 0
    return np.column_stack(
        [
            np.ones(len(t)),
            third,
            opened,
            t.outs.eq(1),
            t.outs.eq(2),
            lclose,
            last,
            last & third,
            last & opened,
            t.bases.eq(7),
        ]
    ).astype(float)


def load(year):
    cols = [
        "turn_id",
        "game_id",
        "bottom",
        "inning",
        "scheduled",
        "outs",
        "bases",
        "score_diff",
        "primary_outcome",
        "home_bats_first",
        "hoa_estimation_eligible",
        "eligible_start",
        "accepted",
        "contact_type",
    ]
    t = pd.read_parquet(f"data/processed/turns_{year}.parquet", columns=cols)
    p = pd.read_parquet(f"results/hoa_predictions_{year}.parquet")
    t = t[t.accepted & t.eligible_start & t.hoa_estimation_eligible].merge(
        p, on=["turn_id", "game_id"], validate="1:1"
    )
    pc = [k for k in p.columns if k.startswith("p_")]
    gr = np.array(
        [
            events.index(k[2:].split("|")[0]) if k[2:].split("|")[0] in events else len(events)
            for k in pc
        ]
    )
    P = t[pc].to_numpy()
    Q = P @ np.eye(len(events) + 1)[gr]
    y = pd.Index(events).get_indexer(t.primary_outcome)
    y = np.where(y < 0, len(events), y)
    truth = pd.Index(pc).get_indexer("p_" + t.observed_outcome)
    return (t, P, Q, gr, design(t), y, truth)


def objective(beta):
    b = beta.reshape(X.shape[1], n)
    L = logq.copy()
    L[:, :n] += X @ b
    return (
        float((logsumexp(L, axis=1) - L[np.arange(len(y)), y]).sum() + 0.5 * beta @ beta),
        (X.T @ (softmax(L, axis=1) - Y)[:, :n]).ravel() + beta,
    )


def measure(arr):
    p = arr[np.arange(len(t)), truth] * (truth >= 0)
    return (-np.log(p.clip(min=np.finfo(float).tiny)), 1 + (arr * arr).sum(1) - 2 * p)


def main():
    global \
        B, \
        P, \
        Q, \
        R, \
        S, \
        X, \
        Y, \
        _, \
        a, \
        agg, \
        b, \
        bs0, \
        bs1, \
        c, \
        change, \
        cohort, \
        critical, \
        events, \
        factors, \
        fit, \
        gr, \
        ix, \
        k, \
        keys, \
        ll0, \
        ll1, \
        logq, \
        mask, \
        n, \
        name, \
        nclasses, \
        out, \
        parser, \
        prefix, \
        row, \
        rows, \
        se, \
        t, \
        truth, \
        y
    out = (
        Path(
            os.environ.get(
                "SABR_CASE_ROOT", str(Path(__file__).resolve().parents[3] / "work/case_study")
            )
        )
        / "output"
    )
    out.mkdir(exist_ok=True)
    events = [
        "intentional_walk",
        "sac_fly",
        "grounded_into_double_play",
        "sac_bunt",
        "home_run",
        "fielders_choice",
    ]
    parser = argparse.ArgumentParser()
    parser.add_argument("--classes", type=int, choices=[1, 3, 6], default=3)
    nclasses = parser.parse_args().classes
    events = events[:nclasses]
    t, _, Q, _, X, y, _ = load(2024)
    logq = np.log(Q.clip(min=1e-300))
    n = len(events)
    Y = np.eye(n + 1)[y]
    fit = minimize(
        objective,
        np.zeros(X.shape[1] * n),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 400, "ftol": 1e-12},
    )
    assert fit.success
    B = fit.x.reshape(X.shape[1], n)
    pd.DataFrame(
        B,
        columns=events,
        index=[
            "constant",
            "third",
            "first_empty",
            "one_out",
            "two_out",
            "late_close",
            "last_tied",
            "last_tied_R3",
            "last_tied_first_empty",
            "loaded",
        ],
    ).to_csv(out / f"offsets_{nclasses}_fit_2024.csv")
    del t, X, y, Q
    t, P, Q, gr, X, y, truth = load(2025)
    factors = np.exp(np.column_stack([X @ B, np.zeros(len(t))]))
    R = P * factors[:, gr]
    R /= R.sum(1)[:, None]
    assert (R >= 0).all() and np.max(abs(R.sum(1) - 1)) < 1e-12 and ((P == 0) == (R == 0)).all()
    S = R @ np.eye(n + 1)[gr]
    ll0, bs0 = measure(P)
    ll1, bs1 = measure(R)
    cohort = pd.read_parquet("results/decisions_2025.parquet", columns=["turn_id"])
    critical = (
        (t.inning >= t.scheduled)
        & (t.bottom == 1)
        & (t.score_diff == 0)
        & (t.outs == 1)
        & (t.bases & 4 > 0)
        & ~t.home_bats_first
    )
    rows = []
    for name, ix in [
        ("all", np.ones(len(t), bool)),
        ("cohort", t.turn_id.isin(cohort.turn_id)),
        ("late_close", (t.inning >= 8) & t.score_diff.abs().le(3)),
        ("R3_one_out", (t.bases & 4 > 0) & (t.outs == 1)),
        ("last_tied_R3_one_out", critical),
        ("standard_base_masks_4_5", critical & t.bases.isin([4, 5])),
        ("no_R3", t.bases & 4 == 0),
    ]:
        row = {
            "sample": name,
            "turns": int(ix.sum()),
            "unknown_observed_class": int((truth[ix] < 0).sum()),
        }
        for prefix, a, b in [("log_loss", ll0, ll1), ("brier", bs0, bs1)]:
            change = b[ix] - a[ix]
            agg = pd.Series(change - change.mean()).groupby(t.loc[ix, "game_id"].to_numpy()).sum()
            se = np.sqrt((agg**2).sum() * len(agg) / (len(agg) - 1)) / ix.sum()
            row.update(
                {
                    prefix + "_original": a[ix].mean(),
                    prefix + "_offset": b[ix].mean(),
                    prefix + "_delta": change.mean(),
                    prefix + "_game_se": se,
                }
            )
        for k in [
            "intentional_walk",
            "sac_fly",
            "grounded_into_double_play",
            "sac_bunt",
            "home_run",
            "fielders_choice",
            "strikeout",
            "walk",
        ]:
            keys = [c for c in t if c.startswith("p_")]
            mask = [c.startswith("p_" + k + "|") for c in keys]
            row[k + "_actual"] = int(t.loc[ix, "primary_outcome"].eq(k).sum())
            row[k + "_original"] = P[:, mask][ix].sum()
            row[k + "_offset"] = R[:, mask][ix].sum()
        rows.append(row)
    a = pd.DataFrame(rows)
    a.to_csv(out / f"challenger_{nclasses}_2025.csv", index=False)
    print(a.iloc[:, :17].round(6).to_string(index=False))
