"""Single temporal replay of administrative-only IBB risk for the 27 hitters. Not an intervention."""

from pathlib import Path
import os
import numpy as np
import pandas as pd
from scipy.optimize import brentq


def data(year):
    valid = cohort.loc[
        cohort.year.eq(year)
        & cohort.accepted
        & cohort.eligible_start
        & cohort.hoa_estimation_eligible,
        "turn_id",
    ]
    t = (
        pd.read_parquet(cache / f"replay_{year}.parquet")
        .set_index("turn_id")
        .loc[valid]
        .reset_index()
    )
    assert t.turn_id.is_unique
    u = walks[walks.turn_id.isin(t.turn_id)]
    assert set(u.turn_id) == set(t.loc[t.primary_outcome.eq("intentional_walk"), "turn_id"])
    return (
        t,
        t.turn_id.isin(u.loc[u.evidence.eq("administrative_only"), "turn_id"])
        .astype(int)
        .to_numpy(),
    )


def tilt(p, z):
    return p * np.exp(z) / (1 - p + p * np.exp(z))


def loss(p):
    assert np.all((p >= 0) & (p < 1))
    return {
        "log": -np.log(np.clip(np.where(y == 1, p, 1 - p), np.finfo(float).tiny, 1)),
        "brier": (y - p) ** 2,
    }


def main():
    global \
        a, \
        alpha, \
        b, \
        base, \
        cache, \
        candidate, \
        coef, \
        cohort, \
        delta, \
        df, \
        f, \
        g, \
        gid, \
        group, \
        j, \
        k, \
        m, \
        mask, \
        offsets, \
        opened, \
        out, \
        p, \
        p_given, \
        pr, \
        preds, \
        prior, \
        q, \
        qa, \
        qf, \
        qfa, \
        r3, \
        refname, \
        res, \
        row, \
        se, \
        third, \
        tied, \
        u, \
        v, \
        value, \
        w, \
        walks, \
        x, \
        xa, \
        y, \
        y0
    out = (
        Path(
            os.environ.get(
                "SABR_CASE_ROOT", str(Path(__file__).resolve().parents[3] / "work/case_study")
            )
        )
        / "output"
    )
    cache = out.parent / "work"
    walks = pd.read_csv(out / "walk_links.csv")
    cohort = pd.read_parquet("data/processed/cohort_turns.parquet")
    assert not walks.evidence.eq("unresolved").any()
    a, y0 = data(2024)
    b, y = data(2025)
    p_given = y0.sum() / a.primary_outcome.eq("intentional_walk").sum()
    assert not set(a.game_id) & set(b.game_id)
    preds = {
        "constant_2024": np.full(len(b), y0.mean()),
        "all_ibb_as_proxy": b.q0.to_numpy(),
        "original_scaled": p_given * b.q0.to_numpy(),
    }
    tied = (b.inning >= b.scheduled) & b.bottom.eq(1) & b.score_diff.eq(0)
    third = b.bases & 4 > 0
    opened = b.bases & 1 == 0
    x = np.column_stack(
        [
            np.ones(len(b)),
            third,
            opened,
            b.outs.eq(1),
            b.outs.eq(2),
            (b.inning >= 8) & b.score_diff.abs().le(1),
            tied,
            tied & third,
            tied & opened,
            b.bases.eq(7),
        ]
    ).astype(float)
    for v in (1, 3, 6):
        offsets = pd.read_csv(out / f"offsets_{v}_fit_2024.csv", index_col=0).to_numpy()
        q = b[[f"q{j}" for j in range(v)]].to_numpy()
        qf = q * np.exp(x @ offsets)
        pr = qf[:, 0] / (1 + (qf - q).sum(1))
        preds[f"calibrated_{v}_scaled"] = pr * p_given
    coef = pd.read_csv(out / "annual_parameters.csv")
    w = coef[(coef.test_year == 2024) & (coef.variant == 3)].pivot(
        index="feature_index", columns="family", values="coefficient"
    )
    w = w[["intentional_walk", "sac_fly", "grounded_into_double_play"]].to_numpy()
    u = (a.inning >= a.scheduled) & a.bottom.eq(1) & a.score_diff.eq(0)
    r3 = a.bases & 4 > 0
    f = a.bases & 1 == 0
    xa = np.column_stack(
        [
            np.ones(len(a)),
            r3,
            f,
            a.outs.eq(1),
            a.outs.eq(2),
            (a.inning >= 8) & a.score_diff.abs().le(1),
            u,
            u & r3,
            u & f,
            a.bases.eq(7),
        ]
    ).astype(float)
    qa = a[["q0", "q1", "q2"]].to_numpy()
    qfa = qa * np.exp(xa @ w)
    prior = qfa[:, 0] / (1 + (qfa - qa).sum(1))
    assert abs(prior.sum() - 43.148334) < 0.005
    alpha = brentq(
        lambda z: tilt(prior, z).sum() - a.primary_outcome.eq("intentional_walk").sum(), -10, 10
    )
    preds["calibrated_3_cohort_scaled"] = p_given * tilt(
        preds["calibrated_3_scaled"] / p_given, alpha
    )
    print(
        "Prior IBB forecast, actual and intercept",
        prior.sum(),
        a.primary_outcome.eq("intentional_walk").sum(),
        alpha,
    )
    res = []
    for refname in ("original_scaled", "constant_2024", "calibrated_3_scaled"):
        base = loss(preds[refname])
        for k, p in preds.items():
            candidate = loss(p)
            for group, mask in [
                ("all", np.ones(len(y), bool)),
                ("late_close", ((b.inning >= 8) & b.score_diff.abs().le(3)).to_numpy()),
                (
                    "last_tied_third_one_out",
                    (tied & third & b.outs.eq(1) & ~b.home_bats_first).to_numpy(),
                ),
                ("outside_last_tied", (~tied).to_numpy()),
            ]:
                gid = pd.factorize(b.game_id[mask])[0]
                row = dict(
                    target="administrative_only_intentional_walk",
                    group=group,
                    reference=refname,
                    variant=k,
                    n_train=len(a),
                    walk_train=int(a.primary_outcome.eq("intentional_walk").sum()),
                    admin_train=int(y0.sum()),
                    admin_share_train=p_given,
                    odds_intercept=alpha if k == "calibrated_3_cohort_scaled" else 0,
                    n=mask.sum(),
                    games=len(np.unique(gid)),
                    observed=y[mask].sum(),
                    predicted=p[mask].sum(),
                    zero_on_event=(mask & (y == 1) & (p == 0)).sum(),
                )
                for m, value in candidate.items():
                    delta = (value - base[m])[mask]
                    g = np.bincount(gid, weights=delta - delta.mean())
                    se = (g @ g * len(g) / (len(g) - 1)) ** 0.5 / len(delta)
                    row.update(
                        {
                            m: value[mask].mean(),
                            m + "_change": delta.mean(),
                            m + "_lo": delta.mean() - 1.96 * se,
                            m + "_hi": delta.mean() + 1.96 * se,
                        }
                    )
                res.append(row)
    df = pd.DataFrame(res)
    df.to_csv(out / "opportunity_test.csv", index=False)
    print(
        df[(df.reference == "original_scaled") & (df.group == "all")]
        .round(6)
        .to_string(index=False)
    )
