"""Paired scoring of the same 1-, 3- and 6-family offsets in seven forward seasons.
Run rolling_inputs.py first. Features, penalty and label conventions are inherited from challenger.py.
"""

from pathlib import Path
import os
import numpy as np
import pandas as pd
from scipy.optimize import minimize


def build(year):
    t = pd.read_parquet(cache / f"replay_{year}.parquet")
    tied = ((t.inning >= t.scheduled) & t.bottom.eq(1) & t.score_diff.eq(0)).to_numpy(bool)
    close = ((t.inning >= 8) & t.score_diff.abs().le(1)).to_numpy(bool)
    third = t.bases & 4 > 0
    opened = t.bases & 1 == 0
    x = np.column_stack(
        [
            np.ones(len(t)),
            third,
            opened,
            t.outs.eq(1),
            t.outs.eq(2),
            close,
            tied,
            tied & third,
            tied & opened,
            t.bases.eq(7),
        ]
    ).astype(float)
    key = x.astype(np.int32) @ 2 ** np.arange(10)
    _, take, idx = np.unique(key, return_index=True, return_inverse=True)
    X = x[take]
    y = pd.Index(events).get_indexer(t.primary_outcome)
    y[y < 0] = 6
    q = t[[f"q{j}" for j in range(7)]].to_numpy()
    sq = t[[f"sq{j}" for j in range(7)]].to_numpy()
    return (t, X, idx, y, q, sq)


def fit(data, n):
    t, X, i, y, q, sq = data
    Q = q[:, :n].copy()
    rest = q[:, n:].sum(1)
    ysum = np.bincount(i * 7 + y, minlength=len(X) * 7).reshape(len(X), 7)[:, :n]

    def lossgrad(b):
        B = b.reshape(10, n)
        score = X @ B
        mult = np.exp(score)[i]
        qf = Q * mult
        z = rest + qf.sum(1)
        value = np.log(z).sum() - np.sum(ysum * score) + 0.5 * b @ b
        w = qf / z[:, None]
        errors = np.stack([np.bincount(i, weights=a, minlength=len(X)) for a in w.T], axis=1) - ysum
        return (value, (X.T @ errors).ravel() + b)

    f = minimize(
        lossgrad,
        np.zeros(10 * n),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 400, "ftol": 1e-12},
    )
    assert f.success
    return f.x.reshape(10, n)


def summary_pair(game, original, candidate):
    a = original
    b = candidate
    delta = b - a
    m = delta.mean()
    u = np.bincount(pd.factorize(game)[0], weights=delta - m)
    se = np.sqrt(len(u) / (len(u) - 1) * (u @ u)) / len(delta)
    return dict(
        base=a.mean(), new=b.mean(), delta=m, game_se=se, lo=m - 1.96 * se, hi=m + 1.96 * se
    )


def test(data, B, year, store_losses=None):
    t, X, i, y, q, sq = data
    n = B.shape[1]
    mult = np.ones_like(q)
    mult[:, :n] = np.exp(X @ B)[i]
    mult /= (q * mult).sum(1)[:, None]
    adjusted = q * mult
    assert np.max(abs(adjusted.sum(1) - 1)) < 1e-11 and (adjusted >= 0).all()
    old = t.prob_observed.to_numpy()
    new = old * mult[np.arange(len(t)), y]
    lb = -np.log(np.maximum(old, np.finfo(float).tiny))
    ln = -np.log(np.maximum(new, np.finfo(float).tiny))
    bb = 1 + sq.sum(1) - 2 * old
    bn = 1 + (mult**2 * sq).sum(1) - 2 * new
    last = (
        (t.inning >= t.scheduled)
        & (t.bottom == 1)
        & (t.score_diff == 0)
        & (t.outs == 1)
        & (t.bases & 4 > 0)
        & ~t.home_bats_first
    )
    groups = {
        "league": np.ones(len(t), bool),
        "fixed_hitters": t.batter_id.isin(cohort),
        "late_close": (t.inning >= 8) & t.score_diff.abs().le(3),
        "third_one_out": (t.bases & 4 > 0) & t.outs.eq(1),
        "last_tied_third_one_out": last,
        "other": ~last,
    }
    if store_losses is not None:
        store_losses[n] = (ln, bn)
    scores = []
    for group, ix in groups.items():
        ix = np.asarray(ix, bool)
        game = t.game_id[ix]
        row = dict(
            test_year=year,
            calibration_year=year - 1,
            variant=n,
            group=group,
            n=ix.sum(),
            games=game.nunique(),
            zero_prob=(old[ix] == 0).sum(),
        )
        for kind, l, r in [("log", lb, ln), ("brier", bb, bn)]:
            row.update({f"{kind}_{k}": v for k, v in summary_pair(game, l[ix], r[ix]).items()})
        for j, k in enumerate(events):
            row[k + "_observed"] = int((y[ix] == j).sum())
            row[k + "_base"] = q[ix, j].sum()
            row[k + "_new"] = adjusted[ix, j].sum()
            row[k + "_brier_delta"] = np.mean(
                (adjusted[ix, j] - (y[ix] == j)) ** 2 - (q[ix, j] - (y[ix] == j)) ** 2
            )
        scores.append(row)
    return scores


def main():
    global \
        B, \
        a, \
        b, \
        cache, \
        coef, \
        cohort, \
        comp, \
        comparisons, \
        current, \
        events, \
        family, \
        fixed, \
        group, \
        h, \
        ix, \
        j, \
        k, \
        l, \
        label, \
        memo, \
        met, \
        n, \
        out, \
        pairs, \
        parameters, \
        prev, \
        prior, \
        r, \
        records, \
        root, \
        row, \
        same, \
        sample, \
        scores, \
        t, \
        v, \
        w, \
        year, \
        z
    root = Path(
        os.environ.get(
            "SABR_CASE_ROOT", str(Path(__file__).resolve().parents[3] / "work/case_study")
        )
    )
    out = root / "output"
    cache = root / "work"
    events = [
        "intentional_walk",
        "sac_fly",
        "grounded_into_double_play",
        "sac_bunt",
        "home_run",
        "fielders_choice",
    ]
    cohort = set(
        pd.read_parquet("data/processed/cohort_turns.parquet", columns=["batter_id"]).batter_id
    )
    assert len(cohort) == 27
    scores = []
    pairs = []
    parameters = []
    prev = build(2018)
    for year in range(2019, 2026):
        current = build(year)
        assert not set(prev[0].game_id) & set(current[0].game_id)
        memo = {}
        for n in [1, 3, 6]:
            B = fit(prev, n)
            for j, coef in enumerate(B):
                for family, w in zip(events[:n], coef, strict=True):
                    parameters.append(
                        dict(
                            test_year=year,
                            calibration_year=year - 1,
                            variant=n,
                            family=family,
                            feature_index=j,
                            coefficient=w,
                        )
                    )
            records = test(current, B, year, memo)
            scores += records
            print(
                year,
                n,
                round(records[0]["log_delta"], 6),
                round(records[0]["brier_delta"], 6),
                flush=True,
            )
            pd.DataFrame(scores).to_csv(out / "rolling_scores.csv", index=False)
        t = current[0]
        for label, ix in [
            ("league", np.ones(len(t), bool)),
            ("fixed_hitters", t.batter_id.isin(cohort)),
            ("late_close", (t.inning >= 8) & t.score_diff.abs().le(3)),
        ]:
            for l, h in [(1, 3), (3, 6)]:
                row = dict(year=year, group=label, n=ix.sum(), reference=l, candidate=h)
                for met, a, b in zip(["log", "brier"], memo[l], memo[h], strict=True):
                    row.update(
                        {
                            met + "_" + k: v
                            for k, v in summary_pair(t.game_id[ix], a[ix], b[ix]).items()
                        }
                    )
                pairs.append(row)
        prev = current
    pd.DataFrame(parameters).to_csv(out / "annual_parameters.csv", index=False)
    pd.DataFrame(pairs).to_csv(out / "variant_pairs.csv", index=False)
    r = pd.DataFrame(scores)
    assert len(r) == 7 * 3 * 6
    comparisons = []
    for n in (1, 3, 6):
        prior = pd.read_csv(out / f"challenger_{n}_2025.csv").set_index("sample")
        z = r[(r.test_year == 2025) & (r.variant == n)].set_index("group")
        fixed = pd.read_csv(out / f"offsets_{n}_fit_2024.csv", index_col=0).to_numpy()
        same = pd.DataFrame(test(current, fixed, 2025)).set_index("group")
        for sample, group in [
            ("all", "league"),
            ("cohort", "fixed_hitters"),
            ("late_close", "late_close"),
            ("last_tied_R3_one_out", "last_tied_third_one_out"),
        ]:
            for k, l in [
                ("log_loss_original", "log_base"),
                ("log_loss_offset", "log_new"),
                ("brier_original", "brier_base"),
                ("brier_offset", "brier_new"),
            ]:
                np.testing.assert_allclose(
                    prior.loc[sample, k], same.loc[group, l], rtol=0, atol=1e-11
                )
                comparisons.append(
                    dict(
                        variant=n,
                        group=group,
                        metric=l,
                        full_matrix=prior.loc[sample, k],
                        fixed_grouped=same.loc[group, l],
                        independent_refit=z.loc[group, l],
                        abs_score_difference=abs(prior.loc[sample, k] - same.loc[group, l]),
                        abs_refit_difference=abs(prior.loc[sample, k] - z.loc[group, l]),
                    )
                )
    comp = pd.DataFrame(comparisons)
    comp.to_csv(out / "score_equivalence.csv", index=False)
    print(
        "Max scoring and refit differences",
        comp.abs_score_difference.max(),
        comp.abs_refit_difference.max(),
    )
