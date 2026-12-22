"""Independent hitter comparison. Estimate base rates and contact shape from prior outcomes only.
The player conditioning target is the distribution given a class of outcomes. This does not observe a new plan.
"""

from pathlib import Path
import os
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import digamma, gammaln


def load(y):
    f = pd.read_parquet(
        cache / f"halves_{y}.parquet",
        columns=[
            "year",
            "game_id",
            "batter_id",
            "cell",
            "hoa_estimation_eligible",
            "group",
            "contact_type",
            "donor_half",
            "any_run",
            "one",
            "remaining",
            "inning",
            "scheduled",
        ],
    )
    return f[f.hoa_estimation_eligible].copy()


def counts(frame, measure, labels):
    return pd.crosstab(frame.batter_id, frame[measure]).reindex(
        index=names.index, columns=labels, fill_value=0
    )


def estimate(X):
    a = X.to_numpy().astype(float)
    N = a.sum(axis=1)
    mu = a.sum(axis=0) / N.sum()

    def nll(B):
        alpha = np.exp(B)
        total = alpha.sum()
        ll = (
            gammaln(total) - gammaln(N + total) + (gammaln(a + alpha) - gammaln(alpha)).sum(axis=1)
        ).sum()
        grad = (digamma(total) - digamma(N + total)).sum() + (
            digamma(a + alpha) - digamma(alpha)
        ).sum(axis=0)
        return (-ll, -grad * alpha)

    fit = minimize(
        nll, np.log(mu * 50), method="L-BFGS-B", jac=True, options={"ftol": 1e-12, "maxiter": 500}
    )
    assert fit.success
    alpha = np.exp(fit.x)
    post = (a + alpha) / (N[:, None] + alpha.sum())
    return (mu, pd.DataFrame(post, index=names.index, columns=X.columns), alpha)


def paired(group, year, target, model, test, y, q0, q):
    assert np.isfinite(q).all() and np.max(abs(q.sum(axis=1) - 1)) < 1e-10 and (q.min() > 0)
    games = pd.factorize(test.game_id)[0]

    def calc(p):
        return (-np.log(p[np.arange(len(y)), y]), ((p - np.eye(p.shape[1])[y]) ** 2).sum(axis=1))

    row = dict(year=year, target=target, subset=group, model=model, n=len(y), games=games.max() + 1)
    for key, u, v in zip(["log", "brier"], calc(q0), calc(q), strict=True):
        d = v - u
        h = np.bincount(games, weights=d - d.mean())
        se = np.sqrt(len(h) / (len(h) - 1) * (h @ h)) / len(d)
        bet = pd.Series(d).groupby(test.batter_id.to_numpy()).mean()
        row.update(
            {
                key + "_pooled": u.mean(),
                key + "_new": v.mean(),
                key + "_delta": d.mean(),
                key + "_lo": d.mean() - 1.96 * se,
                key + "_hi": d.mean() + 1.96 * se,
                key + "_hitters_improved": (bet < 0).sum(),
                key + "_macro_delta": bet.mean(),
            }
        )
    return row


def main():
    global \
        X, \
        a, \
        alpha, \
        av, \
        base, \
        baseline, \
        cache, \
        card, \
        cards, \
        est, \
        globalmix, \
        l, \
        labels, \
        league, \
        measure, \
        name, \
        names, \
        obs, \
        out, \
        params, \
        ratio, \
        results, \
        root, \
        rows, \
        target, \
        test, \
        tilt, \
        tr, \
        train, \
        typ, \
        weighted, \
        y, \
        year, \
        z
    root = Path(
        os.environ.get(
            "SABR_CASE_ROOT", str(Path(__file__).resolve().parents[3] / "work/case_study")
        )
    )
    out = root / "output"
    cache = root / "work"
    names = (
        pd.read_parquet("data/processed/cohort_turns.parquet", columns=["batter_id", "hitter_name"])
        .drop_duplicates()
        .set_index("batter_id")
        .hitter_name.sort_index()
    )
    assert names.index.is_unique and len(names) == 27
    typ = ["ground_ball", "fly_ball", "line_drive", "popup"]
    results = []
    cards = []
    params = []
    for year in (2024, 2025):
        tr = pd.concat([load(y) for y in range(year - 3, year)], ignore_index=True)
        test = load(year)
        test = test[test.batter_id.isin(names.index)]
        assert tr.year.max() < test.year.min() and (not set(tr.game_id) & set(test.game_id))
        card = pd.DataFrame(
            dict(
                hitter=names,
                forecast_year=year,
                prior_starts=tr.batter_id.value_counts().reindex(names.index, fill_value=0),
            )
        )
        for measure, labels, target in [
            ("group", ["K", "HR"], "HR_given_K_or_HR"),
            ("contact_type", typ, "shape_given_nonHR_fair"),
        ]:
            train = tr[tr.group.eq("C")] if measure == "contact_type" else tr[tr.group.isin(labels)]
            obs = (
                test[test.group.eq("C")]
                if measure == "contact_type"
                else test[test.group.isin(labels)]
            )
            X = counts(train, measure, labels)
            base, est, alpha = estimate(X)
            weighted = est.loc[obs.batter_id].to_numpy()
            y = pd.Index(labels).get_indexer(obs[measure])
            assert (y >= 0).all()
            baseline = np.broadcast_to(base, weighted.shape)
            results.append(
                paired("all", year, target, "pooled_vs_player", obs, y, baseline, weighted)
            )
            for l, av in zip(labels, alpha, strict=True):
                card["prior_" + l] = X[l]
                card["posterior_" + l] = est[l]
                params.append(
                    dict(year=year, target=target, event=l, alpha=av, pooled=base[labels.index(l)])
                )
            z = (
                pd.crosstab(train.cell, train[measure])
                .reindex(index=range(24), columns=labels, fill_value=0)
                .astype(float)
            )
            league = z.to_numpy() / z.sum(axis=1).to_numpy()[:, None]
            globalmix = z.sum(axis=0).to_numpy() / z.to_numpy().sum()
            ratio = league / globalmix

            def tilt(a):
                tilted = a * ratio[obs.cell.to_numpy()]
                return tilted / tilted.sum(axis=1)[:, None]

            results.append(
                paired(
                    "all",
                    year,
                    target,
                    "state_pooled_vs_state_player",
                    obs,
                    y,
                    tilt(baseline),
                    tilt(weighted),
                )
            )
            if target == "HR_given_K_or_HR":
                card["hr_to_k"] = est.HR / est.K
                card["test_k"] = counts(obs, measure, labels).K
                card["test_hr"] = counts(obs, measure, labels).HR
                card["test_hr_share"] = card.test_hr / (card.test_hr + card.test_k)
        cards.append(card.reset_index())
    for name, rows in [("profile_validation", results), ("profile_parameters", params)]:
        pd.DataFrame(rows).to_csv(out / f"{name}.csv", index=False)
    a = pd.concat(cards)
    a.to_csv(out / "profile_estimates.csv", index=False)
    print(pd.DataFrame(results).iloc[:, :13].round(6).to_string(index=False))
    print(
        a[a.forecast_year == 2025]
        .sort_values("hr_to_k")[
            ["hitter", "prior_starts", "prior_K", "prior_HR", "hr_to_k", "test_hr_share"]
        ]
        .round(4)
        .to_string(index=False)
    )
