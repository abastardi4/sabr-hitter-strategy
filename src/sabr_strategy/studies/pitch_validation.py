"""Forecast physical pitch results out of year. This is not a counterfactual model."""

from pathlib import Path
import os
import numpy as np
import pandas as pd
from sabr_strategy.capacity import MISSES, SWINGS
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder


def build(year):
    p = pd.read_parquet(f"data/processed/pitches_{year}.parquet")
    p = p[p.game_type.eq("R") & p.reference_game_accepted.eq(True)]
    p = p[~p.description.isin(["automatic_ball", "automatic_strike"])].copy()
    assert pd.to_datetime(p.analysis_game_date).dt.year.eq(year).all()
    assert not p.duplicated(["game_pk", "at_bat_number", "pitch_number"]).any()
    p["swung"] = p.description.isin(SWINGS)

    def group(k):
        if k in MISSES:
            return "miss"
        if k == "hit_into_play":
            return "fair"
        if k in SWINGS:
            return "foul_or_tip"
        if k == "called_strike":
            return "called"
        if k in ("ball", "blocked_ball", "pitchout", "hit_by_pitch"):
            return "other_take"
        raise ValueError(k)

    p["outcome"] = p.description.map(group)
    p["base_mask"] = sum(
        (2**n * p[k].notna().astype(int) for n, k in enumerate(["on_1b", "on_2b", "on_3b"]))
    )
    p["lead"] = (p.bat_score - p.fld_score).clip(-3, 3)
    p["inning_band"] = p.inning.clip(upper=10)
    p["hand"] = p.stand.astype(str) + p.p_throws.astype(str)
    p["count_id"] = 4 * p.strikes + p.balls
    p["hitter_strike"] = p.batter.astype(str) + "_" + p.strikes.astype(str)
    return p


def main():
    global \
        A, \
        B, \
        agg, \
        bs, \
        cols, \
        data, \
        diff, \
        earlier, \
        enc, \
        features, \
        h, \
        key, \
        later, \
        ll, \
        losses, \
        m, \
        metric, \
        model, \
        out, \
        pop, \
        pr, \
        row, \
        rows, \
        se, \
        specs, \
        te, \
        test, \
        tr, \
        train, \
        y
    out = (
        Path(
            os.environ.get(
                "SABR_CASE_ROOT", str(Path(__file__).resolve().parents[3] / "work/case_study")
            )
        )
        / "output"
    )
    tr, te = (build(2024), build(2025))
    assert not set(tr.game_pk) & set(te.game_pk)
    assert pd.to_datetime(tr.analysis_game_date).max() < pd.to_datetime(te.analysis_game_date).min()
    rows = []
    cols = ["hand", "balls", "inning_band", "inning_topbot", "base_mask", "lead", "outs_when_up"]
    specs = [
        ("no_strikes", cols + ["batter"]),
        ("strikes", cols + ["batter", "strikes"]),
        ("full_count", cols + ["batter", "strikes", "count_id"]),
        ("hitter_interaction", cols + ["batter", "strikes", "count_id", "hitter_strike"]),
        ("no_hitter", cols + ["strikes", "count_id"]),
    ]
    data = []
    for pop in ["physical_record", "swing_conditional"]:
        train = tr if pop == "physical_record" else tr[tr.swung]
        test = te if pop == "physical_record" else te[te.swung]
        losses = {}
        for key, features in specs:
            enc = OneHotEncoder(handle_unknown="ignore")
            A = enc.fit_transform(train[features])
            B = enc.transform(test[features])
            model = LogisticRegression(C=0.1, solver="lbfgs", max_iter=1000, tol=1e-08)
            model.fit(A, train.outcome)
            assert model.n_iter_.max() < 1000
            pr = model.predict_proba(B)
            y = pd.Index(model.classes_).get_indexer(test.outcome)
            assert min(y) >= 0
            ll = -np.log(pr[np.arange(len(test)), y])
            bs = np.sum((pr - np.eye(pr.shape[1])[y]) ** 2, axis=1)
            losses[key] = {"log": ll, "brier": bs}
            data.append(
                dict(
                    population=pop,
                    model=key,
                    features=" + ".join(features),
                    train_n=len(train),
                    test_n=len(test),
                    games=test.game_pk.nunique(),
                    log_loss=ll.mean(),
                    brier=bs.mean(),
                )
            )
        for earlier, later in [
            ("no_strikes", "strikes"),
            ("strikes", "full_count"),
            ("full_count", "hitter_interaction"),
            ("no_hitter", "full_count"),
        ]:
            row = dict(population=pop, reference=earlier, alternative=later, test_n=len(test))
            for metric in ["log", "brier"]:
                diff = losses[later][metric] - losses[earlier][metric]
                m = diff.mean()
                agg = np.bincount(pd.factorize(test.game_pk)[0], weights=diff - m)
                se = np.sqrt(len(agg) / (len(agg) - 1) * (agg @ agg)) / len(diff)
                h = pd.Series(diff).groupby(test.hitter_name.to_numpy()).mean()
                row.update(
                    {
                        metric + "_change": m,
                        metric + "_lower": m - 1.96 * se,
                        metric + "_upper": m + 1.96 * se,
                        metric + "_hitters_improved": int((h < 0).sum()),
                    }
                )
            rows.append(row)
    pd.DataFrame(data).to_csv(out / "pitch_models.csv", index=False)
    pd.DataFrame(rows).to_csv(out / "pitch_differences.csv", index=False)
    print(pd.DataFrame(rows).round(7).to_string(index=False))
