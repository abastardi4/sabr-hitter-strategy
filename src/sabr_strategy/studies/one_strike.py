"""Research scenario for an earlier protection plan. No plan assignment is observed.
Compare the first eligible 2-strike swing with a 1-strike swing on overlapping pitches.
Revalue every non-fair result as continuation after ONE strike. Do not score a two-strike foul like a strikeout.
"""

import argparse
from pathlib import Path
import os
import numpy as np
import pandas as pd


def read(y):
    p = pd.read_parquet(f"data/processed/pitches_{y}.parquet")
    h = pd.read_parquet(
        cache / f"halves_{y}.parquet",
        columns=["turn_id", "game_id", "group", "contact_type", "hoa_estimation_eligible"],
    )
    p = p[
        p.game_type.eq("R")
        & p.reference_game_accepted.eq(True)
        & p.strikes.isin([1, 2])
        & p.description.isin(
            ["swinging_strike", "swinging_strike_blocked", "foul", "foul_tip", "hit_into_play"]
        )
    ]
    p = p.merge(h, on=["turn_id", "game_id"], validate="m:1")
    p = p[p.hoa_estimation_eligible].sort_values(["turn_id", "pitch_number"])
    p = p.drop_duplicates(["turn_id", "strikes"]).copy()
    p["fair"] = p.description.eq("hit_into_play")
    p["hr"] = p.events.eq("home_run").fillna(False)
    assert not (p.hr & ~p.fair).any()
    p["miss"] = p.description.str.startswith("swinging_strike")
    p["foul"] = ~(p.fair | p.miss)
    p["result"] = np.where(p.fair, np.where(p.hr, "HR", "C"), "continue")
    p["shape"] = np.where(p.result.eq("C") & p.contact_type.isin(types), p.contact_type, p.result)
    p["final"] = p.group.replace({"IBB": "BB", "other": "all"})
    p["finalshape"] = np.where(
        p.final.eq("C") & p.contact_type.isin(types), p.contact_type, p.final
    )
    p["relx"] = p.plate_x * np.where(p.stand.eq("L"), -1, 1)
    p["relz"] = (p.plate_z - p.sz_bot) / (p.sz_top - p.sz_bot)
    p["family"] = np.select(
        [
            p.pitch_type.isin(["FF", "SI", "FA", "FC"]),
            p.pitch_type.isin(["SL", "ST", "SV", "CU", "KC", "CS"]),
            p.pitch_type.isin(["CH", "FS", "FO"]),
        ],
        ["fast", "break", "off"],
        default="misc",
    )
    p["xbin"] = np.digitize(p.relx, [-0.45, 0.45])
    p["zbin"] = np.digitize(p.relz, [0.2, 0.8])
    p["same_side"] = p.stand.eq(p.p_throws)
    p["valid"] = p[
        ["release_speed", "pitch_type", "p_throws", "stand", "relx", "relz"]
    ].notna().all(axis=1) & np.isfinite(p.relz)
    return p


def main():
    global \
        B, \
        D, \
        T, \
        W, \
        a, \
        arg, \
        arms, \
        b, \
        balance, \
        cache, \
        case, \
        change, \
        col, \
        cont, \
        contrast, \
        delta, \
        event, \
        first, \
        follow, \
        g, \
        games, \
        gid, \
        hitter, \
        idx, \
        j, \
        joint, \
        k, \
        key, \
        keys, \
        law, \
        meth, \
        n, \
        o, \
        one, \
        out, \
        outcomes, \
        prices, \
        probs, \
        r, \
        raw, \
        rng, \
        root, \
        rows, \
        s, \
        second, \
        src, \
        states, \
        suffix, \
        t, \
        tight, \
        types, \
        v, \
        values, \
        wt, \
        x0, \
        x1, \
        year, \
        z
    arg = argparse.ArgumentParser()
    arg.add_argument(
        "--tight",
        action="store_true",
        help="Use exact pitch type and 5 mph speed bins as a sensitivity",
    )
    tight = arg.parse_args().tight
    root = Path(
        os.environ.get(
            "SABR_CASE_ROOT", str(Path(__file__).resolve().parents[3] / "work/case_study")
        )
    )
    out = root / "output"
    cache = root / "work"
    states = ["home_down_0", "home_down_1", "home_down_2", "away_tied_top_9"]
    case = (
        [(s, 1, 4) for s in states]
        + [("home_down_0", 1, b) for b in (0, 5, 6, 7)]
        + [("home_down_0", 2, 4)]
    )
    types = ["ground_ball", "fly_ball", "line_drive", "popup"]
    src = pd.read_csv(out / "event_prices.csv").query("era=='full'").copy()
    T = src.set_index(["outs", "bases", "event"])
    arms = ["K", "HR", "C", "BB", "all"] + types
    prices = {}
    for idx, (s, o, b) in enumerate(case):
        for key in arms:
            r = T.loc[o, b, key]
            one = r.one_if_tied_last if s == "home_down_0" else r.state_one
            prices[idx, key] = [r[s], one, r.state_any, r.standardized_runs]
    x0 = read(2024)
    x1 = read(2025)
    assert not set(x0.game_id) & set(x1.game_id)
    follow = x0[x0.strikes.eq(1) & ~x0.fair]
    assert follow.turn_id.is_unique
    cont = []
    for meth, col in [("ordinary", "final"), ("geometry", "finalshape")]:
        z = pd.crosstab(follow.balls, follow[col]).reindex(
            index=range(4), columns=arms, fill_value=0
        )
        for b, a in z.iterrows():
            cont.append(dict(pricing=meth, balls=b, n=a.sum(), **(a / a.sum()).to_dict()))
    pd.DataFrame(cont).to_csv(out / "continuation_after_swing.csv", index=False)
    rows = []
    balance = []
    rng = np.random.default_rng(607)
    for year, t in [(2024, x0), (2025, x1)]:
        for hitter, raw in t.groupby("hitter_name"):
            g = raw[raw.valid].copy()
            keys = ["balls", "same_side", "family", "xbin", "zbin"]
            if tight:
                g["speed_bin"] = np.floor(g.release_speed / 5.0)
                keys = ["balls", "same_side", "pitch_type", "speed_bin", "xbin", "zbin"]
            n = g.groupby(keys + ["strikes"]).size().unstack(fill_value=0)
            g = g.join(n.min(axis=1).rename("target"), on=keys)
            g["w"] = g.target / g.groupby(keys + ["strikes"]).target.transform("size")
            g = g[g.w.gt(0)].copy()
            assert min(g.groupby("strikes").w.sum()) > 0
            wt = g.w.to_numpy()
            first = g.strikes.eq(1).to_numpy()
            second = ~first
            games, gid = pd.factorize(g.game_id)
            W = (
                np.vstack([np.ones(len(gid)), rng.poisson(1.0, size=(1000, len(gid)))])[:, games]
                * wt
            )
            contrast = W * second / (W @ second)[:, None] - W * first / (W @ first)[:, None]
            assert abs(contrast.sum(axis=1)).max() < 1e-10
            a = dict(
                year=year,
                hitter=hitter,
                games=len(gid),
                one_total=raw.strikes.eq(1).sum(),
                two_total=raw.strikes.eq(2).sum(),
                one_matched=first.sum(),
                two_matched=second.sum(),
                one_ess=wt[first].sum() ** 2 / (wt[first] @ wt[first]),
                two_ess=wt[second].sum() ** 2 / (wt[second] @ wt[second]),
                bins=int((n.min(axis=1) > 0).sum()),
            )
            for v in ["fair", "hr", "miss", "foul", "release_speed", "relx", "relz"]:
                delta = contrast @ g[v].to_numpy(dtype=float)
                a[v + "_diff"] = delta[0]
                a[v + "_p05"], a[v + "_p95"] = np.percentile(delta[1:], [5, 95])
            balance.append(a)
            for meth, col in [("ordinary", "result"), ("geometry", "shape")]:
                probs = (
                    pd.DataFrame(cont).query("pricing==@meth").set_index("balls")[arms].to_numpy()
                )
                law = probs[g.balls.to_numpy().astype(int)]
                outcomes = g[col].to_numpy()
                event = np.eye(len(arms) + 1)[pd.Index(arms).get_indexer(outcomes)][:, :-1]
                assert np.array_equal(event.sum(axis=1), g.fair.astype(int))
                change = contrast @ (event - g.fair.to_numpy()[:, None] * law)
                assert abs(change.sum(axis=1)).max() < 1e-12
                for idx, (s, o, b) in enumerate(case):
                    v = np.array([prices[idx, k] for k in arms])
                    values = change @ v
                    assert np.isfinite(values).all()
                    r = dict(
                        year=year,
                        hitter=hitter,
                        pricing=meth,
                        state=s,
                        outs=o,
                        bases=b,
                        k_change=change[0, 0],
                        hr_change=change[0, 1],
                        bb_change=change[0, 3],
                    )
                    joint = (values[:, 0] > 0) & (values[:, 1] > 0) & (values[:, 3] < 0)
                    r["point_sacrifice"] = joint[0]
                    r["fraction_joint"] = joint[1:].mean()
                    for j, k in enumerate(["win", "one", "any", "neutral"]):
                        r[k] = values[0, j]
                        r[k + "_p05"], r[k + "_p95"] = np.percentile(values[1:, j], [5, 95])
                    rows.append(r)
    D = pd.DataFrame(rows)
    B = pd.DataFrame(balance)
    suffix = "_tight" if tight else ""
    B.to_csv(out / f"swing_overlap{suffix}.csv", index=False)
    D.to_csv(out / f"earlier_protection{suffix}.csv", index=False)
    print(B.groupby("year")[["one_total", "two_total", "one_matched", "two_matched"]].sum())
    print(
        D.query('state=="home_down_0" & bases==4 & outs==1')
        .groupby(["year", "pricing"])[["win", "one", "any", "neutral", "point_sacrifice"]]
        .mean()
    )
