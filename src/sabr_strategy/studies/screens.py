"""Join the two observed seasons without using 2025 evidence as 2025 decision input."""

from pathlib import Path
import os
import pandas as pd
from scipy.stats import hypergeom


def main():
    global \
        a, \
        b, \
        base, \
        both, \
        c, \
        cards, \
        cmp, \
        d, \
        group, \
        h, \
        k, \
        links, \
        match, \
        o, \
        out, \
        players, \
        q, \
        r, \
        raw, \
        root, \
        row, \
        size, \
        state, \
        style, \
        suffix, \
        summary, \
        t, \
        tight, \
        u, \
        x, \
        y
    root = Path(
        os.environ.get(
            "SABR_CASE_ROOT", str(Path(__file__).resolve().parents[3] / "work/case_study")
        )
    )
    out = root / "output"
    raw = []
    cmp = []
    for match, suffix in [("base", ""), ("tight", "_tight")]:
        a = pd.read_csv(out / f"earlier_protection{suffix}.csv")
        a["match"] = match
        raw.append(a)
        for (state, o, b), group in a.groupby(["state", "outs", "bases"]):
            d = group.pivot(index="hitter", columns=["year", "pricing"], values="point_sacrifice")
            x = d[2024].all(axis=1)
            y = d[2025].all(axis=1)
            size = len(d)
            both = (x & y).sum()
            cmp.append(
                dict(
                    match=match,
                    state=state,
                    outs=o,
                    bases=b,
                    players=size,
                    pass_2024=x.sum(),
                    pass_2025=y.sum(),
                    overlap=both,
                    expected_random_overlap=x.sum() * y.sum() / size,
                    random_overlap_ge_observed=hypergeom.sf(both - 1, size, x.sum(), y.sum()),
                    names=" | ".join(d.index[x & y]),
                )
            )
    d = pd.concat(raw)
    q = d.query("state=='home_down_0' & outs==1 & bases==4")
    cards = []
    for h, group in q.groupby("hitter"):
        base = group[group.match.eq("base")]
        tight = group[group.match.eq("tight")]
        assert len(base) == len(tight) == 4
        row = dict(
            hitter=h,
            base_pass=base.point_sacrifice.sum(),
            tight_pass=tight.point_sacrifice.sum(),
            base_positive_win=(base.win > 0).sum(),
            base_positive_neutral=(base.neutral > 0).sum(),
            positive_win_p05=(base.win_p05 > 0).sum(),
            min_joint_fraction=base.fraction_joint.min(),
            max_joint_fraction=base.fraction_joint.max(),
        )
        for y in (2024, 2025):
            for style, suffix in [("ordinary", ""), ("geometry", "_shape")]:
                r = base[base.year.eq(y) & base.pricing.eq(style)].iloc[0]
                for k in ["win", "one", "any", "neutral", "win_p05", "win_p95", "fraction_joint"]:
                    row[k + "_" + str(y) + suffix] = r[k]
        cards.append(row)
    summary = pd.DataFrame(cmp)
    summary.to_csv(out / "replication.csv", index=False)
    c = pd.DataFrame(cards)
    c.to_csv(out / "case_hitters.csv", index=False)
    print(summary.query("state=='home_down_0' & outs==1 & bases==4").to_string(index=False))
    print(
        c.query("base_pass>=3 | tight_pass>=3 |base_positive_win in [0,4]")
        .iloc[:, :8]
        .round(4)
        .to_string(index=False)
    )
    t = pd.read_parquet(root / "work/halves_2025.parquet")
    players = (
        pd.read_csv(out / "profile_estimates.csv")
        .query("forecast_year==2025")
        .set_index("batter_id")
        .hitter
    )
    t = t[t.batter_id.isin(players.index)].copy()
    t["hitter"] = t.batter_id.map(players)
    links = pd.read_csv(out / "walk_links.csv")
    t["administrative_ibb"] = t.turn_id.isin(
        links[links.evidence.eq("administrative_only")].turn_id
    )
    t["ibb"] = t.group.eq("IBB")
    t["r3"] = t.cell.between(12, 15)
    t["tied_last"] = t.r3 & t.inning.ge(t.scheduled) & t.bottom.eq(1) & t.margin.eq(0)
    t["r3_alone"] = t.tied_last & t.bases.eq(4)
    t["tied_last_ibb"] = t.tied_last & t.ibb
    t["tied_last_admin"] = t.tied_last & t.administrative_ibb
    u = t.groupby("hitter").agg(
        starts=("turn_id", "size"),
        r3_one_out=("r3", "sum"),
        tied_last_with_third=("tied_last", "sum"),
        tied_last_third_alone=("r3_alone", "sum"),
        ibb_in_tied_last=("tied_last_ibb", "sum"),
        admin_ibb_in_tied_last=("tied_last_admin", "sum"),
    )
    print(u.sum())
    u.to_csv(out / "case_exposure.csv")
