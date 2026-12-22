"""Observable validation of the published projections in decision-critical states."""

from pathlib import Path
import os
import pandas as pd


def main():
    global \
        ans, \
        base, \
        c, \
        cols, \
        context, \
        event, \
        hi, \
        k, \
        keep, \
        lo, \
        mask, \
        out, \
        outtab, \
        p, \
        q, \
        r, \
        rows, \
        subset, \
        t, \
        target, \
        yr
    out = (
        Path(
            os.environ.get(
                "SABR_CASE_ROOT", str(Path(__file__).resolve().parents[3] / "work/case_study")
            )
        )
        / "output"
    )
    out.mkdir(exist_ok=True)
    rows = []
    for yr in range(2015, 2026):
        cols = [
            "game_id",
            "turn_id",
            "year",
            "bottom",
            "inning",
            "scheduled",
            "outs",
            "bases",
            "score_diff",
            "primary_outcome",
            "contact_type",
            "runs",
            "pitchless_intentional_walk",
            "accepted",
            "eligible_start",
            "hoa_estimation_eligible",
            "home_bats_first",
            "ends_game",
            "outs_after",
            "ends_half",
        ]
        t = pd.read_parquet(f"data/processed/turns_{yr}.parquet", columns=cols)
        t = t[t.accepted & t.eligible_start & t.hoa_estimation_eligible & ~t.home_bats_first].copy()
        t["bb3"] = t.bases & 4 > 0
        t["late"] = (t.inning >= t.scheduled) & t.bottom.eq(1) & t.score_diff.eq(0)
        t["k"] = t.primary_outcome.eq("strikeout")
        t["ibb"] = t.primary_outcome.eq("intentional_walk")
        t["hr"] = t.primary_outcome.eq("home_run")
        t["contact"] = ~t.primary_outcome.isin(
            [
                "strikeout",
                "strikeout_safe",
                "home_run",
                "intentional_walk",
                "walk",
                "hit_by_pitch",
                "interference",
                "non_pa",
            ]
        )
        t["sf"] = t.primary_outcome.eq("sac_fly")
        t["dp"] = t.primary_outcome.eq("grounded_into_double_play")
        t["gb"] = t.contact & t.contact_type.eq("ground_ball")
        t["productive"] = t.contact & t.runs.gt(0)
        t["gb_run"] = t.gb & t.runs.gt(0)
        if yr in [2024, 2025]:
            p = pd.read_parquet(f"results/hoa_predictions_{yr}.parquet")
            for target, event in [
                ("ibb", "intentional_walk"),
                ("k", "strikeout"),
                ("hr", "home_run"),
                ("sf", "sac_fly"),
                ("dp", "grounded_into_double_play"),
            ]:
                p[target + "_pred"] = p[[c for c in p if c.startswith("p_" + event + "|")]].sum(
                    axis=1
                )
            t = t.merge(
                p[["turn_id"] + [k + "_pred" for k in ["ibb", "k", "hr", "sf", "dp"]]],
                on="turn_id",
                validate="1:1",
            )
        keep = t.bb3 & t.outs.eq(1)
        rows.append(t.loc[keep])
    t = pd.concat(rows, ignore_index=True)
    ans = []
    for yr, lo, hi in [
        ("dev", 2015, 2024),
        ("dev_modern", 2022, 2024),
        ("val", 2024, 2024),
        ("test", 2025, 2025),
        ("paired_seasons", 2024, 2025),
    ]:
        for base in [4, 5, 6, 7, "any", "4or5"]:
            subset = t.year.between(lo, hi)
            if base != "any":
                subset &= t.bases.isin([4, 5] if base == "4or5" else [base])
            for context, mask in [
                ("tied_last_home", t.late),
                ("same_base_other", ~t.late),
                ("tied_last_away", t.inning.ge(t.scheduled) & t.bottom.eq(0) & t.score_diff.eq(0)),
                ("tied_early", t.inning.le(6) & t.score_diff.eq(0)),
            ]:
                q = t[subset & mask]
                if not len(q):
                    continue
                r = {
                    "sample": yr,
                    "bases": base,
                    "group": context,
                    "n": len(q),
                    "games": q.game_id.nunique(),
                }
                for event in [
                    "k",
                    "hr",
                    "ibb",
                    "sf",
                    "dp",
                    "contact",
                    "productive",
                    "gb",
                    "gb_run",
                    "pitchless_intentional_walk",
                ]:
                    r[event] = int(q[event].sum())
                    if lo >= 2024 and event + "_pred" in q:
                        r[event + "_predicted_count"] = float(q[event + "_pred"].sum())
                ans.append(r)
    outtab = pd.DataFrame(ans)
    outtab.to_csv(out / "leverage_calibration.csv", index=False)
    print(
        outtab.loc[
            outtab.bases.isin(["any", "4or5"])
            & outtab["group"].isin(["tied_last_home", "same_base_other"]),
            [
                "sample",
                "bases",
                "group",
                "n",
                "ibb",
                "ibb_predicted_count",
                "pitchless_intentional_walk",
                "sf",
                "sf_predicted_count",
                "contact",
                "productive",
                "gb",
                "gb_run",
            ],
        ]
        .round(2)
        .to_string(index=False)
    )
