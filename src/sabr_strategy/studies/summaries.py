"""Build compact case tables. Keep the published policy separate from all exploratory screens."""

import json
from pathlib import Path
import os
import numpy as np
import pandas as pd


def main():
    global \
        X, \
        a, \
        bounds, \
        br, \
        c, \
        cm, \
        coef, \
        col, \
        d, \
        denom, \
        dg, \
        draws, \
        ds, \
        f, \
        fac, \
        family, \
        feas, \
        feas_cond, \
        gdp, \
        hs, \
        ibb, \
        ibba, \
        ibbd, \
        lab, \
        label, \
        last, \
        lclose, \
        metric, \
        opened, \
        out, \
        p, \
        positive, \
        raw, \
        rows, \
        s, \
        sf, \
        stats, \
        strict, \
        th, \
        third, \
        u, \
        x, \
        yr
    out = (
        Path(
            os.environ.get(
                "SABR_CASE_ROOT", str(Path(__file__).resolve().parents[3] / "work/case_study")
            )
        )
        / "output"
    )
    d = (
        pd.read_parquet("results/decisions_2025.parquet")
        .set_index("turn_id")
        .join(pd.read_csv(out / "actual_measures.csv", index_col=0))
        .copy()
    )
    a = (
        pd.read_parquet("results/action_values.parquet")
        .query('scenario=="declared_response"')
        .set_index("query_id")
        .join(pd.read_csv(out / "standardized_measures.csv", index_col=0))
        .copy()
    )
    c = pd.read_csv("results/capacity.csv").set_index("hitter_name")
    p = pd.read_csv(out / "matched_swing_diagnostics.csv").set_index(["hitter", "year"])
    coef = pd.read_csv(out / "offsets_3_fit_2024.csv", index_col=0).to_numpy()
    ibbd = (
        pd.read_parquet(
            "results/hoa_predictions_2025.parquet",
            columns=["turn_id", "p_intentional_walk|unknown"],
        )
        .set_index("turn_id")
        .iloc[:, 0]
    )
    br = pd.read_parquet("results/branch_values.parquet")
    ibba = br[br.outcome.eq("intentional_walk")].groupby("query_id").p.sum()
    for f, ibb in [(a, ibba), (d, ibbd)]:
        f["confirmed"] = f.hitter_name.map(c.validation_direction_confirmed)
        f["material"] = f.declared_wp > 0.003
        f["strict"] = f.material & (f.declared_one > 1e-10) & (f.declared_rv < -1e-10)
        f["both_strict"] = f.strict & (f.declared_league > 0.003)
        f["both_point"] = f.material & (f.declared_league > 0.003)
        f["wp_if_10pct_toward_gdp"] = np.where(
            f.g_mass > 0, 0.9 * f.declared_wp + 0.1 * f.gdp_wp, np.nan
        )
        f["wp_if_25pct_toward_weak"] = 0.75 * f.declared_wp + 0.25 * f.weak_wp
        f["wp_no_bunt"] = 0.025 * f.nb_wp - 0.02 * f.k_wp - 0.005 * f.h_wp
        f["p2plus_change"] = f.declared_any - f.declared_one
        f["k_for_target"] = np.where(
            f.c_wp > f.k_wp,
            (0.003 - 0.005 * (f.c_wp - f.h_wp)) / (f.c_wp - f.k_wp).replace(0, np.nan),
            np.nan,
        )
        f["k_for_rv_zero"] = np.where(
            f.c_rv > f.k_rv, 0.005 * (f.h_rv - f.c_rv) / (f.c_rv - f.k_rv), np.nan
        )
        f["required_delivery"] = np.where(
            f.material, 0.003 / f.declared_wp.replace(0, np.nan), np.nan
        )
        f["fraction_to_gdp_at_target"] = np.where(
            (f.g_mass > 0) & f.material & (f.gdp_wp < 0.003),
            (f.declared_wp - 0.003) / (f.declared_wp - f.gdp_wp).replace(0, np.nan),
            np.nan,
        )
        f["relative_wp"] = 0.02 * f.k_mass / a.k_mass.mean() * (
            f.c_wp - f.k_wp
        ) + 0.005 * f.h_mass / a.h_mass.mean() * (f.c_wp - f.h_wp)
        last = (f.inning >= f.scheduled) & f.bottom.eq(1) & f.score_diff.eq(0)
        lclose = (f.inning >= 8) & f.score_diff.abs().le(1)
        third = f.bases & 4 > 0
        opened = f.bases & 1 == 0
        X = np.column_stack(
            [
                np.ones(len(f)),
                third,
                opened,
                f.outs.eq(1),
                f.outs.eq(2),
                lclose,
                last,
                last & third,
                last & opened,
                f.bases.eq(7),
            ]
        ).astype(float)
        fac = np.exp(X @ coef)
        f["ibb_original"] = ibb.reindex(f.index)
        assert f.ibb_original.notna().all()
        ds = (fac[:, 1] - 1) * f.sf_mass
        dg = (fac[:, 2] - 1) * f.g_mass
        denom = 1 + (fac[:, 0] - 1) * f.ibb_original + ds + dg
        f["ibb_offset"] = fac[:, 0] * f.ibb_original / denom
        feas = (f.k_mass / denom >= 0.02) & (f.h_mass / denom >= 0.005)
        feas_cond = (f.k_mass / denom >= 0.02 * (1 - f.ibb_offset)) & (
            f.h_mass / denom >= 0.005 * (1 - f.ibb_offset)
        )
        for metric in ["wp", "one", "rv", "any"]:
            sf = f["sf_" + metric]
            gdp = f["g_" + metric]
            assert not (sf.isna() & (ds != 0) | gdp.isna() & (dg != 0)).any()
            cm = (f.c_mass * f["c_" + metric] + ds * sf.fillna(0) + dg * gdp.fillna(0)) / (
                f.c_mass + ds + dg
            )
            raw = 0.025 * cm - 0.02 * f["k_" + metric] - 0.005 * f["h_" + metric]
            f["offset_" + metric] = raw.where(feas)
            f["per_nonibb_plan_" + metric] = ((1 - f.ibb_offset) * raw).where(feas_cond)
        f["offset_strict"] = (f.offset_wp > 0.003) & (f.offset_one > 1e-10) & (f.offset_rv < -1e-10)
        f["nonibb_plan_strict"] = (
            (f.per_nonibb_plan_wp > 0.003)
            & (f.per_nonibb_plan_one > 1e-10)
            & (f.per_nonibb_plan_rv < -1e-10)
        )
        assert f.loc[f.material, "declared_league"].notna().all()
        print(
            len(f),
            "material, strict, strict both, strict both confirmed:",
            int(f.material.sum()),
            int(f.strict.sum()),
            int(f.both_strict.sum()),
            int((f.confirmed & f.both_strict).sum()),
        )
        for col in [
            "declared_wp",
            "wp_no_bunt",
            "wp_if_25pct_toward_weak",
            "relative_wp",
            "offset_wp",
            "per_nonibb_plan_wp",
        ]:
            print(
                col,
                "eligible",
                f[col].count(),
                "over target",
                (f[col] > 0.003).sum(),
                "disagreements",
                (((f[col] > 0.003) != f.material) & f[col].notna()).sum(),
            )
        print("offset strict", f.offset_strict.sum(), "non_IBB strict", f.nonibb_plan_strict.sum())
    assert (
        len(d),
        int(d.material.sum()),
        int(d.strict.sum()),
        int(d.both_strict.sum()),
        int((d.both_strict & d.confirmed).sum()),
    ) == (17204, 30, 23, 9, 1)
    assert int((d.material & ~d.value_model_supported).sum()) == 11
    assert (len(a), int(a.material.sum()), int(a.strict.sum())) == (378, 144, 82)
    stats = [
        "hitter_name",
        "throws",
        "inning",
        "bottom",
        "score_diff",
        "outs",
        "bases",
        "confirmed",
        "declared_wp",
        "declared_league",
        "declared_one",
        "declared_any",
        "p2plus_change",
        "declared_er",
        "declared_turn1",
        "declared_rv",
        "strict",
        "both_strict",
        "weak_wp",
        "gdp_wp",
        "g_mass",
        "wp_if_10pct_toward_gdp",
        "wp_if_25pct_toward_weak",
        "relative_wp",
        "wp_no_bunt",
        "k_for_target",
        "k_for_rv_zero",
        "required_delivery",
        "fraction_to_gdp_at_target",
        "ibb_original",
        "ibb_offset",
        "offset_wp",
        "offset_one",
        "offset_rv",
        "offset_strict",
        "per_nonibb_plan_wp",
        "per_nonibb_plan_one",
        "per_nonibb_plan_rv",
        "nonibb_plan_strict",
    ]
    d.loc[
        d.material,
        ["value_model_supported", "pitchless_intentional_walk", "primary_outcome"] + stats,
    ].sort_values("declared_wp", ascending=False).to_csv(out / "thirty_starts.csv")
    a[["state_family", "paired_lower", "paired_upper"] + stats].to_csv(out / "query_audit.csv")
    s = d.groupby(["inning", "bottom", "score_diff", "outs", "bases"]).agg(
        starts=("hitter_name", "size"),
        originally_scored=("value_model_supported", "sum"),
        fixed_mean=("declared_wp", "mean"),
        over_target=("material", "sum"),
        strict=("strict", "sum"),
        both_strict=("both_strict", "sum"),
    )
    s.to_csv(out / "observed_state_audit.csv")
    hs = d.groupby("hitter_name").agg(
        starts=("material", "size"),
        prior_scoreable=("value_model_supported", "sum"),
        overall_wp=("declared_wp", "mean"),
        above_target=("material", "sum"),
        strict=("strict", "sum"),
        strict_both=("both_strict", "sum"),
        weak_over_target=("weak_wp", lambda x: (x > 0.003).sum()),
    )
    hs = hs.join(
        c[
            [
                "development_direction_repeatable",
                "validation_direction_confirmed",
                "development_bat_speed_delta",
                "validation_bat_speed_delta",
            ]
        ]
    )
    for yr in [2024, 2025]:
        hs = hs.join(
            p.xs(yr, level=1)[
                [
                    "miss_diff",
                    "inplay_diff",
                    "foul_or_tip_diff",
                    "ev_diff",
                    "inplay_p05",
                    "inplay_p95",
                ]
            ].add_suffix("_" + str(yr))
        )
    for family, lab in [("tied_last_double_play_risk", "R13"), ("tied_last_runner_third", "R3")]:
        x = a[a.state_family.eq(family) & a.throws.eq("R")].set_index("hitter_name")
        hs = hs.join(
            x[
                [
                    "declared_wp",
                    "paired_lower",
                    "paired_upper",
                    "declared_league",
                    "declared_one",
                    "declared_any",
                    "declared_rv",
                    "k_for_target",
                    "k_for_rv_zero",
                    "fraction_to_gdp_at_target",
                    "weak_wp",
                    "offset_wp",
                    "per_nonibb_plan_wp",
                ]
            ].add_prefix(lab + "_")
        )
    hs.to_csv(out / "hitter_cards.csv")
    rows = []
    for label, f in [
        ("all", d),
        ("published_support", d[d.value_model_supported]),
        ("delta_only", d[~d.value_model_supported]),
        ("grid", a),
    ]:
        for th in [0.0, 0.001, 0.002, 0.003, 0.005, 0.01]:
            positive = f.declared_wp > max(th, 1e-10)
            strict = positive & f.declared_one.gt(1e-10) & f.declared_rv.lt(-1e-10)
            rows.append(
                dict(
                    population=label,
                    n=len(f),
                    threshold_wp=th,
                    material=int(positive.sum()),
                    strict=int(strict.sum()),
                    weak_over=int(f.weak_wp.gt(max(th, 1e-10)).sum()),
                )
            )
    pd.DataFrame(rows).to_csv(out / "sensitivity_counts.csv", index=False)
    u = (
        pd.read_csv("results/uncertainty_intervals.csv")
        .query("scenario=='declared_response'")
        .set_index("query_id")
    )
    bounds = np.array(u.lower_quantile_monte_carlo_range.map(json.loads).tolist())
    draws = pd.read_parquet("results/uncertainty_draws.parquet")
    draws = draws[draws.scenario_id.str.endswith("::declared_response")].pivot(
        index="draw_id", columns="scenario_id", values="net_gain"
    )
    draws.columns = draws.columns.str.split("::").str[0]
    assert (
        draws.shape == (200, 378)
        and draws.notna().all().all()
        and np.allclose(draws.quantile(0.025).loc[u.index], u.lower, rtol=0, atol=1e-12)
    )
    u["mc_straddles"] = (bounds[:, 0] <= 0.003) & (bounds[:, 1] >= 0.003)
    u["over_100"] = draws.iloc[:100].quantile(0.025) > 0.003
    u["over_200"] = draws.quantile(0.025) > 0.003
    u[
        [
            "lower",
            "upper",
            "lower_quantile_monte_carlo_range",
            "mc_straddles",
            "over_100",
            "over_200",
        ]
    ].to_csv(out / "uncertainty_boundary.csv")
    print(
        "Of 378, MC range crosses",
        u.mc_straddles.sum(),
        "of which over",
        (u.mc_straddles & u.over_200).sum(),
        "changed",
        (u.over_100 != u.over_200).sum(),
    )
    print(
        "Between state family share",
        1
        - ((a.declared_wp - a.groupby("state_family").declared_wp.transform("mean")) ** 2).sum()
        / ((a.declared_wp - a.declared_wp.mean()) ** 2).sum(),
    )
    print("relative fractions", 0.02 / a.k_mass.mean(), 0.005 / a.h_mass.mean())
    d[
        [
            "hitter_name",
            "throws",
            "inning",
            "bottom",
            "score_diff",
            "outs",
            "bases",
            "value_model_supported",
            "declared_wp",
            "declared_one",
            "declared_any",
            "declared_rv",
            "declared_league",
            "strict",
            "weak_wp",
            "gdp_wp",
            "offset_wp",
            "per_nonibb_plan_wp",
        ]
    ].to_csv(out / "delta_ledger_2025.csv", float_format="%.12g")
