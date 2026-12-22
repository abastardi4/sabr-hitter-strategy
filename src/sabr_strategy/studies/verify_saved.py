"""Read-only checks for the compact case outputs. Run from any directory with pandas and NumPy."""

from pathlib import Path
import os
import numpy as np
import pandas as pd


def read(stem):
    return pd.read_csv(out / (stem + ".csv"))


def main():
    global \
        _, \
        a, \
        base, \
        cards, \
        col, \
        d, \
        ev, \
        ex, \
        f, \
        fold, \
        h, \
        hist, \
        idx, \
        k, \
        l, \
        m, \
        mid, \
        op, \
        out, \
        p, \
        point, \
        q, \
        r, \
        rep, \
        s, \
        sign, \
        state, \
        strict, \
        suffix, \
        swing, \
        t, \
        ties, \
        tv, \
        u, \
        v, \
        valid, \
        w, \
        window, \
        x, \
        z
    out = (
        Path(
            os.environ.get(
                "SABR_CASE_ROOT", str(Path(__file__).resolve().parents[3] / "work/case_study")
            )
        )
        / "output"
    )
    d = read("delta_ledger_2025")
    assert d.turn_id.is_unique and len(d) == 17204 and (d.hitter_name.nunique() == 27)
    assert d.declared_wp.notna().all() and d.declared_one.notna().all()
    for col in [
        "declared_wp",
        "declared_one",
        "declared_any",
        "declared_league",
        "weak_wp",
        "gdp_wp",
    ]:
        assert d[col].dropna().abs().max() <= 1
    m = d.declared_wp > 0.003
    strict = m & (d.declared_one > 1e-10) & (d.declared_rv < -1e-10)
    assert (strict == d.strict).all()
    assert [
        int(x.sum())
        for x in (
            ~d.value_model_supported,
            m,
            m & ~d.value_model_supported,
            strict,
            strict & (d.declared_league > 0.003),
        )
    ] == [702, 30, 11, 23, 9]
    t = read("thirty_starts")
    assert t.turn_id.is_unique and set(t.turn_id) == set(d.loc[m, "turn_id"])
    assert (
        t.pitchless_intentional_walk.sum() == 7
        and t.primary_outcome.eq("intentional_walk").sum() == 8
    )
    assert (t.bases & 4).eq(4).all() and t.outs.lt(2).all()
    assert t.loc[t.both_strict & t.confirmed, "turn_id"].to_list() == ["ATH202508260:087"]
    q = read("query_audit")
    assert len(q) == 378 and q.query_id.is_unique and (q.strict.sum() == 82)
    assert (q.declared_wp > 0.003).sum() == 144 and q.state_family.nunique() == 7
    assert np.allclose(q.p2plus_change, q.declared_any - q.declared_one, rtol=0, atol=1e-12)
    ties = q[q.state_family.str.startswith("tied_last")]
    assert np.max(abs(ties.declared_any * 0.5 - ties.declared_league)) < 1e-10
    s = read("sensitivity_counts")
    for v in s.query("population=='all'").itertuples():
        assert int((d.declared_wp > max(v.threshold_wp, 1e-10)).sum()) == v.material
    assert len(read("hitter_cards")) == 27
    p = read("matched_swing_diagnostics")
    assert len(p) == 54 and (not p.duplicated(["hitter", "year"]).any())
    assert abs(p.miss_diff + p.inplay_diff + p.foul_or_tip_diff).max() < 1e-12
    assert p[p.inplay_p05 > 0].groupby("hitter").size().loc[lambda x: x == 2].index.tolist() == [
        "Teoscar Hernandez"
    ]
    h = read("challenger_3_2025").set_index("sample")
    x = h.loc["last_tied_R3_one_out"]
    assert x.turns == 164 and x.intentional_walk_actual == 37
    assert (
        abs(x.intentional_walk_original - 1.714034) < 0.0001
        and abs(x.intentional_walk_offset - 30.50153) < 0.01
    )
    assert h.loc["cohort", "log_loss_delta"] < 0 and h.loc["cohort", "brier_delta"] < 0
    u = read("uncertainty_boundary")
    assert u.mc_straddles.sum() == 32 and u.over_200.sum() == 73
    assert (u.over_100 != u.over_200).sum() == 5
    hist = read("half_inputs").query("year<2025")
    assert hist.complete_nonfinal.sum() == 1547527 and hist.games.sum() == 22722
    assert hist.scoreboard_links.sum() == 382087 and hist.scoreboard_errors.sum() == 0
    assert hist.pre_final_excluded.sum() == 63
    f = read("state_frontiers")
    idx = ["era", "state", "outs", "bases", "replacement"]
    assert len(f) == 1440 and (not f.duplicated(idx).any())
    assert (f.wp_per_k <= 1.0).all()
    valid = f.wp_per_k > 1e-12
    assert f.win_break_even.notna().equals(valid)
    np.testing.assert_allclose(
        f.win_break_even[valid] * f.wp_per_k[valid] + f.wp_per_hr_lost[valid], 0, atol=1e-12
    )
    window = f[f.open_window]
    mid = (window.joint_lower + window.joint_upper) / 2
    assert (window.joint_upper > window.joint_lower).all()
    for k, sign in [("wp", 1), ("one", 1), ("neutral", -1)]:
        assert (sign * (mid * window[k + "_per_k"] + window[k + "_per_hr_lost"]) > 0).all()
    base = f.query('era=="full" & replacement=="ordinary" & outs==1 & bases==4').set_index("state")
    for state, point in [
        ("home_down_0", 0.50804),
        ("home_down_1", 1.97089),
        ("home_down_2", 6.67707),
        ("away_tied_top_3", 1.92051),
        ("away_tied_top_9", 0.84893),
    ]:
        assert abs(base.loc[state, "win_break_even"] - point) < 1e-05
    assert not base.loc["home_down_2", "open_window"]
    assert abs(base.loc["home_down_0", "joint_upper"] - 5.47236) < 1e-05
    assert (base.one_per_k + base.one_per_hr_lost > 0).all()
    assert (base.wp_per_k + base.wp_per_hr_lost > 0).sum() == 2
    ev = read("event_prices")
    for _, z in ev.groupby(["era", "event"]):
        assert len(z) == 24 and abs(z.schedule_weight.sum() - 1) < 1e-10
        if z.standardized_runs.notna().all():
            assert np.allclose(
                z.standardized_runs, (z.schedule_weight * z.remaining).sum(), rtol=0, atol=1e-10
            )
    l = read("late_check").set_index(["period", "configuration"])
    assert list(l.loc[("prior", "bases_4"), ["K_n", "K_scores", "C_n", "C_scores"]]) == [
        37,
        9,
        83,
        65,
    ]
    assert list(l.loc[("test", "bases_4"), ["K_n", "K_scores", "C_n", "C_scores"]]) == [
        7,
        0,
        26,
        14,
    ]
    tv = (
        read("transport_validation")
        .query("state=='home_down_0' & group=='R3_1out' & outcome=='any_run'")
        .iloc[0]
    )
    assert (
        tv.n == 165 and abs(tv.observed - 95 / 165) < 1e-12 and (abs(tv.forecast - 0.6634) < 0.0001)
    )
    ex = read("case_exposure")
    assert ex.shape[0] == 27 and list(ex.sum(numeric_only=True)) == [17204, 586, 15, 5, 6, 6]
    cards = read("case_hitters")
    assert sorted(cards.loc[cards.base_pass.eq(4), "hitter"]) == ["Marcell Ozuna", "Ryan McMahon"]
    assert cards.tight_pass.max() < 4 and set(cards.hitter) == set(ex.hitter)
    for suffix in ["", "_tight"]:
        swing = read("swing_overlap" + suffix)
        assert (
            len(swing) == 54
            and np.max(abs(swing.fair_diff + swing.foul_diff + swing.miss_diff)) < 1e-10
        )
        a = read("earlier_protection" + suffix)
        assert (
            len(a) == 972
            and (a.point_sacrifice == (a.win > 0) & (a.one > 0) & (a.neutral < 0)).all()
        )
        assert a.fraction_joint.between(0, 1).all()
    rep = read("replication").query("state=='home_down_0' & outs==1 & bases==4").set_index("match")
    assert list(
        rep.loc["base", ["pass_2024", "pass_2025", "overlap", "expected_random_overlap"]]
    ) == [6, 9, 2, 2]
    assert rep.loc["tight", "overlap"] == 0
    assert len(read("profile_estimates")) == 54 and len(read("profile_validation")) == 8
    assert read("continuation_after_swing").query("pricing=='ordinary'").n.sum() == 6604
    fold = read("fold_inputs")
    assert (pd.to_datetime(fold.cutoff) < pd.to_datetime(fold.test_start)).all()
    r = read("rolling_scores")
    assert (r.calibration_year == r.test_year - 1).all() and len(r) == 126
    z = r.query("group=='league' & variant==3")
    assert (z.log_delta < 0).all() and (z.brier_delta < 0).all()
    assert z.n.sum() == 1168779 and z.games.sum() == 15474 and (z.zero_prob.sum() == 15)
    z = r.query("group=='last_tied_third_one_out' & variant==3")
    assert z.n.sum() == 847 and z.intentional_walk_observed.sum() == 185
    assert abs(z.intentional_walk_new.sum() - 153) < 0.1
    assert read("score_equivalence").abs_score_difference.max() < 1e-11
    assert len(read("paired_win")) == 12
    w = read("walk_links")
    assert len(w) == 154 and w.turn_id.is_unique and (w.flag_conflict.sum() == 9)
    assert (
        w.loc[w.flag_conflict, "tracked"].sum() == 20
        and w.evidence.eq("administrative_only").sum() == 124
    )
    assert w.loc[w.in_thirty, "flag_conflict"].sum() == 0
    assert read("pitch_differences").test_n.max() == 69132
    op = (
        read("opportunity_test")
        .query("group=='all' & reference=='original_scaled' & variant=='calibrated_3_scaled'")
        .iloc[0]
    )
    assert op.observed == 67 and op.log_hi < 0 and (op.brier_hi < 0)
    v = read("margin_groups")
    assert len(v) == 503 and v.mixed_means.sum() == 213 and (v.margins.gt(1).sum() == 433)
    print(
        "Verified historical prices, all 27 hitters, forecast benchmarks and frozen comparator outputs."
    )
