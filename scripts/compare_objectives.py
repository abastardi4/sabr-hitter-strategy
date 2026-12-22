"""Recompute the fixed benchmark, WP envelope and strict tradeoff separately.
Run from the repository root. The output directory must be new.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sabr_strategy.artifacts import verify_run
from sabr_strategy.policy.delivery import adverse_boundary
from sabr_strategy.policy.pipeline import EPS, select_best_with_tolerance

FIELDS = "query_id population action_id dose_id parameterization replacement contrast_supported dose_feasible k_drop hr_loss bb_loss delivered_gain_wp adverse_gain_wp half_p1_change half_p1_hr_cost neutral_change neutral_hr_cost descriptive_mechanics_supported half_window_replication".split()


def strict_rows(rows, threshold):
    return (
        rows.contrast_supported
        & rows.dose_feasible
        & (rows.gain_wp > threshold + EPS)
        & (rows.delta_p1 > EPS)
        & (rows.delta_neutral < -EPS)
    )


def best(rows, allowed):
    return select_best_with_tolerance(rows, allowed, score_col="gain_wp", eps=EPS)


def compare(root, run_id, out):
    verify_run(root, run_id)
    spec = json.loads((root / "configs/analysis.json").read_text())
    mixes = json.loads((root / "configs/delivery_scenarios.json").read_text())["mixtures"]
    status = {
        a["action_id"]: a["status"]
        for a in json.loads((root / "configs/actions.json").read_text())["pathways"]
    }
    s = root / "results" / run_id
    x = (
        pd.read_parquet(s / "candidate_responses.parquet", columns=FIELDS)
        .query("population == 'actual'")
        .copy()
    )
    p = pd.read_parquet(s / "recommendations.parquet").set_index("query_id")
    assert p.index.is_unique
    old = pd.read_parquet(s / "conditional_policy.parquet")
    t = spec["threshold_wp"]
    cost = spec["attempt_cost_wp"]
    if not x.bb_loss.eq(0).all() or not x.action_id.isin(status).all():
        raise ValueError("Requires named zero-walk-loss scenarios")
    assert not x.duplicated(["query_id", "action_id", "dose_id"]).any()
    assert set(x.query_id) == set(p.index)
    assert x.groupby("query_id").size().nunique() == 1
    assert not p.response_identified.any()
    out.mkdir(parents=True, exist_ok=False)
    fixed = (
        x.parameterization.eq("absolute")
        & x.action_id.eq(spec["primary_action"])
        & x.k_drop.eq(spec["primary_dose"]["k_drop"])
        & x.hr_loss.eq(spec["primary_dose"]["hr_loss"])
    )
    assert len(x[fixed]) == len(p) and x[fixed].query_id.is_unique
    summary = []
    winners = []
    curves = []
    for m in mixes:
        name = m["assumption_set_id"]
        d, a = m["delivered"], m["adverse"]
        x["gain_wp"] = d * x.delivered_gain_wp + a * x.adverse_gain_wp - cost
        x["delta_p1"] = d * x.half_p1_change - a * x.hr_loss * x.half_p1_hr_cost
        x["delta_neutral"] = d * x.neutral_change - a * x.hr_loss * x.neutral_hr_cost
        legal = x.contrast_supported & x.dose_feasible
        wp = legal & x.gain_wp.gt(t + EPS)
        strict = strict_rows(x, t)
        repeat = x.descriptive_mechanics_supported & x.half_window_replication
        w = best(x, wp)
        y = old[old.assumption_set_id.eq(name)].set_index("query_id")
        assert y.index.is_unique
        assert set(y.index) == set(p.index)
        scores = x.gain_wp.where(legal).groupby(x.query_id).max()
        np.testing.assert_allclose(
            scores, y.loc[scores.index, "conditional_net_gain_wp"], rtol=0, atol=EPS, equal_nan=True
        )
        for col in ("action_id", "dose_id"):
            assert w[col].tolist() == y.loc[w.query_id, col].tolist()
        for hurdle in spec["threshold_curve"]:
            curves.append(
                dict(
                    mixture=name,
                    threshold_wp=hurdle,
                    wp_fixed=int((fixed & legal & x.gain_wp.gt(hurdle + EPS)).sum()),
                    wp_grid=int(scores.gt(hurdle + EPS).sum()),
                    strict_grid=x.loc[strict_rows(x, hurdle), "query_id"].nunique(),
                )
            )
        rec = dict(
            mixture=name,
            starts=len(p),
            wp_fixed=int((fixed & wp).sum()),
            strict_fixed=int((fixed & strict).sum()),
            wp_grid=len(w),
            strict_among_wp_winners=int(strict.loc[w.index].sum()),
        )
        for label, mask in [
            ("strict_grid", strict),
            ("strict_ordinary", strict & x.replacement.eq("ordinary")),
            ("strict_repeated", strict & repeat),
        ]:
            z = best(x, mask).copy()
            rec[label] = len(z)
            z["scope"] = label
            z["mixture"] = name
            z["pathway_status"] = z.action_id.map(status)
            z["response_identified"] = False
            z["hitter_name"] = z.query_id.map(p.hitter_name)
            z["absolute_value_supported"] = z.query_id.map(p.baseline_value_supported)
            winners.append(z)
        summary.append(rec)
    sel = pd.concat(winners, ignore_index=True)
    assert not sel.duplicated(["mixture", "scope", "query_id"]).any()
    assert strict_rows(sel, t).all()
    sel.to_csv(out / "scenario_examples.csv", index=False)
    pd.DataFrame(curves).to_csv(out / "thresholds.csv", index=False)
    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(out / "objectives.csv", index=False)
    if (s / "objective_comparison.csv").is_file():
        saved_obj = pd.read_csv(s / "objective_comparison.csv")
        pd.testing.assert_frame_equal(summary_df, saved_obj)
    print(summary_df.to_string(index=False))
    reps = sel[(sel.scope == "strict_repeated") & (sel.mixture == "delivered_100")]
    by_player = p.groupby("hitter_name").size().to_frame("all_starts")
    for name in ("delivered_100", "delivered_75_null_25", "delivered_75_adverse_10"):
        by_player[name] = (
            sel[(sel.scope == "strict_repeated") & (sel.mixture == name)]
            .groupby("hitter_name")
            .size()
            .reindex(by_player.index, fill_value=0)
        )
    by_player["rate_full_delivery"] = by_player.delivered_100 / by_player.all_starts
    by_player.to_csv(out / "repeated_pattern_counts.csv")
    print(by_player[by_player.delivered_100 > 0].to_string())
    print(
        "fixed positive above tolerance",
        int(p.delivered_gain_wp.gt(EPS).sum()),
        "repeated strict examples",
        len(reps),
    )
    boundaries = []
    for r in p.itertuples():
        b = (
            adverse_boundary(r.delivered_gain_wp, r.adverse_gain_wp, threshold=t, attempt_cost=cost)
            if r.contrast_supported
            else {"boundary_status": "unsupported"}
        )
        raw = b.get("adverse_probability_boundary")
        boundaries.append(
            dict(
                query_id=r.Index,
                raw_root=raw,
                status=b["boundary_status"],
                crossing_in_domain=raw if b["boundary_status"].startswith("clears_") else None,
            )
        )
    bd = pd.DataFrame(boundaries)
    print(bd.status.value_counts().to_dict())
    bd.to_csv(out / "primary_boundaries.csv", index=False)
    (out / "scope.json").write_text(
        json.dumps(
            dict(
                run=run_id,
                reference="production neutral values",
                threshold_wp=t,
                cost_wp=cost,
                epsilon=EPS,
                mixtures=mixes,
                selection="Retrospective scenario maxima only. Scopes overlap. Missing from examples means no qualifying scenario in that scope. No coaching response identified.",
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="strategy-v5")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    compare(Path.cwd(), args.run_id, args.out)
