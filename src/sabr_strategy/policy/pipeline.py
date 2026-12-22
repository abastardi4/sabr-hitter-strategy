"""Build finite conditional responses, strict-sacrifice comparisons, and stress tests."""

from pathlib import Path
from types import SimpleNamespace
import json
import joblib
import numpy as np
import pandas as pd
from ..config import load_config
from ..valuation.prices import price_queries, evaluate_dose
from ..policy.actions import Action
from ..policy.delivery import DeliveryMixture, adverse_boundary, expected_net_gain
from ..policy.continuous import run_continuous_stress
from ..policy.queries import build_expanded_standardized_queries
from ..data import atomic_json, atomic_parquet
from ..models import state_from_row

EPS = 1e-12

CANDIDATE_OUTPUT_COLUMNS = [
    "query_id",
    "hitter_name",
    "batter_mlbam",
    "population",
    "standardized_set",
    "state_family",
    "action_id",
    "dose_id",
    "mechanical_hypothesis",
    "replacement",
    "replacement_law",
    "pathway_status",
    "parameterization",
    "dose_unit",
    "response_source",
    "k_drop",
    "hr_loss",
    "bb_loss",
    "relative_k_reduction",
    "relative_hr_reduction",
    "relative_k_share",
    "relative_hr_share",
    "p_k",
    "p_hr",
    "p_bb",
    "baseline_value_supported",
    "contrast_supported",
    "dose_feasible",
    "missing_law_reason",
    "delivered_gain_wp",
    "delivered_net_gain_wp",
    "adverse_gain_wp",
    "half_p0_change",
    "half_p1_change",
    "half_p2plus_change",
    "half_mean_runs_change",
    "neutral_change",
    "half_p1_hr_cost",
    "half_mean_runs_hr_cost",
    "neutral_hr_cost",
    "one_run_tradeoff_point",
    "response_identified",
    "descriptive_mechanics_supported",
    "half_window_replication",
    "evidence_basis",
    "uncertainty_kind",
    "selection_status",
]

JOINT_SUMMARY_COLUMNS = ["mixture", "joint_starts_any_dose", "joint_starts_fixed_dose"]
JOINT_TESTS_BASE_COLUMNS = ["query_id", "dose_id", "hitter_name"]
JOINT_ENDPOINT_BASE_COLUMNS = [
    "query_id",
    "action_id",
    "dose_id",
    "replacement",
    "k_drop",
    "hr_loss",
    "bb_loss",
    "delivered_gain_wp",
    "adverse_gain_wp",
    "half_p1_change",
    "half_p1_hr_cost",
    "neutral_change",
    "neutral_hr_cost",
    "contrast_supported",
    "dose_feasible",
    "stationary_k_benefit_wp",
    "stationary_hr_cost_wp",
    "stationary_bb_cost_wp",
    "stationary_wp",
    "hitter_name",
    "inning",
    "bottom",
    "score_diff",
    "outs",
    "bases",
    "baseline_value_supported",
]


def select_best_with_tolerance(rows, allowed=None, score_col="conditional_net_gain_wp", eps=EPS):
    """Select one row per query_id, treating scores within eps of the query max as ties."""
    subset = rows if allowed is None else rows.loc[allowed]
    if subset.empty:
        return subset.copy()
    valid = subset[subset[score_col].notna()]
    if not valid.empty:
        max_per_query = valid.groupby("query_id")[score_col].transform("max")
        tied = valid.loc[valid[score_col] >= max_per_query - eps]
        best_valid = tied.sort_values(
            ["query_id", "action_id", "dose_id"], ascending=[True, True, True]
        ).drop_duplicates("query_id")
    else:
        best_valid = valid.copy()
    missing_ids = set(subset.query_id.unique()) - set(best_valid.query_id.unique())
    if not missing_ids:
        return best_valid.sort_values("query_id")
    best_missing = (
        subset[subset.query_id.isin(missing_ids)]
        .sort_values(["query_id", "action_id", "dose_id"], ascending=[True, True, True])
        .drop_duplicates("query_id")
    )
    return pd.concat([best_valid, best_missing], ignore_index=True).sort_values("query_id")


def strict_sacrifice_mask(rows, threshold, *, eps=EPS):
    """Identify feasible supported rows clearing net WP, exactly-one-run, and neutral-loss rules."""
    return (
        rows.contrast_supported
        & rows.dose_feasible
        & rows.conditional_net_gain_wp.gt(threshold + eps)
        & rows.conditional_half_p1_change.gt(eps)
        & rows.conditional_neutral_change.lt(-eps)
    )


def run_joint_stress(
    bundle, actual, fixed_queries, evidence, settings, mixtures, out=None, *, bb_loss=None
):
    """Reprice repeated-mechanics ordinary/ground candidates under tree and stationary WP."""
    from ..pipeline import Reference

    threshold = float(settings["threshold_wp"])
    attempt_cost = float(settings["attempt_cost_wp"])
    active_mixtures = [(name, mix) for name, mix in mixtures if mix.delivered > 0]
    high_delivery_names = [name for name, mix in active_mixtures if mix.delivered >= 0.75]
    reps = evidence[
        evidence.action_id.eq("shorten_flatten_plane")
        & evidence.descriptive_mechanics_supported
        & evidence.half_window_replication
    ]
    rep_ids = set(reps.batter_mlbam)
    short_q = fixed_queries[fixed_queries.batter_mlbam.isin(rep_ids)].copy()
    sub = actual[
        actual.replacement.isin(["ground", "ordinary"]) & actual.query_id.isin(short_q.query_id)
    ].copy()
    bb_default = float(
        bb_loss if bb_loss is not None else settings["primary_dose"].get("bb_loss", 0.0)
    )
    fixed_id = Action(
        settings["primary_action"],
        float(settings["primary_dose"]["k_drop"]),
        float(settings["primary_dose"]["hr_loss"]),
        "ordinary",
        bb_default,
    ).dose_id

    def _empty_result():
        summary_rows = [
            {"mixture": name, "joint_starts_any_dose": 0, "joint_starts_fixed_dose": 0}
            for name, _ in active_mixtures
        ]
        summary_rows.append(
            {
                "mixture": "full_and_both_75_same_dose",
                "joint_starts_any_dose": 0,
                "joint_starts_fixed_dose": 0,
            }
        )
        summary_df = pd.DataFrame(summary_rows, columns=JOINT_SUMMARY_COLUMNS)
        test_cols = [
            "query_id",
            "dose_id",
            *[f"{name}_joint" for name, _ in active_mixtures],
            "hitter_name",
        ]
        endpoint_cols = [
            *JOINT_ENDPOINT_BASE_COLUMNS,
            *[name for name, _ in active_mixtures],
            *[f"{name}_joint" for name, _ in active_mixtures],
        ]
        tests_df = pd.DataFrame(columns=test_cols)
        endpoints_df = pd.DataFrame(columns=endpoint_cols)
        if out is not None:
            endpoints_df.to_csv(out / "joint_stress_endpoints.csv", index=False)
            tests_df.to_csv(out / "joint_stress_tests.csv", index=False)
            summary_df.to_csv(out / "joint_stress_summary.csv", index=False)
        return {
            "full_joint_starts": 0,
            "both_75_starts": 0,
            "summary": summary_df,
            "tests": tests_df,
            "endpoints": endpoints_df,
        }

    if sub.empty or not active_mixtures:
        return _empty_result()

    if "bb_loss" not in sub.columns:
        sub["bb_loss"] = 0.0

    # Validate complete ordinary + ground pairing and identical absolute doses before .all().
    pair_valid = sub.groupby(["query_id", "dose_id"]).apply(
        lambda g: (
            len(g) == 2
            and set(g.replacement) == {"ordinary", "ground"}
            and bool(g.contrast_supported.all())
            and bool(g.dose_feasible.all())
            and g.k_drop.nunique() == 1
            and g.hr_loss.nunique() == 1
            and g.bb_loss.nunique() == 1
        ),
        include_groups=False,
    )
    valid_pairs = pair_valid[pair_valid].reset_index()[["query_id", "dose_id"]]
    if valid_pairs.empty:
        return _empty_result()
    sub = sub.merge(valid_pairs, on=["query_id", "dose_id"], validate="many_to_one")

    mix_names = []
    for name, mix in active_mixtures:
        mix_names.append(name)
        score = expected_net_gain(sub.delivered_gain_wp, sub.adverse_gain_wp, mix, attempt_cost)
        p1 = mix.delivered * sub.half_p1_change - mix.adverse * sub.hr_loss * sub.half_p1_hr_cost
        neutral = (
            mix.delivered * sub.neutral_change - mix.adverse * sub.hr_loss * sub.neutral_hr_cost
        )
        sub[name] = score.gt(threshold + EPS) & p1.gt(EPS) & neutral.lt(-EPS)

    pairs = sub.groupby(["query_id", "dose_id"])[mix_names].all()
    keep = pairs[pairs.any(axis=1)].reset_index()
    if keep.empty:
        return _empty_result()

    z = sub.merge(keep[["query_id", "dose_id"]], on=["query_id", "dose_id"], validate="many_to_one")
    focal = short_q[short_q.query_id.isin(z.query_id)].copy()
    ref = Reference(bundle)

    def predict_home(frame):
        return np.array([ref.league_win(state_from_row(r)) for r in frame.to_dict("records")])

    alt = SimpleNamespace(
        transitions=bundle.transitions,
        hoa=bundle.hoa,
        win=SimpleNamespace(predict_home=predict_home),
    )
    id_cols = [
        "query_id",
        "game_id",
        "game_date",
        "year",
        "hitter_name",
        "batter_id",
        "pitcher_id",
        "batter_mlbam",
        "inning",
        "bottom",
        "score_diff",
        "outs",
        "bases",
        "scheduled",
        "automatic_runner",
        "home_bats_first",
        "throws",
        "bats",
    ]
    alt_prices = price_queries(alt, focal[id_cols])
    z = z.merge(
        alt_prices[["query_id", "replacement", "k_benefit_wp", "hr_cost_wp", "bb_cost_wp"]].rename(
            columns={
                "k_benefit_wp": "stationary_k_benefit_wp",
                "hr_cost_wp": "stationary_hr_cost_wp",
                "bb_cost_wp": "stationary_bb_cost_wp",
            }
        ),
        on=["query_id", "replacement"],
        validate="many_to_one",
    )
    if (
        z.stationary_k_benefit_wp.isna().any()
        or z.stationary_hr_cost_wp.isna().any()
        or (z.bb_loss.gt(0) & z.stationary_bb_cost_wp.isna()).any()
        or not (z.groupby(["query_id", "dose_id"]).replacement.nunique() == 2).all()
    ):
        raise AssertionError("Incomplete stationary repricing in joint stress test")
    bb_term = np.where(z.bb_loss > 0, z.bb_loss * z.stationary_bb_cost_wp.fillna(0.0), 0.0)
    z["stationary_wp"] = (
        z.k_drop * z.stationary_k_benefit_wp - z.hr_loss * z.stationary_hr_cost_wp - bb_term
    )
    z["stationary_adverse_wp"] = -z.hr_loss * z.stationary_hr_cost_wp
    for name, mix in active_mixtures:
        stat_net = expected_net_gain(z.stationary_wp, z.stationary_adverse_wp, mix, attempt_cost)
        z[f"{name}_joint"] = z[name] & stat_net.gt(threshold + EPS)

    joint_cols = [f"{name}_joint" for name in mix_names]
    agg = z.groupby(["query_id", "dose_id"])[joint_cols].all().reset_index()
    agg = agg.merge(focal[["query_id", "hitter_name"]], on="query_id", validate="many_to_one")
    summary_rows = []
    for name in mix_names:
        r = agg[agg[f"{name}_joint"]]
        summary_rows.append(
            {
                "mixture": name,
                "joint_starts_any_dose": int(r.query_id.nunique()),
                "joint_starts_fixed_dose": int(r[r.dose_id.eq(fixed_id)].query_id.nunique()),
            }
        )
    high_cols = [f"{name}_joint" for name in high_delivery_names]
    both_75 = agg[agg[high_cols].all(axis=1)] if high_cols else agg.iloc[0:0]
    summary_rows.append(
        {
            "mixture": "full_and_both_75_same_dose",
            "joint_starts_any_dose": int(both_75.query_id.nunique()),
            "joint_starts_fixed_dose": int(
                both_75[both_75.dose_id.eq(fixed_id)].query_id.nunique()
            ),
        }
    )
    summary_df = pd.DataFrame(summary_rows, columns=JOINT_SUMMARY_COLUMNS)

    # Keep exactly one clean copy of each state column after verifying equality against focal.
    state_cols = [
        "hitter_name",
        "inning",
        "bottom",
        "score_diff",
        "outs",
        "bases",
        "baseline_value_supported",
    ]
    focal_check = focal.set_index("query_id")
    for col in state_cols:
        if col in z.columns:
            expected_vals = z.query_id.map(focal_check[col])
            if not (z[col].to_numpy() == expected_vals.to_numpy()).all():
                raise AssertionError(f"State column mismatch in joint stress endpoints: {col}")
        else:
            z[col] = z.query_id.map(focal_check[col])
    endpoint_cols = [*JOINT_ENDPOINT_BASE_COLUMNS, *mix_names, *joint_cols]
    endpoints_df = z[endpoint_cols].copy()
    if out is not None:
        endpoints_df.to_csv(out / "joint_stress_endpoints.csv", index=False)
        agg.to_csv(out / "joint_stress_tests.csv", index=False)
        summary_df.to_csv(out / "joint_stress_summary.csv", index=False)
    full_col = "delivered_100_joint" if "delivered_100_joint" in agg.columns else joint_cols[0]
    return {
        "full_joint_starts": int(agg.loc[agg[full_col], "query_id"].nunique()),
        "both_75_starts": int(both_75.query_id.nunique()),
        "summary": summary_df,
        "tests": agg,
        "endpoints": endpoints_df,
    }


def build_policy(root, out):
    root, out = Path(root), Path(out)
    settings, actions, mixtures = load_config(root)
    actions_cfg = json.loads((root / "configs/actions.json").read_text())
    delivery_cfg = json.loads((root / "configs/delivery_scenarios.json").read_text())
    bundle = joblib.load(root / "results/model.joblib")
    identity = [
        "game_id",
        "game_date",
        "year",
        "hitter_name",
        "batter_id",
        "pitcher_id",
        "batter_mlbam",
        "inning",
        "bottom",
        "score_diff",
        "outs",
        "bases",
        "scheduled",
        "automatic_runner",
        "home_bats_first",
        "throws",
        "bats",
    ]
    turns = pd.read_parquet(root / "results/decisions_2025.parquet")
    queries = turns.loc[turns.eligible_start, ["turn_id", *identity]].copy()
    queries["query_id"] = queries.turn_id
    queries["standardized_set"] = ""
    standardized = build_expanded_standardized_queries(root)
    standardized["population"] = "standardized"
    queries["population"] = "actual"
    both = pd.concat([queries, standardized], ignore_index=True)
    both["game_date"] = pd.to_datetime(both.game_date)
    neutral = json.loads((root / "results/neutral_run_values.json").read_text())["values"]
    prices = price_queries(bundle, both, neutral_values=neutral)
    atomic_parquet(prices, out / "event_prices.parquet", compression="zstd")
    frames = []
    evidence = pd.read_csv(out / "pathway_support.csv")
    threshold = float(settings["threshold_wp"])
    attempt_cost = float(settings["attempt_cost_wp"])
    full_mix = DeliveryMixture(1.0, 0.0, 0.0, "full_delivery_reference")
    for action in actions:
        frame = evaluate_dose(prices, action)
        frame["adverse_gain_wp"] = (-frame.hr_loss * frame.hr_cost_wp).where(
            frame.contrast_supported
        )
        frame["delivered_net_gain_wp"] = expected_net_gain(
            frame.delivered_gain_wp, frame.adverse_gain_wp, full_mix, attempt_cost
        )
        frame["response_identified"] = False
        frame["one_run_tradeoff_point"] = (
            frame.contrast_supported
            & frame.dose_feasible
            & (frame.delivered_net_gain_wp > threshold + EPS)
            & (frame.half_p1_change > EPS)
            & (frame.neutral_change < -EPS)
        )
        frame = frame.merge(
            evidence[
                [
                    "batter_mlbam",
                    "action_id",
                    "descriptive_mechanics_supported",
                    "half_window_replication",
                ]
            ],
            on=["batter_mlbam", "action_id"],
            how="left",
            validate="many_to_one",
        )
        frame["descriptive_mechanics_supported"] = frame.descriptive_mechanics_supported.fillna(
            False
        ).astype(bool)
        frame["half_window_replication"] = frame.half_window_replication.fillna(False).astype(bool)
        frame["evidence_basis"] = np.where(
            frame.descriptive_mechanics_supported, "descriptive_mechanics", "scenario_only"
        )
        frame["uncertainty_kind"] = "conditional_point_sensitivity"
        frame["selection_status"] = "finite_grid_retrospective_model_comparison"
        frames.append(frame)
    candidates = pd.concat(frames, ignore_index=True)
    candidate_cols = [c for c in CANDIDATE_OUTPUT_COLUMNS if c in candidates.columns]
    atomic_parquet(
        candidates[candidate_cols],
        out / "candidate_responses.parquet",
        compression="zstd",
        compression_level=9,
    )
    actual = candidates[candidates.population.eq("actual")]
    fixed = actual[
        actual.parameterization.eq("absolute")
        & actual.action_id.eq(settings["primary_action"])
        & actual.k_drop.eq(settings["primary_dose"]["k_drop"])
        & actual.hr_loss.eq(settings["primary_dose"]["hr_loss"])
    ].copy()
    assert fixed.query_id.nunique() == len(queries) and not fixed.query_id.duplicated().any()
    # No delivery distribution is estimated. The default ledger records a region,
    # while separate named scenario ledgers make conditional decisions concrete.
    region = fixed.copy()
    region["conditional_gain_status"] = np.where(
        region.contrast_supported, "assumption_sensitive", "unsupported"
    )
    region["conditional_net_gain_wp"] = np.nan
    region["delivered_probability"] = np.nan
    region["null_probability"] = np.nan
    region["adverse_probability"] = np.nan
    region["delivery_probability_source"] = "unknown_display_sensitivity_region"
    raw_roots, boundary_statuses, in_domain_crossings = [], [], []
    for row in region.itertuples():
        if row.contrast_supported:
            b = adverse_boundary(
                row.delivered_gain_wp,
                row.adverse_gain_wp,
                null_probability=0.0,
                attempt_cost=attempt_cost,
                threshold=threshold,
            )
            raw = b.get("adverse_probability_boundary")
            status = b["boundary_status"]
            in_domain = raw if status.startswith("clears_") else np.nan
        else:
            raw, status, in_domain = np.nan, "unsupported", np.nan
        raw_roots.append(np.nan if raw is None else raw)
        boundary_statuses.append(status)
        in_domain_crossings.append(np.nan if in_domain is None else in_domain)
    region["adverse_probability_boundary_at_null_zero"] = raw_roots
    region["adverse_boundary_status"] = boundary_statuses
    region["adverse_crossing_in_domain"] = in_domain_crossings
    atomic_parquet(region, out / "recommendations.parquet", compression="zstd")
    summary_rows, scenario_ledgers, strict_ledgers, cost_rows, objective_rows = (
        [],
        [],
        [],
        [],
        [],
    )
    fixed_index = fixed.set_index("query_id")
    all_query_meta = fixed_index[
        ["hitter_name", "baseline_value_supported", "contrast_supported"]
    ].copy()
    repeated_hits_by_mix = {}
    for name, mix in mixtures:
        scored = actual[
            [
                "query_id",
                "hitter_name",
                "action_id",
                "dose_id",
                "pathway_status",
                "replacement",
                "contrast_supported",
                "dose_feasible",
                "delivered_gain_wp",
                "adverse_gain_wp",
                "k_drop",
                "hr_loss",
                "parameterization",
                "half_p1_change",
                "half_mean_runs_change",
                "neutral_change",
                "half_p1_hr_cost",
                "half_mean_runs_hr_cost",
                "neutral_hr_cost",
                "evidence_basis",
                "descriptive_mechanics_supported",
                "half_window_replication",
            ]
        ].copy()
        scored["conditional_net_gain_wp"] = expected_net_gain(
            scored.delivered_gain_wp, scored.adverse_gain_wp, mix, attempt_cost
        )
        scored["assumption_set_id"] = name
        for metric in ["half_p1", "half_mean_runs", "neutral"]:
            scored["conditional_" + metric + "_change"] = (
                mix.delivered * scored[metric + "_change"]
                - mix.adverse * scored.hr_loss * scored[metric + "_hr_cost"]
            )
        legal = scored.contrast_supported & scored.dose_feasible
        scored["conditional_gain_status"] = np.select(
            [~legal, scored.conditional_net_gain_wp.gt(threshold + EPS)],
            ["unsupported", "conditional_action_favored"],
            default="usual_approach_favored",
        )
        (
            scored["delivered_probability"],
            scored["null_probability"],
            scored["adverse_probability"],
        ) = mix.delivered, mix.null, mix.adverse
        scored["delivery_probability_source"] = mix.source
        scored["response_identified"] = False
        # WP-maximizing comparison under named assumptions, tolerance-aware deterministic ties.
        best = select_best_with_tolerance(scored, score_col="conditional_net_gain_wp", eps=EPS)
        best["conditional_action"] = np.where(
            best.conditional_gain_status.eq("conditional_action_favored"),
            best.action_id,
            "usual_approach",
        )
        best.loc[best.conditional_gain_status.eq("unsupported"), "conditional_action"] = (
            "unsupported"
        )
        selected = best.conditional_gain_status.eq("conditional_action_favored")
        best["best_nondefault_conditional_gain_wp"] = best.conditional_net_gain_wp
        best["selected_conditional_gain_wp"] = np.where(selected, best.conditional_net_gain_wp, 0.0)
        best.loc[best.conditional_gain_status.eq("unsupported"), "selected_conditional_gain_wp"] = (
            np.nan
        )
        for metric in ["half_p1", "half_mean_runs", "neutral"]:
            best["selected_" + metric + "_change"] = np.where(
                selected, best["conditional_" + metric + "_change"], 0.0
            )
            best.loc[
                best.conditional_gain_status.eq("unsupported"), "selected_" + metric + "_change"
            ] = np.nan
        best["selection_status"] = "finite_grid_retrospective_model_comparison"
        scenario_ledgers.append(best)
        # Strict-sacrifice-first objective: filter all 3 conditions BEFORE ranking.
        strict_mask = strict_sacrifice_mask(scored, threshold, eps=EPS)
        repeat_mask = scored.descriptive_mechanics_supported & scored.half_window_replication
        best_strict = select_best_with_tolerance(
            scored, strict_mask, score_col="conditional_net_gain_wp", eps=EPS
        )
        best_strict_ordinary = select_best_with_tolerance(
            scored,
            strict_mask & scored.replacement.eq("ordinary"),
            score_col="conditional_net_gain_wp",
            eps=EPS,
        )
        best_strict_repeated = select_best_with_tolerance(
            scored,
            strict_mask & repeat_mask,
            score_col="conditional_net_gain_wp",
            eps=EPS,
        )
        repeated_hits_by_mix[name] = best_strict_repeated
        any_legal_by_query = legal.groupby(scored.query_id).any()
        strict_by_q = best_strict.set_index("query_id")
        strict_full = all_query_meta.copy()
        strict_full["assumption_set_id"] = name
        strict_full["delivered_probability"] = mix.delivered
        strict_full["null_probability"] = mix.null
        strict_full["adverse_probability"] = mix.adverse
        strict_full["delivery_probability_source"] = mix.source
        strict_full["response_identified"] = False
        strict_full["operational_action"] = "usual_approach"
        strict_full["operational_selected_gain_wp"] = 0.0
        for col in [
            "action_id",
            "dose_id",
            "pathway_status",
            "replacement",
            "k_drop",
            "hr_loss",
            "conditional_net_gain_wp",
            "conditional_half_p1_change",
            "conditional_neutral_change",
            "descriptive_mechanics_supported",
            "half_window_replication",
        ]:
            strict_full[col] = strict_by_q[col].reindex(strict_full.index)
        has_strict = strict_full.index.isin(strict_by_q.index)
        has_legal = any_legal_by_query.reindex(strict_full.index, fill_value=False)
        strict_full["strict_sacrifice_status"] = np.select(
            [~has_legal, has_strict],
            ["unsupported", "qualifying_strict_sacrifice"],
            default="no_qualifying_sacrifice",
        )
        strict_full["conditional_action"] = np.where(
            has_strict, strict_full.action_id, np.where(has_legal, "usual_approach", "unsupported")
        )
        strict_full["selected_conditional_gain_wp"] = np.where(
            has_strict, strict_full.conditional_net_gain_wp, np.where(has_legal, 0.0, np.nan)
        )
        strict_ledgers.append(strict_full.reset_index())
        fixed_scored = scored[
            scored.parameterization.eq("absolute")
            & scored.action_id.eq(settings["primary_action"])
            & scored.k_drop.eq(settings["primary_dose"]["k_drop"])
            & scored.hr_loss.eq(settings["primary_dose"]["hr_loss"])
        ]
        wp_winners = best[best.conditional_gain_status.eq("conditional_action_favored")]
        strict_among_wp = strict_sacrifice_mask(wp_winners, threshold, eps=EPS)
        objective_rows.append(
            {
                "mixture": name,
                "starts": len(fixed),
                "wp_fixed": int(
                    (
                        fixed_scored.contrast_supported
                        & fixed_scored.dose_feasible
                        & fixed_scored.conditional_net_gain_wp.gt(threshold + EPS)
                    ).sum()
                ),
                "strict_fixed": int(strict_sacrifice_mask(fixed_scored, threshold, eps=EPS).sum()),
                "wp_grid": len(wp_winners),
                "strict_among_wp_winners": int(strict_among_wp.sum()),
                "strict_grid": len(best_strict),
                "strict_ordinary": len(best_strict_ordinary),
                "strict_repeated": len(best_strict_repeated),
            }
        )
        primary_gain = expected_net_gain(
            fixed.delivered_gain_wp, fixed.adverse_gain_wp, mix, attempt_cost
        )
        for hurdle in settings["threshold_curve"]:
            summary_rows.append(
                {
                    "assumption_set_id": name,
                    "threshold_wp": hurdle,
                    "eligible_starts": len(fixed),
                    "primary_action_passes": int((primary_gain > hurdle + EPS).sum()),
                    "finite_grid_passes": int((best.conditional_net_gain_wp > hurdle + EPS).sum()),
                    "strict_grid_passes": int(
                        scored.loc[
                            strict_sacrifice_mask(scored, hurdle, eps=EPS), "query_id"
                        ].nunique()
                    ),
                    "probabilities_estimated": False,
                }
            )
            for cost in delivery_cfg["cost_sensitivity_wp"]:
                cost_rows.append(
                    {
                        "assumption_set_id": name,
                        "attempt_cost_wp": cost,
                        "threshold_wp": hurdle,
                        "eligible_starts": len(fixed),
                        "primary_action_passes": int(
                            (primary_gain + attempt_cost - cost > hurdle + EPS).sum()
                        ),
                        "finite_grid_passes": int(
                            (
                                best.conditional_net_gain_wp + attempt_cost - cost > hurdle + EPS
                            ).sum()
                        ),
                    }
                )
    ledgers = pd.concat(scenario_ledgers, ignore_index=True)
    atomic_parquet(ledgers, out / "conditional_policy.parquet", compression="zstd")
    strict_policy = pd.concat(strict_ledgers, ignore_index=True)
    atomic_parquet(strict_policy, out / "strict_sacrifice_policy.parquet", compression="zstd")
    objective_df = pd.DataFrame(objective_rows)
    objective_df.to_csv(out / "objective_comparison.csv", index=False)
    by_hitter_rep = fixed.groupby("hitter_name").size().to_frame("all_starts")
    for mix_name in ("delivered_100", "delivered_75_null_25", "delivered_75_adverse_10"):
        rep_df = repeated_hits_by_mix.get(mix_name, pd.DataFrame())
        by_hitter_rep[mix_name] = (
            rep_df.groupby("hitter_name").size().reindex(by_hitter_rep.index, fill_value=0)
            if not rep_df.empty
            else 0
        )
    by_hitter_rep["rate_full_delivery"] = by_hitter_rep.delivered_100 / by_hitter_rep.all_starts
    by_hitter_rep.to_csv(out / "strict_repeated_by_hitter.csv")
    pd.DataFrame(summary_rows).to_csv(out / "threshold_sensitivity.csv", index=False)
    pd.DataFrame(cost_rows).to_csv(out / "cost_sensitivity.csv", index=False)
    stress_result = run_joint_stress(
        bundle,
        actual,
        fixed,
        evidence,
        settings,
        mixtures,
        out=out,
        bb_loss=float(actions_cfg["bb_loss"]),
    )
    cont_df, _ = run_continuous_stress(
        bundle,
        prices,
        evidence,
        settings,
        actions_cfg,
        mixtures,
        cost_grid=delivery_cfg["cost_sensitivity_wp"],
        fixed_delivered_gain=fixed.delivered_gain_wp,
        out=out,
        eps=EPS,
    )
    player = (
        fixed.groupby("hitter_name")
        .agg(
            eligible_starts=("query_id", "size"),
            supported_contrasts=("contrast_supported", "sum"),
            positive_delivered_scenarios=("delivered_net_gain_wp", lambda x: int((x > EPS).sum())),
            delivered_gain_mean_wp=("delivered_gain_wp", "mean"),
            delivered_net_gain_mean_wp=("delivered_net_gain_wp", "mean"),
            above_reference_threshold=(
                "delivered_net_gain_wp",
                lambda x: int((x > threshold + EPS).sum()),
            ),
        )
        .reset_index()
    )
    player.to_csv(out / "player_opportunities.csv", index=False)
    bystate = (
        fixed.groupby(
            [
                "inning",
                "bottom",
                "score_diff",
                "outs",
                "bases",
                "scheduled",
                "automatic_runner",
                "home_bats_first",
            ]
        )
        .agg(
            eligible_starts=("query_id", "size"),
            positive_conditional_gains=("delivered_net_gain_wp", lambda x: int((x > EPS).sum())),
            mean_conditional_gain_wp=("delivered_net_gain_wp", "mean"),
        )
        .reset_index()
    )
    bystate.to_csv(out / "state_opportunities.csv", index=False)
    # Named archived fixture equivalence checks (always K=0.02, HR=0.005, BB=0, ordinary
    # on actual turns and archived 378 standardized queries, decoupled from configurable primary_dose).
    archived_actual = actual[
        actual.parameterization.eq("absolute")
        & actual.replacement.eq("ordinary")
        & actual.k_drop.eq(0.02)
        & actual.hr_loss.eq(0.005)
        & actual.bb_loss.eq(0.0)
    ]
    original = pd.read_parquet(root / "results/observed_opportunities_2025.parquet")
    original = original[original.scenario.eq("declared_response")].set_index("turn_id")
    delta = np.max(
        np.abs(
            archived_actual.set_index("query_id").delivered_gain_wp
            - original.signed_conditional_gain_wp
        )
    )
    if delta > 1e-12:
        raise AssertionError(f"Joint-price equivalence failed: {delta}")
    std = candidates[
        candidates.population.eq("standardized")
        & candidates.standardized_set.eq("archived_378")
        & candidates.parameterization.eq("absolute")
        & candidates.replacement.eq("ordinary")
        & candidates.k_drop.eq(0.02)
        & candidates.hr_loss.eq(0.005)
        & candidates.bb_loss.eq(0.0)
    ].set_index("query_id")
    old = (
        pd.read_parquet(root / "results/action_values.parquet")
        .query("scenario=='declared_response'")
        .set_index("query_id")
    )
    p1_error = float(
        np.max(np.abs(std.half_p1_change - (old.candidate_half_p1 - old.baseline_half_p1)))
    )
    run_error = float(
        np.max(
            np.abs(
                std.half_mean_runs_change
                - (old.candidate_half_mean_runs - old.baseline_half_mean_runs)
            )
        )
    )
    if max(p1_error, run_error) > 1e-11:
        raise AssertionError("Remaining-half metric reconciliation failed")
    full_obj = objective_df.set_index("mixture").loc["delivered_100"]
    record = {
        "eligible_starts": len(fixed),
        "hitters": fixed.hitter_name.nunique(),
        "standardized_queries": len(standardized),
        "standardized_archived_queries": int(
            standardized.standardized_set.eq("archived_378").sum()
        ),
        "standardized_expanded_queries": int(
            standardized.standardized_set.eq("expanded_270").sum()
        ),
        "candidate_doses": len(actions),
        "candidate_rows": len(candidates),
        "actual_absolute_values_supported": int(fixed.baseline_value_supported.sum()),
        "actual_contrasts_supported": int(fixed.contrast_supported.sum()),
        "tolerance_eps": EPS,
        "attempt_cost_wp": attempt_cost,
        "positive_primary_delivered_gross_gains": int((fixed.delivered_gain_wp > EPS).sum()),
        "positive_primary_delivered_gains": int((fixed.delivered_net_gain_wp > EPS).sum()),
        "primary_delivered_above_reference_threshold": int(
            (fixed.delivered_net_gain_wp > threshold + EPS).sum()
        ),
        "joint_price_maximum_absolute_difference": float(delta),
        "half_p1_maximum_absolute_difference": p1_error,
        "half_mean_runs_maximum_absolute_difference": run_error,
        "primary_one_run_tradeoff_points": int(fixed.one_run_tradeoff_point.sum()),
        "strict_grid_full_delivery": int(full_obj["strict_grid"]),
        "strict_ordinary_full_delivery": int(full_obj["strict_ordinary"]),
        "strict_repeated_full_delivery": int(full_obj["strict_repeated"]),
        "joint_stress_full_starts": stress_result["full_joint_starts"],
        "joint_stress_both_75_starts": stress_result["both_75_starts"],
        "continuous_stress_contrasts": int(len(cont_df)),
        "continuous_stress_full_value_starts": int(cont_df.full_value.sum())
        if not cont_df.empty
        else 0,
        "delivery_probabilities_estimated": False,
        "causal_response_identified": False,
        "default_view": "sensitivity_region",
        "research_status": settings["research_status"],
        "personal_contact_default": "frozen_HOA_conditional_mix; additional_prior_personal_shape_not_promoted",
        "production_reference": "Preserved empirical event-specific state weights; common 24-cell historical and uniform schedules exported separately in neutral_reference_comparison.csv. Not charged again against WP.",
        "uncertainty_scope": "New dose, expanded standardized, and delivery surfaces are point sensitivities. Original archived 378 standardized fixed-response paired refits remain separately scoped.",
    }
    atomic_json(out / "policy_summary.json", record)
    return record
