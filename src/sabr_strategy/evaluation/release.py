"""Answer-independent acceptance checks and decision reconstruction for a policy release."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from ..artifacts import verify_run
from ..config import load_config
from ..policy.delivery import expected_net_gain
from ..policy.pipeline import EPS, select_best_with_tolerance, strict_sacrifice_mask


def verify_decision_tables(root, out):
    """Independently reconstruct WP and strict-sacrifice ledgers from candidate_responses."""
    root, out = Path(root), Path(out)
    settings, _, mixtures = load_config(root)
    threshold = float(settings["threshold_wp"])
    attempt_cost = float(settings["attempt_cost_wp"])
    region = pd.read_parquet(out / "recommendations.parquet")
    ledger = pd.read_parquet(out / "conditional_policy.parquet")
    strict_policy = pd.read_parquet(out / "strict_sacrifice_policy.parquet")
    candidates = pd.read_parquet(out / "candidate_responses.parquet")
    actual = candidates[candidates.population.eq("actual")].copy()
    expected_mix_ids = [name for name, _ in mixtures]
    n_queries = len(region)
    assert len(ledger) == n_queries * len(expected_mix_ids)
    assert len(strict_policy) == n_queries * len(expected_mix_ids)
    assert not strict_policy.duplicated(["assumption_set_id", "query_id"]).any()
    assert set(strict_policy.assumption_set_id.unique()) == set(expected_mix_ids)
    assert set(ledger.assumption_set_id.unique()) == set(expected_mix_ids)
    assert strict_policy.groupby("query_id").size().eq(len(expected_mix_ids)).all()
    assert strict_policy.groupby("assumption_set_id").size().eq(n_queries).all()

    objective_rows = []
    threshold_rows = []
    fixed_mask = (
        actual.parameterization.eq("absolute")
        & actual.action_id.eq(settings["primary_action"])
        & actual.k_drop.eq(settings["primary_dose"]["k_drop"])
        & actual.hr_loss.eq(settings["primary_dose"]["hr_loss"])
    )
    for name, mix in mixtures:
        scored = actual.copy()
        scored["conditional_net_gain_wp"] = expected_net_gain(
            scored.delivered_gain_wp, scored.adverse_gain_wp, mix, attempt_cost
        )
        for metric in ("half_p1", "half_mean_runs", "neutral"):
            scored["conditional_" + metric + "_change"] = (
                mix.delivered * scored[metric + "_change"]
                - mix.adverse * scored.hr_loss * scored[metric + "_hr_cost"]
            )
        legal = scored.contrast_supported & scored.dose_feasible
        wp_mask = legal & scored.conditional_net_gain_wp.gt(threshold + EPS)
        strict_mask = strict_sacrifice_mask(scored, threshold, eps=EPS)
        repeat_mask = scored.descriptive_mechanics_supported & scored.half_window_replication

        # Reconstruct WP-maximizing winners and verify conditional_policy.
        wp_best = select_best_with_tolerance(scored, wp_mask, "conditional_net_gain_wp", eps=EPS)
        saved_wp = ledger[ledger.assumption_set_id.eq(name)].set_index("query_id")
        saved_wp_chosen = saved_wp[
            saved_wp.conditional_gain_status.eq("conditional_action_favored")
        ]
        wp_best_idx = wp_best.set_index("query_id").sort_index()
        saved_wp_chosen = saved_wp_chosen.sort_index()
        pd.testing.assert_index_equal(saved_wp_chosen.index, wp_best_idx.index)
        for col in ("action_id", "dose_id", "pathway_status", "replacement"):
            assert (saved_wp_chosen[col] == wp_best_idx[col]).all(), (name, col)
        np.testing.assert_allclose(
            saved_wp_chosen.selected_conditional_gain_wp,
            wp_best_idx.conditional_net_gain_wp,
            rtol=0,
            atol=EPS,
        )

        # Reconstruct strict-sacrifice winners and verify strict_sacrifice_policy.
        strict_best = select_best_with_tolerance(
            scored, strict_mask, "conditional_net_gain_wp", eps=EPS
        )
        strict_ord = select_best_with_tolerance(
            scored,
            strict_mask & scored.replacement.eq("ordinary"),
            "conditional_net_gain_wp",
            eps=EPS,
        )
        strict_rep = select_best_with_tolerance(
            scored, strict_mask & repeat_mask, "conditional_net_gain_wp", eps=EPS
        )
        saved_strict = strict_policy[strict_policy.assumption_set_id.eq(name)].set_index("query_id")
        qual_mask = saved_strict.strict_sacrifice_status.eq("qualifying_strict_sacrifice")
        non_qual = saved_strict[~qual_mask]
        assert (
            non_qual.loc[
                non_qual.strict_sacrifice_status.eq("no_qualifying_sacrifice"),
                "selected_conditional_gain_wp",
            ]
            .eq(0.0)
            .all()
        )
        assert (
            non_qual.loc[
                non_qual.strict_sacrifice_status.eq("unsupported"), "selected_conditional_gain_wp"
            ]
            .isna()
            .all()
        )
        saved_qual = saved_strict[qual_mask].sort_index()
        strict_best_idx = strict_best.set_index("query_id").sort_index()
        pd.testing.assert_index_equal(saved_qual.index, strict_best_idx.index)
        for col in ("action_id", "dose_id", "pathway_status", "replacement"):
            assert (saved_qual[col] == strict_best_idx[col]).all(), (name, col)
        for col in (
            "conditional_net_gain_wp",
            "conditional_half_p1_change",
            "conditional_neutral_change",
        ):
            np.testing.assert_allclose(saved_qual[col], strict_best_idx[col], rtol=0, atol=EPS)
        np.testing.assert_allclose(
            saved_qual.selected_conditional_gain_wp,
            strict_best_idx.conditional_net_gain_wp,
            rtol=0,
            atol=EPS,
        )
        assert saved_qual.conditional_net_gain_wp.gt(threshold + EPS).all()
        assert saved_qual.conditional_half_p1_change.gt(EPS).all()
        assert saved_qual.conditional_neutral_change.lt(-EPS).all()

        fixed_scored = scored[fixed_mask]
        strict_among_wp = strict_sacrifice_mask(wp_best, threshold, eps=EPS)
        objective_rows.append(
            {
                "mixture": name,
                "starts": n_queries,
                "wp_fixed": int(
                    (
                        fixed_scored.contrast_supported
                        & fixed_scored.dose_feasible
                        & fixed_scored.conditional_net_gain_wp.gt(threshold + EPS)
                    ).sum()
                ),
                "strict_fixed": int(strict_sacrifice_mask(fixed_scored, threshold, eps=EPS).sum()),
                "wp_grid": len(wp_best),
                "strict_among_wp_winners": int(strict_among_wp.sum()),
                "strict_grid": len(strict_best),
                "strict_ordinary": len(strict_ord),
                "strict_repeated": len(strict_rep),
            }
        )
        grid_max = scored.conditional_net_gain_wp.where(legal).groupby(scored.query_id).max()
        for hurdle in settings["threshold_curve"]:
            threshold_rows.append(
                {
                    "assumption_set_id": name,
                    "threshold_wp": hurdle,
                    "eligible_starts": n_queries,
                    "primary_action_passes": int(
                        (
                            fixed_scored.contrast_supported
                            & fixed_scored.dose_feasible
                            & fixed_scored.conditional_net_gain_wp.gt(hurdle + EPS)
                        ).sum()
                    ),
                    "finite_grid_passes": int(grid_max.gt(hurdle + EPS).sum()),
                    "strict_grid_passes": int(
                        scored.loc[
                            strict_sacrifice_mask(scored, hurdle, eps=EPS), "query_id"
                        ].nunique()
                    ),
                    "probabilities_estimated": False,
                }
            )

    pd.testing.assert_frame_equal(
        pd.DataFrame(objective_rows), pd.read_csv(out / "objective_comparison.csv")
    )
    pd.testing.assert_frame_equal(
        pd.DataFrame(threshold_rows), pd.read_csv(out / "threshold_sensitivity.csv")
    )

    # Verify joint stress tables: no duplicate state columns, exact pair support, matching summary.
    endpoints = pd.read_csv(out / "joint_stress_endpoints.csv")
    tests = pd.read_csv(out / "joint_stress_tests.csv")
    stress_summary = pd.read_csv(out / "joint_stress_summary.csv")
    assert not any(c.endswith(("_x", "_y")) for c in endpoints.columns), list(endpoints.columns)
    if not endpoints.empty:
        assert (endpoints.groupby(["query_id", "dose_id"]).replacement.nunique() == 2).all()
        assert (
            endpoints.groupby(["query_id", "dose_id"])
            .replacement.apply(lambda s: set(s) == {"ordinary", "ground"})
            .all()
        )
    high_cols = [f"{name}_joint" for name, mix in mixtures if mix.delivered >= 0.75]
    expected_both_75 = (
        int(tests.loc[tests[high_cols].all(axis=1), "query_id"].nunique())
        if not tests.empty and high_cols
        else 0
    )
    row_75 = stress_summary.set_index("mixture").loc["full_and_both_75_same_dose"]
    assert int(row_75["joint_starts_any_dose"]) == expected_both_75

    # Verify continuous stress outputs exist and match summary counts.
    cont = pd.read_csv(out / "continuous_stress.csv")
    cont_costs = pd.read_csv(out / "continuous_cost_sensitivity.csv")
    assert not cont_costs.empty
    summary = json.loads((out / "policy_summary.json").read_text())
    assert summary["continuous_stress_contrasts"] == len(cont)
    assert summary["continuous_stress_full_value_starts"] == (
        int(cont.full_value.sum()) if not cont.empty else 0
    )


def validate_analysis(root, run_id, *, check_source=True):
    root = Path(root)
    out = root / "results" / run_id
    verification = verify_run(root, run_id, check_source=check_source)
    original = pd.read_parquet(root / "results/decisions_2025.parquet")
    region = pd.read_parquet(out / "recommendations.parquet")
    ledger = pd.read_parquet(out / "conditional_policy.parquet")
    candidates = pd.read_parquet(out / "candidate_responses.parquet")
    assert len(region) == len(original) and set(region.query_id) == set(original.turn_id)
    assert not region.query_id.duplicated().any()
    assert region.hitter_name.nunique() == 27
    assert region.conditional_net_gain_wp.isna().all()  # default delivery is unknown
    assert not ledger.duplicated(["query_id", "assumption_set_id"]).any()
    assert set(ledger.conditional_gain_status) <= {
        "unsupported",
        "conditional_action_favored",
        "usual_approach_favored",
    }
    supported = candidates.contrast_supported
    assert candidates.loc[~supported, "delivered_gain_wp"].isna().all()
    assert np.isfinite(candidates.loc[supported, "delivered_gain_wp"]).all()
    assert candidates.loc[supported, "delivered_gain_wp"].abs().le(1 + 1e-12).all()
    assert (candidates.loc[supported, "k_drop"] <= candidates.loc[supported, "p_k"]).all()
    assert (candidates.loc[supported, "hr_loss"] <= candidates.loc[supported, "p_hr"]).all()
    probability = ledger[["delivered_probability", "null_probability", "adverse_probability"]]
    assert (
        np.allclose(probability.sum(axis=1), 1, rtol=0, atol=1e-12)
        and probability.ge(0).all().all()
    )
    actual = (
        ledger.delivered_probability * ledger.delivered_gain_wp
        + ledger.adverse_probability * ledger.adverse_gain_wp
    )
    cost = json.loads((root / "configs/analysis.json").read_text())["attempt_cost_wp"]
    assert np.allclose(
        actual - cost, ledger.conditional_net_gain_wp, equal_nan=True, rtol=0, atol=1e-13
    )
    # A selected action must satisfy its objective; no particular number of
    # selected actions, evidence flags or positive gains is required.
    threshold = json.loads((root / "configs/analysis.json").read_text())["threshold_wp"]
    chosen = ledger.conditional_gain_status.eq("conditional_action_favored")
    assert ledger.loc[chosen, "conditional_net_gain_wp"].gt(threshold + EPS).all()
    default = ledger.conditional_action.eq("usual_approach")
    assert ledger.loc[default, "selected_conditional_gain_wp"].eq(0.0).all()
    assert np.allclose(
        ledger.loc[chosen, "selected_conditional_gain_wp"],
        ledger.loc[chosen, "conditional_net_gain_wp"],
        rtol=0,
        atol=1e-14,
    )
    prices = pd.read_parquet(out / "event_prices.parquet")
    assert prices.loc[~prices.baseline_value_supported, "baseline_wp"].isna().all()
    strict_policy = pd.read_parquet(out / "strict_sacrifice_policy.parquet")
    assert set(strict_policy.strict_sacrifice_status) <= {
        "unsupported",
        "no_qualifying_sacrifice",
        "qualifying_strict_sacrifice",
    }
    assert strict_policy.operational_action.eq("usual_approach").all()
    assert strict_policy.operational_selected_gain_wp.eq(0.0).all()
    assert not strict_policy.response_identified.any()
    assert "adverse_boundary_status" in region.columns and "pathway_status" in candidates.columns
    verify_decision_tables(root, out)
    summary = json.loads((out / "policy_summary.json").read_text())
    assert summary["joint_price_maximum_absolute_difference"] <= 1e-12
    return {
        **verification,
        "opportunities": len(region),
        "conditional_policy_rows": len(ledger),
        "strict_policy_rows": len(strict_policy),
        "candidate_rows": len(candidates),
        "checks": "passed",
    }
