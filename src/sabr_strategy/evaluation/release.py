"""Answer-independent acceptance checks and decision reconstruction for a policy release."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from ..artifacts import verify_run
from ..config import load_config
from ..policy.case_matrix import (
    CASE_DECISION_CATEGORIES,
    OPERATIONAL_CERTIFICATION_DEFAULT,
    _classify_case_row,
    _comparable_state_mask,
)
from ..policy.delivery import expected_net_gain
from ..policy.pipeline import EPS, select_best_with_tolerance, strict_sacrifice_mask


def verify_decision_tables(root, out):
    """Independently reconstruct WP, strict-sacrifice, continuous LP, neutral, exposure, and case tables."""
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

    # Verify continuous stress outputs exist, match summary counts, and obey cost monotonicity.
    cont = pd.read_csv(out / "continuous_stress.csv")
    cont_costs = pd.read_csv(out / "continuous_cost_sensitivity.csv")
    assert not cont_costs.empty
    if not cont.empty and "gross_max_worst_wp" in cont.columns:
        np.testing.assert_allclose(
            cont.gross_max_worst_wp - cont.attempt_cost_wp,
            cont.net_max_worst_wp,
            rtol=0,
            atol=EPS,
        )
        assert (
            cont.grid_4_1
            == (cont.corner_donor_feasible & cont.corner_sign_feasible & cont.corner_wp_pass)
        ).all()
    if "attempt_cost_wp" in cont_costs.columns:
        ordered = cont_costs.sort_values("attempt_cost_wp")
        for col in (
            "fixed_full_delivery_wp_passes",
            "grid_4_1_survivors",
            "continuous_survivors",
            "continuous_full_value_survivors",
        ):
            vals = ordered[col].dropna().to_numpy()
            assert np.all(np.diff(vals) <= 0), f"Non-monotone cost sweep on {col}: {vals}"
    summary = json.loads((out / "policy_summary.json").read_text())
    assert summary["continuous_stress_contrasts"] == len(cont)
    assert summary["continuous_stress_full_value_starts"] == (
        int(cont.full_value.sum()) if not cont.empty else 0
    )

    # Verify case decision matrix, neutral quantifiers, hand-specific exposure, and extended stress.
    if (out / "case_decision_matrix.parquet").is_file():
        matrix = pd.read_parquet(out / "case_decision_matrix.parquet")
        matrix_csv = pd.read_csv(out / "case_decision_matrix.csv")
        assert len(matrix) == len(matrix_csv) == 648
        assert (matrix.case_decision.to_numpy() == matrix_csv.case_decision.to_numpy()).all()
        assert not matrix.query_id.duplicated().any()
        assert matrix.hitter_name.nunique() == 27
        assert matrix.groupby("state_family").size().eq(54).all()
        assert set(matrix.case_decision) <= set(CASE_DECISION_CATEGORIES)
        assert matrix.operational_certification.eq(OPERATIONAL_CERTIFICATION_DEFAULT).all()
        assert not matrix.causal_response_identified.any()
        for suffix in ("2pp_ordinary", "4pp_ordinary"):
            s_delta = (
                matrix[f"delta_p0_{suffix}"]
                + matrix[f"delta_p1_{suffix}"]
                + matrix[f"delta_p2plus_{suffix}"]
            )
            np.testing.assert_allclose(s_delta, 0.0, rtol=0, atol=EPS)
        # Paired bootstrap intervals must only exist on archived 378 rows.
        assert (
            matrix.loc[matrix.standardized_set.eq("expanded_270"), "fixed_2pp_paired_lower"]
            .isna()
            .all()
        )
        assert (
            matrix.loc[matrix.standardized_set.eq("archived_378"), "fixed_2pp_paired_lower"]
            .notna()
            .all()
        )
        assert summary["standardized_strict_all12_4pp_all27"] == int(
            matrix.passes_strict_all12_4pp.sum()
        )
        assert summary["standardized_strict_all12_4pp_repeaters"] == int(
            matrix.loc[matrix.dev_2024_repeated_shorter_flatter, "passes_strict_all12_4pp"].sum()
        )

        # Independent neutral-endpoint and classification-predicate reconstruction (v7+).
        if (out / "neutral_endpoints.csv").is_file():
            nep = pd.read_csv(out / "neutral_endpoints.csv")
            n4 = (
                nep[nep.dose.eq("4_1") & nep.population.eq("standardized")]
                .groupby("query_id")
                .agg(
                    leg_min=("legacy", "min"),
                    leg_max=("legacy", "max"),
                    hist_min=("hist", "min"),
                    hist_max=("hist", "max"),
                    unif_min=("uniform", "min"),
                    unif_max=("uniform", "max"),
                )
            )
            m_idx = matrix.set_index("query_id")
            np.testing.assert_allclose(
                m_idx.min_neutral_legacy_4pp, n4.loc[m_idx.index, "leg_min"], rtol=0, atol=EPS
            )
            np.testing.assert_allclose(
                m_idx.max_neutral_legacy_4pp, n4.loc[m_idx.index, "leg_max"], rtol=0, atol=EPS
            )
            np.testing.assert_allclose(
                m_idx.min_neutral_hist_4pp, n4.loc[m_idx.index, "hist_min"], rtol=0, atol=EPS
            )
            np.testing.assert_allclose(
                m_idx.max_neutral_hist_4pp, n4.loc[m_idx.index, "hist_max"], rtol=0, atol=EPS
            )
            np.testing.assert_allclose(
                m_idx.max_neutral_uniform_4pp, n4.loc[m_idx.index, "unif_max"], rtol=0, atol=EPS
            )
            # Re-verify every single classification row from raw predicates.
            for row in matrix.to_dict("records"):
                dec, choice, reason = _classify_case_row(row, threshold, eps=EPS)
                assert row["case_decision"] == dec, (row["query_id"], row["case_decision"], dec)
                assert row["conditional_choice"] == choice, (row["query_id"], choice)
                assert row["reason_code"] == reason, (row["query_id"], reason)
            # No row labeled general_offensive_improvement_hypothesis may have negative min neutral.
            gen = matrix[matrix.case_decision.eq("general_offensive_improvement_hypothesis")]
            if not gen.empty:
                assert (gen.min_neutral_legacy_4pp >= -EPS).all()
                assert (gen.min_neutral_hist_4pp >= -EPS).all()

        # Independent hand-specific exposure reconstruction directly from decisions_2025.parquet.
        if "actual_2025_comparable_starts_hand" in matrix.columns:
            ts = pd.read_parquet(root / "results/decisions_2025.parquet")
            ts = ts[ts.eligible_start].merge(
                region[["query_id", "delivered_net_gain_wp", "one_run_tradeoff_point"]],
                left_on="turn_id",
                right_on="query_id",
                validate="one_to_one",
            )
            rebuilt_exp = {}
            for fam in matrix.state_family.unique():
                sub = ts[_comparable_state_mask(ts, fam)]
                for name in matrix.hitter_name.unique():
                    for hand in ("L", "R"):
                        s = sub[sub.hitter_name.eq(name) & sub.throws.eq(hand)]
                        rebuilt_exp[(name, fam, hand)] = (
                            len(s),
                            int(s.pitchless_intentional_walk.sum()),
                            int((s.delivered_net_gain_wp > threshold + EPS).sum()),
                            int(s.one_run_tradeoff_point.sum()),
                        )
            for row in matrix.itertuples():
                exp_n, exp_ibb, exp_wp, exp_st = rebuilt_exp[
                    (row.hitter_name, row.state_family, row.throws)
                ]
                assert int(row.actual_2025_comparable_starts_hand) == exp_n
                assert int(row.actual_2025_pitchless_ibb_hand) == exp_ibb
                assert int(row.actual_2025_ref_2pp_ordinary_full_wp_passes_hand) == exp_wp
                assert int(row.actual_2025_ref_2pp_ordinary_full_strict_passes_hand) == exp_st

        # Independent reconciliation of same-dose joint extended stress summary (v7+).
        if (out / "case_candidate_joint_stress.csv").is_file():
            ext_d = pd.read_csv(out / "case_candidate_joint_stress.csv")
            ext_s = pd.read_csv(out / "case_candidate_joint_stress_summary.csv")
            assert ext_d.endpoint_count.eq(12).all()
            infeas = ext_d[~ext_d.feasible]
            if not infeas.empty:
                assert infeas[["min_wp", "min_p1", "max_nu"]].isna().all().all()
                assert not infeas.strict.any() and not infeas.strict_zero.any()
            rebuilt_s = (
                ext_d.groupby(
                    [
                        "dose",
                        "forecast",
                        "denominator",
                        "weak_share",
                        "bb_loss",
                        "attempt_cost_wp",
                        "population",
                    ],
                    sort=True,
                )
                .agg(
                    n=("query_id", "size"),
                    feasible=("feasible", "sum"),
                    strict_zero=("strict_zero", "sum"),
                    strict=("strict", "sum"),
                    min_wp=("min_wp", "min"),
                    max_wp=("min_wp", "max"),
                )
                .reset_index()
            )
            pd.testing.assert_frame_equal(rebuilt_s, ext_s)
            comb_std = ext_d[
                ext_d.dose.eq("4_1")
                & ext_d.forecast.eq("calibrated")
                & ext_d.denominator.eq("conditional_nonibb")
                & ext_d.weak_share.eq(0.25)
                & ext_d.bb_loss.eq(0.005)
                & ext_d.attempt_cost_wp.eq(0.0005)
                & ext_d.population.eq("standardized")
            ]
            assert int(comb_std.strict.sum()) == int(matrix.combined_stress_4pp_strict_pass.sum())

        players = pd.read_csv(out / "player_decision_summary.csv")
        adj = pd.read_csv(out / "player_adjustability.csv")
        states = pd.read_csv(out / "state_decision_map.csv")
        assert len(players) == 27 and len(adj) == 27
        assert players.operational_certification.eq(OPERATIONAL_CERTIFICATION_DEFAULT).all()
        assert not players.causal_response_identified.any()
        assert len(states) == 12 and int(states.matchups.sum()) == 648
        if "actual_2025_comparable_starts_both_hands" in states.columns:
            assert int(states.actual_2025_comparable_starts_both_hands.sum()) == int(
                matrix.actual_2025_comparable_starts_hand.sum()
            )

        dists = pd.read_csv(out / "full_distributions_examples.csv")
        sup_d = dists[dists.baseline_value_supported]
        np.testing.assert_allclose(sup_d.p0 + sup_d.p1 + sup_d.p2plus, 1.0, rtol=0, atol=EPS)
        hoa_d = dists[dists.policy.eq("HOA")]
        for col in ("delta_wp", "delta_p0", "delta_p1", "delta_p2plus", "delta_neutral_legacy"):
            assert hoa_d[col].eq(0.0).all()

        nc = pd.read_csv(out / "neutral_reference_comparison.csv")
        np.testing.assert_allclose(
            nc.common_hist_covered_weight + nc.common_hist_unsupported_weight,
            1.0,
            rtol=0,
            atol=EPS,
        )
        np.testing.assert_allclose(
            nc.common_unif_covered_weight + nc.common_unif_unsupported_weight,
            1.0,
            rtol=0,
            atol=EPS,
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
    if "baseline_half_p0" in prices.columns:
        sup_p = prices[prices.baseline_value_supported]
        np.testing.assert_allclose(
            sup_p.baseline_half_p0 + sup_p.baseline_half_p1 + sup_p.baseline_half_p2plus,
            1.0,
            rtol=0,
            atol=EPS,
        )
        np.testing.assert_allclose(sup_p.supported_branch_mass, 1.0, rtol=0, atol=EPS)
    if "standardized_set" in prices.columns:
        std_p = prices[prices.population.eq("standardized") & prices.replacement.eq("ordinary")]
        assert len(std_p) == 648
        assert int(std_p.standardized_set.eq("archived_378").sum()) == 378
        assert int(std_p.standardized_set.eq("expanded_270").sum()) == 270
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
