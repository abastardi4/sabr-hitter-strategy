import unittest
import numpy as np

from sabr_strategy.frontiers import (
    BranchMetric,
    MassTransfer,
    RunMass,
    break_even_frontier,
    conditional_mix,
    evaluate_action,
    linear_feasible_envelope,
    mix_run_mass,
    perturb_distribution,
    shrunken_endpoint,
    small_action_set,
)


class FrontierTests(unittest.TestCase):
    def setUp(self):
        self.p = {"K": 0.3, "HR": 0.1, "CONTACT": 0.5, "GDP": 0.1}
        self.values = {"K": 0.4, "HR": 0.9, "CONTACT": 0.55, "GDP": 0.38}
        self.direction = {"K": -1.0, "HR": 0.0, "CONTACT": 1.0, "GDP": 0.0}

    def test_three_point_synthetic_break_even_is_strict(self):
        result = break_even_frontier(
            self.p,
            self.direction,
            self.values,
            fixed_delta={"K": 0.0, "HR": -0.01, "CONTACT": 0.01, "GDP": 0.0},
            explicit_cost_wp=0.001,
        )
        self.assertAlmostEqual(result.algebraic_break_even_k_drop, 0.03)
        self.assertTrue(result.lower_is_strict)
        self.assertAlmostEqual(result.probability_feasible_upper, 0.3)
        self.assertAlmostEqual(result.wp_per_k_probability, 0.15)

    def test_adverse_and_zero_k_response_inequalities(self):
        direction = {"K": -1.0, "HR": 0.0, "CONTACT": 0.0, "GDP": 1.0}
        result = break_even_frontier(self.p, direction, self.values)
        self.assertLess(result.wp_per_k_probability, 0)
        self.assertIsNone(result.favorable_lower)
        equal = dict(self.values, GDP=0.4)
        result = break_even_frontier(self.p, direction, equal)
        self.assertEqual(result.status, "no_favorable_feasible_response")
        # Another fixed change can create value, but more adverse contact has
        # an upper rather than a lower permissible K reduction.
        result = break_even_frontier(
            self.p,
            direction,
            self.values,
            fixed_delta={"K": 0.0, "HR": 0.01, "CONTACT": -0.01, "GDP": 0.0},
        )
        self.assertEqual(result.status, "adverse_k_response_upper_bound")
        self.assertTrue(result.upper_is_strict)

    def test_donor_constraints_and_no_clipping(self):
        plan = MassTransfer("K_to_GDP", 0.1, {"K": 1.0}, {"GDP": 1.0})
        q = perturb_distribution(self.p, [plan])
        self.assertAlmostEqual(q["K"], 0.2)
        with self.assertRaises(ValueError):
            perturb_distribution(
                self.p, [MassTransfer("too_far", 0.31, {"K": 1.0}, {"CONTACT": 1.0})]
            )
        with self.assertRaises(ValueError):
            perturb_distribution(self.p, [plan], supported_recipients=["CONTACT"])
        with self.assertRaises(ValueError):
            perturb_distribution(
                self.p, other_delta={"K": 0.0, "HR": -0.2, "CONTACT": 0.2, "GDP": 0.0}
            )
        self.assertEqual(perturb_distribution(self.p), self.p)
        self.assertEqual(conditional_mix(self.p, ["K"]), {"K": 1.0})

    def test_mixture_run_horizons_and_strict_tradeoff(self):
        baseline = {"ZERO": 0.5, "ONE": 0.2, "TWO": 0.3}
        candidate = {"ZERO": 0.4, "ONE": 0.4, "TWO": 0.2}
        metrics = {
            "ZERO": BranchMetric(0.3, 0, RunMass({0: 0.5, 1: 0.5}), 0.0),
            "ONE": BranchMetric(1.0, 1, RunMass({1: 1.0}), 0.4),
            "TWO": BranchMetric(1.0, 2, RunMass({2: 1.0}), 1.0),
        }
        result = evaluate_action(baseline, candidate, metrics)
        self.assertAlmostEqual(result.baseline_turn.p_exactly_one, 0.2)
        self.assertAlmostEqual(result.baseline_half.p_exactly_one, 0.45)
        self.assertAlmostEqual(result.candidate_half.p_exactly_one, 0.6)
        self.assertLessEqual(
            result.candidate_half.p_exactly_one, result.candidate_half.p_at_least_one
        )
        self.assertLess(result.neutral_value_change, 0)
        self.assertGreater(result.gross_wp_gain, 0)
        self.assertEqual(result.interpretation, "conditional_one_run_tradeoff")
        self.assertAlmostEqual(
            sum(result.wp_contributions_by_turn_runs.values()), result.gross_wp_gain
        )
        default = evaluate_action(baseline, baseline, metrics)
        self.assertEqual(default.gross_wp_gain, 0.0)
        self.assertEqual(default.neutral_value_change, 0.0)

    def test_more_exactly_one_can_reduce_wp(self):
        metrics = {
            "K": BranchMetric(0.4, 0, RunMass({0: 1.0}), 0.0),
            "HR": BranchMetric(0.9, 2, RunMass({2: 1.0}), 1.0),
            "ONE": BranchMetric(0.2, 1, RunMass({1: 1.0}), 0.3),
        }
        result = evaluate_action(
            {"K": 0.3, "HR": 0.4, "ONE": 0.3}, {"K": 0.3, "HR": 0.3, "ONE": 0.4}, metrics
        )
        self.assertGreater(result.candidate_half.p_exactly_one, result.baseline_half.p_exactly_one)
        self.assertLess(result.net_wp_gain, 0.0)
        self.assertEqual(result.interpretation, "one_run_increase_without_favorable_team_value")

    def test_tail_mean_is_not_bucket_label(self):
        distribution = RunMass({0: 0.5, 1: 0.3}, 0.2, 2, 0.7)
        self.assertAlmostEqual(distribution.expected_runs, 1.0)
        mixed = mix_run_mass({"a": 0.5, "b": 0.5}, {"a": distribution, "b": RunMass({3: 1.0})})
        self.assertAlmostEqual(mixed.expected_runs, 2.0)
        self.assertAlmostEqual(mixed.tail_probability, 0.6)
        with self.assertRaises(ValueError):
            RunMass({0: 0.5}, 0.5, 1, 0.6)

    def test_convex_joint_pooling_and_small_actions(self):
        endpoint = {"K": 0.1, "HR": 0.05, "CONTACT": 0.7, "GDP": 0.15}
        shrunk = shrunken_endpoint(
            endpoint,
            self.p,
            personal_effective_sample_size=10,
            prior_effective_sample_size=30,
            same_measured_action=True,
            common_support=True,
        )
        self.assertAlmostEqual(shrunk["K"], 0.25)
        self.assertEqual(small_action_set(self.p, shrunk)["HOA"], self.p)
        with self.assertRaises(ValueError):
            shrunken_endpoint(
                endpoint,
                self.p,
                personal_effective_sample_size=10,
                prior_effective_sample_size=30,
                same_measured_action=False,
                common_support=True,
            )

    def test_engine_adapter_uses_full_destinations_and_common_frame(self):
        from sabr_strategy.engine import State, Branch, RunDistribution, evaluate_details
        from sabr_strategy.frontiers import metrics_from_engine

        state = State(9, True, 0, 1, 4)
        branches = [Branch(0.5, 0, 2, 4, outcome="K"), Branch(0.5, 1, 1, 1, outcome="1B")]
        result = evaluate_details(
            state, branches, lambda s: 0.3, lambda s: RunDistribution((0.5, 0.5))
        )
        metrics = metrics_from_engine(["K", "1B"], result.branch_values, {"K": 0.0, "1B": 0.9})
        values = evaluate_action({"K": 0.5, "1B": 0.5}, {"K": 0.4, "1B": 0.6}, metrics)
        self.assertAlmostEqual(values.baseline_wp, result.q_batting)
        self.assertGreater(values.gross_wp_gain, 0)
        self.assertAlmostEqual(values.candidate_turn.p_exactly_one, 0.6)
        self.assertAlmostEqual(values.candidate_half.p_exactly_one, 0.8)
        self.assertIsNone(values.baseline_terminal_play)

    def test_linear_program_respects_joint_constraint(self):
        directions = {
            "contact": self.direction,
            "gdp": {"K": -1.0, "HR": 0.0, "CONTACT": 0.0, "GDP": 1.0},
        }
        result = linear_feasible_envelope(
            self.p,
            self.values,
            directions,
            {"contact": (0.0, 0.2), "gdp": (0.0, 0.2)},
            joint_inequalities=[({"contact": 1.0, "gdp": 1.0}, 0.25)],
        )
        self.assertGreater(result.favorable_wp_gain, 0)
        self.assertLess(result.adverse_wp_gain, 0)
        self.assertLessEqual(sum(result.favorable_parameters.values()), 0.25 + 1e-10)
        self.assertAlmostEqual(sum(result.favorable_distribution.values()), 1.0)

    def test_terminal_play_runs_preserve_intervening_run_distinction(self):
        from types import SimpleNamespace
        from sabr_strategy.engine import RunDistribution
        from sabr_strategy.frontiers import metrics_from_engine

        branch = SimpleNamespace(
            batting_win_probability=0.6,
            turn_runs=1,
            last_play_runs=0,
            half_run_distribution=RunDistribution((0.0, 1.0)),
        )
        metrics = metrics_from_engine(
            ["intervening_run_force_out"], [branch], {"intervening_run_force_out": -0.1}
        )
        value = evaluate_action(
            {"intervening_run_force_out": 1.0}, {"intervening_run_force_out": 1.0}, metrics
        )
        self.assertEqual(value.baseline_turn.p_exactly_one, 1.0)
        self.assertEqual(value.baseline_half.p_exactly_one, 1.0)
        self.assertEqual(value.baseline_terminal_play.p_exactly_one, 0.0)
        self.assertEqual(value.baseline_terminal_play.exact[0], 1.0)


if __name__ == "__main__":
    unittest.main()
