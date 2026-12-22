import math
import unittest

from sabr_strategy.engine import (
    Branch,
    HalfInningContinuation,
    LeagueWinContinuation,
    RunDistribution,
    State,
    advance,
    branch_metrics,
    choose,
    evaluate,
    evaluate_details,
    mix_run_distributions,
    stationary_extra_value,
)


def impossible_callback(*args):
    raise AssertionError("A terminated horizon requested a continuation")


def strikeout_homer(state):
    return [
        Branch(0.8, 0, state.outs + 1, state.bases if state.outs < 2 else 0, outcome="K"),
        Branch(0.2, state.bases.bit_count() + 1, state.outs, 0, outcome="HR"),
    ]


class LegalTransitions(unittest.TestCase):
    def test_walkoff_and_original_perspective(self):
        result = evaluate(
            State(9, True, 0, 1, 4), [Branch(1, 1, 2, 0)], impossible_callback, impossible_callback
        )
        self.assertEqual(result, (1, 1, 1, 1))
        result = evaluate(
            State(8, False, -1, 2, 4), [Branch(1, 0, 3, 0)], lambda s: 0.3, impossible_callback
        )
        self.assertAlmostEqual(result[0], 0.7)

    def test_home_bats_first_visit_walkoff(self):
        s = State(9, True, 0, 1, 4, home_bats_first=True)
        self.assertEqual(advance(s, Branch(1, 1, 2, 0)), (None, 0.0, True))
        self.assertEqual(
            evaluate(s, [Branch(1, 1, 2, 0)], impossible_callback, impossible_callback)[0], 1.0
        )

    def test_home_bats_first_skip_unneeded_last_half(self):
        s = State(9, False, -1, 2, 0, home_bats_first=True)
        self.assertEqual(advance(s, Branch(1, 0, 3, 0)), (None, 0.0, True))

    def test_large_margin_and_unbounded_inning(self):
        self.assertEqual(
            advance(State(19, False, -20, 1, 3), Branch(1, 3, 1, 0))[0], State(19, False, -23, 1, 0)
        )

    def test_seven_inning_and_extra_runner(self):
        s = State(7, True, 0, 2, 0, 7, True)
        self.assertEqual(advance(s, Branch(1, 0, 3, 0))[0], State(8, False, 0, 0, 2, 7, True))
        self.assertEqual(
            advance(State(7, False, 0, 2, 0, 7, True), Branch(1, 0, 3, 0))[0],
            State(7, True, 0, 0, 0, 7, True),
        )

    def test_safe_third_strike_and_midturn_end(self):
        self.assertEqual(
            advance(State(5, True, 0, 0, 0), Branch(1, 0, 0, 1, outcome="K_SAFE"))[0].bases, 1
        )
        self.assertTrue(advance(State(5, True, 0, 2, 1), Branch(1, 0, 3, 0, False))[2])
        with self.assertRaisesRegex(ValueError, "count-level"):
            advance(State(5, True, 0, 0, 1), Branch(1, 0, 0, 2, False))

    def test_force_third_out_disallows_scoring(self):
        s = State(7, True, 0, 2, 4)
        with self.assertRaisesRegex(ValueError, "force"):
            advance(s, Branch(1, 1, 3, 0, third_out_force=True))
        self.assertTrue(advance(s, Branch(1, 0, 3, 0, third_out_force=True))[2])

    def test_conservation_and_probability_failures(self):
        s = State(4, True, 0, 1, 0)
        for b in [Branch(1, 1, 2, 0), Branch(1, 0, 0, 1), Branch(1, 0, 3, 1)]:
            with self.assertRaises(ValueError):
                advance(s, b)
        for branches in [[], [Branch(0.4, 0, 2, 0)], [Branch(float("nan"), 0, 2, 0)]]:
            with self.assertRaises(ValueError):
                evaluate(s, branches, lambda s: 0.5, lambda s: (0.5, 0.3))
        with self.assertRaises(ValueError):
            choose(None, 0.6, True)


class FullHorizon(unittest.TestCase):
    def test_zero_run_walk_and_out_have_different_values(self):
        s = State(5, True, 0, 0, 0)
        home = lambda nxt: 0.6 if nxt.bases else 0.45
        remaining = lambda nxt: RunDistribution.from_mapping({0: 0.5, 1: 0.3, 2: 0.2})
        walk = evaluate_details(s, [Branch(1, 0, 0, 1)], home, remaining)
        out = evaluate_details(s, [Branch(1, 0, 1, 0)], home, remaining)
        self.assertAlmostEqual(walk.q_batting - out.q_batting, 0.15)

    def test_exact_one_and_expected_runs_use_joint_destination(self):
        s = State(7, True, 0, 1, 4)
        branches = [Branch(0.4, 0, 2, 4), Branch(0.35, 1, 1, 1), Branch(0.25, 2, 1, 0)]
        remaining = lambda s: RunDistribution.from_mapping({0: 0.5, 1: 0.3, 2: 0.2})
        r = evaluate_details(s, branches, lambda s: 0.52, remaining)
        self.assertAlmostEqual(r.p_one_turn, 0.35)
        self.assertAlmostEqual(r.p_one_half, 0.4 * 0.3 + 0.35 * 0.5)
        self.assertAlmostEqual(r.p_at_least_one_half, 0.8)
        self.assertAlmostEqual(r.half_run_distribution.expected_runs, 0.35 + 0.5 + 0.7)
        self.assertEqual(r.turn_run_distribution.probabilities, (0.4, 0.35, 0.25))

    def test_sac_and_single_differ_even_with_same_run_total(self):
        s = State(8, True, 0, 1, 4)
        home = lambda nxt: 0.82 if nxt.bases else 0.72
        remaining = lambda nxt: RunDistribution.point()
        sac = branch_metrics(s, Branch(1, 1, 2, 0), home, remaining)
        single = branch_metrics(s, Branch(1, 1, 1, 1), home, remaining)
        self.assertAlmostEqual(single.batting_win_probability - sac.batting_win_probability, 0.1)

    def test_tail_mean_not_bucket_midpoint(self):
        pmf = RunDistribution((0.8, 0.16, 0.032), 0.008, 3, 0.026)
        self.assertAlmostEqual(pmf.expected_runs, 0.25)
        self.assertAlmostEqual(pmf.shifted(2).expected_runs, 2.25)
        with self.assertRaises(ValueError):
            pmf.probability(3)
        mixed = mix_run_distributions([(0.5, pmf), (0.5, RunDistribution.point(4))])
        self.assertAlmostEqual(mixed.expected_runs, 2.125)
        self.assertAlmostEqual(mixed.tail_probability, 0.504)

    def test_absorbing_emission_distribution_and_walkoff_censoring(self):
        half = HalfInningContinuation(strikeout_homer, max_runs=2)
        pmf = half.distribution(State(7, False, 0, 2, 0))
        for actual, expected in zip(pmf.probabilities, (0.8, 0.16, 0.032)):
            self.assertAlmostEqual(actual, expected)
        self.assertAlmostEqual(pmf.tail_probability, 0.008)
        self.assertAlmostEqual(pmf.expected_runs, 0.25)
        walkoff = half.distribution(State(9, True, 0, 2, 0))
        self.assertAlmostEqual(walkoff.probability(0), 0.8)
        self.assertAlmostEqual(walkoff.probability(1), 0.2)
        self.assertAlmostEqual(walkoff.expected_runs, 0.2)

    def test_nonabsorbing_chain_is_not_given_a_cutoff(self):
        def endless(s):
            return [Branch(1, s.bases.bit_count() + 1, s.outs, 0)]

        with self.assertRaises(ValueError):
            HalfInningContinuation(endless).distribution(State(1, False, 0, 0, 0))
        with self.assertRaises(ValueError):
            stationary_extra_value(0, 1)

    def test_stationary_extra_solution_and_probability_bounds(self):
        r = stationary_extra_value(0.3, 0.4)
        self.assertAlmostEqual(r.probability, 0.5)
        bounded = stationary_extra_value(0.3, 0.4, 0.01)
        self.assertAlmostEqual(bounded.lower, 0.5)
        self.assertGreater(bounded.upper, bounded.lower)
        half = HalfInningContinuation(strikeout_homer, max_runs=25)
        model = LeagueWinContinuation(half)
        self.assertAlmostEqual(model(State(13, False, 0, 0, 0, auto=False)), 0.5, places=8)
        self.assertAlmostEqual(model(State(9, True, 0, 2, 0, auto=False)), 0.6, places=8)

    def test_all_default_policy_and_signed_frozen_evaluation(self):
        self.assertEqual(choose(0.5, 0.51, False), ("HOA", 0, 0))
        self.assertEqual(choose(0.5, 0.502, True, threshold=0.003), ("HOA", 0, 0))
        self.assertEqual(choose(0.5, 0.503, True, threshold=0.003), ("HOA", 0, 0))
        self.assertEqual(choose(0.5, 0.49, True), ("HOA", 0, 0))
        selected = choose(0.5, 0.52, True)[0]
        evaluated = (0.48 if selected == "WCA" else 0.5) - 0.5
        self.assertLess(evaluated, 0)


if __name__ == "__main__":
    unittest.main()
