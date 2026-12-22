import unittest
import numpy as np
import pandas as pd

from sabr_strategy.engine import State, advance
from sabr_strategy.models import (
    ConditionalHOAModel,
    JointTransitionModel,
    MonotoneWinModel,
    PitcherHistory,
    UnsupportedTransition,
    fit_count_prior,
    predecision_frame,
    temporal_split_check,
    we_features,
    monotonicity_diagnostics,
    PreparedJointTransitionData,
    PreparedWinData,
    ModelBundle,
    prepare_frozen_refitter,
    _legal_target,
)


def sample(year=2023, n=400, seed=2):
    rng = np.random.default_rng(seed)
    d = rng.integers(-4, 5, n)
    outcome = rng.choice(["strikeout", "walk", "home_run"], n, p=[0.55, 0.30, 0.15])
    rows = []
    for i in range(n):
        outs = i % 3
        primary = outcome[i]
        rows.append(
            dict(
                game_id=f"{year}G{i // 5:04}",
                turn_id=f"{year}:{i}",
                game_date=pd.Timestamp(year, 1, 1) + pd.Timedelta(days=i // 5),
                inning=1 + i % 8,
                bottom=bool(i % 2),
                score_diff=int(d[i]),
                outs=outs,
                bases=0,
                scheduled=9,
                automatic_runner=year >= 2020,
                home_bats_first=False,
                home_win=int(rng.random() < 1 / (1 + np.exp(-0.5 * d[i]))),
                batter_id=f"B{i % 8}",
                pitcher_id=f"P{i % 10}",
                bats="B" if i % 3 == 0 else "R",
                throws="L" if i % 2 else "R",
                primary_outcome=primary,
                contact_type="fly_ball" if primary == "home_run" else "unknown",
                runs=int(primary == "home_run"),
                outs_after=outs + int(primary == "strikeout"),
                bases_after=int(primary == "walk"),
                completes_pa=True,
                accepted=True,
                eligible_start=True,
                third_out_force=False,
                batter_out_before_first=False,
            )
        )
    return pd.DataFrame(rows)


class ProbabilityModels(unittest.TestCase):
    def test_uncaught_third_strike_mask_uses_turn_not_terminal_pitch_state(self):
        # First can be vacated by a steal within the modeled turn.
        self.assertTrue(_legal_target("strikeout_safe", 1, 5))

    def test_frozen_legal_catalog_is_a_prior_not_observed_counts(self):
        model = JointTransitionModel()
        model.exact = {}
        model.pooled = {}
        model.games = {}
        model.support_catalog = {
            (2, 4, "fielders_choice"): ((0, 3, 0, True, False, False, 0, "[]"),)
        }
        branches, support = model.conditional_branches(
            State(9, True, 0, 2, 4), "fielders_choice|bunt_ground", with_support=True
        )
        self.assertEqual(support["n_parent"], 0)
        self.assertEqual(support["n_exact"], 0)
        self.assertIn("fixed_uniform_prior", support["prior_source"])
        self.assertEqual(branches[0].outcome, "fielders_choice")

    def test_tree_game_bootstrap_matches_expanded_observations(self):
        frame = sample(n=2400)
        reference = MonotoneWinModel("tree", max_iter=3, n_threads=1).fit(frame)
        weights = {game: i % 3 for i, game in enumerate(frame.game_id.unique())}
        prepared = PreparedWinData(frame, reference).refit(weights, n_threads=1)
        expanded = frame.iloc[
            np.repeat(np.arange(len(frame)), frame.game_id.map(weights).to_numpy())
        ].copy()
        direct = MonotoneWinModel("tree", max_iter=3, n_threads=1).fit(expanded)
        np.testing.assert_allclose(
            prepared.predict_home(frame), direct.predict_home(frame), rtol=0, atol=1e-12
        )

    def test_count_likelihood_uses_counts_and_positive_simplex(self):
        counts = np.array([[18, 2, 0], [8, 10, 2], [4, 5, 11], [10, 8, 2]])
        result = fit_count_prior(counts)
        self.assertTrue((result["alpha"] > 0).all())
        self.assertGreater(result["strength"], 0)
        with self.assertRaises(ValueError):
            fit_count_prior(np.array([[1, 0], [2, 0]]))

    def test_future_fields_are_not_predictors(self):
        frame = sample()
        altered = frame.copy()
        altered["home_score_after"] = 400
        altered["days_until_next_game"] = -4
        altered["primary_outcome"] = "home_run"
        altered["home_win"] = 1 - altered.home_win
        np.testing.assert_array_equal(we_features(frame), we_features(altered))
        self.assertNotIn("home_score_after", predecision_frame(altered))

    def test_opponent_history_excludes_own_game_and_future_dates(self):
        frame = sample(n=40)
        first = PitcherHistory().fit_transform(frame)
        altered = frame.copy()
        later = altered.game_date > altered.game_date.min()
        altered.loc[later, "primary_outcome"] = "home_run"
        second = PitcherHistory().fit_transform(altered)
        np.testing.assert_array_equal(first[~later], second[~later])
        all_same_day = sample(n=10)
        all_same_day["game_date"] = pd.Timestamp("2023-01-01")
        quality = PitcherHistory().fit_transform(all_same_day)
        np.testing.assert_allclose(quality, 0.076)
        suspended = sample(n=3)
        suspended["pitcher_id"] = "ONE"
        suspended["game_date"] = pd.to_datetime(["2023-04-01", "2023-04-02", "2023-04-03"])
        suspended["completion_date"] = pd.to_datetime(["2023-09-01", "2023-04-02", "2023-04-03"])
        suspended["primary_outcome"] = ["home_run", "strikeout", "walk"]
        q = PitcherHistory().fit_transform(suspended)
        self.assertAlmostEqual(q[1], 0.076)
        self.assertAlmostEqual(q[2], (200 * 0.076 + 1) / 201)

    def test_simplex_platoon_and_future_outcome_invariance(self):
        train = sample()
        model = ConditionalHOAModel().fit(train)
        future = sample(2024, n=40)
        p = model.predict_proba(future)
        self.assertTrue((p.to_numpy() >= 0).all())
        np.testing.assert_allclose(p.sum(axis=1), 1)
        changed = future.copy()
        changed["primary_outcome"] = "home_run"
        changed["contact_type"] = "popup"
        np.testing.assert_allclose(model.predict_proba(changed), p)
        self.assertTrue(any(len(key) == 5 for key in model.context_counts))

    def test_joint_destinations_are_complete_and_legal(self):
        train = sample()
        model = JointTransitionModel().fit(train)
        state = State(6, False, 0, 1, 0)
        probability = {"strikeout|unknown": 0.5, "walk|unknown": 0.3, "home_run|fly_ball": 0.2}
        branches = model.predict_branches(state, probability)
        self.assertAlmostEqual(sum(b.p for b in branches), 1)
        for branch in branches:
            advance(state, branch)
        self.assertNotEqual(
            model.conditional_branches(state, "walk")[0].bases_after,
            model.conditional_branches(state, "strikeout")[0].bases_after,
        )
        with self.assertRaises(UnsupportedTransition):
            model.conditional_branches(state, "single|line_drive")

    def test_logistic_is_score_monotone_and_overrides_terminal(self):
        frame = sample(n=1000)
        m = MonotoneWinModel().fit(frame)
        self.assertEqual(monotonicity_diagnostics(m)["score_reversals"], 0)
        self.assertEqual(m.predict_state(State(9, True, 1, 1, 0)), 1)
        terminal = frame.head(1).copy()
        terminal[["inning", "bottom", "score_diff", "outs", "bases"]] = [9, False, 2, 3, 0]
        self.assertEqual(m.predict_home(terminal)[0], 1)
        margins = pd.concat([frame.head(1)] * 3, ignore_index=True)
        margins["score_diff"] = [-30, 0, 30]
        p = m.predict_home(margins)
        self.assertLess(p[0], p[1])
        self.assertLess(p[1], p[2])

    def test_temporal_and_game_overlap_fail_closed(self):
        a, b, c = sample(2023), sample(2024), sample(2025)
        self.assertEqual(temporal_split_check(a, b, c)["test"]["start"], "2025-01-01T00:00:00")
        b.loc[0, "game_id"] = a.game_id.iloc[0]
        with self.assertRaises(ValueError):
            temporal_split_check(a, b, c)
        with self.assertRaises(ValueError):
            temporal_split_check(a, c, b)

    def test_prepared_refits_match_expanded_game_resamples(self):
        frame = sample(n=400)
        games = list(frame.game_id.unique())
        weights = {g: (0 if i % 3 == 0 else 2 if i % 3 == 1 else 1) for i, g in enumerate(games)}
        expanded = pd.concat(
            [frame.loc[frame.game_id.eq(g)] for g in games for _ in range(weights[g])],
            ignore_index=True,
        )
        joint = PreparedJointTransitionData(frame).refit(weights)
        ordinary = JointTransitionModel().fit(expanded)
        self.assertEqual(joint.exact, ordinary.exact)
        self.assertEqual(joint.pooled, ordinary.pooled)
        self.assertEqual(joint.games, ordinary.games)
        reference = MonotoneWinModel().fit(frame)
        prepared_win = PreparedWinData(frame, reference).refit(weights)
        expanded_win = MonotoneWinModel().fit(expanded)
        np.testing.assert_allclose(
            prepared_win.predict_home(frame), expanded_win.predict_home(frame), atol=2e-7
        )
        bundle = ModelBundle(
            reference, ConditionalHOAModel().fit(frame), JointTransitionModel().fit(frame), {}
        )
        prepared = prepare_frozen_refitter(bundle, frame)
        result = prepared.refit(weights, draw_index=9)
        self.assertEqual(result.hoa.outcomes, bundle.hoa.outcomes)
        self.assertEqual(result.validation["draw_index"], 9)
        self.assertEqual(result.transitions.exact, joint.exact)
        self.assertEqual(result.win.family, bundle.win.family)

    def test_frozen_rare_category_can_receive_zero_game_weight(self):
        counts = np.array([[20, 2, 0], [10, 12, 0], [4, 15, 0]])
        prior = fit_count_prior(counts, allow_empty_categories=True)
        self.assertEqual(prior["empty_weighted_categories"], 1)
        self.assertGreater(prior["alpha"][-1], 0)
        frame = sample(n=100)
        frame["primary_outcome"] = np.where(np.arange(len(frame)) % 2, "strikeout", "walk")
        frame["contact_type"] = "unknown"
        frame.loc[0, ["primary_outcome", "contact_type"]] = ["home_run", "fly_ball"]
        weights = {str(g): float(g != frame.game_id.iloc[0]) for g in frame.game_id.unique()}
        fitted = ConditionalHOAModel().fit(frame, weights)
        self.assertIn("home_run|fly_ball", fitted.outcomes)
        self.assertEqual(fitted.prior_fit["empty_weighted_categories"], 1)


if __name__ == "__main__":
    unittest.main()
