import copy
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from sabr_strategy.uncertainty import (
    BootstrapConfig,
    PairedContrast,
    RefitScope,
    SharedGameResampler,
    frozen_model_refitter,
    game_weights_for_rows,
    run_paired_bootstrap,
)


def frames():
    full = pd.DataFrame(
        {
            "game_id": ["a", "a", "b", "b", "c", "d"],
            "game_date": pd.to_datetime(
                ["2023-06-01"] * 2 + ["2023-07-01"] * 2 + ["2024-06-01", "2024-07-01"]
            ),
            "value": [0.0, 0.0, 1.0, 1.0, 0.0, 1.0],
        }
    )
    return {"hoa": full.copy(), "win": full.copy(), "transitions": full.iloc[2:].copy()}


class SharedBootstrapTests(unittest.TestCase):
    def test_identical_game_multiplicities_across_stages_and_rows(self):
        data = frames()
        sampler = SharedGameResampler(
            data, evaluation_game_ids=["future"], evaluation_start="2025-01-01"
        )
        config = BootstrapConfig(draws=20, minimum_successful_draws=20)
        first = list(sampler.samples(config))
        second = list(sampler.samples(config))
        self.assertEqual(
            [r.multiplicity_sha256 for r in first], [r.multiplicity_sha256 for r in second]
        )
        for sample in first:
            self.assertEqual(sum(sample.game_weights[g] for g in ["a", "b"]), 2)
            self.assertEqual(sum(sample.game_weights[g] for g in ["c", "d"]), 2)
            hoa = game_weights_for_rows(data["hoa"], sample.game_weights)
            transition = game_weights_for_rows(data["transitions"], sample.game_weights)
            np.testing.assert_array_equal(hoa[2:], transition)
            self.assertEqual(hoa[0], hoa[1])
            with self.assertRaises(TypeError):
                sample.game_weights["a"] = 100

    def test_training_overlap_and_availability_fail_closed(self):
        with self.assertRaises(ValueError):
            SharedGameResampler(frames(), evaluation_game_ids=["a"])
        with self.assertRaises(ValueError):
            SharedGameResampler(frames(), evaluation_start="2024-01-01")
        changed = frames()
        changed["hoa"]["completion_date"] = pd.Timestamp("2025-01-01")
        with self.assertRaises(ValueError):
            SharedGameResampler(changed)

    def test_pairing_cancels_shared_noise_and_retains_signed_loss(self):
        data = frames()
        captured = []

        def refit(weights, index):
            captured.append(dict(weights))
            return sum(data["win"].value * game_weights_for_rows(data["win"], weights)) / 6

        def evaluate(mean, index):
            return {"frozen_loss": PairedContrast(0.3 + 0.1 * mean, 0.28 + 0.1 * mean)}

        result = run_paired_bootstrap(
            data,
            refit,
            evaluate,
            {"frozen_loss": {"action": "unchanged_fixed_plan", "k_drop": 0.02}},
            config=BootstrapConfig(draws=200, minimum_successful_draws=200),
        )
        self.assertEqual(result.status, "complete")
        self.assertEqual(len(result.records), 200)
        self.assertEqual(result.uncertainty_kind, "conditional_model_based_scenario_bootstrap")
        self.assertAlmostEqual(result.intervals["frozen_loss"]["net"]["mean"], -0.02)
        self.assertLess(result.intervals["frozen_loss"]["net"]["upper"], 0)
        self.assertEqual(
            result.intervals["frozen_loss"]["operational_increment_without_supported_response"], 0
        )
        self.assertTrue(
            result.intervals["frozen_loss"]["net"]["quantiles_stable_at_configured_tolerance"]
        )
        self.assertFalse(result.intervals["frozen_loss"]["sufficient_for_promotion"])
        self.assertLess(result.as_scenario_draws("frozen_loss").gross_wp_gains[0], 0)
        self.assertEqual(result.draw_frame().shape[0], 200)

    def test_failed_draws_are_not_replaced_or_silently_discarded(self):
        def fit(weights, index):
            if index == 3:
                raise ValueError("rare-class support failure")
            return index

        result = run_paired_bootstrap(
            frames(),
            fit,
            lambda m, i: {"a": PairedContrast(0.4, 0.5)},
            {"a": {"action": "fixed"}},
            config=BootstrapConfig(draws=10, minimum_successful_draws=10),
        )
        self.assertEqual(len(result.records), 9)
        self.assertEqual(len(result.failures), 1)
        self.assertEqual(result.failures[0]["draw_index"], 3)
        self.assertEqual(result.status, "incomplete_refits")
        self.assertEqual(result.uncertainty_kind, "incomplete_refit_bootstrap")
        self.assertIn("diagnostic_only", result.intervals["a"]["interval_status"])
        self.assertFalse(result.intervals["a"]["sufficient_for_promotion"])

    def test_scenario_keys_and_costs_cannot_change_inside_draws(self):
        def evaluate(m, i):
            return {"a": PairedContrast(0.4, 0.5, 0.001 if i % 2 else 0.0)}

        result = run_paired_bootstrap(
            frames(),
            lambda w, i: i,
            evaluate,
            {"a": {}},
            config=BootstrapConfig(draws=8, minimum_successful_draws=8),
        )
        self.assertTrue(result.failures)
        missing = run_paired_bootstrap(
            frames(),
            lambda w, i: i,
            lambda m, i: {},
            {"a": {}},
            config=BootstrapConfig(draws=8, minimum_successful_draws=8),
        )
        self.assertEqual(len(missing.records), 0)
        self.assertEqual(missing.intervals, {})

    def test_uncertainty_kind_does_not_invent_identification(self):
        self.assertEqual(
            RefitScope().uncertainty_kind, "conditional_model_based_scenario_bootstrap"
        )
        partial = RefitScope(refitted_components=("win_model",))
        self.assertEqual(partial.uncertainty_kind, "conditional_partial_refit_bootstrap")
        identified = RefitScope(
            action_intent_observed=True,
            outcome_response_identified=True,
            null_response_plausible=False,
        )
        self.assertEqual(identified.uncertainty_kind, "paired_full_pipeline_bootstrap")
        with self.assertRaises(ValueError):
            RefitScope(null_response_plausible=False)

    def test_true_positive_and_null_are_not_optimized(self):
        scope = RefitScope(
            action_intent_observed=True,
            outcome_response_identified=True,
            null_response_plausible=False,
        )
        result = run_paired_bootstrap(
            frames(),
            lambda w, i: i,
            lambda m, i: {"positive": PairedContrast(0.4, 0.45), "null": PairedContrast(0.4, 0.4)},
            {"positive": {"k_drop": 0.02}, "null": {"k_drop": 0}},
            scope=scope,
            config=BootstrapConfig(draws=200, minimum_successful_draws=200),
        )
        self.assertGreater(result.intervals["positive"]["net"]["lower"], 0)
        self.assertTrue(result.intervals["positive"]["sufficient_for_promotion"])
        self.assertEqual(result.intervals["null"]["net"]["mean"], 0)
        self.assertFalse(result.intervals["null"]["sufficient_for_promotion"])
        self.assertEqual(result.frozen_scenarios["positive"]["k_drop"], 0.02)

    def test_prepared_refitter_preserves_selected_specification(self):
        from sabr_strategy import models

        bundle = SimpleNamespace(
            win=SimpleNamespace(family="logistic", l2=1.0, max_iter=180, n_threads=2),
            hoa=SimpleNamespace(
                pooling_strength=100.0,
                contextual=True,
                history_years=3,
                outcomes=("strikeout|unknown", "walk|unknown"),
            ),
            transitions=SimpleNamespace(prior_strength=20.0),
        )

        class Prepared:
            def refit(self, weights, draw_index=None):
                self.index = draw_index
                return copy.deepcopy(bundle)

        prepared = Prepared()
        with patch.object(models, "prepare_frozen_refitter", return_value=prepared, create=True):
            callback = frozen_model_refitter(bundle, frames()["hoa"])
            result = callback({"a": 1}, 4)
            self.assertEqual(result.win.family, "logistic")
            self.assertEqual(prepared.index, 4)

        class Changed(Prepared):
            def refit(self, weights, draw_index=None):
                result = super().refit(weights, draw_index)
                result.win.family = "tree"
                return result

        with patch.object(models, "prepare_frozen_refitter", return_value=Changed(), create=True):
            with self.assertRaises(ValueError):
                frozen_model_refitter(bundle, frames()["hoa"])(dict(a=1), 0)


if __name__ == "__main__":
    unittest.main()
