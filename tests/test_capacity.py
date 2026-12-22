import unittest
import numpy as np
import pandas as pd

from sabr_strategy.capacity import (
    CapacityConfig,
    FrozenPlan,
    ResponseSupport,
    ScenarioDraws,
    aggregate_decisions,
    assess_capacity,
    effective_sample_size,
    evaluate_frozen_plan,
    threshold_curve,
)


def fixture_pitches(direction=True):
    rows = []
    for window, month in enumerate(["2024-04", "2024-08", "2025-05"]):
        for game in range(12):
            gid = 1000 + window * 100 + game
            for strikes in [0, 2]:
                for pitch in range(6):
                    delta = -1 if strikes == 2 and direction else 0
                    rows.append(
                        {
                            "game_type": "R",
                            "batter": 1,
                            "game_date": f"{month}-{game + 1:02}",
                            "game_pk": gid,
                            "at_bat_number": strikes * 6 + pitch + 1,
                            "pitch_number": 1,
                            "description": "hit_into_play",
                            "balls": 0,
                            "strikes": strikes,
                            "pitch_type": "FF",
                            "plate_x": 0.0,
                            "plate_z": 2.5,
                            "sz_top": 3.5,
                            "sz_bot": 1.5,
                            "stand": "R",
                            "p_throws": "R",
                            "release_speed": 95.0,
                            "pfx_x": 0.0,
                            "pfx_z": 0.0,
                            "bat_speed": 75.0 + 2 * delta + game * 0.01,
                            "swing_length": 7.0 + 0.2 * delta + game * 0.001,
                            "attack_angle": 15.0 + 3 * delta + game * 0.01,
                        }
                    )
    return pd.DataFrame(rows)


class CapacityTests(unittest.TestCase):
    def test_direction_and_replication_do_not_identify_response(self):
        result = assess_capacity(
            fixture_pitches(), 1, config=CapacityConfig(bootstrap_replicates=50)
        )
        self.assertTrue(result.development_mechanics_supported)
        self.assertTrue(result.development_direction_repeatable)
        self.assertTrue(result.validation_direction_confirmed)
        self.assertFalse(result.execution_supported)
        self.assertFalse(result.outcome_response_identified)
        self.assertAlmostEqual(
            result.development.contrasts["bat_speed"].two_strike_minus_early, -2.0
        )
        self.assertIn("unidentified_outcome_response", result.reason_codes)

    def test_missingness_and_absent_context_abstain(self):
        data = fixture_pitches()
        data.loc[data.strikes == 2, "bat_speed"] = np.nan
        result = assess_capacity(data, 1, config=CapacityConfig(bootstrap_replicates=50))
        self.assertFalse(result.development_mechanics_supported)
        self.assertIn("tracking_missingness_too_large", result.development.reason_codes)
        self.assertEqual(result.development.tracking_missing_fraction_two_strike, 1.0)
        result = assess_capacity(data.drop(columns="plate_x"), 1)
        self.assertFalse(result.development_mechanics_supported)
        self.assertIn("missing_context_fields", result.development.reason_codes[0])

    def test_confirmation_cannot_change_development_support(self):
        data = fixture_pitches()
        result = assess_capacity(data, 1, config=CapacityConfig(bootstrap_replicates=50))
        future = data.game_date >= "2025"
        data.loc[future, ["bat_speed", "swing_length", "attack_angle"]] = 0.0
        changed = assess_capacity(data, 1, config=CapacityConfig(bootstrap_replicates=50))
        self.assertEqual(result.development, changed.development)
        self.assertEqual(
            result.development_mechanics_supported, changed.development_mechanics_supported
        )
        self.assertFalse(changed.validation_direction_confirmed)

    def test_null_pattern_is_not_an_adjuster(self):
        result = assess_capacity(
            fixture_pitches(False), 1, config=CapacityConfig(bootstrap_replicates=50)
        )
        self.assertFalse(result.development_mechanics_supported)
        self.assertFalse(result.execution_supported)
        self.assertAlmostEqual(effective_sample_size([1.0, 1.0, 1.0]), 3.0)

    def test_pitch_mix_standardization_removes_a_spurious_direction(self):
        data = fixture_pitches(False)
        within = (data.at_bat_number - 1) % 6
        fast = ((data.strikes == 0) & (within < 4)) | ((data.strikes == 2) & (within < 2))
        data["release_speed"] = np.where(fast, 95.0, 90.0)
        for metric, scale in [("bat_speed", 0.5), ("swing_length", 0.05), ("attack_angle", 1.0)]:
            data[metric] = data[metric] + scale * data.release_speed
        raw = data.groupby("strikes").bat_speed.mean()
        self.assertLess(raw.loc[2] - raw.loc[0], 0)
        result = assess_capacity(data, 1, config=CapacityConfig(bootstrap_replicates=50))
        self.assertAlmostEqual(
            result.development.contrasts["bat_speed"].two_strike_minus_early, 0.0, places=10
        )
        self.assertFalse(result.development_mechanics_supported)

    def setUp(self):
        self.plan = FrozenPlan(
            "opportunity", 1, "v1", "short_contact", "2024-12-31", "2025-01-01", minimum_draws=50
        )
        self.ids = tuple(map(str, range(100)))
        self.positive = ScenarioDraws(
            "paired",
            self.ids,
            tuple(np.linspace(0.01, 0.02, 100)),
            uncertainty_kind="paired_full_pipeline_bootstrap",
        )
        self.support = ResponseSupport(
            True, True, True, True, True, True, False, "measured_action_response"
        )

    def test_supported_frozen_action_keeps_negative_evaluation(self):
        row = evaluate_frozen_plan(
            self.plan, [self.positive], self.support, signed_evaluation_gain=-0.02
        )
        self.assertEqual(row["operational_action"], "short_contact")
        self.assertEqual(row["chosen_evaluation_gain"], -0.02)
        self.assertLess(aggregate_decisions([row])["chosen_signed_evaluation_wp_sum"], 0.0)

    def test_all_hoa_and_null_response_are_valid(self):
        row = evaluate_frozen_plan(self.plan, [self.positive], ResponseSupport())
        self.assertEqual(row["operational_action"], "HOA")
        self.assertEqual(row["selected_net_gain"], 0.0)
        self.assertEqual(row["chosen_evaluation_gain"], 0.0)
        self.assertEqual(row["classification"], "INSUFFICIENT_EVIDENCE")
        self.assertEqual(aggregate_decisions([row])["n_selected_starts"], 0)
        null_plausible = ResponseSupport(True, True, True, True, True, True, True)
        row = evaluate_frozen_plan(self.plan, [self.positive], null_plausible)
        self.assertEqual(row["operational_action"], "HOA")
        self.assertIn("no_execution", [s["scenario"] for s in row["scenario_summaries"]])

    def test_positive_negative_neutral_injected_effects(self):
        negative = ScenarioDraws(
            "negative",
            self.ids,
            tuple(np.linspace(-0.02, -0.01, 100)),
            uncertainty_kind="paired_full_pipeline_bootstrap",
        )
        neutral = ScenarioDraws(
            "null",
            self.ids,
            tuple(np.linspace(-0.01, 0.01, 100)),
            uncertainty_kind="paired_full_pipeline_bootstrap",
        )
        self.assertEqual(
            evaluate_frozen_plan(self.plan, [negative], self.support)["classification"],
            "HOA_FAVORED",
        )
        self.assertEqual(
            evaluate_frozen_plan(self.plan, [neutral], self.support)["operational_action"], "HOA"
        )
        self.assertEqual(
            evaluate_frozen_plan(self.plan, [self.positive], self.support)["classification"],
            "SUPPORTED_WCA",
        )
        self.assertTrue(
            all(
                r["operational_action"] == "HOA"
                for r in threshold_curve(self.plan, [neutral], self.support)
            )
        )

    def test_threshold_equality_does_not_select(self):
        from dataclasses import replace

        plan = replace(self.plan, practical_threshold=0.003)
        scenario = ScenarioDraws(
            "equal",
            self.ids,
            tuple(0.003 for _ in self.ids),
            uncertainty_kind="paired_full_pipeline_bootstrap",
        )
        self.assertEqual(
            evaluate_frozen_plan(plan, [scenario], self.support)["operational_action"], "HOA"
        )

    def test_pairing_and_freeze_failures(self):
        with self.assertRaises(ValueError):
            FrozenPlan("x", 1, "v", "WCA", "2025-01-02", "2025-01-01")
        with self.assertRaises(ValueError):
            ScenarioDraws.paired("x", self.ids, [0.4], [0.5])
        with self.assertRaises(ValueError):
            evaluate_frozen_plan(
                self.plan, [self.positive, ScenarioDraws("bad", ("other",), (0.01,))], self.support
            )


if __name__ == "__main__":
    unittest.main()
