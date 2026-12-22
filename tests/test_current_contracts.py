"""Decision boundaries and partial-support contracts for the case pipeline."""

import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
import pandas as pd
from sabr_strategy.responses import ResponseSpec, response_specs
from sabr_strategy.contrasts import supported_contrast
from sabr_strategy.bootstrap import evaluate_queries, cancel_worker_futures
from sabr_strategy.decisions import decision_ledger, strict_tradeoff
from sabr_strategy.capacity import ResponseSupport, ScenarioDraws
from sabr_strategy.engine import Branch
from sabr_strategy.models import UnsupportedTransition
from sabr_strategy.pitches import whole_turn_pitch_evidence
from sabr_strategy.uncertainty import BootstrapConfig, _interval


class CurrentContracts(unittest.TestCase):
    def test_partial_support_cancels_only_exact_shared_unchanged_law(self):
        p = {"k": 0.3, "c": 0.5, "unknown": 0.2}
        q = {"k": 0.28, "c": 0.52, "unknown": 0.2}
        v = {"k": 0.2, "c": 0.5}
        r = supported_contrast(
            p, q, v, v, shared_law_keys=p, unchanged_by_design=["unknown"], value_bounds=(0, 1)
        )
        self.assertTrue(r.contrast_supported)
        self.assertFalse(r.baseline_supported)
        self.assertIsNone(r.baseline_value)
        self.assertAlmostEqual(r.net_gain, 0.006)
        changed = {**q, "c": 0.51, "unknown": 0.21}
        r = supported_contrast(
            p,
            changed,
            v,
            v,
            shared_law_keys=p,
            unchanged_by_design=["unknown"],
            value_bounds=(0, 1),
        )
        self.assertFalse(r.contrast_supported)
        self.assertAlmostEqual(r.upper - r.lower, 0.01)
        r = supported_contrast(p, q, v, v, unchanged_by_design=["unknown"], value_bounds=(0, 1))
        self.assertFalse(r.contrast_supported)
        self.assertAlmostEqual(r.upper - r.lower, 0.4)
        r = supported_contrast(p, q, v, v, unchanged_by_design=["unknown"], unit="runs")
        self.assertIsNone(r.lower)
        tiny = {**q, "unknown": 0.2 + 1e-14, "c": 0.52 - 1e-14}
        self.assertFalse(
            supported_contrast(
                p, tiny, v, v, shared_law_keys=p, unchanged_by_design=["unknown"]
            ).contrast_supported
        )

    def test_local_infeasibility_costs_names_and_missing_laws(self):
        cols = [
            "strikeout|unknown",
            "home_run|fly_ball",
            "out|ground_ball",
            "strikeout_safe|unknown",
        ]
        frame = pd.DataFrame(
            [
                dict(
                    query_id=f"q{i}",
                    inning=3,
                    bottom=0,
                    score_diff=0,
                    outs=1,
                    bases=4,
                    scheduled=9,
                    automatic_runner=False,
                    home_bats_first=False,
                    game_date="2025-01-01",
                )
                for i in range(2)
            ]
        )
        q = pd.DataFrame([[0.3, 0.1, 0.5, 0.1], [0.3951, 0.0049, 0.5, 0.1]], columns=cols)

        def law(state, key, with_support=False):
            if key.startswith("strikeout_safe"):
                raise UnsupportedTransition("fixture unknown")
            b = Branch(
                1.0,
                2 if key.startswith("home_run") else 0,
                1 if key.startswith("home_run") else 2,
                0 if key.startswith("home_run") else 4,
                outcome=key.split("|")[0],
                contact_type=key.split("|")[1],
            )
            return ((b,), {"prior_source": "observed"})

        bundle = SimpleNamespace(
            hoa=SimpleNamespace(predict_proba=lambda t: q.iloc[: len(t)]),
            transitions=SimpleNamespace(conditional_branches=law),
            win=SimpleNamespace(predict_home=lambda t: np.full(len(t), 0.6)),
        )
        result = evaluate_queries(bundle, frame)
        self.assertEqual(len(result.estimates), 7)  # q1 no-delivery and half-dose remain feasible
        self.assertEqual(len(result.failures), 3)
        self.assertTrue(result.estimates["q0::declared_response"].contrast_supported)
        self.assertFalse(result.estimates["q0::declared_response"].baseline_supported)
        self.assertEqual(len(result), 0)
        custom = [
            ResponseSpec("attempt_only", 0, 0, explicit_cost_wp=0.003),
            ResponseSpec("different_name", 0.01, 0.002, explicit_cost_wp=0.001),
        ]
        r = evaluate_queries(bundle, frame, responses=custom)
        self.assertAlmostEqual(r.estimates["q0::attempt_only"].net_gain, -0.003)
        self.assertIn("q1::different_name", r.estimates)
        self.assertEqual(r.estimates["q0::attempt_only"].gross_gain, 0.0)

    def test_worker_cleanup_preserves_original_exception_without_new_api(self):
        original = RuntimeError("fit failed")
        for executor in [
            SimpleNamespace(),
            SimpleNamespace(terminate_workers=Mock(side_effect=ValueError("cleanup failed"))),
        ]:
            try:
                try:
                    raise original
                except BaseException:
                    cancel_worker_futures(executor, [Mock(cancel=Mock(side_effect=ValueError()))])
                    raise
            except BaseException as exc:
                self.assertIs(exc, original)

    def test_decision_path_positive_negative_null_and_missing_overlap(self):
        starts = pd.DataFrame(
            [
                dict(
                    turn_id="a",
                    batter_mlbam=1,
                    eligible_start=True,
                    year=2025,
                    signed_evaluation_gain=-0.02,
                )
            ]
        )
        support = ResponseSupport(True, True, True, True, True, True, False)
        draws = {
            "a": [
                ScenarioDraws(
                    "assigned",
                    (tuple(range(200))),
                    tuple([0.02] * 200),
                    0.0,
                    "paired_full_pipeline_bootstrap",
                )
            ]
        }
        r = decision_ledger(starts, evidence={"a": support}, draws=draws).iloc[0]
        self.assertNotEqual(r.operational_action, "HOA")
        self.assertEqual(r.chosen_evaluation_gain_wp, -0.02)
        for values in [[-0.02] * 200, [0.0] * 200]:
            bad = {"a": [replace(draws["a"][0], gross_wp_gains=tuple(values))]}
            self.assertEqual(
                decision_ledger(starts, evidence={"a": support}, draws=bad)
                .iloc[0]
                .operational_action,
                "HOA",
            )
        self.assertEqual(
            decision_ledger(
                starts, evidence={"a": replace(support, common_support=False)}, draws=draws
            )
            .iloc[0]
            .operational_action,
            "HOA",
        )
        self.assertFalse(strict_tradeoff(0.01, -0.01, -0.02, 0.003))
        self.assertFalse(strict_tradeoff(0.01, 0.01, 0.02, 0.003))
        self.assertTrue(strict_tradeoff(0.01, 0.01, -0.02, 0.003))

    def test_whole_turn_metadata_missing_and_earlier_pitches(self):
        turns = pd.DataFrame({"turn_id": ["a", "b", "c"], "iw": [1, 1, 1]})
        pitch = pd.DataFrame(
            [
                dict(
                    turn_id=tid,
                    game_pk=1,
                    at_bat_number=i,
                    pitch_number=n,
                    reference_game_accepted=True,
                    game_type="R",
                    description=label,
                    pitch_type=kind,
                    release_speed=speed,
                )
                for tid, i, n, label, kind, speed in [
                    ("a", 1, 1, "foul", "FF", 95.0),
                    ("a", 1, 2, "automatic_ball", None, None),
                    ("b", 2, 1, "automatic_ball", None, None),
                ]
            ]
        )
        r = whole_turn_pitch_evidence(turns, pitch)
        self.assertEqual(
            r.whole_turn_pitch_evidence.tolist(),
            ["tracked_pitch", "administrative_only", "unresolved"],
        )
        self.assertEqual(r.administrative_only_ibb.iloc[:2].tolist(), [False, True])
        self.assertTrue(pd.isna(r.administrative_only_ibb.iloc[2]))

    def test_boundary_precision_unrounded(self):
        values = np.linspace(0.002, 0.04, 200)
        result = _interval(values, BootstrapConfig())
        self.assertTrue(result["decision_boundary_unresolved"])
        self.assertTrue(result["additional_draws_needed"])
        self.assertEqual(
            response_specs({"explicit_execution_cost_wp": 0.003})[0].explicit_cost_wp, 0.003
        )


if __name__ == "__main__":
    unittest.main()
