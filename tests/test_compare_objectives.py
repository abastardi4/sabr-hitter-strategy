"""Regression tests for separating a win-only maximum from a strict sacrifice."""

import unittest
import pandas as pd
from scripts.compare_objectives import best, strict_rows


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.rows = pd.DataFrame(
            dict(
                query_id=["a", "a", "b", "c", "d", "e", "f", "g", "g"],
                action_id=["z", "y", "x", "x", "x", "x", "x", "b", "a"],
                dose_id=["1"] * 9,
                gain_wp=[0.008, 0.004, 0.003, 0.004, 0.005, 0.006, 0.003 + 1e-17, 0.005, 0.005],
                delta_p1=[0.001, 0.001, 0.001, 0, 0.001, 0.001, 0.001, 0.001, 0.001],
                delta_neutral=[
                    0.002,
                    -0.002,
                    -0.002,
                    -0.002,
                    -0.002,
                    -0.002,
                    -0.002,
                    -0.002,
                    -0.002,
                ],
                contrast_supported=[True] * 4 + [False] + [True] * 4,
                dose_feasible=[True] * 5 + [False] + [True] * 3,
            )
        )

    def test_filter_before_maximum(self):
        r = self.rows
        self.assertEqual(best(r, r.gain_wp.gt(0.003)).iloc[0].action_id, "z")
        self.assertEqual(best(r, strict_rows(r, 0.003)).iloc[0].action_id, "y")

    def test_boundaries_missing_and_unsupported(self):
        r = self.rows
        self.assertEqual(list(r.index[strict_rows(r, 0.003)]), [1, 7, 8])
        r.loc[1, "delta_p1"] = float("nan")
        r.loc[7, "delta_neutral"] = 0
        r.loc[8, "delta_neutral"] = -1e-16
        self.assertTrue(best(r, strict_rows(r, 0.003)).empty)

    def test_ties_deterministic(self):
        for r in [self.rows, self.rows.iloc[::-1]]:
            self.assertEqual(best(r, strict_rows(r, 0.003)).action_id.tolist(), ["y", "a"])

    def test_near_ties_within_epsilon_break_deterministically(self):
        r = pd.DataFrame(
            dict(
                query_id=["q", "q"],
                action_id=["z", "a"],
                dose_id=["1", "1"],
                gain_wp=[0.005 + 1e-16, 0.005],
                delta_p1=[0.001, 0.001],
                delta_neutral=[-0.002, -0.002],
                contrast_supported=[True, True],
                dose_feasible=[True, True],
            )
        )
        for frame in [r, r.iloc[::-1]]:
            self.assertEqual(best(frame, strict_rows(frame, 0.003)).action_id.tolist(), ["a"])
