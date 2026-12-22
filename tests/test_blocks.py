"""Block randomization boundary and index-safety tests for practice trials."""

import unittest
import pandas as pd
from sabr_strategy.evaluation.practice import assign, analyze


def schedule(size):
    return pd.DataFrame(
        dict(
            player=1,
            session=[1] * size + [2] * size,
            count="1-1",
            pitch_design="flat",
            pitch_id=range(2 * size),
        ),
        index=[0] * (2 * size),
    )


class PracticeTests(unittest.TestCase):
    def test_odd(self):
        self.assertEqual(
            {assign(schedule(3), i).assigned_instruction.iloc[:3].sum() for i in range(32)},
            {1, 2},
        )

    def test_duplicate_index(self):
        d = assign(schedule(4))
        self.assertEqual(d.groupby("session").assigned_instruction.sum().tolist(), [2, 2])
        d["fair_contact"] = d.assigned_instruction
        self.assertEqual(analyze(d)["itt_effect"], 1)
        d.loc[d.session.eq(1), "assigned_instruction"] = 1
        with self.assertRaises(ValueError):
            analyze(d)

    def test_singleton(self):
        with self.assertRaises(ValueError):
            assign(schedule(1))
