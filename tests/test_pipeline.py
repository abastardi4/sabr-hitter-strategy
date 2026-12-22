import unittest
from dataclasses import replace

from sabr_strategy.engine import State, Branch
from sabr_strategy.pipeline import representative_queries, scenario_directions
from sabr_strategy.frontiers import perturb_distribution


class PipelineContract(unittest.TestCase):
    def test_queries_are_fixed_full_state_cross_product(self):
        frame = representative_queries({"A": 1, "B": 2})
        self.assertEqual(len(frame), 28)
        self.assertFalse(frame.query_id.duplicated().any())
        self.assertEqual(set(frame.game_date), {"2025-01-01"})
        self.assertEqual(frame.groupby("batter_mlbam").size().to_dict(), {1: 14, 2: 14})

    def test_response_is_joint_zero_sum_without_residual_repair(self):
        branches = (
            Branch(0.3, 0, 2, 4, outcome="strikeout"),
            Branch(0.1, 2, 1, 0, outcome="home_run"),
            Branch(0.1, 0, 1, 5, outcome="walk"),
            Branch(0.3, 0, 2, 4, outcome="out", contact_type="ground_ball"),
            Branch(0.2, 1, 1, 1, outcome="single", contact_type="line_drive"),
        )
        p, d = scenario_directions(branches)
        self.assertAlmostEqual(sum(d["K_to_contact"].values()), 0)
        q = perturb_distribution(
            p,
            other_delta={k: 0.02 * d["K_to_contact"][k] + 0.005 * d["HR_to_contact"][k] for k in p},
        )
        self.assertAlmostEqual(q["0"], 0.28)
        self.assertAlmostEqual(q["1"], 0.095)
        self.assertAlmostEqual(q["2"], 0.1)
        self.assertAlmostEqual(sum(q.values()), 1)


if __name__ == "__main__":
    unittest.main()
