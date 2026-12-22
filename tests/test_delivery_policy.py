import unittest
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import pandas as pd
from sabr_strategy.policy.delivery import (
    DeliveryMixture,
    expected_gain,
    adverse_boundary,
    conditional_decision,
)
from sabr_strategy.policy.actions import Action
from sabr_strategy.policy.counts import absorb
from sabr_strategy.valuation.prices import ratio_price, evaluate_dose
from sabr_strategy.mechanics.estimate import features, contrast, matched_weights


class DeliveryPolicy(unittest.TestCase):
    def test_mixture_cost_and_tipping_boundary(self):
        self.assertAlmostEqual(
            expected_gain(0.006, -0.008, DeliveryMixture(0.8, 0.2, 0), 0.0005), 0.0043
        )
        b = adverse_boundary(0.006, -0.008, 0.2, 0.0005, 0.003)
        self.assertAlmostEqual(b["adverse_probability_boundary"], 0.09285714285714286)
        self.assertEqual(b["boundary_status"], "clears_below_boundary")
        pa = b["adverse_probability_boundary"]
        self.assertAlmostEqual(
            expected_gain(0.006, -0.008, DeliveryMixture(0.8 - pa, 0.2, pa), 0.0005), 0.003
        )
        self.assertEqual(adverse_boundary(0, 0, 0, 0, 0)["boundary_status"], "never_clears")
        self.assertEqual(
            adverse_boundary(0.01, -0.001, 1, 0, 0.003)["boundary_status"], "never_clears"
        )
        self.assertEqual(
            adverse_boundary(0.01, 0.02, 0, 0, 0.003)["boundary_status"], "always_clears"
        )

    def test_validation_and_unknown_delivery(self):
        rejected = conditional_decision(-0.02, -0.01, mixture=DeliveryMixture(1, 0, 0))
        self.assertEqual(rejected["conditional_net_gain_wp"], -0.02)
        self.assertEqual(rejected["selected_conditional_gain_wp"], 0.0)
        for vals in [(0.8, 0.3, 0), (np.nan, 0, 1), (-0.1, 0.1, 1)]:
            with self.assertRaises(ValueError):
                DeliveryMixture(*vals)
        self.assertEqual(
            conditional_decision(0.02, -0.01)["conditional_gain_status"], "assumption_sensitive"
        )
        r = conditional_decision(
            0.02, -0.01, mixture=DeliveryMixture(0.8, 0.1, 0.1), threshold=0.003
        )
        self.assertEqual(r["conditional_gain_status"], "conditional_action_favored")
        self.assertFalse(r["response_identified"])
        self.assertEqual(
            conditional_decision(
                0.02, -0.01, mixture=DeliveryMixture(0.8, 0.1, 0.1), contrast_supported=False
            )["conditional_gain_status"],
            "unsupported",
        )
        self.assertEqual(
            conditional_decision(-0.02, -0.01, mixture=DeliveryMixture(1, 0, 0))[
                "conditional_gain_status"
            ],
            "usual_approach_favored",
        )
        self.assertEqual(
            conditional_decision(0.003, 0, mixture=DeliveryMixture(1, 0, 0), threshold=0.003)[
                "conditional_gain_status"
            ],
            "usual_approach_favored",
        )

    def test_absolute_price_and_donor_feasibility(self):
        self.assertEqual(ratio_price(0.25, 0.125)["k_per_hr_break_even"], 0.5)
        self.assertIsNone(ratio_price(0, 0.125)["k_per_hr_break_even"])
        self.assertEqual(ratio_price(-0.1, 0.1)["price_status"], "negative_k_benefit")
        d = pd.DataFrame(
            [
                dict(
                    replacement="ordinary",
                    p_k=0.3,
                    p_hr=0.01,
                    p_bb=0.1,
                    contrast_supported=True,
                    k_benefit_wp=0.25,
                    hr_cost_wp=0.125,
                    bb_cost_wp=0.1,
                    missing_law_reason="",
                )
            ]
        )
        self.assertAlmostEqual(
            evaluate_dose(d, Action("a", 0.02, 0.005)).iloc[0].delivered_gain_wp, 0.004375
        )
        self.assertFalse(evaluate_dose(d, Action("a", 0.02, 0.02)).iloc[0].dose_feasible)
        with self.assertRaises(ValueError):
            Action("bad", 0.02, 0.005, unit="percent")

    def test_foul_loops_and_nonabsorbing_process(self):
        p = np.tile([0, 0, 0.2, 0.6, 0, 0.2], (12, 1))
        a = absorb(p)
        np.testing.assert_allclose(a.sum(axis=1), 1)
        self.assertAlmostEqual(a[2, 0], 0.5)
        self.assertAlmostEqual(a[2, 3], 0.5)
        with self.assertRaises(ValueError):
            absorb(np.tile([0, 0, 0, 1, 0, 0], (12, 1)))

    def test_game_cluster_contrast_shared_groups(self):
        d = pd.DataFrame(
            {"A": [0, 1, 0, 1], "game_pk": [1, 1, 2, 2], "bat_speed": [70, 68, 72, 70]}
        )
        delta, se = contrast(d, np.ones(4), "bat_speed")
        self.assertEqual(delta, -2)
        self.assertEqual(se, 0)

    def test_action_pathway_status_propagates(self):
        d = pd.DataFrame(
            [
                dict(
                    replacement="ground",
                    p_k=0.3,
                    p_hr=0.05,
                    p_bb=0.1,
                    contrast_supported=True,
                    k_benefit_wp=0.2,
                    hr_cost_wp=0.1,
                    bb_cost_wp=0.05,
                    missing_law_reason="",
                )
            ]
        )
        act = Action(
            "shorten_flatten_plane",
            0.02,
            0.005,
            replacement="ground",
            pathway_status="contact_mix_sensitivity",
        )
        out = evaluate_dose(d, act)
        self.assertEqual(out.iloc[0].pathway_status, "contact_mix_sensitivity")


if __name__ == "__main__":
    unittest.main()
