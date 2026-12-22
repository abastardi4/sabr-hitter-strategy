"""Regression tests for decision reconstruction, nonzero costs, stress integrity, and local renders."""

from pathlib import Path
import re
import shutil
import tempfile
import unittest

import joblib
import pandas as pd
from sabr_strategy.config import load_config
from sabr_strategy.data import sha256_file
from sabr_strategy.evaluation.release import verify_decision_tables
from sabr_strategy.policy.delivery import DeliveryMixture, expected_net_gain
from sabr_strategy.policy.pipeline import EPS, run_joint_stress
from sabr_strategy.visualization.report import render

ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "strategy-v7"
RUN_DIR = ROOT / "results" / RUN_ID


class ReleaseVerificationTests(unittest.TestCase):
    def test_verify_decision_tables_catches_tampered_dose_sign_and_missing_mixture(self):
        with tempfile.TemporaryDirectory() as tmp:
            copy_dir = Path(tmp)
            for name in [
                "recommendations.parquet",
                "conditional_policy.parquet",
                "strict_sacrifice_policy.parquet",
                "candidate_responses.parquet",
                "objective_comparison.csv",
                "threshold_sensitivity.csv",
                "joint_stress_endpoints.csv",
                "joint_stress_tests.csv",
                "joint_stress_summary.csv",
                "continuous_stress.csv",
                "continuous_cost_sensitivity.csv",
                "case_decision_matrix.parquet",
                "case_decision_matrix.csv",
                "player_decision_summary.csv",
                "player_adjustability.csv",
                "state_decision_map.csv",
                "full_distributions_examples.csv",
                "neutral_reference_comparison.csv",
                "neutral_endpoints.csv",
                "case_candidate_joint_stress.csv",
                "case_candidate_joint_stress_summary.csv",
                "policy_summary.json",
            ]:
                shutil.copy2(RUN_DIR / name, copy_dir / name)
            verify_decision_tables(ROOT, copy_dir)

            # 1. Tamper with a qualifying dose_id.
            strict = pd.read_parquet(copy_dir / "strict_sacrifice_policy.parquet")
            qual_idx = strict.index[
                strict.strict_sacrifice_status.eq("qualifying_strict_sacrifice")
            ][0]
            bad_dose = strict.copy()
            bad_dose.loc[qual_idx, "dose_id"] = "tampered_dose"
            bad_dose.to_parquet(copy_dir / "strict_sacrifice_policy.parquet", index=False)
            with self.assertRaises(AssertionError):
                verify_decision_tables(ROOT, copy_dir)

            # 2. Flip neutral-change sign on a qualifying row.
            bad_sign = strict.copy()
            bad_sign.loc[qual_idx, "conditional_neutral_change"] = abs(
                float(bad_sign.loc[qual_idx, "conditional_neutral_change"])
            )
            bad_sign.to_parquet(copy_dir / "strict_sacrifice_policy.parquet", index=False)
            with self.assertRaises(AssertionError):
                verify_decision_tables(ROOT, copy_dir)

            # 3. Drop one mixture from strict_sacrifice_policy.
            dropped = strict[strict.assumption_set_id.ne("null_100")]
            dropped.to_parquet(copy_dir / "strict_sacrifice_policy.parquet", index=False)
            with self.assertRaises(AssertionError):
                verify_decision_tables(ROOT, copy_dir)

    def test_nonzero_attempt_cost_and_stress_consistency(self):
        settings, _, mixtures = load_config(ROOT)
        bundle = joblib.load(ROOT / "results/model.joblib")
        actual = pd.read_parquet(
            RUN_DIR / "candidate_responses.parquet",
            filters=[("population", "==", "actual"), ("replacement", "in", ["ground", "ordinary"])],
        )
        fixed = pd.read_parquet(RUN_DIR / "recommendations.parquet")
        evidence = pd.read_csv(RUN_DIR / "pathway_support.csv")
        full_mix = DeliveryMixture(1.0, 0.0, 0.0, "test")

        # Zero-cost baseline counts pinned to release.
        zero_fixed = expected_net_gain(
            fixed.delivered_gain_wp, fixed.adverse_gain_wp, full_mix, 0.0
        )
        self.assertEqual(int((zero_fixed > settings["threshold_wp"] + EPS).sum()), 30)

        # Nonzero attempt cost (0.001 WP): 3 fixed full-delivery passes and 2 grid stress survivors.
        cost_001 = expected_net_gain(
            fixed.delivered_gain_wp, fixed.adverse_gain_wp, full_mix, 0.001
        )
        self.assertEqual(int((cost_001 > settings["threshold_wp"] + EPS).sum()), 3)
        settings_cost = {**settings, "attempt_cost_wp": 0.001}
        res_cost = run_joint_stress(bundle, actual, fixed, evidence, settings_cost, mixtures)
        self.assertEqual(res_cost["both_75_starts"], 2)
        self.assertFalse(
            any(c.endswith(("_x", "_y")) for c in res_cost["endpoints"].columns),
            list(res_cost["endpoints"].columns),
        )

        # Changing delivery mixtures propagates dynamically without hardcoded mixture names.
        subset_mixtures = [
            ("delivered_100", DeliveryMixture(1.0, 0.0, 0.0, "test")),
            ("delivered_80_null_20", DeliveryMixture(0.8, 0.2, 0.0, "test")),
        ]
        res_custom = run_joint_stress(
            bundle, actual, fixed, evidence, settings_cost, subset_mixtures
        )
        self.assertEqual(
            res_custom["summary"]["mixture"].tolist(),
            ["delivered_100", "delivered_80_null_20", "full_and_both_75_same_dose"],
        )

    def test_joint_stress_rejects_single_replacement_and_handles_zero_qualifiers(self):
        settings, _, mixtures = load_config(ROOT)
        evidence = pd.read_csv(RUN_DIR / "pathway_support.csv")
        fixed = pd.read_parquet(RUN_DIR / "recommendations.parquet").iloc[:2].copy()
        rep_id = int(
            evidence.loc[
                evidence.action_id.eq("shorten_flatten_plane") & evidence.half_window_replication,
                "batter_mlbam",
            ].iloc[0]
        )
        fixed["batter_mlbam"] = rep_id
        # Construct an incomplete single-replacement ("ground" only) row that clears every threshold.
        single = pd.DataFrame(
            [
                {
                    "query_id": fixed.query_id.iloc[0],
                    "action_id": "shorten_flatten_plane",
                    "dose_id": "k0.04_hr0.01_bb0",
                    "replacement": "ground",
                    "k_drop": 0.04,
                    "hr_loss": 0.01,
                    "delivered_gain_wp": 0.05,
                    "adverse_gain_wp": -0.001,
                    "half_p1_change": 0.05,
                    "half_p1_hr_cost": 0.0,
                    "neutral_change": -0.01,
                    "neutral_hr_cost": 0.0,
                    "contrast_supported": True,
                    "dose_feasible": True,
                }
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            res = run_joint_stress(None, single, fixed, evidence, settings, mixtures, out=out)
            self.assertEqual(res["full_joint_starts"], 0)
            self.assertEqual(res["both_75_starts"], 0)
            # Zero-qualifier CSVs must have valid readable headers.
            self.assertTrue((out / "joint_stress_endpoints.csv").is_file())
            self.assertTrue(len(pd.read_csv(out / "joint_stress_endpoints.csv").columns) > 0)
            self.assertTrue(len(pd.read_csv(out / "joint_stress_tests.csv").columns) > 0)
            summary = pd.read_csv(out / "joint_stress_summary.csv")
            self.assertEqual(int(summary.joint_starts_any_dose.sum()), 0)

    def test_continuous_stress_matches_published_bounds_and_costs(self):
        cont = pd.read_csv(RUN_DIR / "continuous_stress.csv")
        costs = pd.read_csv(RUN_DIR / "continuous_cost_sensitivity.csv")
        self.assertEqual(len(cont), 6)
        self.assertEqual(int(cont.full_value.sum()), 4)
        self.assertEqual(int(cont.grid_4_1.sum()), 4)
        self.assertEqual(costs.fixed_full_delivery_wp_passes.tolist(), [30, 7, 3])
        self.assertEqual(costs.grid_4_1_survivors.tolist(), [4, 4, 2])
        self.assertEqual(costs.continuous_survivors.tolist(), [6, 5, 5])
        self.assertEqual(costs.continuous_full_value_survivors.tolist(), [4, 4, 4])

    def test_render_keeps_published_reports_untouched(self):
        published = {
            p.relative_to(ROOT).as_posix(): sha256_file(p)
            for p in sorted((ROOT / "reports").rglob("*"))
            if p.is_file()
        }
        target_dir = ROOT / "work" / "reports" / RUN_ID
        if target_dir.exists():
            shutil.rmtree(target_dir)
        try:
            info = render(ROOT, RUN_ID)
            self.assertEqual(info["report"], f"work/reports/{RUN_ID}/results.html")
            after = {
                p.relative_to(ROOT).as_posix(): sha256_file(p)
                for p in sorted((ROOT / "reports").rglob("*"))
                if p.is_file()
            }
            self.assertEqual(published, after)
            index_html = (target_dir / "index.html").read_text()
            for link in re.findall(r'(?:href|src)="([^"]+)"', index_html):
                if "://" in link:
                    continue
                self.assertTrue((target_dir / link).exists(), link)
        finally:
            if target_dir.exists():
                shutil.rmtree(target_dir)


if __name__ == "__main__":
    unittest.main()
