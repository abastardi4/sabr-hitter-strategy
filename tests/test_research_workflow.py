import importlib
from pathlib import Path
import re
import shutil
import subprocess
import unittest
import numpy as np
import pandas as pd
from sabr_strategy.evaluation.practice import assign, analyze
from sabr_strategy.policy.actions import Action
from sabr_strategy.valuation.prices import evaluate_dose

ROOT = Path(__file__).resolve().parents[1]


class ResearchWorkflow(unittest.TestCase):
    def test_weighted_distribution_diagnostic_handles_ties(self):
        from sabr_strategy.mechanics.estimate import weighted_distribution_gap

        frame = pd.DataFrame({"A": [0, 0, 1, 1], "x": [1.0, 2.0, 1.0, 2.0]})
        self.assertEqual(weighted_distribution_gap(frame, np.ones(4), "x"), 0.0)
        frame["x"] = [1.0, 1.0, 2.0, 2.0]
        self.assertEqual(weighted_distribution_gap(frame, np.ones(4), "x"), 1.0)

    def test_remaining_half_prices_reconcile_with_full_branch_evaluation(self):
        import joblib
        from sabr_strategy.valuation.prices import price_queries

        model = joblib.load(ROOT / "results/model.joblib")
        queries = pd.read_parquet(ROOT / "results/queries.parquet").iloc[:2].copy()
        prices = price_queries(model, queries)
        values = evaluate_dose(prices, Action("reference", 0.02, 0.005)).set_index("query_id")
        old = (
            pd.read_parquet(ROOT / "results/action_values.parquet")
            .query("scenario=='declared_response'")
            .set_index("query_id")
            .loc[queries.query_id]
        )
        np.testing.assert_allclose(
            values.loc[queries.query_id, "half_p1_change"],
            old.candidate_half_p1 - old.baseline_half_p1,
            atol=1e-11,
            rtol=0,
        )
        np.testing.assert_allclose(
            values.loc[queries.query_id, "half_mean_runs_change"],
            old.candidate_half_mean_runs - old.baseline_half_mean_runs,
            atol=1e-11,
            rtol=0,
        )

    def test_relative_doses_change_with_player_baseline(self):
        p = pd.DataFrame(
            [
                dict(
                    replacement="ordinary",
                    p_k=k,
                    p_hr=h,
                    p_bb=0.1,
                    contrast_supported=True,
                    k_benefit_wp=0.25,
                    hr_cost_wp=0.125,
                    bb_cost_wp=0.1,
                    missing_law_reason="",
                )
                for k, h in [(0.34, 0.035), (0.26, 0.065)]
            ]
        )
        out = evaluate_dose(
            p, Action("same_relative_instruction", 0.1, 0.1, unit="relative_fraction_of_donor")
        )
        np.testing.assert_allclose(out.k_drop, [0.034, 0.026])
        np.testing.assert_allclose(out.hr_loss, [0.0035, 0.0065])
        self.assertGreater(out.delivered_gain_wp.iloc[0], out.delivered_gain_wp.iloc[1])

    @unittest.skipUnless(
        shutil.which("node"), "Node is needed for cross-language explorer verification"
    )
    def test_explorer_matches_python_and_rejects_invalid_mixture(self):
        from sabr_strategy.policy.delivery import expected_gain, DeliveryMixture, adverse_boundary

        text = (ROOT / "src/sabr_strategy/visualization/explorer.html").read_text()
        kernel = text[text.index("function expectedGain") : text.index("if(typeof module")]
        script = (
            kernel
            + "console.log(JSON.stringify([expectedGain(.006,-.008,.2,.05,.0005),tipping(.006,-.008,.2,.0005,.003)]));"
        )
        import json

        actual = json.loads(subprocess.check_output(["node", "-e", script], text=True))
        self.assertAlmostEqual(
            actual[0],
            expected_gain(0.006, -0.008, DeliveryMixture(0.75, 0.2, 0.05), 0.0005),
            places=14,
        )
        self.assertAlmostEqual(
            actual[1],
            adverse_boundary(0.006, -0.008, 0.2, 0.0005, 0.003)["adverse_probability_boundary"],
            places=14,
        )
        bad = subprocess.run(
            ["node", "-e", kernel + "expectedGain(.01,-.01,.8,.4,0);"], capture_output=True
        )
        self.assertNotEqual(bad.returncode, 0)

    def test_recorded_assignment_itt_retains_noncompliance(self):
        d = pd.DataFrame(
            [
                dict(
                    pitch_id=i,
                    player=i // 40,
                    session=(i // 10) % 4,
                    count="1-1",
                    pitch_design="fastball",
                )
                for i in range(80)
            ]
        )
        d = assign(d)
        self.assertEqual(d.assigned_instruction.sum(), 40)
        d["fair_contact"] = d.assigned_instruction * 0.2 + 0.3
        result = analyze(d)
        self.assertAlmostEqual(result["itt_effect"], 0.2)
        d.loc[0, "fair_contact"] = np.nan
        self.assertEqual(analyze(d)["status"], "unresolved_missing_outcomes")

    def test_study_modules_do_not_run_on_import(self):
        import pkgutil
        import sabr_strategy.studies

        for entry in pkgutil.iter_modules(sabr_strategy.studies.__path__):
            module = importlib.import_module("sabr_strategy.studies." + entry.name)
            if entry.name != "runner":
                self.assertTrue(callable(module.main))

    def test_document_links_are_portable(self):
        for p in [ROOT / "README.md", *(ROOT / "docs").glob("*.md")]:
            text = p.read_text()
            self.assertNotIn("/Users/", text)
            for target in re.findall(r"\]\(([^)]+)\)", text):
                if "://" in target or target.startswith(("#", "mailto:")):
                    continue
                self.assertTrue(
                    (p.parent / target.split("#")[0].strip("<>")).exists(), (p.name, target)
                )


if __name__ == "__main__":
    unittest.main()
