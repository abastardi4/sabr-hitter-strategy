"""Saved-data regressions for prices, support, scores and whole-turn evidence."""

from pathlib import Path
import unittest
import json
from types import SimpleNamespace
from dataclasses import replace
import joblib
import numpy as np
import pandas as pd
from sabr_strategy.historical import interval
from sabr_strategy.bootstrap import evaluate_queries
from sabr_strategy.responses import response_specs
from sabr_strategy.pitches import whole_turn_pitch_evidence
from sabr_strategy.case_study import validate_saved

ROOT = Path(__file__).resolve().parents[1]


class CaseRegressions(unittest.TestCase):
    def test_all_saved_frontier_intersections(self):
        f = pd.read_csv(ROOT / "results/case/state_frontiers.csv")
        low, high, yes = interval(
            *(
                f[c].to_numpy()
                for c in [
                    "wp_per_k",
                    "wp_per_hr_lost",
                    "one_per_k",
                    "one_per_hr_lost",
                    "neutral_per_k",
                    "neutral_per_hr_lost",
                ]
            )
        )
        np.testing.assert_allclose(low, f.joint_lower, atol=1e-12)
        np.testing.assert_allclose(high, f.joint_upper, atol=1e-12)
        np.testing.assert_array_equal(yes, f.open_window)
        self.assertEqual(validate_saved(ROOT)["historical_starts"], 1547527)
        # Explicit negative/zero slope boundaries do not invent positive hurdles.
        low, high, yes = interval(
            np.array([-1.0, 0.0, 0.0]),
            np.array([2.0, 1.0, -1.0]),
            np.ones(3),
            np.zeros(3),
            np.ones(3),
            -np.ones(3) * 3,
        )
        self.assertEqual(yes.tolist(), [True, True, False])
        self.assertEqual(high[0], 2.0)

    def test_actual_contrasts_and_absolute_levels_remain_distinct(self):
        current = pd.read_parquet(ROOT / "results/observed_opportunities_2025.parquet")
        actual = current[current.scenario.eq("declared_response")].set_index("turn_id")
        reference = pd.read_csv(ROOT / "results/case/delta_ledger_2025.csv").set_index("turn_id")
        np.testing.assert_allclose(
            actual.loc[reference.index, "signed_conditional_gain_wp"],
            reference.declared_wp,
            atol=1e-10,
            rtol=0,
        )
        missing = actual[~actual.baseline_supported]
        self.assertEqual(len(missing), 702)
        self.assertTrue(missing.baseline_wp.isna().all())
        self.assertTrue(missing.candidate_wp.isna().all())
        self.assertTrue(missing.contrast_supported.all())
        self.assertTrue(missing.changed_unknown_mass.eq(0).all())
        state = pd.read_csv(ROOT / "results/state_summary.csv")
        self.assertEqual(state.eligible_starts.sum(), 17204)
        d = pd.read_parquet(ROOT / "results/decisions_2025.parquet")
        eligible = d[d.eligible_start]
        self.assertEqual(
            len(eligible.groupby(["inning", "bottom", "outs", "bases", "score_diff"])), 3629
        )
        self.assertTrue(d.operational_action.eq("HOA").all())
        self.assertTrue(d.selected_net_gain_wp.eq(0).all())

    def test_vectorized_full_saved_values_costs_and_donor_exhaustion(self):
        b = joblib.load(ROOT / "results/model.joblib")
        q = pd.read_parquet(ROOT / "results/queries.parquet")
        a = pd.read_parquet(ROOT / "results/action_values.parquet").set_index(
            ["query_id", "scenario"]
        )
        # Lock identical class probabilities to isolate scoring from numerical refit differences.
        branches = pd.read_parquet(ROOT / "results/branch_values.parquet")
        branches["class_id"] = branches.outcome + "|" + branches.contact_type
        probs = (
            branches.groupby(["query_id", "class_id"])
            .p.sum()
            .unstack(fill_value=0)
            .reindex(index=q.query_id, columns=b.hoa.outcomes, fill_value=0.0)
        )
        frozen = SimpleNamespace(
            transitions=b.transitions,
            win=b.win,
            hoa=SimpleNamespace(
                predict_proba=lambda t: probs.loc[t.query_id].reset_index(drop=True)
            ),
        )
        result = evaluate_queries(frozen, q)
        self.assertFalse(result.failures)
        for identity, value in result.items():
            query, scenario = identity.split("::")
            self.assertAlmostEqual(
                value.net_gain, a.loc[(query, scenario), "net_wp_gain"], places=10
            )
        charged = response_specs({"explicit_execution_cost_wp": 0.003})
        costs = evaluate_queries(frozen, q, responses=charged)
        for identity, value in costs.items():
            self.assertAlmostEqual(value.net_gain, result[identity].net_gain - 0.003, places=12)
        before = sum(
            v.net_gain > 0.003 for k, v in result.items() if k.endswith("::declared_response")
        )
        after = sum(
            v.net_gain > 0.003 for k, v in costs.items() if k.endswith("::declared_response")
        )
        self.assertEqual(before, 144)
        self.assertEqual(after, 0)
        test = q.iloc[:2]
        base = probs.loc[test.query_id].copy()
        hr = base.columns.str.startswith("home_run|")
        k = base.columns.str.startswith("strikeout|")
        mass = base.iloc[1, hr].sum()
        base.iloc[1, hr] *= 0.0049 / mass
        base.iloc[1, k] *= 1 + (mass - 0.0049) / base.iloc[1, k].sum()
        frozen.hoa.predict_proba = lambda t: base.loc[t.query_id].reset_index(drop=True)
        batch = evaluate_queries(frozen, test)
        self.assertEqual(len(batch), 7)
        self.assertEqual(len(batch.failures), 3)
        self.assertIn(test.iloc[0].query_id + "::declared_response", batch)
        self.assertIn(test.iloc[1].query_id + "::partial_execution", batch)
        renamed = [replace(charged[2], name="custom_response", k_drop=0.01, hr_loss=0.002)]
        self.assertEqual(len(evaluate_queries(frozen, test, responses=renamed)), 2)

    def test_full_and_fast_share_nondefault_response_and_attempt_cost(self):
        from sabr_strategy.engine import Branch
        from sabr_strategy.frontiers import BranchMetric, RunMass, evaluate_action
        from sabr_strategy.pipeline import scenario_directions
        from sabr_strategy.responses import ResponseSpec

        bundle = joblib.load(ROOT / "results/model.joblib")
        query = pd.read_parquet(ROOT / "results/queries.parquet").iloc[:1]
        frame = pd.read_parquet(ROOT / "results/branch_values.parquet")
        frame = frame[frame.query_id.eq(query.iloc[0].query_id)].reset_index(drop=True)
        branches = []
        metrics = {}
        for i, r in frame.iterrows():
            branches.append(
                Branch(
                    float(r.p),
                    int(r.runs),
                    int(r.outs_after),
                    int(r.bases_after),
                    completes_pa=bool(r.completes_pa),
                    outcome=r.outcome,
                    contact_type=r.contact_type,
                    third_out_force=bool(r.third_out_force),
                    batter_out_before_first=bool(r.batter_out_before_first),
                    last_play_runs=int(r.last_play_runs),
                    prior_components=tuple(tuple(x) for x in json.loads(r.prior_components_json)),
                )
            )
            law = json.loads(r.half_run_pmf_json)
            half = RunMass(
                dict(enumerate(law["probabilities"])),
                law["tail_probability"],
                law["tail_min_runs"],
                law["tail_first_moment"],
            )
            metrics[str(i)] = BranchMetric(
                float(r.branch_batting_wp),
                int(r.runs),
                half,
                float(r.neutral_run_value),
                int(r.last_play_runs),
            )
        p, directions = scenario_directions(branches)
        classes = (
            frame.assign(key=frame.outcome + "|" + frame.contact_type)
            .groupby("key")
            .p.sum()
            .reindex(bundle.hoa.outcomes, fill_value=0.0)
        )
        frozen = SimpleNamespace(
            transitions=bundle.transitions,
            win=bundle.win,
            hoa=SimpleNamespace(predict_proba=lambda t: pd.DataFrame([classes.to_dict()])),
        )
        specs = [
            ResponseSpec(
                "asymmetric", 0.01, 0.002, 0.003, k_recipient="K_to_weak", explicit_cost_wp=0.001
            ),
            ResponseSpec("attempt", 0, 0, explicit_cost_wp=0.003),
        ]
        fast = evaluate_queries(frozen, query, responses=specs)
        for spec in specs:
            full = evaluate_action(
                p, spec.candidate(p, directions), metrics, explicit_cost_wp=spec.explicit_cost_wp
            )
            self.assertAlmostEqual(
                full.net_wp_gain,
                fast[query.iloc[0].query_id + "::" + spec.name].net_gain,
                places=10,
            )

    def test_all_linked_walks_and_original_input_hashes(self):
        t = pd.read_parquet(ROOT / "data/processed/cohort_turns.parquet")
        p = pd.concat(
            [pd.read_parquet(ROOT / f"data/processed/pitches_{y}.parquet") for y in [2024, 2025]],
            ignore_index=True,
        )
        e = whole_turn_pitch_evidence(t, p)
        w = e[t.iw.eq(1).to_numpy()]
        self.assertEqual(len(w), 154)
        self.assertEqual(
            w.whole_turn_pitch_evidence.value_counts().to_dict(),
            {"administrative_only": 124, "tracked_pitch": 30},
        )
        from sabr_strategy.data import sha256_file

        hashes = json.loads((ROOT / "results/fit_inputs.json").read_text())["started_from_hashes"]
        from sabr_strategy.evaluation.reference import verify_fit_inputs

        verified = verify_fit_inputs(ROOT)
        for name, sha in hashes.items():
            self.assertEqual(sha256_file(ROOT / verified[name]), sha)


if __name__ == "__main__":
    unittest.main()
