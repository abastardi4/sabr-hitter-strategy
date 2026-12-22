"""Comprehensive regression tests for strategy-v7 (repairs from 6443ba7 & 6cde6cf audits)."""

import copy
import json
from pathlib import Path
import unittest

import joblib
import numpy as np
import pandas as pd

from sabr_strategy.artifacts import verify_run
from sabr_strategy.config import load_config
from sabr_strategy.engine import Branch, State, advance, resolve_walkoff_branch
from sabr_strategy.policy.actions import Action
from sabr_strategy.policy.case_matrix import (
    OPERATIONAL_CERTIFICATION_DEFAULT,
    _classify_case_row,
)
from sabr_strategy.policy.continuous import (
    _cost_summary,
    _solve_pair,
    run_continuous_stress,
)
from sabr_strategy.policy.delivery import DeliveryMixture, expected_net_gain
from sabr_strategy.policy.pipeline import EPS
from sabr_strategy.policy.queries import build_expanded_standardized_queries
from sabr_strategy.policy.stress import (
    add_stationary_prices,
    calibrated_hoa_wrapper,
    walk_loss_stress_table,
)
from sabr_strategy.valuation.neutral import (
    common_schedule_weights,
    evaluate_common_neutral_schedules,
    verify_historical_league_neutral_cutoffs,
)
from sabr_strategy.valuation.prices import break_even_k_drop, evaluate_dose

ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "strategy-v7"
RUN_DIR = ROOT / "results" / RUN_ID
PRIORITY_IDS = [
    "ATH202508260:087",
    "ATH202509100:079",
    "TBA202506300:068",
    "TEX202506270:087",
]


class V6RepairContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = joblib.load(ROOT / "results/model.joblib")
        cls.settings, cls.actions, cls.mixtures = load_config(ROOT)
        cls.actions_cfg = json.loads((ROOT / "configs/actions.json").read_text())
        cls.neutral = json.loads((ROOT / "results/neutral_run_values.json").read_text())["values"]
        cls.prices = pd.read_parquet(RUN_DIR / "event_prices.parquet")
        cls.evidence = pd.read_csv(RUN_DIR / "pathway_support.csv")

    def test_preserved_v6_reproducibility_fixture_intact(self):
        v6_dir = ROOT / "results/strategy-v6"
        self.assertTrue(v6_dir.is_dir())
        info = verify_run(ROOT, "strategy-v6", check_source=False)
        self.assertEqual(info["files_verified"], 41)

    def test_synthetic_lp_zero_threshold_and_infeasible_edge_cases(self):
        pair = pd.DataFrame(
            [
                dict(
                    query_id="syn1",
                    hitter_name="Synthetic",
                    population="actual",
                    replacement="ordinary",
                    baseline_value_supported=True,
                    p_k=0.30,
                    p_hr=0.05,
                    p_bb=0.10,
                    k_benefit_wp=0.25,
                    hr_cost_wp=0.20,
                    bb_cost_wp=0.0,
                    k_benefit_wp_stationary=0.20,
                    hr_cost_wp_stationary=0.25,
                    bb_cost_wp_stationary=0.0,
                    half_p1_k_benefit=0.50,
                    half_p1_hr_cost=0.10,
                    half_p1_bb_cost=0.0,
                    neutral_k_benefit=0.10,
                    neutral_hr_cost=1.00,
                    neutral_bb_cost=0.0,
                ),
                dict(
                    query_id="syn1",
                    hitter_name="Synthetic",
                    population="actual",
                    replacement="ground",
                    baseline_value_supported=True,
                    p_k=0.30,
                    p_hr=0.05,
                    p_bb=0.10,
                    k_benefit_wp=0.22,
                    hr_cost_wp=0.18,
                    bb_cost_wp=0.0,
                    k_benefit_wp_stationary=0.20,
                    hr_cost_wp_stationary=0.25,
                    bb_cost_wp_stationary=0.0,
                    half_p1_k_benefit=0.45,
                    half_p1_hr_cost=0.10,
                    half_p1_bb_cost=0.0,
                    neutral_k_benefit=0.08,
                    neutral_hr_cost=1.00,
                    neutral_bb_cost=0.0,
                ),
            ]
        )
        rec, reason = _solve_pair(
            pair,
            [("delivered_100", 1.0, 0.0)],
            kl=0.01,
            kh=0.04,
            hl=0.0025,
            hh=0.01,
            threshold=0.0,
            attempt_cost=0.0,
        )
        self.assertEqual(reason, "")
        self.assertEqual(rec["feasible_status"], "feasible")
        self.assertAlmostEqual(rec["gross_max_worst_wp"], 0.0070, places=5)
        self.assertIn("stationary_wp", rec["worst_endpoint_at_max_wp"])

        exhausted = pair.copy()
        exhausted["p_hr"] = 0.001
        rec_ex, reason_ex = _solve_pair(
            exhausted,
            [("delivered_100", 1.0, 0.0)],
            kl=0.01,
            kh=0.04,
            hl=0.0025,
            hh=0.01,
            threshold=0.0,
            attempt_cost=0.0,
        )
        self.assertIsNone(rec_ex)
        self.assertEqual(reason_ex, "donor_box_infeasible")

        rec_eq, _ = _solve_pair(
            pair,
            [("delivered_100", 1.0, 0.0)],
            kl=0.01,
            kh=0.04,
            hl=0.0025,
            hh=0.01,
            threshold=rec["gross_max_worst_wp"],
            attempt_cost=0.0,
        )
        self.assertEqual(rec_eq["feasible_status"], "below_configured_threshold")

    def test_actual_four_cases_zero_threshold_and_single_charged_cost_sweep(self):
        p4 = self.prices[self.prices.query_id.isin(PRIORITY_IDS)].copy()
        st0 = copy.deepcopy(self.settings)
        st0["threshold_wp"] = 0.0
        st0["attempt_cost_wp"] = 0.0
        ans0, _ = run_continuous_stress(
            self.bundle, p4, self.evidence, st0, self.actions_cfg, self.mixtures, cost_grid=[0.0]
        )
        self.assertEqual(len(ans0), 4)
        self.assertTrue((ans0.feasible_status == "feasible").all())

        st5 = copy.deepcopy(self.settings)
        st5["threshold_wp"] = 0.003
        st5["attempt_cost_wp"] = 0.0005
        ans5, cs5 = run_continuous_stress(
            self.bundle,
            p4,
            self.evidence,
            st5,
            self.actions_cfg,
            self.mixtures,
            cost_grid=[0.0, 0.0005, 0.001],
        )
        self.assertEqual(len(ans5), 4)
        self.assertEqual(cs5.grid_4_1_survivors.tolist(), [4, 4, 2])
        self.assertEqual(cs5.continuous_survivors.tolist(), [4, 4, 4])

        st10 = copy.deepcopy(self.settings)
        st10["threshold_wp"] = 0.003
        st10["attempt_cost_wp"] = 0.001
        _, cs10 = run_continuous_stress(
            self.bundle,
            p4,
            self.evidence,
            st10,
            self.actions_cfg,
            self.mixtures,
            cost_grid=[0.0, 0.0005, 0.001],
        )
        self.assertEqual(cs10.grid_4_1_survivors.tolist(), [4, 4, 2])

        syn = pd.DataFrame(
            [
                dict(
                    grid_4_1=True,
                    corner_donor_feasible=True,
                    corner_sign_feasible=True,
                    gross_worst_wp_at_4_1=0.0037,
                    gross_max_worst_wp=0.0037,
                    full_value=True,
                )
            ]
        )
        res = _cost_summary(syn, [0.0005], 0.003, None, EPS)
        self.assertEqual(int(res.grid_4_1_survivors.iloc[0]), 1)
        self.assertEqual(int(res.continuous_survivors.iloc[0]), 1)
        self.assertEqual(int(res.continuous_full_value_survivors.iloc[0]), 1)

        saved = pd.read_csv(RUN_DIR / "continuous_stress.csv").set_index("query_id")
        expected_corners = {
            "ATH202508260:087": 0.00470276,
            "ATH202509100:079": 0.00418040,
            "TBA202506300:068": 0.00393920,
            "TEX202506270:087": 0.00352290,
        }
        for qid, exp in expected_corners.items():
            self.assertAlmostEqual(saved.loc[qid, "gross_worst_wp_at_4_1"], exp, places=7)

    def test_neutral_classification_quantifiers_and_no_unsupported_general_improvement(self):
        base_row = {
            "contrast_supported": True,
            "donor_feasible_4pp": True,
            "adjustability_evidence_grade": "no_supported_shift_or_limited_overlap",
            "neutral_legacy_supported_4pp": True,
            "neutral_hist_supported_4pp": True,
            "strict_neg_neutral_legacy_4pp": False,
            "strict_neg_neutral_hist_4pp": True,
            "strict_neg_neutral_hist_2pp": True,
            "passes_strict_all12_4pp": False,
            "passes_strict_all12_2pp": False,
            "passes_strict_zero_all12_4pp": False,
            "worst_net_wp_4pp": 0.004,
            "best_net_wp_4pp": 0.006,
            "min_p1_4pp": 0.01,
            "min_neutral_legacy_4pp": -0.002,
            "max_neutral_legacy_4pp": 0.001,
            "min_neutral_hist_4pp": -0.005,
            "max_neutral_hist_4pp": -0.002,
        }
        # 1. Mixed legacy neutral [-0.002, +0.001] must NOT be general_offensive_improvement_hypothesis.
        dec, _, reason = _classify_case_row(base_row, 0.003)
        self.assertEqual(dec, "neutral_reference_or_contact_sensitive")
        self.assertIn("mixed_legacy_neutral_sign", reason)

        # 2. Nonnegative min neutral in BOTH legacy and common-hist qualifies as general improvement.
        gen_row = {
            **base_row,
            "strict_neg_neutral_hist_4pp": False,
            "min_neutral_legacy_4pp": 0.0005,
            "max_neutral_legacy_4pp": 0.002,
            "min_neutral_hist_4pp": 0.0002,
            "max_neutral_hist_4pp": 0.001,
        }
        dec_g, _, _ = _classify_case_row(gen_row, 0.003)
        self.assertEqual(dec_g, "general_offensive_improvement_hypothesis")

        # 3. Missing neutral support cannot be claimed as general improvement or strict sacrifice.
        unsup_row = {**gen_row, "neutral_hist_supported_4pp": False}
        dec_u, _, reason_u = _classify_case_row(unsup_row, 0.003)
        self.assertEqual(dec_u, "neutral_reference_or_contact_sensitive")
        self.assertEqual(reason_u, "incomplete_neutral_reference_support")

        # 4. In published strategy-v7, 0 rows are misclassified as general improvement; 179 are reference-sensitive.
        matrix = pd.read_parquet(RUN_DIR / "case_decision_matrix.parquet")
        self.assertEqual(
            int(matrix.case_decision.eq("general_offensive_improvement_hypothesis").sum()), 0
        )
        self.assertEqual(
            int(matrix.case_decision.eq("neutral_reference_or_contact_sensitive").sum()), 179
        )
        self.assertEqual(int(matrix.passes_strict_all12_uniform_4pp.sum()), 52)
        reps = matrix[matrix.dev_2024_repeated_shorter_flatter]
        self.assertEqual(int(reps.passes_strict_all12_uniform_4pp.sum()), 6)

    def test_hand_specific_exposure_matches_preturn_decisions(self):
        matrix = pd.read_parquet(RUN_DIR / "case_decision_matrix.parquet").set_index("query_id")
        # Sum of hand-specific starts across all 648 matchups must equal 67 (never doubled to 134).
        self.assertEqual(int(matrix.actual_2025_comparable_starts_hand.sum()), 67)
        # Butler tied-last 2nd & 3rd LHP exposure must be 0 (his Aug 26 turn was vs RHP).
        self.assertEqual(
            int(
                matrix.loc[
                    "671732:tied_last_runner_second_third:L", "actual_2025_comparable_starts_hand"
                ]
            ),
            0,
        )
        self.assertEqual(
            int(
                matrix.loc[
                    "671732:tied_last_runner_second_third:R", "actual_2025_comparable_starts_hand"
                ]
            ),
            1,
        )
        states = pd.read_csv(RUN_DIR / "state_decision_map.csv")
        self.assertEqual(int(states.actual_2025_comparable_starts_both_hands.sum()), 67)

    def test_same_dose_joint_extended_sensitivity_reproduces_audit_counts(self):
        ext_s = pd.read_csv(RUN_DIR / "case_candidate_joint_stress_summary.csv")
        s4 = ext_s[ext_s.dose.eq("4_1")].set_index(
            ["forecast", "denominator", "weak_share", "bb_loss", "attempt_cost_wp", "population"]
        )
        # Standardized original 31 progression
        self.assertEqual(
            int(s4.loc[("frozen", "unconditional", 0.0, 0.0, 0.0, "standardized"), "strict"]), 31
        )
        self.assertEqual(
            int(s4.loc[("frozen", "unconditional", 0.25, 0.0, 0.0, "standardized"), "strict"]), 24
        )
        self.assertEqual(
            int(s4.loc[("frozen", "unconditional", 0.0, 0.005, 0.0005, "standardized"), "strict"]),
            25,
        )
        self.assertEqual(
            int(s4.loc[("frozen", "unconditional", 0.25, 0.005, 0.0005, "standardized"), "strict"]),
            22,
        )
        self.assertEqual(
            int(s4.loc[("calibrated", "unconditional", 0.0, 0.0, 0.0, "standardized"), "strict"]),
            30,
        )
        self.assertEqual(
            int(
                s4.loc[
                    ("calibrated", "conditional_nonibb", 0.0, 0.0, 0.0, "standardized"), "strict"
                ]
            ),
            27,
        )
        self.assertEqual(
            int(
                s4.loc[
                    ("calibrated", "conditional_nonibb", 0.25, 0.0, 0.0, "standardized"), "strict"
                ]
            ),
            20,
        )
        self.assertEqual(
            int(
                s4.loc[
                    ("calibrated", "conditional_nonibb", 0.0, 0.005, 0.0005, "standardized"),
                    "strict",
                ]
            ),
            21,
        )
        self.assertEqual(
            int(
                s4.loc[
                    ("calibrated", "conditional_nonibb", 0.25, 0.005, 0.0005, "standardized"),
                    "strict",
                ]
            ),
            15,
        )
        # Actual original 4 progression
        self.assertEqual(
            int(s4.loc[("frozen", "unconditional", 0.0, 0.0, 0.0, "actual"), "strict"]), 4
        )
        self.assertEqual(
            int(
                s4.loc[
                    ("calibrated", "conditional_nonibb", 0.25, 0.005, 0.0005, "actual"), "strict"
                ]
            ),
            1,
        )

        # Player-level combined-stress survivors across the 6 repeated-mechanics hitters
        players = pd.read_csv(RUN_DIR / "player_decision_summary.csv").set_index("hitter_name")
        expected_comb = {
            "Oneil Cruz": 3,
            "Lawrence Butler": 3,
            "Matt Olson": 1,
            "Adolis Garcia": 2,
            "Teoscar Hernandez": 2,
            "Ryan McMahon": 4,
        }
        for name, exp_n in expected_comb.items():
            self.assertEqual(
                int(players.loc[name, "standardized_combined_stress_survivors_4pp"]), exp_n
            )

        # Low-dose 2/0.5 calibrated non-IBB check (Cruz +0.2341 pp, Garcia +0.1591 pp)
        matrix = pd.read_parquet(RUN_DIR / "case_decision_matrix.parquet").set_index("query_id")
        self.assertAlmostEqual(
            float(
                matrix.loc[
                    "665833:tied_last_double_play_risk:R", "low_dose_2pp_cal_nonibb_min_wp_pp"
                ]
            ),
            0.2341,
            places=3,
        )
        self.assertAlmostEqual(
            float(
                matrix.loc[
                    "666969:tied_last_runner_second_third:R", "low_dose_2pp_cal_nonibb_min_wp_pp"
                ]
            ),
            0.1591,
            places=3,
        )

    def test_nonzero_bb_loss_equation_coherence_jo_adell_counterexample(self):
        # Section 6 counterexample: Jo Adell vs RHP tied-last 1st & 3rd at 4/1 ordinary full delivery.
        adell = self.prices[
            self.prices.query_id.eq("666176:tied_last_double_play_risk:R")
            & self.prices.replacement.eq("ordinary")
        ]
        ev0 = evaluate_dose(adell, Action("a0", 0.04, 0.01, "ordinary", 0.0))
        ev5 = evaluate_dose(adell, Action("a5", 0.04, 0.01, "ordinary", 0.005))
        self.assertAlmostEqual(float(ev0.delivered_gain_wp.iloc[0]) * 100.0, 0.664698, places=5)
        self.assertAlmostEqual(float(ev5.delivered_gain_wp.iloc[0]) * 100.0, 0.681994, places=5)
        # Action dose_id propagates bb_loss cleanly.
        self.assertEqual(ev5.dose_id.iloc[0], "k0.04_hr0.01_bb0.005")

    def test_zero_dose_simplex_distributions_and_walkoff_censoring(self):
        sub = self.prices[self.prices.query_id.isin(PRIORITY_IDS[:1])].copy()
        zero_ev = evaluate_dose(sub, Action("usual_zero", 0.0, 0.0, "ordinary"))
        self.assertEqual(float(zero_ev.delivered_gain_wp.iloc[0]), 0.0)
        self.assertEqual(float(zero_ev.half_p0_change.iloc[0]), 0.0)
        self.assertEqual(float(zero_ev.half_p1_change.iloc[0]), 0.0)
        self.assertEqual(float(zero_ev.half_p2plus_change.iloc[0]), 0.0)
        self.assertEqual(float(zero_ev.neutral_change.iloc[0]), 0.0)

        r = sub[sub.replacement.eq("ordinary")].iloc[0]
        ev_abs = evaluate_dose(sub, Action("abs", 0.02, 0.005, "ordinary"))
        ev_rel = evaluate_dose(
            sub,
            Action(
                "rel",
                0.02 / float(r.p_k),
                0.005 / float(r.p_hr),
                "ordinary",
                unit="relative_fraction_of_donor",
            ),
        )
        self.assertAlmostEqual(
            float(ev_abs.delivered_gain_wp.iloc[0]),
            float(ev_rel.delivered_gain_wp.iloc[0]),
            places=14,
        )

        tie_b9 = State(9, True, 0, 1, 6, 9, True, False)
        single_2r = Branch(1.0, 2, 1, 1, True, outcome="single")
        resolved_single = resolve_walkoff_branch(tie_b9, single_2r)
        self.assertEqual(resolved_single.runs, 1)
        hr_3r = Branch(1.0, 3, 1, 0, True, outcome="home_run")
        resolved_hr = resolve_walkoff_branch(tie_b9, hr_3r)
        self.assertEqual(resolved_hr.runs, 3)
        nxt, term, ended = advance(tie_b9, resolved_single)
        self.assertIsNone(nxt)
        self.assertEqual(term, 1.0)
        self.assertTrue(ended)

        cal = calibrated_hoa_wrapper(ROOT, self.bundle)
        q_sample = build_expanded_standardized_queries(ROOT).iloc[:10].copy()
        p_raw = self.bundle.hoa.predict_proba(q_sample)
        p_cal = cal.hoa.predict_proba(q_sample)
        np.testing.assert_allclose(p_cal.sum(axis=1), 1.0, rtol=0, atol=1e-12)
        self.assertTrue((p_cal.to_numpy() >= 0).all())
        self.assertTrue(((p_raw.to_numpy() == 0) == (p_cal.to_numpy() == 0)).all())

    def test_null_adverse_walk_loss_and_contact_quality_stresses(self):
        null_mix = DeliveryMixture(0.0, 1.0, 0.0, "test")
        self.assertAlmostEqual(
            float(expected_net_gain(0.005, -0.002, null_mix, attempt_cost=0.0005)),
            -0.0005,
            places=15,
        )

        p4 = self.prices[self.prices.query_id.isin(PRIORITY_IDS)].copy()
        p4_stat = add_stationary_prices(self.bundle, p4)
        wl = walk_loss_stress_table(
            p4_stat,
            doses=((0.04, 0.01),),
            bb_grid=(0.005,),
            cost_grid=(0.0005,),
            mixtures=((0.75, 0.10),),
        ).set_index("query_id")
        self.assertAlmostEqual(wl.loc["ATH202508260:087", "min_net_wp_pp"], 0.44092, places=4)
        self.assertAlmostEqual(wl.loc["ATH202509100:079", "min_net_wp_pp"], 0.36892, places=4)
        self.assertAlmostEqual(wl.loc["TBA202506300:068", "min_net_wp_pp"], 0.35651, places=4)
        self.assertAlmostEqual(wl.loc["TEX202506270:087", "min_net_wp_pp"], 0.27858, places=4)
        self.assertFalse(bool(wl.loc["TEX202506270:087", "pass_wp"]))

        cq = pd.read_csv(RUN_DIR / "contact_quality_stress.csv")
        act_cq = cq[cq.population.eq("actual")]
        thirty = pd.read_parquet(RUN_DIR / "recommendations.parquet")
        thirty_ids = set(thirty.loc[thirty.delivered_net_gain_wp > 0.003 + EPS, "query_id"])
        w25 = act_cq[act_cq.query_id.isin(thirty_ids) & act_cq.stress_family.eq("weak_share_25pct")]
        self.assertEqual(int(w25.clears_threshold.sum()), 9)
        gdp_r3 = cq[
            cq.query_id.eq("671732:tied_last_runner_third:R")
            & cq.stress_family.eq("gdp_share_10pct")
        ].iloc[0]
        self.assertEqual(gdp_r3.support_status, "gdp_structurally_unsupported")
        self.assertTrue(pd.isna(gdp_r3.net_wp_gain))

        self.assertEqual(break_even_k_drop(0.0, 0.2, 0.01)["status"], "zero_k_benefit_infeasible")
        self.assertEqual(break_even_k_drop(-0.1, 0.2, 0.01)["status"], "negative_k_benefit")

    def test_neutral_schedules_order_invariance_and_league_cutoffs(self):
        _, w_hist, w_unif = common_schedule_weights(self.bundle)
        self.assertAlmostEqual(float(w_hist.sum()), 1.0, places=14)
        self.assertAlmostEqual(float(w_unif.sum()), 1.0, places=14)
        q2 = build_expanded_standardized_queries(ROOT).iloc[:2].copy()
        fwd = evaluate_common_neutral_schedules(self.bundle, q2, replacements=("ordinary",))
        rev = evaluate_common_neutral_schedules(
            self.bundle, q2.iloc[::-1].reset_index(drop=True), replacements=("ordinary",)
        )
        pd.testing.assert_frame_equal(
            fwd.sort_values("query_id").reset_index(drop=True),
            rev.sort_values("query_id").reset_index(drop=True),
        )
        lg = verify_historical_league_neutral_cutoffs(ROOT)
        self.assertAlmostEqual(lg["historical_ordinary_k_per_hr_cutoff"], 5.472, places=3)
        self.assertAlmostEqual(lg["uniform_ordinary_k_per_hr_cutoff"], 3.769, places=3)
        self.assertEqual(lg["historical_open_windows"], 442)
        self.assertEqual(lg["uniform_open_windows"], 320)

    def test_expanded_648_roster_audit_counts_and_evidence_separation(self):
        matrix = pd.read_parquet(RUN_DIR / "case_decision_matrix.parquet")
        self.assertEqual(len(matrix), 648)
        self.assertEqual(int(matrix.passes_strict_zero_all12_4pp.sum()), 321)
        self.assertEqual(int(matrix.passes_strict_all12_4pp.sum()), 144)
        self.assertEqual(int(matrix.passes_strict_all12_2pp.sum()), 8)
        reps = matrix[matrix.dev_2024_repeated_shorter_flatter]
        self.assertEqual(int(reps.passes_strict_all12_4pp.sum()), 31)
        self.assertEqual(int(reps.passes_strict_all12_2pp.sum()), 2)
        low2 = set(reps.loc[reps.passes_strict_all12_2pp, "hitter_name"])
        self.assertEqual(low2, {"Adolis Garcia", "Oneil Cruz"})
        rec = pd.read_parquet(RUN_DIR / "recommendations.parquet")
        self.assertEqual(len(rec), 17204)
        self.assertTrue(
            matrix.operational_certification.eq(OPERATIONAL_CERTIFICATION_DEFAULT).all()
        )
        self.assertFalse(matrix.causal_response_identified.any())
        self.assertEqual(int(matrix.case_decision.eq("consider_wca_conditional").sum()), 31)
        players = pd.read_csv(RUN_DIR / "player_decision_summary.csv")
        self.assertEqual(len(players), 27)
        self.assertEqual(
            int(players.adjustability_evidence_grade.eq("repeated_dev_later_confirmed").sum()), 5
        )
        self.assertEqual(
            int(
                players.adjustability_evidence_grade.eq(
                    "repeated_dev_weak_later_confirmation"
                ).sum()
            ),
            1,
        )

    def test_infeasible_extended_stress_stays_null_and_nonibb_feasible(self):
        ext = pd.read_csv(RUN_DIR / "case_candidate_joint_stress.csv")
        infeas = ext[~ext.feasible]
        self.assertEqual(len(infeas), 8)
        self.assertTrue(infeas[["min_wp", "min_p1", "max_nu"]].isna().all().all())
        self.assertFalse(infeas.strict.any())
        self.assertFalse(infeas.strict_zero.any())
        ibb = pd.read_csv(RUN_DIR / "ibb_and_calibration_sensitivity.csv")
        self.assertEqual(int(ibb.calibrated_nonibb_scaled_wp.isna().sum()), 0)
        matrix = pd.read_parquet(RUN_DIR / "case_decision_matrix.parquet")
        self.assertEqual(int(matrix.calibrated_nonibb_scaled_wp_2pp.isna().sum()), 0)
        self.assertEqual(
            int(
                matrix.combined_stress_scope.eq(
                    "not_evaluated_outside_baseline_conditional_candidates"
                ).sum()
            ),
            617,
        )

    def test_nonzero_bb_loss_and_attempt_cost_end_to_end(self):
        import tempfile
        from sabr_strategy.policy.case_matrix import build_case_decision_outputs

        st2 = copy.deepcopy(self.settings)
        st2["attempt_cost_wp"] = 0.0005
        acfg2 = copy.deepcopy(self.actions_cfg)
        acfg2["bb_loss"] = 0.005
        fixed = pd.read_parquet(RUN_DIR / "recommendations.parquet")
        cont_df = pd.read_csv(RUN_DIR / "continuous_stress.csv")
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            for fn in (
                "mechanics_estimates.csv",
                "pathway_support.csv",
                "fixed_response_intervals.csv",
                "mechanics_transfer.csv",
                "recommendations.parquet",
                "joint_stress_tests.csv",
            ):
                (td_p / fn).write_bytes((RUN_DIR / fn).read_bytes())
            build_case_decision_outputs(
                ROOT,
                td_p,
                "test-bb-cost",
                self.bundle,
                self.prices,
                self.evidence,
                st2,
                acfg2,
                self.mixtures,
                fixed,
                cont_df,
            )
            m2 = pd.read_csv(td_p / "case_decision_matrix.csv")
            fd2 = pd.read_csv(td_p / "full_distributions_examples.csv")
            ja = m2[m2.query_id.eq("666176:tied_last_double_play_risk:R")].iloc[0]
            self.assertIn("bb0.005", ja.fixed_candidate_id)
            self.assertAlmostEqual(float(ja.bb_loss_abs), 0.005, places=12)
            self.assertAlmostEqual(float(ja.attempt_cost_wp), 0.0005, places=12)
            fd_4 = fd2[fd2.policy.eq("WCA_4_1")].iloc[0]
            p_fd = self.prices[
                self.prices.query_id.eq(fd_4.query_id) & self.prices.replacement.eq("ordinary")
            ].iloc[0]
            exp_wp = (
                0.04 * float(p_fd.k_benefit_wp)
                - 0.01 * float(p_fd.hr_cost_wp)
                - 0.005 * float(p_fd.bb_cost_wp)
                - 0.0005
            )
            self.assertAlmostEqual(float(fd_4.delta_wp), exp_wp, places=12)
            self.assertAlmostEqual(float(fd_4.p0 + fd_4.p1 + fd_4.p2plus), 1.0, places=12)

    def test_competition_pptx_synced_to_current_release(self):
        import zipfile

        pptx_path = ROOT / "docs/SABR_Hitter_Strategy_Presentation.pptx"
        self.assertTrue(pptx_path.is_file())
        with zipfile.ZipFile(pptx_path) as zf:
            slides = sorted(
                n for n in zf.namelist() if n.startswith("ppt/slides/slide") and n.endswith(".xml")
            )
            self.assertEqual(len(slides), 10)
            xml_text = "\n".join(zf.read(s).decode("utf-8") for s in slides)
        self.assertIn(RUN_ID, xml_text)
        self.assertNotIn("strategy-v6", xml_text)
        players = pd.read_csv(RUN_DIR / "player_decision_summary.csv")
        for name in players.hitter_name:
            self.assertIn(name, xml_text)


if __name__ == "__main__":
    unittest.main()
