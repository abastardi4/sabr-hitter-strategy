"""Unified conditional case decision matrix, 27-player summary, state map, and evidence tables."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from ..data import atomic_json, atomic_parquet
from ..valuation.prices import break_even_k_drop, evaluate_dose
from ..valuation.neutral import (
    evaluate_common_neutral_schedules,
    verify_historical_league_neutral_cutoffs,
)
from .actions import Action
from .continuous import run_continuous_stress
from .stress import (
    add_stationary_prices,
    contact_quality_and_split_recipient_stress,
    ibb_and_calibration_sensitivity,
    run_same_dose_joint_sensitivity,
    walk_loss_stress_table,
)

EPS = 1e-12

CASE_DECISION_CATEGORIES = (
    "consider_wca_conditional",
    "practice_test_candidate",
    "neutral_reference_or_contact_sensitive",
    "general_offensive_improvement_hypothesis",
    "small_or_assumption_dependent_benefit",
    "maintain_hoa_for_studied_trade",
    "insufficient_support",
)

OPERATIONAL_CERTIFICATION_DEFAULT = "usual_approach_abstain_causal_unverified"


def _comparable_state_mask(turns, state_family):
    """Map standardized state family to comparable pre-turn actual 2025 starts."""
    inv_bottom = turns.bottom.astype(bool)
    batting_margin = np.where(
        inv_bottom != turns.home_bats_first.astype(bool), turns.score_diff, -turns.score_diff
    )
    is_last = turns.inning >= turns.scheduled
    if state_family == "tied_last_runner_third":
        return is_last & inv_bottom & (batting_margin == 0) & turns.outs.eq(1) & turns.bases.eq(4)
    if state_family == "tied_last_runner_second_third":
        return is_last & inv_bottom & (batting_margin == 0) & turns.outs.eq(1) & turns.bases.eq(6)
    if state_family == "tied_last_double_play_risk":
        return is_last & inv_bottom & (batting_margin == 0) & turns.outs.eq(1) & turns.bases.eq(5)
    if state_family == "tied_last_runner_second":
        return is_last & inv_bottom & (batting_margin == 0) & turns.outs.eq(1) & turns.bases.eq(2)
    if state_family == "tied_last_two_outs":
        return is_last & inv_bottom & (batting_margin == 0) & turns.outs.eq(2) & turns.bases.eq(4)
    if state_family == "tied_last_empty":
        return is_last & inv_bottom & (batting_margin == 0) & turns.outs.eq(1) & turns.bases.eq(0)
    if state_family == "down_one_last_runner_third":
        return is_last & inv_bottom & (batting_margin == -1) & turns.outs.eq(1) & turns.bases.eq(4)
    if state_family == "down_one_last_double_play_risk":
        return is_last & inv_bottom & (batting_margin == -1) & turns.outs.eq(1) & turns.bases.eq(5)
    if state_family == "down_two_last_runner_third":
        return is_last & inv_bottom & (batting_margin == -2) & turns.outs.eq(1) & turns.bases.eq(4)
    if state_family == "tied_top9_runner_third":
        return (
            turns.inning.eq(9)
            & (~inv_bottom)
            & (batting_margin == 0)
            & turns.outs.eq(1)
            & turns.bases.eq(4)
        )
    if state_family == "visiting_extra_runner_third":
        return (
            (turns.inning > turns.scheduled)
            & (~inv_bottom)
            & (batting_margin == 0)
            & turns.outs.eq(1)
            & turns.bases.eq(4)
        )
    if state_family == "early_control":
        return turns.inning.le(4) & (batting_margin == 0) & turns.outs.eq(1) & turns.bases.eq(4)
    return pd.Series(False, index=turns.index)


def build_player_adjustability(root, out, settings):
    """Compile comprehensive 27-player mechanics and observed outcome-pattern evidence."""
    root, out = Path(root), Path(out)
    est = pd.read_csv(out / "mechanics_estimates.csv")
    pw = pd.read_csv(out / "pathway_support.csv")
    hitter_cards = pd.read_csv(root / "results/case/hitter_cards.csv").set_index("hitter_name")
    swing_ov = pd.read_csv(root / "results/case/swing_overlap.csv")
    early_broad = pd.read_csv(root / "results/case/earlier_protection.csv")
    early_tight = pd.read_csv(root / "results/case/earlier_protection_tight.csv")

    own = est[est.cohort & est.method.eq("overlap") & est.target.eq("own_target")].copy()
    mech_cfg = settings["mechanics"]
    rows = []
    for name, mlbam in sorted(settings["cohort"].items()):
        pr_flat = pw[(pw.batter_mlbam == mlbam) & pw.action_id.eq("shorten_flatten_plane")].iloc[0]
        pr_pres = pw[(pw.batter_mlbam == mlbam) & pw.action_id.eq("shorten_preserve_plane")].iloc[0]

        def _window_stats(year, window):
            part = own[(own.batter == mlbam) & (own.year == year) & own.window.eq(window)]
            if part.empty:
                return {}
            idx = part.set_index("metric")
            info = {
                "support": bool(len(idx) == 3 and idx.descriptive_support.all()),
                "min_ess": float(idx.minimum_group_ess.min()),
                "min_coverage": float(idx.minimum_group_coverage.min()),
                "max_smd": float(idx.maximum_absolute_smd.max())
                if idx.maximum_absolute_smd.notna().all()
                else np.nan,
                "games": int(idx.independent_games.min()),
                "reasons": ";".join(
                    sorted({r for s in idx.support_reason_codes.dropna() for r in json.loads(s)})
                ),
            }
            for metric in ("bat_speed", "swing_length", "attack_angle"):
                if metric in idx.index:
                    row = idx.loc[metric]
                    info[f"{metric}_delta"] = float(row.delta)
                    info[f"{metric}_se"] = float(row.se)
                    info[f"{metric}_lower"] = float(row.lower)
                    info[f"{metric}_upper"] = float(row.upper)
            return info

        w24 = _window_stats(2024, "full_year")
        w24_h1 = _window_stats(2024, "first_half")
        w24_h2 = _window_stats(2024, "second_half")
        w25 = _window_stats(2025, "full_year")

        conf_2025 = bool(
            w25.get("support", False)
            and w25.get("swing_length_upper", np.inf) < mech_cfg["swing_length_delta_feet"]
            and w25.get("attack_angle_upper", np.inf) < 0.0
        )
        dev_full = bool(pr_flat.descriptive_mechanics_supported)
        dev_rep = bool(pr_flat.half_window_replication)
        if dev_full and dev_rep and conf_2025:
            grade = "repeated_dev_later_confirmed"
        elif dev_full and dev_rep:
            grade = "repeated_dev_weak_later_confirmation"
        elif dev_full:
            grade = "descriptive_full_year_only"
        else:
            grade = "no_supported_shift_or_limited_overlap"

        card = hitter_cards.loc[name] if name in hitter_cards.index else None
        ov24 = swing_ov[(swing_ov.year == 2024) & swing_ov.hitter.eq(name)]
        ov25 = swing_ov[(swing_ov.year == 2025) & swing_ov.hitter.eq(name)]
        eb24 = early_broad[
            (early_broad.year == 2024)
            & early_broad.hitter.eq(name)
            & early_broad.pricing.eq("ordinary")
            & early_broad.state.eq("home_down_0")
            & (early_broad.outs == 1)
            & (early_broad.bases == 4)
        ]
        eb25 = early_broad[
            (early_broad.year == 2025)
            & early_broad.hitter.eq(name)
            & early_broad.pricing.eq("ordinary")
            & early_broad.state.eq("home_down_0")
            & (early_broad.outs == 1)
            & (early_broad.bases == 4)
        ]
        et24 = early_tight[
            (early_tight.year == 2024)
            & early_tight.hitter.eq(name)
            & early_tight.pricing.eq("ordinary")
            & early_tight.state.eq("home_down_0")
            & (early_tight.outs == 1)
            & (early_tight.bases == 4)
        ]
        et25 = early_tight[
            (early_tight.year == 2025)
            & early_tight.hitter.eq(name)
            & early_tight.pricing.eq("ordinary")
            & early_tight.state.eq("home_down_0")
            & (early_tight.outs == 1)
            & (early_tight.bases == 4)
        ]

        sl24 = w24.get("swing_length_delta", np.nan)
        aa24 = w24.get("attack_angle_delta", np.nan)
        if grade == "repeated_dev_later_confirmed":
            cue = (
                f"Test shortening swing toward observed 2-strike magnitude ({sl24:+.2f} ft, "
                f"angle {aa24:+.1f} deg in 2024; direction confirmed in 2025); measure K/HR/contact in practice."
            )
        elif grade == "repeated_dev_weak_later_confirmation":
            cue = (
                f"Observed 2024 repeated shorter/flatter shift ({sl24:+.2f} ft, {aa24:+.1f} deg) weakened in 2025 "
                f"({w25.get('swing_length_delta', np.nan):+.2f} ft); verify repeatability in practice before game use."
            )
        elif grade == "descriptive_full_year_only":
            cue = (
                f"2024 full-year shorter/flatter contrast ({sl24:+.2f} ft, {aa24:+.1f} deg) lacked both-half replication; "
                "treat as exploratory practice-test candidate only."
            )
        elif conf_2025:
            cue = (
                f"No supported 2024 development shift, though 2025 showed shorter/flatter contrast "
                f"({w25.get('swing_length_delta', np.nan):+.2f} ft); treat as prospective practice-test candidate."
            )
        else:
            cue = "No supported shorter/flatter adjustment pattern in 2024 or 2025; retain HOA unless practice trial shows capacity."

        rows.append(
            {
                "batter_mlbam": int(mlbam),
                "hitter_name": name,
                "adjustability_evidence_grade": grade,
                "contrast_definition": "two_strike_minus_earlier_count_overlap_adjusted",
                "dev_2024_shorten_flatten_full": dev_full,
                "dev_2024_shorten_flatten_repeated": dev_rep,
                "dev_2024_shorten_preserve_full": bool(pr_pres.descriptive_mechanics_supported),
                "eval_2025_shorten_flatten_confirmed": conf_2025,
                "dev_2024_support": w24.get("support", False),
                "dev_2024_min_ess": w24.get("min_ess", np.nan),
                "dev_2024_min_coverage": w24.get("min_coverage", np.nan),
                "dev_2024_max_smd": w24.get("max_smd", np.nan),
                "dev_2024_games": w24.get("games", 0),
                "dev_2024_support_reasons": w24.get("reasons", ""),
                "dev_2024_bat_speed_delta_mph": w24.get("bat_speed_delta", np.nan),
                "dev_2024_bat_speed_se": w24.get("bat_speed_se", np.nan),
                "dev_2024_bat_speed_lo90": w24.get("bat_speed_lower", np.nan),
                "dev_2024_bat_speed_hi90": w24.get("bat_speed_upper", np.nan),
                "dev_2024_swing_length_delta_ft": sl24,
                "dev_2024_swing_length_se": w24.get("swing_length_se", np.nan),
                "dev_2024_swing_length_lo90": w24.get("swing_length_lower", np.nan),
                "dev_2024_swing_length_hi90": w24.get("swing_length_upper", np.nan),
                "dev_2024_attack_angle_delta_deg": aa24,
                "dev_2024_attack_angle_se": w24.get("attack_angle_se", np.nan),
                "dev_2024_attack_angle_lo90": w24.get("attack_angle_lower", np.nan),
                "dev_2024_attack_angle_hi90": w24.get("attack_angle_upper", np.nan),
                "dev_2024_h1_swing_length_delta_ft": w24_h1.get("swing_length_delta", np.nan),
                "dev_2024_h2_swing_length_delta_ft": w24_h2.get("swing_length_delta", np.nan),
                "dev_2024_h1_attack_angle_delta_deg": w24_h1.get("attack_angle_delta", np.nan),
                "dev_2024_h2_attack_angle_delta_deg": w24_h2.get("attack_angle_delta", np.nan),
                "eval_2025_support": w25.get("support", False),
                "eval_2025_min_ess": w25.get("min_ess", np.nan),
                "eval_2025_games": w25.get("games", 0),
                "eval_2025_support_reasons": w25.get("reasons", ""),
                "eval_2025_bat_speed_delta_mph": w25.get("bat_speed_delta", np.nan),
                "eval_2025_swing_length_delta_ft": w25.get("swing_length_delta", np.nan),
                "eval_2025_swing_length_hi90": w25.get("swing_length_upper", np.nan),
                "eval_2025_attack_angle_delta_deg": w25.get("attack_angle_delta", np.nan),
                "eval_2025_attack_angle_hi90": w25.get("attack_angle_upper", np.nan),
                "matched_swing_unit": "swings_not_plate_appearances",
                "matched_2024_miss_diff": float(card.miss_diff_2024)
                if card is not None
                else np.nan,
                "matched_2024_inplay_diff": float(card.inplay_diff_2024)
                if card is not None
                else np.nan,
                "matched_2024_inplay_p05": float(card.inplay_p05_2024)
                if card is not None
                else np.nan,
                "matched_2024_inplay_p95": float(card.inplay_p95_2024)
                if card is not None
                else np.nan,
                "matched_2024_foul_diff": float(card.foul_or_tip_diff_2024)
                if card is not None
                else np.nan,
                "matched_2024_ev_diff_mph": float(card.ev_diff_2024)
                if card is not None
                else np.nan,
                "matched_2024_one_ess": float(ov24.one_ess.iloc[0]) if not ov24.empty else np.nan,
                "matched_2024_two_ess": float(ov24.two_ess.iloc[0]) if not ov24.empty else np.nan,
                "matched_2025_miss_diff": float(card.miss_diff_2025)
                if card is not None
                else np.nan,
                "matched_2025_inplay_diff": float(card.inplay_diff_2025)
                if card is not None
                else np.nan,
                "matched_2025_inplay_p05": float(card.inplay_p05_2025)
                if card is not None
                else np.nan,
                "matched_2025_inplay_p95": float(card.inplay_p95_2025)
                if card is not None
                else np.nan,
                "matched_2025_foul_diff": float(card.foul_or_tip_diff_2025)
                if card is not None
                else np.nan,
                "matched_2025_ev_diff_mph": float(card.ev_diff_2025)
                if card is not None
                else np.nan,
                "matched_2025_one_ess": float(ov25.one_ess.iloc[0]) if not ov25.empty else np.nan,
                "matched_2025_two_ess": float(ov25.two_ess.iloc[0]) if not ov25.empty else np.nan,
                "one_strike_broad_point_2024": bool(eb24.point_sacrifice.iloc[0])
                if not eb24.empty
                else False,
                "one_strike_broad_point_2025": bool(eb25.point_sacrifice.iloc[0])
                if not eb25.empty
                else False,
                "one_strike_tight_point_2024": bool(et24.point_sacrifice.iloc[0])
                if not et24.empty
                else False,
                "one_strike_tight_point_2025": bool(et25.point_sacrifice.iloc[0])
                if not et25.empty
                else False,
                "suggested_test_cue": cue,
                "causal_instruction_effect_identified": False,
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(out / "player_adjustability.csv", index=False)
    return df


def build_decision_slice_validation(root, out):
    """Consolidate local calibration, continuation comparison, and IBB warnings from saved diagnostics."""
    root, out = Path(root), Path(out)
    cont_cmp = pd.read_csv(root / "results/continuation_comparison.csv")
    transport = pd.read_csv(root / "results/case/transport_validation.csv")
    chal3 = pd.read_csv(root / "results/case/challenger_3_2025.csv")
    rows = []

    for pop, g in cont_cmp.groupby("population", sort=False):
        idx = g.set_index("model")
        tree = idx.loc["frozen_challenger"]
        stat = idx.loc["stationary_league_reference"]
        rows.append(
            {
                "validation_family": "win_continuation_2025",
                "slice_name": pop,
                "n": int(tree.n),
                "games": np.nan,
                "observed_rate": np.nan,
                "predicted_rate": np.nan,
                "tree_log_loss": float(tree.log_loss),
                "stationary_log_loss": float(stat.log_loss),
                "log_loss_delta_candidate_minus_base": float(tree.log_loss - stat.log_loss),
                "brier_primary": float(tree.brier),
                "brier_comparator": float(stat.brier),
                "warning_or_note": (
                    "Stationary beats tree slightly on late_close and extras; both required in stress checks."
                    if pop in {"late_close", "extras"}
                    else "Frozen tree continuation beats stationary overall."
                ),
            }
        )

    key_transport = transport[
        transport.method.eq("start")
        & transport.group.isin(["all", "R3_1out"])
        & transport.outcome.isin(["any_run", "one", "win"])
    ]
    for r in key_transport.itertuples():
        note = ""
        if r.state == "home_down_0" and r.group == "R3_1out" and r.outcome in {"any_run", "one"}:
            note = "Local calibration warning: frozen forecast overpredicts scoring/exactly-one-run rate in tied final R3 1-out starts."
        rows.append(
            {
                "validation_family": "local_transport_2025",
                "slice_name": f"{r.state}:{r.group}:{r.outcome}",
                "n": int(r.n),
                "games": int(r.games),
                "observed_rate": float(r.observed),
                "predicted_rate": float(r.forecast),
                "tree_log_loss": np.nan,
                "stationary_log_loss": np.nan,
                "log_loss_delta_candidate_minus_base": float(r.error),
                "brier_primary": float(r.brier),
                "brier_comparator": float(r.ref_brier) if pd.notna(r.ref_brier) else np.nan,
                "warning_or_note": note,
            }
        )

    for r in chal3.itertuples():
        rows.append(
            {
                "validation_family": "hoa_3family_calibration_2025",
                "slice_name": r.sample,
                "n": int(r.turns),
                "games": np.nan,
                "observed_rate": float(r.intentional_walk_actual) / max(1, int(r.turns)),
                "predicted_rate": float(r.intentional_walk_original) / max(1, int(r.turns)),
                "tree_log_loss": float(r.log_loss_original),
                "stationary_log_loss": float(r.log_loss_offset),
                "log_loss_delta_candidate_minus_base": float(r.log_loss_delta),
                "brier_primary": float(r.brier_original),
                "brier_comparator": float(r.brier_offset),
                "warning_or_note": (
                    f"IBB actual={int(r.intentional_walk_actual)}, original={r.intentional_walk_original:.2f}, "
                    f"3-family calibrated={r.intentional_walk_offset:.2f} (prior-2024 fit; sensitivity only)."
                ),
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(out / "decision_slice_validation.csv", index=False)
    return df


def _classify_case_row(row, threshold, eps=EPS):
    """Assign mutually exclusive case_decision, conditional_choice, and reason_code.

    Quantifiers are strictly enforced:
    - Core strict sacrifice requires BOTH legacy AND common-historical neutral < -eps across ALL 6 endpoints.
    - General offensive improvement requires nonnegative MINIMUM neutral across ALL 6 endpoints for BOTH
      legacy and common-historical references, plus finite support and positive WP across all 12 endpoints.
    - Mixed neutral signs or disagreements between legacy and common-historical references are classified
      explicitly as `neutral_reference_or_contact_sensitive`.
    """
    if not row["contrast_supported"] or not row["donor_feasible_4pp"]:
        return (
            "insufficient_support",
            "unsupported",
            "missing_transition_law_or_donor_mass_exhausted",
        )
    grade = row["adjustability_evidence_grade"]
    is_repeater = grade in {
        "repeated_dev_later_confirmed",
        "repeated_dev_weak_later_confirmation",
    }
    legacy_sup = bool(row["neutral_legacy_supported_4pp"])
    hist_sup = bool(row["neutral_hist_supported_4pp"])
    strict_leg = bool(row["strict_neg_neutral_legacy_4pp"])
    strict_hist = bool(row["strict_neg_neutral_hist_4pp"])
    strict_both_neutral = strict_leg and strict_hist
    passes_12_4pp = bool(row["passes_strict_all12_4pp"]) and strict_hist
    passes_12_2pp = bool(row["passes_strict_all12_2pp"]) and bool(
        row["strict_neg_neutral_hist_2pp"]
    )
    strict_zero_4pp = bool(row["passes_strict_zero_all12_4pp"]) and strict_hist
    wp_pos_all12_4pp = bool(row["worst_net_wp_4pp"] > eps)
    any_pos_wp_4pp = bool(row["best_net_wp_4pp"] > eps)

    if passes_12_4pp and is_repeater:
        suffix = (
            "low_dose_2pp_and_4pp_repeated_confirmed"
            if passes_12_2pp
            else "4pp_repeated_weak_2025_confirmation"
            if grade == "repeated_dev_weak_later_confirmation"
            else "4pp_repeated_confirmed"
        )
        return "consider_wca_conditional", "WCA_conditional", suffix

    if passes_12_4pp and not is_repeater:
        reason = (
            "4pp_all12_strict_pass_2024_full_year_only"
            if grade == "descriptive_full_year_only"
            else "4pp_all12_strict_pass_needs_adjustability_evidence"
        )
        return "practice_test_candidate", "test_in_practice", reason

    all_neutral_nonneg = (
        legacy_sup
        and hist_sup
        and (row["min_neutral_legacy_4pp"] >= -eps)
        and (row["min_neutral_hist_4pp"] >= -eps)
    )
    if wp_pos_all12_4pp and all_neutral_nonneg:
        return (
            "general_offensive_improvement_hypothesis",
            "evaluate_as_general_improvement",
            "positive_wp_all_12_endpoints_and_nonnegative_min_neutral_legacy_and_hist",
        )

    if wp_pos_all12_4pp and (not strict_both_neutral):
        if not (legacy_sup and hist_sup):
            return (
                "neutral_reference_or_contact_sensitive",
                "unresolved_neutral_classification",
                "incomplete_neutral_reference_support",
            )
        mixed_leg = (row["min_neutral_legacy_4pp"] < -eps) and (
            row["max_neutral_legacy_4pp"] >= -eps
        )
        clears_tag = (
            "clears_030pp"
            if (row["worst_net_wp_4pp"] > threshold + eps and row["min_p1_4pp"] > eps)
            else "below_030pp"
        )
        if mixed_leg and strict_hist:
            reason = f"mixed_legacy_neutral_sign_hist_all_negative_{clears_tag}"
        elif (row["min_neutral_legacy_4pp"] >= -eps) and strict_hist:
            reason = f"legacy_nonnegative_but_common_hist_all_negative_{clears_tag}"
        else:
            reason = f"neutral_sign_disagrees_across_references_or_endpoints_{clears_tag}"
        return (
            "neutral_reference_or_contact_sensitive",
            "unresolved_neutral_classification",
            reason,
        )

    if strict_zero_4pp and is_repeater and row["worst_net_wp_4pp"] > 0.001 + eps:
        return (
            "practice_test_candidate",
            "test_in_practice",
            "repeated_mechanics_positive_strict_sacrifice_below_030pp_hurdle",
        )

    if any_pos_wp_4pp:
        return (
            "small_or_assumption_dependent_benefit",
            "HOA",
            "below_practical_hurdle_or_flips_across_contact_model_delivery_stress",
        )

    return (
        "maintain_hoa_for_studied_trade",
        "HOA",
        "studied_trade_lowers_wp_across_declared_endpoints",
    )


def _compute_neutral_endpoints(neutral_cmp, high_mixes, bb_loss_cfg):
    """Compute all 6 contact x delivery neutral endpoints for legacy, common_hist, and common_unif."""
    records = []
    for dose_label, k_d, h_d in (("2_05", 0.02, 0.005), ("4_1", 0.04, 0.01)):
        tag = f"k{k_d:g}_hr{h_d:g}_bb{bb_loss_cfg:g}"
        cov_hist_col = f"common_hist_covered_weight_{tag}"
        cov_unif_col = f"common_unif_covered_weight_{tag}"
        for mname, d, a in high_mixes:
            z = neutral_cmp[
                [
                    "query_id",
                    "replacement",
                    "population",
                    "hitter_name",
                    "common_all_24_cells_supported",
                ]
            ].copy()
            z["dose"] = dose_label
            z["mixture"] = mname
            z["delivered"] = d
            z["adverse"] = a
            z["bb_loss"] = bb_loss_cfg
            z["hist_full_coverage"] = neutral_cmp.common_all_24_cells_supported.astype(
                bool
            ) & neutral_cmp[cov_hist_col].ge(1.0 - EPS)
            z["unif_full_coverage"] = neutral_cmp.common_all_24_cells_supported.astype(
                bool
            ) & neutral_cmp[cov_unif_col].ge(1.0 - EPS)
            for label, prefix, full_cov in (
                ("legacy", "", None),
                ("hist", "common_hist_", z["hist_full_coverage"]),
                ("uniform", "common_unif_", z["unif_full_coverage"]),
            ):
                kb = neutral_cmp[prefix + "neutral_k_benefit"]
                hc = neutral_cmp[prefix + "neutral_hr_cost"]
                bc = (
                    neutral_cmp[prefix + "neutral_bb_cost"]
                    if bb_loss_cfg > 0
                    else pd.Series(0.0, index=neutral_cmp.index)
                )
                val = (
                    d * k_d * kb
                    - (d + a) * h_d * hc
                    - (d * bb_loss_cfg * bc if bb_loss_cfg > 0 else 0.0)
                )
                if full_cov is not None:
                    val = val.where(full_cov)
                z[label] = val
            records.append(z)
    ep = pd.concat(records, ignore_index=True)
    agg = (
        ep.groupby(["dose", "query_id"], sort=True)
        .agg(
            endpoint_count=("mixture", "size"),
            legacy_supported=(
                "legacy",
                lambda s: bool(s.notna().all() and len(s) == 2 * len(high_mixes)),
            ),
            hist_supported=(
                "hist",
                lambda s: bool(s.notna().all() and len(s) == 2 * len(high_mixes)),
            ),
            uniform_supported=(
                "uniform",
                lambda s: bool(s.notna().all() and len(s) == 2 * len(high_mixes)),
            ),
            legacy_min=("legacy", "min"),
            legacy_max=("legacy", "max"),
            hist_min=("hist", "min"),
            hist_max=("hist", "max"),
            uniform_min=("uniform", "min"),
            uniform_max=("uniform", "max"),
        )
        .reset_index()
    )
    return ep, agg


def build_case_decision_outputs(
    root,
    out,
    run_id,
    bundle,
    prices,
    evidence,
    settings,
    actions_cfg,
    mixtures,
    fixed_actual,
    actual_cont_df,
):
    """Build all P0/P1/P2 decision-layer deliverables inside results/<run_id>/."""
    root, out = Path(root), Path(out)
    threshold = float(settings["threshold_wp"])
    attempt_cost = float(settings["attempt_cost_wp"])
    bb_loss_cfg = float(actions_cfg["bb_loss"])
    neutral_values = json.loads((root / "results/neutral_run_values.json").read_text())["values"]
    high_mixes = [
        (name, float(m.delivered), float(m.adverse)) for name, m in mixtures if m.delivered >= 0.75
    ]

    # 1. Adjustability evidence & local calibration validation tables.
    adj = build_player_adjustability(root, out, settings)
    adj_by_name = adj.set_index("hitter_name")
    build_decision_slice_validation(root, out)

    # 2. League neutral cutoffs verification (5.472 vs 3.769; 442 vs 320).
    league_neutral = verify_historical_league_neutral_cutoffs(root)
    atomic_json(out / "neutral_league_cutoffs.json", league_neutral)

    # 3. Standardized 648-query repricing with stationary continuation and common neutral schedules.
    std_prices = prices[prices.population.eq("standardized")].copy()
    std_prices_stat = add_stationary_prices(bundle, std_prices)
    std_ord_queries = std_prices[std_prices.replacement.eq("ordinary")].copy()

    # Priority actual starts from joint_stress_tests (full + both 75% mixtures).
    actual_joint = pd.read_csv(out / "joint_stress_tests.csv")
    high_joint_cols = [
        f"{name}_joint" for name, _, _ in high_mixes if f"{name}_joint" in actual_joint.columns
    ]
    actual_joint_survivors = (
        actual_joint.loc[actual_joint[high_joint_cols].all(axis=1)].copy()
        if not actual_joint.empty and high_joint_cols
        else pd.DataFrame(columns=["query_id", "hitter_name"])
    )
    priority_actual_ids = sorted(actual_joint_survivors.query_id.unique().tolist())

    act_priority_queries = prices[
        prices.population.eq("actual")
        & prices.replacement.eq("ordinary")
        & prices.query_id.isin(priority_actual_ids)
    ].copy()
    neutral_queries = pd.concat([std_ord_queries, act_priority_queries], ignore_index=True)
    common_neutral = evaluate_common_neutral_schedules(
        bundle,
        neutral_queries,
        doses=((0.02, 0.005, bb_loss_cfg), (0.04, 0.01, bb_loss_cfg)),
        replacements=("ordinary", "ground"),
    )
    leg_lookup = prices[
        prices.query_id.isin(neutral_queries.query_id)
        & prices.replacement.isin(["ordinary", "ground"])
    ][
        [
            "query_id",
            "population",
            "hitter_name",
            "replacement",
            "neutral_k_benefit",
            "neutral_hr_cost",
            "neutral_bb_cost",
        ]
    ].copy()
    bb_term_leg = bb_loss_cfg * leg_lookup.neutral_bb_cost if bb_loss_cfg > 0 else 0.0
    leg_lookup["legacy_neutral_change_2pp"] = (
        0.02 * leg_lookup.neutral_k_benefit - 0.005 * leg_lookup.neutral_hr_cost - bb_term_leg
    )
    leg_lookup["legacy_neutral_change_4pp"] = (
        0.04 * leg_lookup.neutral_k_benefit - 0.01 * leg_lookup.neutral_hr_cost - bb_term_leg
    )
    neutral_cmp = common_neutral.merge(
        leg_lookup, on=["query_id", "hitter_name", "replacement"], how="left", validate="one_to_one"
    )
    tag4 = f"k0.04_hr0.01_bb{bb_loss_cfg:g}"
    tag2 = f"k0.02_hr0.005_bb{bb_loss_cfg:g}"
    neutral_cmp["sign_agree_legacy_vs_hist_4pp"] = (
        neutral_cmp.legacy_neutral_change_4pp < -EPS
    ) == (neutral_cmp[f"common_hist_neutral_change_{tag4}"] < -EPS)
    neutral_cmp["both_negative_legacy_and_hist_4pp"] = (
        neutral_cmp.legacy_neutral_change_4pp < -EPS
    ) & (neutral_cmp[f"common_hist_neutral_change_{tag4}"] < -EPS)
    neutral_cmp.to_csv(out / "neutral_reference_comparison.csv", index=False)

    neutral_ep, neutral_agg = _compute_neutral_endpoints(neutral_cmp, high_mixes, bb_loss_cfg)
    neutral_ep.to_csv(out / "neutral_endpoints.csv", index=False)
    nu_agg_2 = neutral_agg[neutral_agg.dose.eq("2_05")].set_index("query_id")
    nu_agg_4 = neutral_agg[neutral_agg.dose.eq("4_1")].set_index("query_id")

    # 4. Continuous LP across ALL 648 standardized matchups (full 27 cohort, flagged by repeater).
    std_cont, _ = run_continuous_stress(
        bundle,
        std_prices_stat,
        evidence,
        settings,
        actions_cfg,
        mixtures,
        population="standardized",
        restrict_to_repeaters=False,
        cost_grid=None,
        out=None,
        eps=EPS,
    )
    rep_names = set(adj.loc[adj.dev_2024_shorten_flatten_repeated, "hitter_name"])
    std_cont["repeated_mechanics_2024"] = std_cont.hitter.isin(rep_names)
    std_cont.to_csv(out / "standardized_continuous_stress.csv", index=False)

    # 5. Weak-contact / GDP / split-recipient / walk-loss / calibrated-IBB sensitivity tables.
    thirty_ids = fixed_actual.loc[
        fixed_actual.delivered_net_gain_wp > threshold + EPS, "query_id"
    ].tolist()
    stress_actual_ids = sorted(set(thirty_ids) | set(priority_actual_ids))
    act_stress_prices = prices[
        prices.population.eq("actual") & prices.query_id.isin(stress_actual_ids)
    ].copy()
    act_stress_stat = add_stationary_prices(bundle, act_stress_prices)

    cq_actual = contact_quality_and_split_recipient_stress(
        act_stress_prices,
        k_drop=0.02,
        hr_loss=0.005,
        bb_loss=bb_loss_cfg,
        attempt_cost=attempt_cost,
        threshold=threshold,
    )
    cq_std = contact_quality_and_split_recipient_stress(
        std_prices,
        k_drop=0.02,
        hr_loss=0.005,
        bb_loss=bb_loss_cfg,
        attempt_cost=attempt_cost,
        threshold=threshold,
    )
    pd.concat([cq_actual, cq_std], ignore_index=True).to_csv(
        out / "contact_quality_stress.csv", index=False
    )

    wl_actual = walk_loss_stress_table(
        act_stress_stat[act_stress_stat.query_id.isin(priority_actual_ids)],
        doses=((0.04, 0.01),),
        threshold=threshold,
    )
    wl_std = walk_loss_stress_table(
        std_prices_stat,
        doses=((0.04, 0.01),),
        bb_grid=(0.0, 0.005),
        cost_grid=(0.0, 0.0005),
        mixtures=((0.75, 0.10),),
        threshold=threshold,
    )
    pd.concat([wl_actual, wl_std], ignore_index=True).to_csv(
        out / "walk_loss_stress.csv", index=False
    )

    ibb_queries = pd.concat(
        [
            act_stress_prices[act_stress_prices.replacement.eq("ordinary")],
            std_ord_queries,
        ],
        ignore_index=True,
    )
    ibb_df = ibb_and_calibration_sensitivity(
        root, bundle, ibb_queries, neutral_values, k_drop=0.02, hr_loss=0.005, threshold=threshold
    )
    ibb_df.to_csv(out / "ibb_and_calibration_sensitivity.csv", index=False)

    # 6. Full remaining-half distribution examples (4 priority actual starts + Butler standardized).
    dist_ids = sorted(
        set(priority_actual_ids)
        | {
            "671732:tied_last_runner_third:R",
            "671732:tied_last_runner_second_third:R",
            "671732:down_two_last_runner_third:R",
            "671732:tied_last_two_outs:R",
            "671732:tied_last_empty:R",
            "671732:early_control:R",
        }
    )
    dist_sub = prices[
        prices.query_id.isin(dist_ids) & prices.replacement.isin(["ordinary", "ground"])
    ]
    dist_rows = []
    for dose_label, k_d, h_d, b_d in [
        ("HOA", 0.0, 0.0, 0.0),
        ("WCA_2_0.5", 0.02, 0.005, bb_loss_cfg),
        ("WCA_4_1", 0.04, 0.01, bb_loss_cfg),
    ]:
        ev_ord = evaluate_dose(dist_sub, Action(dose_label, k_d, h_d, "ordinary", b_d))
        for r in ev_ord.itertuples():
            is_zero = k_d == 0.0 and h_d == 0.0 and b_d == 0.0
            wp = (
                r.baseline_wp + (0.0 if is_zero else r.delivered_gain_wp - attempt_cost)
                if pd.notna(r.baseline_wp)
                else np.nan
            )
            p0 = (
                r.baseline_half_p0 + (0.0 if is_zero else r.half_p0_change)
                if pd.notna(r.baseline_half_p0)
                else np.nan
            )
            p1 = (
                r.baseline_half_p1 + (0.0 if is_zero else r.half_p1_change)
                if pd.notna(r.baseline_half_p1)
                else np.nan
            )
            p2p = (
                r.baseline_half_p2plus + (0.0 if is_zero else r.half_p2plus_change)
                if pd.notna(r.baseline_half_p2plus)
                else np.nan
            )
            pat1 = (
                r.baseline_half_p_at_least1 + (0.0 if is_zero else r.half_p_at_least1_change)
                if pd.notna(r.baseline_half_p_at_least1)
                else np.nan
            )
            pwin = (
                r.baseline_half_p_win_or_more + (0.0 if is_zero else r.half_p_win_or_more_change)
                if pd.notna(r.baseline_half_p_win_or_more)
                else np.nan
            )
            er = (
                r.baseline_half_mean_runs + (0.0 if is_zero else r.half_mean_runs_change)
                if pd.notna(r.baseline_half_mean_runs)
                else np.nan
            )
            dist_rows.append(
                {
                    "query_id": r.query_id,
                    "hitter_name": r.hitter_name,
                    "population": r.population,
                    "state_family": getattr(r, "state_family", ""),
                    "replacement": "ordinary",
                    "policy": dose_label,
                    "bb_loss_abs": b_d,
                    "attempt_cost_wp": 0.0 if is_zero else attempt_cost,
                    "baseline_value_supported": bool(r.baseline_value_supported),
                    "wp": wp,
                    "p0": p0,
                    "p1": p1,
                    "p2plus": p2p,
                    "p_at_least1": pat1,
                    "p_win_or_more": pwin,
                    "expected_half_runs": er,
                    "delta_wp": 0.0 if is_zero else r.delivered_gain_wp - attempt_cost,
                    "delta_p0": 0.0 if is_zero else r.half_p0_change,
                    "delta_p1": 0.0 if is_zero else r.half_p1_change,
                    "delta_p2plus": 0.0 if is_zero else r.half_p2plus_change,
                    "delta_neutral_legacy": 0.0 if is_zero else r.neutral_change,
                    "p_ibb": float(r.p_ibb),
                }
            )
    pd.DataFrame(dist_rows).to_csv(out / "full_distributions_examples.csv", index=False)

    # 7. Hand-specific actual 2025 exposure lookup from pre-turn decisions_2025.parquet.
    intervals = pd.read_csv(out / "fixed_response_intervals.csv")
    int_full = intervals[intervals.assumption_set_id.eq("delivered_100")].set_index("query_id")
    turns_2025 = pd.read_parquet(root / "results/decisions_2025.parquet")
    turns_2025 = turns_2025[turns_2025.eligible_start].merge(
        fixed_actual[["query_id", "delivered_net_gain_wp", "one_run_tradeoff_point"]],
        left_on="turn_id",
        right_on="query_id",
        validate="one_to_one",
    )
    if not turns_2025.throws.isin(["L", "R", "U"]).all():
        raise AssertionError("Unexpected pitcher handedness in pre-turn decisions_2025")
    actual_survivor_id_set = set(priority_actual_ids)
    turns_2025["is_actual_4pp_all12_survivor"] = turns_2025.turn_id.isin(actual_survivor_id_set)

    exposure_by_hand = {}
    exposure_all_hands = {}
    for fam in sorted(std_ord_queries.state_family.unique()):
        mask = _comparable_state_mask(turns_2025, fam)
        sub_t = turns_2025[mask]
        if not sub_t.throws.isin(["L", "R"]).all():
            raise AssertionError(f"Unknown pitcher handedness in comparable state family {fam}")
        for name in settings["cohort"]:
            ht_all = sub_t[sub_t.hitter_name.eq(name)]
            exposure_all_hands[(name, fam)] = int(len(ht_all))
            for hand in ("L", "R"):
                ht = ht_all[ht_all.throws.eq(hand)]
                wp_passes = ht[ht.delivered_net_gain_wp > threshold + EPS]
                strict_passes = ht[ht.one_run_tradeoff_point.astype(bool)]
                exposure_by_hand[(name, fam, hand)] = {
                    "actual_2025_comparable_starts_hand": int(len(ht)),
                    "actual_2025_comparable_starts_all_hands": int(len(ht_all)),
                    "actual_2025_pitchless_ibb_hand": int(ht.pitchless_intentional_walk.sum()),
                    "actual_2025_ref_2pp_ordinary_full_wp_passes_hand": int(len(wp_passes)),
                    "actual_2025_ref_2pp_ordinary_full_strict_passes_hand": int(len(strict_passes)),
                    "actual_2025_actual_4pp_all12_survivors_hand": int(
                        ht.is_actual_4pp_all12_survivor.sum()
                    ),
                    "hypothetical_local_wp_sum_ref_2pp_hand_not_season_wins": float(
                        wp_passes.delivered_net_gain_wp.sum()
                    ),
                }

    # 8. Build 648-row Case Decision Matrix (every hitter x hand x 12 state families).
    std_cont_idx = std_cont.set_index("query_id") if not std_cont.empty else pd.DataFrame()
    cq_std_25 = cq_std[cq_std.stress_family.eq("weak_share_25pct")].set_index("query_id")
    wl_std_05 = wl_std[wl_std.bb_loss_pp.eq(0.5) & wl_std.attempt_cost_pp.eq(0.05)].set_index(
        "query_id"
    )
    ibb_std_idx = ibb_df[ibb_df.population.eq("standardized")].set_index("query_id")
    nc_ord = neutral_cmp[neutral_cmp.replacement.eq("ordinary")].set_index("query_id")
    dose4_id = Action("ref4", 0.04, 0.01, "ordinary", bb_loss_cfg).dose_id
    dose2_id = Action("ref2", 0.02, 0.005, "ordinary", bb_loss_cfg).dose_id
    fixed_candidate_label = f"{dose4_id}_and_{dose2_id}"

    matrix_rows = []
    for qid, g in std_prices_stat[std_prices_stat.replacement.isin(["ordinary", "ground"])].groupby(
        "query_id", sort=True
    ):
        ord_r = g[g.replacement.eq("ordinary")].iloc[0]
        gnd_r = g[g.replacement.eq("ground")].iloc[0]
        hitter = str(ord_r.hitter_name)
        fam = str(ord_r.state_family)
        hand = str(ord_r.throws)
        adj_r = adj_by_name.loc[hitter]

        def _endpoint_bundle(k_d, h_d):
            bb_ok = (bb_loss_cfg == 0.0) or (
                (g.p_bb >= bb_loss_cfg).all()
                and g.bb_cost_wp.notna().all()
                and g.bb_cost_wp_stationary.notna().all()
            )
            donor_ok = bool(
                g.contrast_supported.all()
                and (g.p_k >= k_d).all()
                and (g.p_hr >= h_d).all()
                and bb_ok
            )
            wp_vals, wp_names, p1_vals, nu_vals = [], [], [], []
            for rr in g.itertuples():
                rep = str(rr.replacement)
                for mname, d, a in high_mixes:
                    bb_t = d * bb_loss_cfg * rr.bb_cost_wp if bb_loss_cfg > 0 else 0.0
                    bb_s = d * bb_loss_cfg * rr.bb_cost_wp_stationary if bb_loss_cfg > 0 else 0.0
                    bb_p1 = d * bb_loss_cfg * rr.half_p1_bb_cost if bb_loss_cfg > 0 else 0.0
                    bb_nu = d * bb_loss_cfg * rr.neutral_bb_cost if bb_loss_cfg > 0 else 0.0
                    wp_t = (
                        d * k_d * rr.k_benefit_wp
                        - (d + a) * h_d * rr.hr_cost_wp
                        - bb_t
                        - attempt_cost
                    )
                    wp_s = (
                        d * k_d * rr.k_benefit_wp_stationary
                        - (d + a) * h_d * rr.hr_cost_wp_stationary
                        - bb_s
                        - attempt_cost
                    )
                    wp_vals.extend([wp_t, wp_s])
                    wp_names.extend([f"{rep}:{mname}:tree_wp", f"{rep}:{mname}:stationary_wp"])
                    p1_vals.append(
                        d * k_d * rr.half_p1_k_benefit - (d + a) * h_d * rr.half_p1_hr_cost - bb_p1
                    )
                    nu_vals.append(
                        d * k_d * rr.neutral_k_benefit - (d + a) * h_d * rr.neutral_hr_cost - bb_nu
                    )
            wp_arr = np.asarray(wp_vals, dtype=float)
            p1_arr = np.asarray(p1_vals, dtype=float)
            nu_arr = np.asarray(nu_vals, dtype=float)
            w_idx = int(np.argmin(wp_arr))
            worst_wp = float(wp_arr[w_idx])
            best_wp = float(np.max(wp_arr))
            min_p1 = float(np.min(p1_arr))
            min_nu = float(np.min(nu_arr))
            max_nu = float(np.max(nu_arr))
            strict_zero = bool(donor_ok and worst_wp > EPS and min_p1 > EPS and max_nu < -EPS)
            strict_hurdle = bool(strict_zero and worst_wp > threshold + EPS)
            return {
                "donor_ok": donor_ok,
                "worst_wp": worst_wp,
                "best_wp": best_wp,
                "binding": wp_names[w_idx],
                "min_p1": min_p1,
                "min_nu": min_nu,
                "max_nu": max_nu,
                "strict_zero": strict_zero,
                "strict_hurdle": strict_hurdle,
            }

        b2 = _endpoint_bundle(0.02, 0.005)
        b4 = _endpoint_bundle(0.04, 0.01)

        def _ord_shift(col_prefix, k_d, h_d):
            bb_t = bb_loss_cfg * getattr(ord_r, col_prefix + "_bb_cost") if bb_loss_cfg > 0 else 0.0
            return float(
                k_d * getattr(ord_r, col_prefix + "_k_benefit")
                - h_d * getattr(ord_r, col_prefix + "_hr_cost")
                - bb_t
            )

        bb_wp_ord = bb_loss_cfg * float(ord_r.bb_cost_wp) if bb_loss_cfg > 0 else 0.0
        dwp2_ord = (
            float(0.02 * ord_r.k_benefit_wp - 0.005 * ord_r.hr_cost_wp - bb_wp_ord - attempt_cost)
            if b2["donor_ok"]
            else np.nan
        )
        dwp4_ord = (
            float(0.04 * ord_r.k_benefit_wp - 0.01 * ord_r.hr_cost_wp - bb_wp_ord - attempt_cost)
            if b4["donor_ok"]
            else np.nan
        )

        # Complete 6-endpoint neutral ranges and support flags (legacy, common_hist, common_unif).
        n2 = nu_agg_2.loc[qid]
        n4 = nu_agg_4.loc[qid]
        strict_neg_leg_2 = bool(n2.legacy_supported and n2.legacy_max < -EPS)
        strict_neg_hist_2 = bool(n2.hist_supported and n2.hist_max < -EPS)
        strict_neg_unif_2 = bool(n2.uniform_supported and n2.uniform_max < -EPS)
        strict_neg_leg_4 = bool(n4.legacy_supported and n4.legacy_max < -EPS)
        strict_neg_hist_4 = bool(n4.hist_supported and n4.hist_max < -EPS)
        strict_neg_unif_4 = bool(n4.uniform_supported and n4.uniform_max < -EPS)
        nc_o = nc_ord.loc[qid] if qid in nc_ord.index else None
        nu_hist_2_ord = (
            float(nc_o[f"common_hist_neutral_change_{tag2}"]) if nc_o is not None else np.nan
        )
        nu_unif_2_ord = (
            float(nc_o[f"common_unif_neutral_change_{tag2}"]) if nc_o is not None else np.nan
        )
        nu_hist_4_ord = (
            float(nc_o[f"common_hist_neutral_change_{tag4}"]) if nc_o is not None else np.nan
        )
        nu_unif_4_ord = (
            float(nc_o[f"common_unif_neutral_change_{tag4}"]) if nc_o is not None else np.nan
        )

        be_ord_tree = (
            float(ord_r.hr_cost_wp / ord_r.k_benefit_wp) if ord_r.k_benefit_wp > EPS else np.nan
        )
        be_gnd_stat = (
            float(gnd_r.hr_cost_wp_stationary / gnd_r.k_benefit_wp_stationary)
            if gnd_r.k_benefit_wp_stationary > EPS
            else np.nan
        )
        k_req_1hr = break_even_k_drop(
            float(gnd_r.k_benefit_wp_stationary),
            float(gnd_r.hr_cost_wp_stationary),
            0.01,
            bb_cost=float(gnd_r.bb_cost_wp_stationary) if bb_loss_cfg > 0 else 0.0,
            bb_loss=bb_loss_cfg,
            threshold=threshold,
            attempt_cost=attempt_cost,
            delivered=0.75,
            adverse=0.10,
        )["k_needed_prob"]

        c_row = std_cont_idx.loc[qid] if qid in std_cont_idx.index else None
        has_boot = qid in int_full.index and str(ord_r.standardized_set) == "archived_378"
        boot_lo = float(int_full.loc[qid, "lower"]) if has_boot else np.nan
        boot_hi = float(int_full.loc[qid, "upper"]) if has_boot else np.nan
        boot_status = (
            str(int_full.loc[qid, "boundary_precision_status"])
            if has_boot
            else "not_available_point_sensitivity"
        )

        exp = exposure_by_hand[(hitter, fam, hand)]
        batting_sd = int(
            ord_r.score_diff
            if bool(ord_r.bottom) != bool(ord_r.home_bats_first)
            else -ord_r.score_diff
        )

        rec = {
            "query_id": qid,
            "batter_mlbam": int(ord_r.batter_mlbam),
            "hitter_name": hitter,
            "state_family": fam,
            "standardized_set": str(ord_r.standardized_set),
            "inning": int(ord_r.inning),
            "bottom": bool(ord_r.bottom),
            "score_diff": int(ord_r.score_diff),
            "batting_score_diff": batting_sd,
            "outs": int(ord_r.outs),
            "bases": int(ord_r.bases),
            "throws": hand,
            "population": "standardized",
            "run_id": run_id,
            "p_k": float(ord_r.p_k),
            "p_hr": float(ord_r.p_hr),
            "p_bb": float(ord_r.p_bb),
            "p_ibb": float(ord_r.p_ibb),
            "supported_branch_mass": float(ord_r.supported_branch_mass),
            "baseline_value_supported": bool(ord_r.baseline_value_supported),
            "contrast_supported": bool(g.contrast_supported.all()),
            "donor_feasible_2pp": b2["donor_ok"],
            "donor_feasible_4pp": b4["donor_ok"],
            "denominator": "pre_turn_standardized_opportunity",
            "hoa_wp": float(ord_r.baseline_wp) if pd.notna(ord_r.baseline_wp) else np.nan,
            "wca_wp_2pp_ordinary_full": float(ord_r.baseline_wp + dwp2_ord)
            if pd.notna(ord_r.baseline_wp) and pd.notna(dwp2_ord)
            else np.nan,
            "wca_wp_4pp_ordinary_full": float(ord_r.baseline_wp + dwp4_ord)
            if pd.notna(ord_r.baseline_wp) and pd.notna(dwp4_ord)
            else np.nan,
            "net_delta_wp_2pp_ordinary_full": dwp2_ord,
            "net_delta_wp_4pp_ordinary_full": dwp4_ord,
            "worst_net_wp_2pp": b2["worst_wp"],
            "worst_net_wp_4pp": b4["worst_wp"],
            "best_net_wp_4pp": b4["best_wp"],
            "worst_net_wp_2pp_pp": 100.0 * b2["worst_wp"],
            "worst_net_wp_4pp_pp": 100.0 * b4["worst_wp"],
            "binding_endpoint_4pp": b4["binding"],
            "delta_p0_2pp_ordinary": _ord_shift("half_p0", 0.02, 0.005),
            "delta_p1_2pp_ordinary": _ord_shift("half_p1", 0.02, 0.005),
            "delta_p2plus_2pp_ordinary": _ord_shift("half_p2plus", 0.02, 0.005),
            "delta_p_at_least1_2pp_ordinary": _ord_shift("half_p_at_least1", 0.02, 0.005),
            "delta_p_win_or_more_2pp_ordinary": _ord_shift("half_p_win_or_more", 0.02, 0.005),
            "delta_half_mean_runs_2pp_ordinary": _ord_shift("half_mean_runs", 0.02, 0.005),
            "delta_p0_4pp_ordinary": _ord_shift("half_p0", 0.04, 0.01),
            "delta_p1_4pp_ordinary": _ord_shift("half_p1", 0.04, 0.01),
            "delta_p2plus_4pp_ordinary": _ord_shift("half_p2plus", 0.04, 0.01),
            "delta_p_at_least1_4pp_ordinary": _ord_shift("half_p_at_least1", 0.04, 0.01),
            "delta_p_win_or_more_4pp_ordinary": _ord_shift("half_p_win_or_more", 0.04, 0.01),
            "delta_half_mean_runs_4pp_ordinary": _ord_shift("half_mean_runs", 0.04, 0.01),
            "min_p1_2pp": b2["min_p1"],
            "min_p1_4pp": b4["min_p1"],
            "neutral_legacy_supported_2pp": bool(n2.legacy_supported),
            "neutral_hist_supported_2pp": bool(n2.hist_supported),
            "neutral_uniform_supported_2pp": bool(n2.uniform_supported),
            "min_neutral_legacy_2pp": float(n2.legacy_min),
            "max_neutral_legacy_2pp": float(n2.legacy_max),
            "min_neutral_hist_2pp": float(n2.hist_min),
            "max_neutral_hist_2pp": float(n2.hist_max),
            "min_neutral_uniform_2pp": float(n2.uniform_min),
            "max_neutral_uniform_2pp": float(n2.uniform_max),
            "strict_neg_neutral_legacy_2pp": strict_neg_leg_2,
            "strict_neg_neutral_hist_2pp": strict_neg_hist_2,
            "strict_neg_neutral_uniform_2pp": strict_neg_unif_2,
            "neutral_legacy_supported_4pp": bool(n4.legacy_supported),
            "neutral_hist_supported_4pp": bool(n4.hist_supported),
            "neutral_uniform_supported_4pp": bool(n4.uniform_supported),
            "min_neutral_legacy_4pp": float(n4.legacy_min),
            "max_neutral_legacy_4pp": float(n4.legacy_max),
            "max_neutral_4pp": float(n4.legacy_max),
            "min_neutral_hist_4pp": float(n4.hist_min),
            "max_neutral_hist_4pp": float(n4.hist_max),
            "min_neutral_uniform_4pp": float(n4.uniform_min),
            "max_neutral_uniform_4pp": float(n4.uniform_max),
            "strict_neg_neutral_legacy_4pp": strict_neg_leg_4,
            "strict_neg_neutral_hist_4pp": strict_neg_hist_4,
            "strict_neg_neutral_uniform_4pp": strict_neg_unif_4,
            "delta_neutral_legacy_2pp_ordinary": _ord_shift("neutral", 0.02, 0.005),
            "delta_neutral_common_hist_2pp_ordinary": nu_hist_2_ord,
            "delta_neutral_common_unif_2pp_ordinary": nu_unif_2_ord,
            "delta_neutral_legacy_4pp_ordinary": _ord_shift("neutral", 0.04, 0.01),
            "delta_neutral_common_hist_4pp_ordinary": nu_hist_4_ord,
            "delta_neutral_common_unif_4pp_ordinary": nu_unif_4_ord,
            "strict_neg_neutral_legacy_and_hist_4pp": strict_neg_leg_4 and strict_neg_hist_4,
            "neutral_reference_id": "legacy_event_weighted_and_common_historical_24_required_with_uniform_stress",
            "fixed_candidate_id": fixed_candidate_label,
            "k_drop_abs_4pp": 0.04,
            "hr_loss_abs_4pp": 0.01,
            "bb_loss_abs": bb_loss_cfg,
            "k_drop_rel_share_4pp": 0.04 / float(ord_r.p_k) if ord_r.p_k > 0 else np.nan,
            "hr_loss_rel_share_4pp": 0.01 / float(ord_r.p_hr) if ord_r.p_hr > 0 else np.nan,
            "k_drop_rel_share_2pp": 0.02 / float(ord_r.p_k) if ord_r.p_k > 0 else np.nan,
            "hr_loss_rel_share_2pp": 0.005 / float(ord_r.p_hr) if ord_r.p_hr > 0 else np.nan,
            "break_even_k_per_hr_ordinary_tree": be_ord_tree,
            "break_even_k_per_hr_ground_stationary": be_gnd_stat,
            "required_k_drop_at_1pp_hr_ground_stat_75_10": k_req_1hr
            if k_req_1hr is not None
            else np.nan,
            "continuous_min_k_pp": float(c_row.min_K_pp) if c_row is not None else np.nan,
            "continuous_hr_at_min_pp": float(c_row.HR_at_min_pp) if c_row is not None else np.nan,
            "continuous_max_worst_wp_pp": float(c_row.max_worst_WP_pp)
            if c_row is not None
            else np.nan,
            "recipient_laws_tested": "ordinary+ground",
            "attempt_cost_wp": attempt_cost,
            "delivery_mixtures_tested": "+".join(m for m, _, _ in high_mixes),
            "passes_strict_zero_all12_2pp": b2["strict_zero"],
            "passes_strict_all12_2pp": b2["strict_hurdle"],
            "passes_strict_zero_all12_4pp": b4["strict_zero"],
            "passes_strict_all12_4pp": b4["strict_hurdle"],
            "passes_strict_all12_both_credible_4pp": b4["strict_hurdle"] and strict_neg_hist_4,
            "passes_strict_all12_uniform_4pp": b4["strict_hurdle"] and strict_neg_unif_4,
            "weak25_net_wp_2pp": float(cq_std_25.loc[qid, "net_wp_gain"])
            if qid in cq_std_25.index
            else np.nan,
            "bb05_cost05_min_wp_4pp_pp": float(wl_std_05.loc[qid, "min_net_wp_pp"])
            if qid in wl_std_05.index
            else np.nan,
            "calibrated_ibb_prob_3fam": float(ibb_std_idx.loc[qid, "p_ibb_calibrated_3fam"])
            if qid in ibb_std_idx.index
            else np.nan,
            "calibrated_nonibb_scaled_wp_2pp": float(
                ibb_std_idx.loc[qid, "calibrated_nonibb_scaled_wp"]
            )
            if qid in ibb_std_idx.index
            else np.nan,
            "uncertainty_scope": (
                "preserved_200_draw_paired_refit_fixed_2pp_ordinary_only"
                if has_boot
                else "point_sensitivity_no_paired_refit_interval"
            ),
            "fixed_2pp_paired_lower": boot_lo,
            "fixed_2pp_paired_upper": boot_hi,
            "fixed_2pp_boundary_status": boot_status,
            "adjustability_evidence_grade": str(adj_r.adjustability_evidence_grade),
            "dev_2024_bat_speed_delta_mph": float(adj_r.dev_2024_bat_speed_delta_mph),
            "dev_2024_swing_length_delta_ft": float(adj_r.dev_2024_swing_length_delta_ft),
            "dev_2024_attack_angle_delta_deg": float(adj_r.dev_2024_attack_angle_delta_deg),
            "dev_2024_repeated_shorter_flatter": bool(adj_r.dev_2024_shorten_flatten_repeated),
            "eval_2025_direction_confirmed": bool(adj_r.eval_2025_shorten_flatten_confirmed),
            "matched_swing_inplay_diff_2024": float(adj_r.matched_2024_inplay_diff),
            "matched_swing_inplay_diff_2025": float(adj_r.matched_2025_inplay_diff),
            "evidence_unit_note": "swing_level_count_contrast_not_assigned_pa_effect",
            "valuation_evidence": (
                "passes_all_12_endpoints_strict_legacy_and_hist_4pp"
                if (b4["strict_hurdle"] and strict_neg_hist_4)
                else "positive_strict_below_030pp"
                if (b4["strict_zero"] and strict_neg_hist_4)
                else "not_strict_across_all_12_endpoints"
            ),
            **exp,
        }
        decision, choice, reason = _classify_case_row(rec, threshold, eps=EPS)
        rec["case_decision"] = decision
        rec["conditional_choice"] = choice
        rec["reason_code"] = reason
        rec["suggested_test_cue"] = (
            str(adj_r.suggested_test_cue)
            if decision in {"consider_wca_conditional", "practice_test_candidate"}
            else "retain_usual_approach"
        )
        rec["operational_certification"] = OPERATIONAL_CERTIFICATION_DEFAULT
        rec["causal_response_identified"] = False
        matrix_rows.append(rec)

    matrix = pd.DataFrame(matrix_rows)
    assert len(matrix) == 648
    assert set(matrix.case_decision) <= set(CASE_DECISION_CATEGORIES)
    assert matrix.operational_certification.eq(OPERATIONAL_CERTIFICATION_DEFAULT).all()
    assert not matrix.causal_response_identified.any()

    # 9. Same-dose joint extended sensitivity on the conditional WCA candidates + priority actual starts.
    priority_std_ids = sorted(
        matrix.loc[matrix.case_decision.eq("consider_wca_conditional"), "query_id"].tolist()
    )
    ext_queries = prices[
        prices.replacement.eq("ordinary")
        & prices.query_id.isin(set(priority_std_ids) | set(priority_actual_ids))
    ].copy()
    ext_detail, ext_summary = run_same_dose_joint_sensitivity(
        root,
        bundle,
        ext_queries,
        neutral_values,
        mixtures=high_mixes,
        threshold=threshold,
        eps=EPS,
    )
    ext_detail.to_csv(out / "case_candidate_joint_stress.csv", index=False)
    ext_summary.to_csv(out / "case_candidate_joint_stress_summary.csv", index=False)

    # Attach conservative combined stress status as an explicit priority layer on matrix (without overwriting baseline 31).
    comb_4 = ext_detail[
        ext_detail.dose.eq("4_1")
        & ext_detail.forecast.eq("calibrated")
        & ext_detail.denominator.eq("conditional_nonibb")
        & ext_detail.weak_share.eq(0.25)
        & ext_detail.bb_loss.eq(0.005)
        & ext_detail.attempt_cost_wp.eq(0.0005)
    ].set_index("query_id")
    cal_ibb_2 = ext_detail[
        ext_detail.dose.eq("2_05")
        & ext_detail.forecast.eq("calibrated")
        & ext_detail.denominator.eq("conditional_nonibb")
        & ext_detail.weak_share.eq(0.0)
        & ext_detail.bb_loss.eq(0.0)
        & ext_detail.attempt_cost_wp.eq(0.0)
    ].set_index("query_id")
    matrix["combined_stress_4pp_min_wp_pp"] = matrix.query_id.map(100.0 * comb_4["min_wp"])
    comb_strict_ids = set(comb_4.index[comb_4["strict"].astype(bool)])
    matrix["combined_stress_4pp_strict_pass"] = matrix.query_id.isin(comb_strict_ids)
    matrix["low_dose_2pp_cal_nonibb_min_wp_pp"] = matrix.query_id.map(100.0 * cal_ibb_2["min_wp"])
    matrix["combined_stress_scope"] = np.where(
        matrix.query_id.isin(comb_4.index),
        "conservative_same_dose_sensitivity_not_empirical_joint_probability",
        "not_evaluated_outside_baseline_conditional_candidates",
    )
    atomic_parquet(matrix, out / "case_decision_matrix.parquet", compression="zstd")
    matrix.to_csv(out / "case_decision_matrix.csv", index=False)

    # 10. Complete 27-Player Decision Summary (including combined-stress priority counts).
    actual_4_by_hitter = (
        actual_joint_survivors.groupby("hitter_name")["query_id"].nunique().to_dict()
        if not actual_joint_survivors.empty
        else {}
    )
    actual_comb_by_hitter = (
        comb_4.loc[comb_4.population.eq("actual") & comb_4.strict]
        .groupby("hitter_name")
        .size()
        .to_dict()
    )
    case_exp = pd.read_csv(root / "results/case/case_exposure.csv").set_index("hitter")
    fixed_by_hitter = (
        fixed_actual.groupby("hitter_name")
        .agg(
            actual_2025_starts=("query_id", "size"),
            actual_2025_fixed_wp_passes=(
                "delivered_net_gain_wp",
                lambda s: int((s > threshold + EPS).sum()),
            ),
            actual_2025_fixed_strict_passes=("one_run_tradeoff_point", "sum"),
        )
        .to_dict("index")
    )
    player_rows = []
    for hitter, g in matrix.groupby("hitter_name", sort=True):
        adj_r = adj_by_name.loc[hitter]
        fh = fixed_by_hitter[hitter]
        ce = case_exp.loc[hitter] if hitter in case_exp.index else None
        n_4pp = int(g.passes_strict_all12_4pp.sum())
        n_2pp = int(g.passes_strict_all12_2pp.sum())
        n_zero = int(g.passes_strict_zero_all12_4pp.sum())
        n_consider = int(g.case_decision.eq("consider_wca_conditional").sum())
        n_comb = int(g.combined_stress_4pp_strict_pass.sum())
        n_unif = int(
            (
                g.case_decision.eq("consider_wca_conditional") & g.passes_strict_all12_uniform_4pp
            ).sum()
        )
        pass_g = g[g.passes_strict_all12_4pp]
        min_pass_wp = float(pass_g.worst_net_wp_4pp_pp.min()) if not pass_g.empty else np.nan
        max_pass_wp = float(pass_g.worst_net_wp_4pp_pp.max()) if not pass_g.empty else np.nan
        act_4 = int(actual_4_by_hitter.get(hitter, 0))
        act_comb = int(actual_comb_by_hitter.get(hitter, 0))
        grade = str(adj_r.adjustability_evidence_grade)
        if n_consider > 0 and grade == "repeated_dev_later_confirmed":
            tier = "priority_conditional_wca_candidate"
            tier_reason = (
                f"{n_consider}/24_standardized_conditional_passes_{n_comb}_survive_combined_stress"
            )
        elif n_consider > 0:
            tier = "provisional_conditional_wca_candidate"
            tier_reason = f"{n_consider}/24_standardized_conditional_passes_{n_comb}_combined_weak_2025_confirmation"
        elif n_4pp > 0 and grade == "descriptive_full_year_only":
            tier = "practice_test_candidate_descriptive_mechanics"
            tier_reason = f"{n_4pp}/24_standardized_4pp_passes_2024_full_year_only"
        elif n_4pp > 0:
            tier = "state_conditional_needs_adjustability_evidence"
            tier_reason = f"{n_4pp}/24_standardized_4pp_passes_no_repeated_mechanics"
        else:
            tier = "retain_hoa_default"
            tier_reason = "no_standardized_matchups_clear_12_endpoint_4pp_hurdle"
        player_rows.append(
            {
                "batter_mlbam": int(adj_r.batter_mlbam),
                "hitter_name": hitter,
                "player_case_tier": tier,
                "tier_reason_code": tier_reason,
                "adjustability_evidence_grade": grade,
                "dev_2024_repeated_shorter_flatter": bool(adj_r.dev_2024_shorten_flatten_repeated),
                "eval_2025_direction_confirmed": bool(adj_r.eval_2025_shorten_flatten_confirmed),
                "standardized_matchups_total": len(g),
                "standardized_strict_zero_4pp": n_zero,
                "standardized_strict_all12_4pp": n_4pp,
                "standardized_strict_all12_2pp": n_2pp,
                "standardized_consider_wca_count": n_consider,
                "standardized_combined_stress_survivors_4pp": n_comb,
                "standardized_uniform_neutral_survivors_4pp": n_unif,
                "min_passing_worst_wp_4pp_pp": min_pass_wp,
                "max_passing_worst_wp_4pp_pp": max_pass_wp,
                "best_standardized_state": str(g.loc[g.worst_net_wp_4pp.idxmax(), "state_family"]),
                "best_standardized_worst_wp_4pp_pp": float(g.worst_net_wp_4pp_pp.max()),
                "actual_2025_eligible_starts": int(fh["actual_2025_starts"]),
                "actual_2025_r3_one_out_starts": int(ce.r3_one_out) if ce is not None else 0,
                "actual_2025_tied_last_r3_starts": int(ce.tied_last_with_third)
                if ce is not None
                else 0,
                "actual_2025_tied_last_ibb_count": int(ce.ibb_in_tied_last)
                if ce is not None
                else 0,
                "actual_2025_fixed_2pp_wp_passes": int(fh["actual_2025_fixed_wp_passes"]),
                "actual_2025_fixed_2pp_strict_passes": int(fh["actual_2025_fixed_strict_passes"]),
                "actual_2025_joint_grid_survivors": act_4,
                "actual_2025_combined_stress_survivors": act_comb,
                "dev_2024_bat_speed_delta_mph": float(adj_r.dev_2024_bat_speed_delta_mph),
                "dev_2024_swing_length_delta_ft": float(adj_r.dev_2024_swing_length_delta_ft),
                "dev_2024_attack_angle_delta_deg": float(adj_r.dev_2024_attack_angle_delta_deg),
                "eval_2025_swing_length_delta_ft": float(adj_r.eval_2025_swing_length_delta_ft),
                "matched_2024_inplay_diff": float(adj_r.matched_2024_inplay_diff),
                "matched_2025_inplay_diff": float(adj_r.matched_2025_inplay_diff),
                "suggested_test_cue": str(adj_r.suggested_test_cue),
                "operational_certification": OPERATIONAL_CERTIFICATION_DEFAULT,
                "causal_response_identified": False,
            }
        )
    player_summary = pd.DataFrame(player_rows)
    assert len(player_summary) == 27
    player_summary.to_csv(out / "player_decision_summary.csv", index=False)

    # 11. 12-Family State Decision Map (consistent with configured bb_loss & hand-specific exposure sum = 67).
    std_full_2pp = std_prices_stat[std_prices_stat.replacement.isin(["ordinary", "ground"])].copy()
    bb_t_s = bb_loss_cfg * std_full_2pp.bb_cost_wp if bb_loss_cfg > 0 else 0.0
    bb_s_s = bb_loss_cfg * std_full_2pp.bb_cost_wp_stationary if bb_loss_cfg > 0 else 0.0
    bb_p1_s = bb_loss_cfg * std_full_2pp.half_p1_bb_cost if bb_loss_cfg > 0 else 0.0
    bb_nu_s = bb_loss_cfg * std_full_2pp.neutral_bb_cost if bb_loss_cfg > 0 else 0.0
    std_full_2pp["tree_2pp"] = (
        0.02 * std_full_2pp.k_benefit_wp - 0.005 * std_full_2pp.hr_cost_wp - bb_t_s - attempt_cost
    )
    std_full_2pp["stat_2pp"] = (
        0.02 * std_full_2pp.k_benefit_wp_stationary
        - 0.005 * std_full_2pp.hr_cost_wp_stationary
        - bb_s_s
        - attempt_cost
    )
    std_full_2pp["floor_2pp"] = std_full_2pp[["tree_2pp", "stat_2pp"]].min(axis=1)
    std_full_2pp["p1_2pp"] = (
        0.02 * std_full_2pp.half_p1_k_benefit - 0.005 * std_full_2pp.half_p1_hr_cost - bb_p1_s
    )
    std_full_2pp["nu_2pp"] = (
        0.02 * std_full_2pp.neutral_k_benefit - 0.005 * std_full_2pp.neutral_hr_cost - bb_nu_s
    )
    std_full_2pp["feas_2pp"] = (
        std_full_2pp.contrast_supported
        & (std_full_2pp.p_k >= 0.02)
        & (std_full_2pp.p_hr >= 0.005)
        & (std_full_2pp.p_bb >= bb_loss_cfg)
    )
    pair_2pp = (
        std_full_2pp.groupby(["query_id", "state_family"])
        .agg(
            feas=("feas_2pp", "all"),
            floor=("floor_2pp", "min"),
            p1=("p1_2pp", "min"),
            nu=("nu_2pp", "max"),
        )
        .reset_index()
    )
    pair_2pp["pass_wp"] = pair_2pp.feas & (pair_2pp.floor > threshold + EPS)
    pair_2pp["strict"] = pair_2pp.pass_wp & (pair_2pp.p1 > EPS) & (pair_2pp.nu < -EPS)

    state_rows = []
    for fam, g in matrix.groupby("state_family", sort=False):
        p2 = pair_2pp[pair_2pp.state_family.eq(fam)]
        med_2pp = float(100.0 * p2.floor.median())
        pass_wp_2pp = int(p2.pass_wp.sum())
        strict_2pp = int(p2.strict.sum())
        strict_4pp_all12 = int(g.passes_strict_all12_4pp.sum())
        rep_4pp_all12 = int(
            g.loc[g.dev_2024_repeated_shorter_flatter, "passes_strict_all12_4pp"].sum()
        )
        comb_4pp_rep = int(g.combined_stress_4pp_strict_pass.sum())
        med_4pp_worst = float(g.worst_net_wp_4pp_pp.median())
        if strict_4pp_all12 >= 20:
            cat = "primary_conditional_wca_window"
        elif strict_4pp_all12 > 0:
            cat = "borderline_or_dp_sensitive_window"
        elif med_2pp > 0:
            cat = "small_positive_below_hurdle_retain_hoa"
        else:
            cat = "negative_expected_value_retain_hoa"
        state_rows.append(
            {
                "state_family": fam,
                "standardized_set": str(g.standardized_set.iloc[0]),
                "inning": int(g.inning.iloc[0]),
                "bottom": bool(g.bottom.iloc[0]),
                "batting_score_diff": int(g.batting_score_diff.iloc[0]),
                "outs": int(g.outs.iloc[0]),
                "bases": int(g.bases.iloc[0]),
                "state_category": cat,
                "matchups": len(g),
                "median_worst_wp_2pp_full_delivery_pp": med_2pp,
                "pass_wp_2pp_full_delivery_of_54": pass_wp_2pp,
                "strict_2pp_full_delivery_of_54": strict_2pp,
                "median_worst_wp_4pp_all12_pp": med_4pp_worst,
                "strict_4pp_all12_of_54": strict_4pp_all12,
                "strict_4pp_all12_repeaters_of_12": rep_4pp_all12,
                "strict_4pp_combined_stress_repeaters_of_12": comb_4pp_rep,
                "strict_2pp_all12_repeaters_of_12": int(
                    g.loc[g.dev_2024_repeated_shorter_flatter, "passes_strict_all12_2pp"].sum()
                ),
                "strict_negative_neutral_legacy_and_hist_of_54": int(
                    g.strict_neg_neutral_legacy_and_hist_4pp.sum()
                ),
                "strict_negative_neutral_uniform_of_54": int(
                    g.strict_neg_neutral_uniform_4pp.sum()
                ),
                "median_delta_p0_4pp_ordinary_pp": float(100.0 * g.delta_p0_4pp_ordinary.median()),
                "median_delta_p1_4pp_ordinary_pp": float(100.0 * g.delta_p1_4pp_ordinary.median()),
                "median_delta_p2plus_4pp_ordinary_pp": float(
                    100.0 * g.delta_p2plus_4pp_ordinary.median()
                ),
                "actual_2025_comparable_starts_both_hands": int(
                    g.actual_2025_comparable_starts_hand.sum()
                ),
                "actual_2025_pitchless_ibb_both_hands": int(g.actual_2025_pitchless_ibb_hand.sum()),
            }
        )
    state_map = pd.DataFrame(state_rows).sort_values(
        "median_worst_wp_2pp_full_delivery_pp", ascending=False
    )
    state_map.to_csv(out / "state_decision_map.csv", index=False)

    return {
        "standardized_queries_total": len(matrix),
        "standardized_archived_378": int(matrix.standardized_set.eq("archived_378").sum()),
        "standardized_expanded_270": int(matrix.standardized_set.eq("expanded_270").sum()),
        "standardized_strict_zero_all12_4pp_all27": int(matrix.passes_strict_zero_all12_4pp.sum()),
        "standardized_strict_all12_4pp_all27": int(matrix.passes_strict_all12_4pp.sum()),
        "standardized_strict_all12_4pp_uniform_all27": int(
            matrix.passes_strict_all12_uniform_4pp.sum()
        ),
        "standardized_strict_all12_4pp_repeaters": int(
            matrix.loc[matrix.dev_2024_repeated_shorter_flatter, "passes_strict_all12_4pp"].sum()
        ),
        "standardized_strict_all12_4pp_uniform_repeaters": int(
            matrix.loc[
                matrix.dev_2024_repeated_shorter_flatter, "passes_strict_all12_uniform_4pp"
            ].sum()
        ),
        "standardized_strict_all12_2pp_all27": int(matrix.passes_strict_all12_2pp.sum()),
        "standardized_strict_all12_2pp_repeaters": int(
            matrix.loc[matrix.dev_2024_repeated_shorter_flatter, "passes_strict_all12_2pp"].sum()
        ),
        "standardized_combined_stress_4pp_survivors": int(
            matrix.combined_stress_4pp_strict_pass.sum()
        ),
        "actual_combined_stress_4pp_survivors": int(
            comb_4.loc[comb_4.population.eq("actual"), "strict"].sum()
        ),
        "actual_comparable_starts_12_templates": int(
            matrix.actual_2025_comparable_starts_hand.sum()
        ),
        "case_decision_counts": {
            k: int(v) for k, v in matrix.case_decision.value_counts().sort_index().items()
        },
        "adjustability_grade_counts": {
            k: int(v)
            for k, v in adj.adjustability_evidence_grade.value_counts().sort_index().items()
        },
        "league_neutral_cutoffs": league_neutral,
    }
