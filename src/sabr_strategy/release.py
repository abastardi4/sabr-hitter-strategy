"""Read-only acceptance checks for a completed analysis release."""

from __future__ import annotations

from pathlib import Path
import json
import re

import numpy as np
import pandas as pd

from .data import sha256_file, atomic_json


def release_paths(root):
    """Explicit public release inventory; caches and raw download mirrors stay local."""
    root = Path(root)
    paths = []
    names = (
        "README.md",
        "LICENSE",
        "DATA_LICENSE.md",
        "pyproject.toml",
        "requirements.lock",
        "config.json",
        ".gitignore",
        "Makefile",
        "CITATION.cff",
        "CONTRIBUTING.md",
    )
    paths.extend(root / name for name in names if (root / name).is_file())
    if (root / "data/input_catalog.json").is_file():
        paths.append(root / "data/input_catalog.json")
    for directory in (
        "src",
        "scripts",
        "tests",
        "docs",
        "figures",
        "results",
        ".github",
        "configs",
        "reports",
        "baselines",
        "models",
    ):
        for path in (root / directory).rglob("*"):
            if (
                path.is_file()
                and "__pycache__" not in path.parts
                and path.suffix not in {".tmp", ".pyc"}
            ):
                paths.append(path)
    processed = root / "data/processed"
    for path in processed.glob("*"):
        if (
            path.is_file()
            and path.suffix in {".parquet", ".json", ".csv"}
            and not path.name.startswith(
                ("events_", "plays_raw_", "event_exceptions_", "source_collision_records_")
            )
        ):
            paths.append(path)
    for directory in ("retrosheet", "retrosheet_rules"):
        paths.extend(path for path in (root / "data/raw" / directory).glob("*") if path.is_file())
    paths.extend((root / "data/raw/chadwick").glob("*.json"))
    return sorted(set(paths))


def check_release(root, *, save=True):
    root = Path(root)
    result = root / "results"
    checks = {}

    def check(name, condition):
        checks[name] = bool(condition)
        if not condition:
            raise AssertionError(f"Release check failed: {name}")

    config = json.loads((root / "config.json").read_text())
    input_catalog = json.loads((root / "data/input_catalog.json").read_text())
    retained = [
        x for x in input_catalog["inputs"] if x["path"].startswith("data/raw/retrosheet_rules/")
    ]
    check(
        "retained_archive_provenance_explicit",
        len(retained) == 6
        and all(x["source_url"] is None and x["retrieved_at_utc"] is None for x in retained),
    )
    summary = json.loads((result / "summary.json").read_text())
    validation = json.loads((result / "model_validation.json").read_text())
    decisions = pd.read_parquet(result / "decisions_2025.parquet")
    cohort = pd.read_parquet(root / "data/processed/cohort_turns.parquet")
    expected = cohort[cohort.year.eq(config["evaluation_year"])]
    check(
        "decision_ids_complete_and_unique",
        set(decisions.turn_id) == set(expected.turn_id)
        and not decisions.turn_id.duplicated().any(),
    )
    check(
        "all_case_hitters_retained", decisions.batter_mlbam.nunique() == len(config["cohort"]) == 27
    )
    check(
        "all_eligible_unlinked_starts_retained",
        set(expected.loc[expected.eligible_start & ~expected.pitch_linked, "turn_id"])
        <= set(decisions.turn_id),
    )
    check(
        "frozen_reference_unsupported_actions_never_promoted",
        decisions.operational_action.eq("HOA").all()
        and not decisions.outcome_response_identified.any(),
    )
    check(
        "frozen_reference_default_gain_exactly_zero",
        (
            decisions[
                ["selected_gross_gain_wp", "selected_net_gain_wp", "chosen_evaluation_gain_wp"]
            ]
            == 0.0
        )
        .all()
        .all(),
    )
    check(
        "summary_denominators",
        summary["evaluation_turn_starts"] == len(decisions)
        and summary["evaluation_eligible_turn_starts"] == int(decisions.eligible_start.sum())
        and summary["selected_gain_wp"] == 0.0,
    )
    check(
        "model_frozen_before_confirmation",
        pd.Timestamp(validation["training_cutoff"]) < pd.Timestamp("2025-01-01"),
    )
    check("score_monotonicity", validation["win_monotonicity"]["score_reversals"] == 0)
    specification = json.loads((result / "model_specification.json").read_text())
    check(
        "serialized_model_matches_specification",
        specification["model_sha256"] == sha256_file(result / "model.joblib"),
    )
    fit_inputs = json.loads((result / "fit_inputs.json").read_text())
    check("fit_source_and_inputs_stable", fit_inputs["source_and_inputs_unchanged_during_fit"])
    from .evaluation.reference import verify_fit_inputs

    archived_inputs = verify_fit_inputs(root)
    for name, path in archived_inputs.items():
        check(
            "frozen_fit_input_" + name,
            sha256_file(root / path) == fit_inputs["started_from_hashes"][name],
        )
    games = pd.read_parquet(root / "data/processed/games.parquet")
    accepted = games[games.accepted]
    for quantity in ("home_score", "away_score", "outs", "home_pa", "away_pa"):
        check(
            "accepted_game_reconciliation_" + quantity,
            accepted["reference_" + quantity].eq(accepted["observed_" + quantity]).all(),
        )
    split = validation["split"]
    check(
        "strict_temporal_partitions",
        pd.Timestamp(split["train"]["end"])
        < pd.Timestamp(split["validation"]["start"])
        < pd.Timestamp(split["test"]["start"]),
    )
    action = pd.read_parquet(result / "action_values.parquet")
    check(
        "signed_action_arithmetic",
        np.allclose(
            action.candidate_wp - action.baseline_wp, action.gross_wp_gain, rtol=0, atol=1e-13
        )
        and np.allclose(
            action.gross_wp_gain - action.explicit_cost_wp, action.net_wp_gain, rtol=0, atol=1e-13
        ),
    )
    check(
        "centered_contribution_arithmetic",
        np.allclose(
            action[
                [
                    "centered_wp_contribution_zero",
                    "centered_wp_contribution_one",
                    "centered_wp_contribution_multiple",
                ]
            ].sum(axis=1),
            action.gross_wp_gain,
            atol=1e-12,
            rtol=0,
        ),
    )
    null = action[action.scenario.eq("no_execution")]
    check("null_response_exactly_zero", len(null) > 0 and null.gross_wp_gain.eq(0.0).all())
    supported = decisions.value_model_supported
    opportunity = pd.read_parquet(result / "observed_opportunities_2025.parquet")
    unsupported = opportunity[~opportunity.baseline_supported]
    check(
        "unsupported_absolute_values_remain_missing",
        unsupported.baseline_wp.isna().all() and unsupported.candidate_wp.isna().all(),
    )
    check(
        "contrast_only_support_explicit",
        decisions.contrast_supported.all()
        and len(decisions) == 17204
        and (~supported).sum() == 702,
    )
    check(
        "exact_unchanged_unknown_mass",
        unsupported.changed_unknown_mass.eq(0.0).all() and unsupported.contrast_supported.all(),
    )
    from .case_study import validate_saved

    case = validate_saved(root)
    check("independent_case_complete", case["frontier_scenarios"] == 1440)
    states = pd.read_csv(result / "state_summary.csv")
    check(
        "state_summary_preserves_signed_margin",
        "score_diff" in states
        and "batting_score_diff" in states
        and states.eligible_starts.sum() == 17204,
    )
    check(
        "state_summary_full_rules",
        {"scheduled", "automatic_runner", "home_bats_first"} <= set(states),
    )
    check(
        "evidence_gate_ran_on_all_starts",
        decisions.policy_version.eq("2.0").all()
        and not decisions.decision_evidence_available.any(),
    )
    check(
        "signed_nondefault_values_retained",
        decisions.loc[supported, "best_nondefault_conditional_gain_wp"].notna().all(),
    )
    for horizon in ("turn", "half"):
        for label in ("baseline", "candidate"):
            prefix = f"{label}_{horizon}"
            pmfs = action[f"{prefix}_pmf_json"].map(json.loads)
            masses = (
                pmfs.map(lambda d: sum(d.values())).to_numpy()
                + action[f"{prefix}_tail_probability"].to_numpy()
            )
            means = (
                pmfs.map(lambda d: sum(int(k) * p for k, p in d.items())).to_numpy()
                + action[f"{prefix}_tail_first_moment"].to_numpy()
            )
            check(f"{prefix}_complete_mass", np.allclose(masses, 1.0, rtol=0, atol=1e-10))
            check(
                f"{prefix}_uncensored_mean",
                np.allclose(means, action[f"{prefix}_mean_runs"], rtol=0, atol=1e-10),
            )
    branches = pd.read_parquet(result / "branch_values.parquet")
    queries = pd.read_parquet(result / "queries.parquet")
    check(
        "legal_joint_branch_mass",
        np.allclose(branches.groupby("query_id").p.sum(), 1.0, atol=1e-10, rtol=0),
    )
    recomputed = (
        branches.assign(contribution=branches.p * branches.branch_batting_wp)
        .groupby("query_id")
        .contribution.sum()
    )
    q = queries.set_index("query_id").baseline_q
    check(
        "baseline_reconciles_to_saved_branches",
        np.allclose(recomputed.loc[q.index], q, atol=1e-12, rtol=0),
    )
    for year in (2024, 2025):
        pitch = pd.read_parquet(root / f"data/processed/pitches_{year}.parquet")
        check(
            f"pitch_keys_{year}",
            not pitch.duplicated(["game_pk", "at_bat_number", "pitch_number"]).any(),
        )
        check(f"regular_pitch_population_{year}", pitch.game_type.eq("R").all())
        games = pd.read_parquet(root / f"data/processed/games_{year}.parquet")
        games = games[games.game_type.eq("regular")]
        check(f"modern_regular_game_reconciliation_{year}", games.accepted.all())
        truth = pd.read_parquet(
            root / f"data/processed/turns_{year}.parquet",
            columns=["turn_id", "accepted", "eligible_start", "home_win"],
        )
        truth = truth[truth.accepted & truth.eligible_start].set_index("turn_id")
        for stage in ("win", "hoa"):
            predictions = pd.read_parquet(result / f"{stage}_predictions_{year}.parquet")
            check(
                f"heldout_{stage}_{year}_complete_unique",
                not predictions.turn_id.duplicated().any()
                and set(predictions.turn_id) == set(truth.index),
            )
            check(
                f"heldout_{stage}_{year}_past_only_cutoff",
                (
                    pd.to_datetime(predictions.training_cutoff)
                    < pd.to_datetime(predictions.game_date)
                ).all(),
            )
            check(
                f"heldout_{stage}_{year}_observed_labels",
                np.array_equal(
                    predictions.observed_home_win, truth.loc[predictions.turn_id, "home_win"]
                ),
            )
            probability_columns = [c for c in predictions if c.startswith("p_")]
            probabilities = predictions[probability_columns].to_numpy()
            check(
                f"heldout_{stage}_{year}_valid_probabilities",
                np.isfinite(probabilities).all()
                and (probabilities >= 0).all()
                and (probabilities <= 1).all(),
            )
            if stage == "hoa":
                check(
                    f"heldout_hoa_{year}_complete_simplex",
                    np.allclose(probabilities.sum(axis=1), 1.0, rtol=0, atol=1e-12),
                )
            elif year == 2025:
                brier = np.mean((predictions.p_home_win - predictions.observed_home_win) ** 2)
                check(
                    "heldout_win_brier_reconciles",
                    abs(brier - validation["win_test"]["brier"]) < 1e-14,
                )
    if (result / "uncertainty_summary.json").exists():
        uncertainty = json.loads((result / "uncertainty_summary.json").read_text())
        check(
            "bootstrap_draws_complete", uncertainty["completed_draws"] == config["bootstrap_draws"]
        )
        check("bootstrap_not_claimed_causal", not uncertainty["identified_outcome_response"])
    else:
        check("uncertainty_artifact_present", False)
    inventory = json.loads((result / "run_manifest.json").read_text())
    for record in inventory["files"]:
        path = root / record["path"]
        check(
            "manifest_" + record["path"], path.is_file() and sha256_file(path) == record["sha256"]
        )
    # Local Markdown links are checked against repository files, with optional anchors.
    for doc in [root / "README.md", *(root / "docs").glob("*.md")]:
        content = doc.read_text()
        check("portable_paths_" + doc.name, "/Users/" not in content)
        check("balanced_code_fences_" + doc.name, len(re.findall(r"^```", content, re.M)) % 2 == 0)
        for target in re.findall(r"\]\(([^)]+)\)", content):
            if "://" in target or target.startswith("#") or target.startswith("mailto:"):
                continue
            local = target.split("#", 1)[0].strip("<>")
            check("link_" + doc.name + "_" + local, (doc.parent / local).exists())
    report = {"checks_passed": len(checks), "all_passed": all(checks.values()), "checks": checks}
    if save:
        atomic_json(result / "release_checks.json", report)
    print(f"Release checks passed: {len(checks)}", flush=True)
    return report
