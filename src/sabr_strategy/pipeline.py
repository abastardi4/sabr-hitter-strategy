"""Reproducible, chronologically frozen analysis stages.

The production policy remains natural hitting unless an identified, supported
joint action response passes the declared decision rule. Counterfactual shifts
in this module are explicitly conditional scenarios, not measured treatments.
"""

from __future__ import annotations

from dataclasses import asdict, replace
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
import importlib.metadata
import json
import platform
import sys
import shutil

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .data import atomic_json, atomic_parquet, sha256_file
from .engine import State, HalfInningContinuation, LeagueWinContinuation, advance, evaluate_details
from .models import (
    STATE_COLUMNS,
    accepted_turns,
    state_from_row,
    train_models,
    UnsupportedTransition,
    binary_metrics,
    WE_FEATURES,
    outcome_keys,
)
from .frontiers import (
    conditional_mix,
    perturb_distribution,
    MassTransfer,
    metrics_from_engine,
    evaluate_action,
    break_even_frontier,
    linear_feasible_envelope,
)
from .capacity import assess_capacity, CapacityConfig
from .responses import response_specs


def configuration(root):
    return json.loads((Path(root) / "config.json").read_text())


def save_predictions(frame, path, stage):
    """Partition wide outcome predictions without rounding their probabilities."""
    if stage != "hoa":
        return atomic_parquet(frame, path, compression="zstd")
    staging = path.with_suffix(path.suffix + ".tmp")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    for part, start in enumerate(range(0, len(frame), 50000)):
        atomic_parquet(
            frame.iloc[start : start + 50000],
            staging / f"part-{part:03d}.parquet",
            compression="zstd",
        )
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()
    staging.replace(path)


def annotate_predictions(frame, truth, stage, fold, model_name):
    target = truth[
        ["turn_id", "home_win", "runs", "completes_pa", "hoa_estimation_eligible"]
    ].copy()
    target["observed_outcome"] = outcome_keys(truth).to_numpy()
    target = target.rename(
        columns={c: "observed_" + c for c in target if c not in {"turn_id", "observed_outcome"}}
    )
    result = frame.merge(target, on="turn_id", validate="one_to_one")
    result["outer_fold"] = fold
    result["model_name"] = model_name
    result["action"] = "HOA"
    return result


def load_model_turns(root, years):
    wanted = set(STATE_COLUMNS) | {
        "turn_id",
        "game_id",
        "game_date",
        "completion_date",
        "year",
        "home_win",
        "batter_id",
        "pitcher_id",
        "bats",
        "throws",
        "site",
        "primary_outcome",
        "contact_type",
        "runs",
        "last_play_runs",
        "intervening_runs",
        "prior_components_json",
        "outs_after",
        "bases_after",
        "completes_pa",
        "third_out_force",
        "batter_out_before_first",
        "hoa_estimation_eligible",
        "accepted",
        "eligible_start",
        "ends_game",
        "termination_type",
    }
    parts = []
    for year in years:
        file = Path(root) / "data/processed" / f"turns_{year}.parquet"
        columns = sorted(wanted & set(pq.read_schema(file).names))
        frame = accepted_turns(pd.read_parquet(file, columns=columns))
        parts.append(frame)
    return pd.concat(parts, ignore_index=True)


def fit(root, *, progress=print):
    root = Path(root)
    config = configuration(root)
    tracked = [
        root / "config.json",
        *sorted((root / "src/sabr_strategy/models").glob("*.py")),
        root / "src/sabr_strategy/engine.py",
        *(root / "data/processed").glob("turns_*.parquet"),
    ]
    input_hashes = {path.relative_to(root).as_posix(): sha256_file(path) for path in tracked}
    progress("Loading accepted chronological turn starts", flush=True)
    train = load_model_turns(root, config["training_years"])
    val = load_model_turns(root, [config["validation_year"]])
    test = load_model_turns(root, [config["evaluation_year"]])
    progress(f"Training {len(train):,}; validation {len(val):,}; test {len(test):,}", flush=True)
    bundle = train_models(
        train,
        val,
        test,
        n_threads=2,
        tree_iterations=120,
        progress=lambda message: progress(message, flush=True),
    )
    if any(sha256_file(root / path) != digest for path, digest in input_hashes.items()):
        raise RuntimeError(
            "A model input or source file changed while fitting; no model release saved"
        )
    results = root / "results"
    results.mkdir(exist_ok=True)
    atomic_json(
        results / "fit_inputs.json",
        {"started_from_hashes": input_hashes, "source_and_inputs_unchanged_during_fit": True},
    )
    atomic_json(results / "model_validation.json", bundle.validation)
    predictions = bundle.predict_frames(test)
    for stage, frame in predictions.items():
        frame["partition"] = "2025_frozen_confirmation"
        frame = annotate_predictions(
            frame,
            test,
            stage,
            "2025",
            bundle.validation["selected_win" if stage == "win" else "selected_hoa"],
        )
        save_predictions(frame, results / f"{stage}_predictions_2025.parquet", stage)
    for stage in ("win", "hoa"):
        frame = getattr(bundle, f"validation_{stage}_predictions", None)
        if frame is not None:
            frame = annotate_predictions(
                frame,
                val,
                stage,
                "2024",
                bundle.validation["selected_win" if stage == "win" else "selected_hoa"],
            )
            save_predictions(frame, results / f"{stage}_predictions_2024.parquet", stage)
            setattr(bundle, f"validation_{stage}_predictions", None)
    joblib.dump(bundle, results / "model.joblib", compress=3)
    model_information(root, bundle)
    progress("Frozen models and chronological validation saved", flush=True)
    return bundle


def model_information(root, bundle=None):
    root = Path(root)
    bundle = bundle or joblib.load(root / "results/model.joblib")
    win, hoa, joint = bundle.win, bundle.hoa, bundle.transitions
    prior = {
        key: (value.tolist() if isinstance(value, np.ndarray) else value)
        for key, value in hoa.prior_fit.items()
    }
    record = {
        "model_sha256": sha256_file(root / "results/model.joblib"),
        "units": "Win probabilities and differences use 0–1 units; counts are turns, not credited hitter PA totals.",
        "win": {
            "family": win.family,
            "features_in_order": list(WE_FEATURES),
            "feature_mean": win.feature_mean.tolist(),
            "feature_scale": win.feature_scale.tolist(),
            "classifier_parameters": win.model.get_params(deep=False),
            "training_support": win.training_support,
            "cutoff": win.cutoff,
        },
        "natural_outcomes": {
            "outcome_order": list(hoa.outcomes),
            "alpha": hoa.alpha.tolist(),
            "prior_fit": prior,
            "global_probability": hoa.global_probability.tolist(),
            "history_years": hoa.history_years,
            "pooling_strength": hoa.pooling_strength,
            "contextual": hoa.contextual,
            "context_order": ["bats", "throws", "past_only_pitcher_quality_bin", "outs", "bases"]
            if hoa.contextual
            else ["bats", "throws"],
            "quality_bin_cutpoints": [0, 0.05, 0.10, 0.15],
            "training_turns": hoa.n_training,
            "training_games": len(hoa.training_games),
            "fitted_hitters": len(hoa.hitter_counts),
            "context_cells": len(hoa.context_counts),
            "hitter_context_cells": len(hoa.player_context_counts),
            "cutoff": hoa.cutoff,
        },
        "joint_destinations": {
            "exact_cells": len(joint.exact),
            "primary_parent_cells": len(joint.pooled),
            "common_reference_base_out_cells": len(joint.continuation_counts),
            "prior_strength": joint.prior_strength,
            "catalog_parent_cells": len(joint.support_catalog),
            "empty_resampled_parent_prior": "uniform over frozen development-observed legal signatures; observed counts remain zero",
            "complete_halves": joint.continuation_complete_halves,
            "excluded_walkoff_halves": joint.continuation_excluded_censored_halves,
        },
    }
    if win.family == "tree":
        record["win"]["initial_raw_prediction"] = win.model._baseline_prediction.tolist()
        record["win"]["trees"] = [
            [
                {field: node[field].item() for field in predictor.nodes.dtype.names}
                for node in predictor.nodes
            ]
            for group in win.model._predictors
            for predictor in group
        ]
        record["win"]["tree_snapshot_note"] = (
            "Installed scikit-learn node arrays on standardized features; the hash-identified joblib remains the exact serialized model."
        )
    atomic_json(root / "results/model_specification.json", record)
    return record


class Reference:
    """One common continuation, canonicalized only where score independent."""

    def __init__(self, bundle):
        self.half = HalfInningContinuation(bundle.transitions.league_provider(), max_runs=20)
        self.league_win = LeagueWinContinuation(self.half)
        self.bundle = bundle

    @lru_cache(maxsize=None)
    def remaining(self, state):
        if state.bottom and state.inning >= state.scheduled:
            canonical = State(
                9, True, state.d, state.outs, state.bases, 9, False, state.home_bats_first
            )
        else:
            canonical = State(1, False, 0, state.outs, state.bases, 9, False, False)
        return self.half.distribution(canonical)

    @lru_cache(maxsize=None)
    def home(self, state):
        return float(self.bundle.win.predict_state(state))


def representative_queries(cohort):
    """Prespecified state family; no ranking on 2025 outcomes or gains."""
    templates = [
        ("early_control", 3, False, 0, 1, 4),
        ("tied_last_runner_third", 9, True, 0, 1, 4),
        ("down_two_last_runner_third", 9, True, -2, 1, 4),
        ("tied_last_double_play_risk", 9, True, 0, 1, 5),
        ("tied_last_two_outs", 9, True, 0, 2, 4),
        ("visiting_extra_runner_third", 10, False, 0, 1, 4),
        ("tied_last_empty", 9, True, 0, 1, 0),
    ]
    rows = []
    for name, mlbam in sorted(cohort.items()):
        for label, inning, bottom, margin, outs, bases in templates:
            for throws in ("L", "R"):
                rows.append(
                    dict(
                        query_id=f"{mlbam}:{label}:{throws}",
                        hitter_name=name,
                        batter_mlbam=mlbam,
                        state_family=label,
                        inning=inning,
                        bottom=bottom,
                        score_diff=margin,
                        outs=outs,
                        bases=bases,
                        scheduled=9,
                        automatic_runner=True,
                        home_bats_first=False,
                        game_date="2025-01-01",
                        game_id="STANDARDIZED_QUERY",
                        pitcher_id="UNSPECIFIED_PITCHER",
                        throws=throws,
                    )
                )
    return pd.DataFrame(rows)


def _mix(branches, probabilities, selector):
    ids = [str(i) for i, b in enumerate(branches) if selector(b)]
    return conditional_mix(probabilities, ids) if ids else None


def scenario_directions(branches):
    """Whole conditional class mixes, including GDP/weak-contact alternatives."""
    p = {str(i): b.p for i, b in enumerate(branches)}
    ordinary_k = _mix(branches, p, lambda b: b.outcome == "strikeout")
    hr = _mix(branches, p, lambda b: b.outcome == "home_run")
    walk = _mix(branches, p, lambda b: b.outcome == "walk")
    contact = _mix(
        branches,
        p,
        lambda b: (
            b.outcome
            not in {
                "strikeout",
                "strikeout_safe",
                "walk",
                "intentional_walk",
                "hit_by_pitch",
                "interference",
                "non_pa",
                "home_run",
            }
        ),
    )
    weak = _mix(
        branches,
        p,
        lambda b: (
            b.outcome
            in {"out", "fielders_choice", "grounded_into_double_play", "other_double_play"}
            and b.contact_type in {"ground_ball", "popup", "unknown"}
        ),
    )
    gdp = _mix(branches, p, lambda b: b.outcome == "grounded_into_double_play")
    if ordinary_k is None or contact is None:
        raise UnsupportedTransition("No supported ordinary-K donor or contact-recipient law")
    if weak is None:
        raise UnsupportedTransition("No supported weak-contact stress law")

    def direction(donor, recipient):
        return {k: recipient.get(k, 0.0) - donor.get(k, 0.0) for k in p}

    return p, {
        "K_to_contact": direction(ordinary_k, contact),
        "HR_to_contact": direction(hr, contact) if hr else None,
        "BB_to_contact": direction(walk, contact) if walk else None,
        "K_to_weak": direction(ordinary_k, weak),
        "K_to_GDP": direction(ordinary_k, gdp) if gdp else direction(ordinary_k, weak),
    }


def neutral_event_values(bundle, reference):
    """Fixed league event run values, with empirical event-specific state weights.

    The event-value lookup is shared across hitters. Values are
    expected runs gained on a resolved turn, not wOBA or an individual salary
    metric. A branch's context WP already includes this opportunity cost.
    """
    values, weights = {}, {}
    for (outs, bases), counts in bundle.transitions.continuation_counts.items():
        state = State(1, False, 0, int(outs), int(bases), 9, False)
        before = reference.remaining(state).expected_runs
        total = sum(counts.values())
        for branch in bundle.transitions.league_provider()(state):
            after = (
                0.0
                if branch.outs_after == 3
                else reference.remaining(
                    replace(state, outs=branch.outs_after, bases=branch.bases_after)
                ).expected_runs
            )
            weight = total * branch.p
            values[branch.outcome] = values.get(branch.outcome, 0.0) + weight * (
                branch.runs + after - before
            )
            weights[branch.outcome] = weights.get(branch.outcome, 0.0) + weight
    return {key: values[key] / weights[key] for key in values}


def _action_record(value, identity):
    row = dict(identity)
    for field in (
        "evidence_grade",
        "baseline_wp",
        "candidate_wp",
        "gross_wp_gain",
        "explicit_cost_wp",
        "net_wp_gain",
        "neutral_value_change",
        "neutral_offensive_opportunity_cost",
        "interpretation",
    ):
        row[field] = getattr(value, field)
    for label in ("baseline", "candidate"):
        for horizon in ("turn", "half"):
            pmf = getattr(value, f"{label}_{horizon}")
            for k in (0, 1, 2, 3, 4):
                row[f"{label}_{horizon}_p{k}"] = pmf.exact.get(k, 0.0)
            row[f"{label}_{horizon}_p_at_least1"] = pmf.p_at_least_one
            row[f"{label}_{horizon}_mean_runs"] = pmf.expected_runs
            row[f"{label}_{horizon}_tail_probability"] = pmf.tail_probability
            row[f"{label}_{horizon}_tail_first_moment"] = pmf.tail_first_moment
            row[f"{label}_{horizon}_tail_min_runs"] = pmf.tail_min_runs
            row[f"{label}_{horizon}_pmf_json"] = json.dumps(dict(pmf.exact), sort_keys=True)
    for group, contribution in value.wp_contributions_by_turn_runs.items():
        row[f"centered_wp_contribution_{group}"] = contribution
    for label in ("baseline", "candidate"):
        terminal = getattr(value, f"{label}_terminal_play")
        row[f"{label}_terminal_play_p1"] = terminal.p_exactly_one if terminal is not None else None
        row[f"{label}_terminal_play_mean_runs"] = (
            terminal.expected_runs if terminal is not None else None
        )
        row[f"{label}_terminal_play_pmf_json"] = (
            json.dumps(dict(terminal.exact)) if terminal is not None else None
        )
    return row


def compare_continuations(root, bundle, reference, progress=print):
    """Compare both frozen continuation estimators on identical held-out starts."""
    frame = load_model_turns(root, [configuration(root)["evaluation_year"]])
    state_records = frame[list(STATE_COLUMNS)].drop_duplicates().to_dict("records")
    estimates = {}
    for index, row in enumerate(state_records):
        state = state_from_row(row)
        estimate = reference.league_win.estimate(state)
        estimates[tuple(row[c] for c in STATE_COLUMNS)] = estimate
        if (index + 1) % 2000 == 0:
            progress(
                f"Reference continuation: {index + 1}/{len(state_records)} held-out states",
                flush=True,
            )
    keys = list(frame[list(STATE_COLUMNS)].itertuples(index=False, name=None))
    p = np.asarray([estimates[k].probability for k in keys])
    learned = bundle.win.predict_home(frame)
    records = []
    subsets = {
        "all": np.ones(len(frame), bool),
        "late_close": (frame.inning.ge(8) & frame.score_diff.abs().le(3)).to_numpy(),
        "extras": frame.inning.gt(frame.scheduled).to_numpy(),
        "two_outs": frame.outs.eq(2).to_numpy(),
        "double_play_opportunity": (
            frame.outs.le(1) & ((frame.bases.astype(int) & 1) > 0)
        ).to_numpy(),
    }
    for label, mask in subsets.items():
        if mask.any():
            for model, pred in (("stationary_league_reference", p), ("frozen_challenger", learned)):
                metric = binary_metrics(frame.home_win.to_numpy()[mask], pred[mask])
                records.append(
                    {
                        "population": label,
                        "model": model,
                        "n": int(mask.sum()),
                        "log_loss": metric["log_loss"],
                        "brier": metric["brier"],
                    }
                )
    pd.DataFrame(records).to_csv(Path(root) / "results/continuation_comparison.csv", index=False)
    atomic_json(
        Path(root) / "results/continuation_comparison.json",
        {
            "same_heldout_states": True,
            "unique_states": len(estimates),
            "turn_starts": len(frame),
            "max_league_tail_bound": max(e.upper - e.lower for e in estimates.values()),
            "metrics": records,
            "interpretation": "Same frozen 2025 factual starts. League reference pools development complete halves and uses stationary extra cycles; challenger selected on 2024. This comparison does not validate an unobserved action.",
        },
    )


def analyse(root, *, progress=print):
    root = Path(root)
    config = configuration(root)
    results = root / "results"
    bundle = joblib.load(results / "model.joblib")
    cohort = pd.read_parquet(root / "data/processed/cohort_turns.parquet")
    cross = pd.read_csv(root / "data/processed/player_crosswalk.csv")
    ids = cross.set_index("mlbam_id").retro_id
    bats = (
        accepted_turns(cohort[cohort.year.eq(2024)])
        .groupby("batter_mlbam")
        .bats.agg(lambda x: x.mode().iloc[0])
    )
    queries = representative_queries(config["cohort"])
    queries["batter_id"] = queries.batter_mlbam.map(ids)
    queries["bats"] = queries.batter_mlbam.map(bats)
    # Switch hitters bat opposite the specified pitcher; this is known pre-turn.
    queries.loc[queries.bats.eq("B"), "bats"] = queries.loc[queries.bats.eq("B"), "throws"].map(
        {"L": "R", "R": "L"}
    )
    if queries[["batter_id", "bats"]].isna().any().any():
        raise ValueError("Every query hitter requires a verified ID and development stance")
    outcome = bundle.hoa.predict_proba(queries)
    reference = Reference(bundle)
    compare_continuations(root, bundle, reference, progress)
    neutral = neutral_event_values(bundle, reference)
    atomic_json(
        results / "neutral_run_values.json",
        {
            "units": "runs per resolved turn",
            "values": neutral,
            "population": "Frozen development complete non-walk-off halves; empirical base/out mixture",
            "double_counted_in_wp": False,
        },
    )
    actions, frontiers, envelopes, details, unsupported, query_records = [], [], [], [], [], []
    for position, row in enumerate(queries.to_dict("records")):
        state = state_from_row(row)
        identity = {
            k: row[k]
            for k in (
                "query_id",
                "hitter_name",
                "batter_mlbam",
                "batter_id",
                "bats",
                "state_family",
                "throws",
                *STATE_COLUMNS,
            )
        }
        try:
            branches, support = bundle.transitions.predict_branches(
                state, outcome.iloc[position].to_dict(), with_support=True
            )
            p, directions = scenario_directions(branches)
            evaluation = evaluate_details(state, branches, reference.home, reference.remaining)
            metrics = metrics_from_engine(
                list(p),
                evaluation.branch_values,
                {str(i): neutral[b.outcome] for i, b in enumerate(branches)},
            )
        except UnsupportedTransition as exc:
            unsupported.append({**identity, "reason": str(exc)})
            continue
        wp = {k: v.batting_win_probability for k, v in metrics.items()}
        league_wp = {
            str(i): (lambda value: value if state.batting_home else 1 - value)(
                reference.league_win(nxt) if terminal is None else terminal
            )
            for i, b in enumerate(branches)
            for nxt, terminal, _ in [advance(state, b)]
        }
        league_q = sum(p[k] * league_wp[k] for k in p)
        query_records.append(
            {
                **row,
                "baseline_q": evaluation.q_batting,
                "baseline_q_league": league_q,
                "we_prestate": reference.home(state),
                "n_joint_branches": len(branches),
                "support_json": json.dumps(support, sort_keys=True),
            }
        )
        for i, (branch, metric) in enumerate(zip(branches, evaluation.branch_values)):
            branch_record = asdict(branch)
            branch_record["prior_components_json"] = json.dumps(
                branch_record.pop("prior_components")
            )
            details.append(
                {
                    **identity,
                    "branch_id": str(i),
                    **branch_record,
                    "branch_batting_wp": metric.batting_win_probability,
                    "next_state_json": json.dumps(asdict(metric.next_state))
                    if metric.next_state
                    else None,
                    "terminal_home_wp": metric.terminal_home_win,
                    "half_ended": metric.half_ended,
                    "half_run_pmf_json": json.dumps(asdict(metric.half_run_distribution)),
                    "neutral_run_value": neutral[branch.outcome],
                }
            )
        for hr_loss in config["hr_loss_grid"]:
            for bb_loss in config["bb_loss_grid"]:
                if (hr_loss and directions["HR_to_contact"] is None) or (
                    bb_loss and directions["BB_to_contact"] is None
                ):
                    continue
                fixed = {
                    k: hr_loss * (directions["HR_to_contact"] or {}).get(k, 0)
                    + bb_loss * (directions["BB_to_contact"] or {}).get(k, 0)
                    for k in p
                }
                frontier = break_even_frontier(
                    p,
                    directions["K_to_contact"],
                    wp,
                    fixed_delta=fixed,
                    explicit_cost_wp=config["explicit_execution_cost_wp"],
                    threshold=config["practical_threshold_wp"],
                    k_bounds=(0.0, 0.10),
                )
                frontiers.append(
                    {**identity, "hr_loss": hr_loss, "bb_loss": bb_loss, **asdict(frontier)}
                )
        # Fixed predeclared response: 2 percentage points K, .5 point HR.
        # These are probability changes, not estimated effects or optimized doses.
        for spec in response_specs(config):
            scenario = spec.name
            try:
                candidate = spec.candidate(p, directions)
            except ValueError as exc:
                unsupported.append({**identity, "scenario": scenario, "reason": str(exc)})
                continue
            value = evaluate_action(
                p,
                candidate,
                metrics,
                practical_threshold=config["practical_threshold_wp"],
                explicit_cost_wp=spec.explicit_cost_wp,
                evidence_grade="conditional_joint_response_scenario",
            )
            actions.append(
                _action_record(
                    value,
                    {
                        **identity,
                        "scenario": scenario,
                        "k_drop": spec.k_drop,
                        "hr_loss": spec.hr_loss,
                        "bb_loss": spec.bb_loss,
                        "response_version": spec.version,
                        "practical_threshold_wp": config["practical_threshold_wp"],
                        "response_identified": False,
                        "alternative_league_baseline_wp": league_q,
                        "alternative_league_candidate_wp": sum(
                            candidate[k] * league_wp[k] for k in p
                        ),
                        "alternative_league_net_gain_wp": sum(
                            (candidate[k] - p[k]) * league_wp[k] for k in p
                        )
                        - spec.explicit_cost_wp,
                        "contact_replacement": "GDP where structurally supported, otherwise weak contact"
                        if scenario == "double_play_stress"
                        else "weak ground/popup contact"
                        if scenario == "weak_contact"
                        else "baseline conditional non-HR contact",
                        "advancement_assumption": "frozen same-base/out primary/contact joint destinations under common league continuation",
                    },
                )
            )
        bounded = {
            name: direction
            for name, direction in directions.items()
            if name in {"K_to_contact", "HR_to_contact", "BB_to_contact"} and direction is not None
        }
        bounds = {
            name: (
                0.0,
                0.10 if name == "K_to_contact" else 0.02 if name == "HR_to_contact" else 0.005,
            )
            for name in bounded
        }
        try:
            envelope = linear_feasible_envelope(p, wp, bounded, bounds)
            envelopes.append(
                {
                    **identity,
                    "adverse_wp_gain": envelope.adverse_wp_gain,
                    "favorable_wp_gain": envelope.favorable_wp_gain,
                    "interpretation": envelope.interpretation,
                    "adverse_parameters": json.dumps(envelope.adverse_parameters),
                    "favorable_parameters": json.dumps(envelope.favorable_parameters),
                }
            )
        except ValueError as exc:
            unsupported.append({**identity, "scenario": "linear_envelope", "reason": str(exc)})
        if (position + 1) % 54 == 0:
            progress(f"Scored {position + 1}/{len(queries)} standardized queries", flush=True)
    for name, rows in [
        ("queries", query_records),
        ("action_values", actions),
        ("frontiers", frontiers),
        ("response_envelopes", envelopes),
        ("branch_values", details),
        ("unsupported_queries", unsupported),
    ]:
        frame = pd.DataFrame(rows)
        atomic_parquet(frame, results / f"{name}.parquet")
        if name != "branch_values":
            frame.to_csv(results / f"{name}.csv", index=False)
    # Every official eligible start is retained even without a matched pitch.
    # The evidence gate is structural; no hypothetical scenario is deployed.
    ledger = cohort[cohort.year.eq(config["evaluation_year"])].copy()
    ledger["measured_action_counterfactual"] = False
    atomic_parquet(ledger, results / "decisions_2025.parquet")
    capacity_records, capacity_full = [], []
    pitches = pd.concat(
        [pd.read_parquet(root / f"data/processed/pitches_{year}.parquet") for year in (2024, 2025)],
        ignore_index=True,
    )
    pitches = pitches[pitches.reference_game_accepted.eq(True)].copy()
    for hitter, mlbam in sorted(config["cohort"].items()):
        result = assess_capacity(pitches, mlbam, config=CapacityConfig())
        capacity_records.append({"hitter_name": hitter, **result.summary_record()})
        capacity_full.append({"hitter_name": hitter, **result.to_dict()})
    pd.DataFrame(capacity_records).to_csv(results / "capacity.csv", index=False)
    atomic_json(results / "capacity_diagnostics.json", capacity_full)
    profile = (
        cohort.groupby(["year", "hitter_name"], dropna=False)
        .agg(
            turn_starts=("turn_id", "size"),
            eligible_starts=("eligible_start", "sum"),
            completed_pas=("completes_pa", "sum"),
            games=("game_id", "nunique"),
            pitch_linked=("pitch_linked", "sum"),
            incomplete_turns=("completes_pa", lambda x: int((~x).sum())),
            turn_runs=("runs", "sum"),
            terminal_play_runs=("last_play_runs", "sum"),
        )
        .reset_index()
    )
    profile.to_csv(results / "cohort_profiles.csv", index=False)
    cohort.groupby(["year", "primary_outcome", "contact_type"], dropna=False).size().rename(
        "n"
    ).reset_index().to_csv(results / "observed_outcomes.csv", index=False)
    cohort.assign(
        batting_score_diff=np.where(cohort.batting_is_home, cohort.score_diff, -cohort.score_diff)
    ).groupby(
        [
            "year",
            "outs",
            "bases",
            "inning",
            "bottom",
            "score_diff",
            "batting_score_diff",
            "scheduled",
            "automatic_runner",
            "home_bats_first",
        ],
        dropna=False,
    ).size().rename("turn_starts").reset_index().to_csv(
        results / "observed_states.csv", index=False
    )
    from .exposure import analyse_exposure

    analyse_exposure(root)
    ledger = pd.read_parquet(results / "decisions_2025.parquet")
    ledger.groupby(
        ["hitter_name", "eligible_start", "classification", "reason_code"], dropna=False
    ).agg(
        turn_starts=("turn_id", "size"),
        games=("game_id", "nunique"),
        completed_pas=("completes_pa", "sum"),
        pitch_linked=("pitch_linked", "sum"),
        selected_gain_wp=("selected_net_gain_wp", "sum"),
    ).reset_index().to_csv(results / "decisions_by_hitter.csv", index=False)
    pd.DataFrame(
        [
            {
                "threshold_wp": threshold,
                "eligible_turn_starts": int(ledger.eligible_start.sum()),
                "supported_switches": int(
                    (
                        ledger.operational_action.ne("HOA")
                        & ledger.selected_net_gain_wp.gt(threshold)
                    ).sum()
                ),
                "selected_gain_wp": float(
                    ledger.loc[
                        ledger.operational_action.ne("HOA")
                        & ledger.selected_net_gain_wp.gt(threshold),
                        "selected_net_gain_wp",
                    ].sum()
                ),
                "reason": "Unidentified response and plausible no-execution scenario",
            }
            for threshold in config["threshold_curve"]
        ]
    ).to_csv(results / "threshold_curve.csv", index=False)
    action_frame = pd.DataFrame(actions)
    summary = {
        "cohort_hitters": int(cohort.batter_mlbam.nunique()),
        "cohort_turn_starts": len(cohort),
        "evaluation_turn_starts": len(ledger),
        "evaluation_eligible_turn_starts": int(ledger.eligible_start.sum()),
        "evaluation_games": int(ledger.game_id.nunique()),
        "evaluation_completed_pas": int(ledger.completes_pa.sum()),
        "supported_switches": int(ledger.operational_action.ne("HOA").sum()),
        "selected_gain_wp": float(ledger.selected_net_gain_wp.sum()),
        "policy_interpretation": "Natural hitting remains the operational default because intended action and its joint outcome response are not identified in these observations.",
        "standardized_query_count": len(queries),
        "scored_queries": len(query_records),
        "conditional_action_rows": len(actions),
        "conditional_scenario_net_gain_range": [
            float(action_frame.net_wp_gain.min()),
            float(action_frame.net_wp_gain.max()),
        ]
        if len(action_frame)
        else None,
        "conditional_strict_one_run_tradeoffs": int(
            action_frame.interpretation.eq("conditional_one_run_tradeoff").sum()
        )
        if len(action_frame)
        else 0,
        "explicit_execution_cost_wp": config["explicit_execution_cost_wp"],
        "practical_threshold_wp": config["practical_threshold_wp"],
        "continuation_excluded_walkoff_halves": bundle.transitions.continuation_excluded_censored_halves,
        "continuation_complete_halves": bundle.transitions.continuation_complete_halves,
        "terminal_play_horizon": "Observed separately; not imputed from turn totals or used as the one-run target.",
    }
    atomic_json(results / "summary.json", summary)
    from .benchmarks import count_benchmarks

    count_benchmarks(root)
    from .sensitivity import era_sensitivity

    era_sensitivity(root)
    progress(json.dumps(summary, indent=2), flush=True)
    return summary


def manifest(root):
    root = Path(root)
    files = []
    from .release import release_paths

    for path in release_paths(root):
        if path.name in {"run_manifest.json", "release_checks.json"}:
            continue
        entry = {
            "path": path.relative_to(root).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        if path.suffix == ".parquet":
            schema = pq.read_schema(path)
            entry.update(
                rows=pq.read_metadata(path).num_rows,
                schema={field.name: str(field.type) for field in schema},
            )
        files.append(entry)
    versions = {}
    for package in (
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "pyarrow",
        "joblib",
        "matplotlib",
        "requests",
        "threadpoolctl",
    ):
        versions[package] = importlib.metadata.version(package)
    record = {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "dependency_versions": versions,
        "config": configuration(root),
        "files": files,
    }
    atomic_json(root / "results/run_manifest.json", record)
    return record
