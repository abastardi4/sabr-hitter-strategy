"""Paired model-refit uncertainty for the frozen standardized response grid."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import json
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from time import perf_counter
from hashlib import sha256

import joblib
import numpy as np
import pandas as pd

from .responses import response_specs
from .data import atomic_json, atomic_parquet, sha256_file
from .engine import advance
from .models import state_from_row
from .pipeline import configuration, load_model_turns
from .uncertainty import (
    BootstrapConfig,
    RefitScope,
    PairedContrast,
    run_paired_bootstrap,
    frozen_model_refitter,
    SharedGameResampler,
)

_REFITTER = None
_QUERIES = None
_CACHE = None
_RESPONSES = None


def _initialize_worker(root, fingerprint):
    global _REFITTER, _QUERIES, _CACHE, _RESPONSES
    root = Path(root)
    config = configuration(root)
    _RESPONSES = response_specs(config)
    model = joblib.load(root / "results/model.joblib")
    development = load_model_turns(root, config["training_years"] + [config["validation_year"]])
    _QUERIES = pd.read_parquet(root / "results/queries.parquet")
    _REFITTER = frozen_model_refitter(
        model, development, n_threads=config.get("bootstrap_threads_per_worker", 2)
    )
    _CACHE = root / "work/bootstrap" / fingerprint
    _CACHE.mkdir(parents=True, exist_ok=True)


def _compute_draw(index, weights):
    started = perf_counter()
    path = _CACHE / f"draw-{index:04d}.json"
    weights_hash = sha256(json.dumps(weights, sort_keys=True).encode()).hexdigest()
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["weights_sha256"] != weights_hash:
            raise RuntimeError("Cached shared-game multiplicities disagree")
        return (
            {key: PairedContrast(**value) for key, value in saved["values"].items()},
            saved["seconds"],
            saved["support_audit"],
        )
    model = _REFITTER(weights, index)
    audit = {"conditional_cells": 0, "fixed_catalog_fallbacks": []}
    values = evaluate_queries(model, _QUERIES, support_audit=audit, responses=_RESPONSES)
    seconds = perf_counter() - started
    atomic_json(
        path,
        {
            "weights_sha256": weights_hash,
            "seconds": seconds,
            "support_audit": audit,
            "values": {key: asdict(value) for key, value in values.items()},
        },
    )
    return values, seconds, audit


class QueryBatch(dict):
    """Absolute paired values plus explicit partial-support and failure records."""

    def __init__(self):
        super().__init__()
        self.estimates = {}
        self.failures = {}


def cancel_worker_futures(executor, futures):
    """Best-effort cleanup must never replace the original worker exception."""
    for future in futures:
        try:
            future.cancel()
        except Exception:
            pass
    terminate = getattr(executor, "terminate_workers", None)
    if callable(terminate):
        try:
            terminate()
        except Exception:
            pass


def evaluate_queries(bundle, queries, *, support_audit=None, responses=None, explicit_cost_wp=0.0):
    """Score frozen class transfers; isolate infeasibility, preserve unknown levels.

    Every response shares the same conditional law for a given class. Only exact
    unchanged mass by design may cancel a missing law. Absolute-value bootstrap
    callers still fail visibly if a required paired value cannot be computed.
    """
    from .responses import response_specs
    from .contrasts import supported_contrast
    from .models import UnsupportedTransition

    specs = (
        tuple(responses)
        if responses is not None
        else response_specs({"explicit_execution_cost_wp": explicit_cost_wp})
    )
    if len({x.name for x in specs}) != len(specs):
        raise ValueError("duplicate response names")
    probabilities = bundle.hoa.predict_proba(queries)
    states = [state_from_row(row) for row in queries.to_dict("records")]
    conditional, successors = {}, {}
    for position, state in enumerate(states):
        for key, probability in probabilities.iloc[position].items():
            if probability <= 0 or (state, key) in conditional:
                continue
            try:
                law, support = bundle.transitions.conditional_branches(
                    state, key, with_support=True
                )
            except UnsupportedTransition:
                conditional[state, key] = None
                continue
            if support_audit is not None:
                support_audit["conditional_cells"] += 1
                if support["prior_source"].startswith("fixed_uniform_prior"):
                    support_audit["fixed_catalog_fallbacks"].append(
                        {"state": asdict(state), "outcome_key": key, **support}
                    )
            rows = []
            for branch in law:
                nxt, terminal, _ = advance(state, branch)
                rows.append((branch.p, nxt, terminal))
                if nxt is not None:
                    successors[nxt] = None
            conditional[state, key] = rows
    next_states = list(successors)
    if next_states:
        frame = pd.DataFrame(
            [
                dict(
                    inning=s.inning,
                    bottom=s.bottom,
                    score_diff=s.d,
                    outs=s.outs,
                    bases=s.bases,
                    scheduled=s.scheduled,
                    automatic_runner=s.auto,
                    home_bats_first=s.home_bats_first,
                    game_date="2025-01-01",
                )
                for s in next_states
            ]
        )
        successors = dict(zip(next_states, bundle.win.predict_home(frame)))
    class_value = {}
    for (state, key), rows in conditional.items():
        if rows is None:
            continue
        home = sum(
            p * (terminal if terminal is not None else successors[nxt]) for p, nxt, terminal in rows
        )
        class_value[state, key] = home if state.batting_home else 1 - home
    result = QueryBatch()
    for position, row in enumerate(queries.to_dict("records")):
        state = states[position]
        q = probabilities.iloc[position]
        primary = q.index.to_series().str.split("|", regex=False).str[0]
        contact = q.index.to_series().str.split("|", regex=False).str[1]

        def mix(mask):
            mass = float(q[mask.to_numpy()].sum())
            return (
                {key: (float(q[key]) / mass if mask[key] else 0.0) for key in q.index}
                if mass > 0
                else None
            )

        k = mix(primary.eq("strikeout"))
        hr = mix(primary.eq("home_run"))
        bb = mix(primary.eq("walk"))
        natural = mix(
            ~primary.isin(
                [
                    "strikeout",
                    "strikeout_safe",
                    "walk",
                    "intentional_walk",
                    "hit_by_pitch",
                    "interference",
                    "non_pa",
                    "home_run",
                ]
            )
        )
        weak = mix(
            primary.isin(
                ["out", "fielders_choice", "grounded_into_double_play", "other_double_play"]
            )
            & contact.isin(["ground_ball", "popup", "unknown"])
        )
        gdp = mix(primary.eq("grounded_into_double_play")) or weak

        def direction(donor, recipient):
            return (
                {key: recipient[key] - donor[key] for key in q.index}
                if donor is not None and recipient is not None
                else None
            )

        directions = {
            "K_to_contact": direction(k, natural),
            "HR_to_contact": direction(hr, natural),
            "BB_to_contact": direction(bb, natural),
            "K_to_weak": direction(k, weak),
            "K_to_GDP": direction(k, gdp),
        }
        p = q.to_dict()
        values = {key: class_value.get((state, key)) for key in q.index}
        for spec in specs:
            identity = f"{row['query_id']}::{spec.name}"
            try:
                candidate = spec.candidate(p, directions)
                delta = spec.delta(directions)
            except ValueError as exc:
                result.failures[identity] = {
                    "status": "infeasible_response",
                    "reason": str(exc),
                    "response": spec.record(),
                }
                continue
            estimate = supported_contrast(
                p,
                candidate,
                values,
                values,
                shared_law_keys=p,
                unchanged_by_design=[key for key in p if delta[key] == 0.0],
                delta_by_design=delta,
                value_bounds=(0.0, 1.0),
                explicit_cost_wp=spec.explicit_cost_wp,
            )
            result.estimates[identity] = estimate
            if estimate.baseline_supported and estimate.candidate_supported:
                result[identity] = PairedContrast(
                    estimate.baseline_value, estimate.candidate_value, spec.explicit_cost_wp
                )
    return result


def run(root, *, draws=None):
    root = Path(root)
    config = configuration(root)
    bundle = joblib.load(root / "results/model.joblib")
    queries = pd.read_parquet(root / "results/queries.parquet")
    development = load_model_turns(root, config["training_years"] + [config["validation_year"]])
    test = pd.read_parquet(root / "data/processed/games_2025.parquet", columns=["game_id"])
    specs = response_specs(config)
    frozen = {
        f"{row.query_id}::{spec.name}": {
            "query_id": row.query_id,
            **spec.record(),
            "unit": "wp_per_turn",
            "estimation_cutoff": "2024-12-31",
            "evaluation_start": "2025-01-01",
        }
        for row in queries.itertuples(index=False)
        for spec in specs
    }
    n_draws = draws or config["bootstrap_draws"]
    settings = BootstrapConfig(
        draws=n_draws,
        minimum_successful_draws=n_draws,
        seed=config["seed"],
        practical_threshold_wp=config["practical_threshold_wp"],
        failure_policy="raise",
    )
    scope = RefitScope(
        structural_assumptions=(
            "declared_joint_outcome_response",
            "common_reference_continuation",
            "frozen_development_observed_legal_support_catalog",
            "uniform_catalog_prior_when_resampled_parent_is_empty",
        )
    )

    def progress(record):
        print(
            f"Paired refits {record['completed']}/{record['configured']}; {record['elapsed_seconds']:.1f}s",
            flush=True,
        )

    workers = min(config.get("bootstrap_workers", 1), n_draws)
    print(f"Preparing {workers} independent exact fixed-family refit workers", flush=True)
    sampler = SharedGameResampler(
        {"joint_models": development},
        evaluation_game_ids=test.game_id.unique(),
        evaluation_start="2025-01-01",
    )
    runtimes = {}
    support_audits = {}
    dependencies = [
        root / "results/model.joblib",
        root / "results/queries.parquet",
        root / "config.json",
        *[
            root / "src/sabr_strategy" / name
            for name in (
                "bootstrap.py",
                "engine.py",
                "uncertainty.py",
                "responses.py",
                "contrasts.py",
            )
        ],
        *sorted((root / "src/sabr_strategy/models").glob("*.py")),
        *sorted((root / "data/processed").glob("turns_*.parquet")),
    ]
    fingerprint = sha256(
        json.dumps(
            {p.relative_to(root).as_posix(): sha256_file(p) for p in dependencies}, sort_keys=True
        ).encode()
    ).hexdigest()
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_initialize_worker,
        initargs=(str(root.resolve()), fingerprint),
    ) as executor:
        samples = list(sampler.samples(settings))
        futures = {
            sample.draw_index: executor.submit(
                _compute_draw, sample.draw_index, dict(sample.game_weights)
            )
            for sample in samples
        }
        expected = {sample.draw_index: dict(sample.game_weights) for sample in samples}

        def retrieve(weights, index):
            if dict(weights) != expected[index]:
                raise RuntimeError("Parallel and recorded shared-game resamples disagree")
            try:
                values, seconds, audit = futures[index].result()
            except BaseException:
                cancel_worker_futures(executor, futures.values())
                raise
            runtimes[index] = seconds
            support_audits[index] = audit
            return values

        output = run_paired_bootstrap(
            {"joint_models": development},
            retrieve,
            lambda contrasts, index: contrasts,
            frozen,
            config=settings,
            scope=scope,
            evaluation_game_ids=test.game_id.unique(),
            evaluation_start="2025-01-01",
            progress=progress,
        )
    atomic_parquet(output.draw_frame(), root / "results/uncertainty_draws.parquet")
    diagnostics = output.to_dict(include_draws=False)
    diagnostics["parallel_execution"] = {
        "workers": workers,
        "threads_per_worker": config.get("bootstrap_threads_per_worker", 2),
        "worker_draw_seconds": runtimes,
        "tree_resampling": "Expanded integral observation multiplicities preserve quantile binning and leaf-row semantics",
    }
    diagnostics["support_prior_audits"] = support_audits
    atomic_json(root / "results/uncertainty_diagnostics.json", diagnostics)
    rows = []
    for key, interval in output.intervals.items():
        query, scenario = key.split("::")
        rows.append(
            {
                "query_id": query,
                "scenario": scenario,
                **interval["net"],
                "uncertainty_kind": output.uncertainty_kind,
                "robust_lower_including_null": interval["robust_net_lower_including_null"],
                "deployable": False,
            }
        )
    intervals = pd.DataFrame(rows)
    intervals.to_csv(root / "results/uncertainty_intervals.csv", index=False)
    summary = {
        "configured_draws": n_draws,
        "completed_draws": len(output.records),
        "failed_draws": len(output.failures),
        "uncertainty_kind": output.uncertainty_kind,
        "identified_outcome_response": False,
        "action_intent_observed": False,
        "null_response_plausible": True,
        "operational_gain_wp": 0.0,
        "n_frozen_query_scenarios": len(frozen),
        "runtime_seconds": output.runtime_seconds,
        "n_independent_development_games": output.resampling["n_independent_games"],
        "estimated_components_refit": list(scope.refitted_components),
        "unstable_interval_rows": int(intervals.additional_draws_needed.sum()),
        "interpretation": "Paired game-level refits quantify sampling variation of fixed conditional scenarios; intervals do not identify an unobserved action response. Signed losses remain in the draws. No-execution remains credible and all operational increments are zero.",
    }
    atomic_json(root / "results/uncertainty_summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return summary
