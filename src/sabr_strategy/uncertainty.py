"""Shared-game paired refits for previously frozen, explicitly defined scenarios.

Refitting estimated natural-outcome, joint-transition and continuation models
quantifies their sampling variation. It does not identify an unobserved action
or its response. These two sources of uncertainty remain separate in outputs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from hashlib import sha256
import json
from math import isfinite, sqrt
from time import perf_counter
from types import MappingProxyType
from typing import Callable, Iterator, Mapping, Sequence

import numpy as np
import pandas as pd


MODEL_COMPONENTS = (
    "hoa_count_prior",
    "hoa_player_context",
    "opponent_history",
    "joint_transitions",
    "same_half_continuation",
    "win_feature_scaling",
    "win_model",
)


def _fingerprint(value: object) -> str:
    return sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


@dataclass(frozen=True)
class BootstrapConfig:
    draws: int = 200
    seed: int = 20261217
    confidence_level: float = 0.95
    stratify_by_calendar_year: bool = True
    minimum_successful_draws: int = 200
    quantile_stability_tolerance_wp: float = 0.001
    practical_threshold_wp: float = 0.003
    failure_policy: str = "record"

    def __post_init__(self) -> None:
        if isinstance(self.draws, bool) or self.draws < 2 or self.minimum_successful_draws < 2:
            raise ValueError("at least two configured/successful draws are required")
        if self.minimum_successful_draws > self.draws:
            raise ValueError("minimum successful draws exceeds configured draws")
        if (
            not 0 < self.confidence_level < 1
            or not isfinite(self.quantile_stability_tolerance_wp)
            or self.quantile_stability_tolerance_wp < 0
            or not isfinite(self.practical_threshold_wp)
            or self.practical_threshold_wp < 0
        ):
            raise ValueError("invalid confidence level or quantile stability tolerance")
        if self.failure_policy not in ("record", "raise"):
            raise ValueError("failure_policy must be record or raise")
        if self.seed < 0:
            raise ValueError("seed must be nonnegative")


@dataclass(frozen=True)
class RefitScope:
    estimated_components: tuple[str, ...] = MODEL_COMPONENTS
    refitted_components: tuple[str, ...] = MODEL_COMPONENTS
    action_intent_observed: bool = False
    outcome_response_identified: bool = False
    null_response_plausible: bool = True
    structural_assumptions: tuple[str, ...] = (
        "declared_joint_outcome_response",
        "common_reference_continuation",
    )

    def __post_init__(self) -> None:
        if not self.estimated_components or len(set(self.estimated_components)) != len(
            self.estimated_components
        ):
            raise ValueError("estimated components must be explicit and unique")
        if len(set(self.refitted_components)) != len(self.refitted_components):
            raise ValueError("refitted components must be unique")
        if not set(self.refitted_components) <= set(self.estimated_components):
            raise ValueError("refitted component is absent from declared estimated stages")
        if not self.outcome_response_identified and not self.null_response_plausible:
            raise ValueError("an unidentified response must retain the no-execution/null scenario")

    @property
    def missing_refits(self) -> tuple[str, ...]:
        return tuple(x for x in self.estimated_components if x not in self.refitted_components)

    @property
    def uncertainty_kind(self) -> str:
        if self.missing_refits:
            return "conditional_partial_refit_bootstrap"
        if self.action_intent_observed and self.outcome_response_identified:
            return "paired_full_pipeline_bootstrap"
        return "conditional_model_based_scenario_bootstrap"


@dataclass(frozen=True)
class GameResample:
    draw_index: int
    draw_id: str
    game_weights: Mapping[str, int]
    multiplicity_sha256: str
    n_games: int
    n_distinct_selected_games: int
    stratum_game_counts: Mapping[str, int]


def game_weights_for_rows(frame: pd.DataFrame, weights: Mapping[str, int]) -> np.ndarray:
    """Use the same canonical game multiplicity for every linked row/stage."""
    if "game_id" not in frame or frame.game_id.isna().any():
        raise ValueError("non-null canonical game IDs are required")
    mapped = frame.game_id.astype(str).map(weights)
    if mapped.isna().any() or not np.isfinite(mapped).all() or (mapped < 0).any():
        raise ValueError("one shared weight is required for every canonical game")
    return mapped.to_numpy(float)


class SharedGameResampler:
    """A single game universe, shared across all estimated data sources/stages.

    A frame may use a historical subset, but any overlapping game receives the
    identical multiplicity. Calendar-year strata preserve the declared period
    composition; no class/outcome-dependent resampling or retries are used.
    """

    def __init__(
        self,
        training_frames: Mapping[str, pd.DataFrame],
        *,
        evaluation_game_ids: Sequence[str] = (),
        evaluation_start: str | None = None,
        game_strata: Mapping[str, str] | None = None,
        stratify_by_calendar_year: bool = True,
    ):
        if not training_frames:
            raise ValueError("named training-stage populations are required")
        dates: dict[str, pd.Timestamp] = {}
        stage_games = {}
        self.stage_row_counts = {}
        for stage, frame in training_frames.items():
            if not stage or frame.empty or not {"game_id", "game_date"} <= set(frame):
                raise ValueError("each named training stage needs nonempty games and dates")
            if frame.game_id.isna().any():
                raise ValueError("null canonical game identity")
            available = pd.to_datetime(frame.game_date, errors="raise")
            if "completion_date" in frame:
                completion = pd.to_datetime(frame.completion_date, errors="raise")
                if completion.isna().any():
                    raise ValueError("missing completion date for an explicitly dated stage")
                available = pd.concat([available, completion], axis=1).max(axis=1)
            if available.isna().any():
                raise ValueError("null label-availability date")
            per_game = (
                pd.DataFrame({"game": frame.game_id.astype(str), "available": available})
                .groupby("game")
                .available.max()
            )
            for game, date in per_game.items():
                if game in dates and dates[game] != date:
                    raise ValueError("linked stages disagree about a game's availability date")
                dates[game] = date
            stage_games[stage] = frozenset(per_game.index)
            self.stage_row_counts[stage] = int(len(frame))
        self.game_ids = tuple(sorted(dates))
        if len(self.game_ids) < 2:
            raise ValueError("game-level uncertainty requires at least two independent games")
        if set(self.game_ids) & set(map(str, evaluation_game_ids)):
            raise ValueError("an evaluation game appears in a training stage")
        if evaluation_start is not None and max(dates.values()) >= pd.Timestamp(evaluation_start):
            raise ValueError("training history is unavailable before evaluation begins")
        if game_strata is not None:
            if set(game_strata) != set(self.game_ids) or any(
                not isinstance(v, str) or not v for v in game_strata.values()
            ):
                raise ValueError("explicit game strata must cover the complete common universe")
            strata = dict(game_strata)
        else:
            strata = {
                g: str(dates[g].year) if stratify_by_calendar_year else "all" for g in self.game_ids
            }
        self.strata = {
            name: tuple(g for g in self.game_ids if strata[g] == name)
            for name in sorted(set(strata.values()))
        }
        self.stage_games = stage_games
        self.availability_start = min(dates.values()).isoformat()
        self.availability_end = max(dates.values()).isoformat()
        self.universe_sha256 = _fingerprint(
            {
                "games": self.game_ids,
                "strata": strata,
                "stage_games": {k: sorted(v) for k, v in stage_games.items()},
            }
        )

    def samples(self, config: BootstrapConfig) -> Iterator[GameResample]:
        # Independent SeedSequence children allow deterministic restarts and do
        # not advance the process-global random-number generator.
        children = np.random.SeedSequence(config.seed).spawn(config.draws)
        for index, child in enumerate(children):
            rng = np.random.default_rng(child)
            weights = dict.fromkeys(self.game_ids, 0)
            stratum_counts = {}
            for name, games in self.strata.items():
                counts = rng.multinomial(len(games), np.full(len(games), 1 / len(games)))
                for game, count in zip(games, counts):
                    weights[game] = int(count)
                stratum_counts[name] = len(games)
            yield GameResample(
                index,
                f"game-bootstrap:{index:04d}",
                MappingProxyType(weights),
                _fingerprint(weights),
                len(self.game_ids),
                sum(w > 0 for w in weights.values()),
                MappingProxyType(stratum_counts),
            )

    def metadata(self) -> dict:
        return {
            "n_independent_games": len(self.game_ids),
            "stage_row_counts": dict(self.stage_row_counts),
            "stage_game_counts": {k: len(v) for k, v in self.stage_games.items()},
            "stratum_game_counts": {k: len(v) for k, v in self.strata.items()},
            "availability_start": self.availability_start,
            "availability_end": self.availability_end,
            "universe_sha256": self.universe_sha256,
            "resampling_unit": "canonical_game",
            "resampling_law": "stratified_multinomial_game_multiplicities",
        }


@dataclass(frozen=True)
class PairedContrast:
    """Values of the same frozen plan and HOA under the same sampled models."""

    baseline_value: float
    candidate_value: float
    explicit_cost_wp: float = 0.0
    unit: str = "wp_per_turn"

    def __post_init__(self) -> None:
        if (
            not all(
                isfinite(x)
                for x in (self.baseline_value, self.candidate_value, self.explicit_cost_wp)
            )
            or self.explicit_cost_wp < 0
        ):
            raise ValueError("finite paired values and a nonnegative explicit cost are required")
        if self.unit not in ("wp_per_turn", "wp_sum"):
            raise ValueError("declare per-turn WP or a fixed-population WP sum")
        if self.unit == "wp_per_turn" and not all(
            0 <= x <= 1 for x in (self.baseline_value, self.candidate_value)
        ):
            raise ValueError("per-turn win probabilities must be in [0, 1]")

    @property
    def gross_gain(self) -> float:
        return self.candidate_value - self.baseline_value

    @property
    def net_gain(self) -> float:
        return self.gross_gain - self.explicit_cost_wp


def _interval(values: Sequence[float], config: BootstrapConfig) -> dict:
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("finite signed bootstrap contrasts required")
    alpha = (1 - config.confidence_level) / 2
    lower, upper = np.quantile(values, [alpha, 1 - alpha])
    se_p = sqrt(alpha * (1 - alpha) / len(values))
    lower_range = np.quantile(values, [max(0, alpha - 1.96 * se_p), min(1, alpha + 1.96 * se_p)])
    checkpoints = sorted(set(n for n in (50, 100, 200, len(values)) if 2 <= n <= len(values)))
    history = [
        {
            "draws": n,
            "mean": float(values[:n].mean()),
            "lower": float(np.quantile(values[:n], alpha)),
            "upper": float(np.quantile(values[:n], 1 - alpha)),
        }
        for n in checkpoints
    ]
    drift = (
        max(abs(history[-1][k] - history[-2][k]) for k in ("lower", "upper"))
        if len(history) > 1
        else None
    )
    mc_half_width = float((lower_range[1] - lower_range[0]) / 2)
    stable = (
        len(values) >= config.minimum_successful_draws
        and drift is not None
        and drift <= config.quantile_stability_tolerance_wp
        and mc_half_width <= config.quantile_stability_tolerance_wp
    )
    unresolved = bool(lower_range[0] <= config.practical_threshold_wp <= lower_range[1])
    return {
        "decision_boundary_unresolved": unresolved,
        "lower_bound_above_threshold": bool(lower > config.practical_threshold_wp),
        "practical_threshold_wp": config.practical_threshold_wp,
        "mean": float(values.mean()),
        "lower": float(lower),
        "upper": float(upper),
        "confidence_level": config.confidence_level,
        "n_successful_draws": len(values),
        "fraction_negative": float((values < 0).mean()),
        "mean_negative_part": float(np.minimum(values, 0).mean()),
        "mean_monte_carlo_se": float(values.std(ddof=1) / sqrt(len(values)))
        if len(values) > 1
        else None,
        "lower_quantile_monte_carlo_range": list(map(float, lower_range)),
        "quantile_checkpoint_history": history,
        "last_quantile_checkpoint_drift": drift,
        "quantiles_stable_at_configured_tolerance": stable,
        "additional_draws_needed": not stable or unresolved,
    }


@dataclass
class BootstrapResult:
    configuration: dict
    refit_scope: dict
    resampling: dict
    frozen_scenarios: dict
    frozen_scenarios_sha256: str
    records: list[dict]
    failures: list[dict]
    intervals: dict
    status: str
    uncertainty_kind: str
    runtime_seconds: float

    def to_dict(self, *, include_draws: bool = True) -> dict:
        result = asdict(self)
        if not include_draws:
            result.pop("records")
        return result

    def draw_frame(self) -> pd.DataFrame:
        rows = []
        for record in self.records:
            for scenario, value in record["values"].items():
                rows.append(
                    {
                        "draw_id": record["draw_id"],
                        "scenario_id": scenario,
                        "multiplicity_sha256": record["multiplicity_sha256"],
                        **value,
                    }
                )
        return pd.DataFrame(rows)

    def as_scenario_draws(self, scenario_id: str):
        """Adapter for conservative capacity.evaluate_frozen_plan accounting."""
        from .capacity import ScenarioDraws

        if scenario_id not in self.intervals:
            raise ValueError("unknown/failed scenario")
        if not self.records:
            raise ValueError("no paired draw survived")
        costs = [r["values"][scenario_id]["explicit_cost_wp"] for r in self.records]
        if any(c != costs[0] for c in costs):
            raise ValueError("ScenarioDraws adapter requires a fixed declared cost")
        kind = self.uncertainty_kind if self.status == "complete" else "incomplete_refit_bootstrap"
        return ScenarioDraws(
            scenario_id,
            tuple(r["draw_id"] for r in self.records),
            tuple(r["values"][scenario_id]["gross_gain"] for r in self.records),
            costs[0],
            kind,
        )


def run_paired_bootstrap(
    training_frames: Mapping[str, pd.DataFrame],
    refit: Callable[[Mapping[str, int], int], object],
    evaluate: Callable[[object, int], Mapping[str, PairedContrast]],
    frozen_scenarios: Mapping[str, Mapping],
    *,
    config: BootstrapConfig | None = None,
    scope: RefitScope | None = None,
    evaluation_game_ids: Sequence[str] = (),
    evaluation_start: str | None = None,
    game_strata: Mapping[str, str] | None = None,
    progress: Callable[[dict], None] | None = None,
) -> BootstrapResult:
    """Refit shared paired draws and evaluate exactly the same named alternatives.

    `evaluate` must not choose a different action inside each replicate. Values
    may be negative after differencing; no zero/max truncation is performed.
    Failures are recorded without replacement or outcome-dependent retries.
    Any failure makes resulting intervals diagnostic and ineligible for a
    full-pipeline promotion claim.
    """
    config, scope = config or BootstrapConfig(), scope or RefitScope()
    if not frozen_scenarios or any(
        not k or not isinstance(k, str) or not isinstance(v, Mapping)
        for k, v in frozen_scenarios.items()
    ):
        raise ValueError("nonempty frozen scenario definitions are required")
    # A canonical JSON copy prevents the caller from redefining the action
    # through the callback's object references and gives outputs a stable ID.
    definitions = json.loads(json.dumps(frozen_scenarios, sort_keys=True, allow_nan=False))
    definition_hash = _fingerprint(definitions)
    sampler = SharedGameResampler(
        training_frames,
        evaluation_game_ids=evaluation_game_ids,
        evaluation_start=evaluation_start,
        game_strata=game_strata,
        stratify_by_calendar_year=config.stratify_by_calendar_year,
    )
    records, failures = [], []
    cost_and_units = {}
    started = perf_counter()
    for sample in sampler.samples(config):
        step_start = perf_counter()
        try:
            fitted = refit(sample.game_weights, sample.draw_index)
            contrasts = evaluate(fitted, sample.draw_index)
            if set(contrasts) != set(definitions):
                raise ValueError("every replicate must evaluate the identical frozen scenario keys")
            if _fingerprint(frozen_scenarios) != definition_hash:
                raise ValueError("frozen scenario definitions changed during evaluation")
            values = {}
            for key in definitions:
                contrast = contrasts[key]
                if not isinstance(contrast, PairedContrast):
                    raise ValueError(
                        "evaluator must return paired baseline/candidate values, not optimized maxima"
                    )
                specification = (contrast.explicit_cost_wp, contrast.unit)
                if key in cost_and_units and cost_and_units[key] != specification:
                    raise ValueError(
                        "a frozen scenario's declared cost or unit changed across draws"
                    )
                cost_and_units[key] = specification
                values[key] = {
                    **asdict(contrast),
                    "gross_gain": contrast.gross_gain,
                    "net_gain": contrast.net_gain,
                }
            records.append(
                {
                    "draw_id": sample.draw_id,
                    "draw_index": sample.draw_index,
                    "multiplicity_sha256": sample.multiplicity_sha256,
                    "n_distinct_selected_games": sample.n_distinct_selected_games,
                    "duration_seconds": perf_counter() - step_start,
                    "values": values,
                }
            )
        except Exception as exc:
            failure = {
                "draw_id": sample.draw_id,
                "draw_index": sample.draw_index,
                "multiplicity_sha256": sample.multiplicity_sha256,
                "exception_type": type(exc).__name__,
                "message": str(exc),
                "duration_seconds": perf_counter() - step_start,
            }
            failures.append(failure)
            if config.failure_policy == "raise":
                raise
        if progress is not None:
            progress(
                {
                    "draw_index": sample.draw_index,
                    "completed": len(records),
                    "failed": len(failures),
                    "configured": config.draws,
                    "elapsed_seconds": perf_counter() - started,
                }
            )
    intervals = {}
    complete = not failures and len(records) == config.draws
    for key in definitions:
        if not records:
            break
        gross = _interval([r["values"][key]["gross_gain"] for r in records], config)
        net = _interval([r["values"][key]["net_gain"] for r in records], config)
        intervals[key] = {
            "gross": gross,
            "net": net,
            "uncertainty_kind": scope.uncertainty_kind,
            "interval_status": "complete_paired_refits"
            if complete
            else "diagnostic_only_due_to_failed_refits",
            "response_identified": scope.outcome_response_identified,
            "null_response_plausible": scope.null_response_plausible,
            "null_response_net_interval": {"mean": 0.0, "lower": 0.0, "upper": 0.0}
            if scope.null_response_plausible
            else None,
            "robust_net_lower_including_null": min(net["lower"], 0.0)
            if scope.null_response_plausible
            else net["lower"],
            "operational_increment_without_supported_response": 0.0,
            "sufficient_for_promotion": bool(
                complete
                and not scope.missing_refits
                and scope.action_intent_observed
                and scope.outcome_response_identified
                and not scope.null_response_plausible
                and net["quantiles_stable_at_configured_tolerance"]
                and net["lower"] > config.practical_threshold_wp
            ),
        }
    result_kind = scope.uncertainty_kind if complete else "incomplete_refit_bootstrap"
    return BootstrapResult(
        asdict(config),
        {**asdict(scope), "missing_refits": list(scope.missing_refits)},
        sampler.metadata(),
        definitions,
        definition_hash,
        records,
        failures,
        intervals,
        "complete" if complete else "incomplete_refits",
        result_kind,
        perf_counter() - started,
    )


def frozen_model_specification(bundle: object) -> dict:
    """Hyperparameters/taxonomy that must not be reselected in a replicate."""
    win, hoa, transition = bundle.win, bundle.hoa, bundle.transitions
    return {
        "win": {name: getattr(win, name) for name in ("family", "l2", "max_iter", "n_threads")},
        "hoa": {
            name: getattr(hoa, name) for name in ("pooling_strength", "contextual", "history_years")
        },
        "transition": {"prior_strength": transition.prior_strength},
        "outcomes": list(hoa.outcomes),
    }


def frozen_model_refitter(
    bundle: object, development: pd.DataFrame, *, n_threads: int | None = None
):
    """Prepare a fixed-hyperparameter model refitter without reselection.

    Uses an optimized prepared refitter when models.py supplies one; otherwise
    delegates to the explicit refit_frozen_models hook. The chosen model family
    is preserved even if another family would be faster in the bootstrap.
    """
    from . import models

    expected = frozen_model_specification(bundle)
    if n_threads is not None:
        if n_threads < 1:
            raise ValueError("positive model thread count required")
        expected["win"]["n_threads"] = n_threads
    if hasattr(models, "prepare_frozen_refitter"):
        prepared = models.prepare_frozen_refitter(
            bundle, development, n_threads=n_threads or bundle.win.n_threads
        )

        def function(weights, index):
            return prepared.refit(weights, draw_index=index)
    elif hasattr(models, "PreparedFrozenRefitter"):
        prepared = models.PreparedFrozenRefitter(
            bundle, development, n_threads=n_threads or bundle.win.n_threads
        )
        function = prepared.fit if hasattr(prepared, "fit") else prepared
    else:

        def function(weights, index):
            return models.refit_frozen_models(
                bundle,
                development,
                game_weights=weights,
                n_threads=n_threads or bundle.win.n_threads,
            )

    def refit(weights, draw_index):
        fitted = function(weights, draw_index)
        if frozen_model_specification(fitted) != expected:
            raise ValueError("bootstrap refit changed selected hyperparameters or target taxonomy")
        return fitted

    return refit
