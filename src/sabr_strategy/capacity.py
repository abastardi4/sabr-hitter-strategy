"""Directional mechanics descriptions and conservative frozen-plan accounting.

Count-dependent mechanics are observational behavior, not strategy assignments.
This module keeps execution evidence separate from an identified outcome
response.  Neither a count contrast nor a mechanical change permits promotion
of a hypothetical probability shift into an empirical policy effect.
"""

from __future__ import annotations
from dataclasses import asdict, dataclass, field
from math import isfinite, sqrt
from typing import Mapping, Sequence
import numpy as np
import pandas as pd

MECHANICS = ("bat_speed", "swing_length", "attack_angle")
UNITS = {"bat_speed": "mph", "swing_length": "feet", "attack_angle": "degrees"}
SWINGS = {
    "swinging_strike",
    "swinging_strike_blocked",
    "foul",
    "foul_tip",
    "hit_into_play",
    "foul_bunt",
    "missed_bunt",
    "bunt_foul_tip",
}
MISSES = {"swinging_strike", "swinging_strike_blocked", "missed_bunt"}
FAMILIES = {
    **{x: "fastball" for x in ("FF", "SI", "FC", "FA")},
    **{x: "breaking" for x in ("SL", "CU", "KC", "CS", "SV", "ST", "KN")},
    **{x: "offspeed" for x in ("CH", "FS", "FO", "SC", "EP")},
}


@dataclass(frozen=True)
class CapacityConfig:
    """Predeclared descriptive-support cutoffs; never estimated on evaluation."""

    minimum_swings_per_group: int = 50
    minimum_tracked_per_bin: int = 2
    minimum_games: int = 10
    minimum_effective_sample_size: float = 30.0
    minimum_common_support_fraction: float = 0.3
    maximum_tracking_missing_fraction: float = 0.4
    maximum_absolute_standardized_difference: float = 0.25
    maximum_relative_weight: float = 10.0
    bootstrap_replicates: int = 300
    interval_level: float = 0.9
    seed: int = 42
    directions: Mapping[str, int] = field(default_factory=lambda: {m: -1 for m in MECHANICS})

    def __post_init__(self) -> None:
        if set(self.directions) != set(MECHANICS) or any(
            (d not in (-1, 1) for d in self.directions.values())
        ):
            raise ValueError("declare one signed direction for every joint mechanic")
        if self.bootstrap_replicates < 50 or not 0 < self.interval_level < 1:
            raise ValueError("invalid bootstrap/interval configuration")
        if min(self.minimum_swings_per_group, self.minimum_tracked_per_bin, self.minimum_games) < 1:
            raise ValueError("support counts must be positive")
        for fraction in (
            self.minimum_common_support_fraction,
            self.maximum_tracking_missing_fraction,
        ):
            if not 0 <= fraction <= 1:
                raise ValueError("support/missingness limits must be fractions")


@dataclass(frozen=True)
class MetricContrast:
    two_strike_minus_early: float
    lower: float
    upper: float
    desired_direction: int
    unit: str

    @property
    def direction_supported(self) -> bool:
        return self.upper < 0 if self.desired_direction < 0 else self.lower > 0


@dataclass(frozen=True)
class PeriodEvidence:
    period: str
    first_date: str | None
    last_date: str | None
    n_pitch_opportunities: int
    n_turns: int
    n_games: int
    n_swings_early: int
    n_swings_two_strike: int
    n_tracked_early: int
    n_tracked_two_strike: int
    common_support_fraction_early: float
    common_support_fraction_two_strike: float
    effective_sample_size_early: float
    effective_sample_size_two_strike: float
    tracking_missing_fraction_early: float | None
    tracking_missing_fraction_two_strike: float | None
    missingness_by_result: Mapping[str, Mapping[str, float | int | None]]
    maximum_relative_weight: float | None
    balance_before: Mapping[str, float | None]
    balance_after: Mapping[str, float | None]
    contrasts: Mapping[str, MetricContrast]
    joint_desired_direction_bootstrap_fraction: float | None
    mechanics_supported: bool
    reason_codes: tuple[str, ...]
    uncertainty_kind: str = "game_block_bootstrap_conditional_on_fixed_matching_weights"
    support_details: Mapping[str, float | int | None] = field(default_factory=dict)


@dataclass(frozen=True)
class CapacityAssessment:
    hitter_id: int
    development_end: str
    validation_start: str
    development: PeriodEvidence
    development_first_window: PeriodEvidence
    development_second_window: PeriodEvidence
    validation_confirmation: PeriodEvidence
    development_mechanics_supported: bool
    development_direction_repeatable: bool
    validation_direction_confirmed: bool
    action_intent_observed: bool = False
    outcome_response_identified: bool = False
    execution_supported: bool = False
    evidence_grade: str = "descriptive_adjusted_count_response"
    reason_codes: tuple[str, ...] = ("unobserved_action_intent", "unidentified_outcome_response")

    def to_dict(self) -> dict:
        return asdict(self)

    def summary_record(self) -> dict:
        d, v = (self.development, self.validation_confirmation)
        result = {
            "hitter_id": self.hitter_id,
            "evidence_grade": self.evidence_grade,
            "development_end": self.development_end,
            "validation_start": self.validation_start,
            "development_mechanics_supported": self.development_mechanics_supported,
            "development_direction_repeatable": self.development_direction_repeatable,
            "validation_direction_confirmed": self.validation_direction_confirmed,
            "action_intent_observed": False,
            "outcome_response_identified": False,
            "execution_supported": False,
            "development_games": d.n_games,
            "development_turns": d.n_turns,
            "development_swings_early": d.n_swings_early,
            "development_swings_two_strike": d.n_swings_two_strike,
            "development_minimum_ess": min(
                d.effective_sample_size_early, d.effective_sample_size_two_strike
            ),
            "development_common_support": min(
                d.common_support_fraction_early, d.common_support_fraction_two_strike
            ),
            "validation_games": v.n_games,
            "reason_codes": ";".join(dict.fromkeys((*d.reason_codes, *self.reason_codes))),
        }
        for prefix, period in (("development", d), ("validation", v)):
            for metric in MECHANICS:
                contrast = period.contrasts.get(metric)
                for suffix, value in (
                    ("delta", contrast.two_strike_minus_early if contrast else None),
                    ("lower", contrast.lower if contrast else None),
                    ("upper", contrast.upper if contrast else None),
                ):
                    result[f"{prefix}_{metric}_{suffix}"] = value
        return result


def effective_sample_size(weights: Sequence[float]) -> float:
    w = np.asarray(weights, dtype=float)
    if not np.isfinite(w).all() or (w < 0).any():
        raise ValueError("invalid evidence weights")
    return float(w.sum() ** 2 / (w @ w)) if len(w) and w @ w > 0 else 0.0


def _empty_period(label: str, data: pd.DataFrame, reasons: Sequence[str]) -> PeriodEvidence:
    dates = (
        pd.to_datetime(data["game_date"])
        if "game_date" in data
        else pd.Series(dtype="datetime64[ns]")
    )
    return PeriodEvidence(
        label,
        str(dates.min().date()) if len(dates) else None,
        str(dates.max().date()) if len(dates) else None,
        len(data),
        int(data[["game_pk", "at_bat_number"]].drop_duplicates().shape[0])
        if {"game_pk", "at_bat_number"} <= set(data)
        else 0,
        int(data.game_pk.nunique()) if "game_pk" in data else 0,
        0,
        0,
        0,
        0,
        0.0,
        0.0,
        0.0,
        0.0,
        None,
        None,
        {},
        None,
        {},
        {},
        {},
        None,
        False,
        tuple(reasons),
    )


def _quantile_edges(training: pd.Series) -> np.ndarray:
    values = pd.to_numeric(training, errors="coerce").dropna().to_numpy()
    if not len(values):
        return np.array([-np.inf, np.inf])
    interior = np.unique(np.quantile(values, [0.5]))
    return np.r_[-np.inf, interior, np.inf]


def _standardized_difference(
    a: np.ndarray, b: np.ndarray, wa: np.ndarray | None = None, wb: np.ndarray | None = None
) -> float | None:
    if not len(a) or not len(b):
        return None
    scale = np.std(np.r_[a, b], ddof=1)
    if not isfinite(scale) or scale == 0:
        return 0.0 if np.mean(a) == np.mean(b) else None
    return float((np.average(b, weights=wb) - np.average(a, weights=wa)) / scale)


def _prepare_context(data: pd.DataFrame, edges: Mapping[str, np.ndarray]) -> pd.DataFrame:
    d = data.copy()
    d["pitch_family"] = d.pitch_type.map(FAMILIES).fillna("unknown")
    d["relative_x"] = pd.to_numeric(d.plate_x, errors="coerce") * np.where(d.stand == "L", -1, 1)
    height = pd.to_numeric(d.sz_top, errors="coerce") - pd.to_numeric(d.sz_bot, errors="coerce")
    d["relative_z"] = (
        pd.to_numeric(d.plate_z, errors="coerce") - pd.to_numeric(d.sz_bot, errors="coerce")
    ) / height.where(height > 0)
    d["x_bin"] = pd.cut(d.relative_x, [-np.inf, -0.5, 0.5, np.inf], labels=False)
    d["z_bin"] = pd.cut(d.relative_z, [-np.inf, 0, 1, np.inf], labels=False)
    for column, bins in edges.items():
        d[column + "_bin"] = pd.cut(pd.to_numeric(d[column], errors="coerce"), bins, labels=False)
    d["tracked"] = d[list(MECHANICS)].notna().all(axis=1)
    d["count_group"] = np.where(d.strikes == 2, "two_strike", "early")
    context_fields = [
        "balls",
        "pitch_family",
        "x_bin",
        "z_bin",
        "release_speed_bin",
        "pfx_x_bin",
        "pfx_z_bin",
        "stand",
        "p_throws",
    ]
    d["context_valid"] = (
        d[context_fields].notna().all(axis=1)
        & d.stand.isin(["L", "R"])
        & d.p_throws.isin(["L", "R"])
    )
    d["context_bin"] = list(map(tuple, d[context_fields].itertuples(index=False, name=None)))
    return d


def _period_evidence(
    data: pd.DataFrame, label: str, config: CapacityConfig, edges: Mapping[str, np.ndarray]
) -> PeriodEvidence:
    if not len(data):
        return _empty_period(label, data, ("no_observed_pitch_opportunities",))
    d = _prepare_context(data, edges)
    swings = d[d.description.isin(SWINGS)].copy()
    groups = ["early", "two_strike"]
    counts = {g: int((swings.count_group == g).sum()) for g in groups}
    tracked_counts = {g: int(((swings.count_group == g) & swings.tracked).sum()) for g in groups}
    missing = {g: 1 - tracked_counts[g] / counts[g] if counts[g] else None for g in groups}
    by_result = {}
    descriptions = {
        "miss": swings.description.isin(MISSES),
        "fair_contact": swings.description.eq("hit_into_play"),
        "foul_or_other_swing": ~swings.description.isin(MISSES | {"hit_into_play"}),
    }
    for category, mask in descriptions.items():
        n = int(mask.sum())
        tracked = int((mask & swings.tracked).sum())
        by_result[category] = {
            "swings": n,
            "tracked": tracked,
            "missing_fraction": 1 - tracked / n if n else None,
        }
    valid = swings[swings.context_valid].copy()
    all_counts = (
        valid.groupby(["context_bin", "count_group"], sort=False)
        .size()
        .unstack(fill_value=0)
        .reindex(columns=groups, fill_value=0)
    )
    tracked = valid[valid.tracked].copy()
    tc = (
        tracked.groupby(["context_bin", "count_group"], sort=False)
        .size()
        .unstack(fill_value=0)
        .reindex(columns=groups, fill_value=0)
    )
    tc = tc.reindex(all_counts.index, fill_value=0)
    common = tc.index[
        (tc.early >= config.minimum_tracked_per_bin)
        & (tc.two_strike >= config.minimum_tracked_per_bin)
    ]
    coverage = {
        g: float(all_counts.loc[common, g].sum() / counts[g]) if counts[g] else 0.0 for g in groups
    }
    target = all_counts.loc[common, groups].min(axis=1)
    weights = {(key, g): float(target.at[key] / tc.at[key, g]) for key in common for g in groups}
    matched = tracked[tracked.context_bin.isin(common)].copy()
    matched["weight"] = [
        weights[key, group] for key, group in zip(matched.context_bin, matched.count_group)
    ]
    ess = {
        g: effective_sample_size(matched.loc[matched.count_group == g, "weight"]) for g in groups
    }
    relative_weight = (
        float(matched.weight.max() / matched.weight.mean())
        if len(matched) and matched.weight.mean() > 0
        else None
    )
    balance_before, balance_after = ({}, {})
    covariates = ["relative_x", "relative_z", "release_speed", "pfx_x", "pfx_z"]
    for covariate in covariates:
        before = [
            valid.loc[valid.count_group == g, covariate].to_numpy(dtype=float) for g in groups
        ]
        after = [
            matched.loc[matched.count_group == g, covariate].to_numpy(dtype=float) for g in groups
        ]
        w = [matched.loc[matched.count_group == g, "weight"].to_numpy(dtype=float) for g in groups]
        balance_before[covariate] = _standardized_difference(*before)
        balance_after[covariate] = _standardized_difference(*after, *w)
    reasons = []
    if any((counts[g] < config.minimum_swings_per_group for g in groups)):
        reasons.append("too_few_swing_opportunities")
    if matched.game_pk.nunique() < config.minimum_games:
        reasons.append("too_few_independent_matched_games")
    if any((coverage[g] < config.minimum_common_support_fraction for g in groups)):
        reasons.append("insufficient_common_pitch_support")
    if any((ess[g] < config.minimum_effective_sample_size for g in groups)):
        reasons.append("insufficient_effective_sample_size")
    if any(
        (
            missing[g] is None or missing[g] > config.maximum_tracking_missing_fraction
            for g in groups
        )
    ):
        reasons.append("tracking_missingness_too_large")
    if relative_weight is None or relative_weight > config.maximum_relative_weight:
        reasons.append("extreme_or_absent_standardization_weights")
    if any(
        (
            value is None or abs(value) > config.maximum_absolute_standardized_difference
            for value in balance_after.values()
        )
    ):
        reasons.append("residual_covariate_imbalance")
    contrasts = {}
    joint_fraction = None
    if all(((matched.count_group == g).any() for g in groups)) and matched.game_pk.nunique() >= 2:
        games = sorted(matched.game_pk.unique())
        game_index = {g: j for j, g in enumerate(games)}
        sums = np.zeros((len(games), 2, len(MECHANICS)))
        totals = np.zeros((len(games), 2))
        for row in matched.itertuples():
            j = game_index[row.game_pk]
            group = groups.index(row.count_group)
            totals[j, group] += row.weight
            sums[j, group] += row.weight * np.asarray([getattr(row, m) for m in MECHANICS])
        rng = np.random.default_rng(config.seed)
        multiplicities = rng.multinomial(
            len(games), np.full(len(games), 1 / len(games)), size=config.bootstrap_replicates
        )
        boot_totals = multiplicities @ totals
        boot_sums = np.einsum("bg,gcm->bcm", multiplicities, sums)
        usable = (boot_totals > 0).all(axis=1)
        boot = (
            boot_sums[usable, 1, :] / boot_totals[usable, 1, None]
            - boot_sums[usable, 0, :] / boot_totals[usable, 0, None]
        )
        means = sums.sum(axis=0) / totals.sum(axis=0)[:, None]
        point = means[1] - means[0]
        alpha = (1 - config.interval_level) / 2
        if len(boot) >= config.bootstrap_replicates * 0.9:
            for j, metric in enumerate(MECHANICS):
                contrasts[metric] = MetricContrast(
                    float(point[j]),
                    float(np.quantile(boot[:, j], alpha)),
                    float(np.quantile(boot[:, j], 1 - alpha)),
                    config.directions[metric],
                    UNITS[metric],
                )
            signs = np.asarray([config.directions[m] for m in MECHANICS])
            joint_fraction = float((boot * signs > 0).all(axis=1).mean())
            if not all((c.direction_supported for c in contrasts.values())):
                reasons.append("joint_mechanics_direction_not_supported")
        else:
            reasons.append("bootstrap_group_support_failure")
    else:
        reasons.append("no_estimable_matched_mechanical_contrast")
    dates = pd.to_datetime(d.game_date)
    return PeriodEvidence(
        label,
        str(dates.min().date()),
        str(dates.max().date()),
        len(d),
        int(d[["game_pk", "at_bat_number"]].drop_duplicates().shape[0]),
        int(d.game_pk.nunique()),
        counts["early"],
        counts["two_strike"],
        tracked_counts["early"],
        tracked_counts["two_strike"],
        coverage["early"],
        coverage["two_strike"],
        ess["early"],
        ess["two_strike"],
        missing["early"],
        missing["two_strike"],
        by_result,
        relative_weight,
        balance_before,
        balance_after,
        contrasts,
        joint_fraction,
        not reasons,
        tuple(dict.fromkeys(reasons)),
        support_details={
            "n_matched_games": int(matched.game_pk.nunique()),
            "n_common_pitch_bins": len(common),
            "n_context_valid_swings": len(valid),
            "context_missing_fraction_among_swings": 1 - len(valid) / len(swings)
            if len(swings)
            else None,
            "unknown_pitch_family_fraction_among_swings": float(
                swings.pitch_family.eq("unknown").mean()
            )
            if len(swings)
            else None,
            "n_pitch_opportunities_early": int(d.count_group.eq("early").sum()),
            "n_pitch_opportunities_two_strike": int(d.count_group.eq("two_strike").sum()),
            "swing_rate_early": counts["early"] / int(d.count_group.eq("early").sum())
            if d.count_group.eq("early").any()
            else None,
            "swing_rate_two_strike": counts["two_strike"]
            / int(d.count_group.eq("two_strike").sum())
            if d.count_group.eq("two_strike").any()
            else None,
            "n_fair_balls": int(swings.description.eq("hit_into_play").sum()),
        },
    )


def assess_capacity(
    pitches: pd.DataFrame,
    hitter_id: int,
    *,
    development_end: str = "2024-12-31",
    validation_start: str = "2025-01-01",
    validation_end: str = "2025-12-31",
    development_split: str = "2024-07-01",
    config: CapacityConfig | None = None,
) -> CapacityAssessment:
    """Standardize early/two-strike swing mechanics over common pitch support.

    Speed/movement bins use development data only. The 2025 result is a separate
    direction confirmation, never a selector for the frozen 2025 rule. Takes are
    not assigned zero or imputed swing mechanics. Unknown fields lead to an
    explicit abstention. Even repeatable adjusted mechanics do not identify a
    voluntary strategy's effect on K, HR, BB or runner outcomes.
    """
    config = config or CapacityConfig()
    required = {
        "game_type",
        "batter",
        "game_date",
        "game_pk",
        "at_bat_number",
        "pitch_number",
        "description",
        "balls",
        "strikes",
        "pitch_type",
        "plate_x",
        "plate_z",
        "sz_top",
        "sz_bot",
        "stand",
        "p_throws",
        "release_speed",
        "pfx_x",
        "pfx_z",
        *MECHANICS,
    }
    end, start, last, split = map(
        pd.Timestamp, [development_end, validation_start, validation_end, development_split]
    )
    if not end < start <= last or not split <= end:
        raise ValueError("development and confirmation windows must be ordered and disjoint")
    missing_columns = sorted(required - set(pitches))
    if missing_columns:
        empty = pd.DataFrame()
        period = _empty_period(
            "unsupported", empty, ["missing_context_fields:" + ",".join(missing_columns)]
        )
        return CapacityAssessment(
            int(hitter_id),
            development_end,
            validation_start,
            period,
            period,
            period,
            period,
            False,
            False,
            False,
        )
    d = pitches[pitches.batter == hitter_id].copy()
    if "game_type" in d:
        d = d[d.game_type == "R"].copy()
    if "analysis_game_date" in d:
        d["game_date"] = d.analysis_game_date
    if d[["game_pk", "at_bat_number", "pitch_number"]].isna().any().any():
        raise ValueError("null source pitch key in capacity sample")
    if d.duplicated(["game_pk", "at_bat_number", "pitch_number"]).any():
        raise ValueError("duplicate source pitch key in capacity sample")
    d["game_date"] = pd.to_datetime(d.game_date, errors="raise")
    if (
        d.game_date.isna().any()
        or not d.strikes.isin([0, 1, 2]).all()
        or (not d.balls.isin([0, 1, 2, 3]).all())
    ):
        raise ValueError("invalid date/count in capacity sample")
    if d.groupby("game_pk").game_date.nunique().gt(1).any():
        raise ValueError("game completion-date reconciliation required for multi-date games")
    development = d[d.game_date <= end]
    edges = {m: _quantile_edges(development[m]) for m in ["release_speed", "pfx_x", "pfx_z"]}
    full = _period_evidence(development, "development", config, edges)
    first = _period_evidence(
        development[development.game_date < split], "development_first_window", config, edges
    )
    second = _period_evidence(
        development[development.game_date >= split], "development_second_window", config, edges
    )
    confirmation = _period_evidence(
        d[d.game_date.between(start, last)], "validation_confirmation_only", config, edges
    )
    repeatable = first.mechanics_supported and second.mechanics_supported
    confirmed = full.mechanics_supported and confirmation.mechanics_supported
    return CapacityAssessment(
        int(hitter_id),
        development_end,
        validation_start,
        full,
        first,
        second,
        confirmation,
        full.mechanics_supported and repeatable,
        repeatable,
        confirmed,
        reason_codes=tuple(
            ["unobserved_action_intent", "unidentified_outcome_response"]
            + ([] if repeatable else ["development_direction_not_repeatable"])
        ),
    )


from .policy.certification import (
    FrozenPlan,
    ResponseSupport,
    ScenarioDraws,
    _draw_summary,
    aggregate_decisions,
    evaluate_frozen_plan,
    threshold_curve,
)
