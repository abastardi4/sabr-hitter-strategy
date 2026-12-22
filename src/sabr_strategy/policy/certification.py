"""Optional worst-case certification, separate from conditional expected-value decisions."""

from __future__ import annotations
from dataclasses import asdict, dataclass, field
from math import isfinite, sqrt
from typing import Mapping, Sequence
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ResponseSupport:
    """Separate support for executing a plan and identifying its joint response."""

    mechanical_execution_supported: bool = False
    joint_outcome_response_supported: bool = False
    action_intent_observed: bool = False
    common_support: bool = False
    credible_identification: bool = False
    multiplicity_controlled: bool = False
    null_response_plausible: bool = True
    evidence_grade: str = "model_based_scenario"
    reason_codes: tuple[str, ...] = ()

    @property
    def permits_promotion(self) -> bool:
        return all(
            (
                self.mechanical_execution_supported,
                self.joint_outcome_response_supported,
                self.action_intent_observed,
                self.common_support,
                self.credible_identification,
                self.multiplicity_controlled,
            )
        )


@dataclass(frozen=True)
class ScenarioDraws:
    scenario: str
    draw_ids: tuple[str, ...]
    gross_wp_gains: tuple[float, ...]
    explicit_cost_wp: float = 0.0
    uncertainty_kind: str = "conditional_scenario"

    def __post_init__(self) -> None:
        if (
            not self.scenario
            or len(self.draw_ids) != len(self.gross_wp_gains)
            or (not self.draw_ids)
            or (len(set(self.draw_ids)) != len(self.draw_ids))
        ):
            raise ValueError("scenario requires unique paired draw identifiers")
        if (
            any((not isfinite(x) for x in self.gross_wp_gains))
            or not isfinite(self.explicit_cost_wp)
            or self.explicit_cost_wp < 0
        ):
            raise ValueError("nonfinite contrast or invalid explicit cost")

    @classmethod
    def paired(
        cls,
        scenario: str,
        draw_ids: Sequence[str],
        baseline_wp: Sequence[float],
        candidate_wp: Sequence[float],
        **kwargs,
    ) -> "ScenarioDraws":
        a, b = (np.asarray(baseline_wp, dtype=float), np.asarray(candidate_wp, dtype=float))
        if a.shape != b.shape or a.ndim != 1 or len(a) != len(draw_ids):
            raise ValueError("paired baseline/candidate draws do not align")
        if (
            not np.isfinite(a).all()
            or not np.isfinite(b).all()
            or ((a < 0) | (a > 1) | (b < 0) | (b > 1)).any()
        ):
            raise ValueError("invalid paired WP values")
        return cls(scenario, tuple(map(str, draw_ids)), tuple(map(float, b - a)), **kwargs)


@dataclass(frozen=True)
class FrozenPlan:
    opportunity_id: str
    hitter_id: int
    policy_version: str
    frozen_action: str
    training_end: str
    evaluation_start: str
    eligible: bool = True
    practical_threshold: float = 0.0
    confidence_level: float = 0.95
    minimum_draws: int = 200
    raw_optimal_action: str | None = None
    season: int | None = None

    def __post_init__(self) -> None:
        if not self.opportunity_id or not self.policy_version or (not self.frozen_action):
            raise ValueError("frozen policy identity is required")
        if pd.Timestamp(self.training_end) >= pd.Timestamp(self.evaluation_start):
            raise ValueError("freeze plan before evaluation begins")
        if (
            not isfinite(self.practical_threshold)
            or self.practical_threshold < 0
            or (not 0 < self.confidence_level < 1)
            or (self.minimum_draws < 2)
        ):
            raise ValueError("invalid predeclared decision rule")


def _draw_summary(scenario: ScenarioDraws, confidence: float) -> dict:
    net = np.asarray(scenario.gross_wp_gains) - scenario.explicit_cost_wp
    alpha = (1 - confidence) / 2
    lower, upper = np.quantile(net, [alpha, 1 - alpha])
    probability_se = sqrt(alpha * (1 - alpha) / len(net))
    lower_mc = np.quantile(
        net, [max(0, alpha - 1.96 * probability_se), min(1, alpha + 1.96 * probability_se)]
    )
    return {
        "scenario": scenario.scenario,
        "n_draws": len(net),
        "gross_mean": float(np.mean(scenario.gross_wp_gains)),
        "explicit_cost_wp": scenario.explicit_cost_wp,
        "net_mean": float(net.mean()),
        "lower": float(lower),
        "upper": float(upper),
        "fraction_negative": float((net < 0).mean()),
        "expected_negative_part": float(np.minimum(net, 0).mean()),
        "mean_monte_carlo_se": float(net.std(ddof=1) / sqrt(len(net))) if len(net) > 1 else None,
        "lower_quantile_monte_carlo_range": list(map(float, lower_mc)),
        "uncertainty_kind": scenario.uncertainty_kind,
    }


def evaluate_frozen_plan(
    plan: FrozenPlan,
    scenarios: Sequence[ScenarioDraws],
    support: ResponseSupport,
    *,
    signed_evaluation_gain: float | None = None,
) -> dict:
    """Evaluate one previously frozen plan; never maximize within a draw.

    The primary scenario is the first supplied scenario. All credible scenarios
    must clear the strict lower-bound threshold. When a null response remains
    plausible it is included explicitly and prevents a guaranteed positive
    recommendation. Statistical draws must represent paired full-pipeline
    refits before a nondefault action can be promoted.
    """
    if not scenarios:
        raise ValueError("a frozen nondefault plan needs explicit response scenarios")
    if len({s.scenario for s in scenarios}) != len(scenarios):
        raise ValueError("repeated scenario name")
    ids = scenarios[0].draw_ids
    if any((s.draw_ids != ids for s in scenarios)):
        raise ValueError("credible scenarios must retain identical paired draw IDs")
    if signed_evaluation_gain is not None and (not isfinite(signed_evaluation_gain)):
        raise ValueError("evaluation value must be finite when supplied")
    evaluated = list(scenarios)
    if support.null_response_plausible and (
        not any((s.scenario == "no_execution" for s in evaluated))
    ):
        evaluated.append(
            ScenarioDraws(
                "no_execution",
                ids,
                tuple((0.0 for _ in ids)),
                scenarios[0].explicit_cost_wp,
                "structural_null_response",
            )
        )
    summaries = [_draw_summary(s, plan.confidence_level) for s in evaluated]
    primary = summaries[0]
    lower = min((s["lower"] for s in summaries))
    if plan.frozen_action == "HOA" and any(
        (any((x != 0 for x in s.gross_wp_gains)) or s.explicit_cost_wp != 0 for s in scenarios)
    ):
        raise ValueError("a frozen HOA action must have exactly zero incremental contrast and cost")
    if plan.frozen_action == "HOA":
        selected = False
        reason = "DEFAULT_HOA"
        classification = "HOA"
    elif not plan.eligible:
        selected = False
        reason = "INELIGIBLE_START"
        classification = "INSUFFICIENT_EVIDENCE"
    elif not support.permits_promotion:
        selected = False
        reason = "UNSUPPORTED_EXECUTION_OR_OUTCOME_RESPONSE"
        classification = "INSUFFICIENT_EVIDENCE"
    elif any(
        (
            len(s.gross_wp_gains) < plan.minimum_draws
            or s.uncertainty_kind != "paired_full_pipeline_bootstrap"
            for s in scenarios
        )
    ):
        selected = False
        reason = "INCOMPLETE_PAIRED_UNCERTAINTY"
        classification = "INSUFFICIENT_EVIDENCE"
    elif any(
        (
            s["lower_quantile_monte_carlo_range"][0]
            <= plan.practical_threshold
            <= s["lower_quantile_monte_carlo_range"][1]
            for s in summaries
        )
    ):
        selected = False
        reason = "MONTE_CARLO_BOUNDARY_UNRESOLVED"
        classification = "INSUFFICIENT_EVIDENCE"
    elif lower <= plan.practical_threshold:
        selected = False
        reason = "NET_LOWER_BOUND_NOT_ABOVE_THRESHOLD"
        classification = (
            "HOA_FAVORED" if all((s["upper"] < 0 for s in summaries)) else "INSUFFICIENT_EVIDENCE"
        )
    else:
        selected = True
        reason = "SUPPORTED_LOWER_BOUND_CLEARS_THRESHOLD"
        classification = "SUPPORTED_WCA"
    return {
        "opportunity_id": plan.opportunity_id,
        "hitter_id": plan.hitter_id,
        "season": plan.season,
        "policy_version": plan.policy_version,
        "training_end": plan.training_end,
        "evaluation_start": plan.evaluation_start,
        "raw_optimal_action": plan.raw_optimal_action,
        "frozen_action": plan.frozen_action,
        "operational_action": plan.frozen_action if selected else "HOA",
        "eligible": plan.eligible,
        "classification": classification,
        "reason_code": reason,
        "support_reason_codes": list(support.reason_codes),
        "evidence_grade": support.evidence_grade,
        "practical_threshold": plan.practical_threshold,
        "confidence_level": plan.confidence_level,
        "frozen_gross_gain": primary["gross_mean"],
        "frozen_net_gain": primary["net_mean"],
        "credible_scenario_lower_bound": lower,
        "selected_gross_gain": primary["gross_mean"] if selected else 0.0,
        "selected_net_gain": primary["net_mean"] if selected else 0.0,
        "signed_evaluation_gain": signed_evaluation_gain,
        "chosen_evaluation_gain": signed_evaluation_gain if selected else 0.0,
        "scenario_summaries": summaries,
    }


def threshold_curve(
    plan: FrozenPlan,
    scenarios: Sequence[ScenarioDraws],
    support: ResponseSupport,
    thresholds: Sequence[float] = (0.0, 0.001, 0.003, 0.005),
) -> list[dict]:
    from dataclasses import replace

    return [
        evaluate_frozen_plan(replace(plan, practical_threshold=float(t)), scenarios, support)
        for t in thresholds
    ]


def aggregate_decisions(rows: Sequence[Mapping]) -> dict:
    """Marginal opportunity totals, never schedule wins or a deployment effect."""
    identifiers = [(r["opportunity_id"], r["policy_version"]) for r in rows]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("decision ledger must have one row per opportunity/policy")
    eligible = [r for r in rows if r["eligible"]]
    selected = [r for r in eligible if r["operational_action"] != "HOA"]
    if any(
        (
            r["selected_net_gain"] != 0
            or r["selected_gross_gain"] != 0
            or r["chosen_evaluation_gain"] != 0
            for r in rows
            if r["operational_action"] == "HOA"
        )
    ):
        raise ValueError("default action has a residual incremental gain")
    total = float(sum((r["selected_net_gain"] for r in eligible)))
    evaluation = (
        None
        if any((r["chosen_evaluation_gain"] is None for r in selected))
        else float(sum((r["chosen_evaluation_gain"] for r in eligible)))
    )
    return {
        "n_opportunities": len(rows),
        "n_eligible_starts": len(eligible),
        "n_selected_starts": len(selected),
        "selected_net_wp_sum": total,
        "chosen_signed_evaluation_wp_sum": evaluation,
        "net_wp_per_eligible_start": total / len(eligible) if eligible else None,
        "net_wp_per_1000_eligible_starts": total * 1000 / len(eligible) if eligible else None,
        "net_wp_per_selected_start": total / len(selected) if selected else None,
        "interpretation": "marginal_one_turn_opportunities_not_realized_season_wins",
    }
