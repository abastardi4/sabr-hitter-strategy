"""One evidence-gated decision path for observed starts and prospective fixtures."""

import math
import pandas as pd
from .capacity import FrozenPlan, ScenarioDraws, ResponseSupport, evaluate_frozen_plan


def strict_tradeoff(wp_change, exactly_one_change, neutral_change, threshold):
    values = (wp_change, exactly_one_change, neutral_change, threshold)
    return (
        all(x is not None and math.isfinite(x) for x in values)
        and wp_change > threshold
        and exactly_one_change > 0
        and neutral_change < 0
    )


def decision_ledger(
    starts, *, evidence=None, draws=None, threshold=0.003, training_end="2024-12-31", version="2.0"
):
    """Evaluate a frozen candidate after evidence is available; never select on outcomes.

    `draws` maps turn IDs to prespecified ScenarioDraws. Evaluation losses remain
    signed in the returned record. Missing intent is distinct from an observed
    adverse effect. Synthetic fixtures use this identical entry point.
    """
    evidence = evidence or {}
    draws = draws or {}
    rows = []
    for row in starts.to_dict("records"):
        identity = row["turn_id"]
        support = evidence.get(
            identity,
            evidence.get(
                row.get("hitter_name"),
                ResponseSupport(
                    reason_codes=("unobserved_action_intent", "unidentified_outcome_response")
                ),
            ),
        )
        scenarios = draws.get(identity)
        if scenarios is None:
            scenarios = [
                ScenarioDraws("unidentified_response", (0, 1), (0.0, 0.0), 0.0, "evidence_absent")
            ]
        plan = FrozenPlan(
            identity,
            int(row["batter_mlbam"]),
            version,
            row.get("frozen_candidate_action", "fixed_joint_response"),
            training_end,
            "2025-01-01",
            eligible=bool(row["eligible_start"]),
            practical_threshold=threshold,
            season=int(row.get("year", 2025)),
        )
        result = evaluate_frozen_plan(
            plan, scenarios, support, signed_evaluation_gain=row.get("signed_evaluation_gain")
        )
        rows.append(
            {
                "turn_id": identity,
                **result,
                "selected_gross_gain_wp": result["selected_gross_gain"],
                "selected_net_gain_wp": result["selected_net_gain"],
                "chosen_evaluation_gain_wp": result["chosen_evaluation_gain"],
                "outcome_response_identified": support.joint_outcome_response_supported,
                "action_intent_observed": support.action_intent_observed,
                "decision_evidence_available": support.permits_promotion,
            }
        )
    return pd.DataFrame(rows)
