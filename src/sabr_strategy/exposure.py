"""Fixed conditional contrasts in actual observed opportunity populations.

These are marginal one-turn opportunities under the factual state mix. They
are not repeated-policy simulations, realized wins, or identified effects.
"""

from pathlib import Path
import json
import joblib
import pandas as pd
import numpy as np
from .data import atomic_parquet, atomic_json
from .models import state_from_row, UnsupportedTransition
from .bootstrap import evaluate_queries


def analyse_exposure(root):
    root = Path(root)
    results = root / "results"
    model = joblib.load(results / "model.joblib")
    turns = pd.read_parquet(results / "decisions_2025.parquet")
    queries = turns[turns.eligible_start].copy()
    queries["query_id"] = queries.turn_id
    from .pipeline import configuration
    from .responses import response_specs

    config = configuration(root)
    values = evaluate_queries(model, queries, responses=response_specs(config))
    failed = {key: record["reason"] for key, record in values.failures.items()}
    supported_ids = {
        key.split("::")[0] for key, value in values.estimates.items() if value.baseline_supported
    }
    supported = queries[queries.query_id.isin(supported_ids)]
    rows = []
    for row in queries.to_dict("records"):
        for spec in response_specs(config):
            scenario = spec.name
            value = values.estimates.get(f"{row['query_id']}::{scenario}")
            rows.append(
                {
                    "turn_id": row["turn_id"],
                    "game_id": row["game_id"],
                    "hitter_name": row["hitter_name"],
                    "batter_mlbam": row["batter_mlbam"],
                    "year": 2025,
                    "inning": row["inning"],
                    "bottom": row["bottom"],
                    "score_diff": row["score_diff"],
                    "outs": row["outs"],
                    "bases": row["bases"],
                    "scenario": scenario,
                    "baseline_wp": value.baseline_value if value else None,
                    "candidate_wp": value.candidate_value if value else None,
                    "signed_conditional_gain_wp": value.net_gain if value else None,
                    "conditional_value_supported": bool(value and value.contrast_supported),
                    "baseline_supported": bool(value and value.baseline_supported),
                    "candidate_supported": bool(value and value.candidate_supported),
                    "contrast_supported": bool(value and value.contrast_supported),
                    "missing_keys_json": json.dumps(value.missing_keys if value else []),
                    "changed_unknown_mass": value.changed_unknown_mass if value else None,
                    "net_gain_lower_bound": value.lower if value else None,
                    "net_gain_upper_bound": value.upper if value else None,
                    "explicit_cost_wp": spec.explicit_cost_wp,
                    "response_version": spec.version,
                    "unsupported_reason": failed.get(
                        f"{row['query_id']}::{scenario}",
                        "missing unchanged conditional law; contrast only"
                        if value and not value.baseline_supported
                        else "",
                    ),
                    "operational_action": "HOA",
                    "operational_gain_wp": 0.0,
                    "response_identified": False,
                    "uncertainty_qualified": False,
                    "evidence_grade": "conditional_observed_state_opportunity",
                }
            )
    frame = pd.DataFrame(rows)
    atomic_parquet(frame, results / "observed_opportunities_2025.parquet", compression="zstd")
    candidate = frame[~frame.scenario.eq("no_execution") & frame.conditional_value_supported]
    best = candidate.sort_values(
        ["turn_id", "signed_conditional_gain_wp"], ascending=[True, False]
    ).drop_duplicates("turn_id")
    best = best[["turn_id", "scenario", "signed_conditional_gain_wp"]].rename(
        columns={
            "scenario": "best_nondefault_conditional_scenario",
            "signed_conditional_gain_wp": "best_nondefault_conditional_gain_wp",
        }
    )
    frozen = frame[frame.scenario.eq("declared_response")][
        [
            "turn_id",
            "signed_conditional_gain_wp",
            "baseline_supported",
            "contrast_supported",
            "unsupported_reason",
        ]
    ].rename(
        columns={
            "signed_conditional_gain_wp": "frozen_candidate_gain_wp",
            "baseline_supported": "value_model_supported",
            "unsupported_reason": "value_model_reason",
        }
    )
    additions = [c for c in [*best.columns, *frozen.columns] if c != "turn_id"]
    turns = turns.drop(columns=[c for c in additions if c in turns])
    turns = turns.merge(best, on="turn_id", how="left", validate="one_to_one").merge(
        frozen, on="turn_id", how="left", validate="one_to_one"
    )
    turns["frozen_candidate_action"] = "fixed_K_minus_0.02_HR_minus_0.005_to_conditional_contact"
    turns["conditional_max_with_default_gain_wp"] = turns.best_nondefault_conditional_gain_wp.map(
        lambda value: max(0.0, value) if pd.notna(value) else np.nan
    )
    from .decisions import decision_ledger
    from .pitches import whole_turn_pitch_evidence

    pitch = pd.concat(
        [pd.read_parquet(root / f"data/processed/pitches_{year}.parquet") for year in (2024, 2025)],
        ignore_index=True,
    )
    evidence = whole_turn_pitch_evidence(turns, pitch)
    turns = turns.drop(columns=[c for c in evidence if c != "turn_id" and c in turns]).merge(
        evidence, on="turn_id", validate="one_to_one"
    )
    turns["pitchless_intentional_walk"] = turns.administrative_only_ibb
    from .capacity import ResponseSupport

    capacity = pd.read_csv(results / "capacity.csv")
    support = {
        r.hitter_name: ResponseSupport(
            mechanical_execution_supported=bool(r.development_mechanics_supported),
            joint_outcome_response_supported=bool(r.outcome_response_identified),
            action_intent_observed=bool(r.action_intent_observed),
            common_support=bool(r.development_common_support > 0),
            evidence_grade=r.evidence_grade,
            reason_codes=tuple(str(r.reason_codes).split(";")),
        )
        for r in capacity.itertuples()
    }
    decisions = decision_ledger(
        turns,
        evidence=support,
        threshold=config["practical_threshold_wp"],
        training_end=model.win.cutoff,
    )
    fields = [
        c for c in decisions if c not in ("turn_id", "scenario_summaries", "support_reason_codes")
    ]
    turns = turns.drop(columns=[c for c in fields if c in turns]).merge(
        decisions[["turn_id", *fields]], on="turn_id", validate="one_to_one"
    )
    turns["raw_optimal_action"] = "HOA"
    turns["raw_optimal_action_set"] = "Response evidence required"
    turns["raw_optimal_gain_wp"] = 0.0
    atomic_parquet(turns, results / "decisions_2025.parquet")
    fixed = frame[frame.scenario.eq("declared_response")]
    own = (
        fixed.groupby("hitter_name")
        .agg(
            eligible_starts=("turn_id", "size"),
            supported_start_values=("conditional_value_supported", "sum"),
            own_mix_conditional_gain_wp_per_supported_start=("signed_conditional_gain_wp", "mean"),
            own_mix_min_gain_wp=("signed_conditional_gain_wp", "min"),
            own_mix_max_gain_wp=("signed_conditional_gain_wp", "max"),
            operational_gain_wp=("operational_gain_wp", "sum"),
        )
        .reset_index()
    )
    own["own_mix_conditional_wp_per_1000_supported_starts"] = (
        own.own_mix_conditional_gain_wp_per_supported_start * 1000
    )
    actions = pd.read_parquet(results / "action_values.parquet")
    common = (
        actions[actions.scenario.eq("declared_response")]
        .groupby("hitter_name")
        .agg(
            common_mix_queries=("query_id", "size"),
            common_mix_conditional_gain_wp=("net_wp_gain", "mean"),
            common_mix_min_gain_wp=("net_wp_gain", "min"),
            common_mix_max_gain_wp=("net_wp_gain", "max"),
        )
        .reset_index()
    )
    summary = own.merge(common, on="hitter_name", validate="one_to_one")
    summary.to_csv(results / "hitter_summary.csv", index=False)
    fixed.assign(
        batting_score_diff=np.where(
            turns.set_index("turn_id").loc[fixed.turn_id, "batting_is_home"].to_numpy(),
            fixed.score_diff,
            -fixed.score_diff,
        ),
        scheduled=turns.set_index("turn_id").loc[fixed.turn_id, "scheduled"].to_numpy(),
        automatic_runner=turns.set_index("turn_id")
        .loc[fixed.turn_id, "automatic_runner"]
        .to_numpy(),
        home_bats_first=turns.set_index("turn_id").loc[fixed.turn_id, "home_bats_first"].to_numpy(),
    ).groupby(
        [
            "inning",
            "bottom",
            "outs",
            "bases",
            "score_diff",
            "batting_score_diff",
            "scheduled",
            "automatic_runner",
            "home_bats_first",
        ],
        dropna=False,
    ).agg(
        eligible_starts=("turn_id", "size"),
        supported_values=("conditional_value_supported", "sum"),
        conditional_mean_gain_wp=("signed_conditional_gain_wp", "mean"),
        operational_gain_wp=("operational_gain_wp", "sum"),
    ).reset_index().to_csv(results / "state_summary.csv", index=False)
    record = {
        "eligible_starts": len(queries),
        "supported_conditional_value_starts": len(supported),
        "unsupported_conditional_value_starts": len(queries) - len(supported),
        "supported_contrast_starts": int(
            frame[frame.scenario.eq("declared_response")].contrast_supported.sum()
        ),
        "infeasible_alternatives": len(failed),
        "unsupported_reasons": pd.Series(list(failed.values()), dtype="string")
        .value_counts()
        .to_dict(),
        "interpretation": "Fixed single-turn model-based contrasts at factual 2025 states. Unsupported absolute values remain null; exact shared-law contrasts are separately flagged. Means use explicitly supported-start denominators. These sums are not realized or simulated season wins. Operational incremental gain is exactly zero for every eligible start. Common-mix bootstrap intervals apply to the separately prespecified 14-query schedule, not these own-mix point values.",
    }
    atomic_json(results / "exposure_summary.json", record)
    print(json.dumps(record, indent=2), flush=True)
    return record
