"""Frozen-query destination-kernel era sensitivity; no policy reselection."""

from pathlib import Path
import json
import joblib
import pandas as pd
from .models import JointTransitionModel, ModelBundle, state_from_row, UnsupportedTransition
from .pipeline import load_model_turns
from .bootstrap import evaluate_queries
from .data import atomic_json


def era_sensitivity(root):
    root = Path(root)
    b = joblib.load(root / "results/model.joblib")
    modern = load_model_turns(root, [2022, 2023, 2024])
    kernel = JointTransitionModel(b.transitions.prior_strength).fit(modern)
    sampled = ModelBundle(
        b.win, b.hoa, kernel, {"ablation": "2022–2024 destination kernel; unchanged frozen HOA/WE"}
    )
    queries = pd.read_parquet(root / "results/queries.parquet")
    p = b.hoa.predict_proba(queries)
    failed = {}
    for i, row in enumerate(queries.to_dict("records")):
        state = state_from_row(row)
        for key, probability in p.iloc[i].items():
            if probability <= 0:
                continue
            try:
                kernel.conditional_branches(state, key)
            except UnsupportedTransition as e:
                failed[row["query_id"]] = str(e)
                break
    good = queries[~queries.query_id.isin(failed)]
    from .responses import response_specs
    from .pipeline import configuration

    values = evaluate_queries(sampled, good, responses=response_specs(configuration(root)))
    baseline = pd.read_parquet(root / "results/action_values.parquet")
    rows = []
    for row in baseline.itertuples(index=False):
        value = values.get(f"{row.query_id}::{row.scenario}")
        rows.append(
            {
                "query_id": row.query_id,
                "hitter_name": row.hitter_name,
                "state_family": row.state_family,
                "scenario": row.scenario,
                "long_history_gain_wp": row.net_wp_gain,
                "modern_kernel_gain_wp": value.net_gain if value else None,
                "modern_kernel_supported": value is not None,
                "unsupported_reason": failed.get(row.query_id, ""),
                "same_hitter_model": True,
                "same_we_model": True,
                "response_identified": False,
            }
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(root / "results/era_sensitivity.csv", index=False)
    supported = frame[frame.modern_kernel_supported]
    nonnull = supported[~supported.scenario.eq("no_execution")]
    atomic_json(
        root / "results/era_sensitivity.json",
        {
            "modern_years": [2022, 2023, 2024],
            "frozen_queries": len(queries),
            "supported_queries": len(good),
            "unsupported_queries": failed,
            "non_null_response_comparisons": len(nonnull),
            "gain_sign_reversals": int(
                ((nonnull.long_history_gain_wp > 0) != (nonnull.modern_kernel_gain_wp > 0)).sum()
            ),
            "max_absolute_gain_difference_wp": float(
                (supported.long_history_gain_wp - supported.modern_kernel_gain_wp).abs().max()
            ),
            "interpretation": "Destination-window sensitivity only, with fixed query/response definitions and unchanged HOA/WE. Unsupported values remain null. This does not reselect production settings or estimate a causal approach effect.",
        },
    )
    return frame
