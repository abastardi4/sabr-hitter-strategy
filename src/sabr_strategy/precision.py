"""Decision-boundary diagnostics from preserved signed paired model-refit draws."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from .uncertainty import _interval, BootstrapConfig
from .data import atomic_json, atomic_parquet


def refresh_precision(root):
    root = Path(root)
    result = root / "results"
    config = json.loads((root / "config.json").read_text())
    settings = BootstrapConfig(
        draws=config["bootstrap_draws"],
        minimum_successful_draws=config["bootstrap_draws"],
        practical_threshold_wp=config["practical_threshold_wp"],
    )
    draws = pd.read_parquet(result / "uncertainty_draws.parquet")
    records = []
    for identity, g in draws.groupby("scenario_id", sort=False):
        q, s = identity.split("::")
        d = _interval(g.sort_values("draw_id").net_gain, settings)
        records.append({"query_id": q, "scenario": s, **d})
    table = pd.DataFrame(records).set_index(["query_id", "scenario"])
    intervals = pd.read_csv(result / "uncertainty_intervals.csv")
    names = [
        "decision_boundary_unresolved",
        "lower_bound_above_threshold",
        "practical_threshold_wp",
        "additional_draws_needed",
    ]
    for key in names:
        intervals[key] = table.loc[
            pd.MultiIndex.from_frame(intervals[["query_id", "scenario"]]), key
        ].to_numpy()
    intervals.to_csv(result / "uncertainty_intervals.csv", index=False)
    action = pd.read_parquet(result / "action_values.parquet")
    action["decision_boundary_unresolved"] = table.loc[
        pd.MultiIndex.from_frame(action[["query_id", "scenario"]]), "decision_boundary_unresolved"
    ].to_numpy()
    atomic_parquet(action, result / "action_values.parquet")
    action.to_csv(result / "action_values.csv", index=False)
    summary = json.loads((result / "uncertainty_summary.json").read_text())
    summary.update(
        unstable_interval_rows=int(intervals.additional_draws_needed.sum()),
        decision_boundary_unresolved_rows=int(intervals.decision_boundary_unresolved.sum()),
        precision_scope="Marginal WP intervals only; boundary diagnostics evaluated from preserved 200 draws. No refits repeated.",
    )
    atomic_json(result / "uncertainty_summary.json", summary)
    pd.DataFrame(
        [{k: v for k, v in r.items() if k != "quantile_checkpoint_history"} for r in records]
    ).to_csv(result / "uncertainty_precision.csv", index=False)
    return summary
