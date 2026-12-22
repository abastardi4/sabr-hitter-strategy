"""Current-kernel invariants on complete opportunity and response populations."""

from pathlib import Path
import os
import json
import numpy as np
import pandas as pd
from sabr_strategy.evaluation.reference import verify_fit_inputs
from sabr_strategy.policy.delivery import DeliveryMixture, expected_gain


def main():
    out = Path(os.environ.get("SABR_CASE_ROOT", str(Path.cwd() / "work/case_study"))) / "output"
    verified = verify_fit_inputs(Path.cwd())
    d = pd.read_parquet("results/decisions_2025.parquet")
    q = pd.read_parquet("results/queries.parquet")
    a = pd.read_parquet("results/action_values.parquet")
    s = pd.read_csv("results/state_summary.csv")
    assert d.turn_id.is_unique and len(d) == 17204
    assert s.eligible_starts.sum() == len(d)
    assert {
        "score_diff",
        "batting_score_diff",
        "scheduled",
        "automatic_runner",
        "home_bats_first",
    } <= set(s)
    assert np.allclose(a.candidate_wp - a.baseline_wp, a.gross_wp_gain, atol=1e-13, rtol=0)
    assert np.allclose(a.gross_wp_gain - a.explicit_cost_wp, a.net_wp_gain, atol=1e-13, rtol=0)
    assert expected_gain(0.006, -0.008, DeliveryMixture(0.8, 0.2, 0), 0.0005) > 0.003
    assert expected_gain(0.006, -0.008, DeliveryMixture(0.2, 0.2, 0.6), 0.0005) < 0
    rows = [
        {"name": "eligible_starts", "value": len(d)},
        {"name": "standardized_queries", "value": len(q)},
        {"name": "verified_frozen_inputs", "value": len(verified)},
        {"name": "complete_state_summary_starts", "value": int(s.eligible_starts.sum())},
    ]
    pd.DataFrame(rows).to_csv(out / "integrity.csv", index=False)
