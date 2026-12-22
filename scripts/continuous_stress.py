"""Continuous SciPy HiGHS linear-optimization stress search over absolute K/HR doses.
Run from the repository root against a verified analysis run. Output directory must be new.
"""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sabr_strategy.artifacts import verify_run
from sabr_strategy.config import load_config
from sabr_strategy.policy.continuous import run_continuous_stress
from sabr_strategy.policy.pipeline import EPS


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="strategy-v7")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threshold-wp", type=float, default=None)
    parser.add_argument("--attempt-cost-wp", type=float, default=None)
    parser.add_argument("--bb-loss", type=float, default=None)
    parser.add_argument("--population", choices=["actual", "standardized"], default="actual")
    parser.add_argument("--all-hitters", action="store_true")
    args = parser.parse_args(argv)
    root = Path.cwd()
    verify_run(root, args.run_id)
    settings, _, mixtures = load_config(root)
    if args.threshold_wp is not None:
        settings["threshold_wp"] = args.threshold_wp
    if args.attempt_cost_wp is not None:
        settings["attempt_cost_wp"] = args.attempt_cost_wp
    actions_cfg = json.loads((root / "configs/actions.json").read_text())
    delivery_cfg = json.loads((root / "configs/delivery_scenarios.json").read_text())
    s = root / "results" / args.run_id
    bundle = joblib.load(root / "results/model.joblib")
    prices = pd.read_parquet(s / "event_prices.parquet")
    evidence = pd.read_csv(s / "pathway_support.csv")
    fixed = pd.read_parquet(s / "recommendations.parquet")
    args.out.mkdir(parents=True, exist_ok=False)
    frame, costs = run_continuous_stress(
        bundle,
        prices,
        evidence,
        settings,
        actions_cfg,
        mixtures,
        population=args.population,
        restrict_to_repeaters=not args.all_hitters,
        bb_loss=args.bb_loss,
        cost_grid=delivery_cfg["cost_sensitivity_wp"],
        fixed_delivered_gain=fixed.delivered_gain_wp if args.population == "actual" else None,
        out=args.out,
        eps=EPS,
    )
    print(frame.to_string(index=False))
    print(costs.to_string(index=False))
    is_default = (
        args.threshold_wp is None
        and args.attempt_cost_wp is None
        and args.bb_loss is None
        and args.population == "actual"
        and not args.all_hitters
    )
    if is_default:
        pd.testing.assert_frame_equal(
            pd.read_csv(args.out / "continuous_stress.csv"),
            pd.read_csv(s / "continuous_stress.csv"),
        )
        pd.testing.assert_frame_equal(
            pd.read_csv(args.out / "continuous_cost_sensitivity.csv"),
            pd.read_csv(s / "continuous_cost_sensitivity.csv"),
        )
    return frame, costs


if __name__ == "__main__":
    main()
