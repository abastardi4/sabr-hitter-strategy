"""Config-driven dual-model and dual-contact-mix stress test for repeated-mechanics hitters.
Run from the repository root against a verified analysis run. Output directory must be new.
"""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sabr_strategy.artifacts import verify_run
from sabr_strategy.config import load_config
from sabr_strategy.policy.pipeline import run_joint_stress


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="strategy-v7")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threshold-wp", type=float, default=None)
    parser.add_argument("--attempt-cost-wp", type=float, default=None)
    args = parser.parse_args(argv)
    root = Path.cwd()
    verify_run(root, args.run_id)
    settings, _, mixtures = load_config(root)
    actions_cfg = json.loads((root / "configs/actions.json").read_text())
    if args.threshold_wp is not None:
        settings["threshold_wp"] = args.threshold_wp
    if args.attempt_cost_wp is not None:
        settings["attempt_cost_wp"] = args.attempt_cost_wp
    s = root / "results" / args.run_id
    bundle = joblib.load(root / "results/model.joblib")
    actual = pd.read_parquet(
        s / "candidate_responses.parquet",
        filters=[("population", "==", "actual"), ("replacement", "in", ["ground", "ordinary"])],
    )
    fixed = pd.read_parquet(s / "recommendations.parquet")
    evidence = pd.read_csv(s / "pathway_support.csv")
    args.out.mkdir(parents=True, exist_ok=False)
    result = run_joint_stress(
        bundle,
        actual,
        fixed,
        evidence,
        settings,
        mixtures,
        out=args.out,
        bb_loss=float(actions_cfg["bb_loss"]),
    )
    print(result["summary"].to_string(index=False))
    if args.threshold_wp is None and args.attempt_cost_wp is None:
        saved = pd.read_csv(s / "joint_stress_summary.csv")
        pd.testing.assert_frame_equal(result["summary"], saved)
    return result


if __name__ == "__main__":
    main()
