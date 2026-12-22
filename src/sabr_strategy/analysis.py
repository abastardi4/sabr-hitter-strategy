"""Current research stages; calculations and presentation have separate owners."""

import json
from pathlib import Path
import joblib
import pandas as pd
from .artifacts import staged_run, table_dictionary
from .config import load_config
from .data import atomic_json
from .policy.pipeline import build_policy
from .policy.case_matrix import build_case_decision_outputs
from .mechanics.estimate import build_mechanics
from .evaluation.policy import saved_fixed_response_intervals
from .evaluation.practice import build_practice_design


def run_analysis(root, run_id):
    root = Path(root)
    with staged_run(root, run_id) as out:
        build_mechanics(root, out)
        print("Computing conditional game-state prices and delivery policies", flush=True)
        policy_record = build_policy(root, out)
        saved_fixed_response_intervals(root, out)
        build_practice_design(root, out)
        print("Building 27-player conditional case decision matrix and stress tables", flush=True)
        settings, _, mixtures = load_config(root)
        actions_cfg = json.loads((root / "configs/actions.json").read_text())
        bundle = joblib.load(root / "results/model.joblib")
        prices = pd.read_parquet(out / "event_prices.parquet")
        evidence = pd.read_csv(out / "pathway_support.csv")
        fixed = pd.read_parquet(out / "recommendations.parquet")
        cont_df = pd.read_csv(out / "continuous_stress.csv")
        case_summary = build_case_decision_outputs(
            root,
            out,
            run_id,
            bundle,
            prices,
            evidence,
            settings,
            actions_cfg,
            mixtures,
            fixed,
            cont_df,
        )
        policy_record.update(case_summary)
        atomic_json(out / "policy_summary.json", policy_record)
        table_dictionary(out)
    return root / "results" / run_id
