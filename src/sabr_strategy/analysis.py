"""Current research stages; calculations and presentation have separate owners."""

from pathlib import Path
from .artifacts import staged_run, table_dictionary
from .policy.pipeline import build_policy
from .mechanics.estimate import build_mechanics
from .evaluation.policy import saved_fixed_response_intervals
from .evaluation.practice import build_practice_design


def run_analysis(root, run_id):
    root = Path(root)
    with staged_run(root, run_id) as out:
        build_mechanics(root, out)
        print("Computing conditional game-state prices and delivery policies", flush=True)
        build_policy(root, out)
        saved_fixed_response_intervals(root, out)
        build_practice_design(root, out)
        table_dictionary(out)
    return root / "results" / run_id
