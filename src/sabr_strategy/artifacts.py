"""Immutable run directories and content-addressed input/source manifests."""

from contextlib import contextmanager
from pathlib import Path
import importlib.metadata
import json
import shutil
import tempfile
from .data import sha256_file, atomic_json


def inputs(root):
    root = Path(root)
    paths = [
        *sorted((root / "configs").glob("*.json")),
        *sorted(
            p
            for p in (root / "src").rglob("*.py")
            if "visualization" not in p.parts and p.name not in {"report.py", "case_report.py"}
        ),
        root / "results/model.joblib",
        root / "results/decisions_2025.parquet",
        root / "results/queries.parquet",
        root / "results/observed_opportunities_2025.parquet",
        root / "results/uncertainty_draws.parquet",
        root / "results/neutral_run_values.json",
        root / "data/processed/mechanics_league.parquet",
        root / "data/processed/mechanics_league.json",
        root / "results/case/shape_to_runs.csv",
        root / "results/case/state_frontiers.csv",
        root / "results/case/rolling_scores.csv",
        root / "results/case/offsets_3_fit_2024.csv",
        root / "results/case/event_prices.csv",
        root / "results/case/hitter_cards.csv",
        root / "results/case/case_exposure.csv",
        root / "results/case/swing_overlap.csv",
        root / "results/case/earlier_protection.csv",
        root / "results/case/earlier_protection_tight.csv",
        root / "results/case/transport_validation.csv",
        root / "results/case/challenger_3_2025.csv",
        root / "results/continuation_comparison.csv",
        root / "requirements.lock",
    ]
    return {p.relative_to(root).as_posix(): sha256_file(p) for p in paths}


@contextmanager
def staged_run(root, run_id):
    root = Path(root)
    destination = root / "results" / run_id
    if not run_id or Path(run_id).name != run_id or run_id.startswith("."):
        raise ValueError("A plain run ID is required")
    if destination.exists():
        raise FileExistsError("Runs are immutable; choose a new run ID")
    before = inputs(root)
    temporary = Path(tempfile.mkdtemp(prefix=".staging-", dir=root / "results"))
    try:
        yield temporary
        if before != inputs(root):
            raise RuntimeError("Inputs or source changed during execution")
        files = {
            p.relative_to(temporary).as_posix(): sha256_file(p)
            for p in sorted(temporary.rglob("*"))
            if p.is_file()
        }
        atomic_json(
            temporary / "manifest.json",
            {
                "schema_version": "3.0",
                "run_id": run_id,
                "source_and_input_hashes": before,
                "presentation_source_hashes_at_build": presentation_sources(root),
                "files": files,
                "versions": {
                    n: importlib.metadata.version(n)
                    for n in ("numpy", "pandas", "scipy", "scikit-learn", "pyarrow", "matplotlib")
                },
            },
        )
        temporary.rename(destination)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def verify_run(root, run_id, *, check_source=True):
    root = Path(root)
    out = root / "results" / run_id
    m = json.loads((out / "manifest.json").read_text())
    for name, expected in m["files"].items():
        if sha256_file(out / name) != expected:
            raise AssertionError("Changed output: " + name)
    if check_source and inputs(root) != m["source_and_input_hashes"]:
        raise AssertionError("Run source/input hashes differ")
    return {"run_id": run_id, "files_verified": len(m["files"]), "source_verified": check_source}


def presentation_sources(root):
    root = Path(root)
    return {
        p.relative_to(root).as_posix(): sha256_file(p)
        for p in sorted((root / "src/sabr_strategy/visualization").rglob("*"))
        if p.is_file() and p.suffix in {".py", ".html"}
    }


def table_dictionary(out):
    """Physical schemas and missingness from saved artifacts, with explicit owners."""
    import pandas as pd
    import pyarrow.parquet as pq

    out = Path(out)
    records = []
    for path in sorted(out.iterdir()):
        if path.suffix not in {".csv", ".parquet"}:
            continue
        if path.suffix == ".parquet":
            f = pq.ParquetFile(path)
            rows = f.metadata.num_rows
            schema = {field.name: str(field.type) for field in f.schema_arrow}
            nulls = {}
            for i, name in enumerate(f.schema_arrow.names):
                stats = [
                    f.metadata.row_group(g).column(i).statistics
                    for g in range(f.metadata.num_row_groups)
                ]
                nulls[name] = (
                    sum(s.null_count for s in stats)
                    if all(s is not None and s.null_count is not None for s in stats)
                    else None
                )
        else:
            frame = pd.read_csv(path)
            rows = len(frame)
            schema = {k: str(v) for k, v in frame.dtypes.items()}
            nulls = {k: int(v) for k, v in frame.isna().sum().items()}
        name = path.name
        producer = (
            "mechanics.estimate"
            if name.startswith(("mechanics", "tracking", "contact_profile", "pathway"))
            else "evaluation.practice"
            if name.startswith("practice")
            else "evaluation.policy"
            if name == "fixed_response_intervals.csv"
            else "valuation.prices"
            if name == "event_prices.parquet"
            else "valuation.neutral"
            if name.startswith(("neutral_reference", "neutral_endpoints"))
            else "policy.stress"
            if name.startswith(
                (
                    "contact_quality_stress",
                    "walk_loss_stress",
                    "ibb_and_calibration",
                    "case_candidate_joint_stress",
                )
            )
            else "policy.continuous"
            if name.startswith(("continuous_", "standardized_continuous_"))
            else "policy.case_matrix"
            if name.startswith(
                (
                    "case_decision_matrix",
                    "player_decision_summary",
                    "state_decision_map",
                    "player_adjustability",
                    "decision_slice_validation",
                    "full_distributions_examples",
                )
            )
            else "policy.pipeline"
        )
        records.append(
            {
                "path": name,
                "rows": rows,
                "columns": len(schema),
                "schema": schema,
                "null_counts": nulls,
                "sha256": sha256_file(path),
                "producer": producer,
                "consumers": ["visualization.report", "evaluation.release"],
                "units": "WP fields are probability per turn; dose columns are absolute probability mass; mechanical deltas use metric-specific mph/feet/degrees.",
            }
        )
    atomic_json(out / "data_dictionary.json", {"tables": records})
