"""Independent historical pricing and frozen-reference benchmark reproduction."""

from pathlib import Path
import os
import subprocess
import sys
import shutil
from .data import atomic_json, sha256_file

BASELINE = "41a6e26618720277d8dfe0ca8a5a62608168be87"
STEPS = [
    ("historical_halves", []),
    ("case_prices", []),
    ("refit", []),
    ("late_check", []),
    ("profiles", []),
    ("validate_prices", []),
    ("one_strike", []),
    ("one_strike", ["--tight"]),
    ("pitchless_check", []),
    ("screens", []),
    ("explorer", []),
    ("diagnostics", []),
    ("pitch_probe", []),
    ("challenger", ["--classes", "1"]),
    ("challenger", ["--classes", "3"]),
    ("challenger", ["--classes", "6"]),
    ("rolling_inputs", []),
    ("rolling_scores", []),
    ("aggregate", []),
    ("pitch_validation", []),
    ("continuations", []),
    ("contrasts", []),
    ("summaries", []),
    ("figure", []),
    ("pitchless_check", []),
    ("opportunity_test", []),
    ("integrity", []),
    ("verify_saved", []),
]


def validate_saved(root):
    """Read-only validation of distributed scientific tables."""
    import pandas as pd
    import numpy as np

    root = Path(root)
    out = root / "results/case"
    f = pd.read_csv(out / "state_frontiers.csv")
    assert (
        len(f) == 1440 and not f.duplicated(["era", "state", "outs", "bases", "replacement"]).any()
    )
    x = f.query("era=='full' and outs==1 and bases==4 and replacement=='ordinary'").set_index(
        "state"
    )
    np.testing.assert_allclose(
        x.loc[["home_down_0", "home_down_1", "home_down_2"], "win_break_even"],
        [0.508043677, 1.970894022, 6.677073641],
        atol=1e-8,
        rtol=0,
    )
    assert not bool(x.loc["home_down_2", "open_window"])
    hist = pd.read_csv(out / "half_inputs.csv").query("year<2025")
    assert hist.complete_nonfinal.sum() == 1547527 and hist.scoreboard_errors.sum() == 0
    assert hist.scoreboard_links.sum() == 382087
    cards = pd.read_csv(out / "case_hitters.csv")
    assert len(cards) == 27 and cards.hitter.nunique() == 27
    exposure = pd.read_csv(out / "case_exposure.csv")
    assert len(exposure) == 27
    d = pd.read_csv(out / "delta_ledger_2025.csv")
    assert len(d) == 17204 and d.turn_id.is_unique
    assert d.declared_wp.notna().all() and (~d.value_model_supported).sum() == 702
    assert (d.declared_wp > 0.003).sum() == 30 and d.strict.sum() == 23
    assert (d.strict & (d.declared_league > 0.003)).sum() == 9
    annual = pd.read_csv(out / "rolling_scores.csv")
    pooled = pd.read_csv(out / "pooled_scores.csv")
    assert set(annual.test_year) == set(range(2019, 2026))
    return {
        "historical_starts": 1547527,
        "frontier_scenarios": 1440,
        "hitter_cards": 27,
        "observed_starts": 17204,
        "absolute_value_supported": 16502,
        "contrast_supported": 17204,
        "historical_links": 382087,
        "price_draws": 1000,
        "policy_deployments": 0,
    }


def reproduce(root):
    """Rebuild in an isolated workspace; publish tables only after all steps pass.

    Current installed package stages read preserved processed inputs. The
    original comparator remains hash identified; no historical Git checkout or
    source-data network request is needed when distributed inputs are present.
    """
    root = Path(root).resolve()
    workspace = root / "work/case_study"
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / "output").mkdir(exist_ok=True)
    scripts = root / "scripts/case_study"
    shutil.copy2(scripts / "explorer_template.txt", workspace / "explorer_template.txt")
    env = {
        **os.environ,
        "PYTHONPATH": str(root / "src"),
        "SABR_CASE_ROOT": str(workspace),
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "2",
    }
    logs = workspace / "logs"
    logs.mkdir(exist_ok=True)
    records = []
    for name, args in STEPS:
        print("Case study:", name, *args, flush=True)
        log = logs / (name + ("_" + args[-1] if args else "") + ".log")
        with log.open("w") as handle:
            subprocess.run(
                [sys.executable, "-m", "sabr_strategy.studies.runner", name, *args],
                cwd=root,
                env=env,
                stdout=handle,
                stderr=subprocess.STDOUT,
                check=True,
            )
        records.append(
            {
                "script": name,
                "args": args,
                "sha256": sha256_file(root / "src/sabr_strategy/studies" / (name + ".py")),
            }
        )
    out = root / "results/case"
    out.mkdir(exist_ok=True)
    for path in (workspace / "output").glob("*.csv"):
        if path.name not in {
            "actual_measures.csv",
            "standardized_measures.csv",
            "integrity.csv",
            "margin_groups.csv",
        }:
            shutil.copy2(path, out / path.name)
    shutil.copy2(workspace / "SABR_Tradeoffs.html", out / "tradeoffs.html")
    shutil.copy2(workspace / "output/three_situations.png", root / "figures/three_situations.png")
    atomic_json(
        out / "execution.json",
        {
            "comparison_reference_commit": BASELINE,
            "execution_source": "current_installed_package",
            "steps": records,
            "validation": validate_saved(root),
        },
    )
    return validate_saved(root)
