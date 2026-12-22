"""Run from the locked project root. Create out-of-time inputs for the calibration replay.
2018-2023 use the repo's fixed contextual model. 2024 and 2025 use its saved, past-trained forecasts.
No downloaded serialized model is opened. All intermediate files stay in the analysis workspace.
"""

import gc
import hashlib
import json
from pathlib import Path
import os
import numpy as np
import pandas as pd
from sabr_strategy.models import ConditionalHOAModel, accepted_turns, available_dates, outcome_keys


def load(year):
    t = pd.read_parquet(f"data/processed/turns_{year}.parquet", columns=cols)
    return accepted_turns(t).reset_index(drop=True)


def generate(year):
    t = load(year)
    t = t[t.hoa_estimation_eligible].reset_index(drop=True)
    assert t.turn_id.is_unique
    if year < 2024:
        past = pd.concat([load(y) for y in range(year - 3, year)], ignore_index=True)
        assert available_dates(past).max() < t.game_date.min()
        assert not set(t.game_id) & set(past.game_id)
        m = ConditionalHOAModel(300.0, True, 3).fit(past)
        cutoff = m.cutoff
        del past
        p = m.predict_proba(t)
    else:
        saved = (
            pd.read_parquet(f"results/hoa_predictions_{year}.parquet")
            .set_index("turn_id")
            .loc[t.turn_id]
        )
        assert saved.index.is_unique and saved.model_name.eq("context_300").all()
        cutoff = pd.to_datetime(saved.training_cutoff).max().isoformat()
        assert pd.Timestamp(cutoff) < t.game_date.min()
        p = saved.filter(regex="^p_").rename(columns=lambda x: x[2:]).reset_index(drop=True)
    q = p.to_numpy()
    assert np.min(q) >= 0 and np.max(abs(q.sum(axis=1) - 1)) < 1e-12 and np.isfinite(q).all()
    ev = pd.Index(events)
    groups = ev.get_indexer([k.split("|")[0] for k in p.columns])
    groups[groups < 0] = len(events)
    A = np.eye(len(events) + 1)[groups]
    truth = p.columns.get_indexer(outcome_keys(t))
    observed = np.where(truth < 0, 0.0, q[np.arange(len(t)), truth])
    Q = q @ A
    sq = q * q @ A
    f = t[
        [
            "game_id",
            "turn_id",
            "inning",
            "outs",
            "bases",
            "bottom",
            "home_bats_first",
            "scheduled",
            "score_diff",
            "primary_outcome",
            "pitchless_intentional_walk",
            "batter_id",
        ]
    ].copy()
    f["prob_observed"] = observed
    for j in range(len(events) + 1):
        f[f"q{j}"] = Q[:, j]
        f[f"sq{j}"] = sq[:, j]
    f.to_parquet(cache / f"replay_{year}.parquet", index=False)
    return dict(
        year=year,
        source="local_original_code" if year < 2024 else "archived",
        train_first=year - 3,
        train_last=year - 1,
        cutoff=cutoff,
        test_start=t.game_date.min().isoformat(),
        turns=len(t),
        games=t.game_id.nunique(),
        zero_probability=int((observed == 0).sum()),
    )


def main():
    global a, base, cache, cols, dig, events, manifest, out, path, rows, y
    base = Path(
        os.environ.get(
            "SABR_CASE_ROOT", str(Path(__file__).resolve().parents[3] / "work/case_study")
        )
    )
    cache = base / "work"
    cache.mkdir(exist_ok=True)
    out = base / "output"
    out.mkdir(exist_ok=True)
    events = [
        "intentional_walk",
        "sac_fly",
        "grounded_into_double_play",
        "sac_bunt",
        "home_run",
        "fielders_choice",
    ]
    cols = [
        "turn_id",
        "game_id",
        "game_date",
        "completion_date",
        "batter_id",
        "pitcher_id",
        "bats",
        "throws",
        "inning",
        "outs",
        "bases",
        "bottom",
        "home_bats_first",
        "scheduled",
        "automatic_runner",
        "score_diff",
        "primary_outcome",
        "contact_type",
        "accepted",
        "eligible_start",
        "hoa_estimation_eligible",
        "pitchless_intentional_walk",
    ]
    manifest = json.loads(Path("results/fit_inputs.json").read_text())
    from sabr_strategy.evaluation.reference import verify_fit_inputs

    verify_fit_inputs(Path.cwd())
    rows = []
    for y in range(2018, 2026):
        a = generate(y)
        rows.append(a)
        print(a, flush=True)
        gc.collect()
    pd.DataFrame(rows).to_csv(out / "fold_inputs.csv", index=False)
