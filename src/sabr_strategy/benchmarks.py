"""Frozen count-prior and contextual natural-outcome confirmation benchmarks."""

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from .data import atomic_json
from .models import fit_count_prior, outcome_keys, _legal_target


def count_benchmarks(root):
    root = Path(root)
    b = joblib.load(root / "results/model.joblib")
    h = b.hoa
    all_turns = pd.read_parquet(root / "data/processed/cohort_turns.parquet")
    frame = all_turns[all_turns.year.eq(2025) & all_turns.hoa_estimation_eligible].copy()
    hitters = sorted(all_turns.batter_id.unique())
    counts = np.vstack([h.hitter_counts.get(name, np.zeros(len(h.outcomes))) for name in hitters])
    prior = fit_count_prior(counts[counts.sum(axis=1) > 0], allow_empty_categories=True)
    target = outcome_keys(frame)
    vocabulary = sorted(set(h.outcomes) | set(target))
    index = {key: i for i, key in enumerate(vocabulary)}
    source_index = {key: i for i, key in enumerate(h.outcomes)}
    rows = frame.to_dict("records")
    matrices = {}
    for label, alpha in (("league_count_prior", h.alpha), ("cohort_count_prior", prior["alpha"])):
        probability = np.zeros((len(frame), len(vocabulary)))
        for i, row in enumerate(rows):
            n = h.hitter_counts.get(row["batter_id"], np.zeros(len(h.outcomes)))
            q = (n + alpha) / (n.sum() + alpha.sum())
            legal = np.asarray(
                [
                    _legal_target(key.split("|")[0], int(row["outs"]), int(row["bases"]), row)
                    for key in h.outcomes
                ]
            )
            q = q * legal
            q = q / q.sum()
            for key, j in source_index.items():
                probability[i, index[key]] = q[j]
        matrices[label] = probability
    matrices["frozen_contextual_model"] = (
        h.predict_proba(frame).reindex(columns=vocabulary, fill_value=0.0).to_numpy()
    )
    y = np.asarray([index[key] for key in target])
    onehot = np.eye(len(vocabulary))[y]
    metrics = []
    calibration = []
    for label, p in matrices.items():
        actual = p[np.arange(len(p)), y]
        loss = -np.log(np.maximum(actual, np.finfo(float).tiny))
        brier = ((p - onehot) ** 2).sum(axis=1)
        by_hitter = (
            pd.DataFrame({"hitter": frame.batter_id.to_numpy(), "loss": loss, "brier": brier})
            .groupby("hitter")[["loss", "brier"]]
            .mean()
        )
        metrics.append(
            {
                "model": label,
                "confirmation_year": 2025,
                "n_turns": len(frame),
                "n_hitters": frame.batter_id.nunique(),
                "log_loss": float(loss.mean()),
                "brier": float(brier.mean()),
                "equal_hitter_log_loss": float(by_hitter.loss.mean()),
                "equal_hitter_brier": float(by_hitter.brier.mean()),
                "zero_probability_observations": int((actual == 0).sum()),
            }
        )
        for j, key in enumerate(vocabulary):
            calibration.append(
                {
                    "model": label,
                    "outcome": key,
                    "denominator_turns": len(frame),
                    "observed_count": int((y == j).sum()),
                    "predicted_mean": float(p[:, j].mean()),
                    "observed_fraction": float((y == j).mean()),
                }
            )
    pd.DataFrame(metrics).to_csv(root / "results/hoa_baseline_benchmarks.csv", index=False)
    pd.DataFrame(calibration).to_csv(root / "results/hoa_class_calibration.csv", index=False)
    atomic_json(
        root / "results/hoa_prior_benchmarks.json",
        {
            "cohort_prior": {
                k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in prior.items()
            },
            "outcome_order": list(h.outcomes),
            "league_prior_strength": float(h.alpha.sum()),
            "fitting_window": "Frozen production natural-outcome history through 2024",
            "legal_support": "All three benchmarks use identical physical primary-outcome support conditioning",
            "interpretation": "Retrospective 2025 comparison on fixed-cohort response-attributable turn starts. Production model selection used 2024; this comparator does not reselect it or identify a strategy effect.",
        },
    )
    return metrics
