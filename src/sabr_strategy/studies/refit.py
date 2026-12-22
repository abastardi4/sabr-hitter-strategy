"""Rebuild only the selected point models from processed data. No unpickling downloaded models."""

import gc
import hashlib
import json
from pathlib import Path
import os
import joblib
from sabr_strategy.models import (
    ConditionalHOAModel,
    JointTransitionModel,
    ModelBundle,
    MonotoneWinModel,
)
from sabr_strategy.pipeline import load_model_turns


def main():
    global b, f, h, name, out, root, sha, tr, w
    root = Path(".")
    from sabr_strategy.evaluation.reference import verify_fit_inputs

    verify_fit_inputs(root)
    out = (
        Path(
            os.environ.get(
                "SABR_CASE_ROOT", str(Path(__file__).resolve().parents[3] / "work/case_study")
            )
        )
        / "output"
    )
    out.mkdir(exist_ok=True)
    f = load_model_turns(root, range(2015, 2025))
    print("Fitting selected win model", len(f), flush=True)
    w = MonotoneWinModel("tree", max_iter=120, n_threads=2).fit(f)
    gc.collect()
    print("Fitting selected natural approach model", flush=True)
    h = ConditionalHOAModel(300.0, True).fit(f)
    gc.collect()
    print("Fitting transition model", flush=True)
    tr = JointTransitionModel().fit(f)
    b = ModelBundle(w, h, tr, {})
    joblib.dump(b, out / "local_fit.joblib", compress=3)
    print("Done", flush=True)
