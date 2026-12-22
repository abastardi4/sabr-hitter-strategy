"""Paired uncertainty for fixed responses; no optimization within a draw."""

from pathlib import Path
import numpy as np
import pandas as pd
from ..config import load_config


def saved_fixed_response_intervals(root, out):
    """Transform preserved paired draws for deterministic delivery/null mixtures.

    Adverse-response and newly optimized-dose intervals are not available from
    these fixed-ratio draws, so they are deliberately absent from this table.
    """
    root, out = Path(root), Path(out)
    settings, _, mixtures = load_config(root)
    frame = pd.read_parquet(root / "results/uncertainty_draws.parquet")
    frame = frame[frame.scenario_id.str.endswith("::declared_response")].copy()
    rows = []
    for name, mix in mixtures:
        if mix.adverse:
            continue
        frame["value"] = mix.delivered * frame.net_gain - settings["attempt_cost_wp"]
        for key, part in frame.groupby("scenario_id"):
            values = part.value.to_numpy()
            alpha = 0.025
            probability_se = np.sqrt(alpha * (1 - alpha) / len(values))
            mc = np.quantile(
                values,
                [max(0.0, alpha - 1.96 * probability_se), min(1.0, alpha + 1.96 * probability_se)],
            )
            rows.append(
                dict(
                    query_id=key.split("::")[0],
                    assumption_set_id=name,
                    draw_count=len(values),
                    mean=float(values.mean()),
                    lower=float(np.quantile(values, 0.025)),
                    upper=float(np.quantile(values, 0.975)),
                    fraction_negative=float((values < 0).mean()),
                    lower_quantile_mc_low=float(mc[0]),
                    lower_quantile_mc_high=float(mc[1]),
                    boundary_precision_status="unresolved"
                    if mc[0] <= settings["threshold_wp"] <= mc[1]
                    else "resolved",
                    uncertainty_kind="preserved_paired_game_refits_fixed_joint_response_and_deterministic_null_delivery",
                    scope="standardized_fixed_K_0.02_HR_0.005_only",
                    response_identified=False,
                )
            )
    pd.DataFrame(rows).to_csv(out / "fixed_response_intervals.csv", index=False)


def refit_conditional_draws(root, queries, responses, *, draws=200, seed=20261221):
    """Explicit expensive API: full paired model refits for frozen query/actions.

    This propagates the frozen forecast/transition/WE estimation only; it does
    not estimate delivery, latent intention, or refit descriptive propensity
    models, which are not inputs to the joint response scenarios.
    """
    import joblib
    from ..pipeline import load_model_turns
    from ..uncertainty import SharedGameResampler, BootstrapConfig, frozen_model_refitter
    from ..bootstrap import evaluate_queries

    root = Path(root)
    bundle = joblib.load(root / "results/model.joblib")
    development = load_model_turns(root, range(2015, 2025))
    sampler = SharedGameResampler(
        {"models": development},
        evaluation_game_ids=queries.game_id.unique(),
        evaluation_start="2025-01-01",
    )
    fitter = frozen_model_refitter(bundle, development, n_threads=2)
    settings = BootstrapConfig(draws=draws, minimum_successful_draws=draws, seed=seed)
    rows = []
    for sample in sampler.samples(settings):
        fitted = fitter(dict(sample.game_weights), sample.draw_index)
        values = evaluate_queries(fitted, queries, responses=responses)
        for identity, estimate in values.estimates.items():
            rows.append(
                dict(
                    draw_id=sample.draw_index,
                    scenario_id=identity,
                    net_gain=estimate.net_gain,
                    contrast_supported=estimate.contrast_supported,
                )
            )
        if values.failures:
            raise ValueError("Frozen actions became infeasible during refit")
    return pd.DataFrame(rows)
