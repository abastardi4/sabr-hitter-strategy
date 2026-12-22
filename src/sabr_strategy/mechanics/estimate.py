"""Compare observed mechanics on explicit exact, coarse and overlap targets.

Intervals are game-cluster linearization conditional on nuisance estimates.
They do not estimate instruction response or include propensity refit variation.
"""

import json
import os
import platform
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, SplineTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from ..capacity import FAMILIES, MECHANICS, SWINGS, _quantile_edges, _prepare_context
from ..data import atomic_json

NUMERIC = ["relative_x", "relative_z", "release_speed", "pfx_x", "pfx_z"]
CATEGORICAL = ["balls", "pitch_family", "stand", "p_throws", "batter"]


def features(frame):
    d = frame.copy()
    d["game_date"] = pd.to_datetime(d.game_date)
    d["pitch_family"] = d.pitch_type.map(FAMILIES).fillna("unknown")
    d["relative_x"] = pd.to_numeric(d.plate_x, errors="coerce") * np.where(d.stand.eq("L"), -1, 1)
    height = pd.to_numeric(d.sz_top, errors="coerce") - pd.to_numeric(d.sz_bot, errors="coerce")
    d["relative_z"] = (
        pd.to_numeric(d.plate_z, errors="coerce") - pd.to_numeric(d.sz_bot, errors="coerce")
    ) / height.where(height > 0)
    d["A"] = d.strikes.eq(2).astype(int)
    d["swing"] = d.description.isin(SWINGS)
    d["tracked"] = d[list(MECHANICS)].notna().all(axis=1)
    d["context_valid"] = (
        np.isfinite(d[NUMERIC].to_numpy(dtype=float, na_value=np.nan)).all(axis=1)
        & d.stand.isin(["L", "R"])
        & d.p_throws.isin(["L", "R"])
    )
    for column in CATEGORICAL:
        d[column] = d[column].astype(str)
    return d


def propensity_model(settings):
    transform = ColumnTransformer(
        [
            (
                "smooth",
                make_pipeline(
                    SplineTransformer(n_knots=4, degree=2, include_bias=False), StandardScaler()
                ),
                NUMERIC,
            ),
            ("categories", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ],
        sparse_threshold=1.0,
    )
    return make_pipeline(
        transform, LogisticRegression(C=settings["propensity_C"], max_iter=600, solver="lbfgs")
    )


def overlap_predictions(training, later, settings, seed, *, return_diagnostics=False):
    """Game-grouped out-of-fold development predictions and prior-only later fit."""
    games = np.array(sorted(training.game_pk.unique()))
    np.random.default_rng(seed).shuffle(games)
    fold = {g: i % settings["folds"] for i, g in enumerate(games)}
    assignments = training.game_pk.map(fold).to_numpy()
    pred = np.full(len(training), np.nan)
    fold_iterations = []
    for f in range(settings["folds"]):
        keep = assignments != f
        model = propensity_model(settings).fit(training.loc[keep], training.loc[keep, "A"])
        n_iter = int(model[-1].n_iter_.max())
        if n_iter >= model[-1].max_iter:
            raise RuntimeError(f"Propensity cross-fit fold {f} did not converge")
        fold_iterations.append(n_iter)
        pred[~keep] = model.predict_proba(training.loc[~keep])[:, 1]
    model = propensity_model(settings).fit(training, training.A)
    full_iterations = int(model[-1].n_iter_.max())
    if full_iterations >= model[-1].max_iter:
        raise RuntimeError("Propensity fit did not converge")
    later_pred = model.predict_proba(later)[:, 1]
    if return_diagnostics:
        return (
            pred,
            later_pred,
            {
                "solver": "lbfgs",
                "propensity_C": settings["propensity_C"],
                "max_iter": int(model[-1].max_iter),
                "tol": float(model[-1].tol),
                "folds": int(settings["folds"]),
                "fold_iterations": fold_iterations,
                "full_fit_iterations": full_iterations,
                "platform": platform.platform(),
                "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
                "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
            },
        )
    return pred, later_pred


def matched_weights(frame, keys):
    d = frame.copy()
    # Use all context-valid swings for the target counts and tracked counts for
    # the measurement denominator, matching the frozen estimator's convention.
    d["cell"] = list(map(tuple, d[keys].itertuples(index=False, name=None)))
    all_counts = (
        d.groupby(["cell", "A"]).size().unstack(fill_value=0).reindex(columns=[0, 1], fill_value=0)
    )
    tracked = (
        d[d.tracked]
        .groupby(["cell", "A"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=all_counts.index, columns=[0, 1], fill_value=0)
    )
    common = tracked.index[(tracked[0] >= 2) & (tracked[1] >= 2)]
    target = all_counts.loc[common].min(axis=1)
    table = {(cell, a): target.at[cell] / tracked.at[cell, a] for cell in common for a in (0, 1)}
    return np.array(
        [table.get((cell, a), 0.0) if t else 0.0 for cell, a, t in zip(d.cell, d.A, d.tracked)]
    )


def contrast(frame, weights, metric):
    """Joint game-cluster influence, retaining both groups of each game."""
    y = frame[metric].to_numpy(float)
    a = frame.A.to_numpy()
    w = np.asarray(weights, float)
    valid = np.isfinite(y) & np.isfinite(w) & (w > 0)
    w = np.where(valid, w, 0.0)
    y = np.where(valid, y, 0.0)
    totals = [w[a == g].sum() for g in (0, 1)]
    if min(totals) <= 0:
        return None
    means = [np.sum(w[a == g] * y[a == g]) / totals[g] for g in (0, 1)]
    influence = np.where(a == 1, w * (y - means[1]) / totals[1], -w * (y - means[0]) / totals[0])
    codes, games = pd.factorize(frame.game_pk)
    u = np.bincount(codes, weights=influence)
    se = float(np.sqrt((u @ u) * len(games) / (len(games) - 1))) if len(games) > 1 else None
    return means[1] - means[0], se


def diagnostics(frame, weights):
    a = frame.A.to_numpy()
    w = np.asarray(weights, float)
    ess = []
    coverage = []
    smd = {}
    for g in (0, 1):
        wg = w[a == g]
        ess.append(float(wg.sum() ** 2 / (wg @ wg)) if (wg @ wg) > 0 else 0.0)
        coverage.append(float((wg > 0).sum() / max(1, (a == g).sum())))
    for c in NUMERIC:
        y = frame[c].to_numpy(float)
        means = []
        var = []
        for g in (0, 1):
            mask = (a == g) & (w > 0)
            if not mask.any():
                means.append(np.nan)
                var.append(np.nan)
                continue
            mean = np.average(y[mask], weights=w[mask])
            means.append(mean)
            var.append(np.average((y[mask] - mean) ** 2, weights=w[mask]))
        scale = np.sqrt(np.mean(var))
        smd[c] = (
            float((means[1] - means[0]) / scale)
            if scale > 0
            else 0.0
            if means[1] == means[0]
            else np.nan
        )
    return (
        min(ess),
        min(coverage),
        max([abs(v) if np.isfinite(v) else np.inf for v in smd.values()]),
        smd,
    )


def weighted_distribution_gap(frame, weights, column):
    """Weighted two-group empirical CDF gap, evaluating after tied values."""
    a = frame.A.to_numpy()
    y = frame[column].to_numpy(float)
    w = np.asarray(weights, float)
    samples = []
    for group in [0, 1]:
        mask = (a == group) & (w > 0) & np.isfinite(y)
        x, weight = y[mask], w[mask]
        if not len(x):
            return None
        order = np.argsort(x, kind="stable")
        samples.append((x[order], weight[order]))
    knots = np.unique(np.concatenate([x for x, _ in samples]))
    cdfs = []
    for x, weight in samples:
        cdf = np.r_[0.0, np.cumsum(weight) / weight.sum()]
        cdfs.append(cdf[np.searchsorted(x, knots, side="right")])
    return float(np.max(np.abs(cdfs[1] - cdfs[0])))


def build_mechanics(root, out):
    root, out = Path(root), Path(out)
    config = json.loads((root / "configs/analysis.json").read_text())
    settings = config["mechanics"]
    d = features(pd.read_parquet(root / "data/processed/mechanics_league.parquet"))
    valid = d[d.swing & d.context_valid].copy().reset_index(drop=True)
    train = valid[valid.game_date.dt.year.eq(config["development_year"])].reset_index(drop=True)
    later = valid[valid.game_date.dt.year.eq(config["evaluation_year"])].reset_index(drop=True)
    if set(train.game_pk) & set(later.game_pk):
        raise ValueError("Game crosses development/evaluation boundary")
    print("Fitting prior-only league overlap model", len(train), len(later), flush=True)
    train["propensity"], later["propensity"], propensity_diagnostics = overlap_predictions(
        train, later, settings, config["seed"], return_diagnostics=True
    )
    valid = pd.concat([train, later], ignore_index=True)
    diagnostics_rows = []
    missing = []
    cohort = set(config["cohort"].values())
    zcrit = norm.ppf(0.5 + settings["interval_level"] / 2)
    for player, player_frame in valid.groupby("batter", sort=True):
        dev = d[d.batter.eq(player) & d.game_date.dt.year.eq(config["development_year"])]
        edges = {m: _quantile_edges(dev[m]) for m in ("release_speed", "pfx_x", "pfx_z")}
        prepared = _prepare_context(player_frame, edges)
        # The frozen preparation redefines tracked/A-compatible context fields.
        prepared["A"] = prepared.strikes.eq(2).astype(int)
        periods = [
            (year, "full_year", part) for year, part in prepared.groupby(prepared.game_date.dt.year)
        ]
        if int(player) in cohort:
            dev_part = prepared[prepared.game_date.dt.year.eq(config["development_year"])]
            periods.extend(
                [
                    (
                        config["development_year"],
                        "first_half",
                        dev_part[dev_part.game_date.dt.month.le(6)],
                    ),
                    (
                        config["development_year"],
                        "second_half",
                        dev_part[dev_part.game_date.dt.month.gt(6)],
                    ),
                ]
            )
        for year, window, part in periods:
            if not len(part):
                continue
            part = part.copy()
            overlap = np.where(part.A.eq(1), 1 - part.propensity, part.propensity) * part.tracked
            estimators = {"overlap": overlap}
            if int(player) in cohort:
                estimators["coarse"] = matched_weights(
                    part, ["balls", "pitch_family", "x_bin", "z_bin", "stand", "p_throws"]
                )
                estimators["exact"] = matched_weights(
                    part,
                    [
                        "balls",
                        "pitch_family",
                        "x_bin",
                        "z_bin",
                        "release_speed_bin",
                        "pfx_x_bin",
                        "pfx_z_bin",
                        "stand",
                        "p_throws",
                    ],
                )
            shared = np.logical_and.reduce([w > 0 for w in estimators.values()])
            for method, weight in estimators.items():
                for target, w in [("own_target", weight), ("shared_supported", weight * shared)]:
                    ess, coverage, balance, smd = diagnostics(part, w)
                    games = part.loc[w > 0, "game_pk"].nunique()
                    positive = w[w > 0]
                    maximum_weight = (
                        float(positive.max() / positive.mean()) if len(positive) else None
                    )
                    propensity = part.loc[w > 0, "propensity"]
                    quantiles = (
                        propensity.quantile([0.01, 0.5, 0.99]).to_list()
                        if len(propensity)
                        else [None, None, None]
                    )
                    distribution = {c: weighted_distribution_gap(part, w, c) for c in NUMERIC}
                    reasons = []
                    if ess < settings["minimum_ess"]:
                        reasons.append("insufficient_ess")
                    if coverage < settings["minimum_coverage"]:
                        reasons.append("insufficient_tracked_coverage")
                    if balance > settings["maximum_absolute_smd"]:
                        reasons.append("residual_mean_imbalance")
                    if games < settings["minimum_games"]:
                        reasons.append("too_few_games")
                    support = (
                        ess >= settings["minimum_ess"]
                        and coverage >= settings["minimum_coverage"]
                        and balance <= settings["maximum_absolute_smd"]
                        and games >= settings["minimum_games"]
                    )
                    for metric in MECHANICS:
                        estimate = contrast(part, w, metric)
                        delta, se = estimate if estimate else (np.nan, np.nan)
                        diagnostics_rows.append(
                            dict(
                                batter=int(player),
                                year=int(year),
                                window=window,
                                cohort=int(player) in cohort,
                                method=method,
                                target=target,
                                metric=metric,
                                delta=delta,
                                se=se,
                                lower=delta - zcrit * se if se is not None else np.nan,
                                upper=delta + zcrit * se if se is not None else np.nan,
                                minimum_group_ess=ess,
                                minimum_group_coverage=coverage,
                                maximum_absolute_smd=balance if np.isfinite(balance) else None,
                                independent_games=games,
                                descriptive_support=support,
                                n_context_valid_swings=len(part),
                                n_tracked_context_valid_swings=int(part.tracked.sum()),
                                maximum_relative_weight=maximum_weight,
                                propensity_p01=quantiles[0],
                                propensity_median=quantiles[1],
                                propensity_p99=quantiles[2],
                                unknown_pitch_family_fraction=float(
                                    part.pitch_family.eq("unknown").mean()
                                ),
                                support_reason_codes=json.dumps(reasons),
                                balance_json=json.dumps(
                                    {c: v if np.isfinite(v) else None for c, v in smd.items()},
                                    allow_nan=False,
                                ),
                                distribution_balance_json=json.dumps(distribution, allow_nan=False),
                                uncertainty_kind="game_cluster_linearization_conditional_on_fitted_weights",
                                response_identified=False,
                            )
                        )
        # Missingness denominator includes takes separately; mechanical absence
        # on takes is structural rather than failed tracking of a swing.
    for (year, description), part in d.groupby([d.game_date.dt.year, "description"]):
        missing.append(
            dict(
                year=int(year),
                description=description,
                opportunities=len(part),
                swings=int(part.swing.sum()),
                tracked_swings=int((part.tracked & part.swing).sum()),
            )
        )
    estimates = pd.DataFrame(diagnostics_rows)
    estimates.to_csv(out / "mechanics_estimates.csv", index=False)
    # These are descriptive pathway patterns, not effects of assigned intent.
    pathway_rows = []
    development = estimates[
        estimates.year.eq(config["development_year"])
        & estimates.method.eq("overlap")
        & estimates.target.eq("own_target")
    ]
    for name, player in config["cohort"].items():
        for action_id in [
            "shorten_preserve_plane",
            "shorten_preserve_plane_air_sensitivity",
            "shorten_flatten_plane",
        ]:
            flags = {}
            for window in ["full_year", "first_half", "second_half"]:
                p = development[
                    development.batter.eq(player) & development.window.eq(window)
                ].set_index("metric")
                ok = set(MECHANICS) <= set(p.index) and p.descriptive_support.all()
                if ok:
                    shortened = p.loc["swing_length", "upper"] < settings["swing_length_delta_feet"]
                    angle = p.loc["attack_angle"]
                    plane = (
                        (
                            angle["lower"] >= -settings["equivalence_angle_degrees"]
                            and angle["upper"] <= settings["equivalence_angle_degrees"]
                        )
                        if action_id.startswith("shorten_preserve")
                        else angle["upper"] < 0
                    )
                    ok = bool(shortened and plane)
                flags[window] = bool(ok)
            pathway_rows.append(
                {
                    "batter_mlbam": player,
                    "hitter_name": name,
                    "action_id": action_id,
                    "descriptive_mechanics_supported": flags["full_year"],
                    "half_window_replication": flags["first_half"] and flags["second_half"],
                    "training_cutoff": "2024-12-31",
                    "response_identified": False,
                    "evidence_scope": "observed_count_contrast_not_instruction_delivery",
                }
            )
    pd.DataFrame(pathway_rows).to_csv(out / "pathway_support.csv", index=False)
    pd.DataFrame(missing).to_csv(out / "tracking_by_outcome.csv", index=False)
    own = estimates[
        estimates.method.eq("overlap")
        & estimates.target.eq("own_target")
        & estimates.window.eq("full_year")
    ]
    # Empirical Bayes normal-normal pooling: estimate prior from development
    # players only. Later observations are used only as forecasting targets.
    comparisons = []
    profiles = []
    supported_both = (
        own.groupby(["batter", "year"]).descriptive_support.all().unstack(fill_value=False)
    )
    supported_both_ids = set(
        supported_both.index[
            supported_both.get(config["development_year"], False)
            & supported_both.get(config["evaluation_year"], False)
        ]
    )
    for metric, part in own.groupby("metric"):
        tr = part[part.year.eq(config["development_year"])].dropna(subset=["delta", "se"])
        te = part[part.year.eq(config["evaluation_year"])].dropna(subset=["delta", "se"])
        tr = tr[tr.se.gt(0) & tr.minimum_group_ess.ge(settings["minimum_ess"])]
        mu = float(np.average(tr.delta, weights=1 / tr.se**2))
        tau2 = max(0.0, float(np.mean((tr.delta - mu) ** 2 - tr.se**2)))
        paired = tr.merge(te, on="batter", suffixes=("_train", "_test"))
        shrink = tau2 / (tau2 + paired.se_train**2)
        paired["pooled_prediction"] = mu
        paired["personal_prediction"] = paired.delta_train
        paired["partial_prediction"] = mu + shrink * (paired.delta_train - mu)
        cohort_mask = paired.cohort_test.to_numpy()
        cohort_supported_mask = cohort_mask & paired.batter.isin(supported_both_ids).to_numpy()
        for population, mask in [
            ("league", np.ones(len(paired), dtype=bool)),
            ("cohort", cohort_mask),
            ("cohort_supported_both_years", cohort_supported_mask),
        ]:
            for method in ("pooled", "personal", "partial"):
                residual = (paired[method + "_prediction"] - paired.delta_test)[mask]
                predictive_variance = (
                    paired.se_test**2
                    + (
                        tau2
                        if method == "pooled"
                        else paired.se_train**2
                        if method == "personal"
                        else tau2 * (1 - shrink)
                    )
                )[mask]
                comparisons.append(
                    dict(
                        metric=metric,
                        method=method,
                        population=population,
                        players=int(np.sum(mask)),
                        cohort_players=int(paired.cohort_test[mask].sum()),
                        mae=float(residual.abs().mean()),
                        mse=float((residual**2).mean()),
                        predictive_interval_coverage=float(
                            (residual.abs() <= zcrit * np.sqrt(predictive_variance)).mean()
                        ),
                        prior_mean=mu,
                        prior_variance=tau2,
                        rank_correlation=float(
                            paired.loc[mask, method + "_prediction"].corr(
                                paired.loc[mask, "delta_test"], method="spearman"
                            )
                        )
                        if method != "pooled"
                        else None,
                        evaluation_status="retrospective_2025_research_reuse",
                    )
                )
        for row, pred in zip(paired.itertuples(), paired.partial_prediction):
            profiles.append(
                dict(
                    batter=row.batter,
                    metric=metric,
                    forecast_year=config["evaluation_year"],
                    partial_prediction=float(pred),
                    training_cutoff="2024-12-31",
                    response_identified=False,
                )
            )
    comparison = pd.DataFrame(comparisons)
    comparison.to_csv(out / "mechanics_transfer.csv", index=False)
    pd.DataFrame(profiles).to_csv(out / "mechanics_profiles.csv", index=False)
    profile_runs = pd.read_csv(root / "results/case/shape_to_runs.csv")
    profile_runs.to_csv(out / "contact_profile_downstream.csv", index=False)
    summary = {
        "league_pitch_rows": len(d),
        "context_valid_swing_rows": len(valid),
        "development_swings": len(train),
        "later_swings": len(later),
        "league_players": int(valid.batter.nunique()),
        "cohort_players": 27,
        "personal_contact_promoted": False,
        "personal_contact_reason": "Prior personal contact profiles worsen one-run MSE in both evaluated seasons.",
        "mechanical_response_identifies_instruction_effect": False,
        "uncertainty_scope": "Game-cluster linearization with fitted weighting functions held fixed; not a full nuisance-refit interval.",
        "development_prediction": "Game-grouped cross-fitting; later predictions use a model fitted only to 2024 swings.",
        "propensity_fit": propensity_diagnostics,
        "cohort_supported_both_years": int(len(cohort & supported_both_ids)),
    }
    atomic_json(out / "mechanics_summary.json", summary)
    return summary
