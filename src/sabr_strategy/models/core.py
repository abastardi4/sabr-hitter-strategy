"""Time-separated natural-outcome, joint-transition and win models.

Only pre-decision fields enter predictors. Transition targets remain complete
joint destinations. Model selection uses development validation, never the
final confirmation period; all fitted stages accept common game multiplicities.
"""

from __future__ import annotations

from collections import Counter, defaultdict

from copy import copy

from dataclasses import dataclass

from math import fsum

import json

from typing import Mapping

import numpy as np

import pandas as pd

from scipy.sparse import csr_matrix

from scipy.optimize import minimize

from scipy.special import expit, gammaln, digamma

from sklearn.ensemble import HistGradientBoostingClassifier

from sklearn.metrics import log_loss, brier_score_loss

from threadpoolctl import threadpool_limits

from ..engine import Branch, State, advance, validate_branch, validate_state, resolve_walkoff_branch

STATE_COLUMNS = (
    "inning",
    "bottom",
    "score_diff",
    "outs",
    "bases",
    "scheduled",
    "automatic_runner",
    "home_bats_first",
)

MODEL_INPUT_COLUMNS = (
    *STATE_COLUMNS,
    "game_id",
    "turn_id",
    "game_date",
    "completion_date",
    "home_win",
    "batter_id",
    "pitcher_id",
    "bats",
    "throws",
    "primary_outcome",
    "contact_type",
    "runs",
    "last_play_runs",
    "intervening_runs",
    "prior_components_json",
    "outs_after",
    "bases_after",
    "completes_pa",
    "third_out_force",
    "batter_out_before_first",
    "ends_game",
    "termination_type",
    "accepted",
    "eligible_start",
    "hoa_estimation_eligible",
)

PREDECISION_FIELDS = frozenset(
    (
        *STATE_COLUMNS,
        "game_date",
        "game_id",
        "turn_id",
        "batter_id",
        "pitcher_id",
        "bats",
        "throws",
        "site",
        "pitcher_quality",
    )
)

WE_FEATURES = (
    "score_diff",
    "score_per_time",
    "signed_log_score",
    "bottom",
    "batting_home",
    "outs",
    "batting_outs",
    "first",
    "second",
    "third",
    "batting_first",
    "batting_second",
    "batting_third",
    "regulation_halves_remaining",
    "extra_depth",
    "scheduled",
    "automatic_runner",
    "home_bats_first",
    "modern_rules",
)

PRIMARY_OUTCOMES = frozenset(
    (
        "out",
        "strikeout",
        "single",
        "walk",
        "double",
        "home_run",
        "grounded_into_double_play",
        "hit_by_pitch",
        "sac_fly",
        "reached_on_error",
        "fielders_choice",
        "triple",
        "intentional_walk",
        "other_double_play",
        "sac_bunt",
        "non_pa",
        "interference",
        "strikeout_safe",
        "triple_play",
    )
)

CONTACT_TYPES = frozenset(
    (
        "unknown",
        "ground_ball",
        "fly_ball",
        "line_drive",
        "popup",
        "bunt_ground",
        "bunt_popup",
        "bunt_line",
    )
)

NONCONTACT = frozenset(
    (
        "strikeout",
        "walk",
        "intentional_walk",
        "hit_by_pitch",
        "interference",
        "strikeout_safe",
        "non_pa",
    )
)


def accepted_turns(frame: pd.DataFrame) -> pd.DataFrame:
    """Select explicitly accepted decision starts; never inspect later results for eligibility."""
    mask = pd.Series(True, index=frame.index)
    for flag in ("accepted", "eligible_start"):
        if flag in frame:
            if frame[flag].isna().any():
                raise ValueError(f"Missing eligibility field {flag}")
            mask &= frame[flag].astype(bool)
    return frame.loc[mask]


def _require(frame, columns):
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required fields: {sorted(missing)}")
    if frame[list(columns)].isna().any().any():
        raise ValueError(f"Nulls in required fields: {list(columns)}")


def _weights(frame, game_weights=None):
    if game_weights is None:
        return np.ones(len(frame), dtype=float)
    values = frame.game_id.astype(str).map(game_weights)
    if values.isna().any() or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Game resampling weights must cover every row and be finite nonnegative")
    return values.to_numpy(float)


def available_dates(frame):
    """Date a complete game's labels/history became available."""
    dates = pd.to_datetime(frame.game_date)
    if "completion_date" in frame:
        completion = pd.to_datetime(frame.completion_date)
        dates = pd.concat([dates, completion], axis=1).max(axis=1)
    return dates


def state_from_row(row) -> State:
    return State(
        int(row["inning"]),
        bool(row["bottom"]),
        int(row["score_diff"]),
        int(row["outs"]),
        int(row["bases"]),
        int(row["scheduled"]),
        bool(row["automatic_runner"]),
        bool(row["home_bats_first"]),
    )


def branch_from_row(row, probability=1.0) -> Branch:
    return Branch(
        float(probability),
        int(row["runs"]),
        int(row["outs_after"]),
        int(row["bases_after"]),
        bool(row["completes_pa"]),
        str(row["primary_outcome"]),
        str(row.get("contact_type", "unknown")),
        bool(row.get("third_out_force", False)),
        bool(row.get("batter_out_before_first", False)),
        int(row["last_play_runs"]) if "last_play_runs" in row else None,
    )


def predecision_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """An explicit allowlist; future outcomes may be present but cannot affect these fields."""
    _require(frame, STATE_COLUMNS)
    result = frame[[c for c in frame if c in PREDECISION_FIELDS]].copy()
    for c in ("inning", "outs", "bases", "scheduled", "score_diff"):
        values = pd.to_numeric(result[c], errors="raise")
        if not np.isfinite(values).all() or not (values == np.floor(values)).all():
            raise ValueError(f"Invalid integer state field {c}")
        result[c] = values.astype(np.int64)
    for c in ("bottom", "automatic_runner", "home_bats_first"):
        if not result[c].isin([True, False, 0, 1]).all():
            raise ValueError(f"Invalid Boolean state field {c}")
        result[c] = result[c].astype(bool)
    if (
        (result.inning < 1)
        | (result.scheduled < 1)
        | ~result.outs.between(0, 3)
        | ~result.bases.between(0, 7)
    ).any():
        raise ValueError("State fields outside the legal domain")
    return result


def we_features(frame: pd.DataFrame) -> np.ndarray:
    f = predecision_frame(frame)
    if (f.outs >= 3).any():
        raise ValueError("Resolve half-ending states before feature construction")
    d = f.score_diff.to_numpy(float)
    bottom = f.bottom.to_numpy(float)
    batting = np.where(f.bottom != f.home_bats_first, 1.0, -1.0)
    outs = f.outs.to_numpy(float)
    bases = f.bases.to_numpy(int)
    remaining = np.maximum(0, 2 * (f.scheduled - f.inning).to_numpy(float) + 2 - bottom)
    one, two, three = ((bases & bit) > 0 for bit in (1, 2, 4))
    year = (
        pd.to_datetime(f.game_date).dt.year.to_numpy()
        if "game_date" in f
        else np.full(len(f), 2025)
    )
    return np.column_stack(
        (
            d,
            d / np.sqrt(remaining + 1),
            np.sign(d) * np.log1p(np.abs(d)),
            bottom,
            (batting + 1) / 2,
            outs,
            batting * outs,
            one,
            two,
            three,
            batting * one,
            batting * two,
            batting * three,
            remaining,
            np.log1p(np.maximum(0, (f.inning - f.scheduled).to_numpy(float))),
            f.scheduled.to_numpy(float),
            f.automatic_runner.to_numpy(float),
            f.home_bats_first.to_numpy(float),
            (year >= 2020).astype(float),
        )
    )


def outcome_keys(frame: pd.DataFrame) -> pd.Series:
    _require(frame, ("primary_outcome", "contact_type"))
    primary, contact = frame.primary_outcome.astype(str), frame.contact_type.astype(str)
    unknown = set(primary.unique()) - PRIMARY_OUTCOMES
    contacts = set(contact.unique()) - CONTACT_TYPES
    if unknown or contacts:
        raise ValueError(
            f"Unrecognized detailed outcome/contact types: {sorted(unknown)}, {sorted(contacts)}"
        )
    contact = contact.where(~primary.isin(NONCONTACT), "unknown")
    return primary + "|" + contact


def fit_count_prior(
    counts: np.ndarray, maxiter: int = 1000, *, allow_empty_categories=False
) -> dict:
    """Dirichlet–multinomial count marginal likelihood, with analytic gradient."""
    counts = np.asarray(counts, dtype=float)
    if (
        counts.ndim != 2
        or min(counts.shape) < 2
        or not np.isfinite(counts).all()
        or (counts < 0).any()
    ):
        raise ValueError("Expected a finite, nonnegative hitter-by-outcome count matrix")
    if (counts.sum(axis=1) <= 0).any() or (
        not allow_empty_categories and (counts.sum(axis=0) <= 0).any()
    ):
        raise ValueError("Every fitted hitter and target category needs observed support")
    if np.count_nonzero(counts.sum(axis=0)) < 2:
        raise ValueError("At least two weighted outcome categories need observed support")
    total = counts.sum(axis=1)
    initial = counts.sum(axis=0) / counts.sum() * 50 + 0.1

    def objective(log_alpha):
        a = np.exp(log_alpha)
        A = a.sum()
        ll = (gammaln(A) - gammaln(A + total)).sum()
        ll += (gammaln(counts + a) - gammaln(a)).sum()
        derivative = (digamma(A) - digamma(A + total)).sum()
        derivative = derivative + (digamma(counts + a) - digamma(a)).sum(axis=0)
        return -float(ll), -a * derivative

    fit = minimize(
        objective,
        np.log(initial),
        method="L-BFGS-B",
        jac=True,
        bounds=[(np.log(1e-6), np.log(1e6))] * counts.shape[1],
        options={"maxiter": maxiter, "ftol": 1e-10, "gtol": 1e-6},
    )
    if not fit.success or not np.isfinite(fit.x).all():
        raise ValueError(f"Count prior optimization failed: {fit.message}")
    alpha = np.exp(fit.x)
    return {
        "alpha": alpha,
        "strength": float(alpha.sum()),
        "objective": float(fit.fun),
        "iterations": int(fit.nit),
        "empty_weighted_categories": int((counts.sum(axis=0) == 0).sum()),
        "empty_category_handling": "Count likelihood with alpha lower bound 1e-6; no added observations",
        "boundary_parameters": int(((alpha < 1.01e-6) | (alpha > 0.99e6)).sum()),
    }
