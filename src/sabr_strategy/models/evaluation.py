"""Evaluation components for the frozen probability model."""

from __future__ import annotations
from .core import (
    Counter,
    STATE_COLUMNS,
    State,
    _require,
    advance,
    available_dates,
    branch_from_row,
    brier_score_loss,
    log_loss,
    np,
    outcome_keys,
    pd,
    state_from_row,
    validate_branch,
)
from .transitions import UnsupportedTransition, transition_turns


def binary_metrics(y, probability):
    y, p = (np.asarray(y, dtype=int), np.asarray(probability, dtype=float))
    if not len(y) or not np.isfinite(p).all():
        raise ValueError("Nonempty finite evaluation predictions required")
    bins = np.minimum((p * 10).astype(int), 9)
    calibration = []
    for group in range(10):
        mask = bins == group
        if mask.any():
            calibration.append(
                {
                    "bin": group,
                    "n": int(mask.sum()),
                    "mean_prediction": float(p[mask].mean()),
                    "observed_home_win": float(y[mask].mean()),
                }
            )
    return {
        "n": len(y),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "brier": float(brier_score_loss(y, p)),
        "calibration": calibration,
        "max_bin_error": max(
            (abs(r["mean_prediction"] - r["observed_home_win"]) for r in calibration)
        ),
    }


def outcome_metrics(model, frame):
    input_rows = len(frame)
    if "hoa_estimation_eligible" in frame:
        frame = frame[frame.hoa_estimation_eligible.astype(bool)]
    target = outcome_keys(frame)
    probability = model.predict_proba(frame)
    missing = sorted(set(target) - set(probability))
    probability = probability.reindex(
        columns=sorted(set(probability) | set(target)), fill_value=0.0
    )
    matrix = probability.to_numpy(float)
    index = {c: i for i, c in enumerate(probability)}
    actual = np.asarray([index[k] for k in target])
    ptrue = matrix[np.arange(len(actual)), actual]
    impossible = int((ptrue <= 0).sum())
    losses = -np.log(np.maximum(ptrue, np.finfo(float).tiny))
    one_hot = np.eye(matrix.shape[1])[actual]
    brier = ((matrix - one_hot) ** 2).sum(axis=1)
    per_hitter = (
        pd.DataFrame(
            {"hitter": frame.batter_id.astype(str).to_numpy(), "loss": losses, "brier": brier}
        )
        .groupby("hitter")[["loss", "brier"]]
        .mean()
    )
    return {
        "n": len(frame),
        "input_rows": input_rows,
        "unattributable_turns_excluded": input_rows - len(frame),
        "log_loss": float(losses.mean()),
        "brier": float(brier.mean()),
        "equal_hitter_log_loss": float(per_hitter.loss.mean()),
        "equal_hitter_brier": float(per_hitter.brier.mean()),
        "zero_probability_observations": impossible,
        "unsupported_outcome_classes": missing,
        "log_metric_zero_floor": float(np.finfo(float).tiny),
        "class_counts": target.value_counts().to_dict(),
    }


def successor_diagnostics(win, frame, *, minimum_local_rows=20):
    """Frozen actual-successor residuals, without imposing a martingale identity.

    The successor is an evaluation target. It never enters prestate fitting.
    All values are home-frame and terminal outcomes override fitted values.
    Large local residuals can expose mismatch between the fitted WE surface
    and observed continuation; they do not estimate an intentional action.
    """
    frame = transition_turns(frame)
    required = (
        *STATE_COLUMNS,
        "game_id",
        "game_date",
        "home_win",
        "runs",
        "outs_after",
        "bases_after",
        "completes_pa",
        "primary_outcome",
        "contact_type",
    )
    _require(frame, required)
    columns = list(
        dict.fromkeys((*required, "last_play_runs", "third_out_force", "batter_out_before_first"))
    )
    columns = [c for c in columns if c in frame]
    next_records, positions = ([], [])
    next_value = np.full(len(frame), np.nan)
    terminal_mask = np.zeros(len(frame), bool)
    for i, values in enumerate(frame[columns].itertuples(index=False, name=None)):
        row = dict(zip(columns, values))
        nxt, terminal, _ = advance(state_from_row(row), branch_from_row(row))
        if terminal is not None:
            next_value[i], terminal_mask[i] = (terminal, True)
        else:
            positions.append(i)
            next_records.append(
                dict(
                    inning=nxt.inning,
                    bottom=nxt.bottom,
                    score_diff=nxt.d,
                    outs=nxt.outs,
                    bases=nxt.bases,
                    scheduled=nxt.scheduled,
                    automatic_runner=nxt.auto,
                    home_bats_first=nxt.home_bats_first,
                    game_date=row["game_date"],
                )
            )
    if positions:
        next_value[np.asarray(positions)] = win.predict_home(pd.DataFrame(next_records))
    before = win.predict_home(frame)
    result = pd.DataFrame(
        {
            "prediction": before,
            "successor": next_value,
            "residual": next_value - before,
            "outcome": frame.home_win.to_numpy(float),
            "terminal": terminal_mask,
            "bottom": frame.bottom.to_numpy(bool),
            "outs": frame.outs.to_numpy(int),
            "bases": frame.bases.to_numpy(int),
            "inning": np.where(
                frame.inning.to_numpy() >= frame.scheduled.to_numpy(),
                "scheduled_or_later",
                np.where(frame.inning.to_numpy() >= 7, "seventh_to_penultimate", "first_to_sixth"),
            ),
            "score_bin": pd.cut(
                frame.score_diff,
                [-np.inf, -4, -2, -1, 0, 1, 2, 4, np.inf],
                labels=["<=-4", "-3_to_-2", "-1", "0", "1", "2", "3_to_4", ">=5"],
            )
            .astype(str)
            .to_numpy(),
            "late_close": (frame.inning.ge(8) & frame.score_diff.abs().le(3)).to_numpy(),
        }
    )

    def summarize(data):
        return {
            "n": len(data),
            "mean_prestate": float(data.prediction.mean()),
            "mean_observed_successor": float(data.successor.mean()),
            "mean_successor_residual": float(data.residual.mean()),
            "mean_absolute_successor_change": float(data.residual.abs().mean()),
            "observed_home_win": float(data.outcome.mean()),
            "home_win_calibration_residual": float((data.outcome - data.prediction).mean()),
            "terminal_successors": int(data.terminal.sum()),
        }

    coarse = []
    for field in ("inning", "bottom", "outs", "bases", "score_bin", "late_close"):
        for key, group in result.groupby(field, observed=True, sort=True):
            coarse.append({"field": field, "value": str(key), **summarize(group)})
    local = []
    for key, group in result.groupby(
        ["inning", "bottom", "outs", "bases", "score_bin"], observed=True, sort=True
    ):
        if len(group) >= minimum_local_rows:
            local.append(
                {
                    "inning": key[0],
                    "bottom": bool(key[1]),
                    "outs": int(key[2]),
                    "bases": int(key[3]),
                    "score_bin": key[4],
                    **summarize(group),
                }
            )
    return {
        "overall": summarize(result),
        "coarse_bins": coarse,
        "local_bins": local,
        "minimum_local_rows": minimum_local_rows,
        "n_local_rows_displayed": sum((r["n"] for r in local)),
        "late_close_definition": "inning >=8 and absolute home score margin <=3; descriptive proxy, not measured leverage index",
        "interpretation": "Observed one-turn successor minus prestate fitted probability; no forced normalization or zero-residual constraint",
    }


def transition_diagnostics(model, frame):
    """Held-out conditional joint-destination likelihood and empirical coverage."""
    frame = transition_turns(frame)
    keys = outcome_keys(frame)
    required = (
        *STATE_COLUMNS,
        "runs",
        "outs_after",
        "bases_after",
        "completes_pa",
        "primary_outcome",
        "contact_type",
    )
    _require(frame, required)
    columns = list(
        dict.fromkeys((*required, "last_play_runs", "third_out_force", "batter_out_before_first"))
    )
    columns = [c for c in columns if c in frame]
    cache, records, reasons = ({}, [], Counter())
    for values, key in zip(frame[columns].itertuples(index=False, name=None), keys):
        row = dict(zip(columns, values))
        state = state_from_row(row)
        observed = branch_from_row(row)
        validate_branch(state, observed)
        walkoff = state.bottom and state.inning >= state.scheduled
        margin = (-1 if state.home_bats_first else 1) * state.d
        cache_key = (state.outs, state.bases, key, walkoff, margin if walkoff else None)
        if cache_key not in cache:
            canonical = (
                State(9, True, margin, state.outs, state.bases, 9, False)
                if walkoff
                else State(1, False, 0, state.outs, state.bases, 9, False)
            )
            try:
                branches, support = model.conditional_branches(canonical, key, with_support=True)
                law = Counter()
                for b in branches:
                    law[
                        b.runs,
                        b.outs_after,
                        b.bases_after,
                        b.completes_pa,
                        b.third_out_force,
                        b.batter_out_before_first,
                    ] += b.p
                cache[cache_key] = (
                    law,
                    sum((b.p * b.runs for b in branches)),
                    sum((b.p * (b.outs_after - state.outs) for b in branches)),
                    support,
                )
            except UnsupportedTransition as exc:
                cache[cache_key] = str(exc)
        fitted = cache[cache_key]
        if isinstance(fitted, str):
            reasons[fitted] += 1
            continue
        law, expected_runs, expected_outs, support = fitted
        signature = (
            observed.runs,
            observed.outs_after,
            observed.bases_after,
            observed.completes_pa,
            observed.third_out_force,
            observed.batter_out_before_first,
        )
        p = law.get(signature, 0.0)
        records.append(
            (
                p,
                expected_runs - observed.runs,
                expected_outs - (observed.outs_after - state.outs),
                support["n_exact"] > 0,
            )
        )
    if not records:
        raise ValueError("No held-out transitions have a supported conditional law")
    a = np.asarray(records, float)
    return {
        "n": len(frame),
        "supported_law_rows": len(records),
        "unsupported_law_rows": len(frame) - len(records),
        "supported_law_fraction": len(records) / len(frame),
        "zero_probability_joint_destinations": int((a[:, 0] == 0).sum()),
        "positive_probability_destination_fraction_of_supported": float((a[:, 0] > 0).mean()),
        "conditional_joint_log_loss": float(
            -np.log(np.maximum(a[:, 0], np.finfo(float).tiny)).mean()
        ),
        "log_metric_zero_floor": float(np.finfo(float).tiny),
        "mean_predicted_minus_observed_runs": float(a[:, 1].mean()),
        "mean_predicted_minus_observed_outs_on_turn": float(a[:, 2].mean()),
        "exact_cell_supported_fraction": float(a[:, 3].mean()),
        "unsupported_reasons": dict(reasons),
        "conditioning": "Observed primary outcome/contact and legal pre-turn outs/bases; not an unconditional outcome likelihood",
    }


def temporal_split_check(train, validation, test):
    partitions = {"train": train, "validation": validation, "test": test}
    bounds = {}
    games = {}
    for name, frame in partitions.items():
        _require(frame, ("game_id", "game_date"))
        if frame.empty:
            raise ValueError(f"Empty {name} period")
        dates = available_dates(frame)
        bounds[name] = {
            "start": dates.min().isoformat(),
            "end": dates.max().isoformat(),
            "n_rows": len(frame),
            "n_games": frame.game_id.nunique(),
        }
        games[name] = set(frame.game_id.astype(str))
    if not (
        pd.Timestamp(bounds["train"]["end"]) < pd.Timestamp(bounds["validation"]["start"])
        and pd.Timestamp(bounds["validation"]["end"]) < pd.Timestamp(bounds["test"]["start"])
    ):
        raise ValueError("Periods must be strictly chronological")
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        if games[a] & games[b]:
            raise ValueError("A game crosses temporal partitions")
    return bounds


def monotonicity_diagnostics(model):
    rows = []
    for inning in (1, 8, 9, 10, 15):
        for bottom in (False, True):
            for outs in (0, 1, 2):
                for bases in (0, 1, 4, 7):
                    for margin in range(-20, 21):
                        rows.append(
                            dict(
                                inning=inning,
                                bottom=bottom,
                                score_diff=margin,
                                outs=outs,
                                bases=bases,
                                scheduled=9,
                                automatic_runner=True,
                                home_bats_first=False,
                                game_date="2025-01-01",
                            )
                        )
    frame = pd.DataFrame(rows)
    p = model.predict_home(frame).reshape(-1, 41)
    differences = np.diff(p, axis=1)
    frame["prediction"] = p.ravel()
    outs_matrix = frame.pivot(
        index=["inning", "bottom", "bases", "score_diff"], columns="outs", values="prediction"
    )
    outs_changes = np.diff(outs_matrix.to_numpy(), axis=1)
    batting_bottom = outs_matrix.index.get_level_values("bottom").to_numpy(bool)
    adverse = np.where(batting_bottom[:, None], outs_changes, -outs_changes)
    return {
        "adjacent_score_pairs": int(differences.size),
        "score_reversals": int((differences < -1e-12).sum()),
        "largest_score_reversal": float(max(0, -differences.min())),
        "adjacent_outs_pairs": int(adverse.size),
        "outs_order_reversals": int((adverse > 1e-12).sum()),
        "largest_outs_order_reversal": float(max(0, adverse.max())),
        "outs_constraint": "Diagnostic only; fixed coarse state mixture. Score monotonicity is constrained, outs monotonicity is not.",
    }
