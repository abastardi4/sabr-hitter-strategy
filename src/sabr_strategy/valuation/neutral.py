"""Common 24-cell neutral offensive value schedules (historical frequency & uniform)."""

from dataclasses import replace
from pathlib import Path
import numpy as np
import pandas as pd
from ..engine import State
from ..models import UnsupportedTransition

CELLS = [(outs, bases) for outs in range(3) for bases in range(8)]


def common_schedule_weights(bundle):
    """Return historical-frequency and uniform weights over the 24 uncensored base/out cells."""
    counts = bundle.transitions.continuation_counts
    raw = np.array([float(sum(counts.get((o, b), {}).values())) for o, b in CELLS], dtype=float)
    total = float(raw.sum())
    if total <= 0:
        raise ValueError("Empty continuation_counts in frozen bundle")
    hist = raw / total
    unif = np.full(len(CELLS), 1.0 / len(CELLS), dtype=float)
    return CELLS, hist, unif


def cell_event_run_values(bundle, reference, outcome_keys):
    """Compute exact uncensored runs + continuation_E_runs - prestate_E_runs per (cell, key)."""
    table = np.full((len(CELLS), len(outcome_keys)), np.nan, dtype=float)
    for cell_idx, (outs, bases) in enumerate(CELLS):
        state = State(1, False, 0, outs, bases, 9, False)
        before = reference.remaining(state).expected_runs
        for key_idx, key in enumerate(outcome_keys):
            try:
                branches = bundle.transitions.conditional_branches(state, key)
            except UnsupportedTransition:
                continue
            val = 0.0
            for branch in branches:
                after = (
                    0.0
                    if branch.outs_after == 3
                    else reference.remaining(
                        replace(state, outs=branch.outs_after, bases=branch.bases_after)
                    ).expected_runs
                )
                val += branch.p * (branch.runs + after - before)
            table[cell_idx, key_idx] = val
    return table


def evaluate_common_neutral_schedules(
    bundle,
    queries,
    *,
    reference=None,
    doses=((0.02, 0.005, 0.0), (0.04, 0.01, 0.0)),
    replacements=("ordinary", "air", "ground"),
):
    """Evaluate hitter-context neutral value changes on common 24-cell schedules.

    Respects structural zeros and supported conditional laws in every base/out cell.
    Never averages an illegal GDP or sac fly into impossible states, and never
    silently renormalizes weights when any cell is unsupported.
    """
    from ..pipeline import Reference

    reference = reference or Reference(bundle)
    cells, w_hist, w_unif = common_schedule_weights(bundle)
    ctx_cols = [
        c
        for c in ["hitter_name", "batter_id", "pitcher_id", "throws", "bats", "game_date"]
        if c in queries.columns
    ]
    base_ctx = queries[ctx_cols].drop_duplicates().reset_index(drop=True)
    expanded = []
    for ctx_idx, row in enumerate(base_ctx.to_dict("records")):
        for cell_idx, (outs, bases) in enumerate(cells):
            expanded.append(
                {
                    **row,
                    "_ctx_idx": ctx_idx,
                    "_cell_idx": cell_idx,
                    "inning": 1,
                    "bottom": False,
                    "score_diff": 0,
                    "outs": outs,
                    "bases": bases,
                    "scheduled": 9,
                    "automatic_runner": False,
                    "home_bats_first": False,
                }
            )
    exp_df = pd.DataFrame(expanded)
    probs = bundle.hoa.predict_proba(exp_df)
    outcome_keys = list(probs.columns)
    rv_matrix = cell_event_run_values(bundle, reference, outcome_keys)

    primary = pd.Series([k.split("|")[0] for k in outcome_keys])
    shape = pd.Series([k.split("|")[1] for k in outcome_keys])
    natural = (
        ~primary.isin(
            [
                "strikeout",
                "strikeout_safe",
                "walk",
                "intentional_walk",
                "hit_by_pitch",
                "interference",
                "non_pa",
                "home_run",
            ]
        )
    ).to_numpy()
    masks = {
        "k": primary.eq("strikeout").to_numpy(),
        "hr": primary.eq("home_run").to_numpy(),
        "bb": primary.eq("walk").to_numpy(),
        "ordinary": natural,
        "air": natural & shape.isin(["fly_ball", "line_drive", "popup"]).to_numpy(),
        "ground": natural & shape.eq("ground_ball").to_numpy(),
    }

    P = probs.to_numpy(float)
    n_ctx = len(base_ctx)
    n_cells = len(cells)
    # Reshape to (n_ctx, 24, n_outcomes)
    P3 = P.reshape(n_ctx, n_cells, len(outcome_keys))

    def cell_component(mask):
        q_m = np.where(mask[None, None, :], P3, 0.0)
        mass = q_m.sum(axis=2)
        rv_m = rv_matrix[None, :, :]
        bad = (q_m > 0) & (~np.isfinite(rv_m))
        supported = (mass > 0) & (~bad.any(axis=2))
        safe_rv = np.where(q_m > 0, rv_m, 0.0)
        val = np.divide(
            (q_m * safe_rv).sum(axis=2), mass, out=np.full_like(mass, np.nan), where=supported
        )
        return mass, val, supported

    pk, vk, sk = cell_component(masks["k"])
    ph, vh, sh = cell_component(masks["hr"])
    pb, vb, sb = cell_component(masks["bb"])

    rows = []
    for rep in replacements:
        pc, vc, sc = cell_component(masks[rep])
        cell_sup = sk & sh & sc
        cell_k_ben = np.where(cell_sup, vc - vk, np.nan)
        cell_hr_cost = np.where(cell_sup, vh - vc, np.nan)
        cell_bb_sup = cell_sup & sb
        cell_bb_cost = np.where(cell_bb_sup, vb - vc, np.nan)

        for ctx_idx in range(n_ctx):
            ctx_dict = base_ctx.iloc[ctx_idx].to_dict()
            sup_c = cell_sup[ctx_idx]
            hist_cov = float(w_hist[sup_c].sum())
            unif_cov = float(w_unif[sup_c].sum())
            full_cov = bool(sup_c.all())
            bb_full = bool(cell_bb_sup[ctx_idx].all())
            rec = {
                **ctx_dict,
                "replacement": rep,
                "common_hist_covered_weight": hist_cov,
                "common_hist_unsupported_weight": float(1.0 - hist_cov),
                "common_unif_covered_weight": unif_cov,
                "common_unif_unsupported_weight": float(1.0 - unif_cov),
                "common_all_24_cells_supported": full_cov,
                "common_hist_neutral_k_benefit": float(w_hist @ cell_k_ben[ctx_idx])
                if full_cov
                else np.nan,
                "common_hist_neutral_hr_cost": float(w_hist @ cell_hr_cost[ctx_idx])
                if full_cov
                else np.nan,
                "common_hist_neutral_bb_cost": float(w_hist @ cell_bb_cost[ctx_idx])
                if bb_full
                else np.nan,
                "common_unif_neutral_k_benefit": float(w_unif @ cell_k_ben[ctx_idx])
                if full_cov
                else np.nan,
                "common_unif_neutral_hr_cost": float(w_unif @ cell_hr_cost[ctx_idx])
                if full_cov
                else np.nan,
                "common_unif_neutral_bb_cost": float(w_unif @ cell_bb_cost[ctx_idx])
                if bb_full
                else np.nan,
            }
            for k_drop, hr_loss, bb_loss in doses:
                tag = f"k{k_drop:g}_hr{hr_loss:g}_bb{bb_loss:g}"
                cell_feas = (
                    sup_c
                    & (pk[ctx_idx] >= k_drop)
                    & (ph[ctx_idx] >= hr_loss)
                    & ((bb_loss == 0.0) | (cell_bb_sup[ctx_idx] & (pb[ctx_idx] >= bb_loss)))
                )
                dose_hist_cov = float(w_hist[cell_feas].sum())
                dose_unif_cov = float(w_unif[cell_feas].sum())
                cell_delta = np.where(
                    cell_feas,
                    k_drop * cell_k_ben[ctx_idx]
                    - hr_loss * cell_hr_cost[ctx_idx]
                    - (bb_loss * cell_bb_cost[ctx_idx] if bb_loss > 0 else 0.0),
                    np.nan,
                )
                rec[f"common_hist_covered_weight_{tag}"] = dose_hist_cov
                rec[f"common_unif_covered_weight_{tag}"] = dose_unif_cov
                rec[f"common_hist_neutral_change_{tag}"] = (
                    float(w_hist @ cell_delta) if cell_feas.all() else np.nan
                )
                rec[f"common_unif_neutral_change_{tag}"] = (
                    float(w_unif @ cell_delta) if cell_feas.all() else np.nan
                )
                # Also report covered-schedule partial sum explicitly alongside unsupported weight
                # when a donor is exhausted in a subset of cells (without renormalizing!).
                rec[f"common_hist_partial_change_{tag}"] = float(
                    np.where(cell_feas, w_hist * np.nan_to_num(cell_delta), 0.0).sum()
                )
                rec[f"common_unif_partial_change_{tag}"] = float(
                    np.where(cell_feas, w_unif * np.nan_to_num(cell_delta), 0.0).sum()
                )
            rows.append(rec)

    table = pd.DataFrame(rows)
    return queries[["query_id", *ctx_cols]].merge(table, on=ctx_cols, how="left")


def verify_historical_league_neutral_cutoffs(root):
    """Reproduce league historical vs uniform 24-cell neutral cutoffs (5.472 vs 3.769; 442 vs 320)."""
    from ..historical import solve

    root = Path(root)
    ep = pd.read_csv(root / "results/case/event_prices.csv").query("era == 'full'").copy()
    sf = pd.read_csv(root / "results/case/state_frontiers.csv").query("era == 'full'").copy()
    # Event means across the 24 cells for K, HR, C
    piv = ep.pivot_table(index=["outs", "bases"], columns="event", values="remaining")
    weights_hist = (
        ep[ep.event.eq("all")]
        .set_index(["outs", "bases"])["schedule_weight"]
        .reindex(piv.index)
        .to_numpy(float)
    )
    weights_unif = np.full(len(piv), 1.0 / len(piv), dtype=float)
    assert np.isclose(weights_hist.sum(), 1.0, atol=1e-12)
    hist_k, hist_hr, hist_c = (
        float(weights_hist @ piv["K"]),
        float(weights_hist @ piv["HR"]),
        float(weights_hist @ piv["C"]),
    )
    unif_k, unif_hr, unif_c = (
        float(weights_unif @ piv["K"]),
        float(weights_unif @ piv["HR"]),
        float(weights_unif @ piv["C"]),
    )
    hist_cutoff = (hist_hr - hist_c) / (hist_c - hist_k)
    unif_cutoff = (unif_hr - unif_c) / (unif_c - unif_k)

    # Count open windows across the 720 full-era state x recipe scenarios (5 states x 24 cells x 6 recipes).
    # Recompute neutral_upper with uniform weights across the 6 recipes in state_frontiers.csv.
    hist_open = int(sf["open_window"].sum())
    # Uniform open windows across all 720 full-era rows using the exact same event_prices table.
    labels = ["K", "HR", "C", "BB", "ground_ball", "fly_ball", "line_drive", "popup"]
    states = ["home_down_0", "home_down_1", "home_down_2", "away_tied_top_3", "away_tied_top_9"]
    recipes = [
        ("ordinary", 2, 2),
        ("ground_for_K_fly_for_HR", 4, 5),
        ("ground_for_both", 4, 4),
        ("fly_for_both", 5, 5),
        ("line_for_K_fly_for_HR", 6, 5),
        ("popup_for_K_fly_for_HR", 7, 5),
    ]
    unif_open = 0
    for state in states:
        wp = np.column_stack(
            [
                ep[ep.event.eq(lbl)]
                .set_index(["outs", "bases"])
                .reindex(piv.index)[state]
                .to_numpy(float)
                for lbl in labels
            ]
        )
        one_col = "one_if_tied_last" if state == "home_down_0" else "state_one"
        one = np.column_stack(
            [
                ep[ep.event.eq(lbl)]
                .set_index(["outs", "bases"])
                .reindex(piv.index)[one_col]
                .to_numpy(float)
                for lbl in labels
            ]
        )
        rem = np.column_stack(
            [
                ep[ep.event.eq(lbl)]
                .set_index(["outs", "bases"])
                .reindex(piv.index)["remaining"]
                .to_numpy(float)
                for lbl in labels
            ]
        )
        ref_unif = weights_unif @ rem
        for _, ck, ch in recipes:
            sol = solve(wp, one, np.broadcast_to(ref_unif, wp.shape), ck, ch)
            unif_open += int(sol["open_window"].sum())

    return {
        "historical_ordinary_k_per_hr_cutoff": hist_cutoff,
        "uniform_ordinary_k_per_hr_cutoff": unif_cutoff,
        "historical_open_windows": hist_open,
        "uniform_open_windows": unif_open,
        "total_full_era_windows": len(sf),
    }
