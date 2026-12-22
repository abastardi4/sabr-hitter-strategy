"""Continuous linear optimization over the absolute K/HR dose rectangle."""

from types import SimpleNamespace
import math
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from ..models import state_from_row
from ..valuation.prices import price_queries

ROW_TREE_WP = "tree_wp"
ROW_STATIONARY_WP = "stationary_wp"
ROW_P1 = "p1"
ROW_NEG_NEUTRAL = "negative_neutral"
WP_ROW_TYPES = (ROW_TREE_WP, ROW_STATIONARY_WP)

CONTINUOUS_COLUMNS = [
    "query_id",
    "hitter",
    "population",
    "full_value",
    "feasible_status",
    "infeasible_reason",
    "bb_loss_prob",
    "attempt_cost_wp",
    "threshold_wp",
    "min_k_prob",
    "hr_at_min_k_prob",
    "max_wp_k_prob",
    "max_wp_hr_prob",
    "gross_max_worst_wp",
    "net_max_worst_wp",
    "worst_endpoint_at_max_wp",
    "min_p1_at_max_wp",
    "max_neutral_at_max_wp",
    "min_K_pp",
    "HR_at_min_pp",
    "max_worst_WP_pp",
    "grid_4_1",
    "corner_donor_feasible",
    "corner_sign_feasible",
    "corner_wp_pass",
    "gross_worst_wp_at_4_1",
    "net_worst_wp_at_4_1",
    "min_p1_at_4_1",
    "max_neutral_at_4_1",
    "worst_WP_at_4_1_pp",
    "min_K_if_HR_1_pp",
    "min_K_ratio4_pp",
    "independent_shortfall_limit_pct",
    "binding_test",
]

COST_COLUMNS = [
    "attempt_cost_wp",
    "attempt_cost_pp",
    "threshold_wp",
    "fixed_full_delivery_wp_passes",
    "grid_4_1_survivors",
    "continuous_survivors",
    "continuous_full_value_survivors",
]


def _solve_lp(
    C, rhs, bounds, objective, *, interior_margin=1e-8, verify_eps=1e-12, strict_mask=None
):
    """Solve linear program C @ x >= rhs (+ interior_margin on strict rows)."""
    margin = (
        np.full(len(rhs), interior_margin, dtype=float)
        if strict_mask is None
        else np.where(strict_mask, interior_margin, 0.0)
    )
    opt = linprog(
        objective,
        A_ub=-C,
        b_ub=-rhs - margin,
        bounds=bounds,
        method="highs",
        options={
            "primal_feasibility_tolerance": 1e-10,
            "dual_feasibility_tolerance": 1e-10,
        },
    )
    if opt.status == 2:
        return None
    if not opt.success:
        raise RuntimeError(f"Continuous LP solver failed: {opt}")
    slacks = C @ opt.x - rhs
    check_mask = np.ones(len(rhs), dtype=bool) if strict_mask is None else np.asarray(strict_mask)
    if check_mask.any() and np.min(slacks[check_mask]) <= verify_eps:
        return None
    if (~check_mask).any() and np.min(slacks[~check_mask]) < -1e-9:
        raise RuntimeError(f"Continuous LP violated non-strict constraint: {opt}")
    return opt.x


def _constraint_matrix(
    pair,
    stress_mixtures,
    net_threshold,
    *,
    bb_loss=0.0,
    adverse_includes_bb=False,
):
    """Build explicitly typed linear constraints for (k, h) at fixed bb_loss.

    Every row represents: C[j, 0] * k + C[j, 1] * h - shift[j] > rhs_base[j],
    where shift[j] accounts for the fixed walk-loss term. Never infer constraint
    types from the numerical right-hand side.
    """
    coeffs = []
    shifts = []
    rhs_base = []
    row_types = []
    row_labels = []
    b = float(bb_loss)
    for c in pair.itertuples():
        rep = str(c.replacement)
        bb_wp = float(c.bb_cost_wp) if b > 0 else 0.0
        bb_stat = float(c.bb_cost_wp_stationary) if b > 0 else 0.0
        bb_p1 = float(c.half_p1_bb_cost) if b > 0 else 0.0
        bb_nu = float(c.neutral_bb_cost) if b > 0 else 0.0
        for mix_name, d, a in stress_mixtures:
            bb_w = d + a if adverse_includes_bb else d
            coeffs.extend(
                [
                    (d * c.k_benefit_wp, -(d + a) * c.hr_cost_wp),
                    (d * c.k_benefit_wp_stationary, -(d + a) * c.hr_cost_wp_stationary),
                    (d * c.half_p1_k_benefit, -(d + a) * c.half_p1_hr_cost),
                    (-d * c.neutral_k_benefit, (d + a) * c.neutral_hr_cost),
                ]
            )
            shifts.extend(
                [
                    bb_w * b * bb_wp,
                    bb_w * b * bb_stat,
                    bb_w * b * bb_p1,
                    -bb_w * b * bb_nu,
                ]
            )
            rhs_base.extend([net_threshold, net_threshold, 0.0, 0.0])
            row_types.extend([ROW_TREE_WP, ROW_STATIONARY_WP, ROW_P1, ROW_NEG_NEUTRAL])
            row_labels.extend(
                [
                    f"{rep}:{mix_name}:tree_wp",
                    f"{rep}:{mix_name}:stationary_wp",
                    f"{rep}:{mix_name}:p1",
                    f"{rep}:{mix_name}:negative_neutral",
                ]
            )
    C = np.asarray(coeffs, dtype=float)
    shift = np.asarray(shifts, dtype=float)
    base = np.asarray(rhs_base, dtype=float)
    types = np.asarray(row_types, dtype=object)
    labels = np.asarray(row_labels, dtype=object)
    return C, shift, base, types, labels


def _evaluate_endpoints(pair, stress_mixtures, k, h, *, bb_loss=0.0, adverse_includes_bb=False):
    """Independently compute every endpoint metric from raw price coefficients."""
    b = float(bb_loss)
    wp_vals = []
    wp_labels = []
    p1_vals = []
    nu_vals = []
    for c in pair.itertuples():
        rep = str(c.replacement)
        bb_wp = float(c.bb_cost_wp) if b > 0 else 0.0
        bb_stat = float(c.bb_cost_wp_stationary) if b > 0 else 0.0
        bb_p1 = float(c.half_p1_bb_cost) if b > 0 else 0.0
        bb_nu = float(c.neutral_bb_cost) if b > 0 else 0.0
        for mix_name, d, a in stress_mixtures:
            bb_w = d + a if adverse_includes_bb else d
            wp_vals.append(d * k * c.k_benefit_wp - (d + a) * h * c.hr_cost_wp - bb_w * b * bb_wp)
            wp_labels.append(f"{rep}:{mix_name}:tree_wp")
            wp_vals.append(
                d * k * c.k_benefit_wp_stationary
                - (d + a) * h * c.hr_cost_wp_stationary
                - bb_w * b * bb_stat
            )
            wp_labels.append(f"{rep}:{mix_name}:stationary_wp")
            p1_vals.append(
                d * k * c.half_p1_k_benefit - (d + a) * h * c.half_p1_hr_cost - bb_w * b * bb_p1
            )
            nu_vals.append(
                d * k * c.neutral_k_benefit - (d + a) * h * c.neutral_hr_cost - bb_w * b * bb_nu
            )
    wp_arr = np.asarray(wp_vals, dtype=float)
    p1_arr = np.asarray(p1_vals, dtype=float)
    nu_arr = np.asarray(nu_vals, dtype=float)
    worst_idx = int(np.argmin(wp_arr))
    return {
        "gross_worst_wp": float(wp_arr[worst_idx]),
        "worst_endpoint": wp_labels[worst_idx],
        "min_p1": float(np.min(p1_arr)),
        "max_neutral": float(np.max(nu_arr)),
    }


def _min_k_along_ratio_ray(C, rhs, ratio, kl, k_max, hl, h_max, *, eps=1e-12):
    """Exact minimum k along h = ratio * k inside box and C @ [k, ratio*k] > rhs + eps."""
    k_lo = max(kl, hl / ratio)
    k_hi = min(k_max, h_max / ratio)
    if k_lo > k_hi + eps:
        return np.nan
    slopes = C[:, 0] + ratio * C[:, 1]
    lower = k_lo
    upper = k_hi
    for slope, bound in zip(slopes, rhs):
        if slope > eps:
            lower = max(lower, bound / slope)
        elif slope < -eps:
            upper = min(upper, bound / slope)
        elif bound >= -eps:
            return np.nan
    if lower > upper - eps:
        return np.nan
    # Verify strict interior slightly above lower if inside interval.
    probe = min(upper, lower + max(1e-10, 1e-6 * (upper - lower)))
    if np.min(C @ np.array([probe, ratio * probe]) - rhs) <= eps:
        return np.nan
    return float(lower)


def _solve_pair(
    pair,
    stress_mixtures,
    *,
    kl,
    kh,
    hl,
    hh,
    threshold,
    attempt_cost,
    bb_loss=0.0,
    adverse_includes_bb=False,
    eps=1e-12,
):
    """Solve structural gross optimum and configured-threshold LP for one ordinary/ground pair."""
    net_threshold = threshold + attempt_cost
    k_max = min(kh, float(pair.p_k.min()))
    h_max = min(hh, float(pair.p_hr.min()))
    b = float(bb_loss)
    if b > 0 and (float(pair.p_bb.min()) < b - eps or pair.bb_cost_wp.isna().any()):
        return None, "donor_bb_exhausted_or_unsupported"
    if k_max < kl - eps or h_max < hl - eps:
        return None, "donor_box_infeasible"
    if k_max < kl:
        k_max = kl
    if h_max < hl:
        h_max = hl

    C, shift, rhs_base, row_types, row_labels = _constraint_matrix(
        pair,
        stress_mixtures,
        net_threshold,
        bb_loss=b,
        adverse_includes_bb=adverse_includes_bb,
    )
    is_wp = np.isin(row_types, WP_ROW_TYPES)
    is_struct = ~is_wp
    bounds = [(kl, k_max), (hl, h_max)]

    # 1. Maximize worst gross WP over the structurally feasible (P1 > 0, neutral < 0) box.
    # This is independent of attempt_cost and threshold, enabling exact cost sweeps.
    C_max = np.column_stack([C, np.where(is_wp, -1.0, 0.0)])
    best_x = _solve_lp(
        C_max,
        shift,
        bounds + [(-1.0, 1.0)],
        [0.0, 0.0, -1.0],
        interior_margin=1e-8,
        verify_eps=eps,
        strict_mask=is_struct,
    )
    if best_x is None:
        return None, "structural_sign_infeasible"

    best_eval = _evaluate_endpoints(
        pair,
        stress_mixtures,
        float(best_x[0]),
        float(best_x[1]),
        bb_loss=b,
        adverse_includes_bb=adverse_includes_bb,
    )
    if best_eval["min_p1"] <= eps or best_eval["max_neutral"] >= -eps:
        return None, "structural_verification_failed"
    gross_max_worst_wp = best_eval["gross_worst_wp"]
    net_max_worst_wp = gross_max_worst_wp - attempt_cost

    # 2. Independently evaluate the fixed upper-right grid corner (kh, hh).
    corner_k_ok = k_max >= kh - eps
    corner_h_ok = h_max >= hh - eps
    corner_donor_ok = bool(corner_k_ok and corner_h_ok)
    if corner_donor_ok:
        corner_eval = _evaluate_endpoints(
            pair,
            stress_mixtures,
            kh,
            hh,
            bb_loss=b,
            adverse_includes_bb=adverse_includes_bb,
        )
        gross_worst_corner = corner_eval["gross_worst_wp"]
        net_worst_corner = gross_worst_corner - attempt_cost
        corner_sign_ok = bool(corner_eval["min_p1"] > eps and corner_eval["max_neutral"] < -eps)
        corner_wp_ok = bool(net_worst_corner > threshold + eps)
        fixed_ok = bool(corner_sign_ok and corner_wp_ok)
        min_p1_corner = corner_eval["min_p1"]
        max_nu_corner = corner_eval["max_neutral"]
    else:
        gross_worst_corner = np.nan
        net_worst_corner = np.nan
        corner_sign_ok = False
        corner_wp_ok = False
        fixed_ok = False
        min_p1_corner = np.nan
        max_nu_corner = np.nan

    # 3. Solve minimum-K problem at the configured (threshold, attempt_cost).
    rhs_full = rhs_base + shift
    passes_configured = bool(net_max_worst_wp > threshold + eps)
    min_sol = (
        _solve_lp(C, rhs_full, bounds, [1.0, 0.0], interior_margin=1e-8, verify_eps=eps)
        if passes_configured
        else None
    )
    if min_sol is not None:
        min_eval = _evaluate_endpoints(
            pair,
            stress_mixtures,
            float(min_sol[0]),
            float(min_sol[1]),
            bb_loss=b,
            adverse_includes_bb=adverse_includes_bb,
        )
        if (
            min_eval["gross_worst_wp"] - attempt_cost <= threshold + eps
            or min_eval["min_p1"] <= eps
            or min_eval["max_neutral"] >= -eps
        ):
            min_sol = None
            passes_configured = False

    # 4. Solve min_K holding HR loss at hh: test HR feasibility independently of k_max >= kh.
    k_only = (
        _solve_lp(
            C, rhs_full, [(kl, k_max), (hh, hh)], [1.0, 0.0], interior_margin=1e-8, verify_eps=eps
        )
        if passes_configured and corner_h_ok
        else None
    )

    # 5. Exact ratio ray (hh / kh) intersection with all constraints and box/donor bounds.
    ratio = hh / kh if kh > 0 else np.nan
    min_k_ratio_prob = (
        _min_k_along_ratio_ray(C, rhs_full, ratio, kl, k_max, hl, h_max, eps=eps)
        if passes_configured and math.isfinite(ratio) and ratio > 0
        else np.nan
    )

    # 6. Independent shortfall radius and binding constraint at the fixed corner (kh, hh).
    if fixed_ok:
        base_vals = C @ np.array([kh, hh])
        margin = np.maximum(C, 0.0) @ np.array([kh, hh])
        ratios = np.divide(
            base_vals - rhs_full,
            margin,
            out=np.full_like(margin, np.inf),
            where=margin > 0,
        )
        bind_idx = int(np.argmin(ratios))
        radius = float(ratios[bind_idx]) if np.isfinite(ratios[bind_idx]) else np.nan
        type_names = {
            ROW_TREE_WP: "tree WP",
            ROW_STATIONARY_WP: "stationary WP",
            ROW_P1: "P1",
            ROW_NEG_NEUTRAL: "neutral",
        }
        binding = type_names[row_types[bind_idx]]
    else:
        radius = np.nan
        binding = ""

    record = {
        "query_id": str(pair.query_id.iloc[0]),
        "hitter": str(pair.hitter_name.iloc[0]),
        "population": str(pair.population.iloc[0]) if "population" in pair.columns else "actual",
        "full_value": bool(pair.baseline_value_supported.all()),
        "feasible_status": "feasible" if passes_configured else "below_configured_threshold",
        "infeasible_reason": "" if passes_configured else "max_worst_net_wp_not_above_threshold",
        "bb_loss_prob": b,
        "attempt_cost_wp": attempt_cost,
        "threshold_wp": threshold,
        "min_k_prob": float(min_sol[0]) if min_sol is not None else np.nan,
        "hr_at_min_k_prob": float(min_sol[1]) if min_sol is not None else np.nan,
        "max_wp_k_prob": float(best_x[0]),
        "max_wp_hr_prob": float(best_x[1]),
        "gross_max_worst_wp": float(gross_max_worst_wp),
        "net_max_worst_wp": float(net_max_worst_wp),
        "worst_endpoint_at_max_wp": best_eval["worst_endpoint"],
        "min_p1_at_max_wp": float(best_eval["min_p1"]),
        "max_neutral_at_max_wp": float(best_eval["max_neutral"]),
        "min_K_pp": float(100.0 * min_sol[0]) if min_sol is not None else np.nan,
        "HR_at_min_pp": float(100.0 * min_sol[1]) if min_sol is not None else np.nan,
        "max_worst_WP_pp": float(100.0 * net_max_worst_wp),
        "grid_4_1": fixed_ok,
        "corner_donor_feasible": corner_donor_ok,
        "corner_sign_feasible": corner_sign_ok,
        "corner_wp_pass": corner_wp_ok,
        "gross_worst_wp_at_4_1": float(gross_worst_corner)
        if math.isfinite(gross_worst_corner)
        else np.nan,
        "net_worst_wp_at_4_1": float(net_worst_corner)
        if math.isfinite(net_worst_corner)
        else np.nan,
        "min_p1_at_4_1": float(min_p1_corner) if math.isfinite(min_p1_corner) else np.nan,
        "max_neutral_at_4_1": float(max_nu_corner) if math.isfinite(max_nu_corner) else np.nan,
        "worst_WP_at_4_1_pp": float(100.0 * net_worst_corner)
        if math.isfinite(net_worst_corner)
        else np.nan,
        "min_K_if_HR_1_pp": float(100.0 * k_only[0]) if k_only is not None else np.nan,
        "min_K_ratio4_pp": float(100.0 * min_k_ratio_prob)
        if math.isfinite(min_k_ratio_prob)
        else np.nan,
        "independent_shortfall_limit_pct": float(100.0 * radius)
        if math.isfinite(radius)
        else np.nan,
        "binding_test": binding,
    }
    return record, ""


def run_continuous_stress(
    bundle,
    prices,
    evidence,
    settings,
    actions_cfg,
    mixtures,
    *,
    population="actual",
    restrict_to_repeaters=True,
    bb_loss=None,
    adverse_includes_bb=False,
    cost_grid=None,
    fixed_delivered_gain=None,
    out=None,
    eps=1e-12,
):
    """Search the continuous absolute K/HR dose rectangle using SciPy HiGHS."""
    from ..pipeline import Reference

    b = float(actions_cfg["bb_loss"] if bb_loss is None else bb_loss)
    if not math.isfinite(b) or b < 0:
        raise ValueError("bb_loss must be finite and nonnegative")
    threshold = float(settings["threshold_wp"])
    attempt_cost = float(settings["attempt_cost_wp"])
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("threshold_wp must be finite and nonnegative")
    if not math.isfinite(attempt_cost) or attempt_cost < 0:
        raise ValueError("attempt_cost_wp must be finite and nonnegative")
    kl, kh = float(min(actions_cfg["k_drop_grid"])), float(max(actions_cfg["k_drop_grid"]))
    hl, hh = float(min(actions_cfg["hr_loss_grid"])), float(max(actions_cfg["hr_loss_grid"]))
    stress_mixtures = [
        (name, float(m.delivered), float(m.adverse)) for name, m in mixtures if m.delivered >= 0.75
    ]
    if not stress_mixtures:
        raise ValueError("At least one mixture with delivered >= 0.75 is required")

    eval_costs = [attempt_cost] if cost_grid is None else [float(c) for c in cost_grid]
    min_eval_cost = min(min(eval_costs), attempt_cost)
    min_net_threshold = threshold + min_eval_cost

    p = prices[prices.replacement.isin(["ordinary", "ground"])].copy()
    if population is not None and "population" in p.columns:
        p = p[p.population.eq(population)].copy()
    if restrict_to_repeaters:
        reps = evidence[
            evidence.action_id.eq("shorten_flatten_plane")
            & evidence.descriptive_mechanics_supported
            & evidence.half_window_replication
        ]
        rep_ids = set(reps.batter_mlbam)
        p = p[p.batter_mlbam.isin(rep_ids)].copy()

    if p.empty:
        empty = pd.DataFrame(columns=CONTINUOUS_COLUMNS)
        costs = _cost_summary(empty, cost_grid, threshold, fixed_delivered_gain, eps)
        if out is not None:
            empty.to_csv(out / "continuous_stress.csv", index=False)
            costs.to_csv(out / "continuous_cost_sensitivity.csv", index=False)
        return empty, costs

    # Require complete supported ordinary+ground pairs before pruning.
    pair_ok = p.groupby("query_id").apply(
        lambda g: (
            len(g) == 2
            and set(g.replacement) == {"ordinary", "ground"}
            and bool(g.contrast_supported.all())
        ),
        include_groups=False,
    )
    valid_ids = set(pair_ok[pair_ok].index)
    p = p[p.query_id.isin(valid_ids)].copy()

    # Safe necessary upper bound on tree WP corners across all required mixtures at min_eval_cost.
    k_upper = np.minimum(kh, p.p_k.to_numpy(float))
    h_upper = np.minimum(hh, p.p_hr.to_numpy(float))
    feasible_rect = (k_upper >= kl - eps) & (h_upper >= hl - eps)
    if b > 0:
        feasible_rect &= (p.p_bb.to_numpy(float) >= b - eps) & p.bb_cost_wp.notna().to_numpy()
    p = p.loc[feasible_rect].copy()
    if p.empty:
        empty = pd.DataFrame(columns=CONTINUOUS_COLUMNS)
        costs = _cost_summary(empty, cost_grid, threshold, fixed_delivered_gain, eps)
        if out is not None:
            empty.to_csv(out / "continuous_stress.csv", index=False)
            costs.to_csv(out / "continuous_cost_sensitivity.csv", index=False)
        return empty, costs

    k_upper = np.minimum(kh, p.p_k.to_numpy(float))
    h_upper = np.minimum(hh, p.p_hr.to_numpy(float))
    bb_term = p.bb_cost_wp.fillna(0.0).to_numpy(float) if b > 0 else 0.0
    upper = np.minimum.reduce(
        [
            np.maximum(d * kl * p.k_benefit_wp, d * k_upper * p.k_benefit_wp)
            + np.maximum(-(d + a) * hl * p.hr_cost_wp, -(d + a) * h_upper * p.hr_cost_wp)
            - ((d + a) if adverse_includes_bb else d) * b * bb_term
            for _, d, a in stress_mixtures
        ]
    )
    p = p[
        pd.Series(upper, index=p.index).groupby(p.query_id).transform("min")
        > min_net_threshold - 1e-9
    ].copy()
    if p.empty:
        empty = pd.DataFrame(columns=CONTINUOUS_COLUMNS)
        costs = _cost_summary(empty, cost_grid, threshold, fixed_delivered_gain, eps)
        if out is not None:
            empty.to_csv(out / "continuous_stress.csv", index=False)
            costs.to_csv(out / "continuous_cost_sensitivity.csv", index=False)
        return empty, costs

    if "k_benefit_wp_stationary" not in p.columns:
        ref = Reference(bundle)

        def predict_home(frame):
            return np.array(
                [ref.league_win(state_from_row(row)) for row in frame.to_dict("records")]
            )

        alt = SimpleNamespace(
            transitions=bundle.transitions,
            hoa=bundle.hoa,
            win=SimpleNamespace(predict_home=predict_home),
        )
        id_cols = [
            c
            for c in [
                "query_id",
                "game_id",
                "game_date",
                "year",
                "hitter_name",
                "batter_id",
                "pitcher_id",
                "batter_mlbam",
                "inning",
                "bottom",
                "score_diff",
                "outs",
                "bases",
                "scheduled",
                "automatic_runner",
                "home_bats_first",
                "throws",
                "bats",
            ]
            if c in p.columns
        ]
        q = p[p.replacement.eq("ordinary")][id_cols].copy()
        stationary = price_queries(alt, q)[
            ["query_id", "replacement", "k_benefit_wp", "hr_cost_wp", "bb_cost_wp"]
        ]
        p = p.merge(
            stationary,
            on=["query_id", "replacement"],
            suffixes=("", "_stationary"),
            validate="one_to_one",
        )

    structural_records = []
    for key, pair in p.groupby("query_id", sort=True):
        if len(pair) != 2 or set(pair.replacement) != {"ordinary", "ground"}:
            raise AssertionError(f"Incomplete ordinary/ground pair for {key}")
        rec, _ = _solve_pair(
            pair,
            stress_mixtures,
            kl=kl,
            kh=kh,
            hl=hl,
            hh=hh,
            threshold=threshold,
            attempt_cost=attempt_cost,
            bb_loss=b,
            adverse_includes_bb=adverse_includes_bb,
            eps=eps,
        )
        if rec is not None and rec["gross_max_worst_wp"] - min_eval_cost > threshold + eps:
            structural_records.append(rec)

    all_structural = pd.DataFrame(structural_records, columns=CONTINUOUS_COLUMNS)
    frame = (
        all_structural[all_structural.feasible_status.eq("feasible")].reset_index(drop=True)
        if not all_structural.empty
        else pd.DataFrame(columns=CONTINUOUS_COLUMNS)
    )
    costs = _cost_summary(all_structural, cost_grid, threshold, fixed_delivered_gain, eps)
    if out is not None:
        frame.to_csv(out / "continuous_stress.csv", index=False)
        costs.to_csv(out / "continuous_cost_sensitivity.csv", index=False)
    return frame, costs


def _cost_summary(frame, cost_grid, threshold, fixed_delivered_gain, eps):
    """Evaluate every attempt cost in probability units against gross WP gains (single charge)."""
    costs = [float(c) for c in (cost_grid if cost_grid is not None else [0.0])]
    if any(not math.isfinite(c) or c < 0 for c in costs):
        raise ValueError("cost_grid must contain finite nonnegative probabilities")
    threshold = float(threshold)
    rows = []
    has_gross = (
        not frame.empty
        and "gross_max_worst_wp" in frame.columns
        and "gross_worst_wp_at_4_1" in frame.columns
    )
    if not frame.empty and not has_gross:
        raise ValueError(
            "_cost_summary requires gross_max_worst_wp and gross_worst_wp_at_4_1 in probability units"
        )
    for c in costs:
        fixed_passes = (
            int((fixed_delivered_gain - c > threshold + eps).sum())
            if fixed_delivered_gain is not None
            else None
        )
        if frame.empty:
            grid_ok = cont_ok = cont_full = 0
        else:
            corner_eligible = (
                frame.corner_donor_feasible.astype(bool) & frame.corner_sign_feasible.astype(bool)
                if "corner_donor_feasible" in frame.columns
                else frame.grid_4_1.astype(bool)
            )
            grid_ok = int(
                (corner_eligible & (frame.gross_worst_wp_at_4_1 - c > threshold + eps)).sum()
            )
            cont_pass = frame.gross_max_worst_wp - c > threshold + eps
            cont_ok = int(cont_pass.sum())
            cont_full = int((frame.full_value.astype(bool) & cont_pass).sum())
        rows.append(
            {
                "attempt_cost_wp": c,
                "attempt_cost_pp": 100.0 * c,
                "threshold_wp": threshold,
                "fixed_full_delivery_wp_passes": fixed_passes,
                "grid_4_1_survivors": grid_ok,
                "continuous_survivors": cont_ok,
                "continuous_full_value_survivors": cont_full,
            }
        )
    return pd.DataFrame(rows, columns=COST_COLUMNS)
