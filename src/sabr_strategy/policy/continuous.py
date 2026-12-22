"""Continuous linear optimization over the absolute K/HR dose rectangle."""

from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from ..models import state_from_row
from ..valuation.prices import price_queries

CONTINUOUS_COLUMNS = [
    "query_id",
    "hitter",
    "full_value",
    "min_K_pp",
    "HR_at_min_pp",
    "max_worst_WP_pp",
    "grid_4_1",
    "worst_WP_at_4_1_pp",
    "min_K_if_HR_1_pp",
    "min_K_ratio4_pp",
    "independent_shortfall_limit_pct",
    "binding_test",
]

COST_COLUMNS = [
    "attempt_cost_pp",
    "fixed_full_delivery_wp_passes",
    "grid_4_1_survivors",
    "continuous_survivors",
    "continuous_full_value_survivors",
]


def _solve_lp(C, rhs, bounds, objective, *, interior_margin=1e-8, verify_eps=1e-12):
    opt = linprog(
        objective,
        A_ub=-C,
        b_ub=-rhs - interior_margin,
        bounds=bounds,
        method="highs",
        options={
            "primal_feasibility_tolerance": 1e-10,
            "dual_feasibility_tolerance": 1e-10,
        },
    )
    if opt.status == 2:
        return None
    if not opt.success or np.min(C @ opt.x - rhs) <= verify_eps:
        raise RuntimeError(f"Continuous LP did not satisfy verified interior feasibility: {opt}")
    return opt.x


def _constraint_matrix(pair, stress_mixtures, net_threshold):
    rows = []
    for c in pair.itertuples():
        for d, a in stress_mixtures:
            rows.extend(
                [
                    (d * c.k_benefit_wp, -(d + a) * c.hr_cost_wp, net_threshold),
                    (
                        d * c.k_benefit_wp_stationary,
                        -(d + a) * c.hr_cost_wp_stationary,
                        net_threshold,
                    ),
                    (d * c.half_p1_k_benefit, -(d + a) * c.half_p1_hr_cost, 0.0),
                    (-d * c.neutral_k_benefit, (d + a) * c.neutral_hr_cost, 0.0),
                ]
            )
    return np.asarray(rows, dtype=float)


def run_continuous_stress(
    bundle,
    prices,
    evidence,
    settings,
    actions_cfg,
    mixtures,
    *,
    cost_grid=None,
    fixed_delivered_gain=None,
    out=None,
    eps=1e-12,
):
    """Search the continuous absolute K/HR dose rectangle using SciPy HiGHS."""
    from ..pipeline import Reference

    if actions_cfg["bb_loss"] != 0:
        raise ValueError("Continuous stress search currently requires bb_loss == 0")
    threshold = float(settings["threshold_wp"])
    attempt_cost = float(settings["attempt_cost_wp"])
    net_threshold = threshold + attempt_cost
    kl, kh = float(min(actions_cfg["k_drop_grid"])), float(max(actions_cfg["k_drop_grid"]))
    hl, hh = float(min(actions_cfg["hr_loss_grid"])), float(max(actions_cfg["hr_loss_grid"]))
    stress_mixtures = [(m.delivered, m.adverse) for _, m in mixtures if m.delivered >= 0.75]
    if not stress_mixtures:
        raise ValueError("At least one mixture with delivered >= 0.75 is required")
    reps = evidence[
        evidence.action_id.eq("shorten_flatten_plane")
        & evidence.descriptive_mechanics_supported
        & evidence.half_window_replication
    ]
    rep_ids = set(reps.batter_mlbam)
    p = prices[
        prices.population.eq("actual")
        & prices.batter_mlbam.isin(rep_ids)
        & prices.replacement.isin(["ordinary", "ground"])
    ].copy()
    if p.empty:
        empty = pd.DataFrame(columns=CONTINUOUS_COLUMNS)
        costs = pd.DataFrame(columns=COST_COLUMNS)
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
    # Safe necessary upper bound on tree WP corners across all required mixtures.
    k_upper = np.minimum(kh, p.p_k.to_numpy(float))
    h_upper = np.minimum(hh, p.p_hr.to_numpy(float))
    feasible_rect = (k_upper >= kl) & (h_upper >= hl)
    p = p.loc[feasible_rect].copy()
    k_upper = np.minimum(kh, p.p_k.to_numpy(float))
    h_upper = np.minimum(hh, p.p_hr.to_numpy(float))
    upper = np.minimum.reduce(
        [
            np.maximum(d * kl * p.k_benefit_wp, d * k_upper * p.k_benefit_wp)
            + np.maximum(-(d + a) * hl * p.hr_cost_wp, -(d + a) * h_upper * p.hr_cost_wp)
            for d, a in stress_mixtures
        ]
    )
    p = p[
        pd.Series(upper, index=p.index).groupby(p.query_id).transform("min") > net_threshold
    ].copy()
    if p.empty:
        empty = pd.DataFrame(columns=CONTINUOUS_COLUMNS)
        costs = _cost_summary(empty, cost_grid, threshold, fixed_delivered_gain, eps)
        if out is not None:
            empty.to_csv(out / "continuous_stress.csv", index=False)
            costs.to_csv(out / "continuous_cost_sensitivity.csv", index=False)
        return empty, costs
    ref = Reference(bundle)

    def predict_home(frame):
        return np.array([ref.league_win(state_from_row(row)) for row in frame.to_dict("records")])

    alt = SimpleNamespace(
        transitions=bundle.transitions,
        hoa=bundle.hoa,
        win=SimpleNamespace(predict_home=predict_home),
    )
    id_cols = [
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
    q = p[p.replacement.eq("ordinary")][id_cols].copy()
    stationary = price_queries(alt, q)[["query_id", "replacement", "k_benefit_wp", "hr_cost_wp"]]
    p = p.merge(
        stationary,
        on=["query_id", "replacement"],
        suffixes=("", "_stationary"),
        validate="one_to_one",
    )
    answers = []
    for key, pair in p.groupby("query_id", sort=True):
        if len(pair) != 2 or set(pair.replacement) != {"ordinary", "ground"}:
            raise AssertionError(f"Incomplete ordinary/ground pair for {key}")
        k_max = min(kh, float(pair.p_k.min()))
        h_max = min(hh, float(pair.p_hr.min()))
        if k_max < kl or h_max < hl:
            continue
        mat = _constraint_matrix(pair, stress_mixtures, net_threshold)
        C, b = mat[:, :2], mat[:, 2]
        W = b > 0
        bounds = [(kl, k_max), (hl, h_max)]
        solution = _solve_lp(C, b, bounds, [1.0, 0.0], verify_eps=eps)
        if solution is None:
            continue
        corner_feasible = (k_max >= kh - eps) and (h_max >= hh - eps)
        base = C @ np.array([kh, hh])
        fixed_ok = bool(corner_feasible and np.all(base > b + eps))
        # Maximize worst gross WP (subtract attempt_cost when reporting net worst WP).
        best = _solve_lp(
            np.column_stack([C, -W.astype(float)]),
            np.zeros(len(b)),
            bounds + [(0.0, 1.0)],
            [0.0, 0.0, -1.0],
            verify_eps=eps,
        )
        k_only = (
            _solve_lp(C, b, [(kl, k_max), (hh, hh)], [1.0, 0.0], verify_eps=eps)
            if corner_feasible
            else None
        )
        margin = np.maximum(C, 0.0) @ np.array([kh, hh])
        radius = (
            float(np.min(((base - b)[margin > 0]) / margin[margin > 0])) if fixed_ok else np.nan
        )
        binding = (
            ["tree WP", "stationary WP", "P1", "neutral"][
                int(
                    np.argmin(
                        np.divide(
                            base - b,
                            margin,
                            out=np.full_like(margin, np.inf),
                            where=margin > 0,
                        )
                    )
                )
                % 4
            ]
            if fixed_ok
            else ""
        )
        worst_gross_at_corner = float(base[W].min())
        min_k_ratio = (
            float(100.0 * kh * net_threshold / worst_gross_at_corner)
            if fixed_ok and worst_gross_at_corner > 0
            else np.nan
        )
        answers.append(
            {
                "query_id": key,
                "hitter": pair.hitter_name.iloc[0],
                "full_value": bool(pair.baseline_value_supported.all()),
                "min_K_pp": float(100.0 * solution[0]),
                "HR_at_min_pp": float(100.0 * solution[1]),
                "max_worst_WP_pp": float(100.0 * (best[2] - attempt_cost)),
                "grid_4_1": fixed_ok,
                "worst_WP_at_4_1_pp": float(100.0 * (worst_gross_at_corner - attempt_cost)),
                "min_K_if_HR_1_pp": float(100.0 * k_only[0]) if k_only is not None else np.nan,
                "min_K_ratio4_pp": min_k_ratio,
                "independent_shortfall_limit_pct": float(100.0 * radius)
                if np.isfinite(radius)
                else np.nan,
                "binding_test": binding,
            }
        )
    frame = pd.DataFrame(answers, columns=CONTINUOUS_COLUMNS)
    costs = _cost_summary(frame, cost_grid, threshold, fixed_delivered_gain, eps)
    if out is not None:
        frame.to_csv(out / "continuous_stress.csv", index=False)
        costs.to_csv(out / "continuous_cost_sensitivity.csv", index=False)
    return frame, costs


def _cost_summary(frame, cost_grid, threshold, fixed_delivered_gain, eps):
    costs = list(cost_grid) if cost_grid is not None else [0.0]
    rows = []
    for c in costs:
        c = float(c)
        hurdle_pp = 100.0 * (threshold + c)
        fixed_passes = (
            int((fixed_delivered_gain - c > threshold + eps).sum())
            if fixed_delivered_gain is not None
            else None
        )
        grid_ok = (
            int((frame.grid_4_1 & frame.worst_WP_at_4_1_pp.gt(hurdle_pp + 100.0 * eps)).sum())
            if not frame.empty
            else 0
        )
        cont_ok = (
            int(frame.max_worst_WP_pp.gt(hurdle_pp + 100.0 * eps).sum()) if not frame.empty else 0
        )
        cont_full = (
            int((frame.full_value & frame.max_worst_WP_pp.gt(hurdle_pp + 100.0 * eps)).sum())
            if not frame.empty
            else 0
        )
        rows.append(
            {
                "attempt_cost_pp": 100.0 * c,
                "fixed_full_delivery_wp_passes": fixed_passes,
                "grid_4_1_survivors": grid_ok,
                "continuous_survivors": cont_ok,
                "continuous_full_value_survivors": cont_full,
            }
        )
    return pd.DataFrame(rows, columns=COST_COLUMNS)
