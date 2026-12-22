"""Sensitivity analysis inside the frozen model: weak contact, GDP, walks, and calibrated IBB."""

from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from ..models import state_from_row
from ..valuation.prices import price_queries


def _challenger_design(frame):
    """Exact 10-feature design matrix from studies/challenger.py (prior-2024 fitted)."""
    last = (frame.inning >= frame.scheduled) & frame.bottom.astype(bool) & frame.score_diff.eq(0)
    lclose = (frame.inning >= 8) & frame.score_diff.abs().le(1)
    third = (frame.bases & 4) > 0
    opened = (frame.bases & 1) == 0
    return np.column_stack(
        [
            np.ones(len(frame)),
            third,
            opened,
            frame.outs.eq(1),
            frame.outs.eq(2),
            lclose,
            last,
            last & third,
            last & opened,
            frame.bases.eq(7),
        ]
    ).astype(float)


def calibrated_hoa_wrapper(root, bundle):
    """Wrap frozen HOA model with saved 2024 prior-only 3-family calibration offsets."""
    root = Path(root)
    offsets = pd.read_csv(root / "results/case/offsets_3_fit_2024.csv", index_col=0)
    events = list(offsets.columns)
    B = offsets.to_numpy(dtype=float)

    def predict_proba(queries):
        base = bundle.hoa.predict_proba(queries)
        P = base.to_numpy(dtype=float)
        cols = list(base.columns)
        gr = np.array(
            [
                events.index(c.split("|")[0]) if c.split("|")[0] in events else len(events)
                for c in cols
            ]
        )
        X = _challenger_design(queries)
        factors = np.exp(np.column_stack([X @ B, np.zeros(len(queries))]))
        R = P * factors[:, gr]
        R /= R.sum(axis=1, keepdims=True)
        if not ((R >= 0).all() and np.max(np.abs(R.sum(axis=1) - 1.0)) < 1e-12):
            raise AssertionError("Calibrated HOA probabilities violated simplex")
        if not ((P == 0) == (R == 0)).all():
            raise AssertionError("Calibrated HOA altered structural zeros")
        return pd.DataFrame(R, index=base.index, columns=base.columns)

    return SimpleNamespace(
        hoa=SimpleNamespace(predict_proba=predict_proba),
        transitions=bundle.transitions,
        win=bundle.win,
    )


def add_stationary_prices(bundle, prices):
    """Attach stationary league-continuation WP prices to an event_prices DataFrame."""
    from ..pipeline import Reference

    ref = Reference(bundle)

    def predict_home(frame):
        return np.array([ref.league_win(state_from_row(r)) for r in frame.to_dict("records")])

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
        if c in prices.columns
    ]
    q = prices[prices.replacement.eq("ordinary")][id_cols].drop_duplicates("query_id").copy()
    stat = price_queries(alt, q)[
        ["query_id", "replacement", "k_benefit_wp", "hr_cost_wp", "bb_cost_wp", "baseline_wp"]
    ].rename(
        columns={
            "k_benefit_wp": "k_benefit_wp_stationary",
            "hr_cost_wp": "hr_cost_wp_stationary",
            "bb_cost_wp": "bb_cost_wp_stationary",
            "baseline_wp": "baseline_wp_stationary",
        }
    )
    return prices.merge(stat, on=["query_id", "replacement"], how="left", validate="many_to_one")


def contact_quality_and_split_recipient_stress(
    prices,
    *,
    k_drop=0.02,
    hr_loss=0.005,
    bb_loss=0.0,
    weak_shares=(0.0, 0.10, 0.25),
    delivered=1.0,
    adverse=0.0,
    attempt_cost=0.0,
    threshold=0.003,
    eps=1e-12,
):
    """Evaluate weak-contact sweep, GDP stress, and split K/HR recipient laws."""
    ord_p = prices[prices.replacement.eq("ordinary")].copy()
    air_lookup = (
        prices[prices.replacement.eq("air")]
        .set_index("query_id")[["v_contact", "contrast_supported"]]
        .rename(columns={"v_contact": "v_air", "contrast_supported": "air_supported"})
    )
    ord_p = ord_p.join(air_lookup, on="query_id")
    rows = []
    for r in ord_p.itertuples():
        donor_ok = (r.p_k >= k_drop) and (r.p_hr >= hr_loss) and (r.p_bb >= bb_loss)
        if not (r.contrast_supported and donor_ok):
            continue
        bb_term = delivered * bb_loss * r.bb_cost_wp if bb_loss > 0 else 0.0
        # 1. Weak-contact share sweep on recovered K (HR lost to ordinary contact).
        for share in weak_shares:
            if share > 0 and not r.weak_supported:
                wp_val = np.nan
                status = "weak_contact_unsupported"
            else:
                v_k_rec = (1.0 - share) * r.v_contact + share * (
                    r.v_weak if share > 0 else r.v_contact
                )
                k_ben = v_k_rec - r.v_k
                hr_cos = r.v_hr - r.v_contact
                wp_val = (
                    delivered * k_drop * k_ben
                    - (delivered + adverse) * hr_loss * hr_cos
                    - bb_term
                    - attempt_cost
                )
                status = "supported"
            rows.append(
                {
                    "query_id": r.query_id,
                    "hitter_name": r.hitter_name,
                    "population": getattr(r, "population", "actual"),
                    "stress_family": f"weak_share_{int(round(share * 100))}pct",
                    "k_recipient": f"{int(round((1 - share) * 100))}pct_ordinary_{int(round(share * 100))}pct_weak",
                    "hr_recipient": "ordinary",
                    "k_drop": k_drop,
                    "hr_loss": hr_loss,
                    "bb_loss": bb_loss,
                    "delivered": delivered,
                    "adverse": adverse,
                    "attempt_cost_wp": attempt_cost,
                    "net_wp_gain": float(wp_val) if np.isfinite(wp_val) else np.nan,
                    "clears_threshold": bool(np.isfinite(wp_val) and wp_val > threshold + eps),
                    "support_status": status,
                }
            )
        # 2. Split recipient: recovered K -> ordinary, lost HR -> air (fly/line/popup).
        if pd.notna(r.v_air) and bool(r.air_supported):
            hr_cos_air = r.v_hr - r.v_air
            wp_split = (
                delivered * k_drop * (r.v_contact - r.v_k)
                - (delivered + adverse) * hr_loss * hr_cos_air
                - bb_term
                - attempt_cost
            )
            split_status = "supported"
        else:
            wp_split = np.nan
            split_status = "air_recipient_unsupported"
        rows.append(
            {
                "query_id": r.query_id,
                "hitter_name": r.hitter_name,
                "population": getattr(r, "population", "actual"),
                "stress_family": "split_k_ordinary_hr_air",
                "k_recipient": "ordinary",
                "hr_recipient": "air_including_popups",
                "k_drop": k_drop,
                "hr_loss": hr_loss,
                "bb_loss": bb_loss,
                "delivered": delivered,
                "adverse": adverse,
                "attempt_cost_wp": attempt_cost,
                "net_wp_gain": float(wp_split) if np.isfinite(wp_split) else np.nan,
                "clears_threshold": bool(np.isfinite(wp_split) and wp_split > threshold + eps),
                "support_status": split_status,
            }
        )
        # 3. 10% GDP stress on recovered K (strictly only where GDP law is legally supported).
        if bool(r.gdp_supported) and pd.notna(r.v_gdp):
            v_k_gdp = 0.90 * r.v_contact + 0.10 * r.v_gdp
            wp_gdp = (
                delivered * k_drop * (v_k_gdp - r.v_k)
                - (delivered + adverse) * hr_loss * (r.v_hr - r.v_contact)
                - bb_term
                - attempt_cost
            )
            gdp_status = "supported"
        else:
            wp_gdp = np.nan
            gdp_status = "gdp_structurally_unsupported"
        rows.append(
            {
                "query_id": r.query_id,
                "hitter_name": r.hitter_name,
                "population": getattr(r, "population", "actual"),
                "stress_family": "gdp_share_10pct",
                "k_recipient": "90pct_ordinary_10pct_gdp",
                "hr_recipient": "ordinary",
                "k_drop": k_drop,
                "hr_loss": hr_loss,
                "bb_loss": bb_loss,
                "delivered": delivered,
                "adverse": adverse,
                "attempt_cost_wp": attempt_cost,
                "net_wp_gain": float(wp_gdp) if np.isfinite(wp_gdp) else np.nan,
                "clears_threshold": bool(np.isfinite(wp_gdp) and wp_gdp > threshold + eps),
                "support_status": gdp_status,
            }
        )
    return pd.DataFrame(rows)


def walk_loss_stress_table(
    prices_with_stationary,
    *,
    doses=((0.04, 0.01),),
    bb_grid=(0.0, 0.0025, 0.005, 0.01),
    cost_grid=(0.0, 0.0005, 0.001),
    mixtures=((1.0, 0.0), (0.75, 0.0), (0.75, 0.10)),
    threshold=0.003,
    adverse_includes_bb=False,
    eps=1e-12,
):
    """Joint ordinary/ground x tree/stationary walk-loss and attempt-cost stress table."""
    sub = prices_with_stationary[prices_with_stationary.replacement.isin(["ordinary", "ground"])]
    rows = []
    for qid, g in sub.groupby("query_id", sort=True):
        if len(g) != 2 or set(g.replacement) != {"ordinary", "ground"}:
            continue
        hitter = str(g.hitter_name.iloc[0])
        pop = str(g.population.iloc[0]) if "population" in g.columns else "actual"
        for k_drop, hr_loss in doses:
            for d, a in mixtures:
                bb_w = d + a if adverse_includes_bb else d
                for bb_loss in bb_grid:
                    feasible = bool(
                        g.contrast_supported.all()
                        and (g.p_k >= k_drop).all()
                        and (g.p_hr >= hr_loss).all()
                        and (g.p_bb >= bb_loss).all()
                        and (
                            bb_loss == 0.0
                            or (
                                g.bb_cost_wp.notna().all() and g.bb_cost_wp_stationary.notna().all()
                            )
                        )
                    )
                    if feasible:
                        bb_t = bb_w * bb_loss * g.bb_cost_wp if bb_loss > 0 else 0.0
                        bb_s = bb_w * bb_loss * g.bb_cost_wp_stationary if bb_loss > 0 else 0.0
                        bb_p1 = bb_w * bb_loss * g.half_p1_bb_cost if bb_loss > 0 else 0.0
                        bb_nu = bb_w * bb_loss * g.neutral_bb_cost if bb_loss > 0 else 0.0
                        wp_tree = (
                            d * k_drop * g.k_benefit_wp - (d + a) * hr_loss * g.hr_cost_wp - bb_t
                        )
                        wp_stat = (
                            d * k_drop * g.k_benefit_wp_stationary
                            - (d + a) * hr_loss * g.hr_cost_wp_stationary
                            - bb_s
                        )
                        p1 = (
                            d * k_drop * g.half_p1_k_benefit
                            - (d + a) * hr_loss * g.half_p1_hr_cost
                            - bb_p1
                        )
                        nu = (
                            d * k_drop * g.neutral_k_benefit
                            - (d + a) * hr_loss * g.neutral_hr_cost
                            - bb_nu
                        )
                        min_gross_wp = float(np.minimum(wp_tree, wp_stat).min())
                        min_p1 = float(p1.min())
                        max_nu = float(nu.max())
                    else:
                        min_gross_wp = min_p1 = max_nu = np.nan
                    for cost in cost_grid:
                        min_net_wp = min_gross_wp - cost if np.isfinite(min_gross_wp) else np.nan
                        pass_wp = bool(feasible and min_net_wp > threshold + eps)
                        strict = bool(pass_wp and min_p1 > eps and max_nu < -eps)
                        rows.append(
                            {
                                "query_id": qid,
                                "hitter_name": hitter,
                                "population": pop,
                                "delivered": d,
                                "adverse": a,
                                "k_drop_pp": 100.0 * k_drop,
                                "hr_loss_pp": 100.0 * hr_loss,
                                "bb_loss_pp": 100.0 * bb_loss,
                                "attempt_cost_pp": 100.0 * cost,
                                "bb_semantics": (
                                    "delivered_and_adverse"
                                    if adverse_includes_bb
                                    else "delivered_only_adverse_bb_unchanged"
                                ),
                                "feasible": feasible,
                                "min_net_wp_pp": 100.0 * min_net_wp
                                if np.isfinite(min_net_wp)
                                else np.nan,
                                "min_p1_pp": 100.0 * min_p1 if np.isfinite(min_p1) else np.nan,
                                "max_neutral_runs_per100": 100.0 * max_nu
                                if np.isfinite(max_nu)
                                else np.nan,
                                "pass_wp": pass_wp,
                                "strict": strict,
                            }
                        )
    return pd.DataFrame(rows)


def run_same_dose_joint_sensitivity(
    root,
    bundle,
    queries,
    neutral_values,
    *,
    doses=(("2_05", 0.02, 0.005), ("4_1", 0.04, 0.01)),
    stress_specs=(
        (0.0, 0.0, 0.0),
        (0.25, 0.0, 0.0),
        (0.0, 0.005, 0.0005),
        (0.25, 0.005, 0.0005),
    ),
    mixtures=(
        ("delivered_100", 1.0, 0.0),
        ("delivered_75_null_25", 0.75, 0.0),
        ("delivered_75_adverse_10", 0.75, 0.10),
    ),
    threshold=0.003,
    eps=1e-12,
):
    """Evaluate same-dose joint sensitivity across frozen/calibrated HOA, weak contact, BB, cost, and IBB.

    For each endpoint and metric M (under delivered-only BB loss):
        gross_delta_M = opp * [d*k*((1-w)*Kben_M + w*weak_Kben_M) - (d+a)*h*HRcost_M - d*b*BBcost_M]
        net_wp = gross_delta_wp - attempt_cost
    where opp = 1 for an unconditional dose and opp = 1 - p_ibb for a conditional non-IBB dose.
    """
    from ..pipeline import Reference

    ref = Reference(bundle)
    cal = calibrated_hoa_wrapper(root, bundle)

    def _stationary(bun):
        return SimpleNamespace(
            hoa=bun.hoa,
            transitions=bun.transitions,
            win=SimpleNamespace(
                predict_home=lambda df: np.array(
                    [ref.league_win(state_from_row(r)) for r in df.to_dict("records")]
                )
            ),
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
            "population",
            "state_family",
            "standardized_set",
        ]
        if c in queries.columns
    ]
    base_q = queries[id_cols].drop_duplicates("query_id").copy()
    priced_frames = []
    for f_name, bun in (("frozen", bundle), ("calibrated", cal)):
        for w_name, model in (("tree", bun), ("stationary", _stationary(bun))):
            pr = price_queries(model, base_q, neutral_values=neutral_values)
            pr = pr[pr.replacement.isin(["ordinary", "ground"])].copy()
            pr["forecast"] = f_name
            pr["win"] = w_name
            priced_frames.append(pr)
    all_p = pd.concat(priced_frames, ignore_index=True)

    rows = []
    for dose_label, k_drop, hr_loss in doses:
        for forecast, pp in all_p.groupby("forecast", sort=True):
            for denominator in ("unconditional", "conditional_nonibb"):
                opp = 1.0 if denominator == "unconditional" else (1.0 - pp.p_ibb)
                for weak_share, bb_loss, attempt_cost in stress_specs:
                    ep_frames = []
                    for m_name, d, a in mixtures:
                        ret = pp[
                            ["query_id", "population", "hitter_name", "replacement", "win", "p_ibb"]
                        ].copy()
                        ret["mixture"] = m_name
                        ret["endpoint"] = (
                            ret.replacement.astype(str) + ":" + m_name + ":" + ret.win.astype(str)
                        )
                        donor = (
                            pp.contrast_supported
                            & (pp.p_k >= k_drop * opp - eps)
                            & (pp.p_hr >= hr_loss * opp - eps)
                            & (pp.p_bb >= bb_loss * opp - eps)
                        )
                        if weak_share > 0:
                            donor &= pp.weak_supported
                        if bb_loss > 0:
                            donor &= pp.bb_cost_wp.notna()

                        def _metric(kcol, hcol, bcol, wcol):
                            kb = (
                                pp[kcol]
                                if weak_share == 0.0
                                else (1.0 - weak_share) * pp[kcol] + weak_share * pp[wcol]
                            )
                            bt = 0.0 if bb_loss == 0.0 else d * bb_loss * pp[bcol]
                            return opp * (d * k_drop * kb - (d + a) * hr_loss * pp[hcol] - bt)

                        ret["wp"] = (
                            _metric("k_benefit_wp", "hr_cost_wp", "bb_cost_wp", "weak_k_benefit_wp")
                            - attempt_cost
                        )
                        ret["p1"] = _metric(
                            "half_p1_k_benefit",
                            "half_p1_hr_cost",
                            "half_p1_bb_cost",
                            "weak_half_p1_k_benefit",
                        )
                        ret["nu"] = _metric(
                            "neutral_k_benefit",
                            "neutral_hr_cost",
                            "neutral_bb_cost",
                            "weak_neutral_k_benefit",
                        )
                        ret["feasible"] = donor & ret[["wp", "p1", "nu"]].notna().all(axis=1)
                        ret.loc[~ret.feasible, ["wp", "p1", "nu"]] = np.nan
                        ep_frames.append(ret)

                    ep = pd.concat(ep_frames, ignore_index=True)
                    ep_feas = ep[ep.feasible].sort_values(["query_id", "wp", "endpoint"])
                    worst_ep = ep_feas.drop_duplicates("query_id").set_index("query_id")["endpoint"]
                    agg = (
                        ep.groupby(["query_id", "population", "hitter_name"], sort=True)
                        .agg(
                            endpoint_count=("endpoint", "size"),
                            min_wp=("wp", "min"),
                            min_p1=("p1", "min"),
                            max_nu=("nu", "max"),
                            feasible=("feasible", "all"),
                            p_ibb=("p_ibb", "first"),
                        )
                        .reset_index()
                    )
                    agg.loc[~agg.feasible, ["min_wp", "min_p1", "max_nu"]] = np.nan
                    agg["binding_endpoint"] = np.where(
                        agg.feasible, agg.query_id.map(worst_ep).fillna(""), ""
                    )
                    agg["dose"] = dose_label
                    agg["k_drop"] = k_drop
                    agg["hr_loss"] = hr_loss
                    agg["forecast"] = forecast
                    agg["denominator"] = denominator
                    agg["weak_share"] = weak_share
                    agg["bb_loss"] = bb_loss
                    agg["attempt_cost_wp"] = attempt_cost
                    agg["strict_zero"] = (
                        agg.feasible
                        & (agg.endpoint_count == 12)
                        & agg.min_wp.gt(eps)
                        & agg.min_p1.gt(eps)
                        & agg.max_nu.lt(-eps)
                    )
                    agg["strict"] = agg.strict_zero & agg.min_wp.gt(threshold + eps)
                    agg["sensitivity_scope"] = (
                        "conservative_same_dose_sensitivity_not_empirical_joint_probability"
                    )
                    rows.append(agg)

    detail = pd.concat(rows, ignore_index=True)
    summary = (
        detail.groupby(
            [
                "dose",
                "forecast",
                "denominator",
                "weak_share",
                "bb_loss",
                "attempt_cost_wp",
                "population",
            ],
            sort=True,
        )
        .agg(
            n=("query_id", "size"),
            feasible=("feasible", "sum"),
            strict_zero=("strict_zero", "sum"),
            strict=("strict", "sum"),
            min_wp=("min_wp", "min"),
            max_wp=("min_wp", "max"),
        )
        .reset_index()
    )
    return detail, summary


def ibb_and_calibration_sensitivity(
    root,
    bundle,
    queries,
    neutral_values,
    *,
    k_drop=0.02,
    hr_loss=0.005,
    threshold=0.003,
    eps=1e-12,
):
    """Compare frozen HOA vs 2024 prior-only 3-family calibrated HOA and non-IBB opportunity scaling."""
    frozen_p = price_queries(bundle, queries, neutral_values=neutral_values)
    frozen_ord = frozen_p[frozen_p.replacement.eq("ordinary")].set_index("query_id")

    cal_bundle = calibrated_hoa_wrapper(root, bundle)
    cal_p = price_queries(cal_bundle, queries, neutral_values=neutral_values)
    cal_ord = cal_p[cal_p.replacement.eq("ordinary")].set_index("query_id")

    rows = []
    for qid in frozen_ord.index:
        f = frozen_ord.loc[qid]
        c = cal_ord.loc[qid]
        f_opp = 1.0 - float(f.p_ibb)
        c_opp = 1.0 - float(c.p_ibb)
        f_ok = bool(f.contrast_supported and f.p_k >= k_drop - eps and f.p_hr >= hr_loss - eps)
        c_ok = bool(c.contrast_supported and c.p_k >= k_drop - eps and c.p_hr >= hr_loss - eps)
        f_nonibb_ok = bool(
            f.contrast_supported
            and f.p_k >= f_opp * k_drop - eps
            and f.p_hr >= f_opp * hr_loss - eps
        )
        c_nonibb_ok = bool(
            c.contrast_supported
            and c.p_k >= c_opp * k_drop - eps
            and c.p_hr >= c_opp * hr_loss - eps
        )
        f_wp = (k_drop * f.k_benefit_wp - hr_loss * f.hr_cost_wp) if f_ok else np.nan
        c_wp = (k_drop * c.k_benefit_wp - hr_loss * c.hr_cost_wp) if c_ok else np.nan
        f_nonibb_wp = (
            f_opp * (k_drop * f.k_benefit_wp - hr_loss * f.hr_cost_wp) if f_nonibb_ok else np.nan
        )
        c_nonibb_wp = (
            c_opp * (k_drop * c.k_benefit_wp - hr_loss * c.hr_cost_wp) if c_nonibb_ok else np.nan
        )
        rows.append(
            {
                "query_id": qid,
                "hitter_name": f.hitter_name,
                "population": getattr(f, "population", "actual"),
                "state_family": getattr(f, "state_family", ""),
                "p_ibb_frozen": float(f.p_ibb),
                "p_ibb_calibrated_3fam": float(c.p_ibb),
                "frozen_unconditional_wp": float(f_wp) if np.isfinite(f_wp) else np.nan,
                "frozen_nonibb_scaled_wp": float(f_nonibb_wp)
                if np.isfinite(f_nonibb_wp)
                else np.nan,
                "calibrated_unconditional_wp": float(c_wp) if np.isfinite(c_wp) else np.nan,
                "calibrated_nonibb_scaled_wp": float(c_nonibb_wp)
                if np.isfinite(c_nonibb_wp)
                else np.nan,
                "frozen_passes": bool(np.isfinite(f_wp) and f_wp > threshold + eps),
                "calibrated_passes": bool(np.isfinite(c_wp) and c_wp > threshold + eps),
                "calibrated_nonibb_passes": bool(
                    np.isfinite(c_nonibb_wp) and c_nonibb_wp > threshold + eps
                ),
                "calibration_source": "offsets_3_fit_2024_prior_only",
                "denominator_note": "unconditional_per_eligible_start_vs_scaled_by_1_minus_predecision_p_ibb",
            }
        )
    return pd.DataFrame(rows)
