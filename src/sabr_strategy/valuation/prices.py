"""Marginal event prices with explicit donor mass, full run distributions, and unsupported-law handling."""

import math
import numpy as np
import pandas as pd
from ..engine import advance
from ..models import state_from_row, UnsupportedTransition

REPLACEMENT_LAW_LABELS = {
    "ordinary": "ordinary",
    "air": "air_including_popups",
    "ground": "ground",
}


def ratio_price(k_benefit, hr_cost):
    if not all(math.isfinite(x) for x in (k_benefit, hr_cost)):
        raise ValueError("finite prices required")
    if k_benefit > 0:
        return {
            "k_per_hr_break_even": hr_cost / k_benefit,
            "price_status": "positive_k_benefit" if hr_cost > 0 else "contact_dominates_hr",
        }
    return {
        "k_per_hr_break_even": None,
        "price_status": "zero_k_benefit" if k_benefit == 0 else "negative_k_benefit",
    }


def break_even_k_drop(
    k_benefit,
    hr_cost,
    hr_loss,
    *,
    bb_cost=0.0,
    bb_loss=0.0,
    threshold=0.0,
    attempt_cost=0.0,
    delivered=1.0,
    adverse=0.0,
    adverse_includes_bb=False,
    eps=1e-12,
):
    """Exact absolute K drop required to clear threshold + attempt_cost at fixed HR/BB loss."""
    values = (
        k_benefit,
        hr_cost,
        hr_loss,
        bb_cost,
        bb_loss,
        threshold,
        attempt_cost,
        delivered,
        adverse,
    )
    if any(not math.isfinite(x) for x in values):
        raise ValueError("finite inputs required")
    if delivered <= eps:
        return {"k_needed_prob": None, "status": "zero_delivery"}
    bb_weight = delivered + adverse if adverse_includes_bb else delivered
    numerator = (
        threshold
        + attempt_cost
        + (delivered + adverse) * hr_loss * hr_cost
        + bb_weight * bb_loss * bb_cost
    )
    denom = delivered * k_benefit
    if denom > eps:
        needed = numerator / denom
        return {
            "k_needed_prob": float(needed),
            "status": "positive_k_benefit" if needed > 0 else "already_clears_at_zero_k",
        }
    if abs(denom) <= eps:
        return {
            "k_needed_prob": None,
            "status": "already_clears_zero_k_benefit"
            if numerator < -eps
            else "zero_k_benefit_infeasible",
        }
    return {
        "k_needed_prob": float(numerator / denom),
        "status": "negative_k_benefit",
    }


def _tail_prob_at_least(remaining, needed):
    """Probability that a RunDistribution emits at least `needed` runs."""
    if needed <= 0:
        return 1.0
    if needed <= len(remaining.probabilities):
        return float(1.0 - sum(remaining.probabilities[:needed]))
    return float(remaining.tail_probability)


def price_queries(bundle, queries, neutral_values=None):
    """Prepare conditional class prices once for many declared response doses.

    The natural conditional contact mixture is the frozen HOA forecast. Air
    (fly_ball, line_drive, popup) and ground variants are sensitivity scenarios,
    not measured pathway effects. Full remaining-half run distributions (P0, P1,
    P2+, P3+, P>=1, P>=tie, P>=win, and E[runs]) are priced alongside WP.
    """
    probs = bundle.hoa.predict_proba(queries)
    from ..pipeline import Reference

    reference = Reference(bundle)
    neutral_values = neutral_values or {}
    states = [state_from_row(row) for row in queries.to_dict("records")]
    laws, successors = {}, {}
    for position, state in enumerate(states):
        for key, p in probs.iloc[position].items():
            if p <= 0 or (state, key) in laws:
                continue
            try:
                law = bundle.transitions.conditional_branches(state, key)
            except UnsupportedTransition:
                laws[state, key] = None
                continue
            laws[state, key] = []
            for branch in law:
                nxt, terminal, ended = advance(state, branch)
                laws[state, key].append((branch.p, nxt, terminal, ended, branch.runs))
                if nxt is not None:
                    successors[nxt] = None
    next_states = list(successors)
    if next_states:
        frame = pd.DataFrame(
            [
                dict(
                    inning=s.inning,
                    bottom=s.bottom,
                    score_diff=s.d,
                    outs=s.outs,
                    bases=s.bases,
                    scheduled=s.scheduled,
                    automatic_runner=s.auto,
                    home_bats_first=s.home_bats_first,
                    game_date="2025-01-01",
                )
                for s in next_states
            ]
        )
        successors = dict(zip(next_states, bundle.win.predict_home(frame)))
    values = {}
    half_zero, half_one, half_two_plus, half_three_plus = {}, {}, {}, {}
    half_at_least_one, half_tie_or_more, half_win_or_more, half_runs = {}, {}, {}, {}
    for (state, key), law in laws.items():
        if law is None:
            continue
        home = sum(
            p * (terminal if terminal is not None else successors[nxt])
            for p, nxt, terminal, ended, runs in law
        )
        values[state, key] = home if state.batting_home else 1 - home
        batting_margin = state.d if state.batting_home else -state.d
        runs_to_tie = max(0, -batting_margin)
        runs_to_win = max(0, 1 - batting_margin)
        p0 = p1 = p2 = p_tie = p_win = mean = 0.0
        for p, nxt, terminal, ended, runs in law:
            if ended:
                p0 += p * float(runs == 0)
                p1 += p * float(runs == 1)
                p2 += p * float(runs == 2)
                p_tie += p * float(runs >= runs_to_tie)
                p_win += p * float(runs >= runs_to_win)
                mean += p * runs
            else:
                remaining = reference.remaining(nxt)
                if runs == 0:
                    p0 += p * remaining.probability(0)
                    p1 += p * remaining.probability(1)
                    p2 += p * remaining.probability(2)
                elif runs == 1:
                    p1 += p * remaining.probability(0)
                    p2 += p * remaining.probability(1)
                elif runs == 2:
                    p2 += p * remaining.probability(0)
                p_tie += p * _tail_prob_at_least(remaining, runs_to_tie - runs)
                p_win += p * _tail_prob_at_least(remaining, runs_to_win - runs)
                mean += p * (runs + remaining.expected_runs)
        half_zero[state, key] = p0
        half_one[state, key] = p1
        half_two_plus[state, key] = 1.0 - p0 - p1
        half_three_plus[state, key] = 1.0 - p0 - p1 - p2
        half_at_least_one[state, key] = 1.0 - p0
        half_tie_or_more[state, key] = p_tie
        half_win_or_more[state, key] = p_win
        half_runs[state, key] = mean

    rows = []
    primary = probs.columns.to_series().str.split("|", regex=False).str[0]
    shape = probs.columns.to_series().str.split("|", regex=False).str[1]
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
    weak_mask = (
        primary.isin(["out", "fielders_choice", "grounded_into_double_play", "other_double_play"])
        & shape.isin(["ground_ball", "popup", "unknown"])
    ).to_numpy()
    masks = {
        "k": primary.eq("strikeout").to_numpy(),
        "hr": primary.eq("home_run").to_numpy(),
        "bb": primary.eq("walk").to_numpy(),
        "ibb": primary.eq("intentional_walk").to_numpy(),
        "weak": weak_mask,
        "gdp": primary.eq("grounded_into_double_play").to_numpy(),
        "ordinary": natural,
        "air": natural & shape.isin(["fly_ball", "line_drive", "popup"]).to_numpy(),
        "ground": natural & shape.eq("ground_ball").to_numpy(),
    }
    vector_cache = {}
    neutral_vector = np.array(
        [neutral_values.get(key.split("|")[0], np.nan) for key in probs.columns]
    )
    metric_maps = [
        values,
        half_zero,
        half_one,
        half_two_plus,
        half_three_plus,
        half_at_least_one,
        half_tie_or_more,
        half_win_or_more,
        half_runs,
    ]
    for position, query in enumerate(queries.to_dict("records")):
        state, q = states[position], probs.iloc[position]
        qa = q.to_numpy(float)
        if state not in vector_cache:
            vector_cache[state] = [
                np.array([mapping.get((state, key), np.nan) for key in q.index])
                for mapping in metric_maps
            ]
        (
            vv,
            p0_vector,
            p1_vector,
            p2plus_vector,
            p3plus_vector,
            pat1_vector,
            ptie_vector,
            pwin_vector,
            run_vector,
        ) = vector_cache[state]

        def component(mask, vector=None):
            vector = vv if vector is None else vector
            use = mask & (qa > 0)
            mass = float(qa[use].sum())
            supported = mass > 0 and np.isfinite(vector[use]).all()
            value = float(qa[use] @ vector[use]) / mass if supported else None
            return mass, value

        pk, vk = component(masks["k"])
        ph, vh = component(masks["hr"])
        pb, vb = component(masks["bb"])
        p_ibb = float(qa[masks["ibb"]].sum())
        p_weak, v_weak = component(masks["weak"])
        p_gdp, v_gdp = component(masks["gdp"])
        weak_p1 = component(masks["weak"], p1_vector)[1]
        weak_neutral = component(masks["weak"], neutral_vector)[1]
        gdp_p1 = component(masks["gdp"], p1_vector)[1]
        gdp_neutral = component(masks["gdp"], neutral_vector)[1]
        pos = qa > 0
        supported_branch_mass = float(qa[pos & np.isfinite(vv)].sum())
        abs_supported = bool(np.isfinite(vv[pos]).all())
        baseline = float(qa[pos] @ vv[pos]) if abs_supported else None
        for replacement in ("ordinary", "air", "ground"):
            mask = masks[replacement]
            pc, vc = component(mask)
            support = all(v is not None for v in (vk, vh, vc))
            benefit, cost = (vc - vk, vh - vc) if support else (None, None)
            additional = {}
            for metric, vector in [
                ("half_p0", p0_vector),
                ("half_p1", p1_vector),
                ("half_p2plus", p2plus_vector),
                ("half_p3plus", p3plus_vector),
                ("half_p_at_least1", pat1_vector),
                ("half_p_tie_or_more", ptie_vector),
                ("half_p_win_or_more", pwin_vector),
                ("half_mean_runs", run_vector),
                ("neutral", neutral_vector),
            ]:
                donor_k = component(masks["k"], vector)[1]
                donor_h = component(masks["hr"], vector)[1]
                donor_b = component(masks["bb"], vector)[1]
                recipient = component(mask, vector)[1]
                supported_metric = all(v is not None for v in [donor_k, donor_h, recipient])
                additional[metric + "_k_benefit"] = (
                    recipient - donor_k if supported_metric else None
                )
                additional[metric + "_hr_cost"] = donor_h - recipient if supported_metric else None
                additional[metric + "_bb_cost"] = (
                    donor_b - recipient if recipient is not None and donor_b is not None else None
                )
                additional["baseline_" + metric] = (
                    float(qa[pos] @ vector[pos]) if np.isfinite(vector[pos]).all() else None
                )
            rows.append(
                {
                    **query,
                    "replacement": replacement,
                    "replacement_law": REPLACEMENT_LAW_LABELS[replacement],
                    "p_k": pk,
                    "p_hr": ph,
                    "p_bb": pb,
                    "p_ibb": p_ibb,
                    "p_weak": p_weak,
                    "p_gdp": p_gdp,
                    "p_replacement": pc,
                    "supported_branch_mass": supported_branch_mass,
                    "v_k": vk,
                    "v_hr": vh,
                    "v_contact": vc,
                    "v_bb": vb,
                    "v_weak": v_weak,
                    "v_gdp": v_gdp,
                    "weak_supported": v_weak is not None and vk is not None,
                    "gdp_supported": v_gdp is not None and vk is not None,
                    "weak_k_benefit_wp": None if (v_weak is None or vk is None) else v_weak - vk,
                    "gdp_k_benefit_wp": None if (v_gdp is None or vk is None) else v_gdp - vk,
                    "weak_half_p1_k_benefit": None
                    if (weak_p1 is None or component(masks["k"], p1_vector)[1] is None)
                    else weak_p1 - component(masks["k"], p1_vector)[1],
                    "weak_neutral_k_benefit": None
                    if (weak_neutral is None or component(masks["k"], neutral_vector)[1] is None)
                    else weak_neutral - component(masks["k"], neutral_vector)[1],
                    "gdp_half_p1_k_benefit": None
                    if (gdp_p1 is None or component(masks["k"], p1_vector)[1] is None)
                    else gdp_p1 - component(masks["k"], p1_vector)[1],
                    "gdp_neutral_k_benefit": None
                    if (gdp_neutral is None or component(masks["k"], neutral_vector)[1] is None)
                    else gdp_neutral - component(masks["k"], neutral_vector)[1],
                    "k_benefit_wp": benefit,
                    "hr_cost_wp": cost,
                    "bb_cost_wp": None if vc is None or vb is None else vb - vc,
                    "baseline_wp": baseline,
                    "baseline_value_supported": abs_supported,
                    "contrast_supported": support,
                    "changed_unknown_mass": 0.0 if support else None,
                    "missing_law_reason": ""
                    if support
                    else "missing_required_donor_or_replacement_law",
                    "continuation_model": "frozen_monotone_win_model",
                    "forecast_cutoff": "2024-12-31",
                    **additional,
                    "replacement_source": "frozen_HOA_conditional_mix_sensitivity",
                    **(
                        ratio_price(benefit, cost)
                        if support
                        else {"k_per_hr_break_even": None, "price_status": "unsupported"}
                    ),
                }
            )
    return pd.DataFrame(rows)


def evaluate_dose(prices, action):
    """Vectorized disjoint-donor transfer, equivalent to the joint branch contrast."""
    p = prices[prices.replacement.eq(action.replacement)].copy()
    relative = action.unit == "relative_fraction_of_donor"
    k_drop = action.k_drop * p.p_k if relative else action.k_drop
    hr_loss = action.hr_loss * p.p_hr if relative else action.hr_loss
    bb_loss = action.bb_loss * p.p_bb if relative else action.bb_loss
    feasible = (p.p_k >= k_drop) & (p.p_hr >= hr_loss) & (p.p_bb >= bb_loss)
    supported = p.contrast_supported & feasible
    if action.bb_loss:
        supported &= p.bb_cost_wp.notna()
    p["dose_feasible"] = feasible
    p["contrast_supported"] = supported
    p["delivered_gain_wp"] = (
        k_drop * p.k_benefit_wp
        - hr_loss * p.hr_cost_wp
        - (bb_loss * p.bb_cost_wp if action.bb_loss else 0.0)
    ).where(supported)
    for metric in [
        "half_p0",
        "half_p1",
        "half_p2plus",
        "half_p3plus",
        "half_p_at_least1",
        "half_p_tie_or_more",
        "half_p_win_or_more",
        "half_mean_runs",
        "neutral",
    ]:
        if metric + "_k_benefit" in p:
            p[metric + "_change"] = (
                k_drop * p[metric + "_k_benefit"]
                - hr_loss * p[metric + "_hr_cost"]
                - (bb_loss * p[metric + "_bb_cost"] if action.bb_loss else 0.0)
            ).where(supported)
    p["action_id"], p["dose_id"] = action.action_id, action.dose_id
    p["mechanical_hypothesis"] = (
        "shorten_preserve_plane"
        if action.action_id.startswith("shorten_preserve")
        else "shorten_flatten_plane"
        if action.action_id.startswith("shorten_flatten")
        else action.action_id
    )
    if "replacement_law" not in p.columns:
        p["replacement_law"] = REPLACEMENT_LAW_LABELS.get(action.replacement, action.replacement)
    p["pathway_status"] = action.pathway_status
    p["k_drop"], p["hr_loss"], p["bb_loss"] = k_drop, hr_loss, bb_loss
    p["parameterization"] = "relative" if relative else "absolute"
    p["relative_k_reduction"] = action.k_drop if relative else np.nan
    p["relative_hr_reduction"] = action.hr_loss if relative else np.nan
    p["relative_k_share"] = np.where(p.p_k > 0, k_drop / p.p_k, np.nan)
    p["relative_hr_share"] = np.where(p.p_hr > 0, hr_loss / p.p_hr, np.nan)
    p["relative_bb_share"] = np.where(p.p_bb > 0, bb_loss / p.p_bb, np.nan)
    p["dose_unit"], p["response_source"] = "absolute_probability_per_turn", action.response_source
    p.loc[~feasible, "missing_law_reason"] = "donor_mass_exhausted"
    return p
