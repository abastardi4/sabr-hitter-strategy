"""Marginal event prices with explicit donor mass and unsupported-law handling."""

import math
import numpy as np
import pandas as pd
from ..engine import advance
from ..models import state_from_row, UnsupportedTransition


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


def price_queries(bundle, queries, neutral_values=None):
    """Prepare conditional class prices once for many declared response doses.

    The natural conditional contact mixture is the frozen HOA forecast. Air
    and ground variants are sensitivity scenarios, not measured pathway effects.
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
    values, half_one, half_runs = {}, {}, {}
    for (state, key), law in laws.items():
        if law is not None:
            home = sum(
                p * (terminal if terminal is not None else successors[nxt])
                for p, nxt, terminal, ended, runs in law
            )
            values[state, key] = home if state.batting_home else 1 - home
            one, mean = 0.0, 0.0
            for p, nxt, terminal, ended, runs in law:
                if ended:
                    one += p * float(runs == 1)
                    mean += p * runs
                else:
                    remaining = reference.remaining(nxt)
                    index = 1 - runs
                    one += p * (
                        remaining.probabilities[index]
                        if 0 <= index < len(remaining.probabilities)
                        else 0.0
                    )
                    mean += p * (runs + remaining.expected_runs)
            half_one[state, key] = one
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
    masks = {
        "k": primary.eq("strikeout").to_numpy(),
        "hr": primary.eq("home_run").to_numpy(),
        "bb": primary.eq("walk").to_numpy(),
        "ordinary": natural,
        "air": natural & shape.isin(["fly_ball", "line_drive", "popup"]).to_numpy(),
        "ground": natural & shape.eq("ground_ball").to_numpy(),
    }
    vector_cache = {}
    neutral_vector = np.array(
        [neutral_values.get(key.split("|")[0], np.nan) for key in probs.columns]
    )
    for position, query in enumerate(queries.to_dict("records")):
        state, q = states[position], probs.iloc[position]
        qa = q.to_numpy(float)
        if state not in vector_cache:
            vector_cache[state] = [
                np.array([mapping.get((state, key), np.nan) for key in q.index])
                for mapping in [values, half_one, half_runs]
            ]
        vv, p1_vector, run_vector = vector_cache[state]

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
        abs_supported = bool(np.isfinite(vv[qa > 0]).all())
        baseline = float(qa[qa > 0] @ vv[qa > 0]) if abs_supported else None
        for replacement in ("ordinary", "air", "ground"):
            mask = masks[replacement]
            pc, vc = component(mask)
            support = all(v is not None for v in (vk, vh, vc))
            benefit, cost = (vc - vk, vh - vc) if support else (None, None)
            additional = {}
            for metric, vector in [
                ("half_p1", p1_vector),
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
                    float(qa[qa > 0] @ vector[qa > 0])
                    if np.isfinite(vector[qa > 0]).all()
                    else None
                )
            rows.append(
                {
                    **query,
                    "replacement": replacement,
                    "p_k": pk,
                    "p_hr": ph,
                    "p_bb": pb,
                    "p_replacement": pc,
                    "v_k": vk,
                    "v_hr": vh,
                    "v_contact": vc,
                    "v_bb": vb,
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
    for metric in ["half_p1", "half_mean_runs", "neutral"]:
        if metric + "_k_benefit" in p:
            p[metric + "_change"] = (
                k_drop * p[metric + "_k_benefit"]
                - hr_loss * p[metric + "_hr_cost"]
                - (bb_loss * p[metric + "_bb_cost"] if action.bb_loss else 0.0)
            ).where(supported)
    p["action_id"], p["dose_id"] = action.action_id, action.dose_id
    p["pathway_status"] = action.pathway_status
    p["k_drop"], p["hr_loss"], p["bb_loss"] = k_drop, hr_loss, bb_loss
    p["parameterization"] = "relative" if relative else "absolute"
    p["relative_k_reduction"] = action.k_drop if relative else np.nan
    p["relative_hr_reduction"] = action.hr_loss if relative else np.nan
    p["dose_unit"], p["response_source"] = "absolute_probability_per_turn", action.response_source
    p.loc[~feasible, "missing_law_reason"] = "donor_mass_exhausted"
    return p
