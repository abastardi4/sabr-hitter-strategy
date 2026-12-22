"""Expected value and tipping boundaries; probabilities are explicit assumptions."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class DeliveryMixture:
    delivered: float
    null: float
    adverse: float
    source: str = "user_specified_sensitivity"

    def __post_init__(self):
        values = (self.delivered, self.null, self.adverse)
        if any(not math.isfinite(v) or not 0 <= v <= 1 for v in values):
            raise ValueError("delivery probabilities must be finite and in [0,1]")
        if not math.isclose(sum(values), 1.0, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("delivery probabilities must sum to one")
        if not self.source:
            raise ValueError("delivery assumption source is required")


def expected_gain(delivered_gain, adverse_gain, mixture, attempt_cost=0.0):
    """Gains are gross WP differences; an attempt cost is charged exactly once."""
    if (
        any(not math.isfinite(v) for v in (delivered_gain, adverse_gain, attempt_cost))
        or attempt_cost < 0
    ):
        raise ValueError("finite gains and a nonnegative attempt cost are required")
    return mixture.delivered * delivered_gain + mixture.adverse * adverse_gain - attempt_cost


def expected_net_gain(delivered_gain, adverse_gain, mixture, attempt_cost=0.0):
    """Vectorized net WP difference under a delivery mixture, charging attempt_cost once."""
    if not math.isfinite(attempt_cost) or attempt_cost < 0:
        raise ValueError("nonnegative finite attempt cost is required")
    return mixture.delivered * delivered_gain + mixture.adverse * adverse_gain - attempt_cost


EPS = 1e-12


def adverse_boundary(
    delivered_gain, adverse_gain, null_probability=0.0, attempt_cost=0.0, threshold=0.0, *, eps=EPS
):
    """Return the untruncated adverse probability boundary and feasible-domain status.

    Strictly clearing the threshold excludes equality within numerical tolerance eps.
    Reversed slopes are represented explicitly; a synthetic adverse response need not be harmful.
    """
    values = (delivered_gain, adverse_gain, null_probability, attempt_cost, threshold)
    if (
        any(not math.isfinite(v) for v in values)
        or not 0 <= null_probability <= 1
        or min(attempt_cost, threshold) < 0
    ):
        raise ValueError("invalid boundary inputs")
    intercept = (1 - null_probability) * delivered_gain - attempt_cost - threshold
    slope = adverse_gain - delivered_gain
    end = 1 - null_probability
    left, right = intercept, intercept + end * slope
    boundary = None if slope == 0 else -intercept / slope
    if min(left, right) > eps:
        status = "always_clears"
    elif max(left, right) <= eps:
        status = "never_clears"
    else:
        status = "clears_below_boundary" if slope < 0 else "clears_above_boundary"
    return {
        "adverse_probability_boundary": boundary,
        "boundary_status": status,
        "feasible_adverse_min": 0.0,
        "feasible_adverse_max": end,
        "threshold_wp": threshold,
    }


def conditional_decision(
    delivered_gain,
    adverse_gain,
    *,
    mixture=None,
    attempt_cost=0.0,
    threshold=0.0,
    contrast_supported=True,
    no_action_opportunity=False,
    eps=EPS,
):
    """A conditional choice never fabricates empirical identification or delivery."""
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("nonnegative threshold required")
    record = {
        "conditional_net_gain_wp": None,
        "selected_conditional_gain_wp": None,
        "response_identified": False,
        "delivery_probability_source": None if mixture is None else mixture.source,
        "uncertainty_kind": "conditional_point_sensitivity",
    }
    if no_action_opportunity:
        return {
            **record,
            "conditional_gain_status": "no_action_opportunity",
            "selected_conditional_gain_wp": 0.0,
        }
    if not contrast_supported or delivered_gain is None or adverse_gain is None:
        return {**record, "conditional_gain_status": "unsupported"}
    if mixture is None:
        return {**record, "conditional_gain_status": "assumption_sensitive"}
    gain = expected_gain(delivered_gain, adverse_gain, mixture, attempt_cost)
    clears = gain > threshold + eps
    return {
        **record,
        "conditional_net_gain_wp": gain,
        "selected_conditional_gain_wp": gain if clears else 0.0,
        "conditional_gain_status": "conditional_action_favored"
        if clears
        else "usual_approach_favored",
    }
