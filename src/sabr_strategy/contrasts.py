"""Partial-support contrasts without inventing absolute values or normalizing mass."""

from dataclasses import dataclass, asdict
import math
from .frontiers import validate_probabilities


@dataclass(frozen=True)
class ContrastEstimate:
    baseline_value: float | None
    candidate_value: float | None
    gross_gain: float | None
    net_gain: float | None
    baseline_supported: bool
    candidate_supported: bool
    contrast_supported: bool
    missing_keys: tuple[str, ...]
    changed_unknown_mass: float
    lower: float | None
    upper: float | None
    explicit_cost_wp: float
    unit: str

    def record(self):
        return asdict(self)


def supported_contrast(
    baseline,
    candidate,
    baseline_values,
    candidate_values,
    *,
    shared_law_keys=(),
    unchanged_by_design=(),
    value_bounds=None,
    explicit_cost_wp=0.0,
    unit="wp_per_turn",
    delta_by_design=None,
):
    """Cancel an unknown only with exact designed zero mass and shared law.

    `delta_by_design` avoids deriving a spurious epsilon from constructing q=p+d.
    It must reproduce the candidate. No tolerance is used to decide cancellation.
    Bounds are for each branch value (WP uses [0,1]); absent valid run bounds,
    changed unknown run values leave the entire contrast unsupported.
    """
    p, q = validate_probabilities(baseline), validate_probabilities(candidate)
    if set(p) != set(q):
        raise ValueError("same outcome space required")
    if not math.isfinite(explicit_cost_wp) or explicit_cost_wp < 0:
        raise ValueError("invalid cost")
    if delta_by_design is not None:
        if set(delta_by_design) != set(p) or any(q[k] != p[k] + delta_by_design[k] for k in p):
            raise ValueError("designed delta must exactly reconstruct candidate")
    shared = set(shared_law_keys)
    unchanged = set(unchanged_by_design)
    if not shared <= set(p) or not unchanged <= set(p):
        raise ValueError("unknown cancellation key")
    for values in (baseline_values, candidate_values):
        if not set(values) <= set(p):
            raise ValueError("unknown metric key")
        if any(v is not None and not math.isfinite(v) for v in values.values()):
            raise ValueError("known metric values must be finite")
    bs = all(p[k] == 0 or baseline_values.get(k) is not None for k in p)
    cs = all(q[k] == 0 or candidate_values.get(k) is not None for k in p)
    bv = (
        sum(p[k] * baseline_values.get(k, 0.0) for k in p if baseline_values.get(k) is not None)
        if bs
        else None
    )
    cv = (
        sum(q[k] * candidate_values.get(k, 0.0) for k in p if candidate_values.get(k) is not None)
        if cs
        else None
    )
    known = 0.0
    lo = 0.0
    hi = 0.0
    missing = []
    changed = 0.0
    exact = True
    bounded = True
    if value_bounds is not None:
        low, high = value_bounds
        if not all(math.isfinite(x) for x in (low, high)) or low > high:
            raise ValueError("finite ordered metric bounds required")
    for k in p:
        v, w = baseline_values.get(k), candidate_values.get(k)
        if (p[k] == 0 or v is not None) and (q[k] == 0 or w is not None):
            known += q[k] * (w or 0.0) - p[k] * (v or 0.0)
            continue
        missing.append(k)
        d = delta_by_design[k] if delta_by_design is not None else q[k] - p[k]
        if k in shared and k in unchanged and d == 0.0 and p[k] == q[k]:
            continue
        exact = False
        changed += abs(d) if k in shared else p[k] + q[k]
        if value_bounds is None:
            bounded = False
            continue
        if k in shared and v is None and w is None:
            lo += min(d * low, d * high)
            hi += max(d * low, d * high)
        else:
            lo += (q[k] * w if w is not None else q[k] * low) - (
                p[k] * v if v is not None else p[k] * high
            )
            hi += (q[k] * w if w is not None else q[k] * high) - (
                p[k] * v if v is not None else p[k] * low
            )
    gross = known if exact else None
    return ContrastEstimate(
        bv,
        cv,
        gross,
        None if gross is None else gross - explicit_cost_wp,
        bs,
        cs,
        exact,
        tuple(missing),
        changed,
        known + lo - explicit_cost_wp if bounded else None,
        known + hi - explicit_cost_wp if bounded else None,
        explicit_cost_wp,
        unit,
    )
