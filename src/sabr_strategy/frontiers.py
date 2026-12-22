"""Feasible joint-response scenarios and exact linear break-even calculations.

An outcome response is a scenario until a measured action and an identified
response support it.  Complete branch probabilities must already refer to legal
resolved turns.  A strikeout reduction is never inferred from swing mechanics.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import isfinite
from typing import Mapping, Sequence

import numpy as np

PROBABILITY_TOLERANCE = 1e-10


def validate_probabilities(
    probabilities: Mapping[str, float], *, name: str = "probabilities"
) -> dict[str, float]:
    """Validate without clipping negative entries or repairing mass."""
    if not probabilities:
        raise ValueError(f"{name} is empty")
    result = {str(k): float(v) for k, v in probabilities.items()}
    if len(result) != len(probabilities):
        raise ValueError(f"{name} has colliding string branch identifiers")
    if any(not isfinite(v) or v < 0 or v > 1 for v in result.values()):
        raise ValueError(f"{name} contains invalid probability mass")
    if abs(sum(result.values()) - 1) > PROBABILITY_TOLERANCE:
        raise ValueError(f"{name} must sum to one before scoring")
    return result


def _aligned(values: Mapping[str, float], keys: Sequence[str], name: str) -> np.ndarray:
    if set(values) != set(keys):
        raise ValueError(f"{name} must contain every branch exactly once")
    result = np.asarray([values[k] for k in keys], dtype=float)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} contains nonfinite values")
    return result


def _zero_sum(values: Mapping[str, float], keys: Sequence[str], name: str) -> np.ndarray:
    result = _aligned(values, keys, name)
    if abs(result.sum()) > PROBABILITY_TOLERANCE:
        raise ValueError(f"{name} must sum to zero")
    return result


@dataclass(frozen=True)
class MassTransfer:
    """Remove `mass` via a donor distribution into a specified recipient mix."""

    name: str
    mass: float
    donors: Mapping[str, float]
    recipients: Mapping[str, float]


def conditional_mix(
    probabilities: Mapping[str, float], branch_ids: Sequence[str]
) -> dict[str, float]:
    """Preserve a baseline conditional mix, including separate safe-K branches."""
    p = validate_probabilities(probabilities)
    if (
        not branch_ids
        or len(set(branch_ids)) != len(branch_ids)
        or any(k not in p for k in branch_ids)
    ):
        raise ValueError("donor branch identifiers are missing or repeated")
    total = sum(p[k] for k in branch_ids)
    if total <= 0:
        raise ValueError("donor class has no available probability mass")
    return {k: p[k] / total for k in branch_ids}


def perturb_distribution(
    baseline: Mapping[str, float],
    transfers: Sequence[MassTransfer] = (),
    *,
    other_delta: Mapping[str, float] | None = None,
    supported_recipients: Sequence[str] | None = None,
) -> dict[str, float]:
    """Apply joint K/HR/BB/contact/GDP transfers without negative-mass repair.

    All transfers are evaluated against the same baseline.  Incoming mass cannot
    be used to conceal overspending a donor across several transfers.  The
    optional residual is a prespecified zero-sum joint change, not a normalizer.
    """
    p = validate_probabilities(baseline)
    delta = {k: 0.0 for k in p}
    spent = {k: 0.0 for k in p}
    support = set(p) if supported_recipients is None else set(supported_recipients)
    if not support <= set(p):
        raise ValueError("recipient support contains unknown branches")
    for transfer in transfers:
        if not transfer.name or not isfinite(transfer.mass) or transfer.mass < 0:
            raise ValueError("each transfer requires a named, nonnegative finite mass")
        donors = validate_probabilities(transfer.donors, name="donor mix")
        recipients = validate_probabilities(transfer.recipients, name="recipient mix")
        if not set(donors) <= set(p) or not set(recipients) <= set(p):
            raise ValueError("transfer references an unknown legal branch")
        if transfer.mass > 0 and any(v > 0 and k not in support for k, v in recipients.items()):
            raise ValueError("response extrapolates outside declared recipient support")
        for k, weight in donors.items():
            removed = transfer.mass * weight
            spent[k] += removed
            delta[k] -= removed
        for k, weight in recipients.items():
            delta[k] += transfer.mass * weight
    if any(spent[k] > p[k] + PROBABILITY_TOLERANCE for k in p):
        raise ValueError("joint plan spends more than available donor probability")
    if other_delta is not None:
        residual = _zero_sum(other_delta, list(p), "other_delta")
        for k, value in zip(p, residual):
            delta[k] += float(value)
    candidate = {k: p[k] + delta[k] for k in p}
    # A tiny negative is still an error: no element is clipped or renormalized.
    return validate_probabilities(candidate, name="candidate response")


def shrunken_endpoint(
    personal_endpoint: Mapping[str, float],
    population_endpoint: Mapping[str, float],
    *,
    personal_effective_sample_size: float,
    prior_effective_sample_size: float,
    same_measured_action: bool,
    common_support: bool,
) -> dict[str, float]:
    """Convex partial pooling of an entire response, never coordinate picking.

    This utility requires comparable measured actions.  It cannot identify an
    intent or make pooled observational associations causal.
    """
    if not same_measured_action or not common_support:
        raise ValueError("response pooling requires the same measured action and common support")
    personal = validate_probabilities(personal_endpoint)
    population = _aligned(
        validate_probabilities(population_endpoint), list(personal), "population endpoint"
    )
    if not all(
        isfinite(v) and v >= 0
        for v in [personal_effective_sample_size, prior_effective_sample_size]
    ):
        raise ValueError("effective sample sizes must be finite and nonnegative")
    total = personal_effective_sample_size + prior_effective_sample_size
    if total <= 0:
        raise ValueError("pooled response has no support")
    weight = personal_effective_sample_size / total
    result = {
        k: weight * personal[k] + (1 - weight) * float(population[j])
        for j, k in enumerate(personal)
    }
    return validate_probabilities(result)


def small_action_set(
    baseline: Mapping[str, float],
    endpoint: Mapping[str, float],
    *,
    fractions: Sequence[float] = (0.1, 0.25, 0.5),
) -> dict[str, dict[str, float]]:
    """Prespecified small convex joint responses; these remain scenarios."""
    p = validate_probabilities(baseline)
    q = _aligned(validate_probabilities(endpoint), list(p), "endpoint")
    result = {"HOA": dict(p)}
    for fraction in fractions:
        if not isfinite(fraction) or not 0 < fraction <= 1:
            raise ValueError("small-action fractions must be in (0, 1]")
        name = f"joint_shift_{fraction:g}"
        if name in result:
            raise ValueError("repeated small-action fraction")
        result[name] = validate_probabilities(
            {k: p[k] + fraction * (float(q[j]) - p[k]) for j, k in enumerate(p)}
        )
    return result


@dataclass(frozen=True)
class RunMass:
    """Exact low run buckets plus an explicit tail mass and its first moment.

    The tail first moment is E[R * I(R in tail)], not a conditional mean or a
    bucket label.  A tail beginning at 1 cannot identify P(exactly 1), so is
    rejected.  Values are never winsorized into the final explicit bucket.
    """

    exact: Mapping[int, float]
    tail_probability: float = 0.0
    tail_min_runs: int | None = None
    tail_first_moment: float = 0.0

    def __post_init__(self) -> None:
        if not self.exact or any(
            isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 0 for k in self.exact
        ):
            raise ValueError("run buckets must be nonnegative integers")
        if any(not isfinite(v) or v < 0 for v in self.exact.values()):
            raise ValueError("invalid run probability")
        if not isfinite(self.tail_probability) or not 0 <= self.tail_probability <= 1:
            raise ValueError("invalid tail probability")
        if not isfinite(self.tail_first_moment) or self.tail_first_moment < 0:
            raise ValueError("invalid tail first moment")
        if abs(sum(self.exact.values()) + self.tail_probability - 1) > PROBABILITY_TOLERANCE:
            raise ValueError("run distribution must sum to one")
        if self.tail_probability:
            if self.tail_min_runs is None or self.tail_min_runs <= max(max(self.exact), 1):
                raise ValueError("tail must start beyond explicit buckets and exactly-one horizon")
            if (
                self.tail_first_moment + PROBABILITY_TOLERANCE
                < self.tail_min_runs * self.tail_probability
            ):
                raise ValueError("tail first moment is smaller than its support permits")
        elif self.tail_first_moment != 0:
            raise ValueError("zero tail mass requires zero tail first moment")

    @classmethod
    def from_engine(cls, distribution: object) -> "RunMass":
        if isinstance(distribution, cls):
            return distribution
        if isinstance(distribution, Mapping):
            return cls(dict(distribution))
        probabilities = getattr(distribution, "probabilities")
        return cls(
            {j: float(p) for j, p in enumerate(probabilities)},
            float(getattr(distribution, "tail_probability", 0.0)),
            getattr(distribution, "tail_min_runs", None),
            float(getattr(distribution, "tail_first_moment", 0.0)),
        )

    @property
    def p_exactly_one(self) -> float:
        return float(self.exact.get(1, 0.0))

    @property
    def p_at_least_one(self) -> float:
        return float(1 - self.exact.get(0, 0.0))

    @property
    def expected_runs(self) -> float:
        return float(sum(k * p for k, p in self.exact.items()) + self.tail_first_moment)


def mix_run_mass(weights: Mapping[str, float], distributions: Mapping[str, RunMass]) -> RunMass:
    p = validate_probabilities(weights)
    if set(distributions) != set(p):
        raise ValueError("run distributions must cover every branch")
    active = [distributions[k] for k in p if p[k] > 0]
    tail_starts = [q.tail_min_runs for q in active if q.tail_probability > 0]
    cutoff = min(tail_starts) if tail_starts else None
    exact: dict[int, float] = {0: 0.0, 1: 0.0}
    tail_mass = tail_moment = 0.0
    for k, weight in p.items():
        if weight == 0:
            continue
        q = distributions[k]
        tail_mass += weight * q.tail_probability
        tail_moment += weight * q.tail_first_moment
        for runs, mass in q.exact.items():
            if cutoff is not None and runs >= cutoff:
                tail_mass += weight * mass
                tail_moment += weight * runs * mass
            else:
                exact[runs] = exact.get(runs, 0.0) + weight * mass
    return RunMass(exact, tail_mass, cutoff, tail_moment)


@dataclass(frozen=True)
class BranchMetric:
    batting_win_probability: float
    turn_runs: int
    half_runs: RunMass
    neutral_batting_value: float
    terminal_play_runs: int | None = None

    def __post_init__(self) -> None:
        if not isfinite(self.batting_win_probability) or not 0 <= self.batting_win_probability <= 1:
            raise ValueError("branch WP must use original batting-team frame and be in [0, 1]")
        if (
            isinstance(self.turn_runs, bool)
            or not isinstance(self.turn_runs, (int, np.integer))
            or self.turn_runs < 0
        ):
            raise ValueError("turn runs must be a nonnegative integer")
        if not isinstance(self.half_runs, RunMass):
            raise ValueError("half_runs must be an already-resolved same-half RunMass")
        if not isfinite(self.neutral_batting_value):
            raise ValueError("neutral batting value must be finite")
        if self.terminal_play_runs is not None and (
            isinstance(self.terminal_play_runs, bool)
            or not isinstance(self.terminal_play_runs, (int, np.integer))
            or not 0 <= self.terminal_play_runs <= self.turn_runs
        ):
            raise ValueError("terminal-play runs cannot exceed credited turn runs")


def metrics_from_engine(
    branch_ids: Sequence[str], branch_values: Sequence[object], neutral_values: Mapping[str, float]
) -> dict[str, BranchMetric]:
    """Adapt engine.branch_metrics/Evaluation.branch_values without importing it."""
    if len(branch_ids) != len(branch_values) or len(set(branch_ids)) != len(branch_ids):
        raise ValueError("branch IDs and engine values must align one-to-one")
    _aligned(neutral_values, branch_ids, "neutral values")
    return {
        key: BranchMetric(
            float(getattr(value, "batting_win_probability")),
            int(getattr(value, "turn_runs")),
            RunMass.from_engine(getattr(value, "half_run_distribution")),
            float(neutral_values[key]),
            getattr(value, "last_play_runs", None),
        )
        for key, value in zip(branch_ids, branch_values)
    }


@dataclass(frozen=True)
class ActionValue:
    evidence_grade: str
    baseline_wp: float
    candidate_wp: float
    gross_wp_gain: float
    explicit_cost_wp: float
    net_wp_gain: float
    baseline_turn: RunMass
    candidate_turn: RunMass
    baseline_half: RunMass
    candidate_half: RunMass
    neutral_value_change: float
    neutral_offensive_opportunity_cost: float
    wp_contributions_by_turn_runs: Mapping[str, float]
    interpretation: str
    baseline_terminal_play: RunMass | None = None
    candidate_terminal_play: RunMass | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def evaluate_action(
    baseline: Mapping[str, float],
    candidate: Mapping[str, float],
    metrics: Mapping[str, BranchMetric],
    *,
    explicit_cost_wp: float = 0.0,
    practical_threshold: float = 0.0,
    prestate_batting_wp: float | None = None,
    evidence_grade: str = "model_based_scenario",
) -> ActionValue:
    """Score one fixed joint response under common reference continuation.

    Offensive loss already changes branch WP.  It is reported separately, never
    subtracted from WP a second time.  `explicit_cost_wp` must be an additional
    predeclared cost in WP units.
    """
    p = validate_probabilities(baseline)
    q = validate_probabilities(candidate)
    if set(p) != set(q) or set(p) != set(metrics):
        raise ValueError("baseline, candidate and complete branch metrics must have identical keys")
    if not isfinite(explicit_cost_wp) or explicit_cost_wp < 0 or not isfinite(practical_threshold):
        raise ValueError("cost/threshold must be finite and cost nonnegative")
    v0 = sum(p[k] * metrics[k].batting_win_probability for k in p)
    v1 = sum(q[k] * metrics[k].batting_win_probability for k in p)
    if prestate_batting_wp is not None and not 0 <= prestate_batting_wp <= 1:
        raise ValueError("invalid common prestate reference")
    center = v0 if prestate_batting_wp is None else prestate_batting_wp
    turn = {k: RunMass({metrics[k].turn_runs: 1.0}) for k in p}
    half = {k: metrics[k].half_runs for k in p}
    t0, t1 = mix_run_mass(p, turn), mix_run_mass(q, turn)
    h0, h1 = mix_run_mass(p, half), mix_run_mass(q, half)
    individual = sum((q[k] - p[k]) * metrics[k].neutral_batting_value for k in p)
    gross = v1 - v0
    net = gross - explicit_cost_wp
    contributions = {"zero": 0.0, "one": 0.0, "multiple": 0.0}
    for k in p:
        group = (
            "zero"
            if metrics[k].turn_runs == 0
            else "one"
            if metrics[k].turn_runs == 1
            else "multiple"
        )
        contributions[group] += (q[k] - p[k]) * (metrics[k].batting_win_probability - center)
    tol = PROBABILITY_TOLERANCE
    more_one = h1.p_exactly_one > h0.p_exactly_one + tol
    if net > practical_threshold and more_one and individual < -tol:
        interpretation = "conditional_one_run_tradeoff"
    elif net > practical_threshold and individual > tol:
        interpretation = "possible_general_offensive_improvement"
    elif net > practical_threshold:
        interpretation = "other_win_value_mechanism"
    elif more_one:
        interpretation = "one_run_increase_without_favorable_team_value"
    else:
        interpretation = "no_favorable_contrast"
    terminal = None
    if all(metrics[k].terminal_play_runs is not None for k in p):
        terminal = {k: RunMass({int(metrics[k].terminal_play_runs): 1.0}) for k in p}
    return ActionValue(
        evidence_grade,
        v0,
        v1,
        gross,
        explicit_cost_wp,
        net,
        t0,
        t1,
        h0,
        h1,
        individual,
        -individual,
        contributions,
        interpretation,
        mix_run_mass(p, terminal) if terminal is not None else None,
        mix_run_mass(q, terminal) if terminal is not None else None,
    )


@dataclass(frozen=True)
class FrontierResult:
    wp_per_k_probability: float
    fixed_net_contrast: float
    threshold: float
    algebraic_break_even_k_drop: float | None
    probability_feasible_lower: float | None
    probability_feasible_upper: float | None
    favorable_lower: float | None
    favorable_upper: float | None
    lower_is_strict: bool
    upper_is_strict: bool
    status: str


def break_even_frontier(
    baseline: Mapping[str, float],
    k_direction: Mapping[str, float],
    wp_values: Mapping[str, float],
    *,
    fixed_delta: Mapping[str, float] | None = None,
    explicit_cost_wp: float = 0.0,
    threshold: float = 0.0,
    k_bounds: tuple[float, float | None] = (0.0, None),
) -> FrontierResult:
    """Solve x*A + fixed_delta·v − cost > threshold over the exact simplex.

    `k_direction` is the entire replacement mix minus the declared K donor mix,
    including weak contact/GDP. `fixed_delta` includes explicit HR/BB/contact
    changes. A negative A reverses the inequality; A=0 is not divided by zero.
    """
    p = validate_probabilities(baseline)
    keys = list(p)
    d = _zero_sum(k_direction, keys, "K direction")
    f = np.zeros(len(keys)) if fixed_delta is None else _zero_sum(fixed_delta, keys, "fixed delta")
    v = _aligned(wp_values, keys, "branch WP")
    if ((v < 0) | (v > 1)).any():
        raise ValueError("WP values outside [0, 1]")
    low, high = k_bounds[0], float("inf") if k_bounds[1] is None else k_bounds[1]
    if (
        not isfinite(low)
        or low < 0
        or np.isnan(high)
        or high < low
        or not all(isfinite(x) for x in [explicit_cost_wp, threshold])
    ):
        raise ValueError("invalid probability bounds, cost or threshold")
    if explicit_cost_wp < 0 or not np.isfinite(d).all():
        raise ValueError("invalid cost/direction")
    base = np.asarray(list(p.values())) + f
    feasible = True
    for a, b in zip(d, base):
        if a > 0:
            low = max(low, -b / a)
            high = min(high, (1 - b) / a)
        elif a < 0:
            high = min(high, -b / a)
            low = max(low, (1 - b) / a)
        elif b < 0 or b > 1:
            feasible = False
    a = float(d @ v)
    intercept = float(f @ v - explicit_cost_wp)
    cutoff = (threshold - intercept) / a if abs(a) > 1e-15 else None
    if not feasible or low > high or not isfinite(high):
        return FrontierResult(
            a,
            intercept,
            threshold,
            cutoff,
            None,
            None,
            None,
            None,
            False,
            False,
            "no_probability_feasible_response",
        )
    flo, fhi = low, high
    lower_strict = upper_strict = False
    if abs(a) <= 1e-15:
        valid = intercept > threshold
        status = "fixed_changes_exceed_threshold" if valid else "no_favorable_k_response"
    elif a > 0:
        flo = max(low, cutoff)
        lower_strict = cutoff >= low
        valid = flo < fhi or (flo == fhi and not lower_strict)
        status = (
            "fixed_changes_already_exceed_threshold"
            if cutoff < low
            else "positive_k_response_required"
        )
    else:
        fhi = min(high, cutoff)
        upper_strict = cutoff <= high
        valid = flo < fhi or (flo == fhi and not upper_strict)
        status = "adverse_k_response_upper_bound"
    if not valid:
        status = "no_favorable_feasible_response"
    return FrontierResult(
        a,
        intercept,
        threshold,
        cutoff,
        low,
        high,
        flo if valid else None,
        fhi if valid else None,
        lower_strict if valid else False,
        upper_strict if valid else False,
        status,
    )


@dataclass(frozen=True)
class LinearEnvelope:
    adverse_wp_gain: float
    favorable_wp_gain: float
    adverse_parameters: Mapping[str, float]
    favorable_parameters: Mapping[str, float]
    adverse_distribution: Mapping[str, float]
    favorable_distribution: Mapping[str, float]
    interpretation: str = "joint_feasible_scenario_bounds_not_an_executable_policy"


def linear_feasible_envelope(
    baseline: Mapping[str, float],
    wp_values: Mapping[str, float],
    directions: Mapping[str, Mapping[str, float]],
    parameter_bounds: Mapping[str, tuple[float, float]],
    *,
    joint_inequalities: Sequence[tuple[Mapping[str, float], float]] = (),
    explicit_cost_wp: float = 0.0,
) -> LinearEnvelope:
    """LP extrema over one declared joint polytope; no reoptimization by draw."""
    from scipy.optimize import linprog

    p = validate_probabilities(baseline)
    names, keys = list(directions), list(p)
    if not names or set(names) != set(parameter_bounds):
        raise ValueError("each response coordinate requires explicit finite bounds")
    matrix = np.column_stack([_zero_sum(directions[n], keys, n) for n in names])
    v = _aligned(wp_values, keys, "branch WP")
    if ((v < 0) | (v > 1)).any() or not isfinite(explicit_cost_wp) or explicit_cost_wp < 0:
        raise ValueError("invalid WP/cost")
    bounds = [parameter_bounds[n] for n in names]
    if any(not isfinite(lo) or not isfinite(hi) or lo > hi for lo, hi in bounds):
        raise ValueError("parameter bounds must be finite and ordered")
    aub = [-row for row in matrix]
    bub = list(p.values())
    for coefficients, limit in joint_inequalities:
        if not set(coefficients) <= set(names) or not isfinite(limit):
            raise ValueError("invalid joint feasibility constraint")
        row = np.asarray([coefficients.get(n, 0.0) for n in names], dtype=float)
        if not np.isfinite(row).all():
            raise ValueError("nonfinite joint constraint")
        aub.append(row)
        bub.append(limit)
    objective = matrix.T @ v
    results = [
        linprog(
            sign * objective,
            A_ub=np.asarray(aub),
            b_ub=np.asarray(bub),
            bounds=bounds,
            method="highs",
        )
        for sign in [1, -1]
    ]
    if any(not r.success for r in results):
        raise ValueError(
            "joint response set infeasible or LP solver failed: "
            + "; ".join(r.message for r in results)
        )
    distributions = []
    for r in results:
        candidate = np.asarray(list(p.values())) + matrix @ r.x
        if (
            candidate.min() < 0
            and candidate.min() > -1e-12
            and all(lo <= 0 <= hi for lo, hi in bounds)
            and all(limit >= 0 for _, limit in joint_inequalities)
        ):
            # Move the parameter vector into its feasible convex interior,
            # rather than clipping any outcome probability at the boundary.
            original = r.x.copy()
            factor = 1.0
            for _ in range(32):
                factor = np.nextafter(factor, 0.0)
                r.x = original * factor
                candidate = np.asarray(list(p.values())) + matrix @ r.x
                if candidate.min() >= 0:
                    break
        # Solver tolerances do not justify clipping: expose a numerical failure.
        distributions.append(validate_probabilities(dict(zip(keys, candidate)), name="LP endpoint"))
    gains = [float(objective @ r.x - explicit_cost_wp) for r in results]
    return LinearEnvelope(
        gains[0],
        gains[1],
        dict(zip(names, map(float, results[0].x))),
        dict(zip(names, map(float, results[1].x))),
        distributions[0],
        distributions[1],
    )
