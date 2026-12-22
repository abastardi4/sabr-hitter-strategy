"""Legal joint-branch valuation and common-reference continuation.

Runs supplied in a Branch are legally credited runs, including walk-off scoring.
The compact interface accepts structurally compatible dataclasses as well as the
classes defined here. Probabilities are validated, never clipped or repaired.
"""

from __future__ import annotations

from dataclasses import dataclass, is_dataclass, replace
from math import fsum, isfinite
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np
from scipy.linalg import lu_factor, lu_solve

MASS_TOLERANCE = 1e-10


@dataclass(frozen=True)
class State:
    inning: int
    bottom: bool
    d: int
    outs: int
    bases: int
    scheduled: int = 9
    auto: bool = True
    home_bats_first: bool = False

    @property
    def batting_home(self) -> bool:
        return self.bottom != self.home_bats_first


@dataclass(frozen=True)
class Branch:
    p: float
    runs: int
    outs_after: int
    bases_after: int
    completes_pa: bool = True
    outcome: str = "UNSPECIFIED"
    contact_type: str | None = None
    third_out_force: bool = False
    batter_out_before_first: bool = False
    last_play_runs: int | None = None
    prior_components: tuple = ()


def resolve_walkoff_branch(state, branch):
    """Stop an ordered turn at its first winning component, if applicable."""
    if not (state.bottom and state.inning >= state.scheduled):
        return branch
    needed = 1 - (-1 if _first_home(state) else 1) * state.d
    last = branch.runs if branch.last_play_runs is None else branch.last_play_runs
    prior = branch.runs - last
    if prior >= needed:
        for cumulative, outs, bases, completes, force, first, play_runs in branch.prior_components:
            if cumulative >= needed:
                return replace(
                    branch,
                    runs=needed,
                    outs_after=outs,
                    bases_after=bases,
                    completes_pa=bool(completes),
                    third_out_force=bool(force),
                    batter_out_before_first=bool(first),
                    last_play_runs=needed - (cumulative - play_runs),
                )
        raise ValueError("An earlier winning component requires its ordered source destination")
    if branch.outcome != "home_run" and branch.runs > needed:
        return replace(branch, runs=needed, last_play_runs=needed - prior)
    return branch


def _probability(value: float) -> float:
    if isinstance(value, (bool, str, bytes)):
        raise ValueError("A probability must be a finite real number")
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("A probability must be a finite real number") from exc
    if not isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Probability outside [0, 1]")
    return value


def _first_home(state) -> bool:
    value = getattr(state, "home_bats_first", False)
    if type(value) is not bool:
        raise ValueError("home_bats_first must be Boolean")
    return value


def batting_home(state) -> bool:
    return state.bottom != _first_home(state)


def validate_state(state) -> None:
    ints = (state.inning, state.scheduled, state.d, state.outs, state.bases)
    if not all(type(value) is int for value in ints):
        raise ValueError("State counts and score margin must be Python integers")
    if type(state.bottom) is not bool or type(state.auto) is not bool:
        raise ValueError("Half and automatic-runner indicators must be Boolean")
    if (
        state.inning < 1
        or state.scheduled < 1
        or not 0 <= state.outs < 3
        or not 0 <= state.bases < 8
    ):
        raise ValueError("Invalid live state")
    sign_last = -1 if _first_home(state) else 1
    if state.bottom and state.inning >= state.scheduled and sign_last * state.d > 0:
        raise ValueError("The last-batting team has already won")


def validate_branch(state, branch) -> None:
    validate_state(state)
    _probability(branch.p)
    if not all(type(v) is int for v in (branch.runs, branch.outs_after, branch.bases_after)):
        raise ValueError("Branch counts must be Python integers")
    if type(branch.completes_pa) is not bool:
        raise ValueError("completes_pa must be Boolean")
    if (
        branch.runs < 0
        or not state.outs <= branch.outs_after <= 3
        or not 0 <= branch.bases_after < 8
    ):
        raise ValueError("Invalid branch destination")
    if branch.outs_after == 3 and branch.bases_after:
        raise ValueError("The half-ending destination must clear bases")
    force = getattr(branch, "third_out_force", False)
    before_first = getattr(branch, "batter_out_before_first", False)
    if type(force) is not bool or type(before_first) is not bool:
        raise ValueError("Third-out rule indicators must be Boolean")
    if (force or before_first) and branch.outs_after != 3:
        raise ValueError("Third-out rule flag requires a third out")
    last_runs = getattr(branch, "last_play_runs", None)
    if last_runs is None:
        last_runs = branch.runs
    if type(last_runs) is not int or not 0 <= last_runs <= branch.runs:
        raise ValueError("Terminal-play runs must be an integer between zero and whole-turn runs")
    if (force or before_first) and last_runs:
        raise ValueError("No run may score on a force or batter-before-first third out")
    available = state.bases.bit_count() + int(branch.completes_pa)
    allocated = branch.runs + branch.outs_after - state.outs + branch.bases_after.bit_count()
    sign_batting = 1 if batting_home(state) else -1
    margin_after = sign_batting * state.d + branch.runs
    walkoff = state.bottom and state.inning >= state.scheduled and margin_after > 0
    if allocated > available or (branch.outs_after < 3 and not walkoff and allocated != available):
        raise ValueError("Runner conservation failed")
    if not branch.completes_pa and not walkoff and branch.outs_after != 3:
        raise ValueError("An unfinished live turn requires a count-level continuation")


def _state_like(state, **changes):
    if is_dataclass(state):
        return replace(state, **changes)
    fields = dict(
        inning=state.inning,
        bottom=state.bottom,
        d=state.d,
        outs=state.outs,
        bases=state.bases,
        scheduled=state.scheduled,
        auto=state.auto,
        home_bats_first=_first_home(state),
    )
    fields.update(changes)
    return State(**fields)


def advance(state, branch):
    """Return (next live state or None, terminal home-win probability, half ended).

    The scheduled number of innings and automatic-runner regime are explicit.
    Margins and innings are not clipped. The input's dataclass type is preserved.
    """
    validate_branch(state, branch)
    d = state.d + (branch.runs if batting_home(state) else -branch.runs)
    last = state.inning >= state.scheduled
    last_margin = (-1 if _first_home(state) else 1) * d
    if last and state.bottom and last_margin > 0:
        return None, float(not _first_home(state)), True
    if branch.outs_after < 3:
        return (
            _state_like(state, d=d, outs=branch.outs_after, bases=branch.bases_after),
            None,
            False,
        )
    if last and not state.bottom and last_margin > 0:
        return None, float(not _first_home(state)), True
    if last and state.bottom and d != 0:
        return None, float(d > 0), True
    inning = state.inning + int(state.bottom)
    initial_bases = 2 if state.auto and inning > state.scheduled else 0
    return (
        _state_like(
            state, inning=inning, bottom=not state.bottom, d=d, outs=0, bases=initial_bases
        ),
        None,
        True,
    )


def _complete_branches(branches: Iterable) -> tuple:
    branches = tuple(branches)
    mass = fsum(_probability(branch.p) for branch in branches)
    if not branches or abs(mass - 1) > MASS_TOLERANCE:
        raise ValueError(f"Incomplete branch mass: {mass!r}")
    return branches


def evaluate(
    state, branches, home_value: Callable, remaining: Callable
) -> tuple[float, float, float, float]:
    """Q in the original batting-team frame, P(1 turn), P(1 half), P(>=1 half).

    remaining(next_state) supplies P(0), P(1) for subsequent runs in this same
    half. It is never called after half/game termination. home_value predicts
    the home team's probability and is never called for a terminal branch.
    """
    validate_state(state)
    original_home = batting_home(state)
    rows = []
    for branch in _complete_branches(branches):
        nxt, terminal, ended = advance(state, branch)
        home = _probability(home_value(nxt) if terminal is None else terminal)
        p0, p1 = (1.0, 0.0) if ended else remaining(nxt)
        p0, p1 = _probability(p0), _probability(p1)
        if p0 + p1 > 1 + MASS_TOLERANCE:
            raise ValueError("Inconsistent same-half continuation")
        exact = p1 if branch.runs == 0 else p0 if branch.runs == 1 else 0.0
        rows.append(
            (
                branch.p * (home if original_home else 1 - home),
                branch.p * (branch.runs == 1),
                branch.p * exact,
                branch.p * (1 - (branch.runs == 0) * p0),
            )
        )
    return tuple(fsum(column) for column in zip(*rows))


def choose(q_hoa, q_candidate, allowed, cost=0.0, threshold=0.0):
    """Choose one frozen contrast; the default books exactly zero incremental gain."""
    if type(allowed) is not bool:
        raise ValueError("Execution support must be an explicit Boolean")
    if not all(
        isinstance(x, (int, float, np.number)) and isfinite(x) and x >= 0 for x in (cost, threshold)
    ):
        raise ValueError("Invalid cost or practical threshold")
    delta = _probability(q_candidate) - _probability(q_hoa)
    if allowed and delta - cost > threshold + 1e-12:
        return "WCA", delta, delta - cost
    return "HOA", 0.0, 0.0


@dataclass(frozen=True)
class RunDistribution:
    """Exact P(R=k) at indices 0..K plus an explicit unresolved right tail.

    tail_first_moment is E[R * I(R>K)], not a conditional mean or a bucket
    midpoint. A known expected value is preserved even with a displayed tail.
    """

    probabilities: tuple[float, ...]
    tail_probability: float = 0.0
    tail_min_runs: int | None = None
    tail_first_moment: float = 0.0

    def __post_init__(self):
        if not self.probabilities:
            raise ValueError("An exact zero-run probability is required")
        for p in self.probabilities:
            _probability(p)
        _probability(self.tail_probability)
        if abs(fsum(self.probabilities) + self.tail_probability - 1) > MASS_TOLERANCE:
            raise ValueError("Run-distribution mass does not sum to one")
        if not isfinite(self.tail_first_moment) or self.tail_first_moment < 0:
            raise ValueError("Invalid tail first moment")
        if self.tail_probability > 0:
            if type(self.tail_min_runs) is not int or self.tail_min_runs < len(self.probabilities):
                raise ValueError("Tail must start above the explicitly represented counts")
            if self.tail_first_moment + MASS_TOLERANCE < self.tail_min_runs * self.tail_probability:
                raise ValueError("Tail first moment violates its run bound")
        elif abs(self.tail_first_moment) > MASS_TOLERANCE:
            raise ValueError("Zero tail mass has nonzero first moment")

    @classmethod
    def point(cls, runs: int = 0):
        if type(runs) is not int or runs < 0:
            raise ValueError("Runs must be a nonnegative integer")
        return cls(tuple([0.0] * runs + [1.0]))

    @classmethod
    def from_mapping(cls, probabilities: Mapping[int, float]):
        if not probabilities or not all(type(k) is int and k >= 0 for k in probabilities):
            raise ValueError("Run keys must be nonnegative integers")
        return cls(tuple(float(probabilities.get(k, 0)) for k in range(max(probabilities) + 1)))

    def probability(self, runs: int) -> float:
        if type(runs) is not int or runs < 0:
            raise ValueError("Runs must be a nonnegative integer")
        if runs < len(self.probabilities):
            return self.probabilities[runs]
        if self.tail_probability and runs >= self.tail_min_runs:
            raise ValueError("Requested exact probability lies inside unresolved tail")
        return 0.0

    @property
    def expected_runs(self) -> float:
        return fsum(k * p for k, p in enumerate(self.probabilities)) + self.tail_first_moment

    @property
    def p_exactly_one(self) -> float:
        return self.probability(1)

    @property
    def p_at_least_one(self) -> float:
        return 1 - self.probability(0)

    def shifted(self, runs: int):
        if type(runs) is not int or runs < 0:
            raise ValueError("Runs must be a nonnegative integer")
        return RunDistribution(
            (0.0,) * runs + self.probabilities,
            self.tail_probability,
            self.tail_min_runs + runs if self.tail_probability else None,
            self.tail_first_moment + runs * self.tail_probability,
        )


def mix_run_distributions(weighted: Sequence[tuple[float, RunDistribution]]) -> RunDistribution:
    if not weighted or abs(fsum(_probability(w) for w, _ in weighted) - 1) > MASS_TOLERANCE:
        raise ValueError("Mixture weights must sum to one")
    # Keep only a common exact prefix when any component has a tail.
    first_tail = min((d.tail_min_runs for _, d in weighted if d.tail_probability), default=None)
    size = first_tail if first_tail is not None else max(len(d.probabilities) for _, d in weighted)
    exact = tuple(
        fsum(w * (d.probabilities[k] if k < len(d.probabilities) else 0.0) for w, d in weighted)
        for k in range(size)
    )
    tail = fsum(w * (d.tail_probability + fsum(d.probabilities[size:])) for w, d in weighted)
    moment = fsum(
        w * (d.tail_first_moment + fsum(k * p for k, p in enumerate(d.probabilities) if k >= size))
        for w, d in weighted
    )
    return RunDistribution(exact, tail, size if tail else None, moment)


@dataclass(frozen=True)
class BranchMetrics:
    next_state: object | None
    terminal_home_win: float | None
    half_ended: bool
    batting_win_probability: float
    turn_runs: int
    half_run_distribution: RunDistribution
    last_play_runs: int | None = None


@dataclass(frozen=True)
class Evaluation:
    q_batting: float
    turn_run_distribution: RunDistribution
    half_run_distribution: RunDistribution
    branch_values: tuple[BranchMetrics, ...]

    @property
    def p_one_turn(self):
        return self.turn_run_distribution.p_exactly_one

    @property
    def p_one_half(self):
        return self.half_run_distribution.p_exactly_one

    @property
    def p_at_least_one_half(self):
        return self.half_run_distribution.p_at_least_one


def branch_metrics(state, branch, home_value, remaining_pmf) -> BranchMetrics:
    nxt, terminal, ended = advance(state, branch)
    home = _probability(home_value(nxt) if terminal is None else terminal)
    continuation = RunDistribution.point() if ended else remaining_pmf(nxt)
    if not isinstance(continuation, RunDistribution):
        raise ValueError("remaining_pmf must return RunDistribution")
    return BranchMetrics(
        nxt,
        terminal,
        ended,
        home if batting_home(state) else 1 - home,
        branch.runs,
        continuation.shifted(branch.runs),
        getattr(branch, "last_play_runs", None),
    )


def evaluate_details(state, branches, home_value, remaining_pmf) -> Evaluation:
    branches = _complete_branches(branches)
    values = tuple(branch_metrics(state, b, home_value, remaining_pmf) for b in branches)
    q = fsum(b.p * v.batting_win_probability for b, v in zip(branches, values))
    turn = mix_run_distributions([(b.p, RunDistribution.point(b.runs)) for b in branches])
    half = mix_run_distributions([(b.p, v.half_run_distribution) for b, v in zip(branches, values)])
    return Evaluation(q, turn, half, values)


class HalfInningContinuation:
    """Absorbing joint-transition continuation under one common reference strategy.

    branch_provider(state) returns a complete, legally supported turn law.
    The exact run prefix is solved using run-emitting transition matrices;
    infinite run tails retain their probability and first moment. A bottom-half
    walk-off uses a finite score-augmented chain instead of treating it as an
    ordinary three-out half. The provider must supply legally credited runs.
    """

    def __init__(self, branch_provider: Callable, max_runs: int = 20, max_states: int = 4096):
        if (
            type(max_runs) is not int
            or max_runs < 1
            or type(max_states) is not int
            or max_states < 24
        ):
            raise ValueError("Invalid continuation resolution")
        self.branch_provider = branch_provider
        self.max_runs = max_runs
        self.max_states = max_states
        self._cache: dict = {}

    def distribution(self, state, *, censor_walkoffs: bool = True) -> RunDistribution:
        validate_state(state)
        own = State(
            state.inning,
            state.bottom,
            state.d,
            state.outs,
            state.bases,
            state.scheduled,
            state.auto,
            _first_home(state),
        )
        walkoff = censor_walkoffs and own.bottom and own.inning >= own.scheduled
        independent = all(
            getattr(self.branch_provider, name, False)
            for name in ("score_independent", "inning_independent", "side_independent")
        )
        # Canonicalization is allowed only for a provider that explicitly
        # declares invariance. The walk-off stopping deficit remains in the
        # cache key, even when the underlying branch law is score invariant.
        if independent:
            deficit = (-1 if own.home_bats_first else 1) * own.d
            key = ("common", own.outs, own.bases, walkoff, deficit if walkoff else None)
        else:
            key = (own, censor_walkoffs)
        if key in self._cache:
            return self._cache[key]
        # Non-walk-off run laws use one state per base/out combination. A
        # score-independent provider is part of that league-baseline contract.
        states = [own]
        lookup = {(own.outs, own.bases, own.d if walkoff else 0): 0}
        rows = []
        i = 0
        while i < len(states):
            if len(states) > self.max_states:
                raise ValueError("Continuation state space exceeds declared resource limit")
            current = states[i]
            branches = _complete_branches(self.branch_provider(current))
            row = []
            for b in branches:
                if walkoff:
                    b = resolve_walkoff_branch(current, b)
                validate_branch(current, b)
                d = current.d + (b.runs if batting_home(current) else -b.runs)
                last_margin = (-1 if current.home_bats_first else 1) * d
                ended = b.outs_after == 3 or (walkoff and last_margin > 0)
                destination = None
                if not ended:
                    k = (b.outs_after, b.bases_after, d if walkoff else 0)
                    if k not in lookup:
                        lookup[k] = len(states)
                        # Ignore score only in uncensored score-independent law.
                        states.append(
                            replace(
                                own,
                                outs=b.outs_after,
                                bases=b.bases_after,
                                d=d if walkoff else own.d,
                            )
                        )
                    destination = lookup[k]
                row.append((b.p, b.runs, destination))
            rows.append(row)
            i += 1
        n = len(states)
        max_emit = max(r for row in rows for _, r, _ in row)
        matrices = [np.zeros((n, n)) for _ in range(max_emit + 1)]
        absorption = np.zeros((max_emit + 1, n))
        reward = np.zeros(n)
        for i, row in enumerate(rows):
            for p, runs, destination in row:
                reward[i] += p * runs
                if destination is None:
                    absorption[runs, i] += p
                else:
                    matrices[runs][i, destination] += p
        q = sum(matrices)
        system = np.eye(n) - q
        try:
            absorb_total = np.linalg.solve(system, absorption.sum(axis=0))
            means = np.linalg.solve(system, reward)
            if not np.isfinite(absorb_total).all() or np.max(np.abs(absorb_total - 1)) > 1e-8:
                raise ValueError("Reference turn law does not absorb with probability one")
            if not np.isfinite(means).all() or means.min() < -1e-10:
                raise ValueError("Invalid expected remaining runs")
            zero_factor = lu_factor(np.eye(n) - matrices[0])
            coefficients = []
            for k in range(self.max_runs + 1):
                rhs = absorption[k].copy() if k <= max_emit else np.zeros(n)
                for runs in range(1, min(k, max_emit) + 1):
                    rhs += matrices[runs] @ coefficients[k - runs]
                value = lu_solve(zero_factor, rhs)
                if walkoff:
                    # An ordinary walk-off ends at the winning run; a final
                    # grand slam can add at most three runs beyond it.
                    limits = np.asarray(
                        [1 - (-1 if st.home_bats_first else 1) * st.d + 3 for st in states]
                    )
                    value[k > limits] = 0.0
                if not np.isfinite(value).all() or value.min() < -1e-10:
                    raise ValueError("Invalid run-emission solution")
                coefficients.append(value)
        except np.linalg.LinAlgError as exc:
            raise ValueError("Nonabsorbing or singular continuation law") from exc
        exact = tuple(float(values[0]) for values in coefficients)
        tail = float(1 - fsum(exact))
        moment = float(means[0] - fsum(k * p for k, p in enumerate(exact)))
        # Numerical solve error is distinguished from unrepresented tail mass.
        if tail < -1e-9 or moment < -1e-8:
            raise ValueError("Run distribution violates probability or moment accounting")
        if abs(tail) < 1e-12 and abs(moment) < 1e-10:
            tail, moment = 0.0, 0.0
            # Compensate bounded solve roundoff in a positive bucket, never in
            # a mathematically impossible far-tail bucket.
            corrected = list(exact)
            largest = int(np.argmax(corrected))
            corrected[largest] += 1 - fsum(exact)
            exact = tuple(corrected)
        if any(p < 0 for p in exact):
            raise ValueError("Negative numerical probability; increase solver precision")
        result = RunDistribution(exact, tail, self.max_runs + 1 if tail else None, moment)
        self._cache[key] = result
        return result

    def __call__(self, state):
        d = self.distribution(state)
        return d.probability(0), d.probability(1)


@dataclass(frozen=True)
class WinEstimate:
    probability: float
    lower: float
    upper: float
    unresolved_probability: float


def stationary_extra_value(home_win: float, tie: float, unresolved: float = 0.0) -> WinEstimate:
    """Tie-cycle solution with an explicit bound for unrepresented run tails."""
    home_win, tie, unresolved = map(_probability, (home_win, tie, unresolved))
    if home_win + tie + unresolved > 1 + MASS_TOLERANCE or tie >= 1:
        raise ValueError("Nonabsorbing or inconsistent extra-inning cycle")
    lower = home_win / (1 - tie)
    upper = (home_win + unresolved) / (1 - tie)
    if upper > 1 + MASS_TOLERANCE:
        raise ValueError("Inconsistent cycle uncertainty")
    return WinEstimate((lower + upper) / 2, lower, upper, upper - lower)


class LeagueWinContinuation:
    """Transparent stationary-reference run model with explicit terminal rules.

    Per-half branch supply is assumed score-independent. Future regulation
    halves start empty; extra halves use the declared runner rule. Exact run
    prefixes are convolved without renormalizing their unresolved tail. The
    return interval bounds its influence rather than making inning 12 terminal.
    """

    def __init__(self, half_model: HalfInningContinuation, max_uncertainty: float = 1e-6):
        if not isfinite(max_uncertainty) or max_uncertainty < 0:
            raise ValueError("Invalid approximation tolerance")
        self.half_model = half_model
        self.max_uncertainty = max_uncertainty
        self._cache = {}

    def estimate(self, state) -> WinEstimate:
        validate_state(state)
        s = State(
            state.inning,
            state.bottom,
            state.d,
            state.outs,
            state.bases,
            state.scheduled,
            state.auto,
            _first_home(state),
        )
        if s in self._cache:
            return self._cache[s]

        def half(bottom, bases, inning=1):
            return self.half_model.distribution(
                State(inning, bottom, 0, 0, bases, s.scheduled, s.auto, s.home_bats_first),
                censor_walkoffs=False,
            )

        extra_bases = 2 if s.auto else 0
        extra_top = np.asarray(half(False, extra_bases, s.scheduled + 1).probabilities)
        extra_bottom = np.asarray(half(True, extra_bases, s.scheduled + 1).probabilities)
        first_home = s.home_bats_first
        p_home, p_tie = 0.0, 0.0
        for top_runs, ptop in enumerate(extra_top):
            for bot_runs, pbot in enumerate(extra_bottom):
                difference = top_runs - bot_runs if first_home else bot_runs - top_runs
                p_home += ptop * pbot * (difference > 0)
                p_tie += ptop * pbot * (difference == 0)
        missing_extra = max(0.0, 1 - float(extra_top.sum() * extra_bottom.sum()))
        extra = stationary_extra_value(p_home, p_tie, missing_extra)
        current = np.asarray(self.half_model.distribution(s, censor_walkoffs=False).probabilities)
        home = current if batting_home(s) else np.array([1.0])
        away = current if not batting_home(s) else np.array([1.0])
        # Remaining chronological halves after the current half, to the end
        # of regulation, or just the bottom half of this extra inning.
        remaining = []
        if s.inning <= s.scheduled:
            if not s.bottom:
                remaining.append(True)
            for _ in range(s.inning + 1, s.scheduled + 1):
                remaining.extend((False, True))
        elif not s.bottom:
            remaining.append(True)
        for bottom in remaining:
            pmf = np.asarray(
                half(
                    bottom,
                    extra_bases if s.inning > s.scheduled else 0,
                    s.inning if s.inning > s.scheduled else 1,
                ).probabilities
            )
            if bottom != first_home:
                home = np.convolve(home, pmf)
            else:
                away = np.convolve(away, pmf)
        won, tied = 0.0, 0.0
        for hr, ph in enumerate(home):
            margins = s.d + hr - np.arange(len(away))
            won += ph * float(away[margins > 0].sum())
            tied += ph * float(away[margins == 0].sum())
        unresolved = max(0.0, 1 - float(home.sum() * away.sum()))
        lower = won + tied * extra.lower
        upper = won + tied * extra.upper + unresolved
        result = WinEstimate((lower + upper) / 2, lower, upper, upper - lower)
        self._cache[s] = result
        return result

    def __call__(self, state) -> float:
        estimate = self.estimate(state)
        if estimate.upper - estimate.lower > self.max_uncertainty:
            raise ValueError("Run-tail uncertainty exceeds declared win-value tolerance")
        return _probability(estimate.probability)
