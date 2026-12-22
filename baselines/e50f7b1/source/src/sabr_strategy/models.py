"""Time-separated natural-outcome, joint-transition and win models.

Only pre-decision fields enter predictors. Transition targets remain complete
joint destinations. Model selection uses development validation, never the
final confirmation period; all fitted stages accept common game multiplicities.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import copy
from dataclasses import dataclass
from math import fsum
import json
from typing import Mapping

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.optimize import minimize
from scipy.special import expit, gammaln, digamma
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss, brier_score_loss
from threadpoolctl import threadpool_limits

from .engine import Branch, State, advance, validate_branch, validate_state, resolve_walkoff_branch

STATE_COLUMNS = ("inning", "bottom", "score_diff", "outs", "bases", "scheduled", "automatic_runner", "home_bats_first")
MODEL_INPUT_COLUMNS = (*STATE_COLUMNS, "game_id", "turn_id", "game_date", "completion_date", "home_win", "batter_id", "pitcher_id", "bats", "throws", "primary_outcome", "contact_type", "runs", "last_play_runs", "intervening_runs", "prior_components_json", "outs_after", "bases_after", "completes_pa", "third_out_force", "batter_out_before_first", "ends_game", "termination_type", "accepted", "eligible_start", "hoa_estimation_eligible")
PREDECISION_FIELDS = frozenset((*STATE_COLUMNS, "game_date", "game_id", "turn_id", "batter_id", "pitcher_id", "bats", "throws", "site", "pitcher_quality"))
WE_FEATURES = ("score_diff", "score_per_time", "signed_log_score", "bottom", "batting_home", "outs", "batting_outs", "first", "second", "third", "batting_first", "batting_second", "batting_third", "regulation_halves_remaining", "extra_depth", "scheduled", "automatic_runner", "home_bats_first", "modern_rules")
PRIMARY_OUTCOMES = frozenset(("out", "strikeout", "single", "walk", "double", "home_run", "grounded_into_double_play", "hit_by_pitch", "sac_fly", "reached_on_error", "fielders_choice", "triple", "intentional_walk", "other_double_play", "sac_bunt", "non_pa", "interference", "strikeout_safe", "triple_play"))
CONTACT_TYPES = frozenset(("unknown", "ground_ball", "fly_ball", "line_drive", "popup", "bunt_ground", "bunt_popup", "bunt_line"))
NONCONTACT = frozenset(("strikeout", "walk", "intentional_walk", "hit_by_pitch", "interference", "strikeout_safe", "non_pa"))


def accepted_turns(frame: pd.DataFrame) -> pd.DataFrame:
    """Select explicitly accepted decision starts; never inspect later results for eligibility."""
    mask = pd.Series(True, index=frame.index)
    for flag in ("accepted", "eligible_start"):
        if flag in frame:
            if frame[flag].isna().any():
                raise ValueError(f"Missing eligibility field {flag}")
            mask &= frame[flag].astype(bool)
    return frame.loc[mask]


def _require(frame, columns):
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required fields: {sorted(missing)}")
    if frame[list(columns)].isna().any().any():
        raise ValueError(f"Nulls in required fields: {list(columns)}")


def _weights(frame, game_weights=None):
    if game_weights is None:
        return np.ones(len(frame), dtype=float)
    values = frame.game_id.astype(str).map(game_weights)
    if values.isna().any() or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Game resampling weights must cover every row and be finite nonnegative")
    return values.to_numpy(float)


def available_dates(frame):
    """Date a complete game's labels/history became available."""
    dates = pd.to_datetime(frame.game_date)
    if "completion_date" in frame:
        completion = pd.to_datetime(frame.completion_date)
        dates = pd.concat([dates, completion], axis=1).max(axis=1)
    return dates


def state_from_row(row) -> State:
    return State(int(row["inning"]), bool(row["bottom"]), int(row["score_diff"]), int(row["outs"]),
                 int(row["bases"]), int(row["scheduled"]), bool(row["automatic_runner"]), bool(row["home_bats_first"]))


def branch_from_row(row, probability=1.0) -> Branch:
    return Branch(float(probability), int(row["runs"]), int(row["outs_after"]), int(row["bases_after"]),
                  bool(row["completes_pa"]), str(row["primary_outcome"]), str(row.get("contact_type", "unknown")),
                  bool(row.get("third_out_force", False)), bool(row.get("batter_out_before_first", False)),
                  int(row["last_play_runs"]) if "last_play_runs" in row else None)


def predecision_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """An explicit allowlist; future outcomes may be present but cannot affect these fields."""
    _require(frame, STATE_COLUMNS)
    result = frame[[c for c in frame if c in PREDECISION_FIELDS]].copy()
    for c in ("inning", "outs", "bases", "scheduled", "score_diff"):
        values = pd.to_numeric(result[c], errors="raise")
        if not np.isfinite(values).all() or not (values == np.floor(values)).all():
            raise ValueError(f"Invalid integer state field {c}")
        result[c] = values.astype(np.int64)
    for c in ("bottom", "automatic_runner", "home_bats_first"):
        if not result[c].isin([True, False, 0, 1]).all():
            raise ValueError(f"Invalid Boolean state field {c}")
        result[c] = result[c].astype(bool)
    if ((result.inning < 1) | (result.scheduled < 1) | ~result.outs.between(0, 3) | ~result.bases.between(0, 7)).any():
        raise ValueError("State fields outside the legal domain")
    return result


def we_features(frame: pd.DataFrame) -> np.ndarray:
    f = predecision_frame(frame)
    if (f.outs >= 3).any():
        raise ValueError("Resolve half-ending states before feature construction")
    d = f.score_diff.to_numpy(float)
    bottom = f.bottom.to_numpy(float)
    batting = np.where(f.bottom != f.home_bats_first, 1.0, -1.0)
    outs = f.outs.to_numpy(float)
    bases = f.bases.to_numpy(int)
    remaining = np.maximum(0, 2 * (f.scheduled - f.inning).to_numpy(float) + 2 - bottom)
    one, two, three = ((bases & bit) > 0 for bit in (1, 2, 4))
    year = pd.to_datetime(f.game_date).dt.year.to_numpy() if "game_date" in f else np.full(len(f), 2025)
    return np.column_stack((d, d / np.sqrt(remaining + 1), np.sign(d) * np.log1p(np.abs(d)),
                            bottom, (batting + 1) / 2, outs, batting * outs, one, two, three,
                            batting * one, batting * two, batting * three, remaining,
                            np.log1p(np.maximum(0, (f.inning - f.scheduled).to_numpy(float))),
                            f.scheduled.to_numpy(float), f.automatic_runner.to_numpy(float),
                            f.home_bats_first.to_numpy(float), (year >= 2020).astype(float)))


def outcome_keys(frame: pd.DataFrame) -> pd.Series:
    _require(frame, ("primary_outcome", "contact_type"))
    primary, contact = frame.primary_outcome.astype(str), frame.contact_type.astype(str)
    unknown = set(primary.unique()) - PRIMARY_OUTCOMES
    contacts = set(contact.unique()) - CONTACT_TYPES
    if unknown or contacts:
        raise ValueError(f"Unrecognized detailed outcome/contact types: {sorted(unknown)}, {sorted(contacts)}")
    contact = contact.where(~primary.isin(NONCONTACT), "unknown")
    return primary + "|" + contact


def fit_count_prior(counts: np.ndarray, maxiter: int = 1000, *, allow_empty_categories=False) -> dict:
    """Dirichlet–multinomial count marginal likelihood, with analytic gradient."""
    counts = np.asarray(counts, dtype=float)
    if counts.ndim != 2 or min(counts.shape) < 2 or not np.isfinite(counts).all() or (counts < 0).any():
        raise ValueError("Expected a finite, nonnegative hitter-by-outcome count matrix")
    if (counts.sum(axis=1) <= 0).any() or (not allow_empty_categories and (counts.sum(axis=0) <= 0).any()):
        raise ValueError("Every fitted hitter and target category needs observed support")
    if np.count_nonzero(counts.sum(axis=0)) < 2:
        raise ValueError("At least two weighted outcome categories need observed support")
    total = counts.sum(axis=1)
    initial = counts.sum(axis=0) / counts.sum() * 50 + .1
    def objective(log_alpha):
        a = np.exp(log_alpha)
        A = a.sum()
        ll = (gammaln(A) - gammaln(A + total)).sum()
        ll += (gammaln(counts + a) - gammaln(a)).sum()
        derivative = (digamma(A) - digamma(A + total)).sum()
        derivative = derivative + (digamma(counts + a) - digamma(a)).sum(axis=0)
        return -float(ll), -a * derivative
    fit = minimize(objective, np.log(initial), method="L-BFGS-B", jac=True,
                   bounds=[(np.log(1e-6), np.log(1e6))] * counts.shape[1],
                   options={"maxiter": maxiter, "ftol": 1e-10, "gtol": 1e-6})
    if not fit.success or not np.isfinite(fit.x).all():
        raise ValueError(f"Count prior optimization failed: {fit.message}")
    alpha = np.exp(fit.x)
    return {"alpha": alpha, "strength": float(alpha.sum()), "objective": float(fit.fun),
            "iterations": int(fit.nit), "empty_weighted_categories": int((counts.sum(axis=0) == 0).sum()),
            "empty_category_handling": "Count likelihood with alpha lower bound 1e-6; no added observations", "boundary_parameters": int(((alpha < 1.01e-6) | (alpha > .99e6)).sum())}


class PitcherHistory:
    """Opponent-quality history available strictly before a date, frozen at prediction cutoff."""
    def __init__(self, prior_strength=200.0):
        self.prior_strength = prior_strength
        self.prior = np.array([.225, .085, .032])
        self.counts = {}
        self.cutoff = None

    @staticmethod
    def _event_matrix(frame):
        p = frame.primary_outcome.astype(str)
        return np.column_stack((p.isin(["strikeout", "strikeout_safe"]),
                                p.isin(["walk", "intentional_walk"]), p.eq("home_run"))).astype(float)

    def fit_transform(self, frame, game_weights=None):
        _require(frame, ("game_date", "pitcher_id", "primary_outcome", "game_id"))
        w = _weights(frame, game_weights)
        m = self._event_matrix(frame) * w[:, None]
        dates = available_dates(frame).dt.normalize()
        daily = pd.DataFrame(m, columns=["k", "bb", "hr"], index=frame.index)
        daily["n"] = w
        daily["date"] = dates.to_numpy()
        daily["pitcher"] = frame.pitcher_id.astype(str).to_numpy()
        aggregated = daily.groupby(["pitcher", "date"], sort=True)[["n", "k", "bb", "hr"]].sum()
        cumulative = aggregated.groupby(level=0).cumsum().reset_index()
        # A suspended game's final labels become available on completion,
        # while its original turn-start date remains the conservative query
        # cutoff. Completion-day history must not leak into earlier turns.
        query = pd.DataFrame({"pitcher": frame.pitcher_id.astype(str).to_numpy(),
                              "date": pd.to_datetime(frame.game_date).dt.normalize().to_numpy(),
                              "position": np.arange(len(frame))})
        joined = pd.merge_asof(query.sort_values("date"), cumulative.sort_values("date"),
                               on="date", by="pitcher", direction="backward", allow_exact_matches=False)
        history = joined.sort_values("position")[["n", "k", "bb", "hr"]].fillna(0).to_numpy(float)
        rates = (history[:, 1:] + self.prior_strength * self.prior) / (history[:, :1] + self.prior_strength)
        totals = aggregated.groupby(level=0).sum()
        self.counts = {str(i): tuple(float(x) for x in row) for i, row in totals.iterrows()}
        self.cutoff = available_dates(frame).max().isoformat()
        return rates[:, 0] - rates[:, 1] - 2 * rates[:, 2]

    def transform(self, frame):
        _require(frame, ("pitcher_id",))
        history = np.asarray([self.counts.get(str(p), (0., 0., 0., 0.)) for p in frame.pitcher_id], dtype=float)
        rates = (history[:, 1:] + self.prior_strength * self.prior) / (history[:, :1] + self.prior_strength)
        return rates[:, 0] - rates[:, 1] - 2 * rates[:, 2]


def _legal_target(primary: str, outs: int, bases: int, row=None) -> bool:
    if primary == "grounded_into_double_play":
        return outs < 2 and bool(bases & 1)
    if primary == "other_double_play":
        return outs < 2 and bases != 0
    if primary == "triple_play":
        return outs == 0 and bases.bit_count() >= 2
    if primary in ("sac_fly", "sac_bunt"):
        return outs < 2 and bases != 0
    if primary == "fielders_choice":
        return bases != 0
    if primary == "strikeout_safe":
        # Initial occupancy precedes the entire turn. A steal can vacate
        # first before an uncaught third strike; joint destinations retain
        # the observed legal continuation, including intervening events.
        return True
    if primary == "non_pa":
        if bases.bit_count() >= 3 - outs:
            return True
        if row is not None:
            last_margin = (-1 if bool(row["home_bats_first"]) else 1) * int(row["score_diff"])
            return bool(row["bottom"]) and int(row["inning"]) >= int(row["scheduled"]) and last_margin + bases.bit_count() > 0
        return False
    return True


class ConditionalHOAModel:
    """Count-based league/player partial pooling conditioned on pre-turn matchup.

    Context cells use separate observed batter and pitcher hand, opponent
    history quality, outs and bases. Switch-hitter B is resolved against pitcher
    hand; unknown hand remains U. Context pooling strength is selected before
    the confirmation period. Observed contact is a TARGET, never a feature.
    """
    def __init__(self, pooling_strength=100.0, contextual=True, history_years=3):
        if pooling_strength <= 0 or history_years < 1:
            raise ValueError("Invalid partial-pooling configuration")
        self.pooling_strength = float(pooling_strength)
        self.contextual = bool(contextual)
        self.history_years = int(history_years)
        self.pitcher_history = PitcherHistory()

    def _contexts(self, frame, qualities):
        throws = frame.throws.astype(str).str.upper().where(frame.throws.astype(str).str.upper().isin(["L", "R"]), "U")
        bats = frame.bats.astype(str).str.upper()
        bats = bats.where(bats.ne("B"), throws.map({"R": "L", "L": "R"}).fillna("U"))
        bats = bats.where(bats.isin(["L", "R"]), "U")
        bins = np.digitize(qualities, [0, .05, .10, .15])
        if self.contextual:
            return list(zip(bats, throws, bins.tolist(), frame.outs.astype(int), frame.bases.astype(int)))
        return list(zip(bats, throws))

    def fit(self, frame: pd.DataFrame, game_weights=None):
        frame = accepted_turns(frame)
        if "hoa_estimation_eligible" in frame:
            if frame.hoa_estimation_eligible.isna().any():
                raise ValueError("Missing hitter-response estimation eligibility")
            frame = frame.loc[frame.hoa_estimation_eligible.astype(bool)]
        _require(frame, ("game_date", "game_id", "batter_id", "pitcher_id", "bats", "throws", "outs", "bases", "primary_outcome", "contact_type"))
        latest = available_dates(frame).max()
        frame = frame.loc[pd.to_datetime(frame.game_date).dt.year >= latest.year - self.history_years + 1].copy()
        if frame.empty:
            raise ValueError("Empty natural-outcome training population")
        keys = outcome_keys(frame)
        self.outcomes = tuple(sorted(keys.unique()))
        self.outcome_index = {k: i for i, k in enumerate(self.outcomes)}
        self.primary = tuple(k.split("|", 1)[0] for k in self.outcomes)
        w = _weights(frame, game_weights)
        weighted = pd.DataFrame({"hitter": frame.batter_id.astype(str), "outcome": keys, "weight": w})
        counts = weighted.pivot_table(index="hitter", columns="outcome", values="weight", aggfunc="sum", fill_value=0).reindex(columns=self.outcomes, fill_value=0)
        counts = counts.loc[counts.sum(axis=1) > 0]
        self.prior_fit = fit_count_prior(counts.to_numpy(float), allow_empty_categories=True)
        self.alpha = self.prior_fit["alpha"]
        self.global_probability = self.alpha / self.alpha.sum()
        self.hitter_counts = {str(h): row.to_numpy(float) for h, row in counts.iterrows()}
        qualities = self.pitcher_history.fit_transform(frame, game_weights)
        contexts = self._contexts(frame, qualities)
        # Sufficient-statistic tables avoid a Python update for every turn.
        context_codes, unique_contexts = pd.factorize(pd.Series(contexts, index=frame.index), sort=False)
        hitter_codes, unique_hitters = pd.factorize(frame.batter_id.astype(str), sort=False)
        target_codes = keys.map(self.outcome_index).to_numpy(int)
        n_outcomes = len(self.outcomes)
        context_table = np.bincount(context_codes * n_outcomes + target_codes, weights=w,
            minlength=len(unique_contexts) * n_outcomes).reshape(-1, n_outcomes)
        pair_codes, unique_pairs = pd.factorize(pd.MultiIndex.from_arrays([hitter_codes, context_codes]), sort=False)
        personal_table = np.bincount(pair_codes * n_outcomes + target_codes, weights=w,
            minlength=len(unique_pairs) * n_outcomes).reshape(-1, n_outcomes)
        self.context_counts = {tuple(context): context_table[i] for i, context in enumerate(unique_contexts)}
        self.player_context_counts = {(str(unique_hitters[h]), tuple(unique_contexts[c])): personal_table[i]
                                      for i, (h, c) in enumerate(unique_pairs)}
        self.cutoff = latest.isoformat()
        self.n_training = len(frame)
        self.training_games = frozenset(frame.game_id.astype(str).unique())
        return self

    def predict_proba(self, frame: pd.DataFrame) -> pd.DataFrame:
        _require(frame, ("batter_id", "pitcher_id", "bats", "throws", "outs", "bases"))
        qualities = frame.pitcher_quality.to_numpy(float) if "pitcher_quality" in frame else self.pitcher_history.transform(frame)
        if not np.isfinite(qualities).all():
            raise ValueError("Opponent quality is not finite")
        contexts = self._contexts(frame, qualities)
        result = np.zeros((len(frame), len(self.outcomes)))
        rows = frame[[c for c in frame if c in PREDECISION_FIELDS]].to_dict("records")
        for i, (hitter, context, row) in enumerate(zip(frame.batter_id.astype(str), contexts, rows)):
            context_n = self.context_counts.get(context, np.zeros(len(self.outcomes)))
            pooled = (context_n + self.alpha) / (context_n.sum() + self.alpha.sum())
            player_all = self.hitter_counts.get(hitter, np.zeros(len(self.outcomes)))
            player_base = (player_all + self.alpha) / (player_all.sum() + self.alpha.sum())
            # Context relative odds tilt the player baseline, then observed
            # same-player/matchup counts are shrunk toward that common law.
            tilted = player_base * pooled / self.global_probability
            tilted /= tilted.sum()
            personal = self.player_context_counts.get((hitter, context), np.zeros(len(self.outcomes)))
            p = (personal + self.pooling_strength * tilted) / (personal.sum() + self.pooling_strength)
            legal = np.asarray([_legal_target(o, int(row["outs"]), int(row["bases"]), row) for o in self.primary])
            p = p * legal
            if p.sum() <= 0 or not np.isfinite(p).all() or (p < 0).any():
                raise ValueError("No supported legal natural-outcome distribution")
            result[i] = p / p.sum()
        return pd.DataFrame(result, columns=self.outcomes, index=frame.index)

    def predict_frames(self, frame):
        probabilities = self.predict_proba(frame)
        identifiers = [c for c in ("game_id", "turn_id", "game_date", "batter_id", "pitcher_id") if c in frame]
        result = frame[identifiers].copy()
        for c in probabilities:
            result["p_" + c] = probabilities[c]
        result["training_cutoff"] = self.cutoff
        return result


class UnsupportedTransition(ValueError):
    pass


def _routine(state: State, primary: str) -> Branch | None:
    if primary == "strikeout":
        out = state.outs + 1
        return Branch(1., 0, out, state.bases if out < 3 else 0, outcome=primary, contact_type="unknown")
    if primary == "home_run":
        return Branch(1., state.bases.bit_count() + 1, state.outs, 0, outcome=primary, contact_type="fly_ball")
    if primary in ("walk", "intentional_walk", "hit_by_pitch", "interference"):
        first, second, third = (bool(state.bases & b) for b in (1, 2, 4))
        runs = int(first and second and third)
        bases = 1 + 2 * int(first or second) + 4 * int(third or (first and second))
        return Branch(1., runs, state.outs, bases, outcome=primary, contact_type="unknown")
    return None


class JointTransitionModel:
    """Empirical complete branch laws, partially pooled over matching legal plays.

    A state/outcome/contact cell shrinks toward the same starting state and
    primary outcome pooled across contact types. Routine rule transitions are
    the only allowed fallback without observed destinations. Exceptional cells
    with no supported law raise UnsupportedTransition rather than becoming outs.
    """
    def __init__(self, prior_strength=20.0):
        if prior_strength <= 0:
            raise ValueError("Invalid joint-transition prior strength")
        self.prior_strength = float(prior_strength)

    def fit(self, frame: pd.DataFrame, game_weights=None):
        return PreparedJointTransitionData(frame).refit(game_weights, prior_strength=self.prior_strength)

    def conditional_branches(self, state: State, outcome_key: str, *, with_support=False):
        validate_state(state)
        if "|" not in outcome_key:
            outcome_key += "|unknown"
        primary, contact = outcome_key.split("|", 1)
        if primary not in PRIMARY_OUTCOMES or contact not in CONTACT_TYPES:
            raise UnsupportedTransition(f"Unknown result class {outcome_key}")
        if not _legal_target(primary, state.outs, state.bases, {"bottom": state.bottom, "inning": state.inning,
                             "scheduled": state.scheduled, "score_diff": state.d, "home_bats_first": state.home_bats_first}):
            raise UnsupportedTransition(f"Structurally unavailable result {outcome_key}")
        cell = (state.outs, state.bases, outcome_key)
        observed_raw = self.exact.get(cell, Counter())
        parent_raw = self.pooled.get((state.outs, state.bases, primary), Counter())
        def construct(signature, probability):
            runs, outs, bases, completes, force, first, last_runs, prefix_json = signature
            prefixes = tuple(tuple(row) for row in json.loads(prefix_json))
            b = Branch(probability, runs, outs, bases, completes, primary, contact, force, first, last_runs, prefixes)
            b = resolve_walkoff_branch(state, b)
            validate_branch(state, b)
            return b
        def compatible(counter):
            legal = Counter()
            excluded = 0.
            for sig, count in counter.items():
                try:
                    construct(sig, 1.)
                except ValueError:
                    # A censored walk-off destination can be legal in its
                    # original score context but cannot identify an ordinary
                    # live continuation. Condition the prior on the declared
                    # legal support and expose the excluded evidence weight.
                    excluded += count
                else:
                    legal[sig] = count
            return legal, excluded
        observed, excluded_exact = compatible(observed_raw)
        parent, excluded_parent = compatible(parent_raw)
        support = {"n_exact": float(sum(observed.values())), "n_parent": float(sum(parent.values())),
                   "excluded_incompatible_exact": float(excluded_exact),
                   "excluded_incompatible_parent": float(excluded_parent),
                   "n_games_exact": self.games.get(cell, 0), "prior_source": "same_state_primary_outcome_legal_support"}
        if not parent:
            catalog = getattr(self, "support_catalog", {}).get((state.outs, state.bases, primary), ())
            fixed_support, _ = compatible(Counter({signature: 1.0 for signature in catalog}))
            if fixed_support:
                support["prior_source"] = "fixed_uniform_prior_on_development_observed_legal_destinations"
                support["fixed_support_destinations"] = len(fixed_support)
                total = sum(fixed_support.values())
                result = tuple(construct(signature,count/total) for signature,count in sorted(fixed_support.items()))
                return (result,support) if with_support else result
            deterministic = _routine(state, primary)
            if deterministic is None:
                raise UnsupportedTransition(f"No destination support for state {(state.outs, state.bases)} and {outcome_key}")
            support["prior_source"] = "routine_scoring_rule"
            result = (deterministic,)
        else:
            total_parent = float(sum(parent.values()))
            mass = Counter(observed)
            for signature, count in parent.items():
                mass[signature] += self.prior_strength * count / total_parent
            total = float(sum(mass.values()))
            result = []
            for signature, count in sorted(mass.items()):
                result.append(construct(signature, count / total))
            result = tuple(result)
        if abs(fsum(b.p for b in result) - 1) > 1e-10:
            raise ValueError("Joint conditional law is incomplete")
        return (result, support) if with_support else result

    def predict_branches(self, state: State, outcome_probabilities: Mapping[str, float], *, with_support=False):
        if not outcome_probabilities or abs(fsum(float(p) for p in outcome_probabilities.values()) - 1) > 1e-10:
            raise ValueError("Complete natural-outcome simplex is required")
        branches, support = [], {}
        for key, p in outcome_probabilities.items():
            if not np.isfinite(p) or p < 0 or p > 1:
                raise ValueError("Invalid natural-outcome probability")
            if p == 0:
                continue
            conditional, metadata = self.conditional_branches(state, key, with_support=True)
            support[key] = metadata
            for b in conditional:
                branches.append(Branch(float(p) * b.p, b.runs, b.outs_after, b.bases_after, b.completes_pa,
                                       b.outcome, b.contact_type, b.third_out_force, b.batter_out_before_first, b.last_play_runs, b.prior_components))
        if abs(fsum(b.p for b in branches) - 1) > 1e-10:
            raise ValueError("Incomplete joint destination probability")
        return (tuple(branches), support) if with_support else tuple(branches)

    def league_provider(self, *, exclude_walkoff_censoring=True):
        """Score-independent supported branch law for the common continuation.

        Frequencies include detailed outcome and destination jointly. Rule
        context for uncensored run continuation is regulation, without a
        walk-off stopping rule. A missing source state is an explicit error.
        """
        by_state = self.continuation_counts
        def provider(state):
            counts = by_state.get((state.outs, state.bases))
            if not counts:
                raise UnsupportedTransition(f"No common continuation support at {state.outs},{state.bases}")
            total = float(sum(counts.values()))
            result = []
            for (primary, contact, sig), count in counts.items():
                runs, outs, bases, completes, force, first, last_runs, prefix_json = sig
                if not completes:
                    # Only end-of-half/game non-PA turns enter accepted data.
                    # A walk-off-only unfinished turn needs score-dependent
                    # support and cannot be replayed in an ordinary half.
                    if outs < 3:
                        raise UnsupportedTransition("Uncensored continuation contains a non-PA walk-off turn")
                b = Branch(count / total, runs, outs, bases, completes, primary, contact, force, first, last_runs, tuple(tuple(row) for row in json.loads(prefix_json)))
                result.append(b)
            return tuple(result)
        provider.score_independent = True
        provider.inning_independent = True
        provider.side_independent = True
        return provider


def transition_turns(frame):
    """Observed weather/called-game endings are not a transportable play law."""
    frame = accepted_turns(frame)
    if "termination_type" in frame:
        frame = frame.loc[~frame.termination_type.eq("called_game")]
    return frame


class PreparedJointTransitionData:
    """Validated branch sufficient statistics reusable across game resamples.

    Source legality and complete-half membership are evaluated once. A refit
    recomputes all weighted branch counts and exact-cell game support, while
    retaining the declared target vocabulary and source observation window.
    """
    def __init__(self, frame):
        frame = transition_turns(frame)
        _require(frame, (*STATE_COLUMNS, "primary_outcome", "contact_type", "runs", "outs_after", "bases_after", "completes_pa", "game_id", "game_date"))
        if frame.empty:
            raise ValueError("Empty joint-transition training set")
        self.game_codes, games = pd.factorize(frame.game_id.astype(str), sort=False)
        self.games = tuple(str(g) for g in games)
        self.cutoff = available_dates(frame).max().isoformat()
        self.n_training = len(frame)
        validation_columns = list(dict.fromkeys((*STATE_COLUMNS, "runs", "last_play_runs", "outs_after", "bases_after", "completes_pa", "primary_outcome", "contact_type", "third_out_force", "batter_out_before_first")))
        validation_columns = [c for c in validation_columns if c in frame]
        for values in frame[validation_columns].drop_duplicates().itertuples(index=False, name=None):
            row = dict(zip(validation_columns, values))
            validate_branch(state_from_row(row), branch_from_row(row))
        keys = outcome_keys(frame)
        table = pd.DataFrame({"outs": frame.outs.to_numpy(), "bases": frame.bases.to_numpy(),
                              "key": keys.to_numpy(), "runs": frame.runs.to_numpy(),
                              "outs_after": frame.outs_after.to_numpy(), "bases_after": frame.bases_after.to_numpy(),
                              "completes_pa": frame.completes_pa.to_numpy(bool),
                              "force": frame.third_out_force.to_numpy(bool) if "third_out_force" in frame else False,
                              "first": frame.batter_out_before_first.to_numpy(bool) if "batter_out_before_first" in frame else False,
                              "last_runs": frame.last_play_runs.to_numpy() if "last_play_runs" in frame else frame.runs.to_numpy(),
                              "prefix": frame.prior_components_json.to_numpy() if "prior_components_json" in frame else "[]"})
        self.codes, signatures = pd.factorize(pd.MultiIndex.from_frame(table), sort=False)
        self.signatures = tuple(signatures)
        half_codes, half_keys = pd.factorize(pd.MultiIndex.from_frame(frame[["game_id", "inning", "bottom"]]), sort=False)
        third = np.bincount(half_codes, weights=frame.outs_after.eq(3).to_numpy(float), minlength=len(half_keys)) > 0
        ended = frame.ends_game.to_numpy(bool) if "ends_game" in frame else np.zeros(len(frame), bool)
        censored = np.bincount(half_codes, weights=(ended & frame.outs_after.lt(3).to_numpy()).astype(float), minlength=len(half_keys)) > 0
        self.continuation_mask = (third & ~censored)[half_codes]
        game_index = {g: i for i, g in enumerate(self.games)}
        self.complete_half_games = np.asarray([game_index[str(g)] for g, _, _ in half_keys[third & ~censored]], int)
        self.censored_half_games = np.asarray([game_index[str(g)] for g, _, _ in half_keys[censored]], int)
        cells = list(dict.fromkeys((int(o), int(b), str(k)) for o, b, k, *_ in self.signatures))
        self.cells = tuple(cells)
        cell_index = {c: i for i, c in enumerate(cells)}
        signature_cells = np.asarray([cell_index[(int(o), int(b), str(k))] for o, b, k, *_ in self.signatures])
        row_cells = signature_cells[self.codes]
        self.cell_game_presence = csr_matrix((np.ones(len(frame)), (row_cells, self.game_codes)), shape=(len(cells), len(self.games)))
        self.cell_game_presence.sum_duplicates()
        self.cell_game_presence.data[:] = 1

    def _game_weights(self, game_weights):
        if game_weights is None:
            return np.ones(len(self.games))
        w = np.asarray([game_weights.get(g, np.nan) for g in self.games], float)
        if not np.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
            raise ValueError("Every prepared training game needs a finite nonnegative resampling weight")
        return w

    def refit(self, game_weights=None, *, prior_strength=20.):
        game_w = self._game_weights(game_weights)
        row_w = game_w[self.game_codes]
        total = np.bincount(self.codes, weights=row_w, minlength=len(self.signatures))
        continuation_total = np.bincount(self.codes[self.continuation_mask], weights=row_w[self.continuation_mask], minlength=len(self.signatures))
        exact, pooled, continuation = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
        for values, weight, continuation_weight in zip(self.signatures, total, continuation_total):
            outs, bases, key, runs, after_outs, after_bases, completes, force, first, last_runs, prefix = values
            outs, bases, key = int(outs), int(bases), str(key)
            signature = (int(runs), int(after_outs), int(after_bases), bool(completes), bool(force), bool(first), int(last_runs), str(prefix))
            primary, contact = key.split("|", 1)
            if weight:
                exact[(outs, bases, key)][signature] += float(weight)
                pooled[(outs, bases, primary)][signature] += float(weight)
            if continuation_weight:
                continuation[(outs, bases)][(primary, contact, signature)] += float(continuation_weight)
        result = JointTransitionModel(prior_strength)
        result.exact, result.pooled, result.continuation_counts = dict(exact), dict(pooled), dict(continuation)
        catalog = defaultdict(set)
        for values in self.signatures:
            outs,bases,key,runs,after_outs,after_bases,completes,force,first,last_runs,prefix = values
            primary=str(key).split("|",1)[0]
            catalog[(int(outs),int(bases),primary)].add((int(runs),int(after_outs),int(after_bases),bool(completes),bool(force),bool(first),int(last_runs),str(prefix)))
        result.support_catalog={key:tuple(sorted(value)) for key,value in catalog.items()}
        support = np.asarray(self.cell_game_presence @ (game_w > 0).astype(float)).ravel()
        result.games = {key: int(n) for key, n in zip(self.cells, support)}
        result.continuation_excluded_censored_halves = float(game_w[self.censored_half_games].sum())
        result.continuation_complete_halves = float(game_w[self.complete_half_games].sum())
        result.cutoff, result.n_training = self.cutoff, self.n_training
        result.weighted_training_turns = float(row_w.sum())
        return result


class MonotoneWinModel:
    """Smooth constrained logistic or monotone tree predictor of home victory."""
    def __init__(self, family="logistic", l2=1.0, max_iter=180, n_threads=2):
        if family not in ("logistic", "tree") or l2 < 0:
            raise ValueError("Invalid win-model configuration")
        self.family, self.l2, self.max_iter, self.n_threads = family, float(l2), int(max_iter), int(n_threads)

    def fit(self, frame, game_weights=None):
        frame = accepted_turns(frame)
        _require(frame, (*STATE_COLUMNS, "game_id", "game_date", "home_win"))
        if not frame.home_win.isin([0, 1]).all() or frame.empty:
            raise ValueError("Binary home-win targets are required")
        X = we_features(frame)
        y = frame.home_win.to_numpy(float)
        w = _weights(frame, game_weights)
        if w.sum() <= 0 or np.unique(y[w > 0]).size != 2:
            raise ValueError("Both terminal winners need training support")
        support = {"innings": [int(frame.inning.min()), int(frame.inning.max())],
                   "score_diff": [int(frame.score_diff.min()), int(frame.score_diff.max())],
                   "n_games": int(frame.game_id.nunique()), "n_states": int(len(frame))}
        return self._fit_arrays(X, y, w, available_dates(frame).max().isoformat(),
                                frozenset(frame.game_id.astype(str).unique()), support)

    def _fit_arrays(self, X, y, w, cutoff, training_games, support):
        if w.sum() <= 0 or np.unique(y[w > 0]).size != 2:
            raise ValueError("Both terminal winners need training support")
        self.feature_mean = np.average(X, axis=0, weights=w)
        self.feature_scale = np.sqrt(np.average((X - self.feature_mean) ** 2, axis=0, weights=w))
        self.feature_scale[self.feature_scale < 1e-10] = 1
        X = (X - self.feature_mean) / self.feature_scale
        with threadpool_limits(limits=self.n_threads):
            if self.family == "tree":
                self.model = HistGradientBoostingClassifier(learning_rate=.06, max_iter=self.max_iter,
                    max_leaf_nodes=15, min_samples_leaf=500, l2_regularization=self.l2,
                    monotonic_cst=[1, 1, 1] + [0] * (X.shape[1] - 3),
                    early_stopping=False, random_state=42)
                self.model.fit(X, y.astype(int), sample_weight=w)
                self.fit_details = {"iterations": int(self.model.n_iter_), "early_stopping": False, "random_state": 42,
                                    "learning_rate": .06, "max_leaf_nodes": 15, "min_samples_leaf": 500}
            else:
                weights = w / w.sum()
                penalty = self.l2 / w.sum()
                def objective(theta):
                    z = X @ theta[1:] + theta[0]
                    loss = np.dot(weights, np.logaddexp(0, z) - y * z) + .5 * penalty * np.dot(theta[1:], theta[1:])
                    residual = weights * (expit(z) - y)
                    gradient = np.r_[residual.sum(), X.T @ residual + penalty * theta[1:]]
                    return float(loss), gradient
                fitted = minimize(objective, np.zeros(X.shape[1] + 1), jac=True, method="L-BFGS-B",
                                  bounds=[(None, None)] + [(0, None)] * 3 + [(None, None)] * (X.shape[1] - 3),
                                  options={"maxiter": max(300, self.max_iter), "ftol": 1e-10, "gtol": 1e-6})
                if not fitted.success or not np.isfinite(fitted.x).all():
                    raise ValueError(f"Win model failed to converge: {fitted.message}")
                self.coefficients = fitted.x
                self.fit_details = {"iterations": int(fitted.nit), "objective": float(fitted.fun), "score_coefficients": fitted.x[1:4].tolist()}
        self.cutoff = cutoff
        self.training_support = dict(support)
        self.training_support["weighted_states"] = float(w.sum())
        self.training_games = training_games
        return self

    def predict_home(self, frame):
        f = predecision_frame(frame)
        f = f.copy()
        terminal = np.full(len(f), np.nan)
        # Resolve legal terminal states without asking a fitted predictor.
        last = f.inning.to_numpy() >= f.scheduled.to_numpy()
        bottom = f.bottom.to_numpy(bool)
        d = f.score_diff.to_numpy(int)
        last_sign = np.where(f.home_bats_first.to_numpy(bool), -1, 1)
        won_bottom = last & bottom & (last_sign * d > 0)
        terminal[won_bottom] = (d[won_bottom] > 0).astype(float)
        third = f.outs.to_numpy() == 3
        terminal_bottom = third & last & bottom & (d != 0)
        terminal_top = third & last & ~bottom & (last_sign * d > 0)
        ended = terminal_bottom | terminal_top
        terminal[ended] = (d[ended] > 0).astype(float)
        advance_half = third & np.isnan(terminal)
        if (third & (f.bases.to_numpy() != 0)).any():
            raise ValueError("Third-out query must clear bases")
        f.loc[advance_half, "inning"] += f.loc[advance_half, "bottom"].astype(int)
        f.loc[advance_half, "bottom"] = ~f.loc[advance_half, "bottom"]
        f.loc[advance_half, "outs"] = 0
        f.loc[advance_half, "bases"] = np.where(f.loc[advance_half, "automatic_runner"] &
                                              (f.loc[advance_half, "inning"] > f.loc[advance_half, "scheduled"]), 2, 0)
        live = np.isnan(terminal)
        if live.any():
            X = (we_features(f.loc[live]) - self.feature_mean) / self.feature_scale
            with threadpool_limits(limits=self.n_threads):
                values = self.model.predict_proba(X)[:, 1] if self.family == "tree" else expit(X @ self.coefficients[1:] + self.coefficients[0])
            terminal[live] = values
        if not np.isfinite(terminal).all() or ((terminal < 0) | (terminal > 1)).any():
            raise ValueError("Win estimator returned invalid probabilities")
        return terminal

    def predict_proba(self, frame):
        home = self.predict_home(frame)
        return np.column_stack((1 - home, home))

    def predict_frames(self, frame):
        cols = [c for c in ("game_id", "turn_id", "game_date") if c in frame]
        result = frame[cols].copy()
        result["p_home_win"] = self.predict_home(frame)
        result["model"] = self.family
        result["training_cutoff"] = self.cutoff
        return result

    def predict_state(self, state, game_date="2025-01-01"):
        return float(self.predict_home(pd.DataFrame([dict(inning=state.inning, bottom=state.bottom, score_diff=state.d,
            outs=state.outs, bases=state.bases, scheduled=state.scheduled, automatic_runner=state.auto,
            home_bats_first=getattr(state, "home_bats_first", False), game_date=game_date)]))[0])

    __call__ = predict_state


class PreparedWinData:
    """Reusable predictor arrays; logistic counts preserve exact likelihood.

    Logistic fitting collapses identical state/target observations with a
    sparse pattern-by-game count table. Tree fitting retains every original
    observation because its minimum-leaf rule counts rows, not sample weight.
    """
    def __init__(self, frame, reference):
        frame = accepted_turns(frame)
        _require(frame, (*STATE_COLUMNS, "game_id", "game_date", "home_win"))
        self.reference = reference
        self.games = tuple(str(g) for g in frame.game_id.astype(str).unique())
        game_index = {g: i for i, g in enumerate(self.games)}
        self.game_codes = frame.game_id.astype(str).map(game_index).to_numpy(int)
        self.cutoff = available_dates(frame).max().isoformat()
        self.support = dict(reference.training_support)
        if reference.family == "logistic":
            table = frame[list(STATE_COLUMNS)].copy()
            table["modern"] = pd.to_datetime(frame.game_date).dt.year.ge(2020).to_numpy()
            table["target"] = frame.home_win.to_numpy(int)
            codes, patterns = pd.factorize(pd.MultiIndex.from_frame(table), sort=False)
            representatives = patterns.to_frame(index=False)
            representatives.columns = table.columns
            representatives["game_date"] = np.where(representatives.modern, "2020-01-01", "2019-01-01")
            self.X = we_features(representatives)
            self.y = representatives.target.to_numpy(float)
            self.pattern_game_counts = csr_matrix((np.ones(len(frame)), (codes, self.game_codes)),
                                                   shape=(len(patterns), len(self.games)))
            self.pattern_game_counts.sum_duplicates()
            self.row_codes = None
        else:
            self.X = we_features(frame)
            self.y = frame.home_win.to_numpy(float)
            self.pattern_game_counts = None
            self.row_codes = self.game_codes

    def refit(self, game_weights=None, *, n_threads=None):
        if game_weights is None:
            game_w = np.ones(len(self.games))
        else:
            game_w = np.asarray([game_weights.get(g, np.nan) for g in self.games], float)
        if not np.isfinite(game_w).all() or (game_w < 0).any() or game_w.sum() <= 0:
            raise ValueError("Every prepared win-model game needs a finite nonnegative weight")
        w = (np.asarray(self.pattern_game_counts @ game_w).ravel() if self.pattern_game_counts is not None
             else game_w[self.row_codes])
        r = self.reference
        result = MonotoneWinModel(r.family, r.l2, r.max_iter, r.n_threads if n_threads is None else n_threads)
        active = frozenset(g for g, weight in zip(self.games, game_w) if weight > 0)
        support = dict(self.support)
        support["n_games"] = len(active)
        support["n_likelihood_patterns"] = len(self.y)
        if self.pattern_game_counts is None and game_weights is not None:
            multiplicities = w.astype(np.int64)
            if not np.array_equal(w, multiplicities):
                raise ValueError("Tree block resampling requires integral row multiplicities")
            # Replicate rows so quantile binning and min_samples_leaf use the
            # resampled observation population, not a fixed source row count.
            positions = np.repeat(np.arange(len(w)), multiplicities)
            return result._fit_arrays(self.X[positions], self.y[positions], np.ones(len(positions)), self.cutoff, active, support)
        return result._fit_arrays(self.X, self.y, w, self.cutoff, active, support)


class PreparedFrozenRefitter:
    """Refit every fitted stage with shared game multiplicities and fixed settings."""
    def __init__(self, bundle, development, *, n_threads=None, progress=None):
        self.reference = bundle
        self.n_threads = n_threads
        frame = accepted_turns(development.loc[:, [c for c in MODEL_INPUT_COLUMNS if c in development]])
        actual_games = frozenset(frame.game_id.astype(str).unique())
        if actual_games != bundle.win.training_games:
            raise ValueError("Prepared refit population must equal the frozen development games")
        if available_dates(frame).max() > pd.Timestamp(bundle.win.cutoff):
            raise ValueError("Prepared refit contains labels after the frozen development cutoff")
        if progress:
            progress("Prepare reusable win-model sufficient statistics")
        self.win_data = PreparedWinData(frame, bundle.win)
        if progress:
            progress("Prepare validated joint-transition sufficient statistics")
        self.transition_data = PreparedJointTransitionData(frame)
        latest = available_dates(frame).max()
        self.hoa_frame = frame.loc[pd.to_datetime(frame.game_date).dt.year >= latest.year - bundle.hoa.history_years + 1].copy()
        self.games = tuple(sorted(actual_games))
        self.metadata = {"development_cutoff": bundle.win.cutoff, "development_games": len(actual_games),
                         "hoa_history_years": bundle.hoa.history_years,
                         "outcome_vocabulary": list(bundle.hoa.outcomes),
                         "all_stages_refitted": ["win", "natural_outcome_prior", "hitter_counts", "context_counts", "opponent_history", "joint_transitions", "common_half_reference"],
                         "hyperparameters_frozen": True,
                         "rare_category_handling": "Frozen source vocabulary; zero weighted categories fit at positive alpha boundary without added observations"}

    def refit(self, game_weights, draw_index=None):
        r = self.reference
        if set(self.games) - set(game_weights):
            raise ValueError("Shared bootstrap weights must cover every development game")
        win = self.win_data.refit(game_weights, n_threads=self.n_threads)
        hoa = ConditionalHOAModel(r.hoa.pooling_strength, r.hoa.contextual, r.hoa.history_years).fit(self.hoa_frame, game_weights)
        if hoa.outcomes != r.hoa.outcomes:
            raise ValueError("A frozen outcome vocabulary changed during refitting")
        transitions = self.transition_data.refit(game_weights, prior_strength=r.transitions.prior_strength)
        metadata = {"refit": dict(self.metadata), "draw_index": draw_index}
        return ModelBundle(win, hoa, transitions, metadata)


def prepare_frozen_refitter(bundle, development, *, n_threads=None, progress=None):
    return PreparedFrozenRefitter(bundle, development, n_threads=n_threads, progress=progress)


def refit_frozen_models(bundle, development, game_weights, *, n_threads=None, progress=None):
    """Convenience refit; reuse prepare_frozen_refitter for repeated draws."""
    return prepare_frozen_refitter(bundle, development, n_threads=n_threads, progress=progress).refit(game_weights)


def binary_metrics(y, probability):
    y, p = np.asarray(y, dtype=int), np.asarray(probability, dtype=float)
    if not len(y) or not np.isfinite(p).all():
        raise ValueError("Nonempty finite evaluation predictions required")
    bins = np.minimum((p * 10).astype(int), 9)
    calibration = []
    for group in range(10):
        mask = bins == group
        if mask.any():
            calibration.append({"bin": group, "n": int(mask.sum()), "mean_prediction": float(p[mask].mean()),
                                "observed_home_win": float(y[mask].mean())})
    return {"n": len(y), "log_loss": float(log_loss(y, p, labels=[0, 1])),
            "brier": float(brier_score_loss(y, p)), "calibration": calibration,
            "max_bin_error": max(abs(r["mean_prediction"] - r["observed_home_win"]) for r in calibration)}


def outcome_metrics(model, frame):
    input_rows = len(frame)
    if "hoa_estimation_eligible" in frame:
        frame = frame[frame.hoa_estimation_eligible.astype(bool)]
    target = outcome_keys(frame)
    probability = model.predict_proba(frame)
    missing = sorted(set(target) - set(probability))
    # An unseen held-out target receives the model's actual zero probability;
    # it must not discard an otherwise evaluable confirmation population.
    probability = probability.reindex(columns=sorted(set(probability) | set(target)), fill_value=0.)
    matrix = probability.to_numpy(float)
    index = {c: i for i, c in enumerate(probability)}
    actual = np.asarray([index[k] for k in target])
    ptrue = matrix[np.arange(len(actual)), actual]
    impossible = int((ptrue <= 0).sum())
    losses = -np.log(np.maximum(ptrue, np.finfo(float).tiny))
    one_hot = np.eye(matrix.shape[1])[actual]
    brier = ((matrix - one_hot) ** 2).sum(axis=1)
    per_hitter = pd.DataFrame({"hitter": frame.batter_id.astype(str).to_numpy(), "loss": losses, "brier": brier}).groupby("hitter")[["loss", "brier"]].mean()
    return {"n": len(frame), "input_rows": input_rows, "unattributable_turns_excluded": input_rows-len(frame), "log_loss": float(losses.mean()), "brier": float(brier.mean()),
            "equal_hitter_log_loss": float(per_hitter.loss.mean()), "equal_hitter_brier": float(per_hitter.brier.mean()),
            "zero_probability_observations": impossible, "unsupported_outcome_classes": missing,
            "log_metric_zero_floor": float(np.finfo(float).tiny), "class_counts": target.value_counts().to_dict()}


def successor_diagnostics(win, frame, *, minimum_local_rows=20):
    """Frozen actual-successor residuals, without imposing a martingale identity.

    The successor is an evaluation target. It never enters prestate fitting.
    All values are home-frame and terminal outcomes override fitted values.
    Large local residuals can expose mismatch between the fitted WE surface
    and observed continuation; they do not estimate an intentional action.
    """
    frame = transition_turns(frame)
    required = (*STATE_COLUMNS, "game_id", "game_date", "home_win", "runs", "outs_after", "bases_after", "completes_pa", "primary_outcome", "contact_type")
    _require(frame, required)
    columns = list(dict.fromkeys((*required, "last_play_runs", "third_out_force", "batter_out_before_first")))
    columns = [c for c in columns if c in frame]
    next_records, positions = [], []
    next_value = np.full(len(frame), np.nan)
    terminal_mask = np.zeros(len(frame), bool)
    for i, values in enumerate(frame[columns].itertuples(index=False, name=None)):
        row = dict(zip(columns, values))
        nxt, terminal, _ = advance(state_from_row(row), branch_from_row(row))
        if terminal is not None:
            next_value[i], terminal_mask[i] = terminal, True
        else:
            positions.append(i)
            next_records.append(dict(inning=nxt.inning, bottom=nxt.bottom, score_diff=nxt.d,
                outs=nxt.outs, bases=nxt.bases, scheduled=nxt.scheduled, automatic_runner=nxt.auto,
                home_bats_first=nxt.home_bats_first, game_date=row["game_date"]))
    if positions:
        next_value[np.asarray(positions)] = win.predict_home(pd.DataFrame(next_records))
    before = win.predict_home(frame)
    result = pd.DataFrame({"prediction": before, "successor": next_value,
        "residual": next_value-before, "outcome": frame.home_win.to_numpy(float),
        "terminal": terminal_mask, "bottom": frame.bottom.to_numpy(bool),
        "outs": frame.outs.to_numpy(int), "bases": frame.bases.to_numpy(int),
        "inning": np.where(frame.inning.to_numpy() >= frame.scheduled.to_numpy(), "scheduled_or_later",
                           np.where(frame.inning.to_numpy() >= 7, "seventh_to_penultimate", "first_to_sixth")),
        "score_bin": pd.cut(frame.score_diff, [-np.inf,-4,-2,-1,0,1,2,4,np.inf],
                              labels=["<=-4","-3_to_-2","-1","0","1","2","3_to_4",">=5"]).astype(str).to_numpy(),
        "late_close": (frame.inning.ge(8) & frame.score_diff.abs().le(3)).to_numpy()})
    def summarize(data):
        return {"n": len(data), "mean_prestate": float(data.prediction.mean()),
            "mean_observed_successor": float(data.successor.mean()), "mean_successor_residual": float(data.residual.mean()),
            "mean_absolute_successor_change": float(data.residual.abs().mean()),
            "observed_home_win": float(data.outcome.mean()), "home_win_calibration_residual": float((data.outcome-data.prediction).mean()),
            "terminal_successors": int(data.terminal.sum())}
    coarse = []
    for field in ("inning", "bottom", "outs", "bases", "score_bin", "late_close"):
        for key, group in result.groupby(field, observed=True, sort=True):
            coarse.append({"field": field, "value": str(key), **summarize(group)})
    local = []
    for key, group in result.groupby(["inning", "bottom", "outs", "bases", "score_bin"], observed=True, sort=True):
        if len(group) >= minimum_local_rows:
            local.append({"inning": key[0], "bottom": bool(key[1]), "outs": int(key[2]), "bases": int(key[3]), "score_bin": key[4], **summarize(group)})
    return {"overall": summarize(result), "coarse_bins": coarse, "local_bins": local,
            "minimum_local_rows": minimum_local_rows, "n_local_rows_displayed": sum(r["n"] for r in local),
            "late_close_definition": "inning >=8 and absolute home score margin <=3; descriptive proxy, not measured leverage index",
            "interpretation": "Observed one-turn successor minus prestate fitted probability; no forced normalization or zero-residual constraint"}


def transition_diagnostics(model, frame):
    """Held-out conditional joint-destination likelihood and empirical coverage."""
    frame = transition_turns(frame)
    keys = outcome_keys(frame)
    required = (*STATE_COLUMNS, "runs", "outs_after", "bases_after", "completes_pa", "primary_outcome", "contact_type")
    _require(frame, required)
    columns = list(dict.fromkeys((*required, "last_play_runs", "third_out_force", "batter_out_before_first")))
    columns = [c for c in columns if c in frame]
    cache, records, reasons = {}, [], Counter()
    for values, key in zip(frame[columns].itertuples(index=False, name=None), keys):
        row = dict(zip(columns, values))
        state = state_from_row(row)
        observed = branch_from_row(row)
        validate_branch(state, observed)
        walkoff = state.bottom and state.inning >= state.scheduled
        margin = (-1 if state.home_bats_first else 1)*state.d
        cache_key = (state.outs, state.bases, key, walkoff, margin if walkoff else None)
        if cache_key not in cache:
            canonical = State(9, True, margin, state.outs, state.bases, 9, False) if walkoff else State(1, False, 0, state.outs, state.bases, 9, False)
            try:
                branches, support = model.conditional_branches(canonical, key, with_support=True)
                law = Counter()
                for b in branches:
                    law[(b.runs,b.outs_after,b.bases_after,b.completes_pa,b.third_out_force,b.batter_out_before_first)] += b.p
                cache[cache_key] = (law, sum(b.p*b.runs for b in branches), sum(b.p*(b.outs_after-state.outs) for b in branches), support)
            except UnsupportedTransition as exc:
                cache[cache_key] = str(exc)
        fitted = cache[cache_key]
        if isinstance(fitted, str):
            reasons[fitted] += 1
            continue
        law, expected_runs, expected_outs, support = fitted
        signature = (observed.runs,observed.outs_after,observed.bases_after,observed.completes_pa,observed.third_out_force,observed.batter_out_before_first)
        p = law.get(signature, 0.)
        records.append((p, expected_runs-observed.runs, expected_outs-(observed.outs_after-state.outs), support["n_exact"] > 0))
    if not records:
        raise ValueError("No held-out transitions have a supported conditional law")
    a = np.asarray(records, float)
    return {"n": len(frame), "supported_law_rows": len(records), "unsupported_law_rows": len(frame)-len(records),
        "supported_law_fraction": len(records)/len(frame), "zero_probability_joint_destinations": int((a[:,0] == 0).sum()),
        "positive_probability_destination_fraction_of_supported": float((a[:,0] > 0).mean()),
        "conditional_joint_log_loss": float(-np.log(np.maximum(a[:,0], np.finfo(float).tiny)).mean()),
        "log_metric_zero_floor": float(np.finfo(float).tiny), "mean_predicted_minus_observed_runs": float(a[:,1].mean()),
        "mean_predicted_minus_observed_outs_on_turn": float(a[:,2].mean()), "exact_cell_supported_fraction": float(a[:,3].mean()),
        "unsupported_reasons": dict(reasons), "conditioning": "Observed primary outcome/contact and legal pre-turn outs/bases; not an unconditional outcome likelihood"}


def temporal_split_check(train, validation, test):
    partitions = {"train": train, "validation": validation, "test": test}
    bounds = {}
    games = {}
    for name, frame in partitions.items():
        _require(frame, ("game_id", "game_date"))
        if frame.empty:
            raise ValueError(f"Empty {name} period")
        dates = available_dates(frame)
        bounds[name] = {"start": dates.min().isoformat(), "end": dates.max().isoformat(), "n_rows": len(frame), "n_games": frame.game_id.nunique()}
        games[name] = set(frame.game_id.astype(str))
    if not (pd.Timestamp(bounds["train"]["end"]) < pd.Timestamp(bounds["validation"]["start"]) and
            pd.Timestamp(bounds["validation"]["end"]) < pd.Timestamp(bounds["test"]["start"])):
        raise ValueError("Periods must be strictly chronological")
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        if games[a] & games[b]:
            raise ValueError("A game crosses temporal partitions")
    return bounds


def monotonicity_diagnostics(model):
    rows = []
    for inning in (1, 8, 9, 10, 15):
        for bottom in (False, True):
            for outs in (0, 1, 2):
                for bases in (0, 1, 4, 7):
                    for margin in range(-20, 21):
                        rows.append(dict(inning=inning, bottom=bottom, score_diff=margin, outs=outs, bases=bases,
                                         scheduled=9, automatic_runner=True, home_bats_first=False, game_date="2025-01-01"))
    frame = pd.DataFrame(rows)
    p = model.predict_home(frame).reshape(-1, 41)
    differences = np.diff(p, axis=1)
    frame["prediction"] = p.ravel()
    outs_matrix = frame.pivot(index=["inning", "bottom", "bases", "score_diff"], columns="outs", values="prediction")
    outs_changes = np.diff(outs_matrix.to_numpy(), axis=1)
    batting_bottom = outs_matrix.index.get_level_values("bottom").to_numpy(bool)
    adverse = np.where(batting_bottom[:,None], outs_changes, -outs_changes)
    return {"adjacent_score_pairs": int(differences.size), "score_reversals": int((differences < -1e-12).sum()),
            "largest_score_reversal": float(max(0, -differences.min())),
            "adjacent_outs_pairs": int(adverse.size), "outs_order_reversals": int((adverse>1e-12).sum()),
            "largest_outs_order_reversal": float(max(0,adverse.max())),
            "outs_constraint": "Diagnostic only; fixed coarse state mixture. Score monotonicity is constrained, outs monotonicity is not."}


@dataclass
class ModelBundle:
    win: MonotoneWinModel
    hoa: ConditionalHOAModel
    transitions: JointTransitionModel
    validation: dict
    validation_win_predictions: pd.DataFrame | None = None
    validation_hoa_predictions: pd.DataFrame | None = None

    def predict_frames(self, frame):
        return {"win": self.win.predict_frames(frame), "hoa": self.hoa.predict_frames(frame)}


def train_models(train: pd.DataFrame, validation: pd.DataFrame, test: pd.DataFrame, *,
                 n_threads=2, tree_iterations=120, refit=True, game_weights=None, progress=None) -> ModelBundle:
    """Select on validation, freeze settings, optionally refit through validation.

    Only after selection/refit are test labels read for evaluation. Cohort
    identity stays fixed outside this function. Each game has one partition.
    """
    def notify(message):
        if progress is not None:
            progress(message)
    train, validation, test = (accepted_turns(f.loc[:, [c for c in MODEL_INPUT_COLUMNS if c in f]])
                               for f in (train, validation, test))
    split = temporal_split_check(train, validation, test)
    win_candidates, we_scores = {}, {}
    for family in ("logistic", "tree"):
        notify(f"Fit win candidate: {family}")
        m = MonotoneWinModel(family, max_iter=tree_iterations, n_threads=n_threads).fit(train, game_weights)
        score = binary_metrics(validation.home_win, m.predict_home(validation))
        win_candidates[family], we_scores[family] = m, score
    # Preserve the transparent smooth model unless temporal log loss improves
    # by a declared .0005 and Brier does not deteriorate.
    chosen_win = "logistic"
    if (we_scores["tree"]["log_loss"] < we_scores["logistic"]["log_loss"] - .0005 and
            we_scores["tree"]["brier"] <= we_scores["logistic"]["brier"]):
        chosen_win = "tree"
    hoa_candidates, hoa_scores = {}, {}
    notify("Fit natural-outcome candidate sufficient statistics")
    platoon = ConditionalHOAModel(100., False).fit(train, game_weights)
    contextual_model = ConditionalHOAModel(100., True).fit(train, game_weights)
    for contextual, strength in ((False, 100.), (True, 30.), (True, 100.), (True, 300.)):
        key = f"{'context' if contextual else 'platoon'}_{int(strength)}"
        candidate = copy(contextual_model if contextual else platoon)
        candidate.pooling_strength = strength
        hoa_candidates[key] = candidate
        hoa_scores[key] = outcome_metrics(candidate, validation)
    chosen_hoa = "platoon_100"
    for key, score in hoa_scores.items():
        best = hoa_scores[chosen_hoa]
        if score["log_loss"] is not None and (best["log_loss"] is None or
                (score["log_loss"] < best["log_loss"] - .0005 and score["brier"] <= best["brier"])):
            chosen_hoa = key
    notify("Save predictions from selected development-only models on validation")
    validation_win = win_candidates[chosen_win].predict_frames(validation)
    validation_hoa = hoa_candidates[chosen_hoa].predict_frames(validation)
    training = pd.concat([train, validation], ignore_index=True) if refit else train
    if game_weights is not None and refit:
        missing_games = set(training.game_id.astype(str)) - set(game_weights)
        if missing_games:
            raise ValueError("Refitting requires joint weights for all development games")
    notify(f"Fit frozen win model through development: {chosen_win}")
    win = MonotoneWinModel(chosen_win, max_iter=tree_iterations, n_threads=n_threads).fit(training, game_weights) if refit else win_candidates[chosen_win]
    selection = hoa_candidates[chosen_hoa]
    notify(f"Fit frozen natural-outcome model through development: {chosen_hoa}")
    hoa = ConditionalHOAModel(selection.pooling_strength, selection.contextual).fit(training, game_weights) if refit else selection
    notify("Validate and fit complete joint transitions")
    transitions = JointTransitionModel().fit(training, game_weights)
    notify("Evaluate held-out actual-successor and joint-destination diagnostics")
    validation_transitions = JointTransitionModel().fit(train, game_weights) if refit else transitions
    successor_validation = successor_diagnostics(win_candidates[chosen_win], validation)
    successor_test = successor_diagnostics(win, test)
    joint_validation = transition_diagnostics(validation_transitions, validation)
    joint_test = transition_diagnostics(transitions, test)
    notify("Evaluate frozen models on final confirmation period")
    evaluation = {"split": split, "win_validation_candidates": we_scores, "selected_win": chosen_win,
                  "hoa_validation_candidates": hoa_scores, "selected_hoa": chosen_hoa,
                  "win_test": binary_metrics(test.home_win, win.predict_home(test)),
                  "hoa_test": outcome_metrics(hoa, test), "win_monotonicity": monotonicity_diagnostics(win),
                  "win_successor_validation": successor_validation, "win_successor_test": successor_test,
                  "joint_transition_validation": joint_validation, "joint_transition_test": joint_test,
                  "training_cutoff": win.cutoff, "refit_through_validation": refit,
                  "configuration": {"tree_random_state": 42, "tree_iterations": tree_iterations,
                      "n_threads": n_threads, "win_improvement_threshold": .0005,
                      "hoa_improvement_threshold": .0005, "transition_prior_strength": transitions.prior_strength,
                      "hoa_history_years": hoa.history_years, "feature_order": list(WE_FEATURES)},
                  "test_description": "Frozen retrospective temporal confirmation; labels excluded from fitting and selection"}
    notify("Model bundle ready")
    return ModelBundle(win, hoa, transitions, evaluation, validation_win, validation_hoa)
