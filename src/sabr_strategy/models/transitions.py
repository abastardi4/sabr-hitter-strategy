"""Transitions components for the frozen probability model."""

from __future__ import annotations
from .core import (
    Branch,
    CONTACT_TYPES,
    Counter,
    Mapping,
    PRIMARY_OUTCOMES,
    STATE_COLUMNS,
    State,
    _require,
    accepted_turns,
    available_dates,
    branch_from_row,
    csr_matrix,
    defaultdict,
    fsum,
    json,
    np,
    outcome_keys,
    pd,
    resolve_walkoff_branch,
    state_from_row,
    validate_branch,
    validate_state,
)
from .outcomes import _legal_target


class UnsupportedTransition(ValueError):
    pass


def _routine(state: State, primary: str) -> Branch | None:
    if primary == "strikeout":
        out = state.outs + 1
        return Branch(
            1.0, 0, out, state.bases if out < 3 else 0, outcome=primary, contact_type="unknown"
        )
    if primary == "home_run":
        return Branch(
            1.0,
            state.bases.bit_count() + 1,
            state.outs,
            0,
            outcome=primary,
            contact_type="fly_ball",
        )
    if primary in ("walk", "intentional_walk", "hit_by_pitch", "interference"):
        first, second, third = (bool(state.bases & b) for b in (1, 2, 4))
        runs = int(first and second and third)
        bases = 1 + 2 * int(first or second) + 4 * int(third or (first and second))
        return Branch(1.0, runs, state.outs, bases, outcome=primary, contact_type="unknown")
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
        return PreparedJointTransitionData(frame).refit(
            game_weights, prior_strength=self.prior_strength
        )

    def conditional_branches(self, state: State, outcome_key: str, *, with_support=False):
        validate_state(state)
        if "|" not in outcome_key:
            outcome_key += "|unknown"
        primary, contact = outcome_key.split("|", 1)
        if primary not in PRIMARY_OUTCOMES or contact not in CONTACT_TYPES:
            raise UnsupportedTransition(f"Unknown result class {outcome_key}")
        if not _legal_target(
            primary,
            state.outs,
            state.bases,
            {
                "bottom": state.bottom,
                "inning": state.inning,
                "scheduled": state.scheduled,
                "score_diff": state.d,
                "home_bats_first": state.home_bats_first,
            },
        ):
            raise UnsupportedTransition(f"Structurally unavailable result {outcome_key}")
        cell = (state.outs, state.bases, outcome_key)
        observed_raw = self.exact.get(cell, Counter())
        parent_raw = self.pooled.get((state.outs, state.bases, primary), Counter())

        def construct(signature, probability):
            runs, outs, bases, completes, force, first, last_runs, prefix_json = signature
            prefixes = tuple((tuple(row) for row in json.loads(prefix_json)))
            b = Branch(
                probability,
                runs,
                outs,
                bases,
                completes,
                primary,
                contact,
                force,
                first,
                last_runs,
                prefixes,
            )
            b = resolve_walkoff_branch(state, b)
            validate_branch(state, b)
            return b

        def compatible(counter):
            legal = Counter()
            excluded = 0.0
            for sig, count in counter.items():
                try:
                    construct(sig, 1.0)
                except ValueError:
                    excluded += count
                else:
                    legal[sig] = count
            return (legal, excluded)

        observed, excluded_exact = compatible(observed_raw)
        parent, excluded_parent = compatible(parent_raw)
        support = {
            "n_exact": float(sum(observed.values())),
            "n_parent": float(sum(parent.values())),
            "excluded_incompatible_exact": float(excluded_exact),
            "excluded_incompatible_parent": float(excluded_parent),
            "n_games_exact": self.games.get(cell, 0),
            "prior_source": "same_state_primary_outcome_legal_support",
        }
        if not parent:
            catalog = getattr(self, "support_catalog", {}).get(
                (state.outs, state.bases, primary), ()
            )
            fixed_support, _ = compatible(Counter({signature: 1.0 for signature in catalog}))
            if fixed_support:
                support["prior_source"] = (
                    "fixed_uniform_prior_on_development_observed_legal_destinations"
                )
                support["fixed_support_destinations"] = len(fixed_support)
                total = sum(fixed_support.values())
                result = tuple(
                    (
                        construct(signature, count / total)
                        for signature, count in sorted(fixed_support.items())
                    )
                )
                return (result, support) if with_support else result
            deterministic = _routine(state, primary)
            if deterministic is None:
                raise UnsupportedTransition(
                    f"No destination support for state {(state.outs, state.bases)} and {outcome_key}"
                )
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
        if abs(fsum((b.p for b in result)) - 1) > 1e-10:
            raise ValueError("Joint conditional law is incomplete")
        return (result, support) if with_support else result

    def predict_branches(
        self, state: State, outcome_probabilities: Mapping[str, float], *, with_support=False
    ):
        if (
            not outcome_probabilities
            or abs(fsum((float(p) for p in outcome_probabilities.values())) - 1) > 1e-10
        ):
            raise ValueError("Complete natural-outcome simplex is required")
        branches, support = ([], {})
        for key, p in outcome_probabilities.items():
            if not np.isfinite(p) or p < 0 or p > 1:
                raise ValueError("Invalid natural-outcome probability")
            if p == 0:
                continue
            conditional, metadata = self.conditional_branches(state, key, with_support=True)
            support[key] = metadata
            for b in conditional:
                branches.append(
                    Branch(
                        float(p) * b.p,
                        b.runs,
                        b.outs_after,
                        b.bases_after,
                        b.completes_pa,
                        b.outcome,
                        b.contact_type,
                        b.third_out_force,
                        b.batter_out_before_first,
                        b.last_play_runs,
                        b.prior_components,
                    )
                )
        if abs(fsum((b.p for b in branches)) - 1) > 1e-10:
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
                raise UnsupportedTransition(
                    f"No common continuation support at {state.outs},{state.bases}"
                )
            total = float(sum(counts.values()))
            result = []
            for (primary, contact, sig), count in counts.items():
                runs, outs, bases, completes, force, first, last_runs, prefix_json = sig
                if not completes:
                    if outs < 3:
                        raise UnsupportedTransition(
                            "Uncensored continuation contains a non-PA walk-off turn"
                        )
                b = Branch(
                    count / total,
                    runs,
                    outs,
                    bases,
                    completes,
                    primary,
                    contact,
                    force,
                    first,
                    last_runs,
                    tuple((tuple(row) for row in json.loads(prefix_json))),
                )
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
        _require(
            frame,
            (
                *STATE_COLUMNS,
                "primary_outcome",
                "contact_type",
                "runs",
                "outs_after",
                "bases_after",
                "completes_pa",
                "game_id",
                "game_date",
            ),
        )
        if frame.empty:
            raise ValueError("Empty joint-transition training set")
        self.game_codes, games = pd.factorize(frame.game_id.astype(str), sort=False)
        self.games = tuple((str(g) for g in games))
        self.cutoff = available_dates(frame).max().isoformat()
        self.n_training = len(frame)
        validation_columns = list(
            dict.fromkeys(
                (
                    *STATE_COLUMNS,
                    "runs",
                    "last_play_runs",
                    "outs_after",
                    "bases_after",
                    "completes_pa",
                    "primary_outcome",
                    "contact_type",
                    "third_out_force",
                    "batter_out_before_first",
                )
            )
        )
        validation_columns = [c for c in validation_columns if c in frame]
        for values in (
            frame[validation_columns].drop_duplicates().itertuples(index=False, name=None)
        ):
            row = dict(zip(validation_columns, values))
            validate_branch(state_from_row(row), branch_from_row(row))
        keys = outcome_keys(frame)
        table = pd.DataFrame(
            {
                "outs": frame.outs.to_numpy(),
                "bases": frame.bases.to_numpy(),
                "key": keys.to_numpy(),
                "runs": frame.runs.to_numpy(),
                "outs_after": frame.outs_after.to_numpy(),
                "bases_after": frame.bases_after.to_numpy(),
                "completes_pa": frame.completes_pa.to_numpy(bool),
                "force": frame.third_out_force.to_numpy(bool)
                if "third_out_force" in frame
                else False,
                "first": frame.batter_out_before_first.to_numpy(bool)
                if "batter_out_before_first" in frame
                else False,
                "last_runs": frame.last_play_runs.to_numpy()
                if "last_play_runs" in frame
                else frame.runs.to_numpy(),
                "prefix": frame.prior_components_json.to_numpy()
                if "prior_components_json" in frame
                else "[]",
            }
        )
        self.codes, signatures = pd.factorize(pd.MultiIndex.from_frame(table), sort=False)
        self.signatures = tuple(signatures)
        half_codes, half_keys = pd.factorize(
            pd.MultiIndex.from_frame(frame[["game_id", "inning", "bottom"]]), sort=False
        )
        third = (
            np.bincount(
                half_codes, weights=frame.outs_after.eq(3).to_numpy(float), minlength=len(half_keys)
            )
            > 0
        )
        ended = (
            frame.ends_game.to_numpy(bool) if "ends_game" in frame else np.zeros(len(frame), bool)
        )
        censored = (
            np.bincount(
                half_codes,
                weights=(ended & frame.outs_after.lt(3).to_numpy()).astype(float),
                minlength=len(half_keys),
            )
            > 0
        )
        self.continuation_mask = (third & ~censored)[half_codes]
        game_index = {g: i for i, g in enumerate(self.games)}
        self.complete_half_games = np.asarray(
            [game_index[str(g)] for g, _, _ in half_keys[third & ~censored]], int
        )
        self.censored_half_games = np.asarray(
            [game_index[str(g)] for g, _, _ in half_keys[censored]], int
        )
        cells = list(dict.fromkeys(((int(o), int(b), str(k)) for o, b, k, *_ in self.signatures)))
        self.cells = tuple(cells)
        cell_index = {c: i for i, c in enumerate(cells)}
        signature_cells = np.asarray(
            [cell_index[int(o), int(b), str(k)] for o, b, k, *_ in self.signatures]
        )
        row_cells = signature_cells[self.codes]
        self.cell_game_presence = csr_matrix(
            (np.ones(len(frame)), (row_cells, self.game_codes)), shape=(len(cells), len(self.games))
        )
        self.cell_game_presence.sum_duplicates()
        self.cell_game_presence.data[:] = 1

    def _game_weights(self, game_weights):
        if game_weights is None:
            return np.ones(len(self.games))
        w = np.asarray([game_weights.get(g, np.nan) for g in self.games], float)
        if not np.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
            raise ValueError(
                "Every prepared training game needs a finite nonnegative resampling weight"
            )
        return w

    def refit(self, game_weights=None, *, prior_strength=20.0):
        game_w = self._game_weights(game_weights)
        row_w = game_w[self.game_codes]
        total = np.bincount(self.codes, weights=row_w, minlength=len(self.signatures))
        continuation_total = np.bincount(
            self.codes[self.continuation_mask],
            weights=row_w[self.continuation_mask],
            minlength=len(self.signatures),
        )
        exact, pooled, continuation = (
            defaultdict(Counter),
            defaultdict(Counter),
            defaultdict(Counter),
        )
        for values, weight, continuation_weight in zip(self.signatures, total, continuation_total):
            (
                outs,
                bases,
                key,
                runs,
                after_outs,
                after_bases,
                completes,
                force,
                first,
                last_runs,
                prefix,
            ) = values
            outs, bases, key = (int(outs), int(bases), str(key))
            signature = (
                int(runs),
                int(after_outs),
                int(after_bases),
                bool(completes),
                bool(force),
                bool(first),
                int(last_runs),
                str(prefix),
            )
            primary, contact = key.split("|", 1)
            if weight:
                exact[outs, bases, key][signature] += float(weight)
                pooled[outs, bases, primary][signature] += float(weight)
            if continuation_weight:
                continuation[outs, bases][primary, contact, signature] += float(continuation_weight)
        result = JointTransitionModel(prior_strength)
        result.exact, result.pooled, result.continuation_counts = (
            dict(exact),
            dict(pooled),
            dict(continuation),
        )
        catalog = defaultdict(set)
        for values in self.signatures:
            (
                outs,
                bases,
                key,
                runs,
                after_outs,
                after_bases,
                completes,
                force,
                first,
                last_runs,
                prefix,
            ) = values
            primary = str(key).split("|", 1)[0]
            catalog[int(outs), int(bases), primary].add(
                (
                    int(runs),
                    int(after_outs),
                    int(after_bases),
                    bool(completes),
                    bool(force),
                    bool(first),
                    int(last_runs),
                    str(prefix),
                )
            )
        result.support_catalog = {key: tuple(sorted(value)) for key, value in catalog.items()}
        support = np.asarray(self.cell_game_presence @ (game_w > 0).astype(float)).ravel()
        result.games = {key: int(n) for key, n in zip(self.cells, support)}
        result.continuation_excluded_censored_halves = float(game_w[self.censored_half_games].sum())
        result.continuation_complete_halves = float(game_w[self.complete_half_games].sum())
        result.cutoff, result.n_training = (self.cutoff, self.n_training)
        result.weighted_training_turns = float(row_w.sum())
        return result
