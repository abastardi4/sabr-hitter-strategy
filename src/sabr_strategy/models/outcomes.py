"""Outcomes components for the frozen probability model."""

from __future__ import annotations
from .core import (
    PREDECISION_FIELDS,
    _require,
    _weights,
    accepted_turns,
    available_dates,
    fit_count_prior,
    np,
    outcome_keys,
    pd,
)


class PitcherHistory:
    """Opponent-quality history available strictly before a date, frozen at prediction cutoff."""

    def __init__(self, prior_strength=200.0):
        self.prior_strength = prior_strength
        self.prior = np.array([0.225, 0.085, 0.032])
        self.counts = {}
        self.cutoff = None

    @staticmethod
    def _event_matrix(frame):
        p = frame.primary_outcome.astype(str)
        return np.column_stack(
            (
                p.isin(["strikeout", "strikeout_safe"]),
                p.isin(["walk", "intentional_walk"]),
                p.eq("home_run"),
            )
        ).astype(float)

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
        query = pd.DataFrame(
            {
                "pitcher": frame.pitcher_id.astype(str).to_numpy(),
                "date": pd.to_datetime(frame.game_date).dt.normalize().to_numpy(),
                "position": np.arange(len(frame)),
            }
        )
        joined = pd.merge_asof(
            query.sort_values("date"),
            cumulative.sort_values("date"),
            on="date",
            by="pitcher",
            direction="backward",
            allow_exact_matches=False,
        )
        history = joined.sort_values("position")[["n", "k", "bb", "hr"]].fillna(0).to_numpy(float)
        rates = (history[:, 1:] + self.prior_strength * self.prior) / (
            history[:, :1] + self.prior_strength
        )
        totals = aggregated.groupby(level=0).sum()
        self.counts = {str(i): tuple((float(x) for x in row)) for i, row in totals.iterrows()}
        self.cutoff = available_dates(frame).max().isoformat()
        return rates[:, 0] - rates[:, 1] - 2 * rates[:, 2]

    def transform(self, frame):
        _require(frame, ("pitcher_id",))
        history = np.asarray(
            [self.counts.get(str(p), (0.0, 0.0, 0.0, 0.0)) for p in frame.pitcher_id], dtype=float
        )
        rates = (history[:, 1:] + self.prior_strength * self.prior) / (
            history[:, :1] + self.prior_strength
        )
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
        return True
    if primary == "non_pa":
        if bases.bit_count() >= 3 - outs:
            return True
        if row is not None:
            last_margin = (-1 if bool(row["home_bats_first"]) else 1) * int(row["score_diff"])
            return (
                bool(row["bottom"])
                and int(row["inning"]) >= int(row["scheduled"])
                and (last_margin + bases.bit_count() > 0)
            )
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
        throws = (
            frame.throws.astype(str)
            .str.upper()
            .where(frame.throws.astype(str).str.upper().isin(["L", "R"]), "U")
        )
        bats = frame.bats.astype(str).str.upper()
        bats = bats.where(bats.ne("B"), throws.map({"R": "L", "L": "R"}).fillna("U"))
        bats = bats.where(bats.isin(["L", "R"]), "U")
        bins = np.digitize(qualities, [0, 0.05, 0.1, 0.15])
        if self.contextual:
            return list(
                zip(bats, throws, bins.tolist(), frame.outs.astype(int), frame.bases.astype(int))
            )
        return list(zip(bats, throws))

    def fit(self, frame: pd.DataFrame, game_weights=None):
        frame = accepted_turns(frame)
        if "hoa_estimation_eligible" in frame:
            if frame.hoa_estimation_eligible.isna().any():
                raise ValueError("Missing hitter-response estimation eligibility")
            frame = frame.loc[frame.hoa_estimation_eligible.astype(bool)]
        _require(
            frame,
            (
                "game_date",
                "game_id",
                "batter_id",
                "pitcher_id",
                "bats",
                "throws",
                "outs",
                "bases",
                "primary_outcome",
                "contact_type",
            ),
        )
        latest = available_dates(frame).max()
        frame = frame.loc[
            pd.to_datetime(frame.game_date).dt.year >= latest.year - self.history_years + 1
        ].copy()
        if frame.empty:
            raise ValueError("Empty natural-outcome training population")
        keys = outcome_keys(frame)
        self.outcomes = tuple(sorted(keys.unique()))
        self.outcome_index = {k: i for i, k in enumerate(self.outcomes)}
        self.primary = tuple((k.split("|", 1)[0] for k in self.outcomes))
        w = _weights(frame, game_weights)
        weighted = pd.DataFrame(
            {"hitter": frame.batter_id.astype(str), "outcome": keys, "weight": w}
        )
        counts = weighted.pivot_table(
            index="hitter", columns="outcome", values="weight", aggfunc="sum", fill_value=0
        ).reindex(columns=self.outcomes, fill_value=0)
        counts = counts.loc[counts.sum(axis=1) > 0]
        self.prior_fit = fit_count_prior(counts.to_numpy(float), allow_empty_categories=True)
        self.alpha = self.prior_fit["alpha"]
        self.global_probability = self.alpha / self.alpha.sum()
        self.hitter_counts = {str(h): row.to_numpy(float) for h, row in counts.iterrows()}
        qualities = self.pitcher_history.fit_transform(frame, game_weights)
        contexts = self._contexts(frame, qualities)
        context_codes, unique_contexts = pd.factorize(
            pd.Series(contexts, index=frame.index), sort=False
        )
        hitter_codes, unique_hitters = pd.factorize(frame.batter_id.astype(str), sort=False)
        target_codes = keys.map(self.outcome_index).to_numpy(int)
        n_outcomes = len(self.outcomes)
        context_table = np.bincount(
            context_codes * n_outcomes + target_codes,
            weights=w,
            minlength=len(unique_contexts) * n_outcomes,
        ).reshape(-1, n_outcomes)
        pair_codes, unique_pairs = pd.factorize(
            pd.MultiIndex.from_arrays([hitter_codes, context_codes]), sort=False
        )
        personal_table = np.bincount(
            pair_codes * n_outcomes + target_codes,
            weights=w,
            minlength=len(unique_pairs) * n_outcomes,
        ).reshape(-1, n_outcomes)
        self.context_counts = {
            tuple(context): context_table[i] for i, context in enumerate(unique_contexts)
        }
        self.player_context_counts = {
            (str(unique_hitters[h]), tuple(unique_contexts[c])): personal_table[i]
            for i, (h, c) in enumerate(unique_pairs)
        }
        self.cutoff = latest.isoformat()
        self.n_training = len(frame)
        self.training_games = frozenset(frame.game_id.astype(str).unique())
        return self

    def predict_proba(self, frame: pd.DataFrame) -> pd.DataFrame:
        _require(frame, ("batter_id", "pitcher_id", "bats", "throws", "outs", "bases"))
        qualities = (
            frame.pitcher_quality.to_numpy(float)
            if "pitcher_quality" in frame
            else self.pitcher_history.transform(frame)
        )
        if not np.isfinite(qualities).all():
            raise ValueError("Opponent quality is not finite")
        contexts = self._contexts(frame, qualities)
        result = np.zeros((len(frame), len(self.outcomes)))
        rows = frame[[c for c in frame if c in PREDECISION_FIELDS]].to_dict("records")
        for i, (hitter, context, row) in enumerate(
            zip(frame.batter_id.astype(str), contexts, rows)
        ):
            context_n = self.context_counts.get(context, np.zeros(len(self.outcomes)))
            pooled = (context_n + self.alpha) / (context_n.sum() + self.alpha.sum())
            player_all = self.hitter_counts.get(hitter, np.zeros(len(self.outcomes)))
            player_base = (player_all + self.alpha) / (player_all.sum() + self.alpha.sum())
            tilted = player_base * pooled / self.global_probability
            tilted /= tilted.sum()
            personal = self.player_context_counts.get(
                (hitter, context), np.zeros(len(self.outcomes))
            )
            p = (personal + self.pooling_strength * tilted) / (
                personal.sum() + self.pooling_strength
            )
            legal = np.asarray(
                [_legal_target(o, int(row["outs"]), int(row["bases"]), row) for o in self.primary]
            )
            p = p * legal
            if p.sum() <= 0 or not np.isfinite(p).all() or (p < 0).any():
                raise ValueError("No supported legal natural-outcome distribution")
            result[i] = p / p.sum()
        return pd.DataFrame(result, columns=self.outcomes, index=frame.index)

    def predict_frames(self, frame):
        probabilities = self.predict_proba(frame)
        identifiers = [
            c for c in ("game_id", "turn_id", "game_date", "batter_id", "pitcher_id") if c in frame
        ]
        result = frame[identifiers].copy()
        for c in probabilities:
            result["p_" + c] = probabilities[c]
        result["training_cutoff"] = self.cutoff
        return result
