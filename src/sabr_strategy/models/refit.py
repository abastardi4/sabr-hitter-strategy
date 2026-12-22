"""Refit components for the frozen probability model."""

from __future__ import annotations
from .outcomes import ConditionalHOAModel
from .core import MODEL_INPUT_COLUMNS, accepted_turns, available_dates, pd
from .bundle import ModelBundle
from .transitions import PreparedJointTransitionData
from .win_probability import PreparedWinData


class PreparedFrozenRefitter:
    """Refit every fitted stage with shared game multiplicities and fixed settings."""

    def __init__(self, bundle, development, *, n_threads=None, progress=None):
        self.reference = bundle
        self.n_threads = n_threads
        frame = accepted_turns(
            development.loc[:, [c for c in MODEL_INPUT_COLUMNS if c in development]]
        )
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
        self.hoa_frame = frame.loc[
            pd.to_datetime(frame.game_date).dt.year >= latest.year - bundle.hoa.history_years + 1
        ].copy()
        self.games = tuple(sorted(actual_games))
        self.metadata = {
            "development_cutoff": bundle.win.cutoff,
            "development_games": len(actual_games),
            "hoa_history_years": bundle.hoa.history_years,
            "outcome_vocabulary": list(bundle.hoa.outcomes),
            "all_stages_refitted": [
                "win",
                "natural_outcome_prior",
                "hitter_counts",
                "context_counts",
                "opponent_history",
                "joint_transitions",
                "common_half_reference",
            ],
            "hyperparameters_frozen": True,
            "rare_category_handling": "Frozen source vocabulary; zero weighted categories fit at positive alpha boundary without added observations",
        }

    def refit(self, game_weights, draw_index=None):
        r = self.reference
        if set(self.games) - set(game_weights):
            raise ValueError("Shared bootstrap weights must cover every development game")
        win = self.win_data.refit(game_weights, n_threads=self.n_threads)
        hoa = ConditionalHOAModel(
            r.hoa.pooling_strength, r.hoa.contextual, r.hoa.history_years
        ).fit(self.hoa_frame, game_weights)
        if hoa.outcomes != r.hoa.outcomes:
            raise ValueError("A frozen outcome vocabulary changed during refitting")
        transitions = self.transition_data.refit(
            game_weights, prior_strength=r.transitions.prior_strength
        )
        metadata = {"refit": dict(self.metadata), "draw_index": draw_index}
        return ModelBundle(win, hoa, transitions, metadata)


def prepare_frozen_refitter(bundle, development, *, n_threads=None, progress=None):
    return PreparedFrozenRefitter(bundle, development, n_threads=n_threads, progress=progress)


def refit_frozen_models(bundle, development, game_weights, *, n_threads=None, progress=None):
    """Convenience refit; reuse prepare_frozen_refitter for repeated draws."""
    return prepare_frozen_refitter(
        bundle, development, n_threads=n_threads, progress=progress
    ).refit(game_weights)
