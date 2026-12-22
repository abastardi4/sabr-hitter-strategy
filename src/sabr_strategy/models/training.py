"""Training components for the frozen probability model."""

from __future__ import annotations
from .outcomes import ConditionalHOAModel
from .transitions import JointTransitionModel
from .core import MODEL_INPUT_COLUMNS, WE_FEATURES, accepted_turns, copy, pd
from .bundle import ModelBundle
from .win_probability import MonotoneWinModel
from .evaluation import (
    binary_metrics,
    monotonicity_diagnostics,
    outcome_metrics,
    successor_diagnostics,
    temporal_split_check,
    transition_diagnostics,
)


def train_models(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    *,
    n_threads=2,
    tree_iterations=120,
    refit=True,
    game_weights=None,
    progress=None,
) -> ModelBundle:
    """Select on validation, freeze settings, optionally refit through validation.

    Only after selection/refit are test labels read for evaluation. Cohort
    identity stays fixed outside this function. Each game has one partition.
    """

    def notify(message):
        if progress is not None:
            progress(message)

    train, validation, test = (
        accepted_turns(f.loc[:, [c for c in MODEL_INPUT_COLUMNS if c in f]])
        for f in (train, validation, test)
    )
    split = temporal_split_check(train, validation, test)
    win_candidates, we_scores = ({}, {})
    for family in ("logistic", "tree"):
        notify(f"Fit win candidate: {family}")
        m = MonotoneWinModel(family, max_iter=tree_iterations, n_threads=n_threads).fit(
            train, game_weights
        )
        score = binary_metrics(validation.home_win, m.predict_home(validation))
        win_candidates[family], we_scores[family] = (m, score)
    chosen_win = "logistic"
    if (
        we_scores["tree"]["log_loss"] < we_scores["logistic"]["log_loss"] - 0.0005
        and we_scores["tree"]["brier"] <= we_scores["logistic"]["brier"]
    ):
        chosen_win = "tree"
    hoa_candidates, hoa_scores = ({}, {})
    notify("Fit natural-outcome candidate sufficient statistics")
    platoon = ConditionalHOAModel(100.0, False).fit(train, game_weights)
    contextual_model = ConditionalHOAModel(100.0, True).fit(train, game_weights)
    for contextual, strength in ((False, 100.0), (True, 30.0), (True, 100.0), (True, 300.0)):
        key = f"{('context' if contextual else 'platoon')}_{int(strength)}"
        candidate = copy(contextual_model if contextual else platoon)
        candidate.pooling_strength = strength
        hoa_candidates[key] = candidate
        hoa_scores[key] = outcome_metrics(candidate, validation)
    chosen_hoa = "platoon_100"
    for key, score in hoa_scores.items():
        best = hoa_scores[chosen_hoa]
        if score["log_loss"] is not None and (
            best["log_loss"] is None
            or (score["log_loss"] < best["log_loss"] - 0.0005 and score["brier"] <= best["brier"])
        ):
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
    win = (
        MonotoneWinModel(chosen_win, max_iter=tree_iterations, n_threads=n_threads).fit(
            training, game_weights
        )
        if refit
        else win_candidates[chosen_win]
    )
    selection = hoa_candidates[chosen_hoa]
    notify(f"Fit frozen natural-outcome model through development: {chosen_hoa}")
    hoa = (
        ConditionalHOAModel(selection.pooling_strength, selection.contextual).fit(
            training, game_weights
        )
        if refit
        else selection
    )
    notify("Validate and fit complete joint transitions")
    transitions = JointTransitionModel().fit(training, game_weights)
    notify("Evaluate held-out actual-successor and joint-destination diagnostics")
    validation_transitions = (
        JointTransitionModel().fit(train, game_weights) if refit else transitions
    )
    successor_validation = successor_diagnostics(win_candidates[chosen_win], validation)
    successor_test = successor_diagnostics(win, test)
    joint_validation = transition_diagnostics(validation_transitions, validation)
    joint_test = transition_diagnostics(transitions, test)
    notify("Evaluate frozen models on final confirmation period")
    evaluation = {
        "split": split,
        "win_validation_candidates": we_scores,
        "selected_win": chosen_win,
        "hoa_validation_candidates": hoa_scores,
        "selected_hoa": chosen_hoa,
        "win_test": binary_metrics(test.home_win, win.predict_home(test)),
        "hoa_test": outcome_metrics(hoa, test),
        "win_monotonicity": monotonicity_diagnostics(win),
        "win_successor_validation": successor_validation,
        "win_successor_test": successor_test,
        "joint_transition_validation": joint_validation,
        "joint_transition_test": joint_test,
        "training_cutoff": win.cutoff,
        "refit_through_validation": refit,
        "configuration": {
            "tree_random_state": 42,
            "tree_iterations": tree_iterations,
            "n_threads": n_threads,
            "win_improvement_threshold": 0.0005,
            "hoa_improvement_threshold": 0.0005,
            "transition_prior_strength": transitions.prior_strength,
            "hoa_history_years": hoa.history_years,
            "feature_order": list(WE_FEATURES),
        },
        "test_description": "Frozen retrospective temporal confirmation; labels excluded from fitting and selection",
    }
    notify("Model bundle ready")
    return ModelBundle(win, hoa, transitions, evaluation, validation_win, validation_hoa)
