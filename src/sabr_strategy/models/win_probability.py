"""Win probability components for the frozen probability model."""

from __future__ import annotations
from .core import (
    HistGradientBoostingClassifier,
    STATE_COLUMNS,
    _require,
    _weights,
    accepted_turns,
    available_dates,
    csr_matrix,
    expit,
    minimize,
    np,
    pd,
    predecision_frame,
    threadpool_limits,
    we_features,
)


class MonotoneWinModel:
    """Smooth constrained logistic or monotone tree predictor of home victory."""

    def __init__(self, family="logistic", l2=1.0, max_iter=180, n_threads=2):
        if family not in ("logistic", "tree") or l2 < 0:
            raise ValueError("Invalid win-model configuration")
        self.family, self.l2, self.max_iter, self.n_threads = (
            family,
            float(l2),
            int(max_iter),
            int(n_threads),
        )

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
        support = {
            "innings": [int(frame.inning.min()), int(frame.inning.max())],
            "score_diff": [int(frame.score_diff.min()), int(frame.score_diff.max())],
            "n_games": int(frame.game_id.nunique()),
            "n_states": int(len(frame)),
        }
        return self._fit_arrays(
            X,
            y,
            w,
            available_dates(frame).max().isoformat(),
            frozenset(frame.game_id.astype(str).unique()),
            support,
        )

    def _fit_arrays(self, X, y, w, cutoff, training_games, support):
        if w.sum() <= 0 or np.unique(y[w > 0]).size != 2:
            raise ValueError("Both terminal winners need training support")
        self.feature_mean = np.average(X, axis=0, weights=w)
        self.feature_scale = np.sqrt(np.average((X - self.feature_mean) ** 2, axis=0, weights=w))
        self.feature_scale[self.feature_scale < 1e-10] = 1
        X = (X - self.feature_mean) / self.feature_scale
        with threadpool_limits(limits=self.n_threads):
            if self.family == "tree":
                self.model = HistGradientBoostingClassifier(
                    learning_rate=0.06,
                    max_iter=self.max_iter,
                    max_leaf_nodes=15,
                    min_samples_leaf=500,
                    l2_regularization=self.l2,
                    monotonic_cst=[1, 1, 1] + [0] * (X.shape[1] - 3),
                    early_stopping=False,
                    random_state=42,
                )
                self.model.fit(X, y.astype(int), sample_weight=w)
                self.fit_details = {
                    "iterations": int(self.model.n_iter_),
                    "early_stopping": False,
                    "random_state": 42,
                    "learning_rate": 0.06,
                    "max_leaf_nodes": 15,
                    "min_samples_leaf": 500,
                }
            else:
                weights = w / w.sum()
                penalty = self.l2 / w.sum()

                def objective(theta):
                    z = X @ theta[1:] + theta[0]
                    loss = np.dot(weights, np.logaddexp(0, z) - y * z) + 0.5 * penalty * np.dot(
                        theta[1:], theta[1:]
                    )
                    residual = weights * (expit(z) - y)
                    gradient = np.r_[residual.sum(), X.T @ residual + penalty * theta[1:]]
                    return (float(loss), gradient)

                fitted = minimize(
                    objective,
                    np.zeros(X.shape[1] + 1),
                    jac=True,
                    method="L-BFGS-B",
                    bounds=[(None, None)] + [(0, None)] * 3 + [(None, None)] * (X.shape[1] - 3),
                    options={"maxiter": max(300, self.max_iter), "ftol": 1e-10, "gtol": 1e-06},
                )
                if not fitted.success or not np.isfinite(fitted.x).all():
                    raise ValueError(f"Win model failed to converge: {fitted.message}")
                self.coefficients = fitted.x
                self.fit_details = {
                    "iterations": int(fitted.nit),
                    "objective": float(fitted.fun),
                    "score_coefficients": fitted.x[1:4].tolist(),
                }
        self.cutoff = cutoff
        self.training_support = dict(support)
        self.training_support["weighted_states"] = float(w.sum())
        self.training_games = training_games
        return self

    def predict_home(self, frame):
        f = predecision_frame(frame)
        f = f.copy()
        terminal = np.full(len(f), np.nan)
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
        f.loc[advance_half, "bases"] = np.where(
            f.loc[advance_half, "automatic_runner"]
            & (f.loc[advance_half, "inning"] > f.loc[advance_half, "scheduled"]),
            2,
            0,
        )
        live = np.isnan(terminal)
        if live.any():
            X = (we_features(f.loc[live]) - self.feature_mean) / self.feature_scale
            with threadpool_limits(limits=self.n_threads):
                values = (
                    self.model.predict_proba(X)[:, 1]
                    if self.family == "tree"
                    else expit(X @ self.coefficients[1:] + self.coefficients[0])
                )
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
        return float(
            self.predict_home(
                pd.DataFrame(
                    [
                        dict(
                            inning=state.inning,
                            bottom=state.bottom,
                            score_diff=state.d,
                            outs=state.outs,
                            bases=state.bases,
                            scheduled=state.scheduled,
                            automatic_runner=state.auto,
                            home_bats_first=getattr(state, "home_bats_first", False),
                            game_date=game_date,
                        )
                    ]
                )
            )[0]
        )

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
        self.games = tuple((str(g) for g in frame.game_id.astype(str).unique()))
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
            representatives["game_date"] = np.where(
                representatives.modern, "2020-01-01", "2019-01-01"
            )
            self.X = we_features(representatives)
            self.y = representatives.target.to_numpy(float)
            self.pattern_game_counts = csr_matrix(
                (np.ones(len(frame)), (codes, self.game_codes)),
                shape=(len(patterns), len(self.games)),
            )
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
        w = (
            np.asarray(self.pattern_game_counts @ game_w).ravel()
            if self.pattern_game_counts is not None
            else game_w[self.row_codes]
        )
        r = self.reference
        result = MonotoneWinModel(
            r.family, r.l2, r.max_iter, r.n_threads if n_threads is None else n_threads
        )
        active = frozenset((g for g, weight in zip(self.games, game_w) if weight > 0))
        support = dict(self.support)
        support["n_games"] = len(active)
        support["n_likelihood_patterns"] = len(self.y)
        if self.pattern_game_counts is None and game_weights is not None:
            multiplicities = w.astype(np.int64)
            if not np.array_equal(w, multiplicities):
                raise ValueError("Tree block resampling requires integral row multiplicities")
            positions = np.repeat(np.arange(len(w)), multiplicities)
            return result._fit_arrays(
                self.X[positions],
                self.y[positions],
                np.ones(len(positions)),
                self.cutoff,
                active,
                support,
            )
        return result._fit_arrays(self.X, self.y, w, self.cutoff, active, support)
