"""Recorded-assignment practice randomization and intention-to-treat analysis."""

import numpy as np
import pandas as pd
from scipy.stats import t


def assign(frame, seed=20261221):
    """Balanced randomized order within player/session/count/pitch-design blocks."""
    keys = ["player", "session", "count", "pitch_design"]
    if frame.pitch_id.duplicated().any() or frame[keys + ["pitch_id"]].isna().any().any():
        raise ValueError("Complete unique trial identities are required")
    out = frame.copy()
    rng = np.random.default_rng(seed)
    if frame.empty:
        raise ValueError("No scheduled trials")
    assigned = np.empty(len(out), dtype=int)
    for indices in out.groupby(keys, sort=True, observed=True).indices.values():
        n = len(indices)
        if n < 2:
            raise ValueError("A block needs at least two pitches before assignment")
        labels = np.arange(n) % 2
        if n % 2:
            labels[-1] = rng.integers(2)
        rng.shuffle(labels)
        assigned[indices] = labels
    out["assigned_instruction"] = assigned
    return out


def analyze(frame, outcome="fair_contact"):
    """Block fixed-effect linear contrast with session-cluster uncertainty.

    All assigned pitches are retained. Missing outcomes return unresolved ITT;
    compliance never filters the analysis. This estimates a practice effect.
    """
    if frame.pitch_id.duplicated().any() or not frame.assigned_instruction.isin([0, 1]).all():
        raise ValueError("Invalid trial assignment")
    keys = ["player", "session", "count", "pitch_design"]
    if frame.empty or frame[keys + ["pitch_id"]].isna().any().any():
        raise ValueError("Complete trial and block identifiers required")
    if frame.groupby(keys, observed=True).assigned_instruction.nunique().lt(2).any():
        raise ValueError("Each recorded block must contain both assignments")
    if frame[outcome].isna().any():
        return {
            "status": "unresolved_missing_outcomes",
            "assigned_pitches": len(frame),
            "missing_outcomes": int(frame[outcome].isna().sum()),
            "itt_effect": None,
        }
    block, _ = pd.factorize(
        pd.MultiIndex.from_frame(frame[["player", "session", "count", "pitch_design"]])
    )
    y = frame[outcome].to_numpy(float)
    if not np.isfinite(y).all():
        raise ValueError("Finite measured outcomes are required")
    # Frisch-Waugh-Lovell residualization exactly removes block intercepts.
    treatment = frame.assigned_instruction.to_numpy(float)
    counts = np.bincount(block)
    dx = treatment - (np.bincount(block, weights=treatment) / counts)[block]
    dy = y - (np.bincount(block, weights=y) / counts)[block]
    denominator = float(dx @ dx)
    if denominator <= 0:
        raise ValueError("Assignment has no within-block contrast")
    beta = float(dx @ dy / denominator)
    residual = dy - beta * dx
    codes, unique = pd.factorize(pd.MultiIndex.from_frame(frame[["player", "session"]]))
    if len(unique) < 2:
        raise ValueError("At least two independent sessions are required")
    scores = np.bincount(codes, weights=dx * residual)
    se = float(np.sqrt((scores @ scores) * len(unique) / (len(unique) - 1)) / denominator)
    critical = t.ppf(0.975, len(unique) - 1)
    return {
        "status": "complete_itt",
        "assigned_pitches": len(frame),
        "sessions": len(unique),
        "itt_effect": beta,
        "cluster_se": se,
        "lower": float(beta - critical * se),
        "upper": float(beta + critical * se),
        "estimand": "assigned_instruction_effect_in_recorded_practice_population",
    }


def simulate_power(
    *,
    players,
    sessions_per_player,
    pitches_per_session,
    baseline_rate,
    effect,
    adherence,
    session_sd,
    replicates=200,
    seed=42,
):
    """Design simulation; all event/adherence/correlation assumptions are inputs."""
    if (
        min(players, sessions_per_player, pitches_per_session, replicates) < 2
        or not 0 < baseline_rate < 1
        or not 0 <= adherence <= 1
        or session_sd < 0
        or not all(np.isfinite(v) for v in [baseline_rate, effect, adherence, session_sd])
        or not -1 <= effect <= 1
    ):
        raise ValueError("Invalid design assumptions")
    rng = np.random.default_rng(seed)
    reject = []
    for rep in range(replicates):
        n = players * sessions_per_player * pitches_per_session
        d = pd.DataFrame(
            {
                "pitch_id": np.arange(n),
                "player": np.repeat(np.arange(players), sessions_per_player * pitches_per_session),
                "session": np.tile(
                    np.repeat(np.arange(sessions_per_player), pitches_per_session), players
                ),
                "count": "1-1",
                "pitch_design": "declared",
            }
        )
        d = assign(d, seed + rep)
        shock = np.repeat(
            rng.normal(0, session_sd, players * sessions_per_player), pitches_per_session
        )
        delivered = d.assigned_instruction.to_numpy() * rng.binomial(1, adherence, n)
        p = np.clip(baseline_rate + shock + effect * delivered, 0, 1)
        d["fair_contact"] = rng.binomial(1, p)
        r = analyze(d)
        reject.append(r["lower"] > 0 or r["upper"] < 0)
    return {
        "power": float(np.mean(reject)),
        "simulation_mc_se": float(np.std(reject, ddof=1) / np.sqrt(replicates)),
        "replicates": replicates,
        "assigned_pitches_per_trial": n,
        "practice_only": True,
    }


def build_practice_design(root, out):
    from pathlib import Path
    import json

    root, out = Path(root), Path(out)
    config = json.loads((root / "configs/practice.json").read_text())
    rows = []
    for sessions in config["sessions_per_player_grid"]:
        for effect in config["effect_grid"]:
            arguments = {
                k: config[k]
                for k in [
                    "players",
                    "pitches_per_session",
                    "baseline_rate",
                    "adherence",
                    "session_sd",
                    "replicates",
                    "seed",
                ]
            }
            results = simulate_power(sessions_per_player=sessions, effect=effect, **arguments)
            rows.append(
                {
                    **arguments,
                    "sessions_per_player": sessions,
                    "delivered_effect_assumption": effect,
                    **results,
                }
            )
    pd.DataFrame(rows).to_csv(out / "practice_power.csv", index=False)
    candidates = pd.read_csv(out / "pathway_support.csv")
    candidates = candidates[
        candidates.action_id.eq(config["instruction"]) & candidates.half_window_replication
    ]
    candidates.to_csv(out / "practice_candidates.csv", index=False)
