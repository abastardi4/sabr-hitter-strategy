"""Absorbing 12-count process for explicitly supplied pitch-response laws."""

import numpy as np

COUNTS = tuple((balls, strikes) for balls in range(4) for strikes in range(3))
EVENTS = ("ball", "called_strike", "miss", "foul", "hbp", "fair")
TERMINALS = ("strikeout", "walk", "hit_by_pitch", "fair_contact")


def absorb(pitch_probabilities):
    """Solve all foul loops exactly; no pitch-law or causal effect is inferred."""
    p = np.asarray(pitch_probabilities, dtype=float)
    if (
        p.shape != (12, 6)
        or not np.isfinite(p).all()
        or (p < 0).any()
        or not np.allclose(p.sum(axis=1), 1, rtol=0, atol=1e-12)
    ):
        raise ValueError("Each count needs a complete six-event pitch simplex")
    q = np.zeros((12, 12))
    r = np.zeros((12, 4))
    ix = {c: i for i, c in enumerate(COUNTS)}
    for i, (b, s) in enumerate(COUNTS):
        for event, mass in zip(EVENTS, p[i]):
            if event == "hbp":
                r[i, 2] += mass
            elif event == "fair":
                r[i, 3] += mass
            elif event == "ball":
                if b == 3:
                    r[i, 1] += mass
                else:
                    q[i, ix[b + 1, s]] += mass
            elif event == "foul":
                q[i, ix[b, min(2, s + 1)]] += mass
            elif s == 2:
                r[i, 0] += mass
            else:
                q[i, ix[b, s + 1]] += mass
    try:
        answer = np.linalg.solve(np.eye(12) - q, r)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Pitch process is not absorbing") from exc
    if (
        not np.isfinite(answer).all()
        or (answer < -1e-12).any()
        or not np.allclose(answer.sum(axis=1), 1, rtol=0, atol=1e-10)
    ):
        raise ValueError("Pitch process does not fully absorb")
    return answer
