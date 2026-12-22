"""Historical break-even coefficients and strict interval intersection."""

import numpy as np


def interval(wk, wh, ok, oh, rk, rh):
    # Each constraint has the form a*r + b > 0. Ratios are nonnegative.
    # wk = WP(Ck)-WP(K), wh = WP(Ch)-WP(HR), similarly for P1 and neutral runs.
    low = np.zeros_like(wk, dtype=float)
    high = np.full_like(wk, np.inf, dtype=float)
    feasible = np.ones_like(wk, dtype=bool)
    for a, b in [(wk, wh), (ok, oh), (-rk, -rh)]:
        z = np.divide(-b, a, out=np.zeros_like(a, dtype=float), where=abs(a) > 1e-12)
        low = np.where(a > 1e-12, np.maximum(low, z), low)
        high = np.where(a < -1e-12, np.minimum(high, z), high)
        feasible &= (abs(a) > 1e-12) | (b > 1e-12)
    return low, high, feasible & (low < high)


def solve(w, o, n, ck, ch):
    wk = w[..., ck] - w[..., 0]
    wh = w[..., ch] - w[..., 1]
    ok = o[..., ck] - o[..., 0]
    oh = o[..., ch] - o[..., 1]
    rk = n[..., ck] - n[..., 0]
    rh = n[..., ch] - n[..., 1]
    low, high, yes = interval(wk, wh, ok, oh, rk, rh)
    return dict(
        wp_per_k=wk,
        wp_per_hr_lost=wh,
        one_per_k=ok,
        one_per_hr_lost=oh,
        neutral_per_k=rk,
        neutral_per_hr_lost=rh,
        win_break_even=np.divide(
            -wh, wk, out=np.full_like(wk, np.nan, dtype=float), where=wk > 1e-12
        ),
        joint_lower=low,
        joint_upper=high,
        open_window=yes,
    )
