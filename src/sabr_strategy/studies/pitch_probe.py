"""Descriptive two-strike vs earlier swings. This is not an action effect.
Use every recorded swing with valid pitch context, regardless of bat tracking.
Balance within year and hitter. Fixed match and game-block intervals for Miss and In play.
"""

from pathlib import Path
import os
import numpy as np
import pandas as pd
from sabr_strategy.capacity import (
    MISSES,
    SWINGS,
    _prepare_context,
    _quantile_edges,
    _standardized_difference,
    effective_sample_size,
)


def main():
    global \
        allp, \
        bal, \
        boot, \
        c, \
        counts, \
        edges, \
        feature, \
        g, \
        games, \
        groups, \
        h, \
        hitter, \
        ids, \
        k, \
        keys, \
        lab, \
        level, \
        m, \
        mult, \
        out, \
        p, \
        pp, \
        r, \
        raw, \
        rng, \
        rows, \
        s, \
        score, \
        target, \
        total, \
        vals, \
        w, \
        what, \
        year, \
        yr, \
        z
    out = (
        Path(
            os.environ.get(
                "SABR_CASE_ROOT", str(Path(__file__).resolve().parents[3] / "work/case_study")
            )
        )
        / "output"
    )
    out.mkdir(exist_ok=True)
    p = pd.concat(
        [pd.read_parquet(f"data/processed/pitches_{yr}.parquet") for yr in (2024, 2025)],
        ignore_index=True,
    )
    p = p[p.reference_game_accepted.eq(True) & p.game_type.eq("R")].copy()
    p["season"] = pd.to_datetime(p.analysis_game_date).dt.year
    assert not p.duplicated(["game_pk", "at_bat_number", "pitch_number"]).any()
    rows = []
    for hitter, allp in p.groupby("hitter_name"):
        edges = {
            m: _quantile_edges(allp[allp.season == 2024][m])
            for m in ["release_speed", "pfx_x", "pfx_z"]
        }
        for year, pp in allp.groupby("season"):
            z = _prepare_context(pp, edges)
            raw = z[z.description.isin(SWINGS)]
            g = raw[raw.context_valid].copy()
            g["two"] = g.strikes.eq(2).astype(int)
            keys = ["context_bin", "two"]
            counts = g.groupby(keys, sort=False).size().unstack(fill_value=0)
            target = counts.min(axis=1)
            g["target"] = g.context_bin.map(target)
            g["w"] = g.target / g.groupby(keys, sort=False).two.transform("size")
            g = g[g.target >= 2].copy()
            g["miss"] = g.description.isin(MISSES).astype(float)
            g["inplay"] = g.description.eq("hit_into_play").astype(float)
            g["foul_or_tip"] = 1 - g.miss - g.inplay
            g["observed_hr"] = g.events.eq("home_run").fillna(False).astype(float)
            g["ev"] = g.launch_speed.where(g.inplay.eq(1))
            r = {
                "hitter": hitter,
                "year": int(year),
                "matched_games": int(g.game_pk.nunique()),
                "matched_bins": int(g.context_bin.nunique()),
            }
            groups = [g[g.two == k] for k in (0, 1)]
            for lab, h in zip(["early", "two"], groups):
                r[lab + "_matched_swings"] = len(h)
                r[lab + "_ess"] = effective_sample_size(h.w)
                r[lab + "_coverage"] = len(h) / len(
                    raw[raw.count_group == ("early" if lab == "early" else "two_strike")]
                )
            bal = []
            for feature in ["relative_x", "relative_z", "release_speed", "pfx_x", "pfx_z"]:
                s = _standardized_difference(
                    *[h[feature].to_numpy(float) for h in groups],
                    *[h.w.to_numpy(float) for h in groups],
                )
                bal.append(abs(s) if s is not None else np.inf)
            r["max_abs_smd"] = max(bal)
            r["diagnostic_support"] = (
                max(bal) <= 0.25
                and min(r["early_coverage"], r["two_coverage"]) >= 0.3
                and (min(r["early_ess"], r["two_ess"]) >= 30)
                and (r["matched_games"] >= 10)
            )
            games, ids = pd.factorize(g.game_pk, sort=True)
            rng = np.random.default_rng(20261218 + int(pp.batter.iloc[0]) + int(year))
            mult = rng.multinomial(len(ids), np.ones(len(ids)) / len(ids), size=1000)
            for what in ["miss", "inplay", "foul_or_tip", "ev", "observed_hr"]:
                vals = []
                boot = []
                for level in (0, 1):
                    w = g.w.to_numpy() * g.two.eq(level).to_numpy() * g[what].notna().to_numpy()
                    total = np.bincount(games, weights=w)
                    score = np.bincount(games, weights=w * g[what].fillna(0).to_numpy(float))
                    vals.append(float(score.sum() / total.sum()))
                    boot.append(mult @ score / (mult @ total))
                r[what + "_early"], r[what + "_two"] = vals
                r[what + "_diff"] = vals[1] - vals[0]
                if what in ["miss", "inplay", "ev"]:
                    r[what + "_p05"], r[what + "_p95"] = np.quantile(
                        boot[1] - boot[0], [0.05, 0.95]
                    )
            r["inplay_missing_ev"] = int((g.inplay.eq(1) & g.ev.isna()).sum())
            assert abs(sum((r[k + "_diff"] for k in ("miss", "inplay", "foul_or_tip")))) < 1e-10
            rows.append(r)
    p = pd.DataFrame(rows)
    c = pd.read_csv("results/capacity.csv").set_index("hitter_name")
    p["repo_confirmed"] = p.hitter.map(c.validation_direction_confirmed)
    p.to_csv(out / "matched_swing_diagnostics.csv", index=False)
    print(
        p.loc[
            p.repo_confirmed,
            [
                "hitter",
                "year",
                "early_ess",
                "two_ess",
                "diagnostic_support",
                "miss_diff",
                "miss_p05",
                "miss_p95",
                "inplay_diff",
                "foul_or_tip_diff",
                "ev_diff",
            ],
        ]
        .round(4)
        .to_string(index=False)
    )
    print("Support:", p.diagnostic_support.sum(), "of", len(p))
    print(p.groupby("year")[["miss_diff", "inplay_diff", "foul_or_tip_diff", "ev_diff"]].median())
