"""Contrast-only transport audit of the frozen point fit. Run from repo root after refit.py."""

import json
from collections import Counter
from functools import lru_cache
from pathlib import Path
import os
import joblib
import numpy as np
import pandas as pd
from sabr_strategy.engine import State, advance
from sabr_strategy.models import NONCONTACT, STATE_COLUMNS, UnsupportedTransition, state_from_row
from sabr_strategy.pipeline import Reference


@lru_cache(None)
def law(o, b, margin, key):
    canon = (
        State(9, True, margin, o, b, 9, False)
        if margin is not None
        else State(1, False, 0, o, b, 9, False)
    )
    try:
        return model.transitions.conditional_branches(canon, key)
    except UnsupportedTransition:
        return None


def branches(s, idx):
    margin = (
        (1 - 2 * int(s.home_bats_first)) * s.d if s.bottom and s.inning >= s.scheduled else None
    )
    for j in np.where((probs[idx] > 0).any(0))[0]:
        yield (j, law(s.outs, s.bases, margin, Q.columns[j]))


def late(s, idx):
    return s.inning >= 8 and abs(s.d) <= 3 or idx[-1] >= len(d)


def main():
    global \
        N, \
        Q, \
        _, \
        a, \
        active, \
        alt, \
        anyrun, \
        arr, \
        b, \
        br, \
        bs, \
        c, \
        col, \
        contact, \
        ct, \
        d, \
        df, \
        discrepancy, \
        dv, \
        end, \
        err, \
        f, \
        fields, \
        grid, \
        groups, \
        has_missing, \
        held, \
        home, \
        i, \
        idx, \
        j, \
        k, \
        lg, \
        m, \
        masks, \
        masses, \
        missing, \
        model, \
        neutral, \
        nf, \
        nxt, \
        one, \
        out, \
        outcols, \
        primary, \
        probs, \
        r, \
        recipient, \
        ref, \
        refa, \
        refit_q, \
        rem, \
        rows, \
        s, \
        scen, \
        states, \
        std, \
        term, \
        true, \
        type_, \
        use, \
        v, \
        vals, \
        weak
    out = (
        Path(
            os.environ.get(
                "SABR_CASE_ROOT", str(Path(__file__).resolve().parents[3] / "work/case_study")
            )
        )
        / "output"
    )
    model = joblib.load(out / "local_fit.joblib")
    ref = Reference(model)
    neutral = json.load(open("results/neutral_run_values.json"))["values"]
    d = (
        pd.read_parquet("results/decisions_2025.parquet")
        .query("eligible_start")
        .reset_index(drop=True)
    )
    std = pd.read_parquet("results/queries.parquet")
    d["query_id"] = d.turn_id
    use = list(STATE_COLUMNS) + [
        "query_id",
        "hitter_name",
        "batter_id",
        "pitcher_id",
        "throws",
        "bats",
        "game_date",
    ]
    df = pd.concat([d[use], std[use]], ignore_index=True)
    refit_q = model.hoa.predict_proba(df)
    held = (
        pd.read_parquet("results/hoa_predictions_2025.parquet").set_index("turn_id").loc[d.turn_id]
    )
    held = held[["p_" + c for c in refit_q.columns]].copy()
    held.columns = refit_q.columns
    br = pd.read_parquet("results/branch_values.parquet")
    br["class_id"] = br.outcome + "|" + br.contact_type
    grid = (
        br.groupby(["query_id", "class_id"])
        .p.sum()
        .unstack(fill_value=0)
        .reindex(index=std.query_id, columns=refit_q.columns, fill_value=0.0)
    )
    Q = pd.concat([held, grid], ignore_index=True)
    assert np.allclose(Q.sum(axis=1), 1, atol=1e-12, rtol=0)
    print(
        "Max absolute natural-class refit gap vs archived factual rows",
        np.max(abs((Q - refit_q).iloc[: len(d)].to_numpy())),
        flush=True,
    )
    assert np.array_equal(Q.to_numpy() > 0, refit_q.to_numpy() > 0)
    primary = np.array([k.split("|")[0] for k in Q.columns])
    type_ = np.array([k.split("|")[1] for k in Q.columns])
    contact = ~np.isin(primary, list(NONCONTACT | {"home_run"}))
    weak = np.isin(
        primary, ["out", "fielders_choice", "grounded_into_double_play", "other_double_play"]
    ) & np.isin(type_, ["ground_ball", "popup", "unknown"])
    masks = {
        "k": primary == "strikeout",
        "h": primary == "home_run",
        "c": contact,
        "b": primary == "walk",
        "w": weak,
        "g": primary == "grounded_into_double_play",
        "sf": primary == "sac_fly",
        "nb": contact & ~np.char.startswith(type_, "bunt"),
    }
    active = contact | masks["k"] | masks["h"] | masks["b"]
    states = [state_from_row(r) for r in df.to_dict("records")]
    groups = {}
    for i, s in enumerate(states):
        groups.setdefault(s, []).append(i)
    probs = Q.to_numpy()
    print(len(df), "rows,", len(groups), "states", flush=True)
    N = {}
    missing = Counter()
    for s, idx in groups.items():
        for j, bs in branches(s, idx):
            if bs is None:
                missing[Q.columns[j]] += int((probs[idx, j] > 0).sum())
                if active[j]:
                    raise ValueError((s, Q.columns[j]))
                continue
            if active[j]:
                for b in bs:
                    nxt, term, _ = advance(s, b)
                    if nxt is not None:
                        N[nxt] = None
    print("Unsupported unchanged classes", missing, "successors", len(N), flush=True)
    nf = pd.DataFrame(
        [
            dict(
                inning=s.inning,
                bottom=s.bottom,
                score_diff=s.d,
                outs=s.outs,
                bases=s.bases,
                scheduled=s.scheduled,
                automatic_runner=s.auto,
                home_bats_first=s.home_bats_first,
                game_date="2025-01-01",
            )
            for s in N
        ]
    )
    N = dict(zip(N, model.win.predict_home(nf)))
    fields = ["wp", "one", "any", "er", "rv", "turn1", "preempted", "league"]
    arr = {k: np.full((len(df), len(fields)), np.nan) for k in masks}
    masses = {k: probs[:, m].sum(1) for k, m in masks.items()}
    has_missing = np.zeros(len(df), bool)
    for s, idx in groups.items():
        vals = np.zeros((len(Q.columns), len(fields)))
        alt = late(s, idx)
        for j, bs in branches(s, idx):
            if bs is None:
                has_missing[idx] |= probs[idx, j] > 0
                continue
            if not active[j]:
                continue
            for b in bs:
                nxt, term, end = advance(s, b)
                home = N[nxt] if term is None else term
                lg = (ref.league_win(nxt) if term is None else term) if alt else np.nan
                if not s.batting_home:
                    home, lg = (1 - home, 1 - lg)
                rem = None if end else ref.remaining(nxt)
                one = (
                    float(b.runs == 1)
                    if end
                    else rem.probability(1 - b.runs)
                    if b.runs <= 1
                    else 0.0
                )
                anyrun = 1.0 if b.runs else 0.0 if end else rem.p_at_least_one
                vals[j] += b.p * np.array(
                    [
                        home,
                        one,
                        anyrun,
                        b.runs + (0.0 if end else rem.expected_runs),
                        neutral[b.outcome],
                        float(b.runs == 1),
                        float(not b.completes_pa),
                        lg,
                    ]
                )
        for k, m in masks.items():
            rows = [i for i in idx if masses[k][i] > 0]
            arr[k][rows] = probs[rows][:, m] @ vals[m] / masses[k][rows, None]
    assert np.all(masses["k"] >= 0.02) and np.all(masses["h"] >= 0.005)
    assert (has_missing[: len(d)] == ~d.value_model_supported.to_numpy()).all() and (
        not has_missing[len(d) :].any()
    )
    outcols = {k + "_mass": v for k, v in masses.items()}
    for k, v in arr.items():
        for j, f in enumerate(fields):
            outcols[k + "_" + f] = v[:, j]
    for k, recipient in [
        ("declared", arr["c"]),
        ("weak", arr["w"]),
        ("gdp", np.where(np.isnan(arr["g"]), arr["w"], arr["g"])),
    ]:
        dv = 0.02 * (recipient - arr["k"]) + 0.005 * (arr["c"] - arr["h"])
        for j, f in enumerate(fields):
            outcols[k + "_" + f] = dv[:, j]
    discrepancy = np.nanmax(abs(outcols["declared_wp"][: len(d)] - d.frozen_candidate_gain_wp))
    print("Largest absolute WP error on saved actual contrasts", discrepancy)
    assert discrepancy < 1e-10
    a = pd.read_parquet("results/action_values.parquet").set_index(["query_id", "scenario"])
    for scen, k in [
        ("declared_response", "declared"),
        ("weak_contact", "weak"),
        ("double_play_stress", "gdp"),
    ]:
        refa = a.xs(scen, level="scenario").loc[std.query_id]
        for f, col in [
            ("wp", "net_wp_gain"),
            ("rv", "neutral_value_change"),
            ("league", "alternative_league_net_gain_wp"),
            ("one", "half_p1"),
            ("any", "half_p_at_least1"),
            ("er", "half_mean_runs"),
            ("turn1", "turn_p1"),
        ]:
            true = refa[col] if col in refa else refa["candidate_" + col] - refa["baseline_" + col]
            err = np.max(abs(outcols[k + "_" + f][len(d) :] - true.to_numpy()))
            if err > 1e-10:
                raise AssertionError((k, f, err))
    print("Validated 3 standardized scenarios, 7 measures each")
    ct = pd.DataFrame(outcols, index=df.query_id)
    ct.iloc[: len(d)].to_csv(out / "actual_measures.csv")
    ct.iloc[len(d) :].to_csv(out / "standardized_measures.csv")
