"""Refresh the guide's numerical tables, or fail on drift without changing any file."""

import argparse
from pathlib import Path
import re

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs/COMPLETE_EXPLAINER.md"
RESULTS = ROOT / "results/strategy-v7"


def table(headings, rows):
    def line(values):
        return "| " + " | ".join(map(str, values)) + " |"

    return "\n".join(
        [line(headings), line(["---"] + ["---:"] * (len(headings) - 1)), *map(line, rows)]
    )


def check(condition, message):
    if not condition:
        raise ValueError(message)


def tables():
    cases = pd.read_csv(RESULTS / "case_decision_matrix.csv").set_index("query_id")
    small, large = "passes_strict_all12_2pp", "passes_strict_all12_4pp"
    repeat = "dev_2024_repeated_shorter_flatter"
    eligible = cases[large] & cases[repeat]
    check(
        cases.index.is_unique
        and len(cases) == 648
        and cases.hitter_name.nunique() == 27
        and cases.groupby(["hitter_name", "state_family", "throws"]).size().eq(1).all(),
        "Incomplete comparison grid",
    )
    check(
        set(cases.throws) == {"L", "R"} and cases.state_family.nunique() == 12,
        "Unexpected matchups",
    )
    check(
        eligible.equals(cases.case_decision.eq("consider_wca_conditional")),
        "Practice shortlist changed",
    )
    stress = pd.read_csv(RESULTS / "case_candidate_joint_stress.csv")
    joint = stress[
        (stress.dose == "4_1")
        & (stress.forecast == "calibrated")
        & (stress.denominator == "conditional_nonibb")
        & (stress.weak_share == 0.25)
        & (stress.bb_loss == 0.005)
        & (stress.attempt_cost_wp == 0.0005)
    ].set_index("query_id")
    check(joint.index.is_unique, "Duplicate stress result")
    std = joint[joint.population == "standardized"]
    actual = joint[joint.population == "actual"]
    check(set(std.index) == set(cases.index[eligible]), "Unexpected stress-test denominator")
    check(
        set(std.index[std.strict]) == set(cases.index[cases.combined_stress_4pp_strict_pass]),
        "Stress survivors changed",
    )
    check(
        len(actual) == 4
        and list(actual.index[actual.strict]) == ["TBA202506300:068"]
        and round(100 * actual[actual.strict].min_wp.item(), 3) == 0.348,
        "Review historical example",
    )
    check(
        std.loc[std.strict].index.str.contains(":tied_last_double_play_risk:").sum() == 11,
        "Review first-and-third headline",
    )
    check(cases.loc[eligible, "hitter_name"].nunique() == 6, "Review swing evidence")
    check(cases.actual_2025_comparable_starts_hand.sum() == 67, "Review comparable starts")
    turns = pd.read_parquet(
        RESULTS.parent / "decisions_2025.parquet",
        columns=[
            "inning",
            "scheduled",
            "bottom",
            "score_diff",
            "outs",
            "bases",
            "pitchless_intentional_walk",
        ],
    )
    third = turns[(turns.outs == 1) & (turns.bases >= 4)]
    tied = third[(third.inning >= third.scheduled) & (third.bottom == 1) & (third.score_diff == 0)]
    check(
        len(turns) == 17204
        and len(third) == 586
        and tied.bases.value_counts().to_dict() == {4: 5, 5: 5, 6: 3, 7: 2}
        and tied.pitchless_intentional_walk.sum() == 6,
        "Review 2025 opportunity counts",
    )
    cases = cases.copy()
    cases["tested"] = eligible
    cases["survived"] = cases.index.isin(std.index[std.strict])
    check(
        tuple(cases[[small, large, "tested", "survived", "passes_strict_all12_uniform_4pp"]].sum())
        == (8, 144, 31, 15, 52),
        "Review headline counts",
    )
    for size in (2, 4):
        check(cases[f"passes_strict_zero_all12_{size}pp"].sum() == 321, "Review break-even text")

    def counts(group):
        n = int(group.tested.sum())
        return [
            int(group[small].sum()),
            int(group[large].sum()),
            n,
            int(group.survived.sum()) if n else "—",
        ]

    states = []
    for _, g in cases.groupby("state_family"):
        situation = g[["bottom", "inning", "batting_score_diff", "outs", "bases"]].drop_duplicates()
        check(len(situation) == 1 and len(g) == 54, "Invalid state definition")
        bottom, inning, score, outs, bases = situation.iloc[0]
        label = (
            f"{'Bottom' if bottom else 'Top'} {inning}, "
            + {0: "tied", -1: "down one", -2: "down two"}[score]
        )
        runners = {0: "Empty", 2: "2nd", 4: "3rd", 5: "1st and 3rd", 6: "2nd and 3rd"}[bases]
        states.append([label, outs, runners, *counts(g)])
    states.sort(key=lambda r: (-r[4], r[0], r[1], r[2]))
    yield (
        "states",
        table(["Situation", "Outs", "Runners", "Small", "Large", "Tested", "Passed"], states),
    )
    shortlist = []
    for player, g in cases[eligible].groupby("hitter_name"):
        row = [player]
        for state in (
            "tied_last_double_play_risk",
            "tied_last_runner_second_third",
            "tied_last_runner_third",
            "down_one_last_double_play_risk",
        ):
            subset = g[g.state_family == state]
            hands = sorted(subset.loc[subset.survived, "throws"])
            row.append(" and ".join(hands) if hands else ("None" if len(subset) else "—"))
        shortlist.append(row)
    yield (
        "shortlist",
        table(
            [
                "Hitter",
                "Tied, 1st and 3rd",
                "Tied, 2nd and 3rd",
                "Tied, 3rd alone",
                "Down one, 1st and 3rd",
            ],
            shortlist,
        ),
    )
    players = []
    for name, g in cases.groupby("hitter_name"):
        check(g[repeat].nunique() == 1 and len(g) == 24, "Invalid player row")
        evidence = "—"
        if g[repeat].all():
            evidence = "Confirmed" if g.eval_2025_direction_confirmed.all() else "Provisional"
        players.append([name, evidence, *counts(g)])
    yield (
        "players",
        table(["Hitter", "Swing pattern", "Small", "Large", "Tested", "Passed"], players),
    )
    examples = pd.read_csv(RESULTS / "full_distributions_examples.csv")
    worked = []
    for label, state in [
        ("Tied", "tied_last_runner_third"),
        ("Down two", "down_two_last_runner_third"),
    ]:
        qid = f"671732:{state}:R"
        pair = examples[
            (examples.query_id == qid) & (examples.replacement == "ordinary")
        ].set_index("policy")
        check(pair.index.is_unique, "Duplicate example")
        change = pair.loc["WCA_4_1", "wp"] - pair.loc["HOA", "wp"]
        check(
            round(100 * change, 3) == (0.820 if label == "Tied" else -0.198),
            "Review worked example",
        )
        check(not cases.loc[qid, large], "Review Butler classification")
        for policy, title in [("HOA", "Usual"), ("WCA_4_1", "More contact")]:
            x = pair.loc[policy]
            check(abs(x.p0 + x.p1 + x.p2plus - 1) < 1e-10, "Run probabilities do not sum to 1")
            gain = 100 * (x.wp - pair.loc["HOA", "wp"])
            worked.append(
                [
                    label,
                    title,
                    *[f"{100 * v:.2f}%" for v in (x.p0, x.p1, x.p2plus)],
                    f"{100 * x.wp:.3f}%",
                    f"{gain:+.3f} pp".replace("-", "−") if policy != "HOA" else "—",
                ]
            )
    yield (
        "butler",
        table(["Score", "Approach", "0 runs", "1 run", "2+ runs", "Win chance", "Change"], worked),
    )
    validation = pd.read_csv(RESULTS / "decision_slice_validation.csv")
    sample = validation[validation.validation_family == "win_continuation_2025"].set_index(
        "slice_name"
    )
    losses = []
    for key, label in [
        ("all", "All turns"),
        ("late_close", "Late and close"),
        ("extras", "Extra innings"),
    ]:
        x = sample.loc[key]
        losses.append(
            [label, f"{int(x.n):,}", f"{x.tree_log_loss:.5f}", f"{x.stationary_log_loss:.5f}"]
        )
    yield (
        "loss",
        table(["2025 sample", "Turns", "Learned win model", "Historical inning model"], losses),
    )
    targets = cases[cases[small] & cases[repeat]]
    ids = ["665833:tied_last_double_play_risk:R", "666969:tied_last_runner_second_third:R"]
    check(set(targets.index) == set(ids), "Review practice targets")
    practice = []
    for qid, runners in zip(ids, ["First and third", "Second and third"], strict=True):
        x = targets.loc[qid]
        practice.append(
            [
                x.hitter_name,
                runners,
                f"{x.worst_net_wp_2pp_pp:+.3f} pp",
                f"{x.low_dose_2pp_cal_nonibb_min_wp_pp:+.3f} pp",
            ]
        )
    yield (
        "practice",
        table(
            [
                "Player",
                "Runners",
                "Small change, worst gain",
                "After recalibration and intentional-walk adjustment",
            ],
            practice,
        ),
    )
    scenarios = [
        ("Baseline", "frozen", "unconditional", 0, 0, 0),
        ("Weaker contact", "frozen", "unconditional", 0.25, 0, 0),
        ("Fewer walks and an attempt cost", "frozen", "unconditional", 0, 0.005, 0.0005),
        ("Both preceding changes", "frozen", "unconditional", 0.25, 0.005, 0.0005),
        ("Recalibration and intentional walks", "calibrated", "conditional_nonibb", 0, 0, 0),
        ("All changes together", "calibrated", "conditional_nonibb", 0.25, 0.005, 0.0005),
    ]
    rows = []
    for label, forecast, denom, weak, bb, cost in scenarios:
        s = stress[
            (stress.dose == "4_1")
            & (stress.forecast == forecast)
            & (stress.denominator == denom)
            & (stress.weak_share == weak)
            & (stress.bb_loss == bb)
            & (stress.attempt_cost_wp == cost)
        ]
        check(
            len(s) == len(joint) and set(s.query_id) == set(joint.index),
            "Stress populations differ",
        )
        n = s.groupby("population").strict.sum()
        rows.append([label, n["standardized"], n["actual"]])
    yield "stress", table(["Assumptions", "Standardized (31)", "Historical (4)"], rows)


def refreshed(text):
    for name, body in tables():
        start, end = f"<!-- {name} -->", f"<!-- /{name} -->"
        text, n = re.subn(
            f"{start}.*?{end}", lambda _: f"{start}\n\n{body}\n\n{end}", text, flags=re.S
        )
        check(n == 1, f"Missing or duplicate table {name}")
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Update only the marked tables")
    args = parser.parse_args()
    old = GUIDE.read_text(encoding="utf-8")
    new = refreshed(old)
    if args.write:
        GUIDE.write_text(new, encoding="utf-8")
    else:
        check(
            new == old,
            "Guide tables differ from saved results. Review the source and rerun with --write.",
        )
    print("Verified Butler comparison, 648 matchups, 27 hitters and 35 stress cases.")
