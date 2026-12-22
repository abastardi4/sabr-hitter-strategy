"""Package the price comparison as an offline interactive figure."""

from pathlib import Path
import os
import pandas as pd


def main():
    global a, cols, data, html, out, p, players, root, v
    root = Path(
        os.environ.get(
            "SABR_CASE_ROOT", str(Path(__file__).resolve().parents[3] / "work/case_study")
        )
    )
    out = root / "output"
    p = pd.read_csv(out / "state_frontiers.csv")
    v = pd.read_csv(out / "price_uncertainty.csv")
    v["era"] = "full"
    v["replacement"] = "ordinary"
    p = p.merge(v, on=["era", "state", "outs", "bases", "replacement"], how="left", validate="1:1")
    a = pd.read_csv(out / "case_hitters.csv").merge(
        pd.read_csv(out / "case_exposure.csv"), on="hitter", validate="1:1"
    )
    cols = [
        "era",
        "state",
        "outs",
        "bases",
        "replacement",
        "win_break_even",
        "joint_lower",
        "joint_upper",
        "open_window",
        "win_break_even_p5",
        "win_break_even_p95",
        "wp_per_k",
        "wp_per_hr_lost",
        "one_per_k",
        "one_per_hr_lost",
        "neutral_per_k",
        "neutral_per_hr_lost",
    ]
    data = p[cols].to_json(orient="records", double_precision=9)
    players = a.to_json(orient="records", double_precision=9)
    html = (
        (root / "explorer_template.txt")
        .read_text()
        .replace("DATA_JSON", data)
        .replace("HITTERS_JSON", players)
    )
    (root / "SABR_Tradeoffs.html").write_text(html)
