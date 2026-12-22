"""Self-contained explorer data packing and generation."""

import json
from pathlib import Path
import pandas as pd


def build_explorer(prices, destination, scientific_directory):
    fields = [
        "query_id",
        "hitter_name",
        "inning",
        "bottom",
        "score_diff",
        "outs",
        "bases",
        "throws",
        "population",
        "p_k",
        "p_hr",
        "scheduled",
        "automatic_runner",
        "home_bats_first",
    ]
    base = prices[prices.replacement.eq("ordinary")][fields].copy()
    for replacement in ["ordinary", "air", "ground"]:
        cols = [
            "query_id",
            "k_benefit_wp",
            "hr_cost_wp",
            "contrast_supported",
            "half_p1_k_benefit",
            "half_p1_hr_cost",
            "half_mean_runs_k_benefit",
            "half_mean_runs_hr_cost",
            "neutral_k_benefit",
            "neutral_hr_cost",
        ]
        p = prices[prices.replacement.eq(replacement)][cols].rename(
            columns={c: replacement + "_" + c for c in cols if c != "query_id"}
        )
        base = base.merge(p, on="query_id", validate="one_to_one")
    data = {
        "columns": list(base),
        "rows": json.loads(base.to_json(orient="values", double_precision=14)),
    }
    evidence = pd.read_csv(Path(scientific_directory) / "pathway_support.csv")
    data["evidence"] = json.loads(evidence.to_json(orient="records"))
    template = Path(__file__).with_name("explorer.html").read_text()
    Path(destination).write_text(
        template.replace("__DATA__", json.dumps(data, separators=(",", ":")).replace("</", "<\\/"))
    )
