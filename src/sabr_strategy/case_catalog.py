"""Observed schemas and explicit producer contracts for the independent study."""

from pathlib import Path
import pandas as pd
from .data import atomic_json, sha256_file

GROUPS = {
    "historical_halves": (
        ["half_inputs"],
        "One source season and historical-half acceptance/link reconciliation",
        ["year"],
    ),
    "case_prices": (
        ["event_prices", "state_frontiers", "price_uncertainty", "continuation_prices"],
        "One era, event/state/contact-price cell or a game-resampled price summary",
        [],
    ),
    "late_check": (["late_check"], "One era and direct final-half state population", []),
    "profiles": (
        ["profile_estimates", "profile_parameters", "profile_validation"],
        "One player profile, fitted prior parameter or temporal profile scoring comparison",
        [],
    ),
    "validate_prices": (
        ["transport_validation", "shape_to_runs"],
        "One held-out population, event conditioning, metric and pricing forecast comparison",
        [],
    ),
    "one_strike": (
        [
            "continuation_after_swing",
            "swing_overlap",
            "swing_overlap_tight",
            "earlier_protection",
            "earlier_protection_tight",
        ],
        "One count continuation or hitter-year matched-swing contrast; full/tight files have separate support",
        [],
    ),
    "screens": (
        ["replication", "case_hitters", "case_exposure"],
        "One robustness screen or fixed-cohort hitter and actual exposure profile",
        [],
    ),
    "diagnostics": (
        ["leverage_calibration"],
        "One historical state split and its natural-outcome forecast calibration",
        [],
    ),
    "pitch_probe": (
        ["matched_swing_diagnostics"],
        "One hitter-year adjusted mechanical/outcome contrast",
        ["hitter", "year"],
    ),
    "challenger": (
        [
            "challenger_1_2025",
            "challenger_3_2025",
            "challenger_6_2025",
            "offsets_1_fit_2024",
            "offsets_3_fit_2024",
            "offsets_6_fit_2024",
        ],
        "One 2025 population score or a 2024-fitted ordered feature coefficient",
        [],
    ),
    "rolling_inputs": (
        ["fold_inputs"],
        "One prior-only forecast season, temporal coverage and support count",
        ["year"],
    ),
    "rolling_scores": (
        ["rolling_scores", "annual_parameters", "variant_pairs", "score_equivalence"],
        "One annual grouped forecast score, pairwise difference, offset coefficient or independent scorer agreement",
        [],
    ),
    "aggregate": (
        ["pooled_scores", "family_scores", "hitter_transfer"],
        "One turn-weighted pooled score, event calibration or season-to-season transfer benchmark",
        [],
    ),
    "pitch_validation": (
        ["pitch_models", "pitch_differences"],
        "One same-pitch temporal model score or paired forecast difference",
        [],
    ),
    "continuations": (
        ["paired_win"],
        "One season and identical held-out population comparing WE models",
        [],
    ),
    "summaries": (
        [
            "thirty_starts",
            "query_audit",
            "observed_state_audit",
            "hitter_cards",
            "sensitivity_counts",
            "uncertainty_boundary",
            "delta_ledger_2025",
        ],
        "One factual turn, standardized query, score-preserving state cell, hitter or explicit sensitivity/precision summary",
        [],
    ),
    "pitchless_check": (
        ["pitchless_summary", "walk_links"],
        "One intentional-walk linked-turn diagnostic or year/subset reconciliation",
        [],
    ),
    "opportunity_test": (
        ["opportunity_test"],
        "One prior-trained administrative-only walk risk forecast and later score",
        [],
    ),
}
KEYS = {
    "case_hitters": ["hitter"],
    "case_exposure": ["hitter"],
    "hitter_cards": ["hitter_name"],
    "delta_ledger_2025": ["turn_id"],
    "thirty_starts": ["turn_id"],
    "query_audit": ["query_id"],
    "uncertainty_boundary": ["query_id"],
    "walk_links": ["turn_id"],
    "state_frontiers": ["era", "state", "outs", "bases", "replacement"],
    "event_prices": ["era", "event", "outs", "bases"],
    "price_uncertainty": ["state", "outs", "bases"],
    "continuation_prices": ["era", "state", "end_margin"],
    "annual_parameters": ["test_year", "variant", "family", "feature_index"],
    "rolling_scores": ["test_year", "variant", "group"],
    "pooled_scores": ["group", "reference", "candidate"],
    "observed_state_audit": ["inning", "bottom", "score_diff", "outs", "bases"],
}


def case_role(stem):
    for script, (names, meaning, keys) in GROUPS.items():
        if stem in names:
            return meaning, "src/sabr_strategy/studies/" + script + ".py", KEYS.get(stem, keys)
    raise ValueError("unregistered case table " + stem)


def field_unit(name, dtype, stem=""):
    if name == "forecast_year":
        return "Calendar year of held-out forecast"
    if name in ["r", "r_p5", "r_p95"]:
        return "Ordinary K eliminated per HR sacrificed; point or game-weight percentile"
    if name.startswith("relx"):
        return "Feet, horizontal plate location reflected into hitter handedness"
    if name.startswith("relz"):
        return (
            "Unitless fraction of hitter strike-zone height: (plate_z − sz_bot)/(sz_top − sz_bot)"
        )
    if name in ["one_ess", "two_ess", "early_ess"]:
        return "Effective matched sample size; (sum weights)^2/sum squared weights"
    if stem == "family_scores" and name in ["observed", "original", "recalibrated"]:
        return "Observed or summed predicted event count in the named population"
    if stem == "opportunity_test" and name in ["observed", "predicted"]:
        return "Observed or summed predicted administrative-only IBB count"
    if (
        stem.startswith("challenger_")
        and name.endswith(("_actual", "_original", "_offset"))
        and not name.startswith(("log", "brier"))
    ):
        return "Observed or summed predicted event count in the named sample"
    if stem == "transport_validation" and name in [
        "observed",
        "forecast",
        "error",
        "error_lo",
        "error_hi",
    ]:
        return "Binary outcome rate, predicted rate or signed probability change, 0–1 scale"
    if name.startswith("posterior_"):
        return "Empirical-Bayes predictive class probability, 0–1 scale"
    if name.startswith("prior_") and name not in ["prior_scoreable"]:
        return "Historical observed event/turn count (prior fitting sample)"
    if name in ["spearman_24_vs_25"]:
        return "Unitless Spearman rank correlation"
    if stem == "hitter_transfer" and name in ["mae", "rmse", "avg_2024", "avg_2025"]:
        return "Outcome-frequency difference or error on 0–1 scale; ×100 gives percentage points"

    if dtype == "bool":
        return "Boolean indicator"
    if name in [
        "era",
        "state",
        "replacement",
        "event",
        "target",
        "subset",
        "population",
        "group",
        "sample",
        "model",
        "variant",
        "reference",
        "candidate",
        "metric",
        "forecast",
        "source",
        "name",
        "hitter",
        "hitter_name",
        "turn_id",
        "query_id",
        "family",
        "match",
        "evidence",
        "labels",
        "reason_codes",
    ] or dtype in ["str", "object", "string"]:
        return "Identifier/category or serialized diagnostic; see row meaning and producer"
    if name in ["year", "test_year", "calibration_year", "train_first", "train_last"]:
        return "Calendar year"
    if name in ["bases"]:
        return "Base bitmask: first=1, second=2, third=4"
    if name in ["outs"]:
        return "Outs before turn: 0, 1 or 2"
    if name in ["score_diff", "end_margin"]:
        return "Signed run margin; score_diff home minus away, end_margin batting team"
    if (
        name in ["joint_lower", "joint_upper", "win_break_even"]
        or name.startswith("win_break_even_")
        or name.startswith("joint_lower_")
        or name.startswith("joint_upper_")
        or name in ["hr_to_k"]
    ):
        return "Ordinary strikeout probability eliminated per home-run probability sacrificed"
    if name.startswith("log") or "log_" in name:
        return "Natural-log loss per observation or signed loss difference; lower is better"
    if name.startswith("brier") or "brier_" in name:
        return (
            "Sum-of-squared-probability error per observation or signed difference; lower is better"
        )
    if (
        name in ["standardized_runs", "remaining", "er", "rv"]
        or "neutral" in name
        or name.endswith("_er")
        or name.endswith("_rv")
    ):
        return "Runs or signed run change per indicated turn/matched swing; standardized_runs uses common 24-state weights"
    if name == "speeds":
        return "Recorded release speeds in mph, space-separated"
    if any(x in name for x in ["bat_speed", "release_speed", "launch_speed"]):
        return "Miles per hour; differences retain mph"
    if "swing_length" in name:
        return "Feet; differences retain feet"
    if "attack_angle" in name:
        return "Degrees; differences retain degrees"
    if name in ["feature_index"]:
        return "Zero-based position in the fixed 10-feature design"
    if name in ["coefficient", "alpha", "odds_intercept"]:
        return "Fitted model parameter on producer-defined likelihood/link scale"
    if name in ["expected_random_overlap", "random_overlap_ge_observed"]:
        return (
            "Expected player overlap count"
            if name.startswith("expected")
            else "Hypergeometric tail probability"
        )
    if pd.api.types.is_integer_dtype(dtype):
        return "Count or integer diagnostic; named sample, season and row scope apply"
    return "Probability/fraction or signed probability change on 0–1 scale unless the producer defines an algebraic ratio/diagnostic; never percentage points without ×100"


def build_case_catalog(root):
    root = Path(root)
    out = root / "results/case"
    tables = []
    lines = [
        "# Independent case data dictionary",
        "",
        "All tables below were regenerated from the preserved input histories using the current installed package with preserved forecast inputs. Paths are relative to the repository. Missing ratios can mean no positive slope or undefined resample; missing absolute values mean unsupported laws. A blank later-continuation contrast can mean uncomputed outside the declared late-close scope. A zero is never a replacement for missing evidence. Units apply per turn, per matched swing or per prediction according to row meaning; those denominators are not interchangeable.",
        "",
        "The machine-readable [schema and missingness inventory](../results/case/data_dictionary.json) includes sizes, SHA-256, all types, null counts, distinct counts, key validation and source paths. The [main source dictionary](../results/data_dictionary.json) additionally covers canonical histories and frozen model tables. See [Methodology](METHODOLOGY.md) for event definitions, overlapping populations and uncertainty scopes.",
        "",
    ]
    sources = list((root / "src/sabr_strategy/studies").glob("*.py"))
    for path in sorted(out.glob("*.csv")):
        frame = pd.read_csv(path)
        meaning, producer, keys = case_role(path.stem)
        if keys:
            assert not frame.duplicated(keys).any(), (path, keys)
        consumers = [
            p.relative_to(root).as_posix()
            for p in sources
            if path.name in p.read_text() or ('"' + path.stem + '"') in p.read_text()
        ]
        record = {
            "path": path.relative_to(root).as_posix(),
            "rows": len(frame),
            "columns": len(frame.columns),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
            "row_meaning": meaning,
            "producer": producer,
            "consumers_explicit_literal_references": consumers,
            "additional_consumers": "visualization.report, validate_saved, offline explorer for selected summaries; dynamic file loops are specified in the source",
            "keys": keys,
            "key_validation": "unique and nonduplicated"
            if keys
            else "No canonical key asserted; use full row scope and producer groupings",
            "fields": [
                {
                    "name": c,
                    "type": str(frame[c].dtype),
                    "missing": int(frame[c].isna().sum()),
                    "distinct_nonmissing": int(frame[c].nunique()),
                    "unit": field_unit(c, str(frame[c].dtype), path.stem),
                }
                for c in frame
            ],
        }
        tables.append(record)
        lines.extend(
            [
                f"## {path.name}",
                "",
                f"[{len(frame):,} rows × {len(frame.columns)} columns](../{record['path']}); {record['bytes']:,} bytes. {meaning}. Producer: `{producer}`. Key: "
                + (", ".join(keys) if keys else "scope defined by the complete producer grouping")
                + ".",
                f"\nSHA-256: `{record['sha256']}`.",
                "",
                "| Field | Type | Missing | Unit / interpretation |",
                "| --- | --- | --- | --- |",
            ]
        )
        lines.extend(
            "| "
            + f["name"]
            + " | "
            + f["type"]
            + " | "
            + str(f["missing"])
            + " | "
            + f["unit"]
            + " |"
            for f in record["fields"]
        )
        lines.append("")
    atomic_json(out / "data_dictionary.json", {"tables": tables, "schema_version": "2.0"})
    (root / "docs/CASE_DATA.md").write_text("\n".join(lines) + "\n")
    return tables
