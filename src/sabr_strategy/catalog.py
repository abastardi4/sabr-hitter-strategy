"""Generate the saved-data dictionary from actual release tables."""

from pathlib import Path
import json
import pandas as pd
import pyarrow.parquet as pq
from .data import atomic_json, sha256_file
from .release import release_paths


def role(name):
    if name.startswith("turns_"):
        return (
            "One ordered batting turn; includes non-primary/ineligible observations with flags",
            "data.build_turns",
            "models; league reference; linkage",
            ["turn_id"],
        )
    if name.startswith("games"):
        return (
            "One official game and reference reconciliation",
            "data.canonical_events",
            "turn construction; pitch linkage; validation",
            ["game_id"],
        )
    if name.startswith("pitches_"):
        return (
            "One cohort Statcast pitch/administrative count record, regular season only",
            "pitches.prepare_pitch_snapshot; link_pitch_histories",
            "capacity diagnostics",
            ["game_pk", "at_bat_number", "pitch_number"],
        )
    if name == "cohort_turns.parquet":
        return (
            "One regular-season cohort turn start including unlinked and incomplete starts",
            "pitches.link_pitch_histories",
            "decision ledger; cohort profiles",
            ["turn_id"],
        )
    if name.startswith("decisions_2025"):
        return (
            "One 2025 cohort opportunity and frozen policy",
            "pipeline.analyse; exposure.analyse_exposure adds conditional counterfactuals",
            "policy accounting; reports",
            ["turn_id", "policy_version"],
        )
    if name.startswith("action_values"):
        return (
            "One standardized hitter/state/hand/fixed-response contrast",
            "pipeline.analyse; report.build_report attaches paired intervals",
            "frontiers; bootstrap; report",
            ["query_id", "scenario"],
        )
    if name.startswith("branch_values"):
        return (
            "One legal joint branch under natural hitting for a standardized query",
            "pipeline.analyse",
            "traceable Q and run distributions",
            ["query_id", "branch_id"],
        )
    if "predictions_" in name:
        return (
            "One temporally held-out turn prediction; cutoff stored per row",
            "models.train_models; pipeline.fit, annotate_predictions and save_predictions",
            "validation diagnostics",
            ["turn_id"],
        )
    if name.startswith("frontiers"):
        return (
            "One query and HR/BB-loss assumption; strict feasible K-response interval",
            "pipeline.analyse; frontiers.break_even_frontier",
            "conditional tradeoff report",
            ["query_id", "hr_loss", "bb_loss"],
        )
    if name.startswith("uncertainty_draws"):
        return (
            "One paired shared-game refit and frozen query scenario; signed gains",
            "bootstrap.run",
            "paired percentile intervals",
            ["draw_id", "scenario_id"],
        )
    if name.startswith("queries"):
        return (
            "One prespecified complete state and hitter/pitcher-hand query",
            "pipeline.representative_queries",
            "scenario and paired-refit evaluation",
            ["query_id"],
        )
    if name == "player_crosswalk.csv":
        return (
            "One versioned player identity record",
            "data.acquire_player_crosswalk",
            "RetroID to MLBAM identity linkage",
            ["retro_id", "mlbam_id"],
        )
    if name == "event_audit.parquet":
        return (
            "One official component play in a cohort turn, with full source fields and linkage",
            "pitches.link_pitch_histories",
            "traceability and event audit",
            ["game_id", "play_id"],
        )
    named = {
        "capacity.csv": (
            "One hitter's directional mechanics, support and temporal confirmation diagnostics",
            "pipeline.analyse; capacity.assess_capacity",
            "execution evidence; report",
            ["hitter_id"],
        ),
        "cohort_profiles.csv": (
            "One hitter and calendar season; turn/PA/game/linkage denominators",
            "pipeline.analyse",
            "population reporting",
            ["year", "hitter_name"],
        ),
        "decisions_by_hitter.csv": (
            "One hitter, eligibility, classification and reason-code group",
            "pipeline.analyse",
            "decision-ledger reconciliation",
            ["hitter_name", "eligible_start", "classification", "reason_code"],
        ),
        "threshold_curve.csv": (
            "One prespecified practical WP threshold applied to the evidence-qualified policy",
            "pipeline.analyse",
            "threshold sensitivity",
            ["threshold_wp"],
        ),
        "observed_outcomes.csv": (
            "One calendar-year and exclusive primary/contact outcome count",
            "pipeline.analyse",
            "cohort descriptive reporting",
            ["year", "primary_outcome", "contact_type"],
        ),
        "observed_states.csv": (
            "One calendar-year and full signed-margin/rule state cell; counts turn starts",
            "pipeline.analyse",
            "opportunity denominators",
            [
                "year",
                "outs",
                "bases",
                "inning",
                "bottom",
                "score_diff",
                "batting_score_diff",
                "scheduled",
                "automatic_runner",
                "home_bats_first",
            ],
        ),
        "observed_opportunities_2025.parquet": (
            "One factual eligible turn and fixed conditional response; unsupported values remain null",
            "exposure.analyse_exposure",
            "own-mix summaries; decision-ledger counterfactuals",
            ["turn_id", "scenario"],
        ),
        "hitter_summary.csv": (
            "One hitter; actual supported opportunity mix and standardized 14-query mix",
            "exposure.analyse_exposure; report._exposure_appendix attaches common-mix intervals",
            "player results; opportunity-mix figure",
            ["hitter_name"],
        ),
        "hitter_uncertainty.csv": (
            "One hitter and fixed scenario; quantiles of same-draw means over 14 standardized queries",
            "report._exposure_appendix",
            "common-mix intervals; not own-mix uncertainty",
            ["hitter_name", "response_scenario"],
        ),
        "state_summary.csv": (
            "One inning, half, outs, base mask, signed margin and rule group in actual 2025 cohort opportunities",
            "exposure.analyse_exposure",
            "observed state exposure reporting",
            [
                "inning",
                "bottom",
                "outs",
                "bases",
                "score_diff",
                "batting_score_diff",
                "scheduled",
                "automatic_runner",
                "home_bats_first",
            ],
        ),
        "hoa_baseline_benchmarks.csv": (
            "One frozen outcome-model benchmark on the response-attributable confirmation cohort",
            "benchmarks.count_benchmarks",
            "natural-outcome benchmark report",
            ["model"],
        ),
        "hoa_class_calibration.csv": (
            "One frozen model and outcome class; observed and mean predicted frequencies",
            "benchmarks.count_benchmarks",
            "classwise confirmation calibration",
            ["model", "outcome"],
        ),
        "continuation_comparison.csv": (
            "One held-out population slice and continuation model",
            "pipeline.compare_continuations",
            "global and local WE comparison",
            ["population", "model"],
        ),
        "era_sensitivity.csv": (
            "One fixed query/scenario comparing full-history and 2022–2024 destination kernels",
            "sensitivity.era_sensitivity",
            "destination-window sensitivity; no model reselection",
            ["query_id", "scenario"],
        ),
        "uncertainty_intervals.csv": (
            "One frozen query/scenario; paired game-refit interval and Monte Carlo diagnostics",
            "bootstrap.run",
            "action-value and uncertainty reporting",
            ["query_id", "scenario"],
        ),
        "game_audit.csv": (
            "One game's acceptance, reference totals and reconciliation outcome",
            "data.refresh_data_summaries",
            "sample accounting; release checks",
            ["game_id"],
        ),
        "sample_flow.csv": (
            "One year and data-processing stage with explicit observation counts",
            "data.refresh_data_summaries",
            "population accounting",
            ["year", "stage"],
        ),
        "source_primary_flag_counts.csv": (
            "One year and game-type population; counts of overlapping source event flags",
            "data.refresh_data_summaries",
            "taxonomy and source reconciliation",
            [],
        ),
        "primary_outcome_counts.csv": (
            "Counts of exclusive canonical outcomes in the source populations",
            "data.refresh_data_summaries",
            "taxonomy and source reconciliation",
            [],
        ),
        "statcast_games.csv": (
            "One Statcast game with clubs, date and final-score linkage fields",
            "pitches.prepare_pitch_snapshot",
            "verified cross-source game linkage",
            ["game_pk"],
        ),
        "turn_linkage.csv": (
            "One cohort Statcast batting segment and its official-turn match disposition",
            "pitches.link_pitch_histories",
            "identity/linkage diagnostics; cohort retention",
            ["game_pk", "at_bat_number"],
        ),
    }
    if name in named:
        return named[name]
    if name.startswith("response_envelopes"):
        return (
            "One query's joint probability-feasible linear-programming response bounds",
            "pipeline.analyse; frontiers",
            "conditional scenario sensitivity",
            ["query_id"],
        )
    if name.startswith("unsupported_queries"):
        return (
            "Explicit failed query/scenario comparisons; an empty file means none failed",
            "pipeline.analyse",
            "coverage and unsupported-state reporting",
            [],
        )
    return (
        "Saved diagnostic or summary; column names and generating source define the aggregation",
        "See module named in artifact reading guide",
        "report; release checks",
        [],
    )


def unit(name, dtype):
    if name in {
        "paired_lower",
        "paired_upper",
        "gross_gain",
        "net_gain",
        "baseline_value",
        "candidate_value",
        "robust_lower_including_null",
        "mean_negative_part",
        "fixed_net_contrast",
    }:
        return "win probability on 0–1 scale; contrasts in win-probability units"
    if name == "p":
        return "joint branch probability on 0–1 scale"
    if name in {"bat_speed"}:
        return "miles per hour"
    if name in {"release_speed", "launch_speed"}:
        return "miles per hour"
    if name == "swing_length":
        return "feet"
    if name in {"plate_x", "plate_z", "sz_top", "sz_bot", "pfx_x", "pfx_z"}:
        return "feet; Statcast source coordinate conventions"
    if name in {"attack_angle", "launch_angle"}:
        return "degrees"
    if name == "release_spin_rate":
        return "revolutions per minute"
    if "bases" in name or name in {"base_state"}:
        return "occupancy bit mask: first=1, second=2, third=4"
    if "score_diff" in name:
        return "home runs minus visiting runs"
    if (
        "wp" in name
        or name.startswith("p_")
        or "probability" in name
        or name.endswith(("_p0", "_p1", "_p2", "_p3", "_p4"))
    ):
        return "probability on 0–1 scale; differences in probability units"
    if "runs" in name and "json" not in name:
        return "runs (count or expectation according to column)"
    if "outs" in name:
        return "outs"
    if "date" in name:
        return "calendar date; completion date controls label availability"
    if "id" in name or name in {"game_pk", "at_bat_number", "pitch_number"}:
        return (
            "identifier or source ordinal; not a quantitative feature unless explicitly documented"
        )
    if "bool" in dtype:
        return "Boolean indicator"
    return "category, count, diagnostic, or serialized structure as named; no additional physical unit asserted"


def build_catalog(root):
    root = Path(root)
    tables = []
    for path in release_paths(root):
        if path.suffix not in {".csv", ".parquet"}:
            continue
        try:
            d = (
                pd.read_parquet(path)
                if path.suffix == ".parquet"
                else pd.read_csv(path, low_memory=False)
            )
        except pd.errors.EmptyDataError:
            d = pd.DataFrame()
        meaning, producer, consumers, keys = role(
            path.parent.name if "predictions_" in path.parent.name else path.name
        )
        if path.parent.name == "case":
            from .case_catalog import case_role

            meaning, producer, keys = case_role(path.stem)
            consumers = "case report and named scientific source consumers; see case dictionary"
        fields = []
        schema = (
            {f.name: str(f.type) for f in pq.read_schema(path)} if path.suffix == ".parquet" else {}
        )
        for col in d:
            s = d[col]
            dtype = schema.get(col, str(s.dtype))
            fields.append(
                {
                    "name": col,
                    "type": dtype,
                    "unit": unit(col, dtype),
                    "missing": int(s.isna().sum()),
                    "nonmissing": int(s.notna().sum()),
                    "distinct_nonmissing": int(s.nunique(dropna=True)),
                }
            )
        tables.append(
            {
                "path": path.relative_to(root).as_posix(),
                "rows": len(d),
                "columns": len(d.columns),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
                "row_meaning": meaning,
                "producer": producer,
                "consumers": consumers,
                "keys": keys,
                "fields": fields,
            }
        )
    from .case_catalog import build_case_catalog

    build_case_catalog(root)
    atomic_json(
        root / "results/data_dictionary.json",
        {
            "tables": tables,
            "missingness_policy": "Absolute support and contrast support are separate; exact shared-law cancellation does not fill unknown levels. Null remains unknown; it is not imputed to zero. Numeric zero is an observed value. Structural support restrictions and model-specific pooling are documented separately.",
        },
    )
    lines = [
        "# Data and reproducibility",
        "",
        "The independent study adds 1,440 historical frontiers, temporal forecast benchmarks and all 27 hitter cards. Read the [case table dictionary](CASE_DATA.md) for their schemas, units, keys, missingness and hashes. Frozen historical fit tables remain immutable; current whole-turn pitch evidence and contrast-only support are carried in the decision/exposure overlays.",
        "",
        "The saved release contains the exact canonical training tables, filtered cohort pitch snapshots, reference archives, player crosswalk, fitted model, predictions, and diagnostics. All published file sizes and SHA-256 hashes are recorded in [the run manifest](../results/run_manifest.json). The [machine-readable dictionary](../results/data_dictionary.json) records each table's full schema, dimensions, missingness, units, keys, producer, and consumers.",
        "",
        "## Source populations",
        "",
        "Retrosheet parsed plays and game logs cover 2015–2025. Reference downloads are pinned by URL, retrieval timestamp, HTTP release metadata and SHA-256 in `data/raw/retrosheet/*.json`. The raw event archives in `data/raw/retrosheet_rules` supply scheduling, automatic-runner adjustments, substitutions and pitch-bearing administrative records; their original retrieval URLs and times are unknown. These archives are preserved byte-for-byte. `2020seve.zip` contains multiple seasons and is inventoried by its contents, not inferred from its filename.",
        "",
        "The Statcast provided source contains 1,531,043 pitch rows: 1,424,426 regular-season rows, 79,504 spring-training rows, and 27,113 postseason rows across its source game-type codes. The analysis retains all 134,310 regular-season pitch/count records for the fixed 27 IDs, including misses, fouls, takes, administrative count events and rows without terminal event labels. Of these records, 642 have `automatic_ball` and 18 have `automatic_strike` descriptions; these are not physical pitches. They remain identity/count observations and do not enter the swing-mechanics sample. The full supplied source hash is recorded in `data/processed/pitch_provenance.json`; its original acquisition query is unknown. The supplied full extract is preserved outside this release. Included filtered snapshots are the exact pitch inputs consumed by the analysis. A fresh query is a new release and cannot be assumed byte-identical.",
        "",
        "The pinned Chadwick register crosswalk is one-to-one for retained RetroID/MLBAM records; its commit and source hashes are in `data/raw/chadwick/provenance_manifest.json`. Game linkage uses normalized clubs, start/completion dates and verified final scores; turn linkage uses ordered batter/inning/half and compatible scoring categories. Outcome verification is a record-identity check, never a predictor or eligibility criterion. Unlinked legal turns remain in the opportunity population.",
        "",
        "## Rules, timing and exclusions",
        "",
        "The accepted reference comprises 25,188 of 25,191 regular-season games and 1,909,015 eligible starts. Three whole games are quarantined: `PIT201609290` (tie), `BOS201705020` (source out-count discrepancy), and `ANA201904040` (duplicate/conflicting source play keys). Other game types remain explicitly outside the primary sample. All accepted final scores, winners, outs and completed-PA counts reconcile to the source references. Retrosheet plays and logs share an organization; Statcast final-score matching provides a second-source check for all 4,859 modern regular-season games.",
        "",
        "Turn starts precede the terminal pitch. Administrative NP snapshots are retained as components but do not override mandatory automatic-runner placement. Pitch-bearing NP metadata can recover the initial batter and pitcher before a substitution. Inherited charging is not guessed: substituted-batter turns remain opportunities but are excluded from hitter-response estimation through `hoa_estimation_eligible`. Pitchless intentional walks and turns ending on runner events remain distinct observations. Intervening runs and terminal-play runs are separate. Ordered prior components stop a hypothetical walk-off at the first winning event, before any later batter result.",
        "",
        "Called-game terminal transitions are excluded from the transportable play kernel and ordinary successor diagnostics; the game and earlier states remain valid win-training observations. The continuation model uses complete non-walk-off halves. Positive force/batter-before-first flags identify restricted verifiable cases; a false flag does not establish a tag play. Multi-out event modifiers alone do not establish which out was third. Official credited runs and validated destinations remain authoritative.",
        "",
        "## Reproduction",
        "",
        "Use Python 3.14 and the exact tested pins in `requirements.lock`. From the repository root:",
        "",
        "```bash",
        "sabr-strategy prepare",
        "sabr-strategy pitches",
        "sabr-strategy fit",
        "sabr-strategy analyse",
        "sabr-strategy bootstrap",
        "sabr-strategy report",
        "sabr-strategy check",
        "```",
        "",
        "The included reference archives and pitch snapshots avoid network access for these commands. `sabr-strategy acquire` and `scripts/fetch_statcast.py` access external services and record new downloads; the Statcast helper requires the optional `download` dependency. Always preserve this release before obtaining new source versions. `prepare`, `pitches`, `fit`, `analyse`, `bootstrap`, and `report` overwrite their own derived paths. Single-file outputs use atomic replacement. Wide natural-outcome predictions are partitioned Parquet directories: the writer stages all parts, deletes the previous prediction dataset, then renames staging; this directory swap is not transactional. Source archives are not deleted. Stages should be run sequentially. `--root` allows an explicit repository directory from another working directory. Do not load an untrusted joblib file; the distributed model's hash is listed in the manifest.",
        "",
        "## Table inventory",
        "",
        "| Table | Rows | Columns | Row meaning |",
        "|---|---:|---:|---|",
    ]
    for t in tables:
        lines.append(
            f"| [{t['path']}](../{t['path']}) | {t['rows']:,} | {t['columns']} | {t['row_meaning']} |"
        )
    lines.extend(
        [
            "",
            "The full field-level dictionary includes each CSV's parsed types and each Parquet file's stored Arrow types. Source IDs are keys, scores are home-frame, base masks sum 1/2/4, pitch locations follow Statcast feet conventions, and all WP values use 0–1 units. CSV readers may need explicit string types for identifier-like columns. Small summary CSVs duplicate selected Parquet outputs for easy inspection; they are not separate observations.",
            "",
            "Sources: [Retrosheet parsed plays](https://www.retrosheet.org/downloads/plays.html), [game logs](https://www.retrosheet.org/gamelogs/index.html), [event format](https://www.retrosheet.org/eventfile.htm), [Statcast field definitions](https://baseballsavant.mlb.com/csv-docs). Data terms and attribution are in [DATA_LICENSE.md](../DATA_LICENSE.md).",
        ]
    )
    (root / "docs/DATA.md").write_text("\n".join(lines) + "\n")
    return tables
