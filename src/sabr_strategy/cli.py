"""Command-line entry points. Run from any directory with --root."""

from __future__ import annotations

import argparse
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description="State-aware hitter strategy analysis")
    parser.add_argument(
        "--root", type=Path, default=Path.cwd(), help="Repository root (default: working directory)"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    acquire = commands.add_parser(
        "acquire", help="Download hash-recorded official reference inputs"
    )
    acquire.add_argument("--years", nargs="+", type=int, default=list(range(2015, 2026)))
    prepare = commands.add_parser("prepare", help="Validate plays and construct all turn starts")
    prepare.add_argument("--years", nargs="+", type=int, default=list(range(2015, 2026)))
    prepare.add_argument(
        "--metadata-dir", type=Path, help="Retrosheet raw-event archives for rule/runner metadata"
    )
    pitches = commands.add_parser("pitches", help="Prepare and link the provided pitch release")
    pitches.add_argument(
        "--source", type=Path, help="Full source extract; omit to link included pitch snapshots"
    )
    for name, help_text in [
        ("fit", "Fit chronological candidates and save frozen models"),
        ("analyse", "Score fixed scenario frontiers and create decision ledger"),
        ("bootstrap", "Refit paired game-block scenario uncertainty"),
        ("report", "Generate figures, results report, and artifact manifest"),
        ("check", "Validate the complete saved release"),
    ]:
        subcommand = commands.add_parser(name, help=help_text)
        if name == "report":
            subcommand.add_argument("--run-id", default="strategy-v5")
    case = commands.add_parser(
        "case", help="Validate independent case results or rebuild against frozen comparator"
    )
    case.add_argument("--rebuild", action="store_true")
    for name, help_text in [
        ("run", "Build an immutable conditional strategy run"),
        ("render", "Render figures and explorer without changing scientific tables"),
        ("validate", "Read-only validation of a conditional strategy run"),
    ]:
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--run-id", default="strategy-v5")
    mechanics = commands.add_parser(
        "mechanics-input", help="Prepare a new hash-identified league tracking release"
    )
    mechanics.add_argument("--source", type=Path, required=True)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if not (root / "config.json").is_file():
        parser.error("--root must identify the repository containing config.json")
    if args.command == "mechanics-input":
        from .mechanics.data import prepare_mechanics

        print(prepare_mechanics(args.source, root / "data/processed/mechanics_league.parquet"))
    elif args.command == "run":
        from .analysis import run_analysis

        print(run_analysis(root, args.run_id))
    elif args.command == "render":
        from .visualization.report import render

        print(render(root, args.run_id))
    elif args.command == "validate":
        from .evaluation.release import validate_analysis

        print(validate_analysis(root, args.run_id))
    elif args.command == "case":
        from .case_study import reproduce, validate_saved
        import json

        print(json.dumps(reproduce(root) if args.rebuild else validate_saved(root), indent=2))
    elif args.command == "acquire":
        from .data import acquire_retrosheet, acquire_player_crosswalk

        acquire_retrosheet(root, args.years)
        acquire_player_crosswalk(root)
    elif args.command == "prepare":
        from .data import prepare_histories

        prepare_histories(
            root, args.years, metadata_dir=args.metadata_dir or root / "data/raw/retrosheet_rules"
        )
    elif args.command == "pitches":
        from .pitches import prepare_pitch_snapshot, link_pitch_histories
        from .pipeline import configuration

        if args.source:
            prepare_pitch_snapshot(root, args.source.resolve(), configuration(root)["cohort"])
        print(link_pitch_histories(root))
    elif args.command == "fit":
        from .pipeline import fit

        fit(root)
    elif args.command == "analyse":
        from .pipeline import analyse

        analyse(root)
    elif args.command == "bootstrap":
        from .bootstrap import run

        run(root)
    elif args.command == "report":
        from .visualization.report import render

        print(render(root, args.run_id))
    elif args.command == "check":
        from .release import check_release

        check_release(root)


if __name__ == "__main__":
    main()
