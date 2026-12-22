"""Behavioral contracts for official histories; no network dependency."""

from __future__ import annotations
import csv
import io
from pathlib import Path
import zipfile

import pandas as pd
import unittest
import tempfile

from sabr_strategy.data import (
    PRIMARY_RESULTS,
    REQUIRED_PLAY_COLUMNS,
    build_turns,
    canonical_events,
    read_gamelogs,
    read_official_plays,
    acquire_rule_metadata,
    create_input_catalog,
)


def raw_row(
    pn,
    *,
    inning=1,
    bottom=0,
    outs=0,
    outs_after=1,
    pre=("", "", ""),
    post=("", "", ""),
    result="k",
    pa=1,
    runs=0,
    score_h=0,
    score_v=0,
    batter=None,
    event=None,
    **kwargs,
):
    row = {
        c: 0
        for c in [
            *PRIMARY_RESULTS,
            "k_safe",
            "iw",
            "gdp",
            "othdp",
            "tp",
            "bip",
            "bunt",
            "ground",
            "fly",
            "line",
            "brout_b",
        ]
    }
    row.update(
        gid="TST202501010",
        pn=pn,
        event=event or ("K" if result == "k" else result),
        inning=inning,
        top_bot=bottom,
        vis_home=bottom,
        score_v=score_v,
        score_h=score_h,
        outs_pre=outs,
        outs_post=outs_after,
        runs=runs,
        pa=pa,
        batter=batter or f"bat{pn:05d}",
        pitcher="pitc0001",
        lp=(pn - 1) % 9 + 1,
        date="20250101",
        gametype="regular",
        bathand="R",
        pithand="L",
        batteam="TST" if bottom else "AWY",
        pitteam="AWY" if bottom else "TST",
        site="TEST",
        pitches="X",
        nump="1",
        source_archive_sha256="fixture",
        batout1="2",
        hittype="",
    )
    if pa:
        row[result] = 1
    for i in range(1, 4):
        row[f"br{i}_pre"] = pre[i - 1]
        row[f"br{i}_post"] = post[i - 1]
        row[f"lob_id{i}"] = ""
        row[f"run{i}"] = ""
    row["run_b"] = row["batter"] if result == "hr" and runs else ""
    row.update(kwargs)
    return row


def canonical(rows, *, changes=(), scheduled=9, automatic=False):
    raw = pd.DataFrame(rows).fillna(0)
    last = raw.iloc[-1]
    home = int(last.score_h + last.runs * last.vis_home)
    away = int(last.score_v + last.runs * (1 - last.vis_home))
    logs = pd.DataFrame(
        [
            dict(
                game_id="TST202501010",
                game_start_date=pd.Timestamp("2025-01-01"),
                completion_date=pd.Timestamp("2025-01-01"),
                home_team="TST",
                away_team="AWY",
                reference_home_score=home,
                reference_away_score=away,
                reference_outs=int((raw.outs_post - raw.outs_pre).sum()),
                reference_home_pa=int((raw.pa * raw.vis_home).sum()),
                reference_away_pa=int((raw.pa * (1 - raw.vis_home)).sum()),
                reference_home_bats_first=False,
                forfeit_info="",
                acquisition_info="Y",
                completion_info="",
                protest_info="",
                additional_info="",
                reference_away_linescore="",
                reference_home_linescore="",
            )
        ]
    )
    meta = {
        "TST202501010": dict(
            innings=str(scheduled),
            tiebreaker="2" if automatic else "0",
            hometeam="TST",
            visteam="AWY",
            metadata_source_sha256="fixture",
        )
    }
    return canonical_events(raw, logs, meta, list(changes))


class DataContracts(unittest.TestCase):
    def test_retained_archive_provenance_has_no_inferred_download_url(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / "data/raw/retrosheet_rules"
            folder.mkdir(parents=True)
            names = [f"{year}eve.zip" for year in range(2015, 2020)] + ["2020seve.zip"]
            for name in names:
                with zipfile.ZipFile(folder / name, "w") as archive:
                    archive.writestr("fixture.EVA", "id,fixture\n")
            manifest = acquire_rule_metadata(root)
            self.assertEqual(len(manifest["sources"]), 6)
            self.assertTrue(
                all(
                    x["source_url"] is None and x["retrieved_at_utc"] is None
                    for x in manifest["sources"]
                )
            )
            wrapper = root / "data/raw/chadwick/people-0.csv.json"
            wrapper.parent.mkdir()
            wrapper.write_text("{}")
            catalog = create_input_catalog(root)
            self.assertEqual(len(catalog["inputs"]), 6)
            self.assertTrue(all(x["source_url"] is None for x in catalog["inputs"]))
            (folder / names[0]).unlink()
            with self.assertRaises(FileNotFoundError):
                acquire_rule_metadata(root)

    def test_safe_strikeout_does_not_create_out(self):
        row = raw_row(1, outs_after=0, post=("bat00001", "", ""), k_safe=1, event="K+WP.B-1")
        events, _, errors = canonical([row])
        assert events.iloc[0].primary_outcome == "strikeout_safe"
        assert events.iloc[0].outs_after == 0 and events.iloc[0].bases_after == 1
        assert "runner_count_conservation" not in errors.reason.tolist()

    def test_strikeout_double_play_preserves_strikeout_and_has_no_contact(self):
        row = raw_row(
            1, outs_after=2, pre=("runn0001", "", ""), othdp=1, hittype="F", event="K+CS2(26)"
        )
        events, _, _ = canonical([row])
        assert events.iloc[0].primary_outcome == "strikeout"
        assert events.iloc[0].contact_type == "unknown"
        assert events.iloc[0].othdp == 1 and events.iloc[0].outs_on_play == 2

    def test_sacrifice_fly_double_play_preserves_primary_scoring_outcome(self):
        row = raw_row(
            1,
            outs_after=2,
            result="sf",
            pre=("runn0001", "", "runn0003"),
            runs=1,
            run3="runn0003",
            othdp=1,
            bip=1,
            hittype="F",
            event="8/SF/DP.3-H;1X2(84)",
        )
        events, _, _ = canonical([row])
        assert events.iloc[0].primary_outcome == "sac_fly"
        assert events.iloc[0].contact_type == "fly_ball"
        assert events.iloc[0].othdp == 1 and events.iloc[0].outs_on_play == 2

    def test_pitch_bearing_raw_np_preserves_original_hitter_opportunity(self):
        rows = [raw_row(1, batter="repl0001")]
        changes = [
            dict(
                game_id="TST202501010",
                after_raw_play=0,
                record_type="np",
                record=["1", "0", "orig0001", "01", "F", "NP"],
                pitcher_id="origp001",
                source_member="fixture.EVN",
                source_line=42,
                next_raw_batter="repl0001",
                next_raw_event=rows[0]["event"],
            )
        ]
        events, _, _ = canonical(rows, changes=changes)
        turns, _ = build_turns(events)
        turn = turns.iloc[0]
        assert turn.batter_id == "orig0001" and turn.final_batter_id == "repl0001"
        assert turn.pitcher_id == "origp001" and turn.last_pitcher_id == "pitc0001"
        assert turn.batter_substitution and pd.isna(turn.credited_batter_id)
        assert not turn.hoa_estimation_eligible
        assert turn.entry_identity_source_line == 42 and turn.decision_strikes == 0

    def test_revision_shift_cannot_move_np_to_a_different_batter(self):
        rows = [raw_row(1, batter="first001"), raw_row(2, outs=1, outs_after=2, batter="second01")]
        changes = [
            dict(
                game_id="TST202501010",
                after_raw_play=1,
                record_type="np",
                record=["1", "0", "first001", "01", "F", "NP"],
                pitcher_id="pitc0001",
                source_member="fixture.EVN",
                source_line=10,
                next_raw_batter="first001",
                next_raw_event=rows[0]["event"],
            )
        ]
        events, _, _ = canonical(rows, changes=changes)
        turns, _ = build_turns(events)
        self.assertEqual(turns.iloc[1].batter_id, "second01")
        self.assertFalse(turns.iloc[1].batter_substitution)

    def test_empty_zero_count_np_does_not_assign_an_unstarted_hitter(self):
        changes = [
            dict(
                game_id="TST202501010",
                after_raw_play=0,
                record_type="np",
                record=["1", "0", "orig0001", "00", ".", "NP"],
                pitcher_id="origp001",
                source_member="fixture.EVN",
                source_line=42,
            )
        ]
        events, _, _ = canonical([raw_row(1, batter="repl0001")], changes=changes)
        turns, _ = build_turns(events)
        assert turns.iloc[0].batter_id == "repl0001"
        assert turns.iloc[0].entry_identity_source == "official_parsed_play"

    def test_unstarted_administrative_np_is_not_a_batter_substitution(self):
        events, _, _ = canonical(
            [
                raw_row(1, pa=0, outs_after=0, event="NP", batter="orig0001"),
                raw_row(2, batter="repl0001"),
            ]
        )
        turns, _ = build_turns(events)
        assert turns.iloc[0].batter_id == "repl0001"
        assert turns.iloc[0].n_batter_identities == 1
        assert not turns.iloc[0].batter_substitution

    def test_non_pa_third_out_is_retained_as_an_incomplete_turn(self):
        rows = [
            raw_row(1, outs_after=0, result="walk", post=("bat00001", "", "")),
            raw_row(2, outs=0, outs_after=1, pre=("bat00001", "", ""), post=("bat00001", "", "")),
            raw_row(3, outs=1, outs_after=2, pre=("bat00001", "", ""), post=("bat00001", "", "")),
            raw_row(4, outs=2, outs_after=3, pa=0, pre=("bat00001", "", ""), event="CS2(24)"),
        ]
        events, _, errors = canonical(rows)
        turns, linked = build_turns(events)
        assert len(turns) == 4 and len(linked) == 4
        final = turns.iloc[-1]
        assert (
            not final.completes_pa and final.outs_after == 3 and final.primary_outcome == "non_pa"
        )
        assert not errors.reason.isin(["runner_count_conservation", "outs_continuity"]).any()

    def test_intervening_run_belongs_to_turn_once(self):
        rows = [
            raw_row(1, outs_after=0, result="triple", post=("", "", "bat00001")),
            raw_row(
                2,
                outs_after=0,
                pa=0,
                pre=("", "", "bat00001"),
                runs=1,
                run3="bat00001",
                event="SBH",
                batter="bat00002",
            ),
            raw_row(3, outs_after=1, score_v=1, batter="bat00002"),
        ]
        events, _, errors = canonical(rows)
        turns, _ = build_turns(events)
        assert len(turns) == 2
        assert turns.iloc[1].runs == 1 and turns.iloc[1].last_play_runs == 0
        assert turns.iloc[1].intervening_runs == 1
        assert events.runs.sum() == turns.runs.sum()
        assert "score_continuity" not in errors.reason.tolist()

    def test_documented_pinch_runner_changes_identity_without_moving_base(self):
        rows = [
            raw_row(1, outs_after=0, result="walk", post=("bat00001", "", "")),
            raw_row(2, outs=0, outs_after=1, pre=("runn0001", "", ""), post=("runn0001", "", "")),
        ]
        changes = [
            dict(
                game_id="TST202501010",
                after_raw_play=1,
                record_type="sub",
                record=["runn0001", "Runner", "0", "1", "12"],
            )
        ]
        events, _, errors = canonical(rows, changes=changes)
        assert events.iloc[1].runner_substitution_between_plays
        assert "runner_identity_continuity" not in errors.reason.tolist()
        _, _, without_ledger = canonical(rows)
        assert "runner_identity_continuity" in without_ledger.reason.tolist()

    def test_walkoff_clears_stranded_runners_without_inventing_outs(self):
        rows = [
            raw_row(
                1,
                inning=9,
                bottom=1,
                outs_after=0,
                result="single",
                pre=("run10001", "run20001", "run30001"),
                runs=1,
                run3="run30001",
            )
        ]
        events, _, errors = canonical(rows)
        assert events.iloc[0].stranded_count == 3
        assert events.iloc[0].outs_on_play == 0
        assert "runner_count_conservation" not in errors.reason.tolist()

    def test_np_before_automatic_placement_is_not_the_decision_state(self):
        rows = [
            raw_row(1, inning=10, outs_after=0, pa=0, event="NP", batter="bat00002"),
            raw_row(
                2,
                inning=10,
                outs_after=1,
                pre=("", "runn0001", ""),
                post=("", "runn0001", ""),
                batter="bat00002",
            ),
        ]
        changes = [
            dict(
                game_id="TST202501010",
                after_raw_play=0,
                record_type="radj",
                record=["runn0001", "2"],
            )
        ]
        events, _, errors = canonical(rows, changes=changes, automatic=True)
        turns, linked = build_turns(events)
        assert len(turns) == 1 and len(linked) == 2
        assert turns.iloc[0].bases == 2 and turns.iloc[0].first_play_id == 2
        assert turns.iloc[0].component_play_ids == "1,2"
        assert "runner_identity_continuity" not in errors.reason.tolist()

    def test_impossible_run_and_duplicate_runner_quarantine_game(self):
        row = raw_row(
            1,
            outs_after=0,
            result="single",
            runs=2,
            post=("same0001", "same0001", ""),
            run1="outs0001",
            run2="outs0002",
        )
        _, games, errors = canonical([row])
        assert not games.iloc[0].accepted
        assert {"impossible_runs", "duplicate_runner_post"}.issubset(set(errors.reason))

    def test_unknown_completed_result_is_not_a_generic_out(self):
        row = raw_row(1, pa=0, outs_after=0)
        row["pa"] = 1
        events, _, errors = canonical([row])
        assert events.iloc[0].primary_outcome == "non_pa"
        assert "nonexclusive_primary_result" in errors.reason.tolist()

    def test_game_log_pa_formula_includes_interference_and_excludes_ibb_duplicate(self):
        tmp_path = Path(self.enterContext(tempfile.TemporaryDirectory()))
        row = [""] * 161
        for i in [9, 10, 11, 21, 27, 28, 29, 30, 36, 49, 55, 56, 57, 58, 64]:
            row[i] = "0"
        row[0] = "20250101"
        row[1] = "0"
        row[3] = "AWY"
        row[6] = "TST"
        row[21] = "30"
        row[30] = "5"
        row[31] = "2"
        row[36] = "1"
        stream = io.StringIO()
        csv.writer(stream).writerow(row)
        path = tmp_path / "logs.zip"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("gl2025.txt", stream.getvalue())
        frame = read_gamelogs(path)
        assert frame.iloc[0].reference_away_pa == 36

    def test_official_reader_rejects_duplicate_play_keys_and_missing_schema(self):
        tmp_path = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = tmp_path / "plays.zip"
        frame = pd.DataFrame([{c: "0" for c in REQUIRED_PLAY_COLUMNS}] * 2)
        frame["gid"] = "TST202501010"
        frame["pn"] = "1"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("2025plays.csv", frame.to_csv(index=False))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            read_official_plays(path)
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("2025plays.csv", "gid,pn\nTST202501010,1\n")
        with self.assertRaisesRegex(ValueError, "schema missing"):
            read_official_plays(path)


if __name__ == "__main__":
    unittest.main()
