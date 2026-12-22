"""Expanded standardized query set (648 queries) and full legal state-grid helper."""

from pathlib import Path
import pandas as pd
from ..engine import State, validate_state

EXPANDED_TEMPLATES = (
    ("down_one_last_runner_third", 9, True, -1, 1, 4),
    ("tied_top9_runner_third", 9, False, 0, 1, 4),
    ("tied_last_runner_second", 9, True, 0, 1, 2),
    ("tied_last_runner_second_third", 9, True, 0, 1, 6),
    ("down_one_last_double_play_risk", 9, True, -1, 1, 5),
)


def build_expanded_standardized_queries(root):
    """Return 648 standardized queries (archived 378 preserved + 270 newly added templates).

    Never edits the frozen archived `results/queries.parquet`. Clones hitter
    metadata from `tied_last_runner_third` so pitcher/hitter contexts match exactly.
    """
    root = Path(root)
    archived = pd.read_parquet(root / "results/queries.parquet").copy()
    archived["standardized_set"] = "archived_378"
    base = archived[archived.state_family.eq("tied_last_runner_third")].copy()
    if len(base) != 54:
        raise AssertionError(f"Expected 54 base tied_last_runner_third rows, got {len(base)}")

    extra_frames = []
    for label, inning, bottom, score_diff, outs, bases in EXPANDED_TEMPLATES:
        chunk = base.copy()
        chunk["state_family"] = label
        chunk["inning"] = int(inning)
        chunk["bottom"] = bool(bottom)
        chunk["score_diff"] = int(score_diff)
        chunk["outs"] = int(outs)
        chunk["bases"] = int(bases)
        chunk["query_id"] = (
            chunk.batter_mlbam.astype(int).astype(str) + ":" + label + ":" + chunk.throws
        )
        chunk["standardized_set"] = "expanded_270"
        if "baseline_q" in chunk.columns:
            chunk["baseline_q"] = float("nan")
        extra_frames.append(chunk)

    combined = pd.concat([archived, *extra_frames], ignore_index=True)
    if len(combined) != 648 or combined.query_id.duplicated().any():
        raise AssertionError("Expanded standardized queries must have 648 unique query_id rows")
    if not combined.groupby("state_family").size().eq(54).all():
        raise AssertionError("Each standardized state family must contain exactly 54 matchups")
    return combined


def evaluate_state_grid(
    bundle,
    hitter_context,
    *,
    innings=(3, 9, 10),
    bottoms=(False, True),
    margins=(-2, -1, 0, 1),
    neutral_values=None,
):
    """Query the frozen valuation engine over all legal 24 base/out cells and declared margins."""
    from ..valuation.prices import price_queries

    rows = []
    for inning in innings:
        for bottom in bottoms:
            for margin in margins:
                for outs in range(3):
                    for bases in range(8):
                        state = State(
                            int(inning),
                            bool(bottom),
                            int(margin),
                            int(outs),
                            int(bases),
                            9,
                            True,
                            False,
                        )
                        try:
                            validate_state(state)
                        except ValueError:
                            continue
                        rows.append(
                            {
                                **hitter_context,
                                "query_id": f"grid:i{inning}_b{int(bottom)}_d{margin}_o{outs}_m{bases}",
                                "inning": int(inning),
                                "bottom": bool(bottom),
                                "score_diff": int(margin),
                                "outs": int(outs),
                                "bases": int(bases),
                                "scheduled": 9,
                                "automatic_runner": True,
                                "home_bats_first": False,
                            }
                        )
    frame = pd.DataFrame(rows)
    return price_queries(bundle, frame, neutral_values=neutral_values)
