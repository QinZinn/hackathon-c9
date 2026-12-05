"""Feature engineering pipeline for VALORANT Win Probability prediction.

Converts TrackedGame / RoundSnapshot trajectories from src.state_tracker into a
tabular Polars DataFrame with `series_id` and `game_id` preserved for
leakage-free GroupKFold splitting.
"""

from __future__ import annotations

from collections.abc import Iterable

import polars as pl

from src.state_tracker import RoundSnapshot, TrackedGame

# Grouping and target columns preserved alongside numerical/categorical features.
META_COLUMNS: tuple[str, ...] = (
    "series_id",
    "game_id",
    "game_number",
    "session",
    "map_name",
    "round_number",
    "sequence_number",
    "event_id",
    "event_type",
    "occurred_at",
)
TARGET_COLUMN: str = "attacker_won"


def snapshot_to_feature_row(snapshot: RoundSnapshot) -> dict[str, object]:
    """Convert a single RoundSnapshot into a flat feature dictionary.

    To be expanded in the feature engineering stage with spatial/site distance,
    weapon tier breakdowns, economy diffs, post-plant timer pressure, and
    ability/trade context.
    """
    raise NotImplementedError("Feature vector extraction will be implemented in the next stage.")


def build_feature_table(games: Iterable[TrackedGame]) -> pl.DataFrame:
    """Flatten tracked games into a Polars DataFrame ready for GroupKFold training."""
    rows: list[dict[str, object]] = []
    for game in games:
        for rnd in game.rounds:
            if rnd.attacker_won is None:
                continue
            for snap in rnd.snapshots:
                if snap.phase == "live":
                    rows.append(snapshot_to_feature_row(snap))
    return pl.DataFrame(rows)
