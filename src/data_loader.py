"""Fast metadata lookup and streaming .zst readers for GRID VALORANT feeds.

Reads exclusively from STL_DATA_DIR via src.config without decompressing
archives to disk. All GRID IDs are kept as strings.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path
from typing import Any

import polars as pl
import zstandard

from src.config import AppConfig, get_config

_GAMES_SCHEMA_OVERRIDES: dict[str, pl.DataType] = {
    "title": pl.Utf8,
    "series_id": pl.Utf8,
    "game_id": pl.Utf8,
    "game_number": pl.Int64,
    "map": pl.Utf8,
    "patch": pl.Utf8,
    "started_at": pl.Utf8,
    "finished": pl.Boolean,
    "winner_team_id": pl.Utf8,
    "team1_id": pl.Utf8,
    "team1_name": pl.Utf8,
    "team1_side": pl.Utf8,
    "team1_score": pl.Int64,
    "team2_id": pl.Utf8,
    "team2_name": pl.Utf8,
    "team2_side": pl.Utf8,
    "team2_score": pl.Int64,
    "session": pl.Int64,
    "session_valid": pl.Boolean,
}

_ROSTERS_SCHEMA_OVERRIDES: dict[str, pl.DataType] = {
    "title": pl.Utf8,
    "series_id": pl.Utf8,
    "game_id": pl.Utf8,
    "game_number": pl.Int64,
    "team_id": pl.Utf8,
    "team_name": pl.Utf8,
    "side": pl.Utf8,
    "player_id": pl.Utf8,
    "player_name": pl.Utf8,
    "character_id": pl.Utf8,
    "character_name": pl.Utf8,
    "participation_status": pl.Utf8,
    "session": pl.Int64,
}

_SERIES_SCHEMA_OVERRIDES: dict[str, pl.DataType] = {
    "series_id": pl.Utf8,
    "event": pl.Utf8,
    "stage": pl.Utf8,
    "scheduled_start": pl.Utf8,
    "teams": pl.Utf8,
    "file": pl.Utf8,
    "ability_supplement": pl.Utf8,
}


def _resolve_config(config: AppConfig | None = None) -> AppConfig:
    cfg = config or get_config()
    cfg.validate_data_dir()
    return cfg


@lru_cache(maxsize=4)
def _read_games_csv_cached(games_csv: str) -> pl.DataFrame:
    return pl.read_csv(games_csv, schema_overrides=_GAMES_SCHEMA_OVERRIDES)


@lru_cache(maxsize=4)
def _read_rosters_csv_cached(rosters_csv: str) -> pl.DataFrame:
    return pl.read_csv(rosters_csv, schema_overrides=_ROSTERS_SCHEMA_OVERRIDES)


@lru_cache(maxsize=4)
def _read_val_series_csv_cached(series_csv: str) -> pl.DataFrame:
    return pl.read_csv(series_csv, schema_overrides=_SERIES_SCHEMA_OVERRIDES)


def load_val_games(
    *,
    valid_only: bool = True,
    finished_only: bool = False,
    config: AppConfig | None = None,
) -> pl.DataFrame:
    """Load VALORANT rows from meta/games.csv, filtering session_valid == True by default."""
    cfg = _resolve_config(config)
    df = _read_games_csv_cached(str(cfg.games_csv)).filter(pl.col("title") == "val")
    if valid_only:
        df = df.filter(pl.col("session_valid").fill_null(False))
    if finished_only:
        df = df.filter(pl.col("finished").fill_null(False))
    return df


def load_val_rosters(
    *,
    valid_only: bool = True,
    config: AppConfig | None = None,
) -> pl.DataFrame:
    """Load VALORANT rows from meta/rosters.csv, optionally restricted to valid games."""
    cfg = _resolve_config(config)
    rosters = _read_rosters_csv_cached(str(cfg.rosters_csv)).filter(pl.col("title") == "val")
    if valid_only:
        valid_keys = load_val_games(valid_only=True, config=cfg).select(
            "series_id", "game_id", "session"
        )
        rosters = rosters.join(valid_keys, on=["series_id", "game_id", "session"], how="semi")
    return rosters


def load_val_series_index(
    *,
    valid_only: bool = True,
    config: AppConfig | None = None,
) -> pl.DataFrame:
    """Load val/series.csv, optionally restricted to series with at least one valid game."""
    cfg = _resolve_config(config)
    series_df = _read_val_series_csv_cached(str(cfg.val_series_csv))
    if valid_only:
        valid_sids = load_val_games(valid_only=True, config=cfg).select("series_id").unique()
        series_df = series_df.join(valid_sids, on="series_id", how="semi")
    return series_df


def get_valid_series_ids(
    *,
    finished_only: bool = False,
    config: AppConfig | None = None,
) -> list[str]:
    """Return sorted list of VALORANT series_ids that have at least one valid game."""
    df = load_val_games(valid_only=True, finished_only=finished_only, config=config)
    return df.select("series_id").unique().sort("series_id")["series_id"].to_list()


def get_valid_game_sessions(
    series_id: str,
    *,
    finished_only: bool = False,
    config: AppConfig | None = None,
) -> dict[tuple[str, int], dict[str, Any]]:
    """Return {(game_id, session): game_meta_dict} for valid games in a series."""
    df = load_val_games(valid_only=True, finished_only=finished_only, config=config).filter(
        pl.col("series_id") == str(series_id)
    )
    return {(row["game_id"], int(row["session"])): row for row in df.iter_rows(named=True)}


def get_game_roster(
    series_id: str,
    game_id: str,
    session: int = 1,
    *,
    config: AppConfig | None = None,
) -> pl.DataFrame:
    """Fast lookup of the 10-player roster for a specific (series_id, game_id, session)."""
    return load_val_rosters(valid_only=False, config=config).filter(
        (pl.col("series_id") == str(series_id))
        & (pl.col("game_id") == str(game_id))
        & (pl.col("session") == int(session))
    )


def stream_jsonl_zst(path: Path) -> Iterator[dict[str, Any]]:
    """Stream a zstd-compressed JSONL file line by line without decompressing to disk."""
    with zstandard.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def stream_val_series(
    series_id: str,
    *,
    config: AppConfig | None = None,
) -> Iterator[dict[str, Any]]:
    """Stream GRID event envelopes for one VALORANT series."""
    cfg = _resolve_config(config)
    feed_path = cfg.feed_path(str(series_id))
    if not feed_path.exists():
        raise FileNotFoundError(f"VALORANT feed not found: {feed_path}")
    yield from stream_jsonl_zst(feed_path)


def stream_ability_supplement(
    series_id: str,
    *,
    in_grid_only: bool = True,
    config: AppConfig | None = None,
) -> Iterator[dict[str, Any]]:
    """Stream ability spatial supplement records for a VALORANT series if present."""
    cfg = _resolve_config(config)
    supp_path = cfg.supplement_path(str(series_id))
    if not supp_path.exists():
        return
    for rec in stream_jsonl_zst(supp_path):
        if in_grid_only and not rec.get("in_grid", False):
            continue
        yield rec


def load_ability_supplement_index(
    series_id: str,
    *,
    in_grid_only: bool = True,
    config: AppConfig | None = None,
) -> dict[str, dict[str, Any]]:
    """Build {grid_event_id: supplement_record} for O(1) joins during state tracking."""
    index: dict[str, dict[str, Any]] = {}
    for rec in stream_ability_supplement(series_id, in_grid_only=in_grid_only, config=config):
        grid_event_id = rec.get("grid_event_id")
        if grid_event_id:
            index[str(grid_event_id)] = rec
    return index
