"""Feature engineering pipeline for VALORANT Win Probability prediction.

Transforms TrackedGame / TrackedRound trajectories from src.state_tracker into a
leakage-free, zero-NaN Polars DataFrame suitable for GroupKFold training and
real-time per-round inference in backend/main.py.
"""

from __future__ import annotations

import argparse
import math
import multiprocessing
import time
from collections import deque
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

import polars as pl

from src.config import AppConfig, get_config
from src.data_loader import get_valid_series_ids, load_val_games
from src.state_tracker import (
    PlayerState,
    Position,
    RoundSnapshot,
    TrackedGame,
    TrackedRound,
    track_series,
)

# Events that occur only after round outcome is already determined (never feed to model).
TERMINAL_EVENTS: frozenset[str] = frozenset(
    {
        "player-completed-defuseBomb",
        "player-completed-explodeBomb",
        "team-won-round",
        "game-ended-round",
    }
)

# State-changing events always retained in the hybrid timeline regardless of 1 Hz spacing.
KEY_EVENTS: frozenset[str] = frozenset(
    {
        "round-ended-freezetime",
        "player-killed-player",
        "player-selfkilled-player",
        "player-teamkilled-player",
        "player-revived-player",
        "player-selfrevived-player",
        "player-completed-plantBomb",
        "player-completed-beginDefuseBomb",
        "player-completed-stopDefuseBomb",
        "player-completed-reachDefuseBombCheckpoint",
    }
)

RIFLE_WEAPONS: frozenset[str] = frozenset({"vandal", "phantom", "guardian", "bulldog"})
SNIPER_WEAPONS: frozenset[str] = frozenset({"operator", "outlaw", "marshal"})
MID_WEAPONS: frozenset[str] = frozenset({"spectre", "stinger", "judge", "bucky", "odin", "ares"})
PISTOL_WEAPONS: frozenset[str] = frozenset(
    {"sheriff", "ghost", "frenzy", "shorty", "classic", "melee"}
)

# Average VALORANT running speed with rifle/knife (~540-673 cm/s); conservative 540 cm/s.
RUN_SPEED_CM_PER_SEC: float = 540.0
POST_PLANT_DURATION_SEC: float = 45.0
PRE_PLANT_DURATION_SEC: float = 100.0
RECENT_ABILITY_WINDOW_SEC: float = 5.0

TARGET_COLUMN: str = "attacker_won"

# Non-model metadata columns preserved for grouping, evaluation, and UI timelines.
META_COLUMNS: tuple[str, ...] = (
    "series_id",
    "game_id",
    "game_number",
    "session",
    "sequence_number",
    "event_id",
    "event_type",
    "timestamp_sec",
)

CATEGORICAL_FEATURES: tuple[str, ...] = ("map_name",)

NUMERIC_FEATURES: tuple[str, ...] = (
    # Core combat & economy
    "alive_atk",
    "alive_def",
    "alive_diff",
    "ehp_atk",
    "ehp_def",
    "ehp_diff",
    "hp_atk",
    "hp_def",
    "armor_atk",
    "armor_def",
    "loadout_atk",
    "loadout_def",
    "loadout_diff",
    # Weapons (alive players per side)
    "rifles_atk",
    "rifles_def",
    "rifles_diff",
    "snipers_atk",
    "snipers_def",
    "operators_atk",
    "operators_def",
    "mid_weapons_atk",
    "mid_weapons_def",
    "pistols_atk",
    "pistols_def",
    # Utility & ultimates (current + causal 5s window)
    "util_charges_atk",
    "util_charges_def",
    "util_charges_diff",
    "ults_ready_atk",
    "ults_ready_def",
    "ults_ready_diff",
    "recent_util_used_atk_5s",
    "recent_util_used_def_5s",
    "recent_ult_used_atk_5s",
    "recent_ult_used_def_5s",
    "recent_supp_casts_atk_5s",
    "recent_supp_casts_def_5s",
    # Spike & clock
    "spike_planted",
    "spike_dropped",
    "time_remaining",
    "defuse_in_progress",
    "half_defused",
    "defuse_time_margin",
    "defuse_feasible",
    # Spatial (normalized by map.bounds)
    "atk_centroid_x",
    "atk_centroid_y",
    "def_centroid_x",
    "def_centroid_y",
    "atk_spread",
    "def_spread",
    "team_centroid_dist",
    "spike_pos_x",
    "spike_pos_y",
    "atk_dist_spike_mean",
    "atk_dist_spike_min",
    "def_dist_spike_mean",
    "def_dist_spike_min",
    "dist_spike_min_diff",
    "def_can_reach_spike_margin",
    # Round & match context
    "round_number",
    "score_diff",
    "is_pistol_round",
    "is_overtime",
)

FEATURE_COLUMNS: tuple[str, ...] = CATEGORICAL_FEATURES + NUMERIC_FEATURES

# Explicit Polars schema ensures deterministic dtypes even on empty/small batches.
FEATURE_TABLE_SCHEMA: dict[str, pl.DataType] = {
    "series_id": pl.Utf8,
    "game_id": pl.Utf8,
    "game_number": pl.Int32,
    "session": pl.Int32,
    "sequence_number": pl.Int32,
    "event_id": pl.Utf8,
    "event_type": pl.Utf8,
    "timestamp_sec": pl.Float32,
    "map_name": pl.Utf8,
    "alive_atk": pl.Int16,
    "alive_def": pl.Int16,
    "alive_diff": pl.Int16,
    "ehp_atk": pl.Int32,
    "ehp_def": pl.Int32,
    "ehp_diff": pl.Int32,
    "hp_atk": pl.Int32,
    "hp_def": pl.Int32,
    "armor_atk": pl.Int32,
    "armor_def": pl.Int32,
    "loadout_atk": pl.Int32,
    "loadout_def": pl.Int32,
    "loadout_diff": pl.Int32,
    "rifles_atk": pl.Int16,
    "rifles_def": pl.Int16,
    "rifles_diff": pl.Int16,
    "snipers_atk": pl.Int16,
    "snipers_def": pl.Int16,
    "operators_atk": pl.Int16,
    "operators_def": pl.Int16,
    "mid_weapons_atk": pl.Int16,
    "mid_weapons_def": pl.Int16,
    "pistols_atk": pl.Int16,
    "pistols_def": pl.Int16,
    "util_charges_atk": pl.Int16,
    "util_charges_def": pl.Int16,
    "util_charges_diff": pl.Int16,
    "ults_ready_atk": pl.Int16,
    "ults_ready_def": pl.Int16,
    "ults_ready_diff": pl.Int16,
    "recent_util_used_atk_5s": pl.Int16,
    "recent_util_used_def_5s": pl.Int16,
    "recent_ult_used_atk_5s": pl.Int16,
    "recent_ult_used_def_5s": pl.Int16,
    "recent_supp_casts_atk_5s": pl.Int16,
    "recent_supp_casts_def_5s": pl.Int16,
    "spike_planted": pl.Int8,
    "spike_dropped": pl.Int8,
    "time_remaining": pl.Float32,
    "defuse_in_progress": pl.Int8,
    "half_defused": pl.Int8,
    "defuse_time_margin": pl.Float32,
    "defuse_feasible": pl.Int8,
    "atk_centroid_x": pl.Float32,
    "atk_centroid_y": pl.Float32,
    "def_centroid_x": pl.Float32,
    "def_centroid_y": pl.Float32,
    "atk_spread": pl.Float32,
    "def_spread": pl.Float32,
    "team_centroid_dist": pl.Float32,
    "spike_pos_x": pl.Float32,
    "spike_pos_y": pl.Float32,
    "atk_dist_spike_mean": pl.Float32,
    "atk_dist_spike_min": pl.Float32,
    "def_dist_spike_mean": pl.Float32,
    "def_dist_spike_min": pl.Float32,
    "dist_spike_min_diff": pl.Float32,
    "def_can_reach_spike_margin": pl.Float32,
    "round_number": pl.Int16,
    "score_diff": pl.Int16,
    "is_pistol_round": pl.Int8,
    "is_overtime": pl.Int8,
    "attacker_won": pl.Int8,
}


def _parse_iso_seconds(ts: str | None) -> float | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts).timestamp()
    except ValueError:
        return None


def _extract_bounds(map_bounds: dict[str, Any] | None) -> tuple[float, float, float, float, float]:
    """Return (min_x, min_y, span_x, span_y, diag) with safe non-zero spans."""
    if isinstance(map_bounds, dict):
        bmin = map_bounds.get("min") or {}
        bmax = map_bounds.get("max") or {}
        if all(k in bmin and k in bmax for k in ("x", "y")):
            min_x = float(bmin["x"])
            min_y = float(bmin["y"])
            span_x = max(1.0, float(bmax["x"]) - min_x)
            span_y = max(1.0, float(bmax["y"]) - min_y)
            diag = math.hypot(span_x, span_y)
            return min_x, min_y, span_x, span_y, diag
    # Fallback bounds (~120m x 120m standard VALORANT map scale) if metadata missing.
    return -6000.0, -6000.0, 12000.0, 12000.0, math.hypot(12000.0, 12000.0)


def _norm_xy(
    pos: Position, min_x: float, min_y: float, span_x: float, span_y: float
) -> tuple[float, float]:
    nx = (pos.x - min_x) / span_x
    ny = (pos.y - min_y) / span_y
    return max(-0.25, min(1.25, nx)), max(-0.25, min(1.25, ny))


def normalize_position(
    pos: Position | None,
    map_bounds: dict[str, Any] | None,
) -> tuple[float, float] | None:
    """Normalize a world-space Position to [0, 1] coordinates using map.bounds."""
    if pos is None:
        return None
    min_x, min_y, span_x, span_y, _ = _extract_bounds(map_bounds)
    nx = (pos.x - min_x) / span_x
    ny = (pos.y - min_y) / span_y
    return max(0.0, min(1.0, nx)), max(0.0, min(1.0, ny))


def _count_weapons(players: Sequence[PlayerState]) -> tuple[int, int, int, int, int]:
    """Return (rifles, snipers, operators, mid_weapons, pistols) across alive players."""
    rifles = 0
    snipers = 0
    operators = 0
    mid = 0
    pistols = 0
    for p in players:
        w = p.primary_weapon
        if w in RIFLE_WEAPONS:
            rifles += 1
        elif w in SNIPER_WEAPONS:
            snipers += 1
            if w == "operator":
                operators += 1
        elif w in MID_WEAPONS:
            mid += 1
        else:
            pistols += 1
    return rifles, snipers, operators, mid, pistols


def _compute_spatial_features(
    atk_alive: Sequence[PlayerState],
    def_alive: Sequence[PlayerState],
    spike_pos: Position | None,
    map_bounds: dict[str, Any] | None,
) -> tuple[dict[str, float], float]:
    """Compute map-normalized spatial features and raw defender min distance to spike (cm)."""
    min_x, min_y, span_x, span_y, diag = _extract_bounds(map_bounds)

    atk_positions = [p.position for p in atk_alive if p.position is not None]
    def_positions = [p.position for p in def_alive if p.position is not None]

    if atk_positions:
        atk_cx_cm = sum(p.x for p in atk_positions) / len(atk_positions)
        atk_cy_cm = sum(p.y for p in atk_positions) / len(atk_positions)
        atk_cx, atk_cy = _norm_xy(Position(atk_cx_cm, atk_cy_cm), min_x, min_y, span_x, span_y)
        atk_spread = (
            sum(math.hypot(p.x - atk_cx_cm, p.y - atk_cy_cm) for p in atk_positions)
            / (len(atk_positions) * diag)
            if len(atk_positions) > 1
            else 0.0
        )
    else:
        atk_cx_cm = atk_cy_cm = 0.0
        atk_cx = atk_cy = 0.5
        atk_spread = 0.0

    if def_positions:
        def_cx_cm = sum(p.x for p in def_positions) / len(def_positions)
        def_cy_cm = sum(p.y for p in def_positions) / len(def_positions)
        def_cx, def_cy = _norm_xy(Position(def_cx_cm, def_cy_cm), min_x, min_y, span_x, span_y)
        def_spread = (
            sum(math.hypot(p.x - def_cx_cm, p.y - def_cy_cm) for p in def_positions)
            / (len(def_positions) * diag)
            if len(def_positions) > 1
            else 0.0
        )
    else:
        def_cx_cm = def_cy_cm = 0.0
        def_cx = def_cy = 0.5
        def_spread = 0.0

    if atk_positions and def_positions:
        team_centroid_dist = math.hypot(atk_cx_cm - def_cx_cm, atk_cy_cm - def_cy_cm) / diag
    else:
        team_centroid_dist = 1.0

    if spike_pos is not None:
        sx, sy = _norm_xy(spike_pos, min_x, min_y, span_x, span_y)
        if atk_positions:
            atk_dists_cm = [math.hypot(p.x - spike_pos.x, p.y - spike_pos.y) for p in atk_positions]
            atk_dist_mean = (sum(atk_dists_cm) / len(atk_dists_cm)) / diag
            atk_dist_min = min(atk_dists_cm) / diag
        else:
            atk_dist_mean = 1.0
            atk_dist_min = 1.0

        if def_positions:
            def_dists_cm = [math.hypot(p.x - spike_pos.x, p.y - spike_pos.y) for p in def_positions]
            def_min_cm = min(def_dists_cm)
            def_dist_mean = (sum(def_dists_cm) / len(def_dists_cm)) / diag
            def_dist_min = def_min_cm / diag
        else:
            def_min_cm = diag
            def_dist_mean = 1.0
            def_dist_min = 1.0
    else:
        sx = sy = 0.5
        atk_dist_mean = atk_dist_min = 0.5
        def_dist_mean = def_dist_min = 0.5
        def_min_cm = diag * 0.5

    features = {
        "atk_centroid_x": float(atk_cx),
        "atk_centroid_y": float(atk_cy),
        "def_centroid_x": float(def_cx),
        "def_centroid_y": float(def_cy),
        "atk_spread": float(atk_spread),
        "def_spread": float(def_spread),
        "team_centroid_dist": float(team_centroid_dist),
        "spike_pos_x": float(sx),
        "spike_pos_y": float(sy),
        "atk_dist_spike_mean": float(atk_dist_mean),
        "atk_dist_spike_min": float(atk_dist_min),
        "def_dist_spike_mean": float(def_dist_mean),
        "def_dist_spike_min": float(def_dist_min),
        "dist_spike_min_diff": float(def_dist_min - atk_dist_min),
    }
    return features, float(def_min_cm)


def snapshot_to_feature_row(
    snapshot: RoundSnapshot,
    *,
    map_bounds: dict[str, Any] | None = None,
    timestamp_sec: float = 0.0,
    time_remaining_sec: float | None = None,
    recent_ability_counts: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Convert a single RoundSnapshot into a leakage-free, zero-NaN feature dict."""
    atk_alive = [
        p for p in snapshot.players.values() if p.alive and p.team_id == snapshot.attacker_team_id
    ]
    def_alive = [
        p for p in snapshot.players.values() if p.alive and p.team_id == snapshot.defender_team_id
    ]

    rifles_atk, snipers_atk, ops_atk, mid_atk, pistols_atk = _count_weapons(atk_alive)
    rifles_def, snipers_def, ops_def, mid_def, pistols_def = _count_weapons(def_alive)

    spike_planted = 1 if snapshot.spike_state == "planted" else 0
    spike_dropped = 1 if snapshot.spike_state == "dropped" else 0
    defuse_in_progress = 1 if snapshot.spike_defusing else 0
    half_defused = 1 if snapshot.spike_half_defused else 0

    if time_remaining_sec is None:
        max_clock = POST_PLANT_DURATION_SEC if spike_planted else PRE_PLANT_DURATION_SEC
        time_rem = max(0.0, min(max_clock, float(snapshot.clock_seconds)))
    else:
        time_rem = max(0.0, float(time_remaining_sec))

    if spike_planted:
        required_defuse = 3.5 if half_defused else 7.0
        defuse_margin = time_rem - required_defuse
        defuse_feasible = 1 if defuse_margin >= 0.0 else 0
    else:
        defuse_margin = 0.0
        defuse_feasible = 1

    spatial, def_min_cm = _compute_spatial_features(
        atk_alive, def_alive, snapshot.spike_position, map_bounds
    )

    if spike_planted:
        if def_alive:
            run_time_sec = 0.0 if defuse_in_progress else (def_min_cm / RUN_SPEED_CM_PER_SEC)
            def_can_reach_margin = defuse_margin - run_time_sec
        else:
            def_can_reach_margin = -POST_PLANT_DURATION_SEC
    else:
        def_can_reach_margin = 0.0

    rec = recent_ability_counts or {}
    loadout_atk = int(snapshot.attacker_alive_loadout_value)
    loadout_def = int(snapshot.defender_alive_loadout_value)
    rnum = int(snapshot.round_number)

    row: dict[str, Any] = {
        # Metadata (never passed to model)
        "series_id": str(snapshot.series_id),
        "game_id": str(snapshot.game_id),
        "game_number": int(snapshot.game_number),
        "session": int(snapshot.session),
        "sequence_number": int(snapshot.sequence_number),
        "event_id": str(snapshot.event_id),
        "event_type": str(snapshot.event_type),
        "timestamp_sec": float(max(0.0, timestamp_sec)),
        # Categorical feature
        "map_name": (snapshot.map_name or "unknown").lower(),
        # Core
        "alive_atk": int(snapshot.attacker_alive),
        "alive_def": int(snapshot.defender_alive),
        "alive_diff": int(snapshot.attacker_alive - snapshot.defender_alive),
        "ehp_atk": int(snapshot.attacker_effective_hp),
        "ehp_def": int(snapshot.defender_effective_hp),
        "ehp_diff": int(snapshot.attacker_effective_hp - snapshot.defender_effective_hp),
        "hp_atk": int(snapshot.attacker_total_hp),
        "hp_def": int(snapshot.defender_total_hp),
        "armor_atk": int(snapshot.attacker_total_armor),
        "armor_def": int(snapshot.defender_total_armor),
        "loadout_atk": loadout_atk,
        "loadout_def": loadout_def,
        "loadout_diff": loadout_atk - loadout_def,
        # Weapons
        "rifles_atk": rifles_atk,
        "rifles_def": rifles_def,
        "rifles_diff": rifles_atk - rifles_def,
        "snipers_atk": snipers_atk,
        "snipers_def": snipers_def,
        "operators_atk": ops_atk,
        "operators_def": ops_def,
        "mid_weapons_atk": mid_atk,
        "mid_weapons_def": mid_def,
        "pistols_atk": pistols_atk,
        "pistols_def": pistols_def,
        # Utility & Ultimates
        "util_charges_atk": int(snapshot.attacker_utility_charges),
        "util_charges_def": int(snapshot.defender_utility_charges),
        "util_charges_diff": int(
            snapshot.attacker_utility_charges - snapshot.defender_utility_charges
        ),
        "ults_ready_atk": int(snapshot.attacker_ultimates_ready),
        "ults_ready_def": int(snapshot.defender_ultimates_ready),
        "ults_ready_diff": int(
            snapshot.attacker_ultimates_ready - snapshot.defender_ultimates_ready
        ),
        "recent_util_used_atk_5s": int(rec.get("util_atk", 0)),
        "recent_util_used_def_5s": int(rec.get("util_def", 0)),
        "recent_ult_used_atk_5s": int(rec.get("ult_atk", 0)),
        "recent_ult_used_def_5s": int(rec.get("ult_def", 0)),
        "recent_supp_casts_atk_5s": int(rec.get("supp_atk", 0)),
        "recent_supp_casts_def_5s": int(rec.get("supp_def", 0)),
        # Spike & Clock
        "spike_planted": spike_planted,
        "spike_dropped": spike_dropped,
        "time_remaining": float(time_rem),
        "defuse_in_progress": defuse_in_progress,
        "half_defused": half_defused,
        "defuse_time_margin": float(defuse_margin),
        "defuse_feasible": defuse_feasible,
        # Spatial
        **spatial,
        "def_can_reach_spike_margin": float(def_can_reach_margin),
        # Context
        "round_number": rnum,
        "score_diff": int(snapshot.attacker_score - snapshot.defender_score),
        "is_pistol_round": 1 if rnum in (1, 13) else 0,
        "is_overtime": 1 if rnum >= 25 else 0,
        # Target (-1 if unknown during live inference)
        "attacker_won": (
            int(snapshot.attacker_won) if snapshot.attacker_won is not None else -1
        ),
    }
    return row


def extract_round_frames(
    rnd: TrackedRound,
    *,
    map_bounds: dict[str, Any] | None = None,
    sample_interval_sec: float = 1.0,
    hybrid_sample: bool = True,
    require_label: bool = True,
) -> list[tuple[RoundSnapshot, dict[str, Any]]]:
    """Extract aligned (RoundSnapshot, feature_row) pairs from one TrackedRound.

    Strictly causal: rolling 5s ability usage windows look only backward in time,
    and post-outcome terminal events are excluded.
    """
    if require_label and rnd.attacker_won is None:
        return []

    live_snaps = [
        s
        for s in rnd.snapshots
        if s.phase == "live" and s.event_type not in TERMINAL_EVENTS
    ]
    if not live_snaps:
        return []

    round_start_epoch = _parse_iso_seconds(live_snaps[0].occurred_at)
    planted_epoch: float | None = None

    # Causal sliding window storing (ts_sec, side, is_ult, is_supp_ok)
    ability_window: deque[tuple[float, str, bool, bool]] = deque()

    frames: list[tuple[RoundSnapshot, dict[str, Any]]] = []
    last_emitted_ts: float | None = None
    last_ts: float = 0.0

    for idx, snap in enumerate(live_snaps):
        epoch = _parse_iso_seconds(snap.occurred_at)
        if epoch is not None and round_start_epoch is not None:
            ts_sec = max(last_ts, epoch - round_start_epoch)
        else:
            ts_sec = last_ts
        last_ts = ts_sec

        if snap.spike_state == "planted" and planted_epoch is None:
            planted_epoch = _parse_iso_seconds(snap.spike_planted_at) or epoch

        # Update causal 5s ability window on every live event (even ones not emitted)
        if snap.event_type == "player-used-ability":
            side = snap.actor_side or ""
            is_ult = False
            is_supp_ok = False
            if snap.ability_cast_meta:
                is_ult = snap.ability_cast_meta.get("slot") == "ULTIMATE"
                is_supp_ok = snap.ability_cast_meta.get("quality") == "ok"
            elif snap.actor_id and snap.target_id:
                caster = snap.players.get(snap.actor_id)
                if caster and snap.target_id in caster.abilities:
                    is_ult = caster.abilities[snap.target_id].is_ultimate
            if side in ("attacker", "defender"):
                ability_window.append((ts_sec, side, is_ult, is_supp_ok))

        cutoff = ts_sec - RECENT_ABILITY_WINDOW_SEC
        while ability_window and ability_window[0][0] < cutoff:
            ability_window.popleft()

        is_key = (idx == 0) or (snap.event_type in KEY_EVENTS)
        interval_elapsed = (
            last_emitted_ts is None or (ts_sec - last_emitted_ts) >= sample_interval_sec
        )
        if hybrid_sample and not (is_key or interval_elapsed):
            continue

        # Compute sub-second time_remaining for post-plant accuracy
        if snap.spike_state == "planted":
            if epoch is not None and planted_epoch is not None:
                time_rem = max(
                    0.0, min(POST_PLANT_DURATION_SEC, POST_PLANT_DURATION_SEC - (epoch - planted_epoch))
                )
            else:
                time_rem = max(0.0, min(POST_PLANT_DURATION_SEC, float(snap.clock_seconds)))
        else:
            time_rem = max(0.0, min(PRE_PLANT_DURATION_SEC, float(snap.clock_seconds)))

        rec_counts = {
            "util_atk": 0,
            "util_def": 0,
            "ult_atk": 0,
            "ult_def": 0,
            "supp_atk": 0,
            "supp_def": 0,
        }
        for _, side, is_ult, is_supp_ok in ability_window:
            suffix = "atk" if side == "attacker" else "def"
            rec_counts[f"util_{suffix}"] += 1
            if is_ult:
                rec_counts[f"ult_{suffix}"] += 1
            if is_supp_ok:
                rec_counts[f"supp_{suffix}"] += 1

        row = snapshot_to_feature_row(
            snap,
            map_bounds=map_bounds,
            timestamp_sec=ts_sec,
            time_remaining_sec=time_rem,
            recent_ability_counts=rec_counts,
        )
        frames.append((snap, row))
        last_emitted_ts = ts_sec

    return frames


def extract_round_rows(
    rnd: TrackedRound,
    *,
    map_bounds: dict[str, Any] | None = None,
    sample_interval_sec: float = 1.0,
    hybrid_sample: bool = True,
    require_label: bool = True,
) -> list[dict[str, Any]]:
    """Extract hybrid-sampled (1 Hz + key events) feature rows from one TrackedRound."""
    return [
        row
        for _, row in extract_round_frames(
            rnd,
            map_bounds=map_bounds,
            sample_interval_sec=sample_interval_sec,
            hybrid_sample=hybrid_sample,
            require_label=require_label,
        )
    ]


def build_feature_table(
    games: Iterable[TrackedGame],
    *,
    sample_interval_sec: float = 1.0,
    hybrid_sample: bool = True,
    require_label: bool = True,
) -> pl.DataFrame:
    """Flatten tracked games into a typed, zero-NaN Polars DataFrame."""
    rows: list[dict[str, Any]] = []
    for game in games:
        for rnd in game.rounds:
            rows.extend(
                extract_round_rows(
                    rnd,
                    map_bounds=game.map_bounds,
                    sample_interval_sec=sample_interval_sec,
                    hybrid_sample=hybrid_sample,
                    require_label=require_label,
                )
            )
    if not rows:
        return pl.DataFrame(schema=FEATURE_TABLE_SCHEMA)
    return pl.DataFrame(rows, schema=FEATURE_TABLE_SCHEMA)


def _extract_series_worker(
    args: tuple[str, str, set[tuple[str, int]], float, bool],
) -> tuple[str, list[dict[str, Any]], int, int]:
    """Top-level picklable worker for parallel series feature extraction."""
    series_id, data_dir, valid_keys, sample_interval_sec, join_supplement = args
    cfg = get_config(stl_data_dir=data_dir)
    games = track_series(
        series_id,
        join_ability_supplement=join_supplement,
        valid_games_only=False,
        config=cfg,
    )
    games = [g for g in games if (g.game_id, g.session) in valid_keys]
    rows: list[dict[str, Any]] = []
    n_rounds = 0
    for game in games:
        for rnd in game.rounds:
            r_rows = extract_round_rows(
                rnd,
                map_bounds=game.map_bounds,
                sample_interval_sec=sample_interval_sec,
                hybrid_sample=True,
                require_label=True,
            )
            if r_rows:
                n_rounds += 1
                rows.extend(r_rows)
    return series_id, rows, len(games), n_rounds


def build_dataset_for_series(
    series_ids: Sequence[str],
    *,
    sample_interval_sec: float = 1.0,
    join_ability_supplement: bool = True,
    workers: int = 1,
    config: AppConfig | None = None,
) -> pl.DataFrame:
    """Stream and extract tabular features across multiple valid VALORANT series."""
    cfg = config or get_config()
    cfg.validate_data_dir()

    # Precompute valid (game_id, session) keys once in parent so spawned workers skip CSV reads.
    valid_df = load_val_games(valid_only=True, config=cfg).filter(
        pl.col("series_id").is_in([str(s) for s in series_ids])
    )
    keys_by_series: dict[str, set[tuple[str, int]]] = {}
    for row in valid_df.select(["series_id", "game_id", "session"]).iter_rows():
        sid_str, gid_str, sess_int = str(row[0]), str(row[1]), int(row[2])
        keys_by_series.setdefault(sid_str, set()).add((gid_str, sess_int))

    tasks = [
        (
            str(sid),
            str(cfg.stl_data_dir),
            keys_by_series.get(str(sid), set()),
            float(sample_interval_sec),
            bool(join_ability_supplement),
        )
        for sid in series_ids
        if keys_by_series.get(str(sid))
    ]

    all_rows: list[dict[str, Any]] = []
    if workers > 1 and len(tasks) > 1:
        # Use 'spawn' to avoid Linux fork() deadlocks after Polars initializes Rayon threads.
        mp_ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=min(workers, len(tasks)),
            mp_context=mp_ctx,
        ) as pool:
            futures = [pool.submit(_extract_series_worker, task) for task in tasks]
            for fut in as_completed(futures):
                _, rows, _, _ = fut.result()
                all_rows.extend(rows)
    else:
        for task in tasks:
            _, rows, _, _ = _extract_series_worker(task)
            all_rows.extend(rows)

    if not all_rows:
        return pl.DataFrame(schema=FEATURE_TABLE_SCHEMA)

    df = pl.DataFrame(all_rows, schema=FEATURE_TABLE_SCHEMA)
    return df.sort(["series_id", "game_id", "session", "round_number", "sequence_number"])


def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="Extract hybrid-sampled VALORANT win-probability features to a local cache."
    )
    parser.add_argument(
        "--max-series",
        type=int,
        default=None,
        help="Limit number of valid finished VALORANT series to process (default: all).",
    )
    parser.add_argument(
        "--series-ids",
        nargs="+",
        default=None,
        help="Explicit list of GRID series IDs to extract instead of scanning meta/games.csv.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("cache/features_sample.parquet"),
        help="Output .parquet path (must stay in gitignored cache/).",
    )
    parser.add_argument(
        "--sample-interval",
        type=float,
        default=1.0,
        help="Minimum interval in seconds for non-key timeline sampling (default: 1.0).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of parallel worker processes (default: 4).",
    )
    parser.add_argument(
        "--no-supplement",
        action="store_true",
        help="Skip joining val-ability-supplements (slightly faster, omits supp cast counts).",
    )
    args = parser.parse_args()

    cfg = get_config()
    cfg.validate_data_dir()

    if args.series_ids:
        series_ids = [str(s) for s in args.series_ids]
    else:
        series_ids = get_valid_series_ids(finished_only=True, config=cfg)
        if args.max_series is not None and args.max_series > 0:
            series_ids = series_ids[: args.max_series]

    t0 = time.perf_counter()
    print(
        f"Extracting features for {len(series_ids)} valid VALORANT series "
        f"(workers={args.workers}, interval={args.sample_interval}s)..."
    )
    df = build_dataset_for_series(
        series_ids,
        sample_interval_sec=args.sample_interval,
        join_ability_supplement=not args.no_supplement,
        workers=args.workers,
        config=cfg,
    )
    elapsed = time.perf_counter() - t0

    # Strict zero-null verification across all columns
    null_counts = {col: int(df[col].null_count()) for col in df.columns if df[col].null_count() > 0}
    if null_counts:
        raise ValueError(f"Found unexpected nulls in feature table: {null_counts}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(args.out)

    n_series = df["series_id"].n_unique() if len(df) else 0
    n_games = df["game_id"].n_unique() if len(df) else 0
    n_rounds = df.select(["game_id", "session", "round_number"]).n_unique() if len(df) else 0
    atk_wr = float(df[TARGET_COLUMN].mean()) if len(df) else 0.0

    print(f"Saved {len(df):,} rows to {args.out} in {elapsed:.2f}s")
    print(
        f"Coverage: {n_series} series | {n_games} games | {n_rounds} rounds | "
        f"features={len(FEATURE_COLUMNS)} | attacker_win_rate={atk_wr:.3f} | nulls=0"
    )


if __name__ == "__main__":
    _cli()
