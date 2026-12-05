"""Event-by-event VALORANT state machine for GRID series feeds.

Reconstructs full round state at each timestamp by maintaining an in-memory
snapshot synchronized on `includesFullState == true` events and incrementally
merged by ID across partial `seriesState` and `seriesStateDelta` payloads.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from src.config import AppConfig, get_config
from src.data_loader import (
    get_valid_game_sessions,
    load_ability_supplement_index,
    stream_val_series,
)

# Priority order for determining a player's primary weapon from inventory items.
WEAPON_PRIORITY: dict[str, tuple[int, str]] = {
    "operator": (100, "sniper"),
    "odin": (95, "heavy"),
    "vandal": (90, "rifle"),
    "phantom": (90, "rifle"),
    "outlaw": (82, "sniper"),
    "guardian": (80, "rifle"),
    "bulldog": (75, "rifle"),
    "judge": (70, "shotgun"),
    "ares": (68, "heavy"),
    "spectre": (65, "smg"),
    "marshal": (62, "sniper"),
    "stinger": (55, "smg"),
    "bucky": (50, "shotgun"),
    "sheriff": (45, "sidearm"),
    "ghost": (35, "sidearm"),
    "frenzy": (32, "sidearm"),
    "shorty": (25, "sidearm"),
    "classic": (20, "sidearm"),
    "melee": (0, "melee"),
}

_DAMAGE_EVENTS = frozenset(
    {
        "player-damaged-player",
        "player-selfdamaged-player",
        "player-teamdamaged-player",
    }
)

_KILL_EVENTS = frozenset(
    {
        "player-killed-player",
        "player-selfkilled-player",
        "player-teamkilled-player",
    }
)

_REVIVE_EVENTS = frozenset(
    {
        "player-revived-player",
        "player-selfrevived-player",
    }
)


@dataclass
class Position:
    x: float
    y: float
    z: float | None = None


@dataclass
class AbilityState:
    ability_id: str
    name: str
    charges: int = 0
    ready: bool = False
    is_ultimate: bool = False


@dataclass
class PlayerState:
    player_id: str
    name: str
    team_id: str
    side: str = ""
    character: str = ""
    alive: bool = True
    current_health: int = 100
    max_health: int = 100
    current_armor: int = 0
    money: int = 0
    loadout_value: int = 0
    net_worth: int = 0
    inventory: list[str] = field(default_factory=list)
    has_spike: bool = False
    abilities: dict[str, AbilityState] = field(default_factory=dict)
    ultimate_points: int = 0
    position: Position | None = None
    kills_round: int = 0
    deaths_round: int = 0

    @property
    def effective_hp(self) -> int:
        if not self.alive:
            return 0
        return max(0, self.current_health) + max(0, self.current_armor)

    @property
    def primary_weapon(self) -> str:
        best_weapon = "classic"
        best_score = -1
        for item_id in self.inventory:
            if item_id == "spike":
                continue
            score, _ = WEAPON_PRIORITY.get(item_id, (10, "other"))
            if score > best_score:
                best_score = score
                best_weapon = item_id
        return best_weapon

    @property
    def primary_weapon_tier(self) -> str:
        return WEAPON_PRIORITY.get(self.primary_weapon, (10, "other"))[1]

    @property
    def utility_charges(self) -> int:
        return sum(max(0, ab.charges) for ab in self.abilities.values() if not ab.is_ultimate)

    @property
    def ultimate_ready(self) -> bool:
        return any(ab.ready for ab in self.abilities.values() if ab.is_ultimate)

    def copy(self) -> PlayerState:
        return PlayerState(
            player_id=self.player_id,
            name=self.name,
            team_id=self.team_id,
            side=self.side,
            character=self.character,
            alive=self.alive,
            current_health=self.current_health,
            max_health=self.max_health,
            current_armor=self.current_armor,
            money=self.money,
            loadout_value=self.loadout_value,
            net_worth=self.net_worth,
            inventory=list(self.inventory),
            has_spike=self.has_spike,
            abilities={
                k: AbilityState(
                    ability_id=v.ability_id,
                    name=v.name,
                    charges=v.charges,
                    ready=v.ready,
                    is_ultimate=v.is_ultimate,
                )
                for k, v in self.abilities.items()
            },
            ultimate_points=self.ultimate_points,
            position=Position(self.position.x, self.position.y, self.position.z)
            if self.position
            else None,
            kills_round=self.kills_round,
            deaths_round=self.deaths_round,
        )


@dataclass
class TeamState:
    team_id: str
    name: str
    side: str = ""
    score: int = 0
    money: int = 0
    loadout_value: int = 0
    net_worth: int = 0
    players: dict[str, PlayerState] = field(default_factory=dict)


@dataclass
class RoundSnapshot:
    series_id: str
    game_id: str
    game_number: int
    session: int
    map_name: str
    round_number: int
    sequence_number: int
    event_id: str
    event_type: str
    occurred_at: str
    phase: str  # "freezetime" | "live" | "post_round"
    clock_seconds: int
    attacker_team_id: str
    defender_team_id: str
    attacker_name: str
    defender_name: str
    attacker_score: int
    defender_score: int
    attacker_alive: int
    defender_alive: int
    attacker_total_hp: int
    defender_total_hp: int
    attacker_total_armor: int
    defender_total_armor: int
    attacker_effective_hp: int
    defender_effective_hp: int
    attacker_loadout_value: int
    defender_loadout_value: int
    attacker_alive_loadout_value: int
    defender_alive_loadout_value: int
    attacker_utility_charges: int
    defender_utility_charges: int
    attacker_ultimates_ready: int
    defender_ultimates_ready: int
    spike_state: str  # "carried" | "dropped" | "planted" | "defused" | "exploded"
    spike_carrier_id: str | None
    spike_position: Position | None
    spike_planted_at: str | None
    spike_defusing: bool
    spike_half_defused: bool
    players: dict[str, PlayerState]
    actor_id: str | None = None
    actor_side: str | None = None
    target_id: str | None = None
    target_side: str | None = None
    ability_cast_meta: dict[str, Any] | None = None
    attacker_won: bool | None = None
    win_type: str | None = None


@dataclass
class TrackedRound:
    series_id: str
    game_id: str
    game_number: int
    session: int
    map_name: str
    round_number: int
    attacker_team_id: str = ""
    defender_team_id: str = ""
    attacker_name: str = ""
    defender_name: str = ""
    winner_team_id: str | None = None
    attacker_won: bool | None = None
    win_type: str | None = None
    snapshots: list[RoundSnapshot] = field(default_factory=list)


@dataclass
class TrackedGame:
    series_id: str
    game_id: str
    game_number: int
    session: int
    map_name: str = ""
    map_bounds: dict[str, Any] | None = None
    rounds: list[TrackedRound] = field(default_factory=list)


class _ActiveGameState:
    """Mutable in-memory game state synchronized across GRID events."""

    def __init__(self, series_id: str, game_id: str, game_number: int, session: int) -> None:
        self.series_id = series_id
        self.game_id = game_id
        self.game_number = game_number
        self.session = session
        self.map_name: str = ""
        self.map_bounds: dict[str, Any] | None = None
        self.clock_seconds: int = 0
        self.teams: dict[str, TeamState] = {}
        self.player_to_team: dict[str, str] = {}

        # Round-scoped mutable state
        self.round_number: int = 0
        self.phase: str = "freezetime"
        self.spike_state: str = "carried"
        self.spike_carrier_id: str | None = None
        self.spike_position: Position | None = None
        self.spike_planted_at: str | None = None
        self.spike_defusing: bool = False
        self.spike_half_defused: bool = False
        self.current_round: TrackedRound | None = None
        self.tracked_game = TrackedGame(
            series_id=series_id,
            game_id=game_id,
            game_number=game_number,
            session=session,
        )

    def get_player(self, player_id: str) -> PlayerState | None:
        team_id = self.player_to_team.get(player_id)
        if team_id and team_id in self.teams:
            return self.teams[team_id].players.get(player_id)
        for team in self.teams.values():
            if player_id in team.players:
                self.player_to_team[player_id] = team.team_id
                return team.players[player_id]
        return None

    def get_sides(self) -> tuple[TeamState | None, TeamState | None]:
        attacker: TeamState | None = None
        defender: TeamState | None = None
        for team in self.teams.values():
            if team.side == "attacker":
                attacker = team
            elif team.side == "defender":
                defender = team
        return attacker, defender

    def sync_from_full_game(self, game_payload: dict[str, Any]) -> None:
        """Replace/refresh game, team, and player state from an includesFullState snapshot."""
        if game_payload.get("sequenceNumber") is not None:
            self.game_number = int(game_payload["sequenceNumber"])
            self.tracked_game.game_number = self.game_number

        map_info = game_payload.get("map")
        if isinstance(map_info, dict):
            if map_info.get("name"):
                self.map_name = str(map_info["name"])
                self.tracked_game.map_name = self.map_name
            if map_info.get("bounds"):
                self.map_bounds = map_info["bounds"]
                self.tracked_game.map_bounds = self.map_bounds

        clock = game_payload.get("clock")
        if isinstance(clock, dict) and clock.get("currentSeconds") is not None:
            self.clock_seconds = int(clock["currentSeconds"])

        for t_raw in game_payload.get("teams", []):
            tid = str(t_raw["id"])
            team = self.teams.get(tid)
            if team is None:
                team = TeamState(team_id=tid, name=str(t_raw.get("name", "")))
                self.teams[tid] = team
            if t_raw.get("name") is not None:
                team.name = str(t_raw["name"])
            if t_raw.get("side") is not None:
                team.side = str(t_raw["side"])
            if t_raw.get("score") is not None:
                team.score = int(t_raw["score"])
            if t_raw.get("money") is not None:
                team.money = int(t_raw["money"])
            if t_raw.get("loadoutValue") is not None:
                team.loadout_value = int(t_raw["loadoutValue"])
            if t_raw.get("netWorth") is not None:
                team.net_worth = int(t_raw["netWorth"])

            for p_raw in t_raw.get("players", []):
                pid = str(p_raw["id"])
                self.player_to_team[pid] = tid
                player = team.players.get(pid)
                if player is None:
                    player = PlayerState(
                        player_id=pid,
                        name=str(p_raw.get("name", "")),
                        team_id=tid,
                        side=team.side,
                    )
                    team.players[pid] = player
                player.team_id = tid
                player.side = team.side
                if p_raw.get("name") is not None:
                    player.name = str(p_raw["name"])
                char_info = p_raw.get("character")
                if isinstance(char_info, dict) and char_info.get("id"):
                    player.character = str(char_info["id"])
                if p_raw.get("alive") is not None:
                    player.alive = bool(p_raw["alive"])
                if p_raw.get("currentHealth") is not None:
                    player.current_health = max(0, int(p_raw["currentHealth"]))
                if p_raw.get("maxHealth") is not None:
                    player.max_health = int(p_raw["maxHealth"])
                if p_raw.get("currentArmor") is not None:
                    player.current_armor = max(0, int(p_raw["currentArmor"]))
                if p_raw.get("money") is not None:
                    player.money = int(p_raw["money"])
                if p_raw.get("loadoutValue") is not None:
                    player.loadout_value = int(p_raw["loadoutValue"])
                if p_raw.get("netWorth") is not None:
                    player.net_worth = int(p_raw["netWorth"])
                if p_raw.get("ultimatePoints") is not None:
                    player.ultimate_points = int(p_raw["ultimatePoints"])

                pos = p_raw.get("position")
                if isinstance(pos, dict) and "x" in pos and "y" in pos:
                    player.position = Position(float(pos["x"]), float(pos["y"]))

                inv = p_raw.get("inventory")
                if isinstance(inv, dict) and isinstance(inv.get("items"), list):
                    items = [
                        str(it["id"])
                        for it in inv["items"]
                        if isinstance(it, dict) and it.get("id") and it.get("quantity", 1) > 0
                    ]
                    player.inventory = items
                    player.has_spike = "spike" in items

                abilities_raw = p_raw.get("abilities")
                if isinstance(abilities_raw, list) and abilities_raw:
                    new_abilities: dict[str, AbilityState] = {}
                    for idx, ab in enumerate(abilities_raw):
                        if not isinstance(ab, dict) or not ab.get("id"):
                            continue
                        ab_id = str(ab["id"])
                        new_abilities[ab_id] = AbilityState(
                            ability_id=ab_id,
                            name=str(ab.get("name", ab_id)),
                            charges=max(0, int(ab.get("charges", 0))),
                            ready=bool(ab.get("ready", False)),
                            is_ultimate=(idx == 3),
                        )
                    player.abilities = new_abilities

        # Sync spike carrier from full inventory when spike hasn't been planted yet
        if self.spike_state in ("carried", "dropped"):
            carrier = next(
                (p for t in self.teams.values() for p in t.players.values() if p.has_spike),
                None,
            )
            if carrier is not None:
                self.spike_state = "carried"
                self.spike_carrier_id = carrier.player_id
                self.spike_position = carrier.position

    def merge_partial_game(self, game_payload: dict[str, Any], event_type: str) -> None:
        """Merge partial seriesState fields by ID without clearing absent fields."""
        clock = game_payload.get("clock")
        if isinstance(clock, dict) and clock.get("currentSeconds") is not None:
            self.clock_seconds = int(clock["currentSeconds"])

        is_damage = event_type in _DAMAGE_EVENTS

        for t_raw in game_payload.get("teams", []):
            tid = str(t_raw["id"])
            team = self.teams.get(tid)
            if team is None:
                team = TeamState(team_id=tid, name=str(t_raw.get("name", "")))
                self.teams[tid] = team
            if t_raw.get("side") is not None:
                team.side = str(t_raw["side"])
            if t_raw.get("score") is not None:
                team.score = int(t_raw["score"])
            if t_raw.get("money") is not None:
                team.money = int(t_raw["money"])
            if t_raw.get("loadoutValue") is not None:
                team.loadout_value = int(t_raw["loadoutValue"])
            if t_raw.get("netWorth") is not None:
                team.net_worth = int(t_raw["netWorth"])

            for p_raw in t_raw.get("players", []):
                pid = str(p_raw["id"])
                player = self.get_player(pid)
                if player is None:
                    player = PlayerState(
                        player_id=pid,
                        name=str(p_raw.get("name", "")),
                        team_id=tid,
                        side=team.side,
                    )
                    team.players[pid] = player
                    self.player_to_team[pid] = tid

                if p_raw.get("money") is not None:
                    player.money = int(p_raw["money"])
                if p_raw.get("loadoutValue") is not None:
                    player.loadout_value = int(p_raw["loadoutValue"])
                if p_raw.get("netWorth") is not None:
                    player.net_worth = int(p_raw["netWorth"])
                if p_raw.get("alive") is not None:
                    player.alive = bool(p_raw["alive"])
                if p_raw.get("ultimatePoints") is not None:
                    player.ultimate_points = int(p_raw["ultimatePoints"])

                pos = p_raw.get("position")
                if isinstance(pos, dict) and "x" in pos and "y" in pos:
                    player.position = Position(float(pos["x"]), float(pos["y"]))

                # On non-damage partial events (e.g. kill/revive), trust currentHealth/currentArmor.
                # On damage events, GRID subtracts raw damage from currentHealth without reducing
                # currentArmor (causing negative HP), so we handle damage in apply_event_semantics.
                if not is_damage:
                    if p_raw.get("currentHealth") is not None:
                        player.current_health = max(0, int(p_raw["currentHealth"]))
                    if p_raw.get("currentArmor") is not None:
                        player.current_armor = max(0, int(p_raw["currentArmor"]))

                abilities_raw = p_raw.get("abilities")
                if isinstance(abilities_raw, list):
                    for ab in abilities_raw:
                        if not isinstance(ab, dict) or not ab.get("id"):
                            continue
                        ab_id = str(ab["id"])
                        existing = player.abilities.get(ab_id)
                        if existing is None:
                            existing = AbilityState(
                                ability_id=ab_id,
                                name=str(ab.get("name", ab_id)),
                            )
                            player.abilities[ab_id] = existing
                        if ab.get("charges") is not None:
                            existing.charges = max(0, int(ab["charges"]))
                        if ab.get("ready") is not None:
                            existing.ready = bool(ab["ready"])

        if self.spike_state == "carried" and self.spike_carrier_id:
            carrier = self.get_player(self.spike_carrier_id)
            if carrier and carrier.position:
                self.spike_position = carrier.position

    def start_new_round(self, round_number: int) -> None:
        self.round_number = round_number
        self.phase = "freezetime"
        self.spike_state = "carried"
        self.spike_carrier_id = None
        self.spike_position = None
        self.spike_planted_at = None
        self.spike_defusing = False
        self.spike_half_defused = False

        for team in self.teams.values():
            for player in team.players.values():
                player.kills_round = 0
                player.deaths_round = 0

        attacker, defender = self.get_sides()
        self.current_round = TrackedRound(
            series_id=self.series_id,
            game_id=self.game_id,
            game_number=self.game_number,
            session=self.session,
            map_name=self.map_name,
            round_number=round_number,
            attacker_team_id=attacker.team_id if attacker else "",
            defender_team_id=defender.team_id if defender else "",
            attacker_name=attacker.name if attacker else "",
            defender_name=defender.name if defender else "",
        )
        self.tracked_game.rounds.append(self.current_round)

    def build_snapshot(
        self,
        *,
        sequence_number: int,
        event_id: str,
        event_type: str,
        occurred_at: str,
        actor_id: str | None = None,
        target_id: str | None = None,
        ability_cast_meta: dict[str, Any] | None = None,
    ) -> RoundSnapshot:
        attacker, defender = self.get_sides()
        atk_players = list(attacker.players.values()) if attacker else []
        def_players = list(defender.players.values()) if defender else []

        atk_alive_players = [p for p in atk_players if p.alive]
        def_alive_players = [p for p in def_players if p.alive]

        all_players_copy = {
            pid: p.copy()
            for t in self.teams.values()
            for pid, p in t.players.items()
        }

        actor_player = self.get_player(actor_id) if actor_id else None
        target_player = self.get_player(target_id) if target_id else None

        return RoundSnapshot(
            series_id=self.series_id,
            game_id=self.game_id,
            game_number=self.game_number,
            session=self.session,
            map_name=self.map_name,
            round_number=self.round_number,
            sequence_number=sequence_number,
            event_id=event_id,
            event_type=event_type,
            occurred_at=occurred_at,
            phase=self.phase,
            clock_seconds=self.clock_seconds,
            attacker_team_id=attacker.team_id if attacker else "",
            defender_team_id=defender.team_id if defender else "",
            attacker_name=attacker.name if attacker else "",
            defender_name=defender.name if defender else "",
            attacker_score=attacker.score if attacker else 0,
            defender_score=defender.score if defender else 0,
            attacker_alive=len(atk_alive_players),
            defender_alive=len(def_alive_players),
            attacker_total_hp=sum(p.current_health for p in atk_alive_players),
            defender_total_hp=sum(p.current_health for p in def_alive_players),
            attacker_total_armor=sum(p.current_armor for p in atk_alive_players),
            defender_total_armor=sum(p.current_armor for p in def_alive_players),
            attacker_effective_hp=sum(p.effective_hp for p in atk_alive_players),
            defender_effective_hp=sum(p.effective_hp for p in def_alive_players),
            attacker_loadout_value=attacker.loadout_value if attacker else 0,
            defender_loadout_value=defender.loadout_value if defender else 0,
            attacker_alive_loadout_value=sum(p.loadout_value for p in atk_alive_players),
            defender_alive_loadout_value=sum(p.loadout_value for p in def_alive_players),
            attacker_utility_charges=sum(p.utility_charges for p in atk_alive_players),
            defender_utility_charges=sum(p.utility_charges for p in def_alive_players),
            attacker_ultimates_ready=sum(1 for p in atk_alive_players if p.ultimate_ready),
            defender_ultimates_ready=sum(1 for p in def_alive_players if p.ultimate_ready),
            spike_state=self.spike_state,
            spike_carrier_id=self.spike_carrier_id,
            spike_position=Position(
                self.spike_position.x, self.spike_position.y, self.spike_position.z
            )
            if self.spike_position
            else None,
            spike_planted_at=self.spike_planted_at,
            spike_defusing=self.spike_defusing,
            spike_half_defused=self.spike_half_defused,
            players=all_players_copy,
            actor_id=actor_id or None,
            actor_side=actor_player.side if actor_player else None,
            target_id=target_id or None,
            target_side=target_player.side if target_player else None,
            ability_cast_meta=ability_cast_meta,
        )


def _extract_game_payload(event: dict[str, Any], active_game_id: str | None) -> dict[str, Any] | None:
    """Return the relevant game dict from seriesState (matching active_game_id or latest game)."""
    series_state = event.get("seriesState")
    if not isinstance(series_state, dict):
        return None
    games = series_state.get("games")
    if not isinstance(games, list) or not games:
        return None
    if len(games) == 1:
        return games[0]
    if active_game_id is not None:
        for g in games:
            if str(g.get("id")) == active_game_id:
                return g
    return games[-1]


def _extract_round_number(event: dict[str, Any]) -> int | None:
    """Extract round sequenceNumber from target state/delta or seriesStateDelta segments."""
    target = event.get("target") or {}
    for key in ("stateDelta", "state"):
        block = target.get(key)
        if isinstance(block, dict) and block.get("type") == "round":
            seq = block.get("sequenceNumber")
            if seq is not None:
                return int(seq)

    delta = event.get("seriesStateDelta") or {}
    for g in delta.get("games", []):
        for seg in g.get("segments", []):
            if seg.get("type") == "round" and seg.get("sequenceNumber") is not None:
                return int(seg["sequenceNumber"])
    return None


def _apply_valorant_damage(player: PlayerState, raw_damage: int) -> None:
    """Apply VALORANT 66% shield absorption rule cleanly without negative HP."""
    if raw_damage <= 0:
        return
    if player.current_armor > 0:
        armor_absorbed = min(player.current_armor, round(raw_damage * 0.66))
        player.current_armor = max(0, player.current_armor - armor_absorbed)
        hp_damage = raw_damage - armor_absorbed
    else:
        hp_damage = raw_damage
    player.current_health = max(0, player.current_health - hp_damage)


class SeriesStateTracker:
    """Streams one GRID VALORANT series and reconstructs all valid games and rounds."""

    def __init__(
        self,
        series_id: str,
        *,
        include_freezetime: bool = False,
        include_post_round: bool = False,
        join_ability_supplement: bool = True,
        config: AppConfig | None = None,
    ) -> None:
        self.series_id = str(series_id)
        self.include_freezetime = include_freezetime
        self.include_post_round = include_post_round
        self.join_ability_supplement = join_ability_supplement
        self.config = config or get_config()

        self.session: int = 0
        self.active_game_id: str | None = None
        self.games_by_key: dict[tuple[str, int], _ActiveGameState] = {}
        self.rolled_back_games: set[tuple[str, int]] = set()
        self._supplement_index: dict[str, dict[str, Any]] = {}

    def _reset_session(self) -> None:
        self.session += 1
        self.active_game_id = None

    def _get_or_create_game(self, game_id: str, game_number: int = 1) -> _ActiveGameState:
        key = (game_id, self.session)
        game = self.games_by_key.get(key)
        if game is None:
            game = _ActiveGameState(
                series_id=self.series_id,
                game_id=game_id,
                game_number=game_number,
                session=self.session,
            )
            self.games_by_key[key] = game
        return game

    def _should_emit_snapshot(self, phase: str, event_type: str) -> bool:
        if event_type in ("game-set-gameClock", "game-started-gameClock", "game-stopped-gameClock"):
            return False
        if phase == "live":
            return True
        if phase == "freezetime" and self.include_freezetime:
            return True
        return phase == "post_round" and self.include_post_round

    def _apply_event_semantics(
        self,
        game: _ActiveGameState,
        event: dict[str, Any],
        occurred_at: str,
    ) -> dict[str, Any] | None:
        """Apply event-specific state transitions and return optional ability supplement meta."""
        et = str(event.get("type", ""))
        actor_id = str((event.get("actor") or {}).get("id") or "")
        target_id = str((event.get("target") or {}).get("id") or "")
        ability_meta: dict[str, Any] | None = None

        if et in _DAMAGE_EVENTS:
            victim = game.get_player(target_id)
            if victim is not None:
                t_delta = ((event.get("target") or {}).get("stateDelta") or {}).get("game") or {}
                raw_dmg = t_delta.get("damageTaken")
                if raw_dmg is None and t_delta.get("currentHealth") is not None:
                    raw_dmg = max(0, -int(t_delta["currentHealth"]))
                if raw_dmg is not None:
                    _apply_valorant_damage(victim, int(raw_dmg))

        elif et in _KILL_EVENTS:
            victim = game.get_player(target_id)
            if victim is not None:
                victim.alive = False
                victim.current_health = 0
                victim.current_armor = 0
                victim.deaths_round += 1
                if victim.has_spike and game.spike_state == "carried":
                    victim.has_spike = False
                    if "spike" in victim.inventory:
                        victim.inventory.remove("spike")
                    game.spike_state = "dropped"
                    game.spike_carrier_id = None
                    game.spike_position = victim.position
            if et == "player-killed-player":
                killer = game.get_player(actor_id)
                if killer is not None:
                    killer.kills_round += 1

        elif et in _REVIVE_EVENTS:
            target_p = game.get_player(target_id)
            if target_p is not None:
                target_p.alive = True
                if target_p.current_health <= 0:
                    target_p.current_health = 100

        elif et == "player-pickedUp-item":
            player = game.get_player(actor_id)
            if player is not None and target_id:
                if target_id not in player.inventory:
                    player.inventory.append(target_id)
                if target_id == "spike":
                    for t in game.teams.values():
                        for p in t.players.values():
                            p.has_spike = False
                    player.has_spike = True
                    if game.spike_state != "planted":
                        game.spike_state = "carried"
                        game.spike_carrier_id = player.player_id
                        game.spike_position = player.position

        elif et == "player-dropped-item":
            player = game.get_player(actor_id)
            if player is not None and target_id:
                if target_id in player.inventory:
                    player.inventory.remove(target_id)
                if target_id == "spike":
                    player.has_spike = False
                    if game.spike_state == "carried":
                        game.spike_state = "dropped"
                        game.spike_carrier_id = None
                        game.spike_position = player.position

        elif et == "player-completed-plantBomb":
            planter = game.get_player(actor_id)
            for t in game.teams.values():
                for p in t.players.values():
                    p.has_spike = False
                    if "spike" in p.inventory:
                        p.inventory.remove("spike")
            game.spike_state = "planted"
            game.spike_carrier_id = None
            game.spike_planted_at = occurred_at
            game.spike_defusing = False
            game.spike_half_defused = False
            if planter and planter.position:
                game.spike_position = Position(
                    planter.position.x, planter.position.y, planter.position.z
                )

        elif et == "player-completed-beginDefuseBomb":
            game.spike_defusing = True

        elif et == "player-completed-stopDefuseBomb":
            game.spike_defusing = False

        elif et == "player-completed-reachDefuseBombCheckpoint":
            game.spike_half_defused = True

        elif et == "player-completed-defuseBomb":
            game.spike_state = "defused"
            game.spike_defusing = False

        elif et == "player-completed-explodeBomb":
            game.spike_state = "exploded"
            game.spike_defusing = False

        elif et == "player-used-ability":
            event_id = str(event.get("id") or "")
            supp = self._supplement_index.get(event_id)
            if supp is not None:
                interp = supp.get("interpolated") or {}
                pos = interp.get("position")
                if supp.get("quality") == "ok" and isinstance(pos, dict):
                    caster = game.get_player(actor_id)
                    if caster is not None:
                        caster.position = Position(
                            float(pos["x"]),
                            float(pos["y"]),
                            float(pos["z"]) if pos.get("z") is not None else None,
                        )
                if supp.get("slot") == "ULTIMATE":
                    caster = game.get_player(actor_id)
                    if caster is not None and target_id in caster.abilities:
                        caster.abilities[target_id].is_ultimate = True
                ability_meta = {
                    "ability": supp.get("ability"),
                    "slot": supp.get("slot"),
                    "quality": supp.get("quality"),
                    "position": pos,
                    "view": interp.get("view"),
                }

        elif et == "team-won-round":
            winner_id: str | None = None
            win_type: str | None = None
            delta = event.get("seriesStateDelta") or {}
            for g_d in delta.get("games", []):
                for seg in g_d.get("segments", []):
                    for t_d in seg.get("teams", []):
                        if t_d.get("won"):
                            winner_id = str(t_d["id"])
                            win_type = t_d.get("winType")
            if winner_id is None and actor_id:
                winner_id = actor_id

            if game.current_round is not None:
                game.current_round.winner_team_id = winner_id
                game.current_round.win_type = win_type
                attacker_won = (
                    winner_id == game.current_round.attacker_team_id
                    if winner_id and game.current_round.attacker_team_id
                    else None
                )
                game.current_round.attacker_won = attacker_won
                for snap in game.current_round.snapshots:
                    snap.attacker_won = attacker_won
                    snap.win_type = win_type
            game.phase = "post_round"

        return ability_meta

    def process_envelopes(self, envelopes: Iterable[dict[str, Any]]) -> list[TrackedGame]:
        """Replay an iterable of GRID envelopes and return all non-rolled-back TrackedGames."""
        for env in envelopes:
            seq = int(env.get("sequenceNumber", 0))
            occurred_at = str(env.get("occurredAt", ""))
            events = env.get("events") or []

            # Pre-scan same-envelope game-set-gameClock so round-ended-freezetime (100s)
            # and plantBomb (45s) snapshots carry the exact updated clock immediately.
            same_env_clock: int | None = None
            for ev in events:
                if ev.get("type") == "game-set-gameClock":
                    g_clk = _extract_game_payload(ev, self.active_game_id)
                    if g_clk and isinstance(g_clk.get("clock"), dict):
                        sec = g_clk["clock"].get("currentSeconds")
                        if sec is not None:
                            same_env_clock = int(sec)

            for ev in events:
                et = str(ev.get("type", ""))
                if et == "grid-started-feed":
                    self._reset_session()
                    continue
                if et == "grid-ended-feed":
                    continue

                if et == "series-!started-game":
                    rb_id = str((ev.get("target") or {}).get("id") or "")
                    if rb_id:
                        self.rolled_back_games.add((rb_id, self.session))
                        self.games_by_key.pop((rb_id, self.session), None)
                        if self.active_game_id == rb_id:
                            self.active_game_id = None
                    continue

                if et == "series-started-game":
                    new_gid = str((ev.get("target") or {}).get("id") or "")
                    if new_gid:
                        self.active_game_id = new_gid

                game_payload = _extract_game_payload(ev, self.active_game_id)
                if game_payload is None or not game_payload.get("id"):
                    continue

                game_id = str(game_payload["id"])
                if (game_id, self.session) in self.rolled_back_games:
                    continue
                self.active_game_id = game_id
                game_num = int(game_payload.get("sequenceNumber") or 1)
                game = self._get_or_create_game(game_id, game_number=game_num)

                # 1. Merge seriesState (full or partial)
                if ev.get("includesFullState") and ev.get("seriesState"):
                    game.sync_from_full_game(game_payload)
                else:
                    game.merge_partial_game(game_payload, et)

                # 2. Apply lifecycle transitions
                if et == "game-started-round":
                    rnum = _extract_round_number(ev) or (game.round_number + 1)
                    game.start_new_round(rnum)
                elif et == "round-started-freezetime":
                    if game.current_round is None:
                        rnum = _extract_round_number(ev) or (game.round_number + 1)
                        game.start_new_round(rnum)
                    game.phase = "freezetime"
                elif et == "round-ended-freezetime":
                    if game.current_round is None:
                        rnum = _extract_round_number(ev) or (game.round_number + 1)
                        game.start_new_round(rnum)
                    # Refresh round's attacker/defender ids after freeze-time full sync
                    atk, dfn = game.get_sides()
                    if atk and game.current_round:
                        game.current_round.attacker_team_id = atk.team_id
                        game.current_round.attacker_name = atk.name
                    if dfn and game.current_round:
                        game.current_round.defender_team_id = dfn.team_id
                        game.current_round.defender_name = dfn.name
                    game.phase = "live"

                # 3. Apply event-specific state transitions (damage, kill, spike, ability, win)
                ability_meta = self._apply_event_semantics(game, ev, occurred_at)

                # Apply same-envelope clock reset for round start / bomb plant
                if same_env_clock is not None and et in (
                    "round-ended-freezetime",
                    "player-completed-plantBomb",
                ):
                    game.clock_seconds = same_env_clock

                # 4. Emit snapshot into the current round
                if game.current_round is not None and self._should_emit_snapshot(game.phase, et):
                    snap = game.build_snapshot(
                        sequence_number=seq,
                        event_id=str(ev.get("id") or ""),
                        event_type=et,
                        occurred_at=occurred_at,
                        actor_id=str((ev.get("actor") or {}).get("id") or "") or None,
                        target_id=str((ev.get("target") or {}).get("id") or "") or None,
                        ability_cast_meta=ability_meta,
                    )
                    # If round already ended (e.g. post_round enabled), copy outcome
                    if game.current_round.attacker_won is not None:
                        snap.attacker_won = game.current_round.attacker_won
                        snap.win_type = game.current_round.win_type
                    game.current_round.snapshots.append(snap)

        return [g.tracked_game for g in self.games_by_key.values()]

    def run(self, *, valid_games_only: bool = True) -> list[TrackedGame]:
        """Stream the configured series from STL_DATA_DIR and return tracked games."""
        if self.join_ability_supplement:
            self._supplement_index = load_ability_supplement_index(
                self.series_id, in_grid_only=True, config=self.config
            )

        valid_keys = (
            set(get_valid_game_sessions(self.series_id, config=self.config).keys())
            if valid_games_only
            else None
        )

        games = self.process_envelopes(stream_val_series(self.series_id, config=self.config))
        if valid_keys is not None:
            games = [g for g in games if (g.game_id, g.session) in valid_keys]
        return games


def track_series(
    series_id: str,
    *,
    include_freezetime: bool = False,
    include_post_round: bool = False,
    join_ability_supplement: bool = True,
    valid_games_only: bool = True,
    config: AppConfig | None = None,
) -> list[TrackedGame]:
    """Convenience entrypoint to track all valid games in a VALORANT series."""
    tracker = SeriesStateTracker(
        series_id,
        include_freezetime=include_freezetime,
        include_post_round=include_post_round,
        join_ability_supplement=join_ability_supplement,
        config=config,
    )
    return tracker.run(valid_games_only=valid_games_only)


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Replay a GRID VALORANT series and inspect state.")
    parser.add_argument("--series-id", required=True, help="GRID series ID (e.g. 2748746)")
    parser.add_argument(
        "--sample-round",
        type=int,
        default=4,
        help="Round number from game 1 to print detailed timeline snapshots for.",
    )
    args = parser.parse_args()

    games = track_series(args.series_id)
    print(f"Series {args.series_id}: tracked {len(games)} valid game(s)")
    for g in games:
        atk_wins = sum(1 for r in g.rounds if r.attacker_won is True)
        def_wins = sum(1 for r in g.rounds if r.attacker_won is False)
        total_snaps = sum(len(r.snapshots) for r in g.rounds)
        print(
            f"  Game {g.game_number} ({g.map_name}, id={g.game_id[:8]}..., session={g.session}): "
            f"{len(g.rounds)} rounds (ATK {atk_wins} / DEF {def_wins}), {total_snaps} live snapshots"
        )

    if games:
        g0 = games[0]
        target_round = next(
            (r for r in g0.rounds if r.round_number == args.sample_round),
            g0.rounds[0] if g0.rounds else None,
        )
        if target_round:
            print(
                f"\n--- Sample Round {target_round.round_number} on {g0.map_name}: "
                f"ATK={target_round.attacker_name} vs DEF={target_round.defender_name} | "
                f"winner={target_round.winner_team_id} (attacker_won={target_round.attacker_won}, "
                f"win_type={target_round.win_type}) ---"
            )
            key_events = [
                s
                for s in target_round.snapshots
                if s.event_type
                in {
                    "round-ended-freezetime",
                    "player-killed-player",
                    "player-completed-plantBomb",
                    "player-completed-beginDefuseBomb",
                    "player-completed-reachDefuseBombCheckpoint",
                    "player-completed-defuseBomb",
                    "player-completed-explodeBomb",
                    "player-used-ability",
                }
            ]
            # Show key events (capping ability casts so output stays compact)
            shown = 0
            ability_shown = 0
            for s in key_events:
                if s.event_type == "player-used-ability":
                    if ability_shown >= 2:
                        continue
                    ability_shown += 1
                supp_note = ""
                if s.ability_cast_meta:
                    supp_note = (
                        f" | supp={s.ability_cast_meta.get('ability')}"
                        f"({s.ability_cast_meta.get('slot')},{s.ability_cast_meta.get('quality')})"
                    )
                print(
                    f"  seq={s.sequence_number:4d} t={s.clock_seconds:3d}s "
                    f"{s.event_type:42s} "
                    f"alive={s.attacker_alive}v{s.defender_alive} "
                    f"eHP={s.attacker_effective_hp:3d}/{s.defender_effective_hp:3d} "
                    f"loadout=${s.attacker_alive_loadout_value:5d}/${s.defender_alive_loadout_value:5d} "
                    f"util={s.attacker_utility_charges:2d}/{s.defender_utility_charges:2d} "
                    f"ult={s.attacker_ultimates_ready}/{s.defender_ultimates_ready} "
                    f"spike={s.spike_state}(def={int(s.spike_defusing)},half={int(s.spike_half_defused)})"
                    f"{supp_note}"
                )
                shown += 1
                if shown >= 20:
                    break


if __name__ == "__main__":
    _cli()
