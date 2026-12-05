"""Inference, caching, move classification, and SHAP explanation engine for Valorant Eval Engine."""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import joblib
import numpy as np
import pandas as pd
import polars as pl
import shap

from src.config import AppConfig, get_config
from src.data_loader import load_val_games, load_val_series_index
from src.features import (
    FEATURE_COLUMNS,
    extract_round_frames,
    normalize_position,
)
from src.state_tracker import RoundSnapshot, TrackedGame, TrackedRound, track_series
from src.train import KNOWN_MAPS, extract_positive_shap_values, prepare_model_matrix

# Human-readable labels for all 63 model features.
FEATURE_LABELS: dict[str, str] = {
    "map_name": "Map Bias",
    "alive_atk": "Attackers Alive",
    "alive_def": "Defenders Alive",
    "alive_diff": "Man Advantage",
    "ehp_atk": "Attacker Effective HP",
    "ehp_def": "Defender Effective HP",
    "ehp_diff": "Effective HP Advantage",
    "hp_atk": "Attacker Total HP",
    "hp_def": "Defender Total HP",
    "armor_atk": "Attacker Armor",
    "armor_def": "Defender Armor",
    "loadout_atk": "Attacker Firepower",
    "loadout_def": "Defender Firepower",
    "loadout_diff": "Loadout Value Diff",
    "rifles_atk": "Attacker Rifles",
    "rifles_def": "Defender Rifles",
    "rifles_diff": "Rifle Advantage",
    "snipers_atk": "Attacker Snipers",
    "snipers_def": "Defender Snipers",
    "operators_atk": "Attacker Operators",
    "operators_def": "Defender Operators",
    "mid_weapons_atk": "Attacker Mid-Tier Guns",
    "mid_weapons_def": "Defender Mid-Tier Guns",
    "pistols_atk": "Attacker Pistols/Eco",
    "pistols_def": "Defender Pistols/Eco",
    "util_charges_atk": "Attacker Utility Left",
    "util_charges_def": "Defender Utility Left",
    "util_charges_diff": "Utility Advantage",
    "ults_ready_atk": "Attacker Ultimates Ready",
    "ults_ready_def": "Defender Ultimates Ready",
    "ults_ready_diff": "Ultimate Advantage",
    "recent_util_used_atk_5s": "Attacker Utility Burst (5s)",
    "recent_util_used_def_5s": "Defender Utility Burst (5s)",
    "recent_ult_used_atk_5s": "Attacker Ultimate Cast (5s)",
    "recent_ult_used_def_5s": "Defender Ultimate Cast (5s)",
    "recent_supp_casts_atk_5s": "Attacker Tracked Casts (5s)",
    "recent_supp_casts_def_5s": "Defender Tracked Casts (5s)",
    "spike_planted": "Spike Planted",
    "spike_dropped": "Spike Dropped",
    "time_remaining": "Round Clock Remaining",
    "defuse_in_progress": "Defuse In Progress",
    "half_defused": "Spike Half-Defused",
    "defuse_time_margin": "Defuse Timer Margin",
    "defuse_feasible": "Defuse Feasibility",
    "atk_centroid_x": "Attacker Map Control (X)",
    "atk_centroid_y": "Attacker Map Control (Y)",
    "def_centroid_x": "Defender Positioning (X)",
    "def_centroid_y": "Defender Positioning (Y)",
    "atk_spread": "Attacker Spacing / Spread",
    "def_spread": "Defender Spacing / Spread",
    "team_centroid_dist": "Team Engagement Distance",
    "spike_pos_x": "Spike Site Location (X)",
    "spike_pos_y": "Spike Site Location (Y)",
    "atk_dist_spike_mean": "Attackers Distance to Spike",
    "atk_dist_spike_min": "Closest Attacker to Spike",
    "def_dist_spike_mean": "Defenders Distance to Spike",
    "def_dist_spike_min": "Closest Defender to Spike",
    "dist_spike_min_diff": "Spike Proximity Advantage",
    "def_can_reach_spike_margin": "Retake Run + Defuse Margin",
    "round_number": "Round Number / Economy Phase",
    "score_diff": "Match Score Differential",
    "is_pistol_round": "Pistol Round",
    "is_overtime": "Overtime Round",
}

_WIN_TYPE_LABELS: dict[str, str] = {
    "opponentEliminated": "Elimination",
    "bombExploded": "Spike Detonation",
    "bombDefused": "Spike Defusal",
    "timeExpired": "Time Expired",
}

KILL_EVENTS: frozenset[str] = frozenset(
    {
        "player-killed-player",
        "player-selfkilled-player",
        "player-teamkilled-player",
    }
)

DAMAGE_EVENTS: frozenset[str] = frozenset(
    {
        "player-damaged-player",
        "player-selfdamaged-player",
        "player-teamdamaged-player",
    }
)

# Events eligible for !! BRILLIANT (and ?? BLUNDER) turning-point classification.
# Plain skirmish/damage ticks are capped at ! GOOD / ?! INACCURACY.
HIGH_IMPACT_EVENTS: frozenset[str] = KILL_EVENTS | frozenset(
    {
        "player-revived-player",
        "player-selfrevived-player",
        "player-completed-plantBomb",
        "player-completed-beginDefuseBomb",
        "player-completed-reachDefuseBombCheckpoint",
    }
)


def _default_pov_side(attacker_name: str, defender_name: str) -> str:
    """Default POV to Cloud9 whenever Cloud9 / Cloud9 GC is in the match, else Attacker."""
    if "cloud9" in (attacker_name or "").lower():
        return "attacker"
    if "cloud9" in (defender_name or "").lower():
        return "defender"
    return "attacker"


def classify_move(delta_p_pov: float, event_type: str = "") -> str | None:
    """Classify a POV-aligned win-probability swing using tightened Chess.com-style rules.

    - ``!! brilliant`` is reserved exclusively for high-impact events (kills, clutches,
      revives, Spike plant/defuse plays) with ``delta_p_pov >= +0.20``.
    - ``?? blunder`` is reserved for high-impact events with ``delta_p_pov <= -0.15``.
    - Non-high-impact events (e.g., plain skirmish/damage, ability casts, clock ticks)
      are capped at ``good`` (>= +0.10) or ``inaccuracy`` (<= -0.08).
    """
    is_high_impact = event_type in HIGH_IMPACT_EVENTS
    if is_high_impact:
        if delta_p_pov >= 0.20:
            return "brilliant"
        if delta_p_pov >= 0.10:
            return "good"
        if delta_p_pov <= -0.15:
            return "blunder"
        if delta_p_pov <= -0.08:
            return "inaccuracy"
        return None

    if delta_p_pov >= 0.10:
        return "good"
    if delta_p_pov <= -0.08:
        return "inaccuracy"
    return None


def _collapse_pre_kill_damage(
    frames: list[tuple[RoundSnapshot, dict[str, Any]]],
) -> list[tuple[RoundSnapshot, dict[str, Any]]]:
    """Drop lethal damage ticks immediately preceding a kill event (<= 0.5s).

    GRID emits `player-damaged-player` (often dropping victim HP to 0) milliseconds
    before `player-killed-player`. Collapsing those pre-kill damage ticks ensures the
    full kill `ΔP` and `ΔSHAP` swing lands cleanly on the elimination event.
    """
    n = len(frames)
    if n <= 1:
        return frames

    kept: list[tuple[RoundSnapshot, dict[str, Any]]] = []
    for i, (snap, row) in enumerate(frames):
        if snap.event_type in DAMAGE_EVENTS:
            t_cur = float(row["timestamp_sec"])
            absorbed_by_kill = False
            for j in range(i + 1, min(n, i + 4)):
                next_snap, next_row = frames[j]
                dt = float(next_row["timestamp_sec"]) - t_cur
                if dt > 0.5:
                    break
                if next_snap.event_type in KILL_EVENTS:
                    same_target = bool(snap.target_id and snap.target_id == next_snap.target_id)
                    if same_target or dt <= 0.15:
                        absorbed_by_kill = True
                    break
                if next_snap.event_type not in DAMAGE_EVENTS:
                    break
            if absorbed_by_kill:
                continue
        kept.append((snap, row))
    return kept


def _pretty_name(raw: str) -> str:
    if not raw:
        return "Unknown"
    return raw.replace("-", " ").replace("_", " ").title()


def format_event_label(snap: RoundSnapshot) -> str:
    """Generate a crisp broadcast-style callout string for a snapshot event."""
    et = snap.event_type
    actor = snap.players.get(snap.actor_id) if snap.actor_id else None
    target = snap.players.get(snap.target_id) if snap.target_id else None

    actor_txt = (
        f"{actor.name} ({_pretty_name(actor.character)})"
        if actor and actor.character
        else (actor.name if actor else "Player")
    )
    target_txt = (
        f"{target.name} ({_pretty_name(target.character)})"
        if target and target.character
        else (target.name if target else "Player")
    )

    if et == "round-ended-freezetime":
        return f"Barrier dropped — Round {snap.round_number} live"
    if et == "player-killed-player":
        return f"{actor_txt} eliminated {target_txt}"
    if et == "player-selfkilled-player":
        return f"{target_txt} self-eliminated"
    if et == "player-teamkilled-player":
        return f"{actor_txt} team-killed {target_txt}"
    if et in ("player-revived-player", "player-selfrevived-player"):
        return f"{target_txt} revived"
    if et == "player-completed-plantBomb":
        return f"{actor_txt} planted the Spike"
    if et == "player-completed-beginDefuseBomb":
        return f"{actor_txt} started defusing the Spike"
    if et == "player-completed-stopDefuseBomb":
        return f"{actor_txt} got off the defuse"
    if et == "player-completed-reachDefuseBombCheckpoint":
        return f"{actor_txt} tapped half-defuse (50%)"
    if et == "player-used-ability":
        ab = (
            (snap.ability_cast_meta or {}).get("ability")
            or snap.target_id
            or "ability"
        )
        return f"{actor_txt} cast {_pretty_name(str(ab))}"
    if et in ("player-damaged-player", "player-selfdamaged-player", "player-teamdamaged-player"):
        return f"Skirmish — {actor_txt} tagged {target_txt}"
    if et == "player-pickedUp-item":
        if snap.target_id == "spike":
            return f"{actor_txt} picked up the Spike"
        return f"{actor_txt} picked up {_pretty_name(str(snap.target_id or 'item'))}"
    if et == "player-dropped-item":
        if snap.target_id == "spike":
            return f"{actor_txt} dropped the Spike"
        return f"{actor_txt} dropped {_pretty_name(str(snap.target_id or 'item'))}"
    if et == "player-completed-captureUltimateOrb":
        return f"{actor_txt} captured an Ultimate Orb"
    return _pretty_name(et)


def _format_feature_value(
    feature: str,
    raw_value: Any,
    row: dict[str, Any],
    pov_side: str = "attacker",
) -> str:
    """Format a model feature value into a concise POV-aligned tactical readout."""
    if feature == "map_name":
        return _pretty_name(str(raw_value))

    pov_sign = 1.0 if pov_side == "attacker" else -1.0
    val = float(raw_value)
    if feature == "alive_diff":
        pov_alive = int(row["alive_atk"]) if pov_side == "attacker" else int(row["alive_def"])
        opp_alive = int(row["alive_def"]) if pov_side == "attacker" else int(row["alive_atk"])
        return f"{pov_alive}v{opp_alive}"
    if feature in ("alive_atk", "alive_def"):
        return f"{val:.0f} alive"
    if feature == "ehp_diff":
        pov_diff = val * pov_sign
        return f"{pov_diff:+.0f} eHP"
    if feature in ("ehp_atk", "ehp_def", "hp_atk", "hp_def", "armor_atk", "armor_def"):
        return f"{val:.0f}"
    if feature == "loadout_diff":
        pov_diff = val * pov_sign
        sign = "+" if pov_diff >= 0 else "-"
        return f"{sign}${abs(pov_diff):,.0f}"
    if feature in ("loadout_atk", "loadout_def"):
        return f"${val:,.0f}"
    if feature == "spike_planted":
        return "Planted" if val >= 0.5 else "Pre-Plant"
    if feature == "spike_dropped":
        return "Dropped" if val >= 0.5 else "Secured"
    if feature == "defuse_in_progress":
        return "Defusing" if val >= 0.5 else "Not Defusing"
    if feature == "half_defused":
        return "Half-Defused" if val >= 0.5 else "No Half"
    if feature == "defuse_feasible":
        return "Feasible" if val >= 0.5 else "Too Late"
    if feature in ("time_remaining", "defuse_time_margin", "def_can_reach_spike_margin"):
        return f"{val:+.1f}s" if "margin" in feature else f"{val:.1f}s left"
    if feature in ("rifles_diff", "util_charges_diff", "ults_ready_diff", "score_diff"):
        return f"{val * pov_sign:+.0f}"
    if feature in (
        "rifles_atk",
        "rifles_def",
        "snipers_atk",
        "snipers_def",
        "operators_atk",
        "operators_def",
        "mid_weapons_atk",
        "mid_weapons_def",
        "pistols_atk",
        "pistols_def",
        "util_charges_atk",
        "util_charges_def",
        "ults_ready_atk",
        "ults_ready_def",
        "recent_util_used_atk_5s",
        "recent_util_used_def_5s",
        "recent_ult_used_atk_5s",
        "recent_ult_used_def_5s",
        "recent_supp_casts_atk_5s",
        "recent_supp_casts_def_5s",
    ):
        return f"{val:.0f}"
    if feature == "round_number":
        return f"Round {val:.0f}"
    if feature in ("is_pistol_round", "is_overtime"):
        return "Yes" if val >= 0.5 else "No"
    if "dist" in feature or "spread" in feature:
        return f"{val * 100:.0f}% map"
    return f"{val:.2f}"


def _build_top_shap_factors(
    shap_row: np.ndarray,
    feature_row: dict[str, Any],
    *,
    prev_feature_row: dict[str, Any] | None = None,
    pov_side: str = "attacker",
    pov_team_name: str = "Attackers",
    opp_team_name: str = "Defenders",
    is_delta: bool = False,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Build POV-aligned SHAP or ΔSHAP factor breakdowns.

    Positive ``shap_value`` always means this feature helped ``pov_team_name``;
    negative means it hurt ``pov_team_name`` (helped ``opp_team_name``).
    """
    pov_sign = 1.0 if pov_side == "attacker" else -1.0
    signed_row = np.asarray(shap_row, dtype=np.float64) * pov_sign
    top_indices = np.argsort(np.abs(signed_row))[::-1][:top_k]

    factors: list[dict[str, Any]] = []
    for idx in top_indices:
        fname = FEATURE_COLUMNS[int(idx)]
        sval = float(signed_row[int(idx)])
        label = FEATURE_LABELS.get(fname, _pretty_name(fname))
        cur_disp = _format_feature_value(fname, feature_row[fname], feature_row, pov_side=pov_side)
        if is_delta and prev_feature_row is not None:
            prev_disp = _format_feature_value(
                fname, prev_feature_row[fname], prev_feature_row, pov_side=pov_side
            )
            val_disp = f"{prev_disp} → {cur_disp}" if prev_disp != cur_disp else cur_disp
        else:
            val_disp = cur_disp

        helps_pov = sval >= 0.0
        impact_side = pov_side if helps_pov else ("defender" if pov_side == "attacker" else "attacker")
        if is_delta:
            explanation = (
                f"{label} ({val_disp}) boosted {pov_team_name}"
                if helps_pov
                else f"{label} ({val_disp}) hurt {pov_team_name}"
            )
        else:
            explanation = (
                f"{label} ({val_disp}) favors {pov_team_name}"
                if helps_pov
                else f"{label} ({val_disp}) favors {opp_team_name}"
            )

        factors.append(
            {
                "feature": fname,
                "label": label,
                "value": val_disp,
                "shap_value": round(sval, 4),
                "helps_pov": helps_pov,
                "impact_side": impact_side,
                "is_delta": is_delta,
                "explanation": explanation,
            }
        )
    return factors


@dataclass
class ModelBundle:
    lgbm_model: Any
    calibrator: Any
    explainer: Any
    feature_config: dict[str, Any]
    map_categories: list[str]
    isotonic_curves: list[tuple[np.ndarray, np.ndarray]]


def _extract_isotonic_curves(calibrator: Any) -> list[tuple[np.ndarray, np.ndarray]]:
    """Extract pure NumPy (X_thresholds_, y_thresholds_) curves from Isotonic CalibratedClassifierCV.

    Avoids cross-version sklearn (e.g. 1.6 -> 1.9) unpickling bugs where
    CalibratedClassifierCV response dispatch can feed log-odds into a [0, 1] isotonic curve.
    """
    curves: list[tuple[np.ndarray, np.ndarray]] = []
    for cc in getattr(calibrator, "calibrated_classifiers_", []):
        cals = getattr(cc, "calibrators", None) or []
        if not cals:
            continue
        iso = cals[0]
        x_th = getattr(iso, "X_thresholds_", None)
        y_th = getattr(iso, "y_thresholds_", None)
        if x_th is not None and y_th is not None and len(x_th) >= 2:
            x_arr = np.asarray(x_th, dtype=np.float64)
            y_arr = np.asarray(y_th, dtype=np.float64)
            if x_arr[0] >= -0.05 and x_arr[-1] <= 1.05:
                curves.append((x_arr, y_arr))
    return curves


class EvalEngine:
    """Loads model artifacts, caches streamed series, and evaluates VALORANT rounds."""

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or get_config()
        self.bundle: ModelBundle | None = None
        self.load_error: str | None = None
        self._load_artifacts()

    def _load_artifacts(self) -> None:
        model_dir = self.config.model_out_dir
        model_path = model_dir / "lgbm_model.joblib"
        cal_path = model_dir / "calibrator.joblib"
        exp_path = model_dir / "shap_explainer.joblib"
        cfg_path = model_dir / "feature_config.json"

        missing = [p.name for p in (model_path, cal_path, cfg_path) if not p.exists()]
        if missing:
            self.load_error = (
                f"Missing model artifacts in {model_dir}: {', '.join(missing)}. "
                "Run `uv run python -m src.train --max-series 0` to generate them."
            )
            return

        load_errors = (
            OSError,
            ValueError,
            TypeError,
            AttributeError,
            RuntimeError,
            EOFError,
            ModuleNotFoundError,
        )
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                feature_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                lgbm_model = joblib.load(model_path)
                calibrator = joblib.load(cal_path)
                if exp_path.exists():
                    try:
                        explainer = joblib.load(exp_path)
                    except load_errors:
                        explainer = shap.TreeExplainer(lgbm_model)
                else:
                    explainer = shap.TreeExplainer(lgbm_model)

            map_cats = list(feature_cfg.get("map_categories") or KNOWN_MAPS)
            iso_curves = _extract_isotonic_curves(calibrator)
            self.bundle = ModelBundle(
                lgbm_model=lgbm_model,
                calibrator=calibrator,
                explainer=explainer,
                feature_config=feature_cfg,
                map_categories=map_cats,
                isotonic_curves=iso_curves,
            )
            self.load_error = None
        except load_errors as exc:
            self.bundle = None
            self.load_error = f"Failed to load model artifacts from {model_dir}: {exc}"

    def _predict_calibrated(self, bundle: ModelBundle, X: pd.DataFrame) -> np.ndarray:
        raw_probs = np.clip(bundle.lgbm_model.predict_proba(X)[:, 1], 0.0, 1.0)
        if bundle.isotonic_curves:
            mapped = [np.interp(raw_probs, x_th, y_th) for x_th, y_th in bundle.isotonic_curves]
            return np.clip(np.mean(mapped, axis=0), 0.0, 1.0)
        return np.clip(bundle.calibrator.predict_proba(X)[:, 1], 0.0, 1.0)

    @property
    def is_ready(self) -> bool:
        return self.bundle is not None

    def _require_bundle(self) -> ModelBundle:
        if self.bundle is None:
            raise RuntimeError(self.load_error or "Model artifacts are not loaded.")
        return self.bundle

    def list_matches(
        self,
        *,
        team: str | None = None,
        map_name: str | None = None,
        event: str | None = None,
        cloud9_only: bool = False,
        limit: int = 250,
    ) -> dict[str, Any]:
        """Return valid VALORANT games from meta/games.csv joined with val/series.csv."""
        games_df = load_val_games(valid_only=True, finished_only=True, config=self.config)
        series_df = load_val_series_index(valid_only=True, config=self.config).select(
            ["series_id", "event", "stage", "scheduled_start"]
        )
        joined = games_df.join(series_df, on="series_id", how="left")

        all_maps = sorted(joined["map"].drop_nulls().str.to_lowercase().unique().to_list())
        all_teams = sorted(
            set(joined["team1_name"].drop_nulls().unique().to_list())
            | set(joined["team2_name"].drop_nulls().unique().to_list())
        )

        # Annotate Cloud9 matches (VCT Americas "Cloud9" and Game Changers "Cloud9 GC")
        c9_expr = (
            pl.col("team1_name").str.to_lowercase().str.contains("cloud9")
            | pl.col("team2_name").str.to_lowercase().str.contains("cloud9")
        )
        joined = joined.with_columns(c9_expr.alias("is_cloud9"))

        if cloud9_only:
            joined = joined.filter(pl.col("is_cloud9"))
        if team:
            q = team.strip().lower()
            joined = joined.filter(
                pl.col("team1_name").str.to_lowercase().str.contains(q, literal=True)
                | pl.col("team2_name").str.to_lowercase().str.contains(q, literal=True)
            )
        if map_name:
            joined = joined.filter(pl.col("map").str.to_lowercase() == map_name.strip().lower())
        if event:
            eq = event.strip().lower()
            joined = joined.filter(
                pl.col("event").fill_null("").str.to_lowercase().str.contains(eq, literal=True)
            )

        total_matching = len(joined)
        joined = joined.sort(["is_cloud9", "started_at"], descending=[True, True]).head(limit)

        matches: list[dict[str, Any]] = []
        for row in joined.iter_rows(named=True):
            t1 = str(row["team1_name"])
            t2 = str(row["team2_name"])
            s1 = int(row["team1_score"])
            s2 = int(row["team2_score"])
            mp = str(row["map"]).lower()
            ev = str(row["event"] or "VCT / Game Changers")
            matches.append(
                {
                    "series_id": str(row["series_id"]),
                    "game_id": str(row["game_id"]),
                    "game_number": int(row["game_number"]),
                    "session": int(row["session"]),
                    "map": mp,
                    "map_label": _pretty_name(mp),
                    "event": ev,
                    "stage": str(row["stage"] or ""),
                    "started_at": str(row["started_at"] or ""),
                    "team1_id": str(row["team1_id"]),
                    "team1_name": t1,
                    "team1_score": s1,
                    "team2_id": str(row["team2_id"]),
                    "team2_name": t2,
                    "team2_score": s2,
                    "winner_team_id": str(row["winner_team_id"] or ""),
                    "is_cloud9": bool(row["is_cloud9"]),
                    "label": f"{t1} vs {t2} · {_pretty_name(mp)} ({s1}-{s2})",
                }
            )

        return {
            "total": total_matching,
            "returned": len(matches),
            "available_maps": all_maps,
            "available_teams_count": len(all_teams),
            "matches": matches,
        }

    def get_tracked_game(self, series_id: str, game_id: str) -> TrackedGame:
        games_by_id = self._load_series_games_cached(str(series_id))
        game = games_by_id.get(str(game_id))
        if game is None:
            raise KeyError(f"Game '{game_id}' not found in valid games for series '{series_id}'.")
        return game

    @lru_cache(maxsize=12)  # noqa: B019
    def _load_series_games_cached(self, series_id: str) -> dict[str, TrackedGame]:
        tracked = track_series(
            series_id,
            join_ability_supplement=True,
            valid_games_only=True,
            config=self.config,
        )
        return {g.game_id: g for g in tracked}

    def _predict_round_arrays(
        self,
        rnd: TrackedRound,
        map_bounds: dict[str, Any] | None,
        *,
        compute_shap: bool,
    ) -> tuple[
        list[tuple[RoundSnapshot, dict[str, Any]]],
        np.ndarray,
        np.ndarray,
        np.ndarray | None,
    ]:
        bundle = self._require_bundle()
        frames = extract_round_frames(
            rnd,
            map_bounds=map_bounds,
            sample_interval_sec=1.0,
            hybrid_sample=True,
            require_label=False,
        )
        frames = _collapse_pre_kill_damage(frames)
        if not frames:
            return [], np.array([]), np.array([]), None

        pdf = pd.DataFrame([row for _, row in frames])
        X = prepare_model_matrix(pdf, map_categories=bundle.map_categories)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            probs = self._predict_calibrated(bundle, X)
            shap_arr = (
                extract_positive_shap_values(bundle.explainer.shap_values(X))
                if compute_shap
                else None
            )

        deltas = np.zeros_like(probs)
        if len(probs) > 1:
            deltas[1:] = probs[1:] - probs[:-1]
        return frames, probs, deltas, shap_arr

    @lru_cache(maxsize=64)  # noqa: B019
    def _predict_round_cached(
        self,
        series_id: str,
        game_id: str,
        round_number: int,
    ) -> tuple[
        TrackedGame,
        TrackedRound,
        list[tuple[RoundSnapshot, dict[str, Any]]],
        np.ndarray,
        np.ndarray,
        np.ndarray | None,
    ]:
        game = self.get_tracked_game(series_id, game_id)
        rnd = next((r for r in game.rounds if r.round_number == int(round_number)), None)
        if rnd is None:
            raise KeyError(
                f"Round {round_number} not found in game '{game_id}' (series '{series_id}')."
            )
        frames, probs, deltas, shap_arr = self._predict_round_arrays(
            rnd, game.map_bounds, compute_shap=True
        )
        return game, rnd, frames, probs, deltas, shap_arr

    @lru_cache(maxsize=32)  # noqa: B019
    def get_game_rounds_summary(
        self,
        series_id: str,
        game_id: str,
        pov_team_id: str | None = None,
    ) -> dict[str, Any]:
        """Evaluate every round in a game (fast, no SHAP) from the chosen Team POV."""
        self._require_bundle()
        game = self.get_tracked_game(series_id, game_id)

        meta_df = load_val_games(valid_only=True, config=self.config).filter(
            (pl.col("series_id") == str(series_id)) & (pl.col("game_id") == str(game_id))
        )
        meta_row = meta_df.row(0, named=True) if len(meta_df) else {}
        series_df = load_val_series_index(valid_only=False, config=self.config).filter(
            pl.col("series_id") == str(series_id)
        )
        series_row = series_df.row(0, named=True) if len(series_df) else {}

        first_round = game.rounds[0] if game.rounds else None
        team1_id = str(meta_row.get("team1_id") or (first_round.attacker_team_id if first_round else ""))
        team2_id = str(meta_row.get("team2_id") or (first_round.defender_team_id if first_round else ""))
        team1_name = str(meta_row.get("team1_name") or (first_round.attacker_name if first_round else ""))
        team2_name = str(meta_row.get("team2_name") or (first_round.defender_name if first_round else ""))

        if "cloud9" in team1_name.lower():
            default_pov_team_id, default_pov_team_name = team1_id, team1_name
        elif "cloud9" in team2_name.lower():
            default_pov_team_id, default_pov_team_name = team2_id, team2_name
        else:
            default_pov_team_id, default_pov_team_name = team1_id, team1_name

        active_pov_team_id = (
            str(pov_team_id)
            if pov_team_id is not None and str(pov_team_id) in (team1_id, team2_id)
            else default_pov_team_id
        )
        active_pov_team_name = team1_name if active_pov_team_id == team1_id else team2_name

        rounds_out: list[dict[str, Any]] = []
        for rnd in game.rounds:
            frames, _probs, deltas, _ = self._predict_round_arrays(
                rnd, game.map_bounds, compute_shap=False
            )
            pov_side = "defender" if rnd.defender_team_id == active_pov_team_id else "attacker"
            pov_sign = 1.0 if pov_side == "attacker" else -1.0

            blunders = 0
            inaccuracies = 0
            goods = 0
            brilliants = 0
            for idx, (snap, _row) in enumerate(frames):
                delta_pov = float(deltas[idx]) * pov_sign
                tag = classify_move(delta_pov, snap.event_type)
                if tag == "blunder":
                    blunders += 1
                elif tag == "inaccuracy":
                    inaccuracies += 1
                elif tag == "good":
                    goods += 1
                elif tag == "brilliant":
                    brilliants += 1

            first_snap = frames[0][0] if frames else None
            atk_score = first_snap.attacker_score if first_snap else 0
            def_score = first_snap.defender_score if first_snap else 0
            winner_side = (
                "attacker"
                if rnd.attacker_won is True
                else ("defender" if rnd.attacker_won is False else "unknown")
            )
            winner_name = (
                rnd.attacker_name
                if rnd.attacker_won is True
                else (rnd.defender_name if rnd.attacker_won is False else "Unknown")
            )
            had_plant = any(row["spike_planted"] == 1 for _, row in frames)
            duration_sec = round(float(frames[-1][1]["timestamp_sec"]), 1) if frames else 0.0
            max_swing = round(float(np.max(np.abs(deltas))), 4) if len(deltas) else 0.0

            rounds_out.append(
                {
                    "round_number": int(rnd.round_number),
                    "attacker_team_id": rnd.attacker_team_id,
                    "defender_team_id": rnd.defender_team_id,
                    "attacker_name": rnd.attacker_name,
                    "defender_name": rnd.defender_name,
                    "pov_side": pov_side,
                    "attacker_score": int(atk_score),
                    "defender_score": int(def_score),
                    "score": f"{atk_score}-{def_score}",
                    "winner_team_id": rnd.winner_team_id,
                    "winner": winner_name,
                    "winner_side": winner_side,
                    "attacker_won": rnd.attacker_won,
                    "win_type": rnd.win_type,
                    "win_type_label": _WIN_TYPE_LABELS.get(
                        str(rnd.win_type or ""), _pretty_name(str(rnd.win_type or ""))
                    ),
                    "blunders": blunders,
                    "inaccuracies": inaccuracies,
                    "goods": goods,
                    "brilliants": brilliants,
                    "max_swing": max_swing,
                    "spike_planted": had_plant,
                    "duration_sec": duration_sec,
                    "n_frames": len(frames),
                }
            )

        return {
            "series_id": str(series_id),
            "game_id": str(game_id),
            "game_number": int(game.game_number),
            "map": game.map_name.lower(),
            "map_label": _pretty_name(game.map_name),
            "map_bounds": game.map_bounds,
            "event": str(series_row.get("event") or "VCT / Game Changers"),
            "stage": str(series_row.get("stage") or ""),
            "team1_id": team1_id,
            "team2_id": team2_id,
            "team1_name": team1_name,
            "team2_name": team2_name,
            "team1_score": int(meta_row.get("team1_score") or 0),
            "team2_score": int(meta_row.get("team2_score") or 0),
            "default_pov_team_id": default_pov_team_id,
            "default_pov_team_name": default_pov_team_name,
            "pov_team_id": active_pov_team_id,
            "pov_team_name": active_pov_team_name,
            "total_rounds": len(rounds_out),
            "rounds": rounds_out,
        }

    def get_round_review(
        self,
        series_id: str,
        game_id: str,
        round_number: int,
        pov: str | None = None,
    ) -> dict[str, Any]:
        """Compute full POV-aligned Eval Bar, player coordinates, and ΔSHAP breakdown."""
        self._require_bundle()
        game, rnd, frames, probs, deltas, shap_arr = self._predict_round_cached(
            str(series_id), str(game_id), int(round_number)
        )
        assert shap_arr is not None or not frames

        pov_side = (
            pov
            if pov in ("attacker", "defender")
            else _default_pov_side(rnd.attacker_name, rnd.defender_name)
        )
        pov_sign = 1.0 if pov_side == "attacker" else -1.0
        pov_team_name = rnd.attacker_name if pov_side == "attacker" else rnd.defender_name
        opp_team_name = rnd.defender_name if pov_side == "attacker" else rnd.attacker_name
        pov_team_id = rnd.attacker_team_id if pov_side == "attacker" else rnd.defender_team_id
        opp_team_id = rnd.defender_team_id if pov_side == "attacker" else rnd.attacker_team_id

        timeline: list[dict[str, Any]] = []
        turning_points: list[dict[str, Any]] = []
        plant_t_sec: float | None = None

        for idx, (snap, row) in enumerate(frames):
            atk_prob = float(probs[idx])
            def_prob = 1.0 - atk_prob
            pov_prob = atk_prob if pov_side == "attacker" else def_prob
            atk_delta = float(deltas[idx])
            pov_delta = atk_delta * pov_sign
            move_tag = classify_move(pov_delta, snap.event_type)
            t_sec = round(float(row["timestamp_sec"]), 2)
            event_label = format_event_label(snap)

            if snap.spike_state == "planted" and plant_t_sec is None:
                plant_t_sec = t_sec

            spike_xy = normalize_position(snap.spike_position, game.map_bounds)
            spike_pos = (
                {
                    "x": round(spike_xy[0], 4) if spike_xy is not None else 0.5,
                    "y": round(spike_xy[1], 4) if spike_xy is not None else 0.5,
                    "raw_x": round(float(snap.spike_position.x), 2),
                    "raw_y": round(float(snap.spike_position.y), 2),
                }
                if snap.spike_position is not None
                else None
            )

            players_out: list[dict[str, Any]] = []
            for p in sorted(
                snap.players.values(),
                key=lambda x: (0 if x.side == "attacker" else 1, x.name.lower()),
            ):
                pxy = normalize_position(p.position, game.map_bounds)
                players_out.append(
                    {
                        "id": p.player_id,
                        "name": p.name,
                        "side": p.side,
                        "agent": _pretty_name(p.character),
                        "agent_id": p.character,
                        "alive": bool(p.alive),
                        "hp": int(p.current_health),
                        "armor": int(p.current_armor),
                        "weapon": _pretty_name(p.primary_weapon),
                        "weapon_id": p.primary_weapon,
                        "loadout_value": int(p.loadout_value),
                        "has_spike": bool(p.has_spike),
                        "utility_charges": int(p.utility_charges),
                        "ultimate_ready": bool(p.ultimate_ready),
                        "x": round(pxy[0], 4) if pxy is not None else 0.5,
                        "y": round(pxy[1], 4) if pxy is not None else 0.5,
                        "raw_x": round(float(p.position.x), 2) if p.position is not None else None,
                        "raw_y": round(float(p.position.y), 2) if p.position is not None else None,
                    }
                )

            assert shap_arr is not None
            state_shap_factors = _build_top_shap_factors(
                shap_arr[idx],
                row,
                pov_side=pov_side,
                pov_team_name=pov_team_name,
                opp_team_name=opp_team_name,
                is_delta=False,
                top_k=3,
            )
            if idx > 0:
                delta_shap_vec = shap_arr[idx] - shap_arr[idx - 1]
                use_delta = float(np.max(np.abs(delta_shap_vec))) >= 0.02
            else:
                delta_shap_vec = shap_arr[idx]
                use_delta = False

            if use_delta:
                top_shap = _build_top_shap_factors(
                    delta_shap_vec,
                    row,
                    prev_feature_row=frames[idx - 1][1],
                    pov_side=pov_side,
                    pov_team_name=pov_team_name,
                    opp_team_name=opp_team_name,
                    is_delta=True,
                    top_k=3,
                )
                shap_mode = "delta"
            else:
                top_shap = state_shap_factors
                shap_mode = "state"

            frame_payload = {
                "idx": idx,
                "t_sec": t_sec,
                "clock_seconds": int(snap.clock_seconds),
                "time_remaining": round(float(row["time_remaining"]), 1),
                "event_type": snap.event_type,
                "event_label": event_label,
                "pov_win_prob": round(pov_prob, 4),
                "atk_win_prob": round(atk_prob, 4),
                "def_win_prob": round(def_prob, 4),
                "delta_p": round(pov_delta, 4),
                "atk_delta_p": round(atk_delta, 4),
                "move_tag": move_tag,
                "spike_state": snap.spike_state,
                "spike_pos": spike_pos,
                "spike_defusing": bool(snap.spike_defusing),
                "spike_half_defused": bool(snap.spike_half_defused),
                "alive_atk": int(snap.attacker_alive),
                "alive_def": int(snap.defender_alive),
                "ehp_atk": int(snap.attacker_effective_hp),
                "ehp_def": int(snap.defender_effective_hp),
                "loadout_atk": int(snap.attacker_alive_loadout_value),
                "loadout_def": int(snap.defender_alive_loadout_value),
                "players": players_out,
                "shap_mode": shap_mode,
                "top_shap_factors": top_shap,
                "state_shap_factors": state_shap_factors,
            }
            timeline.append(frame_payload)

            if move_tag in ("blunder", "brilliant"):
                alive_disp = (
                    f"{snap.attacker_alive}v{snap.defender_alive}"
                    if pov_side == "attacker"
                    else f"{snap.defender_alive}v{snap.attacker_alive}"
                )
                turning_points.append(
                    {
                        "frame_idx": idx,
                        "t_sec": t_sec,
                        "pov_win_prob": round(pov_prob, 4),
                        "atk_win_prob": round(atk_prob, 4),
                        "delta_p": round(pov_delta, 4),
                        "move_tag": move_tag,
                        "event_type": snap.event_type,
                        "event_label": event_label,
                        "alive": alive_disp,
                        "spike_state": snap.spike_state,
                        "shap_mode": shap_mode,
                        "top_shap_factors": top_shap,
                    }
                )

        first_snap = frames[0][0] if frames else None
        winner_side = (
            "attacker"
            if rnd.attacker_won is True
            else ("defender" if rnd.attacker_won is False else "unknown")
        )
        winner_name = (
            rnd.attacker_name
            if rnd.attacker_won is True
            else (rnd.defender_name if rnd.attacker_won is False else "Unknown")
        )

        return {
            "series_id": str(series_id),
            "game_id": str(game_id),
            "game_number": int(game.game_number),
            "map": game.map_name.lower(),
            "map_label": _pretty_name(game.map_name),
            "map_bounds": game.map_bounds,
            "round_number": int(rnd.round_number),
            "attacker_team_id": rnd.attacker_team_id,
            "defender_team_id": rnd.defender_team_id,
            "attacker_name": rnd.attacker_name,
            "defender_name": rnd.defender_name,
            "pov_side": pov_side,
            "pov_team_id": pov_team_id,
            "pov_team_name": pov_team_name,
            "opponent_team_id": opp_team_id,
            "opponent_team_name": opp_team_name,
            "attacker_score": int(first_snap.attacker_score) if first_snap else 0,
            "defender_score": int(first_snap.defender_score) if first_snap else 0,
            "winner": winner_name,
            "winner_side": winner_side,
            "attacker_won": rnd.attacker_won,
            "win_type": rnd.win_type,
            "win_type_label": _WIN_TYPE_LABELS.get(
                str(rnd.win_type or ""), _pretty_name(str(rnd.win_type or ""))
            ),
            "plant_t_sec": plant_t_sec,
            "duration_sec": timeline[-1]["t_sec"] if timeline else 0.0,
            "summary_counts": {
                "blunders": sum(1 for f in timeline if f["move_tag"] == "blunder"),
                "inaccuracies": sum(1 for f in timeline if f["move_tag"] == "inaccuracy"),
                "goods": sum(1 for f in timeline if f["move_tag"] == "good"),
                "brilliants": sum(1 for f in timeline if f["move_tag"] == "brilliant"),
                "frames": len(timeline),
            },
            "timeline": timeline,
            "turning_points": turning_points,
        }
