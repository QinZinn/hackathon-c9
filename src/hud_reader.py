"""Real-time VCT Broadcast HUD Reader, Temporal Smoother, and Broadcast-Lite Predictor.

Supports 3 live input modes feeding identical `BroadcastHudState` telemetry into the
Broadcast-Lite LightGBM model and `/ws/live` WebSocket stream:
  1. ``video`` — Local 16:9 VCT broadcast clip (`.mp4`, `.mkv`, `.webm`) via OpenCV.
  2. ``url``   — Live stream or VOD URL (YouTube / Twitch) via `yt-dlp` + OpenCV.
  3. ``grid``  — Live GRID Replay Simulator replaying any valid `.zst` match from
                 `STL_DATA_DIR` at configurable real-time playback speed (default 1.0x).
"""

from __future__ import annotations

import asyncio
import json
import re
import time
import warnings
from collections import Counter, deque
from collections.abc import AsyncIterator, Iterator
from dataclasses import asdict, dataclass
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap

from src.config import AppConfig, get_config
from src.features import extract_round_frames
from src.state_tracker import track_series
from src.train import extract_positive_shap_values
from src.train_broadcast import (
    BROADCAST_FEATURE_COLUMNS,
    BROADCAST_FEATURE_LABELS,
    prepare_broadcast_matrix,
)

# ── Standard 16:9 VCT Broadcast HUD Normalized ROIs (x1, y1, x2, y2) ────────
# Calibrated on real 1080p VCT broadcast footage (VCT 2024–2026 observer HUD).
TOP_CLOCK_ROI: tuple[float, float, float, float] = (0.474, 0.016, 0.526, 0.076)
TOP_LEFT_SCORE_ROI: tuple[float, float, float, float] = (0.412, 0.011, 0.449, 0.070)
TOP_RIGHT_SCORE_ROI: tuple[float, float, float, float] = (0.550, 0.011, 0.588, 0.070)

# 5 vertical player HUD card slots (exact 106px stride @ 1080p)
PLAYER_SLOT_Y_BANDS: tuple[tuple[float, float], ...] = (
    (0.507, 0.598),
    (0.606, 0.696),
    (0.704, 0.794),
    (0.802, 0.893),
    (0.900, 0.991),
)
# Exact 6px solid horizontal red/teal HP bar bands inside each player card
HP_BAR_Y_BANDS: tuple[tuple[float, float], ...] = (
    (0.5593, 0.5657),
    (0.6574, 0.6639),
    (0.7556, 0.7620),
    (0.8537, 0.8602),
    (0.9519, 0.9593),
)
LEFT_CARD_X: tuple[float, float] = (0.0083, 0.1703)   # 311px width @ 1080p
RIGHT_CARD_X: tuple[float, float] = (0.8292, 0.9911)  # 311px width @ 1080p

_CLOCK_RE = re.compile(r"(\d{1,2})\s*[:.;]\s*(\d{2})")
_INT_RE = re.compile(r"\d+")


@dataclass
class BroadcastHudState:
    """Normalized HUD-visible state emitted at 1–2 FPS for Broadcast-Lite inference."""

    t_sec: float
    alive_atk: int
    alive_def: int
    hp_atk: int
    hp_def: int
    ehp_atk: int
    ehp_def: int
    spike_planted: int  # 0 or 1
    time_remaining: float
    score_atk: int
    score_def: int
    ults_ready_atk: int
    ults_ready_def: int

    # Optional broadcast context (rich in GRID simulator, inferred/default in video mode)
    round_number: int = 1
    attacker_name: str = "Attackers"
    defender_name: str = "Defenders"
    map_label: str = "Live Broadcast"
    event_type: str = "hud-tick"
    event_label: str = "Live HUD telemetry"
    source_mode: str = "video"

    @property
    def alive_diff(self) -> int:
        return self.alive_atk - self.alive_def

    @property
    def ehp_diff(self) -> int:
        return self.ehp_atk - self.ehp_def

    @property
    def score_diff(self) -> int:
        return self.score_atk - self.score_def

    def to_feature_dict(self) -> dict[str, float]:
        return {
            "alive_atk": float(self.alive_atk),
            "alive_def": float(self.alive_def),
            "alive_diff": float(self.alive_diff),
            "hp_atk": float(self.hp_atk),
            "hp_def": float(self.hp_def),
            "ehp_atk": float(self.ehp_atk),
            "ehp_def": float(self.ehp_def),
            "ehp_diff": float(self.ehp_diff),
            "spike_planted": float(self.spike_planted),
            "time_remaining": float(self.time_remaining),
            "score_diff": float(self.score_diff),
            "ults_ready_atk": float(self.ults_ready_atk),
            "ults_ready_def": float(self.ults_ready_def),
        }

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["alive_diff"] = self.alive_diff
        d["ehp_diff"] = self.ehp_diff
        d["score_diff"] = self.score_diff
        return d


# ── Temporal Smoother / Debouncer ───────────────────────────────────────────


class HudTemporalSmoother:
    """2-frame debounce + moving-average smoother to suppress HUD cut/transition glitches."""

    def __init__(self, confirm_frames: int = 2, hp_window: int = 2) -> None:
        self.confirm_frames = max(1, confirm_frames)
        self.hp_window = max(1, hp_window)
        self._discrete_hist: dict[str, deque[int]] = {
            "alive_atk": deque(maxlen=self.confirm_frames),
            "alive_def": deque(maxlen=self.confirm_frames),
            "spike_planted": deque(maxlen=self.confirm_frames),
            "score_atk": deque(maxlen=self.confirm_frames),
            "score_def": deque(maxlen=self.confirm_frames),
            "ults_ready_atk": deque(maxlen=self.confirm_frames),
            "ults_ready_def": deque(maxlen=self.confirm_frames),
        }
        self._confirmed: dict[str, int] = {}
        self._hp_hist: dict[str, deque[int]] = {
            "hp_atk": deque(maxlen=self.hp_window),
            "hp_def": deque(maxlen=self.hp_window),
            "ehp_atk": deque(maxlen=self.hp_window),
            "ehp_def": deque(maxlen=self.hp_window),
        }

    def reset(self) -> None:
        for q in self._discrete_hist.values():
            q.clear()
        self._confirmed.clear()
        for q in self._hp_hist.values():
            q.clear()

    def _confirm_discrete(self, key: str, raw_val: int) -> int:
        hist = self._discrete_hist[key]
        hist.append(int(raw_val))
        if key not in self._confirmed:
            self._confirmed[key] = int(raw_val)
            return self._confirmed[key]
        if len(hist) >= self.confirm_frames and all(v == raw_val for v in hist):
            self._confirmed[key] = int(raw_val)
        return self._confirmed[key]

    def _smooth_hp(self, key: str, raw_val: int, alive_count: int, max_per_player: int) -> int:
        if alive_count <= 0:
            self._hp_hist[key].clear()
            return 0
        q = self._hp_hist[key]
        q.append(int(raw_val))
        avg = round(sum(q) / len(q))
        return max(alive_count, min(alive_count * max_per_player, avg))

    def update(self, raw: BroadcastHudState) -> BroadcastHudState:
        alive_atk = self._confirm_discrete("alive_atk", raw.alive_atk)
        alive_def = self._confirm_discrete("alive_def", raw.alive_def)
        spike_planted = self._confirm_discrete("spike_planted", raw.spike_planted)
        score_atk = self._confirm_discrete("score_atk", raw.score_atk)
        score_def = self._confirm_discrete("score_def", raw.score_def)
        ults_atk = self._confirm_discrete("ults_ready_atk", raw.ults_ready_atk)
        ults_def = self._confirm_discrete("ults_ready_def", raw.ults_ready_def)

        hp_atk = self._smooth_hp("hp_atk", raw.hp_atk, alive_atk, 100)
        hp_def = self._smooth_hp("hp_def", raw.hp_def, alive_def, 100)
        ehp_atk = max(hp_atk, self._smooth_hp("ehp_atk", raw.ehp_atk, alive_atk, 150))
        ehp_def = max(hp_def, self._smooth_hp("ehp_def", raw.ehp_def, alive_def, 150))

        return BroadcastHudState(
            t_sec=raw.t_sec,
            alive_atk=alive_atk,
            alive_def=alive_def,
            hp_atk=hp_atk,
            hp_def=hp_def,
            ehp_atk=ehp_atk,
            ehp_def=ehp_def,
            spike_planted=spike_planted,
            time_remaining=raw.time_remaining,
            score_atk=score_atk,
            score_def=score_def,
            ults_ready_atk=min(alive_atk, ults_atk),
            ults_ready_def=min(alive_def, ults_def),
            round_number=raw.round_number,
            attacker_name=raw.attacker_name,
            defender_name=raw.defender_name,
            map_label=raw.map_label,
            event_type=raw.event_type,
            event_label=raw.event_label,
            source_mode=raw.source_mode,
        )


# ── OpenCV + RapidOCR Frame Extractor for 16:9 VCT Broadcasts ───────────────


def _crop_roi(frame: np.ndarray, roi: tuple[float, float, float, float]) -> np.ndarray:
    h, w = frame.shape[:2]
    x1 = max(0, min(w - 1, int(roi[0] * w)))
    y1 = max(0, min(h - 1, int(roi[1] * h)))
    x2 = max(x1 + 1, min(w, int(roi[2] * w)))
    y2 = max(y1 + 1, min(h, int(roi[3] * h)))
    return frame[y1:y2, x1:x2]


class VctHudFrameExtractor:
    """Fast 1–2 FPS pixel/HSV ROI + lightweight OCR extractor for 16:9 VCT broadcasts."""

    def __init__(
        self,
        *,
        left_side: str = "auto",
        attacker_name: str = "Attackers",
        defender_name: str = "Defenders",
        use_ocr: bool = True,
    ) -> None:
        self.left_side = left_side  # "auto" | "attacker" | "defender"
        self.attacker_name = attacker_name
        self.defender_name = defender_name
        self.use_ocr = use_ocr
        self._ocr: Any = None
        self._ocr_attempted = False

        # Stateful fallback trackers across consecutive frames
        self._last_t_sec: float | None = None
        self._last_time_remaining: float = 100.0
        self._last_spike_planted: int = 0
        self._last_score_left: int = 0
        self._last_score_right: int = 0
        self._last_score_ocr_t: float | None = None
        self._side_votes: deque[str] = deque(maxlen=5)
        self._last_valid_state: BroadcastHudState | None = None

        # Last frame diagnostics for debug ROI overlay rendering
        self.last_left_is_atk: bool = True
        self.last_hud_visible: bool = True
        self.last_slot_details: dict[str, list[dict[str, Any]]] = {"left": [], "right": []}

    def _get_ocr(self) -> Any:
        if not self.use_ocr:
            return None
        if not self._ocr_attempted:
            self._ocr_attempted = True
            try:
                from rapidocr_onnxruntime import RapidOCR

                self._ocr = RapidOCR(use_cls=False)
            except (ImportError, RuntimeError, OSError, TypeError):
                try:
                    from rapidocr_onnxruntime import RapidOCR

                    self._ocr = RapidOCR()
                except (ImportError, RuntimeError, OSError):
                    self._ocr = None
        return self._ocr

    def _ocr_text(self, crop: np.ndarray) -> str:
        ocr = self._get_ocr()
        if ocr is None or crop.size == 0:
            return ""
        try:
            import cv2

            # Upscale tiny HUD digits 2x for crisp RapidOCR accuracy
            enlarged = cv2.resize(crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
            res, _ = ocr(enlarged)
            if not res:
                return ""
            return " ".join(str(item[1]) for item in res if len(item) >= 2)
        except (ValueError, RuntimeError, OSError):
            return ""

    @staticmethod
    def _color_mask(hsv: np.ndarray, side: str) -> np.ndarray:
        """Boolean mask of vivid Attacker (red/coral) or Defender (teal/cyan) pixels."""
        h = hsv[:, :, 0]
        s = hsv[:, :, 1]
        v = hsv[:, :, 2]
        if side == "attacker":
            return ((h <= 12) | (h >= 168)) & (s >= 95) & (v >= 100)
        return (h >= 70) & (h <= 108) & (s >= 95) & (v >= 100)

    @classmethod
    def _detect_side_color(cls, roi_hsv: np.ndarray) -> str | None:
        """Classify a team scoreboard/card ROI as red ('attacker') or teal ('defender')."""
        if roi_hsv.size == 0:
            return None
        red_ratio = float(np.mean(cls._color_mask(roi_hsv, "attacker")))
        teal_ratio = float(np.mean(cls._color_mask(roi_hsv, "defender")))
        if red_ratio > 0.06 and red_ratio > teal_ratio * 1.4:
            return "attacker"
        if teal_ratio > 0.06 and teal_ratio > red_ratio * 1.4:
            return "defender"
        return None

    @staticmethod
    def _slot_sub_rois(
        slot_idx: int, is_left: bool
    ) -> tuple[
        tuple[float, float, float, float],
        tuple[float, float, float, float],
        tuple[float, float, float, float],
    ]:
        """Return (hp_bar_roi, ult_pill_roi, armor_roi) in normalized coords for a player slot."""
        cx1, cx2 = LEFT_CARD_X if is_left else RIGHT_CARD_X
        cw = cx2 - cx1
        hy1, hy2 = HP_BAR_Y_BANDS[slot_idx]
        hp_roi = (cx1, hy1, cx2, hy2)

        # Region immediately below the HP bar holds the ult pill & armor shield badge
        sub_y1 = min(0.995, hy2 + 0.002)
        sub_y2 = min(0.998, hy2 + 0.027)
        if is_left:
            ult_roi = (cx1 + 0.48 * cw, sub_y1, cx1 + 0.78 * cw, sub_y2)
            armor_roi = (cx1 + 0.768 * cw, sub_y1 + 0.002, cx1 + 0.872 * cw, sub_y2 - 0.001)
        else:
            ult_roi = (cx1 + 0.24 * cw, sub_y1, cx1 + 0.56 * cw, sub_y2)
            armor_roi = (cx1 + 0.128 * cw, sub_y1 + 0.002, cx1 + 0.232 * cw, sub_y2 - 0.001)
        return hp_roi, ult_roi, armor_roi

    @staticmethod
    def _ui_bar_mask(hsv: np.ndarray, side: str) -> np.ndarray:
        """Strict high-saturation/value UI mask for solid VCT HP bars (rejects background bleed)."""
        h = hsv[:, :, 0]
        s = hsv[:, :, 1]
        v = hsv[:, :, 2]
        if side == "attacker":
            return ((h <= 8) | (h >= 172)) & (s >= 135) & (v >= 170)
        return (h >= 72) & (h <= 104) & (s >= 135) & (v >= 165)

    @classmethod
    def _extract_player_slot(
        cls,
        frame_bgr: np.ndarray,
        slot_idx: int,
        *,
        is_left: bool,
        side: str,
    ) -> dict[str, Any]:
        """Extract alive, exact HP (0–100), armor estimate, and ult-ready from a player slot."""
        import cv2

        hp_roi, ult_roi, armor_roi = cls._slot_sub_rois(slot_idx, is_left)
        hp_crop = _crop_roi(frame_bgr, hp_roi)
        if hp_crop.size == 0:
            return {"alive": False, "hp": 0, "armor": 0, "ehp": 0, "ult_ready": False}

        hp_hsv = cv2.cvtColor(hp_crop, cv2.COLOR_BGR2HSV)
        bar_mask = cls._ui_bar_mask(hp_hsv, side)
        col_hit = np.mean(bar_mask, axis=0) >= 0.50

        # Measure contiguous filled bar starting from the card's outer anchor edge
        # (left->right on left side, right->left on right side) so 3D explosions/mollies
        # behind semi-transparent dead cards never register as HP.
        arr = col_hit if is_left else col_hit[::-1]
        run = 0
        misses = 0
        for ok in arr[2:]:
            if ok:
                run += 1
                misses = 0
            else:
                misses += 1
                if misses >= 4:
                    break
        fill_frac = min(1.0, (run + 2) / max(1, len(arr))) if run > 0 else 0.0

        # Dead VCT player cards have NO contiguous solid UI HP bar
        if fill_frac < 0.03:
            return {"alive": False, "hp": 0, "armor": 0, "ehp": 0, "ult_ready": False}

        hp_est = max(1, min(100, round(fill_frac * 100.0)))

        # Ultimate ready: bright solid white pill box below the HP bar
        ult_crop = _crop_roi(frame_bgr, ult_roi)
        ult_hsv = cv2.cvtColor(ult_crop, cv2.COLOR_BGR2HSV)
        white_pill = (ult_hsv[:, :, 1] <= 40) & (ult_hsv[:, :, 2] >= 215)
        ult_ready = float(np.mean(white_pill)) >= 0.14

        # Armor estimate from shield badge circle beside the HP readout
        armor_crop = _crop_roi(frame_bgr, armor_roi)
        armor_hsv = cv2.cvtColor(armor_crop, cv2.COLOR_BGR2HSV)
        armor_bright = float(np.mean(armor_hsv[:, :, 2] >= 145))
        if side == "attacker":
            # Attacker shield badge has a darker red tint (~0.10–0.15 when full/light shield)
            armor_est = 50 if armor_bright >= 0.125 else (25 if armor_bright >= 0.055 else 0)
        else:
            # Defender teal/white shield badge (~0.22–0.29 for 50, ~0.14–0.21 for damaged/25)
            armor_est = 50 if armor_bright >= 0.21 else (25 if armor_bright >= 0.06 else 0)

        return {
            "alive": True,
            "hp": hp_est,
            "armor": armor_est,
            "ehp": hp_est + armor_est,
            "ult_ready": ult_ready,
        }

    @staticmethod
    def _detect_spike_planted(clock_hsv: np.ndarray) -> bool:
        """Detect pulsing red Spike icon replacing the top-center round clock."""
        if clock_hsv.size == 0:
            return False
        h = clock_hsv[:, :, 0]
        s = clock_hsv[:, :, 1]
        v = clock_hsv[:, :, 2]
        red_mask = ((h <= 10) | (h >= 170)) & (s >= 110) & (v >= 110)
        return float(np.mean(red_mask)) >= 0.085

    def extract_frame(self, frame_bgr: np.ndarray, t_sec: float) -> BroadcastHudState:
        """Extract a single `BroadcastHudState` from a BGR 16:9 OpenCV video frame."""
        import cv2

        dt = (t_sec - self._last_t_sec) if self._last_t_sec is not None else 0.0
        self._last_t_sec = t_sec

        # 1. Inspect top-left & top-right scoreboard boxes for HUD presence + side colors
        l_score_bgr = _crop_roi(frame_bgr, TOP_LEFT_SCORE_ROI)
        r_score_bgr = _crop_roi(frame_bgr, TOP_RIGHT_SCORE_ROI)
        l_score_hsv = cv2.cvtColor(l_score_bgr, cv2.COLOR_BGR2HSV)
        r_score_hsv = cv2.cvtColor(r_score_bgr, cv2.COLOR_BGR2HSV)
        top_l_side = self._detect_side_color(l_score_hsv)
        top_r_side = self._detect_side_color(r_score_hsv)

        # Also vote from left HP bar strips (supports synthetic/cropped frames without scoreboard)
        left_bar_votes: list[str] = []
        for idx in range(len(HP_BAR_Y_BANDS)):
            hp_crop = _crop_roi(
                frame_bgr,
                (LEFT_CARD_X[0], HP_BAR_Y_BANDS[idx][0], LEFT_CARD_X[1], HP_BAR_Y_BANDS[idx][1]),
            )
            c_vote = self._detect_side_color(cv2.cvtColor(hp_crop, cv2.COLOR_BGR2HSV))
            if c_vote:
                left_bar_votes.append(c_vote)

        # If the top scoreboard disappears completely (cutaway to player cam / replay / crowd)
        # AND we already have a valid live HUD state, hold the previous state cleanly.
        hud_visible = bool(top_l_side or top_r_side or left_bar_votes)
        self.last_hud_visible = hud_visible
        if not hud_visible and self._last_valid_state is not None:
            held = BroadcastHudState(**asdict(self._last_valid_state))
            held.t_sec = round(t_sec, 2)
            held.event_type = "hud-cutaway"
            held.event_label = "Broadcast cutaway (holding state)"
            return held

        # Resolve which HUD side is Attacker vs Defender
        if self.left_side in ("attacker", "defender"):
            left_is_atk = self.left_side == "attacker"
        else:
            if top_l_side:
                self._side_votes.append(top_l_side)
            elif top_r_side:
                self._side_votes.append("defender" if top_r_side == "attacker" else "attacker")
            elif left_bar_votes:
                majority = Counter(left_bar_votes).most_common(1)[0][0]
                self._side_votes.append(majority)
            if self._side_votes:
                left_is_atk = Counter(self._side_votes).most_common(1)[0][0] == "attacker"
            else:
                left_is_atk = True
        self.last_left_is_atk = left_is_atk
        left_side_label = "attacker" if left_is_atk else "defender"
        right_side_label = "defender" if left_is_atk else "attacker"

        # 2. Read all 10 player slots using exact colored HP bar ROIs
        left_alive = left_hp = left_ehp = left_ults = 0
        right_alive = right_hp = right_ehp = right_ults = 0
        left_details: list[dict[str, Any]] = []
        right_details: list[dict[str, Any]] = []

        for idx in range(len(HP_BAR_Y_BANDS)):
            ld = self._extract_player_slot(frame_bgr, idx, is_left=True, side=left_side_label)
            left_details.append(ld)
            if ld["alive"]:
                left_alive += 1
                left_hp += ld["hp"]
                left_ehp += ld["ehp"]
                left_ults += int(ld["ult_ready"])

            rd = self._extract_player_slot(frame_bgr, idx, is_left=False, side=right_side_label)
            right_details.append(rd)
            if rd["alive"]:
                right_alive += 1
                right_hp += rd["hp"]
                right_ehp += rd["ehp"]
                right_ults += int(rd["ult_ready"])

        self.last_slot_details = {"left": left_details, "right": right_details}

        # 3. Top-center clock & Spike planted indicator
        clock_bgr = _crop_roi(frame_bgr, TOP_CLOCK_ROI)
        clock_hsv = cv2.cvtColor(clock_bgr, cv2.COLOR_BGR2HSV)
        spike_planted = 1 if self._detect_spike_planted(clock_hsv) else 0

        if spike_planted:
            if not self._last_spike_planted:
                time_remaining = 45.0
            else:
                time_remaining = max(0.0, self._last_time_remaining - max(0.0, dt))
        else:
            clock_txt = self._ocr_text(clock_bgr)
            m = _CLOCK_RE.search(clock_txt)
            if m:
                mins, secs = int(m.group(1)), int(m.group(2))
                if mins <= 2 and secs < 60:
                    time_remaining = float(mins * 60 + secs)
                else:
                    time_remaining = max(0.0, self._last_time_remaining - max(0.0, dt))
            else:
                time_remaining = max(0.0, self._last_time_remaining - max(0.0, dt))

        prev_spike_planted = self._last_spike_planted
        self._last_spike_planted = spike_planted
        self._last_time_remaining = time_remaining

        # 4. Team scores via throttled lightweight OCR (scores only change between rounds)
        need_score_ocr = (
            self._last_score_ocr_t is None
            or (t_sec - self._last_score_ocr_t) >= 4.0
            or (prev_spike_planted == 1 and spike_planted == 0)
        )
        if need_score_ocr and top_l_side and top_r_side:
            self._last_score_ocr_t = t_sec
            l_score_txt = self._ocr_text(l_score_bgr)
            r_score_txt = self._ocr_text(r_score_bgr)
            lm = _INT_RE.search(l_score_txt)
            rm = _INT_RE.search(r_score_txt)
            if lm and int(lm.group(0)) <= 30:
                self._last_score_left = int(lm.group(0))
            if rm and int(rm.group(0)) <= 30:
                self._last_score_right = int(rm.group(0))

        if left_is_atk:
            atk_alive, def_alive = left_alive, right_alive
            atk_hp, def_hp = left_hp, right_hp
            atk_ehp, def_ehp = left_ehp, right_ehp
            atk_ults, def_ults = left_ults, right_ults
            score_atk, score_def = self._last_score_left, self._last_score_right
        else:
            atk_alive, def_alive = right_alive, left_alive
            atk_hp, def_hp = right_hp, left_hp
            atk_ehp, def_ehp = right_ehp, left_ehp
            atk_ults, def_ults = right_ults, left_ults
            score_atk, score_def = self._last_score_right, self._last_score_left

        just_planted = bool(spike_planted and not prev_spike_planted)
        state = BroadcastHudState(
            t_sec=round(t_sec, 2),
            alive_atk=atk_alive,
            alive_def=def_alive,
            hp_atk=atk_hp,
            hp_def=def_hp,
            ehp_atk=atk_ehp,
            ehp_def=def_ehp,
            spike_planted=spike_planted,
            time_remaining=round(time_remaining, 1),
            score_atk=score_atk,
            score_def=score_def,
            ults_ready_atk=atk_ults,
            ults_ready_def=def_ults,
            round_number=score_atk + score_def + 1,
            attacker_name=self.attacker_name,
            defender_name=self.defender_name,
            map_label="VCT Broadcast HUD",
            event_type="player-completed-plantBomb" if just_planted else "hud-tick",
            event_label="Spike Planted" if spike_planted else f"Live HUD · {atk_alive}v{def_alive}",
            source_mode="video",
        )
        if top_l_side and top_r_side:
            self._last_valid_state = state
        return state


def draw_hud_debug_overlay(
    frame_bgr: np.ndarray,
    state: BroadcastHudState,
    *,
    extractor: VctHudFrameExtractor | None = None,
    atk_win_prob: float | None = None,
    title: str = "",
) -> np.ndarray:
    """Draw all calibrated HUD ROI boxes and extracted telemetry onto a copy of `frame_bgr`."""
    import cv2

    vis = frame_bgr.copy()
    h, w = vis.shape[:2]

    def _box(
        roi: tuple[float, float, float, float],
        color: tuple[int, int, int],
        thickness: int = 2,
        label: str | None = None,
        label_below: bool = False,
    ) -> None:
        x1, y1 = int(roi[0] * w), int(roi[1] * h)
        x2, y2 = int(roi[2] * w), int(roi[3] * h)
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, thickness)
        if label:
            ly = min(h - 6, y2 + 16) if label_below else max(16, y1 - 5)
            cv2.rectangle(vis, (x1 - 2, ly - 13), (x1 + len(label) * 9 + 4, ly + 4), (9, 13, 20), -1)
            cv2.putText(
                vis,
                label,
                (x1, ly),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                color,
                1,
                cv2.LINE_AA,
            )

    left_is_atk = extractor.last_left_is_atk if extractor is not None else True
    col_atk = (85, 70, 255)   # BGR coral-red
    col_def = (194, 226, 20)  # BGR teal
    col_clk = (0, 215, 255)   # BGR amber-gold
    col_ult = (255, 255, 255)
    col_arm = (255, 190, 90)

    # Top scoreboard ROIs
    l_col = col_atk if left_is_atk else col_def
    r_col = col_def if left_is_atk else col_atk
    l_sc = state.score_atk if left_is_atk else state.score_def
    r_sc = state.score_def if left_is_atk else state.score_atk
    _box(TOP_LEFT_SCORE_ROI, l_col, 2, f"L_SC={l_sc}", label_below=True)
    _box(TOP_RIGHT_SCORE_ROI, r_col, 2, f"R_SC={r_sc}", label_below=True)
    clk_lbl = f"SPIKE {state.time_remaining:.0f}s" if state.spike_planted else f"CLK {state.time_remaining:.0f}s"
    _box(TOP_CLOCK_ROI, (0, 60, 255) if state.spike_planted else col_clk, 2, clk_lbl, label_below=True)

    # 10 Player cards + HP bars + Ult/Armor sub-ROIs
    slots = extractor.last_slot_details if extractor is not None else {"left": [], "right": []}
    for i, (cy1, cy2) in enumerate(PLAYER_SLOT_Y_BANDS):
        for is_left, cx, base_col, key in (
            (True, LEFT_CARD_X, l_col, "left"),
            (False, RIGHT_CARD_X, r_col, "right"),
        ):
            _box((cx[0], cy1, cx[1], cy2), base_col, 1)
            hp_roi, ult_roi, armor_roi = VctHudFrameExtractor._slot_sub_rois(i, is_left)
            _box(hp_roi, (0, 255, 255), 2)
            _box(ult_roi, col_ult, 1)
            _box(armor_roi, col_arm, 1)

            if i < len(slots.get(key, [])):
                d = slots[key][i]
                txt = (
                    f"HP:{d['hp']} +{d['armor']}" + (" [ULT]" if d["ult_ready"] else "")
                    if d["alive"]
                    else "DEAD"
                )
                tx = int(cx[1] * w) + 6 if is_left else int(cx[0] * w) - 145
                ty = int(hp_roi[1] * h) + 8
                cv2.rectangle(vis, (tx - 3, ty - 14), (tx + 140, ty + 4), (10, 14, 22), -1)
                cv2.putText(
                    vis,
                    txt,
                    (tx, ty),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.46,
                    base_col if d["alive"] else (130, 140, 155),
                    1,
                    cv2.LINE_AA,
                )

    # Summary banner at bottom-center
    prob_str = f" | P(ATK)={atk_win_prob * 100:.1f}%" if atk_win_prob is not None else ""
    banner = (
        f"{title} t={state.t_sec:.1f}s | {state.alive_atk}v{state.alive_def} "
        f"| HP {state.hp_atk}/{state.hp_def} | eHP {state.ehp_atk}/{state.ehp_def} "
        f"| Ults {state.ults_ready_atk}-{state.ults_ready_def} "
        f"| Spike={state.spike_planted} | Clk={state.time_remaining:.0f}s "
        f"| Score {state.score_atk}-{state.score_def}{prob_str}"
    ).strip()
    cv2.rectangle(vis, (360, h - 42), (w - 360, h - 8), (9, 13, 20), -1)
    cv2.rectangle(vis, (360, h - 42), (w - 360, h - 8), (20, 226, 194), 1)
    cv2.putText(
        vis,
        banner,
        (372, h - 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (241, 245, 249),
        1,
        cv2.LINE_AA,
    )
    return vis


# ── Stream Sources (Local Video, yt-dlp URL, Live GRID Replay Simulator) ────


def resolve_stream_url(page_url: str) -> str:
    """Extract a direct OpenCV-readable video stream URL from YouTube/Twitch via yt-dlp."""
    import yt_dlp

    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "format": "best[height<=1080][ext=mp4]/best[height<=1080]/best",
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(page_url, download=False)
        if not info:
            raise RuntimeError(f"yt-dlp could not resolve stream URL for: {page_url}")
        if info.get("url"):
            return str(info["url"])
        formats = info.get("formats") or []
        for fmt in reversed(formats):
            if fmt.get("url") and fmt.get("vcodec") != "none":
                return str(fmt["url"])
        raise RuntimeError(f"No playable video stream format found for: {page_url}")


def iter_video_hud_states(
    source: str,
    *,
    sample_fps: float = 2.0,
    left_side: str = "auto",
    attacker_name: str = "Attackers",
    defender_name: str = "Defenders",
    use_ocr: bool = True,
    source_mode: str = "video",
) -> Iterator[BroadcastHudState]:
    """Synchronously yield smoothed `BroadcastHudState`s from a local video or resolved stream URL."""
    import cv2

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise FileNotFoundError(f"OpenCV could not open video source: {source}")

    extractor = VctHudFrameExtractor(
        left_side=left_side,
        attacker_name=attacker_name,
        defender_name=defender_name,
        use_ocr=use_ocr,
    )
    smoother = HudTemporalSmoother(confirm_frames=2, hp_window=2)

    try:
        native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if native_fps <= 1.0 or native_fps > 240.0:
            native_fps = 30.0
        frame_step = max(1, round(native_fps / max(0.5, sample_fps)))
        frame_idx = 0

        while True:
            if not cap.grab():
                break
            if frame_idx % frame_step == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                t_sec = frame_idx / native_fps
                raw_state = extractor.extract_frame(frame, t_sec)
                raw_state.source_mode = source_mode
                yield smoother.update(raw_state)
            frame_idx += 1
    finally:
        cap.release()


async def stream_video_hud_async(
    source: str,
    *,
    is_url: bool = False,
    sample_fps: float = 2.0,
    speed: float = 1.0,
    left_side: str = "auto",
    attacker_name: str = "Attackers",
    defender_name: str = "Defenders",
    use_ocr: bool = True,
) -> AsyncIterator[BroadcastHudState]:
    """Async generator streaming `BroadcastHudState` from a local video file or yt-dlp URL."""
    resolved = await asyncio.to_thread(resolve_stream_url, source) if is_url else source
    mode = "url" if is_url else "video"
    gen = iter_video_hud_states(
        resolved,
        sample_fps=sample_fps,
        left_side=left_side,
        attacker_name=attacker_name,
        defender_name=defender_name,
        use_ocr=use_ocr,
        source_mode=mode,
    )

    interval = 1.0 / max(0.5, sample_fps * max(0.25, speed))
    while True:
        t0 = time.monotonic()
        item = await asyncio.to_thread(next, gen, None)
        if item is None:
            break
        yield item
        elapsed = time.monotonic() - t0
        sleep_s = interval - elapsed
        if sleep_s > 0:
            await asyncio.sleep(sleep_s)


async def stream_grid_replay_async(
    series_id: str,
    game_id: str | None = None,
    *,
    start_round: int = 1,
    speed: float = 1.0,
    config: AppConfig | None = None,
) -> AsyncIterator[BroadcastHudState]:
    """Live GRID Replay Simulator: replays a real GRID `.zst` match at 1x (or Nx) speed."""
    from backend.engine import (
        _collapse_pre_kill_damage,
        _pretty_name,
        format_event_label,
    )

    cfg = config or get_config()
    games = await asyncio.to_thread(
        track_series,
        str(series_id),
        join_ability_supplement=False,
        valid_games_only=True,
        config=cfg,
    )
    if not games:
        raise KeyError(f"No valid games found for series '{series_id}'.")

    game = (
        next((g for g in games if g.game_id == str(game_id)), None)
        if game_id
        else games[0]
    )
    if game is None:
        raise KeyError(f"Game '{game_id}' not found in series '{series_id}'.")

    speed_clamped = max(0.25, min(20.0, float(speed)))
    rounds = [r for r in game.rounds if r.round_number >= int(start_round)]

    for rnd in rounds:
        frames = extract_round_frames(
            rnd,
            map_bounds=game.map_bounds,
            sample_interval_sec=1.0,
            hybrid_sample=True,
            require_label=False,
        )
        frames = _collapse_pre_kill_damage(frames)
        if not frames:
            continue

        prev_t: float | None = None
        for snap, row in frames:
            t_cur = float(row["timestamp_sec"])
            if prev_t is not None:
                dt = max(0.08, min(2.5, (t_cur - prev_t) / speed_clamped))
                await asyncio.sleep(dt)
            prev_t = t_cur

            yield BroadcastHudState(
                t_sec=round(t_cur, 2),
                alive_atk=int(row["alive_atk"]),
                alive_def=int(row["alive_def"]),
                hp_atk=int(row["hp_atk"]),
                hp_def=int(row["hp_def"]),
                ehp_atk=int(row["ehp_atk"]),
                ehp_def=int(row["ehp_def"]),
                spike_planted=int(row["spike_planted"]),
                time_remaining=round(float(row["time_remaining"]), 1),
                score_atk=int(snap.attacker_score),
                score_def=int(snap.defender_score),
                ults_ready_atk=int(row["ults_ready_atk"]),
                ults_ready_def=int(row["ults_ready_def"]),
                round_number=int(rnd.round_number),
                attacker_name=rnd.attacker_name,
                defender_name=rnd.defender_name,
                map_label=_pretty_name(game.map_name),
                event_type=snap.event_type,
                event_label=format_event_label(snap),
                source_mode="grid",
            )

        # Brief broadcast inter-round pause
        await asyncio.sleep(max(0.25, 1.5 / speed_clamped))


# ── Broadcast-Lite Real-Time Predictor ──────────────────────────────────────


def _extract_isotonic_curves(calibrator: Any) -> list[tuple[np.ndarray, np.ndarray]]:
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


class BroadcastEvalPredictor:
    """Loads Broadcast-Lite artifacts and produces real-time Eval Bar packets + ΔSHAP drivers."""

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or get_config()
        self.lgbm_model: Any = None
        self.calibrator: Any = None
        self.explainer: Any = None
        self.feature_config: dict[str, Any] = {}
        self.isotonic_curves: list[tuple[np.ndarray, np.ndarray]] = []
        self.load_error: str | None = None
        self._load()

    def _load(self) -> None:
        model_dir = self.config.model_out_dir
        model_path = model_dir / "lgbm_broadcast_lite.joblib"
        cal_path = model_dir / "broadcast_calibrator.joblib"
        exp_path = model_dir / "broadcast_shap_explainer.joblib"
        cfg_path = model_dir / "broadcast_feature_config.json"

        missing = [p.name for p in (model_path, cal_path, cfg_path) if not p.exists()]
        if missing:
            self.load_error = (
                f"Missing Broadcast-Lite artifacts in {model_dir}: {', '.join(missing)}. "
                "Run `uv run python -m src.train_broadcast --max-series 20` (or `--max-series 0`)."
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
                self.feature_config = json.loads(cfg_path.read_text(encoding="utf-8"))
                self.lgbm_model = joblib.load(model_path)
                self.calibrator = joblib.load(cal_path)
                if exp_path.exists():
                    try:
                        self.explainer = joblib.load(exp_path)
                    except load_errors:
                        self.explainer = shap.TreeExplainer(self.lgbm_model)
                else:
                    self.explainer = shap.TreeExplainer(self.lgbm_model)
                self.isotonic_curves = _extract_isotonic_curves(self.calibrator)
            self.load_error = None
        except load_errors as exc:
            self.lgbm_model = None
            self.load_error = f"Failed to load Broadcast-Lite artifacts: {exc}"

    @property
    def is_ready(self) -> bool:
        return self.lgbm_model is not None

    def predict_state(
        self,
        hud: BroadcastHudState,
        *,
        prev_prob_atk: float | None = None,
        prev_shap: np.ndarray | None = None,
        prev_hud: BroadcastHudState | None = None,
        pov_side: str | None = None,
    ) -> tuple[dict[str, Any], float, np.ndarray]:
        """Evaluate a live `BroadcastHudState` and return (ws_payload, atk_prob, shap_vec)."""
        if not self.is_ready:
            raise RuntimeError(self.load_error or "Broadcast-Lite model not loaded.")

        feat_dict = hud.to_feature_dict()
        X = prepare_broadcast_matrix(pd.DataFrame([feat_dict]))

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            raw_prob = float(np.clip(self.lgbm_model.predict_proba(X)[0, 1], 0.0, 1.0))
            if self.isotonic_curves:
                atk_prob = float(
                    np.clip(
                        np.mean([np.interp(raw_prob, x_th, y_th) for x_th, y_th in self.isotonic_curves]),
                        0.0,
                        1.0,
                    )
                )
            else:
                atk_prob = float(np.clip(self.calibrator.predict_proba(X)[0, 1], 0.0, 1.0))
            shap_vec = extract_positive_shap_values(self.explainer.shap_values(X))[0]

        # Resolve POV (default Cloud9 if present, else Attacker)
        if pov_side in ("attacker", "defender"):
            eff_pov = pov_side
        elif "cloud9" in hud.attacker_name.lower():
            eff_pov = "attacker"
        elif "cloud9" in hud.defender_name.lower():
            eff_pov = "defender"
        else:
            eff_pov = "attacker"

        pov_sign = 1.0 if eff_pov == "attacker" else -1.0
        pov_team_name = hud.attacker_name if eff_pov == "attacker" else hud.defender_name
        opp_team_name = hud.defender_name if eff_pov == "attacker" else hud.attacker_name
        pov_prob = atk_prob if eff_pov == "attacker" else (1.0 - atk_prob)

        # Reset delta on new round
        same_round = prev_hud is not None and prev_hud.round_number == hud.round_number
        atk_delta = (atk_prob - prev_prob_atk) if (same_round and prev_prob_atk is not None) else 0.0
        pov_delta = atk_delta * pov_sign

        # Classify move: in live HUD/video mode, high-impact state transitions are
        # alive count changes or spike plant changes (or explicit high-impact GRID events).
        state_changed = same_round and prev_hud is not None and (
            hud.alive_atk != prev_hud.alive_atk
            or hud.alive_def != prev_hud.alive_def
            or hud.spike_planted != prev_hud.spike_planted
        )
        high_impact = state_changed or hud.event_type in (
            "player-killed-player",
            "player-selfkilled-player",
            "player-teamkilled-player",
            "player-completed-plantBomb",
            "player-completed-beginDefuseBomb",
            "player-completed-reachDefuseBombCheckpoint",
        )
        move_tag: str | None = None
        if high_impact:
            if pov_delta >= 0.20:
                move_tag = "brilliant"
            elif pov_delta >= 0.10:
                move_tag = "good"
            elif pov_delta <= -0.15:
                move_tag = "blunder"
            elif pov_delta <= -0.08:
                move_tag = "inaccuracy"
        else:
            if pov_delta >= 0.10:
                move_tag = "good"
            elif pov_delta <= -0.08:
                move_tag = "inaccuracy"

        # Top ΔSHAP (or state SHAP) driver string — align with ΔP direction when delta is non-trivial
        if same_round and prev_shap is not None:
            d_shap = (shap_vec - prev_shap) * pov_sign
            use_delta = float(np.max(np.abs(d_shap))) >= 0.02
            vec = d_shap if use_delta else (shap_vec * pov_sign)
        else:
            use_delta = False
            vec = shap_vec * pov_sign

        if use_delta and abs(pov_delta) >= 0.005:
            aligned_indices = [i for i, v in enumerate(vec) if (v >= 0) == (pov_delta >= 0) and abs(v) >= 0.01]
            if aligned_indices:
                top_idx = max(aligned_indices, key=lambda i: abs(float(vec[i])))
            else:
                top_idx = int(np.argmax(np.abs(vec)))
        else:
            top_idx = int(np.argmax(np.abs(vec)))
        fname = BROADCAST_FEATURE_COLUMNS[top_idx]
        sval = float(vec[top_idx])
        flabel = BROADCAST_FEATURE_LABELS.get(fname, fname)
        helps = sval >= 0.0

        if fname == "alive_diff":
            pov_a = hud.alive_atk if eff_pov == "attacker" else hud.alive_def
            opp_a = hud.alive_def if eff_pov == "attacker" else hud.alive_atk
            val_txt = f"{pov_a}v{opp_a}"
        elif fname == "ehp_diff":
            val_txt = f"{hud.ehp_diff * pov_sign:+.0f} eHP"
        elif fname == "spike_planted":
            val_txt = "Planted" if hud.spike_planted else "Pre-Plant"
        elif fname == "time_remaining":
            val_txt = f"{hud.time_remaining:.0f}s left"
        else:
            val_txt = f"{feat_dict[fname]:.0f}"

        if use_delta:
            top_driver = (
                f"{flabel} ({val_txt}) boosted {pov_team_name}"
                if helps
                else f"{flabel} ({val_txt}) hurt {pov_team_name}"
            )
        else:
            top_driver = (
                f"{flabel} ({val_txt}) favors {pov_team_name}"
                if helps
                else f"{flabel} ({val_txt}) favors {opp_team_name}"
            )

        payload: dict[str, Any] = {
            "type": "eval_tick",
            "t_sec": hud.t_sec,
            "round_number": hud.round_number,
            "map_label": hud.map_label,
            "attacker_name": hud.attacker_name,
            "defender_name": hud.defender_name,
            "pov_side": eff_pov,
            "pov_team_name": pov_team_name,
            "opponent_team_name": opp_team_name,
            "atk_win_prob": round(atk_prob, 4),
            "def_win_prob": round(1.0 - atk_prob, 4),
            "pov_win_prob": round(pov_prob, 4),
            "delta_p": round(pov_delta, 4),
            "atk_delta_p": round(atk_delta, 4),
            "move_tag": move_tag,
            "alive_atk": hud.alive_atk,
            "alive_def": hud.alive_def,
            "hp_atk": hud.hp_atk,
            "hp_def": hud.hp_def,
            "ehp_atk": hud.ehp_atk,
            "ehp_def": hud.ehp_def,
            "spike_planted": bool(hud.spike_planted),
            "time_remaining": hud.time_remaining,
            "score_atk": hud.score_atk,
            "score_def": hud.score_def,
            "ults_ready_atk": hud.ults_ready_atk,
            "ults_ready_def": hud.ults_ready_def,
            "event_type": hud.event_type,
            "event_label": hud.event_label,
            "top_driver": top_driver,
            "top_driver_feature": fname,
            "top_driver_shap": round(sval, 4),
            "shap_mode": "delta" if use_delta else "state",
            "source_mode": hud.source_mode,
        }
        return payload, atk_prob, shap_vec
