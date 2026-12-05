"""Path and environment configuration for Valorant Eval Engine.

Strictly references external GRID hackathon data via STL_DATA_DIR
(default: ../stl-hackathon-2026-grid-starter). Never copies or commits data.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_STL_DATA_DIR = PROJECT_ROOT.parent / "stl-hackathon-2026-grid-starter"
DEFAULT_MODEL_OUT_DIR = PROJECT_ROOT / "models"


@dataclass(frozen=True)
class AppConfig:
    """Resolved filesystem paths driven by environment variables."""

    stl_data_dir: Path
    model_out_dir: Path

    @property
    def meta_dir(self) -> Path:
        return self.stl_data_dir / "meta"

    @property
    def val_dir(self) -> Path:
        return self.stl_data_dir / "val"

    @property
    def val_supplements_dir(self) -> Path:
        return self.stl_data_dir / "val-ability-supplements"

    @property
    def games_csv(self) -> Path:
        return self.meta_dir / "games.csv"

    @property
    def rosters_csv(self) -> Path:
        return self.meta_dir / "rosters.csv"

    @property
    def teams_csv(self) -> Path:
        return self.meta_dir / "teams.csv"

    @property
    def players_csv(self) -> Path:
        return self.meta_dir / "players.csv"

    @property
    def characters_csv(self) -> Path:
        return self.meta_dir / "characters.csv"

    @property
    def tournaments_csv(self) -> Path:
        return self.meta_dir / "tournaments.csv"

    @property
    def val_series_csv(self) -> Path:
        return self.val_dir / "series.csv"

    def feed_path(self, series_id: str) -> Path:
        return self.val_dir / f"events_{series_id}_grid.jsonl.zst"

    def supplement_path(self, series_id: str) -> Path:
        return self.val_supplements_dir / f"{series_id}.jsonl.zst"

    def validate_data_dir(self) -> None:
        if not self.stl_data_dir.exists():
            raise FileNotFoundError(
                f"STL_DATA_DIR does not exist: {self.stl_data_dir}. "
                "Set STL_DATA_DIR to the local clone of stl-hackathon-2026-grid-starter."
            )
        if not self.games_csv.exists():
            raise FileNotFoundError(f"Expected meta/games.csv at {self.games_csv}")


def get_config(
    stl_data_dir: str | Path | None = None,
    model_out_dir: str | Path | None = None,
) -> AppConfig:
    """Build AppConfig from explicit overrides, env vars, or defaults."""
    raw_data = stl_data_dir or os.environ.get("STL_DATA_DIR")
    resolved_data = (
        Path(raw_data).expanduser().resolve() if raw_data else DEFAULT_STL_DATA_DIR.resolve()
    )

    raw_model = model_out_dir or os.environ.get("MODEL_OUT_DIR")
    resolved_model = (
        Path(raw_model).expanduser().resolve() if raw_model else DEFAULT_MODEL_OUT_DIR.resolve()
    )

    return AppConfig(stl_data_dir=resolved_data, model_out_dir=resolved_model)
