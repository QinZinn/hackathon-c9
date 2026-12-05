"""FastAPI server for Valorant Eval Engine ("Chess.com Game Review for VALORANT").

Loads trained LightGBM + Isotonic calibrator + SHAP TreeExplainer artifacts from
MODEL_OUT_DIR, streams GRID match feeds on demand from STL_DATA_DIR, and serves
the interactive Game Review frontend from frontend/.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.engine import EvalEngine
from src.config import PROJECT_ROOT, get_config

FRONTEND_DIR: Path = PROJECT_ROOT / "frontend"

_engine: EvalEngine | None = None


def get_engine() -> EvalEngine:
    global _engine
    if _engine is None:
        _engine = EvalEngine(get_config())
    return _engine


@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_engine()
    yield


app = FastAPI(
    title="Valorant Eval Engine",
    description="Stockfish / Chess.com Game Review for VALORANT (Sky's The Limit Hackathon 2026)",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, Any]:
    engine = get_engine()
    cfg = engine.config
    return {
        "status": "ok",
        "data_dir_exists": cfg.stl_data_dir.exists(),
        "model_dir": str(cfg.model_out_dir),
        "model_loaded": engine.is_ready,
        "model_error": engine.load_error,
    }


@app.get("/api/model-info")
def model_info() -> dict[str, Any]:
    engine = get_engine()
    if not engine.is_ready or engine.bundle is None:
        return {
            "model_loaded": False,
            "error": engine.load_error,
        }
    fc = engine.bundle.feature_config
    return {
        "model_loaded": True,
        "split_summary": fc.get("split_summary"),
        "cv_oof_metrics": fc.get("cv_oof_metrics"),
        "test_metrics_calibrated": fc.get("test_metrics_calibrated"),
        "top_shap_features": fc.get("top_shap_features", [])[:10],
        "n_features": len(fc.get("feature_columns", [])),
    }


@app.get("/api/matches")
def list_matches(
    team: str | None = Query(default=None, description="Case-insensitive team filter (e.g. Cloud9)"),
    map_name: str | None = Query(default=None, alias="map", description="Exact VALORANT map name"),
    event: str | None = Query(default=None, description="Case-insensitive tournament/event filter"),
    cloud9_only: bool = Query(default=False, description="Return only Cloud9 / Cloud9 GC matches"),
    limit: int = Query(default=250, ge=1, le=2000),
) -> dict[str, Any]:
    engine = get_engine()
    try:
        return engine.list_matches(
            team=team,
            map_name=map_name,
            event=event,
            cloud9_only=cloud9_only,
            limit=limit,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/match/{series_id}/game/{game_id}/rounds")
def get_game_rounds(
    series_id: str,
    game_id: str,
    pov_team_id: str | None = Query(
        default=None,
        description="Team ID to compute POV blunder/brilliant counts for (defaults to Cloud9 if present).",
    ),
) -> dict[str, Any]:
    engine = get_engine()
    if not engine.is_ready:
        raise HTTPException(status_code=503, detail=engine.load_error or "Model artifacts not loaded.")
    try:
        return engine.get_game_rounds_summary(series_id, game_id, pov_team_id=pov_team_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/match/{series_id}/game/{game_id}/round/{round_number}")
def get_round_review(
    series_id: str,
    game_id: str,
    round_number: int,
    pov: Literal["attacker", "defender"] | None = Query(
        default=None,
        description="Perspective side ('attacker' or 'defender'). Defaults to Cloud9's side when Cloud9 is playing.",
    ),
) -> dict[str, Any]:
    engine = get_engine()
    if not engine.is_ready:
        raise HTTPException(status_code=503, detail=engine.load_error or "Model artifacts not loaded.")
    try:
        return engine.get_round_review(series_id, game_id, round_number, pov=pov)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


# Serve the interactive web UI from frontend/
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/", include_in_schema=False)
def serve_index() -> FileResponse:
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(index_path)
