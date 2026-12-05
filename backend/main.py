"""FastAPI server for Valorant Eval Engine ("Chess.com Game Review for VALORANT").

Loads trained LightGBM + Isotonic calibrator + SHAP TreeExplainer artifacts from
MODEL_OUT_DIR, streams GRID match feeds on demand from STL_DATA_DIR, and serves
the interactive Game Review frontend from frontend/.
"""

from __future__ import annotations

from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.engine import EvalEngine
from src.config import PROJECT_ROOT, get_config
from src.hud_reader import (
    BroadcastEvalPredictor,
    BroadcastHudState,
    stream_grid_replay_async,
    stream_video_hud_async,
)

FRONTEND_DIR: Path = PROJECT_ROOT / "frontend"

_engine: EvalEngine | None = None
_broadcast_predictor: BroadcastEvalPredictor | None = None


def get_engine() -> EvalEngine:
    global _engine
    if _engine is None:
        _engine = EvalEngine(get_config())
    return _engine


def get_broadcast_predictor() -> BroadcastEvalPredictor:
    global _broadcast_predictor
    if _broadcast_predictor is None:
        _broadcast_predictor = BroadcastEvalPredictor(get_config())
    elif not _broadcast_predictor.is_ready:
        # Retry once in case Broadcast-Lite artifacts were trained after startup
        _broadcast_predictor = BroadcastEvalPredictor(get_config())
    return _broadcast_predictor


@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_engine()
    get_broadcast_predictor()
    yield


app = FastAPI(
    title="Valorant Eval Engine",
    description="Stockfish / Chess.com Game Review for VALORANT (Sky's The Limit Hackathon 2026)",
    version="1.1.0",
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
    bpred = get_broadcast_predictor()
    cfg = engine.config
    return {
        "status": "ok",
        "data_dir_exists": cfg.stl_data_dir.exists(),
        "model_dir": str(cfg.model_out_dir),
        "model_loaded": engine.is_ready,
        "model_error": engine.load_error,
        "broadcast_model_loaded": bpred.is_ready,
        "broadcast_model_error": bpred.load_error,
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


@app.get("/api/broadcast-info")
def broadcast_info() -> dict[str, Any]:
    bpred = get_broadcast_predictor()
    if not bpred.is_ready:
        return {
            "model_loaded": False,
            "error": bpred.load_error,
        }
    fc = bpred.feature_config
    return {
        "model_loaded": True,
        "model_type": fc.get("model_type", "broadcast_lite"),
        "split_summary": fc.get("split_summary"),
        "cv_oof_metrics": fc.get("cv_oof_metrics"),
        "test_metrics_calibrated": fc.get("test_metrics_calibrated"),
        "top_shap_features": fc.get("top_shap_features", [])[:8],
        "feature_columns": fc.get("feature_columns", []),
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


@app.websocket("/ws/live")
async def ws_live_eval(
    websocket: WebSocket,
    mode: Literal["grid", "video", "url"] = "grid",
    series_id: str = "2748746",
    game_id: str | None = None,
    round: int = 1,
    speed: float = 1.0,
    source: str | None = None,
    pov: Literal["attacker", "defender"] | None = None,
    left_side: Literal["auto", "attacker", "defender"] = "auto",
    fps: float = 2.0,
    use_ocr: bool = True,
    attacker_name: str = "Attackers",
    defender_name: str = "Defenders",
) -> None:
    """Stream real-time Broadcast-Lite Win Probability & ΔSHAP evaluations over WebSocket."""
    await websocket.accept()
    bpred = get_broadcast_predictor()

    if not bpred.is_ready:
        await websocket.send_json(
            {
                "type": "error",
                "detail": bpred.load_error
                or "Broadcast-Lite model not loaded. Run `uv run python -m src.train_broadcast --max-series 20`.",
            }
        )
        await websocket.close(code=1011)
        return

    if mode in ("video", "url") and not (source and source.strip()):
        await websocket.send_json(
            {
                "type": "error",
                "detail": f"Query parameter 'source' is required when mode='{mode}'.",
            }
        )
        await websocket.close(code=1008)
        return

    await websocket.send_json(
        {
            "type": "status",
            "status": "connected",
            "mode": mode,
            "series_id": series_id if mode == "grid" else None,
            "game_id": game_id if mode == "grid" else None,
            "speed": speed,
            "model_metrics": bpred.feature_config.get("test_metrics_calibrated"),
        }
    )

    prev_prob_atk: float | None = None
    prev_shap = None
    prev_hud: BroadcastHudState | None = None

    try:
        if mode == "grid":
            stream = stream_grid_replay_async(
                series_id=series_id,
                game_id=game_id,
                start_round=max(1, int(round)),
                speed=speed,
                config=bpred.config,
            )
        else:
            stream = stream_video_hud_async(
                source=source.strip() if source else "",
                is_url=(mode == "url"),
                sample_fps=max(0.5, min(5.0, float(fps))),
                speed=speed,
                left_side=left_side,
                attacker_name=attacker_name,
                defender_name=defender_name,
                use_ocr=use_ocr,
            )

        async for hud_state in stream:
            payload, atk_prob, shap_vec = bpred.predict_state(
                hud_state,
                prev_prob_atk=prev_prob_atk,
                prev_shap=prev_shap,
                prev_hud=prev_hud,
                pov_side=pov,
            )
            prev_prob_atk = atk_prob
            prev_shap = shap_vec
            prev_hud = hud_state
            await websocket.send_json(payload)

        await websocket.send_json({"type": "status", "status": "ended"})
    except WebSocketDisconnect:
        return
    except (FileNotFoundError, KeyError, RuntimeError, ValueError) as exc:
        with suppress(RuntimeError, WebSocketDisconnect):
            await websocket.send_json({"type": "error", "detail": str(exc)})
            await websocket.close(code=1011)


# Serve the interactive web UI from frontend/
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/", include_in_schema=False)
def serve_index() -> FileResponse:
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(index_path)


@app.get("/overlay", include_in_schema=False)
def serve_overlay() -> FileResponse:
    overlay_path = FRONTEND_DIR / "overlay.html"
    if not overlay_path.exists():
        raise HTTPException(status_code=404, detail="OBS overlay.html not found.")
    return FileResponse(overlay_path)
