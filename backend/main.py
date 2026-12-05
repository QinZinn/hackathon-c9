"""FastAPI server for Valorant Eval Engine.

Serves round timelines, per-second Attacker Win Probability (Eval Bar),
auto-flagged Blunder/Brilliant moments (delta_p), and SHAP attributions.
"""

from __future__ import annotations

from fastapi import FastAPI

from src.config import get_config

app = FastAPI(
    title="Valorant Eval Engine",
    description="Stockfish / Chess.com Game Review for VALORANT (Sky's The Limit Hackathon 2026)",
    version="0.1.0",
)


@app.get("/health")
def health() -> dict[str, object]:
    cfg = get_config()
    return {
        "status": "ok",
        "data_dir_exists": cfg.stl_data_dir.exists(),
        "model_dir": str(cfg.model_out_dir),
    }
