"""Training and calibration pipeline for the VALORANT Win Probability model.

Trains a LightGBM binary classifier (predicting P(attacker_won)) using
series-level GroupKFold cross-validation, applies probability calibration
(Isotonic / Platt), evaluates Log-Loss and Brier Score, exports a SHAP
explainer, and saves model artifacts to MODEL_OUT_DIR.
"""

from __future__ import annotations

from pathlib import Path

from src.config import AppConfig, get_config


def train_and_export(config: AppConfig | None = None) -> Path:
    """Train, calibrate, evaluate, and persist the LightGBM + SHAP model bundle."""
    cfg = config or get_config()
    cfg.model_out_dir.mkdir(parents=True, exist_ok=True)
    raise NotImplementedError("Training pipeline will be implemented after feature engineering.")
