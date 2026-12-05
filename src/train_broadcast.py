"""Train and export the HUD-only Broadcast-Lite LightGBM model for Live VCT Broadcast Mode.

Unlike the full 63-feature post-match model (which uses exact minimap coordinates,
weapon loadouts, and utility charges), the Broadcast-Lite model uses ONLY the 13
features visible on a live 16:9 VCT broadcast HUD:
  - alive_atk, alive_def, alive_diff
  - hp_atk, hp_def, ehp_atk, ehp_def, ehp_diff
  - spike_planted, time_remaining, score_diff
  - ults_ready_atk, ults_ready_def

Exports to MODEL_OUT_DIR:
  - lgbm_broadcast_lite.joblib
  - broadcast_calibrator.joblib
  - broadcast_shap_explainer.joblib
  - broadcast_feature_config.json

Usage:
  Local smoke test (20 series):
      uv run python -m src.train_broadcast --max-series 20

  Full corpus training (all valid series, e.g. on Colab):
      uv run python -m src.train_broadcast --max-series 0

  Or reuse an existing features parquet cache:
      uv run python -m src.train_broadcast --parquet cache/features_full.parquet
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
import shap
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

try:
    from sklearn.frozen import FrozenEstimator
except ImportError:  # sklearn < 1.6 fallback
    FrozenEstimator = None  # type: ignore[assignment,misc]

from src.config import AppConfig, get_config
from src.data_loader import get_valid_series_ids
from src.features import TARGET_COLUMN, build_dataset_for_series
from src.train import (
    _assert_disjoint_series,
    _compute_metrics,
    _make_base_lgbm,
    extract_positive_shap_values,
)

# Strictly HUD-visible features (no spatial coordinates, no map_name, no weapon/loadout details).
BROADCAST_FEATURE_COLUMNS: tuple[str, ...] = (
    "alive_atk",
    "alive_def",
    "alive_diff",
    "hp_atk",
    "hp_def",
    "ehp_atk",
    "ehp_def",
    "ehp_diff",
    "spike_planted",
    "time_remaining",
    "score_diff",
    "ults_ready_atk",
    "ults_ready_def",
)

BROADCAST_FEATURE_LABELS: dict[str, str] = {
    "alive_atk": "Attackers Alive",
    "alive_def": "Defenders Alive",
    "alive_diff": "Man Advantage",
    "hp_atk": "Attacker Total HP",
    "hp_def": "Defender Total HP",
    "ehp_atk": "Attacker Effective HP",
    "ehp_def": "Defender Effective HP",
    "ehp_diff": "Effective HP Advantage",
    "spike_planted": "Spike Planted",
    "time_remaining": "Round Clock Remaining",
    "score_diff": "Match Score Differential",
    "ults_ready_atk": "Attacker Ultimates Ready",
    "ults_ready_def": "Defender Ultimates Ready",
}


def prepare_broadcast_matrix(df: pl.DataFrame | pd.DataFrame) -> pd.DataFrame:
    """Build the ordered 13-feature float32 DataFrame for Broadcast-Lite LightGBM + SHAP."""
    if isinstance(df, pl.DataFrame):
        pdf = df.select(list(BROADCAST_FEATURE_COLUMNS)).to_pandas()
    else:
        pdf = df.copy()
        # Accept ult_ready_* aliases gracefully for external callers
        if "ults_ready_atk" not in pdf.columns and "ult_ready_atk" in pdf.columns:
            pdf["ults_ready_atk"] = pdf["ult_ready_atk"]
        if "ults_ready_def" not in pdf.columns and "ult_ready_def" in pdf.columns:
            pdf["ults_ready_def"] = pdf["ult_ready_def"]
        pdf = pdf[list(BROADCAST_FEATURE_COLUMNS)].copy()

    for col in BROADCAST_FEATURE_COLUMNS:
        pdf[col] = pd.to_numeric(pdf[col], errors="raise").astype(np.float32)
        if not np.isfinite(pdf[col].to_numpy()).all():
            raise ValueError(f"Non-finite values (NaN/Inf) found in broadcast feature '{col}'")
    return pdf


def train_and_export_broadcast(
    df: pl.DataFrame,
    *,
    config: AppConfig | None = None,
    test_size: float = 0.2,
    cal_size_of_dev: float = 0.25,
    n_cv_splits: int = 5,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train, calibrate, evaluate, and export the HUD-only Broadcast-Lite model bundle."""
    cfg = config or get_config()
    cfg.model_out_dir.mkdir(parents=True, exist_ok=True)

    df = df.filter(pl.col(TARGET_COLUMN).is_in([0, 1]))
    if len(df) == 0:
        raise ValueError("No labeled rows available for Broadcast-Lite training.")

    required_cols = [*BROADCAST_FEATURE_COLUMNS, TARGET_COLUMN, "series_id"]
    nulls = {c: int(df[c].null_count()) for c in required_cols if df[c].null_count() > 0}
    if nulls:
        raise ValueError(f"Null values detected in Broadcast-Lite dataset: {nulls}")

    X_all = prepare_broadcast_matrix(df)
    y_all = df[TARGET_COLUMN].to_numpy().astype(np.int32)
    groups_all = df["series_id"].to_numpy()

    n_unique_series = len(set(groups_all.tolist()))
    if n_unique_series < 5:
        raise ValueError(
            f"Need at least 5 distinct series_ids for leakage-free split; got {n_unique_series}."
        )

    # 1. Outer split: Dev vs Held-Out Test strictly grouped by series_id
    outer_splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    dev_idx, test_idx = next(outer_splitter.split(X_all, y_all, groups=groups_all))

    X_dev, y_dev, g_dev = X_all.iloc[dev_idx], y_all[dev_idx], groups_all[dev_idx]
    X_test, y_test, g_test = X_all.iloc[test_idx], y_all[test_idx], groups_all[test_idx]

    # 2. GroupKFold CV on Dev to select n_estimators & estimate OOF metrics
    actual_folds = min(n_cv_splits, len(set(g_dev.tolist())))
    gkf = GroupKFold(n_splits=actual_folds)
    oof_preds = np.zeros(len(y_dev), dtype=np.float64)
    best_iters: list[int] = []

    for fold_idx, (tr_i, va_i) in enumerate(gkf.split(X_dev, y_dev, groups=g_dev)):
        assert set(g_dev[tr_i].tolist()).isdisjoint(set(g_dev[va_i].tolist()))
        fold_model = _make_base_lgbm(
            n_estimators=600,
            learning_rate=0.04,
            num_leaves=31,
            min_child_samples=50,
            random_state=random_state + fold_idx,
        )
        fold_model.fit(
            X_dev.iloc[tr_i],
            y_dev[tr_i],
            eval_set=[(X_dev.iloc[va_i], y_dev[va_i])],
            callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
        )
        oof_preds[va_i] = fold_model.predict_proba(X_dev.iloc[va_i])[:, 1]
        best_iters.append(max(50, int(fold_model.best_iteration_ or 180)))

    cv_metrics = _compute_metrics(y_dev, oof_preds)
    chosen_n_estimators = round(float(np.median(best_iters)))

    # 3. Inner grouped split on Dev: Train-Fit vs Isotonic Calibration
    inner_splitter = GroupShuffleSplit(
        n_splits=1, test_size=cal_size_of_dev, random_state=random_state + 101
    )
    fit_rel_idx, cal_rel_idx = next(inner_splitter.split(X_dev, y_dev, groups=g_dev))

    X_fit, y_fit, g_fit = X_dev.iloc[fit_rel_idx], y_dev[fit_rel_idx], g_dev[fit_rel_idx]
    X_cal, y_cal, g_cal = X_dev.iloc[cal_rel_idx], y_dev[cal_rel_idx], g_dev[cal_rel_idx]

    _assert_disjoint_series(g_fit, g_cal, g_test)

    # 4. Fit final Broadcast-Lite LightGBM model
    lgbm_model = _make_base_lgbm(
        n_estimators=chosen_n_estimators,
        learning_rate=0.04,
        num_leaves=31,
        min_child_samples=50,
        random_state=random_state,
    )
    lgbm_model.fit(X_fit, y_fit)

    # 5. Fit Isotonic Regression Calibrator on held-out calibration split
    if FrozenEstimator is not None:
        calibrator = CalibratedClassifierCV(FrozenEstimator(lgbm_model), method="isotonic")
    else:
        calibrator = CalibratedClassifierCV(lgbm_model, method="isotonic", cv="prefit")
    calibrator.fit(X_cal, y_cal)

    # 6. Evaluate Raw vs Calibrated probabilities on unseen Held-Out Test series
    raw_test_probs = lgbm_model.predict_proba(X_test)[:, 1]
    cal_test_probs = calibrator.predict_proba(X_test)[:, 1]

    raw_test_metrics = _compute_metrics(y_test, raw_test_probs)
    cal_test_metrics = _compute_metrics(y_test, cal_test_probs)

    # 7. SHAP TreeExplainer for real-time top-driver explanations
    explainer = shap.TreeExplainer(lgbm_model)
    shap_sample_n = min(len(X_test), 2000)
    rng = np.random.default_rng(random_state)
    sample_positions = rng.choice(len(X_test), size=shap_sample_n, replace=False)
    shap_vals = extract_positive_shap_values(explainer.shap_values(X_test.iloc[sample_positions]))
    mean_abs_shap = np.abs(shap_vals).mean(axis=0)
    top_shap_features = [
        {"feature": BROADCAST_FEATURE_COLUMNS[i], "mean_abs_shap": float(mean_abs_shap[i])}
        for i in np.argsort(mean_abs_shap)[::-1]
    ]

    # 8. Export artifacts to MODEL_OUT_DIR
    model_path = cfg.model_out_dir / "lgbm_broadcast_lite.joblib"
    calibrator_path = cfg.model_out_dir / "broadcast_calibrator.joblib"
    explainer_path = cfg.model_out_dir / "broadcast_shap_explainer.joblib"
    feature_cfg_path = cfg.model_out_dir / "broadcast_feature_config.json"

    joblib.dump(lgbm_model, model_path)
    joblib.dump(calibrator, calibrator_path)
    joblib.dump(explainer, explainer_path)

    artifact_meta: dict[str, Any] = {
        "model_type": "broadcast_lite",
        "feature_columns": list(BROADCAST_FEATURE_COLUMNS),
        "target_column": TARGET_COLUMN,
        "chosen_n_estimators": chosen_n_estimators,
        "split_summary": {
            "total_rows": len(df),
            "total_series": n_unique_series,
            "train_fit_rows": len(X_fit),
            "train_fit_series": len(set(g_fit.tolist())),
            "cal_rows": len(X_cal),
            "cal_series": len(set(g_cal.tolist())),
            "test_rows": len(X_test),
            "test_series": len(set(g_test.tolist())),
        },
        "cv_oof_metrics": cv_metrics,
        "test_metrics_raw": raw_test_metrics,
        "test_metrics_calibrated": cal_test_metrics,
        "top_shap_features": top_shap_features,
        "artifacts": {
            "lgbm_broadcast_lite": str(model_path),
            "broadcast_calibrator": str(calibrator_path),
            "broadcast_shap_explainer": str(explainer_path),
            "broadcast_feature_config": str(feature_cfg_path),
        },
    }
    feature_cfg_path.write_text(json.dumps(artifact_meta, indent=2), encoding="utf-8")
    return artifact_meta


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train HUD-only Broadcast-Lite LightGBM + Isotonic calibrator."
    )
    parser.add_argument(
        "--parquet",
        type=str,
        default=None,
        help="Optional prebuilt features parquet path (skips live .zst streaming).",
    )
    parser.add_argument(
        "--max-series",
        type=int,
        default=0,
        help="Max valid VALORANT series to stream when --parquet is not given (0 = ALL valid series).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Parallel worker processes when streaming .zst files.",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--cal-size", type=float, default=0.25)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Override MODEL_OUT_DIR for saved Broadcast-Lite artifacts.",
    )
    args = parser.parse_args()

    cfg = get_config()
    if args.out_dir:
        cfg = AppConfig(stl_data_dir=cfg.stl_data_dir, model_out_dir=Path(args.out_dir).resolve())

    t0 = time.perf_counter()
    if args.parquet:
        print(f"Loading prebuilt feature parquet: {args.parquet}")
        df = pl.read_parquet(args.parquet)
    else:
        all_series = get_valid_series_ids(config=cfg)
        selected = all_series[: args.max_series] if args.max_series > 0 else all_series
        scope_label = f"{len(selected)}/{len(all_series)}" if args.max_series > 0 else f"ALL {len(selected)}"
        print(f"Streaming {scope_label} valid VALORANT series for Broadcast-Lite training...")
        df = build_dataset_for_series(
            selected,
            sample_interval_sec=1.0,
            join_ability_supplement=False,  # Broadcast-Lite doesn't use supplement features (faster!)
            config=cfg,
            workers=args.workers,
        )

    print(
        f"Dataset ready: {len(df):,} rows across {df['series_id'].n_unique()} series "
        f"({time.perf_counter() - t0:.1f}s)"
    )

    t1 = time.perf_counter()
    report = train_and_export_broadcast(
        df,
        config=cfg,
        test_size=args.test_size,
        cal_size_of_dev=args.cal_size,
        n_cv_splits=args.cv_folds,
        random_state=args.seed,
    )
    elapsed = time.perf_counter() - t1

    sp = report["split_summary"]
    cv = report["cv_oof_metrics"]
    raw_m = report["test_metrics_raw"]
    cal_m = report["test_metrics_calibrated"]

    print(f"\n=== Broadcast-Lite Model Training Complete ({elapsed:.1f}s) ===")
    print(f"Features ({len(BROADCAST_FEATURE_COLUMNS)}): {', '.join(BROADCAST_FEATURE_COLUMNS)}")
    print(
        f"Series Split (disjoint): train={sp['train_fit_series']} ({sp['train_fit_rows']:,} rows) | "
        f"cal={sp['cal_series']} ({sp['cal_rows']:,} rows) | "
        f"test={sp['test_series']} ({sp['test_rows']:,} rows)"
    )
    print(f"Chosen LightGBM trees (CV median): {report['chosen_n_estimators']}")
    print(
        f"Dev GroupKFold OOF      -> Log-Loss: {cv['log_loss']:.4f} | "
        f"Brier: {cv['brier_score']:.4f} | ROC-AUC: {cv['roc_auc']:.4f}"
    )
    print(
        f"Held-Out Test (Raw)     -> Log-Loss: {raw_m['log_loss']:.4f} | "
        f"Brier: {raw_m['brier_score']:.4f} | ROC-AUC: {raw_m['roc_auc']:.4f}"
    )
    print(
        f"Held-Out Test (Iso Cal) -> Log-Loss: {cal_m['log_loss']:.4f} | "
        f"Brier: {cal_m['brier_score']:.4f} | ROC-AUC: {cal_m['roc_auc']:.4f}"
    )

    print("\n=== Top Broadcast-Lite SHAP Features ===")
    for rank, item in enumerate(report["top_shap_features"][:10], start=1):
        print(f"  {rank:2d}. {item['feature']:20s} mean|SHAP| = {item['mean_abs_shap']:.4f}")

    print("\nSaved Broadcast-Lite artifacts:")
    for k, v in report["artifacts"].items():
        print(f"  - {k}: {v}")

    if args.max_series > 0:
        print(
            "\nFull-corpus training command (Colab / all valid series):\n"
            "  uv run python -m src.train_broadcast --max-series 0 --workers 4"
        )


if __name__ == "__main__":
    main()
