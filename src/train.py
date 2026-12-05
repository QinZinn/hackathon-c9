"""Training, Isotonic calibration, evaluation, and SHAP export for VALORANT Eval Engine.

Trains a LightGBM binary classifier predicting P(attacker_won) with strict
series-level GroupShuffleSplit / GroupKFold separation (zero data leakage),
calibrates probabilities via Isotonic Regression (CalibratedClassifierCV),
evaluates Log-Loss / Brier Score / ROC-AUC on held-out series, exports artifacts
to MODEL_OUT_DIR, and verifies SHAP TreeExplainer attributions on a sample round.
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
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

try:
    from sklearn.frozen import FrozenEstimator
except ImportError:  # sklearn < 1.6 fallback
    FrozenEstimator = None  # type: ignore[assignment,misc]

from src.config import AppConfig, get_config
from src.data_loader import get_valid_series_ids
from src.features import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    META_COLUMNS,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    build_dataset_for_series,
)

# Canonical VALORANT map pool (+ "unknown" fallback for unseen future maps).
KNOWN_MAPS: tuple[str, ...] = (
    "abyss",
    "ascent",
    "bind",
    "breeze",
    "corrode",
    "fracture",
    "haven",
    "icebox",
    "lotus",
    "pearl",
    "split",
    "sunset",
    "unknown",
)


def prepare_model_matrix(
    df: pl.DataFrame | pd.DataFrame,
    map_categories: list[str] | tuple[str, ...] = KNOWN_MAPS,
) -> pd.DataFrame:
    """Build the ordered pandas DataFrame for LightGBM and SHAP with strict zero-NaN checks."""
    if isinstance(df, pl.DataFrame):
        pdf = df.select(list(FEATURE_COLUMNS)).to_pandas()
    else:
        pdf = df[list(FEATURE_COLUMNS)].copy()

    cat_list = list(map_categories)
    if "unknown" not in cat_list:
        cat_list.append("unknown")

    raw_maps = pdf["map_name"].astype(str).str.lower()
    mapped = raw_maps.where(raw_maps.isin(cat_list), other="unknown")
    pdf["map_name"] = pd.Categorical(mapped, categories=cat_list)

    for col in NUMERIC_FEATURES:
        pdf[col] = pd.to_numeric(pdf[col], errors="raise").astype(np.float32)
        if not np.isfinite(pdf[col].to_numpy()).all():
            raise ValueError(f"Non-finite values (NaN/Inf) found in feature column '{col}'")

    if pdf["map_name"].isna().any():
        raise ValueError("NaN values found in categorical feature 'map_name'")

    return pdf


def extract_positive_shap_values(raw_shap: Any) -> np.ndarray:
    """Normalize SHAP output across versions to a 2D float array of shape (n_samples, n_features)."""
    if isinstance(raw_shap, list):
        arr = np.asarray(raw_shap[-1], dtype=np.float64)
    else:
        arr = np.asarray(raw_shap, dtype=np.float64)
        if arr.ndim == 3:
            arr = arr[:, :, -1]
    return arr


def _make_base_lgbm(
    *,
    n_estimators: int = 500,
    learning_rate: float = 0.04,
    num_leaves: int = 31,
    min_child_samples: int = 40,
    random_state: int = 42,
) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        objective="binary",
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        num_leaves=num_leaves,
        min_child_samples=min_child_samples,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=2.0,
        random_state=random_state,
        n_jobs=-1,
        verbose=-1,
    )


def _compute_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    clipped = np.clip(probs, 1e-6, 1.0 - 1e-6)
    return {
        "log_loss": float(log_loss(y_true, clipped, labels=[0, 1])),
        "brier_score": float(brier_score_loss(y_true, clipped)),
        "roc_auc": float(roc_auc_score(y_true, clipped)),
    }


def _assert_disjoint_series(
    train_groups: np.ndarray,
    cal_groups: np.ndarray,
    test_groups: np.ndarray,
) -> None:
    s_train = set(train_groups.tolist())
    s_cal = set(cal_groups.tolist())
    s_test = set(test_groups.tolist())
    if s_train & s_cal:
        raise AssertionError(f"Leakage between train and cal series: {s_train & s_cal}")
    if s_train & s_test:
        raise AssertionError(f"Leakage between train and test series: {s_train & s_test}")
    if s_cal & s_test:
        raise AssertionError(f"Leakage between cal and test series: {s_cal & s_test}")


def train_and_export(
    df: pl.DataFrame,
    *,
    config: AppConfig | None = None,
    test_size: float = 0.2,
    cal_size_of_dev: float = 0.25,
    n_cv_splits: int = 5,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train, GroupKFold-validate, Isotonic-calibrate, SHAP-verify, and save model bundle."""
    cfg = config or get_config()
    cfg.model_out_dir.mkdir(parents=True, exist_ok=True)

    # Filter to labeled rows only
    df = df.filter(pl.col(TARGET_COLUMN).is_in([0, 1]))
    if len(df) == 0:
        raise ValueError("No labeled rows available for training.")

    # Verify zero nulls across features + target + series_id
    required_cols = [*FEATURE_COLUMNS, TARGET_COLUMN, "series_id"]
    nulls = {c: int(df[c].null_count()) for c in required_cols if df[c].null_count() > 0}
    if nulls:
        raise ValueError(f"Null values detected in dataset: {nulls}")

    # Verify no metadata/target accidentally leaked into FEATURE_COLUMNS
    overlap = set(FEATURE_COLUMNS) & (set(META_COLUMNS) | {TARGET_COLUMN})
    if overlap:
        raise AssertionError(f"Metadata/target column(s) leaked into FEATURE_COLUMNS: {overlap}")

    observed_maps = sorted(set(KNOWN_MAPS) | set(df["map_name"].str.to_lowercase().unique().to_list()))
    X_all = prepare_model_matrix(df, map_categories=observed_maps)
    y_all = df[TARGET_COLUMN].to_numpy().astype(np.int32)
    groups_all = df["series_id"].to_numpy()

    n_unique_series = len(set(groups_all.tolist()))
    if n_unique_series < 5:
        raise ValueError(
            f"Need at least 5 distinct series_ids for leakage-free train/cal/test split; got {n_unique_series}."
        )

    # 1. Outer split: Dev vs Held-Out Test strictly grouped by series_id
    outer_splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    dev_idx, test_idx = next(outer_splitter.split(X_all, y_all, groups=groups_all))

    X_dev, y_dev, g_dev = X_all.iloc[dev_idx], y_all[dev_idx], groups_all[dev_idx]
    X_test, y_test, g_test = X_all.iloc[test_idx], y_all[test_idx], groups_all[test_idx]

    # 2. GroupKFold CV on Dev to estimate out-of-fold performance and best_iteration
    actual_folds = min(n_cv_splits, len(set(g_dev.tolist())))
    gkf = GroupKFold(n_splits=actual_folds)
    oof_preds = np.zeros(len(y_dev), dtype=np.float64)
    best_iters: list[int] = []

    for fold_idx, (tr_i, va_i) in enumerate(gkf.split(X_dev, y_dev, groups=g_dev)):
        tr_series = set(g_dev[tr_i].tolist())
        va_series = set(g_dev[va_i].tolist())
        assert tr_series.isdisjoint(va_series), f"Fold {fold_idx} series leakage!"

        fold_model = _make_base_lgbm(n_estimators=800, random_state=random_state + fold_idx)
        fold_model.fit(
            X_dev.iloc[tr_i],
            y_dev[tr_i],
            eval_set=[(X_dev.iloc[va_i], y_dev[va_i])],
            callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
        )
        oof_preds[va_i] = fold_model.predict_proba(X_dev.iloc[va_i])[:, 1]
        best_iters.append(max(50, int(fold_model.best_iteration_ or 200)))

    cv_metrics = _compute_metrics(y_dev, oof_preds)
    chosen_n_estimators = round(float(np.median(best_iters)))

    # 3. Inner grouped split on Dev: Train-Fit vs Calibration (strictly disjoint series)
    inner_splitter = GroupShuffleSplit(
        n_splits=1, test_size=cal_size_of_dev, random_state=random_state + 101
    )
    fit_rel_idx, cal_rel_idx = next(inner_splitter.split(X_dev, y_dev, groups=g_dev))

    X_fit, y_fit, g_fit = X_dev.iloc[fit_rel_idx], y_dev[fit_rel_idx], g_dev[fit_rel_idx]
    X_cal, y_cal, g_cal = X_dev.iloc[cal_rel_idx], y_dev[cal_rel_idx], g_dev[cal_rel_idx]

    _assert_disjoint_series(g_fit, g_cal, g_test)

    # 4. Fit final LightGBM on Train-Fit using CV-selected n_estimators (cal stays 100% untouched)
    lgbm_model = _make_base_lgbm(n_estimators=chosen_n_estimators, random_state=random_state)
    lgbm_model.fit(X_fit, y_fit)

    # 5. Fit Isotonic Regression Calibrator on held-out calibration split
    if FrozenEstimator is not None:
        calibrator = CalibratedClassifierCV(FrozenEstimator(lgbm_model), method="isotonic")
    else:
        calibrator = CalibratedClassifierCV(lgbm_model, method="isotonic", cv="prefit")
    calibrator.fit(X_cal, y_cal)

    # 6. Evaluate Raw vs Calibrated probabilities on completely unseen Held-Out Test set
    raw_test_probs = lgbm_model.predict_proba(X_test)[:, 1]
    cal_test_probs = calibrator.predict_proba(X_test)[:, 1]

    raw_test_metrics = _compute_metrics(y_test, raw_test_probs)
    cal_test_metrics = _compute_metrics(y_test, cal_test_probs)

    # 7. SHAP TreeExplainer verification (global test importance + 1 sample held-out round)
    explainer = shap.TreeExplainer(lgbm_model)
    shap_sample_n = min(len(X_test), 2000)
    rng = np.random.default_rng(random_state)
    sample_positions = rng.choice(len(X_test), size=shap_sample_n, replace=False)
    shap_vals_global = extract_positive_shap_values(
        explainer.shap_values(X_test.iloc[sample_positions])
    )
    mean_abs_shap = np.abs(shap_vals_global).mean(axis=0)
    top_shap_features = [
        {"feature": FEATURE_COLUMNS[i], "mean_abs_shap": float(mean_abs_shap[i])}
        for i in np.argsort(mean_abs_shap)[::-1][:15]
    ]

    # Pick 1 interesting held-out test round (with kills + plant if possible) for SHAP smoke test
    test_meta = df[test_idx.tolist()]
    round_counts = (
        test_meta.group_by(["series_id", "game_id", "session", "round_number"])
        .agg(
            pl.len().alias("n_rows"),
            pl.col("spike_planted").max().alias("had_plant"),
        )
        .sort(["had_plant", "n_rows"], descending=[True, True])
    )
    sample_key = round_counts.row(0, named=True)
    sample_round_mask = (
        (test_meta["series_id"] == sample_key["series_id"])
        & (test_meta["game_id"] == sample_key["game_id"])
        & (test_meta["session"] == sample_key["session"])
        & (test_meta["round_number"] == sample_key["round_number"])
    )
    sample_round_df = test_meta.filter(sample_round_mask).sort("sequence_number")
    X_sample_round = prepare_model_matrix(sample_round_df, map_categories=observed_maps)
    sample_round_probs = calibrator.predict_proba(X_sample_round)[:, 1]
    sample_round_shap = extract_positive_shap_values(explainer.shap_values(X_sample_round))

    sample_round_trace: list[dict[str, Any]] = []
    for i in range(len(sample_round_df)):
        row_meta = sample_round_df.row(i, named=True)
        sv = sample_round_shap[i]
        top3_idx = np.argsort(np.abs(sv))[::-1][:3]
        delta_p = (
            float(sample_round_probs[i] - sample_round_probs[i - 1]) if i > 0 else 0.0
        )
        sample_round_trace.append(
            {
                "timestamp_sec": round(float(row_meta["timestamp_sec"]), 2),
                "event_type": row_meta["event_type"],
                "alive": f"{row_meta['alive_atk']}v{row_meta['alive_def']}",
                "spike_planted": bool(row_meta["spike_planted"]),
                "win_prob_atk": round(float(sample_round_probs[i]), 4),
                "delta_p": round(delta_p, 4),
                "top_shap": [
                    {
                        "feature": FEATURE_COLUMNS[j],
                        "value": float(X_sample_round.iloc[i, j])
                        if FEATURE_COLUMNS[j] != "map_name"
                        else str(X_sample_round.iloc[i, j]),
                        "shap": round(float(sv[j]), 4),
                    }
                    for j in top3_idx
                ],
            }
        )

    # 8. Save artifacts to MODEL_OUT_DIR
    model_path = cfg.model_out_dir / "lgbm_model.joblib"
    calibrator_path = cfg.model_out_dir / "calibrator.joblib"
    explainer_path = cfg.model_out_dir / "shap_explainer.joblib"
    feature_cfg_path = cfg.model_out_dir / "feature_config.json"

    joblib.dump(lgbm_model, model_path)
    joblib.dump(calibrator, calibrator_path)
    joblib.dump(explainer, explainer_path)

    artifact_meta: dict[str, Any] = {
        "feature_columns": list(FEATURE_COLUMNS),
        "categorical_features": list(CATEGORICAL_FEATURES),
        "numeric_features": list(NUMERIC_FEATURES),
        "map_categories": observed_maps,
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
        "sample_round_shap_test": {
            "series_id": sample_key["series_id"],
            "game_id": sample_key["game_id"],
            "round_number": int(sample_key["round_number"]),
            "map_name": str(sample_round_df["map_name"][0]),
            "attacker_won": bool(sample_round_df[TARGET_COLUMN][0]),
            "n_steps": len(sample_round_trace),
            "biggest_swing_steps": sorted(
                sample_round_trace, key=lambda x: abs(x["delta_p"]), reverse=True
            )[:5],
        },
        "artifacts": {
            "lgbm_model": str(model_path),
            "calibrator": str(calibrator_path),
            "shap_explainer": str(explainer_path),
            "feature_config": str(feature_cfg_path),
        },
    }

    with open(feature_cfg_path, "w", encoding="utf-8") as fh:
        json.dump(artifact_meta, fh, indent=2)

    return artifact_meta


def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="Train calibrated LightGBM VALORANT win-probability model with SHAP export."
    )
    parser.add_argument(
        "--features",
        type=Path,
        default=None,
        help="Path to cached .parquet feature table (e.g. cache/features_sample.parquet).",
    )
    parser.add_argument(
        "--max-series",
        type=int,
        default=None,
        help="Limit number of valid series when streaming directly; 0 or omitted = ALL valid series.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Worker processes when streaming directly (default: 4).",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help="Override MODEL_OUT_DIR for saving trained artifacts.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for GroupShuffleSplit and LightGBM (default: 42).",
    )
    args = parser.parse_args()

    cfg = get_config(model_out_dir=args.model_dir)
    t0 = time.perf_counter()

    if args.features is not None:
        print(f"Loading cached features from {args.features}...")
        df = pl.read_parquet(args.features)
    else:
        cfg.validate_data_dir()
        series_ids = get_valid_series_ids(finished_only=True, config=cfg)
        if args.max_series is not None and args.max_series > 0:
            series_ids = series_ids[: args.max_series]
        print(f"Streaming features directly for {len(series_ids)} valid series...")
        df = build_dataset_for_series(series_ids, workers=args.workers, config=cfg)

    report = train_and_export(df, config=cfg, random_state=args.seed)
    elapsed = time.perf_counter() - t0

    s = report["split_summary"]
    cv = report["cv_oof_metrics"]
    raw = report["test_metrics_raw"]
    cal = report["test_metrics_calibrated"]

    print(f"\n=== Training Complete in {elapsed:.2f}s (n_estimators={report['chosen_n_estimators']}) ===")
    print(
        f"Splits (series-disjoint): "
        f"train={s['train_fit_rows']:,} ({s['train_fit_series']} series) | "
        f"cal={s['cal_rows']:,} ({s['cal_series']} series) | "
        f"test={s['test_rows']:,} ({s['test_series']} series)"
    )
    print(
        f"Dev GroupKFold OOF      : "
        f"Log-Loss={cv['log_loss']:.4f} | Brier={cv['brier_score']:.4f} | ROC-AUC={cv['roc_auc']:.4f}"
    )
    print(
        f"Test (Raw LightGBM)     : "
        f"Log-Loss={raw['log_loss']:.4f} | Brier={raw['brier_score']:.4f} | ROC-AUC={raw['roc_auc']:.4f}"
    )
    print(
        f"Test (Isotonic Calib.)  : "
        f"Log-Loss={cal['log_loss']:.4f} | Brier={cal['brier_score']:.4f} | ROC-AUC={cal['roc_auc']:.4f}"
    )

    print("\n=== Top 10 Global SHAP Features (Mean |SHAP| on Held-Out Test) ===")
    for rank, item in enumerate(report["top_shap_features"][:10], start=1):
        print(f"  {rank:2d}. {item['feature']:28s} {item['mean_abs_shap']:.4f}")

    sr = report["sample_round_shap_test"]
    print(
        f"\n=== Sample Held-Out Round SHAP Test: series={sr['series_id']} "
        f"map={sr['map_name']} R{sr['round_number']} (attacker_won={sr['attacker_won']}, {sr['n_steps']} steps) ==="
    )
    for step in sr["biggest_swing_steps"]:
        drivers = ", ".join(
            f"{d['feature']}={d['value']} ({d['shap']:+.3f})" for d in step["top_shap"]
        )
        print(
            f"  t={step['timestamp_sec']:5.1f}s {step['event_type']:32s} "
            f"{step['alive']} plant={int(step['spike_planted'])} "
            f"P(ATK)={step['win_prob_atk']:.3f} (dP={step['delta_p']:+.3f}) | {drivers}"
        )

    print(f"\nArtifacts saved to: {cfg.model_out_dir}")


if __name__ == "__main__":
    _cli()
