"""
Train and validate a production-aligned continuous-dBZ V2 model.

This script is intentionally narrow:
- target semantics match the current app/backend contract
- trains V2 on Q2 radar-backed data
- tunes the regression decision threshold for >= target_dbz on the tune split
- evaluates on both Q2 holdout and unseen July
- compares against the already-trained binary V1 results
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from severe_pipeline import (
    NWP_FEATURES,
    RANDOM_SEED,
    SURFACE_FEATURES,
    compute_hourly_metrics,
    ensure_dir,
    evaluate_event_metrics,
    join_nwp_features,
    precision_at_or_above_recall,
    save_json,
    split_time_blocks,
    threshold_search,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train production-aligned continuous-dBZ V2.")
    p.add_argument("--q2-prepared", type=Path, required=True)
    p.add_argument("--july-prepared", type=Path, required=True)
    p.add_argument("--nwp", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--target-col", type=str, default="radar_future_max_dbz_1to3h")
    p.add_argument("--target-dbz-threshold", type=float, default=45.0)
    p.add_argument("--recall-target", type=float, default=0.70)
    p.add_argument("--holdout-days", type=int, default=14)
    p.add_argument("--fit-fraction", type=float, default=0.70)
    p.add_argument("--cal-fraction", type=float, default=0.15)
    p.add_argument("--nwp-join-tolerance-hours", type=int, default=5)
    p.add_argument("--event-min-lead-hours", type=int, default=1)
    p.add_argument("--event-max-lead-hours", type=int, default=3)
    p.add_argument(
        "--v1-q2-results",
        type=Path,
        default=Path(
            "artifacts/severe_pipeline/"
            "run_any_storm_radar_gulfsouth_2024_q2_r75_w1_3_surface_nwp_v1/results_comparison.csv"
        ),
    )
    p.add_argument(
        "--v1-july-results",
        type=Path,
        default=Path(
            "artifacts/severe_pipeline/"
            "run_radar_out_of_time_july_2024_r75_w1_3/out_of_time_results.csv"
        ),
    )
    return p.parse_args()


def build_regressor() -> Pipeline:
    model = XGBRegressor(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        gamma=0.1,
        reg_alpha=0.1,
        reg_lambda=1.5,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        objective="reg:squarederror",
        eval_metric="rmse",
    )
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("regressor", model)])


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray, target_thr: float) -> Dict[str, float]:
    mask = y_true >= target_thr
    return {
        "mae_all": float(mean_absolute_error(y_true, y_pred)),
        "rmse_all": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2_all": float(r2_score(y_true, y_pred)),
        f"mae_ge{int(target_thr)}": float(mean_absolute_error(y_true[mask], y_pred[mask])) if np.any(mask) else np.nan,
        f"rmse_ge{int(target_thr)}": (
            float(np.sqrt(mean_squared_error(y_true[mask], y_pred[mask]))) if np.any(mask) else np.nan
        ),
        f"count_ge{int(target_thr)}": int(mask.sum()),
    }


def evaluate_predictions(
    df: pd.DataFrame,
    y_true_dbz: np.ndarray,
    pred_dbz: np.ndarray,
    decision_threshold: float,
    target_dbz_threshold: float,
    event_min_lead_h: int,
    event_max_lead_h: int,
) -> Dict[str, float]:
    y_true_bin = (y_true_dbz >= target_dbz_threshold).astype(np.int8)
    hourly = compute_hourly_metrics(y_true_bin, pred_dbz, threshold=decision_threshold)
    hourly.update(precision_at_or_above_recall(y_true_bin, pred_dbz, recall_target=0.70))

    pred_df = df[["station_id", "timestamp"]].copy()
    pred_df["y_true"] = y_true_bin
    pred_df["probability"] = pred_dbz
    event = evaluate_event_metrics(
        pred_df=pred_df,
        threshold=decision_threshold,
        tau_on=decision_threshold,
        tau_off=decision_threshold,
        alert_merge_gap_h=2,
        episode_merge_gap_h=2,
        event_min_lead_h=event_min_lead_h,
        event_max_lead_h=event_max_lead_h,
        min_consecutive_on=1,
        cooldown_hours=0,
        max_alert_duration_hours=0,
        reconfirm_within_hours=0,
    )
    return {**hourly, **event}


def load_joined(prepared_path: Path, nwp_path: Path, tolerance_h: int) -> pd.DataFrame:
    prepared = pd.read_parquet(prepared_path)
    prepared["timestamp"] = pd.to_datetime(prepared["timestamp"], utc=True)
    nwp_df = pd.read_parquet(nwp_path)
    nwp_df["timestamp"] = pd.to_datetime(nwp_df["timestamp"], utc=True)
    return join_nwp_features(prepared, nwp_df, tolerance_hours=tolerance_h)


def main() -> int:
    args = parse_args()
    ensure_dir(args.run_dir)

    q2 = load_joined(args.q2_prepared, args.nwp, int(args.nwp_join_tolerance_hours))
    july = load_joined(args.july_prepared, args.nwp, int(args.nwp_join_tolerance_hours))

    q2[args.target_col] = pd.to_numeric(q2[args.target_col], errors="coerce").clip(lower=0.0)
    july[args.target_col] = pd.to_numeric(july[args.target_col], errors="coerce").clip(lower=0.0)
    q2 = q2.dropna(subset=[args.target_col]).copy()
    july = july.dropna(subset=[args.target_col]).copy()

    used_nwp_features = [c for c in NWP_FEATURES if c in q2.columns and q2[c].notna().any()]
    feature_cols: Sequence[str] = SURFACE_FEATURES + used_nwp_features

    blocks = split_time_blocks(
        q2,
        holdout_days=int(args.holdout_days),
        fit_fraction=float(args.fit_fraction),
        cal_fraction=float(args.cal_fraction),
    )
    train_df = pd.concat([blocks["fit"], blocks["cal"]], ignore_index=True)
    tune_df = blocks["tune"].copy()
    test_df = blocks["test"].copy()

    X_train = train_df[list(feature_cols)].to_numpy(dtype=float)
    y_train = train_df[args.target_col].to_numpy(dtype=float)
    X_tune = tune_df[list(feature_cols)].to_numpy(dtype=float)
    y_tune = tune_df[args.target_col].to_numpy(dtype=float)
    X_test = test_df[list(feature_cols)].to_numpy(dtype=float)
    y_test = test_df[args.target_col].to_numpy(dtype=float)
    X_july = july[list(feature_cols)].to_numpy(dtype=float)
    y_july = july[args.target_col].to_numpy(dtype=float)

    model = build_regressor()
    model.fit(X_train, y_train)

    pred_tune = np.clip(model.predict(X_tune).astype(float), 0.0, 80.0)
    pred_test = np.clip(model.predict(X_test).astype(float), 0.0, 80.0)
    pred_july = np.clip(model.predict(X_july).astype(float), 0.0, 80.0)

    target_thr = float(args.target_dbz_threshold)
    y_tune_bin = (y_tune >= target_thr).astype(np.int8)
    decision_threshold, threshold_table = threshold_search(
        y_tune_bin,
        pred_tune,
        recall_target=float(args.recall_target),
        grid_size=500,
    )
    threshold_table.to_csv(args.run_dir / "threshold_search_table.csv", index=False)

    q2_eval = evaluate_predictions(
        test_df,
        y_test,
        pred_test,
        decision_threshold=decision_threshold,
        target_dbz_threshold=target_thr,
        event_min_lead_h=int(args.event_min_lead_hours),
        event_max_lead_h=int(args.event_max_lead_hours),
    )
    july_eval = evaluate_predictions(
        july,
        y_july,
        pred_july,
        decision_threshold=decision_threshold,
        target_dbz_threshold=target_thr,
        event_min_lead_h=int(args.event_min_lead_hours),
        event_max_lead_h=int(args.event_max_lead_hours),
    )

    reg_q2 = regression_metrics(y_test, pred_test, target_thr)
    reg_july = regression_metrics(y_july, pred_july, target_thr)

    test_export = test_df[["station_id", "timestamp"]].copy()
    test_export["y_true_dbz"] = y_test
    test_export["predicted_dbz"] = pred_test
    test_export.to_parquet(args.run_dir / "q2_test_predictions.parquet", index=False)

    july_export = july[["station_id", "timestamp"]].copy()
    july_export["y_true_dbz"] = y_july
    july_export["predicted_dbz"] = pred_july
    july_export.to_parquet(args.run_dir / "july_out_of_time_predictions.parquet", index=False)

    bundle = {
        "model": model,
        "feature_cols": list(feature_cols),
        "target_col": args.target_col,
        "target_transform": "clip_negative_dbz_to_zero",
        "decision_threshold": float(decision_threshold),
        "target_definition": {
            "radius_km": 75,
            "dbz_threshold": target_thr,
            "lead_min_h": int(args.event_min_lead_hours),
            "lead_max_h": int(args.event_max_lead_hours),
            "onset_only": False,
            "target_kind": "future_max_dbz_regression",
        },
        "alert_policy": {
            "tau_on": float(decision_threshold),
            "tau_off": float(decision_threshold),
            "alert_merge_gap_hours": 2,
            "episode_merge_gap_hours": 2,
            "min_consecutive_on": 1,
            "cooldown_hours": 0,
            "max_alert_duration_hours": 0,
            "reconfirm_within_hours": 0,
            "event_min_lead_hours": int(args.event_min_lead_hours),
            "event_max_lead_hours": int(args.event_max_lead_hours),
        },
        "test_start_utc": str(blocks["test_start"]),
    }
    joblib.dump(bundle, args.run_dir / "surface_plus_nwp_dbz_production_model.joblib")

    q2_payload = {
        "period": "Q2_holdout",
        "decision_threshold": float(decision_threshold),
        "target_dbz_threshold": target_thr,
        "regression_metrics": reg_q2,
        "classification_metrics": q2_eval,
    }
    july_payload = {
        "period": "July_out_of_time",
        "decision_threshold": float(decision_threshold),
        "target_dbz_threshold": target_thr,
        "regression_metrics": reg_july,
        "classification_metrics": july_eval,
    }
    save_json(args.run_dir / "q2_holdout_metrics.json", q2_payload)
    save_json(args.run_dir / "july_out_of_time_metrics.json", july_payload)

    summary_rows: List[Dict[str, float]] = [
        {
            "period": "Q2_holdout",
            "model_family": "v2_continuous_dbz_surface_plus_nwp_at45_tuned",
            "decision_threshold": float(decision_threshold),
            "pr_auc": float(q2_eval["pr_auc"]),
            "precision": float(q2_eval["precision_vs_reports"]),
            "recall": float(q2_eval["recall_pod"]),
            "warnings_per_day": float(q2_eval["warnings_per_day"]),
            "alert_hours_per_day": float(q2_eval["alert_hours_per_day"]),
            "mean_alert_duration_hours": float(q2_eval["mean_alert_duration_hours"]),
            "event_hit_rate": float(q2_eval["event_hit_rate"]),
        },
        {
            "period": "July_out_of_time",
            "model_family": "v2_continuous_dbz_surface_plus_nwp_at45_tuned",
            "decision_threshold": float(decision_threshold),
            "pr_auc": float(july_eval["pr_auc"]),
            "precision": float(july_eval["precision_vs_reports"]),
            "recall": float(july_eval["recall_pod"]),
            "warnings_per_day": float(july_eval["warnings_per_day"]),
            "alert_hours_per_day": float(july_eval["alert_hours_per_day"]),
            "mean_alert_duration_hours": float(july_eval["mean_alert_duration_hours"]),
            "event_hit_rate": float(july_eval["event_hit_rate"]),
        },
    ]

    if args.v1_q2_results.exists():
        v1_q2 = pd.read_csv(args.v1_q2_results)
        row = v1_q2[v1_q2["experiment"] == "surface_plus_nwp"].iloc[0]
        summary_rows.insert(
            0,
            {
                "period": "Q2_holdout",
                "model_family": "v1_binary_surface_plus_nwp",
                "decision_threshold": float(row["threshold"]),
                "pr_auc": float(row["pr_auc"]),
                "precision": float(row["precision_vs_reports"]),
                "recall": float(row["recall_pod"]),
                "warnings_per_day": float(row["warnings_per_day"]),
                "alert_hours_per_day": float(row["alert_hours_per_day"]),
                "mean_alert_duration_hours": float(row["mean_alert_duration_hours"]),
                "event_hit_rate": float(row["event_hit_rate"]),
            },
        )

    if args.v1_july_results.exists():
        v1_july = pd.read_csv(args.v1_july_results)
        row = v1_july[v1_july["model_variant"] == "v1_binary_radar_q2_model"].iloc[0]
        summary_rows.insert(
            2,
            {
                "period": "July_out_of_time",
                "model_family": "v1_binary_surface_plus_nwp",
                "decision_threshold": float(row["threshold_used"]),
                "pr_auc": float(row["pr_auc"]),
                "precision": float(row["precision_vs_reports"]),
                "recall": float(row["recall_pod"]),
                "warnings_per_day": float(row["warnings_per_day"]),
                "alert_hours_per_day": float(row["alert_hours_per_day"]),
                "mean_alert_duration_hours": float(row["mean_alert_duration_hours"]),
                "event_hit_rate": float(row["event_hit_rate"]),
            },
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(args.run_dir / "comparison_summary.csv", index=False)

    run_summary = {
        "q2_prepared": str(args.q2_prepared),
        "july_prepared": str(args.july_prepared),
        "nwp": str(args.nwp),
        "target_col": args.target_col,
        "target_dbz_threshold": target_thr,
        "decision_threshold": float(decision_threshold),
        "used_nwp_features": list(used_nwp_features),
        "feature_count": len(feature_cols),
        "run_dir": str(args.run_dir),
    }
    save_json(args.run_dir / "run_summary.json", run_summary)
    print(summary_df.to_string(index=False))
    print(json.dumps(run_summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
