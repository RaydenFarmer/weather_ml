from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd

from severe_pipeline import NWP_FEATURES, SURFACE_FEATURES, ensure_dir, join_nwp_features, save_json, split_time_blocks
from test_close_on_arrival_strategy import evaluate_against_observed_episodes


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Tune alert policy on top of production-aligned V2.")
    p.add_argument("--q2-prepared", type=Path, required=True)
    p.add_argument("--july-prepared", type=Path, required=True)
    p.add_argument("--nwp", type=Path, required=True)
    p.add_argument("--model-bundle", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--holdout-days", type=int, default=14)
    p.add_argument("--fit-fraction", type=float, default=0.70)
    p.add_argument("--cal-fraction", type=float, default=0.15)
    p.add_argument("--nwp-join-tolerance-hours", type=int, default=5)
    return p.parse_args()


def load_joined(prepared_path: Path, nwp_path: Path, tolerance_h: int) -> pd.DataFrame:
    prepared = pd.read_parquet(prepared_path)
    prepared["timestamp"] = pd.to_datetime(prepared["timestamp"], utc=True)
    nwp_df = pd.read_parquet(nwp_path)
    nwp_df["timestamp"] = pd.to_datetime(nwp_df["timestamp"], utc=True)
    return join_nwp_features(prepared, nwp_df, tolerance_hours=tolerance_h)


def add_predictions(df: pd.DataFrame, bundle: Dict) -> pd.DataFrame:
    out = df.copy().sort_values(["station_id", "timestamp"]).reset_index(drop=True)
    feature_cols = list(bundle["feature_cols"])
    missing = [c for c in feature_cols if c not in out.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")
    X = out[feature_cols].to_numpy(dtype=float)
    out["probability"] = np.clip(bundle["model"].predict(X).astype(float), 0.0, 80.0)
    radius_km = int(bundle["target_definition"]["radius_km"])
    dbz_threshold = float(bundle["target_definition"]["dbz_threshold"])
    observed_col = f"mrms_max_dbz_{radius_km}km"
    out["observed_now"] = pd.to_numeric(out[observed_col], errors="coerce") >= dbz_threshold
    out["y_true"] = (pd.to_numeric(out[bundle["target_col"]], errors="coerce").clip(lower=0.0) >= dbz_threshold).astype(
        np.int8
    )
    return out


def evaluate_policy_frame(
    pred_df: pd.DataFrame,
    tau_on: float,
    tau_off_ratio: float,
    min_consecutive_on: int,
    cooldown_hours: int,
    max_alert_duration_hours: int,
    reconfirm_within_hours: int,
    close_on_arrival: bool,
    quiet_rearm_hours: int,
    event_min_lead_h: int,
    event_max_lead_h: int,
) -> Dict[str, float]:
    tau_off = float(tau_on) * float(tau_off_ratio)
    metrics = evaluate_against_observed_episodes(
        pred_df=pred_df,
        observed_col="observed_now",
        tau_on=float(tau_on),
        tau_off=float(tau_off),
        min_consecutive_on=int(min_consecutive_on),
        cooldown_hours=int(cooldown_hours),
        max_alert_duration_hours=int(max_alert_duration_hours),
        reconfirm_within_hours=int(reconfirm_within_hours),
        event_min_lead_h=int(event_min_lead_h),
        event_max_lead_h=int(event_max_lead_h),
        alert_merge_gap_h=0,
        episode_merge_gap_h=0,
        close_on_arrival=bool(close_on_arrival),
        quiet_rearm_hours=int(quiet_rearm_hours),
    )
    metrics.update(
        {
            "tau_on": float(tau_on),
            "tau_off_ratio": float(tau_off_ratio),
            "tau_off": float(tau_off),
            "min_consecutive_on": int(min_consecutive_on),
            "cooldown_hours": int(cooldown_hours),
            "max_alert_duration_hours": int(max_alert_duration_hours),
            "reconfirm_within_hours": int(reconfirm_within_hours),
            "close_on_arrival": bool(close_on_arrival),
            "quiet_rearm_hours": int(quiet_rearm_hours),
        }
    )
    return metrics


def choose_best(candidates: pd.DataFrame, baseline_tune: Dict[str, float]) -> tuple[pd.Series, float]:
    floors = []
    for floor in [
        float(baseline_tune["event_hit_rate"]),
        max(0.0, float(baseline_tune["event_hit_rate"]) - 0.03),
        max(0.0, float(baseline_tune["event_hit_rate"]) - 0.06),
        0.70,
        0.0,
    ]:
        if floor not in floors:
            floors.append(floor)

    sort_cols = [
        "alert_hours_per_day",
        "false_alert_hours_per_day",
        "mean_alert_duration_hours",
        "false_alerts_per_day",
        "alert_windows_per_day",
        "event_hit_rate",
        "mean_lead_time_hours",
    ]
    ascending = [True, True, True, True, True, False, False]

    work = candidates.copy()
    for floor in floors:
        pool = work[work["event_hit_rate"] >= float(floor)].copy()
        if pool.empty:
            continue
        # Prefer actually improving the sticky metrics.
        lower_hours = pool[pool["alert_hours_per_day"] <= float(baseline_tune["alert_hours_per_day"]) + 1e-9]
        if not lower_hours.empty:
            pool = lower_hours
        lower_false_hours = pool[
            pool["false_alert_hours_per_day"] <= float(baseline_tune["false_alert_hours_per_day"]) + 1e-9
        ]
        if not lower_false_hours.empty:
            pool = lower_false_hours
        shorter = pool[pool["mean_alert_duration_hours"] <= float(baseline_tune["mean_alert_duration_hours"]) + 1e-9]
        if not shorter.empty:
            pool = shorter
        best = pool.sort_values(sort_cols, ascending=ascending).reset_index(drop=True).iloc[0].copy()
        return best, float(floor)

    best = work.sort_values(sort_cols, ascending=ascending).reset_index(drop=True).iloc[0].copy()
    return best, float("nan")


def main() -> int:
    args = parse_args()
    ensure_dir(args.run_dir)

    bundle = joblib.load(args.model_bundle)
    q2 = load_joined(args.q2_prepared, args.nwp, int(args.nwp_join_tolerance_hours))
    july = load_joined(args.july_prepared, args.nwp, int(args.nwp_join_tolerance_hours))

    # Ensure only usable NWP columns are present as in training.
    for col in NWP_FEATURES:
        if col in q2.columns and not q2[col].notna().any():
            q2 = q2.drop(columns=[col])
        if col in july.columns and not july[col].notna().any():
            july = july.drop(columns=[col])

    blocks = split_time_blocks(
        q2,
        holdout_days=int(args.holdout_days),
        fit_fraction=float(args.fit_fraction),
        cal_fraction=float(args.cal_fraction),
    )
    tune_pred = add_predictions(blocks["tune"], bundle)
    test_pred = add_predictions(blocks["test"], bundle)
    july_pred = add_predictions(july, bundle)

    base_tau = float(bundle["decision_threshold"])
    event_min = int(bundle["target_definition"]["lead_min_h"])
    event_max = int(bundle["target_definition"]["lead_max_h"])

    baseline_policy = {
        "tau_on": base_tau,
        "tau_off_ratio": 1.0,
        "min_consecutive_on": 1,
        "cooldown_hours": 0,
        "max_alert_duration_hours": 0,
        "reconfirm_within_hours": 0,
        "close_on_arrival": False,
        "quiet_rearm_hours": 0,
    }
    baseline_tune = evaluate_policy_frame(tune_pred, event_min_lead_h=event_min, event_max_lead_h=event_max, **baseline_policy)
    baseline_test = evaluate_policy_frame(test_pred, event_min_lead_h=event_min, event_max_lead_h=event_max, **baseline_policy)
    baseline_july = evaluate_policy_frame(july_pred, event_min_lead_h=event_min, event_max_lead_h=event_max, **baseline_policy)

    tau_on_values = sorted({base_tau, base_tau + 2.0, base_tau + 5.0, base_tau + 8.0})
    tau_off_ratios = [0.85, 1.0]
    min_on_values = [1, 2]
    cooldown_values = [0, 3]
    max_duration_values = [0, 6, 12, 18]
    reconfirm_values = [0, 3, 6]
    close_on_arrival_values = [False, True]
    quiet_rearm_values = [0, 1, 2]

    tune_rows: List[Dict[str, float]] = []
    for tau_on in tau_on_values:
        for tau_off_ratio in tau_off_ratios:
            for min_on in min_on_values:
                for cooldown_h in cooldown_values:
                    for max_duration_h in max_duration_values:
                        for reconfirm_h in reconfirm_values:
                            for close_on_arrival in close_on_arrival_values:
                                quiet_values = quiet_rearm_values if close_on_arrival else [0]
                                for quiet_h in quiet_values:
                                    metrics = evaluate_policy_frame(
                                        tune_pred,
                                        tau_on=tau_on,
                                        tau_off_ratio=tau_off_ratio,
                                        min_consecutive_on=min_on,
                                        cooldown_hours=cooldown_h,
                                        max_alert_duration_hours=max_duration_h,
                                        reconfirm_within_hours=reconfirm_h,
                                        close_on_arrival=close_on_arrival,
                                        quiet_rearm_hours=quiet_h,
                                        event_min_lead_h=event_min,
                                        event_max_lead_h=event_max,
                                    )
                                    tune_rows.append(metrics)

    tune_df = pd.DataFrame(tune_rows)
    tune_df.to_csv(args.run_dir / "policy_grid_tune.csv", index=False)

    best_row, selected_floor = choose_best(tune_df, baseline_tune)

    chosen_policy = {
        "tau_on": float(best_row["tau_on"]),
        "tau_off_ratio": float(best_row["tau_off_ratio"]),
        "min_consecutive_on": int(best_row["min_consecutive_on"]),
        "cooldown_hours": int(best_row["cooldown_hours"]),
        "max_alert_duration_hours": int(best_row["max_alert_duration_hours"]),
        "reconfirm_within_hours": int(best_row["reconfirm_within_hours"]),
        "close_on_arrival": bool(best_row["close_on_arrival"]),
        "quiet_rearm_hours": int(best_row["quiet_rearm_hours"]),
    }

    tuned_test = evaluate_policy_frame(test_pred, event_min_lead_h=event_min, event_max_lead_h=event_max, **chosen_policy)
    tuned_july = evaluate_policy_frame(july_pred, event_min_lead_h=event_min, event_max_lead_h=event_max, **chosen_policy)

    summary_rows = [
        {"period": "Q2_tune", "policy": "baseline", **baseline_tune},
        {"period": "Q2_tune", "policy": "selected", **best_row.to_dict()},
        {"period": "Q2_holdout", "policy": "baseline", **baseline_test},
        {"period": "Q2_holdout", "policy": "selected", **tuned_test},
        {"period": "July_out_of_time", "policy": "baseline", **baseline_july},
        {"period": "July_out_of_time", "policy": "selected", **tuned_july},
    ]
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(args.run_dir / "policy_summary.csv", index=False)

    tuned_bundle = dict(bundle)
    tuned_bundle["alert_policy"] = {
        "tau_on": float(chosen_policy["tau_on"]),
        "tau_off": float(chosen_policy["tau_on"] * chosen_policy["tau_off_ratio"]),
        "tau_off_ratio": float(chosen_policy["tau_off_ratio"]),
        "alert_merge_gap_hours": 0,
        "episode_merge_gap_hours": 0,
        "min_consecutive_on": int(chosen_policy["min_consecutive_on"]),
        "cooldown_hours": int(chosen_policy["cooldown_hours"]),
        "max_alert_duration_hours": int(chosen_policy["max_alert_duration_hours"]),
        "reconfirm_within_hours": int(chosen_policy["reconfirm_within_hours"]),
        "event_min_lead_hours": event_min,
        "event_max_lead_hours": event_max,
        "close_on_arrival": bool(chosen_policy["close_on_arrival"]),
        "quiet_rearm_hours": int(chosen_policy["quiet_rearm_hours"]),
    }
    joblib.dump(tuned_bundle, args.run_dir / "surface_plus_nwp_dbz_production_model_alert_tuned.joblib")

    delta_test = {
        "alert_hours_per_day_delta": float(tuned_test["alert_hours_per_day"] - baseline_test["alert_hours_per_day"]),
        "false_alert_hours_per_day_delta": float(
            tuned_test["false_alert_hours_per_day"] - baseline_test["false_alert_hours_per_day"]
        ),
        "mean_alert_duration_hours_delta": float(
            tuned_test["mean_alert_duration_hours"] - baseline_test["mean_alert_duration_hours"]
        ),
        "event_hit_rate_delta": float(tuned_test["event_hit_rate"] - baseline_test["event_hit_rate"]),
        "false_alerts_per_day_delta": float(tuned_test["false_alerts_per_day"] - baseline_test["false_alerts_per_day"]),
    }
    delta_july = {
        "alert_hours_per_day_delta": float(tuned_july["alert_hours_per_day"] - baseline_july["alert_hours_per_day"]),
        "false_alert_hours_per_day_delta": float(
            tuned_july["false_alert_hours_per_day"] - baseline_july["false_alert_hours_per_day"]
        ),
        "mean_alert_duration_hours_delta": float(
            tuned_july["mean_alert_duration_hours"] - baseline_july["mean_alert_duration_hours"]
        ),
        "event_hit_rate_delta": float(tuned_july["event_hit_rate"] - baseline_july["event_hit_rate"]),
        "false_alerts_per_day_delta": float(tuned_july["false_alerts_per_day"] - baseline_july["false_alerts_per_day"]),
    }

    payload = {
        "model_bundle": str(args.model_bundle),
        "selected_event_hit_floor": None if np.isnan(selected_floor) else float(selected_floor),
        "baseline_policy": baseline_policy,
        "selected_policy": chosen_policy,
        "baseline_q2_tune": baseline_tune,
        "selected_q2_tune": best_row.to_dict(),
        "baseline_q2_holdout": baseline_test,
        "selected_q2_holdout": tuned_test,
        "baseline_july_out_of_time": baseline_july,
        "selected_july_out_of_time": tuned_july,
        "q2_holdout_delta": delta_test,
        "july_out_of_time_delta": delta_july,
    }
    save_json(args.run_dir / "policy_tuning_summary.json", payload)

    print(summary_df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
