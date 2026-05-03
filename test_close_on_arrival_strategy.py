from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from severe_pipeline import (
    IsotonicCalibratedModel,
    NWP_FEATURES,
    SURFACE_FEATURES,
    join_nwp_features,
    merge_windows,
    save_json,
    split_time_blocks,
)


MODEL_PATH = Path("artifacts/severe_pipeline/push_alert_radius_refine_3mo_6st/best_push_alert_radius_refined_model.joblib")
PREPARED_PATH = Path("artifacts/severe_pipeline/prepared_surface_any_storm_radar_mvp_3mo_6st.parquet")
RADIUS_DBZ_PATH = Path("artifacts/mrms_mvp/station_hourly_dbz_3mo_6st_r50_r75.parquet")
NWP_PATH = Path("artifacts/severe_pipeline/nwp_station_hourly_3mo_6st_rap_awp130_step6.parquet")
RUN_DIR = Path("artifacts/severe_pipeline/close_on_arrival_test")


def build_storm_episodes_from_observed(
    timestamps: pd.Series,
    observed_now: np.ndarray,
    max_gap_hours: int = 0,
) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
    windows: List[Tuple[pd.Timestamp, pd.Timestamp]] = []
    active = False
    start_ts: Optional[pd.Timestamp] = None
    last_true_ts: Optional[pd.Timestamp] = None
    max_gap = pd.Timedelta(hours=max_gap_hours)

    for ts, obs in zip(timestamps.tolist(), observed_now.tolist()):
        if obs:
            if not active:
                active = True
                start_ts = ts
                last_true_ts = ts
            else:
                if last_true_ts is None or (ts - last_true_ts) <= max_gap + pd.Timedelta(hours=1):
                    last_true_ts = ts
                else:
                    windows.append((start_ts, last_true_ts))
                    start_ts = ts
                    last_true_ts = ts
        else:
            if active and last_true_ts is not None and (ts - last_true_ts) > max_gap + pd.Timedelta(hours=1):
                windows.append((start_ts, last_true_ts))
                active = False
                start_ts = None
                last_true_ts = None

    if active and start_ts is not None and last_true_ts is not None:
        windows.append((start_ts, last_true_ts))
    return windows


def build_alert_windows_close_on_observed(
    timestamps: pd.Series,
    probs: np.ndarray,
    observed_now: np.ndarray,
    tau_on: float,
    tau_off: float,
    min_consecutive_on: int = 1,
    cooldown_hours: int = 0,
    max_alert_duration_hours: int = 0,
    reconfirm_within_hours: int = 0,
    close_on_arrival: bool = False,
    quiet_rearm_hours: int = 0,
) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
    windows: List[Tuple[pd.Timestamp, pd.Timestamp]] = []
    active = False
    start_ts: Optional[pd.Timestamp] = None
    last_reconfirm_ts: Optional[pd.Timestamp] = None
    pending_count = 0
    cooldown_until: Optional[pd.Timestamp] = None
    prev_ts: Optional[pd.Timestamp] = None
    quiet_count = max(0, int(quiet_rearm_hours))

    min_consecutive_on = max(1, int(min_consecutive_on))
    cooldown_delta = pd.Timedelta(hours=max(0, int(cooldown_hours)))
    max_duration_hours = max(0, int(max_alert_duration_hours))
    reconfirm_delta = pd.Timedelta(hours=max(0, int(reconfirm_within_hours)))

    for ts, p, obs in zip(timestamps.tolist(), probs.tolist(), observed_now.tolist()):
        if prev_ts is not None and (ts - prev_ts) > pd.Timedelta(hours=1):
            pending_count = 0
            quiet_count = max(0, int(quiet_rearm_hours))
        prev_ts = ts

        if bool(obs):
            quiet_count = 0
        else:
            quiet_count += 1

        if active and close_on_arrival and bool(obs):
            end_ts = ts - pd.Timedelta(hours=1)
            if start_ts is not None and end_ts >= start_ts:
                windows.append((start_ts, end_ts))
            active = False
            start_ts = None
            last_reconfirm_ts = None
            pending_count = 0
            cooldown_until = ts + cooldown_delta if cooldown_delta > pd.Timedelta(0) else None

        if active:
            if (
                max_duration_hours > 0
                and start_ts is not None
                and ts >= start_ts + pd.Timedelta(hours=max_duration_hours)
            ):
                end_ts = start_ts + pd.Timedelta(hours=max_duration_hours - 1)
                windows.append((start_ts, end_ts))
                active = False
                start_ts = None
                last_reconfirm_ts = None
                pending_count = 0
                cooldown_until = ts + cooldown_delta if cooldown_delta > pd.Timedelta(0) else None

            if active and p >= tau_on:
                last_reconfirm_ts = ts

            if (
                active
                and reconfirm_delta > pd.Timedelta(0)
                and last_reconfirm_ts is not None
                and ts >= last_reconfirm_ts + reconfirm_delta
            ):
                end_ts = ts - pd.Timedelta(hours=1)
                if start_ts is not None and end_ts >= start_ts:
                    windows.append((start_ts, end_ts))
                active = False
                start_ts = None
                last_reconfirm_ts = None
                pending_count = 0
                cooldown_until = ts + cooldown_delta if cooldown_delta > pd.Timedelta(0) else None

            if active and p < tau_off:
                end_ts = ts - pd.Timedelta(hours=1)
                if start_ts is not None and end_ts >= start_ts:
                    windows.append((start_ts, end_ts))
                active = False
                start_ts = None
                last_reconfirm_ts = None
                pending_count = 0
                cooldown_until = ts + cooldown_delta if cooldown_delta > pd.Timedelta(0) else None

            if active:
                continue

        suppress_for_active_storm = bool(close_on_arrival and quiet_count < max(0, int(quiet_rearm_hours)))
        if suppress_for_active_storm:
            pending_count = 0
            continue

        if cooldown_until is not None and ts < cooldown_until:
            pending_count = 0
            continue

        if p >= tau_on:
            pending_count += 1
            if pending_count >= min_consecutive_on:
                active = True
                start_ts = ts
                last_reconfirm_ts = ts
                pending_count = 0
        else:
            pending_count = 0

    if active and start_ts is not None:
        windows.append((start_ts, timestamps.iloc[-1]))
    return windows


def evaluate_against_observed_episodes(
    pred_df: pd.DataFrame,
    observed_col: str,
    tau_on: float,
    tau_off: float,
    min_consecutive_on: int,
    cooldown_hours: int,
    max_alert_duration_hours: int,
    reconfirm_within_hours: int,
    event_min_lead_h: int,
    event_max_lead_h: int,
    alert_merge_gap_h: int = 0,
    episode_merge_gap_h: int = 0,
    close_on_arrival: bool = False,
    quiet_rearm_hours: int = 0,
) -> Dict[str, float]:
    total_station_hours = float(len(pred_df))
    total_station_days = total_station_hours / 24.0 if total_station_hours > 0 else 0.0

    total_events = 0
    hits = 0
    lead_times: List[float] = []
    false_alerts = 0
    true_alerts = 0
    total_alert_hours = 0
    false_alert_hours = 0
    true_alert_hours = 0
    durations_h: List[float] = []

    for station_id, g in pred_df.groupby("station_id", sort=True):
        g = g.sort_values("timestamp")
        alerts = build_alert_windows_close_on_observed(
            g["timestamp"],
            g["probability"].to_numpy(),
            g[observed_col].to_numpy(dtype=bool),
            tau_on=tau_on,
            tau_off=tau_off,
            min_consecutive_on=min_consecutive_on,
            cooldown_hours=cooldown_hours,
            max_alert_duration_hours=max_alert_duration_hours,
            reconfirm_within_hours=reconfirm_within_hours,
            close_on_arrival=close_on_arrival,
            quiet_rearm_hours=quiet_rearm_hours,
        )
        alerts = merge_windows(alerts, alert_merge_gap_h)
        episodes = build_storm_episodes_from_observed(
            g["timestamp"], g[observed_col].to_numpy(dtype=bool), max_gap_hours=episode_merge_gap_h
        )

        pre_windows = []
        for ep_start, _ in episodes:
            total_events += 1
            pre_win = (
                ep_start - pd.Timedelta(hours=event_max_lead_h),
                ep_start - pd.Timedelta(hours=event_min_lead_h),
            )
            pre_windows.append((ep_start, pre_win))
            hit = False
            best_lead = None
            for alert in alerts:
                if alert[0] <= pre_win[1] and alert[1] >= pre_win[0]:
                    hit = True
                    effective_alert_time = max(alert[0], pre_win[0])
                    lead_h = (ep_start - effective_alert_time).total_seconds() / 3600.0
                    if 0.0 <= lead_h and (best_lead is None or lead_h > best_lead):
                        best_lead = lead_h
            if hit:
                hits += 1
                if best_lead is not None:
                    lead_times.append(best_lead)

        for alert in alerts:
            duration = (alert[1] - alert[0]).total_seconds() / 3600.0 + 1.0
            durations_h.append(duration)
            overlaps_any = any(alert[0] <= pw[1] and alert[1] >= pw[0] for _, pw in pre_windows)
            if overlaps_any:
                true_alerts += 1
            else:
                false_alerts += 1

            hour_ts = alert[0]
            while hour_ts <= alert[1]:
                total_alert_hours += 1
                in_pre_window = any(pw[0] <= hour_ts <= pw[1] for _, pw in pre_windows)
                if in_pre_window:
                    true_alert_hours += 1
                else:
                    false_alert_hours += 1
                hour_ts += pd.Timedelta(hours=1)

    return {
        "event_hit_rate": hits / total_events if total_events else 0.0,
        "event_total": int(total_events),
        "false_alerts_per_day": (false_alerts / total_station_days) if total_station_days else np.nan,
        "alert_windows_per_day": ((true_alerts + false_alerts) / total_station_days) if total_station_days else np.nan,
        "alert_hours_per_day": (total_alert_hours / total_station_days) if total_station_days else np.nan,
        "false_alert_hours_per_day": (false_alert_hours / total_station_days) if total_station_days else np.nan,
        "true_alert_hours_per_day": (true_alert_hours / total_station_days) if total_station_days else np.nan,
        "mean_alert_duration_hours": float(np.mean(durations_h)) if durations_h else np.nan,
        "mean_lead_time_hours": float(np.mean(lead_times)) if lead_times else np.nan,
    }


def main() -> int:
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    bundle = joblib.load(MODEL_PATH)
    model = IsotonicCalibratedModel(bundle["base_model"], bundle["isotonic"])
    target = bundle["target_definition"]
    policy = bundle["alert_policy"]
    radius_km = int(target["radius_km"])
    dbz_threshold = float(target["dbz_threshold"])
    observed_col = f"mrms_max_dbz_{radius_km}km"

    dataset = pd.read_parquet(PREPARED_PATH)
    dataset["timestamp"] = pd.to_datetime(dataset["timestamp"], utc=True)
    if radius_km != 100:
        radius_df = pd.read_parquet(RADIUS_DBZ_PATH)
        radius_df["timestamp"] = pd.to_datetime(radius_df["timestamp"], utc=True)
        cols = ["station_id", "timestamp", observed_col]
        dataset = dataset.merge(radius_df[cols], on=["station_id", "timestamp"], how="left")
    nwp_df = pd.read_parquet(NWP_PATH)
    nwp_df["timestamp"] = pd.to_datetime(nwp_df["timestamp"], utc=True)
    dataset = join_nwp_features(dataset, nwp_df, tolerance_hours=5)

    feature_cols = list(bundle["feature_cols"])
    dataset = dataset.dropna(subset=[observed_col]).copy()
    dataset["observed_now"] = dataset[observed_col] >= dbz_threshold

    blocks = split_time_blocks(dataset, holdout_days=7, fit_fraction=0.70, cal_fraction=0.15)
    test_df = blocks["test"].copy().sort_values(["station_id", "timestamp"]).reset_index(drop=True)
    X_test = test_df[feature_cols].to_numpy(dtype=float)
    test_df["probability"] = model.predict_proba(X_test)[:, 1]

    strategies = [
        {
            "name": "current_policy",
            "close_on_arrival": False,
            "quiet_rearm_hours": 0,
        },
        {
            "name": "close_on_arrival_q0",
            "close_on_arrival": True,
            "quiet_rearm_hours": 0,
        },
        {
            "name": "close_on_arrival_q1",
            "close_on_arrival": True,
            "quiet_rearm_hours": 1,
        },
        {
            "name": "close_on_arrival_q2",
            "close_on_arrival": True,
            "quiet_rearm_hours": 2,
        },
        {
            "name": "close_on_arrival_q3",
            "close_on_arrival": True,
            "quiet_rearm_hours": 3,
        },
    ]

    rows = []
    for strat in strategies:
        metrics = evaluate_against_observed_episodes(
            pred_df=test_df,
            observed_col="observed_now",
            tau_on=float(policy["tau_on"]),
            tau_off=float(policy["tau_off"]),
            min_consecutive_on=int(policy["min_consecutive_on"]),
            cooldown_hours=int(policy["cooldown_hours"]),
            max_alert_duration_hours=int(policy["max_alert_duration_hours"]),
            reconfirm_within_hours=int(policy["reconfirm_within_hours"]),
            event_min_lead_h=int(policy["event_min_lead_hours"]),
            event_max_lead_h=int(policy["event_max_lead_hours"]),
            alert_merge_gap_h=int(policy["alert_merge_gap_hours"]),
            episode_merge_gap_h=0,
            close_on_arrival=bool(strat["close_on_arrival"]),
            quiet_rearm_hours=int(strat["quiet_rearm_hours"]),
        )
        rows.append(
            {
                "strategy": strat["name"],
                "close_on_arrival": bool(strat["close_on_arrival"]),
                "quiet_rearm_hours": int(strat["quiet_rearm_hours"]),
                **metrics,
            }
        )

    out_df = pd.DataFrame(rows).sort_values(
        ["false_alert_hours_per_day", "alert_hours_per_day", "false_alerts_per_day", "mean_alert_duration_hours"],
        ascending=[True, True, True, True],
    )
    out_df.to_csv(RUN_DIR / "close_on_arrival_results.csv", index=False)
    save_json(
        RUN_DIR / "close_on_arrival_summary.json",
        {
            "model_path": str(MODEL_PATH),
            "target_definition": target,
            "base_policy": policy,
            "results": out_df.to_dict(orient="records"),
        },
    )
    print(out_df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
