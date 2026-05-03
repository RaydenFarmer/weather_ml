"""
End-to-end severe weather prediction pipeline.

Goal:
Predict severe weather within 100 km of each station, occurring in the next 3-6 hours.

Stages:
1) prepare: weather preprocessing, timestamp integrity checks, severe label generation
2) nwp_fetch: optional RAP/HRRR convective signal download via Herbie and station join
3) train_eval: baseline (surface-only) and +NWP training, calibration, threshold tuning,
               hourly and event-window evaluation
4) run_all: convenience wrapper
"""

from __future__ import annotations

import argparse
import json
import math
import re
import os
import pickle
import warnings
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore", message=r"Pandas requires version .*", category=UserWarning)
warnings.filterwarnings(
    "ignore",
    message=r"In a future version of xarray the default value for compat will change.*",
    category=FutureWarning,
)


RANDOM_SEED = 42
SEVERE_EVENT_TYPES = ("Thunderstorm Wind", "Hail", "Tornado")
ANY_STORM_EVENT_TYPES = (
    "Thunderstorm Wind",
    "Hail",
    "Tornado",
    "Lightning",
    "Funnel Cloud",
    "Heavy Rain",
    "Strong Wind",
    "High Wind",
    "Tropical Depression",
    "Tropical Storm",
    "Hurricane",
    "Hurricane (Typhoon)",
    "Winter Storm",
    "Storm Surge/Tide",
    "Flash Flood",
    "Flood",
    "Coastal Flood",
)
HOURS_IN_DAY = 24.0

ARTIFACT_ROOT = Path("artifacts/severe_pipeline")
PREPARED_SURFACE_PATH = ARTIFACT_ROOT / "prepared_surface.parquet"
SEVERE_EVENTS_PATH = ARTIFACT_ROOT / "severe_events_filtered.parquet"
NWP_FEATURES_PATH = ARTIFACT_ROOT / "nwp_station_hourly.parquet"
COMPARISON_TABLE_PATH = ARTIFACT_ROOT / "results_comparison.csv"

SURFACE_FEATURES: List[str] = [
    "temp_c",
    "pressure_hPa",
    "humidity_pct",
    "wind_speed_kmh",
    "precip_mm",
    "precip_6h",
    "precip_24h",
    "precip_rate_change",
    "precip_max_3h",
    "pressure_change_1h",
    "pressure_change_3h",
    "pressure_change_6h",
    "pressure_change_12h",
    "pressure_drop_rate",
    "temp_dewpoint_spread",
    "dewpoint_spread_change",
    "wind_speed_change_1h",
    "wind_speed_change_3h",
    "wind_max_3h",
    "hour",
    "month",
    "is_afternoon",
    "latitude",
    "longitude",
    "elevation",
    "dist_to_coast_km",
]

# Aggregated from lead f=3..6 where possible
NWP_FEATURES: List[str] = [
    "nwp_cape_f3_6_max",
    "nwp_cin_f3_6_max",  # least negative CIN (closer to zero)
    "nwp_pwat_f3_6_max",
    "nwp_shear06_f3_6_max",
    "nwp_srh03_f3_6_max",
    "nwp_li_f3_6_min",
    "nwp_lcl_f3_6_min",
    "nwp_available_leads",
]


@dataclass
class ModelConfig:
    recall_target: float = 0.70
    holdout_days: int = 365
    fit_fraction: float = 0.70
    cal_fraction: float = 0.15
    tau_on: Optional[float] = None
    tau_off: Optional[float] = None
    alert_merge_gap_hours: int = 2
    episode_merge_gap_hours: int = 2
    event_window_min_lead_h: int = 3
    event_window_max_lead_h: int = 6
    threshold_grid_size: int = 500


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def save_json(path: Path, payload: Dict) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)


def haversine_km(lat1: np.ndarray, lon1: np.ndarray, lat2: float, lon2: float) -> np.ndarray:
    """
    Vectorized great-circle distance from arrays lat1/lon1 to scalar lat2/lon2.
    """
    r = 6371.0
    lat1_rad = np.radians(lat1)
    lon1_rad = np.radians(lon1)
    lat2_rad = math.radians(lat2)
    lon2_rad = math.radians(lon2)
    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))
    return r * c


def distance_to_gulf_coast(lat: float, lon: float) -> float:
    """
    Distance to representative Louisiana Gulf coast points.
    """
    coast_points = [
        (29.25, -89.4),
        (29.5, -90.2),
        (29.6, -91.3),
        (29.7, -92.0),
        (29.8, -93.3),
    ]
    dists = [haversine_km(np.array([lat]), np.array([lon]), clat, clon)[0] for clat, clon in coast_points]
    return float(min(dists))


def to_float_series(series: pd.Series) -> pd.Series:
    """
    Converts ish_parser objects (or plain numerics/strings) to float.
    """
    def _coerce_value(x):
        if pd.isna(x):
            return np.nan

        # Common weather object attributes from ish_parser
        for attr in ("magnitude", "_obs_value", "humidity"):
            if hasattr(x, attr):
                try:
                    return float(getattr(x, attr))
                except (TypeError, ValueError):
                    pass

        # If object has exactly one numeric field in __dict__, use it.
        if hasattr(x, "__dict__"):
            numeric_candidates = []
            for v in x.__dict__.values():
                if isinstance(v, (int, float, np.floating, np.integer)):
                    numeric_candidates.append(float(v))
            if len(numeric_candidates) == 1:
                return numeric_candidates[0]

        # Fallbacks
        try:
            return float(x)
        except (TypeError, ValueError):
            pass
        try:
            return float(str(x))
        except (TypeError, ValueError):
            return np.nan

    return pd.to_numeric(series.map(_coerce_value), errors="coerce")


def parse_noaa_damage_to_usd(value: object) -> float:
    """
    NOAA Storm Events damage format examples: 2.50K, 1.00M, 0.00K.
    """
    if pd.isna(value):
        return 0.0
    s = str(value).strip().upper()
    if s in {"", "0", "0.0", "0.00", "NONE", "NAN", "UNK"}:
        return 0.0
    m = re.match(r"^([0-9]*\.?[0-9]+)\s*([KMBH]?)$", s)
    if not m:
        return 0.0
    amount = float(m.group(1))
    suffix = m.group(2)
    mult = {
        "": 1.0,
        "H": 100.0,
        "K": 1_000.0,
        "M": 1_000_000.0,
        "B": 1_000_000_000.0,
    }[suffix]
    return amount * mult


def parse_cz_timezone_offset_hours(tz_code: object) -> float:
    """
    Parses NOAA CZ_TIMEZONE style values such as CST-6, CDT-5.
    Returns numeric UTC offset in hours (e.g., -6 for CST-6).
    """
    if pd.isna(tz_code):
        return -6.0
    s = str(tz_code).strip().upper()
    m = re.search(r"([+-]\d{1,2})$", s)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            pass
    prefix_map = {
        "UTC": 0.0,
        "GMT": 0.0,
        "EST": -5.0,
        "EDT": -4.0,
        "CST": -6.0,
        "CDT": -5.0,
        "MST": -7.0,
        "MDT": -6.0,
        "PST": -8.0,
        "PDT": -7.0,
    }
    for k, v in prefix_map.items():
        if s.startswith(k):
            return v
    return -6.0


def storm_local_to_utc(local_ts: pd.Series, cz_tz: pd.Series) -> pd.Series:
    offsets = cz_tz.map(parse_cz_timezone_offset_hours)
    # Local = UTC + offset => UTC = Local - offset
    return local_ts - pd.to_timedelta(offsets, unit="h")


def load_weather_raw(weather_raw_pkl: Path) -> pd.DataFrame:
    with weather_raw_pkl.open("rb") as f:
        weather_raw = pickle.load(f)

    weather = weather_raw.reset_index()
    if "datetime" in weather.columns:
        weather = weather.rename(columns={"datetime": "timestamp"})
    elif "index" in weather.columns:
        weather = weather.rename(columns={"index": "timestamp"})

    weather["timestamp"] = pd.to_datetime(weather["timestamp"], utc=True, errors="coerce")
    weather = weather.dropna(subset=["timestamp", "station_id", "lat", "lon"]).copy()

    weather["temp_c"] = to_float_series(weather.get("temp_c", pd.Series(index=weather.index, dtype=float)))
    weather["dew_point_c"] = to_float_series(weather.get("dew_point_c", pd.Series(index=weather.index, dtype=float)))
    weather["humidity_pct"] = to_float_series(weather.get("humidity_pct", pd.Series(index=weather.index, dtype=float)))
    weather["wind_speed_mps"] = to_float_series(
        weather.get("wind_speed_mps", pd.Series(index=weather.index, dtype=float))
    )
    weather["pressure_hpa"] = to_float_series(weather.get("pressure_hpa", pd.Series(index=weather.index, dtype=float)))
    weather["precip_mm"] = to_float_series(weather.get("precip_mm", pd.Series(index=weather.index, dtype=float)))

    weather["station_id"] = weather["station_id"].astype(str)
    weather["station_name"] = weather.get("station_name", "").astype(str)
    weather["lat"] = pd.to_numeric(weather["lat"], errors="coerce")
    weather["lon"] = pd.to_numeric(weather["lon"], errors="coerce")
    weather["elevation"] = pd.to_numeric(weather.get("elevation", np.nan), errors="coerce")

    # Remove common sentinel/out-of-range values before aggregation.
    # These values can be encoded as large placeholders (e.g., 999.9, 9999.9).
    physical_ranges = {
        "temp_c": (-60.0, 60.0),
        "dew_point_c": (-80.0, 50.0),
        "humidity_pct": (0.0, 100.0),
        "wind_speed_mps": (0.0, 100.0),
        "pressure_hpa": (870.0, 1085.0),
        "precip_mm": (0.0, 500.0),
    }
    for col, (lo, hi) in physical_ranges.items():
        if col in weather.columns:
            weather.loc[(weather[col] < lo) | (weather[col] > hi), col] = np.nan

    weather = weather.dropna(subset=["lat", "lon"]).copy()
    return weather


def aggregate_weather_to_hourly(weather: pd.DataFrame) -> pd.DataFrame:
    weather = weather.copy()
    weather["timestamp_hour"] = weather["timestamp"].dt.floor("h")

    agg_map = {
        "temp_c": "mean",
        "dew_point_c": "mean",
        "humidity_pct": "mean",
        "wind_speed_mps": "mean",
        "pressure_hpa": "mean",
        "precip_mm": "sum",  # sum over sub-hourly samples
        "lat": "first",
        "lon": "first",
        "elevation": "first",
        "station_name": "first",
    }

    hourly = (
        weather.groupby(["station_id", "timestamp_hour"], as_index=False)
        .agg(agg_map)
        .rename(columns={"timestamp_hour": "timestamp"})
    )
    hourly["timestamp"] = pd.to_datetime(hourly["timestamp"], utc=True)

    # Enforce full hourly index per station to make spacing checks deterministic.
    station_frames: List[pd.DataFrame] = []
    for station_id, g in hourly.groupby("station_id", sort=True):
        g = g.sort_values("timestamp").copy()
        g = g.set_index("timestamp")
        full_index = pd.date_range(g.index.min(), g.index.max(), freq="h", tz="UTC")
        g = g.reindex(full_index)
        g["station_id"] = station_id
        for static_col in ["station_name", "lat", "lon", "elevation"]:
            g[static_col] = g[static_col].ffill().bfill()
        station_frames.append(g.reset_index().rename(columns={"index": "timestamp"}))

    hourly_full = pd.concat(station_frames, ignore_index=True)
    hourly_full = hourly_full.sort_values(["station_id", "timestamp"]).reset_index(drop=True)

    # Unit conversions
    hourly_full["pressure_hPa"] = hourly_full["pressure_hpa"]
    hourly_full["wind_speed_kmh"] = hourly_full["wind_speed_mps"] * 3.6
    hourly_full["latitude"] = hourly_full["lat"]
    hourly_full["longitude"] = hourly_full["lon"]
    return hourly_full


def engineer_surface_features(hourly: pd.DataFrame) -> pd.DataFrame:
    df = hourly.copy()
    df = df.sort_values(["station_id", "timestamp"]).reset_index(drop=True)

    # Station static enrichment
    station_static = df.groupby("station_id", as_index=False)[["latitude", "longitude", "elevation"]].first()
    station_static["dist_to_coast_km"] = station_static.apply(
        lambda r: distance_to_gulf_coast(float(r["latitude"]), float(r["longitude"])),
        axis=1,
    )
    df = df.merge(station_static[["station_id", "dist_to_coast_km"]], on="station_id", how="left")

    # Derived fields
    df["dew_point_c"] = df["dew_point_c"].where(df["dew_point_c"].notna(), df["temp_c"] - 5.0)
    df["temp_dewpoint_spread"] = df["temp_c"] - df["dew_point_c"]

    grouped = df.groupby("station_id", sort=False)
    df["precip_6h"] = grouped["precip_mm"].transform(lambda s: s.fillna(0.0).rolling(6, min_periods=1).sum())
    df["precip_24h"] = grouped["precip_mm"].transform(lambda s: s.fillna(0.0).rolling(24, min_periods=1).sum())
    df["precip_rate_change"] = grouped["precip_mm"].diff(1)
    df["precip_max_3h"] = grouped["precip_mm"].transform(lambda s: s.fillna(0.0).rolling(3, min_periods=1).max())

    df["pressure_change_1h"] = grouped["pressure_hPa"].diff(1)
    df["pressure_change_3h"] = grouped["pressure_hPa"].diff(3)
    df["pressure_change_6h"] = grouped["pressure_hPa"].diff(6)
    df["pressure_change_12h"] = grouped["pressure_hPa"].diff(12)
    df["pressure_drop_rate"] = -df["pressure_change_1h"]

    df["dewpoint_spread_change"] = grouped["temp_dewpoint_spread"].diff(3)
    df["wind_speed_change_1h"] = grouped["wind_speed_kmh"].diff(1)
    df["wind_speed_change_3h"] = grouped["wind_speed_kmh"].diff(3)
    df["wind_max_3h"] = grouped["wind_speed_kmh"].transform(lambda s: s.rolling(3, min_periods=1).max())

    ts = pd.to_datetime(df["timestamp"], utc=True)
    df["hour"] = ts.dt.hour
    df["month"] = ts.dt.month
    df["is_afternoon"] = ((df["hour"] >= 14) & (df["hour"] <= 19)).astype(int)
    df["precip_mm"] = df["precip_mm"].fillna(0.0)
    return df


def load_and_filter_events(storm_events_csv_gz: Path, label_mode: str = "severe") -> Tuple[pd.DataFrame, Dict]:
    raw = pd.read_csv(storm_events_csv_gz, compression="gzip")
    raw_total = len(raw)

    storms = raw.copy()
    storms["event_type"] = storms["EVENT_TYPE"].astype(str).str.strip()
    storms["begin_local"] = pd.to_datetime(
        storms["BEGIN_DATE_TIME"],
        format="%d-%b-%y %H:%M:%S",
        errors="coerce",
    )
    storms["cz_timezone"] = storms.get("CZ_TIMEZONE", "CST-6").astype(str)
    storms["begin_utc"] = storm_local_to_utc(storms["begin_local"], storms["cz_timezone"])
    storms["begin_utc"] = pd.to_datetime(storms["begin_utc"], utc=True, errors="coerce")
    storms["begin_lat"] = pd.to_numeric(storms.get("BEGIN_LAT", np.nan), errors="coerce")
    storms["begin_lon"] = pd.to_numeric(storms.get("BEGIN_LON", np.nan), errors="coerce")
    storms["magnitude"] = pd.to_numeric(storms.get("MAGNITUDE", np.nan), errors="coerce")
    storms["damage_property_usd"] = storms.get("DAMAGE_PROPERTY", pd.Series(index=storms.index)).map(
        parse_noaa_damage_to_usd
    )
    storms["damage_crops_usd"] = storms.get("DAMAGE_CROPS", pd.Series(index=storms.index)).map(parse_noaa_damage_to_usd)

    if label_mode not in {"severe", "any_storm"}:
        raise ValueError(f"Unknown label_mode={label_mode}. Expected 'severe' or 'any_storm'.")

    if label_mode == "severe":
        storms = storms[storms["event_type"].isin(SEVERE_EVENT_TYPES)].copy()
        rows_after_type_filter = len(storms)

        is_tornado = storms["event_type"].eq("Tornado")
        is_hail = storms["event_type"].eq("Hail") & storms["magnitude"].ge(0.75)
        is_tstm = storms["event_type"].eq("Thunderstorm Wind") & (
            storms["magnitude"].ge(50.0)
            | (storms["damage_property_usd"] + storms["damage_crops_usd"]).gt(0.0)
        )
        storms = storms[is_tornado | is_hail | is_tstm].copy()
    else:
        storms = storms[storms["event_type"].isin(ANY_STORM_EVENT_TYPES)].copy()
        rows_after_type_filter = len(storms)

    storms = storms.dropna(subset=["begin_utc", "begin_lat", "begin_lon"]).copy()
    storms = storms.sort_values("begin_utc").reset_index(drop=True)

    report = {
        "raw_event_rows": int(raw_total),
        "label_mode": label_mode,
        "rows_after_type_filter": int(rows_after_type_filter),
        "rows_after_final_filter": int(len(storms)),
        "rows_after_severity_filter": int(len(storms)),
        "type_counts_after_filter": storms["event_type"].value_counts().to_dict(),
        "time_min_utc": str(storms["begin_utc"].min()) if len(storms) else None,
        "time_max_utc": str(storms["begin_utc"].max()) if len(storms) else None,
    }

    keep_cols = [
        "event_type",
        "begin_utc",
        "begin_lat",
        "begin_lon",
        "magnitude",
        "damage_property_usd",
        "damage_crops_usd",
        "CZ_NAME",
        "STATE",
        "EPISODE_ID",
        "EVENT_ID",
    ]
    available = [c for c in keep_cols if c in storms.columns]
    storms = storms[available].copy()
    return storms, report


def build_labels_next_3_to_6h_within_100km(
    data: pd.DataFrame,
    severe_events: pd.DataFrame,
    distance_km: float = 100.0,
    min_lead_h: int = 3,
    max_lead_h: int = 6,
) -> Tuple[np.ndarray, Dict[str, pd.DataFrame]]:
    """
    Label each station-hour row as 1 if any filtered severe event is:
    - within distance_km of station
    - occurs in [t+min_lead_h, t+max_lead_h]
    """
    labels = np.zeros(len(data), dtype=np.int8)
    station_event_cache: Dict[str, pd.DataFrame] = {}

    for station_id, g in data.groupby("station_id", sort=True):
        station_lat = float(g["latitude"].iloc[0])
        station_lon = float(g["longitude"].iloc[0])

        dists = haversine_km(
            severe_events["begin_lat"].to_numpy(dtype=float),
            severe_events["begin_lon"].to_numpy(dtype=float),
            station_lat,
            station_lon,
        )
        nearby_events = severe_events.loc[dists <= distance_km].copy()
        nearby_events = nearby_events.sort_values("begin_utc").reset_index(drop=True)
        station_event_cache[station_id] = nearby_events

        if nearby_events.empty:
            continue

        event_times = nearby_events["begin_utc"].to_numpy(dtype="datetime64[ns]")
        obs_times = g["timestamp"].to_numpy(dtype="datetime64[ns]")
        starts = obs_times + np.timedelta64(min_lead_h, "h")
        ends = obs_times + np.timedelta64(max_lead_h, "h")
        i0 = np.searchsorted(event_times, starts, side="left")
        i1 = np.searchsorted(event_times, ends, side="right")
        station_labels = (i1 > i0).astype(np.int8)
        labels[g.index.to_numpy()] = station_labels

    return labels, station_event_cache


def verify_timestamp_integrity(hourly_df: pd.DataFrame) -> Dict:
    report: Dict[str, object] = {}
    per_station: Dict[str, Dict[str, object]] = {}

    key_dups = hourly_df.duplicated(subset=["station_id", "timestamp"]).sum()
    report["duplicate_station_timestamp_rows"] = int(key_dups)

    tz_info = str(getattr(hourly_df["timestamp"].dt.tz, "zone", hourly_df["timestamp"].dt.tz))
    report["timestamp_timezone"] = tz_info
    report["global_min_utc"] = str(hourly_df["timestamp"].min())
    report["global_max_utc"] = str(hourly_df["timestamp"].max())

    all_hourly = True
    all_monotonic = True
    for station_id, g in hourly_df.groupby("station_id", sort=True):
        g = g.sort_values("timestamp")
        ts = g["timestamp"]
        diffs_h = ts.diff().dropna().dt.total_seconds() / 3600.0
        median_diff = float(diffs_h.median()) if len(diffs_h) else np.nan
        exact_hour_fraction = float((np.isclose(diffs_h, 1.0, atol=1e-9)).mean()) if len(diffs_h) else 1.0
        monotonic = bool(ts.is_monotonic_increasing)
        dups = int(ts.duplicated().sum())
        duration_h = (ts.max() - ts.min()).total_seconds() / 3600.0 if len(ts) else 0.0
        expected_hours = int(duration_h) + 1 if len(ts) else 0
        missing_hours = int(max(expected_hours - len(ts), 0))

        per_station[station_id] = {
            "rows": int(len(g)),
            "min_utc": str(ts.min()) if len(ts) else None,
            "max_utc": str(ts.max()) if len(ts) else None,
            "duration_days": float(duration_h / 24.0),
            "median_spacing_hours": median_diff,
            "exact_1h_fraction": exact_hour_fraction,
            "monotonic": monotonic,
            "duplicates": dups,
            "missing_hours_vs_full_range": missing_hours,
        }
        if not np.isclose(median_diff, 1.0, atol=1e-6):
            all_hourly = False
        if not monotonic or dups > 0:
            all_monotonic = False

    report["all_stations_median_spacing_1h"] = all_hourly
    report["all_stations_monotonic_no_dups"] = all_monotonic
    report["per_station"] = per_station
    return report


def verify_label_alignment(
    data: pd.DataFrame,
    labels: np.ndarray,
    station_event_cache: Dict[str, pd.DataFrame],
    min_lead_h: int = 3,
    max_lead_h: int = 6,
    sample_size: int = 200,
) -> Dict:
    """
    Spot-check alignment using brute-force checks against cached station-nearby events.
    """
    df = data.copy()
    df["label"] = labels

    def check_row(row: pd.Series) -> bool:
        station_id = row["station_id"]
        events = station_event_cache.get(station_id)
        if events is None or events.empty:
            return False
        start = row["timestamp"] + pd.Timedelta(hours=min_lead_h)
        end = row["timestamp"] + pd.Timedelta(hours=max_lead_h)
        return bool(((events["begin_utc"] >= start) & (events["begin_utc"] <= end)).any())

    positives = df[df["label"] == 1]
    negatives = df[df["label"] == 0]
    n_pos = min(sample_size, len(positives))
    n_neg = min(sample_size, len(negatives))
    pos_idx = positives.sample(n=n_pos, random_state=RANDOM_SEED).index if n_pos else []
    neg_idx = negatives.sample(n=n_neg, random_state=RANDOM_SEED).index if n_neg else []

    pos_ok = 0
    for idx in pos_idx:
        if check_row(df.loc[idx]):
            pos_ok += 1

    neg_ok = 0
    for idx in neg_idx:
        if not check_row(df.loc[idx]):
            neg_ok += 1

    return {
        "sampled_positive_rows": int(n_pos),
        "sampled_negative_rows": int(n_neg),
        "positive_alignment_pass_fraction": float(pos_ok / n_pos) if n_pos else None,
        "negative_alignment_pass_fraction": float(neg_ok / n_neg) if n_neg else None,
        "label_positive_rate": float(labels.mean()),
        "label_positive_count": int(labels.sum()),
    }


def prepare_stage(
    weather_raw_pkl: Path,
    storm_events_csv: Path,
    output_path: Path = PREPARED_SURFACE_PATH,
    events_output_path: Path = SEVERE_EVENTS_PATH,
    label_mode: str = "severe",
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    print("[prepare] Loading weather raw data...")
    weather_raw = load_weather_raw(weather_raw_pkl)

    print("[prepare] Aggregating to hourly station timeline...")
    weather_hourly = aggregate_weather_to_hourly(weather_raw)
    ts_report = verify_timestamp_integrity(weather_hourly)

    print("[prepare] Engineering surface features...")
    features_df = engineer_surface_features(weather_hourly)

    print(f"[prepare] Loading and filtering events (label_mode={label_mode})...")
    severe_events, event_report = load_and_filter_events(storm_events_csv, label_mode=label_mode)

    print("[prepare] Building labels: event within 100 km in +3h..+6h window...")
    labels, station_event_cache = build_labels_next_3_to_6h_within_100km(
        features_df,
        severe_events,
        distance_km=100.0,
        min_lead_h=3,
        max_lead_h=6,
    )
    label_col = "label_severe_3to6h_100km" if label_mode == "severe" else "label_any_storm_3to6h_100km"
    features_df[label_col] = labels

    label_report = verify_label_alignment(
        features_df[["station_id", "timestamp", "latitude", "longitude"]],
        labels,
        station_event_cache,
        min_lead_h=3,
        max_lead_h=6,
        sample_size=300,
    )

    prep_cols = [
        "station_id",
        "station_name",
        "timestamp",
        "latitude",
        "longitude",
        "elevation",
    ] + SURFACE_FEATURES + [label_col]
    prep_cols = list(dict.fromkeys(prep_cols))

    prepared = features_df[prep_cols].copy()
    prepared = prepared.sort_values(["station_id", "timestamp"]).reset_index(drop=True)

    ensure_dir(output_path.parent)
    prepared.to_parquet(output_path, index=False)
    severe_events.to_parquet(events_output_path, index=False)

    report = {
        "rows_prepared": int(len(prepared)),
        "stations": int(prepared["station_id"].nunique()),
        "feature_count_surface": int(len(SURFACE_FEATURES)),
        "label_mode": label_mode,
        "label_column": label_col,
        "positive_rate": float(prepared[label_col].mean()),
        "timestamp_integrity": ts_report,
        "event_filter_report": event_report,
        "label_alignment_report": label_report,
        "prepared_path": str(output_path),
        "severe_events_path": str(events_output_path),
    }
    save_json(output_path.parent / "prepare_report.json", report)
    print(f"[prepare] Done. Saved: {output_path}")
    return prepared, severe_events, report


def _detect_lat_lon_coords(data_array) -> Tuple[np.ndarray, np.ndarray]:
    for lat_name, lon_name in [("latitude", "longitude"), ("lat", "lon"), ("gridlat_0", "gridlon_0")]:
        if lat_name in data_array.coords and lon_name in data_array.coords:
            lat_vals = data_array[lat_name].values
            lon_vals = data_array[lon_name].values
            if lon_vals.ndim == 1 and lat_vals.ndim == 1:
                lon_vals, lat_vals = np.meshgrid(lon_vals, lat_vals)
            return lat_vals, lon_vals
    raise ValueError("Could not locate latitude/longitude coordinates in DataArray.")


def _normalize_lon(lon: np.ndarray) -> np.ndarray:
    return ((lon + 180.0) % 360.0) - 180.0


def _sample_nearest_station_values(
    data_array,
    stations: pd.DataFrame,
) -> pd.Series:
    lat_vals, lon_vals = _detect_lat_lon_coords(data_array)
    lon_vals = _normalize_lon(np.asarray(lon_vals, dtype=float))
    lat_vals = np.asarray(lat_vals, dtype=float)

    values = np.asarray(data_array.values, dtype=float)
    if values.ndim > 2:
        values = np.squeeze(values)
    if values.ndim != 2:
        raise ValueError(f"Expected 2D gridded data for nearest-neighbor sampling, got ndim={values.ndim}")

    flat_lat = lat_vals.ravel()
    flat_lon = lon_vals.ravel()
    flat_values = values.ravel()

    sampled = {}
    for _, row in stations.iterrows():
        sid = row["station_id"]
        slat = float(row["latitude"])
        slon = float(row["longitude"])
        dist2 = (flat_lat - slat) ** 2 + (flat_lon - slon) ** 2
        idx = int(np.argmin(dist2))
        sampled[sid] = float(flat_values[idx]) if np.isfinite(flat_values[idx]) else np.nan
    return pd.Series(sampled)


def _herbie_try_load_first_da(H, search_patterns: Sequence[str]):
    for pattern in search_patterns:
        try:
            ds = H.xarray(pattern)
            if len(ds.data_vars) == 0:
                continue
            var_name = list(ds.data_vars.keys())[0]
            da = ds[var_name]
            return da, var_name, pattern
        except Exception:
            continue
    return None, None, None


def nwp_fetch_stage(
    prepared_df: pd.DataFrame,
    output_path: Path = NWP_FEATURES_PATH,
    model: str = "hrrr",
    product: str = "sfc",
    start_utc: Optional[pd.Timestamp] = None,
    end_utc: Optional[pd.Timestamp] = None,
    max_runs: Optional[int] = None,
    cache_dir: Optional[Path] = None,
    resume: bool = True,
    save_every_runs: Optional[int] = 24,
    run_step_hours: int = 1,
) -> pd.DataFrame:
    """
    Fetch RAP/HRRR convective predictors with Herbie and aggregate leads f=3..6.

    If Herbie is not installed, this function raises a clear error.
    """
    # Keep Herbie state inside workspace to avoid home-directory permission issues.
    default_herbie_config = ARTIFACT_ROOT / "herbie_config"
    default_herbie_save = ARTIFACT_ROOT / "herbie_downloads"
    os.environ.setdefault("HERBIE_CONFIG_PATH", str(default_herbie_config))
    ensure_dir(default_herbie_config)
    ensure_dir(default_herbie_save)

    # Pre-create config.toml so Herbie does not attempt first-run Unicode banners
    # that can fail under non-UTF8 console encodings.
    config_file = default_herbie_config / "config.toml"
    if not config_file.exists():
        save_dir_str = str(default_herbie_save).replace("\\", "\\\\")
        config_file.write_text(
            "[default]\n"
            'model = "hrrr"\n'
            "fxx = 0\n"
            f'save_dir = "{save_dir_str}"\n'
            "overwrite = false\n"
            "verbose = true\n",
            encoding="utf-8",
        )

    try:
        from herbie import Herbie
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Herbie is not installed. Install with `pip install herbie` to run nwp_fetch stage."
        ) from exc
    except UnicodeEncodeError as exc:
        raise RuntimeError(
            "Herbie import failed due console encoding. Set PYTHONIOENCODING=UTF-8 and retry."
        ) from exc
    except Exception as exc:
        raise RuntimeError(f"Herbie import failed: {exc}") from exc

    ensure_dir(output_path.parent)
    if cache_dir is None:
        cache_dir = output_path.parent / "herbie_cache"
    ensure_dir(cache_dir)

    stations = prepared_df.groupby("station_id", as_index=False)[["latitude", "longitude"]].first()
    timestamps = prepared_df["timestamp"].drop_duplicates().sort_values()
    if start_utc is not None:
        timestamps = timestamps[timestamps >= start_utc]
    if end_utc is not None:
        timestamps = timestamps[timestamps <= end_utc]
    if max_runs is not None:
        timestamps = timestamps.iloc[:max_runs]

    run_times = []
    for ts in pd.to_datetime(timestamps, utc=True):
        if getattr(ts, "tzinfo", None) is not None:
            run_times.append(ts.tz_convert("UTC").tz_localize(None))
        else:
            run_times.append(ts)
    if run_step_hours > 1:
        run_times = run_times[::run_step_hours]
    print(f"[nwp_fetch] Model={model}, product={product}, run count={len(run_times)}")
    print("[nwp_fetch] Extracting CAPE/CIN/PWAT/shear/SRH/LI/LCL at leads f=3..6")

    station_count = int(stations["station_id"].nunique())
    existing_agg: Optional[pd.DataFrame] = None
    completed_timestamps = set()
    if resume and output_path.exists():
        existing_agg = pd.read_parquet(output_path)
        if not existing_agg.empty:
            existing_agg["timestamp"] = pd.to_datetime(existing_agg["timestamp"], utc=True)
            existing_agg = existing_agg[existing_agg["station_id"].isin(stations["station_id"])].copy()
            if start_utc is not None:
                existing_agg = existing_agg[existing_agg["timestamp"] >= start_utc]
            if end_utc is not None:
                existing_agg = existing_agg[existing_agg["timestamp"] <= end_utc]
            timestamp_station_counts = existing_agg.groupby("timestamp")["station_id"].nunique()
            completed_timestamps = set(timestamp_station_counts[timestamp_station_counts >= station_count].index)
        print(
            "[nwp_fetch] Resume mode: "
            f"{len(completed_timestamps)} completed timestamps already present in {output_path}"
        )

    if completed_timestamps:
        run_times = [ts for ts in run_times if pd.Timestamp(ts).tz_localize("UTC") not in completed_timestamps]
        print(f"[nwp_fetch] Remaining run count after resume filter: {len(run_times)}")

    rows: List[Dict] = []
    pattern_map = {
        "cape": [r":CAPE:.*surface", r":CAPE:"],
        "cin": [r":CIN:.*surface", r":CIN:"],
        "pwat": [r":PWAT:.*entire atmosphere", r":PWAT:"],
        "srh03": [r":HLCY:3000-0 m above ground", r":HLCY:0-3000 m above ground", r":HLCY:"],
        "li": [r":LFTX:surface", r":LFTX:"],
        "lcl": [r":LCL:.*", r":HGT:cloud base", r":LCL:"],
        "u500": [r":UGRD:500 mb"],
        "v500": [r":VGRD:500 mb"],
        "u1000": [r":UGRD:1000 mb", r":UGRD:975 mb", r":UGRD:950 mb"],
        "v1000": [r":VGRD:1000 mb", r":VGRD:975 mb", r":VGRD:950 mb"],
        "shear06_direct": [r":.*SHEAR:0-6000 m", r":.*BULK SHEAR:0-6 km", r":SHEAR:"],
    }

    def _flush_rows(buffer: List[Dict], current_agg: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
        if not buffer:
            return current_agg

        lead_df = pd.DataFrame(buffer)
        agg_new = (
            lead_df.groupby(["station_id", "timestamp"], as_index=False)
            .agg(
                nwp_cape_f3_6_max=("nwp_cape", "max"),
                nwp_cin_f3_6_max=("nwp_cin", "max"),
                nwp_pwat_f3_6_max=("nwp_pwat", "max"),
                nwp_shear06_f3_6_max=("nwp_shear06", "max"),
                nwp_srh03_f3_6_max=("nwp_srh03", "max"),
                nwp_li_f3_6_min=("nwp_li", "min"),
                nwp_lcl_f3_6_min=("nwp_lcl", "min"),
                nwp_available_leads=("lead_hour", "nunique"),
            )
            .sort_values(["station_id", "timestamp"])
        )

        if current_agg is not None and not current_agg.empty:
            combined = pd.concat([current_agg, agg_new], ignore_index=True)
            combined["timestamp"] = pd.to_datetime(combined["timestamp"], utc=True)
            combined = (
                combined.sort_values(["station_id", "timestamp"])
                .drop_duplicates(subset=["station_id", "timestamp"], keep="last")
                .reset_index(drop=True)
            )
        else:
            combined = agg_new.reset_index(drop=True)

        combined.to_parquet(output_path, index=False)
        print(f"[nwp_fetch] Checkpoint saved: {output_path} ({len(combined)} station-hours)")
        buffer.clear()
        return combined

    for i, run_time in enumerate(run_times, start=1):
        if i % 10 == 0 or i == 1 or i == len(run_times):
            print(f"[nwp_fetch] run {i}/{len(run_times)}: {run_time}")

        for fxx in [3, 4, 5, 6]:
            try:
                H = Herbie(
                    run_time,
                    model=model,
                    product=product,
                    fxx=fxx,
                    save_dir=str(cache_dir),
                    overwrite=False,
                    verbose=False,
                )
            except Exception as exc:
                print(f"[nwp_fetch] skip run={run_time} f{fxx:02d}: {type(exc).__name__}: {exc}")
                continue

            feature_station_values: Dict[str, pd.Series] = {}
            for feat, patterns in pattern_map.items():
                da, _, _ = _herbie_try_load_first_da(H, patterns)
                if da is None:
                    continue
                try:
                    feature_station_values[feat] = _sample_nearest_station_values(da, stations)
                except Exception:
                    continue

            if "shear06_direct" not in feature_station_values:
                if all(k in feature_station_values for k in ["u500", "v500", "u1000", "v1000"]):
                    u500 = feature_station_values["u500"]
                    v500 = feature_station_values["v500"]
                    u1000 = feature_station_values["u1000"]
                    v1000 = feature_station_values["v1000"]
                    feature_station_values["shear06_direct"] = np.sqrt((u500 - u1000) ** 2 + (v500 - v1000) ** 2)

            run_time_utc = pd.Timestamp(run_time).tz_localize("UTC")
            valid_time = run_time_utc + pd.Timedelta(hours=fxx)
            for sid in stations["station_id"]:
                rows.append(
                    {
                        "station_id": sid,
                        "timestamp": run_time_utc,
                        "valid_time": valid_time,
                        "lead_hour": int(fxx),
                        "nwp_cape": float(feature_station_values.get("cape", pd.Series()).get(sid, np.nan)),
                        "nwp_cin": float(feature_station_values.get("cin", pd.Series()).get(sid, np.nan)),
                        "nwp_pwat": float(feature_station_values.get("pwat", pd.Series()).get(sid, np.nan)),
                        "nwp_srh03": float(feature_station_values.get("srh03", pd.Series()).get(sid, np.nan)),
                        "nwp_li": float(feature_station_values.get("li", pd.Series()).get(sid, np.nan)),
                        "nwp_lcl": float(feature_station_values.get("lcl", pd.Series()).get(sid, np.nan)),
                        "nwp_shear06": float(feature_station_values.get("shear06_direct", pd.Series()).get(sid, np.nan)),
                    }
                )

        if save_every_runs is not None and save_every_runs > 0 and i % save_every_runs == 0:
            existing_agg = _flush_rows(rows, existing_agg)

    existing_agg = _flush_rows(rows, existing_agg)

    if existing_agg is None or existing_agg.empty:
        raise RuntimeError(
            "No NWP rows were produced. Check network access, model/product availability, "
            "and variable pattern compatibility."
        )

    print(f"[nwp_fetch] Saved station-hour NWP features: {output_path}")
    return existing_agg


def join_nwp_features(
    prepared_df: pd.DataFrame,
    nwp_df: pd.DataFrame,
    tolerance_hours: int = 0,
) -> pd.DataFrame:
    left = prepared_df.copy()
    right = nwp_df.copy()
    left["timestamp"] = pd.to_datetime(left["timestamp"], utc=True)
    right["timestamp"] = pd.to_datetime(right["timestamp"], utc=True)
    if tolerance_hours <= 0:
        return left.merge(right, on=["station_id", "timestamp"], how="left")

    joined_parts: List[pd.DataFrame] = []
    tolerance = pd.Timedelta(hours=tolerance_hours)
    nwp_feature_cols = [c for c in right.columns if c not in {"station_id", "timestamp"}]
    for station_id, left_station in left.groupby("station_id", sort=False):
        right_station = right[right["station_id"] == station_id].copy()
        left_station = left_station.sort_values("timestamp").copy()
        if right_station.empty:
            for col in nwp_feature_cols:
                left_station[col] = np.nan
            joined_parts.append(left_station)
            continue

        merged = pd.merge_asof(
            left_station,
            right_station.sort_values("timestamp").drop(columns=["station_id"]),
            on="timestamp",
            direction="backward",
            tolerance=tolerance,
        )
        merged["station_id"] = station_id
        joined_parts.append(merged)

    return pd.concat(joined_parts, ignore_index=True)


def split_time_blocks(
    df: pd.DataFrame,
    holdout_days: int,
    fit_fraction: float,
    cal_fraction: float,
) -> Dict[str, pd.DataFrame]:
    df = df.sort_values(["timestamp", "station_id"]).reset_index(drop=True)
    max_ts = df["timestamp"].max()
    test_start = max_ts - pd.Timedelta(days=holdout_days) + pd.Timedelta(hours=1)
    test_mask = df["timestamp"] >= test_start

    train_dev = df[~test_mask].copy()
    test = df[test_mask].copy()

    train_times = np.array(sorted(train_dev["timestamp"].drop_duplicates().tolist()))
    if len(train_times) < 10:
        raise ValueError("Not enough pre-holdout timestamps for fit/cal/tune split.")

    fit_end_idx = max(1, int(len(train_times) * fit_fraction))
    cal_end_idx = max(fit_end_idx + 1, int(len(train_times) * (fit_fraction + cal_fraction)))
    fit_end_ts = train_times[min(fit_end_idx - 1, len(train_times) - 1)]
    cal_end_ts = train_times[min(cal_end_idx - 1, len(train_times) - 1)]

    fit = train_dev[train_dev["timestamp"] <= fit_end_ts].copy()
    cal = train_dev[(train_dev["timestamp"] > fit_end_ts) & (train_dev["timestamp"] <= cal_end_ts)].copy()
    tune = train_dev[train_dev["timestamp"] > cal_end_ts].copy()

    if fit.empty or cal.empty or tune.empty or test.empty:
        raise ValueError(
            f"Invalid split sizes: fit={len(fit)}, cal={len(cal)}, tune={len(tune)}, test={len(test)}"
        )

    return {
        "fit": fit,
        "cal": cal,
        "tune": tune,
        "test": test,
        "test_start": pd.Timestamp(test_start),
    }


def build_base_xgb_pipeline(y_fit: np.ndarray) -> Pipeline:
    n_pos = int((y_fit == 1).sum())
    n_neg = int((y_fit == 0).sum())
    scale_pos_weight = (n_neg / n_pos) if n_pos > 0 else 1.0

    model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        scale_pos_weight=scale_pos_weight,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        gamma=0.2,
        reg_alpha=0.3,
        reg_lambda=1.5,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        eval_metric="logloss",
    )
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("classifier", model)])


class IsotonicCalibratedModel:
    """
    Thin wrapper: base_model predicts raw probability, isotonic maps to calibrated p.
    """

    def __init__(self, base_model: Pipeline, isotonic: IsotonicRegression):
        self.base_model = base_model
        self.isotonic = isotonic

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raw = self.base_model.predict_proba(X)[:, 1]
        cal = self.isotonic.predict(raw)
        cal = np.clip(cal, 0.0, 1.0)
        return np.column_stack([1.0 - cal, cal])

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= threshold).astype(np.int8)


def fit_calibrated_model(
    fit_df: pd.DataFrame,
    cal_df: pd.DataFrame,
    feature_cols: Sequence[str],
    label_col: str,
) -> IsotonicCalibratedModel:
    X_fit = fit_df[list(feature_cols)].to_numpy(dtype=float)
    y_fit = fit_df[label_col].to_numpy(dtype=np.int8)
    X_cal = cal_df[list(feature_cols)].to_numpy(dtype=float)
    y_cal = cal_df[label_col].to_numpy(dtype=np.int8)

    base = build_base_xgb_pipeline(y_fit)
    base.fit(X_fit, y_fit)
    cal_raw = base.predict_proba(X_cal)[:, 1]

    isotonic = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    isotonic.fit(cal_raw, y_cal)
    return IsotonicCalibratedModel(base, isotonic)


def confusion_from_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[int, int, int, int]:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return int(tp), int(fp), int(fn), int(tn)


def compute_hourly_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> Dict[str, float]:
    y_pred = (y_prob >= threshold).astype(np.int8)
    tp, fp, fn, tn = confusion_from_predictions(y_true, y_pred)
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    far = fp / (tp + fp) if (tp + fp) else 0.0
    csi = tp / (tp + fp + fn) if (tp + fp + fn) else 0.0
    pr_auc = float(average_precision_score(y_true, y_prob))
    warning_rate = float(y_pred.mean())
    return {
        "threshold": float(threshold),
        "pr_auc": pr_auc,
        "recall_pod": float(recall),
        "precision_vs_reports": float(precision),
        "fpr": float(fpr),
        "far": float(far),
        "csi": float(csi),
        "warning_rate": warning_rate,
        "warnings_per_day": warning_rate * HOURS_IN_DAY,
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def precision_at_or_above_recall(y_true: np.ndarray, y_prob: np.ndarray, recall_target: float) -> Dict[str, float]:
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    mask = recall >= recall_target
    if not np.any(mask):
        return {
            "precision_at_recall_target": 0.0,
            "threshold_for_precision_at_recall_target": np.nan,
        }
    best_idx = np.where(mask)[0][np.argmax(precision[mask])]
    th = thresholds[best_idx] if best_idx < len(thresholds) else np.nan
    return {
        "precision_at_recall_target": float(precision[best_idx]),
        "threshold_for_precision_at_recall_target": float(th) if not np.isnan(th) else np.nan,
    }


def threshold_search(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    recall_target: float,
    grid_size: int = 500,
) -> Tuple[float, pd.DataFrame]:
    quantiles = np.linspace(0.0, 1.0, grid_size)
    thresholds = np.unique(np.quantile(y_prob, quantiles))
    rows = []
    for th in thresholds:
        rows.append(compute_hourly_metrics(y_true, y_prob, float(th)))
    table = pd.DataFrame(rows).sort_values("threshold").reset_index(drop=True)

    candidates = table[table["recall_pod"] >= recall_target].copy()
    if not candidates.empty:
        candidates = candidates.sort_values(
            ["far", "warnings_per_day", "precision_vs_reports"],
            ascending=[True, True, False],
        )
        return float(candidates.iloc[0]["threshold"]), table

    table = table.copy()
    table["recall_gap"] = (table["recall_pod"] - recall_target).abs()
    table = table.sort_values(["recall_gap", "far", "warnings_per_day"], ascending=[True, True, True])
    best = float(table.iloc[0]["threshold"])
    return best, table.drop(columns=["recall_gap"], errors="ignore")


def build_alert_windows_hysteresis(
    timestamps: pd.Series,
    probs: np.ndarray,
    tau_on: float,
    tau_off: float,
    min_consecutive_on: int = 1,
    cooldown_hours: int = 0,
    max_alert_duration_hours: int = 0,
    reconfirm_within_hours: int = 0,
) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
    windows: List[Tuple[pd.Timestamp, pd.Timestamp]] = []
    active = False
    start_ts: Optional[pd.Timestamp] = None
    last_reconfirm_ts: Optional[pd.Timestamp] = None
    pending_count = 0
    cooldown_until: Optional[pd.Timestamp] = None
    prev_ts: Optional[pd.Timestamp] = None
    min_consecutive_on = max(1, int(min_consecutive_on))
    cooldown_delta = pd.Timedelta(hours=max(0, int(cooldown_hours)))
    max_duration_hours = max(0, int(max_alert_duration_hours))
    reconfirm_delta = pd.Timedelta(hours=max(0, int(reconfirm_within_hours)))

    for ts, p in zip(timestamps.tolist(), probs.tolist()):
        if prev_ts is not None and (ts - prev_ts) > pd.Timedelta(hours=1):
            pending_count = 0
        prev_ts = ts

        if active:
            # Hard cap: do not let one alert stay on indefinitely.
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

            # Re-confirmation: if the signal never gets back above tau_on within the
            # allowed interval, end the alert instead of letting hysteresis keep it alive.
            if (
                active
                and reconfirm_delta > pd.Timedelta(0)
                and last_reconfirm_ts is not None
                and ts >= last_reconfirm_ts + reconfirm_delta
            ):
                end_ts = ts - pd.Timedelta(hours=1)
                windows.append((start_ts, end_ts))
                active = False
                start_ts = None
                last_reconfirm_ts = None
                pending_count = 0
                cooldown_until = ts + cooldown_delta if cooldown_delta > pd.Timedelta(0) else None

            if p < tau_off:
                if active:
                    end_ts = ts - pd.Timedelta(hours=1)
                    windows.append((start_ts, end_ts))
                    active = False
                    start_ts = None
                    last_reconfirm_ts = None
                    pending_count = 0
                    cooldown_until = ts + cooldown_delta if cooldown_delta > pd.Timedelta(0) else None
            if active:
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


def merge_windows(
    windows: List[Tuple[pd.Timestamp, pd.Timestamp]],
    max_gap_hours: int,
) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
    if not windows:
        return []
    windows = sorted(windows, key=lambda x: x[0])
    merged = [windows[0]]
    max_gap = pd.Timedelta(hours=max_gap_hours)

    for start, end in windows[1:]:
        cur_start, cur_end = merged[-1]
        if start <= cur_end + max_gap:
            merged[-1] = (cur_start, max(cur_end, end))
        else:
            merged.append((start, end))
    return merged


def build_positive_episodes(
    timestamps: pd.Series,
    y_true: np.ndarray,
    max_gap_hours: int,
) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
    windows: List[Tuple[pd.Timestamp, pd.Timestamp]] = []
    active = False
    start_ts: Optional[pd.Timestamp] = None
    last_pos: Optional[pd.Timestamp] = None
    max_gap = pd.Timedelta(hours=max_gap_hours)

    for ts, y in zip(timestamps.tolist(), y_true.tolist()):
        if y == 1:
            if not active:
                active = True
                start_ts = ts
                last_pos = ts
            else:
                if (ts - last_pos) <= max_gap:
                    last_pos = ts
                else:
                    windows.append((start_ts, last_pos))
                    start_ts = ts
                    last_pos = ts
        else:
            if active and last_pos is not None and (ts - last_pos) > max_gap:
                windows.append((start_ts, last_pos))
                active = False
                start_ts = None
                last_pos = None

    if active and start_ts is not None and last_pos is not None:
        windows.append((start_ts, last_pos))

    return windows


def window_overlap(a: Tuple[pd.Timestamp, pd.Timestamp], b: Tuple[pd.Timestamp, pd.Timestamp]) -> bool:
    return a[0] <= b[1] and a[1] >= b[0]


def evaluate_event_metrics(
    pred_df: pd.DataFrame,
    threshold: float,
    tau_on: Optional[float],
    tau_off: Optional[float],
    alert_merge_gap_h: int,
    episode_merge_gap_h: int,
    event_min_lead_h: int = 3,
    event_max_lead_h: int = 6,
    min_consecutive_on: int = 1,
    cooldown_hours: int = 0,
    max_alert_duration_hours: int = 0,
    reconfirm_within_hours: int = 0,
) -> Dict[str, float]:
    if tau_on is None:
        tau_on = threshold
    if tau_off is None:
        tau_off = max(0.0, tau_on * 0.6)
    if tau_off > tau_on:
        raise ValueError("tau_off must be <= tau_on for hysteresis.")

    total_station_hours = float(len(pred_df))
    total_station_days = total_station_hours / HOURS_IN_DAY if total_station_hours > 0 else 0.0

    all_alert_windows: Dict[str, List[Tuple[pd.Timestamp, pd.Timestamp]]] = {}
    all_episode_windows: Dict[str, List[Tuple[pd.Timestamp, pd.Timestamp]]] = {}

    for station_id, g in pred_df.groupby("station_id", sort=True):
        g = g.sort_values("timestamp")
        alerts = build_alert_windows_hysteresis(
            g["timestamp"],
            g["probability"].to_numpy(),
            tau_on,
            tau_off,
            min_consecutive_on=min_consecutive_on,
            cooldown_hours=cooldown_hours,
            max_alert_duration_hours=max_alert_duration_hours,
            reconfirm_within_hours=reconfirm_within_hours,
        )
        alerts = merge_windows(alerts, alert_merge_gap_h)
        episodes = build_positive_episodes(
            g["timestamp"], g["y_true"].to_numpy(dtype=np.int8), max_gap_hours=episode_merge_gap_h
        )
        all_alert_windows[station_id] = alerts
        all_episode_windows[station_id] = episodes

    total_events = 0
    hits = 0
    lead_times: List[float] = []
    true_alerts = 0
    false_alerts = 0
    durations_h: List[float] = []
    total_alert_hours = 0
    false_alert_hours = 0
    true_alert_hours = 0

    for station_id in sorted(all_alert_windows.keys()):
        alerts = all_alert_windows[station_id]
        episodes = all_episode_windows.get(station_id, [])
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
                if window_overlap(alert, pre_win):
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
            overlaps_any = any(window_overlap(alert, pw) for _, pw in pre_windows)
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

    event_hit_rate = hits / total_events if total_events else 0.0
    mean_lead_h = float(np.mean(lead_times)) if lead_times else np.nan
    mean_alert_duration_h = float(np.mean(durations_h)) if durations_h else np.nan
    false_alerts_per_day = (false_alerts / total_station_days) if total_station_days else np.nan
    alert_windows_per_day = ((true_alerts + false_alerts) / total_station_days) if total_station_days else np.nan
    alert_hours_per_day = (total_alert_hours / total_station_days) if total_station_days else np.nan
    false_alert_hours_per_day = (false_alert_hours / total_station_days) if total_station_days else np.nan
    true_alert_hours_per_day = (true_alert_hours / total_station_days) if total_station_days else np.nan
    alert_active_fraction = (total_alert_hours / total_station_hours) if total_station_hours else np.nan

    return {
        "tau_on": float(tau_on),
        "tau_off": float(tau_off),
        "min_consecutive_on": int(min_consecutive_on),
        "cooldown_hours": int(cooldown_hours),
        "max_alert_duration_hours": int(max_alert_duration_hours),
        "reconfirm_within_hours": int(reconfirm_within_hours),
        "event_hit_rate": float(event_hit_rate),
        "event_hits": int(hits),
        "event_total": int(total_events),
        "false_alert_windows": int(false_alerts),
        "true_alert_windows": int(true_alerts),
        "false_alerts_per_day": float(false_alerts_per_day),
        "alert_windows_per_day": float(alert_windows_per_day),
        "alert_hours_per_day": float(alert_hours_per_day),
        "true_alert_hours_per_day": float(true_alert_hours_per_day),
        "false_alert_hours_per_day": float(false_alert_hours_per_day),
        "alert_active_fraction": float(alert_active_fraction),
        "mean_lead_time_hours": float(mean_lead_h) if not np.isnan(mean_lead_h) else np.nan,
        "mean_alert_duration_hours": float(mean_alert_duration_h) if not np.isnan(mean_alert_duration_h) else np.nan,
    }


def plot_pr_curve(y_true: np.ndarray, y_prob: np.ndarray, threshold: float, out_path: Path, title: str) -> None:
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    y_pred = (y_prob >= threshold).astype(np.int8)
    tp, fp, fn, tn = confusion_from_predictions(y_true, y_pred)
    point_recall = tp / (tp + fn) if (tp + fn) else 0.0
    point_precision = tp / (tp + fp) if (tp + fp) else 0.0

    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, label=f"PR-AUC={pr_auc:.4f}", linewidth=2)
    plt.scatter([point_recall], [point_precision], color="red", label=f"th={threshold:.3f}", zorder=3)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.legend()
    ensure_dir(out_path.parent)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def run_single_experiment(
    dataset: pd.DataFrame,
    feature_cols: Sequence[str],
    label_col: str,
    config: ModelConfig,
    experiment_name: str,
    run_dir: Path,
) -> Dict:
    blocks = split_time_blocks(
        dataset,
        holdout_days=config.holdout_days,
        fit_fraction=config.fit_fraction,
        cal_fraction=config.cal_fraction,
    )
    fit_df = blocks["fit"]
    cal_df = blocks["cal"]
    tune_df = blocks["tune"]
    test_df = blocks["test"]
    test_start = blocks["test_start"]

    test_duration_days = (
        (test_df["timestamp"].max() - test_df["timestamp"].min()).total_seconds() / 3600.0 / 24.0
        if not test_df.empty
        else np.nan
    )

    model = fit_calibrated_model(fit_df, cal_df, feature_cols, label_col)

    X_tune = tune_df[list(feature_cols)].to_numpy(dtype=float)
    y_tune = tune_df[label_col].to_numpy(dtype=np.int8)
    p_tune = model.predict_proba(X_tune)[:, 1]
    best_threshold, threshold_table = threshold_search(
        y_tune, p_tune, recall_target=config.recall_target, grid_size=config.threshold_grid_size
    )

    X_test = test_df[list(feature_cols)].to_numpy(dtype=float)
    y_test = test_df[label_col].to_numpy(dtype=np.int8)
    p_test = model.predict_proba(X_test)[:, 1]

    hourly = compute_hourly_metrics(y_test, p_test, best_threshold)
    hourly.update(precision_at_or_above_recall(y_test, p_test, config.recall_target))

    pred_df = test_df[["station_id", "timestamp"]].copy()
    pred_df["y_true"] = y_test
    pred_df["probability"] = p_test

    event_metrics = evaluate_event_metrics(
        pred_df,
        threshold=best_threshold,
        tau_on=config.tau_on,
        tau_off=config.tau_off,
        alert_merge_gap_h=config.alert_merge_gap_hours,
        episode_merge_gap_h=config.episode_merge_gap_hours,
        event_min_lead_h=config.event_window_min_lead_h,
        event_max_lead_h=config.event_window_max_lead_h,
    )

    ensure_dir(run_dir)
    threshold_table.to_csv(run_dir / f"{experiment_name}_threshold_table.csv", index=False)
    plot_pr_curve(
        y_test,
        p_test,
        threshold=best_threshold,
        out_path=run_dir / f"{experiment_name}_pr_curve.png",
        title=f"{experiment_name} PR Curve (Test)",
    )

    model_out = {
        "base_model": model.base_model,
        "isotonic": model.isotonic,
        "feature_cols": list(feature_cols),
        "threshold": float(best_threshold),
        "experiment_name": experiment_name,
        "test_start_utc": str(test_start),
    }
    joblib.dump(model_out, run_dir / f"{experiment_name}_model.joblib")

    metrics_payload = {
        "experiment": experiment_name,
        "feature_count": len(feature_cols),
        "split_sizes": {
            "fit_rows": int(len(fit_df)),
            "cal_rows": int(len(cal_df)),
            "tune_rows": int(len(tune_df)),
            "test_rows": int(len(test_df)),
        },
        "test_start_utc": str(test_start),
        "test_duration_days": float(test_duration_days),
        "threshold": float(best_threshold),
        "hourly_metrics": hourly,
        "event_metrics": event_metrics,
    }
    save_json(run_dir / f"{experiment_name}_metrics.json", metrics_payload)

    pred_export = pred_df.copy()
    pred_export["prediction"] = (pred_export["probability"] >= best_threshold).astype(np.int8)
    pred_export.to_parquet(run_dir / f"{experiment_name}_test_predictions.parquet", index=False)

    return metrics_payload


def analyze_reported_false_positives(
    test_df: pd.DataFrame,
    probabilities: np.ndarray,
    threshold: float,
    nwp_feature_cols: Sequence[str],
    label_col: str,
    output_csv: Path,
    sample_n: int = 400,
) -> Dict:
    """
    Analyze predicted positives that are false vs Storm Events labels.
    Reports severe-environment proxy coincidence as underreporting evidence.
    """
    if not nwp_feature_cols:
        return {"status": "skipped", "reason": "no_nwp_features"}

    df = test_df.copy()
    df["probability"] = probabilities
    df["predicted_positive"] = (df["probability"] >= threshold).astype(np.int8)
    df["false_vs_reports"] = ((df["predicted_positive"] == 1) & (df[label_col] == 0)).astype(np.int8)

    fp = df[df["false_vs_reports"] == 1].copy()
    if fp.empty:
        return {"status": "skipped", "reason": "no_false_positives"}

    pos = df[df[label_col] == 1].copy()
    if pos.empty:
        return {"status": "skipped", "reason": "no_positive_reference_for_proxy_thresholds"}

    thresholds = {}
    for col in nwp_feature_cols:
        if col in df.columns:
            thresholds[col] = float(pos[col].quantile(0.75))

    sample = fp.sample(n=min(sample_n, len(fp)), random_state=RANDOM_SEED).copy()
    proxy_flags = []
    for _, row in sample.iterrows():
        high_cape = (
            row.get("nwp_cape_f3_6_max", np.nan) >= thresholds.get("nwp_cape_f3_6_max", np.inf)
            if np.isfinite(row.get("nwp_cape_f3_6_max", np.nan))
            else False
        )
        high_shear = (
            row.get("nwp_shear06_f3_6_max", np.nan) >= thresholds.get("nwp_shear06_f3_6_max", np.inf)
            if np.isfinite(row.get("nwp_shear06_f3_6_max", np.nan))
            else False
        )
        high_srh = (
            row.get("nwp_srh03_f3_6_max", np.nan) >= thresholds.get("nwp_srh03_f3_6_max", np.inf)
            if np.isfinite(row.get("nwp_srh03_f3_6_max", np.nan))
            else False
        )
        low_li = (
            row.get("nwp_li_f3_6_min", np.nan) <= thresholds.get("nwp_li_f3_6_min", -np.inf)
            if np.isfinite(row.get("nwp_li_f3_6_min", np.nan))
            else False
        )
        proxy_high_env = bool((high_cape and high_shear) or high_srh or low_li)
        proxy_flags.append((high_cape, high_shear, high_srh, low_li, proxy_high_env))

    sample["proxy_high_cape"] = [x[0] for x in proxy_flags]
    sample["proxy_high_shear"] = [x[1] for x in proxy_flags]
    sample["proxy_high_srh"] = [x[2] for x in proxy_flags]
    sample["proxy_low_li"] = [x[3] for x in proxy_flags]
    sample["proxy_high_severe_environment"] = [x[4] for x in proxy_flags]

    keep_cols = [
        "station_id",
        "timestamp",
        "probability",
        label_col,
        "nwp_cape_f3_6_max",
        "nwp_cin_f3_6_max",
        "nwp_pwat_f3_6_max",
        "nwp_shear06_f3_6_max",
        "nwp_srh03_f3_6_max",
        "nwp_li_f3_6_min",
        "nwp_lcl_f3_6_min",
        "proxy_high_cape",
        "proxy_high_shear",
        "proxy_high_srh",
        "proxy_low_li",
        "proxy_high_severe_environment",
    ]
    keep_cols = [c for c in keep_cols if c in sample.columns]
    ensure_dir(output_csv.parent)
    sample[keep_cols].to_csv(output_csv, index=False)

    high_env_fraction = float(sample["proxy_high_severe_environment"].mean()) if len(sample) else np.nan
    return {
        "status": "ok",
        "sampled_false_positive_rows": int(len(sample)),
        "false_positive_rows_total": int(len(fp)),
        "proxy_high_env_fraction_in_sample": high_env_fraction,
        "proxy_thresholds_q75_from_positive_labels": thresholds,
        "note": (
            "This is evidence that some 'false positives vs Storm Events reports' occur in severe "
            "environments, consistent with underreporting. This is not a replacement precision metric."
        ),
        "sample_csv": str(output_csv),
    }


def detect_label_column(dataset: pd.DataFrame, explicit: Optional[str] = None) -> str:
    if explicit:
        if explicit not in dataset.columns:
            raise ValueError(f"Requested label column '{explicit}' not found in dataset.")
        return explicit

    preferred = ["label_any_storm_3to6h_100km", "label_severe_3to6h_100km"]
    for col in preferred:
        if col in dataset.columns:
            return col

    candidates = [c for c in dataset.columns if c.startswith("label_")]
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise ValueError("No label column found. Expected a column like label_*.")
    raise ValueError(f"Multiple label columns found. Please pass --label-col. Found: {candidates}")


def train_eval_stage(
    prepared_path: Path = PREPARED_SURFACE_PATH,
    nwp_path: Optional[Path] = None,
    run_dir: Optional[Path] = None,
    config: Optional[ModelConfig] = None,
    label_col: Optional[str] = None,
    nwp_join_tolerance_hours: int = 0,
) -> Dict:
    if config is None:
        config = ModelConfig()
    if run_dir is None:
        run_dir = ARTIFACT_ROOT / "latest_run"
    ensure_dir(run_dir)

    dataset = pd.read_parquet(prepared_path)
    dataset["timestamp"] = pd.to_datetime(dataset["timestamp"], utc=True)
    label_col = detect_label_column(dataset, explicit=label_col)
    dataset = dataset[dataset[label_col].notna()].copy()
    dataset[label_col] = dataset[label_col].astype(np.int8)
    if dataset.empty:
        raise ValueError(
            f"No rows available after dropping NaN labels in column '{label_col}'. "
            "Check label generation and data availability."
        )

    timestamp_report = verify_timestamp_integrity(dataset[["station_id", "timestamp"]].copy())
    save_json(run_dir / "timestamp_integrity_recheck.json", timestamp_report)

    results: List[Dict] = []

    print("[train_eval] Running baseline surface-only experiment...")
    baseline_metrics = run_single_experiment(
        dataset=dataset,
        feature_cols=SURFACE_FEATURES,
        label_col=label_col,
        config=config,
        experiment_name="baseline_surface",
        run_dir=run_dir,
    )
    results.append(
        {
            "experiment": "baseline_surface",
            "feature_set": "surface",
            **baseline_metrics["hourly_metrics"],
            **baseline_metrics["event_metrics"],
        }
    )

    if nwp_path is not None and nwp_path.exists():
        print("[train_eval] Running +NWP experiment...")
        nwp_df = pd.read_parquet(nwp_path)
        nwp_df["timestamp"] = pd.to_datetime(nwp_df["timestamp"], utc=True)
        nwp_joined = join_nwp_features(dataset, nwp_df, tolerance_hours=nwp_join_tolerance_hours)
        usable_nwp_features = [col for col in NWP_FEATURES if col in nwp_joined.columns and nwp_joined[col].notna().any()]
        dropped_nwp_features = [col for col in NWP_FEATURES if col not in usable_nwp_features]
        if dropped_nwp_features:
            print(f"[train_eval] Dropping all-NaN NWP features: {dropped_nwp_features}")
        feature_cols = SURFACE_FEATURES + usable_nwp_features

        nwp_metrics = run_single_experiment(
            dataset=nwp_joined,
            feature_cols=feature_cols,
            label_col=label_col,
            config=config,
            experiment_name="surface_plus_nwp",
            run_dir=run_dir,
        )
        results.append(
            {
                "experiment": "surface_plus_nwp",
                "feature_set": "surface+nwp",
                **nwp_metrics["hourly_metrics"],
                **nwp_metrics["event_metrics"],
            }
        )

        blocks = split_time_blocks(
            nwp_joined,
            holdout_days=config.holdout_days,
            fit_fraction=config.fit_fraction,
            cal_fraction=config.cal_fraction,
        )
        model = fit_calibrated_model(
            blocks["fit"],
            blocks["cal"],
            feature_cols,
            label_col,
        )
        X_tune = blocks["tune"][feature_cols].to_numpy(dtype=float)
        y_tune = blocks["tune"][label_col].to_numpy(dtype=np.int8)
        p_tune = model.predict_proba(X_tune)[:, 1]
        best_threshold, _ = threshold_search(
            y_tune,
            p_tune,
            recall_target=config.recall_target,
            grid_size=config.threshold_grid_size,
        )
        X_test = blocks["test"][feature_cols].to_numpy(dtype=float)
        p_test = model.predict_proba(X_test)[:, 1]
        fp_report = analyze_reported_false_positives(
            test_df=blocks["test"],
            probabilities=p_test,
            threshold=best_threshold,
            nwp_feature_cols=usable_nwp_features,
            label_col=label_col,
            output_csv=run_dir / "surface_plus_nwp_false_positive_proxy_sample.csv",
            sample_n=500,
        )
        save_json(run_dir / "surface_plus_nwp_false_positive_proxy_report.json", fp_report)
    else:
        print("[train_eval] NWP path not provided or missing; skipping +NWP experiment.")

    comparison = pd.DataFrame(results)
    comparison.to_csv(run_dir / "results_comparison.csv", index=False)
    comparison.to_csv(COMPARISON_TABLE_PATH, index=False)
    (run_dir / "results_comparison.md").write_text(comparison.to_markdown(index=False), encoding="utf-8")

    summary = {
        "config": asdict(config),
        "prepared_path": str(prepared_path),
        "label_column": label_col,
        "nwp_path": str(nwp_path) if nwp_path else None,
        "nwp_join_tolerance_hours": int(nwp_join_tolerance_hours),
        "run_dir": str(run_dir),
        "results_table_csv": str(run_dir / "results_comparison.csv"),
        "results": results,
    }
    save_json(run_dir / "run_summary.json", summary)
    print(f"[train_eval] Done. Comparison table: {run_dir / 'results_comparison.csv'}")
    return summary


def run_all_stage(
    weather_raw_pkl: Path,
    storm_events_csv: Path,
    label_mode: str,
    with_nwp_fetch: bool,
    nwp_model: str,
    nwp_product: str,
    nwp_start: Optional[str],
    nwp_end: Optional[str],
    nwp_max_runs: Optional[int],
    nwp_run_step_hours: int,
    nwp_join_tolerance_hours: int,
    run_dir: Optional[Path],
    config: ModelConfig,
) -> Dict:
    prepared, _, _ = prepare_stage(weather_raw_pkl, storm_events_csv, label_mode=label_mode)
    nwp_path = None
    label_col = "label_severe_3to6h_100km" if label_mode == "severe" else "label_any_storm_3to6h_100km"

    if with_nwp_fetch:
        start_ts = pd.to_datetime(nwp_start, utc=True) if nwp_start else None
        end_ts = pd.to_datetime(nwp_end, utc=True) if nwp_end else None
        nwp_fetch_stage(
            prepared_df=prepared,
            output_path=NWP_FEATURES_PATH,
            model=nwp_model,
            product=nwp_product,
            start_utc=start_ts,
            end_utc=end_ts,
            max_runs=nwp_max_runs,
            run_step_hours=nwp_run_step_hours,
        )
        nwp_path = NWP_FEATURES_PATH
    elif NWP_FEATURES_PATH.exists():
        nwp_path = NWP_FEATURES_PATH

    return train_eval_stage(
        prepared_path=PREPARED_SURFACE_PATH,
        nwp_path=nwp_path,
        run_dir=run_dir,
        config=config,
        label_col=label_col,
        nwp_join_tolerance_hours=nwp_join_tolerance_hours,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Severe weather pipeline")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prepare = sub.add_parser("prepare", help="Prepare hourly dataset and labels")
    p_prepare.add_argument("--weather-raw-pkl", type=Path, default=Path("artifacts/weather_statewide_raw.pkl"))
    p_prepare.add_argument("--storm-events-csv", type=Path, default=Path("storm_events_2020_2024.csv.gz"))
    p_prepare.add_argument("--label-mode", type=str, default="severe", choices=["severe", "any_storm"])
    p_prepare.add_argument("--output", type=Path, default=PREPARED_SURFACE_PATH)
    p_prepare.add_argument("--events-output", type=Path, default=SEVERE_EVENTS_PATH)

    p_nwp = sub.add_parser("nwp_fetch", help="Fetch RAP/HRRR convective predictors via Herbie")
    p_nwp.add_argument("--prepared", type=Path, default=PREPARED_SURFACE_PATH)
    p_nwp.add_argument("--output", type=Path, default=NWP_FEATURES_PATH)
    p_nwp.add_argument("--model", type=str, default="hrrr", choices=["hrrr", "rap"])
    p_nwp.add_argument("--product", type=str, default="sfc")
    p_nwp.add_argument("--start-utc", type=str, default=None)
    p_nwp.add_argument("--end-utc", type=str, default=None)
    p_nwp.add_argument("--max-runs", type=int, default=None)
    p_nwp.add_argument("--cache-dir", type=Path, default=None)
    p_nwp.add_argument("--no-resume", action="store_true")
    p_nwp.add_argument("--save-every-runs", type=int, default=24)
    p_nwp.add_argument("--run-step-hours", type=int, default=1)

    p_train = sub.add_parser("train_eval", help="Train/evaluate baseline and optional +NWP")
    p_train.add_argument("--prepared", type=Path, default=PREPARED_SURFACE_PATH)
    p_train.add_argument("--nwp", type=Path, default=None)
    p_train.add_argument("--label-col", type=str, default=None)
    p_train.add_argument("--run-dir", type=Path, default=ARTIFACT_ROOT / "latest_run")
    p_train.add_argument("--recall-target", type=float, default=0.70)
    p_train.add_argument("--holdout-days", type=int, default=365)
    p_train.add_argument("--fit-fraction", type=float, default=0.70)
    p_train.add_argument("--cal-fraction", type=float, default=0.15)
    p_train.add_argument("--tau-on", type=float, default=None)
    p_train.add_argument("--tau-off", type=float, default=None)
    p_train.add_argument("--alert-merge-gap-hours", type=int, default=2)
    p_train.add_argument("--episode-merge-gap-hours", type=int, default=2)
    p_train.add_argument("--threshold-grid-size", type=int, default=500)
    p_train.add_argument("--nwp-join-tolerance-hours", type=int, default=0)
    p_train.add_argument("--event-window-min-lead-hours", type=int, default=3)
    p_train.add_argument("--event-window-max-lead-hours", type=int, default=6)

    p_all = sub.add_parser("run_all", help="Prepare -> optional NWP fetch -> train/eval")
    p_all.add_argument("--weather-raw-pkl", type=Path, default=Path("artifacts/weather_statewide_raw.pkl"))
    p_all.add_argument("--storm-events-csv", type=Path, default=Path("storm_events_2020_2024.csv.gz"))
    p_all.add_argument("--label-mode", type=str, default="severe", choices=["severe", "any_storm"])
    p_all.add_argument("--with-nwp-fetch", action="store_true")
    p_all.add_argument("--nwp-model", type=str, default="hrrr", choices=["hrrr", "rap"])
    p_all.add_argument("--nwp-product", type=str, default="sfc")
    p_all.add_argument("--nwp-start-utc", type=str, default=None)
    p_all.add_argument("--nwp-end-utc", type=str, default=None)
    p_all.add_argument("--nwp-max-runs", type=int, default=None)
    p_all.add_argument("--nwp-run-step-hours", type=int, default=1)
    p_all.add_argument("--nwp-join-tolerance-hours", type=int, default=0)
    p_all.add_argument("--run-dir", type=Path, default=ARTIFACT_ROOT / "latest_run")
    p_all.add_argument("--recall-target", type=float, default=0.70)
    p_all.add_argument("--holdout-days", type=int, default=365)
    p_all.add_argument("--fit-fraction", type=float, default=0.70)
    p_all.add_argument("--cal-fraction", type=float, default=0.15)
    p_all.add_argument("--tau-on", type=float, default=None)
    p_all.add_argument("--tau-off", type=float, default=None)
    p_all.add_argument("--alert-merge-gap-hours", type=int, default=2)
    p_all.add_argument("--episode-merge-gap-hours", type=int, default=2)
    p_all.add_argument("--threshold-grid-size", type=int, default=500)
    p_all.add_argument("--event-window-min-lead-hours", type=int, default=3)
    p_all.add_argument("--event-window-max-lead-hours", type=int, default=6)

    return parser.parse_args()


def build_config_from_args(args: argparse.Namespace) -> ModelConfig:
    return ModelConfig(
        recall_target=float(args.recall_target),
        holdout_days=int(args.holdout_days),
        fit_fraction=float(args.fit_fraction),
        cal_fraction=float(args.cal_fraction),
        tau_on=args.tau_on if args.tau_on is None else float(args.tau_on),
        tau_off=args.tau_off if args.tau_off is None else float(args.tau_off),
        alert_merge_gap_hours=int(args.alert_merge_gap_hours),
        episode_merge_gap_hours=int(args.episode_merge_gap_hours),
        event_window_min_lead_h=int(args.event_window_min_lead_hours),
        event_window_max_lead_h=int(args.event_window_max_lead_hours),
        threshold_grid_size=int(args.threshold_grid_size),
    )


def main() -> int:
    args = parse_args()
    ensure_dir(ARTIFACT_ROOT)

    if args.cmd == "prepare":
        prepare_stage(
            weather_raw_pkl=args.weather_raw_pkl,
            storm_events_csv=args.storm_events_csv,
            output_path=args.output,
            events_output_path=args.events_output,
            label_mode=args.label_mode,
        )
        return 0

    if args.cmd == "nwp_fetch":
        prepared_df = pd.read_parquet(args.prepared)
        prepared_df["timestamp"] = pd.to_datetime(prepared_df["timestamp"], utc=True)
        start_ts = pd.to_datetime(args.start_utc, utc=True) if args.start_utc else None
        end_ts = pd.to_datetime(args.end_utc, utc=True) if args.end_utc else None
        nwp_fetch_stage(
            prepared_df=prepared_df,
            output_path=args.output,
            model=args.model,
            product=args.product,
            start_utc=start_ts,
            end_utc=end_ts,
            max_runs=args.max_runs,
            cache_dir=args.cache_dir,
            resume=not args.no_resume,
            save_every_runs=args.save_every_runs,
            run_step_hours=int(args.run_step_hours),
        )
        return 0

    if args.cmd == "train_eval":
        config = build_config_from_args(args)
        train_eval_stage(
            prepared_path=args.prepared,
            nwp_path=args.nwp,
            run_dir=args.run_dir,
            config=config,
            label_col=args.label_col,
            nwp_join_tolerance_hours=int(args.nwp_join_tolerance_hours),
        )
        return 0

    if args.cmd == "run_all":
        config = build_config_from_args(args)
        run_all_stage(
            weather_raw_pkl=args.weather_raw_pkl,
            storm_events_csv=args.storm_events_csv,
            label_mode=args.label_mode,
            with_nwp_fetch=bool(args.with_nwp_fetch),
            nwp_model=args.nwp_model,
            nwp_product=args.nwp_product,
            nwp_start=args.nwp_start_utc,
            nwp_end=args.nwp_end_utc,
            nwp_max_runs=args.nwp_max_runs,
            nwp_run_step_hours=int(args.nwp_run_step_hours),
            nwp_join_tolerance_hours=int(args.nwp_join_tolerance_hours),
            run_dir=args.run_dir,
            config=config,
        )
        return 0

    raise ValueError(f"Unknown command: {args.cmd}")


if __name__ == "__main__":
    raise SystemExit(main())
