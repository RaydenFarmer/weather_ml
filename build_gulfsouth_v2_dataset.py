"""
Build a Gulf South V2 dataset for the storm prediction pipeline.

Goals:
1. Expand station coverage beyond Louisiana while keeping the pipeline local-first.
2. Reuse the existing Louisiana raw weather pickle when available.
3. Cache NOAA ISD and Storm Events downloads locally so repeated experiments are faster.

Outputs:
- Station manifest CSV
- Combined raw weather pickle (same schema as artifacts/weather_statewide_raw.pkl)
- Multi-state Storm Events CSV.GZ

Example:
python build_gulfsouth_v2_dataset.py ^
  --weather-output-pkl artifacts/weather_gulfsouth_raw.pkl ^
  --events-output-csv-gz storm_events_gulfsouth_2020_2024.csv.gz ^
  --station-manifest-csv artifacts/gulfsouth_station_manifest.csv ^
  --base-weather-raw-pkl artifacts/weather_statewide_raw.pkl
"""

from __future__ import annotations

import argparse
import gzip
import io
import os
import pickle
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
from ish_parser import ish_parser

from data_collection import LOUISIANA_STATIONS


DEFAULT_START_YEAR = 2020
DEFAULT_END_YEAR = 2024

TARGET_STATES = ("LA", "MS", "AL", "AR", "TX", "FL")
STATE_NAME_MAP = {
    "LA": "LOUISIANA",
    "MS": "MISSISSIPPI",
    "AL": "ALABAMA",
    "AR": "ARKANSAS",
    "TX": "TEXAS",
    "FL": "FLORIDA",
}

# Keep the region focused. Texas and Florida are clipped to Gulf-adjacent zones.
BOUNDS = {
    "LA": {"lat_min": 28.0, "lat_max": 34.5, "lon_min": -94.5, "lon_max": -88.5},
    "MS": {"lat_min": 29.0, "lat_max": 35.5, "lon_min": -91.0, "lon_max": -88.0},
    "AL": {"lat_min": 29.5, "lat_max": 35.5, "lon_min": -89.5, "lon_max": -84.5},
    "AR": {"lat_min": 32.5, "lat_max": 36.6, "lon_min": -95.5, "lon_max": -89.5},
    "TX": {"lat_min": 27.0, "lat_max": 34.5, "lon_min": -96.5, "lon_max": -93.0},
    "FL": {"lat_min": 29.0, "lat_max": 31.5, "lon_min": -88.2, "lon_max": -82.5},
}

STATE_QUOTAS = {
    "LA": len(LOUISIANA_STATIONS),
    "MS": 6,
    "AL": 6,
    "AR": 5,
    "TX": 8,
    "FL": 5,
}

NAME_PENALTY_PATTERNS = (
    "AFB",
    "AIR FORCE",
    "ARMY",
    "HELIPORT",
    "NAVAL",
    "OIL PLATFORM",
    "RANGE",
    "GUNNERY",
    "AHP",
    "WHITEHOUSE NAVAL",
    "FORT RUCKER",
    "AIRFIELD",
)


@dataclass(frozen=True)
class StationRecord:
    station_id: str
    lat: float
    lon: float
    elevation_m: float
    station_name: str
    state: str
    icao: str


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    lat1_rad = np.radians(lat1)
    lon1_rad = np.radians(lon1)
    lat2_rad = np.radians(lat2)
    lon2_rad = np.radians(lon2)
    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))
    return float(r * c)


def station_name_score(name: str) -> int:
    s = name.upper()
    if any(pat in s for pat in NAME_PENALTY_PATTERNS):
        return -100

    score = 0
    if "INTERNATIONAL" in s or " INTL" in s:
        score += 6
    if "REGIONAL" in s:
        score += 5
    if "MUNICIPAL" in s or " MUNI" in s:
        score += 4
    if "AIRPORT" in s or " ARPT" in s:
        score += 3
    if "FIELD" in s:
        score += 2
    if "COUNTY" in s:
        score += 1
    return score


def load_isd_history(cache_dir: Path) -> pd.DataFrame:
    ensure_dir(cache_dir)
    local_path = cache_dir / "isd-history.csv"
    if not local_path.exists():
        url = "https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv"
        print(f"[stations] downloading {url}")
        urllib.request.urlretrieve(url, local_path)
    df = pd.read_csv(local_path)
    df["BEGIN"] = pd.to_datetime(df["BEGIN"], format="%Y%m%d", errors="coerce")
    df["END"] = pd.to_datetime(df["END"], format="%Y%m%d", errors="coerce")
    return df


def build_existing_louisiana_manifest() -> List[StationRecord]:
    records = []
    for station_id, lat, lon, elevation_m, station_name in LOUISIANA_STATIONS:
        records.append(
            StationRecord(
                station_id=station_id,
                lat=float(lat),
                lon=float(lon),
                elevation_m=float(elevation_m),
                station_name=station_name,
                state="LA",
                icao="",
            )
        )
    return records


def filter_candidate_stations(history: pd.DataFrame) -> pd.DataFrame:
    df = history.copy()
    df = df[df["CTRY"] == "US"].copy()
    df = df[df["STATE"].isin(TARGET_STATES)].copy()
    df = df[(df["BEGIN"] <= pd.Timestamp(f"{DEFAULT_START_YEAR}-01-01")) & (df["END"] >= pd.Timestamp(f"{DEFAULT_END_YEAR}-12-31"))].copy()
    df = df[df["LAT"].notna() & df["LON"].notna()].copy()
    df = df[df["ICAO"].astype(str).str.strip() != ""].copy()
    df = df[df["USAF"].astype(str).str.fullmatch(r"\d{6}")].copy()
    df = df[df["WBAN"].astype(str).str.fullmatch(r"\d{5}")].copy()

    keep_mask = []
    for _, row in df.iterrows():
        state = row["STATE"]
        bounds = BOUNDS[state]
        lat = float(row["LAT"])
        lon = float(row["LON"])
        if not (bounds["lat_min"] <= lat <= bounds["lat_max"] and bounds["lon_min"] <= lon <= bounds["lon_max"]):
            keep_mask.append(False)
            continue
        if station_name_score(str(row["STATION NAME"])) < 0:
            keep_mask.append(False)
            continue
        keep_mask.append(True)
    df = df.loc[keep_mask].copy() if keep_mask else df.iloc[0:0].copy()
    df["score"] = df["STATION NAME"].astype(str).map(station_name_score)
    return df


def greedy_pick_spread(candidates: pd.DataFrame, quota: int) -> pd.DataFrame:
    if len(candidates) <= quota:
        return candidates.copy()

    remaining = candidates.sort_values(["score", "END"], ascending=[False, False]).copy()
    picked_rows = []

    first = remaining.iloc[0]
    picked_rows.append(first)
    remaining = remaining.iloc[1:].copy()

    while len(picked_rows) < quota and not remaining.empty:
        scores = []
        for idx, row in remaining.iterrows():
            min_dist = min(
                haversine_km(float(row["LAT"]), float(row["LON"]), float(p["LAT"]), float(p["LON"]))
                for p in picked_rows
            )
            combined_score = float(row["score"]) + 0.02 * min_dist
            scores.append((combined_score, idx))
        _, best_idx = max(scores, key=lambda x: x[0])
        picked_rows.append(remaining.loc[best_idx])
        remaining = remaining.drop(index=best_idx)

    picked = pd.DataFrame(picked_rows).reset_index(drop=True)
    return picked


def select_gulfsouth_stations(history: pd.DataFrame) -> List[StationRecord]:
    existing_la = build_existing_louisiana_manifest()
    selected: List[StationRecord] = existing_la[:]

    candidates = filter_candidate_stations(history)
    for state, quota in STATE_QUOTAS.items():
        if state == "LA":
            continue
        state_df = candidates[candidates["STATE"] == state].copy()
        picked = greedy_pick_spread(state_df, quota)
        for _, row in picked.iterrows():
            station_id = f"{str(row['USAF']).zfill(6)}-{str(row['WBAN']).zfill(5)}"
            selected.append(
                StationRecord(
                    station_id=station_id,
                    lat=float(row["LAT"]),
                    lon=float(row["LON"]),
                    elevation_m=float(row["ELEV(M)"]) if pd.notna(row["ELEV(M)"]) else np.nan,
                    station_name=str(row["STATION NAME"]).strip(),
                    state=state,
                    icao=str(row["ICAO"]).strip(),
                )
            )
    return selected


def save_station_manifest(records: Sequence[StationRecord], output_csv: Path) -> pd.DataFrame:
    ensure_dir(output_csv.parent)
    df = pd.DataFrame([r.__dict__ for r in records]).sort_values(["state", "station_id"]).reset_index(drop=True)
    df.to_csv(output_csv, index=False)
    return df


def cached_isd_gz_path(cache_dir: Path, station_id: str, year: int) -> Path:
    ensure_dir(cache_dir / str(year))
    return cache_dir / str(year) / f"{station_id}-{year}.gz"


def download_isd_file(station_id: str, year: int, cache_dir: Path) -> Path | None:
    path = cached_isd_gz_path(cache_dir, station_id, year)
    if path.exists():
        return path
    url = f"https://www.ncei.noaa.gov/pub/data/noaa/{year}/{station_id}-{year}.gz"
    try:
        urllib.request.urlretrieve(url, path)
        return path
    except Exception:
        if path.exists():
            path.unlink()
        return None


def parse_isd_station_year(path: Path, record: StationRecord) -> pd.DataFrame:
    with gzip.open(path, "rb") as fin:
        content = bytes.decode(fin.read(), errors="ignore")
    parser = ish_parser()
    parser.loads(content)
    reports = parser.get_reports()

    rows = []
    for report in reports:
        row = {
            "datetime": report.datetime,
            "temp_c": report.air_temperature,
            "dew_point_c": report.dew_point,
            "humidity_pct": report.humidity,
            "wind_speed_mps": report.wind_speed,
            "wind_direction_deg": report.wind_direction,
            "pressure_hpa": report.sea_level_pressure,
            "visibility_m": report.visibility_distance,
            "precip_mm": 0.0,
            "station_id": record.station_id,
            "station_name": record.station_name,
            "lat": record.lat,
            "lon": record.lon,
            "elevation": record.elevation_m,
        }
        if report.precipitation and len(report.precipitation) > 0:
            row["precip_mm"] = report.precipitation[0].get("depth", 0) or 0.0
        rows.append(row)

    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df.set_index("datetime", inplace=True)
    return df


def load_existing_station_ids(raw_weather_pkl: Path) -> set[str]:
    if not raw_weather_pkl.exists():
        return set()
    df = pd.read_pickle(raw_weather_pkl)
    return set(df["station_id"].astype(str).unique().tolist())


def build_weather_dataset(
    manifest: Sequence[StationRecord],
    output_pkl: Path,
    cache_dir: Path,
    start_year: int,
    end_year: int,
    base_weather_raw_pkl: Path | None = None,
) -> pd.DataFrame:
    frames: List[pd.DataFrame] = []
    existing_station_ids: set[str] = set()

    if base_weather_raw_pkl and base_weather_raw_pkl.exists():
        base_df = pd.read_pickle(base_weather_raw_pkl)
        frames.append(base_df)
        existing_station_ids = set(base_df["station_id"].astype(str).unique().tolist())
        print(f"[weather] loaded base dataset with {len(base_df)} rows and {len(existing_station_ids)} stations")

    years = list(range(start_year, end_year + 1))
    for rec in manifest:
        if rec.station_id in existing_station_ids:
            print(f"[weather] skip existing station {rec.station_id} {rec.station_name}")
            continue

        station_frames: List[pd.DataFrame] = []
        print(f"[weather] station {rec.station_id} {rec.station_name} ({rec.state})")
        for year in years:
            gz_path = download_isd_file(rec.station_id, year, cache_dir)
            if gz_path is None:
                print(f"  [weather] missing {year}")
                continue
            try:
                df_year = parse_isd_station_year(gz_path, rec)
            except Exception as exc:
                print(f"  [weather] parse failed {year}: {type(exc).__name__}: {exc}")
                continue
            if not df_year.empty:
                station_frames.append(df_year)
                print(f"  [weather] {year}: {len(df_year)} rows")

        if station_frames:
            frames.append(pd.concat(station_frames).sort_index())

    if not frames:
        raise RuntimeError("No weather frames were built.")

    combined = pd.concat(frames).sort_index()
    ensure_dir(output_pkl.parent)
    with output_pkl.open("wb") as f:
        pickle.dump(combined, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[weather] wrote {output_pkl} with {len(combined)} rows and {combined['station_id'].nunique()} stations")
    return combined


def discover_stormevents_url(year: int, cache_dir: Path) -> str:
    ensure_dir(cache_dir)
    index_path = cache_dir / "stormevents_index.html"
    if not index_path.exists():
        url = "https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/"
        urllib.request.urlretrieve(url, index_path)
    html = index_path.read_text(encoding="utf-8", errors="ignore")
    pattern = re.compile(rf"StormEvents_details-ftp_v1\.0_d{year}_c\d+\.csv\.gz")
    matches = sorted(set(pattern.findall(html)))
    if not matches:
        raise FileNotFoundError(f"Could not find Storm Events details file for {year}")
    return f"https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/{matches[-1]}"


def download_stormevents_year(year: int, cache_dir: Path) -> Path:
    ensure_dir(cache_dir)
    cached = next(cache_dir.glob(f"StormEvents_details-ftp_v1.0_d{year}_c*.csv.gz"), None)
    if cached is not None:
        return cached
    url = discover_stormevents_url(year, cache_dir)
    target = cache_dir / url.rsplit("/", 1)[-1]
    urllib.request.urlretrieve(url, target)
    return target


def build_stormevents_dataset(
    output_csv_gz: Path,
    cache_dir: Path,
    start_year: int,
    end_year: int,
    states: Sequence[str],
) -> pd.DataFrame:
    target_state_names = {STATE_NAME_MAP[s] for s in states}
    frames = []
    for year in range(start_year, end_year + 1):
        path = download_stormevents_year(year, cache_dir)
        print(f"[events] reading {path.name}")
        df = pd.read_csv(path, compression="gzip")
        df = df[df["STATE"].isin(target_state_names)].copy()
        frames.append(df)
        print(f"[events] {year}: kept {len(df)} rows for {sorted(target_state_names)}")
    combined = pd.concat(frames, ignore_index=True)
    ensure_dir(output_csv_gz.parent)
    combined.to_csv(output_csv_gz, index=False, compression="gzip")
    print(f"[events] wrote {output_csv_gz} with {len(combined)} rows across {combined['STATE'].nunique()} states")
    return combined


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build a Gulf South V2 weather + Storm Events dataset.")
    p.add_argument("--station-manifest-csv", type=Path, default=Path("artifacts/gulfsouth_station_manifest.csv"))
    p.add_argument("--weather-output-pkl", type=Path, default=Path("artifacts/weather_gulfsouth_raw.pkl"))
    p.add_argument("--events-output-csv-gz", type=Path, default=Path("storm_events_gulfsouth_2020_2024.csv.gz"))
    p.add_argument("--base-weather-raw-pkl", type=Path, default=Path("artifacts/weather_statewide_raw.pkl"))
    p.add_argument("--start-year", type=int, default=DEFAULT_START_YEAR)
    p.add_argument("--end-year", type=int, default=DEFAULT_END_YEAR)
    p.add_argument("--metadata-cache-dir", type=Path, default=Path("artifacts/noaa_metadata_cache"))
    p.add_argument("--isd-cache-dir", type=Path, default=Path("artifacts/noaa_isd_cache"))
    p.add_argument("--stormevents-cache-dir", type=Path, default=Path("artifacts/stormevents_cache"))
    p.add_argument("--skip-weather", action="store_true")
    p.add_argument("--skip-events", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    history = load_isd_history(args.metadata_cache_dir)
    stations = select_gulfsouth_stations(history)
    manifest_df = save_station_manifest(stations, args.station_manifest_csv)
    print(f"[stations] wrote manifest: {args.station_manifest_csv}")
    print(manifest_df.groupby("state")["station_id"].count().to_string())

    if not args.skip_weather:
        build_weather_dataset(
            stations,
            output_pkl=args.weather_output_pkl,
            cache_dir=args.isd_cache_dir,
            start_year=args.start_year,
            end_year=args.end_year,
            base_weather_raw_pkl=args.base_weather_raw_pkl,
        )

    if not args.skip_events:
        build_stormevents_dataset(
            output_csv_gz=args.events_output_csv_gz,
            cache_dir=args.stormevents_cache_dir,
            start_year=args.start_year,
            end_year=args.end_year,
            states=TARGET_STATES,
        )


if __name__ == "__main__":
    main()
