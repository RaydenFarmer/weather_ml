"""
Build MRMS station-hour summaries and radar-backed labels from a local MRMS cache.

This is the safe/offline runner for the Gulf South radar POC:
- reads an existing prepared parquet
- extracts station-hour max dBZ from local cached MRMS GRIB files
- works in bounded time chunks and can resume from existing chunk outputs
- merges chunk outputs into a single hourly parquet
- builds a configurable future-window radar label
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from eccodes import codes_get, codes_get_values, codes_grib_new_from_file, codes_release

from prepare_mrms_any_storm_labels_mvp import (
    ensure_dir,
    haversine_km,
    normalize_lon,
    parse_station_list,
    parse_timestamp_from_key,
    save_json,
)


warnings.filterwarnings(
    "ignore",
    message=r"In a future version of xarray the default value for compat will change.*",
    category=FutureWarning,
)
warnings.filterwarnings("ignore", message=r"Pandas requires version .*", category=UserWarning)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run MRMS extraction from local cache in bounded chunks.")
    p.add_argument("--prepared-parquet", type=Path, required=True)
    p.add_argument("--hourly-output", type=Path, required=True)
    p.add_argument("--labeled-output", type=Path, required=True)
    p.add_argument("--report-json", type=Path, required=True)
    p.add_argument("--cache-dir", type=Path, required=True)
    p.add_argument("--start-utc", type=str, default=None)
    p.add_argument("--end-utc", type=str, default=None)
    p.add_argument("--stations", type=str, default=None)
    p.add_argument("--radius-km", type=float, default=100.0)
    p.add_argument("--dbz-threshold", type=float, default=35.0)
    p.add_argument("--min-available-hours", type=int, default=2)
    p.add_argument("--lead-min-hours", type=int, default=3)
    p.add_argument("--lead-max-hours", type=int, default=6)
    p.add_argument("--chunk-days", type=int, default=7)
    return p.parse_args()


def build_local_file_map(cache_dir: Path) -> Dict[pd.Timestamp, Path]:
    mapping: Dict[pd.Timestamp, Path] = {}
    candidates = list(cache_dir.glob("*.grib2")) + list(cache_dir.glob("*.grib2.gz"))
    for path in sorted(candidates):
        if ".idx" in path.name:
            continue
        ts = parse_timestamp_from_key(path.name)
        if ts is None:
            continue
        key = ts.floor("h")
        # Prefer decompressed .grib2 when both exist for the same hour.
        if key not in mapping or path.suffix != ".gz":
            mapping[key] = path
    return mapping


def build_hour_chunks(target_hours: Sequence[pd.Timestamp], chunk_days: int) -> List[List[pd.Timestamp]]:
    if not target_hours:
        return []
    chunk_hours = chunk_days * 24
    return [list(target_hours[i : i + chunk_hours]) for i in range(0, len(target_hours), chunk_hours)]


def dbz_col_name(radius_km: float) -> str:
    return f"mrms_max_dbz_{int(radius_km)}km"


def build_future_window_targets(
    merged: pd.DataFrame,
    dbz_col: str,
    dbz_threshold: float,
    lead_min_h: int,
    lead_max_h: int,
    min_available_hours: int,
    radius_km: float,
) -> pd.DataFrame:
    label_col = f"label_any_storm_radar_{lead_min_h}to{lead_max_h}h_{int(radius_km)}km"
    avail_col = f"radar_hours_available_{lead_min_h}to{lead_max_h}h"
    max_col = f"radar_future_max_dbz_{lead_min_h}to{lead_max_h}h"

    out_parts: List[pd.DataFrame] = []
    for _, g in merged.groupby("station_id", sort=True):
        g = g.sort_values("timestamp").copy()
        s = pd.to_numeric(g[dbz_col], errors="coerce")
        future_mat = pd.concat([s.shift(-k) for k in range(lead_min_h, lead_max_h + 1)], axis=1)
        avail = future_mat.notna().sum(axis=1)
        fmax = future_mat.max(axis=1, skipna=True)
        label = np.where(avail >= min_available_hours, (fmax >= dbz_threshold).astype(float), np.nan)
        g[avail_col] = avail.astype(np.int16)
        g[max_col] = fmax.astype(float)
        g[label_col] = label
        out_parts.append(g)

    return pd.concat(out_parts, ignore_index=True)


def load_grid_spec(sample_path: Path) -> Tuple[np.ndarray, np.ndarray, int, int]:
    with sample_path.open("rb") as f:
        gid = codes_grib_new_from_file(f)
        if gid is None:
            raise ValueError(f"Could not read GRIB message from {sample_path}")
        ni = int(codes_get(gid, "Ni"))
        nj = int(codes_get(gid, "Nj"))
        lat_first = float(codes_get(gid, "latitudeOfFirstGridPointInDegrees"))
        lon_first = float(codes_get(gid, "longitudeOfFirstGridPointInDegrees"))
        lat_last = float(codes_get(gid, "latitudeOfLastGridPointInDegrees"))
        lon_last = float(codes_get(gid, "longitudeOfLastGridPointInDegrees"))
        codes_release(gid)

    lat_axis = np.linspace(lat_first, lat_last, nj, dtype=float)
    lon_axis = normalize_lon(np.linspace(lon_first, lon_last, ni, dtype=float))
    return lat_axis, lon_axis, nj, ni


def build_station_regions(
    stations: pd.DataFrame,
    lat_axis: np.ndarray,
    lon_axis: np.ndarray,
    radius_km: float,
) -> Dict[str, Dict]:
    regions: Dict[str, Dict] = {}
    lat_pad = radius_km / 111.32 + 0.1

    for _, station in stations.iterrows():
        sid = str(station["station_id"])
        slat = float(station["latitude"])
        slon = float(normalize_lon(np.array([station["longitude"]], dtype=float))[0])
        lon_pad = radius_km / max(111.32 * max(np.cos(np.radians(slat)), 0.2), 1e-6) + 0.1

        row_idx = np.where((lat_axis >= slat - lat_pad) & (lat_axis <= slat + lat_pad))[0]
        col_idx = np.where((lon_axis >= slon - lon_pad) & (lon_axis <= slon + lon_pad))[0]
        if row_idx.size == 0 or col_idx.size == 0:
            raise ValueError(f"No MRMS grid cells found near station {sid}")

        r0, r1 = int(row_idx.min()), int(row_idx.max()) + 1
        c0, c1 = int(col_idx.min()), int(col_idx.max()) + 1
        sub_lat = lat_axis[r0:r1]
        sub_lon = lon_axis[c0:c1]
        lon2d, lat2d = np.meshgrid(sub_lon, sub_lat)
        mask = haversine_km(lat2d, lon2d, slat, slon) <= radius_km

        regions[sid] = {
            "row_slice": slice(r0, r1),
            "col_slice": slice(c0, c1),
            "mask": mask,
        }

    return regions


def load_grib_values(path: Path, nj: int, ni: int) -> np.ndarray:
    with path.open("rb") as f:
        gid = codes_grib_new_from_file(f)
        if gid is None:
            raise ValueError(f"Could not read GRIB message from {path}")
        values = np.asarray(codes_get_values(gid), dtype=float).reshape(nj, ni)
        codes_release(gid)
    return values


def merge_completed_chunks(chunk_outputs: Sequence[Path], merged_output: Path) -> pd.DataFrame:
    frames = []
    for path in chunk_outputs:
        if path.exists():
            frames.append(pd.read_parquet(path))
    if not frames:
        return pd.DataFrame(columns=["station_id", "timestamp"])
    merged = pd.concat(frames, ignore_index=True)
    merged["timestamp"] = pd.to_datetime(merged["timestamp"], utc=True)
    merged = merged.sort_values(["station_id", "timestamp"]).drop_duplicates(
        subset=["station_id", "timestamp"],
        keep="last",
    )
    ensure_dir(merged_output.parent)
    merged.to_parquet(merged_output, index=False)
    return merged


def extract_chunk(
    target_hours: Sequence[pd.Timestamp],
    stations: pd.DataFrame,
    file_map: Dict[pd.Timestamp, Path],
    station_regions: Dict[str, Dict],
    nj: int,
    ni: int,
    radius_km: float,
) -> Tuple[pd.DataFrame, Dict]:
    rows: List[Dict] = []
    found = 0
    missing = 0
    dbz_col = dbz_col_name(radius_km)

    for i, t in enumerate(target_hours, start=1):
        if i == 1 or i == len(target_hours):
            print(f"[mrms-chunk] {t}", flush=True)

        path = file_map.get(pd.Timestamp(t).floor("h"))
        if path is None:
            missing += 1
            for _, station in stations.iterrows():
                rows.append(
                    {
                        "station_id": str(station["station_id"]),
                        "timestamp": t,
                        "mrms_file_time": pd.NaT,
                        "mrms_source_file": None,
                        dbz_col: np.nan,
                    }
                )
            continue

        try:
            values = load_grib_values(path, nj=nj, ni=ni)
            file_time = parse_timestamp_from_key(path.name)
            for _, station in stations.iterrows():
                sid = str(station["station_id"])
                region = station_regions[sid]
                sub = values[region["row_slice"], region["col_slice"]]
                valid = sub[region["mask"]]
                valid = valid[np.isfinite(valid) & (valid > -90.0)]
                rows.append(
                    {
                        "station_id": sid,
                        "timestamp": t,
                        "mrms_file_time": file_time,
                        "mrms_source_file": path.name,
                        dbz_col: float(valid.max()) if valid.size else -99.0,
                    }
                )
            found += 1
        except Exception as exc:
            print(f"[mrms-chunk] parse failure for {path.name}: {type(exc).__name__}: {exc}", flush=True)
            for _, station in stations.iterrows():
                rows.append(
                    {
                        "station_id": str(station["station_id"]),
                        "timestamp": t,
                        "mrms_file_time": pd.NaT,
                        "mrms_source_file": path.name,
                        dbz_col: np.nan,
                    }
                )

    out = pd.DataFrame(rows).sort_values(["station_id", "timestamp"]).reset_index(drop=True)
    report = {
        "target_hours": int(len(target_hours)),
        "found_hours": int(found),
        "missing_hours": int(missing),
        "found_fraction": float(found / len(target_hours)) if target_hours else 0.0,
    }
    return out, report


def main() -> int:
    args = parse_args()

    prepared = pd.read_parquet(args.prepared_parquet)
    prepared["timestamp"] = pd.to_datetime(prepared["timestamp"], utc=True)

    stations_filter = parse_station_list(args.stations)
    if stations_filter:
        prepared = prepared[prepared["station_id"].astype(str).isin(stations_filter)].copy()
    if args.start_utc:
        prepared = prepared[prepared["timestamp"] >= pd.Timestamp(args.start_utc, tz="UTC")].copy()
    if args.end_utc:
        prepared = prepared[prepared["timestamp"] <= pd.Timestamp(args.end_utc, tz="UTC")].copy()
    if prepared.empty:
        raise ValueError("No rows left in prepared dataset after filters.")

    stations = (
        prepared[["station_id", "latitude", "longitude"]]
        .drop_duplicates("station_id")
        .sort_values("station_id")
        .reset_index(drop=True)
    )
    stations["station_id"] = stations["station_id"].astype(str)

    target_hours = list(
        pd.date_range(
            prepared["timestamp"].min() + pd.Timedelta(hours=int(args.lead_min_hours)),
            prepared["timestamp"].max() + pd.Timedelta(hours=int(args.lead_max_hours)),
            freq="h",
            tz="UTC",
        )
    )
    file_map = build_local_file_map(args.cache_dir)
    if not file_map:
        raise ValueError(f"No local MRMS GRIB files found in {args.cache_dir}")
    sample_path = next(iter(sorted(file_map.values())))
    lat_axis, lon_axis, nj, ni = load_grid_spec(sample_path)
    station_regions = build_station_regions(
        stations=stations,
        lat_axis=lat_axis,
        lon_axis=lon_axis,
        radius_km=float(args.radius_km),
    )

    chunk_root = args.hourly_output.parent / f"{args.hourly_output.stem}_chunks"
    ensure_dir(chunk_root)
    chunk_reports: List[Dict] = []
    completed_outputs: List[Path] = []
    hour_chunks = build_hour_chunks(target_hours, args.chunk_days)

    for idx, chunk_hours in enumerate(hour_chunks, start=1):
        chunk_start = chunk_hours[0]
        chunk_end = chunk_hours[-1]
        chunk_output = chunk_root / f"{args.hourly_output.stem}_chunk_{idx:03d}.parquet"
        if chunk_output.exists():
            completed_outputs.append(chunk_output)
            chunk_reports.append(
                {
                    "chunk_index": idx,
                    "start_utc": str(chunk_start),
                    "end_utc": str(chunk_end),
                    "status": "skipped_existing",
                    "output": str(chunk_output),
                }
            )
            continue

        print(
            f"[mrms-chunked] chunk {idx}/{len(hour_chunks)} "
            f"{chunk_start} -> {chunk_end}",
            flush=True,
        )
        chunk_df, chunk_report = extract_chunk(
            target_hours=chunk_hours,
            stations=stations,
            file_map=file_map,
            station_regions=station_regions,
            nj=nj,
            ni=ni,
            radius_km=float(args.radius_km),
        )
        chunk_df.to_parquet(chunk_output, index=False)
        completed_outputs.append(chunk_output)
        chunk_reports.append(
            {
                "chunk_index": idx,
                "start_utc": str(chunk_start),
                "end_utc": str(chunk_end),
                "status": "completed",
                "output": str(chunk_output),
                **chunk_report,
            }
        )

    hourly = merge_completed_chunks(completed_outputs, args.hourly_output)
    merged = prepared.merge(hourly, on=["station_id", "timestamp"], how="left")
    dbz_col = dbz_col_name(float(args.radius_km))
    labeled = build_future_window_targets(
        merged=merged,
        dbz_col=dbz_col,
        dbz_threshold=float(args.dbz_threshold),
        lead_min_h=int(args.lead_min_hours),
        lead_max_h=int(args.lead_max_hours),
        min_available_hours=int(args.min_available_hours),
        radius_km=float(args.radius_km),
    )
    ensure_dir(args.labeled_output.parent)
    labeled.to_parquet(args.labeled_output, index=False)

    label_col = (
        f"label_any_storm_radar_{int(args.lead_min_hours)}to{int(args.lead_max_hours)}h_"
        f"{int(args.radius_km)}km"
    )
    report = {
        "prepared_parquet": str(args.prepared_parquet),
        "hourly_output": str(args.hourly_output),
        "labeled_output": str(args.labeled_output),
        "cache_dir": str(args.cache_dir),
        "input_rows": int(len(prepared)),
        "output_rows": int(len(labeled)),
        "stations": int(labeled["station_id"].nunique()),
        "time_min_utc": str(labeled["timestamp"].min()),
        "time_max_utc": str(labeled["timestamp"].max()),
        "radius_km": float(args.radius_km),
        "dbz_threshold": float(args.dbz_threshold),
        "lead_min_hours": int(args.lead_min_hours),
        "lead_max_hours": int(args.lead_max_hours),
        "min_available_hours": int(args.min_available_hours),
        "cache_file_hours_available": int(len(file_map)),
        "target_hours_needed": int(len(target_hours)),
        "label_positive_rate": float(labeled[label_col].mean(skipna=True)),
        "label_positive_count": int(np.nansum(labeled[label_col].to_numpy(dtype=float))),
        "label_nan_fraction": float(labeled[label_col].isna().mean()),
        "chunk_reports": chunk_reports,
        "completed_chunks": int(sum(1 for r in chunk_reports if r["status"] in {"completed", "skipped_existing"})),
    }
    save_json(args.report_json, report)

    print(f"[mrms-chunked] wrote hourly output: {args.hourly_output}")
    print(f"[mrms-chunked] wrote labeled output: {args.labeled_output}")
    print(f"[mrms-chunked] label positive rate: {report['label_positive_rate']:.4f}")
    print(f"[mrms-chunked] label NaN fraction: {report['label_nan_fraction']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
