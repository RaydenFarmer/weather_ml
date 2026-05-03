"""
Prefetch hourly MRMS files into a local cache.

This isolates the network step from the later offline extraction step.
Missing or failed hours are recorded and do not abort the entire run.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import pandas as pd

from prepare_mrms_any_storm_labels_mvp import DEFAULT_PRODUCT_PREFIXES, MrmsFetcher, ensure_dir, save_json


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prefetch MRMS GRIB files into a local cache.")
    p.add_argument("--cache-dir", type=Path, required=True)
    p.add_argument("--start-utc", type=str, required=True)
    p.add_argument("--end-utc", type=str, required=True)
    p.add_argument("--report-json", type=Path, required=True)
    p.add_argument("--max-time-diff-min", type=int, default=30)
    p.add_argument(
        "--product-prefixes",
        type=str,
        default=",".join(DEFAULT_PRODUCT_PREFIXES),
        help="Comma-separated MRMS S3 prefixes to try in order",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    ensure_dir(args.cache_dir)

    start = pd.Timestamp(args.start_utc, tz="UTC")
    end = pd.Timestamp(args.end_utc, tz="UTC")
    target_hours = list(pd.date_range(start, end, freq="h", tz="UTC"))
    product_prefixes = [x.strip() for x in args.product_prefixes.split(",") if x.strip()]

    fetcher = MrmsFetcher(cache_dir=args.cache_dir)
    rows: List[Dict] = []
    downloaded = 0
    existing = 0
    missing = 0
    failed = 0

    for i, t in enumerate(target_hours, start=1):
        if i == 1 or i % 24 == 0 or i == len(target_hours):
            print(f"[prefetch_mrms] hour {i}/{len(target_hours)} {t}", flush=True)

        s3_key, product_prefix, file_time = fetcher.find_best_file(
            target_time=t,
            product_prefixes=product_prefixes,
            max_time_diff_minutes=int(args.max_time_diff_min),
        )
        if s3_key is None:
            missing += 1
            rows.append(
                {
                    "target_hour": str(t),
                    "status": "missing",
                    "s3_key": None,
                    "product_prefix": None,
                    "file_time": None,
                    "local_path": None,
                }
            )
            continue

        local_gz = args.cache_dir / Path(s3_key).name
        local_grib = local_gz.with_suffix("") if local_gz.suffix == ".gz" else local_gz
        if local_gz.exists() or local_grib.exists():
            existing += 1
            rows.append(
                {
                    "target_hour": str(t),
                    "status": "existing",
                    "s3_key": s3_key,
                    "product_prefix": product_prefix,
                    "file_time": str(file_time),
                    "local_path": str(local_grib if local_grib.exists() else local_gz),
                }
            )
            continue

        try:
            local_path = fetcher.download_and_decompress(s3_key)
            downloaded += 1
            rows.append(
                {
                    "target_hour": str(t),
                    "status": "downloaded",
                    "s3_key": s3_key,
                    "product_prefix": product_prefix,
                    "file_time": str(file_time),
                    "local_path": str(local_path),
                }
            )
        except Exception as exc:
            failed += 1
            rows.append(
                {
                    "target_hour": str(t),
                    "status": f"failed:{type(exc).__name__}",
                    "s3_key": s3_key,
                    "product_prefix": product_prefix,
                    "file_time": str(file_time),
                    "local_path": None,
                }
            )

    report = {
        "cache_dir": str(args.cache_dir),
        "start_utc": str(start),
        "end_utc": str(end),
        "target_hours": int(len(target_hours)),
        "downloaded": int(downloaded),
        "existing": int(existing),
        "missing": int(missing),
        "failed": int(failed),
        "rows": rows,
    }
    save_json(args.report_json, report)
    print(f"[prefetch_mrms] downloaded={downloaded} existing={existing} missing={missing} failed={failed}")
    print(f"[prefetch_mrms] report: {args.report_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
