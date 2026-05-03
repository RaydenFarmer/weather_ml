"""
Run MRMS cache prefetch in bounded date chunks.

This keeps network downloads resumable and timeout-bounded before the later
offline extraction step.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

import pandas as pd


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def save_json(path: Path, payload: Dict) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def build_chunks(start_utc: str, end_utc: str, chunk_days: int) -> List[Dict[str, str]]:
    start = pd.Timestamp(start_utc, tz="UTC")
    end = pd.Timestamp(end_utc, tz="UTC")
    chunks: List[Dict[str, str]] = []
    cursor = start
    while cursor <= end:
        chunk_end = min(cursor + pd.Timedelta(days=chunk_days) - pd.Timedelta(hours=1), end)
        chunks.append(
            {
                "start_utc": cursor.isoformat().replace("+00:00", "Z"),
                "end_utc": chunk_end.isoformat().replace("+00:00", "Z"),
            }
        )
        cursor = chunk_end + pd.Timedelta(hours=1)
    return chunks


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run MRMS prefetch in bounded chunks.")
    p.add_argument("--cache-dir", type=Path, required=True)
    p.add_argument("--report-json", type=Path, required=True)
    p.add_argument("--start-utc", type=str, required=True)
    p.add_argument("--end-utc", type=str, required=True)
    p.add_argument("--chunk-days", type=int, default=3)
    p.add_argument("--chunk-timeout-seconds", type=int, default=1800)
    p.add_argument("--skip-failed-chunks", action="store_true")
    p.add_argument("--log-dir", type=Path, default=None)
    p.add_argument("--work-dir", type=Path, default=Path.cwd())
    return p.parse_args()


def main() -> None:
    args = parse_args()
    chunks = build_chunks(args.start_utc, args.end_utc, args.chunk_days)
    chunk_root = args.report_json.parent / f"{args.report_json.stem}_chunks"
    ensure_dir(chunk_root)
    log_dir = args.log_dir or (chunk_root / "logs")
    ensure_dir(log_dir)

    chunk_results = []

    for index, chunk in enumerate(chunks, start=1):
        chunk_report = chunk_root / f"{args.report_json.stem}_chunk_{index:03d}.json"
        if chunk_report.exists():
            chunk_results.append(
                {
                    "chunk_index": index,
                    "start_utc": chunk["start_utc"],
                    "end_utc": chunk["end_utc"],
                    "status": "skipped_existing",
                    "report_json": str(chunk_report),
                }
            )
            continue

        command = [
            sys.executable,
            "prefetch_mrms_cache.py",
            "--cache-dir",
            str(args.cache_dir),
            "--start-utc",
            chunk["start_utc"],
            "--end-utc",
            chunk["end_utc"],
            "--report-json",
            str(chunk_report),
        ]
        print(
            f"[mrms-prefetch-chunked] chunk {index}/{len(chunks)} "
            f"{chunk['start_utc']} -> {chunk['end_utc']}",
            flush=True,
        )
        try:
            log_path = log_dir / f"chunk_{index:03d}.log"
            with log_path.open("a", encoding="utf-8") as log_file:
                subprocess.run(
                    command,
                    cwd=str(args.work_dir),
                    timeout=args.chunk_timeout_seconds,
                    check=True,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                )
            chunk_results.append(
                {
                    "chunk_index": index,
                    "start_utc": chunk["start_utc"],
                    "end_utc": chunk["end_utc"],
                    "status": "completed",
                    "report_json": str(chunk_report),
                    "log_path": str(log_path),
                }
            )
        except subprocess.TimeoutExpired:
            chunk_results.append(
                {
                    "chunk_index": index,
                    "start_utc": chunk["start_utc"],
                    "end_utc": chunk["end_utc"],
                    "status": "timeout",
                    "report_json": str(chunk_report),
                    "log_path": str(log_dir / f"chunk_{index:03d}.log"),
                }
            )
            print(
                f"[mrms-prefetch-chunked] timeout on chunk {index}; "
                f"{'skipping' if args.skip_failed_chunks else 'stopping'}",
                flush=True,
            )
            if not args.skip_failed_chunks:
                break
        except subprocess.CalledProcessError as exc:
            chunk_results.append(
                {
                    "chunk_index": index,
                    "start_utc": chunk["start_utc"],
                    "end_utc": chunk["end_utc"],
                    "status": f"failed:{exc.returncode}",
                    "report_json": str(chunk_report),
                    "log_path": str(log_dir / f"chunk_{index:03d}.log"),
                }
            )
            print(
                f"[mrms-prefetch-chunked] failure on chunk {index}; "
                f"{'skipping' if args.skip_failed_chunks else 'stopping'}",
                flush=True,
            )
            if not args.skip_failed_chunks:
                break

    save_json(args.report_json, {"chunk_results": chunk_results})
    print(f"[mrms-prefetch-chunked] wrote report {args.report_json}", flush=True)


if __name__ == "__main__":
    main()
