"""
Run severe_pipeline.py nwp_fetch in bounded date chunks.

This is the safer way to expand NWP features on larger datasets. Each chunk is
executed in its own subprocess with a hard timeout, optional quiet logging, and
merge-at-the-end behavior so one bad chunk does not hang the entire job.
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


def merge_completed_chunks(chunk_outputs: List[Path], merged_output: Path) -> pd.DataFrame:
    frames = []
    for path in chunk_outputs:
        if path.exists():
            df = pd.read_parquet(path)
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
            frames.append(df)
    if not frames:
        return pd.DataFrame(columns=["station_id", "timestamp"])
    merged = pd.concat(frames, ignore_index=True)
    merged = merged.sort_values(["station_id", "timestamp"]).drop_duplicates(
        subset=["station_id", "timestamp"],
        keep="last",
    )
    ensure_dir(merged_output.parent)
    merged.to_parquet(merged_output, index=False)
    return merged


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run NWP fetch in bounded date chunks.")
    p.add_argument("--prepared", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--start-utc", type=str, required=True)
    p.add_argument("--end-utc", type=str, required=True)
    p.add_argument("--model", type=str, default="rap")
    p.add_argument("--product", type=str, default="awp130pgrb")
    p.add_argument("--cache-dir", type=Path, required=True)
    p.add_argument("--run-step-hours", type=int, default=6)
    p.add_argument("--save-every-runs", type=int, default=8)
    p.add_argument("--chunk-days", type=int, default=14)
    p.add_argument("--chunk-timeout-seconds", type=int, default=2400)
    p.add_argument("--skip-failed-chunks", action="store_true")
    p.add_argument("--log-dir", type=Path, default=None)
    p.add_argument("--quiet-subprocess-output", action="store_true")
    p.add_argument("--work-dir", type=Path, default=Path.cwd())
    return p.parse_args()


def main() -> None:
    args = parse_args()
    chunks = build_chunks(args.start_utc, args.end_utc, args.chunk_days)
    chunk_root = args.output.parent / f"{args.output.stem}_chunks"
    ensure_dir(chunk_root)
    log_dir = args.log_dir or (chunk_root / "logs")
    ensure_dir(log_dir)

    chunk_results = []
    completed_outputs: List[Path] = []

    for index, chunk in enumerate(chunks, start=1):
        chunk_output = chunk_root / f"{args.output.stem}_chunk_{index:03d}.parquet"
        if chunk_output.exists():
            completed_outputs.append(chunk_output)
            chunk_results.append(
                {
                    "chunk_index": index,
                    "start_utc": chunk["start_utc"],
                    "end_utc": chunk["end_utc"],
                    "status": "skipped_existing",
                    "output": str(chunk_output),
                }
            )
            continue

        command = [
            sys.executable,
            "severe_pipeline.py",
            "nwp_fetch",
            "--prepared",
            str(args.prepared),
            "--output",
            str(chunk_output),
            "--model",
            args.model,
            "--product",
            args.product,
            "--start-utc",
            chunk["start_utc"],
            "--end-utc",
            chunk["end_utc"],
            "--cache-dir",
            str(args.cache_dir),
            "--save-every-runs",
            str(args.save_every_runs),
            "--run-step-hours",
            str(args.run_step_hours),
        ]

        print(
            f"[nwp-chunked] chunk {index}/{len(chunks)} "
            f"{chunk['start_utc']} -> {chunk['end_utc']}"
        )
        try:
            if args.quiet_subprocess_output:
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
            else:
                subprocess.run(
                    command,
                    cwd=str(args.work_dir),
                    timeout=args.chunk_timeout_seconds,
                    check=True,
                )
            completed_outputs.append(chunk_output)
            chunk_results.append(
                {
                    "chunk_index": index,
                    "start_utc": chunk["start_utc"],
                    "end_utc": chunk["end_utc"],
                    "status": "completed",
                    "output": str(chunk_output),
                    "log_path": str(log_dir / f"chunk_{index:03d}.log") if args.quiet_subprocess_output else None,
                }
            )
        except subprocess.TimeoutExpired:
            result = {
                "chunk_index": index,
                "start_utc": chunk["start_utc"],
                "end_utc": chunk["end_utc"],
                "status": "timeout",
                "output": str(chunk_output),
                "log_path": str(log_dir / f"chunk_{index:03d}.log") if args.quiet_subprocess_output else None,
            }
            chunk_results.append(result)
            print(
                f"[nwp-chunked] timeout on chunk {index}; "
                f"{'skipping' if args.skip_failed_chunks else 'stopping'}"
            )
            if not args.skip_failed_chunks:
                break
        except subprocess.CalledProcessError as exc:
            result = {
                "chunk_index": index,
                "start_utc": chunk["start_utc"],
                "end_utc": chunk["end_utc"],
                "status": f"failed:{exc.returncode}",
                "output": str(chunk_output),
                "log_path": str(log_dir / f"chunk_{index:03d}.log") if args.quiet_subprocess_output else None,
            }
            chunk_results.append(result)
            print(
                f"[nwp-chunked] failure on chunk {index}; "
                f"{'skipping' if args.skip_failed_chunks else 'stopping'}"
            )
            if not args.skip_failed_chunks:
                break

    merged = merge_completed_chunks(completed_outputs, args.output)
    report = {
        "output_path": str(args.output),
        "rows": int(len(merged)),
        "stations": int(merged["station_id"].nunique()) if len(merged) else 0,
        "time_min_utc": str(merged["timestamp"].min()) if len(merged) else None,
        "time_max_utc": str(merged["timestamp"].max()) if len(merged) else None,
        "chunk_results": chunk_results,
        "completed_chunks": int(sum(1 for r in chunk_results if r["status"] in {"completed", "skipped_existing"})),
        "failed_or_timed_out_chunks": int(sum(1 for r in chunk_results if r["status"] not in {"completed", "skipped_existing"})),
    }
    save_json(args.output.with_suffix(".chunk_report.json"), report)
    print(f"[nwp-chunked] wrote merged output {args.output}")


if __name__ == "__main__":
    main()
