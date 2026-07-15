"""Run MBPP with Ours in resumable batches and merge finished results."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from experiment_utils import load_json, save_json


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _sample_result_path(sample_id: str) -> Path:
    safe_id = "".join(char if char.isalnum() or char in {"-", "_"} else "_" for char in sample_id)
    return PROJECT_ROOT / "results" / "mbpp" / "sample_results" / f"{safe_id}_ours.json"


def _merge_results(samples: list[dict[str, Any]], include_ids: set[str], output: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    missing: list[str] = []
    for sample in samples:
        sample_id = str(sample.get("id") or "")
        if sample_id not in include_ids:
            continue
        path = _sample_result_path(sample_id)
        if not path.exists():
            missing.append(sample_id)
            continue
        rows.append(load_json(path))

    save_json(output, rows)
    success_count = sum(1 for row in rows if row.get("success"))
    avg_pass = round(sum(float(row.get("final_test_pass_rate") or 0.0) for row in rows) / len(rows), 4) if rows else 0.0
    print(
        f"[Merge] rows={len(rows)} success={success_count}/{len(rows)} "
        f"avg_pass={avg_pass} missing={len(missing)} -> {output}"
    )
    if missing:
        print(f"[Merge] first missing ids: {missing[:10]}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MBPP Ours experiment in batches.")
    parser.add_argument("--dataset", default="datasets/mbpp_500.json")
    parser.add_argument("--start-index", type=int, default=20, help="0-based sample index to start running.")
    parser.add_argument("--total", type=int, default=500, help="Number of samples from dataset to include in final merge.")
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--preserve-first", type=int, default=20, help="Keep existing first N sample results.")
    parser.add_argument("--output", default="results/mbpp/ours_results_500.json")
    parser.add_argument("--max-plans", type=int, default=3)
    parser.add_argument("--max-repair-attempts", type=int, default=2)
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    if not dataset_path.is_absolute():
        dataset_path = PROJECT_ROOT / dataset_path
    samples = load_json(dataset_path)
    if not isinstance(samples, list):
        raise SystemExit(f"Dataset must be a JSON list: {dataset_path}")
    samples = [sample for sample in samples if isinstance(sample, dict)][: args.total]

    batch_dir = PROJECT_ROOT / "datasets" / "mbpp_batches"
    batch_dir.mkdir(parents=True, exist_ok=True)

    output = Path(args.output)
    if not output.is_absolute():
        output = PROJECT_ROOT / output

    completed_ids = {str(sample.get("id")) for sample in samples[: args.preserve_first]}
    _merge_results(samples, completed_ids, output)

    for start in range(args.start_index, min(args.total, len(samples)), args.batch_size):
        end = min(start + args.batch_size, args.total, len(samples))
        batch = samples[start:end]
        if not batch:
            continue

        first_id = str(batch[0].get("id"))
        last_id = str(batch[-1].get("id"))
        batch_path = batch_dir / f"mbpp_{start + 1:03d}_{end:03d}.json"
        batch_output = PROJECT_ROOT / "results" / "mbpp" / "batches" / f"ours_mbpp_{start + 1:03d}_{end:03d}.json"
        save_json(batch_path, batch)

        print(f"[Batch] running {start + 1}-{end} ({first_id}..{last_id})")
        command = [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "run_ours.py"),
            "--dataset",
            str(batch_path),
            "--output",
            str(batch_output),
            "--max-items",
            str(len(batch)),
            "--max-plans",
            str(args.max_plans),
            "--max-repair-attempts",
            str(args.max_repair_attempts),
        ]
        result = subprocess.run(command, cwd=PROJECT_ROOT, text=True, check=False)
        if result.returncode != 0:
            print(f"[Batch] command exited with code {result.returncode}; continuing to merge available results.")

        completed_ids.update(str(sample.get("id")) for sample in batch)
        _merge_results(samples, completed_ids, output)

    print("[Batch] complete")


if __name__ == "__main__":
    main()
