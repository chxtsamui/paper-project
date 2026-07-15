"""Shared helpers for dataset experiments and baseline scripts."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path: str | Path, data: Any) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_dataset_items(dataset_path: str | Path, max_items: int | None = None) -> list[dict[str, Any]]:
    data = load_json(dataset_path)
    if not isinstance(data, list):
        raise ValueError(f"Dataset must be a JSON list: {dataset_path}")
    items = [item for item in data if isinstance(item, dict)]
    return items[:max_items] if max_items else items


def dataset_arg_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--dataset", required=True, help="Path to dataset JSON file.")
    parser.add_argument("--output", required=True, help="Path to output JSON file.")
    parser.add_argument("--max-items", type=int, default=None, help="Maximum number of samples to run.")
    return parser


def count_plans(history: list[dict[str, Any]]) -> int:
    plan_ids = {str(step.get("plan_id")) for step in history if step.get("plan_id")}
    return len(plan_ids)


def count_repairs(history: list[dict[str, Any]]) -> int:
    return sum(1 for step in history if (step.get("stage") or step.get("step")) == "repair")


def count_switches(history: list[dict[str, Any]]) -> int:
    return sum(1 for step in history if step.get("error_analysis", {}).get("decision") == "switch_plan")


def final_error_type(history: list[dict[str, Any]]) -> str:
    if not history:
        return "Unknown"
    return str(history[-1].get("error_analysis", {}).get("error_type", "Unknown"))


def summarize_pipeline_result(
    sample: dict[str, Any],
    result: dict[str, Any],
    runtime_seconds: float,
    method: str,
) -> dict[str, Any]:
    history = result.get("history") or []
    execution_result = result.get("execution_result") or {}
    return {
        "sample_id": sample.get("id", ""),
        "source": sample.get("source", "custom"),
        "method": method,
        "system_version": result.get("system_version", "v1"),
        "config": result.get("config", {}),
        "success": bool(result.get("success")),
        "total_history_steps": len(history),
        "plans_tried": count_plans(history),
        "repair_count": count_repairs(history),
        "switch_count": count_switches(history),
        "final_test_pass_rate": float(execution_result.get("test_pass_rate") or 0.0),
        "final_error_type": final_error_type(history),
        "runtime_seconds": round(runtime_seconds, 4),
        "execution_result": execution_result,
        "history": history,
    }


def make_sample_output_path(output: str | Path, sample_id: str, method: str) -> Path:
    output_path = Path(output)
    safe_id = "".join(char if char.isalnum() or char in {"-", "_"} else "_" for char in sample_id)
    safe_method = "".join(char if char.isalnum() or char in {"-", "_"} else "_" for char in method.lower())
    return output_path.parent / "sample_results" / f"{safe_id}_{safe_method}.json"


def run_items(
    items: list[dict[str, Any]],
    output: str | Path,
    runner_name: str,
    run_one,
    result_metadata: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    result_metadata = result_metadata or {}
    output_path = Path(output)
    ensure_dir(output_path.parent)
    ensure_dir(output_path.parent / "sample_results")

    for index, sample in enumerate(items, start=1):
        sample_id = str(sample.get("id") or f"sample_{index}")
        print(f"[{runner_name}] {index}/{len(items)} running {sample_id}")
        start = time.perf_counter()
        try:
            raw_result = run_one(sample)
            runtime_seconds = time.perf_counter() - start
            summary = summarize_pipeline_result(sample, raw_result, runtime_seconds, runner_name)
            sample_result = {
                **summary,
                **{key: value for key, value in result_metadata.items() if key not in summary},
                "requirement": sample.get("requirement", ""),
                "raw_result": raw_result,
            }
        except Exception as exc:  # Keep dataset runs alive.
            runtime_seconds = time.perf_counter() - start
            sample_result = {
                "sample_id": sample_id,
                "source": sample.get("source", "custom"),
                "method": runner_name,
                **result_metadata,
                "success": False,
                "total_history_steps": 0,
                "plans_tried": 0,
                "repair_count": 0,
                "switch_count": 0,
                "final_test_pass_rate": 0.0,
                "final_error_type": "Exception",
                "runtime_seconds": round(runtime_seconds, 4),
                "execution_result": {},
                "history": [],
                "requirement": sample.get("requirement", ""),
                "error": f"{type(exc).__name__}: {exc}",
            }
            print(f"[{runner_name}] {sample_id} failed with exception: {exc}")

        save_json(make_sample_output_path(output_path, sample_id, runner_name), sample_result)
        results.append(sample_result)
        print(
            "[{runner}] {sample_id} success={success} pass_rate={rate:.3f} time={time:.2f}s".format(
                runner=runner_name,
                sample_id=sample_id,
                success=sample_result.get("success"),
                rate=float(sample_result.get("final_test_pass_rate") or 0.0),
                time=float(sample_result.get("runtime_seconds") or 0.0),
            )
        )

    save_json(output_path, results)
    return results


def write_csv(path: str | Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
