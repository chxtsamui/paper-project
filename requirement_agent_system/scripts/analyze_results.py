"""Analyze one or more experiment result files."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any

from experiment_utils import load_json, save_json, write_csv


def _avg(values: list[float]) -> float:
    return round(mean(values), 4) if values else 0.0


def _load_result_list(path: str | Path) -> list[dict[str, Any]]:
    if not Path(path).exists():
        print(f"[analyze_results] Missing input file: {path}. Please run the experiment first.")
        return []
    data = load_json(path)
    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict)]
    if isinstance(data, dict) and isinstance(data.get("results"), list):
        return [item for item in data["results"] if isinstance(item, dict)]
    raise ValueError(f"Unsupported result format: {path}")


def summarize(name: str, path: str | Path) -> dict[str, Any]:
    rows = _load_result_list(path)
    total = len(rows)
    normalized = [_normalize_row(row) for row in rows]
    success_count = sum(1 for row in normalized if row.get("success"))
    error_counter: Counter[str] = Counter()
    error_source_counter: Counter[str] = Counter()
    suggested_decision_counter: Counter[str] = Counter()
    decision_counter: Counter[str] = Counter()
    severity_counter: Counter[str] = Counter()
    confidence_values: list[float] = []
    memory_hit_counts: list[int] = []
    failure_penalties: list[float] = []
    memory_penalties: list[float] = []

    for row in normalized:
        error_counter.update(row.get("error_types", []))
        error_source_counter.update(row.get("error_sources", []))
        suggested_decision_counter.update(row.get("suggested_decisions", []))
        decision_counter.update(row.get("decisions", []))
        severity_counter.update(row.get("severities", []))
        confidence_values.extend(float(value) for value in row.get("confidences", []))
        memory_hit_counts.append(int(row.get("memory_hit_count") or 0))
        failure_penalties.append(float(row.get("failure_penalty") or 0.0))
        memory_penalties.append(float(row.get("memory_penalty") or 0.0))

    return {
        "method": name,
        "total_samples": total,
        "success_count": success_count,
        "success_rate": round(success_count / total, 4) if total else 0.0,
        "avg_test_pass_rate": _avg([float(row.get("final_test_pass_rate") or 0.0) for row in normalized]),
        "avg_plans_tried": _avg([float(row.get("plans_tried") or 0.0) for row in normalized]),
        "avg_repair_count": _avg([float(row.get("repair_count") or 0.0) for row in normalized]),
        "avg_switch_count": _avg([float(row.get("switch_count") or 0.0) for row in normalized]),
        "avg_runtime_seconds": _avg([float(row.get("runtime_seconds") or 0.0) for row in normalized]),
        "error_source_distribution": dict(error_source_counter),
        "error_type_distribution": dict(error_counter),
        "suggested_decision_distribution": dict(suggested_decision_counter),
        "decision_distribution": dict(decision_counter),
        "severity_distribution": dict(severity_counter),
        "avg_confidence": _avg(confidence_values),
        "repair_code_suggested_count": int(suggested_decision_counter.get("repair_code", 0)),
        "switch_plan_suggested_count": int(suggested_decision_counter.get("switch_plan", 0)),
        "regenerate_tests_suggested_count": int(suggested_decision_counter.get("regenerate_tests", 0)),
        "timeout_count": sum(1 for row in normalized if row.get("timeout")),
        "missing_symbols_count": sum(int(row.get("missing_symbols_count") or 0) for row in normalized),
        "avg_history_steps": _avg([float(row.get("total_history_steps") or 0.0) for row in normalized]),
        "memory_record_count": sum(int(row.get("memory_record_count") or 0) for row in normalized),
        "memory_hit_count": sum(memory_hit_counts),
        "avg_memory_hits_per_sample": _avg([float(value) for value in memory_hit_counts]),
        "avg_failure_penalty": _avg(failure_penalties),
        "avg_memory_penalty": _avg(memory_penalties),
    }


def _normalize_row(row: dict[str, Any]) -> dict[str, Any]:
    """Accept both experiment summaries and raw pipeline-like result objects."""
    raw = row.get("raw_result") if isinstance(row.get("raw_result"), dict) else row
    history = raw.get("history") or row.get("history") or []
    execution = raw.get("execution_result") or row.get("execution_result") or {}
    final_error = row.get("final_error_type")
    if not final_error and history:
        final_error = history[-1].get("error_analysis", {}).get("error_type", "Unknown")

    plan_ids = {str(step.get("plan_id")) for step in history if step.get("plan_id")}
    analyses = _history_error_analyses(history)
    executions = _history_execution_results(history)
    if execution:
        executions.append(execution)
    missing_symbols = _collect_unique_list(executions, "missing_symbols")
    memory_hits = _collect_memory_hits(row, raw, history)
    failure_memory_added = raw.get("failure_memory_added") or row.get("failure_memory_added") or []
    return {
        "success": bool(row.get("success", raw.get("success", False))),
        "final_test_pass_rate": row.get("final_test_pass_rate", execution.get("test_pass_rate", 0.0)),
        "plans_tried": row.get("plans_tried", len(plan_ids)),
        "repair_count": row.get(
            "repair_count",
            sum(1 for step in history if (step.get("stage") or step.get("step")) == "repair"),
        ),
        "switch_count": row.get(
            "switch_count",
            sum(1 for step in history if step.get("error_analysis", {}).get("decision") == "switch_plan"),
        ),
        "runtime_seconds": row.get("runtime_seconds", 0.0),
        "final_error_type": final_error or "Unknown",
        "error_types": _analysis_values(analyses, "error_type", final_error or "Unknown"),
        "total_history_steps": row.get("total_history_steps", len(history)),
        "error_sources": _analysis_values(analyses, "error_source", "Unknown"),
        "suggested_decisions": _analysis_values(analyses, "suggested_decision", "Unknown"),
        "decisions": _analysis_values(analyses, "decision", "Unknown"),
        "severities": _analysis_values(analyses, "severity", "Unknown"),
        "confidences": _analysis_float_values(analyses, "confidence", 0.0),
        "timeout": any(bool(item.get("timeout")) for item in executions),
        "missing_symbols_count": len(missing_symbols),
        "memory_record_count": len(failure_memory_added) if isinstance(failure_memory_added, list) else 0,
        "memory_hit_count": len(memory_hits),
        "memory_penalty": _collect_memory_penalty(row, raw),
        "failure_penalty": _collect_failure_penalty(row, raw, analyses),
    }


def _history_error_analyses(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    analyses: list[dict[str, Any]] = []
    for step in history:
        analysis = step.get("error_analysis")
        if isinstance(analysis, dict):
            analyses.append(analysis)
    return analyses


def _history_execution_results(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    executions: list[dict[str, Any]] = []
    for step in history:
        execution = step.get("execution_result")
        if isinstance(execution, dict):
            executions.append(execution)
    return executions


def _analysis_values(analyses: list[dict[str, Any]], key: str, default: str) -> list[str]:
    if not analyses:
        return [default]
    values = [str(analysis.get(key) or default) for analysis in analyses]
    return values or [default]


def _analysis_float_values(analyses: list[dict[str, Any]], key: str, default: float) -> list[float]:
    values: list[float] = []
    for analysis in analyses:
        try:
            values.append(float(analysis.get(key, default) or default))
        except (TypeError, ValueError):
            values.append(default)
    return values or [default]


def _collect_unique_list(items: list[dict[str, Any]], key: str) -> list[str]:
    seen: set[str] = set()
    values: list[str] = []
    for item in items:
        raw_values = item.get(key)
        if not isinstance(raw_values, list):
            continue
        for value in raw_values:
            text = str(value)
            if text and text not in seen:
                seen.add(text)
                values.append(text)
    return values


def _collect_memory_hits(row: dict[str, Any], raw: dict[str, Any], history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    candidates: list[Any] = []
    candidates.append(row.get("memory_hits"))
    candidates.append(raw.get("memory_hits"))
    best_plan = raw.get("best_plan") if isinstance(raw.get("best_plan"), dict) else row.get("best_plan")
    if isinstance(best_plan, dict):
        candidates.append(best_plan.get("memory_hits"))
        candidates.append(_memory_hits_from_penalty(best_plan.get("failure_penalty")))
    for step in history:
        candidates.append(step.get("memory_hits"))
        analysis = step.get("error_analysis")
        if isinstance(analysis, dict):
            candidates.append(analysis.get("memory_used"))
            candidates.append(_memory_hits_from_penalty(analysis.get("failure_penalty")))
        plan = step.get("plan")
        if isinstance(plan, dict):
            candidates.append(plan.get("memory_hits"))
            candidates.append(_memory_hits_from_penalty(plan.get("failure_penalty")))

    seen: set[str] = set()
    for candidate in candidates:
        if not isinstance(candidate, list):
            continue
        for item in candidate:
            if isinstance(item, dict):
                memory_id = str(item.get("memory_id") or item)
                key = memory_id + str(item.get("reason", ""))
                if key not in seen:
                    seen.add(key)
                    hits.append(item)
    return hits


def _memory_hits_from_penalty(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, dict) and isinstance(value.get("memory_hits"), list):
        return [item for item in value["memory_hits"] if isinstance(item, dict)]
    return []


def _collect_failure_penalty(row: dict[str, Any], raw: dict[str, Any], analyses: list[dict[str, Any]]) -> float:
    candidates: list[Any] = [row.get("failure_penalty"), raw.get("failure_penalty")]
    best_plan = raw.get("best_plan") if isinstance(raw.get("best_plan"), dict) else row.get("best_plan")
    if isinstance(best_plan, dict):
        candidates.append(best_plan.get("failure_penalty"))
    for analysis in analyses:
        candidates.append(analysis.get("failure_penalty"))
    values = [_penalty_value(value) for value in candidates if value is not None]
    return max(values) if values else 0.0


def _collect_memory_penalty(row: dict[str, Any], raw: dict[str, Any]) -> float:
    candidates: list[Any] = [row.get("memory_penalty")]
    best_plan = raw.get("best_plan") if isinstance(raw.get("best_plan"), dict) else row.get("best_plan")
    if isinstance(best_plan, dict):
        candidates.append(best_plan.get("failure_penalty"))
    values = [_penalty_value(value) for value in candidates if value is not None]
    return max(values) if values else 0.0


def _penalty_value(value: Any) -> float:
    if isinstance(value, dict):
        value = value.get("penalty", 0.0)
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def print_markdown_table(summaries: list[dict[str, Any]]) -> None:
    print("| Method | Total | Success Rate | Avg Pass Rate | Avg Plans | Avg Repairs | Avg Switches | Timeout | Avg Time |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for item in summaries:
        print(
            "| {method} | {total} | {success:.1f}% | {pass_rate:.2f} | {plans:.1f} | {repairs:.1f} | {switches:.1f} | {timeout} | {time:.1f}s |".format(
                method=item["method"],
                total=item["total_samples"],
                success=item["success_rate"] * 100,
                pass_rate=item["avg_test_pass_rate"],
                plans=item["avg_plans_tried"],
                repairs=item["avg_repair_count"],
                switches=item["avg_switch_count"],
                timeout=item["timeout_count"],
                time=item["avg_runtime_seconds"],
            )
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze experiment result files.")
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--names", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    if len(args.inputs) != len(args.names):
        raise SystemExit("--inputs and --names must have the same length.")

    summaries = [summarize(name, path) for name, path in zip(args.names, args.inputs)]
    print_markdown_table(summaries)

    output = Path(args.output)
    save_json(output, summaries)
    csv_rows = [
        {
            "method": item["method"],
            "total_samples": item["total_samples"],
            "success_count": item["success_count"],
            "success_rate": item["success_rate"],
            "avg_test_pass_rate": item["avg_test_pass_rate"],
            "avg_plans_tried": item["avg_plans_tried"],
            "avg_repair_count": item["avg_repair_count"],
            "avg_switch_count": item["avg_switch_count"],
            "timeout_count": item["timeout_count"],
            "missing_symbols_count": item["missing_symbols_count"],
            "avg_confidence": item["avg_confidence"],
            "repair_code_suggested_count": item["repair_code_suggested_count"],
            "switch_plan_suggested_count": item["switch_plan_suggested_count"],
            "regenerate_tests_suggested_count": item["regenerate_tests_suggested_count"],
            "avg_runtime_seconds": item["avg_runtime_seconds"],
            "avg_history_steps": item["avg_history_steps"],
            "memory_record_count": item["memory_record_count"],
            "memory_hit_count": item["memory_hit_count"],
            "avg_memory_hits_per_sample": item["avg_memory_hits_per_sample"],
            "avg_failure_penalty": item["avg_failure_penalty"],
            "avg_memory_penalty": item["avg_memory_penalty"],
        }
        for item in summaries
    ]
    write_csv(
        output.with_suffix(".csv"),
        csv_rows,
        [
            "method",
            "total_samples",
            "success_count",
            "success_rate",
            "avg_test_pass_rate",
            "avg_plans_tried",
            "avg_repair_count",
            "avg_switch_count",
            "timeout_count",
            "missing_symbols_count",
            "avg_confidence",
            "repair_code_suggested_count",
            "switch_plan_suggested_count",
            "regenerate_tests_suggested_count",
            "avg_runtime_seconds",
            "avg_history_steps",
            "memory_record_count",
            "memory_hit_count",
            "avg_memory_hits_per_sample",
            "avg_failure_penalty",
            "avg_memory_penalty",
        ],
    )
    print(f"Saved summary to {output} and {output.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
