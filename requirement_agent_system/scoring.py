"""Scoring helpers for plan ranking and final result selection."""

from __future__ import annotations

import math
from typing import Any


def level_to_score(value: str) -> float:
    """Map qualitative levels to numeric scores."""
    mapping = {
        "high": 1.0,
        "medium": 0.6,
        "low": 0.3,
    }
    return mapping.get(str(value).strip().lower(), 0.6)


def compute_initial_score(
    plan: dict[str, Any],
    requirement_analysis: dict[str, Any],
    failure_penalty: float,
) -> float:
    """Compute the initial plan score with the required formula."""
    functional_requirements = requirement_analysis.get("functional_requirements") or []
    covered_requirements = plan.get("covered_requirements") or []

    total_requirements = max(len(functional_requirements), 1)
    requirement_coverage = min(len(covered_requirements) / total_requirements, 1.0)

    simplicity = level_to_score(plan.get("simplicity", "medium"))
    testability = level_to_score(plan.get("testability", "medium"))
    architecture_clarity = level_to_score(plan.get("architecture_clarity", "medium"))

    risk = str(plan.get("risk", "medium")).strip().lower()
    low_risk = {"low": 1.0, "medium": 0.6, "high": 0.3}.get(risk, 0.6)

    score = (
        0.35 * requirement_coverage
        + 0.20 * simplicity
        + 0.20 * testability
        + 0.15 * architecture_clarity
        + 0.10 * low_risk
        - failure_penalty
    )
    return round(max(score, 0.0), 4)


def compute_repo_initial_score(
    plan: dict[str, Any],
    requirement_analysis: dict[str, Any],
    repo_context: dict[str, Any],
    failure_penalty: float,
) -> float:
    """Compute the initial score for repository-level edit plans."""
    del repo_context
    functional_requirements = requirement_analysis.get("functional_requirements") or []
    covered_requirements = plan.get("covered_requirements") or []

    total_requirements = max(len(functional_requirements), 1)
    requirement_coverage = min(len(covered_requirements) / total_requirements, 1.0)

    repo_context_relevance = level_to_score(plan.get("repo_context_relevance", "medium"))
    architecture_consistency = level_to_score(plan.get("architecture_consistency", "medium"))
    testability = level_to_score(plan.get("testability", "medium"))
    simplicity = level_to_score(plan.get("simplicity", "medium"))

    risk = str(plan.get("risk", "medium")).strip().lower()
    low_risk = {"low": 1.0, "medium": 0.6, "high": 0.3}.get(risk, 0.6)

    score = (
        0.25 * requirement_coverage
        + 0.20 * repo_context_relevance
        + 0.20 * architecture_consistency
        + 0.15 * testability
        + 0.10 * simplicity
        + 0.10 * low_risk
        - failure_penalty
    )
    return round(max(score, 0.0), 4)


def _patch_simplicity_score(total_lines: int) -> float:
    """Give shorter patches a slightly higher score without over-punishing size."""
    total_lines = max(total_lines, 1)
    raw = 1 / math.log(total_lines + 2)
    best = 1 / math.log(3)
    return max(0.0, min(raw / best, 1.0))


def compute_final_score(
    execution_result: dict[str, Any],
    plan: dict[str, Any],
    failure_penalty: float,
) -> float:
    """Compute the final result score with the required formula."""
    test_pass_rate = float(execution_result.get("test_pass_rate") or 0.0)
    build_status = 1.0 if execution_result.get("build_status") else 0.0
    syntax_ok = 1.0 if execution_result.get("syntax_ok") else 0.0
    total_lines = int(execution_result.get("total_lines") or 80)
    patch_simplicity = _patch_simplicity_score(total_lines)
    initial_score = float(plan.get("initial_score") or 0.0)

    score = (
        0.60 * test_pass_rate
        + 0.15 * build_status
        + 0.10 * syntax_ok
        + 0.10 * patch_simplicity
        + 0.05 * initial_score
        - failure_penalty
    )
    return round(max(score, 0.0), 4)
