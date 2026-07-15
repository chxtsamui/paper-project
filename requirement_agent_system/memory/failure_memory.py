"""JSON-backed structured failure memory."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class PenaltyResult(dict):
    """Dictionary result that remains numeric-compatible with legacy scoring code."""

    def __init__(self, penalty: float = 0.0, memory_hits: list[dict[str, Any]] | None = None) -> None:
        super().__init__(penalty=round(float(penalty or 0.0), 4), memory_hits=memory_hits or [])

    def __float__(self) -> float:
        return float(self.get("penalty", 0.0) or 0.0)

    def __sub__(self, other: float) -> float:
        return float(self) - float(other)

    def __rsub__(self, other: float) -> float:
        return float(other) - float(self)


class DisabledFailureMemory:
    """Read-only empty memory view used when memory should not affect scoring."""

    records: list[dict[str, Any]] = []

    def compute_penalty(self, plan: dict[str, Any], requirement_analysis: dict[str, Any]) -> float:
        del plan, requirement_analysis
        return 0.0


class FailureMemory:
    """Persist and query structured failure experience records."""

    def __init__(self, path: str = "data/failure_memory.json") -> None:
        self.path = Path(path)
        self.records: list[dict[str, Any]] = self.load()

    @classmethod
    def disabled(cls) -> DisabledFailureMemory:
        return DisabledFailureMemory()

    def load(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text("[]", encoding="utf-8")
            return []

        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except json.JSONDecodeError:
            logger.warning("Failure memory JSON is invalid, starting with empty memory: %s", self.path)
            return []

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(self.records, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def add_failure(self, record: dict[str, Any]) -> None:
        normalized = {
            "memory_id": record.get("memory_id") or self._next_memory_id(),
            "task_type": str(record.get("task_type") or "unknown"),
            "requirement_summary": str(record.get("requirement_summary") or ""),
            "failed_plan_id": str(record.get("failed_plan_id") or ""),
            "failed_plan_name": str(record.get("failed_plan_name") or ""),
            "failed_architecture": str(record.get("failed_architecture") or ""),
            "target_files": list(record.get("target_files", []) or []),
            "error_source": str(record.get("error_source") or "Unknown"),
            "error_type": str(record.get("error_type") or "Unknown"),
            "severity": str(record.get("severity") or record.get("error_level") or "large"),
            "error_level": str(record.get("error_level") or record.get("severity") or "large"),
            "decision": str(record.get("decision") or "switch_plan"),
            "failure_reason": str(record.get("failure_reason") or ""),
            "lesson": str(record.get("lesson") or self._default_lesson(record)),
            "penalty": min(self.penalty_value(record.get("penalty", 0.0)), 0.4),
            "created_at": str(record.get("created_at") or datetime.now(timezone.utc).isoformat()),
            "repo_mode": bool(record.get("repo_mode", False)),
        }
        self.records.append(normalized)
        self.save()

    def compute_penalty(
        self,
        plan: dict[str, Any],
        requirement_analysis: dict[str, Any],
    ) -> PenaltyResult:
        """Return a structured memory penalty result, capped at 0.4."""
        task_type = str(requirement_analysis.get("task_type") or "unknown").lower()
        architecture = str(plan.get("architecture", "")).lower()
        plan_name = str(plan.get("plan_name", "")).lower()
        plan_targets = {str(item).lower() for item in plan.get("target_files", []) if item}
        penalty_total = 0.0
        memory_hits: list[dict[str, Any]] = []

        for record in self.records:
            record_penalty = min(self.penalty_value(record.get("penalty", 0.0)), 0.4)
            record_task_type = str(record.get("task_type", "unknown")).lower()
            failed_architecture = str(record.get("failed_architecture", "")).lower()
            error_source = str(record.get("error_source", "")).lower()
            error_type = str(record.get("error_type", "")).lower()
            severity = str(record.get("severity", record.get("error_level", ""))).lower()
            record_targets = {str(item).lower() for item in record.get("target_files", []) if item}
            hit_penalty = 0.0
            reasons: list[str] = []

            if record.get("repo_mode") and plan_targets and record_targets:
                overlap = plan_targets & record_targets
                if overlap and severity in {"context", "large"}:
                    hit_penalty += min(record_penalty, 0.2)
                    reasons.append("same target files had a severe previous failure")

            if task_type != "unknown" and task_type == record_task_type and architecture and architecture == failed_architecture:
                if "planning-level" in error_source:
                    hit_penalty += 0.15
                    reasons.append("same task type and architecture had a planning-level failure")
                else:
                    hit_penalty += 0.05
                    reasons.append("same task type and architecture appeared in memory")

            if architecture and architecture == failed_architecture and error_type:
                hit_penalty += 0.10
                reasons.append("same architecture and error type appeared in memory")

            failed_name = str(record.get("failed_plan_name", "")).lower()
            if self._has_similar_words(plan_name, failed_name):
                hit_penalty += min(record_penalty * 0.5, 0.10)
                reasons.append("plan name is similar to a previously failed plan")

            if hit_penalty <= 0.0:
                continue

            hit_penalty = round(min(hit_penalty, 0.4), 4)
            penalty_total += hit_penalty
            memory_hits.append(
                {
                    "memory_id": record.get("memory_id", ""),
                    "reason": "; ".join(dict.fromkeys(reasons)),
                    "penalty": hit_penalty,
                }
            )
            if penalty_total >= 0.4:
                break

        return PenaltyResult(min(penalty_total, 0.4), memory_hits)

    def _next_memory_id(self) -> str:
        max_index = 0
        for record in self.records:
            memory_id = str(record.get("memory_id", ""))
            if not memory_id.startswith("mem_"):
                continue
            try:
                max_index = max(max_index, int(memory_id.split("_", 1)[1]))
            except ValueError:
                continue
        return f"mem_{max_index + 1:03d}"

    @staticmethod
    def penalty_value(value: Any, default: float = 0.0) -> float:
        if isinstance(value, dict):
            value = value.get("penalty", default)
        try:
            return float(value if value is not None else default)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _default_lesson(record: dict[str, Any]) -> str:
        task_type = str(record.get("task_type") or "unknown")
        architecture = str(record.get("failed_architecture") or "this architecture")
        error_source = str(record.get("error_source") or "Unknown")
        error_type = str(record.get("error_type") or "Unknown")
        if "Planning-level" in error_source:
            return f"For {task_type} tasks, review requirement coverage before reusing {architecture}."
        if error_type in {"MissingFunction", "NameError", "AttributeError"}:
            return "Check generated APIs against tests and the selected plan before retrying."
        return f"Previous {error_source} with {error_type} should be considered before selecting a similar plan."

    @staticmethod
    def _has_similar_words(left: str, right: str) -> bool:
        left_words = {word for word in left.replace("_", " ").split() if len(word) >= 3}
        right_words = {word for word in right.replace("_", " ").split() if len(word) >= 3}
        return bool(left_words & right_words)
