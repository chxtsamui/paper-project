"""Development strategy agent."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

try:
    from ..llm_client import LLMJSONError, call_llm_json
    from ..memory.failure_memory import FailureMemory
    from ..scoring import compute_initial_score, compute_repo_initial_score
except ImportError:  # Direct script execution from the project directory.
    from llm_client import LLMJSONError, call_llm_json
    from memory.failure_memory import FailureMemory
    from scoring import compute_initial_score, compute_repo_initial_score

logger = logging.getLogger(__name__)


class DevelopmentStrategyAgent:
    """Generate and score multiple development plans."""

    def __init__(self, prompt_path: str | None = None) -> None:
        base_dir = Path(__file__).resolve().parents[1]
        self.prompt_path = Path(prompt_path) if prompt_path else base_dir / "prompts" / "development_strategy.txt"

    def generate_plans(
        self,
        requirement: str,
        requirement_analysis: dict[str, Any],
        failure_memory: FailureMemory,
        repo_context: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        logger.info("Generating development strategies")
        template = self.prompt_path.read_text(encoding="utf-8")
        prompt = (
            template.replace("{requirement}", requirement)
            .replace("{requirement_analysis}", json.dumps(requirement_analysis, ensure_ascii=False, indent=2))
            .replace("{failure_memory}", json.dumps(failure_memory.records[-5:], ensure_ascii=False, indent=2))
        )
        if repo_context:
            prompt += "\n\n仓库上下文：\n" + json.dumps(self._compact_repo_context(repo_context), ensure_ascii=False, indent=2)
            prompt += """

请生成仓库级开发方案。不要默认创建全新的 main.py。方案必须包含 target_files、reuse_files、reuse_functions、repo_context_relevance、architecture_consistency。
"""

        try:
            data = call_llm_json(
                prompt,
                system_prompt="You are a conservative Python architecture planner. Output JSON only.",
                temperature=0.3,
            )
            raw_plans = data.get("plans", [])
        except (LLMJSONError, RuntimeError) as exc:
            logger.warning("Strategy generation failed, using fallback plans: %s", exc)
            raw_plans = self._fallback_repo_plans(requirement_analysis, repo_context) if repo_context else self._fallback_plans(requirement_analysis)

        if not isinstance(raw_plans, list) or not raw_plans:
            raw_plans = self._fallback_repo_plans(requirement_analysis, repo_context) if repo_context else self._fallback_plans(requirement_analysis)

        plans: list[dict[str, Any]] = []
        for index, raw_plan in enumerate(raw_plans[:3], start=1):
            if not isinstance(raw_plan, dict):
                continue
            plan = (
                self._normalize_repo_plan(raw_plan, index, requirement_analysis, repo_context)
                if repo_context
                else self._normalize_plan(raw_plan, index, requirement_analysis)
            )
            failure_penalty = failure_memory.compute_penalty(plan, requirement_analysis)
            plan["failure_penalty"] = failure_penalty
            plan["initial_score"] = (
                compute_repo_initial_score(plan, requirement_analysis, repo_context, failure_penalty)
                if repo_context
                else compute_initial_score(plan, requirement_analysis, failure_penalty)
            )
            plans.append(plan)

        return sorted(plans, key=lambda item: item["initial_score"], reverse=True)

    def _normalize_repo_plan(
        self,
        raw_plan: dict[str, Any],
        index: int,
        requirement_analysis: dict[str, Any],
        repo_context: dict[str, Any] | None,
    ) -> dict[str, Any]:
        functional_requirements = requirement_analysis.get("functional_requirements") or []
        covered = raw_plan.get("covered_requirements")
        if not isinstance(covered, list) or not covered:
            covered = functional_requirements

        target_files = raw_plan.get("target_files")
        if not isinstance(target_files, list) or not target_files:
            target_files = [
                item.get("file")
                for item in (repo_context or {}).get("recommended_edit_locations", [])
                if isinstance(item, dict) and item.get("file")
            ]
        if not target_files:
            target_files = [item.get("path") for item in (repo_context or {}).get("related_files", [])[:2] if isinstance(item, dict)]

        reuse_files = raw_plan.get("reuse_files")
        if not isinstance(reuse_files, list):
            reuse_files = [item.get("path") for item in (repo_context or {}).get("related_files", [])[2:5] if isinstance(item, dict)]

        reuse_functions = raw_plan.get("reuse_functions")
        if not isinstance(reuse_functions, list):
            reuse_functions = [item.get("name") for item in (repo_context or {}).get("related_functions", []) if isinstance(item, dict)]

        raw_architecture = str(raw_plan.get("architecture") or "repo_level_service_update")
        repo_architecture = raw_architecture if raw_architecture.startswith("repo_level") else "repo_level_service_update"
        raw_name = str(raw_plan.get("plan_name") or f"Repo Plan {index}")
        if raw_architecture in {"single_file_cli", "modular_python", "simple_class_based"}:
            raw_name = "Modify existing related files"

        return {
            "plan_id": str(raw_plan.get("plan_id") or f"plan_{index}"),
            "plan_name": raw_name,
            "description": str(raw_plan.get("description") or "Modify existing repository files and update tests."),
            "architecture": repo_architecture,
            "covered_requirements": [str(item) for item in covered],
            "target_files": [str(item) for item in target_files if item],
            "reuse_files": [str(item) for item in reuse_files if item],
            "reuse_functions": [str(item) for item in reuse_functions if item],
            "risk": self._level(raw_plan.get("risk"), default="medium"),
            "testability": self._level(raw_plan.get("testability"), default="high"),
            "simplicity": self._level(raw_plan.get("simplicity"), default="medium"),
            "architecture_clarity": self._level(raw_plan.get("architecture_clarity"), default="high"),
            "repo_context_relevance": self._level(raw_plan.get("repo_context_relevance"), default="high"),
            "architecture_consistency": self._level(raw_plan.get("architecture_consistency"), default="high"),
        }

    def _normalize_plan(
        self,
        raw_plan: dict[str, Any],
        index: int,
        requirement_analysis: dict[str, Any],
    ) -> dict[str, Any]:
        functional_requirements = requirement_analysis.get("functional_requirements") or []
        covered = raw_plan.get("covered_requirements")
        if not isinstance(covered, list) or not covered:
            covered = functional_requirements

        architecture = str(raw_plan.get("architecture") or "single_file_cli")
        allowed_architectures = {"single_file_cli", "modular_python", "simple_class_based"}
        if architecture not in allowed_architectures:
            architecture = "single_file_cli"

        return {
            "plan_id": str(raw_plan.get("plan_id") or f"plan_{index}"),
            "plan_name": str(raw_plan.get("plan_name") or f"Plan {index}"),
            "description": str(raw_plan.get("description") or "Use simple Python code to implement the requirement."),
            "architecture": architecture,
            "covered_requirements": [str(item) for item in covered],
            "risk": self._level(raw_plan.get("risk"), default="low"),
            "testability": self._level(raw_plan.get("testability"), default="high"),
            "simplicity": self._level(raw_plan.get("simplicity"), default="high"),
            "architecture_clarity": self._level(raw_plan.get("architecture_clarity"), default="high"),
        }

    @staticmethod
    def _level(value: Any, default: str) -> str:
        value = str(value or default).strip().lower()
        return value if value in {"low", "medium", "high"} else default

    @staticmethod
    def _fallback_plans(requirement_analysis: dict[str, Any]) -> list[dict[str, Any]]:
        functional_requirements = requirement_analysis.get("functional_requirements") or ["核心功能"]
        return [
            {
                "plan_id": "plan_1",
                "plan_name": "单文件 CLI 程序",
                "description": "使用一个 main.py 实现核心功能，保留 CLI 入口并暴露可测试函数或类。",
                "architecture": "single_file_cli",
                "covered_requirements": functional_requirements,
                "risk": "low",
                "testability": "high",
                "simplicity": "high",
                "architecture_clarity": "high",
            },
            {
                "plan_id": "plan_2",
                "plan_name": "基于类的简单 Python 程序",
                "description": "使用一个管理器类封装状态和行为，便于单元测试。",
                "architecture": "simple_class_based",
                "covered_requirements": functional_requirements,
                "risk": "low",
                "testability": "high",
                "simplicity": "high",
                "architecture_clarity": "high",
            },
            {
                "plan_id": "plan_3",
                "plan_name": "模块化 Python 程序",
                "description": "按领域逻辑拆分结构，当前仍保持无外部依赖。",
                "architecture": "modular_python",
                "covered_requirements": functional_requirements,
                "risk": "medium",
                "testability": "high",
                "simplicity": "medium",
                "architecture_clarity": "high",
            },
        ]

    @staticmethod
    def _fallback_repo_plans(
        requirement_analysis: dict[str, Any],
        repo_context: dict[str, Any] | None,
    ) -> list[dict[str, Any]]:
        functional_requirements = requirement_analysis.get("functional_requirements") or ["core requirement"]
        recommended = [
            item.get("file")
            for item in (repo_context or {}).get("recommended_edit_locations", [])
            if isinstance(item, dict) and item.get("file")
        ]
        related = [
            item.get("path")
            for item in (repo_context or {}).get("related_files", [])
            if isinstance(item, dict) and item.get("path")
        ]
        test_files = [str(item) for item in (repo_context or {}).get("test_files", [])]
        target_files = list(dict.fromkeys([str(item) for item in recommended + related[:2] + test_files[:1] if item]))
        if not target_files:
            target_files = ["main.py", "test_main.py"]
        reuse_functions = [
            str(item.get("name"))
            for item in (repo_context or {}).get("related_functions", [])
            if isinstance(item, dict) and item.get("name")
        ]
        return [
            {
                "plan_id": "plan_1",
                "plan_name": "Modify existing related files",
                "description": "Update the most relevant repository files and add or update tests.",
                "architecture": "repo_level_service_update",
                "covered_requirements": functional_requirements,
                "target_files": target_files,
                "reuse_files": related,
                "reuse_functions": reuse_functions,
                "risk": "low",
                "testability": "high",
                "simplicity": "high",
                "architecture_clarity": "high",
                "repo_context_relevance": "high",
                "architecture_consistency": "high",
            },
            {
                "plan_id": "plan_2",
                "plan_name": "Extend with a small module",
                "description": "Create a small module only if the existing structure has no clear home, while updating tests.",
                "architecture": "repo_level_small_module",
                "covered_requirements": functional_requirements,
                "target_files": target_files,
                "reuse_files": related,
                "reuse_functions": reuse_functions,
                "risk": "medium",
                "testability": "high",
                "simplicity": "medium",
                "architecture_clarity": "medium",
                "repo_context_relevance": "medium",
                "architecture_consistency": "medium",
            },
        ]

    @staticmethod
    def _compact_repo_context(repo_context: dict[str, Any]) -> dict[str, Any]:
        return {
            "repo_summary": repo_context.get("repo_summary", ""),
            "file_tree": repo_context.get("file_tree", [])[:50],
            "related_files": repo_context.get("related_files", [])[:10],
            "related_functions": repo_context.get("related_functions", [])[:10],
            "related_classes": repo_context.get("related_classes", [])[:10],
            "test_files": repo_context.get("test_files", [])[:10],
            "reuse_suggestions": repo_context.get("reuse_suggestions", [])[:10],
            "recommended_edit_locations": repo_context.get("recommended_edit_locations", [])[:10],
            "architecture_style": repo_context.get("architecture_style", "unknown"),
            "coding_style": repo_context.get("coding_style", "unknown"),
        }
