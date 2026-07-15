"""Requirement analysis agent."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

try:
    from ..llm_client import LLMJSONError, call_llm_json
except ImportError:  # Direct script execution from the project directory.
    from llm_client import LLMJSONError, call_llm_json

logger = logging.getLogger(__name__)


class RequirementAnalysisAgent:
    """Extract structured requirements from a natural-language document."""

    REQUIRED_KEYS = [
        "summary",
        "functional_requirements",
        "inputs",
        "outputs",
        "constraints",
        "edge_cases",
        "testable_points",
    ]

    def __init__(self, prompt_path: str | None = None) -> None:
        base_dir = Path(__file__).resolve().parents[1]
        self.prompt_path = Path(prompt_path) if prompt_path else base_dir / "prompts" / "requirement_analysis.txt"

    def analyze(self, requirement: str) -> dict[str, Any]:
        logger.info("Analyzing requirement")
        template = self.prompt_path.read_text(encoding="utf-8")
        prompt = template.replace("{requirement}", requirement)
        try:
            data = call_llm_json(
                prompt,
                system_prompt="You are a precise requirement analysis agent. Output JSON only.",
                temperature=0.1,
            )
        except (LLMJSONError, RuntimeError) as exc:
            logger.warning("Requirement analysis failed, using fallback: %s", exc)
            data = self._fallback(requirement)
        return self._normalize(data, requirement)

    def _normalize(self, data: dict[str, Any], requirement: str) -> dict[str, Any]:
        normalized: dict[str, Any] = {}
        for key in self.REQUIRED_KEYS:
            if key == "summary":
                normalized[key] = str(data.get(key) or requirement[:120])
            else:
                value = data.get(key)
                if isinstance(value, list):
                    normalized[key] = [str(item) for item in value if str(item).strip()]
                elif value:
                    normalized[key] = [str(value)]
                else:
                    normalized[key] = []

        if not normalized["functional_requirements"]:
            normalized["functional_requirements"] = ["实现需求中描述的核心功能"]
        if not normalized["testable_points"]:
            normalized["testable_points"] = normalized["functional_requirements"][:]
        return normalized

    def _fallback(self, requirement: str) -> dict[str, Any]:
        return {
            "summary": requirement[:120],
            "functional_requirements": ["实现需求中描述的核心功能"],
            "inputs": ["需求中描述的输入参数"],
            "outputs": ["需求中描述的输出结果"],
            "constraints": ["使用 Python 标准库实现"],
            "edge_cases": ["空输入或不存在的查询目标"],
            "testable_points": ["核心功能可以被 pytest 验证"],
        }
