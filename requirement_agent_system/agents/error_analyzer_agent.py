"""Rule-first execution error analyzer."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any

try:
    from ..llm_client import LLMJSONError, call_llm_json
except ImportError:  # Direct script execution from the project directory.
    from llm_client import LLMJSONError, call_llm_json

logger = logging.getLogger(__name__)


V2_ERROR_SOURCES = {
    "Requirement-level Error",
    "Planning-level Error",
    "Implementation-level Error",
    "Test-level Error",
    "Environment-level Error",
}

V2_ERROR_TYPES = {
    "SyntaxError",
    "ImportError",
    "NameError",
    "AttributeError",
    "MissingFunction",
    "WrongOutput",
    "RequirementMismatch",
    "IncompleteImplementation",
    "TestImportMismatch",
    "Timeout",
    "EnvironmentError",
    "Unknown",
    "None",
}

V2_RESPONSIBLE_STAGES = {
    "RequirementAnalysisAgent",
    "DevelopmentStrategyAgent",
    "CodeGenerationAgent",
    "ExecutorAgent",
    "Unknown",
}


def normalize_error_analysis(
    analysis: dict[str, Any] | None,
    legacy_result: dict[str, Any] | None = None,
    include_v2: bool = True,
) -> dict[str, Any]:
    """Normalize legacy/V2 error analysis data while preserving old fields."""
    legacy = legacy_result or {}
    data = dict(analysis or {})

    decision = str(data.get("decision") or legacy.get("decision") or "switch_plan")
    if decision not in {"success", "repair", "switch_plan", "retrieve_more_context"}:
        decision = str(legacy.get("decision") or "switch_plan")

    normalized: dict[str, Any] = {
        "error_type": str(data.get("error_type") or legacy.get("error_type") or "Unknown"),
        "error_level": str(data.get("error_level") or legacy.get("error_level") or "large"),
        "decision": decision,
        "reason": str(data.get("reason") or legacy.get("reason") or ""),
        "failure_penalty": float(data.get("failure_penalty", legacy.get("failure_penalty", 0.25)) or 0.0),
    }

    if not include_v2:
        return normalized

    error_source = str(data.get("error_source") or "Implementation-level Error")
    if error_source not in V2_ERROR_SOURCES:
        error_source = "Implementation-level Error"

    severity = str(data.get("severity") or normalized["error_level"] or "large")
    if severity not in {"small", "medium", "large"}:
        severity = "large"

    responsible_stage = str(data.get("responsible_stage") or "Unknown")
    if responsible_stage not in V2_RESPONSIBLE_STAGES:
        responsible_stage = "Unknown"

    suggested_decision = str(data.get("suggested_decision") or _suggested_from_legacy_decision(normalized["decision"]))
    if suggested_decision not in {"success", "repair_code", "switch_plan", "regenerate_tests"}:
        suggested_decision = _suggested_from_legacy_decision(normalized["decision"])

    error_type = str(data.get("error_type") or normalized["error_type"] or "Unknown")
    if error_type not in V2_ERROR_TYPES:
        error_type = "Unknown"

    normalized.update(
        {
            "error_source": error_source,
            "error_type": error_type,
            "severity": severity,
            "responsible_stage": responsible_stage,
            "suggested_decision": suggested_decision,
            "affected_requirements": _as_string_list(data.get("affected_requirements")),
            "evidence": _as_string_list(data.get("evidence")),
            "confidence": float(data.get("confidence", 0.0) or 0.0),
        }
    )
    return normalized


def _as_string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item) for item in value if str(item).strip()]


def _suggested_from_legacy_decision(decision: str) -> str:
    if decision == "success":
        return "success"
    if decision == "repair":
        return "repair_code"
    return "switch_plan"


def _covered_requirement_ids(selected_plan: dict[str, Any]) -> list[str]:
    ids = selected_plan.get("covered_requirement_ids")
    if isinstance(ids, list):
        return [str(item) for item in ids if str(item).strip()]
    return []


def _evidence_from_execution(execution_result: dict[str, Any]) -> list[str]:
    evidence: list[str] = []
    for key in ["failed_test_names", "missing_symbols", "import_errors", "assertion_errors", "traceback_summary"]:
        value = execution_result.get(key)
        if isinstance(value, list):
            evidence.extend(str(item) for item in value if str(item).strip())
    if execution_result.get("failed_tests"):
        evidence.append(f"failed_tests={execution_result.get('failed_tests')}")
    if execution_result.get("test_pass_rate") is not None:
        evidence.append(f"test_pass_rate={execution_result.get('test_pass_rate')}")
    return _unique(evidence)[:12]


def _unique(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result


def _v2_error_type_from_legacy(error_type: str) -> str:
    mapping = {
        "SyntaxError": "SyntaxError",
        "ImportError": "ImportError",
        "ImportPathError": "ImportError",
        "ModuleNotFoundError": "ImportError",
        "NameError": "NameError",
        "AttributeError": "AttributeError",
        "TestFailure": "WrongOutput",
        "AssertionError": "WrongOutput",
        "ArchitectureMismatch": "IncompleteImplementation",
    }
    return mapping.get(error_type, "Unknown")


class ErrorAnalyzerAgent:
    """Classify execution errors and decide repair vs plan switching."""

    def __init__(self, prompt_path: str | None = None) -> None:
        base_dir = Path(__file__).resolve().parents[1]
        self.prompt_path = Path(prompt_path) if prompt_path else base_dir / "prompts" / "error_analysis.txt"

    def analyze(
        self,
        execution_result: dict[str, Any],
        selected_plan: dict[str, Any],
        repair_attempts: int,
        max_repair_attempts: int,
        repo_context: dict[str, Any] | None = None,
        generated_files: dict[str, str] | None = None,
        use_error_analyzer_v2: bool | None = None,
    ) -> dict[str, Any]:
        include_v2 = self._use_v2(use_error_analyzer_v2)
        if execution_result.get("success") is True:
            legacy_result = {
                "error_type": "None",
                "error_level": "small",
                "decision": "success",
                "reason": "All syntax checks and pytest tests passed.",
                "failure_penalty": 0.0,
            }
            return self._finish_analysis(legacy_result, execution_result, selected_plan, include_v2)

        error_log = f"{execution_result.get('error_log', '')}\n{execution_result.get('stderr', '')}\n{execution_result.get('stdout', '')}"
        error_type = self._detect_error_type(error_log, execution_result, repo_context)
        failure_penalty = self._penalty(error_type, execution_result, repair_attempts, max_repair_attempts)

        if repo_context and self._is_context_error(error_log, error_type, selected_plan, repo_context, generated_files, repair_attempts):
            legacy_result = {
                "error_type": error_type if error_type != "Unknown" else "WrongContext",
                "error_level": "context",
                "decision": "retrieve_more_context" if repair_attempts < max_repair_attempts else "switch_plan",
                "reason": "The failure suggests missing or incorrect repository context.",
                "failure_penalty": min(max(failure_penalty, 0.25), 0.4),
            }
            return self._finish_analysis(legacy_result, execution_result, selected_plan, include_v2)

        if self._is_large_error(execution_result, error_type, repair_attempts, max_repair_attempts):
            legacy_result = {
                "error_type": error_type,
                "error_level": "large",
                "decision": "switch_plan",
                "reason": self._large_reason(execution_result, repair_attempts, max_repair_attempts),
                "failure_penalty": failure_penalty,
            }
            return self._finish_analysis(legacy_result, execution_result, selected_plan, include_v2)

        if self._is_small_repairable(execution_result, error_type, repair_attempts, max_repair_attempts):
            legacy_result = {
                "error_type": error_type,
                "error_level": "small",
                "decision": "repair",
                "reason": "The error appears localized and repair attempts remain.",
                "failure_penalty": failure_penalty,
            }
            return self._finish_analysis(legacy_result, execution_result, selected_plan, include_v2)

        legacy_result = self._llm_fallback(execution_result, selected_plan, repair_attempts, max_repair_attempts, error_type)
        return self._finish_analysis(legacy_result, execution_result, selected_plan, include_v2)

    @staticmethod
    def _use_v2(use_error_analyzer_v2: bool | None) -> bool:
        if use_error_analyzer_v2 is not None:
            return use_error_analyzer_v2
        return "--use-error-analyzer-v2" in sys.argv

    def _finish_analysis(
        self,
        legacy_result: dict[str, Any],
        execution_result: dict[str, Any],
        selected_plan: dict[str, Any],
        include_v2: bool,
    ) -> dict[str, Any]:
        if not include_v2:
            return normalize_error_analysis(legacy_result, legacy_result, include_v2=False)
        v2_diagnosis = self._diagnose_v2(execution_result, selected_plan, legacy_result)
        return normalize_error_analysis(v2_diagnosis, legacy_result, include_v2=True)

    def _diagnose_v2(
        self,
        execution_result: dict[str, Any],
        selected_plan: dict[str, Any],
        legacy_result: dict[str, Any],
    ) -> dict[str, Any]:
        del self
        output = f"{execution_result.get('error_log', '')}\n{execution_result.get('stderr', '')}\n{execution_result.get('stdout', '')}"
        evidence = _evidence_from_execution(execution_result)
        affected_requirements = _covered_requirement_ids(selected_plan)

        if execution_result.get("success") is True:
            return {
                "error_source": "Implementation-level Error",
                "error_type": "None",
                "severity": "small",
                "responsible_stage": "Unknown",
                "suggested_decision": "success",
                "affected_requirements": [],
                "evidence": [],
                "failure_penalty": legacy_result.get("failure_penalty", 0.0),
                "confidence": 1.0,
                "reason": legacy_result.get("reason", "All syntax checks and pytest tests passed."),
            }

        if execution_result.get("timeout") is True:
            return {
                "error_source": "Implementation-level Error",
                "error_type": "Timeout",
                "severity": "large",
                "responsible_stage": "CodeGenerationAgent",
                "suggested_decision": "switch_plan",
                "affected_requirements": affected_requirements,
                "evidence": evidence or ["Execution timed out."],
                "failure_penalty": legacy_result.get("failure_penalty", 0.30),
                "confidence": 0.95,
                "reason": "Execution timed out, suggesting an inefficient or non-terminating implementation.",
            }

        if execution_result.get("syntax_ok") is False or "SyntaxError" in output:
            return {
                "error_source": "Implementation-level Error",
                "error_type": "SyntaxError",
                "severity": "small",
                "responsible_stage": "CodeGenerationAgent",
                "suggested_decision": "repair_code",
                "affected_requirements": affected_requirements,
                "evidence": evidence,
                "failure_penalty": legacy_result.get("failure_penalty", 0.10),
                "confidence": 0.95,
                "reason": "Generated code has a syntax error and should be repaired without changing the plan.",
            }

        import_errors = execution_result.get("import_errors") or []
        if import_errors or "ImportError" in output or "ModuleNotFoundError" in output:
            error_source = "Environment-level Error" if "ModuleNotFoundError" in output else "Implementation-level Error"
            return {
                "error_source": error_source,
                "error_type": "ImportError",
                "severity": "small",
                "responsible_stage": "CodeGenerationAgent",
                "suggested_decision": "repair_code",
                "affected_requirements": affected_requirements,
                "evidence": evidence,
                "failure_penalty": legacy_result.get("failure_penalty", 0.10),
                "confidence": 0.90,
                "reason": "Import failure indicates a localized dependency, module, or symbol issue.",
            }

        missing_symbols = execution_result.get("missing_symbols") or []
        if missing_symbols:
            return {
                "error_source": "Implementation-level Error",
                "error_type": "MissingFunction",
                "severity": "small",
                "responsible_stage": "CodeGenerationAgent",
                "suggested_decision": "repair_code",
                "affected_requirements": affected_requirements,
                "evidence": evidence,
                "failure_penalty": legacy_result.get("failure_penalty", 0.15),
                "confidence": 0.90,
                "reason": "Execution output reports missing symbols, so the generated implementation likely omitted required functions or classes.",
            }

        failed_tests = int(execution_result.get("failed_tests") or 0)
        pass_rate = float(execution_result.get("test_pass_rate") or 0.0)
        if failed_tests > 0 and pass_rate >= 0.5:
            return {
                "error_source": "Implementation-level Error",
                "error_type": "WrongOutput",
                "severity": "small",
                "responsible_stage": "CodeGenerationAgent",
                "suggested_decision": "repair_code",
                "affected_requirements": affected_requirements,
                "evidence": evidence,
                "failure_penalty": legacy_result.get("failure_penalty", 0.15),
                "confidence": 0.85,
                "reason": "Some tests pass and failures look localized, so code repair is likely appropriate.",
            }

        if failed_tests > 0 and pass_rate < 0.4:
            return {
                "error_source": "Planning-level Error",
                "error_type": "IncompleteImplementation",
                "severity": "large",
                "responsible_stage": "DevelopmentStrategyAgent",
                "suggested_decision": "switch_plan",
                "affected_requirements": affected_requirements,
                "evidence": evidence,
                "failure_penalty": legacy_result.get("failure_penalty", 0.30),
                "confidence": 0.80,
                "reason": "Most tests fail, suggesting the selected plan or generated implementation is incomplete.",
            }

        return {
            "error_source": "Implementation-level Error",
            "error_type": _v2_error_type_from_legacy(str(legacy_result.get("error_type") or "Unknown")),
            "severity": str(legacy_result.get("error_level") or "large") if str(legacy_result.get("error_level") or "large") in {"small", "medium", "large"} else "large",
            "responsible_stage": "Unknown",
            "suggested_decision": _suggested_from_legacy_decision(str(legacy_result.get("decision") or "switch_plan")),
            "affected_requirements": affected_requirements,
            "evidence": evidence,
            "failure_penalty": legacy_result.get("failure_penalty", 0.25),
            "confidence": 0.60,
            "reason": legacy_result.get("reason", "Fallback V2 diagnosis based on legacy error analysis."),
        }

    @staticmethod
    def _detect_error_type(error_log: str, execution_result: dict[str, Any], repo_context: dict[str, Any] | None = None) -> str:
        if "Missing required files" in error_log:
            return "ArchitectureMismatch"
        if repo_context:
            lowered = error_log.lower()
            if "no module named" in lowered or "cannot import name" in lowered:
                return "ImportPathError"
            if "importerror" in lowered or "modulenotfounderror" in lowered:
                return "ImportPathError"
            if "attributeerror" in lowered and ("object has no attribute" in lowered or "has no attribute" in lowered):
                return "CrossFileInconsistency"
            if "collected 0 items" in lowered or "no tests ran" in lowered:
                return "TestLocationMismatch"
        for name in ["SyntaxError", "ImportError", "ModuleNotFoundError", "NameError", "TypeError", "AssertionError"]:
            if name in error_log:
                return "ImportError" if name == "ModuleNotFoundError" else name
        if execution_result.get("failed_tests", 0) > 0:
            return "TestFailure"
        if not execution_result.get("build_status") and execution_result.get("syntax_ok"):
            return "ArchitectureMismatch"
        return "Unknown"

    @staticmethod
    def _is_context_error(
        error_log: str,
        error_type: str,
        selected_plan: dict[str, Any],
        repo_context: dict[str, Any],
        generated_files: dict[str, str] | None,
        repair_attempts: int,
    ) -> bool:
        related = {
            str(item.get("path"))
            for item in repo_context.get("related_files", [])
            if isinstance(item, dict) and item.get("path")
        }
        recommended = {
            str(item.get("file"))
            for item in repo_context.get("recommended_edit_locations", [])
            if isinstance(item, dict) and item.get("file")
        }
        generated = set((generated_files or {}).keys())
        if generated and related and not generated & (related | recommended):
            return True
        if error_type in {"ImportPathError", "TestLocationMismatch"}:
            return repair_attempts == 0
        lowered = error_log.lower()
        return "cannot import" in lowered or "no module named" in lowered

    @staticmethod
    def _is_small_repairable(
        execution_result: dict[str, Any],
        error_type: str,
        repair_attempts: int,
        max_repair_attempts: int,
    ) -> bool:
        if repair_attempts >= max_repair_attempts:
            return False
        if error_type in {"SyntaxError", "ImportError", "ImportPathError", "NameError", "TypeError"}:
            return True
        total_tests = int(execution_result.get("total_tests") or 0)
        failed_tests = int(execution_result.get("failed_tests") or 0)
        pass_rate = float(execution_result.get("test_pass_rate") or 0.0)
        if total_tests > 0 and failed_tests <= total_tests / 2:
            return True
        return pass_rate >= 0.5

    @staticmethod
    def _is_large_error(
        execution_result: dict[str, Any],
        error_type: str,
        repair_attempts: int,
        max_repair_attempts: int,
    ) -> bool:
        if repair_attempts >= max_repair_attempts:
            return True
        if error_type == "ArchitectureMismatch":
            return True
        pass_rate = float(execution_result.get("test_pass_rate") or 0.0)
        total_tests = int(execution_result.get("total_tests") or 0)
        failed_tests = int(execution_result.get("failed_tests") or 0)
        if total_tests > 0 and failed_tests > total_tests / 2:
            return True
        if total_tests > 0 and pass_rate < 0.4:
            return True
        if not execution_result.get("build_status") and error_type not in {"SyntaxError", "ImportError"}:
            return True
        return False

    @staticmethod
    def _penalty(
        error_type: str,
        execution_result: dict[str, Any],
        repair_attempts: int,
        max_repair_attempts: int,
    ) -> float:
        if repair_attempts >= max_repair_attempts:
            return 0.35
        if error_type in {"SyntaxError", "ImportError", "ImportPathError", "NameError", "TypeError"}:
            return 0.10
        if error_type == "ArchitectureMismatch":
            return 0.40
        if error_type in {"WrongContext", "TestLocationMismatch", "CrossFileInconsistency"}:
            return 0.30
        total_tests = int(execution_result.get("total_tests") or 0)
        failed_tests = int(execution_result.get("failed_tests") or 0)
        if total_tests > 0 and failed_tests > total_tests / 2:
            return 0.30
        if failed_tests > 0:
            return 0.15
        return 0.25

    @staticmethod
    def _large_reason(
        execution_result: dict[str, Any],
        repair_attempts: int,
        max_repair_attempts: int,
    ) -> str:
        if repair_attempts >= max_repair_attempts:
            return "Maximum repair attempts reached."
        if float(execution_result.get("test_pass_rate") or 0.0) < 0.4 and execution_result.get("total_tests", 0):
            return "Most tests are failing, suggesting the current plan is unreliable."
        return "The failure is structural or pytest cannot run reliably."

    def _llm_fallback(
        self,
        execution_result: dict[str, Any],
        selected_plan: dict[str, Any],
        repair_attempts: int,
        max_repair_attempts: int,
        error_type: str,
    ) -> dict[str, Any]:
        template = self.prompt_path.read_text(encoding="utf-8")
        prompt = (
            template.replace("{execution_result}", json.dumps(execution_result, ensure_ascii=False, indent=2))
            .replace("{selected_plan}", json.dumps(selected_plan, ensure_ascii=False, indent=2))
            .replace("{repair_attempts}", str(repair_attempts))
            .replace("{max_repair_attempts}", str(max_repair_attempts))
        )
        try:
            data = call_llm_json(
                prompt,
                system_prompt="You are an error analysis assistant. Output JSON only.",
                temperature=0.1,
            )
        except (LLMJSONError, RuntimeError) as exc:
            logger.warning("LLM error analysis failed, using default switch decision: %s", exc)
            data = {}

        decision = str(data.get("decision") or "switch_plan")
        if decision not in {"repair", "switch_plan", "retrieve_more_context"}:
            decision = "switch_plan"
        if repair_attempts >= max_repair_attempts:
            decision = "switch_plan"

        return {
            "error_type": str(data.get("error_type") or error_type or "Unknown"),
            "error_level": str(data.get("error_level") or ("small" if decision == "repair" else "large")),
            "decision": decision,
            "reason": str(data.get("reason") or "Fallback error analysis decision."),
            "failure_penalty": min(float(data.get("failure_penalty", 0.25) or 0.25), 0.4),
        }
