"""Requirement-driven multi-agent pipeline controller."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

try:
    from .config import PipelineConfig
    from .agents.code_generation_agent import CodeGenerationAgent
    from .agents.development_strategy_agent import DevelopmentStrategyAgent
    from .agents.error_analyzer_agent import ErrorAnalyzerAgent
    from .agents.executor_agent import ExecutorAgent
    from .agents.repo_context_agent import RepoContextAgent
    from .agents.requirement_analysis_agent import RequirementAnalysisAgent
    from .memory.failure_memory import FailureMemory
    from .scoring import compute_final_score
except ImportError:  # Direct script execution from the project directory.
    from config import PipelineConfig
    from agents.code_generation_agent import CodeGenerationAgent
    from agents.development_strategy_agent import DevelopmentStrategyAgent
    from agents.error_analyzer_agent import ErrorAnalyzerAgent
    from agents.executor_agent import ExecutorAgent
    from agents.repo_context_agent import RepoContextAgent
    from agents.requirement_analysis_agent import RequirementAnalysisAgent
    from memory.failure_memory import FailureMemory
    from scoring import compute_final_score

logger = logging.getLogger(__name__)


class RequirementDrivenPipeline:
    """Plain-Python pipeline for requirement analysis, planning, generation, and repair."""

    def __init__(
        self,
        max_plans: int = 3,
        max_repair_attempts: int = 2,
        memory_path: str = "data/failure_memory.json",
        config: PipelineConfig | None = None,
    ) -> None:
        base_dir = Path(__file__).resolve().parent
        memory = Path(memory_path)
        self.config = config or PipelineConfig()
        self.max_plans = max_plans
        self.max_repair_attempts = max_repair_attempts
        self.failure_memory = FailureMemory(str(memory if memory.is_absolute() else base_dir / memory))
        self.requirement_agent = RequirementAnalysisAgent()
        self.strategy_agent = DevelopmentStrategyAgent()
        self.code_agent = CodeGenerationAgent()
        self.executor_agent = ExecutorAgent()
        self.error_agent = ErrorAnalyzerAgent()
        self.repo_context_agent = RepoContextAgent()

    def run(self, requirement: str, repo_path: str | None = None) -> dict[str, Any]:
        logger.info("Starting pipeline")
        history: list[dict[str, Any]] = []
        failure_memory_added: list[dict[str, Any]] = []
        best_failed_result: dict[str, Any] | None = None
        repo_mode = repo_path is not None

        requirement_analysis = self.requirement_agent.analyze(requirement)
        repo_context: dict[str, Any] | None = None
        if repo_path:
            repo_context = self.repo_context_agent.analyze(requirement, requirement_analysis, repo_path)
            history.append(
                {
                    "step": "repo_context",
                    "stage": "repo_context",
                    "plan_id": None,
                    "plan_name": None,
                    "initial_score": 0.0,
                    "repair_attempt": 0,
                    "execution_result": {},
                    "error_analysis": {},
                    "suggested_decision": None,
                    "actual_decision": None,
                    "mapped_decision": None,
                    "error_source": "Unknown",
                    "severity": "Unknown",
                    "routing_enabled": self.config.use_error_routing,
                    "repo_context": self._compact_repo_context(repo_context),
                }
            )

        planning_memory = self.failure_memory if self.config.use_failure_memory else FailureMemory.disabled()
        plans = self.strategy_agent.generate_plans(requirement, requirement_analysis, planning_memory, repo_context=repo_context)
        plans = sorted(plans, key=lambda plan: plan.get("initial_score", 0.0), reverse=True)[: self.max_plans]

        for plan in plans:
            logger.info("Trying plan %s with score %.4f", plan["plan_id"], plan["initial_score"])
            generation = self.code_agent.generate(requirement, requirement_analysis, plan, repo_context=repo_context, repo_path=repo_path)
            files = generation["files"]
            execution_result = self.executor_agent.execute(
                files=files,
                test_command=generation["test_command"],
                run_command=generation["run_command"],
                repo_path=repo_path,
            )
            error_analysis = self.error_agent.analyze(
                execution_result=execution_result,
                selected_plan=plan,
                repair_attempts=0,
                max_repair_attempts=self.max_repair_attempts,
                repo_context=repo_context,
                generated_files=files,
                use_error_analyzer_v2=self.config.use_error_analyzer_v2,
            )
            route = self._route_decision(error_analysis)
            self._append_history(history, "generate", plan, 0, execution_result, error_analysis, route)
            best_failed_result = self._maybe_update_best_failed(
                best_failed_result,
                requirement,
                requirement_analysis,
                plan,
                files,
                execution_result,
                error_analysis,
            )

            if route["legacy_decision"] == "success":
                return self._success_result(requirement, requirement_analysis, plan, files, execution_result, history, failure_memory_added, repo_mode, repo_context)

            repair_attempt = 0
            while route["legacy_decision"] in {"repair", "retrieve_more_context", "regenerate_tests"} and repair_attempt < self.max_repair_attempts:
                if route["legacy_decision"] == "retrieve_more_context" and repo_path:
                    repo_context = self.repo_context_agent.analyze(
                        requirement + "\n\n错误日志：\n" + str(execution_result.get("error_log", "")),
                        requirement_analysis,
                        repo_path,
                    )
                    self._merge_plan_targets_from_context(plan, repo_context)
                    history.append(
                        {
                            "step": "retrieve_more_context",
                            "stage": "retrieve_more_context",
                            "plan_id": plan.get("plan_id"),
                            "plan_name": plan.get("plan_name"),
                            "initial_score": plan.get("initial_score", 0.0),
                            "repair_attempt": repair_attempt,
                            "execution_result": execution_result,
                            "error_analysis": error_analysis,
                            "suggested_decision": route.get("suggested_decision"),
                            "actual_decision": route.get("actual_decision"),
                            "mapped_decision": route.get("mapped_decision"),
                            "error_source": error_analysis.get("error_source", "Unknown"),
                            "severity": error_analysis.get("severity", error_analysis.get("error_level", "Unknown")),
                            "routing_enabled": route.get("routing_enabled", False),
                            "repo_context": self._compact_repo_context(repo_context),
                        }
                    )
                repair_attempt += 1
                if route["legacy_decision"] == "regenerate_tests":
                    generation = self._regenerate_tests(
                        requirement=requirement,
                        requirement_analysis=requirement_analysis,
                        selected_plan=plan,
                        previous_files=files,
                        execution_result=execution_result,
                        error_analysis=error_analysis,
                        repo_context=repo_context,
                        repo_path=repo_path,
                    )
                    history_stage = "regenerate_tests"
                else:
                    generation = self.code_agent.repair(
                        requirement=requirement,
                        requirement_analysis=requirement_analysis,
                        selected_plan=plan,
                        previous_files=files,
                        error_feedback={
                            "execution_result": execution_result,
                            "error_analysis": error_analysis,
                        },
                        repo_context=repo_context,
                        repo_path=repo_path,
                    )
                    history_stage = "repair"
                files = generation["files"]
                execution_result = self.executor_agent.execute(
                    files=files,
                    test_command=generation["test_command"],
                    run_command=generation["run_command"],
                    repo_path=repo_path,
                )
                error_analysis = self.error_agent.analyze(
                    execution_result=execution_result,
                    selected_plan=plan,
                    repair_attempts=repair_attempt,
                    max_repair_attempts=self.max_repair_attempts,
                    repo_context=repo_context,
                    generated_files=files,
                    use_error_analyzer_v2=self.config.use_error_analyzer_v2,
                )
                route = self._route_decision(error_analysis)
                self._append_history(history, history_stage, plan, repair_attempt, execution_result, error_analysis, route)
                best_failed_result = self._maybe_update_best_failed(
                    best_failed_result,
                    requirement,
                    requirement_analysis,
                    plan,
                    files,
                    execution_result,
                    error_analysis,
                )

                if route["legacy_decision"] == "success":
                    return self._success_result(
                        requirement,
                        requirement_analysis,
                        plan,
                        files,
                        execution_result,
                        history,
                        failure_memory_added,
                        repo_mode,
                        repo_context,
                    )

            if self._should_write_failure_memory(route, error_analysis, repair_attempt):
                failure_record = self._make_failure_record(requirement_analysis, plan, error_analysis, route)
                self.failure_memory.add_failure(failure_record)
                failure_memory_added.append(self.failure_memory.records[-1] if self.failure_memory.records else failure_record)

        if best_failed_result is None:
            best_failed_result = {
                "best_plan": plans[0] if plans else {},
                "final_files": {},
                "execution_result": {},
            }

        return {
            "success": False,
            "system_version": self._system_version(),
            "config": self._config_dict(),
            "requirement": requirement,
            "requirement_analysis": requirement_analysis,
            "best_plan": best_failed_result.get("best_plan", {}),
            "final_files": best_failed_result.get("final_files", {}),
            "execution_result": best_failed_result.get("execution_result", {}),
            "history": history,
            "failure_memory_added": failure_memory_added,
            "repo_mode": repo_mode,
            "repo_context": repo_context,
        }

    def _system_version(self) -> str:
        return self.config.system_version()

    def _config_dict(self) -> dict[str, object]:
        return self.config.to_dict()

    def _route_decision(self, error_analysis: dict[str, Any]) -> dict[str, Any]:
        """Map V2 diagnostic suggestions onto the legacy pipeline control flow."""
        legacy_decision = str(error_analysis.get("decision") or "switch_plan")
        if legacy_decision not in {"success", "repair", "switch_plan", "retrieve_more_context"}:
            legacy_decision = "switch_plan"

        suggested_decision = str(
            error_analysis.get("suggested_decision") or self._suggested_from_legacy_decision(legacy_decision)
        )
        if suggested_decision not in {"success", "repair_code", "switch_plan", "regenerate_tests"}:
            suggested_decision = self._suggested_from_legacy_decision(legacy_decision)

        if not self.config.use_error_routing:
            return {
                "suggested_decision": suggested_decision,
                "actual_decision": legacy_decision,
                "legacy_decision": legacy_decision,
                "mapped_decision": None,
                "routing_enabled": False,
            }

        mapped_decision: str | None = None
        if suggested_decision == "success":
            actual_decision = "success"
            legacy_decision = "success"
        elif suggested_decision == "repair_code":
            actual_decision = "repair_code"
            legacy_decision = "repair"
        elif suggested_decision == "switch_plan":
            actual_decision = "switch_plan"
            legacy_decision = "switch_plan"
        elif suggested_decision == "regenerate_tests":
            if (
                self.config.allow_test_regeneration
                and not self.config.benchmark_mode
                and callable(getattr(self.code_agent, "regenerate_tests", None))
            ):
                actual_decision = "regenerate_tests"
                legacy_decision = "regenerate_tests"
            else:
                actual_decision = "repair_code"
                legacy_decision = "repair"
                mapped_decision = "repair_code"
        else:
            actual_decision = self._actual_from_legacy_decision(legacy_decision)

        return {
            "suggested_decision": suggested_decision,
            "actual_decision": actual_decision,
            "legacy_decision": legacy_decision,
            "mapped_decision": mapped_decision,
            "routing_enabled": True,
        }

    @staticmethod
    def _suggested_from_legacy_decision(decision: str) -> str:
        if decision == "success":
            return "success"
        if decision in {"repair", "retrieve_more_context"}:
            return "repair_code"
        return "switch_plan"

    @staticmethod
    def _actual_from_legacy_decision(decision: str) -> str:
        if decision == "success":
            return "success"
        if decision == "repair":
            return "repair"
        if decision == "retrieve_more_context":
            return "retrieve_more_context"
        return "switch_plan"

    def _regenerate_tests(
        self,
        requirement: str,
        requirement_analysis: dict[str, Any],
        selected_plan: dict[str, Any],
        previous_files: dict[str, str],
        execution_result: dict[str, Any],
        error_analysis: dict[str, Any],
        repo_context: dict[str, Any] | None,
        repo_path: str | None,
    ) -> dict[str, Any]:
        regenerate = getattr(self.code_agent, "regenerate_tests", None)
        if callable(regenerate):
            return regenerate(
                requirement=requirement,
                requirement_analysis=requirement_analysis,
                selected_plan=selected_plan,
                previous_files=previous_files,
                error_diagnosis=error_analysis,
                execution_result=execution_result,
                repo_context=repo_context,
                repo_path=repo_path,
            )
        return self.code_agent.repair(
            requirement=requirement,
            requirement_analysis=requirement_analysis,
            selected_plan=selected_plan,
            previous_files=previous_files,
            error_feedback={
                "execution_result": execution_result,
                "error_analysis": error_analysis,
                "mode": "regenerate_tests_fallback",
            },
            repo_context=repo_context,
            repo_path=repo_path,
        )

    def _success_result(
        self,
        requirement: str,
        requirement_analysis: dict[str, Any],
        plan: dict[str, Any],
        files: dict[str, str],
        execution_result: dict[str, Any],
        history: list[dict[str, Any]],
        failure_memory_added: list[dict[str, Any]],
        repo_mode: bool = False,
        repo_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return {
            "success": True,
            "system_version": self._system_version(),
            "config": self._config_dict(),
            "requirement": requirement,
            "requirement_analysis": requirement_analysis,
            "best_plan": plan,
            "final_files": files,
            "execution_result": execution_result,
            "history": history,
            "failure_memory_added": failure_memory_added,
            "repo_mode": repo_mode,
            "repo_context": repo_context,
        }

    @staticmethod
    def _append_history(
        history: list[dict[str, Any]],
        step: str,
        plan: dict[str, Any],
        repair_attempt: int,
        execution_result: dict[str, Any],
        error_analysis: dict[str, Any],
        route: dict[str, Any] | None = None,
    ) -> None:
        route = route or {}
        legacy_decision = str(error_analysis.get("decision") or "switch_plan")
        history.append(
            {
                "step": step,
                "stage": step,
                "plan_id": plan.get("plan_id"),
                "plan_name": plan.get("plan_name"),
                "initial_score": plan.get("initial_score", 0.0),
                "repair_attempt": repair_attempt,
                "execution_result": execution_result,
                "error_analysis": error_analysis,
                "suggested_decision": route.get("suggested_decision")
                or error_analysis.get("suggested_decision")
                or RequirementDrivenPipeline._suggested_from_legacy_decision(legacy_decision),
                "actual_decision": route.get("actual_decision") or legacy_decision,
                "mapped_decision": route.get("mapped_decision"),
                "error_source": error_analysis.get("error_source", "Unknown"),
                "severity": error_analysis.get("severity", error_analysis.get("error_level", "Unknown")),
                "routing_enabled": bool(route.get("routing_enabled", False)),
            }
        )

    def _maybe_update_best_failed(
        self,
        current: dict[str, Any] | None,
        requirement: str,
        requirement_analysis: dict[str, Any],
        plan: dict[str, Any],
        files: dict[str, str],
        execution_result: dict[str, Any],
        error_analysis: dict[str, Any],
    ) -> dict[str, Any]:
        del requirement, requirement_analysis
        penalty = float(error_analysis.get("failure_penalty") or plan.get("failure_penalty") or 0.0)
        final_score = compute_final_score(execution_result, plan, penalty)
        candidate = {
            "best_plan": plan,
            "final_files": files,
            "execution_result": execution_result | {"final_score": final_score},
        }
        if current is None:
            return candidate
        old_score = float(current.get("execution_result", {}).get("final_score", 0.0))
        return candidate if final_score > old_score else current

    def _should_write_failure_memory(
        self,
        route: dict[str, Any],
        error_analysis: dict[str, Any],
        repair_attempt: int,
    ) -> bool:
        if route.get("legacy_decision") == "success" or error_analysis.get("decision") == "success":
            return False
        if route.get("legacy_decision") == "switch_plan" or route.get("actual_decision") == "switch_plan":
            return True
        return repair_attempt >= self.max_repair_attempts

    def _make_failure_record(
        self,
        requirement_analysis: dict[str, Any],
        plan: dict[str, Any],
        error_analysis: dict[str, Any],
        route: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        route = route or {}
        decision = str(route.get("actual_decision") or error_analysis.get("suggested_decision") or error_analysis.get("decision") or "switch_plan")
        if decision in {"repair", "repair_code", "retrieve_more_context", "regenerate_tests"}:
            decision = "switch_plan"
        severity = str(error_analysis.get("severity") or error_analysis.get("error_level") or "large")
        penalty = FailureMemory.penalty_value(error_analysis.get("failure_penalty", plan.get("failure_penalty", 0.25)), 0.25)
        return {
            "task_type": requirement_analysis.get("task_type", "unknown"),
            "requirement_summary": requirement_analysis.get("summary", ""),
            "failed_plan_id": plan.get("plan_id", ""),
            "failed_plan_name": plan.get("plan_name", ""),
            "failed_architecture": plan.get("architecture", ""),
            "target_files": plan.get("target_files", []),
            "error_source": error_analysis.get("error_source", "Unknown"),
            "error_type": error_analysis.get("error_type", "Unknown"),
            "severity": severity,
            "error_level": severity,
            "decision": decision,
            "failure_reason": error_analysis.get("reason", ""),
            "lesson": self._failure_lesson(requirement_analysis, plan, error_analysis),
            "penalty": penalty,
            "repo_mode": bool(plan.get("target_files")),
        }

    @staticmethod
    def _failure_lesson(
        requirement_analysis: dict[str, Any],
        plan: dict[str, Any],
        error_analysis: dict[str, Any],
    ) -> str:
        task_type = str(requirement_analysis.get("task_type") or "unknown")
        architecture = str(plan.get("architecture") or "this architecture")
        error_source = str(error_analysis.get("error_source") or "Unknown")
        error_type = str(error_analysis.get("error_type") or "Unknown")
        if error_source == "Planning-level Error":
            return f"For {task_type} tasks, verify requirement coverage before selecting {architecture}."
        if error_type in {"MissingFunction", "NameError", "AttributeError"}:
            return "Check generated symbols and public APIs against the tests before retrying."
        return f"Similar {architecture} plans should account for prior {error_source} / {error_type} failures."

    @staticmethod
    def _compact_repo_context(repo_context: dict[str, Any] | None) -> dict[str, Any]:
        if not repo_context:
            return {}
        return {
            "repo_summary": repo_context.get("repo_summary", ""),
            "repo_path": repo_context.get("repo_path", ""),
            "file_tree": repo_context.get("file_tree", [])[:50],
            "related_files": repo_context.get("related_files", [])[:10],
            "related_functions": repo_context.get("related_functions", [])[:10],
            "related_classes": repo_context.get("related_classes", [])[:10],
            "test_files": repo_context.get("test_files", [])[:10],
            "reuse_suggestions": repo_context.get("reuse_suggestions", [])[:10],
            "architecture_style": repo_context.get("architecture_style", "unknown"),
            "coding_style": repo_context.get("coding_style", "unknown"),
            "recommended_edit_locations": repo_context.get("recommended_edit_locations", [])[:10],
        }

    @staticmethod
    def _merge_plan_targets_from_context(plan: dict[str, Any], repo_context: dict[str, Any] | None) -> None:
        if not repo_context:
            return
        targets = list(plan.get("target_files", []))
        for item in repo_context.get("recommended_edit_locations", []):
            if isinstance(item, dict) and item.get("file"):
                targets.append(str(item["file"]))
        plan["target_files"] = list(dict.fromkeys(targets))
