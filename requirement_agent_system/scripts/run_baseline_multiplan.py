"""Multi-plan baseline without repair, ErrorAnalyzer routing, or memory writes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from experiment_utils import dataset_arg_parser, load_dataset_items, run_items
from agents.code_generation_agent import CodeGenerationAgent
from agents.development_strategy_agent import DevelopmentStrategyAgent
from agents.executor_agent import ExecutorAgent
from agents.requirement_analysis_agent import RequirementAnalysisAgent
from scoring import compute_final_score


class EmptyFailureMemory:
    records: list[dict[str, Any]] = []

    def compute_penalty(self, plan: dict[str, Any], requirement_analysis: dict[str, Any]) -> float:
        del plan, requirement_analysis
        return 0.0


def main() -> None:
    parser = dataset_arg_parser("Run multi-plan baseline without error analyzer repair.")
    parser.add_argument("--max-plans", type=int, default=3)
    args = parser.parse_args()

    items = load_dataset_items(args.dataset, args.max_items)
    requirement_agent = RequirementAnalysisAgent()
    strategy_agent = DevelopmentStrategyAgent()
    code_agent = CodeGenerationAgent()
    executor = ExecutorAgent()
    empty_memory = EmptyFailureMemory()

    def run_one(sample: dict[str, Any]) -> dict[str, Any]:
        requirement = str(sample.get("requirement", ""))
        requirement_analysis = requirement_agent.analyze(requirement)
        plans = strategy_agent.generate_plans(requirement, requirement_analysis, empty_memory)[: args.max_plans]
        history: list[dict[str, Any]] = []
        best_result: dict[str, Any] | None = None
        best_files: dict[str, str] = {}
        best_plan: dict[str, Any] = plans[0] if plans else {}

        for plan in plans:
            generation = code_agent.generate(requirement, requirement_analysis, plan)
            execution_result = executor.execute(
                files=generation["files"],
                test_command=generation["test_command"],
                run_command=generation["run_command"],
            )
            success = bool(execution_result.get("success"))
            error_analysis = {
                "error_type": "None" if success else "TestFailure",
                "error_level": "small" if success else "large",
                "decision": "success" if success else "switch_plan",
                "reason": "Multi-plan baseline switches directly on failure.",
                "failure_penalty": 0.0,
            }
            history.append(
                {
                    "step": "generate",
                    "stage": "generate",
                    "plan_id": plan.get("plan_id"),
                    "plan_name": plan.get("plan_name"),
                    "initial_score": plan.get("initial_score", 0.0),
                    "repair_attempt": 0,
                    "execution_result": execution_result,
                    "error_analysis": error_analysis,
                }
            )

            final_score = compute_final_score(execution_result, plan, 0.0)
            if best_result is None or final_score > float(best_result.get("final_score", 0.0)):
                best_result = execution_result | {"final_score": final_score}
                best_files = generation["files"]
                best_plan = plan

            if success:
                return {
                    "success": True,
                    "requirement": requirement,
                    "requirement_analysis": requirement_analysis,
                    "best_plan": plan,
                    "final_files": generation["files"],
                    "execution_result": execution_result,
                    "history": history,
                    "plan_results": history,
                    "failure_memory_added": [],
                }

        return {
            "success": False,
            "requirement": requirement,
            "requirement_analysis": requirement_analysis,
            "best_plan": best_plan,
            "final_files": best_files,
            "execution_result": best_result or {},
            "history": history,
            "plan_results": history,
            "failure_memory_added": [],
        }

    results = run_items(items, Path(args.output), "MultiPlan", run_one)
    succeeded = sum(1 for item in results if item.get("success"))
    print(f"[MultiPlan] finished: {succeeded}/{len(results)} succeeded -> {args.output}")


if __name__ == "__main__":
    main()
