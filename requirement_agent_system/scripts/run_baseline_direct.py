"""Direct generation baseline: Requirement -> CodeGenerationAgent -> ExecutorAgent."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from experiment_utils import dataset_arg_parser, load_dataset_items, run_items
from agents.code_generation_agent import CodeGenerationAgent
from agents.executor_agent import ExecutorAgent


DIRECT_PLAN: dict[str, Any] = {
    "plan_id": "direct",
    "plan_name": "Direct Generation",
    "description": "Generate code directly from requirement",
    "architecture": "direct_single_file",
    "covered_requirements": [],
    "risk": "medium",
    "testability": "medium",
    "simplicity": "medium",
    "architecture_clarity": "medium",
    "initial_score": 0.0,
}


def main() -> None:
    parser = dataset_arg_parser("Run direct generation baseline.")
    args = parser.parse_args()

    items = load_dataset_items(args.dataset, args.max_items)
    code_agent = CodeGenerationAgent()
    executor = ExecutorAgent()

    def run_one(sample: dict[str, Any]) -> dict[str, Any]:
        requirement = str(sample.get("requirement", ""))
        generation = code_agent.generate(requirement, {"testable_points": []}, DIRECT_PLAN)
        execution_result = executor.execute(
            files=generation["files"],
            test_command=generation["test_command"],
            run_command=generation["run_command"],
        )
        success = bool(execution_result.get("success"))
        error_analysis = {
            "error_type": "None" if success else "Unknown",
            "error_level": "small" if success else "large",
            "decision": "success" if success else "failed",
            "reason": "Direct baseline execution result.",
            "failure_penalty": 0.0,
        }
        return {
            "success": success,
            "requirement": requirement,
            "requirement_analysis": {},
            "best_plan": DIRECT_PLAN,
            "final_files": generation["files"],
            "execution_result": execution_result,
            "history": [
                {
                    "step": "generate",
                    "stage": "generate",
                    "plan_id": DIRECT_PLAN["plan_id"],
                    "plan_name": DIRECT_PLAN["plan_name"],
                    "initial_score": 0.0,
                    "repair_attempt": 0,
                    "execution_result": execution_result,
                    "error_analysis": error_analysis,
                }
            ],
            "failure_memory_added": [],
        }

    results = run_items(items, Path(args.output), "Direct", run_one)
    succeeded = sum(1 for item in results if item.get("success"))
    print(f"[Direct] finished: {succeeded}/{len(results)} succeeded -> {args.output}")


if __name__ == "__main__":
    main()
