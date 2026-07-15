"""Run the demo requirements through the full pipeline."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

try:
    from .llm_client import is_mock_mode
    from .pipeline import RequirementDrivenPipeline
except ImportError:  # Direct script execution from the project directory.
    from llm_client import is_mock_mode
    from pipeline import RequirementDrivenPipeline


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )


def main() -> None:
    configure_logging()
    base_dir = Path(__file__).resolve().parent
    examples_path = base_dir / "examples" / "demo_requirements.json"
    results_dir = base_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    requirements = json.loads(examples_path.read_text(encoding="utf-8"))
    pipeline = RequirementDrivenPipeline(max_plans=3, max_repair_attempts=2)

    print(f"Mock mode: {is_mock_mode()}")
    all_results: list[dict[str, Any]] = []

    for item in requirements:
        requirement_id = item["id"]
        requirement = item["requirement"]
        print(f"\n=== Running {requirement_id} ===")
        result = pipeline.run(requirement)
        all_results.append({"id": requirement_id, **result})

        result_path = results_dir / f"{requirement_id}_result.json"
        result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

        execution = result.get("execution_result", {})
        best_plan = result.get("best_plan", {})
        print(
            "success={success} plan={plan} pass_rate={rate} workdir={workdir}".format(
                success=result.get("success"),
                plan=best_plan.get("plan_name", "N/A"),
                rate=execution.get("test_pass_rate", 0.0),
                workdir=execution.get("workdir", ""),
            )
        )

    demo_results_path = results_dir / "demo_results.json"
    demo_results_path.write_text(json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8")
    passed = sum(1 for result in all_results if result.get("success"))
    print(f"\nFinished: {passed}/{len(all_results)} succeeded")
    print(f"Full results saved to: {demo_results_path}")


if __name__ == "__main__":
    main()
