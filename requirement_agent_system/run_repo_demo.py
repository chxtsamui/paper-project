"""Run a repository-level code generation demo."""

from __future__ import annotations

import json
import logging
from pathlib import Path

try:
    from .pipeline import RequirementDrivenPipeline
except ImportError:  # Direct script execution from the project directory.
    from pipeline import RequirementDrivenPipeline


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
    base_dir = Path(__file__).resolve().parent
    repo_path = base_dir / "examples" / "repos" / "contact_project"
    requirement = "在已有联系人管理项目中，新增根据手机号查询联系人的功能，并补充测试。"

    pipeline = RequirementDrivenPipeline(max_plans=3, max_repair_attempts=2)
    result = pipeline.run(requirement, repo_path=str(repo_path))

    output_path = base_dir / "results" / "repo_demo_result.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    related_files = [
        item.get("path")
        for item in (result.get("repo_context") or {}).get("related_files", [])
        if isinstance(item, dict)
    ]
    print(f"success={result.get('success')}")
    print(f"best_plan={result.get('best_plan', {}).get('plan_name')}")
    print(f"related_files={related_files}")
    print(f"execution_result={result.get('execution_result')}")
    print(f"saved={output_path}")


if __name__ == "__main__":
    main()

