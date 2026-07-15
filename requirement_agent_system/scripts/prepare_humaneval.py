"""Prepare the first 30 HumanEval samples via evalplus."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from experiment_utils import save_json


def main() -> None:
    try:
        from evalplus.data import get_human_eval_plus
    except ImportError as exc:
        raise SystemExit("Missing dependency: evalplus. Install it with: pip install evalplus") from exc

    try:
        problems = get_human_eval_plus()
    except Exception as exc:
        raise SystemExit(
            "Failed to load HumanEval via evalplus. Make sure evalplus data is available, or install/update with: "
            "pip install -U evalplus"
        ) from exc
    samples: list[dict[str, Any]] = []
    for index, task_id in enumerate(sorted(problems)[:30]):
        item = problems[task_id]
        prompt = item.get("prompt", "")
        entry_point = item.get("entry_point", "")
        requirement = f"""请根据以下 HumanEval prompt 实现 Python 代码。

原始 prompt：
{prompt}

entry_point：
{entry_point}

要求：
1. 保持函数名和参数不变。
2. 必须实现 entry_point 对应的函数。
3. 不要写 input()。
4. 不要写交互式程序。
5. 代码需要能被 pytest 测试。
"""
        samples.append(
            {
                "id": task_id.replace("/", "_") or f"HumanEval_{index}",
                "requirement": requirement,
                "source": "humaneval",
                "entry_point": entry_point,
            }
        )

    output = Path(__file__).resolve().parents[1] / "datasets" / "humaneval_30.json"
    save_json(output, samples)
    print(f"Saved {len(samples)} HumanEval samples to {output}")


if __name__ == "__main__":
    main()
