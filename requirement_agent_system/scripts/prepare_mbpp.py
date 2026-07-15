"""Prepare the first 50 MBPP test split samples for this project."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from experiment_utils import save_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare MBPP samples for this project.")
    parser.add_argument("--limit", type=int, default=50, help="Number of test split samples to export.")
    parser.add_argument("--output", default="", help="Output JSON path. Defaults to datasets/mbpp_{limit}.json.")
    args = parser.parse_args()

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit("Missing dependency: datasets. Install it with: pip install datasets") from exc

    try:
        try:
            dataset = load_dataset("mbpp", split="test")
        except Exception:
            dataset = load_dataset("google-research-datasets/mbpp", split="test")
    except Exception as exc:
        raise SystemExit(
            "Failed to load MBPP. Make sure network/cache is available, or install/update datasets with: "
            "pip install -U datasets"
        ) from exc
    samples: list[dict[str, Any]] = []
    for item in list(dataset)[: args.limit]:
        task_id = item.get("task_id", len(samples))
        tests = list(item.get("test_list") or [])
        test_block = "\n".join(tests)
        requirement = f"""请根据以下需求实现 Python 代码。

需求描述：
{item.get("text", "")}

要求：
1. 实现满足需求的核心函数。
2. 函数名和参数必须符合给定测试用例。
3. 不要写 input()。
4. 不要写交互式程序。
5. 代码需要能被 pytest 测试。

给定测试用例：
{test_block}
"""
        samples.append(
            {
                "id": f"mbpp_{task_id}",
                "requirement": requirement,
                "source": "mbpp",
                "tests": tests,
                "entry_point": "",
            }
        )

    output = Path(args.output) if args.output else Path(__file__).resolve().parents[1] / "datasets" / f"mbpp_{args.limit}.json"
    if not output.is_absolute():
        output = Path(__file__).resolve().parents[1] / output
    save_json(output, samples)
    print(f"Saved {len(samples)} MBPP samples to {output}")


if __name__ == "__main__":
    main()
