"""Convert the official ClassEval JSON into this project's dataset format."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = PROJECT_ROOT / "datasets" / "raw" / "ClassEval" / "data" / "ClassEval_data.json"
OUTPUT_PATH = PROJECT_ROOT / "datasets" / "classeval_100.json"


def _method_names(item: dict[str, Any]) -> list[str]:
    names: list[str] = []
    for method in item.get("methods_info") or []:
        name = method.get("method_name")
        if isinstance(name, str) and name:
            names.append(name)
    return names


def _build_requirement(item: dict[str, Any]) -> str:
    class_name = item.get("class_name", "")
    methods = _method_names(item)
    method_list = ", ".join(methods) if methods else "the methods defined in the skeleton"
    import_statements = "\n".join(item.get("import_statement") or [])

    return (
        "Please implement the following Python class-level programming task.\n\n"
        f"Task ID: {item.get('task_id', '')}\n"
        f"Class name: {class_name}\n"
        f"Target methods: {method_list}\n\n"
        "Requirements:\n"
        "1. Implement the class and all required methods in main.py.\n"
        "2. Keep the public class name and method names exactly as specified.\n"
        "3. Do not use input() or interactive code.\n"
        "4. The implementation must satisfy the given unittest tests.\n"
        "5. You may use the listed imports when needed.\n\n"
        "Allowed imports:\n"
        f"{import_statements or '(none)'}\n\n"
        "Class skeleton and docstrings:\n"
        "```python\n"
        f"{item.get('skeleton', '')}\n"
        "```\n\n"
        "Official unittest tests:\n"
        "```python\n"
        f"{item.get('test', '')}\n"
        "```\n"
    )


def convert(raw_path: Path = RAW_PATH, output_path: Path = OUTPUT_PATH) -> list[dict[str, Any]]:
    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"Expected a list in {raw_path}")

    converted: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        task_id = str(item.get("task_id") or f"ClassEval_{len(converted)}")
        converted.append(
            {
                "id": task_id,
                "source": "classeval",
                "requirement": _build_requirement(item),
                "class_name": item.get("class_name", ""),
                "methods": _method_names(item),
                "test_classes": item.get("test_classes", []),
                "skeleton": item.get("skeleton", ""),
                "test": item.get("test", ""),
                "raw_task_id": task_id,
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(converted, ensure_ascii=False, indent=2), encoding="utf-8")
    return converted


def main() -> None:
    converted = convert()
    print(f"Wrote {len(converted)} ClassEval samples to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
