"""Repository context analysis agent."""

from __future__ import annotations

import ast
import json
import logging
import re
from pathlib import Path
from typing import Any

try:
    from ..llm_client import LLMJSONError, call_llm_json
except ImportError:  # Direct script execution from the project directory.
    from llm_client import LLMJSONError, call_llm_json

logger = logging.getLogger(__name__)


class RepoContextAgent:
    """Scan a repository and select relevant files/functions/classes for a request."""

    IGNORE_DIRS = {".git", "__pycache__", ".venv", "venv", "node_modules", "dist", "build", ".pytest_cache"}
    CODE_EXTENSIONS = {".py", ".js", ".ts", ".java", ".md", ".json", ".yaml", ".yml", ".toml"}
    PRIORITY_PARTS = {"src", "app", "core", "service", "services", "models", "utils", "tests"}

    def __init__(self, llm_client: Any = None, max_files: int = 30, max_file_chars: int = 8000) -> None:
        self.llm_client = llm_client
        self.max_files = max_files
        self.max_file_chars = max_file_chars
        base_dir = Path(__file__).resolve().parents[1]
        self.prompt_path = base_dir / "prompts" / "repo_context.txt"

    def analyze(self, requirement: str, requirement_analysis: dict[str, Any], repo_path: str) -> dict[str, Any]:
        repo = self.scan_repo(repo_path)
        rule_context = self._rule_context(requirement, requirement_analysis, repo)
        llm_context = self._llm_context(requirement, requirement_analysis, repo)
        merged = self._merge_context(rule_context, llm_context)
        merged["repo_path"] = str(Path(repo_path).resolve())
        merged["file_tree"] = repo["file_tree"]
        merged["file_contents"] = repo["file_contents"]
        merged["python_analysis"] = repo["python_analysis"]
        return merged

    def scan_repo(self, repo_path: str) -> dict[str, Any]:
        root = Path(repo_path).resolve()
        if not root.exists() or not root.is_dir():
            raise ValueError(f"repo_path does not exist or is not a directory: {repo_path}")

        files: list[Path] = []
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            if any(part in self.IGNORE_DIRS for part in path.relative_to(root).parts):
                continue
            if path.suffix.lower() not in self.CODE_EXTENSIONS:
                continue
            files.append(path)

        files = sorted(files, key=lambda item: self._file_priority(item.relative_to(root).as_posix()))[: self.max_files]
        file_tree = [path.relative_to(root).as_posix() for path in files]
        file_contents: dict[str, str] = {}
        python_analysis: list[dict[str, Any]] = []
        for path in files:
            rel = path.relative_to(root).as_posix()
            try:
                file_contents[rel] = path.read_text(encoding="utf-8", errors="replace")[: self.max_file_chars]
            except OSError:
                file_contents[rel] = ""
            if path.suffix.lower() == ".py":
                python_analysis.append(self.analyze_python_file(path, root))

        return {
            "repo_path": str(root),
            "file_tree": file_tree,
            "file_contents": file_contents,
            "python_analysis": python_analysis,
        }

    def analyze_python_file(self, file_path: str | Path, repo_root: str | Path | None = None) -> dict[str, Any]:
        path = Path(file_path)
        root = Path(repo_root).resolve() if repo_root else path.parent
        rel = path.resolve().relative_to(root).as_posix() if path.resolve().is_relative_to(root) else path.name
        info: dict[str, Any] = {"path": rel, "functions": [], "classes": [], "imports": []}
        try:
            source = path.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(source)
        except Exception as exc:
            info["parse_error"] = str(exc)
            return info

        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                info["imports"].append(self._import_to_string(node))
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                info["functions"].append({"name": node.name, "signature": self._signature(node)})
            elif isinstance(node, ast.ClassDef):
                methods = [
                    child.name
                    for child in node.body
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
                ]
                info["classes"].append({"name": node.name, "methods": methods})
        return info

    def _llm_context(
        self,
        requirement: str,
        requirement_analysis: dict[str, Any],
        repo: dict[str, Any],
    ) -> dict[str, Any]:
        template = self.prompt_path.read_text(encoding="utf-8")
        prompt = (
            template.replace("{requirement}", requirement)
            .replace("{requirement_analysis}", json.dumps(requirement_analysis, ensure_ascii=False, indent=2))
            .replace("{file_tree}", json.dumps(repo["file_tree"], ensure_ascii=False, indent=2))
            .replace("{python_analysis}", json.dumps(repo["python_analysis"], ensure_ascii=False, indent=2))
        )
        try:
            if self.llm_client:
                data = self.llm_client(prompt)
            else:
                data = call_llm_json(prompt, system_prompt="You analyze repository context. Output JSON only.", temperature=0.1)
            return data if isinstance(data, dict) else {}
        except (LLMJSONError, RuntimeError, Exception) as exc:
            logger.warning("Repo context LLM analysis failed, using rule fallback: %s", exc)
            return {}

    def _rule_context(
        self,
        requirement: str,
        requirement_analysis: dict[str, Any],
        repo: dict[str, Any],
    ) -> dict[str, Any]:
        keywords = self._keywords(requirement, requirement_analysis)
        file_scores: dict[str, float] = {}
        reasons: dict[str, list[str]] = {}
        test_files: list[str] = []
        related_functions: list[dict[str, Any]] = []
        related_classes: list[dict[str, Any]] = []

        for path in repo["file_tree"]:
            score = 0.0
            lower_path = path.lower()
            if self._is_test_file(path):
                test_files.append(path)
                score += 0.2
            if any(part in self.PRIORITY_PARTS for part in Path(path).parts):
                score += 0.15
            for keyword in keywords:
                if keyword in lower_path:
                    score += 0.35
                    reasons.setdefault(path, []).append(f"file path matches keyword '{keyword}'")
            if Path(path).name.lower() in {"readme.md", "pyproject.toml", "requirements.txt"}:
                score += 0.05
            file_scores[path] = score

        for item in repo["python_analysis"]:
            path = item["path"]
            for func in item.get("functions", []):
                name = str(func.get("name", ""))
                if any(keyword in name.lower() for keyword in keywords):
                    file_scores[path] = file_scores.get(path, 0.0) + 0.4
                    related_functions.append(
                        {"name": name, "file": path, "signature": str(func.get("signature", name)), "reason": "Function name matches requirement keywords."}
                    )
            for cls in item.get("classes", []):
                name = str(cls.get("name", ""))
                methods = [str(method) for method in cls.get("methods", [])]
                if any(keyword in name.lower() or any(keyword in method.lower() for method in methods) for keyword in keywords):
                    file_scores[path] = file_scores.get(path, 0.0) + 0.4
                    related_classes.append({"name": name, "file": path, "reason": "Class or method name matches requirement keywords."})

        related_files = [
            {
                "path": path,
                "reason": "; ".join(reasons.get(path, [])) or "Selected by repository structure and keyword relevance.",
                "score": round(min(score, 1.0), 3),
            }
            for path, score in sorted(file_scores.items(), key=lambda pair: pair[1], reverse=True)
            if score > 0
        ][:8]

        if not related_files and repo["file_tree"]:
            related_files = [{"path": repo["file_tree"][0], "reason": "Conservative fallback to first scanned file.", "score": 0.3}]

        recommended = [{"file": item["path"], "action": "modify", "reason": item["reason"]} for item in related_files[:3] if not self._is_test_file(item["path"])]
        for test in test_files[:2]:
            recommended.append({"file": test, "action": "modify", "reason": "Add or update unit tests for the requested behavior."})

        return {
            "repo_summary": "Repository scanned with rule-based context selection.",
            "related_files": related_files,
            "related_functions": related_functions[:8],
            "related_classes": related_classes[:8],
            "test_files": test_files,
            "reuse_suggestions": self._reuse_suggestions(related_functions, related_classes),
            "architecture_style": self._architecture_style(repo["file_tree"]),
            "coding_style": self._coding_style(repo["python_analysis"]),
            "recommended_edit_locations": recommended[:6],
        }

    def _merge_context(self, rule_context: dict[str, Any], llm_context: dict[str, Any]) -> dict[str, Any]:
        if not llm_context or "related_files" not in llm_context:
            return rule_context
        merged = rule_context.copy()
        for key in [
            "repo_summary",
            "related_files",
            "related_functions",
            "related_classes",
            "test_files",
            "reuse_suggestions",
            "architecture_style",
            "coding_style",
            "recommended_edit_locations",
        ]:
            value = llm_context.get(key)
            if value:
                merged[key] = value
        return merged

    @staticmethod
    def _signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
        args = [arg.arg for arg in node.args.args]
        if node.args.vararg:
            args.append("*" + node.args.vararg.arg)
        args.extend(arg.arg for arg in node.args.kwonlyargs)
        if node.args.kwarg:
            args.append("**" + node.args.kwarg.arg)
        return f"{node.name}({', '.join(args)})"

    @staticmethod
    def _import_to_string(node: ast.Import | ast.ImportFrom) -> str:
        if isinstance(node, ast.Import):
            return "import " + ", ".join(alias.name for alias in node.names)
        module = node.module or ""
        names = ", ".join(alias.name for alias in node.names)
        return f"from {module} import {names}"

    @staticmethod
    def _is_test_file(path: str) -> bool:
        normalized = path.replace("\\", "/").lower()
        return "/tests/" in f"/{normalized}" or Path(normalized).name.startswith("test_")

    @staticmethod
    def _file_priority(path: str) -> tuple[int, str]:
        parts = set(Path(path).parts)
        priority = 0 if parts & RepoContextAgent.PRIORITY_PARTS else 1
        return (priority, path)

    @staticmethod
    def _keywords(requirement: str, requirement_analysis: dict[str, Any]) -> list[str]:
        text = " ".join(
            [requirement]
            + [str(item) for key in ["functional_requirements", "inputs", "outputs", "constraints"] for item in requirement_analysis.get(key, [])]
        ).lower()
        raw_tokens = re.findall(r"[a-zA-Z_][a-zA-Z0-9_]*|[\u4e00-\u9fff]{2,}", text)
        synonyms = {
            "联系人": ["contact", "contacts"],
            "手机号": ["phone", "mobile"],
            "电话": ["phone", "mobile"],
            "用户": ["user"],
            "订单": ["order"],
            "商品": ["product", "item"],
            "任务": ["task", "todo"],
            "邮箱": ["email"],
        }
        tokens: list[str] = []
        for token in raw_tokens:
            if len(token) >= 2:
                tokens.append(token)
            tokens.extend(synonyms.get(token, []))
        for chinese, mapped in synonyms.items():
            if chinese in text:
                tokens.extend(mapped)
        return sorted(set(tokens))

    @staticmethod
    def _architecture_style(file_tree: list[str]) -> str:
        joined = " ".join(file_tree).lower()
        if "service" in joined:
            return "service-layer"
        if "src/" in joined and "tests/" in joined:
            return "modular"
        if len([path for path in file_tree if path.endswith(".py")]) <= 2:
            return "single-file"
        return "unknown"

    @staticmethod
    def _coding_style(python_analysis: list[dict[str, Any]]) -> str:
        class_count = sum(len(item.get("classes", [])) for item in python_analysis)
        function_count = sum(len(item.get("functions", [])) for item in python_analysis)
        if class_count and any("service" in item.get("path", "").lower() for item in python_analysis):
            return "service 层结构"
        if class_count >= function_count:
            return "类封装"
        if function_count:
            return "函数式"
        return "unknown"

    @staticmethod
    def _reuse_suggestions(functions: list[dict[str, Any]], classes: list[dict[str, Any]]) -> list[str]:
        suggestions = [f"复用 {item['name']} 函数" for item in functions[:3]]
        suggestions.extend(f"在 {item['name']} 类中扩展相关方法" for item in classes[:3])
        return suggestions
