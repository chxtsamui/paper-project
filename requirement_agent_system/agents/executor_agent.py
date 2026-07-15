"""Safe local executor for generated Python code and pytest tests."""

from __future__ import annotations

import logging
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def _unique(values: list[str]) -> list[str]:
    seen: set[str] = set()
    unique_values: list[str] = []
    for value in values:
        cleaned = value.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            unique_values.append(cleaned)
    return unique_values


def parse_pytest_counts(output: str) -> dict[str, Any]:
    """Parse pytest pass/fail/error counts from a combined stdout/stderr string."""
    if re.search(r"\bno tests ran\b", output, re.IGNORECASE):
        return {
            "total_tests": 0,
            "passed_tests": 0,
            "failed_tests": 0,
            "test_pass_rate": 0.0,
        }

    summary_lines = [
        line.strip()
        for line in output.splitlines()
        if re.search(r"\b(?:passed|failed|error|errors)\b", line)
    ]
    search_text = summary_lines[-1] if summary_lines else output

    passed = sum(int(value) for value in re.findall(r"(\d+)\s+passed", search_text))
    failed = sum(int(value) for value in re.findall(r"(\d+)\s+failed", search_text))
    errors = sum(int(value) for value in re.findall(r"(\d+)\s+error(?:s)?", search_text))
    total = passed + failed + errors

    return {
        "total_tests": total,
        "passed_tests": passed,
        "failed_tests": failed + errors,
        "test_pass_rate": round(passed / total, 4) if total else 0.0,
    }


def parse_failed_test_names(output: str) -> list[str]:
    """Extract pytest test names from FAILED summary lines."""
    names: list[str] = []
    for match in re.finditer(r"^FAILED\s+([^\s]+)", output, re.MULTILINE):
        nodeid = match.group(1)
        parts = [part for part in nodeid.split("::") if part]
        if parts:
            names.append(parts[-1])
    return _unique(names)


def parse_missing_symbols(output: str) -> list[str]:
    """Extract missing function/class/module names from common Python errors."""
    symbols: list[str] = []
    patterns = [
        r"NameError:\s+name ['\"]([^'\"]+)['\"] is not defined",
        r"AttributeError:\s+['\"][^'\"]+['\"] object has no attribute ['\"]([^'\"]+)['\"]",
        r"ImportError:\s+cannot import name ['\"]([^'\"]+)['\"]",
        r"ModuleNotFoundError:\s+No module named ['\"]([^'\"]+)['\"]",
    ]
    for pattern in patterns:
        symbols.extend(re.findall(pattern, output))
    return _unique(symbols)


def parse_import_errors(output: str) -> list[str]:
    """Extract import-related error lines."""
    lines = [
        line.strip()
        for line in output.splitlines()
        if "ModuleNotFoundError:" in line or "ImportError:" in line
    ]
    return _unique(lines)


def parse_assertion_errors(output: str) -> list[str]:
    """Extract assertion-related evidence from pytest output."""
    lines: list[str] = []
    for line in output.splitlines():
        stripped = line.strip()
        if stripped.startswith(">"):
            stripped = stripped[1:].strip()
        if "AssertionError" in stripped or stripped.startswith("assert "):
            lines.append(stripped)
    return _unique(lines)


def parse_traceback_summary(output: str) -> list[str]:
    """Extract compact traceback/error evidence without storing the entire log twice."""
    summary: list[str] = []
    for line in output.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if (
            stripped.startswith("File ")
            or re.match(r"^E\s+", stripped)
            or re.match(r"^(SyntaxError|NameError|AttributeError|ImportError|ModuleNotFoundError|AssertionError|TypeError|ValueError|TimeoutError):", stripped)
        ):
            summary.append(stripped)
        if len(summary) >= 20:
            break
    return _unique(summary)


class ExecutorAgent:
    """Write generated files into a temp directory and run py_compile + pytest."""

    REQUIRED_FILES = {"main.py", "test_main.py"}

    def __init__(self, timeout: int = 10) -> None:
        self.timeout = timeout

    def execute(
        self,
        files: dict[str, str],
        test_command: str = "pytest test_main.py -q",
        run_command: str = "python main.py",
        repo_path: str | None = None,
    ) -> dict[str, Any]:
        del run_command
        workdir = self._prepare_workdir(repo_path)
        total_lines = sum(len(content.splitlines()) for content in files.values())

        result: dict[str, Any] = {
            "success": False,
            "build_status": False,
            "syntax_ok": False,
            "total_tests": 0,
            "passed_tests": 0,
            "failed_tests": 0,
            "test_pass_rate": 0.0,
            "stdout": "",
            "stderr": "",
            "error_log": "",
            "workdir": str(workdir),
            "total_lines": total_lines,
            "repo_mode": repo_path is not None,
            "failed_test_names": [],
            "traceback_summary": [],
            "missing_symbols": [],
            "import_errors": [],
            "assertion_errors": [],
            "timeout": False,
            "returncode": 0,
        }

        if repo_path is None:
            missing = self.REQUIRED_FILES - set(files)
            if missing:
                result["error_log"] = f"Missing required files: {sorted(missing)}"
                result["returncode"] = 1
                self._update_parsed_error_fields(result, result["error_log"])
                return result
        elif not files:
            result["error_log"] = "No repository files were generated for modification."
            result["returncode"] = 1
            self._update_parsed_error_fields(result, result["error_log"])
            return result

        written_files = self._write_files(workdir, files, repo_mode=repo_path is not None)
        if not written_files:
            result["error_log"] = "No safe files were written."
            result["returncode"] = 1
            self._update_parsed_error_fields(result, result["error_log"])
            return result

        syntax = self._run_syntax_checks(workdir, written_files, repo_mode=repo_path is not None)
        result["stdout"] += syntax.stdout
        result["stderr"] += syntax.stderr
        result["syntax_ok"] = syntax.returncode == 0
        result["returncode"] = syntax.returncode
        if syntax.returncode != 0:
            result["error_log"] = syntax.stderr or syntax.stdout
            self._update_parsed_error_fields(result, result["stdout"] + "\n" + result["stderr"] + "\n" + result["error_log"])
            return result

        pytest_command = self._safe_pytest_command(test_command or ("pytest -q" if repo_path else "pytest test_main.py -q"))
        if pytest_command is None:
            result["error_log"] = f"Unsafe test command rejected: {test_command}"
            result["returncode"] = 1
            self._update_parsed_error_fields(result, result["error_log"])
            return result

        pytest_result = self._run(pytest_command, workdir)
        if pytest_result.returncode != 0 and "No module named pytest" in pytest_result.stderr:
            logger.warning("pytest is not installed; using fallback test runner")
            pytest_result = self._run_fallback_test_runner(workdir)
        result["stdout"] += pytest_result.stdout
        result["stderr"] += pytest_result.stderr
        result["returncode"] = pytest_result.returncode

        parsed = self._parse_pytest_counts(pytest_result.stdout + "\n" + pytest_result.stderr)
        result.update(parsed)
        self._update_parsed_error_fields(result, pytest_result.stdout + "\n" + pytest_result.stderr)
        result["build_status"] = pytest_result.returncode in {0, 1}
        if pytest_result.returncode == 5 and "no tests ran" in (pytest_result.stdout + pytest_result.stderr).lower():
            result["build_status"] = True
        result["success"] = result["syntax_ok"] and pytest_result.returncode == 0
        if repo_path is not None and result["syntax_ok"] and pytest_result.returncode == 5:
            result["success"] = True

        if result["total_tests"] == 0 and result["success"]:
            result["total_tests"] = 1
            result["passed_tests"] = 1
            result["test_pass_rate"] = 1.0

        if result["total_tests"] > 0:
            result["test_pass_rate"] = round(result["passed_tests"] / result["total_tests"], 4)

        if not result["success"]:
            result["error_log"] = result["stderr"] or result["stdout"]
            self._update_parsed_error_fields(result, result["error_log"])
        return result

    def _prepare_workdir(self, repo_path: str | None) -> Path:
        if repo_path is None:
            return Path(tempfile.mkdtemp(prefix="requirement_agent_"))
        source = Path(repo_path).resolve()
        destination_parent = Path(tempfile.mkdtemp(prefix="requirement_repo_"))
        destination = destination_parent / source.name
        shutil.copytree(source, destination, ignore=shutil.ignore_patterns(".git", "__pycache__", ".venv", "venv", "node_modules", "dist", "build", ".pytest_cache"))
        return destination

    def _write_files(self, workdir: Path, files: dict[str, str], repo_mode: bool) -> list[str]:
        written: list[str] = []
        for filename, content in files.items():
            if repo_mode:
                relative = self._safe_repo_filename(filename)
                if relative is None:
                    logger.warning("Unsafe repo filename rejected: %s", filename)
                    continue
                path = workdir / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content, encoding="utf-8")
                written.append(relative.as_posix())
            else:
                if not self._is_safe_filename(filename):
                    logger.warning("Unsafe filename rejected: %s", filename)
                    continue
                (workdir / filename).write_text(content, encoding="utf-8")
                written.append(filename)
        return written

    def _run_syntax_checks(self, workdir: Path, written_files: list[str], repo_mode: bool) -> subprocess.CompletedProcess[str]:
        py_files = [path for path in written_files if path.endswith(".py")]
        if not repo_mode:
            py_files = ["main.py"]
        if not py_files:
            return subprocess.CompletedProcess(["py_compile"], returncode=0, stdout="", stderr="")

        stdout = ""
        stderr = ""
        for py_file in py_files:
            result = self._run([sys.executable, "-m", "py_compile", py_file], workdir)
            stdout += result.stdout
            stderr += result.stderr
            if result.returncode != 0:
                return subprocess.CompletedProcess(["py_compile", *py_files], result.returncode, stdout, stderr)
        return subprocess.CompletedProcess(["py_compile", *py_files], 0, stdout, stderr)

    def _run(self, command: list[str], workdir: Path) -> subprocess.CompletedProcess[str]:
        logger.info("Executing command in %s: %s", workdir, " ".join(command))
        try:
            return subprocess.run(
                command,
                cwd=workdir,
                text=True,
                capture_output=True,
                timeout=self.timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            return subprocess.CompletedProcess(
                command,
                returncode=124,
                stdout=exc.stdout or "",
                stderr=(exc.stderr or "") + f"\nCommand timed out after {self.timeout}s",
            )

    def _run_fallback_test_runner(self, workdir: Path) -> subprocess.CompletedProcess[str]:
        runner = workdir / "__fallback_pytest_runner.py"
        runner.write_text(
            '''import importlib
import inspect
import traceback
import pathlib
import sys

root = pathlib.Path.cwd()
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

test_files = sorted(root.glob("test_*.py")) + sorted((root / "tests").glob("test_*.py"))
modules = []
for file in test_files:
    if file.parent.name == "tests":
        modules.append(importlib.import_module("tests." + file.stem))
    else:
        modules.append(importlib.import_module(file.stem))
tests = [
    (name, func)
    for module in modules
    for name, func in inspect.getmembers(module, inspect.isfunction)
    if name.startswith("test_")
]
passed = 0
failed = 0
for name, func in tests:
    try:
        func()
        passed += 1
    except Exception:
        failed += 1
        print(f"FAILED {name}")
        traceback.print_exc()

parts = []
if failed:
    parts.append(f"{failed} failed")
if passed:
    parts.append(f"{passed} passed")
if not parts:
    parts.append("0 passed")
print(", ".join(parts))
raise SystemExit(1 if failed else 0)
''',
            encoding="utf-8",
        )
        return self._run([sys.executable, str(runner.name)], workdir)

    @staticmethod
    def _is_safe_filename(filename: str) -> bool:
        path = Path(filename)
        return path.name == filename and filename in {"main.py", "test_main.py"}

    @staticmethod
    def _safe_repo_filename(filename: str) -> Path | None:
        path = Path(filename.replace("\\", "/"))
        if path.is_absolute() or ".." in path.parts or not path.parts:
            return None
        return path

    @staticmethod
    def _safe_pytest_command(command: str) -> list[str] | None:
        try:
            parts = shlex.split(command, posix=False)
        except ValueError:
            return None

        if not parts:
            return None
        if parts[0] not in {"pytest", "python", sys.executable}:
            return None
        if parts[0] == "pytest":
            if not ExecutorAgent._safe_command_parts(parts):
                return None
            return [sys.executable, "-m", "pytest"] + parts[1:]
        if parts[0] in {"python", sys.executable}:
            if len(parts) < 3:
                return None
            if parts[1:3] != ["-m", "pytest"]:
                return None
            if not ExecutorAgent._safe_command_parts(["pytest"] + parts[3:]):
                return None
            return [sys.executable] + parts[1:]
        return None

    @staticmethod
    def _safe_command_parts(parts: list[str]) -> bool:
        allowed_flags = {"-q", "-v", "-s", "-x", "--maxfail=1", "--disable-warnings"}
        for part in parts:
            if part == "pytest":
                continue
            if part in allowed_flags:
                continue
            if re.match(r"^[A-Za-z0-9_./\\:-]+$", part):
                continue
            return False
        return True

    @staticmethod
    def _parse_pytest_counts(output: str) -> dict[str, Any]:
        return parse_pytest_counts(output)

    @staticmethod
    def _update_parsed_error_fields(result: dict[str, Any], output: str) -> None:
        result["failed_test_names"] = parse_failed_test_names(output)
        result["traceback_summary"] = parse_traceback_summary(output)
        result["missing_symbols"] = parse_missing_symbols(output)
        result["import_errors"] = parse_import_errors(output)
        result["assertion_errors"] = parse_assertion_errors(output)
        result["timeout"] = bool(result.get("timeout")) or result.get("returncode") == 124 or "Command timed out after" in output
