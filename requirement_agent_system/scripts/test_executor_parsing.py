"""Small smoke tests for ExecutorAgent parsing helpers."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.executor_agent import (  # noqa: E402
    parse_assertion_errors,
    parse_failed_test_names,
    parse_import_errors,
    parse_missing_symbols,
    parse_pytest_counts,
    parse_traceback_summary,
)


def test_parse_pytest_counts() -> None:
    assert parse_pytest_counts("1 passed in 0.03s") == {
        "total_tests": 1,
        "passed_tests": 1,
        "failed_tests": 0,
        "test_pass_rate": 1.0,
    }
    assert parse_pytest_counts("1 failed, 2 passed in 0.08s") == {
        "total_tests": 3,
        "passed_tests": 2,
        "failed_tests": 1,
        "test_pass_rate": 0.6667,
    }
    assert parse_pytest_counts("1 failed, 1 error, 2 passed in 0.12s") == {
        "total_tests": 4,
        "passed_tests": 2,
        "failed_tests": 2,
        "test_pass_rate": 0.5,
    }
    assert parse_pytest_counts("no tests ran in 0.01s") == {
        "total_tests": 0,
        "passed_tests": 0,
        "failed_tests": 0,
        "test_pass_rate": 0.0,
    }


def test_parse_failed_test_names() -> None:
    output = """
FAILED test_main.py::test_delete_book - AssertionError
FAILED tests/test_x.py::TestClass::test_case - AssertionError
"""
    assert parse_failed_test_names(output) == ["test_delete_book", "test_case"]


def test_parse_missing_symbols() -> None:
    output = """
NameError: name 'add_book' is not defined
AttributeError: 'BookManager' object has no attribute 'delete_book'
ImportError: cannot import name 'BookManager' from 'main'
ModuleNotFoundError: No module named 'xxx'
"""
    assert parse_missing_symbols(output) == ["add_book", "delete_book", "BookManager", "xxx"]


def test_parse_import_errors() -> None:
    output = """
ImportError: cannot import name 'BookManager' from 'main'
ModuleNotFoundError: No module named 'xxx'
"""
    assert parse_import_errors(output) == [
        "ImportError: cannot import name 'BookManager' from 'main'",
        "ModuleNotFoundError: No module named 'xxx'",
    ]


def test_parse_assertion_errors() -> None:
    output = """
E       AssertionError: assert 1 == 2
>       assert add_book("A") is True
"""
    assert parse_assertion_errors(output) == [
        "E       AssertionError: assert 1 == 2",
        "assert add_book(\"A\") is True",
    ]


def test_parse_traceback_summary() -> None:
    output = """
  File "main.py", line 3, in add_book
E       NameError: name 'books' is not defined
AssertionError: assert 1 == 2
"""
    assert parse_traceback_summary(output) == [
        'File "main.py", line 3, in add_book',
        "E       NameError: name 'books' is not defined",
        "AssertionError: assert 1 == 2",
    ]


def main() -> None:
    tests = [
        test_parse_pytest_counts,
        test_parse_failed_test_names,
        test_parse_missing_symbols,
        test_parse_import_errors,
        test_parse_assertion_errors,
        test_parse_traceback_summary,
    ]
    for test in tests:
        test()
    print(f"OK: {len(tests)} executor parsing tests passed")


if __name__ == "__main__":
    main()
