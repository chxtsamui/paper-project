"""DashScope OpenAI-compatible client with robust JSON parsing and mock mode."""

from __future__ import annotations

import ast
import json
import logging
import os
import re
from typing import Any

from dotenv import load_dotenv

try:
    from openai import OpenAI
except ImportError:  # Allows mock mode to run before dependencies are installed.
    OpenAI = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)
load_dotenv()
_API_UNAVAILABLE = False


class LLMJSONError(RuntimeError):
    """Raised when an LLM response cannot be parsed as JSON."""


def is_mock_mode() -> bool:
    return _truthy(os.getenv("DASHSCOPE_MOCK")) or not os.getenv("DASHSCOPE_API_KEY")


def call_llm(
    prompt: str,
    system_prompt: str | None = None,
    temperature: float = 0.2,
) -> str:
    """Call DashScope through the OpenAI-compatible API, or return mock output."""
    if is_mock_mode():
        return json.dumps(
            _mock_response(prompt, system_prompt),
            ensure_ascii=False,
            indent=2,
        )

    global _API_UNAVAILABLE
    if _API_UNAVAILABLE and _truthy(os.getenv("FALLBACK_TO_MOCK_ON_ERROR", "true")):
        return json.dumps(
            _mock_response(prompt, system_prompt),
            ensure_ascii=False,
            indent=2,
        )

    if OpenAI is None:
        raise RuntimeError("openai package is not installed. Run: pip install -r requirements.txt")

    client = OpenAI(
        api_key=os.getenv("DASHSCOPE_API_KEY"),
        base_url=os.getenv("OPENAI_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
        max_retries=0,
    )
    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    try:
        response = client.chat.completions.create(
            model=os.getenv("MODEL_NAME", "qwen-plus"),
            messages=messages,
            temperature=temperature,
        )
        return response.choices[0].message.content or ""
    except Exception as exc:
        if _truthy(os.getenv("FALLBACK_TO_MOCK_ON_ERROR", "true")):
            _API_UNAVAILABLE = True
            logger.warning("LLM API call failed, falling back to mock response: %s", exc)
            return json.dumps(
                _mock_response(prompt, system_prompt),
                ensure_ascii=False,
                indent=2,
            )
        raise RuntimeError(f"LLM API call failed: {exc}") from exc


def call_llm_json(
    prompt: str,
    system_prompt: str | None = None,
    temperature: float = 0.2,
) -> dict[str, Any]:
    """Call the model and parse a JSON object from the response."""
    raw = call_llm(prompt, system_prompt=system_prompt, temperature=temperature)
    return parse_json_object(raw)


def parse_json_object(text: str) -> dict[str, Any]:
    """Extract and parse a JSON object from raw model text."""
    candidates = [
        _strip_markdown_fence(text).strip(),
        _extract_balanced_json_object(_strip_markdown_fence(text)),
    ]

    errors: list[str] = []
    for candidate in candidates:
        if not candidate:
            continue
        for repaired in _repair_candidates(candidate):
            try:
                parsed = json.loads(repaired)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError as exc:
                errors.append(str(exc))

            try:
                parsed = ast.literal_eval(repaired)
                if isinstance(parsed, dict):
                    return parsed
            except (SyntaxError, ValueError) as exc:
                errors.append(str(exc))

    snippet = text[:500].replace("\n", "\\n")
    raise LLMJSONError(f"Failed to parse JSON object from LLM response: {snippet}; errors={errors[:3]}")


def _strip_markdown_fence(text: str) -> str:
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
    return fenced.group(1) if fenced else text


def _truthy(value: str | None) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "y", "on"}


def _extract_balanced_json_object(text: str) -> str:
    start = text.find("{")
    if start < 0:
        return ""

    depth = 0
    in_string = False
    escape = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return text[start:]


def _repair_candidates(text: str) -> list[str]:
    stripped = text.strip()
    repaired = re.sub(r",\s*([}\]])", r"\1", stripped)
    return [stripped, repaired]


def _mock_response(prompt: str, system_prompt: str | None) -> dict[str, Any]:
    combined = f"{system_prompt or ''}\n{prompt}"
    if "Development Strategy Agent" in combined:
        return _mock_strategy(prompt)
    if "Code Generation Agent" in combined or "Code Repair Agent" in combined:
        return _mock_code(prompt)
    if "Error Analyzer Agent" in combined:
        return {
            "error_type": "Unknown",
            "error_level": "small",
            "decision": "repair",
            "reason": "Mock fallback analysis.",
            "failure_penalty": 0.1,
        }
    return _mock_requirement_analysis(prompt)


def _extract_requirement(prompt: str) -> str:
    match = re.search(r"用户需求：\s*(.*?)(?:\n\n|$)", prompt, flags=re.DOTALL)
    if match:
        return match.group(1).strip()
    return prompt.strip()


def _mock_requirement_analysis(prompt: str) -> dict[str, Any]:
    requirement = _extract_requirement(prompt)
    if "成绩" in requirement:
        funcs = ["添加学生", "录入成绩", "查询某个学生平均分"]
        constraints = ["成绩范围必须是0到100"]
        edge_cases = ["未知学生", "非法成绩", "学生没有成绩"]
    elif "图书" in requirement:
        funcs = ["添加图书", "删除图书", "根据书名查询图书"]
        constraints = ["使用内存数据结构保存图书"]
        edge_cases = ["删除不存在的图书", "查询不存在的图书"]
    elif "记账" in requirement or "收入" in requirement or "支出" in requirement:
        funcs = ["添加收入", "添加支出", "查询当前余额", "列出所有交易记录"]
        constraints = ["金额必须为正数"]
        edge_cases = ["非法金额", "没有交易记录"]
    elif "联系人" in requirement:
        funcs = ["添加联系人", "删除联系人", "根据姓名查询联系人", "列出所有联系人"]
        constraints = ["使用姓名作为查询键"]
        edge_cases = ["删除不存在的联系人", "查询不存在的联系人"]
    else:
        funcs = ["添加任务", "完成任务", "删除任务", "列出所有任务"]
        constraints = ["任务状态需要可追踪"]
        edge_cases = ["完成不存在的任务", "删除不存在的任务", "空任务列表"]

    return {
        "summary": requirement[:80],
        "functional_requirements": funcs,
        "inputs": ["自然语言需求中描述的实体和操作参数"],
        "outputs": ["操作结果", "查询结果"],
        "constraints": constraints,
        "edge_cases": edge_cases,
        "testable_points": funcs + edge_cases[:2],
    }


def _mock_strategy(prompt: str) -> dict[str, Any]:
    analysis = _mock_requirement_analysis(prompt)
    funcs = analysis["functional_requirements"]
    return {
        "plans": [
            {
                "plan_id": "plan_1",
                "plan_name": "单文件函数式实现",
                "description": "在 main.py 中用轻量数据结构和函数实现核心功能，并提供 pytest 测试。",
                "architecture": "single_file_cli",
                "covered_requirements": funcs,
                "risk": "low",
                "testability": "high",
                "simplicity": "high",
                "architecture_clarity": "high",
            },
            {
                "plan_id": "plan_2",
                "plan_name": "简单类封装实现",
                "description": "使用一个管理器类封装状态和业务操作，CLI 入口仅作演示。",
                "architecture": "simple_class_based",
                "covered_requirements": funcs,
                "risk": "low",
                "testability": "high",
                "simplicity": "high",
                "architecture_clarity": "high",
            },
            {
                "plan_id": "plan_3",
                "plan_name": "模块化 Python 实现",
                "description": "将领域逻辑设计为可拆分模块，当前仍生成单目录可运行版本。",
                "architecture": "modular_python",
                "covered_requirements": funcs,
                "risk": "medium",
                "testability": "high",
                "simplicity": "medium",
                "architecture_clarity": "high",
            },
        ]
    }


def _mock_code(prompt: str) -> dict[str, Any]:
    requirement = _extract_requirement(prompt)
    if "成绩" in requirement:
        files = _student_grade_files()
    elif "图书" in requirement:
        files = _book_manager_files()
    elif "记账" in requirement or "收入" in requirement or "支出" in requirement:
        files = _expense_tracker_files()
    elif "联系人" in requirement:
        files = _contact_manager_files()
    else:
        files = _todo_files()
    return {
        "files": files,
        "run_command": "python main.py",
        "test_command": "pytest test_main.py -q",
    }


def _todo_files() -> dict[str, str]:
    main = '''class TodoManager:
    def __init__(self):
        self._tasks = []
        self._next_id = 1

    def add_task(self, title):
        task = {"id": self._next_id, "title": title, "completed": False}
        self._tasks.append(task)
        self._next_id += 1
        return task["id"]

    def complete_task(self, task_id):
        for task in self._tasks:
            if task["id"] == task_id:
                task["completed"] = True
                return True
        return False

    def delete_task(self, task_id):
        for index, task in enumerate(self._tasks):
            if task["id"] == task_id:
                del self._tasks[index]
                return True
        return False

    def list_tasks(self):
        return [task.copy() for task in self._tasks]


if __name__ == "__main__":
    manager = TodoManager()
    manager.add_task("example")
    print(manager.list_tasks())
'''
    test = '''from main import TodoManager


def test_add_complete_delete_and_list_tasks():
    manager = TodoManager()
    first_id = manager.add_task("write tests")
    second_id = manager.add_task("ship code")

    assert [task["title"] for task in manager.list_tasks()] == ["write tests", "ship code"]
    assert manager.complete_task(first_id) is True
    assert manager.list_tasks()[0]["completed"] is True
    assert manager.delete_task(second_id) is True
    assert len(manager.list_tasks()) == 1


def test_missing_task_operations_return_false():
    manager = TodoManager()
    assert manager.complete_task(999) is False
    assert manager.delete_task(999) is False
'''
    return {"main.py": main, "test_main.py": test}


def _book_manager_files() -> dict[str, str]:
    main = '''class BookManager:
    def __init__(self):
        self._books = {}

    def add_book(self, title, author=""):
        book = {"title": title, "author": author}
        self._books[title] = book
        return book.copy()

    def delete_book(self, title):
        return self._books.pop(title, None) is not None

    def find_book(self, title):
        book = self._books.get(title)
        return book.copy() if book else None

    def list_books(self):
        return [book.copy() for book in self._books.values()]


if __name__ == "__main__":
    manager = BookManager()
    manager.add_book("Example", "Anonymous")
    print(manager.list_books())
'''
    test = '''from main import BookManager


def test_add_find_and_delete_book():
    manager = BookManager()
    manager.add_book("Python", "Guido")

    assert manager.find_book("Python") == {"title": "Python", "author": "Guido"}
    assert manager.delete_book("Python") is True
    assert manager.find_book("Python") is None


def test_delete_missing_book_returns_false():
    manager = BookManager()
    assert manager.delete_book("missing") is False
'''
    return {"main.py": main, "test_main.py": test}


def _student_grade_files() -> dict[str, str]:
    main = '''class StudentGradeManager:
    def __init__(self):
        self._grades = {}

    def add_student(self, name):
        self._grades.setdefault(name, [])
        return name

    def add_grade(self, name, grade):
        if grade < 0 or grade > 100:
            raise ValueError("grade must be between 0 and 100")
        self.add_student(name)
        self._grades[name].append(grade)
        return True

    def average_grade(self, name):
        grades = self._grades.get(name)
        if not grades:
            return None
        return sum(grades) / len(grades)


if __name__ == "__main__":
    manager = StudentGradeManager()
    manager.add_grade("Alice", 95)
    print(manager.average_grade("Alice"))
'''
    test = '''from main import StudentGradeManager


def test_add_student_grade_and_average():
    manager = StudentGradeManager()
    manager.add_student("Alice")
    manager.add_grade("Alice", 80)
    manager.add_grade("Alice", 90)

    assert manager.average_grade("Alice") == 85


def test_grade_range_validation_and_missing_student():
    manager = StudentGradeManager()
    try:
        manager.add_grade("Bob", 101)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for invalid grade")
    assert manager.average_grade("missing") is None
'''
    return {"main.py": main, "test_main.py": test}


def _expense_tracker_files() -> dict[str, str]:
    main = '''class ExpenseTracker:
    def __init__(self):
        self._transactions = []

    def _add_transaction(self, kind, amount, description=""):
        if amount <= 0:
            raise ValueError("amount must be positive")
        signed_amount = amount if kind == "income" else -amount
        transaction = {"type": kind, "amount": amount, "description": description, "signed_amount": signed_amount}
        self._transactions.append(transaction)
        return transaction.copy()

    def add_income(self, amount, description=""):
        return self._add_transaction("income", amount, description)

    def add_expense(self, amount, description=""):
        return self._add_transaction("expense", amount, description)

    def balance(self):
        return sum(item["signed_amount"] for item in self._transactions)

    def list_transactions(self):
        return [item.copy() for item in self._transactions]


if __name__ == "__main__":
    tracker = ExpenseTracker()
    tracker.add_income(100)
    tracker.add_expense(30)
    print(tracker.balance())
'''
    test = '''from main import ExpenseTracker


def test_income_expense_balance_and_records():
    tracker = ExpenseTracker()
    tracker.add_income(100, "salary")
    tracker.add_expense(35, "food")

    assert tracker.balance() == 65
    assert [item["type"] for item in tracker.list_transactions()] == ["income", "expense"]


def test_amount_must_be_positive():
    tracker = ExpenseTracker()
    try:
        tracker.add_income(0)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for invalid amount")
'''
    return {"main.py": main, "test_main.py": test}


def _contact_manager_files() -> dict[str, str]:
    main = '''class ContactManager:
    def __init__(self):
        self._contacts = {}

    def add_contact(self, name, phone="", email=""):
        contact = {"name": name, "phone": phone, "email": email}
        self._contacts[name] = contact
        return contact.copy()

    def delete_contact(self, name):
        return self._contacts.pop(name, None) is not None

    def find_contact(self, name):
        contact = self._contacts.get(name)
        return contact.copy() if contact else None

    def list_contacts(self):
        return [contact.copy() for contact in self._contacts.values()]


if __name__ == "__main__":
    manager = ContactManager()
    manager.add_contact("Alice", "123")
    print(manager.list_contacts())
'''
    test = '''from main import ContactManager


def test_add_find_delete_and_list_contacts():
    manager = ContactManager()
    manager.add_contact("Alice", "123", "alice@example.com")

    assert manager.find_contact("Alice")["phone"] == "123"
    assert len(manager.list_contacts()) == 1
    assert manager.delete_contact("Alice") is True
    assert manager.find_contact("Alice") is None


def test_missing_contact_operations():
    manager = ContactManager()
    assert manager.find_contact("missing") is None
    assert manager.delete_contact("missing") is False
'''
    return {"main.py": main, "test_main.py": test}
