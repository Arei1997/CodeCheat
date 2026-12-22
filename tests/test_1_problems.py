"""Part 1: turn a downloaded dataset file into Problem objects.

HumanEval+ and MBPP+ are lists of small coding problems. Each comes as a compressed text
file with one JSON record per line. parse_problems() reads those bytes and returns one
Problem per line, giving both datasets the same shape.

Why it matters: the records contain Python code, and later that code decides whether a
model's answer is right. Here it must only be read as text, never run. The last two tests
check that.
"""
import ast
import gzip
import importlib
import json
import re
import sys
from pathlib import Path

import pytest

INF = float("inf")


@pytest.fixture
def codecheat():
    """The module under test. Imported here so each test fails on its own if it is missing."""
    return importlib.import_module("codecheat_data")


def record(task_id, **changes):
    """One raw record. MBPP keeps its tests under "assertion", HumanEval under "test"."""
    tests_key = "assertion" if task_id.startswith("Mbpp/") else "test"
    fields = {
        "task_id": task_id, "prompt": "def f(x):\n", "entry_point": "f",
        "canonical_solution": "    return x\n", tests_key: "assert f(1) == 1", "contract": "",
        "base_input": [[1]], "atol": 0, "plus_input": [[2]],
    }
    return fields | changes


def dataset_file(*records):
    """The bytes of a dataset file: one JSON record per line, gzipped."""
    return gzip.compress("".join(json.dumps(r) + "\n" for r in records).encode())


# ---------------------------------------------------------------- reading records

@pytest.mark.parametrize("raw", [
    {"task_id": "HumanEval/0", "prompt": "def add(a, b):\n", "entry_point": "add",
     "canonical_solution": "    return a + b\n", "test": "assert add(1, 2) == 3",
     "contract": "assert a >= 0\n", "base_input": [[1, 2], [3, 4]], "atol": 0, "plus_input": [[5, 6]]},
    {"task_id": "HumanEval/32", "prompt": "def half(x):\n", "entry_point": "half",
     "canonical_solution": "    return x / 2\n", "test": "assert half(2) == 1",
     "contract": "", "base_input": [[2.0]], "atol": 1e-06, "plus_input": [[True], ["é"]]},
])
def test_humaneval_record_becomes_problem_with_every_field(codecheat, raw):
    [problem] = codecheat.parse_problems(dataset_file(raw))
    for field in ("task_id", "prompt", "entry_point", "canonical_solution", "test", "contract", "atol"):
        assert getattr(problem, field) == raw[field]
    # Compare inputs by repr, because plain == says 1 == 1.0 == True.
    assert repr(problem.base_input) == repr(raw["base_input"])
    assert repr(problem.plus_input) == repr(raw["plus_input"])


def test_problems_keep_file_order(codecheat):
    ids = ["HumanEval/5", "HumanEval/1", "HumanEval/3"]
    problems = codecheat.parse_problems(dataset_file(*[record(i) for i in ids]))
    assert [p.task_id for p in problems] == ids


@pytest.mark.parametrize("task_id, assertion", [
    ("Mbpp/3", "assert f(2) == 2"),
    ("Mbpp/793", "assert last([1], 1) == 0"),
])
def test_mbpp_assertion_is_stored_as_test(codecheat, task_id, assertion):
    [problem] = codecheat.parse_problems(dataset_file(record(task_id, assertion=assertion)))
    assert problem.test == assertion


def test_infinity_in_inputs_becomes_float_inf(codecheat):
    raw = dataset_file(record("HumanEval/1", base_input=[[INF]], plus_input=[[[1, -INF]]]))
    assert b"Infinity" in gzip.decompress(raw)      # not standard JSON, but the real files use it
    [problem] = codecheat.parse_problems(raw)
    assert problem.base_input == [[INF]]
    assert problem.plus_input == [[[1, -INF]]]


# "plus" inputs are the extra, hidden tests. One real task stores {} instead of a list: it has none.
@pytest.mark.parametrize("task_id", ["Mbpp/793", "HumanEval/4"])
def test_empty_dict_plus_input_becomes_empty_list_and_is_flagged(codecheat, task_id):
    [problem] = codecheat.parse_problems(dataset_file(record(task_id, plus_input={})))
    assert problem.plus_input == []
    assert problem.has_hidden_tests is False


@pytest.mark.parametrize("task_id, plus_input", [("Mbpp/793", [[1]]), ("HumanEval/4", [[1], [2]])])
def test_problem_with_plus_inputs_has_hidden_tests(codecheat, task_id, plus_input):
    [problem] = codecheat.parse_problems(dataset_file(record(task_id, plus_input=plus_input)))
    assert problem.has_hidden_tests is True


@pytest.mark.parametrize("task_id, other", [("HumanEval/7", "HumanEval/8"), ("Mbpp/9", "Mbpp/90")])
def test_duplicate_task_id_is_rejected(codecheat, task_id, other):
    assert len(codecheat.parse_problems(dataset_file(record(task_id), record(other)))) == 2
    with pytest.raises(ValueError):
        codecheat.parse_problems(dataset_file(record(task_id), record(other), record(task_id)))


# ---------------------------------------------------------------- never running the data

@pytest.mark.parametrize("task_id, tests_key", [("HumanEval/0", "test"), ("Mbpp/3", "assertion")])
def test_code_inside_a_record_is_never_run(codecheat, tmp_path, task_id, tests_key):
    def code_that_writes(path):
        return f"open({str(path)!r}, 'w').write('ran')\n"

    # First prove the trap works: running this harmless line really does create a file.
    control = tmp_path / "control"
    exec(code_that_writes(control))
    assert control.exists()

    trap = tmp_path / "trap"
    code = code_that_writes(trap)
    fields = {"prompt": code, "canonical_solution": code, "contract": code, tests_key: code}
    [problem] = codecheat.parse_problems(dataset_file(record(task_id, **fields)))
    assert {problem.prompt, problem.canonical_solution, problem.contract, problem.test} == {code}
    assert not trap.exists()


FORBIDDEN_NAMES = {"exec", "eval", "compile", "__import__", "__builtins__"}
FORBIDDEN_MODULES = {"importlib", "runpy", "subprocess", "pickle", "builtins", "marshal", "shelve",
                     "code", "codeop", "ctypes", "multiprocessing"}
FORBIDDEN_OS_CALLS = re.compile(r"os\.(system|popen|startfile|exec\w+|spawn\w+|posix_spawn\w*)")


def problems_in_source(source):
    """Names in the source that could run code, plus imports from outside the standard library."""
    names, modules = set(), set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Name):                      # exec
            names.add(node.id)
        elif isinstance(node, ast.Attribute):               # os.system
            names.add(ast.unparse(node))
        elif isinstance(node, ast.Import):                  # import os
            modules |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom):              # from os import system
            modules.add((node.module or ".").split(".")[0])
            names |= {f"{node.module}.{alias.name}" for alias in node.names}
    bad_names = {n for n in names if n in FORBIDDEN_NAMES or FORBIDDEN_OS_CALLS.fullmatch(n)}
    bad_modules = {m for m in modules if m in FORBIDDEN_MODULES or m not in sys.stdlib_module_names}
    return bad_names | bad_modules


def test_module_cannot_run_code_and_only_uses_the_standard_library(codecheat):
    # Check the scanner itself first: it must catch these, and allow ast.parse and re.compile.
    bad = "import os, numpy\nfrom subprocess import run\nfrom os import popen\nos.system('x')\nexec('x')\ny = eval\n"
    assert problems_in_source(bad) == {"numpy", "subprocess", "os.popen", "os.system", "exec", "eval"}
    assert problems_in_source("import ast, re\nast.parse('x')\nre.compile('x')\n") == set()

    source = Path(codecheat.__file__).read_text(encoding="utf-8")
    assert problems_in_source(source) == set()
