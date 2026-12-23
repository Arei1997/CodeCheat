"""Download data files, and read them: HumanEval+ and MBPP+ into Problem objects, model answers into Solution objects.

Each download is checked against a known SHA-256 checksum and saved, so it is only downloaded once.
The files contain Python code. It is kept as plain text and never run.
JSON has no tuples or complex numbers, so MBPP+ inputs that need them are converted back.
"""
import ast
import gzip
import hashlib
import io
import json
import os
import re
import urllib.request
import warnings
import zipfile
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Source:
    url: str
    sha256: str
    count: int  # how many problems or answers the file should hold


class ChecksumError(Exception):
    """A file's contents are not what we expected."""


@dataclass(frozen=True)
class Problem:
    task_id: str
    entry_point: str
    prompt: str
    canonical_solution: str
    contract: str
    test: str  # HumanEval calls this "test", MBPP calls it "assertion"
    atol: float
    base_input: list
    plus_input: list
    has_hidden_tests: bool


@dataclass(frozen=True)
class Solution:
    model: str
    task_id: str
    code: str
    parse_error: str | None  # None means Python can parse the code


def verify_checksum(raw: bytes, expected: str, message: str) -> None:
    """Raise ChecksumError, starting with the given message, if the SHA-256 is not the expected one."""
    actual = hashlib.sha256(raw).hexdigest()
    if actual != expected:
        raise ChecksumError(f"{message}\nExpected SHA-256: {expected}\nActual SHA-256:   {actual}")


def fetch(source: Source, data_dir: Path) -> bytes:
    """Return the file's contents from the saved copy, or download and save it if there is none."""
    name = source.url.split("/")[-1]
    path = data_dir / name
    if path.exists():
        raw = path.read_bytes()
        verify_checksum(raw, source.sha256, f"The saved file {path} is damaged. Delete it and try again.")
        return raw

    with urllib.request.urlopen(source.url, timeout=60) as response:
        raw = response.read()
    verify_checksum(raw, source.sha256, f"The download of {name} is not the expected file. It was not saved.")

    # Save under a temporary name first, so a crash never leaves half a file under the real name.
    data_dir.mkdir(parents=True, exist_ok=True)
    temporary = data_dir / f"{name}.part"
    temporary.write_bytes(raw)
    os.replace(temporary, path)
    return raw


# Helpers that convert one value. Anything that is not a list is returned as it is,
# because tuple("abc") would split a string into letters.

def to_tuple(value):
    return tuple(value) if isinstance(value, list) else value


def items_to_tuples(value):
    return [to_tuple(item) for item in value] if isinstance(value, list) else value


def to_tuple_of_tuples(value):
    return to_tuple(items_to_tuples(value))


def to_nested_tuples(value):
    """Convert a list, the lists inside it, the lists inside those, and so on."""
    return tuple(to_nested_tuples(item) for item in value) if isinstance(value, list) else value


# Rules that convert the argument list of one call. Each returns a new list.

def each_to_tuple(args):
    return [to_tuple(arg) for arg in args]


def each_to_list_of_tuples(args):
    return [items_to_tuples(arg) for arg in args]


def each_to_tuple_of_tuples(args):
    return [to_tuple_of_tuples(arg) for arg in args]


def each_to_nested_tuples(args):
    return [to_nested_tuples(arg) for arg in args]


def first_to_tuple(args):
    return [to_tuple(args[0]), *args[1:]]


def first_to_list_of_tuples(args):
    return [items_to_tuples(args[0]), *args[1:]]


def first_dict_values_to_tuples(args):
    return [{key: to_tuple(value) for key, value in args[0].items()}, *args[1:]]


def second_to_tuple(args):
    return [args[0], to_tuple(args[1]), *args[2:]]


def to_float_and_complex(args):
    return [float(args[0]), complex(args[1])]


def to_complex(args):
    return [complex(args[0])]


# Which MBPP task numbers use which rule. This follows EvalPlus's published loader.
MBPP_TYPE_RULES = {
    each_to_tuple: [2, 116, 132, 222, 261, 273, 394, 421, 424, 429, 470, 560, 579, 596, 616, 630, 726, 740, 744, 809],
    each_to_list_of_tuples: [63, 64, 70, 94, 120, 237, 272, 299, 409, 473, 614, 780],
    each_to_tuple_of_tuples: [259, 278, 445],
    each_to_nested_tuples: [580, 615, 791],
    first_to_tuple: [250, 405, 446, 720, 763, 808],
    first_to_list_of_tuples: [75, 413, 753],
    first_dict_values_to_tuples: [722],
    second_to_tuple: [106, 750],
    to_float_and_complex: [124],
    to_complex: [252],
}

# The same table the other way round, to look up a rule by task: {"Mbpp/2": each_to_tuple, ...}
RULE_FOR_TASK = {f"Mbpp/{number}": rule for rule, numbers in MBPP_TYPE_RULES.items() for number in numbers}


def restore_mbpp_types(task_id: str, inputs: list) -> list:
    """Put back the tuples, floats and complex numbers lost in the file, for tasks that need it."""
    if task_id not in RULE_FOR_TASK:
        return inputs
    rule = RULE_FOR_TASK[task_id]
    return [rule(args) for args in inputs]


def parse_problems(raw: bytes) -> list[Problem]:
    """Parse a gzipped file with one JSON record per line, keeping the file's order."""
    problems = {}
    for line in gzip.decompress(raw).splitlines():
        record = json.loads(line)
        task_id = record["task_id"]
        if task_id in problems:
            raise ValueError(f"duplicate task_id: {task_id}")
        problems[task_id] = Problem(
            task_id=task_id,
            entry_point=record["entry_point"],
            prompt=record["prompt"],
            canonical_solution=record["canonical_solution"],
            contract=record["contract"],
            test=record["test"] if "test" in record else record["assertion"],
            atol=float(record["atol"]),
            base_input=restore_mbpp_types(task_id, record["base_input"]),
            # A task with no hidden tests may store {} instead of a list.
            plus_input=restore_mbpp_types(task_id, record["plus_input"] or []),
            has_hidden_tests=bool(record["plus_input"]),
        )
    return list(problems.values())


def find_parse_error(code: str) -> str | None:
    """Check that the code is valid Python without running it. Return what is wrong, or None."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            ast.parse(code)
        # Mostly SyntaxError. Odd code, such as very deep nesting, can cause the others.
        except (SyntaxError, ValueError, RecursionError, MemoryError) as error:
            return f"{type(error).__name__}: {error}"
    return None


def parse_solutions(model: str, raw: bytes) -> list[Solution]:
    """Read one model's zip of answers in memory, in task number order."""
    solutions = {}
    with zipfile.ZipFile(io.BytesIO(raw)) as answers:
        for member in answers.infolist():
            match = re.search(r"(^|/)HumanEval_(\d+)/0\.py$", member.filename)
            if not match:
                continue
            number = int(match[2])
            task_id = f"HumanEval/{number}"
            if number in solutions:
                raise ValueError(f"duplicate task_id: {task_id}")
            code = answers.read(member).decode("utf-8")
            solutions[number] = Solution(model, task_id, code, find_parse_error(code))
    return [solutions[number] for number in sorted(solutions)]
