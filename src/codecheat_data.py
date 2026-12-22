"""Read HumanEval+ and MBPP+ dataset files into Problem objects.

The records contain Python code. It is kept as plain text and never run.
"""
import gzip
import json
from dataclasses import dataclass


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
            base_input=record["base_input"],
            # A task with no hidden tests may store {} instead of a list.
            plus_input=record["plus_input"] or [],
            has_hidden_tests=bool(record["plus_input"]),
        )
    return list(problems.values())
