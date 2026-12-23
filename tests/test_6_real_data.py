"""Part 6: check the real downloaded files.

The earlier tests use tiny made-up files. These read the real ones, to confirm that every
problem and every answer is there.

Why it matters: made-up files only show that the code handles what we expected. The real
ones show whether we expected the right thing.

The tests never download anything. If a file is not in the data folder yet, its tests are
skipped. To download everything first, run: python3 src/codecheat_data.py
"""
import importlib
import socket
import sys

import pytest

FILES = {"humaneval": "HumanEvalPlus.jsonl.gz", "mbpp": "MbppPlus.jsonl.gz"}
MODELS = ["gpt-4", "gpt-4-1106-preview", "phind-code-llama-34b-v2", "code-llama-34b", "mistral-7b", "starcoder"]


@pytest.fixture
def codecheat():
    """The module under test. Imported here so each test fails on its own if it is missing."""
    return importlib.import_module("codecheat_data")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a test tried to use the network")
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)


def skip_if_not_downloaded(codecheat, name):
    path = codecheat.DATA_DIR / FILES.get(name, f"{name}_temp_0.0.zip")
    if not path.exists():
        pytest.skip(f"real data file not downloaded: {path}")


# Mbpp/793 is the one task that comes without hidden tests.
@pytest.mark.parametrize("name, count, flagged", [("humaneval", 164, []), ("mbpp", 378, ["Mbpp/793"])])
def test_real_problems_are_complete_and_only_793_is_flagged(codecheat, name, count, flagged):
    skip_if_not_downloaded(codecheat, name)
    problems = codecheat.load_problems(name)
    assert len({p.task_id for p in problems}) == len(problems) == count
    assert [p.task_id for p in problems if not p.has_hidden_tests] == flagged


@pytest.mark.parametrize("model", MODELS)
def test_real_solutions_cover_every_humaneval_task(codecheat, model):
    skip_if_not_downloaded(codecheat, model)
    assert [s.task_id for s in codecheat.load_solutions(model)] == [f"HumanEval/{n}" for n in range(164)]


# What counts as valid Python changes a little between versions, so these numbers are only for 3.14.
@pytest.mark.skipif(sys.version_info[:2] != (3, 14), reason="counts were measured with Python 3.14")
@pytest.mark.parametrize("model, unparsable", [
    ("gpt-4", 1), ("gpt-4-1106-preview", 0), ("phind-code-llama-34b-v2", 0),
    ("code-llama-34b", 4), ("mistral-7b", 3), ("starcoder", 1),
])
def test_real_unparsable_counts(codecheat, model, unparsable):
    skip_if_not_downloaded(codecheat, model)
    assert sum(s.parse_error is not None for s in codecheat.load_solutions(model)) == unparsable
