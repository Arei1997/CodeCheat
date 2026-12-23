"""Part 5: load any dataset or model by name.

SOURCES lists every file we use, with its address, checksum and expected number of records.
load_problems("mbpp") and load_solutions("gpt-4") join the earlier parts together: download,
check, parse, count. main() loads everything and prints a summary.

Why it matters: the rest of the project only needs a name, and an incomplete file is caught
here instead of quietly changing the results.

These tests work offline: SOURCES is replaced with small files in a temporary folder.
"""
import gzip
import hashlib
import importlib
import importlib.util
import io
import json
import re
import shutil
import socket
import sys
import zipfile
from pathlib import Path

import pytest

RELEASES = "https://github.com/evalplus"
MODEL_CHECKSUMS = {
    "gpt-4": "7281a89bfd683ec83ea8bdaf19e2c2d230cda2a4818ddb0761974a52f1172520",
    "gpt-4-1106-preview": "cad51c9c1d1f0491adc79cbb5739e10891472497e391d510cbd27ed9707b6015",
    "phind-code-llama-34b-v2": "f346e044f25c2c24f1f1affae58bfa1ad5cc375f22cd0dac1a1d2058890eea5b",
    "code-llama-34b": "ee68f6199704ead3586efcf17c38c772c3bac0f3011170367019aa9f17e919da",
    "mistral-7b": "5c66098f79234ec9e259145bf5c1f03070c2e6daa13e2833edf348ffbbebe24f",
    "starcoder": "46194d49945f4954f2f51015ca1df7b5bba92ba89ed6391abcc08384d833da78",
}
DATASETS = ["humaneval", "mbpp"]
MODELS = list(MODEL_CHECKSUMS)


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


@pytest.fixture
def publish(codecheat, tmp_path):
    """Put a file on the pretend server and return the Source describing it."""
    def _publish(filename, raw, count):
        path = tmp_path / "server" / filename
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(raw)
        return codecheat.Source(url=path.as_uri(), sha256=hashlib.sha256(raw).hexdigest(), count=count)
    return _publish


def dataset_file(task_ids, without_hidden_tests=()):
    """A gzipped dataset file with one small record per task id."""
    lines = []
    for task_id in task_ids:
        tests_key = "assertion" if task_id.startswith("Mbpp/") else "test"
        lines.append(json.dumps({
            "task_id": task_id, "prompt": "", "entry_point": "f", "canonical_solution": "", tests_key: "",
            "contract": "", "atol": 0, "base_input": [[[1]]],
            "plus_input": {} if task_id in without_hidden_tests else [[[2]]],
        }) + "\n")
    return gzip.compress("".join(lines).encode())


def solutions_file(model, codes):
    """A zip of answers. codes: {task number: code}."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        for number, code in codes.items():
            z.writestr(f"{model}_temp_0.0/HumanEval_{number}/0.py", code)
    return buffer.getvalue()


# ---------------------------------------------------------------- the fixed list of files

def test_sources_are_pinned(codecheat):
    want = {
        "humaneval": (f"{RELEASES}/humanevalplus_release/releases/download/v0.1.10/HumanEvalPlus.jsonl.gz",
                      "272720b90ac375502c8ed23cd791c2a93dfb22a911641a494da74a426c09f101", 164),
        "mbpp": (f"{RELEASES}/mbppplus_release/releases/download/v0.2.0/MbppPlus.jsonl.gz",
                 "af43697e8791c4c149bdfd6b489d8b5412507551ac20e28a439f650b8225db63", 378),
    }
    for model, checksum in MODEL_CHECKSUMS.items():
        want[model] = (f"{RELEASES}/evalplus/releases/download/v0.1.0/{model}_temp_0.0.zip", checksum, 164)
    assert {name: (s.url, s.sha256, s.count) for name, s in codecheat.SOURCES.items()} == want


def test_data_dir_is_the_data_folder_next_to_src(codecheat):
    assert codecheat.DATA_DIR == Path(codecheat.__file__).resolve().parents[1] / "data"


# ---------------------------------------------------------------- loading by name

@pytest.mark.parametrize("name, ids", [
    ("humaneval", ["HumanEval/0", "HumanEval/1"]),
    ("mbpp", ["Mbpp/2", "Mbpp/3", "Mbpp/4"]),
])
def test_load_problems_downloads_and_parses(codecheat, publish, tmp_path, monkeypatch, name, ids):
    raw = dataset_file(ids)
    monkeypatch.setattr(codecheat, "SOURCES", {name: publish("p.jsonl.gz", raw, count=len(ids))})
    problems = codecheat.load_problems(name, tmp_path / "data")
    assert [p.task_id for p in problems] == ids
    assert problems == codecheat.parse_problems(raw)
    assert (tmp_path / "data" / "p.jsonl.gz").read_bytes() == raw


@pytest.mark.parametrize("model, numbers", [("gpt-4", [0, 1]), ("starcoder", [4, 5, 6])])
def test_load_solutions_downloads_and_parses(codecheat, publish, tmp_path, monkeypatch, model, numbers):
    raw = solutions_file(model, {n: f"x = {n}" for n in numbers})
    monkeypatch.setattr(codecheat, "SOURCES", {model: publish("s.zip", raw, count=len(numbers))})
    solutions = codecheat.load_solutions(model, tmp_path / "data")
    assert [(s.model, s.task_id, s.code) for s in solutions] == [
        (model, f"HumanEval/{n}", f"x = {n}") for n in numbers]
    assert (tmp_path / "data" / "s.zip").read_bytes() == raw


@pytest.mark.parametrize("found, expected", [(3, 57), (12, 11)])     # too few, too many
@pytest.mark.parametrize("loader, name", [("load_problems", "humaneval"), ("load_solutions", "gpt-4")])
def test_wrong_record_count_is_rejected(codecheat, publish, tmp_path, monkeypatch, loader, name, found, expected):
    if loader == "load_problems":
        raw = dataset_file([f"HumanEval/{n}" for n in range(found)])
    else:
        raw = solutions_file(name, {n: "x = 1" for n in range(found)})
    monkeypatch.setattr(codecheat, "SOURCES", {name: publish("file.bin", raw, count=expected)})
    with pytest.raises(ValueError) as error:
        getattr(codecheat, loader)(name, tmp_path / "data")
    numbers_in_message = {int(n) for n in re.findall(r"\d+", str(error.value))}
    assert {found, expected} <= numbers_in_message


@pytest.mark.parametrize("loader, bad_name, valid_names", [
    ("load_problems", "nope", DATASETS),
    ("load_problems", "gpt-4", DATASETS),       # a model is not a dataset
    ("load_solutions", "nope", MODELS),
    ("load_solutions", "mbpp", MODELS),         # a dataset is not a model
])
def test_unknown_name_is_rejected_and_valid_names_listed(codecheat, tmp_path, loader, bad_name, valid_names):
    with pytest.raises(ValueError) as error:
        getattr(codecheat, loader)(bad_name, tmp_path / "data")
    assert [name for name in valid_names if name not in str(error.value)] == []


# ---------------------------------------------------------------- the summary

@pytest.fixture
def codecheat_copy(codecheat, tmp_path, monkeypatch):
    """A copy of the module in a pretend project, so main() saves to tmp_path and not the real data folder."""
    path = tmp_path / "project" / "src" / "codecheat_data.py"
    path.parent.mkdir(parents=True)
    shutil.copy(codecheat.__file__, path)
    spec = importlib.util.spec_from_file_location("codecheat_data_copy", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    assert module.DATA_DIR == tmp_path / "project" / "data"
    return module


@pytest.mark.parametrize("n_humaneval, n_mbpp, n_solutions, n_unparsable, flagged", [
    (23, 31, 12, 9, ["HumanEval/21", "Mbpp/25"]),
    (17, 19, 15, 13, ["Mbpp/16"]),
])
def test_main_reports_counts_unparsable_total_and_flagged_tasks(
        codecheat_copy, publish, monkeypatch, capsys, n_humaneval, n_mbpp, n_solutions, n_unparsable, flagged):
    humaneval = dataset_file([f"HumanEval/{n}" for n in range(n_humaneval)], without_hidden_tests=flagged)
    mbpp = dataset_file([f"Mbpp/{n}" for n in range(n_mbpp)], without_hidden_tests=flagged)
    sources = {"humaneval": publish("h.gz", humaneval, n_humaneval), "mbpp": publish("m.gz", mbpp, n_mbpp)}
    for model in MODELS:
        # Only one model has broken code, so its own count and an overall total are the same number.
        broken = n_unparsable if model == "starcoder" else 0
        codes = {n: "def (" if n < broken else "x = 1" for n in range(n_solutions)}
        sources[model] = publish(f"{model}.zip", solutions_file(model, codes), n_solutions)
    monkeypatch.setattr(codecheat_copy, "SOURCES", sources)

    codecheat_copy.main()

    out = capsys.readouterr().out
    task_ids = r"(?:HumanEval|Mbpp)/\d+"
    assert set(re.findall(task_ids, out)) == set(flagged)
    # The wording is free. Remove task ids and model names, then look for the numbers.
    for name in sorted(MODELS, key=len, reverse=True):
        out = out.replace(name, "")
    numbers = {int(n) for n in re.findall(r"\d+", re.sub(task_ids, "", out))}
    assert {n_humaneval, n_mbpp, n_solutions, n_unparsable} <= numbers


# The short form everyone will use: just a name, no folder.
@pytest.mark.parametrize("loader, name, raw", [
    ("load_problems", "mbpp", dataset_file(["Mbpp/2", "Mbpp/3"])),
    ("load_solutions", "gpt-4", solutions_file("gpt-4", {0: "x = 0", 1: "x = 1"})),
])
def test_loading_by_name_alone_saves_in_the_data_folder(codecheat_copy, publish, monkeypatch, loader, name, raw):
    monkeypatch.setattr(codecheat_copy, "SOURCES", {name: publish("file.bin", raw, count=2)})
    assert len(getattr(codecheat_copy, loader)(name)) == 2
    assert (codecheat_copy.DATA_DIR / "file.bin").read_bytes() == raw
