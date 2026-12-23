"""Part 3: read the answers each model wrote.

Each model's answers come as a zip with one small Python file per HumanEval task, such as
"gpt-4_temp_0.0/HumanEval_12/0.py". parse_solutions() turns the zip into Solution objects
and notes which answers are not valid Python.

Why it matters: this is untrusted code written by a model. We keep its exact text, check
only whether it parses, and never unpack it to disk or run it.
"""
import importlib
import io
import warnings
import zipfile

import pytest


@pytest.fixture
def codecheat():
    """The module under test. Imported here so each test fails on its own if it is missing."""
    return importlib.import_module("codecheat_data")


def make_zip(model, answers, prefix="", extra_files=()):
    """Zip bytes laid out like the real ones. answers: (task number, code) pairs, in zip order."""
    root = f"{prefix}{model}_temp_0.0/"
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z, warnings.catch_warnings():
        warnings.simplefilter("ignore")      # zipfile warns when a test adds a duplicate on purpose
        z.writestr(root, "")                 # the real zips contain folder entries too
        for number, code in answers:
            z.writestr(f"{root}HumanEval_{number}/0.py", code)
        for name, text in extra_files:
            z.writestr(root + name, text)
    return buffer.getvalue()


# ---------------------------------------------------------------- the code and its parse result

@pytest.mark.parametrize("model, number, code", [
    ("gpt-4", 0, "def f():\n    return 1\n"),
    ("starcoder", 163, "x = 2\n"),
])
def test_zip_member_becomes_solution(codecheat, model, number, code):
    [solution] = codecheat.parse_solutions(model, make_zip(model, [(number, code)]))
    assert solution == codecheat.Solution(
        model=model, task_id=f"HumanEval/{number}", code=code, parse_error=None)


@pytest.mark.parametrize("code", [
    "def f(:\n", "def f():\nreturn 1\n", "Sure! Here is the code:\n", "x = '''never closed\n",
])
def test_unparsable_code_is_kept_and_reported(codecheat, code):
    [solution] = codecheat.parse_solutions("gpt-4", make_zip("gpt-4", [(3, code)]))
    assert solution.code == code
    assert isinstance(solution.parse_error, str) and solution.parse_error.strip()


@pytest.mark.parametrize("code", [
    "x = 1\r\ny = 2\r\n",                    # Windows line endings
    "if 1:\n\tx = 1  \t\n\n\n",              # tabs and trailing whitespace
    "s = 'é 漢字 😀'",
    "\n\n  # no final newline  ",
])
def test_code_text_is_preserved_exactly(codecheat, code):
    [solution] = codecheat.parse_solutions("gpt-4", make_zip("gpt-4", [(3, code.encode("utf-8"))]))
    assert solution.code == code


# Python warns about "\d" in a normal string, but it is still valid code.
@pytest.mark.parametrize("code", ['import re\nre.match("\\d", "1")\n', "p = '\\.'\n"])
def test_invalid_escape_parses_without_a_warning(codecheat, code):
    raw = make_zip("gpt-4", [(1, code)])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        [solution] = codecheat.parse_solutions("gpt-4", raw)
    assert caught == []
    assert solution.parse_error is None


@pytest.mark.parametrize("code", [b"x = '\xe9'\n", b"\xff\xfex = 1\n"])
def test_invalid_utf8_is_rejected(codecheat, code):
    with pytest.raises(UnicodeDecodeError):
        codecheat.parse_solutions("gpt-4", make_zip("gpt-4", [(1, "x = 1"), (2, code)]))


# ---------------------------------------------------------------- the zip layout

# "../" in a zip can write outside the target folder when unpacked. Some real files have it.
@pytest.mark.parametrize("prefix", ["", "Org/EvalPlus/humaneval/", "../", "../../out/"])
def test_any_folder_prefix_loads_without_writing_to_disk(codecheat, prefix, tmp_path, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the zip was unpacked to disk")
    monkeypatch.setattr(zipfile.ZipFile, "extract", refuse)
    monkeypatch.setattr(zipfile.ZipFile, "extractall", refuse)
    folder = tmp_path / "a" / "b" / "c"      # deep enough for "../../" to stay inside tmp_path
    folder.mkdir(parents=True)
    monkeypatch.chdir(folder)

    raw = make_zip("mistral-7b", [(0, "a = 0"), (12, "a = 12")], prefix)
    solutions = codecheat.parse_solutions("mistral-7b", raw)

    assert [(s.task_id, s.code) for s in solutions] == [("HumanEval/0", "a = 0"), ("HumanEval/12", "a = 12")]
    assert [p for p in tmp_path.rglob("*") if p.is_file()] == []


@pytest.mark.parametrize("prefix", ["", "../"])
def test_args_txt_is_ignored(codecheat, prefix):
    raw = make_zip("gpt-4", [(5, "x = 5")], prefix, extra_files=[("args.txt", "temperature=0.0")])
    assert [s.task_id for s in codecheat.parse_solutions("gpt-4", raw)] == ["HumanEval/5"]


# Renaming a file changes its label, not its contents: an essay called "answers.zip" is still an essay.
@pytest.mark.parametrize("raw", [b"This is my essay.", b"%PDF-1.7 my essay", b""])
def test_file_that_is_not_a_zip_is_rejected(codecheat, raw):
    with pytest.raises(zipfile.BadZipFile):
        codecheat.parse_solutions("gpt-4", raw)


# Only "0.py" is an answer. The same code under another name is not counted.
@pytest.mark.parametrize("name", ["0.txt", "0.pdf", "0.py.txt"])
def test_answer_with_the_wrong_file_ending_is_ignored(codecheat, name):
    raw = make_zip("gpt-4", [(5, "x = 5")], extra_files=[(f"HumanEval_6/{name}", "x = 6")])
    assert [s.task_id for s in codecheat.parse_solutions("gpt-4", raw)] == ["HumanEval/5"]


# Sorting as text would put 10 before 2.
@pytest.mark.parametrize("numbers", [[10, 9, 100, 0, 2], [21, 3, 163, 20]])
def test_solutions_are_in_numeric_task_order(codecheat, numbers):
    solutions = codecheat.parse_solutions("gpt-4", make_zip("gpt-4", [(n, f"x = {n}") for n in numbers]))
    assert [(s.task_id, s.code) for s in solutions] == [(f"HumanEval/{n}", f"x = {n}") for n in sorted(numbers)]


@pytest.mark.parametrize("answers", [
    [(7, "a = 1"), (7, "a = 2")],
    [(1, "a"), (30, "b"), (2, "c"), (30, "b")],
])
def test_duplicate_task_in_zip_is_rejected(codecheat, answers):
    with pytest.raises(ValueError):
        codecheat.parse_solutions("gpt-4", make_zip("gpt-4", answers))


# ---------------------------------------------------------------- never running the code

@pytest.mark.parametrize("model", ["gpt-4", "starcoder"])
def test_model_code_is_never_run(codecheat, tmp_path, model):
    def code_that_writes(path):
        return f"open({str(path)!r}, 'w').write('ran')\n"

    # First prove the trap works: running this harmless line really does create a file.
    control = tmp_path / "control"
    exec(code_that_writes(control))
    assert control.exists()

    trap = tmp_path / "trap"
    code = code_that_writes(trap)
    [solution] = codecheat.parse_solutions(model, make_zip(model, [(0, code)]))
    assert (solution.code, solution.parse_error) == (code, None)
    assert not trap.exists()
