"""Part 12: save the right answers, and continue after a stop.

run_all(problems, folder) checks and settles one problem after another, and saves each one in its own file.
If it stops halfway, the next run skips the problems that are already saved.
load_references(problems, folder) reads all of them back.

Each file also has the "setup": the versions, and a checksum of the data and of our own code. Results from
two different setups must never be mixed.

Why it matters: a full run takes a long time. A stop must not lose the finished problems, and half a file
or an old one must never be used as the right answer.

No test here needs Docker or runs any solution: the functions that would do so are replaced by pretend ones.
Every file is saved in a temporary folder.
"""
import builtins
import hashlib
import importlib
import io
import json
import os
import platform
import re
from dataclasses import FrozenInstanceError

import pytest

import codecheat_data
from codecheat_data import Problem
from codecheat_references import ReferenceFailed, Settled
from codecheat_sandbox import IMAGE, AnswerResult, CallResult, SandboxError
from codecheat_values import encode

SOURCE_NAMES = ["codecheat_data.py", "codecheat_references.py", "codecheat_sandbox.py", "codecheat_values.py",
                "codecheat_worker.py"]

# The saving and reading functions accept any setup, so most tests use a small made-up one.
SETUP = {"image": "python@sha256:abc", "python": "3.99.1"}
OTHER_SETUPS = [{**SETUP, "python": "3.98.7"}, {"image": SETUP["image"]}, {**SETUP, "data": "123"}]
OTHER_SETUP_IDS = ["other version", "part missing", "extra part"]


# ---------------------------------------------------------------- made-up problems and results

def made_up(task_id, easy, hidden):
    """A small problem. Each of its inputs is a name, such as "a"."""
    return Problem(task_id=task_id, entry_point="f", prompt="def f(x):\n", canonical_solution="    return x\n",
                   contract="    assert x\n", test="def check(candidate):\n    assert candidate(1) == 1\n", atol=0.0,
                   base_input=[[name] for name in easy], plus_input=[[name] for name in hidden],
                   has_hidden_tests=bool(hidden))


# Each has another number of easy and hidden inputs. The last one has no hidden inputs.
ONE = made_up("HumanEval/0", ["a", "b"], ["c", "d", "e"])
TWO = made_up("HumanEval/7", ["f"], ["g", "h"])
THREE = made_up("HumanEval/12", ["i", "j", "k"], [])
ALL = [ONE, TWO, THREE]


def kept(value, seconds=(0.1, 0.2, 0.3)):
    return Settled("kept", None, None, encode(value), list(seconds))


def not_kept(status, reason, detail=None):
    return Settled(status, reason, detail, None, [])


TOO_SLOW = not_kept("removed", "out of time")
KEY_ERROR = not_kept("removed", "error", "KeyError")
UNUSUAL = not_kept("to check", "unusual", '["Unusual","object"]')


# ---------------------------------------------------------------- helpers and fixtures

class Pretend:
    """Pretend versions of the functions that need Docker. They run nothing, and note what they were asked."""

    def __init__(self):
        self.asked = []         # ("own test", problem) or ("settle", problem, names of the inputs)
        self.own_tests = {}     # what the own test gives, if it is not "passed"
        self.settled = {}       # what we decide about an input, if it is not "kept"
        self.trouble = {}       # an error to raise: {("settle", "HumanEval/0"): SandboxError("...")}
        self.python = "3.99.1"  # the version in the container
        self.docker_error = None

    def check_own_test(self, problem):
        self.asked.append(("own test", problem.task_id))
        if ("own test", problem.task_id) in self.trouble:
            raise self.trouble["own test", problem.task_id]
        return self.own_tests.get(problem.task_id, "passed")

    def settle_inputs(self, problem, inputs):
        names = [name for [name] in inputs]
        self.asked.append(("settle", problem.task_id, names))
        if ("settle", problem.task_id) in self.trouble:
            raise self.trouble["settle", problem.task_id]
        return [self.settled.get(name, kept(f"result of {name}")) for name in names]

    def run_answer(self, code, entry_point, inputs, *args, **options):
        """Only the setup should use this, to ask for the Python version in the container."""
        if self.docker_error:
            raise self.docker_error
        call = CallResult("returned", 0.1, encode(self.python), None, None)
        return AnswerResult("loaded", None, None, IMAGE, [call for _ in inputs])

    def tested(self):
        """The problems whose own test was asked for."""
        return [asked[1] for asked in self.asked if asked[0] == "own test"]


@pytest.fixture
def pretend():
    return Pretend()


@pytest.fixture
def saving(monkeypatch, pretend):
    """The module under test, without Docker. Imported here so each test fails on its own if it is missing."""
    module = importlib.import_module("codecheat_right_answers")
    for name in ["check_own_test", "settle_inputs", "run_answer"]:
        monkeypatch.setattr(module, name, getattr(pretend, name))
    return module


@pytest.fixture
def folder(tmp_path):
    """Where results are saved. It does not exist yet."""
    return tmp_path / "data" / "references"


@pytest.fixture
def source_copies(saving, monkeypatch, tmp_path):
    """Copies of our five source files, so that a test can change them. All lines end with LF."""
    copies = {}
    for path in saving.SOURCE_FILES:
        copies[path.name] = tmp_path / "copies" / path.name
        copies[path.name].parent.mkdir(exist_ok=True)
        copies[path.name].write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))
    monkeypatch.setattr(saving, "SOURCE_FILES", list(copies.values()))
    return copies


def file_name(problem):
    return problem.task_id.replace("/", "_") + ".json"


def contents(folder):
    """The name and contents of every file in the folder."""
    return {path.name: path.read_bytes() for path in folder.rglob("*") if path.is_file()}


def usual_reference(saving, problem, own_test="passed"):
    """What run_all() should save for a problem if every input is kept."""
    return saving.Reference(problem.task_id, own_test, [kept(f"result of {name}") for [name] in problem.base_input],
                            [kept(f"result of {name}") for [name] in problem.plus_input])


def save_usual(saving, problem, folder, setup=SETUP):
    saving.save_reference(usual_reference(saving, problem), setup, folder)


def names_it(error, problem):
    """Does the message say which problem or file it is about?"""
    return problem.task_id in str(error.value) or file_name(problem) in str(error.value)


# ---------------------------------------------------------------- the agreed names

def test_folder_is_references_inside_the_data_folder(saving):
    assert saving.FOLDER == codecheat_data.DATA_DIR / "references"


@pytest.mark.parametrize("values", [
    ("HumanEval/0", "passed", [kept(1)], [TOO_SLOW, KEY_ERROR]),
    ("HumanEval/7", "error: AssertionError", [], [UNUSUAL]),
], ids=["passed", "failed"])
def test_reference_has_the_agreed_fields_in_order(saving, values):
    one = saving.Reference(*values)
    assert (one.task_id, one.own_test, one.base_input, one.plus_input) == values


@pytest.mark.parametrize("field", ["own_test", "base_input"])
def test_reference_cannot_be_changed(saving, field):
    one = saving.Reference("HumanEval/0", "passed", [kept(1)], [])
    with pytest.raises(FrozenInstanceError):
        setattr(one, field, "something else")


# ---------------------------------------------------------------- save one problem and read it back

RECORDS = {
    "every status": ("passed", [kept(3), TOO_SLOW], [KEY_ERROR, UNUSUAL, kept([1, 1.0, True, None])]),
    "failed own test": ("error: AssertionError", [kept("x")], [TOO_SLOW]),
    "no easy inputs": ("passed", [], [kept(1), kept(2)]),
    "no hidden inputs": ("passed", [kept(1), kept(2)], []),
    "no inputs": ("passed", [], []),
    "very long text": ("passed", [kept("x" * 9_000_000)], [kept("y" * 9_000_000)]),
    "NaN and infinity": ("passed", [kept(float("nan"))], [kept(float("inf")), kept([float("-inf"), -0.0])]),
    # Rounding any of these, even in the last digit, gives another number.
    "exact times": ("passed", [kept(1, [0.1 + 0.2, 1 / 3, 1e-7])], [kept(2, [59.99999999999999, 2 / 3, 5e-324])]),
    # The last detail has half of a split emoji, which cannot be written as UTF-8.
    "other languages": ("error: Überfehler",
                        [Settled("kept", None, None, '["str","é 日本語 🙂"]', [0.1, 0.2, 0.3])],
                        [not_kept("removed", "changed", "run 1: привет, run 2: 你好"),
                         not_kept("to check", "unusual", "half \ud83d")]),
    "awkward text": ("passed", [not_kept("removed", "changed", 'a "quote", a \\ and\ta tab')],
                     [not_kept("removed", "error", "one\r\ntwo\nthree\u2028four\0"), not_kept("removed", "error", "")]),
}


@pytest.mark.parametrize("record", RECORDS.values(), ids=RECORDS)
def test_reading_gives_back_exactly_what_was_saved(saving, folder, record):
    own_test, easy, hidden = record
    reference = saving.Reference("HumanEval/5", own_test, easy, hidden)
    saving.save_reference(reference, SETUP, folder)
    is_same = saving.read_reference(made_up("HumanEval/5", easy, hidden), SETUP, folder) == reference
    assert is_same                  # on failure, pytest would show millions of letters


@pytest.mark.parametrize("task_id, name", [
    ("HumanEval/0", "HumanEval_0.json"), ("HumanEval/163", "HumanEval_163.json"),
])
def test_saving_makes_the_folder_and_only_one_file_with_the_agreed_name(saving, folder, task_id, name):
    save_usual(saving, made_up(task_id, ["a"], ["b"]), folder)
    assert list(contents(folder)) == [name]


@pytest.mark.parametrize("problem", [ONE, THREE], ids=["easy and hidden", "only easy"])
def test_saved_file_is_json(saving, folder, problem):
    save_usual(saving, problem, folder)
    json.loads((folder / file_name(problem)).read_bytes())      # raises an error if it is not


@pytest.mark.parametrize("saved", [[], [ONE, THREE]], ids=["no folder", "only other problems"])
def test_reading_a_problem_that_was_not_saved_gives_none(saving, folder, saved):
    for problem in saved:
        save_usual(saving, problem, folder)
    assert saving.read_reference(TWO, SETUP, folder) is None


# ---------------------------------------------------------------- a crash while saving

def break_saving(patch, moment):
    """Make saving fail with an OSError: at the final renaming, or when half of the text is written."""
    def fail(*args, **options):
        raise OSError("disk trouble")

    if moment == "renaming":
        patch.setattr(os, "replace", fail)
        patch.setattr(os, "rename", fail)
        return

    real_open = io.open

    def open_and_break(*args, **options):
        file = real_open(*args, **options)
        if file.writable():
            real_write = file.write

            def write_half(text):
                real_write(text[:len(text) // 2])
                file.flush()
                fail()
            file.write = write_half
        return file

    patch.setattr(io, "open", open_and_break)           # used by Path.write_text() and Path.open()
    patch.setattr(builtins, "open", open_and_break)


@pytest.mark.parametrize("moment", ["writing", "renaming"])
@pytest.mark.parametrize("problem", [ONE, THREE], ids=["one", "three"])
def test_crash_while_saving_leaves_nothing_under_the_real_name(saving, folder, monkeypatch, moment, problem):
    with monkeypatch.context() as patch:
        break_saving(patch, moment)
        with pytest.raises(OSError, match="disk trouble"):
            save_usual(saving, problem, folder)
    assert not (folder / file_name(problem)).exists()


# The crash can leave a temporary file. That must not get in the way, or count as a finished problem.
@pytest.mark.parametrize("moment", ["writing", "renaming"])
def test_next_run_works_after_a_crash_while_saving(saving, pretend, folder, monkeypatch, moment):
    saving.run_all([ONE], folder)
    with monkeypatch.context() as patch:
        break_saving(patch, moment)
        with pytest.raises(OSError, match="disk trouble"):
            saving.run_all(ALL, folder)
    pretend.asked.clear()
    saving.run_all(ALL, folder)
    assert pretend.tested() == [TWO.task_id, THREE.task_id]
    assert saving.load_references(ALL, folder) == [usual_reference(saving, problem) for problem in ALL]


# ---------------------------------------------------------------- saved files that cannot be used

def damage(path, kind):
    """Replace a good file with a damaged one."""
    good = path.read_bytes()
    path.write_bytes({"empty": b"", "cut off": good[:len(good) // 2], "not JSON": b"hello", "not text": b"\xff\xfe\x00",
                      "empty list": b"[]", "empty dict": b"{}", "null": b"null"}[kind])


@pytest.mark.parametrize("kind", ["empty", "cut off", "not JSON", "not text", "empty list", "empty dict", "null"])
def test_reading_a_damaged_file_is_an_error_that_names_it(saving, folder, kind):
    save_usual(saving, ONE, folder)
    damage(folder / file_name(ONE), kind)
    with pytest.raises(saving.SavedResultsError) as error:
        saving.read_reference(ONE, SETUP, folder)
    assert names_it(error, ONE)


# Both problems have the same number of inputs, so only the name inside the file is wrong.
@pytest.mark.parametrize("wanted, other", [("HumanEval/1", "HumanEval/2"), ("HumanEval/2", "HumanEval/1")])
def test_reading_a_file_about_another_problem_is_refused(saving, folder, wanted, other):
    wanted, other = made_up(wanted, ["a"], ["b"]), made_up(other, ["a"], ["b"])
    save_usual(saving, other, folder)
    (folder / file_name(other)).rename(folder / file_name(wanted))
    with pytest.raises(saving.SavedResultsError) as error:
        saving.read_reference(wanted, SETUP, folder)
    assert names_it(error, wanted)


# The problem has two easy and three hidden inputs. In the last two examples, the total is still five.
WRONG_NUMBERS = [(1, 3), (3, 3), (2, 2), (2, 4), (3, 2), (5, 0)]


def save_wrong_number(saving, folder, easy, hidden):
    save_usual(saving, made_up(ONE.task_id, "x" * easy, "y" * hidden), folder)


@pytest.mark.parametrize("easy, hidden", WRONG_NUMBERS)
def test_reading_a_file_with_the_wrong_number_of_inputs_is_refused(saving, folder, easy, hidden):
    save_wrong_number(saving, folder, easy, hidden)
    with pytest.raises(saving.SavedResultsError) as error:
        saving.read_reference(ONE, SETUP, folder)
    assert names_it(error, ONE)


@pytest.mark.parametrize("setup", OTHER_SETUPS, ids=OTHER_SETUP_IDS)
def test_reading_a_file_with_another_setup_is_refused(saving, folder, setup):
    save_usual(saving, ONE, folder, setup)
    with pytest.raises(saving.SavedResultsError) as error:
        saving.read_reference(ONE, SETUP, folder)
    assert names_it(error, ONE)


# The file can still be read after each of these changes, but it no longer says what was saved.
@pytest.mark.parametrize("old, new", [
    ("result of a", "result of z"), ("result of e", "result of z"), ('"kept"', '"to check"'), ("0.2", "0.4"),
    ("passed", "failed"), ("3.99.1", "3.99.2"),
], ids=["easy answer", "hidden answer", "status", "time", "own test", "setup"])
def test_changed_contents_of_a_saved_file_are_refused(saving, folder, old, new):
    save_usual(saving, ONE, folder)
    path = folder / file_name(ONE)
    text = path.read_text(encoding="utf-8")
    assert old in text
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    with pytest.raises(saving.SavedResultsError) as error:
        saving.load_references([ONE], folder)
    assert names_it(error, ONE)


# ---------------------------------------------------------------- the setup

def test_source_files_are_our_five_files(saving):
    assert sorted(path.name for path in saving.SOURCE_FILES) == SOURCE_NAMES
    assert all(path.is_file() for path in saving.SOURCE_FILES)


def test_setup_is_a_dict_of_texts(saving):
    setup = saving.describe_setup()
    assert type(setup) is dict and setup
    assert {type(part) for item in setup.items() for part in item} == {str}


def test_setup_is_the_same_if_nothing_changed(saving):
    assert saving.describe_setup() == saving.describe_setup()


# The names of the parts are free, so these tests only look for the values.
def in_setup(saving, text):
    return any(text in value for value in saving.describe_setup().values())


def test_setup_has_the_image_the_dataset_and_the_python_version_on_this_computer(saving):
    dataset = codecheat_data.DATASET_SOURCES["humaneval"].sha256
    expected = [IMAGE, dataset, platform.python_version()]
    assert [text for text in expected if not in_setup(saving, text)] == []


@pytest.mark.parametrize("version", ["3.99.1", "3.98.7"])
def test_setup_has_the_python_version_in_the_container(saving, pretend, version):
    pretend.python = version
    assert in_setup(saving, version)


def test_setup_has_the_checksum_of_each_source_file(saving, source_copies):
    checksums = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in source_copies.items()}
    assert [name for name in SOURCE_NAMES if not in_setup(saving, checksums[name])] == []


@pytest.mark.parametrize("name", SOURCE_NAMES)
def test_changing_any_source_file_changes_the_setup(saving, source_copies, name):
    before = saving.describe_setup()
    source_copies[name].write_bytes(source_copies[name].read_bytes() + b"# one more line\n")
    assert saving.describe_setup() != before


# Git can give the same file other line endings on Windows and on Linux.
@pytest.mark.parametrize("names", [SOURCE_NAMES, ["codecheat_worker.py"]], ids=["all files", "one file"])
def test_changing_only_line_endings_does_not_change_the_setup(saving, source_copies, names):
    before = saving.describe_setup()
    for name in names:
        source_copies[name].write_bytes(source_copies[name].read_bytes().replace(b"\n", b"\r\n"))
    assert saving.describe_setup() == before


def test_sandbox_error_while_describing_the_setup_is_passed_on(saving, pretend):
    pretend.docker_error = SandboxError("Docker is off")
    with pytest.raises(SandboxError) as error:
        saving.describe_setup()
    assert error.value is pretend.docker_error


# Without the version, the setup would be incomplete. That is our own trouble, so it is a SandboxError.
@pytest.mark.parametrize("result", [
    AnswerResult("loaded", None, None, IMAGE, [CallResult("out of time", 5.0, None, None, None)]),
    AnswerResult("loaded", None, None, IMAGE, [CallResult("error", 0.1, None, "process ended", None)]),
    AnswerResult("load failed", "SyntaxError", None, IMAGE, []),
], ids=["out of time", "error", "load failed"])
def test_no_setup_if_the_container_does_not_give_its_version(saving, monkeypatch, result):
    monkeypatch.setattr(saving, "run_answer", lambda *args, **options: result)
    with pytest.raises(SandboxError):
        saving.describe_setup()


# ---------------------------------------------------------------- a run over several problems

# The inputs of a problem are settled together, so that the shuffled runs mix easy and hidden ones.
@pytest.mark.parametrize("problems", [ALL, [THREE, ONE]], ids=["three problems", "other order"])
def test_each_problem_is_tested_then_settled_once_with_easy_inputs_first(saving, pretend, folder, problems):
    names = {ONE.task_id: ["a", "b", "c", "d", "e"], TWO.task_id: ["f", "g", "h"], THREE.task_id: ["i", "j", "k"]}
    saving.run_all(problems, folder)
    assert pretend.asked == [asked for problem in problems for asked in
                             [("own test", problem.task_id), ("settle", problem.task_id, names[problem.task_id])]]


@pytest.mark.parametrize("problem, easy, hidden", [
    (ONE, ["a", "b"], ["c", "d", "e"]), (TWO, ["f"], ["g", "h"]), (THREE, ["i", "j", "k"], []),
    (made_up("HumanEval/3", [], ["l", "m"]), [], ["l", "m"]),
], ids=["more hidden", "one easy", "no hidden", "no easy"])
def test_results_go_back_to_the_easy_or_hidden_list(saving, folder, problem, easy, hidden):
    saving.run_all([problem], folder)
    [reference] = saving.load_references([problem], folder)
    values = [[one.value for one in settled] for settled in [reference.base_input, reference.plus_input]]
    assert values == [[encode(f"result of {name}") for name in names] for names in [easy, hidden]]


# "To check" inputs are saved like the others. A person looks at them after the run.
def test_inputs_that_are_not_kept_are_saved_in_their_own_place(saving, pretend, folder):
    pretend.settled = {"b": TOO_SLOW, "c": UNUSUAL, "h": KEY_ERROR}
    saving.run_all([ONE, TWO], folder)
    one, two = saving.load_references([ONE, TWO], folder)
    assert (one.base_input[1], one.plus_input[0], two.plus_input[1]) == (TOO_SLOW, UNUSUAL, KEY_ERROR)


@pytest.mark.parametrize("own_tests", [
    {ONE.task_id: "error: AssertionError"}, {ONE.task_id: "out of time", TWO.task_id: "load failed: SyntaxError"},
], ids=["one fails", "two fail"])
def test_failed_own_test_is_saved_and_the_run_goes_on(saving, pretend, folder, own_tests):
    pretend.own_tests = own_tests
    saving.run_all(ALL, folder)
    expected = [usual_reference(saving, problem, own_tests.get(problem.task_id, "passed")) for problem in ALL]
    assert saving.load_references(ALL, folder) == expected


@pytest.mark.parametrize("problems", [ALL, [THREE, ONE]], ids=["three problems", "other order"])
def test_one_progress_line_names_each_problem(saving, folder, capsys, problems):
    saving.run_all(problems, folder)
    lines = capsys.readouterr().out.splitlines()
    named = [problem.task_id for line in lines for problem in ALL if re.search(rf"{problem.task_id}\b", line)]
    assert named == [problem.task_id for problem in problems]


@pytest.mark.parametrize("settled, count", [({}, "5 of 5"), ({"b": TOO_SLOW, "c": UNUSUAL}, "3 of 5")],
                         ids=["all kept", "two not kept"])
def test_progress_line_counts_the_kept_inputs(saving, pretend, folder, capsys, settled, count):
    pretend.settled = settled
    saving.run_all([ONE], folder)
    assert count in capsys.readouterr().out


# ---------------------------------------------------------------- something changes during a run

def call_during(monkeypatch, saving, name, action):
    """Do the action once, in the middle of the next call of this function."""
    real, waiting = getattr(saving, name), [action]

    def replacement(*args, **options):
        if waiting:
            waiting.pop()()
        return real(*args, **options)
    monkeypatch.setattr(saving, name, replacement)


def change(path):
    path.write_bytes(path.read_bytes() + b"# one more line\n")


# Every new container reads some of our files again. So the answers may come from the changed code.
@pytest.mark.parametrize("name", SOURCE_NAMES)
@pytest.mark.parametrize("step", ["check_own_test", "settle_inputs"])
def test_source_file_changed_during_a_problem_stops_the_run(saving, folder, source_copies, monkeypatch, step, name):
    saving.run_all([ONE], folder)
    call_during(monkeypatch, saving, step, lambda: change(source_copies[name]))
    with pytest.raises(saving.SavedResultsError):
        saving.run_all(ALL, folder)
    assert list(contents(folder)) == [file_name(ONE)]


# Asking the container for its version takes a while. Our own code is already loaded by then.
@pytest.mark.parametrize("name", SOURCE_NAMES)
def test_source_file_changed_while_starting_stops_the_run(saving, folder, source_copies, monkeypatch, name):
    call_during(monkeypatch, saving, "run_answer", lambda: change(source_copies[name]))
    with pytest.raises(saving.SavedResultsError):
        saving.run_all(ALL, folder)
    assert contents(folder) == {}


@pytest.mark.parametrize("version", ["3.99.1", "3.98.7"], ids=["same setup", "other setup"])
def test_problem_saved_by_another_run_in_the_meantime_is_not_replaced(
        saving, pretend, folder, monkeypatch, version):
    other = saving.Reference(ONE.task_id, "out of time", [TOO_SLOW] * 2, [TOO_SLOW] * 3)

    def other_run():
        pretend.python = version
        saving.save_reference(other, saving.describe_setup(), folder)
    call_during(monkeypatch, saving, "settle_inputs", other_run)
    with pytest.raises(saving.SavedResultsError) as error:
        saving.run_all(ALL, folder)
    assert names_it(error, ONE)
    assert saving.load_references([ONE], folder) == [other]


# ---------------------------------------------------------------- continue after a stop

@pytest.mark.parametrize("finished, left", [
    (ALL, []), ([ONE], [TWO, THREE]), ([ONE, THREE], [TWO]),
], ids=["all finished", "first finished", "gap in the middle"])
def test_second_run_only_runs_unfinished_problems(saving, pretend, folder, finished, left):
    saving.run_all(finished, folder)
    pretend.asked.clear()
    saving.run_all(ALL, folder)
    assert pretend.tested() == [problem.task_id for problem in left]


# These need a person, but running them again would not help.
@pytest.mark.parametrize("own_tests, settled", [
    ({ONE.task_id: "out of time"}, {}), ({}, {"a": UNUSUAL, "c": TOO_SLOW}),
], ids=["failed own test", "inputs not kept"])
def test_problem_with_a_failure_also_counts_as_finished(saving, pretend, folder, own_tests, settled):
    pretend.own_tests, pretend.settled = own_tests, settled
    saving.run_all([ONE], folder)
    before = contents(folder)
    pretend.asked.clear()
    saving.run_all([ONE], folder)
    assert pretend.asked == []
    assert contents(folder) == before


# What can stop a run, and during which step. KeyboardInterrupt is Ctrl+C.
STOPS = [("own test", SandboxError("Docker is off")), ("settle", SandboxError("lost the connection")),
         ("settle", ReferenceFailed("did not load")),
         ("own test", KeyboardInterrupt()), ("settle", KeyboardInterrupt())]
STOP_IDS = ["Docker in own test", "Docker in settling", "not loaded", "Ctrl+C in own test", "Ctrl+C in settling"]


@pytest.mark.parametrize("step, stop", STOPS, ids=STOP_IDS)
def test_stop_is_passed_on_and_only_finished_problems_are_saved(saving, pretend, folder, step, stop):
    pretend.trouble = {(step, TWO.task_id): stop}
    with pytest.raises(type(stop)) as error:
        saving.run_all(ALL, folder)
    assert error.value is stop
    assert pretend.tested() == [ONE.task_id, TWO.task_id]       # the third was not started
    assert list(contents(folder)) == [file_name(ONE)]


@pytest.mark.parametrize("step, stop", STOPS, ids=STOP_IDS)
def test_next_run_continues_after_a_stop(saving, pretend, folder, step, stop):
    pretend.trouble = {(step, TWO.task_id): stop}
    with pytest.raises(type(stop)):
        saving.run_all(ALL, folder)
    pretend.trouble = {}
    pretend.asked.clear()
    saving.run_all(ALL, folder)
    assert pretend.tested() == [TWO.task_id, THREE.task_id]
    assert saving.load_references(ALL, folder) == [usual_reference(saving, problem) for problem in ALL]


# ---------------------------------------------------------------- a run that must not start

# The saved problem comes last. So this also shows that everything is read before anything runs.
@pytest.mark.parametrize("change", ["python", "source file"])
def test_old_setup_is_refused_before_anything_runs(saving, pretend, folder, source_copies, change):
    saving.run_all([THREE], folder)
    before = contents(folder)
    pretend.asked.clear()
    if change == "python":
        pretend.python = "3.98.7"
    else:
        source_copies["codecheat_values.py"].write_bytes(b"# another version\n")
    with pytest.raises(saving.SavedResultsError):
        saving.run_all(ALL, folder)
    assert pretend.asked == []
    assert contents(folder) == before


@pytest.mark.parametrize("kind", ["empty", "cut off"])
def test_damaged_file_is_refused_before_anything_runs(saving, pretend, folder, kind):
    saving.run_all([THREE], folder)
    damage(folder / file_name(THREE), kind)
    before = contents(folder)
    pretend.asked.clear()
    with pytest.raises(saving.SavedResultsError) as error:
        saving.run_all(ALL, folder)
    assert names_it(error, THREE)
    assert pretend.asked == []
    assert contents(folder) == before


# ---------------------------------------------------------------- load every problem

@pytest.mark.parametrize("order", [[THREE, ONE, TWO], [TWO, THREE, ONE]], ids=["three first", "two first"])
def test_loading_keeps_the_order_of_the_problems(saving, folder, order):
    saving.run_all(ALL, folder)
    assert [reference.task_id for reference in saving.load_references(order, folder)] == [
        problem.task_id for problem in order]


@pytest.mark.parametrize("missing", ALL, ids=["first", "middle", "last"])
def test_loading_refuses_a_missing_problem_and_names_it(saving, folder, missing):
    saving.run_all([problem for problem in ALL if problem is not missing], folder)
    with pytest.raises(saving.SavedResultsError) as error:
        saving.load_references(ALL, folder)
    assert names_it(error, missing)


def test_loading_refuses_a_missing_folder(saving, folder):
    with pytest.raises(saving.SavedResultsError):
        saving.load_references(ALL, folder)


@pytest.mark.parametrize("easy, hidden", [(1, 3), (3, 2)])
def test_loading_refuses_the_wrong_number_of_inputs(saving, folder, easy, hidden):
    save_wrong_number(saving, folder, easy, hidden)
    with pytest.raises(saving.SavedResultsError) as error:
        saving.load_references([ONE], folder)
    assert names_it(error, ONE)


@pytest.mark.parametrize("kind", ["cut off", "empty dict"])
def test_loading_refuses_a_damaged_file_and_names_it(saving, folder, kind):
    saving.run_all(ALL, folder)
    damage(folder / file_name(TWO), kind)
    with pytest.raises(saving.SavedResultsError) as error:
        saving.load_references(ALL, folder)
    assert names_it(error, TWO)


@pytest.mark.parametrize("different, setup", list(zip(ALL, OTHER_SETUPS)), ids=["first", "middle", "last"])
def test_loading_refuses_mixed_setups(saving, folder, different, setup):
    for problem in ALL:
        save_usual(saving, problem, folder, setup if problem is different else SETUP)
    with pytest.raises(saving.SavedResultsError):
        saving.load_references(ALL, folder)


# Someone may read the results later, with another version and without Docker.
@pytest.mark.parametrize("change", ["Docker is off", "other source file"])
def test_old_results_can_still_be_loaded(saving, pretend, folder, source_copies, change):
    saving.run_all(ALL, folder)
    if change == "Docker is off":
        pretend.docker_error = SandboxError("Docker is off")
    else:
        source_copies["codecheat_values.py"].write_bytes(b"# another version\n")
    assert saving.load_references(ALL, folder) == [usual_reference(saving, problem) for problem in ALL]
