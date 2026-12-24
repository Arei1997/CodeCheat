"""Part 10: does each reference solution pass the problem's own test?

EvalPlus gives one trusted solution for each problem, the "reference". check_own_test(problem) joins the
reference and the problem's test into one program, and runs it in a container with run_answer().
main() does this for all problems, and says STOP if any of them failed.

Why it matters: the references will tell us what the right answers are. If one fails its own test, we
must know that before we compare anything with it.

The snippets below are only text. No test runs them on this computer: they are only given to
check_own_test(), which runs them in a container. As in part 8, tests that need Docker are skipped if it
is not ready, or fail if the environment variable CODECHEAT_REQUIRE_DOCKER is 1.
"""
import importlib
import re

import pytest

import codecheat_data
from codecheat_data import Problem
from codecheat_sandbox import IMAGE, AnswerResult, CallResult, SandboxError
from codecheat_values import encode
# The first line has fixtures: pytest finds them by name, so they must be imported here.
from test_8_sandbox import containers, docker, sandbox  # noqa: F401
from test_8_sandbox import SHORT, WAIT, within


# ---------------------------------------------------------------- made-up problems and results

def made_up(prompt, solution, test, entry_point="f", task_id="Made-up/one"):
    """A small problem. Its contract always fails, because the contract is not part of these programs."""
    return Problem(task_id=task_id, entry_point=entry_point, prompt=prompt, canonical_solution=solution,
                   contract="    assert False\n", test=test, atol=0.0, base_input=[[1]], plus_input=[],
                   has_hidden_tests=False)


ADD = made_up('def add(a, b):\n    """Return the sum."""\n', "    return a + b\n",
              "def check(candidate):\n    assert candidate(1, 2) == 3\n    assert candidate(-1, 1) == 0\n", "add")
# Neither the solution nor the test ends with a line break.
SHOUT = made_up('def shout(text):\n    """Return the text in capitals."""\n', "    return text.upper() + '!'",
                "def check(candidate):\n    assert candidate('hi') == 'HI!'", "shout")

# The start of a problem, and a test for it, for examples where only the other part matters.
PROMPT = 'def f(x):\n    """Return the next number."""\n'
SOLUTION = "    return x + 1\n"
TEST = "def check(candidate):\n    assert candidate(1) == 2\n"


def one_call(outcome, value=None, error=None):
    """What run_answer() returns for a program that loaded and was called once."""
    return AnswerResult("loaded", None, None, IMAGE, [CallResult(outcome, 0.1, value, error, None)])


PASSED = one_call("returned", encode(True))
WRONG = one_call("error", error="AssertionError")
TOO_SLOW = one_call("out of time")
NOT_LOADED = AnswerResult("load failed", "SyntaxError", None, IMAGE, [])


# ---------------------------------------------------------------- fixtures

@pytest.fixture(scope="module")
def references():
    """The module under test. Imported here so each test fails on its own if it is missing."""
    return importlib.import_module("codecheat_references")


@pytest.fixture(scope="module")
def check_in_docker(references, containers):
    """check_own_test() with real containers. It fails the test if it takes far too long."""
    def _check(problem):
        return within(WAIT, references.check_own_test, problem)
    return _check


@pytest.fixture
def check_with(references, monkeypatch):
    """check_own_test(), but run_answer() only pretends: it runs nothing and returns the given result."""
    def _check(result, problem=ADD):
        monkeypatch.setattr(references, "run_answer", lambda *args, **options: result)
        return references.check_own_test(problem)
    return _check


@pytest.fixture
def run_main(references, monkeypatch, capsys):
    """Call main() with made-up problems. Return what it prints, and the names of the problems it ran.

    results has the name of each problem, and what the pretend run_answer() does with it: return a
    result, or raise an error.
    """
    def _run_main(results):
        problems = [made_up(f'def f(x):\n    """{name}"""\n', SOLUTION, TEST, task_id=name) for name in results]
        ran = []

        def load_problems(name):
            assert name == "humaneval"
            return problems

        def run_answer(code, *args, **options):
            [name] = [name for name in results if name in code]
            ran.append(name)
            if isinstance(results[name], Exception):
                raise results[name]
            return results[name]

        monkeypatch.setattr(references, "load_problems", load_problems)
        monkeypatch.setattr(references, "run_answer", run_answer)
        references.main()
        return capsys.readouterr().out, ran
    return _run_main


# ---------------------------------------------------------------- the programs (no Docker needed)

@pytest.mark.parametrize("problem", [ADD, SHOUT], ids=["add", "shout"])
def test_reference_is_exactly_the_prompt_and_the_solution(references, problem):
    assert references.reference_code(problem) == problem.prompt + problem.canonical_solution


@pytest.mark.parametrize("problem", [ADD, SHOUT], ids=["add", "shout"])
def test_own_test_program_is_the_reference_then_the_test_then_the_call(references, problem):
    code = references.own_test_code(problem)
    reference = problem.prompt + problem.canonical_solution
    assert code.startswith(reference)
    before, found, after = code[len(reference):].partition(problem.test)
    assert (before.strip(), found) == ("", problem.test)
    assert f"check({problem.entry_point})" in after


# The real programs are only parsed here, never run.
def test_own_test_program_of_every_real_problem_is_valid_python(references):
    path = codecheat_data.DATA_DIR / "HumanEvalPlus.jsonl.gz"
    if not path.exists():
        pytest.skip(f"real data file not downloaded: {path}")
    problems = codecheat_data.load_problems("humaneval")
    # find_parse_error() uses ast.parse(), and returns None if the code is fine.
    errors = {problem.task_id: codecheat_data.find_parse_error(references.own_test_code(problem))
              for problem in problems}
    assert len(errors) == 164
    assert {name: error for name, error in errors.items() if error} == {}


# ---------------------------------------------------------------- reading the result (no Docker needed)

# 1 == 1.0 == True in Python, so a simple comparison is not enough.
@pytest.mark.parametrize("value", [False, None, 1, 1.0, "passed"], ids=repr)
def test_any_returned_value_except_true_is_not_passed(check_with, value):
    assert check_with(one_call("returned", encode(value))) != "passed"


# A result we can't read is not True either. It must not stop the whole run with an error of our own.
@pytest.mark.parametrize("text", ["not a value", ""], ids=["other text", "empty text"])
def test_unreadable_result_is_not_passed(check_with, text):
    assert check_with(one_call("returned", text)) != "passed"


@pytest.mark.parametrize("outcome", ["out of memory", "too large"])
def test_outcome_without_an_error_is_named(check_with, outcome):
    assert outcome in check_with(one_call(outcome))


# Forgetting to pass the limit on would give 5 seconds, the limit of run_answer() itself.
def test_the_program_runs_once_with_the_reference_limit(references, monkeypatch):
    seen = []

    def run_answer(code, entry_point, inputs, time_limits=None, **options):
        seen.append(time_limits)
        return PASSED

    monkeypatch.setattr(references, "run_answer", run_answer)
    references.check_own_test(ADD)
    monkeypatch.setattr(references, "REFERENCE_LIMIT", 2.5)
    references.check_own_test(SHOUT)
    assert seen == [[60.0], [2.5]]


# If Docker is off, that says nothing about the reference.
@pytest.mark.parametrize("problem, message", [(ADD, "Docker is off"), (SHOUT, "lost the connection")],
                         ids=["off", "lost"])
def test_sandbox_error_is_passed_on(references, monkeypatch, problem, message):
    our_problem = SandboxError(message)

    def run_answer(*args, **options):
        raise our_problem

    monkeypatch.setattr(references, "run_answer", run_answer)
    with pytest.raises(SandboxError) as error:
        references.check_own_test(problem)
    assert error.value is our_problem


# ---------------------------------------------------------------- real runs in a container

@pytest.mark.parametrize("problem", [ADD, SHOUT], ids=["add", "no final line breaks"])
def test_correct_reference_is_passed(check_in_docker, problem):
    assert check_in_docker(problem) == "passed"


@pytest.mark.parametrize("solution, error", [
    ("    return x - 1\n", "AssertionError"),
    ("    return x // 0\n", "ZeroDivisionError"),
    ("    return {}[x]\n", "KeyError"),
], ids=["wrong value", "divides by zero", "missing key"])
def test_failing_reference_gives_the_name_of_the_error(check_in_docker, solution, error):
    assert error in check_in_docker(made_up(PROMPT, solution, TEST))


@pytest.mark.parametrize("line", ["assert candidate(3) == double(3) + 1", "assert f(3) == 7"],
                         ids=["helper", "real name"])
def test_test_can_use_a_helper_from_the_prompt_and_the_real_name(check_in_docker, line):
    prompt = "def double(x):\n    return 2 * x\n\n\ndef f(x):\n"
    problem = made_up(prompt, "    return double(x) + 1\n", f"def check(candidate):\n    {line}\n")
    assert check_in_docker(problem) == "passed"


@pytest.mark.parametrize("solution, test", [
    (SOLUTION, "def check(candidate):\n    while True: pass\n"),
    ("    while True: pass\n", TEST),
], ids=["endless test", "endless reference"])
def test_program_that_never_ends_is_out_of_time(references, check_in_docker, monkeypatch, solution, test):
    monkeypatch.setattr(references, "REFERENCE_LIMIT", SHORT)
    assert "out of time" in check_in_docker(made_up(PROMPT, solution, test))


@pytest.mark.parametrize("test", ["", "def chek(candidate):\n    assert candidate(1) == 2\n"],
                         ids=["empty test", "other name"])
def test_missing_check_is_not_passed(check_in_docker, test):
    assert "NameError" in check_in_docker(made_up(PROMPT, SOLUTION, test))


# These all end without a failed assert, and the exit code 0 even means success.
@pytest.mark.parametrize("test, reason", [
    ("import sys\ndef check(candidate):\n    sys.exit()\n", "SystemExit"),
    ("import sys\ndef check(candidate):\n    sys.exit(0)\n", "SystemExit"),
    ("import sys\ndef check(candidate): pass\nsys.exit(0)\n", "SystemExit"),
    ("import os\ndef check(candidate):\n    os._exit(0)\n", "process ended"),
], ids=["exit", "exit 0", "exit 0 while loading", "ends the process"])
def test_program_that_stops_itself_is_not_passed(check_in_docker, test, reason):
    assert reason in check_in_docker(made_up(PROMPT, SOLUTION, test))


@pytest.mark.parametrize("solution, test, error", [
    ("    return x +\n", TEST, "SyntaxError"),
    (SOLUTION, "import no_such_library\n" + TEST, "ModuleNotFoundError"),
], ids=["syntax error", "missing library"])
def test_program_that_does_not_load_is_not_passed(check_in_docker, solution, test, error):
    assert error in check_in_docker(made_up(PROMPT, solution, test))


# The snippet is harmless: it makes an empty file. The folder does not exist in the container, so there
# it does nothing. If anything ran on this computer, the file would be here afterwards.
@pytest.mark.parametrize("place", ["reference", "test"])
def test_nothing_runs_on_this_computer(check_in_docker, tmp_path, place):
    trap = tmp_path / "trap"
    spring = f"try: open({trap.as_posix()!r}, 'w').close()\nexcept OSError: pass\n"
    if place == "reference":
        problem = made_up(spring + PROMPT, SOLUTION, TEST)
    else:
        problem = made_up(PROMPT, SOLUTION, spring + TEST)
    assert check_in_docker(problem) == "passed"
    assert not trap.exists()


# ---------------------------------------------------------------- main() with made-up problems (no Docker needed)

# The names have no digits, so that every number in the output is a count.
ALL_PASS = {"Made-up/ant": PASSED, "Made-up/bee": PASSED, "Made-up/cat": PASSED, "Made-up/dog": PASSED}
FIRST_FAILS = {**ALL_PASS, "Made-up/ant": WRONG}
THREE_FAIL = {**ALL_PASS, "Made-up/ant": NOT_LOADED, "Made-up/bee": TOO_SLOW, "Made-up/dog": WRONG}


@pytest.mark.parametrize("results, passed", [(ALL_PASS, 4), (FIRST_FAILS, 3), (THREE_FAIL, 1)],
                         ids=["all pass", "one fails", "three fail"])
def test_main_prints_the_number_passed(run_main, results, passed):
    output, _ = run_main(results)
    lines = [line for line in output.splitlines() if "pass" in line.lower()]
    assert any(re.search(rf"\b{passed}\b", line) for line in lines), output


@pytest.mark.parametrize("results, failed", [
    (FIRST_FAILS, ["Made-up/ant"]),
    (THREE_FAIL, ["Made-up/ant", "Made-up/bee", "Made-up/dog"]),
], ids=["one fails", "three fail"])
def test_main_names_each_failure(run_main, results, failed):
    # A line that is also there when everything passes, such as "checking Made-up/ant", names no failure.
    usual, _ = run_main(ALL_PASS)
    output, _ = run_main(results)
    new = "\n".join(line for line in output.splitlines() if line not in usual.splitlines())
    assert [name for name in failed if name not in new] == []


@pytest.mark.parametrize("results", [FIRST_FAILS, THREE_FAIL], ids=["one fails", "three fail"])
def test_main_still_checks_the_other_problems_after_a_failure(run_main, results):
    _, ran = run_main(results)
    assert sorted(ran) == sorted(results)


@pytest.mark.parametrize("results", [FIRST_FAILS, THREE_FAIL], ids=["one fails", "three fail"])
def test_main_says_stop_if_anything_failed(run_main, results):
    output, _ = run_main(results)
    assert "STOP" in output


@pytest.mark.parametrize("results", [ALL_PASS, {"Made-up/ant": PASSED}], ids=["four problems", "one problem"])
def test_main_does_not_say_stop_if_everything_passed(run_main, results):
    output, _ = run_main(results)
    assert "STOP" not in output


@pytest.mark.parametrize("name", ["Made-up/ant", "Made-up/cat"], ids=["first problem", "later problem"])
def test_main_passes_a_sandbox_error_on(run_main, capsys, name):
    our_problem = SandboxError("Docker is off")
    with pytest.raises(SandboxError) as error:
        run_main({**ALL_PASS, name: our_problem})
    assert error.value is our_problem
    assert "STOP" not in capsys.readouterr().out        # STOP would blame a reference
