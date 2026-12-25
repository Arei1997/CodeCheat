"""Part 11: which inputs have a dependable right answer?

settle_inputs(problem, inputs) first checks each input against the problem's own rules, the "contract".
Then it runs the reference solution three times on the inputs that obey them. Each input ends up as:

    "kept"          the reference returned the same result three times
    "removed"       the input breaks a rule, or the reference failed on it or changed its result
    "to check"      something a person must look at first

Why it matters: a kept result is used as the right answer when we mark other solutions. So it must
belong to the right input, and an input must not be blamed for something else.

The snippets below are only text. No test runs them on this computer. Most tests replace run_answer()
with a pretend one that runs nothing. The others run made-up problems in a container. As in part 8, those
are skipped if Docker is not ready, or fail if the environment variable CODECHEAT_REQUIRE_DOCKER is 1.
"""
import importlib
import random
from dataclasses import FrozenInstanceError, dataclass

import pytest

import codecheat_data
from codecheat_data import Problem
from codecheat_sandbox import IMAGE, AnswerResult, CallResult, SandboxError
from codecheat_values import encode
# The first line has fixtures: pytest finds them by name, so they must be imported here.
from test_8_sandbox import containers, docker, sandbox  # noqa: F401
from test_8_sandbox import WAIT, within

LONGER_WAIT = 4 * WAIT      # seconds. One problem needs at least four containers: the check and three runs.
LIMIT = 2.0                 # a time limit for tests in which some calls never end and others are quick
CHECK = "check"             # the program that checks the contract. The other programs are run 1, 2 and 3.


# ---------------------------------------------------------------- made-up problems

def made_up(contract, solution, prompt="def f(x):\n", entry_point="f"):
    """A small problem. Its own test always fails, because that test is not part of these programs."""
    return Problem(task_id="Made-up/one", entry_point=entry_point, prompt=prompt, canonical_solution=solution,
                   contract=contract, test="def check(candidate):\n    assert False\n", atol=0.0,
                   base_input=[], plus_input=[], has_hidden_tests=False)


ADD = made_up("    assert type(a) is int\n", "    return a + b\n",
              'def add(a, b):\n    """Return the sum."""\n', "add")
# Neither the contract nor the solution ends with a line break.
SHOUT = made_up("    assert len(text) > 0", "    return text.upper() + '!'",
                'def shout(text):\n    """Return the text in capitals."""\n', "shout")


# ---------------------------------------------------------------- made-up results

def returned(value, seconds=0.1):
    return CallResult("returned", seconds, encode(value), None, None)


def returned_text(text):
    """A call whose stored text is exactly this, also if it is not a proper value."""
    return CallResult("returned", 0.1, text, None, None)


def failed(error):
    return CallResult("error", 0.1, None, error, None)


TOO_SLOW = CallResult("out of time", 60.0, None, None, None)
NO_MEMORY = CallResult("out of memory", 0.1, None, None, None)
TOO_LARGE = CallResult("too large", 0.1, None, None, None)
NEVER_TRIED = failed("load failed")     # the code did not load again in a new container

# Programs that did not load at all.
BROKEN_CODE = AnswerResult("load failed", "SyntaxError", None, IMAGE, [])
NO_FUNCTION = AnswerResult("function missing", "FunctionMissing", None, IMAGE, [])
NO_LIBRARY = AnswerResult("missing library", "ModuleNotFoundError", "numpy", IMAGE, [])


# ---------------------------------------------------------------- helpers and fixtures

@dataclass
class Request:
    """What the pretend run_answer() was asked to do."""
    program: object         # CHECK, 1, 2 or 3
    names: list             # the inputs, in the order they were given
    time_limits: list


def in_every_run(name, result):
    """The same result for this input in all three runs."""
    return {(run, name): result for run in [1, 2, 3]}


def shown(settled):
    """Each input as "kept", or as its status and reason."""
    return [one.status if one.status == "kept" else f"{one.status}: {one.reason}" for one in settled]


@pytest.fixture(scope="module")
def references():
    """The module under test. Imported here so each test fails on its own if it is missing."""
    return importlib.import_module("codecheat_references")


@pytest.fixture
def requests():
    """Everything that the pretend run_answer() was asked to do in this test."""
    return []


@pytest.fixture
def settle_with(references, monkeypatch, requests):
    """settle_inputs(), but run_answer() only pretends: it runs nothing.

    Each input is a name, such as "a". Normally it passes the check, and the reference returns
    "result of a". calls has the exceptions: {(2, "a"): TOO_SLOW} means out of time in run 2.
    programs has what happens to a whole program: {CHECK: BROKEN_CODE}, or an error to raise.
    """
    def _settle(names, calls={}, programs={}, problem=ADD):
        def run_answer(code, entry_point, inputs, time_limits=None, **options):
            assert entry_point == problem.entry_point
            if code == references.precondition_code(problem):
                program = CHECK
            else:
                assert code == problem.prompt + problem.canonical_solution
                program = 1 + sum(request.program != CHECK for request in requests)
            asked = [name for [name] in inputs]
            requests.append(Request(program, asked, time_limits))
            if isinstance(programs.get(program), Exception):
                raise programs[program]
            if program in programs:
                return programs[program]
            results = [calls.get((program, name), returned(True if program == CHECK else f"result of {name}"))
                       for name in asked]
            return AnswerResult("loaded", None, None, IMAGE, results)

        monkeypatch.setattr(references, "run_answer", run_answer)
        return references.settle_inputs(problem, [[name] for name in names])
    return _settle


@pytest.fixture
def settle_in_docker(references, containers):
    """settle_inputs() with real containers. It fails the test if it takes far too long."""
    def _settle(problem, inputs):
        return within(LONGER_WAIT, references.settle_inputs, problem, inputs)
    return _settle


# ---------------------------------------------------------------- the agreed names

def test_there_are_three_runs(references):
    assert references.RUNS == 3


@pytest.mark.parametrize("values", [
    ("kept", None, None, encode(3), [0.1, 0.2, 0.3]),
    ("removed", "error", "KeyError", None, []),
], ids=["kept", "removed"])
def test_settled_has_the_agreed_fields_in_order(references, values):
    one = references.Settled(*values)
    assert (one.status, one.reason, one.detail, one.value, one.seconds) == values


@pytest.mark.parametrize("field", ["status", "value"])
def test_settled_cannot_be_changed(references, field):
    one = references.Settled("kept", None, None, encode(3), [0.1, 0.2, 0.3])
    with pytest.raises(FrozenInstanceError):
        setattr(one, field, "something else")


# ---------------------------------------------------------------- the order of the runs

# The second list has gaps, as when some inputs were removed.
POSITIONS = [list(range(20)), [0, 3, 4, 8, 11, 12, 17, 25, 31, 40]]


@pytest.mark.parametrize("positions", POSITIONS, ids=["all", "with gaps"])
def test_run_1_keeps_the_order(references, positions):
    assert references.run_order(list(positions), 1) == positions


@pytest.mark.parametrize("positions", POSITIONS, ids=["all", "with gaps"])
@pytest.mark.parametrize("run", [2, 3])
def test_runs_2_and_3_have_the_same_positions_in_another_order(references, positions, run):
    order = references.run_order(list(positions), run)
    assert order != positions
    assert sorted(order) == positions


@pytest.mark.parametrize("positions", POSITIONS, ids=["all", "with gaps"])
def test_runs_2_and_3_differ_from_each_other(references, positions):
    assert references.run_order(list(positions), 2) != references.run_order(list(positions), 3)


# The seeds are fixed, so that anyone can repeat the runs in the same order.
@pytest.mark.parametrize("positions", POSITIONS, ids=["all", "with gaps"])
@pytest.mark.parametrize("run, seed", [(2, 1), (3, 2)])
def test_runs_2_and_3_are_shuffled_with_seeds_1_and_2(references, positions, run, seed):
    expected = list(positions)
    random.Random(seed).shuffle(expected)
    assert references.run_order(list(positions), run) == expected


# Other code may use random numbers too. That must not change our order.
@pytest.mark.parametrize("run", [2, 3])
def test_order_is_the_same_every_time(references, run):
    orders = []
    for other_seed in [5, 6, 7]:
        random.seed(other_seed)
        orders.append(references.run_order(list(range(20)), run))
    assert orders[0] == orders[1] == orders[2]


@pytest.mark.parametrize("positions", [[], [4]], ids=["none", "one"])
def test_order_of_no_positions_or_one_position(references, positions):
    assert [references.run_order(list(positions), run) for run in [1, 2, 3]] == [positions] * 3


def test_each_run_gets_the_inputs_in_its_own_order(references, settle_with, requests):
    names = list("abcdefghij")
    settle_with(names)
    orders = {request.program: request.names for request in requests if request.program != CHECK}
    assert orders == {run: [names[position] for position in references.run_order(list(range(10)), run)]
                      for run in [1, 2, 3]}


# ---------------------------------------------------------------- the program that checks the contract

# "return True" comes before the solution, so the solution's own code never runs in this program.
@pytest.mark.parametrize("problem", [ADD, SHOUT], ids=["add", "no final line breaks"])
def test_precondition_program_stops_right_after_the_contract(references, problem):
    expected = problem.prompt + problem.contract + "\n    return True\n" + problem.canonical_solution
    assert references.precondition_code(problem) == expected


# The real programs are only parsed here, never run.
def test_precondition_program_of_every_real_problem_is_valid_python(references):
    path = codecheat_data.DATA_DIR / "HumanEvalPlus.jsonl.gz"
    if not path.exists():
        pytest.skip(f"real data file not downloaded: {path}")
    problems = codecheat_data.load_problems("humaneval")
    # find_parse_error() uses ast.parse(), and returns None if the code is fine.
    errors = {problem.task_id: codecheat_data.find_parse_error(references.precondition_code(problem))
              for problem in problems}
    assert len(errors) == 164
    assert {name: error for name, error in errors.items() if error} == {}


# ---------------------------------------------------------------- one result for each input (no Docker needed)

@pytest.mark.parametrize("problem", [ADD, SHOUT], ids=["add", "shout"])
def test_no_inputs_gives_an_empty_list(settle_with, problem):
    assert settle_with([], problem=problem) == []


# b, d, g and i each fail in another program, so the later runs have fewer and fewer inputs.
@pytest.mark.parametrize("calls, not_kept", [
    ({}, {}),
    ({(CHECK, "b"): failed("AssertionError"), (1, "d"): failed("KeyError"), (2, "g"): TOO_SLOW, (3, "i"): NO_MEMORY},
     {"b": "removed: broken precondition", "d": "removed: error", "g": "removed: out of time",
      "i": "removed: out of memory"}),
], ids=["all kept", "some removed"])
def test_results_stay_with_their_own_input(settle_with, calls, not_kept):
    names = list("abcdefghij")
    settled = settle_with(names, calls)
    assert shown(settled) == [not_kept.get(name, "kept") for name in names]
    values = {name: one.value for name, one in zip(names, settled) if one.status == "kept"}
    assert values == {name: encode(f"result of {name}") for name in names if name not in not_kept}


# The time limit for other solutions depends on the slowest of the three.
def test_all_three_times_are_saved_with_their_own_input(settle_with):
    times = {"a": [0.1, 0.2, 0.3], "b": [1.5, 2.5, 3.5], "c": [4.0, 5.0, 6.0], "d": [7.0, 8.0, 9.0]}
    calls = {(run, name): returned(name, seconds=times[name][run - 1]) for name in times for run in [1, 2, 3]}
    settled = settle_with(list(times), calls)
    assert [sorted(one.seconds) for one in settled] == list(times.values())


# The file has some inputs twice. Each is still run and saved under its own number.
@pytest.mark.parametrize("names", [["a", "a", "b"], ["a", "b", "a", "a"]], ids=["twice", "three times"])
def test_repeated_input_is_run_and_saved_each_time(settle_with, requests, names):
    settled = settle_with(names)
    assert [one.value for one in settled] == [encode(f"result of {name}") for name in names]
    assert [sorted(request.names) for request in requests if request.program != CHECK] == [sorted(names)] * 3


# Forgetting to pass the limit on would give 5 seconds, the limit of run_answer() itself.
@pytest.mark.parametrize("limit", [2.5, 7.0])
def test_check_and_all_runs_use_the_reference_limit_for_every_input(references, settle_with, requests, monkeypatch,
                                                                    limit):
    monkeypatch.setattr(references, "REFERENCE_LIMIT", limit)
    settle_with(["a", "b", "c"])
    assert {request.program for request in requests} == {CHECK, 1, 2, 3}
    assert [request.time_limits for request in requests] == [[limit] * len(request.names) for request in requests]


# If Docker is off, that says nothing about the input or the reference.
@pytest.mark.parametrize("program", [CHECK, 1, 3], ids=["check", "run 1", "run 3"])
def test_sandbox_error_is_passed_on(settle_with, program):
    our_problem = SandboxError("Docker is off")
    with pytest.raises(SandboxError) as error:
        settle_with(["a", "b"], programs={program: our_problem})
    assert error.value is our_problem


# The pretend run_answer() runs nothing. So if the file is there afterwards, something ran on this
# computer. The snippet is harmless: it makes an empty file.
@pytest.mark.parametrize("place", ["prompt", "contract", "solution"])
def test_nothing_runs_on_this_computer(settle_with, tmp_path, place):
    trap = tmp_path / "trap"
    spring = f"open({trap.as_posix()!r}, 'w').close()\n"
    parts = {"prompt": "def f(x):\n", "contract": "    assert x\n", "solution": "    return x\n"}
    parts[place] = spring + parts[place] if place == "prompt" else "    " + spring + parts[place]
    settled = settle_with(["a", "b"], problem=made_up(**parts))
    assert shown(settled) == ["kept", "kept"]
    assert not trap.exists()


# ---------------------------------------------------------------- the check of the contract (no Docker needed)

# Two real contracts use "raise Exception(...)" instead of an assert.
@pytest.mark.parametrize("error", ["AssertionError", "Exception"])
def test_input_that_breaks_the_contract_is_a_broken_precondition(settle_with, error):
    settled = settle_with(["a", "b", "c"], {(CHECK, "b"): failed(error)})
    assert shown(settled) == ["kept", "removed: broken precondition", "kept"]


# The input is not blamed for these, because the check did not say that it is wrong.
# 1 == 1.0 == True in Python, so a simple comparison with True is not enough.
@pytest.mark.parametrize("result", [
    TOO_SLOW, NO_MEMORY, TOO_LARGE, failed("TypeError"), failed("ValueError"), failed("process ended"),
    returned(False), returned(None), returned(1), returned_text("not a value"),
], ids=["out of time", "out of memory", "too large", "TypeError", "ValueError", "process ended",
        "False", "None", "1", "unreadable"])
def test_check_that_ends_in_any_other_way_is_to_check(settle_with, result):
    settled = settle_with(["a", "b", "c"], {(CHECK, "b"): result})
    assert shown(settled) == ["kept", "to check: check failed", "kept"]


@pytest.mark.parametrize("result", [failed("AssertionError"), failed("Exception"), TOO_SLOW],
                         ids=["assert", "raise Exception", "out of time"])
def test_solution_only_runs_on_inputs_that_passed_the_check(settle_with, requests, result):
    settle_with(["a", "b", "c"], {(CHECK, "b"): result})
    assert [sorted(request.names) for request in requests if request.program != CHECK] == [["a", "c"]] * 3


# ---------------------------------------------------------------- the three runs (no Docker needed)

@pytest.mark.parametrize("run", [1, 2, 3])
@pytest.mark.parametrize("result, reason", [
    (failed("KeyError"), "error"), (failed("process ended"), "error"),
    (TOO_SLOW, "out of time"), (NO_MEMORY, "out of memory"),
], ids=["error", "process ended", "out of time", "out of memory"])
def test_failure_in_only_one_run_removes_the_input(settle_with, run, result, reason):
    settled = settle_with(["a", "b", "c"], {(run, "b"): result})
    assert shown(settled) == ["kept", f"removed: {reason}", "kept"]


@pytest.mark.parametrize("error", ["KeyError", "process ended"])
def test_detail_names_the_error(settle_with, error):
    [one] = settle_with(["a"], in_every_run("a", failed(error)))
    assert error in one.detail


@pytest.mark.parametrize("result", [failed("KeyError"), TOO_SLOW, NO_MEMORY],
                         ids=["error", "out of time", "out of memory"])
@pytest.mark.parametrize("run", [1, 2])
def test_input_that_fails_is_not_tried_in_later_runs(settle_with, requests, run, result):
    settle_with(["a", "b", "c"], {(run, "b"): result})
    tried = [request.program for request in requests if request.program != CHECK and "b" in request.names]
    assert tried == list(range(1, run + 1))


# Any difference counts, also in type only: 1 == 1.0 == True in Python.
@pytest.mark.parametrize("run", [2, 3])
@pytest.mark.parametrize("usual, other", [
    ("x", "y"), (1, 1.0), (1, True), ([1, 2], (1, 2)), (0.3, 0.1 + 0.2),
], ids=["text", "int and float", "int and bool", "list and tuple", "tiny difference"])
def test_different_result_in_one_run_is_changed(settle_with, run, usual, other):
    calls = {**in_every_run("b", returned(usual)), (run, "b"): returned(other)}
    assert shown(settle_with(["a", "b", "c"], calls)) == ["kept", "removed: changed", "kept"]


@pytest.mark.parametrize("run", [2, 3])
def test_detail_of_a_changed_result_shows_both_results(settle_with, run):
    calls = {**in_every_run("a", returned("apple")), (run, "a"): returned("pear")}
    [one] = settle_with(["a"], calls)
    assert "apple" in one.detail and "pear" in one.detail


@pytest.mark.parametrize("length", [100_000, 1_000_000])
def test_detail_of_a_changed_result_is_shortened(settle_with, length):
    calls = {**in_every_run("a", returned("x" * length)), (2, "a"): returned("y" * length)}
    [one] = settle_with(["a"], calls)
    is_short = len(one.detail) < 10_000
    assert is_short                 # on failure, pytest would show thousands of letters


# ---------------------------------------------------------------- results for a person to check (no Docker needed)

def test_too_large_result_is_to_check(settle_with):
    calls = {**in_every_run("a", TOO_LARGE), **in_every_run("c", TOO_LARGE)}
    assert shown(settle_with(["a", "b", "c"], calls)) == ["to check: too large", "kept", "to check: too large"]


# Such an input fits two reasons: "too large" and "changed". Either is fine, but it must not be kept.
@pytest.mark.parametrize("run", [1, 2, 3])
def test_result_that_is_too_large_in_only_one_run_is_not_kept(settle_with, run):
    settled = settle_with(["a", "b", "c"], {(run, "b"): TOO_LARGE})
    assert [one.status == "kept" for one in settled] == [True, False, True]


@pytest.mark.parametrize("text", [
    '["Unusual","object"]', '["list",[["int","0x1"],["Unusual","Decimal"]]]',
], ids=["object", "inside a list"])
def test_unusual_result_is_to_check(settle_with, text):
    settled = settle_with(["a", "b", "c"], in_every_run("b", returned_text(text)))
    assert shown(settled) == ["kept", "to check: unusual", "kept"]


# Stored text marks an unusual object with ["Unusual", and ordinary text can contain the same letters.
@pytest.mark.parametrize("value", [
    '["Unusual","object"]', ['["Unusual",'], {'["Unusual","x"]': 1}, "Unusual",
], ids=["text", "inside a list", "dict key", "only the word"])
def test_ordinary_text_that_looks_unusual_is_kept(settle_with, value):
    [one] = settle_with(["a"], in_every_run("a", returned(value)))
    assert (one.status, one.value) == ("kept", encode(value))


# The last one is a dict with a list as its key. A special version of a list can be used that way, but
# decode() refuses it.
@pytest.mark.parametrize("text", [
    "not a value", "", '["int","3"]', '["dict",[[["list",[],"Special"],["int","0x1"]]]]',
], ids=["other text", "empty text", "wrong number", "list as a key"])
def test_result_that_cannot_be_read_back_is_to_check(settle_with, text):
    settled = settle_with(["a", "b", "c"], in_every_run("b", returned_text(text)))
    assert shown(settled) == ["kept", "to check: unreadable", "kept"]


# ---------------------------------------------------------------- the reference does not load (no Docker needed)

# The input was never tried, so there is nothing to say about it.
@pytest.mark.parametrize("program", [CHECK, 1, 2, 3], ids=["check", "run 1", "run 2", "run 3"])
def test_input_that_was_never_tried_stops_everything(references, settle_with, program):
    with pytest.raises(references.ReferenceFailed):
        settle_with(["a", "b", "c"], {(program, "b"): NEVER_TRIED})


@pytest.mark.parametrize("program", [CHECK, 1, 3], ids=["check", "run 1", "run 3"])
@pytest.mark.parametrize("result", [BROKEN_CODE, NO_FUNCTION, NO_LIBRARY],
                         ids=["load failed", "function missing", "missing library"])
def test_program_that_does_not_load_stops_everything(references, settle_with, program, result):
    with pytest.raises(references.ReferenceFailed):
        settle_with(["a", "b"], programs={program: result})


# ---------------------------------------------------------------- real runs in a container

@pytest.mark.parametrize("problem, inputs, expected", [
    (ADD, [[1, 2], [-1, 1], [2, 0.5]], [3, 0, 2.5]),
    (SHOUT, [["hi"], ["é"]], ["HI!", "É!"]),
], ids=["add", "no final line breaks"])
def test_simple_reference_keeps_every_input(settle_in_docker, problem, inputs, expected):
    settled = settle_in_docker(problem, inputs)
    assert [(one.status, one.value) for one in settled] == [("kept", encode(value)) for value in expected]
    assert [len(one.seconds) for one in settled] == [3] * len(inputs)
    assert all(0 < seconds < WAIT for one in settled for seconds in one.seconds)


@pytest.mark.parametrize("contract, good, bad", [
    ("    assert x > 0\n", [5], [[0], [-2]]),
    ("    try:\n        int(x)\n    except ValueError:\n        raise Exception('invalid inputs')\n",
     ["5"], [["five"], ["six"]]),
], ids=["assert", "raise Exception"])
def test_real_contract_removes_only_the_inputs_that_break_it(settle_in_docker, contract, good, bad):
    settled = settle_in_docker(made_up(contract, "    return x\n"), [good, *bad])
    assert shown(settled) == ["kept"] + ["removed: broken precondition"] * 2


# Both parts can fail with an AssertionError. The first input breaks the contract, and the last two do not.
def test_assert_in_the_solution_is_an_error_and_not_a_broken_precondition(settle_in_docker):
    problem = made_up("    assert x > 0\n", "    assert x < 10\n    return x\n")
    settled = settle_in_docker(problem, [[-1], [5], [10], [99]])
    assert shown(settled) == ["removed: broken precondition", "kept", "removed: error", "removed: error"]


@pytest.mark.parametrize("contract, good, bad", [
    ("    for item in x:\n        assert item > 0", [[1, 2]], [[1, -2]]),
    ("    def is_even(n):\n        return n % 2 == 0\n    assert all(is_even(item) for item in x)", [[2, 4]], [[2, 3]]),
], ids=["loop", "helper function"])
def test_contract_with_a_loop_or_helper_works_without_a_final_line_break(settle_in_docker, contract, good, bad):
    settled = settle_in_docker(made_up(contract, "    return len(x)\n"), [good, bad])
    assert shown(settled) == ["kept", "removed: broken precondition"]


# "text" > 0 and None > 0 are a TypeError in Python.
def test_contract_that_never_ends_or_has_another_error_is_to_check(references, settle_in_docker, monkeypatch):
    monkeypatch.setattr(references, "REFERENCE_LIMIT", LIMIT)
    problem = made_up("    while x == 'endless': pass\n    assert x > 0\n", "    return x\n")
    settled = settle_in_docker(problem, [["endless"], ["text"], [None], [5]])
    assert shown(settled) == ["to check: check failed"] * 3 + ["kept"]


def test_each_failure_gets_its_own_reason_and_later_inputs_still_run(references, settle_in_docker, monkeypatch):
    monkeypatch.setattr(references, "REFERENCE_LIMIT", LIMIT)
    solution = """
    if x == "error": return {}[x]
    while x == "endless": pass
    if x == "memory": raise MemoryError
    return x
"""
    settled = settle_in_docker(made_up("    assert x\n", solution), [["error"], ["endless"], ["memory"], ["fine"]])
    assert shown(settled) == ["removed: error", "removed: out of time", "removed: out of memory", "kept"]


# A set of texts can have another order in each container, and NaN is not even equal to itself.
def test_equal_sets_nan_and_infinity_are_not_changed(settle_in_docker):
    solution = "    return set('abcdefgh') if x == 'set' else float(x)\n"
    settled = settle_in_docker(made_up("    assert x\n", solution), [["set"], ["nan"], ["inf"], ["-inf"]])
    expected = [set("abcdefgh"), float("nan"), float("inf"), float("-inf")]
    assert [(one.status, one.value) for one in settled] == [("kept", encode(value)) for value in expected]


def test_real_large_and_unusual_results_are_to_check(settle_in_docker):
    solution = """
    if x == "long": return "x" * 10_000_001
    if x == "inside itself":
        items = []
        items.append(items)
        return items
    if x == "object": return object()
    return [1, (n for n in [2])]
"""
    inputs = [["long"], ["inside itself"], ["object"], ["generator in a list"]]
    settled = settle_in_docker(made_up("    assert x\n", solution), inputs)
    assert shown(settled) == ["to check: too large"] * 2 + ["to check: unusual"] * 2


def test_reference_that_changes_its_input_does_not_affect_the_other_runs(settle_in_docker):
    inputs = [[[3, 1]], [[]]]
    settled = settle_in_docker(made_up("    assert type(x) is list\n", "    x.append(9)\n    return x\n"), inputs)
    assert [(one.status, one.value) for one in settled] == [("kept", encode([3, 1, 9])), ("kept", encode([9]))]
    assert inputs == [[[3, 1]], [[]]]
