"""Part 2: give MBPP+ inputs back their real Python types.

JSON has no tuples or complex numbers, so MBPP+ saves (1, 2) as [1, 2] and 1+2j as "(1+2j)".
Some problems need the original type: a tuple can be a dict key, for example, and a list
cannot. restore_mbpp_types() converts the inputs back, using a fixed rule per task number,
and parse_problems() applies it to every MBPP task.

Why it matters: with the wrong types, a correct solution can crash or give a different
answer, and we would wrongly mark it as a failure.
"""
import copy
import gzip
import importlib
import json

import pytest


@pytest.fixture
def codecheat():
    """The module under test. Imported here so each test fails on its own if it is missing."""
    return importlib.import_module("codecheat_data")


def assert_same(got, want):
    """Equal in value AND type at every level: plain == says 1 == 1.0 == True."""
    assert repr(got) == repr(want)


def parse_one(codecheat, task_id, base_input, plus_input):
    """Send one record through parse_problems and return the Problem."""
    tests_key = "assertion" if task_id.startswith("Mbpp/") else "test"
    record = {"task_id": task_id, "prompt": "", "entry_point": "f", "canonical_solution": "", tests_key: "",
              "contract": "", "atol": 0, "base_input": base_input, "plus_input": plus_input}
    [problem] = codecheat.parse_problems(gzip.compress(json.dumps(record).encode() + b"\n"))
    return problem


# rule: (task numbers, [(arguments as stored in JSON, arguments after restoring), ...])
# Each example is the argument list of one call, so [[1, 2], 3] means f([1, 2], 3).
# Some examples hold deeper lists that the rule must leave alone.
TYPE_RULES = {
    "each argument becomes a tuple": (
        [2, 116, 132, 222, 261, 273, 394, 421, 424, 429, 470, 560, 579, 596, 616, 630, 726, 740, 744, 809],
        [([[1, 2], [3, [4, 5]]], [(1, 2), (3, [4, 5])]),
         ([["a"], [], [True, 1.0]], [("a",), (), (True, 1.0)])]),
    "each argument becomes a list of tuples": (
        [63, 64, 70, 94, 120, 237, 272, 299, 409, 473, 614, 780],
        [([[[1, 2], [3, 4]], [[5, [6]]]], [[(1, 2), (3, 4)], [(5, [6])]]),
         ([[], [["x", None], []]], [[], [("x", None), ()]])]),
    "first argument becomes a list of tuples": (
        [75, 413, 753],
        [([[[1, 2], [3, 4]], [[5, 6]]], [[(1, 2), (3, 4)], [[5, 6]]]),
         ([[["a", [1]]], 2], [[("a", [1])], 2])]),
    "second argument becomes a tuple": (
        [106, 750],
        [([[1, 2], [3, 4]], [[1, 2], (3, 4)]),
         ([[[1]], [[2], 3]], [[[1]], ([2], 3)])]),
    "a float and a complex number": (
        [124],
        [(["0", "1j"], [0.0, 1j]),
         (["1e-100", "(-3+4j)"], [1e-100, -3 + 4j])]),
    "first argument becomes a tuple": (
        [250, 405, 446, 720, 763, 808],
        [([[1, 2], [3]], [(1, 2), [3]]),
         ([[[1], "a"], 4], [([1], "a"), 4])]),
    "each argument becomes a tuple of tuples": (
        [259, 445],
        [([[[1, 3], [4, 5]], [[6, 7]]], [((1, 3), (4, 5)), ((6, 7),)]),
         ([[[1, [2]]], []], [((1, [2]),), ()])]),
    "tuple of tuples, mixed with plain items": (
        [278],
        [([[1, 5, [4, 6], 10]], [(1, 5, (4, 6), 10)]),
         ([[[1, [2, 3]], "x"]], [((1, [2, 3]), "x")])]),
    "dict values in the first argument become tuples": (
        [722],
        [([{"Ann": [6.2, 70], "Bo": [[1], 2]}, 6.0, 70], [{"Ann": (6.2, 70), "Bo": ([1], 2)}, 6.0, 70]),
         ([{"Cy": []}, [1], {"k": [2]}], [{"Cy": ()}, [1], {"k": [2]}])]),
    "a complex number": (
        [252],
        [([1], [1 + 0j]),
         (["(1+2j)"], [1 + 2j])]),
    "every nested list becomes a tuple": (
        [580, 615, 791],
        [([[5, [6, [7]]], [8]], [(5, (6, (7,))), (8,)]),
         ([3, [[], [["a"]]]], [3, ((), (("a",),))])]),
}

# One test per task number, so a missing or misplaced number is easy to spot.
ONE_CASE_PER_TASK = [
    pytest.param(number, examples, id=f"Mbpp/{number}: {rule}")
    for rule, (numbers, examples) in TYPE_RULES.items()
    for number in numbers
]


@pytest.mark.parametrize("number, examples", ONE_CASE_PER_TASK)
def test_type_rule_restores_exact_types(codecheat, number, examples):
    stored = [before for before, after in examples]
    want = [after for before, after in examples]
    assert_same(codecheat.restore_mbpp_types(f"Mbpp/{number}", stored), want)


@pytest.mark.parametrize("stored, want", [
    (1, 1 + 0j), (4, 4 + 0j), ("(1+2j)", 1 + 2j), ("5j", 5j), ("(-4-2j)", -4 - 2j),
])
def test_task_252_accepts_ints_and_complex_strings(codecheat, stored, want):
    assert_same(codecheat.restore_mbpp_types("Mbpp/252", [[stored]]), [[want]])


@pytest.mark.parametrize("stored, want", [
    (["-3", "4j"], [-3.0, 4j]),
    (["2.5", "(1-1j)"], [2.5, 1 - 1j]),
])
def test_task_124_turns_strings_into_float_and_complex(codecheat, stored, want):
    assert_same(codecheat.restore_mbpp_types("Mbpp/124", [stored]), [want])


@pytest.mark.parametrize("number, depth", [(580, 5), (615, 12), (791, 40)])
def test_every_level_of_deep_nesting_becomes_a_tuple(codecheat, number, depth):
    stored, want = [1], (1,)
    for level in range(depth):
        stored, want = [level, stored], (level, want)
    # The argument list around the argument stays a list.
    assert_same(codecheat.restore_mbpp_types(f"Mbpp/{number}", [[stored]]), [[want]])


# HumanEval/2, /63 and /124 share a number with an MBPP rule, but the rules are only for MBPP.
@pytest.mark.parametrize("task_id", ["Mbpp/3", "Mbpp/793", "HumanEval/2", "HumanEval/63", "HumanEval/124"])
def test_task_without_a_rule_is_unchanged(codecheat, task_id):
    inputs = [[[[1, 2], [3, 4]], ["5", "1j"]], [["1", "2j"], {"a": [1]}]]
    want = copy.deepcopy(inputs)
    assert_same(codecheat.restore_mbpp_types(task_id, inputs), want)
    problem = parse_one(codecheat, task_id, base_input=want, plus_input=want[:1])
    assert_same(problem.base_input, want)
    assert_same(problem.plus_input, want[:1])


# tuple("abc") would give ("a", "b", "c"), so strings and dicts need to be left alone.
@pytest.mark.parametrize("number, stored, want", [
    (2, ["abc", [1]], ["abc", (1,)]),
    (616, [{"a": [1]}, ["b"]], [{"a": [1]}, ("b",)]),
    (63, [["ab", [1, 2]], "cd"], [["ab", (1, 2)], "cd"]),
    (250, ["abc", 1], ["abc", 1]),
    (106, [[1], "abc"], [[1], "abc"]),
    (580, [["ab", {"a": [1]}]], [("ab", {"a": [1]})]),
])
def test_strings_and_dicts_are_not_turned_into_tuples(codecheat, number, stored, want):
    assert_same(codecheat.restore_mbpp_types(f"Mbpp/{number}", [stored]), [want])


@pytest.mark.parametrize("rule", TYPE_RULES)
def test_restoring_types_does_not_change_the_original(codecheat, rule):
    numbers, examples = TYPE_RULES[rule]
    stored = copy.deepcopy([before for before, after in examples])
    untouched = copy.deepcopy(stored)
    codecheat.restore_mbpp_types(f"Mbpp/{numbers[0]}", stored)
    assert_same(stored, untouched)


# ---------------------------------------------------------------- through parse_problems

@pytest.mark.parametrize("task_id, base, plus, want_base, want_plus", [
    ("Mbpp/2", [[[1, 2], [3]]], [[[4], []], [[5], [6]]], [[(1, 2), (3,)]], [[(4,), ()], [(5,), (6,)]]),
    ("Mbpp/252", [[1]], [["(1+2j)"], ["5j"]], [[1 + 0j]], [[1 + 2j], [5j]]),
])
def test_parse_problems_restores_base_and_plus_inputs(codecheat, task_id, base, plus, want_base, want_plus):
    problem = parse_one(codecheat, task_id, base, plus)
    assert_same(problem.base_input, want_base)
    assert_same(problem.plus_input, want_plus)


@pytest.mark.parametrize("task_id, base, want_base", [
    ("Mbpp/2", [[[1]]], [[(1,)]]),
    ("Mbpp/252", [[1]], [[1 + 0j]]),
])
def test_task_with_a_rule_can_have_no_plus_inputs(codecheat, task_id, base, want_base):
    problem = parse_one(codecheat, task_id, base, plus_input={})
    assert_same(problem.base_input, want_base)
    assert problem.plus_input == []
    assert problem.has_hidden_tests is False


@pytest.mark.parametrize("task_id, stored, want", [
    ("HumanEval/1", {"1": "a", "2.5": "b"}, {"1": "a", "2.5": "b"}),
    ("Mbpp/722", {"10": [1, 2]}, {"10": (1, 2)}),
])
def test_numeric_looking_dict_keys_stay_strings(codecheat, task_id, stored, want):
    problem = parse_one(codecheat, task_id, base_input=[[stored]], plus_input=[[stored]])
    assert_same(problem.base_input, [[want]])
