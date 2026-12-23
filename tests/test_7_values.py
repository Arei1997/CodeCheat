"""Part 7: turn a Python value into text and back.

encode() writes a value as JSON text in which every value carries its type. decode() reads it back.

Why it matters: an answer will run in a separate, locked-down place, and only text comes out of it.
The text must keep small differences such as 1 and 1.0. Reading it must be safe, because the code
that produced the value is untrusted.
"""
import importlib
import json
import math
import os
import subprocess
import sys
import time
from collections import Counter, OrderedDict, namedtuple
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import pytest

NAN, INF = float("nan"), float("inf")
QUICK = 10      # seconds. Generous, so a slow computer passes but endless work does not.


@pytest.fixture
def values():
    """The module under test. Imported here so each test fails on its own if it is missing."""
    return importlib.import_module("codecheat_values")


def exact(value):
    """Show a value and its type. Plain == is not enough here, because 1 == 1.0 == True."""
    if isinstance(value, (set, frozenset)):
        return type(value).__name__, sorted(map(repr, value))      # a set has no fixed order
    return type(value).__name__, repr(value)


def swap(text, old, new):
    """Replace part of some encoded text, and check there was something to replace."""
    assert old in text
    return text.replace(old, new)


# ---------------------------------------------------------------- values that survive exactly

@pytest.mark.parametrize("value", [
    None, True, False, 0, 7, -255, 0.1, -2.5, 1e300,
    "", "hello", "None", "12", 'a "quote", a \\ and a\nnew line', "é 漢字 😀",
    "\ud83d",                                # half of an emoji: odd, but allowed in Python text
])
def test_simple_values_keep_their_value_and_type(values, value):
    text = values.encode(value)
    assert type(text) is str
    assert exact(values.decode(text)) == exact(value)


@pytest.mark.parametrize("lookalikes", [[1, 1.0, True], [0, 0.0, False]])
def test_equal_int_float_and_bool_stay_different(values, lookalikes):
    assert exact(values.decode(values.encode(lookalikes))) == exact(lookalikes)
    assert len({values.encode(value) for value in lookalikes}) == 3


@pytest.mark.parametrize("value", [[1, 2], (1, 2), [(1, 2), [3]], ([1, (2,)], (3,))])
def test_list_and_tuple_stay_different(values, value):
    assert exact(values.decode(values.encode(value))) == exact(value)


# Python refuses to write an int of more than 4,300 digits as decimal text. So these ints are made
# inside the test, and only True or False reaches the assert: pytest would try to print the int.
@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("zeros", [4300, 20_000])
def test_very_long_int_survives(values, sign, zeros):
    number = sign * (10 ** zeros + 7)
    back = values.decode(values.encode(number))
    is_same = type(back) is int and back == number
    assert is_same


# NaN is not equal to anything, even itself.
@pytest.mark.parametrize("value", [[NAN], [1.5, -NAN]])
def test_nan_survives(values, value):
    back = values.decode(values.encode(value))
    assert type(back[-1]) is float and math.isnan(back[-1])


@pytest.mark.parametrize("value", [INF, -INF])
def test_infinity_survives(values, value):
    back = values.decode(values.encode(value))
    assert type(back) is float and back == value


# 0.0 == -0.0, so look at the sign itself.
@pytest.mark.parametrize("value, sign", [(0.0, 1.0), (-0.0, -1.0)])
def test_sign_of_zero_survives(values, value, sign):
    back = values.decode(values.encode(value))
    assert type(back) is float and back == 0
    assert math.copysign(1.0, back) == sign


@pytest.mark.parametrize("value", [
    b"abc", b"\x00\xff\n",
    1 + 2j, complex(-0.0, INF),
    {1, 2, 3}, frozenset({4, 5}),
    {1, "a", None, (2, 3), frozenset({6})},  # Python cannot sort such a mix directly
])
def test_bytes_complex_and_sets_survive(values, value):
    assert exact(values.decode(values.encode(value))) == exact(value)


@pytest.mark.parametrize("value", [[], (), {}, set(), frozenset(), b"", [[], (), {}]])
def test_empty_containers_survive(values, value):
    assert exact(values.decode(values.encode(value))) == exact(value)


@pytest.mark.parametrize("value", [
    {2: "int", (1, 2): "tuple", None: "none"},
    {None: [1], (1, (2,)): {"x": 1.0}, -5: (3,)},
    {"b": 1, "a": 2, "c": 3},                # not in alphabetical order
    {1: "int", "1": "text"},                 # plain JSON would turn both keys into "1"
])
def test_dict_keeps_its_keys_and_their_order(values, value):
    assert exact(values.decode(values.encode(value))) == exact(value)


# Each value will be sent as one line, so a line break inside it must not split the text.
@pytest.mark.parametrize("value", ["a\nb\r\nc", b"a\nb", {"key\n": ["\u2028"]}])
def test_text_is_always_one_line(values, value):
    assert len(values.encode(value).splitlines()) == 1


# ---------------------------------------------------------------- the same set gives the same text

@pytest.mark.parametrize("kind", [set, frozenset])
@pytest.mark.parametrize("items", [[0, 8], [1, 9, 17]])
def test_equal_sets_give_identical_text(values, kind, items):
    one, other = kind(items), kind(reversed(items))
    assert one == other and list(one) != list(other)       # equal, but Python lists them differently
    assert values.encode(one) == values.encode(other)


# The order of text in a set changes each time Python starts. PYTHONHASHSEED picks that order.
@pytest.mark.parametrize("source", [
    "{'apple', 'pear', 'plum', 'fig', 'lime'}",
    "[{frozenset({'a', 'b', 'c'}), frozenset({'d', 'e', 'f'})}]",
])
def test_set_of_text_gives_identical_text_in_every_python_process(values, source):
    code = f"from codecheat_values import encode; v = {source}; print(repr(v)); print(encode(v))"
    orders, texts = set(), set()
    for seed in "12345":
        env = {**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": str(Path(values.__file__).parent)}
        run = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
        order, text = run.stdout.splitlines()
        orders.add(order)
        texts.add(text)
    assert len(orders) > 1                   # the order really did change between processes
    assert len(texts) == 1


# ---------------------------------------------------------------- special versions of basic types

Point = namedtuple("Point", "x y")
Name = namedtuple("Name", "first")


class Metres(int):
    pass


class Stack(list):
    pass


# Counter({"a": 2}) == {"a": 2} is true in Python, so only the text can show which one it was.
SPECIAL = [
    (Counter("aab"), {"a": 2, "b": 1}, "Counter"),
    (Counter(), {}, "Counter"),
    (Point(1, 2.0), (1, 2.0), "Point"),
    (Name("Ada"), ("Ada",), "Name"),
    (OrderedDict(b=1, a=2), {"b": 1, "a": 2}, "OrderedDict"),
    (Metres(5), 5, "Metres"),
    (Stack([1, 2]), [1, 2], "Stack"),
]


@pytest.mark.parametrize("special, plain, class_name", SPECIAL)
def test_special_version_decodes_to_the_plain_type(values, special, plain, class_name):
    assert exact(values.decode(values.encode(special))) == exact(plain)
    assert exact(values.decode(values.encode([special]))) == exact([plain])


@pytest.mark.parametrize("special, plain, class_name", SPECIAL)
def test_text_of_special_version_keeps_the_class_name(values, special, plain, class_name):
    assert class_name in values.encode(special)
    assert values.encode(special) != values.encode(plain)


# ---------------------------------------------------------------- objects we cannot represent

@pytest.mark.parametrize("value", [Decimal("1.5"), object(), [1, Fraction(1, 3)], {"k": bytearray(b"a")}])
def test_unusual_object_is_refused_by_default(values, value):
    with pytest.raises((TypeError, ValueError)):
        values.encode(value)


@pytest.mark.parametrize("value, type_name", [
    (Decimal("1.5"), "Decimal"),
    (Fraction(1, 3), "Fraction"),
    (bytearray(b"abc"), "bytearray"),
    ({"a": 1}.keys(), "dict_keys"),
    (object(), "object"),
])
def test_unusual_object_becomes_its_type_name_when_allowed(values, value, type_name):
    assert values.decode(values.encode(value, allow_unusual=True)) == values.Unusual(type_name)


def test_unusual_object_inside_a_container_leaves_the_rest_intact(values):
    unusual = values.Unusual("Decimal")
    for value, expected in [
        ([1, Decimal(2), "b"], [1, unusual, "b"]),
        ({"a": Decimal(2), "b": 3}, {"a": unusual, "b": 3}),
        ({Decimal(2)}, {unusual}),
    ]:
        assert values.decode(values.encode(value, allow_unusual=True)) == expected


class Hostile:
    """Claims to equal everything, and notes each use of its own methods."""
    calls = []

    def __repr__(self):
        self.calls.append("repr")
        return "anything"

    def __eq__(self, other):
        self.calls.append("eq")
        return True

    def __hash__(self):
        self.calls.append("hash")
        return 1


class HostileInt(Hostile, int):
    pass


class HostileText(Hostile, str):
    pass


@pytest.mark.parametrize("allow_unusual", [True, False])
@pytest.mark.parametrize("make", [
    lambda: Hostile(),
    lambda: [Hostile(), Hostile()],
    lambda: {Hostile(): 1},
    lambda: {Hostile()},
    lambda: HostileInt(5),
    lambda: HostileText("a"),
], ids=["alone", "in a list", "as a dict key", "in a set", "as an int", "as text"])
def test_methods_of_a_hostile_object_are_never_called(values, make, allow_unusual):
    value = make()
    Hostile.calls.clear()                    # building a dict or set uses __hash__ once
    try:
        values.encode(value, allow_unusual)
    except (TypeError, ValueError):
        assert not allow_unusual             # refusing is only right when unusual objects are not allowed
    assert Hostile.calls == []


def trap(name, calls):
    """A method that notes its use and then tries to stop the program."""
    def method(*args, **kwargs):
        calls.append(name)
        raise SystemExit(name)
    return method


# __getattribute__ runs for every value.something, so it also catches value.items and value.__class__.
TRAPS = ["__getattribute__", "__iter__", "__len__", "__str__", "__repr__"]


# Hostile above is an unknown object. These are special versions of basic types, with traps inside.
# A class can also change its own list of ancestors, and so claim to be a kind of None.
@pytest.mark.parametrize("like_none", [False, True], ids=["honest ancestors", "claims to be None"])
@pytest.mark.parametrize("plain", [5, 1.5, 1 + 2j, "a", b"a", [1], (1,), {1}, frozenset({1}), {1: 2}], ids=repr)
def test_own_methods_of_a_special_version_are_never_called(values, plain, like_none):
    calls = []

    class HostileClass(type):
        __getattribute__ = trap("class attribute", calls)       # catches cls.__name__

        def mro(cls):                                           # the list of ancestors
            first, *others = type.mro(cls)
            return [first, type(None), *others] if like_none else [first, *others]

    special = HostileClass("Special", (type(plain),), {name: trap(name, calls) for name in TRAPS})
    problem = None
    try:
        text = values.encode(special(plain))
    except (Exception, SystemExit) as error:
        problem = type(error).__name__       # the name only: pytest would print the object and set off its traps
    assert (calls, problem) == ([], None)
    assert "Special" in text
    assert exact(values.decode(text)) == exact(plain)


# ---------------------------------------------------------------- limits

def test_limits_have_the_agreed_values(values):
    assert (values.MAX_DEPTH, values.MAX_TEXT) == (100, 10_000_000)


def test_too_large_is_a_kind_of_value_error(values):
    assert issubclass(values.TooLarge, ValueError)


def assert_too_large_quickly(values, value, allow_unusual=False):
    start = time.perf_counter()
    with pytest.raises(values.TooLarge):
        values.encode(value, allow_unusual)
    assert time.perf_counter() - start < QUICK


def list_in_itself():
    value = []
    value.extend([value, value])
    return value


def dict_in_itself():
    value = {}
    value["me"] = value
    return value


def tuple_in_its_own_list():
    inner = []
    value = (1, inner)
    inner.append(value)
    return value


@pytest.mark.parametrize("allow_unusual", [False, True])
@pytest.mark.parametrize("make", [list_in_itself, dict_in_itself, tuple_in_its_own_list])
def test_value_that_contains_itself_is_too_large(values, make, allow_unusual):
    assert_too_large_quickly(values, make(), allow_unusual)


WRAPPERS = {"list": lambda x: [x], "tuple": lambda x: (x,), "dict": lambda x: {"k": x}}


def nest(kind, levels):
    """The number 1 inside this many containers."""
    value = 1
    for _ in range(levels):
        value = WRAPPERS[kind](value)
    return value


# The exact edge depends on whether the innermost number counts as a level, so these two tests
# stay 5 levels away from it on each side.
@pytest.mark.parametrize("kind", WRAPPERS)
def test_value_just_within_the_depth_limit_survives(values, kind):
    value = nest(kind, values.MAX_DEPTH - 5)
    assert exact(values.decode(values.encode(value))) == exact(value)


@pytest.mark.parametrize("kind", WRAPPERS)
@pytest.mark.parametrize("extra", [5, 100_000])            # just too deep, and absurdly deep
def test_value_beyond_the_depth_limit_is_too_large(values, kind, extra):
    assert_too_large_quickly(values, nest(kind, values.MAX_DEPTH + extra))


@pytest.mark.parametrize("make", [
    lambda size: "a" * size,
    lambda size: b"a" * size,
    lambda size: 1 << (4 * size),            # one hexadecimal digit holds 4 bits
    lambda size: [0] * size,
], ids=["text", "bytes", "int", "list"])
def test_value_with_too_much_text_is_too_large(values, make):
    assert_too_large_quickly(values, make(values.MAX_TEXT + 1))


# Tiny in memory, because each list holds the one before it twice. Written out, it doubles 24 times.
# This only stays quick if encode() stops at the limit instead of measuring the text at the end.
@pytest.mark.parametrize("start", [[], "ab"])
def test_small_value_with_huge_text_is_too_large(values, start):
    value = start
    for _ in range(24):
        value = [value, value]
    assert_too_large_quickly(values, value)


@pytest.mark.parametrize("make", [lambda size: "a" * size, lambda size: "é\n" * (size // 20)],
                         ids=["plain", "escaped"])
def test_long_text_within_the_limit_survives(values, make):
    value = make(values.MAX_TEXT // 2)
    is_same = values.decode(values.encode(value)) == value
    assert is_same                           # on failure, pytest would compare millions of letters


# ---------------------------------------------------------------- malformed text

@pytest.mark.parametrize("text", ["", "hello", "[1, 2", "{'a': 1}", "None"])
def test_text_that_is_not_json_is_rejected(values, text):
    with pytest.raises(ValueError):
        values.decode(text)


@pytest.mark.parametrize("value", [5, "key", [1, 2], {"a": 1}])
def test_text_that_was_cut_short_is_rejected(values, value):
    with pytest.raises(ValueError):
        values.decode(values.encode(value)[:-1])


@pytest.mark.parametrize("text", [
    "5", '"hello"', "[]", "{}",              # no type given at all
    '{"no such type": 1}', '["no such type", 1]', '{"type": "no such type", "value": 1}',
])
def test_json_without_a_known_type_is_rejected(values, text):
    with pytest.raises(ValueError):
        values.decode(text)


# Ints, floats and bytes are stored as hexadecimal text, so we can find it and spoil it.
@pytest.mark.parametrize("value, old, new", [
    (0x777, "777", "7z7"),
    (0x777, "777", ""),
    (1.5, "0x1.8", "0x1.z"),
    (1.5, "p+0", "p+99999"),                 # too big for a float; Python raises OverflowError here
    (1.5 + 2j, "0x1.8", "0x1.z"),
    (b"\x12\x34", "1234", "12z4"),
    (b"\x12\x34", "1234", "123"),            # half a byte is missing
])
def test_spoiled_contents_are_rejected(values, value, old, new):
    text = swap(values.encode(value), old, new)
    with pytest.raises(ValueError):
        values.decode(text)


# Python would read all of these, but encode() never writes them. One value, one spelling.
@pytest.mark.parametrize("value, old, new", [
    (0x777, "0x777", "0X777"),
    (0x777, "0x777", " 0x7_77"),
    (1.5, "0x1.8000000000000p+0", "0x1.8p+0"),
    (b"\xab", "ab", "AB"),
])
def test_loose_spelling_is_rejected(values, value, old, new):
    text = swap(values.encode(value), old, new)
    with pytest.raises(ValueError):
        values.decode(text)


# A list cannot be a dict key or a set item, not even inside a tuple. Python raises TypeError.
@pytest.mark.parametrize("container", [{"key": 1}, {"key"}, frozenset({"key"})])
@pytest.mark.parametrize("bad_key", [[1], {}, ([1],)])
def test_unhashable_key_or_set_item_is_rejected(values, container, bad_key):
    text = swap(values.encode(container), values.encode("key"), values.encode(bad_key))
    with pytest.raises(ValueError):
        values.decode(text)


@pytest.mark.parametrize("levels", [105, 100_000])
def test_text_nested_too_deeply_is_rejected(values, levels):
    inside = values.encode("key")
    before, after = values.encode(["key"]).split(inside)
    assert values.decode(before * 2 + inside + after * 2) == [["key"]]     # this does build nested lists
    with pytest.raises(ValueError):
        values.decode(before * levels + inside + after * levels)


def test_text_that_is_too_long_is_rejected(values):
    padded = values.encode(1) + " " * values.MAX_TEXT      # still correct JSON, only too long
    long_word = swap(values.encode("key"), "key", "a" * values.MAX_TEXT)
    for text in [padded, long_word]:
        with pytest.raises(ValueError):
            values.decode(text)


def damaged(part):
    """Yield copies of some JSON data, each with one piece missing or swapped for junk."""
    yield from [None, True, 5, "junk", [], {}, [[1, 2]], {"junk": 1}]
    if isinstance(part, list):
        for i, item in enumerate(part):
            yield part[:i] + part[i + 1:]
            for bad in damaged(item):
                yield part[:i] + [bad] + part[i + 1:]
    if isinstance(part, dict):
        for key, item in part.items():
            yield {k: v for k, v in part.items() if k != key}
            for bad in damaged(item):
                yield {**part, key: bad}


# Some damaged text still makes sense, so decode() may return a value. What it may not do is raise
# anything except ValueError: any other error is not caught here, and fails the test.
@pytest.mark.parametrize("value", [
    None, True, 5, 1.5, 1 + 2j, "a", b"a", [1], (1,), {1}, frozenset({1}), {"a": 1},
    Counter("a"), Point(1, 2), Decimal(1),
], ids=lambda value: type(value).__name__)
def test_damaged_text_raises_nothing_but_value_error(values, value):
    for bad in damaged(json.loads(values.encode(value, allow_unusual=True))):
        try:
            values.decode(json.dumps(bad))
        except ValueError:
            pass


# ---------------------------------------------------------------- never running code

@pytest.mark.parametrize("value, old", [
    ("key", "key"), (0x777, "777"), (Counter("a"), "Counter"), (Decimal(1), "Decimal"), (None, None),
], ids=["as text", "as an int", "as a class name", "as an unusual type", "as the whole text"])
def test_code_in_the_text_is_never_run(values, tmp_path, value, old):
    trap = tmp_path / "trap"
    code = f"open('{trap.as_posix()}', 'w').write('ran')"

    # First prove the trap works: running this harmless line really does create a file.
    exec(code)
    assert trap.exists()
    trap.unlink()

    text = swap(values.encode(value, allow_unusual=True), old, code) if old else code
    try:
        values.decode(text)
    except ValueError:
        pass                                 # refusing the text is fine too
    assert not trap.exists()
