"""Turn a Python value into one line of text, and back, without running any code from the value.

encode(value) writes JSON in which every value is a list: [type, contents].

    1       ["int","0x1"]
    1.0     ["float","0x1.0000000000000p+0"]
    (1,)    ["tuple",[["int","0x1"]]]
    {1: 2}  ["dict",[[["int","0x1"],["int","0x2"]]]]

A special version of a basic type, such as Counter, also has its class name: ["dict",[],"Counter"].
decode(text) reads it back as the plain basic type.

Both sides are careful, because the value and the text may come from code we do not trust:
- encode() never calls the value's own methods. It uses the basic type's version instead, such as
  dict.items(value), because value.items() could be anything.
- decode() only builds basic types and Unusual, and raises ValueError for any other text.

Known limits:
- An OrderedDict changed by move_to_end() is written in the order its keys were first added. Reading
  its new order would run the keys' own __hash__ and __eq__.
- A special version of a list, set or dict can be made to work as a dict key or set item. It is
  written, but decode() refuses it, because the plain type cannot be used there.
- Two halves of a split emoji that are side by side are joined when read back.
"""
import json
from dataclasses import dataclass
from types import NoneType

MAX_DEPTH = 100         # how many containers a value may be inside
MAX_TEXT = 10_000_000   # characters

# Each simple type, and the type its contents have in the JSON text.
# Ints are hexadecimal text because Python limits the length of decimal text. For floats it is exact.
# bool must come before int, because Python counts True and False as ints too.
SIMPLE_TYPES = {NoneType: NoneType, bool: bool, int: str, float: str, complex: list, str: str, bytes: str}
CONTAINER_TYPES = [list, tuple, set, frozenset, dict]
BASIC_TYPES = [*SIMPLE_TYPES, *CONTAINER_TYPES]
TYPE_FOR_NAME = {basic.__name__: basic for basic in BASIC_TYPES}


@dataclass(frozen=True)
class Unusual:
    """Stands in for an object that is not a basic type."""
    type_name: str


class TooLarge(ValueError):
    """The value is nested too deeply, or its text would be too long."""


# ---------------------------------------------------------------- value to text

def encode(value, allow_unusual: bool = False) -> str:
    """Return the value as one line of text.

    Any other type of object raises TypeError, or is written as Unusual if that is allowed.
    """
    return Encoder(allow_unusual).write(value, depth=0)


def find_basic_type(cls: type) -> type | None:
    """Return the basic type that a class is, or is a special version of."""
    # None and bool cannot have special versions, but a class can pretend to be one by changing its
    # list of ancestors. Those values are stored as they are, so only the real types may match.
    if cls is NoneType or cls is bool:
        return cls
    for basic in BASIC_TYPES:
        if basic not in (NoneType, bool) and issubclass(cls, basic):
            return basic
    return None


def class_name(cls: type) -> str:
    """Return the real name of a class. A class can replace cls.__name__ with its own code."""
    name = type.__dict__["__name__"].__get__(cls)
    return str.__str__(name)    # the name itself can be a special version of str


def check_length(length: int) -> None:
    if length > MAX_TEXT:
        raise TooLarge(f"the text would be longer than {MAX_TEXT} characters")


def simple_contents(value, basic: type):
    """Return what to store for a value that is not a container."""
    # Check the length first where it can be huge, so that no huge text is made only to be refused.
    if basic is int:
        check_length(int.bit_length(value) // 4)    # one hexadecimal digit holds 4 bits
        return hex(int.__index__(value))
    if basic is float:
        return float.hex(value)
    if basic is complex:
        # Like value.real and value.imag, but a special version cannot replace these.
        return [part.__get__(value).hex() for part in (complex.real, complex.imag)]
    if basic is str:
        check_length(str.__len__(value))
        return str.__str__(value)
    if basic is bytes:
        check_length(bytes.__len__(value))
        return bytes.hex(value)
    return value    # None, True or False


class Encoder:
    """Writes one value, counting characters on the way so that it can stop at the limit."""

    def __init__(self, allow_unusual: bool):
        self.allow_unusual = allow_unusual
        self.length = 0

    def count(self, characters: int) -> None:
        self.length += characters
        check_length(self.length)

    def write(self, value, depth: int) -> str:
        # This also stops a value that contains itself.
        if depth > MAX_DEPTH:
            raise TooLarge(f"the value is nested more than {MAX_DEPTH} levels deep")

        cls = type(value)       # not value.__class__, which can lie
        basic = find_basic_type(cls)
        if basic is None:
            return self.write_unusual(cls)

        if basic in CONTAINER_TYPES:
            contents = self.write_items(value, basic, depth + 1)
        else:
            contents = self.write_json(simple_contents(value, basic))
        self.count(len(f'["{basic.__name__}",]'))
        if cls is basic:
            return f'["{basic.__name__}",{contents}]'
        self.count(len(","))
        return f'["{basic.__name__}",{contents},{self.write_json(class_name(cls))}]'

    def write_unusual(self, cls: type) -> str:
        name = class_name(cls)
        if not self.allow_unusual:
            raise TypeError(f"cannot encode an object of type {name[:100]!r}")
        self.count(len('["Unusual",]'))
        return f'["Unusual",{self.write_json(name)}]'

    def write_json(self, contents) -> str:
        """Write simple contents or a name. JSON escapes line breaks, so the text stays on one line."""
        if type(contents) is str:
            check_length(len(contents))
        text = json.dumps(contents)
        self.count(len(text))
        return text

    def write_items(self, container, basic: type, depth: int) -> str:
        self.count(len("["))
        texts = []
        # Each item also counts the character after it: a comma, or the closing bracket.
        if basic is dict:
            # Pairs, because a JSON object can only have text as its keys.
            for key, item in dict.items(container):
                self.count(len("[,],"))
                texts.append(f"[{self.write(key, depth)},{self.write(item, depth)}]")
        else:
            for item in basic.__iter__(container):
                self.count(len(","))
                texts.append(self.write(item, depth))
        if not texts:
            self.count(len("]"))
        if basic in (set, frozenset):
            texts.sort()    # equal sets can list their items in a different order
        return f"[{','.join(texts)}]"


# ---------------------------------------------------------------- text to value

def decode(text: str) -> object:
    """Return the value that the text describes. Raise ValueError if the text is not valid."""
    if len(text) > MAX_TEXT:
        raise ValueError(f"the text is longer than {MAX_TEXT} characters")
    try:
        data = json.loads(text)
    except RecursionError:
        raise ValueError("the text is nested too deeply") from None
    return read(data, depth=0)


def read(data, depth: int) -> object:
    """Turn the JSON data for one value, [type, contents] or [type, contents, class name], into the value."""
    if depth > MAX_DEPTH:
        raise ValueError(f"the text is nested more than {MAX_DEPTH} levels deep")
    if type(data) is not list or len(data) not in (2, 3):
        raise ValueError("a value must be a list of a type, its contents and perhaps a class name")
    type_name, contents, *class_names = data
    if any(type(name) is not str for name in [type_name, *class_names]):
        raise ValueError("a type or class name must be text")

    if type_name == "Unusual" and type(contents) is str:
        return Unusual(contents)
    basic = TYPE_FOR_NAME.get(type_name)
    if basic in CONTAINER_TYPES and type(contents) is list:
        return read_items(contents, basic, depth + 1)
    if basic in SIMPLE_TYPES and type(contents) is SIMPLE_TYPES[basic]:
        return read_simple(contents, basic)
    raise ValueError("unknown type, or the wrong kind of contents for it")


def read_simple(contents, basic: type):
    if basic is int:
        number = int(contents, 16)
        check_same(hex(number), contents)
        return number
    if basic is float:
        return read_float(contents)
    if basic is complex:
        if len(contents) != 2:
            raise ValueError("a complex number must have two parts")
        return complex(read_float(contents[0]), read_float(contents[1]))
    if basic is bytes:
        raw = bytes.fromhex(contents)
        check_same(raw.hex(), contents)
        return raw
    return contents    # None, True, False or text


def read_float(contents) -> float:
    if type(contents) is not str:
        raise ValueError("a float must be stored as text")
    try:
        number = float.fromhex(contents)
    except OverflowError:
        raise ValueError("the number is too big for a float") from None
    check_same(number.hex(), contents)
    return number


def check_same(expected: str, contents: str) -> None:
    """Python also reads looser spellings, such as " 0X_1 ". Accept only what encode() writes."""
    if contents != expected:
        raise ValueError("a number or bytes is not written in the expected way")


def read_items(contents: list, basic: type, depth: int):
    if basic is dict:
        items = [read_pair(pair, depth) for pair in contents]
    else:
        items = [read(item, depth) for item in contents]
    # Equal keys or set items are merged, as Python does, and the last value of a dict key wins.
    # Honest text can have them, because values that were different can become equal when read back:
    # two Decimals both become Unusual("Decimal"), and a special int with its own == becomes a plain int.
    try:
        return basic(items)
    except TypeError:
        raise ValueError("a dict key or set item cannot be a list, dict or set") from None


def read_pair(pair, depth: int) -> tuple:
    if type(pair) is not list or len(pair) != 2:
        raise ValueError("a dict entry must be a key and a value")
    return read(pair[0], depth), read(pair[1], depth)
