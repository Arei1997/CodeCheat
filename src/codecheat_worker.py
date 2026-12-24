"""The part that runs inside the container: load one answer, call its function, and report each result.

codecheat_sandbox.py sends this file into the container and starts main() there. Do not run it on
your own computer: it runs untrusted code. That is why nothing happens when this file is started.

Each request and each reply is one line of text, and every request gets exactly one reply:

    request 0           (already read: the start-up command used it to load this file)
    request 1           the answer's code and the name of its function, as JSON
    request 2, 3, ...   the arguments of one call, written by encode()

A reply is a JSON object: {"number": 2, "outcome": "returned", "value": "...", "error": null, "missing_name": null}
The outcome can also be "error", "out of memory" or "too large". The last two have no other details.
"""
import json
import os
import sys
import types

from codecheat_values import TooLarge, class_name, decode, encode

MAX_NAME = 200      # characters. A class name can be millions of letters long.


class FunctionMissing(Exception):
    """The answer has no function with the expected name."""


def main() -> None:
    requests, replies = take_over_channel()
    worker_id = os.getpid()

    def send(number: int, result: dict) -> None:
        # If the answer used os.fork(), a copy of this whole program also gets here. Only the original may reply.
        if os.getpid() != worker_id:
            os._exit(0)
        replies.write(json.dumps({"number": number, **result}).encode() + b"\n")
        replies.flush()

    send(0, attempt(lambda: None))      # ready

    code, entry_point = json.loads(requests.readline())
    # The answer gets a module of its own, so it cannot use our imports by accident.
    answer = types.ModuleType("answer")
    sys.modules["answer"] = answer      # some libraries look up the module of a class or function here
    send(1, attempt(load, answer, code, entry_point))

    function = vars(answer).get(entry_point)
    for number, line in enumerate(requests, start=2):
        send(number, attempt(call, function, line))


def take_over_channel() -> tuple:
    """Keep stdin and stdout for ourselves, and give the answer an empty input and an output that goes nowhere.

    This replaces the numbered files 0, 1 and 2 of the process, and not only sys.stdin and sys.stdout.
    So it also covers os.write(1, ...) and programs that the answer starts.
    """
    requests, replies = open(os.dup(0), "rb"), open(os.dup(1), "wb")
    nowhere = os.open(os.devnull, os.O_RDWR)
    for standard in (0, 1, 2):
        os.dup2(nowhere, standard)
    return requests, replies


def load(answer: types.ModuleType, code: str, entry_point: str) -> None:
    exec(compile(code, "answer.py", "exec", dont_inherit=True), vars(answer))
    if not callable(vars(answer).get(entry_point)):
        raise FunctionMissing


def call(function, line: bytes):
    # The arguments are read again for every call, so changing them does not affect the next call.
    return function(*decode(line.decode()))


def attempt(action, *args) -> dict:
    """Do something that runs the answer's code, and describe how it ended."""
    try:
        result = action(*args)
        # Only this step can be "too large". If the answer itself raises TooLarge, that is an ordinary error.
        try:
            value = encode(result, allow_unusual=True)
        except TooLarge:
            return report("too large")
    except MemoryError:
        return report("out of memory")
    except BaseException as error:      # also SystemExit and KeyboardInterrupt
        # This must not run any code from the error, because its class may come from the answer.
        return report("error", error=class_name(type(error))[:MAX_NAME], missing_name=missing_name(error))
    return report("returned", value=value)


def report(outcome: str, value: str | None = None, error: str | None = None, missing_name: str | None = None) -> dict:
    return {"outcome": outcome, "value": value, "error": error, "missing_name": missing_name}


def missing_name(error: BaseException) -> str | None:
    """Return the library that could not be imported, or the name that is not defined."""
    for basic in (ModuleNotFoundError, NameError):
        if issubclass(type(error), basic):
            # Like error.name, but a special version of the error cannot replace this.
            name = basic.name.__get__(error)
            return name[:MAX_NAME] if type(name) is str else None
    return None
