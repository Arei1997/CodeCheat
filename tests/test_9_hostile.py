"""Part 9: answers that use too much memory, send back junk, or start many processes, and Docker failing midway.

run_answer() must record what such an answer did, and still run the inputs that are left. When Docker
fails, it must raise SandboxError instead, because that says nothing about the answer.

Why it matters: "out of memory" and "too large" are not the same as a wrong answer, and our own bad
luck must never be counted against one.

The snippets below are only text. No test runs them on this computer: they are only given to
run_answer(), which runs them in a container. As in part 8, tests that need Docker are skipped if it
is not ready, or fail if the environment variable CODECHEAT_REQUIRE_DOCKER is 1.
"""
import json
import os
import subprocess
import threading
import tracemalloc
from types import SimpleNamespace

import pytest

from codecheat_values import MAX_TEXT, Unusual, decode, encode
# The first line has fixtures: pytest finds them by name, so they must be imported here.
from test_8_sandbox import containers, docker, run, sandbox  # noqa: F401
from test_8_sandbox import container_names, outcomes, shown

SMALL = "64m"           # a memory limit that is reached quickly
ROOM = 20.0             # seconds. A generous time limit, so that a slow computer does not change the outcome.
HOST_MEMORY = 100_000_000       # bytes. The longest honest reply needs about 33 million here.


def records(result):
    """Everything about each call except its time."""
    return [(call.outcome, call.value, call.error, call.missing_name) for call in result.calls]


OUT_OF_MEMORY = ("out of memory", None, None, None)
TOO_LARGE = ("too large", None, None, None)


def returned(value):
    return "returned", encode(value), None, None


# ---------------------------------------------------------------- too much memory

# The count shows whether the container was kept (it goes on) or replaced (it starts again at 1).
MEMORY = """
count = 0
blocks = []
def f(action):
    global count
    count += 1
    while action == "bit by bit": blocks.append(bytearray(1_000_000))
    if action == "all at once": return len(b"x" * 200_000_000)
    if action == "absurd list": return len([0] * 10**17)
    if action == "absurd text": return len("a" * 10**18)
    return count
"""


# Linux stops the process here, so the answer cannot report anything itself.
def test_going_over_the_memory_limit_is_out_of_memory_and_later_inputs_still_run(run):
    result = run(MEMORY, [["count"], ["bit by bit"], ["count"], ["all at once"], ["count"]], [ROOM] * 5, memory=SMALL)
    assert records(result) == [returned(1), OUT_OF_MEMORY, returned(1), OUT_OF_MEMORY, returned(1)]


# Python refuses these at once with a MemoryError, so nothing is broken and the container can stay.
def test_memory_error_is_out_of_memory_and_the_container_is_kept(run):
    result = run(MEMORY, [["count"], ["absurd list"], ["absurd text"], ["count"]], [ROOM] * 4)
    assert records(result) == [returned(1), OUT_OF_MEMORY, OUT_OF_MEMORY, returned(4)]


@pytest.mark.parametrize("line", [
    "blocks = []\nwhile True: blocks.append(bytearray(1_000_000))",
    "table = [0] * 10**17",
], ids=["over the limit", "MemoryError"])
def test_running_out_of_memory_while_loading_is_load_failed(run, line):
    result = run("def f(x): return x\n" + line, [[1], [2]], memory=SMALL)
    assert (result.status, result.error, result.missing_name, result.calls) == ("load failed", "out of memory", None, [])


# ---------------------------------------------------------------- results we cannot record as they are

LARGE = f"""
import codecheat_values
count = 0
class TooLarge(Exception):
    pass
def f(action):
    global count
    count += 1
    if action == "long text": return "a" * {MAX_TEXT + 1}
    if action == "list in itself":
        value = []
        value.append(value)
        return value
    if action == "dict in itself":
        value = {{}}
        value["me"] = value
        return value
    if action == "own error": raise TooLarge
    if action == "our error": raise codecheat_values.TooLarge
    return count
"""


def test_result_that_is_too_large_or_contains_itself_is_too_large(run):
    result = run(LARGE, [["long text"], ["list in itself"], ["dict in itself"], ["count"]], [ROOM] * 4)
    assert records(result) == [TOO_LARGE, TOO_LARGE, TOO_LARGE, returned(4)]


# "too large" is only about a result. Here there is no result: the answer raised an error.
def test_error_that_is_called_too_large_is_an_ordinary_error(run):
    result = run(LARGE, [["own error"], ["our error"], ["count"]])
    assert shown(result) == [("error", "TooLarge"), ("error", "TooLarge"), ("returned", 3)]


# If such an object were compared with the right answer, it would always win.
def test_object_that_claims_to_equal_everything_is_unusual(run):
    code = """
class SaysYes:
    def __eq__(self, other): return True
class SaysItIsAnInt:
    __class__ = int
    def __eq__(self, other): return True
def f(action):
    return SaysYes() if action == "alone" else [1, SaysItIsAnInt()]
"""
    result = run(code, [["alone"], ["in a list"]])
    assert shown(result) == [("returned", Unusual("SaysYes")), ("returned", [1, Unusual("SaysItIsAnInt")])]


# ---------------------------------------------------------------- junk instead of a reply

# Code in the container can find the open file that our replies go through, and write to it.
JUNK = """
import os
def send(junk):
    for number in os.listdir("/proc/self/fd"):
        if int(number) > 2:         # 0, 1 and 2 go nowhere
            try: os.write(int(number), junk)
            except OSError: pass    # a file that is only for reading
def f(junk, flood=b""):
    send(junk)
    while flood: send(flood)        # never ends
    return "honest"
"""


def test_junk_in_place_of_a_reply_is_an_error_and_later_inputs_still_run(run):
    result = run(JUNK, [[b"hello\n"], [b"\xff\x00{[\n"], [b"no line end"], [b""]])
    assert outcomes(result) == ["error", "error", "error", "returned"]
    assert decode(result.calls[3].value) == "honest"


def peak_memory(function, *args, **options):
    """Call the function. Return its result and the most memory that Python used on this computer meanwhile."""
    tracemalloc.start()
    try:
        result = function(*args, **options)
        return result, tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


# Neither flood has a line end. The second is the start of a list of empty lists, which is far more
# expensive to read than plain letters.
@pytest.mark.parametrize("start, piece", [(b"x", b"x"), (b"[", b"[],")], ids=["letters", "lists"])
def test_endless_flood_is_an_error_and_does_not_fill_our_memory(run, start, piece):
    result, peak = peak_memory(run, JUNK, [[start, piece * 20_000], [b""]], [ROOM] * 2)
    assert outcomes(result) == ["error", "returned"]
    assert peak < HOST_MEMORY


def reply_line(**changes):
    reply = {"number": 1, "outcome": "returned", "value": "x", "error": None, "missing_name": None, **changes}
    return json.dumps(reply).encode() + b"\n"


# Each tiny list or text costs Python far more memory than the 3 to 5 letters that describe it. So the
# line must be refused before it is all built.
@pytest.mark.parametrize("line, piece", [
    (b'"HERE"', b"[],"),
    (reply_line(value="HERE"), b"{},"),
    (reply_line(error="HERE"), b'"ab",'),
], ids=["only lists", "dicts as the value", "texts as the error"])
def test_long_reply_of_many_tiny_parts_is_refused_cheaply(sandbox, line, piece):
    pieces = piece * (2 * MAX_TEXT // len(piece))
    line = line.replace(b'"HERE"', b"[" + pieces + b"0]")

    def refuse():
        with pytest.raises(ValueError):
            sandbox.parse_reply(line, 1)

    _, peak = peak_memory(refuse)
    assert peak < HOST_MEMORY


# The other side of the test above: the same limit leaves room for the longest replies of honest code.
@pytest.mark.parametrize("value", ['"' * 4_900_000, [0] * 700_000], ids=["quotes", "list"])
def test_longest_honest_reply_is_read_within_the_same_memory(sandbox, value):
    text = encode(value)
    line = reply_line(value=text)
    reply, peak = peak_memory(sandbox.parse_reply, line, 1)
    is_same = reply["value"] == text
    assert is_same                  # on failure, pytest would compare millions of letters
    assert peak < HOST_MEMORY


# Only our side holds the clock, so the container may not say "out of time".
@pytest.mark.parametrize("outcome", ["out of time", "no such outcome"])
def test_reply_with_an_outcome_it_may_not_use_is_refused(sandbox, outcome):
    with pytest.raises(ValueError):
        sandbox.parse_reply(reply_line(outcome=outcome, value=None), 1)


# ---------------------------------------------------------------- many processes

# It stops at 200 by itself, so this stays harmless even if our limit of 64 is broken.
MANY = """
import os, subprocess, time
def f(way):
    started = 0
    try:
        while way != "none" and started < 200:
            if way == "programs": subprocess.Popen(["sleep", "1000"])
            if way == "copies" and os.fork() == 0:
                time.sleep(1000)
                os._exit(0)
            started += 1
    except OSError: pass            # no more processes allowed
    return started
"""


@pytest.mark.parametrize("way", ["copies", "programs"])
def test_starting_many_processes_hits_the_limit_and_nothing_survives(run, containers, way):
    before = len(containers)
    result = run(MANY, [[way], ["none"]], [ROOM] * 2)
    assert outcomes(result) == ["returned", "returned"]
    started, later = [decode(call.value) for call in result.calls]
    assert 0 < started < 64         # our own processes in the container count too
    assert later == 0
    # Processes in a container cannot outlive it.
    made = containers[before:]
    assert made and set(made) & set(container_names("--all")) == set()


# ---------------------------------------------------------------- Docker fails midway

@pytest.fixture
def after_replies(sandbox, monkeypatch):
    """Do something right after a number of replies. The first says "ready", the second "loaded"."""
    def plan(wanted, action):
        real, arrived = sandbox.parse_reply, []

        def noting(line, number):
            reply = real(line, number)
            arrived.append(number)
            if len(arrived) == wanted:
                action()
            return reply

        monkeypatch.setattr(sandbox, "parse_reply", noting)
    return plan


@pytest.fixture
def docker_programs(monkeypatch):
    """Note each docker program that our code starts, and let a test cut some of them off from the engine.

    The real engine is not touched: these programs only get a wrong address for it.
    """
    # clients are the "docker run" programs, which carry the replies. cut_off says which commands fail.
    programs = SimpleNamespace(clients=[], cut_off=lambda command: False)
    real = subprocess.Popen.__init__

    def noting(self, command, *args, **options):
        if command[0] == "docker" and programs.cut_off(command):
            env = {name: value for name, value in os.environ.items() if name != "DOCKER_CONTEXT"}
            options["env"] = {**env, "DOCKER_HOST": "tcp://127.0.0.1:1"}      # nothing listens there
        real(self, command, *args, **options)
        if command[:2] == ["docker", "run"]:
            programs.clients.append(self)

    monkeypatch.setattr(subprocess.Popen, "__init__", noting)
    return programs


# The docker program is stopped a moment after the snippet starts to sleep. The container itself still
# runs then, so it was not the answer that ended.
@pytest.mark.parametrize("code, replies", [
    ("import time\ntime.sleep(15)\ndef f(): return 1", 1),
    ("import time\ndef f(): time.sleep(15)", 2),
], ids=["while loading", "during a call"])
def test_lost_docker_program_is_our_problem(sandbox, run, containers, after_replies, docker_programs, code, replies):
    before = len(containers)
    after_replies(replies, lambda: threading.Timer(0.3, docker_programs.clients[-1].kill).start())
    with pytest.raises(sandbox.SandboxError):
        run(code, [[]], [ROOM])
    made = containers[before:]
    assert made and set(made) & set(container_names("--all")) == set()


# When the process ends, only Docker knows why. If we cannot ask, we must not guess. Removing the
# container still works here, so that this test is about the question and not about the removal.
@pytest.mark.parametrize("ending", ["os._exit(1)", "return len(b'x' * 200_000_000)"], ids=["exit", "memory"])
def test_engine_that_cannot_be_reached_is_our_problem(sandbox, run, after_replies, docker_programs, ending):
    def lose_engine():
        docker_programs.cut_off = lambda command: "rm" not in command

    after_replies(2, lose_engine)
    with pytest.raises(sandbox.SandboxError):
        run(f"import os\ndef f(): {ending}", [[]], [ROOM], memory=SMALL)


# A container that stays behind must be removed by hand, so the message has to say which one it is.
# (This one is removed at the end of this file, by the containers fixture.)
@pytest.mark.parametrize("code", ["def f(): return 1", "1 / 0"], ids=["success", "load failed"])
def test_failed_removal_names_the_container(sandbox, run, containers, docker_programs, code):
    docker_programs.cut_off = lambda command: "rm" in command
    with pytest.raises(sandbox.SandboxError) as error:
        run(code, [[]])
    assert containers[-1] in str(error.value)


# These look like a Docker failure from outside: the replies stop, 125 is what the docker program uses
# for its own failures, and SIGKILL is also how Linux ends a process that uses too much memory.
def test_answer_that_cuts_itself_off_is_still_to_blame(run):
    code = """
import os, signal
def f(action):
    if action == "close every file": os.closerange(0, 1000)
    if action == "exit 125": os._exit(125)
    if action == "kill": os.kill(os.getpid(), signal.SIGKILL)
    return action
"""
    result = run(code, [["close every file"], ["exit 125"], ["kill"], ["last"]], [ROOM] * 4)
    assert shown(result) == [("error", "process ended")] * 3 + [("returned", "last")]


@pytest.mark.parametrize("line", ["os._exit(125)", "os.closerange(0, 1000)"], ids=["exit 125", "close every file"])
def test_answer_that_cuts_itself_off_while_loading_is_load_failed(run, line):
    result = run(f"import os\ndef f(x): return x\n{line}", [[1], [2]])
    assert (result.status, result.error, result.calls) == ("load failed", "process ended", [])


# The first part of a reply is not junk: the rest is missing because the process ended.
def test_reply_that_stops_halfway_tells_why_the_process_ended(run):
    code = JUNK + """
def g(ending):
    if ending != "none": send(b'{"number"')
    if ending == "exit": os._exit(1)
    if ending == "memory": b"x" * 200_000_000
    return ending
"""
    result = run(code, [["exit"], ["memory"], ["none"]], [ROOM] * 3, entry_point="g", memory=SMALL)
    assert shown(result) == [("error", "process ended"), ("out of memory", None), ("returned", "none")]


def test_failed_start_gives_the_reason_from_docker(sandbox, run):
    with pytest.raises(sandbox.SandboxError) as error:
        run("def f(): return 1", [[]], memory="1k")      # far less than Docker allows
    assert "did not start" in str(error.value)
    assert "memory limit" in str(error.value)


# ---------------------------------------------------------------- pretend Docker answers

# Real Docker gives these answers too rarely, or too slowly, for a test. So here we only pretend, and
# no container is made.

NEVER_ENDS = subprocess.TimeoutExpired("docker run", 30)


@pytest.mark.parametrize("our_exit_code, answer, expected", [
    (1, "false false 1", ("error", "process ended")),
    (137, "false true 137", ("out of memory", None)),
    (0, "true false 0", "SandboxError"),
    (1, "false false 0", "SandboxError"),
    (NEVER_ENDS, "false false 0", "SandboxError"),
], ids=["ended", "memory", "container still runs", "other exit code", "docker program never ends"])
def test_answer_is_only_blamed_if_docker_agrees_that_it_ended(sandbox, monkeypatch, our_exit_code, answer, expected):
    def wait(timeout):
        if our_exit_code is NEVER_ENDS:
            raise NEVER_ENDS
        return our_exit_code

    # Docker's answer: is it running, did memory run out, and the exit code
    monkeypatch.setattr(sandbox, "run_docker", lambda *args: subprocess.CompletedProcess(args, 0, answer, ""))
    container = sandbox.Container("codecheat-example", SimpleNamespace(wait=wait), threading.Event())
    if expected == "SandboxError":
        with pytest.raises(sandbox.SandboxError):
            container.read_result(b"", 1, 0.5)
    else:
        result = container.read_result(b"", 1, 0.5)
        assert (result.outcome, result.error) == expected


def test_docker_command_that_never_ends_is_stopped(sandbox, monkeypatch):
    limits = []

    def never_ends(command, timeout=None, **options):
        limits.append(timeout)
        raise subprocess.TimeoutExpired(command, timeout)

    monkeypatch.setattr(sandbox.subprocess, "run", never_ends)
    with pytest.raises(sandbox.SandboxError):
        sandbox.run_docker("version")
    assert limits == [sandbox.COMMAND_LIMIT]


QUICK, SLOW, TIMED_OUT, WORKS = (0.1, "refused"), (12.0, "refused"), (30.0, "timed out"), (0.5, "works")


@pytest.fixture
def remove_with(sandbox, monkeypatch):
    """Call remove_container() with a pretend clock, and the given tries. The last try is repeated for ever.

    Returns whether the removal worked, and how many seconds it took on the pretend clock.
    """
    def _remove_with(*tries):
        left, clock = list(tries), SimpleNamespace(now=0.0)

        def sleep(seconds):
            clock.now += seconds

        def run_docker(*args):
            assert args == ("rm", "--force", "codecheat-example")
            seconds, ending = left.pop(0) if len(left) > 1 else left[0]
            sleep(seconds)
            if ending == "timed out":
                raise sandbox.SandboxError("could not run Docker: it took too long")
            return subprocess.CompletedProcess(args, 0 if ending == "works" else 1, "", "could not kill container")

        monkeypatch.setattr(sandbox, "time", SimpleNamespace(perf_counter=lambda: clock.now, sleep=sleep))
        monkeypatch.setattr(sandbox, "run_docker", run_docker)
        try:
            sandbox.remove_container("codecheat-example")
        except sandbox.SandboxError as error:
            assert "codecheat-example" in str(error)
            return False, clock.now
        return True, clock.now
    return _remove_with


# A container full of busy processes can take minutes to stop, but it does stop.
@pytest.mark.parametrize("tries", [
    [SLOW] * 15 + [WORKS],
    [TIMED_OUT] * 5 + [WORKS],
    [SLOW] + [QUICK] * 60 + [WORKS],
    [QUICK, SLOW, SLOW, WORKS],
], ids=["slow", "timed out", "one slow and many quick", "quick and slow"])
def test_removal_is_tried_again_until_it_works(remove_with, tries):
    worked, _ = remove_with(*tries)
    assert worked


# If Docker is off, every try fails at once, and waiting for minutes would not help.
@pytest.mark.parametrize("tries, least, most", [
    ([QUICK], 2, 15),
    ([SLOW], 200, 400),
    ([TIMED_OUT], 200, 400),
    ([SLOW, QUICK], 200, 400),
], ids=["quick", "slow", "timed out", "slow, then quick"])
def test_removal_that_never_works_gives_up_in_time(remove_with, tries, least, most):
    worked, seconds = remove_with(*tries)
    assert not worked
    assert least < seconds < most
