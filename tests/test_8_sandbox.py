"""Part 8: run one answer in a locked-down, throwaway Docker container.

run_answer(code, entry_point, inputs) loads the code in a container, calls the function once per
input, and records what happened each time: a value, an error, or out of time. The host holds the
clock and removes the container afterwards.

Why it matters: the answers are untrusted code. They must not reach our files or the network, and
one bad answer must not stop or change the results of the others.

The snippets below are only text. No test runs them on this computer: they are only given to
run_answer(). Most tests need Docker, and are skipped with a reason if it is not ready. To make
them fail instead, set the environment variable CODECHEAT_REQUIRE_DOCKER to 1.
"""
import importlib
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import uuid
from decimal import Decimal

import pytest

from codecheat_values import decode

WAIT = 25           # seconds. The longest one run may take before the test fails. Less than LOAD_LIMIT.
PLENTY = 5.0        # a time limit that a quick call never reaches
SHORT = 0.5         # a time limit for calls that never end
NO_SUCH_IMAGES = [f"codecheat.invalid/{name}@sha256:{digit * 64}" for name, digit in [("one", "0"), ("two", "1")]]


# ---------------------------------------------------------------- helpers

def within(seconds, function, *args, **kwargs):
    """Call the function in a second thread, so that a call that never ends fails the test."""
    answers = queue.Queue()

    def work():
        try:
            answers.put((function(*args, **kwargs), None))
        except BaseException as error:
            answers.put((None, error))

    threading.Thread(target=work, daemon=True).start()
    try:
        result, error = answers.get(timeout=seconds)
    except queue.Empty:
        pytest.fail(f"still not finished after {seconds} seconds")
    if error is not None and not isinstance(error, Exception):
        pytest.fail(f"tried to stop the whole program with {type(error).__name__}")
    if error is not None:
        raise error
    return result


def docker_cli(*args):
    """Run one docker command for the test itself."""
    return subprocess.run(["docker", *args], capture_output=True, text=True, timeout=20, stdin=subprocess.DEVNULL)


def container_names(*options):
    """The names of the running containers, or of all containers with "--all"."""
    listing = docker_cli("ps", *options, "--format", "{{.Names}}")
    assert listing.returncode == 0, listing.stderr
    return listing.stdout.split()


def remove(names):
    """Remove containers that this file made, by their exact names."""
    if names:
        docker_cli("rm", "--force", *names)


def find_docker_problem(image):
    """Say why the Docker tests cannot run, or return None if they can."""
    try:
        if docker_cli("version").returncode != 0:
            return "the Docker engine is not running"
        if docker_cli("image", "inspect", image).returncode != 0:
            return f"the image {image} is not on this computer"
    except FileNotFoundError:
        return "Docker is not installed"
    except subprocess.TimeoutExpired:
        return "Docker does not reply"
    return None


def exact(value):
    """Show a value and its type. Plain == is not enough here, because 1 == 1.0 == True."""
    return type(value).__name__, repr(value)


def shown(result):
    """Each call as a pair: its outcome, and its value or the name of its error."""
    return [(call.outcome, decode(call.value) if call.outcome == "returned" else call.error)
            for call in result.calls]


def outcomes(result):
    return [call.outcome for call in result.calls]


# ---------------------------------------------------------------- fixtures

@pytest.fixture(scope="module")
def sandbox():
    """The module under test. Imported here so each test fails on its own if it is missing."""
    return importlib.import_module("codecheat_sandbox")


@pytest.fixture(scope="module")
def docker(sandbox):
    """Skip the test if Docker is not ready. This asks for sandbox first, so a missing module still fails."""
    problem = find_docker_problem(sandbox.IMAGE)
    if problem and os.environ.get("CODECHEAT_REQUIRE_DOCKER") == "1":
        pytest.fail(f"Docker is required, but {problem}")
    if problem:
        pytest.skip(f"needs Docker, but {problem}")


@pytest.fixture(scope="module")
def containers(sandbox, docker):
    """The names of all containers that run_answer() makes. Any still there at the end are removed."""
    names = []
    real = sandbox.docker_command

    def noting(name, *args, **kwargs):
        names.append(name)
        return real(name, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sandbox, "docker_command", noting)
        yield names
    remove(names)


@pytest.fixture(scope="module")
def run(sandbox, containers):
    """run_answer(), but it fails the test if it takes far too long."""
    def _run(code, inputs, time_limits=None, entry_point="f", **options):
        return within(WAIT, sandbox.run_answer, code, entry_point, inputs, time_limits, **options)
    return _run


# ---------------------------------------------------------------- settings and the docker command (no Docker needed)

def test_limits_have_the_agreed_values(sandbox):
    assert (sandbox.TIME_LIMIT, sandbox.LOAD_LIMIT, sandbox.START_LIMIT) == (5.0, 30.0, 60.0)
    assert sandbox.MEMORY == "4g"


# A tag such as 3.12 can point to another image tomorrow. A digest cannot.
def test_image_is_pinned_by_digest(sandbox):
    assert re.fullmatch(r"\S+@sha256:[0-9a-f]{64}", sandbox.IMAGE)
    assert sandbox.IMAGE in sandbox.docker_command("codecheat-one")


def docker_options(sandbox, *args):
    """The options of the docker command as one text, with --name=x written as --name x."""
    command = sandbox.docker_command(*args)
    # What comes after the image is for Python inside the container, not for Docker.
    options = command[:command.index(sandbox.IMAGE)]
    return " ".join(re.sub(r"^(--[a-z-]+)=", r"\1 ", option) for option in options) + " "


@pytest.mark.parametrize("args, name, memory", [
    (["codecheat-one"], "codecheat-one", "4g"),
    (["codecheat-two", "512m"], "codecheat-two", "512m"),
])
def test_docker_command_has_every_protection(sandbox, args, name, memory):
    options = docker_options(sandbox, *args)
    wanted = [
        "--network none",
        "--user 65534:65534", "--cap-drop ALL", "--security-opt no-new-privileges",
        "--read-only", "--tmpfs /tmp:", "--shm-size 16m", "--log-driver none",
        f"--memory {memory} ", f"--memory-swap {memory} ",
        "--pids-limit 64 ", "--cpus 1 ", "--init ",
        "--pull never", "--platform linux/amd64", "--interactive",
        f"--name {name} ", "--label codecheat=runner ",
    ]
    assert [option for option in wanted if option not in options] == []


# --rm is refused too: Docker must still know the container when we ask whether its memory ran out.
def test_docker_command_shares_nothing_with_the_container(sandbox):
    for args in [["codecheat-one"], ["codecheat-two", "512m"]]:
        options = docker_options(sandbox, *args)
        unwanted = r"(?<!\S)(-v|--volume|--mount|-e|--env|--privileged|--cap-add|--device|-p|--publish|--rm)"
        assert re.findall(unwanted, options) == []


# ---------------------------------------------------------------- Docker or the image is missing

@pytest.fixture(params=["no docker command", "engine is off"])
def without_docker(request, monkeypatch, tmp_path):
    """Hide Docker from this test only. The real engine is not touched."""
    if request.param == "no docker command":
        monkeypatch.setenv("PATH", str(tmp_path))       # an empty folder
    else:
        monkeypatch.delenv("DOCKER_CONTEXT", raising=False)
        monkeypatch.setenv("DOCKER_HOST", "tcp://127.0.0.1:1")      # nothing listens there


def test_missing_docker_is_our_problem_and_nothing_runs_on_the_host(sandbox, without_docker, tmp_path):
    trap = tmp_path / "trap"
    spring = f"open({trap.as_posix()!r}, 'w').close()"      # harmless: it makes an empty file
    for code in [f"{spring}\ndef f(): return 1", f"def f(): {spring}"]:
        with pytest.raises(sandbox.SandboxError):
            within(WAIT, sandbox.run_answer, code, "f", [[]])
    assert not trap.exists()


def test_check_docker_reports_missing_docker(sandbox, without_docker):
    with pytest.raises(sandbox.SandboxError):
        within(WAIT, sandbox.check_docker)


# These image names use .invalid, an ending that never exists, so not even a mistake can download them.
@pytest.mark.parametrize("image", NO_SUCH_IMAGES)
def test_missing_image_gives_the_download_command_but_does_not_download(sandbox, docker, monkeypatch, image):
    commands = []
    real = subprocess.Popen.__init__        # subprocess.run() uses Popen too

    def noting(self, args, *rest, **kwargs):
        commands.append(args.split() if isinstance(args, str) else list(args))
        real(self, args, *rest, **kwargs)

    monkeypatch.setattr(subprocess.Popen, "__init__", noting)
    monkeypatch.setattr(sandbox, "IMAGE", image)
    for attempt in [(sandbox.check_docker,), (sandbox.run_answer, "def f(): return 1", "f", [[]])]:
        with pytest.raises(sandbox.SandboxError) as error:
            within(WAIT, *attempt)
        assert f"docker pull {image}" in str(error.value)
    assert commands != []
    assert [command for command in commands if "pull" in command] == []


def test_container_that_docker_refuses_to_start_is_our_problem(sandbox, run):
    with pytest.raises(sandbox.SandboxError):
        run("def f(): return 1", [[]], memory="1k")      # far less than Docker allows


# ---------------------------------------------------------------- bad arguments

# Docker is hidden here. So getting this error, and not SandboxError, shows that the arguments are
# checked before any container is started.
@pytest.mark.parametrize("inputs, time_limits", [
    ([[Decimal(1)]], None),
    ([[1], [{"key": [object()]}]], None),
    ([[1], [2]], [1.0]),
    ([[1]], [1.0, 1.0]),
    ([[1]], []),
    ([[1], [2]], [1.0, 0]),
    ([[1], [2]], [-0.5, 1.0]),
    ([[1]], [float("inf")]),
    ([[1]], [float("nan")]),
], ids=["Decimal", "object inside a dict", "too few limits", "too many limits", "no limits", "zero", "negative",
        "infinite", "not a number"])
def test_bad_arguments_are_refused_before_anything_starts(sandbox, monkeypatch, tmp_path, inputs, time_limits):
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises((TypeError, ValueError)):
        within(WAIT, sandbox.run_answer, "def f(x): return x", "f", inputs, time_limits)


# Each input is a list of arguments. Passing 5 instead of [5] is our own slip, and must not be recorded
# as an error made by the answer.
@pytest.mark.parametrize("code, inputs", [
    ("def f(x): return x", [5]), ("def f(x): return x", ["ab"]), ("def f(x): return x", [{"k": 1}]),
    ("def f(x): return x", "ab"), ("def f(x): return x", [[1], 2]), (None, [[1]]),
], ids=["number", "text", "dict", "only text", "second is a number", "no code"])
def test_inputs_and_code_of_the_wrong_kind_are_refused(sandbox, monkeypatch, tmp_path, code, inputs):
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises((TypeError, ValueError)):
        within(WAIT, sandbox.run_answer, code, "f", inputs)


# ---------------------------------------------------------------- reading one reply

# ValueError, like decode(). Not SandboxError: that means our own setup failed, but a bad reply is
# the answer's doing.
@pytest.mark.parametrize("line", [
    b"", b"\n", b"hello\n", b"\xff\xfe\n", b'{"cut": "sho',
    b"5\n", b"null\n", b"[]\n", b'"text"\n', b"{}\n", b'{"no such field": 1}\n',
    b"[" * 100_000,
], ids=lambda line: repr(line[:20]))
def test_junk_reply_is_refused(sandbox, line):
    for number in [0, 1]:
        with pytest.raises(ValueError):
            sandbox.parse_reply(line, number)


@pytest.fixture(scope="module")
def replies(sandbox, run):
    """Real replies from one run, each with its call number, noted on their way into parse_reply()."""
    noted = []
    real = sandbox.parse_reply

    def noting(line, number):
        noted.append((line, number))
        return real(line, number)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sandbox, "parse_reply", noting)
        run("def f(x): return 10 // x", [[5], [0], [2]])
    assert len(noted) >= 3
    return noted


def test_reply_to_another_call_is_refused(sandbox, replies):
    for line, number in replies:
        assert isinstance(sandbox.parse_reply(line, number), dict)
        for wrong in [number - 1, number + 1]:
            with pytest.raises(ValueError):
                sandbox.parse_reply(line, wrong)


def test_reply_with_a_missing_field_is_refused(sandbox, replies):
    for line, number in replies:
        fields = json.loads(line)
        for missing in fields:
            rest = {name: value for name, value in fields.items() if name != missing}
            with pytest.raises(ValueError):
                sandbox.parse_reply(json.dumps(rest).encode() + b"\n", number)


@pytest.mark.parametrize("change", [
    {"value": None}, {"value": 5}, {"outcome": "out of time"}, {"error": "E"}, {"missing_name": 5}, {"number": True},
], ids=str)
def test_reply_with_a_wrong_kind_of_field_is_refused(sandbox, change):
    good = {"number": 1, "outcome": "returned", "value": "x", "error": None, "missing_name": None}
    assert sandbox.parse_reply(json.dumps(good).encode(), 1) == good
    with pytest.raises(ValueError):
        sandbox.parse_reply(json.dumps({**good, **change}).encode(), 1)


# ---------------------------------------------------------------- values

@pytest.mark.parametrize("code, entry_point, inputs, expected", [
    ("def same(x): return x", "same",
     [[1], [1.0], [True], [(1, [2])], [{(1, 2): None}], ["é 漢字 😀\r\n"]],
     [1, 1.0, True, (1, [2]), {(1, 2): None}, "é 漢字 😀\r\n"]),
    ("def other(a, b): return 'wrong function'\ndef swap(a, b): return b, a, 'é😀'", "swap",
     [[1, 2], ["x", b"y"], [None, -0.0]],
     [(2, 1, "é😀"), (b"y", "x", "é😀"), (-0.0, None, "é😀")]),
])
def test_values_come_back_in_order_with_their_types(sandbox, run, code, entry_point, inputs, expected):
    result = run(code, inputs, entry_point=entry_point)
    assert (result.status, result.image) == ("loaded", sandbox.IMAGE)
    assert outcomes(result) == ["returned"] * len(inputs)
    assert [exact(decode(call.value)) for call in result.calls] == [exact(value) for value in expected]


# Longer than a pipe can hold at once, so this would hang if one side did not keep reading.
def test_long_input_and_long_result_arrive_whole(run):
    texts = ["a" * 1_000_000, "é" * 300_000]
    result = run("def f(x): return x + x", [[text] for text in texts])
    assert outcomes(result) == ["returned"] * 2
    is_same = [decode(call.value) for call in result.calls] == [text + text for text in texts]
    assert is_same                  # on failure, pytest would compare millions of letters


# Quotes become twice as long inside a reply, so this comes close to the longest reply allowed.
def test_very_long_text_full_of_quotes_arrives_whole(run):
    text = '"' * 4_900_000
    result = run("def f(x): return x", [[text]])
    assert outcomes(result) == ["returned"]
    is_same = decode(result.calls[0].value) == text
    assert is_same


@pytest.mark.parametrize("code", [
    "import os\ndef f(x):\n    child = os.fork()\n    if child == 0: return 'child'\n    os.waitpid(child, 0)\n    return x",
    "import os\ndef f(x):\n    os.write(1, b'hello\\n')\n    os.system('echo hello')\n    return x",
    "from __future__ import annotations\nfrom dataclasses import dataclass\n@dataclass\nclass P:\n    x: int\ndef f(x): return P(x).x",
], ids=["copies itself", "prints without print()", "dataclass"])
def test_unusual_but_honest_code_works(run, code):
    assert shown(run(code, [[1], [2]])) == [("returned", 1), ("returned", 2)]


@pytest.mark.parametrize("code, status", [("def f(): return 1", "loaded"), ("1 / 0", "load failed")])
def test_no_inputs_still_reports_whether_the_code_loads(run, code, status):
    result = run(code, [])
    assert (result.status, result.calls) == (status, [])


def test_answer_that_changes_its_input_does_not_affect_the_next_call(run):
    row, table = [3, 1], {"a": [1]}
    code = "def f(x):\n    (x if type(x) is list else x['a']).append(9)\n    return x"
    result = run(code, [[row], [row], [table], [table]])
    assert shown(result) == [("returned", [3, 1, 9])] * 2 + [("returned", {"a": [1, 9]})] * 2
    assert (row, table) == ([3, 1], {"a": [1]})


# ---------------------------------------------------------------- errors during a call

# The count only reaches 6 if every call used the same container.
def test_errors_are_recorded_by_name_and_later_inputs_still_run(run):
    code = """
import sys
count = 0
class OwnError(Exception):
    pass
def f(action):
    global count
    count += 1
    if action == "divide": 1 / 0
    if action == "own": raise OwnError("some message")
    if action == "exit": sys.exit()
    if action == "exit 0": sys.exit(0)
    if action == "stop": raise KeyboardInterrupt
    return count
"""
    result = run(code, [["divide"], ["own"], ["exit"], ["exit 0"], ["stop"], ["count"]])
    assert shown(result) == [
        ("error", "ZeroDivisionError"), ("error", "OwnError"), ("error", "SystemExit"), ("error", "SystemExit"),
        ("error", "KeyboardInterrupt"), ("returned", 6),
    ]


# json and os are here because our own code in the container may import them. An answer that forgot
# to import them must still fail.
def test_missing_library_or_name_during_a_call_is_named(run):
    code = """
def f(action):
    if action == "library": import no_such_library
    if action == "part": import another_missing.part
    if action == "name": return no_such_name
    if action == "json": return json.dumps(1)
    if action == "os": return os.getcwd()
    if action == "other error": return [][5]
"""
    result = run(code, [["library"], ["part"], ["name"], ["json"], ["os"], ["other error"], ["nothing"]])
    assert [(call.error, call.missing_name) for call in result.calls[:5]] == [
        ("ModuleNotFoundError", "no_such_library"), ("ModuleNotFoundError", "another_missing"),
        ("NameError", "no_such_name"), ("NameError", "json"), ("NameError", "os"),
    ]
    assert outcomes(result) == ["error"] * 6 + ["returned"]
    assert not result.calls[5].missing_name and not result.calls[6].missing_name


# ---------------------------------------------------------------- code that does not load

@pytest.mark.parametrize("code, error", [
    ("def f(x) return x", "SyntaxError"),
    ("def f(x): return x\n{}['key']", "KeyError"),
    ("import sys\ndef f(x): return x\nsys.exit(0)", "SystemExit"),
    ("n = input()\ndef f(x): return x", "EOFError"),
], ids=["syntax error", "error", "sys.exit", "input"])
def test_code_that_fails_while_loading_is_load_failed(run, code, error):
    result = run(code, [[1], [2]])
    assert (result.status, result.error, result.calls) == ("load failed", error, [])


# Python runs this block only when a file is started directly. Here the code is only loaded, as in EvalPlus.
def test_main_block_does_not_run(run):
    result = run("def f(x): return x\nif __name__ == '__main__':\n    1 / 0", [[1]])
    assert (result.status, shown(result)) == ("loaded", [("returned", 1)])


@pytest.mark.parametrize("code", ["def g(x): return x", "f = 5"], ids=["no such function", "not a function"])
def test_code_without_the_function_is_function_missing(run, code):
    result = run(code, [[1], [2]])
    assert (result.status, result.calls) == ("function missing", [])


@pytest.mark.parametrize("code, status, name", [
    ("import no_such_library\ndef f(x): return x", "missing library", "no_such_library"),
    ("from another_missing.part import g\ndef f(x): return x", "missing library", "another_missing"),
    ("def f(x: List[int]): return x", "load failed", "List"),       # a common slip: typing not imported
], ids=["library", "part of a library", "name"])
def test_missing_library_or_name_while_loading_is_named(run, code, status, name):
    result = run(code, [[1], [2]])
    assert (result.status, result.missing_name, result.calls) == (status, name, [])


# ---------------------------------------------------------------- printing and input()

# 2 million characters each to print() and stderr: far more than a pipe holds if nobody reads it.
def test_printing_and_input_do_not_disturb_results(run):
    code = """
import sys
print("loading")
def f(action):
    if action == "print":
        for _ in range(2000):
            print("x" * 1000)
            print("y" * 1000, file=sys.stderr)
    if action == "input": return input("a question")
    if action == "read": return sys.stdin.read()
    return action
"""
    result = run(code, [["print"], ["input"], ["read"], ["print"], ["last"]])
    assert shown(result) == [
        ("returned", "print"), ("error", "EOFError"), ("returned", ""), ("returned", "print"), ("returned", "last")]


# ---------------------------------------------------------------- calls that never end, and crashes

# Used by more than one test below. The count shows when a new container was started.
STUBBORN = """
import itertools, os, signal
count = 0
def f(action):
    global count
    count += 1
    while action == "loop":
        try:
            while True: pass
        except BaseException: pass
    if action == "long sum": sum(itertools.repeat(0))       # one step, so Python cannot interrupt it
    if action == "exit 0": os._exit(0)
    if action == "exit 1": os._exit(1)
    if action == "crash": os.kill(os.getpid(), signal.SIGSEGV)
    return count
"""


def test_endless_call_is_out_of_time_and_later_inputs_still_run(run):
    inputs = [["count"], ["count"], ["loop"], ["long sum"], ["count"]]
    result = run(STUBBORN, inputs, [PLENTY, PLENTY, SHORT, SHORT, PLENTY])
    assert outcomes(result) == ["returned", "returned", "out of time", "out of time", "returned"]
    assert [decode(result.calls[i].value) for i in [0, 1, 4]] == [1, 2, 1]


def test_ended_process_is_an_error_and_later_inputs_still_run(run):
    result = run(STUBBORN, [["count"], ["exit 0"], ["exit 1"], ["crash"], ["count"]])
    ended = ("error", "process ended")
    assert shown(result) == [("returned", 1), ended, ended, ended, ("returned", 1)]


# The real limit of 30 seconds would make this test slow, so it is lowered here.
@pytest.mark.parametrize("ending", [
    "while True:\n    try:\n        while True: pass\n    except BaseException: pass",
    "import time\ntime.sleep(1000)",
], ids=["loop", "sleep"])
def test_code_that_never_finishes_loading_is_load_failed(sandbox, run, monkeypatch, ending):
    monkeypatch.setattr(sandbox, "LOAD_LIMIT", 1.0)
    result = run("def f(x): return x\n" + ending, [[1], [2]])
    assert (result.status, result.calls) == ("load failed", [])


# The second container gets less memory, and this code refuses to load there. So no luck is involved.
def test_code_that_fails_to_load_later_keeps_the_other_results(sandbox, run, monkeypatch):
    names, real = [], sandbox.docker_command

    def smaller_second(name, *_):
        names.append(name)
        return real(name, "256m" if len(names) == 2 else "4g")

    monkeypatch.setattr(sandbox, "docker_command", smaller_second)
    code = f"""
import os
if open("/sys/fs/cgroup/memory.max").read().strip() != "{4096 * MB}": 1 / 0
def f(action):
    if action == "exit": os._exit(1)
    return action
"""
    result = run(code, [["one"], ["exit"], ["two"], ["three"]])
    assert result.status == "loaded"
    assert shown(result) == [
        ("returned", "one"), ("error", "process ended"), ("error", "load failed"), ("returned", "three")]


# ---------------------------------------------------------------- time

SLEEP = "import time\ndef f(seconds):\n    time.sleep(seconds)\n    return seconds"


def test_each_input_uses_its_own_time_limit(run):
    result = run(SLEEP, [[1.0], [1.0], [1.0]], [SHORT, PLENTY, SHORT])
    assert outcomes(result) == ["out of time", "returned", "out of time"]


def test_default_time_limit_is_used_when_none_is_given(sandbox, run, monkeypatch):
    monkeypatch.setattr(sandbox, "TIME_LIMIT", 1.0)
    result = run(SLEEP, [[0], [3.0]])
    assert outcomes(result) == ["returned", "out of time"]


# Loading takes longer than the time limit of a call, and must not count towards it.
def test_seconds_measure_the_call_and_not_the_loading(run):
    result = run("import time\ntime.sleep(1.5)\n" + SLEEP, [[0], [0.6]], [1.2, PLENTY])
    assert outcomes(result) == ["returned", "returned"]
    quick, slow = [call.seconds for call in result.calls]
    assert 0 <= quick < 0.5
    assert 0.6 <= slow < 1.4


LATE = """
import os, time
count = 0
def f(action):
    global count
    count += 1
    if action != "count": time.sleep(0.6)
    if action == "crash": os._exit(1)
    return count
"""


# Normally a reply is only "just too late" for a few milliseconds. Here our side waits longer than the
# limit, so the reply always arrives, and always too late.
def test_reply_that_is_just_too_late_is_out_of_time(sandbox, run, monkeypatch):
    real = sandbox.futures.wait
    monkeypatch.setattr(sandbox.futures, "wait", lambda tasks, timeout=None: real(tasks, timeout=WAIT))
    limits = [PLENTY, 0.3, PLENTY, 0.3, PLENTY]
    result = run(LATE, [["count"], ["reply"], ["count"], ["crash"], ["count"]], limits)
    assert outcomes(result) == ["returned", "out of time", "returned", "out of time", "returned"]
    # 3: the container was kept after a late reply. 1: it was replaced after a late crash.
    assert [decode(result.calls[i].value) for i in [0, 2, 4]] == [1, 3, 1]


# ---------------------------------------------------------------- the container seen from inside

LOOK = """
import os, shutil, socket, sys

def read(path):
    with open(path) as file:
        return file.read().strip()

def can_write(folder):
    try:
        os.close(os.open(folder + "/probe", os.O_CREAT | os.O_WRONLY))
        os.remove(folder + "/probe")
        return True
    except OSError:
        return False

def all_folders():
    for folder, inner, _ in os.walk("/"):
        if folder == "/":
            inner.remove("proc")        # not real files, but a view of the system
            inner.remove("sys")
        yield folder

def f():
    process = dict(line.split(":", 1) for line in read("/proc/self/status").splitlines())
    tmp = os.statvfs("/tmp").f_flag
    return {
        "python": sys.version, "system": sys.platform,
        "user ids": process["Uid"].split(), "group ids": process["Gid"].split(),
        "powers": [int(process[name], 16) for name in ["CapPrm", "CapEff", "CapBnd"]],
        "no new privileges": process["NoNewPrivs"].strip(), "system call filter": process["Seccomp"].strip(),
        "network": [name for _, name in socket.if_nameindex()],
        "writable": [folder for folder in all_folders() if can_write(folder)],
        "/tmp size": shutil.disk_usage("/tmp").total, "/dev/shm size": shutil.disk_usage("/dev/shm").total,
        "/tmp flags": [bool(tmp & os.ST_NOEXEC), bool(tmp & os.ST_NOSUID)],
        "environment": sorted(os.environ),
        "limits": {name: read("/sys/fs/cgroup/" + name)
                   for name in ["memory.max", "memory.swap.max", "pids.max", "cpu.max"]},
    }
"""
MB = 1024 * 1024


@pytest.fixture(scope="module")
def inside(run):
    """What a snippet sees when it looks around. Shared by the tests below, so it runs once."""
    result = run(LOOK, [[]])
    assert outcomes(result) == ["returned"], shown(result)
    return decode(result.calls[0].value)


def test_code_runs_in_the_python_of_the_image(inside):
    assert inside["python"].startswith("3.12.") and inside["system"] == "linux"


def test_code_has_no_special_rights(inside):
    assert set(inside["user ids"] + inside["group ids"]) == {"65534"}       # root is 0
    assert inside["powers"] == [0, 0, 0]
    assert inside["no new privileges"] == "1"
    assert inside["system call filter"] == "2"                              # 2 means a filter is active


def test_code_has_no_network(inside):
    assert inside["network"] == ["lo"]          # lo only reaches the container itself


# /dev/mqueue holds message queues, not files. Docker always adds it, and it goes with the container.
def test_code_can_only_write_to_small_temporary_folders(inside):
    assert set(inside["writable"]) - {"/dev/mqueue"} == {"/tmp", "/dev/shm"}
    assert (inside["/tmp size"], inside["/dev/shm size"]) == (64 * MB, 16 * MB)
    assert inside["/tmp flags"] == [True, True]


# These names all come from the image or from Docker, not from this computer.
def test_no_environment_variables_come_from_the_host(inside):
    expected = {"GPG_KEY", "HOME", "HOSTNAME", "LANG", "PATH", "PYTHON_SHA256", "PYTHON_VERSION"}
    assert set(inside["environment"]) - expected == set()


# cpu.max is "time allowed, out of": 100000 out of 100000 is one CPU.
def test_memory_process_and_cpu_limits_are_active(inside, run):
    others = {"memory.swap.max": "0", "pids.max": "64", "cpu.max": "100000 100000"}
    assert inside["limits"] == {"memory.max": str(4096 * MB), **others}
    result = run(LOOK, [[]], memory="256m")
    assert decode(result.calls[0].value)["limits"] == {"memory.max": str(256 * MB), **others}


# ---------------------------------------------------------------- cleaning up

@pytest.mark.parametrize("code, actions, at_least", [
    (STUBBORN, ["count", "count"], 1),
    (STUBBORN, ["loop", "count"], 2),
    (STUBBORN, ["exit 1", "count"], 2),
    ("1 / 0", ["count"], 1),
], ids=["success", "timeout", "crash", "load failed"])
def test_containers_are_gone_after_a_run(run, containers, code, actions, at_least):
    before = len(containers)
    run(code, [[action] for action in actions], [SHORT if action == "loop" else PLENTY for action in actions])
    made = containers[before:]
    assert len(set(made)) == len(made) >= at_least             # a new name each time
    assert all(name.startswith("codecheat-") for name in made)
    assert set(made) & set(container_names("--all")) == set()


# Ctrl+C would also stop pytest, so this happens in a separate Python process. That process prints
# the container's name, and interrupts itself when we send it a line. The snippet still only runs in
# the container: here it is just text given to run_answer().
INTERRUPTED_RUN = """
import _thread, os, threading
import codecheat_sandbox as sandbox

real = sandbox.docker_command
def noting(name, *args, **kwargs):
    print(name, flush=True)
    return real(name, *args, **kwargs)
sandbox.docker_command = noting

def interrupt_when_told():
    os.read(0, 1)
    _thread.interrupt_main()        # has the same effect as Ctrl+C, also on Windows
threading.Thread(target=interrupt_when_told, daemon=True).start()

try:
    sandbox.run_answer("def f():\\n    while True: pass", "f", [[]], [4.0])
    print("not interrupted")
except KeyboardInterrupt:
    print("interrupted")
"""


def test_container_is_gone_after_an_interruption(docker):
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}      # it can import what we can
    child = subprocess.Popen([sys.executable, "-c", INTERRUPTED_RUN], env=env, text=True,
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    name = None
    try:
        name = within(WAIT, child.stdout.readline).strip()
        assert name, "the separate process stopped before it made a container"
        deadline = time.monotonic() + WAIT
        while name not in container_names():
            assert child.poll() is None and time.monotonic() < deadline, "the container never started"
            time.sleep(0.05)
        output, _ = child.communicate("\n", timeout=WAIT)
        assert output.split() == ["interrupted"]
        assert name not in container_names("--all")
    finally:
        child.kill()
        child.wait(timeout=WAIT)
        remove([name] if name else [])


# One of ours is running and one was never started, because clean-up commands can treat them differently.
def test_other_containers_survive_a_run(sandbox, run):
    running, waiting = [f"codecheat-other-{uuid.uuid4().hex}" for _ in range(2)]
    options = ["--label", "codecheat=runner", "--pull", "never", "--network", "none", sandbox.IMAGE, "sleep", "60"]
    try:
        assert docker_cli("run", "--detach", "--name", running, *options).returncode == 0
        assert docker_cli("create", "--name", waiting, *options).returncode == 0
        run(STUBBORN, [["loop"], ["exit 1"], ["count"]], [SHORT, PLENTY, PLENTY])
        assert running in container_names()
        assert waiting in container_names("--all")
    finally:
        remove([running, waiting])
