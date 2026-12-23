"""Run one untrusted answer in a locked-down, throwaway Docker container, and record what each call does.

    result = run_answer("def add(a, b): return a + b", "add", [[1, 2], ["x", "y"]])
    result.status               "loaded"
    result.calls[0].outcome     "returned"
    result.calls[0].value       '["int","0x3"]'     (read it with decode() from codecheat_values.py)

The answer never runs on this computer itself. codecheat_worker.py runs it inside the container, and
this file sends it one request at a time and waits for one line of reply. This side holds the clock:
if there is no reply when time is up, it removes the whole container, which the answer cannot prevent.
The inputs that are left continue in a new container.

Replies may come from code we do not trust. They are only read as text, up to a length limit.
"""
import json
import math
import subprocess
import threading
import time
import uuid
from concurrent import futures
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path

from codecheat_values import MAX_TEXT, encode

# python:3.12.16-slim. The digest always means exactly this image, but a tag can move to another one.
IMAGE = "python@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76"

TIME_LIMIT = 5.0        # seconds for one call, unless the caller gives other limits
LOAD_LIMIT = 30.0       # seconds for loading the answer's code
START_LIMIT = 60.0      # seconds for starting a container, before the answer is sent to it
COMMAND_LIMIT = 30.0    # seconds for a short Docker command, such as removing a container
MEMORY = "4g"

# Inside a reply, the value's text is written as JSON once more. That makes it at most twice as long.
MAX_REPLY = 2 * MAX_TEXT + 10_000       # bytes
REPLY_FIELDS = {"number", "outcome", "value", "error", "missing_name"}

# The first program in the container. It reads our two helper files from the first line of its input,
# because the container cannot see any files of this computer.
START_UP = """
import json, sys, types
for name, source in json.loads(sys.stdin.buffer.readline()).items():
    module = sys.modules[name] = types.ModuleType(name)
    exec(source, vars(module))
sys.modules["codecheat_worker"].main()
"""

# Ctrl+C in a terminal goes to every program started from it. With these options it does not reach
# the docker commands, so it cannot stop the one that removes a container.
NO_CTRL_C = {"start_new_session": True, "creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)}


class SandboxError(Exception):
    """Our own setup failed, for example because Docker is off. This says nothing about the answer."""


@dataclass(frozen=True)
class CallResult:
    outcome: str                # "returned", "error" or "out of time"
    # Measured on this side, so it includes sending the input and getting the value back as text. For
    # millions of characters that can take over a second. Compare it only with times measured the same way.
    seconds: float
    # The returned value as text, stored as it was received. decode() raises ValueError if it cannot read
    # it, so be ready for that: the text comes from the container, where the untrusted code runs.
    value: str | None
    error: str | None           # the name of the error, or "process ended", "bad reply" or "load failed"
    missing_name: str | None    # the library or name that the code uses but that does not exist


@dataclass(frozen=True)
class AnswerResult:
    status: str                 # "loaded", "load failed", "function missing" or "missing library"
    error: str | None           # why it did not load
    missing_name: str | None
    image: str
    calls: list[CallResult]     # one for each input, or empty if the answer did not load


# ---------------------------------------------------------------- Docker commands

def docker_command(name: str, memory: str = MEMORY) -> list[str]:
    """Return the command that starts a container with every protection switched on."""
    return [
        "docker", "run", "--name", name, "--label", "codecheat=runner", "--interactive", "--init",
        "--pull", "never", "--platform", "linux/amd64",
        "--network", "none",
        "--user", "65534:65534", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--read-only", "--tmpfs", "/tmp:size=64m,noexec,nosuid,nodev", "--shm-size", "16m", "--log-driver", "none",
        "--memory", memory, "--memory-swap", memory,        # the same number twice means no swap
        "--pids-limit", "64", "--cpus", "1",
        IMAGE, "python", "-c", START_UP,
    ]


def run_docker(*args: str) -> subprocess.CompletedProcess:
    """Run one short docker command. The caller must check whether it succeeded."""
    try:
        return subprocess.run(["docker", *args], stdin=subprocess.DEVNULL, capture_output=True,
                              encoding="utf-8", errors="replace", timeout=COMMAND_LIMIT, **NO_CTRL_C)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise SandboxError(f"could not run Docker: {error}") from error


def check_docker() -> None:
    """Raise SandboxError if Docker is not running or does not have the image."""
    if run_docker("image", "inspect", IMAGE).returncode == 0:
        return
    version = run_docker("version")
    if version.returncode != 0:
        raise SandboxError(f"Docker is not running: {version.stderr.strip()}")
    raise SandboxError(f"Docker does not have the Python image. Download it with: docker pull {IMAGE}")


def remove_container(name: str) -> None:
    """Stop and remove one container. Docker also counts it as a success if it was never made."""
    removal = run_docker("rm", "--force", name)
    if removal.returncode != 0:
        raise SandboxError(f"could not remove the container {name}: {removal.stderr.strip()}")


# ---------------------------------------------------------------- one container

def parse_reply(line: bytes, number: int) -> dict:
    """Read one line from the container. Raise ValueError if it is not a proper reply to this request."""
    try:
        reply = json.loads(line)
    except RecursionError:
        raise ValueError("the reply is nested too deeply") from None
    if type(reply) is not dict or set(reply) != REPLY_FIELDS:
        raise ValueError("the reply does not have the expected fields")
    if type(reply["number"]) is not int or reply["number"] != number:
        raise ValueError("the reply belongs to another request")

    returned = reply["outcome"] == "returned" and type(reply["value"]) is str and reply["error"] is None
    failed = reply["outcome"] == "error" and type(reply["error"]) is str and reply["value"] is None
    if not returned and not failed:
        raise ValueError("the reply must have either a value or an error")
    if reply["missing_name"] is not None and type(reply["missing_name"]) is not str:
        raise ValueError("the missing name must be text")
    return reply


class Container:
    """The connection to one running container. Use open_container() to make one."""

    def __init__(self, name: str, process: subprocess.Popen, stop: threading.Event):
        self.name = name
        self.process = process
        self.stop = stop
        # Sending and reading can both block for ever, so a second thread does them and we watch the clock.
        self.helper = futures.ThreadPoolExecutor(max_workers=1)
        self.exchange = None        # the request that the helper is busy with, or its last one
        self.next_number = 0
        self.usable = True

    def start(self) -> None:
        """Send our helper files, and wait until the worker says that it is ready."""
        folder = Path(__file__).parent
        names = ["codecheat_values", "codecheat_worker"]
        sources = {name: (folder / f"{name}.py").read_text(encoding="utf-8") for name in names}
        ready = self.ask(json.dumps(sources), START_LIMIT, can_stop=False)
        if ready.outcome != "returned":
            self.fail_to_start(ready.error or ready.outcome)

    def fail_to_start(self, reason: str) -> None:
        # Docker may still be making the container, and what does not exist yet cannot be removed. The
        # exchange ends when the container runs or Docker gives up, so wait a little longer for that.
        futures.wait([self.exchange], timeout=COMMAND_LIMIT)
        if not self.exchange.done():
            reason += ", and Docker may still make it later, so check for it and remove it by hand"
        self.process.kill()     # otherwise reading its messages could block
        message = self.process.stderr.read(2000).decode(errors="replace").strip()
        raise SandboxError(f"the container {self.name} did not start ({reason}). {message}")

    def ask(self, request: str, limit: float, can_stop: bool = True) -> CallResult:
        """Send one request and return what came of it. Without a proper reply, the container is no longer usable.

        A proper reply that is just too late is also out of time, but then the container can still be used.
        """
        number, self.next_number = self.next_number, self.next_number + 1
        self.usable = False
        out_of_time = CallResult("out of time", limit, None, None, None)
        start = time.perf_counter()
        self.exchange = self.helper.submit(self.send_and_read, request.encode() + b"\n")
        while not self.exchange.done():
            if can_stop and self.stop.is_set():
                raise KeyboardInterrupt
            left = start + limit - time.perf_counter()
            if left <= 0:
                return out_of_time
            futures.wait([self.exchange], timeout=min(left, 0.1))    # short waits, to notice stop soon
        seconds = time.perf_counter() - start
        result = self.read_result(self.exchange.result(), number, seconds)
        return result if seconds <= limit else out_of_time

    def read_result(self, line: bytes, number: int, seconds: float) -> CallResult:
        if not line:
            return CallResult("error", seconds, None, "process ended", None)
        try:
            reply = parse_reply(line, number)
        except ValueError:
            return CallResult("error", seconds, None, "bad reply", None)
        self.usable = True
        return CallResult(reply["outcome"], seconds, reply["value"], reply["error"], reply["missing_name"])

    def send_and_read(self, request: bytes) -> bytes:
        """Send one line and read one line. An empty result means that the container has stopped."""
        try:
            self.process.stdin.write(request)
            self.process.stdin.flush()
            return self.process.stdout.readline(MAX_REPLY)
        except OSError:
            return b""

    def close(self) -> None:
        """Stop the docker command. This ends any exchange that is still going, and so the helper thread."""
        self.process.kill()
        self.helper.shutdown()
        for pipe in (self.process.stdin, self.process.stdout, self.process.stderr):
            with suppress(OSError):     # unsent text cannot be sent any more
                pipe.close()
        self.process.wait()


@contextmanager
def open_container(memory: str, stop: threading.Event):
    """Start a container with a new name, and always remove it at the end."""
    name = f"codecheat-{uuid.uuid4().hex}"
    pipe = subprocess.PIPE
    try:
        process = subprocess.Popen(docker_command(name, memory), stdin=pipe, stdout=pipe, stderr=pipe, **NO_CTRL_C)
    except OSError as error:
        raise SandboxError(f"could not run Docker: {error}") from error
    try:
        container = Container(name, process, stop)
        try:
            container.start()
            yield container
        finally:
            container.close()
    finally:
        remove_container(name)


# ---------------------------------------------------------------- one answer

def run_answer(code: str, entry_point: str, inputs: list[list], time_limits: list[float] | None = None,
               memory: str = MEMORY) -> AnswerResult:
    """Load the code in a container and call the function once for each input, in order.

    An input is the list of arguments of one call. time_limits has one number of seconds for each input.
    The arguments must be basic types. A special version of one, such as a Counter or an OrderedDict,
    reaches the answer as the plain type, here a dict.
    """
    if not isinstance(code, str) or not isinstance(entry_point, str):
        raise TypeError("the code and the name of the function must be text")
    # Without this check, the input "ab" would call the function with two arguments, "a" and "b".
    if not isinstance(inputs, list) or not all(isinstance(arguments, list) for arguments in inputs):
        raise TypeError("inputs must be a list with one list of arguments for each call")
    requests = [encode(arguments) for arguments in inputs]      # raises TypeError for any other type of object
    if time_limits is None:
        time_limits = [TIME_LIMIT] * len(requests)
    if len(time_limits) != len(requests):
        raise ValueError(f"there are {len(requests)} inputs but {len(time_limits)} time limits")
    if not all(math.isfinite(limit) and limit > 0 for limit in time_limits):
        raise ValueError("each time limit must be a positive number of seconds")
    check_docker()

    # Ctrl+C only interrupts the main thread of a program. So the work happens in another thread, where
    # nothing can interrupt the removal of a container. Here we only wait, and say when to stop early.
    stop = threading.Event()
    pool = futures.ThreadPoolExecutor(max_workers=1)
    try:
        work = pool.submit(run_requests, json.dumps([code, entry_point]), requests, time_limits, memory, stop)
        while not work.done():
            try:
                futures.wait([work], timeout=0.1)       # one long wait would hold up Ctrl+C on Windows
            except KeyboardInterrupt:
                stop.set()      # and keep waiting until the container is gone, even if it is pressed again
        result = work.result()      # raises SandboxError if the container could not be removed
        if stop.is_set():
            raise KeyboardInterrupt
        return result
    finally:
        stop.set()          # in case Ctrl+C came just outside the inner try
        pool.shutdown()


def run_requests(load_request: str, requests: list[str], time_limits: list[float], memory: str,
                 stop: threading.Event) -> AnswerResult:
    """Make all the calls, with a new container each time the last one cannot be used any more."""
    calls = []
    while True:
        with open_container(memory, stop) as container:
            loading = container.ask(load_request, LOAD_LIMIT)
            if loading.outcome == "returned":
                while container.usable and len(calls) < len(requests):
                    calls.append(container.ask(requests[len(calls)], time_limits[len(calls)]))
            elif not calls:
                return failed_to_load(loading)
            else:
                # It did load before, so this can only be bad luck, such as code that uses random numbers.
                # This input could not be tried. The next one gets a new container and a new chance.
                calls.append(CallResult("error", 0.0, None, "load failed", loading.missing_name))
        if len(calls) == len(requests):
            return AnswerResult("loaded", None, None, IMAGE, calls)


def failed_to_load(loading: CallResult) -> AnswerResult:
    statuses = {"FunctionMissing": "function missing", "ModuleNotFoundError": "missing library"}
    status = statuses.get(loading.error, "load failed")
    return AnswerResult(status, loading.error or loading.outcome, loading.missing_name, IMAGE, [])
