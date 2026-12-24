"""Run one untrusted answer in a locked-down, throwaway Docker container, and record what each call does.

    result = run_answer("def add(a, b): return a + b", "add", [[1, 2], ["x", "y"]])
    result.status               "loaded"
    result.calls[0].outcome     "returned"
    result.calls[0].value       '["int","0x3"]'     (read it with decode() from codecheat_values.py)

The answer never runs on this computer itself. codecheat_worker.py runs it inside the container, and
this file sends it one request at a time and waits for one line of reply. This side holds the clock:
if there is no reply when time is up, it removes the whole container, which the answer cannot prevent.
The inputs that are left continue in a new container.

If the replies stop, we ask Docker why. If the container used too much memory or ended, that is recorded
for the answer. If Docker cannot tell us, or we lost the connection to a container that did not end,
run_answer() raises SandboxError instead. ran_out_of_memory() lists what Docker cannot tell apart.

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
REMOVE_LIMIT = 300.0    # seconds to keep trying to remove a container that Docker cannot stop in time
REMOVE_QUICK = 5.0      # seconds to keep trying if every try fails quickly. A try longer than this is slow.
REMOVE_PAUSE = 1.0      # seconds between two tries
MEMORY = "4g"

# Inside a reply, the value's text is written as JSON once more. That makes it at most twice as long.
MAX_REPLY = 2 * MAX_TEXT + 10_000       # bytes
REPLY_FIELDS = {"number", "outcome", "value", "error", "missing_name"}
MAX_QUOTES = 16         # around the five field names and at most three texts
MAX_OUTSIDE = 200       # characters that are not inside a text. An honest reply has about 50.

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
    # "returned", "error", "out of time", "out of memory" or "too large". Too large means that the call
    # did return a value, but one that is too long or too deeply nested to record.
    outcome: str
    # Measured on this side, so it includes sending the input and getting the value back as text. For
    # millions of characters that can take over a second. Compare it only with times measured the same way.
    seconds: float
    # Only an outcome "returned" has a value, and only an outcome "error" has an error.
    # The value is text, stored as it was received. decode() raises ValueError if it cannot read
    # it, so be ready for that: the text comes from the container, where the untrusted code runs.
    value: str | None
    error: str | None           # the name of the error, or "process ended", "bad reply" or "load failed"
    missing_name: str | None    # the library or name that the code uses but that does not exist


@dataclass(frozen=True)
class AnswerResult:
    status: str                 # "loaded", "load failed", "function missing" or "missing library"
    error: str | None           # why it did not load: the name of the error, or for example "out of memory"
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
    """Stop and remove one container. Docker also counts it as a success if it was never made.

    If many processes in the container keep the memory full, they can take minutes to end. Docker then gives
    up after about 12 seconds, so we try again. This usually works in the end, but that is not certain. The
    last try can start just before REMOVE_LIMIT, so the worst case is about 5 and a half minutes.
    """
    start = time.perf_counter()
    limit = REMOVE_QUICK        # enough if Docker cannot be used at all, because then every try fails at once
    while True:
        try_start = time.perf_counter()
        try:
            removal = run_docker("rm", "--force", name)
            if removal.returncode == 0:
                return
            problem = removal.stderr.strip()
        except SandboxError as error:       # for example, this try took too long
            problem = str(error)
        now = time.perf_counter()
        if now - try_start > REMOVE_QUICK:
            limit = REMOVE_LIMIT        # Docker is busy with this container, so waiting longer can help
        if now - start > limit:
            raise SandboxError(f"could not remove the container {name}: {problem}")
        time.sleep(REMOVE_PAUSE)


# ---------------------------------------------------------------- one container

def check_shape(text: str) -> None:
    """Raise ValueError if the reply has more parts than an honest one, before anything is built from it.

    Millions of tiny parts, such as [],[],[], would take far more memory than the text itself.
    """
    # Inside a text, a backslash is written as \\ and a quote as \". Without those, every quote that is
    # left starts or ends a text. So the pieces between the quotes are in turn outside and inside a text.
    pieces = text.replace("\\\\", "").replace('\\"', "").split('"', MAX_QUOTES + 1)     # the last one is the rest
    outside = sum(len(piece) for piece in pieces[::2])
    if len(pieces) > MAX_QUOTES + 1 or outside > MAX_OUTSIDE:
        raise ValueError("the reply has too many parts")


def parse_reply(line: bytes, number: int) -> dict:
    """Read one line from the container. Raise ValueError if it is not a proper reply to this request."""
    text = line.decode("ascii")     # the worker writes all other characters as \u codes
    check_shape(text)
    reply = json.loads(text)
    if type(reply) is not dict or set(reply) != REPLY_FIELDS:
        raise ValueError("the reply does not have the expected fields")
    if type(reply["number"]) is not int or reply["number"] != number:
        raise ValueError("the reply belongs to another request")

    returned = reply["outcome"] == "returned" and type(reply["value"]) is str and reply["error"] is None
    failed = reply["outcome"] == "error" and type(reply["error"]) is str and reply["value"] is None
    # These two have no details. "out of time" is not allowed here, because only our side holds the clock.
    details = [reply["value"], reply["error"], reply["missing_name"]]
    no_details = reply["outcome"] in ("out of memory", "too large") and details == [None, None, None]
    if not returned and not failed and not no_details:
        raise ValueError("the reply does not have the details that belong to its outcome")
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
        try:
            ready = self.ask(json.dumps(sources), START_LIMIT, can_stop=False)
        except SandboxError as error:
            self.fail_to_start(str(error))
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
        Raise SandboxError if the replies stopped because of Docker and not because of the answer.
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
        # A line can also be cut off halfway. One of the full length was cut off by us, so that is a bad reply.
        if not line.endswith(b"\n") and len(line) < MAX_REPLY:
            if self.ran_out_of_memory():
                return CallResult("out of memory", seconds, None, None, None)
            return CallResult("error", seconds, None, "process ended", None)
        try:
            reply = parse_reply(line, number)
        except ValueError:
            return CallResult("error", seconds, None, "bad reply", None)
        self.usable = True
        return CallResult(reply["outcome"], seconds, reply["value"], reply["error"], reply["missing_name"])

    def ran_out_of_memory(self) -> bool:
        """Ask Docker why the replies stopped. Raise SandboxError if it was not because the container ended.

        Known limits:
        - Docker only says that some process in the container was stopped for using too much memory. If that
          was a program started by the answer, and the answer itself ends later for another reason, that is
          recorded as out of memory too.
        - If something outside this program stops the container, such as "docker kill" or "docker stop",
          Docker's record looks the same as when the answer ends its own process. So it is recorded as
          "process ended".
        """
        try:
            exit_code = self.process.wait(timeout=COMMAND_LIMIT)
        except subprocess.TimeoutExpired as error:
            raise SandboxError(f"the replies of {self.name} stopped, but its docker program did not") from error
        question = "{{.State.Running}} {{.State.OOMKilled}} {{.State.ExitCode}}"
        state = run_docker("container", "inspect", "--format", question, self.name)
        if state.returncode != 0:
            raise SandboxError(f"could not ask Docker why {self.name} ended: {state.stderr.strip()}")
        running, out_of_memory, container_exit_code = state.stdout.split()
        # Our docker program normally ends after the container, with the same exit code. If it was lost, the
        # container goes on without it, or ends a little later because nobody sends it any requests.
        if running == "true" or int(container_exit_code) != exit_code:
            raise SandboxError(f"lost the connection to the container {self.name}")
        return out_of_memory == "true"

    def send_and_read(self, request: bytes) -> bytes:
        """Send one line and read one line. An empty or unfinished line means that the replies have stopped."""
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
