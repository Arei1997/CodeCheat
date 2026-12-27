"""Find the right answers for every HumanEval+ problem, and save them.

codecheat_references.py decides about the inputs of one problem. This file does that for all problems:

1. run_all() saves each problem in its own file as soon as it is finished. After a stop, the next run
   skips the problems that are already saved.
2. load_references() reads all of them back.

Each file also holds the "setup": the versions, and a checksum of the data and of our own code. Results
from two different setups are never mixed.
"""
import hashlib
import json
import os
import platform
from dataclasses import asdict, dataclass
from pathlib import Path

from codecheat_data import DATA_DIR, DATASET_SOURCES, Problem
from codecheat_references import Settled, check_own_test, settle_inputs
from codecheat_sandbox import IMAGE, SandboxError, run_answer
from codecheat_values import decode

FOLDER = DATA_DIR / "references"
SOURCE_FILES = [Path(__file__).resolve().parent / f"codecheat_{name}.py"
                for name in ["data", "sandbox", "values", "worker", "references"]]

VERSION_CODE = "import platform\n\ndef version():\n    return platform.python_version()\n"


class SavedResultsError(Exception):
    """Saved results that cannot be used. The message says which file or problem, and why."""


@dataclass(frozen=True)
class Reference:
    """Everything we found out about the reference of one problem."""
    task_id: str
    own_test: str               # "passed", or what went wrong
    base_input: list[Settled]   # one for each easy input, in the order of the problem
    plus_input: list[Settled]   # the same for the hidden inputs


# ---------------------------------------------------------------- the setup

def container_python() -> str:
    """Ask for the Python version in the container. Raise SandboxError if there is no answer."""
    result = run_answer(VERSION_CODE, "version", [[]])
    if result.status != "loaded" or result.calls[0].outcome != "returned":
        raise SandboxError(f"the container did not give its Python version: {result}")
    return decode(result.calls[0].value)


def source_checksum(path: Path) -> str:
    """Return the SHA-256 of a file. Windows and Linux line endings count as the same."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def source_checksums() -> dict[str, str]:
    """Return the name and checksum of each of our source files, as they are on disk now."""
    return {path.name: source_checksum(path) for path in SOURCE_FILES}


def describe_setup() -> dict[str, str]:
    """Return everything that could change the results."""
    # Our own code comes first, because asking the container takes a while. If a file changes in that time,
    # check_sources() notices it later. Known limit: a change between loading our code and this line is not noticed.
    sources = source_checksums()
    return {
        "image": IMAGE,
        "python in the container": container_python(),
        "python on this computer": platform.python_version(),
        "dataset": DATASET_SOURCES["humaneval"].sha256,
        **sources,
    }


# ---------------------------------------------------------------- save and read one problem

def saved_path(task_id: str, folder: Path) -> Path:
    return folder / f"{task_id.replace('/', '_')}.json"


def temporary_path(path: Path) -> Path:
    """Return the name to write a file under until it is complete. Two programs never share one."""
    return path.with_name(f"{path.name}.{os.getpid()}.part")


def record_checksum(record: dict) -> str:
    """Return the SHA-256 of everything that is saved about one problem."""
    return hashlib.sha256(json.dumps(record).encode()).hexdigest()


def save_reference(reference: Reference, setup: dict[str, str], folder: Path) -> None:
    """Save one problem as a JSON file. The folder is made if needed."""
    # JSON writes special characters as \u codes. So it can even hold half of a split emoji, which UTF-8 cannot.
    record = {"setup": setup, **asdict(reference)}
    text = json.dumps({"checksum": record_checksum(record), **record})
    path = saved_path(reference.task_id, folder)
    # Save under a temporary name first, so a crash never leaves half a file under the real name.
    folder.mkdir(parents=True, exist_ok=True)
    temporary = temporary_path(path)
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def read_saved(problem: Problem, folder: Path) -> tuple[Reference, dict[str, str]] | None:
    """Return the saved results of one problem and their setup, or None if there is no file."""
    path = saved_path(problem.task_id, folder)
    if not path.exists():
        return None
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        # Without this, a changed right answer would be used as if we had found it.
        if saved.pop("checksum") != record_checksum(saved):
            raise ValueError("the contents do not match their checksum")
        setup = saved["setup"]
        easy, hidden = [[Settled(**one) for one in saved[kind]] for kind in ["base_input", "plus_input"]]
        reference = Reference(saved["task_id"], saved["own_test"], easy, hidden)
    # Not text, not JSON, not the parts we expect, or changed after it was saved.
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        raise SavedResultsError(f"The saved file {path} is damaged. Move it away and run again.") from error

    if reference.task_id != problem.task_id:
        raise SavedResultsError(f"The saved file {path} is about another problem: {reference.task_id}")
    found, expected = (len(easy), len(hidden)), (len(problem.base_input), len(problem.plus_input))
    if found != expected:
        raise SavedResultsError(f"The saved file {path} has the wrong number of easy and hidden inputs: "
                                f"{found} and not {expected}")
    return reference, setup


def read_reference(problem: Problem, setup: dict[str, str], folder: Path) -> Reference | None:
    """Return the saved results of one problem, or None if there is no file. Refuse those of another setup."""
    saved = read_saved(problem, folder)
    if saved is None:
        return None
    reference, saved_setup = saved
    if saved_setup != setup:
        raise SavedResultsError(f"The saved file {saved_path(problem.task_id, folder)} was made with another setup. "
                                "Move the old folder away, or use another folder.")
    return reference


# ---------------------------------------------------------------- all problems

def count_status(settled: list[Settled], status: str) -> int:
    return sum(one.status == status for one in settled)


def check_sources(problem: Problem, setup: dict[str, str]) -> None:
    """Raise SavedResultsError if a source file is not the same as at the start of the run.

    Each new container reads some of our files from disk again. So after a change, this problem may be made
    with other code than its setup says. Known limit: a file that is changed and changed back while one
    problem is busy is not noticed.
    """
    changed = [name for name, checksum in source_checksums().items() if checksum != setup[name]]
    if changed:
        raise SavedResultsError(f"{problem.task_id} was not saved, because our own code changed during the run: "
                                f"{', '.join(changed)}. Undo the change to continue, or use another folder.")


def run_all(problems: list[Problem], folder: Path = FOLDER) -> None:
    """Check, settle and save every problem that is not saved yet.

    Any error and Ctrl+C are passed on. It is an error too if our own source files change during the run, or
    if another run saves the busy problem first.
    The busy problem is then not saved. The finished ones stay saved, and the next run with the same setup
    continues.
    """
    setup = describe_setup()
    # This reads every saved file before anything runs, so one that cannot be used is found at once.
    unfinished = [problem for problem in problems if read_reference(problem, setup, folder) is None]
    for problem in unfinished:
        own_test = check_own_test(problem)
        # All inputs together, so that the shuffled runs mix easy and hidden ones.
        settled = settle_inputs(problem, problem.base_input + problem.plus_input)
        easy_count = len(problem.base_input)
        check_sources(problem, setup)       # just before saving, to notice a change at any time until now
        path = saved_path(problem.task_id, folder)
        if path.exists():
            raise SavedResultsError(f"{path} was saved by another run in the meantime, so it is not replaced. "
                                    "Use another folder for each run.")
        save_reference(Reference(problem.task_id, own_test, settled[:easy_count], settled[easy_count:]), setup, folder)
        # Print at once, to show progress.
        print(f"  {problem.task_id}: own test {own_test}, "
              f"{count_status(settled, 'kept')} of {len(settled)} inputs kept", flush=True)


def load_references(problems: list[Problem], folder: Path = FOLDER) -> list[Reference]:
    """Read the saved results of every problem, in the same order. All must be there, with one shared setup.

    That setup may be an old one, so this does not need Docker.
    """
    references = []
    first_setup = None
    for problem in problems:
        saved = read_saved(problem, folder)
        if saved is None:
            raise SavedResultsError(f"{problem.task_id} is not saved in {folder}. The run is not finished.")
        reference, setup = saved
        if not references:
            first_setup = setup
        if setup != first_setup:
            raise SavedResultsError(f"{problem.task_id} and {problems[0].task_id} in {folder} "
                                    "were saved with different setups.")
        references.append(reference)
    return references
