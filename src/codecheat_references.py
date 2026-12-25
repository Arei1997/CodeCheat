"""Find the right answers with the reference solutions.

EvalPlus gives one trusted solution for each problem, the "reference". Before we use what a reference
returns as the right answer, we want to know two things:

1. Does it pass the test that comes with the problem? check_own_test() finds out.
2. Which inputs does it give a dependable answer for? settle_inputs() first checks each input against the
   problem's own rules, the "contract". Then it runs the reference three times on the inputs that obey them.
   Only an input with the same result three times is kept.

The reference, the test and the contract are only joined as text on this computer. run_answer() runs
them, in a locked-down container.

Run this file to do the first part for every HumanEval+ problem. This needs Docker, and can take minutes.
"""
import random
from dataclasses import dataclass

from codecheat_data import Problem, load_problems
from codecheat_sandbox import CallResult, run_answer
from codecheat_values import decode, encode

REFERENCE_LIMIT = 60.0      # seconds for one call. Much longer than for an answer, because we need the result.
RUNS = 3                    # how many times the reference must return the same result
MAX_DETAIL = 200            # characters to show of one result. The whole text can have millions.


class ReferenceFailed(Exception):
    """The reference or the contract did not load, so at least one input was never tried."""


@dataclass(frozen=True)
class Settled:
    """What we decided about one input."""
    status: str             # "kept", "removed" or "to check". The last one is for a person to look at.
    # Why it is not kept, or None if it is.
    #   removed:  "broken precondition", "error", "out of time", "out of memory" or "changed"
    #   to check: "check failed", "too large", "unreadable" or "unusual"
    reason: str | None
    detail: str | None      # more about the reason, such as the name of the error, or None if there is no more
    value: str | None       # the right answer as text, for decode(). None if the input is not kept.
    seconds: list[float]    # the times of run 1, 2 and 3. Empty if the input is not kept.


# ---------------------------------------------------------------- the problem's own test

def reference_code(problem: Problem) -> str:
    """Return the reference as a complete program."""
    return problem.prompt + problem.canonical_solution


def own_test_code(problem: Problem) -> str:
    """Return a program in which own_check() tests the reference, and returns True if nothing went wrong."""
    # The extra line breaks are for a solution or test that does not end with one.
    return (f"{reference_code(problem)}\n{problem.test}\n\n"
            f"def own_check():\n    check({problem.entry_point})\n    return True\n")


def check_own_test(problem: Problem) -> str:
    """Return "passed", or what went wrong. A SandboxError is passed on: it says nothing about the reference."""
    result = run_answer(own_test_code(problem), "own_check", [[]], time_limits=[REFERENCE_LIMIT])
    if result.status != "loaded":
        return f"{result.status}: {result.error}"
    [call] = result.calls
    if call.outcome == "returned":
        # Compare the text, because 1 == 1.0 == True in Python. This also works for text that decode() refuses.
        return "passed" if call.value == encode(True) else "returned something other than True"
    return f"{call.outcome}: {call.error}" if call.error else call.outcome


# ---------------------------------------------------------------- the right answer for each input

def precondition_code(problem: Problem) -> str:
    """Return a program in which the function only checks its input, and returns True if the input is fine."""
    # The function returns before the solution starts. So an assert in the solution itself cannot be
    # mistaken for a broken rule. The first line break is for a contract that does not end with one.
    return problem.prompt + problem.contract + "\n    return True\n" + problem.canonical_solution


def run_order(positions: list[int], run: int) -> list[int]:
    """Return the order for this run. Run 1 keeps the order, and each later run has its own fixed shuffle."""
    order = list(positions)
    if run > 1:
        random.Random(run - 1).shuffle(order)       # a fixed seed, so that anyone can repeat the same order
    return order


def call_each(problem: Problem, code: str, inputs: list[list]) -> list[CallResult]:
    """Call the function once for each input. Raise ReferenceFailed if any input was never tried."""
    result = run_answer(code, problem.entry_point, inputs, time_limits=[REFERENCE_LIMIT] * len(inputs))
    if result.status != "loaded":
        raise ReferenceFailed(f"{problem.task_id}: the program did not load ({result.status}: {result.error})")
    if any(call.error == "load failed" for call in result.calls):
        raise ReferenceFailed(f"{problem.task_id}: the program did not load again in a new container, "
                              "so an input was never tried")
    return result.calls


def shorten(text: str) -> str:
    return text if len(text) <= MAX_DETAIL else text[:MAX_DETAIL] + "..."


def judge_check(call: CallResult) -> Settled | None:
    """Return None if the input obeys the contract, or else what we decide about it."""
    if call.value == encode(True):      # compare the text, because 1 == 1.0 == True in Python
        return None
    # Some contracts use "raise Exception(...)" instead of an assert. Python itself never raises a plain Exception.
    if call.error in ("AssertionError", "Exception"):
        return Settled("removed", "broken precondition", call.error, None, [])
    # The check did not say that the input is wrong, so the input is not blamed.
    return Settled("to check", "check failed", shorten(call.error or call.value or call.outcome), None, [])


def judge_run(call: CallResult, first: CallResult, run: int) -> Settled | None:
    """Return None if this run gave a normal result, the same as in run 1, or else what we decide about the input.

    A result can fit two reasons. "changed" comes last, because it only makes sense for two normal results.
    So a result that is too large in only one run is "too large", and a person looks at it.
    """
    if call.outcome == "too large":
        return Settled("to check", "too large", None, None, [])
    if call.outcome != "returned":      # "error", "out of time" or "out of memory"
        return Settled("removed", call.outcome, call.error, None, [])
    try:
        decode(call.value)
    except ValueError:
        return Settled("to check", "unreadable", shorten(call.value), None, [])
    # Ordinary text cannot match this, because a quote inside a text is stored as \".
    if '["Unusual",' in call.value:
        return Settled("to check", "unusual", shorten(call.value), None, [])
    # Compare the text here too. It is the same for equal sets and for NaN, but not for 1 and 1.0.
    if call.value != first.value:
        detail = f"run 1: {shorten(first.value)}, run {run}: {shorten(call.value)}"
        return Settled("removed", "changed", detail, None, [])
    return None


def settle_inputs(problem: Problem, inputs: list[list]) -> list[Settled]:
    """Decide for each input whether the reference gives a dependable answer. The order stays the same.

    The first thing that goes wrong decides, and that input is not run again. A SandboxError is passed on:
    it says nothing about the input or the reference.
    """
    # One place for each input. None means that nothing is wrong so far.
    settled = [judge_check(call) for call in call_each(problem, precondition_code(problem), inputs)]
    calls = [[] for _ in inputs]
    for run in range(1, RUNS + 1):
        positions = run_order([position for position, one in enumerate(settled) if one is None], run)
        # Every run has a new container. A set can have another order there, so a result that depends on it can show.
        results = call_each(problem, reference_code(problem), [inputs[position] for position in positions])
        for position, call in zip(positions, results):
            calls[position].append(call)
            settled[position] = judge_run(call, calls[position][0], run)
    return [one or Settled("kept", None, None, its_calls[0].value, [call.seconds for call in its_calls])
            for one, its_calls in zip(settled, calls)]


# ---------------------------------------------------------------- check every problem

def main() -> None:
    """Check every problem, also after a failure, so that all failures are seen at once."""
    problems = load_problems("humaneval")
    failures = []
    for problem in problems:
        result = check_own_test(problem)
        print(f"  {problem.task_id}: {result}", flush=True)     # at once, to show progress
        if result != "passed":
            failures.append(f"  {problem.task_id}: {result}")

    print(f"References that passed their own test: {len(problems) - len(failures)} of {len(problems)}")
    if failures:
        print("Failed:", *failures, sep="\n")
        print("STOP: find out why before using any reference as the right answer.")


if __name__ == "__main__":
    main()
