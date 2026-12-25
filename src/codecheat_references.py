"""Check that each reference solution passes the problem's own test.

EvalPlus gives one trusted solution for each problem, the "reference". Before we use what a reference
returns as the right answer, we want to know that it passes the test that comes with the problem.

The reference and the test are only joined as text on this computer. run_answer() runs them, in a
locked-down container.

Run this file to check every HumanEval+ problem. This needs Docker, and can take minutes.
"""
from codecheat_data import Problem, load_problems
from codecheat_sandbox import run_answer
from codecheat_values import encode

REFERENCE_LIMIT = 60.0      # seconds for one call. Much longer than for an answer, because we need the result.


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
