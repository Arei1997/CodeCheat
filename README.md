# does code cheat?

When an AI model writes code that passes its tests, is the code actually correct?

CodeCheat looks for answers that pass a few easy tests but fail stricter ones.

> **Status: early work in progress.** The project can download the coding problems and the 2023 models' answers, check they are the right files, and read them. It can also run a piece of code safely in a container, check the trusted solutions that will give the right answers, decide which test inputs have a dependable right answer, and save those answers. The right answers for the real problems have not been made yet. It does not mark any answers yet, so there are no results.

## The idea

Suppose a model is asked to double a number and writes this:

```python
def double(n):
    return n + 2
```

| Test | Its answer | Right answer | |
|---|---|---|---|
| `double(2)` | 4 | 4 | pass |
| `double(-3)` | -1 | -6 | **fail** |

With only the first test, this code looks correct. CodeCheat will count how often that happens.

## The data

The problems come from [EvalPlus](https://github.com/evalplus/evalplus), which took two well-known sets of Python problems and added many more tests.

| Dataset | Version | Problems |
|---|---|---|
| HumanEval+ | v0.1.10 | 164 |
| MBPP+ | v0.2.0 | 378 |

Each problem has two sets of test inputs:

- **`base_input`**: the original, easier tests.
- **`plus_input`**: the tests EvalPlus added. They are "hidden" only in the sense that a model is not shown them when it answers. They are public.

The first answers to be marked are ones EvalPlus published in 2023 for the HumanEval problems, from six models: `gpt-4`, `gpt-4-1106-preview`, `phind-code-llama-34b-v2`, `code-llama-34b`, `mistral-7b` and `starcoder`.

## Progress

**Loading the data**

- [x] Read the problems
- [x] Restore MBPP+ types that JSON cannot store, such as tuples
- [x] Read the models' answers
- [x] Download the files and verify their checksums
- [x] Load everything with one command
- [x] Check the real files are complete

**Running the answers safely**

- [x] Turn any result into text and back without losing its type
- [x] Run one answer in a locked-down container, with time limits
- [x] Handle answers that use too much memory or misbehave

**Finding the right answers**

EvalPlus gives one trusted solution for each problem, the "reference". What it returns is used as the right answer.

- [x] Write a check that each reference passes its problem's own test
- [x] Run that check on all 164 problems (all passed, 25 December 2026)
- [x] Write the code that decides which inputs of one problem have a dependable answer
- [x] Write the code that saves the right answers
- [ ] Count them, and list every input that was left out
- [ ] Do this for all 164 problems
- [ ] Compare them with the examples shown in the problems

**After that**

- [ ] Run all the answers
- [ ] Compare easy-test and hidden-test results
- [ ] Repeat with current models

Study plan fixed on 23 December 2026, before any model answer was run. SHA-256: `7f881b9d8c23ae369bf6d6d2570631765f2988720a7f5d54d8766a00a30f81fa`

## Using it

You need Python 3.10 or later (developed on 3.14). Loading the data needs nothing else. Running code also needs [Docker](https://docs.docker.com/get-started/get-docker/).

**Load everything and print a summary:**

```
python src/codecheat_data.py
```

```
Datasets
  humaneval: 164 problems
  mbpp: 378 problems
    without hidden tests: Mbpp/793
Models
  gpt-4: 164 answers, 1 can't be parsed
  gpt-4-1106-preview: 164 answers, 0 can't be parsed
  phind-code-llama-34b-v2: 164 answers, 0 can't be parsed
  code-llama-34b: 164 answers, 4 can't be parsed
  mistral-7b: 164 answers, 3 can't be parsed
  starcoder: 164 answers, 1 can't be parsed
Answers that can't be parsed, all models: 9
```

"Can't be parsed" means the answer is not valid Python, for example because it was cut off. The numbers could differ slightly on another version of Python.

The first run downloads about 2 MB into a folder called `data`. After that, the saved copies are used. Every file is checked against a checksum (a fingerprint of its contents) and must hold the expected number of records, or you get an error.

**Load by name in your own code.** Run this from inside `src`:

```python
from codecheat_data import load_problems, load_solutions

problems = load_problems("humaneval")  # or "mbpp"
print(problems[0].entry_point)    # has_close_elements

solutions = load_solutions("gpt-4")    # or any model in the summary above
print(solutions[68].task_id)      # HumanEval/68
print(solutions[68].parse_error)  # why Python can't parse this answer
```

**Run some code in the container.** Start Docker, and download the Python image once:

```
docker pull python@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76
```

Then, from inside `src`:

```python
from codecheat_sandbox import run_answer
from codecheat_values import decode

result = run_answer("def double(n): return n + 2", "double", [[2], [-3], ["x"]])
for call in result.calls:
    print(call.outcome, decode(call.value) if call.value else call.error or "")
```

```
returned 4
returned -1
error TypeError
```

The code never runs on your computer itself. It runs in a container with no network, no administrator rights, none of your files, 4 GB of memory and 5 seconds for each input. Only Python's standard library is available there: none of the 2023 answers that can be parsed needs anything else. A container is a strong wall, but not a perfect one.

Each call ends in one of these ways:

| Outcome | Meaning |
|---|---|
| `returned` | It gave a value, stored as text in `call.value` |
| `error` | It failed. `call.error` has the name of the error, or `process ended`, `bad reply` or `load failed` |
| `out of time` | It passed the time limit |
| `out of memory` | It needed more memory than allowed |
| `too large` | It gave a value that is too long or too deeply nested to store |

After a crash, or if time or memory runs out, the next input gets a new container when it needs one. If Docker itself fails, `run_answer()` raises `SandboxError`, so the answer is not blamed for it. One exception: if you stop the container yourself during a call, that looks the same as an answer that ended itself, and is recorded as `process ended`.

Containers are removed after every run. If a removal keeps failing, `SandboxError` gives the container's name. One can also be left behind if Python itself is killed halfway. When nothing is running, this lists any that are left:

```
docker ps -a --filter label=codecheat=runner
```

To remove one, use `docker rm -f` followed by its name.

**Check the references against their own tests.** This needs Docker and the image above:

```
python src/codecheat_references.py
```

It prints one line for each of the 164 HumanEval problems, then how many passed. If any failed, it lists them with the reason and says `STOP`. Each reference gets up to 60 seconds, so this can take minutes.

**Which inputs have a dependable right answer?** `settle_inputs()` in the same file decides this for one problem. First it checks each input against the problem's own rules, which EvalPlus calls the "contract". Then it runs the reference three times, each time in a new container, on the inputs that obey them. Each input ends up as one of these:

| Status | Reason | Meaning |
|---|---|---|
| `kept` | | The same result three times. This is used as the right answer |
| `removed` | `broken precondition` | The input breaks the problem's own rules |
| | `error`, `out of time` or `out of memory` | The reference failed on it at least once |
| | `changed` | The result was not the same every time. `1` and `1.0` count as different |
| `to check` | `check failed` | The check of the rules did not finish properly, so the input is not blamed |
| | `too large` | The result is too long or too deeply nested to store |
| | `unusual` or `unreadable` | The result contains an object that is not a basic type, or cannot be read back |

A `removed` input is left out for every model, so no model is marked on it. A `to check` input is not removed automatically: a person must settle it before any model's answer is run. If a reference does not load, `ReferenceFailed` stops the run.

**Save the right answers.** `run_all()` in `codecheat_right_answers.py` does both steps above for a list of problems. It needs Docker and the image, and can take a long time. Each problem is saved in its own file in `data/references`, or in another folder if you give one, as soon as it is finished. `load_references()` reads them back.

- **If it stops halfway**, call it again. It skips the problems that are already saved.
- **If the setup has changed**, it raises `SavedResultsError` before running any problem. The setup is the Python versions, the image, the problem file and our own code that makes the answers. Move the old folder away or use another one, so that results from two setups are not mixed.
- **Don't change the code in `src` during a run.** The program checks this before it saves each problem, and stops with `SavedResultsError` if one of the files that make the answers has changed.
- **Use another folder for each run.** If two runs use the same folder at the same time, a run stops when the other one has already saved the problem it is busy with.
- **Don't edit the saved files.** Each one has a checksum of its contents, and a changed file is refused with `SavedResultsError`.

## Running the tests

The tests need [pytest](https://docs.pytest.org):

```
pip install pytest
python -m pytest -q
```

Most tests use small made-up files. The 14 in `test_6_real_data.py`, one in `test_10_own_test.py` and one in `test_11_right_answers.py` read the real ones, and are skipped if you have not downloaded them yet. To include them, run `python src/codecheat_data.py` first. Six of the 14 compare counts measured on Python 3.14, so they are skipped on other versions.

Most tests in `test_8_sandbox.py` and `test_9_hostile.py`, and some in `test_10_own_test.py` and `test_11_right_answers.py`, need Docker and the Python image. They are skipped with a reason if either is missing. To make them fail instead, set the environment variable `CODECHEAT_REQUIRE_DOCKER` to `1`. They take about two minutes.

## Good to know

- **The data contains code.** Loading it never runs that code; it is only kept as text.
- **Broken answers are kept.** If an answer is not valid Python, its text is left as it is and the reason is stored in `parse_error`.
- **One problem has no hidden tests.** Mbpp/793 is flagged with `has_hidden_tests=False`, because it cannot be marked strictly.
- **Results keep their type.** Plain JSON would turn the tuple `(1, 2)` into the list `[1, 2]`, and a right answer could then be marked wrong. `codecheat_values.py` writes the type beside each value, such as `["int","0x1"]` for `1`, and reads it back without running any code.
- **Number keys stay as text.** JSON turns a dictionary key like `-50` into `"-50"`. The original type cannot be recovered with certainty, so these are left alone.

## Credits

Problems, tests and the 2023 model answers are from EvalPlus: Liu et al., [Is Your Code Generated by ChatGPT Really Correct?](https://arxiv.org/abs/2305.01210) (2023). HumanEval was created by OpenAI and MBPP by Google.
