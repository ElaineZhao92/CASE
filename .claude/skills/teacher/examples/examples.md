# Problem-authoring templates (Step 2)

Read **only** the three `*_errors.md` reports — never the individual test prompts —
and author the allocated number of problems per benchmark. Each problem must target a
**specific pitfall** named in the report, not a broad topic.

Crucially, **match the style of the benchmark you are drilling** so the authored
problems land in the same distribution as the real test items. The three benchmarks
fall into two families:

| Family | Benchmarks | Prompt style | Test format (`test_type`) |
|--------|------------|--------------|---------------------------|
| **Algorithmic** | `apps`, `lcb` | Competitive / interview: a story, then `Input` / `Output` / `Examples`. Close to each other. | `stdin` (read stdin, print stdout) or `functional` (call a top-level function) |
| **Library / engineering** | `bcb` | A precise docstring-style spec: behaviour, `Args`, required output, and a fixed signature with imports. More rigorous. | `unittest` (a real `unittest.TestCase`) |

These map onto the grader's native test types in
[src/verl/grader.py](../../../../src/verl/grader.py). Self-verify every problem
(Step 3) before it goes into `claude_problems.json`.

## Output schema (per problem)

**All four `test_type`s are first-class** — author each benchmark in its NATIVE form
(`apps`→`stdin`, `lcb`→`stdin`/`functional`, `bcb`→`unittest`). `verify.py`
self-verifies every problem through the real training grader and writes its `test_type` +
`test_json`; `make_round_dataset.py` passes those straight through. There is no longer an
"assert-only" restriction.

You author **one dict per problem**, written out by hand (see *How to emit problems* below —
never via a generator script). For `stdin`/`functional` you give only the test `inputs` —
the verifier **auto-grounds the expected outputs by running your reference solution**, so
you never hand-write (and never get wrong) the outputs. Authoring dict:

```python
{
  "test_type": "stdin | functional | unittest | assert",
  "entry_point": "function_name_or_solve",      # bcb: always "task_func"
  "problem": "Full problem statement with examples.",
  "difficulty": "easy | medium | hard",
  "question_design_reasoning": "1–2 sentences: which benchmark pitfall this targets, and why.",
  "solutions": "REQUIRED — complete reference solution; outputs are grounded from it.",
  # ...plus ONE test source, by test_type:
  #   stdin       -> "inputs": ["<stdin str>", ...]      (outputs auto-captured from the program)
  #   functional  -> "inputs": [[arg1, arg2], ...]       (outputs auto-computed from ref(*args))
  #   assert      -> "calls":  ["fn(...)", ...]           (asserts auto-generated from ref evals)
  #   unittest    -> "test":   "<unittest.TestCase source>"
}
```

**Required on every problem** (all four types): `difficulty`, `question_design_reasoning`,
`solutions`. A problem without a reference solution that passes self-verify is dropped.

What ends up stored in `claude_problems.json` is the grounded grader `spec` under `test_json`:
- `stdin`      → `{"inputs": [str, ...], "outputs": [str, ...]}` — fed to stdin, stdout matched (float-tolerant).
- `functional` → `{"fn_name": str, "inputs": [[args], ...], "outputs": [expected, ...]}` — calls `fn_name(*args)`.
- `assert`     → `{"tests": "assert ...\nassert ...", "entry_point": str}` — asserts run after the solution.
- `unittest`   → `{"test": "<TestCase source>", "entry_point": str}` — exec'd then `unittest.main`.

(You may also supply a full `test_json` yourself instead of the convenience field; then no
grounding happens and it is used verbatim.)

---

## Template A — Algorithmic (APPS / LiveCodeBench)

APPS is entirely `stdin`; LCB mixes `stdin` (Codeforces-style) and `functional`
(LeetCode-style). Use these for the `apps` and `lcb` allocations.

### A1 — `stdin` (competitive style)

Prompt skeleton (mirrors the real APPS/LCB-codeforces prompts):

```
<one-paragraph problem story / definition>

-----Input-----
<format: how many lines, ranges, e.g. 1 <= n <= 1e5>

-----Output-----
<exactly what to print>

-----Examples-----
Input
<sample stdin>
Output
<sample stdout>
```

The solution is a **full program** that reads from stdin and prints to stdout.
`entry_point` is conventionally `"solve"` (not actually called for `stdin`). Give only
`inputs` — the verifier runs your program on each and captures stdout as the ground truth:

```python
{
  "test_type": "stdin",
  "entry_point": "solve",
  "problem": "You are given an array of n integers. In one move you may add 1 to any single element. Output the minimum number of moves to make the array strictly increasing.\n\n-----Input-----\nThe first line contains n (1 <= n <= 2*10^5).\nThe second line contains n integers a_i (1 <= a_i <= 10^9).\n\n-----Output-----\nPrint one integer — the minimum number of moves.\n\n-----Examples-----\nInput\n3\n1 1 1\nOutput\n3\n\nInput\n5\n1 2 3 4 5\nOutput\n0",
  "inputs": ["3\n1 1 1\n", "5\n1 2 3 4 5\n", "1\n5\n", "4\n5 1 1 1\n"],
  "difficulty": "medium",
  "question_design_reasoning": "Targets greedy array manipulation: maintain a strictly increasing sequence with minimal increments in O(n); naive resets overcount.",
  "solutions": "import sys\ndef solve():\n    data = sys.stdin.read().split()\n    if not data:\n        return\n    n = int(data[0])\n    a = [int(x) for x in data[1:n+1]]\n    moves = 0\n    for i in range(1, n):\n        if a[i] <= a[i-1]:\n            need = a[i-1] + 1\n            moves += need - a[i]\n            a[i] = need\n    print(moves)\nsolve()"
}
```

**Self-verify (Step 3)** is automatic: `verify.py` runs the reference *program*
once per `inputs` string, captures stdout as `outputs`, then re-grades with the training
grader (trailing-newline/whitespace-insensitive, float tolerance 1e-4). A program that
errors or is non-deterministic is dropped. Make sure the program reads stdin and prints —
and `import sys` if you use it (the reference runs as a standalone script).

### A2 — `functional` (LeetCode style)

A single top-level function with a clean signature; examples inline. Use when the skill
gap is about an algorithm, not I/O parsing. Give `inputs` as a list of **argument lists**
(`[[arg1, arg2], ...]`) — the verifier computes the expected outputs from `ref(*args)`:

```python
{
  "test_type": "functional",
  "entry_point": "max_subarray_after_one_deletion",
  "problem": "Given an integer array nums, return the maximum sum of a non-empty subarray, where you may delete at most one element from that subarray.\n\nExample 1: nums = [1,-2,0,3]  -> 4   (delete -2: [1,0,3])\nExample 2: nums = [1,-2,-2,3] -> 3\nExample 3: nums = [-1,-1,-1]   -> -1",
  "inputs": [[[1,-2,0,3]], [[1,-2,-2,3]], [[-1,-1,-1]]],
  "difficulty": "medium",
  "question_design_reasoning": "Targets the 'delete at most one element' variant of maximum-subarray: tracking only standard Kadane's state misses the one-deletion case (e.g. [1,-2,0,3] -> drop -2).",
  "solutions": "def max_subarray_after_one_deletion(nums):\n    no_del = nums[0]\n    one_del = nums[0]\n    best = nums[0]\n    for i in range(1, len(nums)):\n        one_del = max(no_del, one_del + nums[i])\n        no_del = max(nums[i], no_del + nums[i])\n        best = max(best, no_del, one_del)\n    return best"
}
```

### A3 — `assert` (when a clean function call is the natural test)

Give `calls` instead of `inputs`; the asserts are generated from evaluating each call
against your reference solution:

```python
{
  "test_type": "assert",
  "entry_point": "count_change_ways",
  "problem": "Given an amount and distinct coin denominations (unlimited supply), count the number of distinct combinations summing exactly to the amount.\n\nExample: count_change_ways(5, [1,2,5]) -> 4; count_change_ways(3, [2]) -> 0",
  "calls": ["count_change_ways(5, [1, 2, 5])", "count_change_ways(0, [1, 2])", "count_change_ways(3, [2])", "count_change_ways(10, [2, 5, 3, 6])"],
  "difficulty": "medium",
  "question_design_reasoning": "Unbounded-knapsack combination counting: amount-outer/coins-inner overcounts ordered sequences; coins-outer/amount-inner is correct.",
  "solutions": "def count_change_ways(amount, coins):\n    dp = [0] * (amount + 1)\n    dp[0] = 1\n    for c in coins:\n        for x in range(c, amount + 1):\n            dp[x] += dp[x - c]\n    return dp[amount]"
}
```

`scripts/verify.py` grounds the test (runs your `solutions` to capture stdout /
compute outputs / generate asserts), then self-verifies through the **real training
grader** and keeps only problems that score 1.0. Each kept record stores its own
`test_type` + grounded `test_json`, plus the human-facing `difficulty`,
`question_design_reasoning`, and `solutions` (not used in grading, kept for people to read).

---

## Template B — BigCodeBench (`unittest`)

BCB problems are **rigorous, library-using** tasks. The test is a real `unittest.TestCase`. Unlike the algorithmic benchmarks — which check a single return value against a fixed
answer — a BCB test probes the solution from several angles, so a solution that is
"roughly right" still fails. When authoring `bcb` problems, reproduce these traits:

- **Many independent test methods, not one assert.** Each `TestCase` has several
  `test_*` methods; *all* must pass. Partial correctness scores 0.
- **Type checks AND value checks.** Tests assert the return *type* (`assertIsInstance` —
  e.g. the result really is a `dict` / `float` / `DataFrame`) on top of asserting the
  value, so returning the right number in the wrong container fails.
- **Error-path assertions.** `assertRaises` checks that invalid inputs raise the
  *expected* exception — the function must validate inputs, not just handle happy paths.
- **Float tolerance where appropriate.** `assertAlmostEqual` is used for floating-point
  results, so author tolerant comparisons rather than exact equality on floats.
- **Determinism is enforced, not assumed.** Randomness is pinned with `seed(...)` or
  `unittest.mock.patch`, so the function must produce reproducible output under a fixed seed.
- **Fixtures and side effects.** Tests use `setUp` / `tearDown` and `tempfile` to set up
  and clean state, and may inspect produced files, DataFrames (`pandas`), arrays
  (`numpy`), or plot objects — not just the return value.
- **Edge cases are explicit.** Empty input, single element, negatives, and degenerate
  cases each get their own dedicated test method.

Concretely: write **5–8 test methods** per BCB problem, combine type + value + edge-case
+ (where relevant) error-path assertions, seed any randomness, and use
`assertAlmostEqual` for floats.

Mirror the real BCB prompt shape:

```
<imperative one/two-sentence description of what the function computes>
Args:
- <name> (<type>): <meaning>. <default if any>.
The function should output with:
    <return type>: <what it represents>.
You should write self-contained code starting with:
```
<imports>
def task_func(<signature>):
```
```

Conventions (from the real data): the function is named **`task_func`**, the prompt
states the exact imports and signature, and the test class is **`TestCases`**. The test
checks types (`assertIsInstance`), values (`assertEqual`, `assertAlmostEqual`), and edge
cases; for randomness it seeds (`from random import seed`) or patches.

Authoring dict — the `unittest.TestCase` source goes in the top-level `test` field:

````python
{
  "test_type": "unittest",
  "entry_point": "task_func",
  "problem": "Counts the frequency of each word in a string, ignoring case and punctuation, and returns the result as a dictionary sorted by descending count then ascending word.\nArgs:\n- text (str): The input text.\nThe function should output with:\n    dict: Mapping each lowercase word to its count.\nYou should write self-contained code starting with:\n```\nimport re\nfrom collections import Counter\ndef task_func(text):\n```",
  "difficulty": "easy",
  "question_design_reasoning": "Targets the BCB pitfall of returning an unsorted or wrong-typed result: the spec demands a dict ordered by descending count then ascending word, so a plain Counter (insertion order) passes value checks but fails the ordering test.",
  "test": "import unittest\nclass TestCases(unittest.TestCase):\n    def test_basic(self):\n        self.assertEqual(task_func('Hi, hi! Bye.'), {'hi': 2, 'bye': 1})\n    def test_case_insensitive(self):\n        self.assertEqual(task_func('Go GO go'), {'go': 3})\n    def test_empty(self):\n        self.assertEqual(task_func(''), {})\n    def test_type(self):\n        self.assertIsInstance(task_func('a a b'), dict)\n    def test_order(self):\n        self.assertEqual(list(task_func('b b a a c').keys()), ['a', 'b', 'c'])",
  "solutions": "import re\nfrom collections import Counter\ndef task_func(text):\n    words = re.findall(r'[a-z]+', text.lower())\n    counts = Counter(words)\n    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))"
}
````

**Self-verify (Step 3)** is automatic: the verifier exec's your `solutions`, then exec's the
`test` source and runs unittest via the grader's `unittest` branch; the problem is kept only
if there are no failures/errors. Keep all imports the test needs inside the prompt's
required-import set so the student's self-contained solution can satisfy them.

`unittest` (BCB) problems are graded under the dedicated **`bcb` conda env**, the same env used at evaluation — so plotting/visualization
and heavy-library BCB problems are fully supported and worth authoring.

---

## How to emit problems — one at a time, by hand

**Author every problem as a standalone item, conceived on its own.** Every dict on this
page is a *shape* reference — what fields a problem object must have. None of them is a
mold to instantiate N times. This is the most important rule here, and it is enforced in
the worker's task prompt (rule 5).

You are **forbidden** to:

- write a `gen_*.py` / `build_*.py` / `author.py` — any script that batch-instantiates
  problems through an `add(...)` helper, a loop, or a `PROBS` list;
- organise the work as "one section per report cluster, then enumerate N variants of it";
- emit two problems that share the same I/O shape + answer type + solution skeleton with
  only the parameters and nouns swapped (e.g. several "read n (and k) → print one number
  mod 1e9+7" counting problems). That is a mold, and it is the exact failure this rule
  exists to prevent.

Within a single report pitfall, consecutive problems must differ on **at least two** of:
{input format/shape, output/answer type, narrative domain, core algorithm, size regime}.
A report cluster is a *diagnosis*, not a template to enumerate — turn each pitfall into a
few genuinely different tasks. Prefer breadth of distinct shapes over hitting the exact
count; if you cannot make a problem meaningfully different, author fewer.

The mechanics, per batch of **at most 10** problems (one benchmark, one `test_type`):

1. Write `batch.json` — a JSON array of problem objects, **typed out literally**, each one
   thought through independently. Overwrite it each batch; it is scratch.
2. Append it to the draft, one object per line:
   ```bash
   python3 -c "import json; [print(json.dumps(o, ensure_ascii=False)) for o in json.load(open('batch.json'))]" >> problems.draft.jsonl
   ```
3. Repeat until each benchmark hits its budget, then run `verify.py` on the draft **once**,
   at the very end.

Verify only catches problems that are *wrong*. It cannot catch problems that are
*repetitive* — ten clones of one mold pass verification at 100% and teach the student
almost nothing. Diversity is your responsibility, not the verifier's.

(`verify.py` also accepts a `.py` file defining a `PROBS` list. That path exists for
manually debugging a single problem; it is **not** an authoring pattern and must not be
used to produce a batch.)

---

## Design guidelines (all families)

Each authored problem should:
- Target a concrete pitfall / sub-variant from the corresponding benchmark's error report.
- Use the **family's native style** (algorithmic story+I/O for apps/lcb; precise spec +
  unittest for bcb).
- Include 3–5 worked examples / test cases covering edge cases.
- Be solvable in ~10–30 lines (apps/lcb) or a focused library routine (bcb).
- Vary in difficulty: roughly ~30% easy, ~50% medium, ~20% hard.

Avoid:
- **Variant-cloning / molds** — no two problems sharing the same I/O shape, answer type and
  solution skeleton with only parameters swapped. See *How to emit problems* above: this is
  the failure mode that most degrades a round, and the verifier cannot detect it.
- **Duplicates** — track what prior rounds covered (check memory).
- **Trivial stdlib calls** — the student must implement logic, not just call `sorted()`
  (bcb is the exception: realistic library use is the point, but the core logic must be authored).
- **Ambiguous specs** — examples/tests must fully determine expected behaviour.
- **Multi-function problems** — one `entry_point` per problem.
- **Test-set paraphrases** — derive from skill-gap *categories*, never individual prompts.

Test-construction tips:
- `stdin`: include edge inputs (n=1, empty, max bounds, negatives); ensure deterministic output.
- `functional`/`assert`: 3–5 diverse calls; avoid huge outputs; deterministic list order.
- `unittest`: seed or patch all randomness; assert types *and* values; cover empty/single/degenerate inputs.

---

## Pipeline note

All four test types are plumbed end-to-end. `scripts/verify.py` writes each
problem's own `test_type` + grounded `test_json`, and `src/verl/make_round_dataset.py`
passes them straight through to training (`stdin` prompts stay full-program; `functional` /
`assert` get an "Implement the function" suffix; `unittest` keeps the spec prompt). Legacy
`claude_problems.json` files that carry only `tests` (no `test_type`) still work — the
builder falls back to the `assert` shape for them.
