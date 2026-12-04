# Data schemas & formats

All paths are relative to the repo root `path_to_project`. Replace `{YOUR_EXP_ID}` with the experiment id (e.g. `code0`) and `XX` / `YY` with zero-padded round numbers.

## Per-round directory layout

```
workdir/{YOUR_EXP_ID}/rounds/round_XX/
  failures.json          ← written at END of round_XX by eval_suite.py   (TEACHER INPUT)
  apps_errors.md         ← written by Claude AFTER reading failures.json (INTERMEDIATE)
  lcb_errors.md          ← written by Claude AFTER reading failures.json (INTERMEDIATE)
  bcb_errors.md          ← written by Claude AFTER reading failures.json (INTERMEDIATE)
  claude_problems.json   ← written by Claude BEFORE round_XX+1 starts    (TEACHER OUTPUT)
  selected.json          ← dataset problems chosen for this round
workdir/{YOUR_EXP_ID}/results.tsv  ← one row per round: apps / lcb / bcb / code_score
```

## `failures.json` — INPUT (written by eval_suite.py)

```json
{
  "apps": {
    "n_eval": 150,
    "n_failures": 73,
    "problems": [
      {
        "id": "apps_test/12345",
        "source": "apps_test",
        "difficulty": "interview",
        "prompt": "<problem statement, truncated to 800 chars>"
      }
    ]
  },
  "lcb": { "n_eval": 150, "n_failures": 45, "problems": [ ... ] },
  "bcb": { "n_eval": 150, "n_failures": 62, "problems": [ ... ] }
}
```

Each entry is a **test-set** problem the student got wrong. There is **no ground
truth** — only the problem prompt, difficulty, and benchmark source.

## `{benchmark}_errors.md` — INTERMEDIATE (written by Claude)

Three files: `apps_errors.md`, `lcb_errors.md`, `bcb_errors.md`. Each follows this
structure:

```markdown
# {BENCHMARK} Error Analysis — Round XX

**Failures: N / M evaluated**

---

## Cluster 1: {Algorithm Family} — {Specific Failure Mode}

**Patterns observed**: [2–3 sentences describing the *types* of problems that appeared,
without quoting the actual test prompts. Focus on the algorithmic shape, not the story.]

**Root cause**: [Why does the student fail here? Conceptual gap (wrong recurrence),
implementation gap (off-by-one, wrong base case), or reasoning gap (misidentifying
which algorithm applies)?]

**Key pitfalls**:
- [Concrete mistake #1, e.g. "initializes dp[0]=0 when 0-indexed semantics require dp[0]=1"]
- [Concrete mistake #2]
- [Edge case the student systematically misses]

**What to drill**: [Specific sub-variants that would expose and fix this weakness]

---

## Cluster 2: {Algorithm Family} — {Specific Failure Mode}

...

---

## Overall Assessment

[2–3 sentences synthesising the round: which skill area is weakest, whether failures
are concentrated or spread, and the single highest-leverage drill target.]
```

**Sanitisation rule (apply to every sentence before saving):**
- Name algorithm families and mistake types, never problem domains or stories.
- After writing each cluster, re-read it: if removing all domain-specific nouns
  (items, flights, coins, customers, nodes, etc.) changes the meaning, the
  description is too domain-specific — rewrite to be domain-agnostic.
- The error report should be plausible as a diagnosis of *any* set of similar
  algorithmic problems, not traceable back to a specific benchmark item.

Write as many clusters as the data supports (typically 4–8 per benchmark). Aim for
**depth over breadth** — a cluster with shallow bullets is less useful than one that
precisely names the mistake and explains why the student makes it.

## `claude_problems.json` — OUTPUT

```json
[
  {
    "entry_point": "function_name",
    "problem": "Full problem description with examples.",
    "tests": "assert function_name(arg1, arg2) == expected\nassert function_name(...) == ..."
  }
]
```

**~200 problems per round**, dynamically allocated across benchmarks. The grader
concatenates the `entry_point` implementation with `tests` and executes — so tests
must be plain `assert` statements, no imports needed.

This is the `assert` form that `make_round_dataset.py` ingests today. For authoring
problems that match each benchmark's *native* style — `stdin`/`functional` for
APPS/LCB and `unittest` for BigCodeBench (all four are supported by
[grader.py](../../../../src/verl/grader.py)) — see the per-benchmark templates in
[../examples/examples.md](../examples/examples.md).

## `results.tsv` columns

Written automatically by `eval_suite.py` at the end of every round (alongside `best.json`);
the teacher agent never writes it — there is no record step.

```
round | apps | lcb | bcb | code_score | init_from | status | best_round
```

- `status=best` — this round's adapter is currently the best checkpoint.
- `status=discard` — reverted to `best_round`'s adapter for the next round.
