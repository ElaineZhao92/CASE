---
name: teacher
description: >-
  Teacher-guided adaptive curriculum loop for on-policy post-training, supporting Claude-Opus-5, GPT-5.6 Sol, and Kimi-K3 as interchangeable teacher models. A persistent monitor tracks round artifacts and emits one of three events (NEED_ANALYSIS / NEED_PROBLEMS / NEED_LAUNCH), corresponding to analyzing student failures, generating and self-verifying targeted training problems, or launching the next training round. Each completed round produces new evaluation artifacts that determine the next stage of the loop, and the process continues until MAX_ROUND is reached.
  Trigger when the monitor fires an event, or when the user asks to start/continue/
  monitor the teacher loop.
---

# teacher — teacher-guided curriculum, Claude Code as the teacher

A tool-using **student** (Qwen3.5-9B) solves code/math tasks. The training problems are **not a fixed dataset**: *you* (Claude Code) are the **teacher**. Each round you analyse the student's test-set failures, author **targeted** new problems that drill exactly those weaknesses, and the student is trained via GRPO on its own grounded-scored rollouts.

### Two modules — keep them separate

1. **Claude Code agent (the orchestrator)** — this skill, driven by the main CLI + the monitor. It analyses failures into sanitised error reports (Fn 1), spawns the SDK worker to author problems (Fn 2), and launches GRPO training (Fn 3). The launched round trains, evaluates, and writes `failures.json` / `results.tsv` / `best.json` itself (auto chain/revert), so there is **no separate record step**.
2. **The authoring worker ([scripts/claude_code_agent.py](scripts/claude_code_agent.py),
   Claude Code SDK by default, or `--backend openai` / `--backend kimi`)** — an **isolated** worker the agent spawns. It only ever receives the parameters the agent passes it — the three **sanitised** error-report paths, the examples-template path, and the per-benchmark count — authors + self-verifies problems in its own context, and writes `claude_problems.json`. **It must never see `failures.json`** (which holds the held-out validation problems): turning failures into category-level reports is the agent's job, so the worker only ever drills sanitised categories. This is the anti-leak boundary.

### One full round = the loop

```
LAUNCH a round (Fn 3)
  -> run_round_mix.sh trains + evaluates + writes round_XX/{failures.json,
     a results.tsv row, best.json}, and auto chain/reverts the init model
  -> ANALYSE round_XX/failures.json -> {apps,lcb,bcb}_errors.md      (Fn 1, sanitised)
  -> AUTHOR via the SDK worker      -> round_YY/claude_problems.json  (Fn 2)
  -> loop for round_YY, until MAX_ROUND rounds have evaluated
```

- **Teacher-guided curriculum**: the *distribution* of problems is induced by
  the student's own benchmark mistakes; the teacher supplies the learning target.
- **Auto research**: the agent drives the loop across turns in full auto mode; the training
  script keeps/reverts adapters automatically (via `results.tsv` / `best.json`), and the loop
  runs to a fixed **MAX_ROUND**.

Throughout, replace `{YOUR_EXP_ID}` with the real experiment id (e.g. `code0`)
and `XX` / `YY` with zero-padded round numbers (e.g. `00`, `01`).

## Bundled resources

The skill is one **orchestrator** (the monitor) driving **three functions**. Each
file below belongs to the orchestrator or to a specific function:

| Role | File | What it holds |
|------|------|---------------|
| Orchestrator | [scripts/monitor.sh](scripts/monitor.sh) | Persistent state machine; emits the next-due event (`NEED_ANALYSIS` / `NEED_PROBLEMS` / `NEED_LAUNCH`), or `DONE` after MAX_ROUND |
| Fn 1 · Analyse | [references/reference.md](references/reference.md) | Schemas: `failures.json` (input) and the `{benchmark}_errors.md` error-report format + sanitisation rule |
| Fn 2 · Author & verify | [scripts/claude_code_agent.py](scripts/claude_code_agent.py) | The isolated authoring worker (entrypoint for **all** backends) — inputs = 3 sanitised reports + template + count; no `failures.json` access (creds from `.env`) |
| Fn 2 · Author & verify | [scripts/openai_agent.py](scripts/openai_agent.py) | `--backend openai`: the same authoring task against an **OpenAI-compatible** endpoint (GPT/Gemini/…), for when the Claude route is unavailable or you want a different teacher |
| Fn 2 · Author & verify | [scripts/kimi_agent.py](scripts/kimi_agent.py) | `--backend kimi`: the same task with **Kimi/Moonshot** as the teacher (`KIMI_API_*`); reuses the OpenAI loop, own creds + model ids |
| Fn 2 · Author & verify | [examples/examples.md](examples/examples.md) | Problem-authoring template: the required dict shape per `test_type`, per-benchmark styles, worked examples |
| Fn 2 · Author & verify | [scripts/allocate.py](scripts/allocate.py) | Dynamic 200-problem budget allocation across benchmarks |
| Fn 2 · Author & verify | [scripts/verify.py](scripts/verify.py) | Self-verification + writer for `claude_problems.json` |
| Fn 3 · Launch | [resources/resources.md](resources/resources.md) | Repo training scripts, launch environment, how to start round 0 |
| Reference | [references/reference.md](references/reference.md) | `results.tsv` columns + `best` / `discard` semantics (written automatically by `eval_suite.py`) |

---

## The orchestrator — monitor state machine

One round of the loop runs in distinct **phases**, each leaving a persisted artifact
in the round directory. The monitor reads those artifacts every 20 s, locates the
**frontier round `XX`** (the highest round with a `failures.json`) and its successor
`YY = XX+1`, and emits **exactly one event** for whichever function is the next due
action. You run that function; the artifact it writes moves the machine to the next
state on the following tick.

Launch it as a **background task via the `Monitor` tool** (each stdout line becomes a
notification):

```bash
bash .claude/skills/teacher/scripts/monitor.sh {YOUR_EXP_ID} 5    # 5 = MAX_ROUND (default)
```

### State → event → function

| Detected state (frontier `XX`, next `YY`) | Event emitted | Run |
|---|---|---|
| `round_XX/failures.json` exists, `{apps,lcb,bcb}_errors.md` in `round_XX` incomplete | `NEED_ANALYSIS from=round_XX next=round_YY apps_fail=… lcb_fail=… bcb_fail=…` | **Fn 1 — Analyse** |
| error reports complete, `round_YY/claude_problems.json` missing | `NEED_PROBLEMS from=round_XX next=round_YY backend=… [model=…]` | **Fn 2 — Author & verify** |
| problems written, `round_YY` not training, `round_YY/failures.json` absent | `NEED_LAUNCH round=round_YY` | **Fn 3 — Launch** |
| `XX` is the last round (`XX ≥ MAX_ROUND-1`) and has evaluated | `DONE` (monitor exits) | stop — round budget reached |
| `round_YY` training, or `round_YY/failures.json` present | *(silent)* | wait — frontier advances to `YY` |

Bootstrap: before any round has finished, the monitor emits `NEED_LAUNCH
round=round_00` (round 0 needs no `claude_problems.json`). The loop runs until **MAX_ROUND**
rounds have evaluated (`bash monitor.sh <EXP> [MAX_ROUND]`, default 5), then emits `DONE`
and exits; you can also stop early with `touch workdir/{YOUR_EXP_ID}/STOP`. Duplicate events
while a function is mid-flight are **normal** — every function is idempotent and you re-check
state before acting.

---

## The three functions

### Fn 1 — Analyse failures → error reports  (event `NEED_ANALYSIS`)

1. Read `workdir/{YOUR_EXP_ID}/rounds/round_XX/failures.json` (schema in
   [references/reference.md](references/reference.md)). Each entry is a **test-set**
   problem the student got wrong — prompt, difficulty, benchmark source, **no ground truth**.
2. For **each benchmark** (`apps`, `lcb`, `bcb`) independently: read all prompts, group
   them into **skill clusters** (problems that failed for the same underlying reason),
   and for each cluster diagnose *why* the student fails:
   - **Conceptual gap** — wrong algorithm/invariant/recurrence
   - **Implementation gap** — off-by-one, wrong base case, overflow, wrong data structure
   - **Reasoning gap** — misreads the problem, fails to recognise the algorithmic shape
   - **Edge-case gap** — breaks on empty / single element / n=0 / negatives / duplicates
3. Write three files — `apps_errors.md`, `lcb_errors.md`, `bcb_errors.md` — in
   `round_XX/`, following the format and **sanitisation rule** in
   [references/reference.md](references/reference.md). Aim for **4–8 clusters per file**
   with genuine diagnostic depth (what broke, why, what to drill).

**Critical — this is the anti-leak boundary.** Fn 1 is done by the **agent** (you), because
only the agent is allowed to read `failures.json`. The three sanitised `*_errors.md` reports
are the **only** thing handed to the Fn 2 SDK worker, so they must follow the
**sanitisation rule** in [references/reference.md](references/reference.md): describe
failure *categories*, never copy an individual held-out test prompt. Get this right here and
the worker physically cannot leak test items, because it never sees them.

### Fn 2 — Spawn the SDK worker to author problems → `claude_problems.json`  (event `NEED_PROBLEMS`)

Authoring is done by the **isolated authoring worker**
([scripts/claude_code_agent.py](scripts/claude_code_agent.py)) — never inline (that burns
tokens) and never with `failures.json` access. You hand it only the three sanitised report
paths, the examples template, and the per-benchmark count; it authors + self-verifies in its
own context and writes `claude_problems.json`. Only a short summary returns here.

The worker has **three interchangeable backends** (same prompt, same draft/verify pipeline —
only the model behind it changes): the default `claude-code` one (`claude-agent-sdk` → the
AWS Claude API), `--backend openai`
([scripts/openai_agent.py](scripts/openai_agent.py)), which runs the identical task against
an OpenAI-compatible endpoint, and `--backend kimi`
([scripts/kimi_agent.py](scripts/kimi_agent.py)) for Kimi/Moonshot. Use an API variant when
the Claude route is down/rate limited, or deliberately, to author with a different teacher model.

**Which backend an experiment uses is pinned at launch, not decided here.** The round-0
`run_round_mix.sh` command takes `TEACHER_BACKEND=claude-code|openai|kimi` (+ optional
`TEACHER_MODEL=<id>`) and records it in `workdir/{YOUR_EXP_ID}/teacher.env`; every later
round reuses that pin, so the whole experiment has ONE teacher. The monitor reads it back
and names it in the event —

```
NEED_PROBLEMS from=round_00 next=round_01 backend=openai model=gpt-5.6-sol
```

— so just use the backend the event names (and its conda env: `claude-code`→`claude_sdk`,
`openai`/`kimi`→`train`). Do not silently switch teachers mid-experiment: that confounds the
ablation. The only exception is the documented fallback at the end of this section, and
you say so in the round notes when you take it.

First decide the per-benchmark count: equal (`--per-benchmark N`) or proportional to the
failure counts via [scripts/allocate.py](scripts/allocate.py) (total **200** / floor **30**),
which the agent runs (it has `failures.json`) and passes as `--counts apps lcb bcb`.

```bash
cd path_to_project
# Run under the claude_sdk conda env — the SDK is installed there, NOT in train
# (it conflicts with the training/eval packages).
conda run -n claude_sdk python .claude/skills/teacher/scripts/claude_code_agent.py author \
  --reports  workdir/{YOUR_EXP_ID}/rounds/round_XX/apps_errors.md \
             workdir/{YOUR_EXP_ID}/rounds/round_XX/lcb_errors.md \
             workdir/{YOUR_EXP_ID}/rounds/round_XX/bcb_errors.md \
  --examples .claude/skills/teacher/examples/examples.md \
  --out      workdir/{YOUR_EXP_ID}/rounds/round_YY \
  --counts 53 40 107            # or: --per-benchmark 67
#   add --dry-run to preview the composed prompt + (redacted) creds without an API call
```

**OpenAI-backend variant** — same flags, plus `--backend openai [--model gpt-5.6-sol]`, and it
runs under `train` (needs `openai`, not `claude-agent-sdk`). The default model is
`gpt-5.6-sol`, which only accepts function tools on `/v1/responses`; the backend detects
that on the first call and switches surface by itself, so no extra flag is needed:

```bash
conda run -n train python .claude/skills/teacher/scripts/claude_code_agent.py author \
  --backend openai --model gpt-5.6-sol \
  --reports  workdir/{YOUR_EXP_ID}/rounds/round_XX/{apps,lcb,bcb}_errors.md \
  --examples .claude/skills/teacher/examples/examples.md \
  --out      workdir/{YOUR_EXP_ID}/rounds/round_YY \
  --counts 53 40 107
```

**Kimi-backend variant** — identical, with `--backend kimi [--model kimi-k3]`, also under
`train`. Moonshot serves the OpenAI protocol, so this is the same loop with the `KIMI_API_*`
credentials. Model ids move between Moonshot releases, so if a run 404s ask the endpoint
what it serves and pin that id with `--model`:

```bash
conda run -n train python .claude/skills/teacher/scripts/kimi_agent.py models
conda run -n train python .claude/skills/teacher/scripts/claude_code_agent.py author \
  --backend kimi --model kimi-k3 \
  --reports  workdir/{YOUR_EXP_ID}/rounds/round_XX/{apps,lcb,bcb}_errors.md \
  --examples .claude/skills/teacher/examples/examples.md \
  --out      workdir/{YOUR_EXP_ID}/rounds/round_YY \
  --counts 53 40 107
```

Instead of passing `--backend`/`--model` by hand you can source the experiment's pin —
`AUTHOR_AGENT_BACKEND` / `AUTHOR_AGENT_MODEL` are the flags' env-var defaults:

```bash
set -a; . workdir/{YOUR_EXP_ID}/teacher.env; set +a
conda run -n train python .claude/skills/teacher/scripts/claude_code_agent.py author ...
```

The worker authors each benchmark in its **native** test form (apps→`stdin`,
lcb→`stdin`/`functional`, bcb→`unittest`) per [examples/examples.md](examples/examples.md),
with the required fields (`difficulty`, `question_design_reasoning`, `solutions`). It works
in **small batches (≤10 problems)** appended to a JSONL draft, then runs a single final
[scripts/verify.py](scripts/verify.py) pass that grounds + grades every problem through the
real grader and drops failures and duplicates. Rejected problems are dropped silently —
typically ~90–100% pass.

**Anti-template rule (enforced in the worker's prompt, rule 5).** Every problem is authored
as a standalone item. The worker is forbidden to write a `gen_*.py` / `build_*.py` generator,
an `add()`/loop/`PROBS` batch-instantiator, or to enumerate N parameter-swapped variants of
one shape — a report cluster is a *diagnosis*, not a mold to stamp. Consecutive problems
under the same pitfall must differ on ≥2 of {input format, answer type, narrative domain,
core algorithm, size regime}; breadth of distinct shapes beats hitting the exact count.
When reviewing a batch, check for molds — verify only catches *wrong* problems, never
*repetitive* ones.

**Conda envs in play — this matters for correctness:**
- **`claude_sdk`** runs the worker script for the default backend (it has `claude-agent-sdk`;
  `train` does not). With `--backend openai` or `--backend kimi` run it under **`train`** instead —
  those backends need only the `openai` package, and `claude_sdk` does not have it.
- **`train`** runs the *inner* [scripts/verify.py](scripts/verify.py) for `apps`/`lcb`
  (`stdin`/`functional`), because that exec's each reference solution, needs the problem
  deps, and must match the training grader. The worker points at the `train` python
  automatically (auto-derived, or set `VERIFY_PYTHON` / `--verify-python`). Using `claude_sdk`
  for verify would wrongly reject every library-using problem.
- **`bcb`** env grades every `unittest` (BCB) problem — verify, pool-building, AND the
  training reward all route `test_type=="unittest"` to it via `grader.bcb_python()`, matching
  `eval_suite.py`. The `bcb` env has matplotlib / pandas 3.x / sklearn that `train` lacks, so
  **plotting/visualization and other heavy-library BCB problems are now fully gradable and
  trainable**.

Credentials come from a git-ignored **`.env`** at the repo root. Each backend takes the first
pair that is set, and reads base + key from the **same** pair:

- `claude-code`: `AWS_CLAUDE_API_*` → `INTERNAL_ANTHROPIC_API_*` → `ANTHROPIC_*`
  (optionally `VERIFY_PYTHON`).
- `openai`: `OPENAI_AGENT_API_*` → `OPENAI_API_*` (direct api.openai.com) →
  `INTERNAL_OPENROUTER_API_*` (the aggregator relay). The relay is **last on purpose**: it
  fronts many vendors but is the flakier route, and a banned/expired relay key would
  otherwise shadow a perfectly good `OPENAI_API_KEY`. Only the aggregator namespaces bare
  model ids (`gpt-5` → `openai/gpt-5`); direct OpenAI gets the name as typed.
- `kimi`: `KIMI_AGENT_API_*` → `KIMI_API_*` → `MOONSHOT_API_*`. Ids pass through as typed
  (Moonshot serves only its own models). Base and key must be from the same pair here too —
  `api.moonshot.cn` (mainland) and `api.moonshot.ai` keys are **not** interchangeable.

The chains are separate **because the wire protocols differ**: the Claude Code CLI speaks
the native `/v1/messages` surface, the OpenAI and Kimi backends speak the OpenAI surfaces
(`/v1/chat/completions`, or `/v1/responses` for the gpt-5.6-* reasoning models — it starts on
chat and switches itself when the endpoint demands it). So `INTERNAL_OPENROUTER_*` is not a
drop-in for the CLI, and the aws-claude relay serves Claude ids only (`gpt-5` → 404) —
swapping the model id alone can never route the CLI to GPT.

*Fallback when the pinned backend is down*: retry with another backend (same inputs, same
outputs) and note the swap in the round record — it makes that round's teacher differ from
the rest of the experiment. Only if **all** routes are unavailable, author the problems
yourself from the three `*_errors.md` files (dict form per examples.md, one problem at a
time — the anti-template rule above applies to you too) and run `verify.py` on the draft.
This re-incurs the token cost the worker path avoids.

### Fn 3 — Launch the round  (event `NEED_LAUNCH`)

```bash
cd path_to_project
TRAIN_BS=64 STEPS=15 TRAIN_GPUS=0,1,2,3,4,5,6,7 \
bash src/verl/run_round_mix.sh {YOUR_EXP_ID} YY \
  > logs/{YOUR_EXP_ID}_rYY.log 2>&1
```

**On round 0 only**, add the teacher pin for the whole experiment (default
`claude-code`; omit both to keep it):

```bash
TEACHER_BACKEND=openai TEACHER_MODEL=gpt-5.6-sol \   # or: kimi / kimi-k3
TRAIN_BS=32 STEPS=15 TRAIN_GPUS=0,1,2,3 \
bash src/verl/run_round_mix.sh {YOUR_EXP_ID} 0 > logs/{YOUR_EXP_ID}_r00.log 2>&1
```

It is written to `workdir/{YOUR_EXP_ID}/teacher.env` and reused by every later round, so
rounds 1+ take the plain command above. Passing `TEACHER_BACKEND` again on a later round
re-pins it (which confounds the ablation — do it only deliberately).

Launch with `run_in_background=True` (do **not** block). Then `ScheduleWakeup` to poll
for `round_YY/failures.json` (written when eval finishes); if absent, reschedule. The
monitor also fires independently — whichever wakeup arrives first triggers the next cycle.

`run_round_mix.sh` runs the whole round end-to-end: it builds the pool, GRPO-trains
(chaining from the previous round's model, auto-reverting to `best_model` only if the last
round dropped >0.05 below best), merges, evaluates, and writes `failures.json` /
`results.tsv` / `best.json`. You only launch it — **no record step follows**.

---

## New-session checklist

1. **Monitor running?** If not, restart [scripts/monitor.sh](scripts/monitor.sh) via the `Monitor` tool.
2. **Round already training?** `pgrep -a -f run_round_mix` — if so, just `ScheduleWakeup` and wait.
3. **Where is the loop?** The monitor's first tick prints the single pending event
   (`NEED_ANALYSIS` / `NEED_PROBLEMS` / `NEED_LAUNCH`), or `DONE` once MAX_ROUND is reached;
   run the matching function from the table above. If it stays silent, a round is training
   (step 2) or the frontier is about to advance — wait.
4. **Review `results.tsv`** — which rounds are `best` vs `discard` (see [references/reference.md](references/reference.md)).
5. **Full auto mode** — no user confirmation needed between rounds.

To start the experiment from scratch (round 0 needs no `claude_problems.json`), see
[resources/resources.md](resources/resources.md).
