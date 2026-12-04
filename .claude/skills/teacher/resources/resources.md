# Resources & operational commands

Replace `{YOUR_EXP_ID}` with the experiment id (e.g. `code0`) and `XX` / `YY` with zero-padded round numbers. All commands run from the repo root `path_to_project`.

## Repo training scripts (not part of this skill)

- `src/verl/run_round_mix.sh <exp> <R>` — builds the round dataset, runs GRPO, merges the adapter, and evaluates. Writes `failures.json` at the end.
- `src/verl/make_round_dataset.py` — dataset builder (skips `claude_problems.json` if absent, e.g. round 0).

Student model: **Qwen3.5-9B** trained via verl GRPO.

## Starting the experiment from scratch

Round 0 does not require `claude_problems.json` (the dataset builder skips it). Kick off:

```bash
cd path_to_project
mkdir -p logs
bash src/verl/run_round_mix.sh {YOUR_EXP_ID} 0 \
  > logs/{YOUR_EXP_ID}_r00.log 2>&1
```

Run with `run_in_background=True`, then `ScheduleWakeup` to watch for `rounds/round_00/failures.json`.

## Checking experiment progress

```bash
cat workdir/{YOUR_EXP_ID}/results.tsv
```

Columns and `status` meanings are documented in [../references/reference.md](../references/reference.md).

## Standard launch environment

The round launcher is run with these prefixes (per project convention):

```bash
TRAIN_BS=64 STEPS=15 TRAIN_GPUS=0,1,2,3,4,5,6,7 \
bash src/verl/run_round_mix.sh {YOUR_EXP_ID} YY \
  > logs/{YOUR_EXP_ID}_rYY.log 2>&1
```

## Steady-state event loop

```
failures.json appears
  → Step 1: write apps_errors.md / lcb_errors.md / bcb_errors.md
  → Step 2: allocate budget, author problems (add() pattern)
  → Step 3: self-verify, write claude_problems.json
  → Step 4: launch run_round_mix.sh in background, schedule wakeup
  → (round runs: build pool → GRPO → merge → eval)
  → failures.json for next round appears → repeat
```
