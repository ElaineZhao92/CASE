#!/usr/bin/env bash
# Training round, MIXED + CHAIN-FORWARD:
#   train pool = Claude-authored problems (imitate last round's failures, in
#   rounds/round_RR/claude_problems.json) + difficulty-filtered dataset problems.
#   CHAIN: init from the PREVIOUS round's model (accumulate), keep a separate
#   best_model snapshot; only REVERT to best if this round drops > THRESH below best.
# Usage: bash run_round_mix.sh <exp> <R>
set -euo pipefail
# The standalone vLLM steps (build-pool, eval) can raise SIGABRT in their teardown
# ("terminate called") which otherwise reaches and kills THIS orchestrator (exit 134)
# even when they already wrote their outputs. Ignore SIGABRT here so the round survives;
# the per-step `|| echo warn` + output-file gates then decide success.
trap '' ABRT
cd "$(dirname "$0")/../.."
ROOT=$(pwd)
EXP=${1:?usage: run_round_mix.sh <exp> <round>}; R=${2:?}
OUT=workdir/$EXP
VERL_PY=path_to_python_env
# BCB evaluation needs 130+ libs not in train env.
# Run src/setup_bcb_env.sh once to create this conda env with all BCB dependencies.
export BCB_PYTHON=${BCB_PYTHON:-path_to_bcb_python_env}
export PYTHONPATH=$ROOT/verl:${PYTHONPATH:-}
export TMPDIR=${TMPDIR:-$ROOT/tmp}; mkdir -p "$TMPDIR"
export STEPS=${STEPS:-15} MINI_BS=${MINI_BS:-16} ROLLOUT_N=${ROLLOUT_N:-8} \
       MAXLEN_PROMPT=${MAXLEN_PROMPT:-4096} MAXLEN_RESP=${MAXLEN_RESP:-8192}
THRESH=${REVERT_THRESH:-0.05}
# Use apps_train only
POOLS=${POOLS:-apps_train}
# Pool filtering ablation (rounds > 0). Passed to make_round_dataset.py:
#   signal          -> keep 0 < pass_rate < 1 (prune mastered AND impossible) [default]
#   keep-all-wrong  -> keep     pass_rate < 1 (prune mastered, RETAIN all-wrong)
#   no-filter       -> no scoring/filtering; train on ALL of initial APPS + Claude problems
#   grpo            -> no scoring, no Claude problems; pure GRPO on raw APPS (no teacher)
#   grpo-filter     -> no Claude problems (like grpo), BUT still scores + curriculum-filters
#                      the APPS pool each round using the 'signal' rule (0 < pass_rate < 1)
#   dapo            -> not a pool filter but the DAPO algorithm variant; see below
FILTER_MODE=${FILTER_MODE:-signal}

# ---- DAPO variant ------------------------------------------------------------
#   FILTER_MODE=dapo -> train with verl.trainer.main_dapo instead of main_ppo:
#   clip-higher + dynamic sampling + token-level PG loss + overlong reward shaping,
#   no KL (https://github.com/BytedTsinghua-SIA/DAPO; knobs + defaults live in
#   src/verl/run_grpo.sh). The pool is then built WITHOUT offline filtering:
#   DAPO drops, at every step, the rollout groups whose rewards are all equal and
#   re-samples to refill the batch, so its own online filter is the only filter and
#   the round skips the per-round scoring pass entirely.
ALGO=grpo
if [ "$FILTER_MODE" = "dapo" ]; then ALGO=dapo; FILTER_MODE=no-filter; fi
export ALGO
echo "[algo] RL algorithm: $ALGO | pool filter mode: $FILTER_MODE"

# ---- ablation switch: exclude teacher-authored (Claude) problems from the pool ----------
# NO_CLAUDE_PROBLEMS=1 builds the round pool from the raw dataset ONLY (no claude_problems.json
# mixed in). This isolates the GRPO training itself from the teacher problem-authoring loop, so a
# method's effect can be compared cleanly against a pure-dataset GRPO baseline (e.g. code2).
# Implemented by passing an empty --claude-json, which make_round_dataset skips.
NO_CLAUDE_PROBLEMS=${NO_CLAUDE_PROBLEMS:-0}

# ---- teacher backend for the NEXT round's authoring (Fn 2), pinned per experiment ----
# This script does not author problems itself — the teacher loop does, between rounds.
# But the choice belongs to the experiment, so it is set ONCE on the round-0 launch and
# recorded here; monitor.sh reads it back and names the backend in its NEED_PROBLEMS
# event, and the authoring worker picks it up when teacher.env is sourced.
#   TEACHER_BACKEND=claude-code (default) | openai | kimi
#   TEACHER_MODEL=<model id>   (optional; per-backend default applies when unset)
# Passing either on a later round updates the pin; otherwise the existing file wins.
mkdir -p "$OUT"
TEACHER_ENV="$OUT/teacher.env"
if [ -n "${TEACHER_BACKEND:-}" ] || [ -n "${TEACHER_MODEL:-}" ] || [ ! -f "$TEACHER_ENV" ]; then
  TB=${TEACHER_BACKEND:-claude-code}
  case "$TB" in
    claude-code|openai|kimi) ;;
    *) echo "ERROR: TEACHER_BACKEND must be 'claude-code', 'openai' or 'kimi' (got '$TB')" >&2
       exit 2 ;;
  esac
  { echo "AUTHOR_AGENT_BACKEND=$TB"
    [ -n "${TEACHER_MODEL:-}" ] && echo "AUTHOR_AGENT_MODEL=$TEACHER_MODEL"
  } > "$TEACHER_ENV"
fi
echo "[teacher] authoring backend for this experiment: $(tr '\n' ' ' < "$TEACHER_ENV")"

# Record the algorithm variant per experiment and shout when it changes: a round
# launched without ALGO=/FILTER_MODE=dapo would otherwise silently train plain GRPO.
ALGO_ENV="$OUT/algo.env"
if [ -f "$ALGO_ENV" ] && [ "$(cat "$ALGO_ENV")" != "$ALGO" ]; then
  echo "[algo] WARNING: previous round of $EXP ran ALGO=$(cat "$ALGO_ENV"), this one runs ALGO=$ALGO"
fi
echo "$ALGO" > "$ALGO_ENV"

RD=$(printf %02d "$R"); PREV=$(printf %02d $((R-1)))
# Default: use all eight cards 0-7. Override with e.g. TRAIN_GPUS=0,1,2,3 to restrict to four.
# HGPU is the single card used for make_round_dataset / merge / eval (vLLM single-GPU steps).
TRAIN_GPUS=${TRAIN_GPUS:-0,1,2,3,4,5,6,7}; HGPU=${HGPU:-${TRAIN_GPUS%%,*}}
NG=$(echo "$TRAIN_GPUS" | awk -F, '{print NF}')

# ---- choose INIT: chain from previous; revert to best only if last round dropped a lot ----
if [ "$R" -eq 0 ]; then
  INIT=$(cat workdir/verl_data/model_path.txt); INIT_TAG="base"
else
  DECIDE=$($VERL_PY - "$OUT" "$R" "$THRESH" <<'PY'
import json, os, sys, csv
out, R, thresh = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
best = json.load(open(f"{out}/best.json")) if os.path.exists(f"{out}/best.json") else {"round":-1,"code_score":-1}
last = None
if os.path.exists(f"{out}/results.tsv"):
    rows = list(csv.DictReader(open(f"{out}/results.tsv"), delimiter="\t"))
    rows = [r for r in rows if r.get("round") == str(R-1)]
    if rows: last = float(rows[-1]["code_score"])
prev = f"{out}/rounds/round_{R-1:02d}/model"
bm = f"{out}/best_model"
# revert to best if last round dropped > thresh below best AND best snapshot exists
if last is not None and last < best["code_score"] - thresh and os.path.isdir(bm):
    print(f"{bm}\tbest{best['round']}(revert)")
elif os.path.isdir(prev):
    print(f"{prev}\tround{R-1}(chain)")
elif os.path.isdir(bm):
    print(f"{bm}\tbest{best['round']}")
else:
    print(f"{open('workdir/verl_data/model_path.txt').read().strip()}\tbase")
PY
)
  INIT=$(echo "$DECIDE" | cut -f1); INIT_TAG=$(echo "$DECIDE" | cut -f2)
fi

# ---- GPU hygiene helpers (used after the GRPO stage) ----------------------
# reclaim GPUs from leaked vLLM rollout workers.
# verl/vLLM teardown is racy: when GRPO finishes, the rollout engine's
# VLLM::Worker_TP* processes are sometimes orphaned (ppid=1) yet keep holding
# ~50GB per card. The next vLLM to start (merge/eval) then dies with
#   "Free memory on device cuda:N (39.5/93.09 GiB) ... less than desired"
# which is exactly how round_02 and round_03 lost their eval. Reclaim ONLY our
# own VLLM:: processes sitting on the training GPUs: filtered by uid AND by
# cmdline, so other users' jobs (and non-vLLM processes) are never touched.
reclaim_leaked_vllm() {
  local me leaked p g try
  me=$(id -u)
  for try in 1 2; do
    leaked=""
    for g in ${TRAIN_GPUS//,/ }; do
      for p in $(nvidia-smi -i "$g" --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
        [ "$(stat -c %u "/proc/$p" 2>/dev/null)" = "$me" ] || continue
        tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null | grep -q "VLLM::" || continue
        leaked="$leaked $p"
      done
    done
    [ -z "$leaked" ] && { [ "$try" = "1" ] && echo "[reclaim] no leaked vLLM on GPUs $TRAIN_GPUS"; return 0; }
    if [ "$try" = "1" ]; then
      echo "[reclaim] leaked vLLM on GPUs $TRAIN_GPUS:$leaked -> SIGTERM"
      kill $leaked 2>/dev/null || true
    else
      echo "[reclaim] still leaked:$leaked -> SIGKILL"
      kill -9 $leaked 2>/dev/null || true
    fi
    sleep 8
  done
  return 0
}

# ---- then wait until the VRAM has actually come back ----------------------
# reclaim_leaked_vllm only recognises VLLM:: workers. A crashed verl teardown (code3
# round 0: "RuntimeError: unable to perform operation on <UnixTransport closed=True>")
# instead leaves a ray::WorkerDict holding ~87GB, which reclaim reports as "no leaked
# vLLM" — eval's vLLM then died at startup on that one card ("Free memory on device
# cuda:0 (5.63/93.09 GiB) ... less than desired 0.85") while the sibling card evaluated
# fine, so the round trained + merged and still produced no results.tsv row.
# Poll for real free VRAM (>=90% of each card) and, only on timeout, SIGKILL our own
# residual ray/verl/vLLM processes on those cards. Never touches other users' jobs.
wait_gpu_free() {   # wait_gpu_free [max_wait_s]
  local deadline=$((SECONDS+${1:-900})) busy me p g
  me=$(id -u)
  while :; do
    busy=$(nvidia-smi --query-gpu=index,memory.free,memory.total --format=csv,noheader,nounits \
           | awk -F', ' -v gpus=",${TRAIN_GPUS}," \
                 'index(gpus, ","$1",") && $2 < 0.9*$3 {printf "%s(%sMiB free) ", $1, $2}')
    [ -z "$busy" ] && { echo "[gpu] GPUs $TRAIN_GPUS free."; return 0; }
    if [ "$SECONDS" -ge "$deadline" ]; then
      echo "[gpu] VRAM still held after wait: $busy -> SIGKILL our residual workers"
      for g in ${TRAIN_GPUS//,/ }; do
        for p in $(nvidia-smi -i "$g" --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
          [ "$(stat -c %u "/proc/$p" 2>/dev/null)" = "$me" ] || continue
          tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null | grep -qE "VLLM::|ray::|verl" || continue
          echo "[gpu] kill -9 $p on GPU $g"; kill -9 "$p" 2>/dev/null || true
        done
      done
      sleep 20; return 0
    fi
    echo "[gpu] waiting for VRAM on GPUs $TRAIN_GPUS: $busy"
    sleep 20
  done
}

echo "=== [$EXP round $R] 1/4 build pool (evolving full_pool + Claude problems; model=$INIT_TAG) ==="
CKPT="$ROOT/$OUT/ckpt/round_$R"; TRAIN_FILE="$ROOT/$OUT/verl_data/round_$RD/train.parquet"
# make_round_dataset occasionally aborts in the vLLM/NCCL teardown ("terminate called",
# SIGABRT) AFTER it has already written train.parquet. The SIGABRT propagates to the
# process group and would kill THIS script too, so run it under `setsid` (its own session)
# to contain the signal; then tolerate a nonzero exit and gate on the output file existing
# (remove any stale one first so we never reuse old data).
if [ -f "$TRAIN_FILE" ]; then
  echo "[skip] $TRAIN_FILE already exists, skipping dataset build"
else
  rm -f "$TRAIN_FILE"
  # NO_CLAUDE_PROBLEMS=1 -> pass an empty --claude-json so the raw dataset is the whole pool.
  CLAUDE_JSON="$OUT/rounds/round_$RD/claude_problems.json"
  if [ "$NO_CLAUDE_PROBLEMS" = "1" ]; then CLAUDE_JSON=""; echo "[ablation] NO_CLAUDE_PROBLEMS=1 -> pool is raw dataset only (no Claude problems)"; fi
  setsid --wait env CUDA_VISIBLE_DEVICES=$TRAIN_GPUS $VERL_PY src/verl/make_round_dataset.py --round "$R" --out-dir "$OUT" \
    --model "$INIT" --pools "$POOLS" --max-train-prompt "$MAXLEN_PROMPT" \
    --claude-json "$CLAUDE_JSON" \
    --scoring-gpus "$TRAIN_GPUS" \
    --filter-mode "$FILTER_MODE" \
    || echo "[warn] build-pool exited nonzero (likely teardown); checking output..."
  [ -f "$TRAIN_FILE" ] || { echo "build pool failed: no $TRAIN_FILE"; exit 1; }
fi

KEPT=$($VERL_PY -c "import pandas as pd;print(len(pd.read_parquet('$TRAIN_FILE')))")
# Fix TRAIN_BS: default 64 so large pools (e.g. 5000 at round 0) don't explode compute.
TRAIN_BS=${TRAIN_BS:-64}; [ "$TRAIN_BS" -gt "$KEPT" ] && TRAIN_BS=$KEPT
[ "$MINI_BS" -gt "$TRAIN_BS" ] && MINI_BS=$TRAIN_BS
# GRPO actor update requires train_batch_size % ppo_mini_batch_size == 0; KEPT varies
# per round (difficulty filter), so shrink MINI_BS to the nearest divisor of TRAIN_BS.
while [ $((TRAIN_BS % MINI_BS)) -ne 0 ]; do MINI_BS=$((MINI_BS - 1)); done
echo "=== [$EXP round $R] 2/4 ${ALGO^^} (init=$INIT_TAG, train=$KEPT, bs=$TRAIN_BS, mini=$MINI_BS, gpus=$TRAIN_GPUS) ==="
export TRAIN_BS MINI_BS
CUDA_VISIBLE_DEVICES="$TRAIN_GPUS" NGPUS="$NG" GEN_TP="$NG" \
  MODEL_PATH="$INIT" CKPT="$CKPT" TRAIN_FILE="$TRAIN_FILE" VAL_FILE="$TRAIN_FILE" \
  REWARD="$ROOT/src/verl/reward_general.py" \
  WANDB_RUN_NAME="${EXP}_r${RD}" \
  bash src/verl/run_grpo.sh trainer.val_before_train=False trainer.test_freq=0 \
       trainer.save_freq="$STEPS" trainer.total_epochs=1000 \
       data.max_prompt_length="$MAXLEN_PROMPT" data.max_response_length="$MAXLEN_RESP" \
       hydra.run.dir="$ROOT/$OUT/rounds/round_$RD/hydra"

reclaim_leaked_vllm
wait_gpu_free 900

echo "=== [$EXP round $R] 3/4 merge ==="
LAST=$(ls -d "$CKPT"/global_step_* | sort -V | tail -1)
MERGED="$ROOT/$OUT/rounds/round_$RD/model"
CUDA_VISIBLE_DEVICES=$HGPU TORCH_CUDA_ARCH_LIST=8.9 $VERL_PY -m verl.model_merger merge \
  --backend fsdp --trust-remote-code --local_dir "$LAST/actor" --target_dir "$MERGED"
rm -rf "$CKPT"

echo "=== [$EXP round $R] 4/4 eval + snapshot best (data-parallel over $TRAIN_GPUS) ==="
# eval_suite also loads vLLM and can SIGABRT at teardown after writing results.tsv/best.json;
# isolate with setsid so it can't kill this script, then gate on results.tsv having this round.
# Data-parallel: eval_suite spawns one TP=1 vLLM worker per visible GPU and splits prompts.
setsid --wait env CUDA_VISIBLE_DEVICES=$TRAIN_GPUS $VERL_PY src/verl/eval_suite.py --model "$MERGED" --round "$R" \
  --out-dir "$OUT" --init-from "$INIT_TAG" \
  || echo "[warn] eval exited nonzero (likely teardown); checking output..."
# One retry, resuming from the shard dir: a single DP worker dying (startup OOM) used to
# throw away every other worker's hour of generation. --dp-dir adopts the finished shards
# and regenerates only the missing prompts across both cards.
DPDIR_F="$OUT/rounds/round_$RD/dp_dir.txt"
if ! grep -qP "^$R\t" "$OUT/results.tsv" 2>/dev/null && [ -s "$DPDIR_F" ]; then
  echo "[eval] no results row; retrying once with --dp-dir $(cat "$DPDIR_F")"
  wait_gpu_free 900
  setsid --wait env CUDA_VISIBLE_DEVICES=$TRAIN_GPUS $VERL_PY src/verl/eval_suite.py --model "$MERGED" --round "$R" \
    --out-dir "$OUT" --init-from "$INIT_TAG" --dp-dir "$(cat "$DPDIR_F")" \
    || echo "[warn] eval retry exited nonzero; checking output..."
fi
grep -qP "^$R\t" "$OUT/results.tsv" || { echo "eval failed: round $R not in results.tsv"; exit 1; }
BEST_R=$($VERL_PY -c "import json;print(json.load(open('$OUT/best.json'))['round'])")
if [ "$BEST_R" = "$R" ]; then
  rm -rf "$OUT/best_model"; cp -r "$MERGED" "$OUT/best_model"; echo "snapshot best -> best_model (round $R)"
fi
# prune: keep current round model (for next chain) + best_model; drop round R-1 unless it's best
if [ "$R" -gt 0 ] && [ "$BEST_R" != "$PREV" ]; then rm -rf "$OUT/rounds/round_$PREV/model" 2>/dev/null || true; fi
echo "=== [$EXP round $R] DONE (best=round $BEST_R, init was $INIT_TAG) ==="
