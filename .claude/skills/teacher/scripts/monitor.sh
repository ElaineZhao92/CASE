#!/usr/bin/env bash
# Persistent state-machine monitor for the teacher loop.
#
# Each iteration it inspects the round artifacts, locates the frontier round XX
# (the highest round that has failures.json) and its successor YY = XX+1, and
# emits exactly ONE event for whichever of the three teacher functions is the next
# due action. Run via the `Monitor` tool so each stdout line becomes a notification.
#
#   NEED_ANALYSIS from=round_XX next=round_YY ...       -> Fn 1: analyse failures
#   NEED_PROBLEMS from=round_XX next=round_YY           -> Fn 2: author + self-verify
#   NEED_LAUNCH   round=round_YY                        -> Fn 3: launch the round
#
# The launched round trains, evaluates, and writes failures.json / results.tsv / best.json
# itself (eval_suite.py), and auto-chains/reverts the init model — there is no record step.
# The loop stops after MAX_ROUND rounds, or any time you `touch workdir/<EXP>/STOP`.
#
# While a round trains the monitor stays silent; once that round's failures.json
# appears the frontier advances and the cycle repeats. Duplicate events are normal
# (the action is idempotent and Claude re-checks state before acting).
#
# Usage: bash monitor.sh <EXP_ID> [MAX_ROUND]      (default MAX_ROUND=5)
set -u
EXP_ID="${1:?usage: monitor.sh <EXP_ID> [MAX_ROUND]}"
MAX_ROUND="${2:-5}"          # stop once round_00 .. round_(MAX_ROUND-1) have evaluated
# Repo root is 4 levels up: scripts/ -> teacher/ -> skills/ -> .claude/ -> repo root
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
BASE="$REPO_ROOT/workdir/${EXP_ID}/rounds"
STOP="$REPO_ROOT/workdir/${EXP_ID}/STOP"          # touch this file to stop the loop cleanly
TEACHER_ENV="$REPO_ROOT/workdir/${EXP_ID}/teacher.env"   # written by run_round_mix.sh

# Which authoring backend this experiment was launched with, echoed into NEED_PROBLEMS so
# the agent runs the right command (and the right conda env) without having to go look.
teacher_spec() {
  [ -f "$TEACHER_ENV" ] || { printf "backend=claude-code"; return; }
  local be md
  be=$(sed -n 's/^AUTHOR_AGENT_BACKEND=//p' "$TEACHER_ENV" | tail -1)
  md=$(sed -n 's/^AUTHOR_AGENT_MODEL=//p' "$TEACHER_ENV" | tail -1)
  printf "backend=%s" "${be:-claude-code}"
  [ -n "$md" ] && printf " model=%s" "$md"
}

rdir() { printf "%s/round_%02d" "$BASE" "$1"; }                       # round dir for a number
fail_count() { python3 -c "import json;print(json.load(open('$1'))['$2']['n_failures'])" 2>/dev/null || echo "?"; }
errors_complete() {                                                   # all 3 error reports present?
  [ -f "$1/apps_errors.md" ] && [ -f "$1/lcb_errors.md" ] && [ -f "$1/bcb_errors.md" ]
}
run_active() { pgrep -f "run_round_mix.sh ${EXP_ID}" >/dev/null 2>&1; }

while true; do
  # Clean stop: `touch workdir/<EXP>/STOP` and the loop exits at the next tick.
  if [ -f "$STOP" ]; then echo "STOPPED (found $STOP)"; exit 0; fi

  # --- locate frontier round XX = highest round number with failures.json ---
  XX=-1
  # Only bare round_NN dirs are rounds; sharded authoring leaves round_NN_shard_* siblings.
  for dir in "$BASE"/round_[0-9][0-9]/; do
    [ -d "$dir" ] || continue
    num=$(basename "$dir"); num=$((10#${num#round_}))
    [ -f "$dir/failures.json" ] && [ "$num" -gt "$XX" ] && XX=$num
  done

  if [ "$XX" -lt 0 ]; then
    # Bootstrap: no round has finished yet. Round 0 needs no claude_problems.json.
    run_active || echo "NEED_LAUNCH round=round_00"
    sleep 20; continue
  fi

  XXr=$(rdir "$XX"); XXn=$(basename "$XXr")
  YY=$((XX + 1)); YYr=$(rdir "$YY"); YYn=$(basename "$YYr")
  FAIL="$XXr/failures.json"

  # Round budget reached: the frontier is the last round and it has evaluated -> done.
  if [ "$XX" -ge "$((MAX_ROUND - 1))" ]; then
    echo "DONE (reached MAX_ROUND=$MAX_ROUND; last evaluated $XXn)"; exit 0
  fi

  if ! errors_complete "$XXr"; then
    a=$(fail_count "$FAIL" apps); l=$(fail_count "$FAIL" lcb); b=$(fail_count "$FAIL" bcb)
    echo "NEED_ANALYSIS from=$XXn next=$YYn apps_fail=$a lcb_fail=$l bcb_fail=$b"
  elif [ ! -f "$YYr/claude_problems.json" ]; then
    echo "NEED_PROBLEMS from=$XXn next=$YYn $(teacher_spec)"
  elif [ ! -f "$YYr/failures.json" ] && ! run_active; then
    echo "NEED_LAUNCH round=$YYn"
  fi
  # else: YY is training (run_active) or already finished (failures.json) -> next
  # iteration advances the frontier to YY automatically. Stay silent.

  sleep 20
done
