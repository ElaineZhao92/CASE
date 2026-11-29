#!/usr/bin/env bash
# Drive code_dapo_untargeted rounds 0..5 back to back, right after the code_dapo_targeted
# baseline chain finishes.
#   FILTER_MODE=dapo TRAIN_BS=32 STEPS=15 TRAIN_GPUS=0,1,2,3
# Same knobs as chain_code_dapo.sh; the ONLY difference is the experiment dir,
# which already carries the teacher-authored problems in
#   workdir/code_dapo_untargeted/rounds/round_RR/claude_problems.json  (rounds 1-5)
# so run_round_mix.sh mixes them into every round's pool (round 0 has none = baseline).
cd path_to_project
export FILTER_MODE=dapo TRAIN_BS=32 STEPS=15 TRAIN_GPUS=0,1,2,3
EXP=code_dapo_untargeted
LOGD=$PWD/logs
CHAINLOG=$LOGD/${EXP}_chain.log
MAX_TRIES=${MAX_TRIES:-2}
log(){ echo "[$(date '+%F %T')] $*" >> "$CHAINLOG"; }

# ---- 1. wait for the code_dapo baseline chain to be completely done ---------
# Not just "GPUs look free": between code_dapo's GRPO stage and its merge/eval the
# cards go idle for a moment, and grabbing them there would collide with that
# round's own eval. So first wait for the baseline chain + its round driver to exit.
wait_prev_chain(){
  local prev
  while :; do
    prev=$(pgrep -f "chain_code_dapo_targeted\.sh" | tr '\n' ' ')
    prev="$prev$(pgrep -f "run_round_mix\.sh code_dapo_targeted " | tr '\n' ' ')"
    [ -z "$prev" ] && { log "code_dapo_targeted chain finished (no chain/round process left)"; return 0; }
    log "waiting for code_dapo_targeted chain to finish: pids=[$prev] results=[$(tail -1 workdir/code_dapo_targeted/results.tsv | cut -f1,5)]"
    sleep 120
  done
}

# Wait until GPUs 0-3 are actually free AND no other verl job of ours is holding
# them. Never kills anything -- other sessions' jobs are left alone.
wait_gpus_free(){
  local waited=0 busy other
  while :; do
    busy=$(nvidia-smi --query-gpu=index,memory.free,memory.total --format=csv,noheader,nounits \
      | awk -F', ' '$1<=3 && $2 < 0.9*$3 {printf "%s(%sMiB) ",$1,$2}')
    other=$(pgrep -f "verl.trainer.main_(ppo|dapo)" | tr '\n' ' ')
    if [ -z "$busy" ] && [ -z "$other" ]; then log "GPUs 0-3 free, no other verl trainer running"; return 0; fi
    [ $((waited % 600)) -eq 0 ] && log "waiting for GPUs 0-3: vram=[$busy] other_trainers=[$other]"
    sleep 60; waited=$((waited+60))
  done
}

wait_prev_chain

for R in 0 1 2 3 4 5; do
  RD=$(printf %02d "$R")
  if grep -qP "^$R\t" workdir/$EXP/results.tsv 2>/dev/null; then
    log "round $R already has a results row, skipping"; continue
  fi
  # Guard the point of this experiment: rounds 1-5 MUST have their authored problems.
  if [ "$R" -gt 0 ] && [ ! -s "workdir/$EXP/rounds/round_$RD/claude_problems.json" ]; then
    log "ABORT: workdir/$EXP/rounds/round_$RD/claude_problems.json missing/empty"; exit 1
  fi
  ok=0
  for try in $(seq 1 $MAX_TRIES); do
    wait_gpus_free
    LOGF=$LOGD/${EXP}_r${RD}.log
    [ $try -gt 1 ] && LOGF=$LOGD/${EXP}_r${RD}.try${try}.log
    log "launching round $R (attempt $try/$MAX_TRIES) -> $LOGF"
    setsid --wait bash src/verl/run_round_mix.sh "$EXP" "$R" > "$LOGF" 2>&1
    rc=$?
    if grep -qP "^$R\t" workdir/$EXP/results.tsv 2>/dev/null; then
      log "round $R done (rc=$rc): $(grep -P "^$R\t" workdir/$EXP/results.tsv | tail -1)"
      ok=1; break
    fi
    log "round $R attempt $try produced no results row (rc=$rc); last log lines:"
    tail -5 "$LOGF" >> "$CHAINLOG"
  done
  [ $ok -eq 1 ] || { log "ABORT: round $R failed $MAX_TRIES times, stopping chain"; exit 1; }
done
log "CHAIN COMPLETE (rounds 0-5)"
cat workdir/$EXP/results.tsv >> "$CHAINLOG"
