#!/usr/bin/env bash
# Drive a chain of code5 rounds back-to-back (chain-forward + snapshot-best).
# Usage: bash run_chain.sh [exp] [start] [end]   (defaults: code5 0 19 -> 20 rounds)
# GPUs: defaults to cards 2,3 (override with TRAIN_GPUS). Stops the chain on the
# first failing round so we don't burn compute on a broken lineage.
set -uo pipefail
cd "$(dirname "$0")/../.."
EXP=${1:-code5}; START=${2:-0}; END=${3:-19}
export TRAIN_GPUS=${TRAIN_GPUS:-0,1,2,3}
# WandB group: all rounds in this chain share one group so their curves are
# viewable together in WandB UI. Each round is still an independent run
# (so steps don't overlap), but grouped under e.g. "code5_20260618_143200".
export WANDB_RUN_GROUP="${EXP}_$(date +%Y%m%d_%H%M%S)"
mkdir -p logs
echo "######## CHAIN START: $EXP rounds $START..$END on GPUs $TRAIN_GPUS @ $(date) ########"
echo "         wandb group: $WANDB_RUN_GROUP"
for R in $(seq "$START" "$END"); do
  echo "-------- round $R START $(date) --------"
  bash src/verl/run_round_mix.sh "$EXP" "$R" > "logs/${EXP}_r${R}.log" 2>&1
  rc=$?
  if [ "$rc" -ne 0 ]; then
    echo "!!!! round $R FAILED (rc=$rc) — see logs/${EXP}_r${R}.log — stopping chain @ $(date)"
    exit "$rc"
  fi
  echo "-------- round $R DONE $(date) --------"
done
echo "######## CHAIN COMPLETE: $EXP rounds $START..$END @ $(date) ########"
