#!/usr/bin/env bash
# THE single driver for a full teacher-loop experiment on VERL (generic over experiment).
#
#   bash run_loop.sh <exp> <start> <end> [reset]
#
#   <exp>        experiment name -> outputs in workdir/<exp>/, bank workdir/<exp>_bank.json
#   <start><end> inclusive round range (e.g. 0 19 for a fresh 20-round run)
#   reset        optional 4th arg: wipe workdir/<exp> first (fresh run)
#
# Examples:
#   bash run_loop.sh code4 0 19 reset          # fresh 20-round run
#   bash run_loop.sh code4 20 29               # continue, 10 more rounds (no reset)
#   BANK=workdir/code3_bank.json bash run_loop.sh code4 0 19 reset   # custom bank
#
# Per round: sample_round -> run_round (parquet -> GRPO from best -> merge -> eval
# -> keep-best). Robust: a failing round is logged and skipped. Launch in background.
set -uo pipefail
cd "$(dirname "$0")/../.."
ROOT=$(pwd)
EXP=${1:?usage: run_loop.sh <exp> <start> <end> [reset]}
START=${2:?}; END=${3:?}; RESET=${4:-}
OUT=workdir/$EXP
BANK=${BANK:-workdir/${EXP}_bank.json}
PY=path_to_python_env
NPROB=${NPROB:-24}
export TMPDIR=${TMPDIR:-$ROOT/tmp}; mkdir -p "$TMPDIR" "$OUT"

if [ "$RESET" = "reset" ]; then
  echo "[reset] wiping $OUT (bank $BANK is kept)"
  rm -rf "$OUT/rounds" "$OUT/ckpt" "$OUT/verl_data" "$OUT/results.tsv" "$OUT/best.json" 2>/dev/null || true
fi
[ -f "$BANK" ] || { echo "ERROR: bank not found: $BANK"; exit 1; }

for R in $(seq "$START" "$END"); do
  echo "###################### [$EXP] ROUND $R ($START..$END) ######################"
  HF_HUB_OFFLINE=1 $PY src/verl/sample_round.py "$R" --out-dir "$OUT" --bank "$BANK" --n "$NPROB" \
    || { echo "sample $R failed"; continue; }
  bash src/verl/run_round_mix.sh "$EXP" "$R" || echo "round $R failed, continuing"
done
echo "LOOP_DONE [$EXP $START..$END]"
column -t -s$'\t' "$OUT/results.tsv" 2>/dev/null | tail -n $((END-START+3))
