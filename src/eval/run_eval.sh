#!/usr/bin/env bash
# Standalone evaluation script.
# By default evaluates ONLY best_model (the base model has been measured many times
# already — opt back in with MODELS=base or MODELS=base,best). Benchmarks:
#   Code:  APPS, LCB, BCB, CodeContests (deepmind/code_contests valid+test)
#   Math:  GSM8K, MATH-500, AIME 2024, AIME 2025, HMMT 2025, HMMT 2026
#   Finance: FinanceReasoning (2238 problems, easy/medium/hard)
#            FinChain (2900 problems, 12 domains / 58 topics, Basic/Inter/Advanced)
#   Agent: TerminalBench 1.0, TerminalBench 2.0
#
# Usage:
#   bash src/eval/run_eval.sh [<exp>]
#
# Examples:
#   bash src/eval/run_eval.sh              # uses code0/best_model
#   bash src/eval/run_eval.sh code0        # explicit experiment
#   GPU=2 bash src/eval/run_eval.sh code0  # run on GPU 2
#
# Run a subset of benchmarks (single name or comma-separated list):
#   ONLY=apps bash src/eval/run_eval.sh code0
#   ONLY=bcb  bash src/eval/run_eval.sh code0
#   ONLY=apps,lcb,bcb bash src/eval/run_eval.sh code0
#   ONLY=codecontest bash src/eval/run_eval.sh code0
#   ONLY=gsm8k bash src/eval/run_eval.sh code0
#   ONLY=math500 bash src/eval/run_eval.sh code0
#   ONLY=aime2024 bash src/eval/run_eval.sh code0
#   ONLY=finreason bash src/eval/run_eval.sh code0
#   ONLY=finchain  bash src/eval/run_eval.sh code0
#
# FinanceReasoning defaults to \boxed{} chain-of-thought. Switch to the
# program-of-thought protocol (model writes Python, we execute it) with:
#   FINREASON_MODE=pot ONLY=finreason bash src/eval/run_eval.sh code1
#
# FinChain grades one boxed final answer against an answer recovered from the
# reference prose (see eval_finchain.py). Default tolerance is 1e-3; FinChain
# rounds its own intermediate steps, so a model doing exact arithmetic drifts.
# Report at the strict default, but loosen it when using the score as an RL
# reward -- otherwise you train the model to imitate FinChain's rounding:
#   FINCHAIN_TOL=1e-2 ONLY=finchain bash src/eval/run_eval.sh code1
# Subset it (stratified by level, fixed seed) or slice by level/domain/topic:
#   FINCHAIN_N=200 ONLY=finchain bash src/eval/run_eval.sh code1
#   FINCHAIN_LEVEL=Advanced ONLY=finchain bash src/eval/run_eval.sh code1
#   FINCHAIN_DOMAIN=risk_management,crypto_finance ONLY=finchain bash src/eval/run_eval.sh code1
# Check the grader itself without a model or a GPU (gold-answer coverage per topic):
#   python src/eval/eval_finchain.py --selftest -v
#
# Which models to evaluate (default: best only):
#   MODELS=base      bash src/eval/run_eval.sh code1   # base only
#   MODELS=base,best bash src/eval/run_eval.sh code1   # both
#
# Code-benchmark generation config (APPS/LCB/BCB) lives in src/eval/utils.py and
# is shared with the in-loop validation harness (src/verl/eval_suite.py), so these
# numbers are directly comparable to workdir/<exp>/results.tsv. Override per-run with:
#   EVAL_MAX_MODEL_LEN=32768 EVAL_MAX_TOKENS=28672 EVAL_TEMPERATURE=0.6
#   EVAL_TOP_P=0.95 EVAL_TOP_K=20 EVAL_ENABLE_THINKING=1
# e.g. to reproduce the training rollout budget instead of the validation one:
#   EVAL_MAX_TOKENS=8192 bash src/eval/run_eval.sh code1
#
# Sharing a GPU with another job? Cap the fraction of TOTAL VRAM vLLM claims:
#   GPU=2 EVAL_GPU_MEM=0.75 bash src/eval/run_eval.sh code1
#
# Local data overrides (optional; GSM8K/MATH-500/AIME/HMMT default to HuggingFace):
#   MATH500_DATA=/path/to/math500.parquet bash src/eval/run_eval.sh
#   AIME2025_DATA=/path/to/aime25.parquet bash src/eval/run_eval.sh
#   HMMT2025_DATA=/path/to/hmmt2025.parquet bash src/eval/run_eval.sh
#   HMMT2026_DATA=/path/to/hmmt2026.parquet bash src/eval/run_eval.sh
#   FINREASON_DATA=/path/to/FinanceReasoning bash src/eval/run_eval.sh
#   FINCHAIN_DATA=/path/to/finchain_all.jsonl bash src/eval/run_eval.sh
#   CODECONTEST_DATA=/path/to/code_contests bash src/eval/run_eval.sh
#   TB1_DATA=/path/to/terminal_bench_v1.json bash src/eval/run_eval.sh
#   TB2_DATA=/path/to/terminal_bench_v2.json bash src/eval/run_eval.sh
#
# CodeContests grades 20 of the ~203 test cases a problem ships (public+private
# first, then a stride over the generated ones). Grade more/all, or one split:
#   CODECONTEST_MAX_TESTS=0 CODECONTEST_SPLIT=test ONLY=codecontest bash src/eval/run_eval.sh code1
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT=$(pwd)

EXP=${1:-code0}
GPU=${GPU:-0}       # single GPU: GPU=0  or  multi-GPU: GPU=0,1,2,3
ONLY=${ONLY:-all}   # set to a benchmark name to run only that one
MODELS=${MODELS:-best}   # which models to evaluate: best (default), base, or base,best

# count GPUs → tensor_parallel_size is auto-detected in utils.py from CUDA_VISIBLE_DEVICES
TP=$(echo "$GPU" | awk -F, '{print NF}')
echo "[eval] GPU=$GPU  tensor_parallel_size=$TP"

EVAL_PY=$ROOT/src/eval
VERL_PY=path_to_python_env
export BCB_PYTHON=${BCB_PYTHON:-path_to_bcb_python_env}

BASE_MODEL=$(cat workdir/verl_data/model_path.txt 2>/dev/null || echo "")
BEST_MODEL=$ROOT/workdir/$EXP/best_model

OUT_DIR=$ROOT/workdir/$EXP/eval_results
mkdir -p "$OUT_DIR"

echo "=== Standalone Eval === EXP=$EXP GPU=$GPU MODELS=$MODELS ==="
[[ ",$MODELS," == *",base,"* ]] && echo "  base      : $BASE_MODEL"
[[ ",$MODELS," == *",best,"* ]] && echo "  best      : $BEST_MODEL"
echo "  BCB_PYTHON: $BCB_PYTHON"
echo "  output    : $OUT_DIR"
echo "  gpu_mem   : ${EVAL_GPU_MEM:-0.9}"
$VERL_PY -c "import sys; sys.path.insert(0,'$EVAL_PY'); import utils; print('  code gen  :', utils.code_gen_config())"
echo ""

run_bench() {
    local label=$1; shift
    local script=$1; shift
    local out=$1; shift
    # ONLY may be "all", a single name, or a comma-separated list: ONLY=apps,lcb,bcb
    if [ "$ONLY" != "all" ] && [[ ",$ONLY," != *",$label,"* ]]; then
        echo "  [skip] $label"
        return 0
    fi
    echo "--- $label ---"
    # Pass GPU as CUDA_VISIBLE_DEVICES; load_vllm auto-sets tensor_parallel_size from GPU count.
    CUDA_VISIBLE_DEVICES=$GPU $VERL_PY "$EVAL_PY/$script" --out "$out" "$@" \
        || echo "[warn] $label exited nonzero"
}

eval_model() {
    local tag=$1      # "base" or "best"
    local model=$2

    echo "### ${tag^^} MODEL ###"

    # --- code benchmarks (data already local in workdir/datasets/) ---
    run_bench apps  eval_apps.py "$OUT_DIR/${tag}_apps.json"  --model "$model"
    run_bench lcb   eval_lcb.py  "$OUT_DIR/${tag}_lcb.json"   --model "$model"
    run_bench bcb   eval_bcb.py  "$OUT_DIR/${tag}_bcb.json"   --model "$model"
    run_bench codecontest eval_codecontest.py "$OUT_DIR/${tag}_codecontest.json" --model "$model" \
        ${CODECONTEST_DATA:+--data "$CODECONTEST_DATA"} \
        ${CODECONTEST_SPLIT:+--split "$CODECONTEST_SPLIT"} \
        ${CODECONTEST_MAX_TESTS:+--max-tests "$CODECONTEST_MAX_TESTS"}

    # --- math benchmarks ---
    run_bench gsm8k    eval_gsm8k.py  "$OUT_DIR/${tag}_gsm8k.json"    --model "$model"
    run_bench math500  eval_math500.py "$OUT_DIR/${tag}_math500.json" --model "$model" \
        ${MATH500_DATA:+--data "$MATH500_DATA"}
    run_bench aime2024 eval_aime.py   "$OUT_DIR/${tag}_aime2024.json" --model "$model" --year 2024 \
        ${AIME2024_DATA:+--data "$AIME2024_DATA"}
    run_bench aime2025 eval_aime.py   "$OUT_DIR/${tag}_aime2025.json" --model "$model" --year 2025 \
        ${AIME2025_DATA:+--data "$AIME2025_DATA"}
    run_bench hmmt2025 eval_hmmt.py   "$OUT_DIR/${tag}_hmmt2025.json" --model "$model" --year 2025 \
        ${HMMT2025_DATA:+--data "$HMMT2025_DATA"}
    run_bench hmmt2026 eval_hmmt.py   "$OUT_DIR/${tag}_hmmt2026.json" --model "$model" --year 2026 \
        ${HMMT2026_DATA:+--data "$HMMT2026_DATA"}

    # --- finance benchmarks ---
    run_bench finreason eval_finreason.py "$OUT_DIR/${tag}_finreason.json" --model "$model" \
        ${FINREASON_DATA:+--data "$FINREASON_DATA"} --mode "${FINREASON_MODE:-cot}"
    run_bench finchain eval_finchain.py "$OUT_DIR/${tag}_finchain.json" --model "$model" \
        ${FINCHAIN_DATA:+--data "$FINCHAIN_DATA"} \
        ${FINCHAIN_N:+--n "$FINCHAIN_N"} \
        ${FINCHAIN_LEVEL:+--level "$FINCHAIN_LEVEL"} \
        ${FINCHAIN_DOMAIN:+--domain "$FINCHAIN_DOMAIN"} \
        ${FINCHAIN_TOPIC:+--topic "$FINCHAIN_TOPIC"} \
        --rel-tol "${FINCHAIN_TOL:-1e-3}" -v

    # --- terminal benchmarks ---
    run_bench terminal_bench_v1 eval_terminal_bench.py "$OUT_DIR/${tag}_tb_v1.json" \
        --model "$model" --version 1 ${TB1_DATA:+--data "$TB1_DATA"}
    run_bench terminal_bench_v2 eval_terminal_bench.py "$OUT_DIR/${tag}_tb_v2.json" \
        --model "$model" --version 2 ${TB2_DATA:+--data "$TB2_DATA"}

    echo ""
}

# ---- BASE MODEL ----
if [[ ",$MODELS," != *",base,"* ]]; then
    echo "[skip] base model (not in MODELS=$MODELS)"
    echo ""
elif [ -n "$BASE_MODEL" ] && [ -d "$BASE_MODEL" ]; then
    eval_model base "$BASE_MODEL"
else
    echo "[skip] base model not found at: $BASE_MODEL"
    echo ""
fi

# ---- BEST MODEL ----
if [[ ",$MODELS," != *",best,"* ]]; then
    echo "[skip] best model (not in MODELS=$MODELS)"
elif [ -d "$BEST_MODEL" ]; then
    eval_model best "$BEST_MODEL"
else
    echo "[skip] best_model not found at: $BEST_MODEL"
fi

# ---- SUMMARY ----
echo "=== Summary ==="
$VERL_PY - "$OUT_DIR" <<'PY'
import sys, json, os, glob
out_dir = sys.argv[1]
files = sorted(glob.glob(os.path.join(out_dir, "*.json")))
print(f"{'file':<32} {'benchmark':<20} {'n':>6} {'acc':>7} {'trunc':>8}")
print("-" * 78)
for f in files:
    try:
        d = json.load(open(f))
        name  = os.path.basename(f).replace(".json", "")
        acc   = d.get("accuracy")
        n     = d.get("n", "?")
        acc_s = f"{acc:.4f}" if acc is not None else "n/a"
        # Truncation rate: if this is high the score is capped by max_tokens, not by the model.
        nt    = d.get("n_truncated")
        nt_s  = f"{nt / n:.1%}" if nt is not None and isinstance(n, int) and n else "-"
        print(f"{name:<32} {d.get('benchmark',''):<20} {n:>6} {acc_s:>7} {nt_s:>8}")
    except Exception as e:
        print(f"{os.path.basename(f)}: error ({e})")
PY
