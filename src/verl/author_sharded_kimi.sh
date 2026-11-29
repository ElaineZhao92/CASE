#!/usr/bin/env bash
# Parallel sharded kimi authoring for code_kimi_teacher.
# Usage: author_sharded_kimi.sh <PREV_RD> <NEXT_RD> <apps> <lcb> <bcb>
#   reads reports from rounds/round_<PREV>/{apps,lcb,bcb}_errors.md
#   runs 3 concurrent workers (one per benchmark) -> round_<NEXT>_shard_* dirs
#   merges the 3 claude_problems.json -> round_<NEXT>/claude_problems.json
set -u
cd path_to_project
EXP=code_kimi_teacher
PREV=$(printf %02d "$1"); NEXT=$(printf %02d "$2"); CA=$3; CL=$4; CB=$5
R=workdir/$EXP/rounds
REPORTS=("$R/round_$PREV/apps_errors.md" "$R/round_$PREV/lcb_errors.md" "$R/round_$PREV/bcb_errors.md")
PY=path_to_python_env
BCB=path_to_bcb_python_env
AUTH=.claude/skills/teacher/scripts/claude_code_agent.py
EX=.claude/skills/teacher/examples/examples.md

for f in "${REPORTS[@]}"; do [ -f "$f" ] || { echo "[err] missing report $f"; exit 2; }; done

run_shard() {
  local name=$1 c1=$2 c2=$3 c3=$4
  local out="$R/round_${NEXT}_shard_$name"
  mkdir -p "$out"
  BCB_PYTHON=$BCB $PY $AUTH author --backend kimi --model kimi-k3 --timeout 10800 \
    --reports "${REPORTS[@]}" --examples $EX --out "$out" --counts $c1 $c2 $c3 \
    > logs/${EXP}_author_r${NEXT}_$name.log 2>&1
  echo "[shard $name] exited $?"
}

echo "[sharded] round$NEXT authoring: apps=$CA lcb=$CL bcb=$CB (3 parallel workers)"
run_shard apps "$CA" 0 0 &
run_shard lcb  0 "$CL" 0 &
run_shard bcb  0 0 "$CB" &
wait
echo "[sharded] all workers done. merging..."

NEXT=$NEXT CA=$CA CL=$CL CB=$CB $PY - <<'PYEOF'
import json, os
R="workdir/code_kimi_teacher/rounds"; NEXT=os.environ["NEXT"]
tgt={"apps":int(os.environ["CA"]),"lcb":int(os.environ["CL"]),"bcb":int(os.environ["CB"])}
merged=[]; rep={}
for name in ["apps","lcb","bcb"]:
    f=f"{R}/round_{NEXT}_shard_{name}/claude_problems.json"
    if os.path.exists(f):
        try:
            d=json.load(open(f)); kept=d[:tgt[name]]   # trim: kimi worker may over-author past the budget
            merged+=kept; rep[name]=f"{len(d)}->{len(kept)}"
        except Exception as e: rep[name]=f"ERR {e}"
    else: rep[name]="MISSING(shard failed — refill needed)"
os.makedirs(f"{R}/round_{NEXT}", exist_ok=True)
json.dump(merged, open(f"{R}/round_{NEXT}/claude_problems.json","w"), indent=2, ensure_ascii=False)
print("per-shard(authored->kept):", rep, "| MERGED total:", len(merged))
PYEOF
echo "AUTHORING_SHARDED_DONE round$NEXT"
