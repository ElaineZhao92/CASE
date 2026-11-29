"""Convert round R's Claude-authored teacher_problems.json -> VERL train.parquet.
Val reuses the fixed MBPP held-out parquet. Run with train env python.
Usage: python make_round_parquet.py <R> --out-dir workdir/code3
"""
import json, os, sys, argparse
import pandas as pd

SYS = ("You are an expert Python programmer. Reason briefly, then put your FINAL "
       "solution in a single ```python ... ``` block defining exactly the "
       "requested function.")

def row(problem, ep, tests, idx):
    return {"data_source": "code",
            "prompt": [{"role": "system", "content": SYS},
                       {"role": "user", "content": f"{problem}\n\nImplement the function `{ep}`."}],
            "ability": "code",
            "reward_model": {"style": "rule",
                             "ground_truth": json.dumps({"entry_point": ep, "tests": tests})},
            "extra_info": {"split": "train", "index": idx, "entry_point": ep}}

ap = argparse.ArgumentParser()
ap.add_argument("r", type=int)
ap.add_argument("--out-dir", default="workdir/code3")
args = ap.parse_args()

rp = os.path.join(args.out_dir, "rounds", f"round_{args.r:02d}", "teacher_problems.json")
probs = json.load(open(rp))
rows = [row(p["problem"], p["entry_point"], p["tests"], i) for i, p in enumerate(probs)]
d = os.path.join(args.out_dir, "verl_data", f"round_{args.r:02d}")
os.makedirs(d, exist_ok=True)
pd.DataFrame(rows).to_parquet(os.path.join(d, "train.parquet"))
# reuse the shared MBPP val parquet
print(f"round {args.r}: wrote {len(rows)} train rows -> {d}/train.parquet")
