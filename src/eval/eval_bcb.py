"""BigCodeBench standalone evaluation.

Data: workdir/datasets/bcb_test.parquet  (1140 problems, all unittest type)
Grading: unittest via grader.py using the BCB conda env (needs 130+ libraries).

BCB_PYTHON must point to a Python with all BCB dependencies installed.
Run src/setup_bcb_env.sh once to create it.

Usage:
  python eval_bcb.py --model /path/to/model [--n 9999] [--gpu 0] [--out results/bcb.json]

  # Override BCB python if needed:
  BCB_PYTHON=/path/to/bcb/bin/python python eval_bcb.py --model ...
"""
import os, sys, json, argparse
os.environ.setdefault("TMPDIR", os.path.join(os.getcwd(), "tmp")); os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import (load_vllm, write_results, code_sampling_params, code_gen_config,
                   print_code_gen_config, CODE_SYS, CODE_MAX_MODEL_LEN, CODE_ENABLE_THINKING)

DATA = "workdir/datasets"
BCB_PY = os.environ.get("BCB_PYTHON",
                         "path_to_bcb_python_env")
SYS = CODE_SYS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=9999, help="Max problems to evaluate (default: all)")
    ap.add_argument("--gpu", default=None)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    import pandas as pd
    from concurrent.futures import ThreadPoolExecutor
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "verl"))
    from grader import grade

    print(f"[bcb] BCB_PYTHON={BCB_PY}", flush=True)

    print_code_gen_config("bcb")
    llm, tok = load_vllm(a.model, max_model_len=CODE_MAX_MODEL_LEN)
    sp = code_sampling_params()

    df = pd.read_parquet(os.path.join(DATA, "bcb_test.parquet"))
    if len(df) > a.n:
        df = df.sample(a.n, random_state=12345).reset_index(drop=True)

    prompts = [tok.apply_chat_template(
        [{"role": "system", "content": SYS}, {"role": "user", "content": row["prompt"]}],
        tokenize=False, add_generation_prompt=True, enable_thinking=CODE_ENABLE_THINKING
    ) for _, row in df.iterrows()]

    print(f"[bcb] generating {len(df)} problems ...", flush=True)
    outs = llm.generate(prompts, sp)
    del llm

    print(f"[bcb] grading (this takes a while — each test spawns a subprocess) ...", flush=True)
    texts = [o.outputs[0].text for o in outs]
    rows  = [row for _, row in df.iterrows()]

    def _grade(args):
        text, row = args
        return grade(text, row["test_type"], json.loads(row["test_json"]),
                     python_bin=BCB_PY, timeout=15)

    with ThreadPoolExecutor(max_workers=16) as ex:
        results = list(ex.map(_grade, zip(texts, rows)))

    correct = sum(results)
    fails = [{"id": row["id"], "source": row["source"], "difficulty": row["difficulty"],
               "prompt": row["prompt"][:800]}
             for row, ok in zip(rows, results) if not ok]

    acc = correct / len(df)
    # A high truncation rate means max_tokens is starving the model, not that it
    # cannot solve the problems — always read acc together with this number.
    n_trunc = sum(o.outputs[0].finish_reason == "length" for o in outs)
    print(f"BCB  n={len(df)}  correct={correct}  acc={acc:.4f}  "
          f"truncated={n_trunc} ({n_trunc / max(len(df), 1):.1%})  (BCB_PYTHON={BCB_PY})")

    if a.out:
        write_results(a.out, {"benchmark": "bcb", "model": a.model, "bcb_python": BCB_PY,
                               "n": len(df), "correct": correct, "accuracy": acc,
                               "n_truncated": n_trunc, "gen_config": code_gen_config(),
                               "failures": fails})
    return acc


if __name__ == "__main__":
    main()
