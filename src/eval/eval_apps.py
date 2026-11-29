"""APPS-test standalone evaluation.

Data: workdir/datasets/apps_test.parquet  (5000 problems, fixed seed sample via --n)
Grading: stdin/stdout matching via grader.py

Usage:
  python eval_apps.py --model /path/to/model [--n 1000] [--gpu 0] [--out results/apps.json]
"""
import os, sys, json, argparse
os.environ.setdefault("TMPDIR", os.path.join(os.getcwd(), "tmp")); os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "verl"))
from utils import (load_vllm, write_results, code_sampling_params, code_gen_config,
                   print_code_gen_config, CODE_SYS, CODE_MAX_MODEL_LEN, CODE_ENABLE_THINKING)

DATA = "workdir/datasets"
SYS = CODE_SYS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=9999, help="Max problems (default: all 5000)")
    ap.add_argument("--gpu", default=None)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    import pandas as pd
    from concurrent.futures import ThreadPoolExecutor
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "verl"))
    from grader import grade

    print_code_gen_config("apps")
    llm, tok = load_vllm(a.model, max_model_len=CODE_MAX_MODEL_LEN)
    sp = code_sampling_params()

    df = pd.read_parquet(os.path.join(DATA, "apps_test.parquet"))
    if len(df) > a.n:
        df = df.sample(a.n, random_state=12345).reset_index(drop=True)

    prompts = [tok.apply_chat_template(
        [{"role": "system", "content": SYS}, {"role": "user", "content": row["prompt"]}],
        tokenize=False, add_generation_prompt=True, enable_thinking=CODE_ENABLE_THINKING
    ) for _, row in df.iterrows()]

    print(f"[apps] generating {len(df)} problems ...", flush=True)
    outs = llm.generate(prompts, sp)
    del llm

    print(f"[apps] grading ...", flush=True)
    texts = [o.outputs[0].text for o in outs]
    rows  = [row for _, row in df.iterrows()]

    def _grade(args):
        text, row = args
        return grade(text, row["test_type"], json.loads(row["test_json"]),
                     python_bin=sys.executable, timeout=10)

    with ThreadPoolExecutor(max_workers=32) as ex:
        results = list(ex.map(_grade, zip(texts, rows)))

    correct = sum(results)
    fails = [{"id": row["id"], "source": row["source"], "difficulty": row["difficulty"],
               "prompt": row["prompt"][:800]}
             for row, ok in zip(rows, results) if not ok]

    acc = correct / len(df)
    # A high truncation rate means max_tokens is starving the model, not that it
    # cannot solve the problems — always read acc together with this number.
    n_trunc = sum(o.outputs[0].finish_reason == "length" for o in outs)
    print(f"APPS  n={len(df)}  correct={correct}  acc={acc:.4f}  "
          f"truncated={n_trunc} ({n_trunc / max(len(df), 1):.1%})")

    if a.out:
        write_results(a.out, {"benchmark": "apps", "model": a.model,
                               "n": len(df), "correct": correct, "accuracy": acc,
                               "n_truncated": n_trunc, "gen_config": code_gen_config(),
                               "failures": fails})
    return acc


if __name__ == "__main__":
    main()
