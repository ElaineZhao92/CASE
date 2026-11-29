"""LiveCodeBench standalone evaluation.

Data: workdir/datasets/lcb_test.parquet
Grading: functional / stdin matching via grader.py

Usage:
  python eval_lcb.py --model /path/to/model [--n 9999] [--gpu 0] [--out results/lcb.json]
"""
import os, sys, json, argparse
os.environ.setdefault("TMPDIR", os.path.join(os.getcwd(), "tmp")); os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import (load_vllm, write_results, code_sampling_params, code_gen_config,
                   print_code_gen_config, CODE_SYS, CODE_MAX_MODEL_LEN, CODE_ENABLE_THINKING)

DATA = "workdir/datasets"
SYS = CODE_SYS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=9999, help="Max problems to evaluate (default: all)")
    ap.add_argument("--gpu", default=None)
    ap.add_argument("--out", default="")
    ap.add_argument("--dump", default="",
                    help="Path to write per-problem LLM responses for human inspection. "
                         "Default: <out>_responses.json when --out is set.")
    a = ap.parse_args()

    import pandas as pd
    from concurrent.futures import ThreadPoolExecutor
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "verl"))
    from grader import grade

    print_code_gen_config("lcb")
    llm, tok = load_vllm(a.model, max_model_len=CODE_MAX_MODEL_LEN)
    sp = code_sampling_params()

    df = pd.read_parquet(os.path.join(DATA, "lcb_test.parquet"))
    if len(df) > a.n:
        df = df.sample(a.n, random_state=12345).reset_index(drop=True)

    prompts = [tok.apply_chat_template(
        [{"role": "system", "content": SYS}, {"role": "user", "content": row["prompt"]}],
        tokenize=False, add_generation_prompt=True, enable_thinking=CODE_ENABLE_THINKING
    ) for _, row in df.iterrows()]

    print(f"[lcb] generating {len(df)} problems ...", flush=True)
    outs = llm.generate(prompts, sp)
    del llm

    print(f"[lcb] grading ...", flush=True)
    texts = [o.outputs[0].text for o in outs]
    rows  = [row for _, row in df.iterrows()]

    def _grade(args):
        text, row = args
        return grade(text, row["test_type"], json.loads(row["test_json"]),
                     python_bin=sys.executable, timeout=10)

    from concurrent.futures import ThreadPoolExecutor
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
    print(f"LCB  n={len(df)}  correct={correct}  acc={acc:.4f}  "
          f"truncated={n_trunc} ({n_trunc / max(len(df), 1):.1%})")

    if a.out:
        write_results(a.out, {"benchmark": "lcb", "model": a.model,
                               "n": len(df), "correct": correct, "accuracy": acc,
                               "gen_config": code_gen_config(),
                               "failures": fails})

    dump_path = a.dump or (os.path.splitext(a.out)[0] + "_responses.json" if a.out else "")
    if dump_path:
        responses = [{
            "id": row["id"], "source": row["source"], "difficulty": row["difficulty"],
            "test_type": row["test_type"],
            "passed": bool(ok),
            "finish_reason": o.outputs[0].finish_reason,   # "length" => truncated by max_tokens
            "output_tokens": len(o.outputs[0].token_ids),
            "prompt": row["prompt"],
            "response": text,
        } for row, text, o, ok in zip(rows, texts, outs, results)]
        n_trunc = sum(r["finish_reason"] == "length" for r in responses)
        write_results(dump_path, {"benchmark": "lcb", "model": a.model,
                                  "n": len(df), "correct": correct, "accuracy": acc,
                                  "gen_config": code_gen_config(),
                                  "n_truncated": n_trunc, "responses": responses})
        print(f"[lcb] dumped {len(responses)} responses ({n_trunc} truncated) → {dump_path}")
    return acc


def extract_final_answer(text: str) -> str:
    """
    Remove Qwen thinking content before grading.
    Keep only the final answer region so the grader does not accidentally
    extract code from the reasoning part.
    """
    if not text:
        return ""

    # Qwen thinking mode usually separates reasoning and final answer by </think>
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[-1]

    # If the model follows <answer>...</answer>, keep only that region
    if "<answer>" in text and "</answer>" in text:
        text = text.split("<answer>", 1)[1].split("</answer>", 1)[0]

    return text.strip()

if __name__ == "__main__":
    main()
