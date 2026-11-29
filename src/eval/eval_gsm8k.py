"""GSM8K evaluation (grade-school math, 1319 test problems).

Data: loaded from HuggingFace (openai/gsm8k, config 'main', split 'test').
Columns: question, answer  (answer contains '#### <number>' at the end)
Optionally pass --data /path/to/gsm8k_test.parquet to use a local parquet instead.

Usage:
  python eval_gsm8k.py --model /path/to/model [--n 500] [--gpu 0] [--out results/gsm8k.json]
"""
import os, sys, re, json, argparse
os.environ.setdefault("TMPDIR", os.path.join(os.getcwd(), "tmp")); os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import load_vllm, make_prompt, num_equal, write_results

SYSTEM_PROMPT = (
    "Solve the math problem step by step, then output only the final "
    "numeric answer inside <answer></answer>. Example: <answer>42</answer>"
)


def load_data(path=None, n=None):
    if path:
        import pandas as pd
        df = pd.read_parquet(path)
        pairs = zip(df["question"], df["answer"])
    else:
        from datasets import load_dataset
        ds = load_dataset("openai/gsm8k", "main", split="test")
        pairs = zip(ds["question"], ds["answer"])
    rows = [{"problem": q,
             "answer": a.split("####")[-1].strip().replace(",", "")}
            for q, a in pairs]
    return rows[:n] if n else rows


def grade(pred_text, gold):
    m = re.search(r'<answer>\s*([^<]+?)\s*</answer>', pred_text)
    if m:
        ans = m.group(1).strip().replace(',', '')
        return num_equal(ans, gold)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default=None, help="Optional local parquet path (default: load openai/gsm8k from HuggingFace)")
    ap.add_argument("--n", type=int, default=None, help="Subset size (default: all 1319)")
    ap.add_argument("--gpu", default=None)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    from vllm import SamplingParams
    llm, tok = load_vllm(a.model, max_model_len=16384)
    sp = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=12288)

    data = load_data(a.data, a.n)
    prompts = [make_prompt(tok, ex["problem"], thinking=True, system=SYSTEM_PROMPT) for ex in data]

    print(f"[gsm8k] generating {len(data)} problems ...", flush=True)
    outs = llm.generate(prompts, sp)
    del llm

    correct = 0
    records = []
    for ex, o in zip(data, outs):
        pred = o.outputs[0].text
        ok = grade(pred, ex["answer"])
        correct += ok
        records.append({"answer": ex["answer"], "pred_tail": pred[-150:], "correct": ok})

    acc = correct / len(data)
    print(f"GSM8K  n={len(data)}  correct={correct}  acc={acc:.4f}")

    if a.out:
        write_results(a.out, {"benchmark": "gsm8k", "model": a.model,
                               "n": len(data), "correct": correct, "accuracy": acc,
                               "records": records})
    return acc


if __name__ == "__main__":
    main()
