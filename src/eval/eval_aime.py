"""AIME 2024 and 2025 evaluation (30 problems each).

Data: loaded from HuggingFace —
  AIME 2024: HuggingFaceH4/aime_2024 (split 'train')
  AIME 2025: MathArena/aime_2025    (split 'train', same source as HMMT)
Both provide 'problem' and 'answer' columns; a boxed-answer instruction is appended
to each problem since the raw text carries no formatting instructions.

Optionally pass --data /path/to/aime.parquet to use a local verl-style parquet
(schema: prompt = array of {role, content}; reward_model with 'ground_truth').

Grading: look for "Answer: <number>" at the end of the response, or \\boxed{...}.
Answers are integers 0-999.

Usage:
  python eval_aime.py --model /path/to/model --year 2024 [--gpu 0] [--out results/aime2024.json]
  python eval_aime.py --model /path/to/model --year 2025
  python eval_aime.py --model /path/to/model --year 2024 --data /custom/path/aime24.parquet
"""
import os, sys, re, json, argparse
os.environ.setdefault("TMPDIR", os.path.join(os.getcwd(), "tmp")); os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import load_vllm, extract_boxed, extract_last_number, num_equal, write_results

HF_DATASETS = {
    2024: ("HuggingFaceH4/aime_2024", "train"),
    2025: ("MathArena/aime_2025", "train"),
}

INSTRUCTION = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."


def load_data(path=None, year=2024):
    if path:
        return load_parquet(path)
    from datasets import load_dataset
    name, split = HF_DATASETS[year]
    ds = load_dataset(name, split=split)
    return [{"problem": p + INSTRUCTION, "answer": str(a).strip()}
            for p, a in zip(ds["problem"], ds["answer"])]


def load_parquet(path):
    """Legacy verl-style parquet: prompt already contains full instructions."""
    import pandas as pd
    import numpy as np
    df = pd.read_parquet(path)
    rows = []
    for _, row in df.iterrows():
        # prompt is an array of message dicts
        prompt_arr = row["prompt"]
        content = prompt_arr[0]["content"] if hasattr(prompt_arr[0], "__getitem__") else str(prompt_arr[0])

        # reward_model can be a dict or a numpy array of dicts
        rm = row["reward_model"]
        if isinstance(rm, np.ndarray):
            rm = rm[0]
        gold = str(rm.get("ground_truth", "") if isinstance(rm, dict) else "").strip()

        if content and gold:
            rows.append({"problem": content, "answer": gold})
    return rows


def grade(pred_text, gold):
    # 1. look for "Answer: <number>" (format the parquet prompts request)
    m = re.search(r'[Aa]nswer:\s*\$?\s*(-?\d+)', pred_text)
    if m:
        ans = m.group(1)
        if num_equal(ans, gold):
            return True
    # 2. \boxed{...}
    ans = extract_boxed(pred_text)
    if ans is not None:
        ans_clean = re.sub(r'[^0-9\-]', '', str(ans))
        if ans_clean == gold or num_equal(ans_clean, gold):
            return True
    # 3. last integer in response tail
    ans = extract_last_number(pred_text[-300:])
    return num_equal(ans, gold)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--year", type=int, required=True, choices=[2024, 2025])
    ap.add_argument("--data", default="", help="Optional local verl-style parquet (default: load from HuggingFace)")
    ap.add_argument("--gpu", default=None)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    if a.data and not os.path.exists(a.data):
        raise FileNotFoundError(f"AIME {a.year} parquet not found at: {a.data}")

    from vllm import SamplingParams
    llm, tok = load_vllm(a.model, max_model_len=32768)
    # thinking on; generous budget for hard competition math
    sp = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=28672)

    data = load_data(a.data, a.year)
    src = a.data or HF_DATASETS[a.year][0]
    print(f"[aime{a.year}] {len(data)} problems loaded from {src}", flush=True)

    # Use the prompt as-is from the parquet (already has "Answer: $Answer" instructions)
    prompts = [tok.apply_chat_template(
        [{"role": "user", "content": ex["problem"]}],
        tokenize=False, add_generation_prompt=True, enable_thinking=True
    ) for ex in data]

    print(f"[aime{a.year}] generating ...", flush=True)
    outs = llm.generate(prompts, sp)
    del llm

    correct = 0
    records = []
    for ex, o in zip(data, outs):
        pred = o.outputs[0].text
        ok = grade(pred, ex["answer"])
        correct += ok
        records.append({"answer": ex["answer"], "pred_tail": pred[-200:], "correct": ok})

    acc = correct / max(len(data), 1)
    print(f"AIME{a.year}  n={len(data)}  correct={correct}  acc={acc:.4f}")

    if a.out:
        write_results(a.out, {"benchmark": f"aime{a.year}", "model": a.model,
                               "n": len(data), "correct": correct, "accuracy": acc,
                               "records": records})
    return acc


if __name__ == "__main__":
    main()
