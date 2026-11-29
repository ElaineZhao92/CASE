"""HMMT Feb evaluation (competition math; 2025: 30 problems, 2026: 33 problems).

Data: loaded from HuggingFace (MathArena/hmmt_feb_<year>, split 'train').
Columns: problem, answer, problem_type
Optionally pass --data /path/to/hmmt.parquet to use a local parquet instead.

Answers are LaTeX expressions (fractions, roots, integers, etc.) — not just integers.
Grading: exact LaTeX match after normalization, then numeric fallback.

Usage:
  python eval_hmmt.py --model /path/to/model [--year 2025] [--gpu 0] [--out results/hmmt.json]
  python eval_hmmt.py --model /path/to/model --data /custom/path.parquet
"""
import os, sys, re, json, argparse
os.environ.setdefault("TMPDIR", os.path.join(os.getcwd(), "tmp")); os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import load_vllm, make_prompt, extract_boxed, extract_last_number, num_equal, write_results

SYSTEM = ("You are an expert mathematician competing in HMMT. "
          "Solve the problem carefully, then state your final answer inside \\boxed{...}.")


def load_data(path=None, year=2025):
    if path:
        import pandas as pd
        df = pd.read_parquet(path)
        pairs = zip(df["problem"], df["answer"])
    else:
        from datasets import load_dataset
        ds = load_dataset(f"MathArena/hmmt_feb_{year}", split="train")
        pairs = zip(ds["problem"], ds["answer"])
    return [{"problem": p, "answer": str(a)} for p, a in pairs]


def normalize_latex(s):
    """Normalize a LaTeX math string for comparison."""
    s = str(s).strip()
    # remove surrounding $...$
    s = re.sub(r'^\$+|\$+$', '', s).strip()
    # collapse whitespace
    s = re.sub(r'\s+', '', s)
    # normalize \left( \right) → ( )
    s = s.replace(r'\left(', '(').replace(r'\right)', ')')
    s = s.replace(r'\left[', '[').replace(r'\right]', ']')
    # normalize \cdot → *
    s = s.replace(r'\cdot', '*')
    return s.lower()


def try_numeric(s):
    """Try to evaluate a simple LaTeX expression numerically."""
    s = str(s)
    # simple fraction \frac{a}{b}
    m = re.match(r'^\\frac\{(-?\d+)\}\{(-?\d+)\}$', s.replace(' ', ''))
    if m:
        try:
            return float(m.group(1)) / float(m.group(2))
        except ZeroDivisionError:
            pass
    # plain number
    try:
        return float(re.sub(r'[^0-9.\-]', '', s))
    except ValueError:
        pass
    return None


def grade(pred_text, gold):
    ans = extract_boxed(pred_text)
    if ans is None:
        return False

    gold_n = normalize_latex(gold)
    ans_n  = normalize_latex(ans)

    # 1. exact match after normalization
    if ans_n == gold_n:
        return True

    # 2. numeric equality (handles simple fractions and integers)
    v_ans  = try_numeric(ans_n)
    v_gold = try_numeric(gold_n)
    if v_ans is not None and v_gold is not None:
        return abs(v_ans - v_gold) < 1e-6

    # 3. last-resort: strip all non-alphanumeric and compare
    strip = lambda s: re.sub(r'[^a-z0-9]', '', s)
    return strip(ans_n) == strip(gold_n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default=None, help="Optional local parquet path (default: load MathArena/hmmt_feb_<year> from HuggingFace)")
    ap.add_argument("--year", type=int, default=2025, choices=[2025, 2026])
    ap.add_argument("--gpu", default=None)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    tag = f"hmmt{a.year}"

    from vllm import SamplingParams
    llm, tok = load_vllm(a.model, max_model_len=32768)
    sp = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=28672)

    data = load_data(a.data, a.year)
    src = a.data or f"MathArena/hmmt_feb_{a.year}"
    print(f"[{tag}] {len(data)} problems loaded from {src}", flush=True)

    prompts = [make_prompt(tok, ex["problem"], thinking=True, system=SYSTEM) for ex in data]

    print(f"[{tag}] generating ...", flush=True)
    outs = llm.generate(prompts, sp)
    del llm

    correct = 0
    records = []
    for ex, o in zip(data, outs):
        pred = o.outputs[0].text
        ok = grade(pred, ex["answer"])
        correct += ok
        records.append({"answer": ex["answer"],
                        "pred_boxed": extract_boxed(pred) or "",
                        "correct": ok})

    acc = correct / max(len(data), 1)
    print(f"HMMT{a.year}  n={len(data)}  correct={correct}  acc={acc:.4f}")
    print(f"  (note: grading is approximate for complex LaTeX answers)")

    if a.out:
        write_results(a.out, {"benchmark": tag, "model": a.model,
                               "n": len(data), "correct": correct, "accuracy": acc,
                               "records": records})
    return acc


if __name__ == "__main__":
    main()
