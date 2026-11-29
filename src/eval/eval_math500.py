"""MATH-500 evaluation (500 problems from the MATH test set used in
"Let's Verify Step by Step").

Data: loaded from HuggingFace (HuggingFaceH4/MATH-500, split 'test').
Columns: problem, solution, answer, subject, level, unique_id
Optionally pass --data /path/to/math500.parquet to use a local parquet with the
same columns.

Prompt: the instruction from the dataset's own eval.yaml, so the numbers are
comparable to published MATH-500 results.

Grading: rule-based, in src/eval/math_grader.py — normalisation, then
numeric / structural / symbolic equivalence. The dataset's eval.yaml uses an
LLM judge (model_graded_fact); we do not, because a judge would add an API
dependency to an offline benchmark and would make round-over-round training
numbers non-reproducible. See math_grader.py for what the rule-based grader
accepts, and run `python src/eval/math_grader.py --selftest` after touching
it.

Usage:
  python eval_math500.py --model /path/to/model [--n 200] [--gpu 0] [--out results/math500.json]
  python eval_math500.py --model /path/to/model --level 5      # hardest tier only
  python eval_math500.py --model /path/to/model --subject Geometry
  python eval_math500.py --model /path/to/model --data /custom/path/math500.parquet
"""
import os, sys, json, argparse
from collections import defaultdict
os.environ.setdefault("TMPDIR", os.path.join(os.getcwd(), "tmp")); os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import load_vllm, make_prompt, write_results
from math_grader import grade, extract_answer

HF_DATASET = ("HuggingFaceH4/MATH-500", "test")

# Verbatim from the dataset's eval.yaml prompt_template.
SYSTEM = ("Solve the following math problem efficiently and clearly. The last line "
          "of your response should be of the following format: 'Therefore, the final "
          "answer is: $\\boxed{ANSWER}$. I hope it is correct' (without quotes) where "
          "ANSWER is just the final number or expression that solves the problem. "
          "Think step by step before answering.")

MAX_MODEL_LEN = int(os.environ.get("EVAL_MAX_MODEL_LEN", 32768))
MAX_TOKENS    = int(os.environ.get("EVAL_MAX_TOKENS", 28672))


def load_data(path=None, n=None, level=None, subject=None):
    if path:
        import pandas as pd
        df = pd.read_parquet(path)
        rows = [{"problem": r["problem"], "answer": str(r["answer"]),
                 "subject": r.get("subject", ""), "level": r.get("level", ""),
                 "unique_id": r.get("unique_id", "")} for _, r in df.iterrows()]
    else:
        from datasets import load_dataset
        name, split = HF_DATASET
        ds = load_dataset(name, split=split)
        rows = [{"problem": ex["problem"], "answer": str(ex["answer"]),
                 "subject": ex["subject"], "level": ex["level"],
                 "unique_id": ex["unique_id"]} for ex in ds]

    if level is not None:
        rows = [r for r in rows if str(r["level"]) == str(level)]
    if subject:
        want = subject.lower()
        rows = [r for r in rows if str(r["subject"]).lower() == want]
    # Deterministic subset so --n runs are comparable across checkpoints.
    return rows[:n] if n else rows


def _breakdown(records, key):
    agg = defaultdict(lambda: [0, 0])
    for r in records:
        a = agg[r.get(key, "?")]
        a[0] += bool(r["correct"])
        a[1] += 1
    return {str(k): {"correct": v[0], "n": v[1], "accuracy": v[0] / v[1]}
            for k, v in sorted(agg.items(), key=lambda kv: str(kv[0]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default=None,
                    help="Optional local parquet (default: load HuggingFaceH4/MATH-500 from HuggingFace)")
    ap.add_argument("--n", type=int, default=None, help="Subset size (default: all 500)")
    ap.add_argument("--level", default=None, help="Keep only this difficulty level (1-5)")
    ap.add_argument("--subject", default=None, help="Keep only this subject, e.g. Geometry")
    ap.add_argument("--gpu", default=None)
    ap.add_argument("--out", default="")
    ap.add_argument("--dump", default="",
                    help="Write per-problem responses for inspection. "
                         "Default: <out>_responses.json when --out is set.")
    a = ap.parse_args()

    if a.data and not os.path.exists(a.data):
        raise FileNotFoundError(f"MATH-500 parquet not found at: {a.data}")

    from vllm import SamplingParams
    llm, tok = load_vllm(a.model, max_model_len=MAX_MODEL_LEN)
    sp = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=MAX_TOKENS)

    data = load_data(a.data, a.n, a.level, a.subject)
    src = a.data or HF_DATASET[0]
    print(f"[math500] {len(data)} problems loaded from {src}", flush=True)
    if not data:
        raise SystemExit("No problems left after filtering.")

    prompts = [make_prompt(tok, ex["problem"], thinking=True, system=SYSTEM) for ex in data]

    print(f"[math500] generating ...", flush=True)
    outs = llm.generate(prompts, sp)
    del llm

    correct = 0
    records, responses = [], []
    for ex, o in zip(data, outs):
        pred_text = o.outputs[0].text
        pred = extract_answer(pred_text)
        ok = grade(pred_text, ex["answer"])
        correct += ok
        records.append({"unique_id": ex["unique_id"], "subject": ex["subject"],
                        "level": ex["level"], "answer": ex["answer"],
                        "pred": pred if pred is not None else "",
                        "correct": bool(ok)})
        responses.append({"unique_id": ex["unique_id"], "problem": ex["problem"],
                          "answer": ex["answer"], "pred": pred or "",
                          "correct": bool(ok),
                          "finish_reason": o.outputs[0].finish_reason,
                          "output_tokens": len(o.outputs[0].token_ids),
                          "response": pred_text})

    acc = correct / len(data)
    # No extractable answer usually means the response was cut off mid-reasoning;
    # read accuracy together with these two numbers before blaming the model.
    n_trunc = sum(r["finish_reason"] == "length" for r in responses)
    n_noans = sum(1 for r in records if not r["pred"])
    by_level   = _breakdown(records, "level")
    by_subject = _breakdown(records, "subject")

    print(f"MATH500  n={len(data)}  correct={correct}  acc={acc:.4f}  "
          f"truncated={n_trunc} ({n_trunc / len(data):.1%})  no_answer={n_noans}")
    for k, v in by_level.items():
        print(f"    level {k}: {v['correct']:>3}/{v['n']:<3} {v['accuracy']:.4f}")
    for k, v in by_subject.items():
        print(f"    {k:<24} {v['correct']:>3}/{v['n']:<3} {v['accuracy']:.4f}")

    if a.out:
        write_results(a.out, {"benchmark": "math500", "model": a.model,
                              "n": len(data), "correct": correct, "accuracy": acc,
                              "n_truncated": n_trunc, "n_no_answer": n_noans,
                              "gen_config": {"max_model_len": MAX_MODEL_LEN,
                                             "max_tokens": MAX_TOKENS,
                                             "temperature": 0.6, "top_p": 0.95,
                                             "top_k": 20, "enable_thinking": True},
                              "by_level": by_level, "by_subject": by_subject,
                              "records": records})

    dump_path = a.dump or (os.path.splitext(a.out)[0] + "_responses.json" if a.out else "")
    if dump_path:
        write_results(dump_path, {"benchmark": "math500", "model": a.model,
                                  "n": len(data), "correct": correct, "accuracy": acc,
                                  "n_truncated": n_trunc, "responses": responses})
        print(f"[math500] dumped {len(responses)} responses ({n_trunc} truncated) → {dump_path}")
    return acc


if __name__ == "__main__":
    main()
