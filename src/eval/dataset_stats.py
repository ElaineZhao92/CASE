"""Compute per-dataset statistics for the eval benchmarks used in this repo.

Covers two groups:
  - code benchmarks (workdir/datasets, unified schema): task count, prompt
    length (avg/max, tokens of the student tokenizer), test-case count
    (avg/max), library-dependency stats (unique libs per task / total).
  - reasoning benchmarks (GSM8K, MATH500, AIME24/25, HMMT25/26, FinReason):
    task count and prompt length only — they have no test cases or library
    imports, so those columns render as "-". Loaded from the same local
    files / HF dataset ids the corresponding src/eval/eval_*.py scripts
    use, so the numbers match what actually gets evaluated.

Usage:
    python src/eval/dataset_stats.py
    python src/eval/dataset_stats.py --datasets-dir /path/to/datasets --format latex
    python src/eval/dataset_stats.py --skip-reasoning   # code datasets only (no HF downloads)
"""
import argparse
import json
import re
import statistics
from pathlib import Path

import pandas as pd

DEFAULT_DATASETS_DIR = Path(__file__).resolve().parents[2] / "workdir" / "datasets"

# (display name, filename) for the datasets that share the unified
# id/source/difficulty/prompt/test_type/test_json schema produced by this repo's
# data-prep pipeline. Legacy/raw/debug copies (e.g. *_old, codeparrot_*, small_*)
# are intentionally excluded.
UNIFIED_DATASETS = [
    ("APPS-train", "apps_train.parquet"),
    ("APPS-test", "apps_test.parquet"),
    ("BigCodeBench-test", "bcb_test.parquet"),
    ("LiveCodeBench-test", "lcb_test.parquet"),
]

TOKENIZER_NAME = "Qwen/Qwen3.5-9B"

_TEST_FN_RE = re.compile(r"def\s+test_\w+")
_CODE_FENCE_RE = re.compile(r"```\n?(.*?)```", re.S)
_IMPORT_RE = re.compile(r"^\s*(?:import\s+([\w\.]+)|from\s+([\w\.]+)\s+import\b)", re.M)


def _get_tokenizer():
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
        return lambda text: len(tok.encode(text))
    except Exception:
        pass
    try:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        return lambda text: len(enc.encode(text))
    except Exception:
        pass
    return lambda text: len(text.split())


def _count_test_cases(test_type, test_json):
    if isinstance(test_json, str):
        try:
            test_json = json.loads(test_json)
        except json.JSONDecodeError:
            return None
    if test_json is None:
        return None
    if test_type in ("stdin", "functional"):
        inputs = test_json.get("inputs")
        return len(inputs) if inputs is not None else None
    if test_type == "unittest":
        code = test_json.get("test", "")
        return len(_TEST_FN_RE.findall(code))
    return None


def _extract_libs(prompt):
    libs = set()
    for block in _CODE_FENCE_RE.findall(prompt):
        for mod, mod_from in _IMPORT_RE.findall(block):
            top = (mod or mod_from).split(".")[0]
            if top:
                libs.add(top)
    return libs


def _avg_max(values):
    values = [v for v in values if v is not None]
    if not values:
        return None, None
    return statistics.mean(values), max(values)


def compute_stats(path, tokenize):
    df = pd.read_parquet(path)

    lengths = [tokenize(p) for p in df["prompt"]]
    len_avg, len_max = _avg_max(lengths)

    test_counts = [
        _count_test_cases(tt, tj) for tt, tj in zip(df["test_type"], df["test_json"])
    ]
    tc_avg, tc_max = _avg_max(test_counts)

    per_task_libs = [_extract_libs(p) for p in df["prompt"]]
    lib_counts = [len(s) for s in per_task_libs]
    lib_avg = statistics.mean(lib_counts) if lib_counts else 0.0
    total_unique_libs = len(set().union(*per_task_libs)) if per_task_libs else 0

    return {
        "task_num": len(df),
        "len_avg": len_avg,
        "len_max": len_max,
        "tc_avg": tc_avg,
        "tc_max": tc_max,
        "lib_avg": lib_avg,
        "lib_total": total_unique_libs,
    }


def compute_text_stats(task_num, prompts, tokenize):
    lengths = [tokenize(p) for p in prompts]
    len_avg, len_max = _avg_max(lengths)
    return {
        "task_num": task_num,
        "len_avg": len_avg,
        "len_max": len_max,
        "tc_avg": None,
        "tc_max": None,
        "lib_avg": None,
        "lib_total": None,
    }


# --------------------------------------------------------------------------
# Reasoning benchmarks: no test cases / library imports, loaded the same way
# src/eval/eval_{gsm8k,math500,aime,hmmt,finreason}.py load them.
# --------------------------------------------------------------------------

def _load_gsm8k():
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="test")
    return list(ds["question"])


def _load_math500():
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    return list(ds["problem"])


def _load_aime(year):
    from datasets import load_dataset

    name, split = {
        2024: ("HuggingFaceH4/aime_2024", "train"),
        2025: ("MathArena/aime_2025", "train"),
    }[year]
    ds = load_dataset(name, split=split)
    return list(ds["problem"])


def _load_hmmt(year, datasets_dir):
    if year == 2025:
        local = datasets_dir / "hmmt2025.parquet"
        if local.exists():
            return list(pd.read_parquet(local)["problem"])
    from datasets import load_dataset

    ds = load_dataset(f"MathArena/hmmt_feb_{year}", split="train")
    return list(ds["problem"])


def _load_finreason(datasets_dir):
    root = datasets_dir / "FinanceReasoning" / "FinanceReasoning"
    prompts = []
    for level in ("easy", "medium", "hard"):
        f = root / f"{level}.json"
        with open(f) as fh:
            for r in json.load(fh):
                ctx = r.get("context", "") or ""
                prompts.append(f"{ctx}\n\nQuestion: {r['question']}")
    return prompts


REASONING_LOADERS = [
    ("GSM8K", lambda dd: _load_gsm8k()),
    ("MATH500", lambda dd: _load_math500()),
    ("AIME24", lambda dd: _load_aime(2024)),
    ("AIME25", lambda dd: _load_aime(2025)),
    ("HMMT25", lambda dd: _load_hmmt(2025, dd)),
    ("HMMT26", lambda dd: _load_hmmt(2026, dd)),
    ("FinReason", lambda dd: _load_finreason(dd)),
]


def fmt(x, nd=1):
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def print_markdown(rows):
    header = "| Dataset | Task num. | Len. (Avg/Max) | Test Cases (Avg/Max) | Libs dependency (Avg/Total) |"
    sep = "|---|---|---|---|---|"
    print(header)
    print(sep)
    for name, s in rows:
        print(
            f"| {name} | {s['task_num']} | {fmt(s['len_avg'])}/{fmt(s['len_max'], 0)} "
            f"| {fmt(s['tc_avg'])}/{fmt(s['tc_max'], 0)} "
            f"| {fmt(s['lib_avg'], 2)}/{fmt(s['lib_total'], 0)} |"
        )


def print_latex(rows):
    print(r"\begin{tabular}{lcccc}")
    print(r"\toprule")
    print(r"Dataset & Task num. & Len. (Avg/Max) & Test Cases (Avg/Max) & Libs dependency \\")
    print(r"\midrule")
    for name, s in rows:
        print(
            f"{name} & {s['task_num']} & {fmt(s['len_avg'])}/{fmt(s['len_max'], 0)} "
            f"& {fmt(s['tc_avg'])}/{fmt(s['tc_max'], 0)} "
            f"& {fmt(s['lib_avg'], 2)}/{fmt(s['lib_total'], 0)} \\\\"
        )
    print(r"\bottomrule")
    print(r"\end{tabular}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets-dir", type=Path, default=DEFAULT_DATASETS_DIR)
    parser.add_argument("--format", choices=["markdown", "latex"], default="markdown")
    parser.add_argument("--skip-reasoning", action="store_true",
                         help="only compute the code datasets (no HF downloads)")
    args = parser.parse_args()

    tokenize = _get_tokenizer()

    code_rows = []
    for name, filename in UNIFIED_DATASETS:
        path = args.datasets_dir / filename
        if not path.exists():
            print(f"[skip] {name}: {path} not found")
            continue
        code_rows.append((name, compute_stats(path, tokenize)))

    print("### Code benchmarks")
    if args.format == "latex":
        print_latex(code_rows)
    else:
        print_markdown(code_rows)

    if args.skip_reasoning:
        return

    reasoning_rows = []
    for name, loader in REASONING_LOADERS:
        try:
            prompts = loader(args.datasets_dir)
        except Exception as e:
            print(f"[skip] {name}: {e}")
            continue
        reasoning_rows.append((name, compute_text_stats(len(prompts), prompts, tokenize)))

    print("\n### Reasoning benchmarks")
    if args.format == "latex":
        print_latex(reasoning_rows)
    else:
        print_markdown(reasoning_rows)


if __name__ == "__main__":
    main()
