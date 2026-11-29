"""DeepMind CodeContests evaluation — validation + test splits.

Data: workdir/datasets/code_contests/data/{valid,test}-*.parquet
      (117 validation + 165 test = 282 raw problems), fetched with

        python -c "from huggingface_hub import snapshot_download; snapshot_download(
            repo_id='deepmind/code_contests', repo_type='dataset',
            allow_patterns=['data/valid-*.parquet','data/test-*.parquet','*.json','*.md'],
            local_dir='workdir/datasets/code_contests')"

      The 39 train shards are deliberately not downloaded — this is a test-only
      benchmark here. Point --data elsewhere to use another copy.

HOW MANY PROBLEMS ARE ACTUALLY USABLE: 276 = 114 valid + 162 test.
Six problems are dropped, all of them INTERACTIVE (cf_tags contains
"interactive"; 3 in valid, 3 in test). An interactive problem's solution talks
to a judge process turn by turn, so the recorded stdin/stdout transcript in the
parquet cannot grade it — every submission, reference solutions included,
scores 0. Nothing else is unusable: all 282 have a non-empty description, all
282 have at least 6 test cases, and input_file/output_file are empty for all
282 (no file-IO problems in these two splits). Keep the interactive six anyway
with --include-interactive.

Grading: stdin/stdout matching via src/verl/grader.py — the same grader the
training reward and eval_apps/eval_lcb use, so the numbers are comparable.
A problem counts as solved only if EVERY selected test case matches.

Test-case selection (--max-tests, default 20): a problem ships a median of 203
cases (1-2 public, 0-50 private, ~200 machine-generated adversarial ones).
Running all of them for all 276 problems would be ~56k sandboxed subprocess
launches, so by default we grade the public + private cases first (the official
ones, and the cheap ones — a failure there short-circuits the rest) and then
fill the budget with an evenly spaced stride over the generated cases. Pass
--max-tests 0 to grade every case. Raising it lowers scores: the generated
cases are the large adversarial inputs that make Python solutions time out.

Two diagnostics printed alongside accuracy, because on this benchmark a raw
accuracy number is easy to misread:
  * n_truncated     — answers cut off by max_tokens. High => the budget is
                      starving the model, not the model failing.
  * n_multi_answer  — problems whose statement says "if there are several
                      answers, print any". Exact stdout matching marks a valid
                      alternative answer WRONG, so accuracy is a lower bound;
                      61 of the 282 problems (21%) are of this kind. They are
                      counted normally in `accuracy` — the diagnostic just tells
                      you how much of the gap is a checker artefact.

--selftest replays the dataset's own reference PYTHON3 solutions through the
exact same harness. It is the way to sanity-check a --max-tests / --timeout
choice: whatever fraction it recovers is roughly the ceiling this harness can
award any model. Last measured 174/214 = 0.813 at the defaults.

KNOWN GRADER LIMITATION (affects APPS and LCB too, not just this file).
grader._run feeds stdin through a PIPE (subprocess input=...). The standard
competitive-Python fast-IO idiom

    input = io.BytesIO(os.read(0, os.fstat(0).st_size)).readline

asks stdin for its SIZE, which is 0 for a pipe but the real length for a file —
real judges hand the program a file. Under a pipe such a program reads nothing
and dies on the first parse, scoring 0 however correct it is. It shows up as
`runtime_error` in the --selftest breakdown (11 of the 214 reference solutions),
and 164 of those 214 problems have at least one reference solution written this
way, so models fluent in the idiom lose points to it as well. Fixing it means
redirecting stdin from a temp file inside grader._run, which changes the shared
training reward — deliberately not done here.

Usage:
  python eval_codecontest.py --model /path/to/model [--out results/codecontest.json]
  python eval_codecontest.py --model /path/to/model --split test        # 162 problems
  python eval_codecontest.py --model /path/to/model --n 50 --max-tests 10
  python eval_codecontest.py --selftest --max-tests 20                  # no GPU needed
"""
import os, sys, re, glob, json, random, shutil, tempfile, argparse
from collections import defaultdict

os.environ.setdefault("TMPDIR", os.path.join(os.getcwd(), "tmp"))
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "verl"))
from utils import (load_vllm, write_results, code_sampling_params, code_gen_config,
                   print_code_gen_config, CODE_SYS, CODE_MAX_MODEL_LEN, CODE_ENABLE_THINKING)

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
DEFAULT_DATA = os.path.join(ROOT, "workdir", "datasets", "code_contests")
SPLITS = ("valid", "test")
SYS = CODE_SYS

# ClassLabel names from dataset_infos.json — the parquet stores these as ints.
SOURCE_NAMES = ["UNKNOWN_SOURCE", "CODECHEF", "CODEFORCES", "HACKEREARTH",
                "CODEJAM", "ATCODER", "AIZU"]
DIFFICULTY_NAMES = ["UNKNOWN_DIFFICULTY", "EASY", "MEDIUM", "HARD", "HARDER", "HARDEST",
                    "EXTERNAL"] + list("ABCDEFGHIJKLMNOPQRSTUV")
LANG_PYTHON3 = 3

# Statements are raw problem text with no output-format instruction of their own;
# CODE_SYS asks for a self-contained program, this pins down the IO convention.
PROMPT_SUFFIX = ("\n\nWrite a complete Python program that reads from standard input "
                 "and writes the answer to standard output.")

# "print any of them" problems: exact stdout matching cannot score these fairly.
MULTI_ANSWER_RE = re.compile(
    r"(?i)(print|output)\s+any|any\s+of\s+them|if\s+there\s+are\s+(multiple|several)\s+"
    r"(possible\s+)?(answers|solutions)")


def _bucket_rating(r):
    """CF rating -> coarse bucket for the breakdown table (0 = unrated)."""
    r = int(r or 0)
    if r <= 0:
        return "unrated"
    for hi in (1200, 1600, 2000, 2400):
        if r <= hi:
            return f"<={hi}"
    return ">2400"


def select_tests(row, max_tests):
    """Ordered (inputs, outputs) for one problem, capped at max_tests (0 = all).

    Order is public -> private -> generated. Public/private are the official
    cases and are small, so putting them first makes the grader's
    first-failure short-circuit cheap. The generated cases are subsampled with
    an even stride rather than a head slice: they are ordered by the generator,
    not by difficulty, and a head slice would grade 20 near-identical tiny
    inputs while skipping every large adversarial one.
    """
    ins, outs, kinds = [], [], []
    for kind in ("public_tests", "private_tests", "generated_tests"):
        g = row[kind]
        for i, o in zip(list(g["input"]), list(g["output"])):
            ins.append(str(i)); outs.append(str(o)); kinds.append(kind)
    if max_tests and len(ins) > max_tests:
        keep = [i for i, k in enumerate(kinds) if k != "generated_tests"][:max_tests]
        gen = [i for i, k in enumerate(kinds) if k == "generated_tests"]
        room = max_tests - len(keep)
        if room > 0 and gen:
            step = len(gen) / room
            keep += [gen[min(len(gen) - 1, int(j * step))] for j in range(room)]
        keep = sorted(set(keep))
        ins = [ins[i] for i in keep]
        outs = [outs[i] for i in keep]
    return ins, outs


def load_data(data_path, splits, max_tests, include_interactive=False, n=None, seed=12345):
    """Rows of the usable benchmark, one dict per problem."""
    import pandas as pd
    rows, n_raw, n_interactive = [], 0, 0
    for split in splits:
        pat = os.path.join(data_path, "data", f"{split}-*.parquet")
        files = sorted(glob.glob(pat))
        if not files:
            # also accept a bare directory of parquet files or a single file
            files = sorted(glob.glob(os.path.join(data_path, f"{split}-*.parquet")))
        if not files:
            raise FileNotFoundError(f"no parquet for split '{split}' under {data_path} "
                                    f"(expected data/{split}-*.parquet)")
        df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        n_raw += len(df)
        for _, r in df.iterrows():
            tags = [str(t) for t in list(r["cf_tags"])]
            interactive = "interactive" in tags
            n_interactive += interactive
            if interactive and not include_interactive:
                continue
            ins, outs = select_tests(r, max_tests)
            if not ins or not str(r["description"]).strip():
                continue
            tl = r["time_limit"]
            rows.append({
                "id": str(r["name"]),
                "split": split,
                "description": str(r["description"]),
                "inputs": ins, "outputs": outs,
                "n_tests": len(ins),
                "n_tests_total": sum(len(r[k]["input"]) for k in
                                     ("public_tests", "private_tests", "generated_tests")),
                "source": SOURCE_NAMES[int(r["source"])] if int(r["source"]) < len(SOURCE_NAMES) else str(r["source"]),
                "difficulty": (DIFFICULTY_NAMES[int(r["difficulty"])]
                               if int(r["difficulty"]) < len(DIFFICULTY_NAMES) else str(r["difficulty"])),
                "cf_rating": int(r["cf_rating"] or 0),
                "rating_bucket": _bucket_rating(r["cf_rating"]),
                "cf_tags": tags,
                "interactive": bool(interactive),
                "multi_answer": bool(MULTI_ANSWER_RE.search(str(r["description"]))),
                "time_limit_s": (None if tl is None or (hasattr(tl, "get") and tl.get("seconds") is None)
                                 else int(tl["seconds"])),
                "solutions_py3": [s for s, l in zip(list(r["solutions"]["solution"]),
                                                    list(r["solutions"]["language"]))
                                  if int(l) == LANG_PYTHON3],
            })
    rows.sort(key=lambda x: (x["split"], x["id"]))
    return subsample(rows, n, seed), n_raw, n_interactive


def subsample(rows, n, seed=12345):
    """Fixed-seed subset of `n` problems, stratified by split so the mix is kept.

    Split out of load_data so a caller that already holds the full row list
    (eval_api.load_codecontest, which needs every problem's test cases for
    --regrade) can take the same subset without re-reading the parquet.
    """
    if not n or n >= len(rows):
        return rows
    by_split = defaultdict(list)
    for r in rows:
        by_split[r["split"]].append(r)
    rng = random.Random(seed)
    picked = []
    for split, group in sorted(by_split.items()):
        k = max(1, round(n * len(group) / len(rows)))
        picked += rng.sample(group, min(k, len(group)))
    return sorted(picked, key=lambda x: (x["split"], x["id"]))[:n]


def _breakdown(records, key):
    agg = defaultdict(lambda: [0, 0])
    for r in records:
        a = agg[r.get(key, "?")]
        a[0] += bool(r["correct"])
        a[1] += 1
    return {str(k): {"correct": v[0], "n": v[1], "accuracy": v[0] / v[1]}
            for k, v in sorted(agg.items(), key=lambda kv: str(kv[0]))}


def _print_breakdown(title, bd):
    print(f"  by {title}:")
    for k, v in bd.items():
        print(f"    {k:<12} {v['correct']:>4}/{v['n']:<4} {v['accuracy']:.4f}")


def _replay_reference(r, python_bin, timeout):
    """Run one reference solution case by case, classifying the FIRST failure.

    grade() only returns 0/1, but for harness validation the reason matters:
    a timeout means --timeout / --max-tests is too tight, a mismatch on a
    "print any" problem is a checker artefact, and a mismatch on a
    single-answer problem is an invalid generated test case.
    """
    from grader import _run, _match_stdout
    code = r["solutions_py3"][0]
    d = tempfile.mkdtemp(prefix="cc_selftest_")
    try:
        for i, (inp, exp) in enumerate(zip(r["inputs"], r["outputs"])):
            ok, got, err = _run(code, inp, python_bin, timeout, d)
            if not ok:
                return False, ("timeout" if err == "timeout" else "runtime_error"), i
            if not _match_stdout(got, exp):
                return False, ("mismatch_multi_answer" if r["multi_answer"]
                               else "mismatch_single_answer"), i
        return True, "ok", len(r["inputs"])
    finally:
        shutil.rmtree(d, ignore_errors=True)


def selftest(rows, python_bin, timeout, workers):
    """Replay each problem's own reference PYTHON3 solution through the harness.

    Answers "can this harness award a point at all?". The recovered fraction is
    the practical ceiling for any model under the same --max-tests / --timeout.
    Last measured: 174/214 = 0.813 at --max-tests 20 --timeout 10. The misses
    are NOT grader bugs — they split into

      timeout                 the Python reference is too slow for a large
                              generated case (CF limits are 1-3s, for C++)
      runtime_error           mostly the fast-IO idiom described at the top of
                              this file, not a broken reference solution
      mismatch_multi_answer   the statement allows several valid outputs and the
                              reference printed a different one than the stored
                              expected output; exact matching cannot score these
      mismatch_single_answer  the generated test case itself is bad (mutated
                              input that the statement's constraints forbid)

    62 of the 276 problems ship no PYTHON3 solution at all (C++/Java only), so
    the selftest covers 214 of them. That does not affect model evaluation.
    """
    from concurrent.futures import ThreadPoolExecutor

    have = [r for r in rows if r["solutions_py3"]]
    print(f"[selftest] replaying {len(have)}/{len(rows)} reference PYTHON3 solutions "
          f"(timeout={timeout}s, {workers} threads) ...", flush=True)

    def one(r):
        ok, reason, case = _replay_reference(r, python_bin, timeout)
        return dict(r, correct=ok, reason=reason, failed_case=case)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        out = list(ex.map(one, have))

    n_ok = sum(r["correct"] for r in out)
    print(f"[selftest] recovered {n_ok}/{len(out)} = {n_ok / max(len(out), 1):.4f}")
    _print_breakdown("split", _breakdown(out, "split"))
    _print_breakdown("rating", _breakdown(out, "rating_bucket"))

    misses = [r for r in out if not r["correct"]]
    reasons = defaultdict(int)
    for r in misses:
        reasons[r["reason"]] += 1
    print(f"  {len(misses)} misses by reason:")
    for k, v in sorted(reasons.items(), key=lambda kv: -kv[1]):
        print(f"    {k:<24} {v:>4}")
    for r in misses[:15]:
        print(f"    {r['id'][:44]:<46} {r['reason']:<24} at case {r['failed_case']}/{r['n_tests']}")
    if len(misses) > 15:
        print(f"    ... and {len(misses) - 15} more")

    missing = [r["id"] for r in rows if not r["solutions_py3"]]
    if missing:
        print(f"[selftest] {len(missing)} problems ship no PYTHON3 solution "
              f"(C++/Java only): {', '.join(missing[:5])}{' ...' if len(missing) > 5 else ''}")
    return n_ok / max(len(out), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--data", default=DEFAULT_DATA,
                    help=f"CodeContests snapshot directory (default: {DEFAULT_DATA})")
    ap.add_argument("--split", default="valid,test",
                    help="Comma-separated: valid, test, or both (default: both = 276 problems)")
    ap.add_argument("--n", type=int, default=None,
                    help="Subset size, stratified by split, fixed seed (default: all)")
    ap.add_argument("--max-tests", type=int, default=20,
                    help="Test cases graded per problem, public+private first, "
                         "then a stride over the generated ones (0 = all, median 203)")
    ap.add_argument("--timeout", type=int, default=10,
                    help="Per-test-case wall clock seconds (default 10; CF limits are "
                         "1-3s for C++, Python needs the headroom)")
    ap.add_argument("--workers", type=int, default=32, help="Grading threads")
    ap.add_argument("--python-bin", default=sys.executable, help="Interpreter used in the sandbox")
    ap.add_argument("--include-interactive", action="store_true",
                    help="Keep the 6 interactive problems (they score ~0 by construction)")
    ap.add_argument("--gpu", default=None)
    ap.add_argument("--out", default="")
    ap.add_argument("--dump", default="",
                    help="Per-problem responses for inspection. Default: <out>_responses.json")
    ap.add_argument("--selftest", action="store_true",
                    help="Grade the dataset's own PYTHON3 solutions instead of a model (no GPU)")
    a = ap.parse_args()

    splits = [s.strip() for s in a.split.split(",") if s.strip()]
    bad = [s for s in splits if s not in SPLITS]
    if bad:
        ap.error(f"unknown split(s) {bad}; choose from {SPLITS}")

    rows, n_raw, n_inter = load_data(a.data, splits, a.max_tests,
                                     include_interactive=a.include_interactive, n=a.n)
    if not rows:
        ap.error(f"no problems loaded from {a.data}")
    n_multi = sum(r["multi_answer"] for r in rows)
    per_split = " ".join(f"{s}:{sum(r['split'] == s for r in rows)}" for s in splits)
    print(f"[codecontest] {len(rows)} problems from {n_raw} raw rows  [{per_split}]"
          f"  dropped_interactive={0 if a.include_interactive else n_inter}"
          f"  tests/problem={sum(r['n_tests'] for r in rows) / len(rows):.1f}"
          f"  multi_answer={n_multi} ({n_multi / len(rows):.0%})", flush=True)

    if a.selftest:
        return selftest(rows, a.python_bin, a.timeout, a.workers)

    if not a.model:
        ap.error("--model is required unless --selftest is given")

    from concurrent.futures import ThreadPoolExecutor
    from grader import grade, last_code_block

    print_code_gen_config("codecontest")
    llm, tok = load_vllm(a.model, gpu=a.gpu, max_model_len=CODE_MAX_MODEL_LEN)
    sp = code_sampling_params()

    prompts = [tok.apply_chat_template(
        [{"role": "system", "content": SYS},
         {"role": "user", "content": r["description"] + PROMPT_SUFFIX}],
        tokenize=False, add_generation_prompt=True, enable_thinking=CODE_ENABLE_THINKING
    ) for r in rows]

    print(f"[codecontest] generating {len(rows)} problems ...", flush=True)
    outs = llm.generate(prompts, sp)
    del llm

    texts = [o.outputs[0].text for o in outs]
    print(f"[codecontest] grading {sum(r['n_tests'] for r in rows)} test cases "
          f"({a.workers} threads, {a.timeout}s each) ...", flush=True)

    def _grade(args):
        text, r = args
        return grade(text, "stdin", {"inputs": r["inputs"], "outputs": r["outputs"]},
                     python_bin=a.python_bin, timeout=a.timeout)

    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        results = list(ex.map(_grade, zip(texts, rows)))

    records = [dict(r, correct=bool(ok)) for r, ok in zip(rows, results)]
    correct = sum(r["correct"] for r in records)
    acc = correct / len(records)

    # Read acc together with these: a high truncation rate means max_tokens is
    # starving the model, and multi_answer failures may be checker artefacts.
    n_trunc = sum(o.outputs[0].finish_reason == "length" for o in outs)
    n_nocode = sum(not last_code_block(t).strip() for t in texts)
    multi_fail = sum(1 for r in records if r["multi_answer"] and not r["correct"])

    by_split  = _breakdown(records, "split")
    by_rating = _breakdown(records, "rating_bucket")
    by_diff   = _breakdown(records, "difficulty")

    print(f"CodeContests  n={len(records)}  correct={correct}  acc={acc:.4f}  "
          f"truncated={n_trunc} ({n_trunc / len(records):.1%})  no_code={n_nocode}  "
          f"multi_answer_fails={multi_fail}/{n_multi}")
    _print_breakdown("split", by_split)
    _print_breakdown("rating", by_rating)
    _print_breakdown("difficulty", by_diff)

    payload = {"benchmark": "codecontest", "model": a.model,
               "splits": splits, "n": len(records), "correct": correct, "accuracy": acc,
               "n_truncated": n_trunc, "n_no_code": n_nocode,
               "n_multi_answer": n_multi, "n_multi_answer_failed": multi_fail,
               "n_dropped_interactive": 0 if a.include_interactive else n_inter,
               "max_tests": a.max_tests, "timeout": a.timeout,
               "gen_config": code_gen_config(),
               "by_split": by_split, "by_rating": by_rating, "by_difficulty": by_diff}
    if a.out:
        write_results(a.out, dict(payload, failures=[
            {"id": r["id"], "split": r["split"], "cf_rating": r["cf_rating"],
             "difficulty": r["difficulty"], "multi_answer": r["multi_answer"],
             "description": r["description"][:800]}
            for r in records if not r["correct"]]))

    dump_path = a.dump or (os.path.splitext(a.out)[0] + "_responses.json" if a.out else "")
    if dump_path:
        write_results(dump_path, dict(payload, responses=[{
            "id": r["id"], "split": r["split"], "cf_rating": r["cf_rating"],
            "difficulty": r["difficulty"], "n_tests": r["n_tests"],
            "n_tests_total": r["n_tests_total"], "multi_answer": r["multi_answer"],
            "passed": r["correct"],
            "finish_reason": o.outputs[0].finish_reason,   # "length" => hit max_tokens
            "output_tokens": len(o.outputs[0].token_ids),
            "description": r["description"], "response": t,
        } for r, t, o in zip(records, texts, outs)]))
        print(f"[codecontest] dumped {len(records)} responses ({n_trunc} truncated) → {dump_path}")
    return acc


if __name__ == "__main__":
    main()
