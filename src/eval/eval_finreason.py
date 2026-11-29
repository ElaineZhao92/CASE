"""FinanceReasoning evaluation (BUPT-Reasoning-Lab/FinanceReasoning, ACL 2025).

Data: workdir/datasets/FinanceReasoning/FinanceReasoning/{easy,medium,hard}.json
      (2238 problems: 1000 easy / 1000 medium / 238 hard), downloaded from
      HuggingFace with `hf download BUPT-Reasoning-Lab/FinanceReasoning
      --repo-type dataset --local-dir workdir/datasets/FinanceReasoning`.
      Point --data elsewhere to use another copy (a directory of the three JSONs,
      or a single JSON file).

Every problem is `context` (a financial report excerpt, a table, or a scenario)
+ `question` + a single `ground_truth` value. The dataset pools five sources
(CodeFinQA, CodeTAT-QA, FinanceMath, FinCode, and newly written
FinanceReasoning items); `source` keeps the provenance and drives the
per-subset breakdown below.

Two prompting protocols, both native to this benchmark:
  --mode cot  (default) natural-language reasoning, final answer in \\boxed{...}
  --mode pot            program-of-thought: the model emits one self-contained
                        Python program, we execute it in a scrubbed subprocess
                        and read the printed / returned value. This mirrors the
                        dataset's own `python_solution` field.

Grading (no LLM judge — round-over-round numbers must be reproducible offline):
  * ground_truth is a bool for a handful of yes/no items -> True/False match.
  * otherwise numeric. Each question states its own precision ("Answer to three
    decimal places", "Answer to the nearest dollar", ...), and ground_truth is
    already stored rounded to it, so we round BOTH sides to that many decimals
    and compare. When the question states no precision we fall back to the
    decimals the gold value itself carries. We take min(question, gold)
    decimals: a gold of 37.1 under a "three decimal places" question carries no
    information past the first decimal, and demanding three would fail correct
    answers.
  * `n_unit_mismatch` is reported separately: predictions that would be correct
    after a x100 / /100 rescale (percent-vs-fraction confusion). They are
    counted as WRONG in `accuracy` — the diagnostic exists to tell a unit bug
    apart from a reasoning failure.

Usage:
  python eval_finreason.py --model /path/to/model [--n 500] [--out results/finreason.json]
  python eval_finreason.py --model /path/to/model --mode pot
  python eval_finreason.py --model /path/to/model --level hard
  python eval_finreason.py --model /path/to/model --source CodeFinQA
"""
import os, sys, re, json, argparse, tempfile, subprocess
from collections import defaultdict

os.environ.setdefault("TMPDIR", os.path.join(os.getcwd(), "tmp"))
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import load_vllm, make_prompt, extract_boxed, write_results

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
DEFAULT_DATA = os.path.join(ROOT, "workdir", "datasets", "FinanceReasoning", "FinanceReasoning")
LEVELS = ("easy", "medium", "hard")

# Generation config, env-overridable exactly like the other standalone evals
# (see utils.py). Contexts top out around 2.5k tokens, so 28672 output tokens
# still fit inside a 32768 window.
MAX_MODEL_LEN   = int(os.environ.get("EVAL_MAX_MODEL_LEN", 32768))
MAX_TOKENS      = int(os.environ.get("EVAL_MAX_TOKENS", 28672))
TEMPERATURE     = float(os.environ.get("EVAL_TEMPERATURE", 0.6))
TOP_P           = float(os.environ.get("EVAL_TOP_P", 0.95))
TOP_K           = int(os.environ.get("EVAL_TOP_K", 20))
ENABLE_THINKING = os.environ.get("EVAL_ENABLE_THINKING", "1").lower() not in ("0", "false", "no")

SYS_COT = (
    "You are an expert financial analyst. Answer the question using only the numbers "
    "given in the context. Think step by step, then put the final answer inside "
    "\\boxed{...} on the last line.\n"
    "The boxed answer must be a single plain number: no currency symbol, no thousands "
    "separators, no percent sign, no units, no extra words. Follow the rounding "
    "instruction in the question (e.g. 'Answer to three decimal places'); if the "
    "question gives none, keep full precision. If the question asks for a yes/no "
    "judgement, answer \\boxed{True} or \\boxed{False}."
)

SYS_POT = (
    "You are an expert financial analyst who answers with Python. Read the context and "
    "the question, then write ONE self-contained Python program inside a single "
    "```python ... ``` block that computes the answer and prints it with print().\n"
    "Hard-code into the program whatever numbers you need from the context; do not read "
    "from stdin and do not read any file. Print exactly one value and nothing else: a "
    "plain number with no currency symbol, thousands separator, percent sign or units, "
    "already rounded as the question instructs, or True / False for a yes/no question."
)

# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------


def render_context(ctx):
    """Context as the model sees it.

    Most items ship prose. The CodeTAT-QA items ship a JSON object that the
    reference solutions index as `df[column][row]`, i.e. `pd.DataFrame(obj)` --
    so we build exactly that frame and render it, and the model sees the table
    the gold program was written against. `[]` / `{}` / "" mean "no context".
    """
    s = (ctx or "").strip()
    if not s:
        return ""
    try:
        obj = json.loads(s)
    except (ValueError, TypeError):
        return s
    if not isinstance(obj, (dict, list)):
        return s
    if not obj:
        return ""
    if isinstance(obj, dict):
        try:
            import pandas as pd
            df = pd.DataFrame(obj)
            try:
                return df.to_markdown()
            except ImportError:      # no tabulate
                return df.to_string()
        except Exception:
            pass
    return json.dumps(obj, indent=2, ensure_ascii=False)


def build_user_prompt(ex):
    ctx = render_context(ex["context"])
    parts = [f"Context:\n{ctx}"] if ctx else []
    parts.append(f"Question: {ex['question'].strip()}")
    return "\n\n".join(parts)


def _subset(source):
    """'CodeTAT-QA-test-8' -> 'CodeTAT-QA' (the sub-corpus the item came from)."""
    return str(source).rsplit("-", 2)[0] if source else "?"


def _subsample(rows, n):
    """Deterministic sample, stratified by level so a small --n still spans all three."""
    if not n or n >= len(rows):
        return rows
    import random
    by = defaultdict(list)
    for r in rows:
        by[r["level"]].append(r)
    order = [lv for lv in LEVELS if lv in by] + [lv for lv in by if lv not in LEVELS]
    total, out = len(rows), []
    for i, lv in enumerate(order):
        grp = sorted(by[lv], key=lambda r: r["question_id"])
        k = (n - len(out)) if i == len(order) - 1 else round(n * len(grp) / total)
        k = max(0, min(int(k), len(grp)))
        picked = random.Random(12345).sample(grp, k)
        out.extend(sorted(picked, key=lambda r: r["question_id"]))
    return out[:n]


def load_data(path=None, levels=LEVELS, n=None, source=None):
    path = path or DEFAULT_DATA
    if os.path.isdir(path):
        files = []
        for lv in levels:
            f = os.path.join(path, f"{lv}.json")
            if not os.path.exists(f):
                raise FileNotFoundError(f"missing split file: {f}")
            files.append(f)
    elif os.path.exists(path):
        files = [path]
    else:
        raise FileNotFoundError(
            f"FinanceReasoning data not found at: {path}\n"
            f"  hf download BUPT-Reasoning-Lab/FinanceReasoning --repo-type dataset "
            f"--local-dir {os.path.join(ROOT, 'workdir/datasets/FinanceReasoning')}")

    rows = []
    for f in files:
        with open(f) as fh:
            for r in json.load(fh):
                lv = str(r.get("level") or os.path.basename(f).split(".")[0])
                if levels and lv not in levels:
                    continue
                rows.append({"question_id": r["question_id"], "level": lv,
                             "source": r.get("source", ""), "subset": _subset(r.get("source")),
                             "question": r["question"], "context": r.get("context", ""),
                             "ground_truth": r["ground_truth"],
                             "difficulty": r.get("difficulty"),
                             "python_solution": r.get("python_solution", "")})
    if source:
        want = [s.strip().lower() for s in source.split(",") if s.strip()]
        rows = [r for r in rows if r["subset"].lower() in want]
    rows.sort(key=lambda r: (LEVELS.index(r["level"]) if r["level"] in LEVELS else 9,
                             r["question_id"]))
    return _subsample(rows, n)


# --------------------------------------------------------------------------
# answer parsing
# --------------------------------------------------------------------------

_NUM_RE = re.compile(r'[-+]?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?')
_UNIT_WORDS = re.compile(
    r'\b(millions?|billions?|thousands?|percent(?:age)?|dollars?|usd|eur|gbp|cents?|'
    r'per\s+share|shares?|units?|years?|months?|days?|approximately|about|around)\b', re.I)
_SCI_RE = re.compile(r'([-+]?[\d.,]+)\s*(?:\\times|\\cdot|\*|x)\s*10\s*[\^]?\s*\{?([-+]?\d+)\}?')


def _clean(s):
    s = str(s)
    s = s.replace("\u2212", "-").replace("\u00a0", " ")
    s = s.replace("\\left", "").replace("\\right", "")
    # \text{...} / \mathrm{...} wrappers carry units, not value
    for _ in range(3):
        s = re.sub(r'\\(?:text|textbf|mathrm|mathbf|mbox|rm)\s*\{([^{}]*)\}', r'\1', s)
    s = s.replace("\\$", "").replace("$", "")
    s = s.replace("\\%", "").replace("%", "")
    s = s.replace("\\,", "").replace("\\;", "").replace("\\!", "").replace("\\ ", " ")
    s = s.replace("~", " ").replace("\u00d7", "*")
    s = _UNIT_WORDS.sub(" ", s)
    return s.strip()


def parse_number(text, last=False):
    """Best-effort float out of a boxed answer, a printed line, or a sentence."""
    if text is None:
        return None
    s = _clean(text)
    if not s:
        return None
    t = s.replace(" ", "")

    m = re.fullmatch(r'\\[dt]?frac\{([^{}]+)\}\{([^{}]+)\}', t)
    if m:
        a, b = parse_number(m.group(1)), parse_number(m.group(2))
        if a is not None and b:
            return a / b
    m = re.fullmatch(r'\(([^()]+)\)', t)          # accounting negative: (1,234)
    if m:
        v = parse_number(m.group(1))
        return None if v is None else -v
    m = re.fullmatch(r'([-+]?[\d.,]+)/([-+]?[\d.,]+)', t)
    if m:
        a, b = parse_number(m.group(1)), parse_number(m.group(2))
        if a is not None and b:
            return a / b
    m = _SCI_RE.search(t)                          # 1.5 x 10^6
    if m:
        a = parse_number(m.group(1))
        if a is not None:
            return a * (10.0 ** int(m.group(2)))

    nums = _NUM_RE.findall(s)
    if not nums:
        return None
    try:
        return float(nums[-1 if last else 0].replace(",", ""))
    except (ValueError, OverflowError):
        return None


_TRUE = {"true", "yes", "y", "1", "valid", "correct", "holds", "hold"}
_FALSE = {"false", "no", "n", "0", "invalid", "incorrect"}


def parse_bool(text):
    if text is None:
        return None
    s = _clean(text).strip().strip('.').strip('"').strip("'").lower()
    if s in _TRUE:
        return True
    if s in _FALSE:
        return False
    m = re.search(r'\b(true|false|yes|no)\b', s)
    if m:
        return m.group(1) in ("true", "yes")
    return None


_ROUND_RULES = [
    (re.compile(r'nearest\s+cents?', re.I), 2),
    (re.compile(r'(?:nearest|closest)\s+(?:integer|whole\s+number|dollar|percent|unit)', re.I), 0),
    (re.compile(r'(?:a\s+)?single\s+decimal\s+place', re.I), 1),
    (re.compile(r'\b(one|two|three|four|five|six)\s+decimal\s+places?', re.I), None),
    (re.compile(r'\b(\d+)\s+decimal\s+places?', re.I), None),
]
_WORD_NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}


def required_decimals(question):
    """Decimals the question itself demands, or None if it demands nothing."""
    for rx, fixed in _ROUND_RULES:
        m = rx.search(question or "")
        if not m:
            continue
        if fixed is not None:
            return fixed
        tok = m.group(1).lower()
        return _WORD_NUM.get(tok, int(tok) if tok.isdigit() else 0)
    return None


def _decimals(x):
    """Decimals actually carried by a gold value: 37.1 -> 1, 1152.0 -> 0."""
    s = repr(float(x))
    if "e" in s or "E" in s or "." not in s:
        return 0
    return len(s.split(".")[1].rstrip("0"))


def grade(pred, gold, question, rel_tol=1e-6):
    """1.0 / 0.0 for one prediction. `pred` is a float or a bool already parsed."""
    if pred is None:
        return False
    if isinstance(gold, bool):
        return bool(pred) is gold if isinstance(pred, bool) else False
    if isinstance(pred, bool):
        return False
    d_q, d_g = required_decimals(question), _decimals(gold)
    d = d_g if d_q is None else min(d_q, d_g)
    try:
        a, b = round(float(pred), d), round(float(gold), d)
    except (ValueError, OverflowError):
        return False
    if abs(a - b) <= 1e-9 * max(1.0, abs(b)):
        return True
    return rel_tol > 0 and abs(float(pred) - float(gold)) <= rel_tol * max(1.0, abs(float(gold)))


def unit_mismatch(pred, gold, question, rel_tol=1e-6):
    """True when the prediction is right up to a percent-vs-fraction rescale."""
    if pred is None or isinstance(gold, bool) or isinstance(pred, bool):
        return False
    return any(grade(pred * f, gold, question, rel_tol) for f in (100.0, 0.01))


# --------------------------------------------------------------------------
# response -> answer
# --------------------------------------------------------------------------


def extract_cot(text, gold_is_bool):
    parse = parse_bool if gold_is_bool else parse_number
    box = extract_boxed(text)
    if box is not None:
        v = parse(box)
        if v is not None:
            return v, box.strip()[:200]
    # No usable \boxed{}: fall back to the tail of the response.
    lines = [ln.strip() for ln in (text or "").strip().splitlines() if ln.strip()]
    for ln in reversed(lines[-5:]):
        v = parse_bool(ln) if gold_is_bool else parse_number(ln, last=True)
        if v is not None:
            return v, ln[:200]
    return None, ""


def last_code_block(text):
    """Last ```python block, preferring the one inside the last <answer> tag."""
    ans = re.findall(r"<answer>(.*?)</answer>", text or "", re.DOTALL)
    scope = ans[-1] if ans else (text or "")
    blocks = re.findall(r"```(?:python|py)?\s*(.*?)```", scope, re.DOTALL | re.IGNORECASE)
    if not blocks:
        blocks = re.findall(r"```(?:python|py)?\s*(.*?)```", text or "", re.DOTALL | re.IGNORECASE)
    return blocks[-1].strip() if blocks else ""


# Runs the candidate program with stdout captured, then reports back on OUR
# stdout as one JSON line: the program's own output, plus the values it left
# behind. Answers reach us through four different channels, so we collect all
# of them and let extract_pot pick:
#   stdout            -- what SYS_POT asks the model for
#   solution()        -- the `def solution(): return ...` shape
#   answer/ans/...    -- the `answer = ...` shape
#   last statement    -- a bare trailing expression, or a trailing assignment to
#                        any name at all (`a = min(table_row)`)
# The last two exist because the dataset's own python_solution field uses every
# one of these shapes, and models imitate whatever they were shown.
_RUNNER = r'''
import sys, io, json, ast
buf, real = io.StringIO(), sys.stdout
sys.stdout = buf
g, err, val, last = {"__name__": "__main__"}, "", None, None
try:
    with open("cand.py") as f:
        src = f.read()
    try:
        tree = ast.parse(src)
    except SyntaxError:
        tree = None
    tail = tree.body[-1] if (tree is not None and tree.body) else None
    if isinstance(tail, ast.Expr):
        exec(compile(ast.Module(body=tree.body[:-1], type_ignores=[]), "cand.py", "exec"), g)
        last = eval(compile(ast.Expression(tail.value), "cand.py", "eval"), g)
    else:
        exec(compile(src, "cand.py", "exec"), g)
        if isinstance(tail, ast.Assign) and isinstance(tail.targets[0], ast.Name):
            last = g.get(tail.targets[0].id)
except BaseException as e:
    err = "%s: %s" % (type(e).__name__, e)
if not err:
    fn = g.get("solution")
    if callable(fn):
        try:
            val = fn()
        except BaseException as e:
            err = "%s: %s" % (type(e).__name__, e)
    if val is None:
        for k in ("answer", "ans", "result", "final_answer", "output"):
            v = g.get(k)
            if v is not None and not callable(v):
                val = v
                break
sys.stdout = real
print(json.dumps({"stdout": buf.getvalue()[-4000:], "error": err,
                  "value": None if val is None else str(val),
                  "last": None if last is None else str(last)}))
'''


def _exec_env():
    return {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": "/tmp",
            "LANG": "C.UTF-8", "PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": "",
            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "MPLBACKEND": "Agg",
            "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}


def run_program(code, python_bin, timeout=15):
    if not code.strip():
        return {"stdout": "", "value": None, "error": "no_code"}
    tmp = os.environ.get("TMPDIR") or None
    if tmp:
        os.makedirs(tmp, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tmp) as d:
        with open(os.path.join(d, "cand.py"), "w") as f:
            f.write(code)
        with open(os.path.join(d, "runner.py"), "w") as f:
            f.write(_RUNNER)
        try:
            # input="" (never None): with None the child inherits our stdin, so a
            # stray input() call blocks on the tty for the whole timeout.
            p = subprocess.run([python_bin, "runner.py"], cwd=d, env=_exec_env(),
                               capture_output=True, text=True, timeout=timeout,
                               input="", start_new_session=True)
        except subprocess.TimeoutExpired:
            return {"stdout": "", "value": None, "error": "timeout"}
        except Exception as e:                                   # noqa: BLE001
            return {"stdout": "", "value": None, "error": str(e)}
    for ln in reversed((p.stdout or "").strip().splitlines()):
        try:
            return json.loads(ln)
        except ValueError:
            continue
    return {"stdout": (p.stdout or "")[-2000:], "value": None,
            "error": (p.stderr or "")[-500:] or "no_output"}


def extract_pot(res, gold_is_bool):
    """Pick the answer out of an executed program.

    stdout first -- that is the channel SYS_POT instructs the model to use, and a
    printed value is an explicit choice, whereas every other channel is a guess
    about which leftover variable was meant to be the answer.
    """
    parse = parse_bool if gold_is_bool else parse_number
    for ln in reversed([l.strip() for l in (res.get("stdout") or "").splitlines() if l.strip()]):
        v = parse_bool(ln) if gold_is_bool else parse_number(ln, last=True)
        if v is not None:
            return v, ln[:200]
    for key in ("value", "last"):
        if res.get(key) is not None:
            v = parse(res[key])
            if v is not None:
                return v, str(res[key])[:200]
    return None, ""


# --------------------------------------------------------------------------


def selftest(data_path=None, n=None, python_bin=sys.executable, timeout=20):
    """Replay the dataset's own python_solution through the --mode pot pipeline.

    This measures the GRADER CEILING, not a model: how often our executor +
    answer extractor + numeric rule turn a gold program back into its own
    ground_truth. Last measured 2215/2238 = 98.97%. The 23 misses are
    dataset-internal inconsistencies, not grader bugs — a shipped solution that
    computes something other than its own gold (test-538 reads the call premium
    as 105.34-98.56=6.78 while the gold is 53.4), a sign convention flipped
    between question and gold (test-877, test-1287), or a solution that indexes
    a column its own context does not contain (test-265). Treat a drop below
    ~98.9% as a regression in this file.

    Run it after touching parse_number / grade / _RUNNER:
        python src/eval/eval_finreason.py --selftest
    """
    from concurrent.futures import ThreadPoolExecutor
    rows = load_data(data_path, LEVELS, n)
    print(f"[selftest] replaying {len(rows)} reference solutions ...", flush=True)

    def one(ex):
        code = ex["python_solution"]
        if not code.strip():
            return False, ex, None, "no_solution"
        # CodeTAT-QA solutions index a `df` built from the JSON context; the
        # model never sees that variable, but the reference programs need it.
        if re.search(r'\bdf\s*[\[.]', code):
            code = ("import json, pandas as pd\ndf = pd.DataFrame(json.loads(%r))\n"
                    % (ex["context"] or "").strip()) + code
        res = run_program(code, python_bin, timeout)
        gold = ex["ground_truth"]
        pred, _ = extract_pot(res, isinstance(gold, bool))
        return grade(pred, gold, ex["question"]), ex, pred, res.get("error", "")

    with ThreadPoolExecutor(max_workers=16) as ex_:
        out = list(ex_.map(one, rows))

    by = defaultdict(lambda: [0, 0])
    misses = []
    for ok, ex, pred, err in out:
        b = by[ex["subset"]]
        b[0] += bool(ok)
        b[1] += 1
        if not ok:
            misses.append((ex, pred, err))
    n_ok = sum(bool(o[0]) for o in out)
    print(f"[selftest] recovered {n_ok}/{len(out)} = {n_ok / len(out):.4f}")
    for k, v in sorted(by.items()):
        print(f"    {k:<22} {v[0]:>4}/{v[1]:<4} {v[0] / v[1]:.4f}")
    print(f"[selftest] {len(misses)} misses "
          f"({sum(1 for m in misses if m[2])} exec errors, "
          f"{sum(1 for m in misses if not m[2] and m[1] is None)} unparseable, "
          f"{sum(1 for m in misses if not m[2] and m[1] is not None)} value mismatches)")
    for ex, pred, err in misses[:15]:
        print(f"    {ex['question_id']:<10} {ex['subset']:<18} gold={ex['ground_truth']!s:<14} "
              f"pred={pred!s:<20} {err[:40]}")
    if len(misses) > 15:
        print(f"    ... and {len(misses) - 15} more")
    return n_ok / len(out)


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
    ap.add_argument("--model", default=None)
    ap.add_argument("--data", default=None,
                    help=f"Directory of easy/medium/hard.json, or one JSON file "
                         f"(default: {DEFAULT_DATA})")
    ap.add_argument("--mode", default="cot", choices=("cot", "pot"),
                    help="cot: reason then \\boxed{}. pot: emit a Python program, execute it.")
    ap.add_argument("--n", type=int, default=None,
                    help="Subset size, stratified by level, fixed seed (default: all 2238)")
    ap.add_argument("--level", default=",".join(LEVELS),
                    help="Comma-separated subset of easy,medium,hard")
    ap.add_argument("--source", default=None,
                    help="Keep only these sub-corpora, e.g. CodeFinQA,CodeTAT-QA")
    ap.add_argument("--rel-tol", type=float, default=1e-6,
                    help="Relative tolerance OR-ed with the rounding rule (default: float noise only)")
    ap.add_argument("--python-bin", default=sys.executable,
                    help="Interpreter that executes generated programs in --mode pot")
    ap.add_argument("--timeout", type=int, default=15, help="Per-program timeout in --mode pot")
    ap.add_argument("--gpu", default=None)
    ap.add_argument("--out", default="")
    ap.add_argument("--dump", default="",
                    help="Write per-problem responses. Default: <out>_responses.json when --out is set.")
    ap.add_argument("--selftest", action="store_true",
                    help="No model: replay the dataset's own python_solution to check the grader.")
    a = ap.parse_args()

    if a.selftest:
        return selftest(a.data, a.n, a.python_bin, max(a.timeout, 20))
    if not a.model:
        ap.error("--model is required (or pass --selftest)")

    levels = tuple(s.strip() for s in a.level.split(",") if s.strip())
    data = load_data(a.data, levels, a.n, a.source)
    if not data:
        raise SystemExit("No problems left after filtering.")
    counts = defaultdict(int)
    for ex in data:
        counts[ex["level"]] += 1
    print(f"[finreason] {len(data)} problems  "
          + "  ".join(f"{k}={counts[k]}" for k in LEVELS if counts[k])
          + f"  mode={a.mode}", flush=True)
    print(f"[finreason] gen config: max_model_len={MAX_MODEL_LEN} max_tokens={MAX_TOKENS} "
          f"temperature={TEMPERATURE} top_p={TOP_P} top_k={TOP_K} "
          f"enable_thinking={ENABLE_THINKING}", flush=True)

    from vllm import SamplingParams
    llm, tok = load_vllm(a.model, max_model_len=MAX_MODEL_LEN)
    sp = SamplingParams(temperature=TEMPERATURE, top_p=TOP_P, top_k=TOP_K, max_tokens=MAX_TOKENS)

    system = SYS_COT if a.mode == "cot" else SYS_POT
    prompts = [make_prompt(tok, build_user_prompt(ex), thinking=ENABLE_THINKING, system=system)
               for ex in data]

    print("[finreason] generating ...", flush=True)
    outs = llm.generate(prompts, sp)
    del llm

    print("[finreason] grading ...", flush=True)
    texts = [o.outputs[0].text for o in outs]

    if a.mode == "pot":
        from concurrent.futures import ThreadPoolExecutor
        codes = [last_code_block(t) for t in texts]
        with ThreadPoolExecutor(max_workers=16) as ex_:
            runs = list(ex_.map(lambda c: run_program(c, a.python_bin, a.timeout), codes))
    else:
        codes, runs = [""] * len(texts), [None] * len(texts)

    correct = n_units = 0
    records, responses = [], []
    for ex, o, text, code, run in zip(data, outs, texts, codes, runs):
        gold = ex["ground_truth"]
        gold_is_bool = isinstance(gold, bool)
        if a.mode == "pot":
            pred, pred_raw = extract_pot(run, gold_is_bool)
        else:
            pred, pred_raw = extract_cot(text, gold_is_bool)
        ok = grade(pred, gold, ex["question"], a.rel_tol)
        unit = (not ok) and unit_mismatch(pred, gold, ex["question"], a.rel_tol)
        correct += ok
        n_units += unit
        rec = {"question_id": ex["question_id"], "level": ex["level"], "subset": ex["subset"],
               "source": ex["source"], "ground_truth": gold,
               "pred": pred if pred is not None else "", "pred_raw": pred_raw,
               "correct": bool(ok), "unit_mismatch": bool(unit)}
        if a.mode == "pot":
            rec["exec_error"] = run.get("error", "")
        records.append(rec)
        responses.append({**rec, "question": ex["question"],
                          "context": ex["context"][:2000],
                          "finish_reason": o.outputs[0].finish_reason,
                          "output_tokens": len(o.outputs[0].token_ids),
                          "code": code, "response": text})

    acc = correct / len(data)
    # A high truncation or no-answer rate means max_tokens starved the model (or
    # the program crashed), not that it cannot do the finance. Read acc with them.
    n_trunc = sum(r["finish_reason"] == "length" for r in responses)
    n_noans = sum(1 for r in records if r["pred"] == "")
    n_exec_err = sum(1 for r in records if r.get("exec_error")) if a.mode == "pot" else 0
    by_level = _breakdown(records, "level")
    by_subset = _breakdown(records, "subset")

    print(f"FinanceReasoning[{a.mode}]  n={len(data)}  correct={correct}  acc={acc:.4f}  "
          f"truncated={n_trunc} ({n_trunc / len(data):.1%})  no_answer={n_noans}  "
          f"unit_mismatch={n_units}" + (f"  exec_error={n_exec_err}" if a.mode == "pot" else ""))
    for k in LEVELS:
        if k in by_level:
            v = by_level[k]
            print(f"    {k:<10} {v['correct']:>4}/{v['n']:<4} {v['accuracy']:.4f}")
    for k, v in by_subset.items():
        print(f"    {k:<22} {v['correct']:>4}/{v['n']:<4} {v['accuracy']:.4f}")

    gen_config = {"max_model_len": MAX_MODEL_LEN, "max_tokens": MAX_TOKENS,
                  "temperature": TEMPERATURE, "top_p": TOP_P, "top_k": TOP_K,
                  "enable_thinking": ENABLE_THINKING, "mode": a.mode, "rel_tol": a.rel_tol}
    if a.out:
        write_results(a.out, {"benchmark": f"finreason_{a.mode}", "model": a.model,
                              "n": len(data), "correct": correct, "accuracy": acc,
                              "n_truncated": n_trunc, "n_no_answer": n_noans,
                              "n_unit_mismatch": n_units, "n_exec_error": n_exec_err,
                              "gen_config": gen_config, "by_level": by_level,
                              "by_subset": by_subset, "records": records})

    dump_path = a.dump or (os.path.splitext(a.out)[0] + "_responses.json" if a.out else "")
    if dump_path:
        write_results(dump_path, {"benchmark": f"finreason_{a.mode}", "model": a.model,
                                  "n": len(data), "correct": correct, "accuracy": acc,
                                  "n_truncated": n_trunc, "responses": responses})
        print(f"[finreason] dumped {len(responses)} responses ({n_trunc} truncated) → {dump_path}")
    return acc


if __name__ == "__main__":
    main()
