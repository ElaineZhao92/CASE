"""FinChain evaluation (mbzuai-nlp/finchain, arXiv 2506.02515).

Data: workdir/datasets/finchain/finchain_all.jsonl -- 2900 symbolic financial
      problems (12 domains / 58 topics / 5 templates x 10 seeds), produced by
      workdir/finchain/generate_all.py from the upstream template scripts.

WHY THIS FILE EXISTS INSTEAD OF chaineval/
------------------------------------------
Upstream ships `chaineval/evaluate_predictions.py`, which scores a prediction on
two legs: a final-answer match, and a step-alignment score from MiniLM sentence
embeddings + BERTScore + soft-DTW. We do not use it for round-over-round numbers:

  * its final-answer tolerance is 5% relative. On a $9M 5-year loan that accepts
    a monthly payment of $187,700 against a gold of $182,266.74 -- off by $5.4k a
    month -- as CORRECT. Useless as a training signal.
  * its number parser is `[\\d.]+`, which drops the minus sign. All 88 gold
    solutions whose answer is negative are read as positive, so sign errors on
    NPV / net-impact items score as correct.
  * it loads longformer + MiniLM onto a GPU at import time and runs an O(n*m)
    Python DP twice per item.

So this file grades the way the other standalone evals here do: the model reasons
step by step and boxes one final answer, and we compare deterministically. Step
scores are out of scope -- run upstream ChainEval if you need leaderboard-
comparable step F1.

THE GOLD ANSWER IS NOT A FIELD
------------------------------
FinChain items carry only `question` and a step-by-step `solution` string; the
answer is buried in that prose. `extract_gold()` recovers it, which is the part
of this file most likely to be wrong, so `--selftest` measures its coverage per
topic and prints what it pulled out. Three shapes have to be handled:

  1. A labelled tail: "Final Answer: ... $4633.50", "Final Rating: High Risk".
     Only 1.7% of golds have one.
  2. The common case: the last line that contains a number, taking the value
     after its last "=" -- "= $55,696.70 - $67425 = $-11,728.30" -> -11728.30.
     Scanning UPWARD from the bottom matters: ~10% of golds end on a filler
     sentence that states no value at all ("Thus, the final crypto price is the
     computed single value."), and the real answer sits one line above.
  3. Non-numeric answers: yes/no compliance judgements (aml, basel, security)
     and categorical ratings (kyc "High Risk"). These are graded as text.

Units are recorded alongside the value, because the gold prose carries them and
the model cannot know which convention we want: "5.19%" stores 5.19, and
"$18,305.10 million" stores 18305.10 with scale 1e6 -- a prediction of either
18305.10 or 18305100000 is accepted, since the question does not say which.

Known-ambiguous templates (~0.7% of items), documented rather than papered over:
  * basel template 4 asks "How did the capital adequacy ratio change?" but its
    reference solution never computes a delta -- it states the new ratio and says
    "decreased". Gold is the new ratio; a model that boxes the delta scores 0.
  * budgeting template 5 and personalinvest template 4 have multi-part answers
    (three allocations; a range). Gold keeps one component.
  * A handful of items disagree with themselves on the sign of a "gap" or a
    "change"; `n_sign_mismatch` counts those separately.

Grading: round both sides to the decimals the gold value itself carries (gold is
printed pre-rounded, and FinChain rounds intermediate steps too, so demanding
more precision than the gold shows fails correct answers), OR-ed with --rel-tol
(default 1e-3) to absorb that intermediate-rounding drift. `n_unit_mismatch`
counts predictions that would be right after a x100 / /100 rescale; they are
counted WRONG in accuracy and reported separately, to tell a percent-vs-fraction
bug apart from a reasoning failure.

Usage:
  python eval_finchain.py --selftest                       # no model: grader ceiling
  python eval_finchain.py --model /path/to/model --gpu 4,5
  python eval_finchain.py --model /path/to/model --gpu 4,5 --n 100 --out results/finchain.json
  python eval_finchain.py --model /path/to/model --level Advanced --domain crypto_finance
"""
import os, sys, re, json, argparse
from collections import defaultdict

os.environ.setdefault("TMPDIR", os.path.join(os.getcwd(), "tmp"))
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")
# This box mixes H100 NVL (0-3) with H100 PCIe (4-5). Under CUDA's default
# FASTEST_FIRST ordering --gpu 4,5 need not name the cards nvidia-smi calls
# 4 and 5, which would land an eval on top of a training job. Pin the order,
# as eval_local.py already does.
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import load_vllm, make_prompt, extract_boxed, write_results

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
DEFAULT_DATA = os.path.join(ROOT, "workdir", "datasets", "finchain", "finchain_all.jsonl")
LEVELS = ("Basic", "Intermediate", "Advanced")

# Generation config, env-overridable exactly like the other standalone evals.
# FinChain questions are short (a few hundred tokens), so the window is spent
# almost entirely on reasoning.
MAX_MODEL_LEN   = int(os.environ.get("EVAL_MAX_MODEL_LEN", 32768))
MAX_TOKENS      = int(os.environ.get("EVAL_MAX_TOKENS", 28672))
TEMPERATURE     = float(os.environ.get("EVAL_TEMPERATURE", 0.6))
TOP_P           = float(os.environ.get("EVAL_TOP_P", 0.95))
TOP_K           = int(os.environ.get("EVAL_TOP_K", 20))
ENABLE_THINKING = os.environ.get("EVAL_ENABLE_THINKING", "1").lower() not in ("0", "false", "no")

SYS = (
    "You are an expert financial analyst. Solve the problem step by step, showing "
    "each intermediate calculation, then put the final answer inside \\boxed{...} "
    "on the last line.\n"
    "The boxed answer must be bare: no currency symbol, no thousands separators, no "
    "percent sign, no units, no extra words. If the question asks for a percentage, "
    "box the percentage value itself (box 12.5 for 12.5%, not 0.125). If the answer "
    "is negative, keep the minus sign. If the question asks for a yes/no judgement or "
    "a category, box the short label instead, e.g. \\boxed{Yes} or \\boxed{High Risk}."
)

# --------------------------------------------------------------------------
# gold answer extraction
# --------------------------------------------------------------------------

# A number, optionally $-prefixed, with the sign possibly sitting between the $
# and the digits ("$-11,728.30" is how the npv template prints a negative NPV).
_NUM = r'(?:\$\s*)?[-+\u2212]?\s?\d[\d,]*(?:\.\d+)?'
_NUM_RE = re.compile(_NUM)
_SCALE_RE = re.compile(r'\b(thousand|million|billion|trillion)s?\b', re.I)
_SCALES = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12}

# Lines that announce the answer explicitly. Ordered: a labelled answer wins over
# the bare last-equation heuristic.
_LABEL_RE = re.compile(
    r'(?:final\s+answer|final\s+rating|final\s+result|final|answer|conclusion|'
    r'interpretation|therefore|thus|hence)\s*[:\-→]+\s*(.+)$', re.I)

# "Step 2:", "Step 3 (answer):", "**Step 1** -", ... -- stripped before any number
# is read off a line, so the step index is never mistaken for the answer.
_STEP_RE = re.compile(r'^\s*[*#\-\s]*step\s*[-\u2013]?\s*\d*\s*(?:\([^)]*\))?\s*[:.\-]?\s*', re.I)
# Reconciliation lines that restate a total already computed above (budgeting).
_CHECK_RE = re.compile(r'^\s*(?:check|verification|note|sanity\s+check)\s*[:\-]|'
                       r'\(\s*ok\s*\)|matches\s+total|up\s+to\s+rounding|'
                       r'(?:[\u2264\u2265<>]|>=|<=)[^=]*\u2192\s*(?:valid|compliant|non-?compliant|pass|fail|yes|no|true|false|(?:high|medium|low)\s+risk|ratio\s+has\s+(?:in|de)creased)|'
                       r'\bif\b[^=]*[\u2264\u2265<>]|[\u2264\u2265<>][^=]*\bif\b|'
                       r'^\s*[-\u2022*]\s.*[\u2264\u2265].*\b(?:risk|score|rating)\b', re.I)

# A verdict line opens with the judgement itself: "Yes, ..." / "\u2717 The bank fails ..."
_VERDICT_RE = re.compile(r'^\s*[\u2713\u2717*]*\s*(?:yes|no)\b', re.I)
_YES = re.compile(r'\b(yes|required|compliant|meets|does\s+meet|is\s+valid|valid|'
                  r'should\s+be\s+reported|must\s+be\s+reported|sufficient|'
                  r'can\s+legally|is\s+allowed|permitted)\b|\u2713', re.I)
# Checked BEFORE _YES, so a negated form wins over the positive word it contains.
_NO = re.compile(r'\bnot\b|\bno\b|non-?compliant|invalid|insufficient|'
                 r'\bfails?\b|\bfailed\b|exceeds\s+the\s+allowable|\u2717', re.I)


_WH_RE = re.compile(r'\b(how|what|which|why|when|where|who)\b', re.I)
_AUX_RE = re.compile(r'\b(should|can|could|is|are|was|were|does|do|did|will|would|'
                     r'must|may|has|have|shall)\b', re.I)


def _is_polar(question):
    """True when the question asks for a yes/no judgement.

    This decides whether a closing "Conclusion: ..." is the answer or just
    commentary. "Given the AML threshold is $10000, should this transaction be
    reported?" is polar -- the answer is yes. "How did the capital adequacy ratio
    change, and what contributed to the change?" is not: its conclusion sentence
    mentions "compliant", but the answer is the number derived above it.
    """
    sentences = [q for q in re.split(r'(?<=\?)\s+', question or "") if q.strip().endswith("?")]
    if not sentences:
        return False
    core = sentences[-1].rsplit(",", 1)[-1]      # drop a leading subordinate clause
    return not _WH_RE.search(core) and bool(_AUX_RE.search(core))


def _to_float(tok):
    """'$-11,728.30' -> -11728.30 ; '\u2212 5.19' -> -5.19 ; None if not a number."""
    if tok is None:
        return None
    s = str(tok).replace("\u2212", "-").replace("\u00a0", " ")
    s = s.replace("$", "").replace(",", "").replace(" ", "")
    try:
        return float(s)
    except (ValueError, OverflowError):
        return None


def _numbers_in(line):
    """Every number on the line, in order, as (float, match) pairs."""
    out = []
    for m in _NUM_RE.finditer(line):
        v = _to_float(m.group(0))
        if v is not None:
            out.append((v, m))
    return out


def _value_from_line(line):
    """The answer this line states, as (value, unit, scale), or (None, ...).

    Three things this has to get right, each learned from a template that breaks
    the naive "last number on the line" rule:

    * "Step 2:" / "Step 3 (answer):" prefixes are stripped first, or a filler
      tail like "Step 2: The computed value represents the annual reward in USD."
      yields 2 -- the step number -- as the answer (defi templates 1-3).
    * A step line is an equation, so the value is what follows the LAST "=",
      never the first number: "Inventory Turnover Days = 365 / 2.53 = 144.27"
      is 144.27, not 365.
    * The magnitude word must sit immediately after the number to count.
      "$279.5 billion / $550.9 billion = 0.51" is the ratio 0.51, not 0.51e9
      (capital_structure); "$87.78 million" really is 8.778e7 (deal_structure).
    """
    core = _STEP_RE.sub("", line).strip()
    if not core or _CHECK_RE.search(core):
        return None, "", 1.0
    cut = max(core.rfind(c) for c in "=\u2248\u2243\u225c")
    if cut >= 0:
        seg = core[cut + 1:]
        cands = _numbers_in(seg)
        pick = cands[0] if cands else None
    else:
        seg = core
        cands = _numbers_in(seg)
        pick = cands[-1] if cands else None
    if pick is None:
        return None, "", 1.0
    value, m = pick
    before, after = seg[max(0, m.start() - 2):m.start()], seg[m.end():m.end() + 14]
    unit = "%" if after.lstrip().startswith("%") else ("$" if "$" in m.group(0) + before else "")
    sm = _SCALE_RE.match(after.strip())
    return value, unit, (_SCALES[sm.group(1).lower()] if sm else 1.0)


def _text_answer(line):
    """Categorical / boolean answer on a labelled line, normalised. None if numeric."""
    m = _LABEL_RE.search(line)
    tail = (m.group(1) if m else line).strip().rstrip(".").strip()
    if not tail or _numbers_in(tail):
        return None
    low = tail.lower()
    if _NO.search(low):
        return "no"
    if _YES.search(low):
        return "yes"
    # A short label such as "High Risk" / "NGO / non-corporate entity".
    return re.sub(r'\s+', ' ', low) if len(tail) <= 40 else None


def _question_numbers(question):
    """Numbers the question hands the model. A candidate answer that merely
    restates one of these is an input, not a result -- see extract_gold."""
    return {round(v, 6) for v, _ in _numbers_in(question or "")}


def extract_gold(solution, question=""):
    """(value, unit, scale, kind, source_line) for one gold solution.

    kind is "number" or "text"; value is a float or a normalised string.
    Returns (None, ...) when nothing can be recovered.

    Scanning runs bottom-up, because ~10% of golds close on a sentence that
    states no value ("Thus, the final crypto price is the computed single
    value.") and the answer sits one line above. The subtle case is a closing
    sentence that carries a number which is not the answer:

        "Step 3: The final VaR represents the expected maximum loss at 95%
         confidence level."          -> 95 is an input, the answer is above
        "Step 2: Compare with Basel minimum of 3% -> Yes"
                                     -> 3 is an input, the ratio is above

    Both are caught by the same rule: a candidate whose value already appears in
    the QUESTION is a restated input, so keep scanning. The first such candidate
    is still kept as a fallback, so an answer that genuinely equals one of its
    own inputs is never lost outright.
    """
    lines = [ln.strip() for ln in (solution or "").splitlines() if ln.strip()]
    if not lines:
        return None, "", 1.0, "", ""
    qnums = _question_numbers(question)
    polar = _is_polar(question)

    # 1. an explicitly labelled answer line, searched from the bottom.
    #    This is what separates "Step 3: Conclusion: Yes, the bank meets the
    #    requirement" (the answer) from "Step 2: Compare with minimum -> Yes"
    #    (a per-criterion check on the way to a numeric answer).
    for ln in reversed(lines[-4:]):
        m = _LABEL_RE.search(ln)
        if not m:
            continue
        tail = m.group(1)
        # A verdict that opens with yes/no is categorical even when the
        # justification that follows quotes a numeric threshold.
        if _VERDICT_RE.match(tail) or (polar and _text_answer(ln)):
            txt = _text_answer(ln) if not _VERDICT_RE.match(tail) else None
            if txt in ("yes", "no") or txt is None:
                txt = "no" if _NO.search(tail) else "yes"
            return txt, "", 1.0, "text", ln
        val, unit, scale = _value_from_line(tail)
        if val is not None:
            return val, unit, scale, "number", ln
        txt = _text_answer(ln)
        # Cap on the SOURCE sentence, not on the normalised label: a narrative
        # conclusion collapses to "yes" merely because it contains "compliant".
        if txt and (polar or len(" ".join(tail.split())) <= 40):
            return txt, "", 1.0, "text", ln

    # 2. the last line that states a computed number
    fallback = None
    for ln in reversed(lines):
        val, unit, scale = _value_from_line(ln)
        if val is None:
            continue
        derived = any(c in ln for c in "=\u2248\u2243\u225c")
        if not derived and round(val, 6) in qnums:
            fallback = fallback or (val, unit, scale, "number", ln)
            continue
        return val, unit, scale, "number", ln
    if fallback:
        return fallback

    # 3. purely categorical solutions (kyc ratings, yes/no compliance calls)
    for ln in reversed(lines):
        txt = _text_answer(ln)
        if txt:
            return txt, "", 1.0, "text", ln
    return None, "", 1.0, "", lines[-1]


# --------------------------------------------------------------------------
# prediction parsing
# --------------------------------------------------------------------------


def parse_pred_number(text):
    """Best-effort float out of a boxed answer or a trailing sentence."""
    if text is None:
        return None
    s = str(text).replace("\u2212", "-").replace("\\%", "%").replace("\\$", "$")
    s = re.sub(r'\\(?:text|textbf|mathrm|mathbf|mbox|rm)\s*\{([^{}]*)\}', r'\1', s)
    s = s.replace("\\left", "").replace("\\right", "").replace("\\,", "").replace("\\;", "")
    m = re.fullmatch(r'\s*\\[dt]?frac\{([^{}]+)\}\{([^{}]+)\}\s*', s)
    if m:
        a, b = parse_pred_number(m.group(1)), parse_pred_number(m.group(2))
        if a is not None and b:
            return a / b
    m = re.fullmatch(r'\s*\(([^()]*\d[^()]*)\)\s*', s)      # accounting negative: (1,234)
    if m:
        v = parse_pred_number(m.group(1))
        return None if v is None else -v
    nums = _numbers_in(s)
    if not nums:
        return None
    # A bare \boxed{} holds one number; a fallback sentence ends on its answer.
    v, m = nums[0] if len(nums) == 1 else nums[-1]
    sm = _SCALE_RE.search(s[m.end():])
    if sm:
        v *= _SCALES[sm.group(1).lower()]
    return v


def parse_pred_text(text):
    if text is None:
        return None
    s = re.sub(r'\s+', ' ', str(text)).strip().rstrip(".").lower()
    if not s:
        return None
    if _NO.search(s):
        return "no"
    if _YES.search(s):
        return "yes"
    return s


def boxed_alternatives(text, gold_kind):
    """Every number the model boxed. Multi-part questions ("Calculate the total
    capital ratio and Tier 1 ratio") get a box like "8.51, 5.43"; grading only
    the last one marks a right answer wrong."""
    if gold_kind == "text":
        return []
    box = extract_boxed(text)
    if box is None:
        return []
    return [v for v, _ in _numbers_in(box)]


def extract_pred(text, gold_kind):
    """(parsed, raw) from a model response: prefer \\boxed{}, else the tail."""
    parse = parse_pred_text if gold_kind == "text" else parse_pred_number
    box = extract_boxed(text)
    if box is not None:
        v = parse(box)
        if v is not None:
            return v, box.strip()[:200]
    # No usable \boxed{}: fall back to the same bottom-up rules extract_gold()
    # uses on the reference prose, so a model that answers in FinChain's own
    # "Step 3: ... = $X" style is read exactly as the gold would be. The
    # question is not passed: for a model response the closing line IS the
    # answer, and must not be skipped for restating one of the inputs.
    val, _u, _s, kind, line = extract_gold(text, "")
    if val is not None and (kind == "text") == (gold_kind == "text"):
        return val, line[:200]
    if gold_kind == "text":
        lines = [ln.strip() for ln in (text or "").strip().splitlines() if ln.strip()]
        for ln in reversed(lines[-6:]):
            m = _LABEL_RE.search(ln)
            v = parse_pred_text(m.group(1) if m else ln)
            if v is not None:
                return v, ln[:200]
    return None, ""


# --------------------------------------------------------------------------
# grading
# --------------------------------------------------------------------------


def _decimals(x):
    """Decimals actually carried by a gold value: 5.19 -> 2, 144.0 -> 0."""
    s = repr(float(x))
    if "e" in s or "E" in s or "." not in s:
        return 0
    return len(s.split(".")[1].rstrip("0"))


def _close(pred, gold, rel_tol):
    """Gold is printed pre-rounded, so match at the gold's own precision first."""
    d = _decimals(gold)
    try:
        if abs(round(float(pred), d) - round(float(gold), d)) <= 1e-9 * max(1.0, abs(gold)):
            return True
    except (ValueError, OverflowError):
        return False
    return rel_tol > 0 and abs(float(pred) - float(gold)) <= rel_tol * max(1.0, abs(float(gold)))


def _text_equal(pred, gold):
    if pred is None:
        return False
    p, g = str(pred).strip().lower(), str(gold).strip().lower()
    if p == g:
        return True
    if g in ("yes", "no"):
        return p == g
    # "high risk" vs "the customer is high risk"
    return g in p or p in g


def grade(pred, ex, rel_tol=1e-3):
    if pred is None:
        return False
    if ex["gold_kind"] == "text":
        return _text_equal(pred, ex["gold"])
    if isinstance(pred, str):
        return False
    gold, scale = float(ex["gold"]), ex["gold_scale"]
    if _close(pred, gold, rel_tol):
        return True
    # "$18,305.10 million": the question never says which convention it wants.
    return scale != 1.0 and _close(pred, gold * scale, rel_tol)


def sign_mismatch(pred, ex, rel_tol=1e-3):
    """Right except for the sign. FinChain is not self-consistent about the sign
    of a 'gap' or a 'change', so this is reported rather than silently accepted."""
    if pred is None or ex["gold_kind"] == "text" or isinstance(pred, str):
        return False
    return pred != 0 and grade(-pred, ex, rel_tol)


def near_miss(pred, ex, rel_tol=1e-3):
    """Within 1% but outside --rel-tol: almost always FinChain's own intermediate
    rounding, not a reasoning error."""
    if pred is None or ex["gold_kind"] == "text" or isinstance(pred, str):
        return False
    return (not grade(pred, ex, rel_tol)) and grade(pred, ex, 1e-2)


def unit_mismatch(pred, ex, rel_tol=1e-3):
    """Right up to a percent-vs-fraction rescale. Counted WRONG, reported apart."""
    if pred is None or ex["gold_kind"] == "text" or isinstance(pred, str):
        return False
    return any(grade(pred * f, ex, rel_tol) for f in (100.0, 0.01))


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------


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
        grp = sorted(by[lv], key=lambda r: r["id"])
        k = (n - len(out)) if i == len(order) - 1 else round(n * len(grp) / total)
        k = max(0, min(int(k), len(grp)))
        out.extend(sorted(random.Random(12345).sample(grp, k), key=lambda r: r["id"]))
    return out[:n]


def load_data(path=None, levels=LEVELS, n=None, domain=None, topic=None, numeric_only=False):
    path = path or DEFAULT_DATA
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"FinChain data not found at: {path}\n"
            f"  generate it with: python {os.path.join(ROOT, 'workdir/finchain/generate_all.py')}")
    rows = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if levels and r["level"] not in levels:
                continue
            gold, unit, scale, kind, src = extract_gold(r["solution"], r["question"])
            r.update(gold=gold, gold_unit=unit, gold_scale=scale,
                     gold_kind=kind, gold_line=src)
            rows.append(r)
    if domain:
        want = {s.strip().lower() for s in domain.split(",") if s.strip()}
        rows = [r for r in rows if r["domain"].lower() in want]
    if topic:
        want = {s.strip().lower() for s in topic.split(",") if s.strip()}
        rows = [r for r in rows if r["topic"].lower() in want]
    if numeric_only:
        rows = [r for r in rows if r["gold_kind"] == "number"]
    rows.sort(key=lambda r: (LEVELS.index(r["level"]) if r["level"] in LEVELS else 9, r["id"]))
    return _subsample(rows, n)


# --------------------------------------------------------------------------


def selftest(data_path=None, n=None, verbose=0):
    """No model. Measures the GRADER CEILING: how often extract_gold() recovers an
    answer from the gold prose at all, broken down by topic.

    Unrecoverable items are not model failures -- they are FinChain solutions that
    never state their own answer. Treat a drop in coverage after touching
    extract_gold() as a regression in this file.
    """
    rows = load_data(data_path, LEVELS, n)
    ok = [r for r in rows if r["gold"] is not None]
    num = [r for r in ok if r["gold_kind"] == "number"]
    txt = [r for r in ok if r["gold_kind"] == "text"]
    print(f"[selftest] {len(rows)} problems")
    print(f"[selftest] gold answer recovered: {len(ok)}/{len(rows)} = {len(ok)/len(rows):.4f}"
          f"   (numeric {len(num)}, text {len(txt)})")

    per = defaultdict(lambda: [0, 0])
    for r in rows:
        a = per[f"{r['domain']}/{r['topic']}"]
        a[0] += r["gold"] is not None
        a[1] += 1
    bad = {k: v for k, v in per.items() if v[0] < v[1]}
    if bad:
        print(f"[selftest] topics with unrecoverable golds:")
        for k, v in sorted(bad.items(), key=lambda kv: kv[1][0] / kv[1][1]):
            print(f"    {k:<48} {v[0]:>3}/{v[1]:<3} {v[0]/v[1]:.3f}")
    else:
        print("[selftest] every topic fully recovered")

    per_txt = defaultdict(int)
    for r in txt:
        per_txt[f"{r['domain']}/{r['topic']}"] += 1
    if per_txt:
        print("[selftest] text-answer topics (graded as labels, not numbers):")
        for k, v in sorted(per_txt.items()):
            print(f"    {k:<48} {v:>3}")

    if verbose:
        print(f"[selftest] sample of what was extracted:")
        seen = set()
        for r in rows:
            key = f"{r['domain']}/{r['topic']}"
            if key in seen:
                continue
            seen.add(key)
            g = r["gold"]
            g = f"{g}" if not isinstance(g, float) else f"{g:,.4f}".rstrip("0").rstrip(".")
            print(f"    {r['topic']:<30} [{r['gold_kind']:<6}] {g:<22}"
                  f" unit={r['gold_unit'] or '-':<2} x{r['gold_scale']:<10g} "
                  f"<- {r['gold_line'][:70]}")
    return len(ok) / len(rows)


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
    ap.add_argument("--data", default=None, help=f"finchain_all.jsonl (default: {DEFAULT_DATA})")
    ap.add_argument("--n", type=int, default=None,
                    help="Subset size, stratified by level, fixed seed (default: all 2900)")
    ap.add_argument("--level", default=",".join(LEVELS),
                    help="Comma-separated subset of Basic,Intermediate,Advanced")
    ap.add_argument("--domain", default=None, help="Keep only these domains, comma-separated")
    ap.add_argument("--topic", default=None, help="Keep only these topics, comma-separated")
    ap.add_argument("--numeric-only", action="store_true",
                    help="Drop the yes/no and categorical items")
    ap.add_argument("--rel-tol", type=float, default=1e-3,
                    help="Relative tolerance OR-ed with the gold's own precision (default 1e-3)")
    ap.add_argument("--gpu", default=None, help="CUDA_VISIBLE_DEVICES, e.g. 4,5 (tp inferred)")
    ap.add_argument("--out", default="")
    ap.add_argument("--dump", default="",
                    help="Write per-problem responses. Default: <out>_responses.json when --out is set.")
    ap.add_argument("--selftest", action="store_true",
                    help="No model: report gold-answer extraction coverage per topic.")
    ap.add_argument("-v", "--verbose", action="count", default=0)
    a = ap.parse_args()

    if a.selftest:
        return selftest(a.data, a.n, a.verbose)
    if not a.model:
        ap.error("--model is required (or pass --selftest)")

    levels = tuple(s.strip() for s in a.level.split(",") if s.strip())
    data = load_data(a.data, levels, a.n, a.domain, a.topic, a.numeric_only)
    if not data:
        raise SystemExit("No problems left after filtering.")
    n_nogold = sum(1 for r in data if r["gold"] is None)
    counts = defaultdict(int)
    for ex in data:
        counts[ex["level"]] += 1
    print(f"[finchain] {len(data)} problems  "
          + "  ".join(f"{k}={counts[k]}" for k in LEVELS if counts[k])
          + f"  domains={len({r['domain'] for r in data})}"
          + f"  topics={len({r['topic'] for r in data})}", flush=True)
    if n_nogold:
        print(f"[finchain] WARNING {n_nogold} items have no recoverable gold answer; "
              f"they are graded as wrong. Run --selftest to see which.", flush=True)
    print(f"[finchain] gen config: max_model_len={MAX_MODEL_LEN} max_tokens={MAX_TOKENS} "
          f"temperature={TEMPERATURE} top_p={TOP_P} top_k={TOP_K} "
          f"enable_thinking={ENABLE_THINKING} rel_tol={a.rel_tol}", flush=True)

    from vllm import SamplingParams
    llm, tok = load_vllm(a.model, gpu=a.gpu, max_model_len=MAX_MODEL_LEN)
    sp = SamplingParams(temperature=TEMPERATURE, top_p=TOP_P, top_k=TOP_K, max_tokens=MAX_TOKENS)
    prompts = [make_prompt(tok, ex["question"].strip(), thinking=ENABLE_THINKING, system=SYS)
               for ex in data]

    print("[finchain] generating ...", flush=True)
    outs = llm.generate(prompts, sp)
    del llm

    print("[finchain] grading ...", flush=True)
    correct = n_units = n_signs = n_near = 0
    records, responses = [], []
    for ex, o in zip(data, outs):
        text = o.outputs[0].text
        pred, pred_raw = extract_pred(text, ex["gold_kind"])
        alts = boxed_alternatives(text, ex["gold_kind"])
        have = ex["gold"] is not None
        ok = have and any(grade(p, ex, a.rel_tol) for p in [pred] + alts)
        unit = (not ok) and have and unit_mismatch(pred, ex, a.rel_tol)
        sign = (not ok) and have and sign_mismatch(pred, ex, a.rel_tol)
        near = (not ok) and have and near_miss(pred, ex, a.rel_tol)
        correct += ok
        n_units += unit
        n_signs += sign
        n_near += near
        rec = {"id": ex["id"], "domain": ex["domain"], "topic": ex["topic"],
               "level": ex["level"], "template_id": ex["template_id"], "seed": ex["seed"],
               "gold": ex["gold"], "gold_kind": ex["gold_kind"], "gold_unit": ex["gold_unit"],
               "gold_scale": ex["gold_scale"], "gold_line": ex["gold_line"],
               "pred": pred if pred is not None else "", "pred_raw": pred_raw,
               "correct": bool(ok), "unit_mismatch": bool(unit),
               "sign_mismatch": bool(sign), "near_miss": bool(near)}
        records.append(rec)
        responses.append({**rec, "question": ex["question"], "solution": ex["solution"],
                          "finish_reason": o.outputs[0].finish_reason,
                          "output_tokens": len(o.outputs[0].token_ids), "response": text})

    acc = correct / len(data)
    n_trunc = sum(r["finish_reason"] == "length" for r in responses)
    n_noans = sum(1 for r in records if r["pred"] == "")
    by_level = _breakdown(records, "level")
    by_domain = _breakdown(records, "domain")
    by_topic = _breakdown(records, "topic")

    print(f"FinChain  n={len(data)}  correct={correct}  acc={acc:.4f}  "
          f"truncated={n_trunc} ({n_trunc/len(data):.1%})  no_answer={n_noans}  "
          f"unit_mismatch={n_units}  sign_mismatch={n_signs}  "
          f"near_miss={n_near}  no_gold={n_nogold}")
    for k in LEVELS:
        if k in by_level:
            v = by_level[k]
            print(f"    {k:<14} {v['correct']:>4}/{v['n']:<4} {v['accuracy']:.4f}")
    print("  by domain:")
    for k, v in by_domain.items():
        print(f"    {k:<38} {v['correct']:>4}/{v['n']:<4} {v['accuracy']:.4f}")
    if a.verbose:
        print("  by topic:")
        for k, v in sorted(by_topic.items(), key=lambda kv: kv[1]["accuracy"]):
            print(f"    {k:<38} {v['correct']:>4}/{v['n']:<4} {v['accuracy']:.4f}")

    gen_config = {"max_model_len": MAX_MODEL_LEN, "max_tokens": MAX_TOKENS,
                  "temperature": TEMPERATURE, "top_p": TOP_P, "top_k": TOP_K,
                  "enable_thinking": ENABLE_THINKING, "rel_tol": a.rel_tol}
    if a.out:
        write_results(a.out, {"benchmark": "finchain", "model": a.model, "n": len(data),
                              "correct": correct, "accuracy": acc, "n_truncated": n_trunc,
                              "n_no_answer": n_noans, "n_unit_mismatch": n_units,
                              "n_sign_mismatch": n_signs, "n_near_miss": n_near,
                              "n_no_gold": n_nogold, "gen_config": gen_config,
                              "by_level": by_level, "by_domain": by_domain,
                              "by_topic": by_topic, "records": records})
    dump_path = a.dump or (os.path.splitext(a.out)[0] + "_responses.json" if a.out else "")
    if dump_path:
        write_results(dump_path, {"benchmark": "finchain", "model": a.model, "n": len(data),
                                  "correct": correct, "accuracy": acc,
                                  "n_truncated": n_trunc, "responses": responses})
        print(f"[finchain] dumped {len(responses)} responses ({n_trunc} truncated) → {dump_path}")
    return acc


if __name__ == "__main__":
    main()
