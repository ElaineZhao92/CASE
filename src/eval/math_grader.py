"""Answer extraction + equivalence checking for LaTeX math benchmarks (MATH-500).

Why this module exists
----------------------
GSM8K answers are integers, so `num_equal` is enough. AIME answers are integers
0-999. MATH-500 answers are arbitrary LaTeX: 189 of the 500 gold answers are not
plain integers. They include

    \\frac{14}{3}   3\\sqrt{13}   -\\frac{\\pi}{6}   6-5i   90^\\circ   1.25
    (6,31,-1)      (3,4]        1 \\pm \\sqrt{19}   \\{1,2\\}          52_8
    \\text{Evelyn}  \\cot x       2k+2               (a+5)(b+2)
    \\begin{pmatrix} -1/3 \\\\ 2/3 \\\\ 5/3 \\end{pmatrix}

A plain string comparison scores a correct `\\dfrac{14}{3}` or `\\frac{14} {3}`
as wrong, so the grader has to normalise first and then fall back to structural
and mathematical equivalence. The pipeline, in order (first hit wins):

  1. normalise both sides (LaTeX cosmetics, units, `x=` prefixes, ...)
  2. exact string match (also case-insensitively, for `\\text{...}` answers)
  3. numeric match       — floats, fractions, percentages
  4. structural match    — tuples / intervals / sets / comma lists / matrices,
                           compared element-wise with this same routine
  5. symbolic match      — parse both to sympy and compare by evaluating the
                           difference at fixed rational sample points

Every step is conservative: anything that fails to parse falls through to the
next rule rather than being accepted, so a "correct" verdict always has a
concrete reason behind it.

Deliberate non-goals
--------------------
* No `sympy.simplify` on arbitrary user text — it can hang for seconds on
  adversarial input, and this grader runs 500x inside a thread pool. Sample-point
  evaluation gives the same verdict for the expression shapes MATH-500 contains.
* No cross-unit conversion (`50\\%` is not accepted for `\\frac{1}{2}`) and no
  base conversion (`52_8` is not accepted for `42`) — MATH gold answers are
  stated in the form the problem asks for, and accepting the other form would
  score answers that ignore the question's units as correct.

Self-test:
  python src/eval/math_grader.py --selftest
"""
import re
from fractions import Fraction

# ---------------------------------------------------------------------------
# 1. Answer extraction
# ---------------------------------------------------------------------------

# Qwen-style thinking traces contain many boxed *drafts*; only the text after
# </think> is the model's committed answer. Mirrors eval_lcb.extract_final_answer.
def strip_reasoning(text):
    if not text:
        return ""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[-1]
    if "<answer>" in text and "</answer>" in text:
        text = text.split("<answer>", 1)[1].split("</answer>", 1)[0]
    return text.strip()


def last_boxed(text):
    """Content of the last \\boxed{...} / \\fbox{...}, brace-nesting aware."""
    found = []
    for m in re.finditer(r'\\(?:boxed|fbox)\s*\{', text):
        depth, i = 1, m.end()
        while i < len(text) and depth:
            if text[i] == '{':
                depth += 1
            elif text[i] == '}':
                depth -= 1
            i += 1
        if depth == 0:
            found.append(text[m.end():i - 1].strip())
    if found:
        return found[-1]
    # `\boxed 5` — the brace-less form some models emit
    m = list(re.finditer(r'\\boxed\s+([^\s$\\]+)', text))
    return m[-1].group(1) if m else None


# The MATH-500 prompt asks for "Therefore, the final answer is: $\boxed{X}$.
# I hope it is correct" — but models drop the \boxed roughly as often as not,
# so the sentence itself is a second extraction route.
_FINAL_PATTERNS = [
    r'final answer is:?\s*(.+?)(?:\.\s*i hope|\s*$)',
    r'answer is:?\s*(.+?)(?:\.\s*i hope|\s*$)',
    r'^answer:\s*(.+?)\s*$',
]


def extract_answer(text):
    """Best-effort final answer, or None if the response commits to nothing."""
    text = strip_reasoning(text)
    if not text:
        return None

    boxed = last_boxed(text)
    if boxed is not None:
        return boxed

    # Search the tail only: an "answer is ..." earlier in the derivation is a
    # step, not the conclusion.
    tail = "\n".join(text.strip().splitlines()[-6:])
    for pat in _FINAL_PATTERNS:
        m = None
        for m in re.finditer(pat, tail, re.IGNORECASE | re.MULTILINE):
            pass  # keep the last match
        if m:
            cand = m.group(1).strip().rstrip('.').strip()
            cand = re.sub(r'^\$+|\$+$', '', cand).strip()   # "$42$" -> "42"
            if cand:
                return cand
    return None


# ---------------------------------------------------------------------------
# 2. Normalisation
# ---------------------------------------------------------------------------
_ROW_SEP = '\ue000'   # private-use placeholder for a LaTeX `\\` row break

# `\!` is a *negative* thin space and is what MATH gold answers put inside a
# thousands separator (`10,\!080`). It must collapse to nothing, not to a space,
# or the separator becomes `10, 080` and the thousands rule below stops matching.
_ZERO_WIDTH_SPACERS = [r'\!']
_SPACERS = [r'\,', r'\;', r'\:', r'\ ', r'\quad', r'\qquad',
            r'\displaystyle', r'\limits', r'~']

# Units are stripped only when something else remains — `\text{Evelyn}` is an
# answer, `5\text{ cm}` is a number with a unit.
_UNIT_WORDS = (r'square\s+units|cubic\s+units|units?|cm|mm|km|m|inches|inch|in|'
               r'feet|foot|ft|yards|yard|miles|mile|degrees|degree|radians|radian|'
               r'dollars|dollar|cents|cent|percent|hours|hour|minutes|minute|'
               r'seconds|second|days|day|ways|integers|students|people|points|'
               r'grades|grade')

# A unit may carry an exponent — `864 \mbox{ inches}^2` is still just `864`.
_UNIT_EXP = r'(?:\s*\^\s*\{?\s*\d+\s*\}?)?'


def _unwrap_text_macros(s):
    """`\\text{east}` -> `east`, `\\mbox{ cm}` -> ` cm`, one nesting level."""
    for macro in (r'\\text', r'\\textbf', r'\\textit', r'\\mbox',
                  r'\\mathrm', r'\\mathbf', r'\\mathit', r'\\operatorname'):
        s = re.sub(macro + r'\s*\{([^{}]*)\}', r'\1', s)
    return s


def _fix_sqrt(s):
    """`\\sqrt3` -> `\\sqrt{3}`, `\\sqrt51` -> `\\sqrt{51}`.

    Strictly, `\\sqrt51` renders as sqrt(5)*1, but no model or gold answer ever
    means that — an unbraced digit run after \\sqrt is always the radicand.
    """
    s = re.sub(r'\\sqrt\s*(?!\[)(\d+)', r'\\sqrt{\1}', s)
    return re.sub(r'\\sqrt\s*(?!\[)([a-zA-Z])', r'\\sqrt{\1}', s)


def _fix_fracs(s):
    """`\\frac12`, `\\frac1{2}`, `\\frac{1}2` -> `\\frac{1}{2}`."""
    s = re.sub(r'\\frac\s*([a-zA-Z0-9])\s*([a-zA-Z0-9])', r'\\frac{\1}{\2}', s)
    s = re.sub(r'\\frac\s*([a-zA-Z0-9])\s*(\{)', r'\\frac{\1}\2', s)
    s = re.sub(r'\\frac\s*(\{[^{}]*\})\s*([a-zA-Z0-9])(?![a-zA-Z0-9])', r'\\frac\1{\2}', s)
    return s


def _fix_a_slash_b(s):
    """`3/4` -> `\\frac{3}{4}` when the whole string is one simple fraction."""
    m = re.fullmatch(r'(-?\d+)\s*/\s*(\d+)', s)
    return r'\frac{%s}{%s}' % (m.group(1), m.group(2)) if m else s


def _strip_thousands_commas(s):
    """`1,000,000` -> `1000000`; leaves `1,-2` and `(3,4]` alone."""
    return re.sub(r'(?<=\d),(?=\d{3}(?!\d))', '', s)


def normalize_answer(s):
    """Canonical form of a LaTeX answer string. Never returns None."""
    if s is None:
        return ""
    s = str(s).strip()

    # display/inline math delimiters and the prompt's trailing boilerplate
    s = re.sub(r'(?i)\.?\s*i hope it is correct\.?$', '', s).strip()
    s = re.sub(r'^\\\[|\\\]$|^\\\(|\\\)$', '', s).strip()
    # `\$` (a literal dollar sign) must go before bare `$` math delimiters,
    # otherwise `\$5` is left as `\5`.
    s = s.replace('\\$', '').replace('\\%', '').replace('%', '')
    s = s.replace('$', '').strip()
    s = s.rstrip('.').strip()
    s = s.replace('{,}', ',')       # `1{,}000` — LaTeX thousands separator

    # \left( ... \right] -> ( ... ]   (keep the delimiter, drop the macro)
    s = re.sub(r'\\left\s*(?=[\(\[\{\|.])', '', s)
    s = re.sub(r'\\right\s*(?=[\)\]\}\|.])', '', s)
    s = s.replace(r'\left', '').replace(r'\right', '')

    # `\\` is a matrix/array row break; shield it so the `\ ` spacer rule below
    # cannot eat its second backslash.
    s = s.replace('\\\\', _ROW_SEP)
    for sp in _ZERO_WIDTH_SPACERS:
        s = s.replace(sp, '')
    for sp in _SPACERS:
        s = s.replace(sp, ' ')
    s = s.replace('\\leq', '\\le').replace('\\geq', '\\ge')
    s = s.replace('\\dfrac', '\\frac').replace('\\tfrac', '\\frac')
    s = s.replace('\\cdot', '*').replace('\\times', '*').replace('\\div', '/')
    s = s.replace('^{\\circ}', '').replace('^\\circ', '').replace('\u00b0', '')
    s = s.replace('\\dots', '...').replace('\\ldots', '...').replace('\\cdots', '...')
    s = s.replace('\\{', '{').replace('\\}', '}') if _is_set_literal(s) else s

    s = _unwrap_text_macros(s)

    # ordinal superscripts: `12^{th} grade` -> `12 grade`, stripped to `12` below
    s = re.sub(r'(?i)(?<=\d)\s*\^\s*\{?\s*(?:st|nd|rd|th)\s*\}?', '', s)

    # `4210_{5}` -> `4210_5`; the base annotation itself is kept (see _base_equal)
    s = re.sub(r'_\s*\{([^{}]*)\}', r'_\1', s)

    # unit words after a number: "5 cm" -> "5", but "east" survives
    s = re.sub(r'(?i)(?<=[\d\}\)])\s*\\?(?:' + _UNIT_WORDS + r')' + _UNIT_EXP + r'\s*$',
               '', s).strip()

    # "x = 5" -> "5" (the variable name is restated from the question). Same for
    # "x \in [-2,7]" -> "[-2,7]"; `(?![a-z])` keeps `\infty` out of this rule.
    m = re.fullmatch(r'\s*[a-zA-Z]\w*\s*=\s*(.+)', s)
    if m and '=' not in m.group(1):
        s = m.group(1).strip()
    m = re.fullmatch(r'\s*[a-zA-Z]\w*\s*\\in(?![a-z])\s*(.+)', s)
    if m:
        s = m.group(1).strip()

    s = _fix_sqrt(s)
    s = _fix_fracs(s)
    s = _fix_a_slash_b(s)

    s = re.sub(r'\s+', ' ', s).strip()
    s = s.replace(' ', '')          # LaTeX whitespace is never significant here
    # After the spaces are gone, so that `11,\! 111,\! 111,\! 100` — a gold
    # answer that spells the separator with both a macro and a space — reduces.
    s = _strip_thousands_commas(s)
    s = s.replace(_ROW_SEP, '\\\\')
    s = re.sub(r'^\+', '', s)       # "+5" -> "5"
    if s.startswith('.') and len(s) > 1 and s[1].isdigit():
        s = '0' + s                 # ".5" -> "0.5"
    s = re.sub(r'(\d)\.$', r'\1', s)
    return s


def _is_set_literal(s):
    return s.strip().startswith('\\{') and s.strip().endswith('\\}')


# ---------------------------------------------------------------------------
# 3. Numeric comparison
# ---------------------------------------------------------------------------
def to_number(s):
    """Exact numeric value of a *pure number* string, else None.

    Handles ints, decimals and fractions (`\\frac{a}{b}`, `a/b`). Anything with
    symbols, radicals or constants is left to the symbolic stage.
    """
    if not s:
        return None
    s = s.strip()
    if '_' in s:
        # `2516_8` is a numeral in a stated base, not a number — and Fraction()
        # would silently read the underscore as a digit separator (25168).
        return None
    m = re.fullmatch(r'-?\\frac\{(-?\d+)\}\{(-?\d+)\}', s)
    if m:
        num, den = int(m.group(1)), int(m.group(2))
        if den == 0:
            return None
        v = Fraction(num, den)
        return -v if s.startswith('-') else v
    m = re.fullmatch(r'(-?\d+)/(-?\d+)', s)
    if m and int(m.group(2)) != 0:
        return Fraction(int(m.group(1)), int(m.group(2)))
    try:
        return Fraction(s)          # ints and exact decimals
    except (ValueError, ZeroDivisionError):
        return None


def _numeric_equal(a, b, tol=1e-8):
    va, vb = to_number(a), to_number(b)
    if va is None or vb is None:
        return None                 # "not applicable", not "not equal"
    if va == vb:
        return True
    # 0.333 vs 1/3: accept only when the decimal is written to enough places
    return abs(float(va) - float(vb)) <= tol * max(1.0, abs(float(vb)))


# ---------------------------------------------------------------------------
# 4. Structural comparison (tuples, intervals, sets, lists, matrices)
# ---------------------------------------------------------------------------
_OPEN, _CLOSE = '([{', ')]}'


def _split_top_level(s, sep=','):
    """Split on `sep` at bracket depth 0."""
    parts, depth, buf = [], 0, []
    for ch in s:
        if ch in _OPEN:
            depth += 1
        elif ch in _CLOSE:
            depth -= 1
        if ch == sep and depth == 0:
            parts.append(''.join(buf))
            buf = []
        else:
            buf.append(ch)
    parts.append(''.join(buf))
    return [p.strip() for p in parts]


def _peel_brackets(s):
    """('(', ']', 'body') for a fully bracketed string, else None."""
    if len(s) < 2 or s[0] not in _OPEN or s[-1] not in _CLOSE:
        return None
    depth = 0
    for i, ch in enumerate(s):
        if ch in _OPEN:
            depth += 1
        elif ch in _CLOSE:
            depth -= 1
            if depth == 0 and i != len(s) - 1:
                return None         # e.g. "(a+5)(b+2)" — not one bracketed group
    return (s[0], s[-1], s[1:-1])


_MATRIX_RE = re.compile(r'\\begin\{([pbvB]?matrix)\}(.*?)\\end\{\1\}', re.S)


def _as_matrix(s):
    """Rows of cells for a LaTeX matrix environment, else None."""
    m = _MATRIX_RE.fullmatch(s.strip())
    if not m:
        return None
    body = m.group(2)
    rows = [r for r in re.split(r'\\\\', body) if r.strip() != '']
    return [[c.strip() for c in r.split('&')] for r in rows]


def _structural_equal(a, b, depth):
    """Compare bracketed groups / comma lists / matrices element-wise."""
    ma, mb = _as_matrix(a), _as_matrix(b)
    if ma is not None or mb is not None:
        if ma is None or mb is None or len(ma) != len(mb):
            return False
        return all(len(ra) == len(rb) and
                   all(_equal(x, y, depth + 1) for x, y in zip(ra, rb))
                   for ra, rb in zip(ma, mb))

    pa, pb = _peel_brackets(a), _peel_brackets(b)
    if pa is not None or pb is not None:
        if pa is None or pb is None:
            return False
        # (0,1) vs [0,1) vs {0,1} mean different things — brackets must agree.
        if pa[0] != pb[0] or pa[1] != pb[1]:
            return False
        ia, ib = _split_top_level(pa[2]), _split_top_level(pb[2])
        if len(ia) != len(ib):
            return False
        if pa[0] == '{':            # a set: order carries no meaning
            return _unordered_equal(ia, ib, depth)
        return all(_equal(x, y, depth + 1) for x, y in zip(ia, ib))

    # bare comma list, e.g. "3, 5, 7" or "1,-2" — a solution set, so unordered
    la, lb = _split_top_level(a), _split_top_level(b)
    if len(la) > 1 or len(lb) > 1:
        if len(la) != len(lb):
            return False
        return (all(_equal(x, y, depth + 1) for x, y in zip(la, lb))
                or _unordered_equal(la, lb, depth))
    return False


def _unordered_equal(la, lb, depth):
    remaining = list(lb)
    for x in la:
        for i, y in enumerate(remaining):
            if _equal(x, y, depth + 1):
                remaining.pop(i)
                break
        else:
            return False
    return not remaining


# ---------------------------------------------------------------------------
# 4b. Notation-only rewrites
#
# Each of these turns one accepted way of writing an answer into another. They
# are deliberately narrow: every one requires an exact structural match after
# the rewrite, so none of them can turn a wrong answer into a right one.
# ---------------------------------------------------------------------------
def _expand_pm(s):
    """`1\\pm\\sqrt{19}` -> ['1-\\sqrt{19}', '1+\\sqrt{19}'], else None.

    Gold answers state a conjugate pair as `a \\pm b`; models just as often
    enumerate both roots. Only a single top-level `\\pm`/`\\mp` per list element
    is expanded — anything denser is left to fail rather than guessed at.
    """
    parts, changed = [], False
    for part in _split_top_level(s):
        hits = [m for m in re.finditer(r'\\pm|\\mp', part)]
        if len(hits) != 1:
            parts.append([part])
            continue
        m = hits[0]
        head, tail = part[:m.start()], part[m.end():]
        if not head or not tail:
            parts.append([part])        # `\pm 5` — a sign, not a pair
            continue
        signs = ('-', '+') if m.group(0) == r'\pm' else ('+', '-')
        parts.append([head + signs[0] + tail, head + signs[1] + tail])
        changed = True
    if not changed:
        return None
    return [x for group in parts for x in group]


def _pm_equal(a, b, depth):
    """Compare after expanding `\\pm` on either side. None = rule not applicable."""
    ea, eb = _expand_pm(a), _expand_pm(b)
    if ea is None and eb is None:
        return None
    la = ea if ea is not None else _split_top_level(a)
    lb = eb if eb is not None else _split_top_level(b)
    if len(la) != len(lb):
        return False
    return _unordered_equal(la, lb, depth)


_INEQ_RE = re.compile(r'^(.+?)(<|\\le)(\\?[a-zA-Z]\w*)(<|\\le)(.+)$')


def _interval_from_ineq(s):
    """`3<\\lambda\\le4` -> `(3,4]`, else None.

    "Express your answer in interval notation" is asked often enough that gold
    is an interval while the model answers with the inequality it solved.
    """
    m = _INEQ_RE.fullmatch(s)
    if not m:
        return None
    lo, lo_op, _var, hi_op, hi = m.groups()
    if not lo or not hi or '<' in lo or '<' in hi:
        return None
    return '%s%s,%s%s' % ('(' if lo_op == '<' else '[', lo,
                          hi, ')' if hi_op == '<' else ']')


_BASE_RE = re.compile(r'^(-?[0-9a-zA-Z]+)_(\d+)$')


def _base_equal(a, b):
    """`2516` vs `2516_8`: accept a dropped base annotation, else None.

    The digits must be identical — this never converts between bases, so `52_8`
    still differs from `42` (see the module docstring's non-goals).
    """
    for x, y in ((a, b), (b, a)):
        m = _BASE_RE.fullmatch(x)
        if m and m.group(1) == y:
            return True
    return None


# ---------------------------------------------------------------------------
# 5. Symbolic comparison
# ---------------------------------------------------------------------------
# sympy's own LaTeX parser needs antlr4 4.11 at runtime, which is not installed
# here (and pulling it in for a grader is not worth it), so we translate the
# small LaTeX subset that appears in answers into sympy syntax ourselves and let
# sympy_parser do the rest.
_TRIG = ('arcsin', 'arccos', 'arctan', 'sinh', 'cosh', 'tanh', 'sin', 'cos',
         'tan', 'cot', 'sec', 'csc', 'log', 'ln', 'exp')

_SYMPY_UNSAFE = re.compile(r'[\\&|]|\.\.\.|\\pm|\\mp|_')


def _brace_arg(s, i):
    """Content of the `{...}` starting at index i, and the index after it."""
    if i >= len(s) or s[i] != '{':
        return None, i
    depth, j = 1, i + 1
    while j < len(s) and depth:
        if s[j] == '{':
            depth += 1
        elif s[j] == '}':
            depth -= 1
        j += 1
    return (s[i + 1:j - 1], j) if depth == 0 else (None, i)


def _latex_to_sympy(s):
    """LaTeX -> sympy-parsable string, or None when a construct is unsupported."""
    if not s or len(s) > 200:
        return None
    out, i = [], 0
    while i < len(s):
        if s.startswith(r'\frac', i):
            num, j = _brace_arg(s, i + 5)
            den, k = _brace_arg(s, j)
            if num is None or den is None:
                return None
            a, b = _latex_to_sympy(num), _latex_to_sympy(den)
            if a is None or b is None:
                return None
            out.append(f'(({a})/({b}))')
            i = k
        elif s.startswith(r'\sqrt', i):
            j = i + 5
            root = '2'
            if j < len(s) and s[j] == '[':
                end = s.index(']', j)
                root = _latex_to_sympy(s[j + 1:end]) or '2'
                j = end + 1
            arg, k = _brace_arg(s, j)
            if arg is None:
                return None
            a = _latex_to_sympy(arg)
            if a is None:
                return None
            out.append(f'(({a})**(1/({root})))')
            i = k
        elif s[i] == '^':
            arg, j = _brace_arg(s, i + 1)
            if arg is None:
                out.append('**')
                i += 1
            else:
                a = _latex_to_sympy(arg)
                if a is None:
                    return None
                out.append(f'**({a})')
                i = j
        elif s[i] == '\\':
            for name in _TRIG:
                if s.startswith('\\' + name, i):
                    # Normalisation has already deleted spaces, so `\cot x` is
                    # now `\cotx`; parenthesise the argument explicitly or the
                    # parser reads `cotx` as one symbol.
                    fn = 'log' if name == 'ln' else name
                    j = i + 1 + len(name)
                    arg, k = _brace_arg(s, j)
                    if arg is None:
                        m = re.match(r'[A-Za-z]\w*|\d+', s[j:])
                        if m and not s[j:].startswith('('):
                            arg, k = m.group(0), j + m.end()
                    if arg is not None:
                        a = _latex_to_sympy(arg)
                        if a is None:
                            return None
                        out.append(f'{fn}({a})')
                        i = k
                    else:
                        out.append(fn)      # `\sin(x)` — parens already there
                        i = j
                    break
            else:
                for name in ('pi', 'infty', 'e'):
                    if s.startswith('\\' + name, i):
                        out.append('oo' if name == 'infty' else name)
                        i += 1 + len(name)
                        break
                else:
                    return None     # unknown macro: refuse rather than guess
        elif s[i] in '{}':
            out.append('(' if s[i] == '{' else ')')
            i += 1
        else:
            out.append(s[i])
            i += 1
    return ''.join(out)


_SAMPLE_POINTS = [Fraction(3, 7), Fraction(5, 3), Fraction(-2, 5),
                  Fraction(7, 4), Fraction(11, 9), Fraction(13, 6)]


def _sympy_parse(expr):
    import sympy
    from sympy.parsing import sympy_parser
    return sympy_parser.parse_expr(
        expr,
        local_dict={'i': sympy.I, 'I': sympy.I, 'e': sympy.E, 'pi': sympy.pi},
        transformations=(sympy_parser.standard_transformations +
                         (sympy_parser.implicit_multiplication_application,
                          sympy_parser.convert_xor)),
        evaluate=True)


def _symbolic_equal(a, b):
    """True/False/None (None = could not decide, fall through)."""
    if _SYMPY_UNSAFE.search(a) or _SYMPY_UNSAFE.search(b):
        # \pm, ellipses and subscripted bases (52_8) have no sympy meaning;
        # deciding them numerically would be a guess.
        if not (a.startswith('\\') or b.startswith('\\') or
                '\\frac' in a or '\\frac' in b or '\\sqrt' in a or '\\sqrt' in b):
            return None
    ea, eb = _latex_to_sympy(a), _latex_to_sympy(b)
    if ea is None or eb is None or '\\' in ea or '\\' in eb:
        return None
    try:
        import sympy
        xa, xb = _sympy_parse(ea), _sympy_parse(eb)
        diff = xa - xb
        free = diff.free_symbols
        if not free:
            # diff is symbol-free even when the operands are not, e.g. 2k+2 vs
            # 2(k+1) — so the magnitude of `b` may not be a number to scale by.
            val = complex(sympy.N(diff, 30))
            try:
                scale = max(1.0, abs(complex(sympy.N(xb, 30))))
            except TypeError:
                scale = 1.0
            return abs(val) <= 1e-9 * scale
        if xa.free_symbols != xb.free_symbols:
            return False            # different variables => different answers
        # Evaluate the difference at fixed rational points. Cheaper and far more
        # predictable than simplify(), and a mismatch at any point is decisive.
        ok = 0
        for k in range(4):
            subs = {sym: _SAMPLE_POINTS[(idx + k) % len(_SAMPLE_POINTS)]
                    for idx, sym in enumerate(sorted(free, key=str))}
            try:
                val = complex(sympy.N(diff.subs(subs), 30))
            except (TypeError, ValueError, ZeroDivisionError):
                continue            # hit a pole; try the next sample point
            if val != val or abs(val) == float('inf'):
                continue
            if abs(val) > 1e-9:
                return False
            ok += 1
        return True if ok >= 2 else None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 6. Top level
# ---------------------------------------------------------------------------
def _equal(a, b, depth=0):
    """Equivalence of two *already normalised* answer strings."""
    if a == b:
        return True
    if not a or not b or depth > 4:
        return False
    if a.lower() == b.lower():      # \text{East} vs \text{east}
        return True

    num = _numeric_equal(a, b)
    if num is not None:
        return num

    if _base_equal(a, b):
        return True

    ia, ib = _interval_from_ineq(a), _interval_from_ineq(b)
    if (ia or ib) and _equal(ia or a, ib or b, depth + 1):
        return True

    if _structural_equal(a, b, depth):
        return True

    pm = _pm_equal(a, b, depth)
    if pm is not None:
        return pm

    sym = _symbolic_equal(a, b)
    return bool(sym)


def math_equal(pred, gold):
    """True if `pred` (a raw answer string) is equivalent to gold answer `gold`."""
    if pred is None:
        return False
    return _equal(normalize_answer(pred), normalize_answer(gold))


def grade(response_text, gold):
    """Extract the final answer from a model response and grade it."""
    return math_equal(extract_answer(response_text), gold)


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------
_EQUIV = [  # (prediction, gold) pairs that MUST be graded correct
    (r'\frac{14}{3}', r'\frac{14}{3}'),
    (r'\dfrac{14}{3}', r'\frac{14}{3}'),
    (r'\frac {14} {3}', r'\frac{14}{3}'),
    (r'14/3', r'\frac{14}{3}'),
    (r'\frac43', r'\frac{4}{3}'),
    (r'0.5', r'\frac{1}{2}'),
    (r'.5', r'0.5'),
    (r'1.25', r'\frac{5}{4}'),
    (r'90^\circ', r'90^\circ'),
    (r'90', r'90^\circ'),
    (r'145^{\circ}', r'145^\circ'),
    (r'\$5', r'5'),
    (r'5\text{ cm}', r'5'),
    (r'12\%', r'12'),
    (r'1{,}000', r'1000'),
    (r'1,000', r'1000'),
    (r'x = 5', r'x=5'),
    (r'5', r'x=5'),
    (r'\text{Evelyn}', r'\text{Evelyn}'),
    (r'\text{evelyn}', r'\text{Evelyn}'),
    (r'east', r'\text{east}'),
    (r'3\sqrt{13}', r'3\sqrt13'),
    (r'\sqrt{51}', r'\sqrt51'),
    (r'\frac{3\sqrt{3}}{4}', r'\frac{3}{4}\sqrt{3}'),
    (r'-\frac{\pi}{6}', r'-\frac{1}{6}\pi'),
    (r'6 - 5i', r'6-5i'),
    (r'6+9i', r'9i+6'),
    (r'\left( 3, \frac{\pi}{2} \right)', r'(3,\frac{\pi}{2})'),
    (r'(6,31,-1)', r'\left(6, 31, -1\right)'),
    (r'(3,4]', r'(3, 4]'),
    (r'3, 5, 7', r'7, 5, 3'),
    (r'1,-2', r'-2,1'),
    (r'p - q', r'p-q'),
    (r'2k+2', r'2(k+1)'),
    (r'x^5 - x^4 + x^3 - x^2 + x - 1', r'x^5-x^4+x^3-x^2+x-1'),
    (r'x^3+3x-6', r'3x + x^3 - 6'),
    (r'\begin{pmatrix} -1/3 \\ 2/3 \\ 5/3 \end{pmatrix}',
     r'\begin{pmatrix} -\frac{1}{3} \\ \frac{2}{3} \\ \frac{5}{3} \end{pmatrix}'),
    (r'\frac{243}{625}', r'243/625'),
    (r'11\sqrt2', r'11\sqrt{2}'),
    (r'1 \pm \sqrt{19}', r'1\pm\sqrt{19}'),
    (r'52_8', r'52_8'),
    (r'\cot x', r'\frac{\cos x}{\sin x}'),
    # Regressions found by re-auditing code2/best_math500 (all 10 were graded
    # wrong while the model's answer was right).
    (r'1 - \sqrt{19}, 1 + \sqrt{19}', r'1 \pm \sqrt{19}'),
    (r'3 \pm 2 \sqrt{2}', r'3 - 2\sqrt{2}, 3 + 2\sqrt{2}'),
    (r'3 < \lambda \le 4', r'(3,4]'),
    (r'0 \le x < 5', r'[0,5)'),
    (r'4210_5', r'4210_{5}'),
    (r'10080', r'10,\!080'),
    (r'11111111100', r'11,\! 111,\! 111,\! 100'),
    (r'32348', r'\$32,\!348'),
    (r'864', r'864 \mbox{ inches}^2'),
    (r'[-2, 7]', r'x \in [-2,7]'),
    (r'12^{\text{th}} \text{ grade}', r'12'),
    (r'2516', r'2516_8'),
]

_DIFFER = [  # pairs that MUST be graded wrong
    (r'\frac{14}{3}', r'\frac{13}{3}'),
    (r'0.5', r'\frac{1}{3}'),
    (r'(3,4]', r'[3,4]'),
    (r'(3,4)', r'(4,3)'),
    (r'3, 5, 8', r'3, 5, 7'),
    (r'3, 5', r'3, 5, 7'),
    (r'\text{Evelyn}', r'\text{east}'),
    (r'2k+2', r'2k+3'),
    (r'2k+2', r'2n+2'),
    (r'6-5i', r'6+5i'),
    (r'52_8', r'42'),
    (r'12', r'12\%' if False else r'13'),
    (r'\sqrt{51}', r'\sqrt{15}'),
    (r'x^3+3x-6', r'x^3+3x+6'),
    (r'\begin{pmatrix} 1 \\ 2 \end{pmatrix}', r'\begin{pmatrix} 1 \\ 3 \end{pmatrix}'),
    (r'', r'5'),
    # The notation rewrites above must not become a way to score a wrong answer.
    (r'-3 - 2\sqrt{2}, -3 + 2\sqrt{2}, 3 - 2\sqrt{2}, 3 + 2\sqrt{2}',
     r'3 \pm 2 \sqrt{2}'),                  # extra roots: still wrong
    (r'1 \pm \sqrt{19}', r'1 \pm \sqrt{17}'),
    (r'2 \pm \sqrt{19}', r'1 \pm \sqrt{19}'),
    (r'3 < \lambda < 4', r'(3,4]'),         # strictness must survive
    (r'3 \le \lambda \le 4', r'(3,4]'),
    (r'2 < \lambda \le 4', r'(3,4]'),
    (r'2516_8', r'2516_5'),                 # a stated base is still compared
    (r'2517', r'2516_8'),
    (r'10081', r'10,\!080'),
    (r'865', r'864 \mbox{ inches}^2'),
    (r'[-2, 8]', r'x \in [-2,7]'),
    (r'11^{\text{th}} \text{ grade}', r'12'),
]

_EXTRACT = [  # (response, expected extracted answer)
    (r'blah \boxed{\frac{1}{2}} more', r'\frac{1}{2}'),
    (r'<think>maybe \boxed{7}</think> Therefore, the final answer is: $\boxed{8}$.', '8'),
    (r'\boxed{\frac{a}{b}} then \boxed{42}', '42'),
    ('Therefore, the final answer is: $42$. I hope it is correct', '42'),
    ('Answer: 17', '17'),
    ('no answer here', None),
]


def _selftest():
    import sys
    fails = []
    for resp, want in _EXTRACT:
        got = extract_answer(resp)
        if (got or '') != (want or ''):
            fails.append(f"extract {resp!r}: got {got!r}, want {want!r}")
    for p, g in _EQUIV:
        if not math_equal(p, g):
            fails.append(f"should be EQUAL: {p!r} vs {g!r}")
    for p, g in _DIFFER:
        if math_equal(p, g):
            fails.append(f"should DIFFER: {p!r} vs {g!r}")

    n = len(_EXTRACT) + len(_EQUIV) + len(_DIFFER)
    for f in fails:
        print("  FAIL:", f)
    print(f"[math_grader selftest] {n - len(fails)}/{n} passed")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        _selftest()
    else:
        ap.print_help()
