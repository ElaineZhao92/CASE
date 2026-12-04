"""Self-verification + writer for authored problems (final step — MANDATORY).

Supports ALL FOUR grader test types (stdin / functional / unittest / assert). Each problem
is self-verified by running its reference solution through the SAME grader used in training
(src/verl/grader.py); only problems that score 1.0 are written to claude_problems.json,
each carrying its own `test_type` + `test_json` so make_round_dataset.py can pass them
straight through (no more hard-coded "assert"). Duplicate problems (same statement) are
dropped, so a batched draft with overlap is fine.

Reads the authored problems from a draft file (CLI), dispatching on extension:
    .jsonl  -> one problem object per line   (the batched-authoring draft format)
    .json   -> a JSON array of problem objects
    .py     -> a Python file defining a PROBS list (manual-debug path)

PROBS is a list of dicts (see ../examples/examples.md). Common keys:
    test_type, entry_point, problem, solutions (the reference solution), difficulty,
    question_design_reasoning
Plus ONE test source per type. Outputs are AUTO-GROUNDED from the reference solution where
noted, so you don't hand-write expected values:
    stdin       -> "inputs": [stdin_str, ...]     (outputs captured by running the ref program)
    functional  -> "inputs": [[args], ...]        (outputs computed from ref(*args))
    assert      -> "calls":  ["fn(...)", ...]     (asserts generated from ref evals)
    unittest    -> "test":   "<TestCase source>"  (ref must pass it; nothing grounded)
Supplying a full "test_json" instead of the convenience field skips grounding and uses it
verbatim.

Legacy tuples (entry_point, problem, ref, calls[, difficulty, reasoning]) are still accepted
and treated as the `assert` form.

    from verify import verify_and_write
    verify_and_write(PROBS, "workdir/code0/rounds/round_01")
"""
import json
import os
import subprocess
import sys
import tempfile

# Import the training grader so self-verify == training grading, exactly.
_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, "..", "..", "..", ".."))
_GRADER_DIR = os.path.join(_REPO, "scripts", "verl")
if _GRADER_DIR not in sys.path:
    sys.path.insert(0, _GRADER_DIR)
from grader import grade, bcb_python  # noqa: E402

# Self-verify bcb-style (unittest) problems under the bcb conda env so verification
# matches training (reward_general.py) and eval (eval_suite.py). Without this, a
# correct plotting / pandas-3 problem scores 0 here under train and gets dropped before
# it ever reaches training. apps (stdin) / lcb (functional) stay on train.
# bcb_python() resolves the bcb env even when $BCB_PYTHON is unset (authoring path).
BCB_PY = bcb_python(sys.executable)


def _entry_label(item):
    if isinstance(item, dict):
        return item.get("entry_point", "?")
    return item[0] if item else "?"


def _normalize(item):
    """Coerce a legacy tuple into the dict form (assert)."""
    if isinstance(item, dict):
        return item
    ep, problem, ref, calls = item[0], item[1], item[2], item[3]
    return {
        "test_type": "assert", "entry_point": ep, "problem": problem,
        "solutions": ref, "calls": calls,
        "difficulty": item[4] if len(item) > 4 else "",
        "question_design_reasoning": item[5] if len(item) > 5 else "",
    }


def _ground_functional(ref, ep, inputs):
    ns = {}
    exec(ref, ns)
    fn = ns[ep]
    outs = []
    for args in inputs:
        a = args if isinstance(args, list) else [args]
        outs.append(fn(*a))
    return outs


def _ground_stdin(ref, inputs, timeout):
    outs = []
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "sol.py")
        with open(path, "w") as f:
            f.write(ref)
        for stdin_str in inputs:
            r = subprocess.run([sys.executable, path], input=stdin_str,
                               capture_output=True, text=True, timeout=timeout)
            if r.returncode != 0:
                raise RuntimeError(f"ref program exited {r.returncode}: {r.stderr[:200]}")
            outs.append(r.stdout)
    return outs


def _ground_assert(ref, calls):
    ns = {}
    exec(ref, ns)
    lines = []
    for call in calls:
        val = eval(call, dict(ns))
        lines.append(f"assert {call} == {val!r}")
    return "\n".join(lines)


def _build_spec(d, timeout):
    """Return (test_type, ref, spec) for one problem, grounding outputs as needed."""
    tt = d["test_type"]
    ep = d.get("entry_point", "solve")
    ref = d["solutions"]
    ref = ref.strip() if isinstance(ref, str) else ref

    if d.get("test_json"):
        spec = d["test_json"]
    elif tt == "stdin":
        spec = {"inputs": d["inputs"], "outputs": _ground_stdin(ref, d["inputs"], timeout)}
    elif tt == "functional":
        spec = {"fn_name": ep, "inputs": d["inputs"],
                "outputs": _ground_functional(ref, ep, d["inputs"])}
    elif tt == "assert":
        spec = {"tests": _ground_assert(ref, d["calls"]), "entry_point": ep}
    elif tt == "unittest":
        spec = {"test": d["test"], "entry_point": ep}
    else:
        raise ValueError(f"unknown test_type {tt!r}")

    # Round-trip through JSON so what we verify == what gets stored == what training grades.
    # Non-serializable ground-truth (e.g. a function returning a set) is rejected here.
    spec = json.loads(json.dumps(spec))
    return tt, ref, spec


def _dedup_key(p):
    """Dedup problems by their (stripped) problem statement."""
    return (p.get("problem") or "").strip()


def verify_and_write(PROBS, out_dir, timeout=8):
    passed, failed = [], []
    for item in PROBS:
        ep = _entry_label(item)
        try:
            d = _normalize(item)
            ep = d.get("entry_point", ep)
            tt, ref, spec = _build_spec(d, timeout)
            pybin = BCB_PY if tt == "unittest" else sys.executable
            score = grade(ref, tt, spec, python_bin=pybin, timeout=timeout)
            if score < 1.0:
                raise AssertionError(f"reference scored {score} (test_type={tt}); expected 1.0")
            passed.append({
                "entry_point": ep,
                "problem": d["problem"],
                "difficulty": d.get("difficulty", ""),
                "question_design_reasoning": d.get("question_design_reasoning", ""),
                "test_type": tt,
                "test_json": spec,
                "solutions": ref,
            })
        except Exception as e:                  # noqa: BLE001 - reject on any failure
            failed.append((ep, str(e)))
            print(f"  FAIL {ep}: {e}")

    # Drop duplicates among the kept problems (the draft may carry repeats across batches),
    # deduping by problem statement.
    deduped, seen, n_dup = [], set(), 0
    for p in passed:
        k = _dedup_key(p)
        if k in seen:
            n_dup += 1
            continue
        seen.add(k)
        deduped.append(p)

    tail = f" ({n_dup} duplicate dropped)" if n_dup else ""
    print(f"\n{len(deduped)}/{len(PROBS)} passed{tail}")
    for ep, e in failed:
        print(f"  Rejected {ep}: {e}")
    by_type = {}
    for p in deduped:
        by_type[p["test_type"]] = by_type.get(p["test_type"], 0) + 1
    if by_type:
        print("by test_type:", ", ".join(f"{k}={v}" for k, v in sorted(by_type.items())))

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "claude_problems.json")
    with open(path, "w") as f:
        json.dump(deduped, f, indent=2, ensure_ascii=False)
    print(f"Wrote {len(deduped)} problems -> {path}")
    return deduped


def load_probs(path):
    """Load a PROBS list from a draft file, dispatching on extension.

      .jsonl -> one problem object per line (the batched-authoring draft format)
      .json  -> a JSON array of problem objects
      .py    -> a Python file that defines a `PROBS` list (legacy / manual-debug path)
    """
    ext = os.path.splitext(path)[1].lower()
    if ext == ".jsonl":
        probs = []
        with open(path) as fh:
            for lineno, raw in enumerate(fh, 1):
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    probs.append(json.loads(raw))
                except json.JSONDecodeError as e:
                    sys.exit(f"error: {path}:{lineno}: invalid JSON line: {e}")
        return probs
    if ext == ".json":
        with open(path) as fh:
            data = json.load(fh)
        if not isinstance(data, list):
            sys.exit(f"error: {path} must be a JSON array of problem objects")
        return data
    ns = {}
    with open(path) as fh:
        exec(compile(fh.read(), path, "exec"), ns)
    return ns.get("PROBS")


if __name__ == "__main__":
    # CLI for the verify+write step (see SKILL.md):
    #   python3 verify.py <draft.jsonl|probs.json|probs.py> [--out DIR]
    # The draft holds one problem object per line (.jsonl), a JSON array (.json), or a
    # Python file defining a PROBS list (.py, manual-debug path). Each kept record is
    # grounded + graded through the real training grader; only score-1.0 problems survive.
    import argparse

    ap = argparse.ArgumentParser(description="Verify a problems draft and write claude_problems.json")
    ap.add_argument("probs_file",
                    help="draft file: .jsonl (one problem per line), .json array, or .py PROBS list")
    ap.add_argument("--out", default=None,
                    help="output dir for claude_problems.json (default: the draft file's dir)")
    a = ap.parse_args()

    PROBS = load_probs(a.probs_file)
    if not PROBS:
        sys.exit(f"error: {a.probs_file} has no problems to verify")
    out = a.out or os.path.dirname(os.path.abspath(a.probs_file))
    verify_and_write(PROBS, out)
