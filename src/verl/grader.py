"""Unified grounded grader for the unified problem schema (stdin / functional /
unittest). Used by BOTH training reward and eval. Self-contained (stdlib +
subprocess); runs candidate code in an isolated, scrubbed, timed sandbox.

grade(solution_str, test_type, spec, python_bin, timeout) -> 1.0 | 0.0
  test_type "stdin"     : spec {inputs:[str], outputs:[str]} — feed input to stdin, match stdout
  test_type "functional": spec {fn_name, inputs:[[args]], outputs:[expected]} — call fn(*args)
  test_type "unittest"  : spec {test:<code>, entry_point} — exec code+test, run unittest
"""
import json, os, re, subprocess, tempfile, shutil, signal

def bcb_python(fallback="python"):
    """Resolve the python interpreter for grading bcb (unittest) problems.

    bcb problems need the bcb conda env (matplotlib, pandas 3.x, sklearn) so that
    train-time reward / pool-building / authoring self-verify all match eval_suite.py.
    Resolution order (robust to $BCB_PYTHON not propagating to Ray workers):
      1. $BCB_PYTHON if set and the file exists,
      2. sibling 'bcb' env derived from `fallback` (.../envs/train/... -> .../envs/bcb/...),
      3. `fallback` (the train interpreter) — bcb grading then degrades to train.
    """
    p = os.environ.get("BCB_PYTHON")
    if p and os.path.exists(p):
        return p
    if "/envs/train/" in fallback:
        cand = fallback.replace("/envs/train/", "/envs/bcb/")
        if os.path.exists(cand):
            return cand
    return fallback

def last_code_block(text: str) -> str:
    # Prefer code inside the LAST <answer>...</answer> block. Models in thinking mode
    # often echo the answer *format* (e.g. an empty "<answer>```python ... ```</answer>"
    # placeholder) earlier in their reasoning; the real solution is the final <answer>.
    # Using re.search (first match) grabbed the placeholder and scored correct answers 0.
    ans_matches = re.findall(r"<answer>(.*?)</answer>", text, re.DOTALL)
    if ans_matches:
        search_in = ans_matches[-1]
        blocks = re.findall(r"```(?:python)?\s*(.*?)```", search_in, re.DOTALL | re.IGNORECASE)
        if blocks:
            return blocks[-1].strip()
        # <answer> present but no code fence inside -> use its raw content
        if search_in.strip():
            return search_in.strip()
    # No usable <answer>: fall back to the last code block anywhere in the text.
    blocks = re.findall(r"```(?:python)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
    return text.strip()

def _env():
    return {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": "/tmp",
            "LANG": "C.UTF-8", "PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": "",
            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1"}

def _run(code, stdin_data, python_bin, timeout, workdir):
    with open(os.path.join(workdir, "m.py"), "w") as f:
        f.write(code)
    try:
        # input="" (never None): with input=None subprocess INHERITS our stdin. When the
        # parent is attached to a tty, a solution that calls input() blocks on the terminal
        # until `timeout` instead of getting EOF — turning every such grade into an 8s stall
        # (functional/assert/unittest harnesses never feed stdin). Empty string = instant EOF.
        p = subprocess.run([python_bin, "m.py"], cwd=workdir, env=_env(), capture_output=True,
                           text=True, timeout=timeout,
                           input=stdin_data if stdin_data is not None else "",
                           start_new_session=True)
        return p.returncode == 0, p.stdout, p.stderr
    except subprocess.TimeoutExpired:
        return False, "", "timeout"
    except Exception as e:
        return False, "", str(e)

def _as_stream(x):
    """A stdin case as the text the program actually sees.

    APPS ships two shapes for a `stdin` case: the stream as one string, or the stream
    already split into a LIST of lines. The converter copies input_output verbatim, so
    both reach us. A list handed to subprocess(input=...) raises TypeError, which _run
    swallows into a plain failure — so every such problem silently graded 0 for every
    solution, reference and student alike (1112 of the 4449 APPS train problems).
    """
    if isinstance(x, (list, tuple)):
        return "\n".join("" if v is None else str(v) for v in x)
    return "" if x is None else x if isinstance(x, str) else str(x)

def _norm_lines(s):
    return [ln.rstrip() for ln in (s or "").replace("\r\n", "\n").rstrip("\n").split("\n")]

def _match_stdout(got, exp):
    if _norm_lines(got) == _norm_lines(exp):
        return True
    # float-tolerant token compare
    gt, et = (got or "").split(), (exp or "").split()
    if len(gt) != len(et):
        return False
    for a, b in zip(gt, et):
        if a == b:
            continue
        try:
            if abs(float(a) - float(b)) > 1e-4:
                return False
        except ValueError:
            return False
    return True

def grade(solution_str, test_type, spec, python_bin="python", timeout=10) -> float:
    code = last_code_block(solution_str)
    if not code.strip():
        return 0.0
    d = tempfile.mkdtemp(prefix="grade_")
    try:
        if test_type == "stdin":
            for inp, out in zip(spec["inputs"], spec["outputs"]):
                ok, so, _ = _run(code, _as_stream(inp), python_bin, timeout, d)
                if not ok or not _match_stdout(so, _as_stream(out)):
                    return 0.0
            return 1.0

        if test_type == "functional":
            fn = spec.get("fn_name") or "solve"
            # LCB/LeetCode problems are canonically solved as `class Solution: def fn(self,...)`.
            # Resolve `fn` as a module-level function OR a bound method of Solution() so both
            # styles grade correctly (previously only bare top-level functions were callable).
            #
            # Output matching must handle BOTH dataset conventions, which are irreconcilable
            # statically for single-element lists:
            #   * LCB:  outputs[i] is the raw decoded return value (a scalar OR a list, incl. [5]).
            #   * APPS: outputs[i] is sometimes the raw return (permute -> [[..],..]) and sometimes
            #           the expected wrapped as [expected] (majorityElement -> [3] meaning 3).
            # So instead of destructively unwrapping (old `_e[0]`, which mis-scored LCB `[5]` and
            # APPS `[[1,2,4]]` as wrong), `_match` PASSES if ANY valid interpretation matches:
            # tuple/list-normalized equality, or (single-element expected list) unwrapped equality,
            # or float tolerance, or a last-resort string compare. Mirrors the reference harnesses.
            harness = (code + "\n\nimport json as _j\n"
                       "def _norm(x):\n"
                       "    if isinstance(x,tuple): x=list(x)\n"
                       "    if isinstance(x,list): return [_norm(v) for v in x]\n"
                       "    return x\n"
                       "def _num(a,b):\n"
                       "    try: return abs(float(a)-float(b))<1e-6\n"
                       "    except Exception: return False\n"
                       "def _match(r,e):\n"
                       "    r=_norm(r); e=_norm(e)\n"
                       "    if r==e: return True\n"
                       "    if isinstance(e,list) and len(e)==1 and r==_norm(e[0]): return True\n"
                       "    if _num(r,e): return True\n"
                       "    if str(r)==str(e): return True\n"
                       "    return False\n"
                       f"if '{fn}' in dir():\n"
                       f"    _fn={fn}\n"
                       "elif 'Solution' in dir():\n"
                       f"    _fn=getattr(Solution(), '{fn}')\n"
                       "else:\n"
                       "    raise SystemExit(2)\n"
                       f"_ins=_j.loads({json.dumps(json.dumps(spec['inputs']))})\n"
                       f"_outs=_j.loads({json.dumps(json.dumps(spec['outputs']))})\n"
                       "for _a,_e in zip(_ins,_outs):\n"
                       "    _a=_a if isinstance(_a,list) else [_a]\n"
                       "    _r=_fn(*_a)\n"
                       "    if not _match(_r,_e):\n"
                       "        raise SystemExit(1)\n"
                       "print('ALL_OK')\n")
            ok, so, _ = _run(harness, None, python_bin, timeout, d)
            return 1.0 if (ok and "ALL_OK" in so) else 0.0

        if test_type == "assert":
            # spec: {tests: "assert f(..)==..", entry_point: ...}; Claude-authored problems
            # tests may be a list of assert strings or a single multiline string
            _tests = spec["tests"]
            if isinstance(_tests, list):
                _tests = "\n".join(_tests)
            harness = code + "\n\n" + _tests + "\n\nprint('ALL_OK')\n"
            ok, so, _ = _run(harness, None, python_bin, timeout, d)
            return 1.0 if (ok and "ALL_OK" in so) else 0.0

        if test_type == "unittest":
            harness = (code + "\n\n" + spec["test"] + "\n\n"
                       "import unittest,sys\n"
                       "_r=unittest.main(argv=['x'],exit=False,verbosity=0).result\n"
                       "print('UT_OK' if (not _r.failures and not _r.errors) else 'UT_FAIL')\n")
            ok, so, _ = _run(harness, None, python_bin, timeout, d)
            return 1.0 if "UT_OK" in so else 0.0
        return 0.0
    finally:
        shutil.rmtree(d, ignore_errors=True)


def grade_from_json(solution_str, test_type, test_json, python_bin="python", timeout=10) -> float:
    try:
        spec = json.loads(test_json) if isinstance(test_json, str) else test_json
    except Exception:
        return 0.0
    return grade(solution_str, test_type, spec, python_bin, timeout)
