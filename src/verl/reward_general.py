"""VERL custom reward over the unified schema (stdin/functional/unittest).
ground_truth = JSON {"test_type": ..., "test_json": ...}. Uses the shared grader.
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from grader import grade, bcb_python

# BCB (unittest) problems must be graded under the bcb conda env (matplotlib,
# pandas 3.x, sklearn, ...) so train-time reward matches eval_suite.py and plotting
# problems get a real reward signal. apps (stdin) / lcb (stdin|functional) stay on
# the train interpreter (sys.executable). test_type=="unittest" <=> bcb, exclusively.
BCB_PY = bcb_python(sys.executable)

def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    try:
        gt = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
        spec = json.loads(gt["test_json"]) if isinstance(gt["test_json"], str) else gt["test_json"]
    except Exception:
        return 0.0
    pybin = BCB_PY if gt["test_type"] == "unittest" else sys.executable
    return grade(solution_str, gt["test_type"], spec, python_bin=pybin, timeout=8)
