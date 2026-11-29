"""Custom VERL reward: grounded code verification by real execution.

VERL calls compute_score(data_source, solution_str, ground_truth, extra_info).
ground_truth is JSON {entry_point, tests}. We extract the last ```python``` block
from the model's response, run body + tests in an isolated subprocess (GPU
hidden, timeout, scrubbed env), and return 1.0 iff all tests pass else 0.0.

Self-contained (only stdlib) so it runs safely inside VERL's reward workers.
"""
import os, re, subprocess, tempfile, shutil, signal, json


def _last_code_block(text: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    return blocks[-1].strip() if blocks else text.strip()


def _run(script: str, timeout_s: int = 10) -> bool:
    d = tempfile.mkdtemp(prefix="verl_reward_")
    try:
        with open(os.path.join(d, "main.py"), "w") as f:
            f.write(script)
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": "/tmp",
               "LANG": "C.UTF-8", "PYTHONDONTWRITEBYTECODE": "1",
               "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
        try:
            p = subprocess.run(["python", "main.py"], cwd=d, env=env, capture_output=True,
                               text=True, timeout=timeout_s, start_new_session=True)
            return p.returncode == 0 and "ALL_TESTS_PASSED" in p.stdout
        except subprocess.TimeoutExpired:
            return False
    finally:
        shutil.rmtree(d, ignore_errors=True)


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    try:
        gt = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
    except Exception:
        return 0.0
    tests = gt.get("tests", "")
    code = _last_code_block(solution_str)
    if not code.strip() or not tests.strip():
        return 0.0
    script = code + "\n\n" + tests + "\n\nprint('ALL_TESTS_PASSED')\n"
    return 1.0 if _run(script) else 0.0
