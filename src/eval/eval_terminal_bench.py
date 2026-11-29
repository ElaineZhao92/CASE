"""TerminalBench evaluation (versions 1.0 and 2.0).

TerminalBench tests whether an LLM can complete Linux terminal tasks
(file manipulation, shell scripting, system queries, etc.).

Each problem:
  - A natural-language task description
  - An initial filesystem state (or setup commands)
  - A verification script that checks the result

IMPORTANT — execution requires a sandbox:
  TerminalBench grading runs the model's shell commands in an isolated environment
  and checks the result. This script handles:
    1. Prompting / generation  (runs anywhere)
    2. Execution + grading     (requires Docker or a writable sandbox dir)

Dataset loading:
  Pass --data /path/to/terminal_bench_v{1,2}.json
  Format: [{"task": "...", "setup": "...", "verify": "...", "expected": "..."}, ...]

  Or use HuggingFace if available:
    --version 1  →  tries ukeSJTU/TerminalBench or similar
    --version 2  →  tries the v2 dataset name

Usage:
  # Generation only (no execution):
  python eval_terminal_bench.py --model /path/to/model --version 1 --data tb_v1.json --no-exec

  # Full eval with execution (requires writable sandbox):
  python eval_terminal_bench.py --model /path/to/model --version 1 --data tb_v1.json --sandbox /tmp/tb_sandbox
"""
import os, sys, re, json, argparse, subprocess, tempfile, shutil
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import load_vllm, make_prompt, write_results

SYSTEM = ("You are an expert Linux system administrator. "
          "Complete the given terminal task by providing the exact shell commands to run. "
          "Output ONLY the shell commands (no explanation), one per line, "
          "inside a single ```bash ... ``` block.")


def load_from_file(path):
    with open(path) as f:
        data = json.load(f)
    rows = []
    for ex in data:
        task   = ex.get("task") or ex.get("instruction") or ex.get("problem", "")
        setup  = ex.get("setup") or ex.get("setup_commands") or ""
        verify = ex.get("verify") or ex.get("verify_script") or ex.get("check", "")
        answer = ex.get("expected") or ex.get("answer") or ""
        if task:
            rows.append({"task": task, "setup": setup, "verify": verify, "answer": answer})
    return rows


def load_from_hf(version):
    from datasets import load_dataset
    candidates = [
        (f"ukeSJTU/TerminalBench", f"v{version}"),
        (f"ukeSJTU/TerminalBench-v{version}", "test"),
        (f"terminal-bench/terminal-bench-v{version}", "test"),
    ]
    for name, split_or_config in candidates:
        try:
            try:
                ds = load_dataset(name, split_or_config, split="test")
            except Exception:
                ds = load_dataset(name, split="test")
            print(f"[terminal_bench] loaded from {name}", flush=True)
            rows = []
            for ex in ds:
                task   = ex.get("task") or ex.get("instruction", "")
                setup  = ex.get("setup") or ""
                verify = ex.get("verify") or ex.get("verify_script", "")
                answer = ex.get("expected") or ex.get("answer", "")
                if task:
                    rows.append({"task": task, "setup": setup, "verify": verify, "answer": answer})
            if rows:
                return rows
        except Exception as e:
            print(f"[terminal_bench] {name}: {e}", flush=True)
    raise RuntimeError(
        f"Could not load TerminalBench v{version} from HuggingFace.\n"
        f"Pass --data /path/to/terminal_bench_v{version}.json\n"
        f"Format: [{{\"task\": \"...\", \"setup\": \"...\", \"verify\": \"...\", \"answer\": \"...\"}}]"
    )


def extract_bash(text):
    """Extract commands from ```bash ... ``` block."""
    m = re.search(r'```(?:bash|sh)?\s*(.*?)```', text, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    # fallback: first non-empty line that looks like a command
    lines = [l.strip() for l in text.split('\n') if l.strip() and not l.startswith('#')]
    return '\n'.join(lines[:20])


def run_in_sandbox(setup, commands, sandbox_dir, timeout=10):
    """Run setup then commands in sandbox_dir. Returns (success, stdout, stderr)."""
    workdir = tempfile.mkdtemp(dir=sandbox_dir)
    try:
        env = {**os.environ, "HOME": workdir, "TMPDIR": workdir}
        if setup:
            subprocess.run(setup, shell=True, cwd=workdir, env=env,
                           capture_output=True, timeout=timeout)
        p = subprocess.run(commands, shell=True, cwd=workdir, env=env,
                           capture_output=True, text=True, timeout=timeout)
        return p.returncode == 0, p.stdout, p.stderr
    except subprocess.TimeoutExpired:
        return False, "", "timeout"
    except Exception as e:
        return False, "", str(e)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def grade_with_verify(commands, setup, verify, expected, sandbox_dir, timeout=10):
    """Run commands, then run verify script, check output against expected."""
    workdir = tempfile.mkdtemp(dir=sandbox_dir)
    try:
        env = {**os.environ, "HOME": workdir, "TMPDIR": workdir}
        if setup:
            subprocess.run(setup, shell=True, cwd=workdir, env=env,
                           capture_output=True, timeout=timeout)
        subprocess.run(commands, shell=True, cwd=workdir, env=env,
                       capture_output=True, timeout=timeout)
        if verify:
            p = subprocess.run(verify, shell=True, cwd=workdir, env=env,
                               capture_output=True, text=True, timeout=timeout)
            if expected:
                return p.stdout.strip() == expected.strip(), p.stdout, p.stderr
            return p.returncode == 0, p.stdout, p.stderr
        return True, "", ""
    except subprocess.TimeoutExpired:
        return False, "", "timeout"
    except Exception as e:
        return False, "", str(e)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--version", type=int, default=1, choices=[1, 2],
                    help="TerminalBench version: 1 or 2")
    ap.add_argument("--data", default="", help="Local JSON file (optional)")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--gpu", default=None)
    ap.add_argument("--out", default="")
    ap.add_argument("--no-exec", action="store_true",
                    help="Skip execution; only generate commands (for environments without a sandbox)")
    ap.add_argument("--sandbox", default="/tmp/tb_sandbox",
                    help="Directory for sandbox execution (created if absent)")
    a = ap.parse_args()

    from vllm import SamplingParams
    llm, tok = load_vllm(a.model, max_model_len=16384)
    sp = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=12288)

    data = load_from_file(a.data) if a.data else load_from_hf(a.version)
    if a.n:
        data = data[:a.n]
    print(f"[terminal_bench_v{a.version}] {len(data)} tasks loaded", flush=True)

    prompts = [make_prompt(tok, ex["task"], thinking=True, system=SYSTEM) for ex in data]
    print(f"[terminal_bench_v{a.version}] generating ...", flush=True)
    outs = llm.generate(prompts, sp)

    if not a.no_exec:
        os.makedirs(a.sandbox, exist_ok=True)

    correct = 0
    records = []
    for ex, o in zip(data, outs):
        pred = o.outputs[0].text
        cmds = extract_bash(pred)
        ok = None
        stdout = stderr = ""
        if not a.no_exec:
            ok, stdout, stderr = grade_with_verify(
                cmds, ex["setup"], ex["verify"], ex["answer"], a.sandbox
            )
            correct += ok
        records.append({"task": ex["task"][:120], "commands": cmds[:300],
                        "correct": ok, "stdout": stdout[:200], "stderr": stderr[:200]})

    acc = correct / max(len(data), 1) if not a.no_exec else None
    if a.no_exec:
        print(f"TerminalBench v{a.version}  n={len(data)}  (generation only, --no-exec set)")
    else:
        print(f"TerminalBench v{a.version}  n={len(data)}  correct={correct}  acc={acc:.4f}")

    if a.out:
        write_results(a.out, {"benchmark": f"terminal_bench_v{a.version}", "model": a.model,
                               "n": len(data), "correct": correct if not a.no_exec else None,
                               "accuracy": acc, "records": records})
    return acc


if __name__ == "__main__":
    main()
