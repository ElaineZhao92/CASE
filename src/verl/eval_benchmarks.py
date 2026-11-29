"""Multi-benchmark eval + keep-best for the VERL teacher loop.

After a round, load the merged HF model in vLLM and score it on THREE public
benchmarks the student never trained on and the teacher never authored from
(no contamination — training data is only my authored problems):
  - HumanEval (164)          : code, check(candidate) harness
  - MBPP sanitized test (200): code, assert test_list
  - GSM8K (200)              : math (cross-domain transfer / forgetting check)
Also samples the round's own problems -> failures.json (teacher input).

Keep-best: selection score = mean(humaneval, mbpp) (the trained domain). Maintains
best.json + a best_model symlink. The driver branches the next round from best,
so a non-improving round is discarded rather than continued on a worse path.

Usage: python eval_benchmarks.py --model <hf_dir> --round R --out-dir workdir/code3
"""
import os, sys, json, argparse, re
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TMPDIR", os.path.join(os.getcwd(), "tmp")); os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reward_code import _last_code_block, _run

CODE_SYS = ("You are an expert Python programmer. Reason briefly, then put your FINAL "
            "solution in a single ```python ... ``` block defining exactly the "
            "requested function.")
MATH_SYS = ("You are a precise mathematician. Reason step by step, then give your final "
            "answer as \\boxed{answer}.")

# ----------------------------------------------------------------- grading
def grade_code_assert(text, tests):
    code = _last_code_block(text)
    if not code.strip():
        return 0.0
    return 1.0 if _run(code + "\n\n" + tests + "\n\nprint('ALL_TESTS_PASSED')\n") else 0.0

def grade_humaneval(text, test_src, entry_point):
    code = _last_code_block(text)
    if not code.strip():
        return 0.0
    script = code + "\n\n" + test_src + f"\n\ncheck({entry_point})\nprint('ALL_TESTS_PASSED')\n"
    return 1.0 if _run(script) else 0.0

def _num(s):
    s = s.replace(",", "").replace("$", "").strip()
    m = re.findall(r"-?\d+\.?\d*", s)
    return m[-1] if m else None

def grade_gsm8k(text, gold):
    b = re.findall(r"\\boxed\{([^}]*)\}", text)
    pred = _num(b[-1]) if b else None
    if pred is None:
        # last number in the response
        pred = _num(text.split("####")[-1]) if "####" in text else _num(text[-120:])
    if pred is None:
        return 0.0
    try:
        return 1.0 if abs(float(pred) - float(gold)) < 1e-4 else 0.0
    except ValueError:
        return 1.0 if pred == gold else 0.0

# ----------------------------------------------------------------- datasets
def _entry_point(code):
    m = re.search(r"def\s+(\w+)\s*\(", code or ""); return m.group(1) if m else "solve"

def load_humaneval():
    from datasets import load_dataset
    ds = load_dataset("openai/openai_humaneval", split="test")
    return [{"prompt": ex["prompt"], "test": ex["test"], "entry_point": ex["entry_point"]} for ex in ds]

def load_mbpp(n):
    from datasets import load_dataset
    ds = load_dataset("google-research-datasets/mbpp", "sanitized")["test"]
    out = []
    for ex in ds:
        code = ex.get("code") or ""; tl = "\n".join(ex.get("test_list") or [])
        setup = ex.get("test_setup_code") or "\n".join(ex.get("test_imports") or [])
        if code and tl:
            out.append({"problem": ex.get("prompt") or ex.get("text", ""),
                        "entry_point": _entry_point(code), "tests": (setup + "\n" + tl).strip()})
        if len(out) >= n: break
    return out

def load_gsm8k(n):
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test")
    return [{"q": ex["question"], "a": ex["answer"].split("####")[-1].strip().replace(",", "")}
            for ex in list(ds)[:n]]

def chat(tok, sys, user):
    return tok.apply_chat_template([{"role": "system", "content": sys},
                                    {"role": "user", "content": user}],
                                   tokenize=False, add_generation_prompt=True, enable_thinking=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--out-dir", default="workdir/code3")
    ap.add_argument("--mbpp-n", type=int, default=200)
    ap.add_argument("--gsm8k-n", type=int, default=200)
    ap.add_argument("--group", type=int, default=4)
    ap.add_argument("--init-from", default="?")
    args = ap.parse_args()
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    llm = LLM(model=args.model, trust_remote_code=True, tensor_parallel_size=1,
              gpu_memory_utilization=0.6, max_model_len=16384, enforce_eager=True)
    greedy_code = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=12288)
    greedy_math = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=12288)

    # --- HumanEval ---
    he = load_humaneval()
    outs = llm.generate([chat(tok, CODE_SYS, t["prompt"]) for t in he], greedy_code)
    he_pass = sum(grade_humaneval(o.outputs[0].text, t["test"], t["entry_point"]) for o, t in zip(outs, he)) / len(he)
    # --- MBPP ---
    mb = load_mbpp(args.mbpp_n)
    outs = llm.generate([chat(tok, CODE_SYS, f"{t['problem']}\n\nImplement the function `{t['entry_point']}`.") for t in mb], greedy_code)
    mb_pass = sum(grade_code_assert(o.outputs[0].text, t["tests"]) for o, t in zip(outs, mb)) / len(mb)
    # --- GSM8K (transfer) ---
    gs = load_gsm8k(args.gsm8k_n)
    outs = llm.generate([chat(tok, MATH_SYS, t["q"]) for t in gs], greedy_math)
    gs_pass = sum(grade_gsm8k(o.outputs[0].text, t["a"]) for o, t in zip(outs, gs)) / len(gs)

    code_score = (he_pass + mb_pass) / 2  # selection metric (trained domain)

    # --- round problems -> failures.json + train-side avg reward ---
    rp = os.path.join(args.out_dir, "rounds", f"round_{args.round:02d}", "teacher_problems.json")
    failures, avg_reward = [], None
    if os.path.exists(rp):
        probs = json.load(open(rp))
        outs = llm.generate([chat(tok, CODE_SYS, f"{p['problem']}\n\nImplement the function `{p['entry_point']}`.") for p in probs],
                            SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=12288, n=args.group))
        rs_all = []
        for p, o in zip(probs, outs):
            rs = [grade_code_assert(c.text, p["tests"]) for c in o.outputs]; rs_all += rs
            pr = sum(rs) / len(rs)
            if pr < 1.0:
                wrong = next((c.text for c, r in zip(o.outputs, rs) if r < 1.0), "")
                failures.append({"problem": p["problem"], "entry_point": p["entry_point"],
                                 "tests": p["tests"], "pass_rate": pr, "sample_wrong_answer": wrong[:1500]})
        avg_reward = sum(rs_all) / max(len(rs_all), 1)
        failures.sort(key=lambda r: r["pass_rate"])
        json.dump(failures, open(os.path.join(args.out_dir, "rounds", f"round_{args.round:02d}", "failures.json"), "w"),
                  indent=2, ensure_ascii=False)

    # --- keep-best ---
    bpath = os.path.join(args.out_dir, "best.json")
    best = json.load(open(bpath)) if os.path.exists(bpath) else {"round": -1, "code_score": -1.0}
    status = "discard"
    if code_score > best["code_score"]:
        status = "best"
        best = {"round": args.round, "code_score": code_score, "humaneval": he_pass,
                "mbpp": mb_pass, "gsm8k": gs_pass}
        json.dump(best, open(bpath, "w"), indent=2)

    # --- rich results.tsv ---
    rt = os.path.join(args.out_dir, "results.tsv")
    new = not os.path.exists(rt)
    cols = ["round", "humaneval", "mbpp", "gsm8k", "code_score", "train_avg_reward",
            "n_failures", "init_from", "status", "best_round"]
    with open(rt, "a") as fh:
        if new: fh.write("\t".join(cols) + "\n")
        fh.write("\t".join(str(x) for x in [
            args.round, f"{he_pass:.4f}", f"{mb_pass:.4f}", f"{gs_pass:.4f}", f"{code_score:.4f}",
            (round(avg_reward, 4) if avg_reward is not None else ""), len(failures),
            args.init_from, status, best["round"]]) + "\n")
    print(f"EVAL round={args.round} humaneval={he_pass:.4f} mbpp={mb_pass:.4f} gsm8k={gs_pass:.4f} "
          f"code_score={code_score:.4f} status={status} (best=round {best['round']} @ {best['code_score']:.4f}) "
          f"failures={len(failures)}", flush=True)

if __name__ == "__main__":
    main()
