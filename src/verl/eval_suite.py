"""Held-out eval for the dataset-warmup experiments (code4+): score a merged
model on APPS-test + LiveCodeBench + BigCodeBench (unified parquet, graded by the
shared grader). Writes results.tsv + best.json + per-round failures. All three
are disjoint from the training pool (APPS-train).

Usage: python eval_suite.py --model <hf_dir> --round R --out-dir workdir/code4 [--n 150] [--init-from tag]
Selection metric `code_score` = mean(apps, lcb, bcb).

Multi-GPU: generation is DATA-PARALLEL. The parent chat-templates every prompt
(CPU only, no CUDA), splits them round-robin across all visible GPUs, and spawns
one TP=1 vLLM subprocess per GPU (`--dp-worker`). Each worker is its own session
(setsid), so a vLLM/NCCL teardown SIGABRT in one card can't reach the siblings or
the parent. The parent then grades all outputs exactly as before. Round-robin
sharding interleaves apps/lcb/bcb across GPUs so per-shard token load is balanced.
Set the GPU list via CUDA_VISIBLE_DEVICES (or --gpus); 1 GPU => 1 worker.
"""
import os, sys, json, argparse, random, signal, pickle, subprocess, tempfile, glob
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TMPDIR", os.path.join(os.getcwd(), "tmp")); os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# Single source of truth for the code-benchmark generation config, shared with the
# standalone test harness (src/eval/eval_{apps,lcb,bcb}.py). Import it rather
# than re-declaring it here — when the two drift, the per-round validation numbers
# in results.tsv stop being comparable to the final test numbers.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "eval"))
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
from grader import grade
from utils import (CODE_SYS, CODE_MAX_MODEL_LEN, CODE_MAX_TOKENS, CODE_TEMPERATURE,
                   CODE_TOP_P, CODE_TOP_K, CODE_ENABLE_THINKING, code_gen_config)

SYS = CODE_SYS
BCB_PY = os.environ.get("BCB_PYTHON", "path_to_python_env")
DATA = "workdir/datasets"
GEN_MEM_UTIL = float(os.environ.get("EVAL_GPU_MEM_UTIL", "0.85"))
MAX_MODEL_LEN = CODE_MAX_MODEL_LEN
MAX_TOKENS = CODE_MAX_TOKENS

def chat(tok, prompt):
    return tok.apply_chat_template([{"role": "system", "content": SYS},
                                    {"role": "user", "content": prompt}],
                                   tokenize=False, add_generation_prompt=True,
                                   enable_thinking=CODE_ENABLE_THINKING)

def load_split(name, n):
    df = pd.read_parquet(os.path.join(DATA, f"{name}.parquet"))
    if len(df) > n:
        df = df.sample(n, random_state=12345).reset_index(drop=True)
    return df

def grade_split(df, texts, name, max_workers=32):
    pybin = BCB_PY if name == "bcb_test" else sys.executable
    test_types = df["test_type"].tolist()
    specs = [json.loads(t) for t in df["test_json"].tolist()]
    rows = [row for _, row in df.iterrows()]
    def _grade_one(args):
        text, tt, spec = args
        return grade(text, tt, spec, python_bin=pybin, timeout=10)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        results = list(executor.map(_grade_one, zip(texts, test_types, specs)))
    correct = sum(results)
    recs = [{"id": row["id"], "source": row["source"], "difficulty": row["difficulty"],
              "prompt": row["prompt"][:800]}
            for r, row in zip(results, rows) if r < 1.0]
    return correct / max(len(df), 1), recs, len(df)

# ---------------------------------------------------------------------------
# Data-parallel generation
# ---------------------------------------------------------------------------
def dp_worker(model, shard_in, shard_out):
    """Runs inside a per-GPU subprocess. CUDA_VISIBLE_DEVICES is already pinned to
    one card by the parent, so TP=1 uses exactly that GPU."""
    from vllm import LLM, SamplingParams
    shard = pickle.load(open(shard_in, "rb"))  # list of (global_idx, prompt_text)
    llm = LLM(model=model, trust_remote_code=True, tensor_parallel_size=1,
              gpu_memory_utilization=GEN_MEM_UTIL, max_model_len=MAX_MODEL_LEN, enforce_eager=True)
    sp = SamplingParams(temperature=CODE_TEMPERATURE, top_p=CODE_TOP_P,
                        top_k=CODE_TOP_K, max_tokens=MAX_TOKENS)
    outs = llm.generate([p for _, p in shard], sp)
    res = [(idx, o.outputs[0].text) for (idx, _), o in zip(shard, outs)]
    pickle.dump(res, open(shard_out, "wb"))

def generate_dp(model, all_prompts, gpus, dp_dir=None, dir_note=None):
    """Round-robin split all_prompts across `gpus`, one TP=1 vLLM subprocess per GPU.
    Returns a list of output texts aligned to all_prompts.

    `dp_dir` resumes a previous (partly failed) generation from its shard directory:
    out_*.pkl records are (global_idx, text), so surviving shards are adopted as-is and
    only the still-missing indices are re-sharded across `gpus`. Prompts in the stored
    in_*.pkl are checked against the freshly built ones — a mismatch means the model or
    dataset changed, and resuming would silently mix two models' generations."""
    n = len(all_prompts)
    tmp = dp_dir or tempfile.mkdtemp(prefix="evaldp_", dir=os.environ.get("TMPDIR", "/tmp"))
    if dir_note:  # so a caller (run_round_mix.sh) can retry a half-failed eval
        open(dir_note, "w").write(tmp + "\n")
    texts = [None] * n
    tag = ""
    if dp_dir:
        os.makedirs(tmp, exist_ok=True)
        for f in sorted(glob.glob(os.path.join(tmp, "in_*.pkl"))):
            for idx, p in pickle.load(open(f, "rb")):
                if idx >= n or all_prompts[idx] != p:
                    raise RuntimeError(f"--dp-dir {tmp} does not match this run's prompts "
                                       f"(mismatch at global idx {idx} in {os.path.basename(f)}); "
                                       f"refusing to resume")
        for f in sorted(glob.glob(os.path.join(tmp, "out_*.pkl"))):
            for idx, txt in pickle.load(open(f, "rb")):
                if idx < n:
                    texts[idx] = txt
        done = sum(t is not None for t in texts)
        print(f"[eval] resume from {tmp}: {done}/{n} prompts already generated, "
              f"{n - done} to go", flush=True)
        if done == n:
            return texts
        # fresh shard names so the adopted out_*.pkl are never clobbered
        k = 1
        while glob.glob(os.path.join(tmp, f"*_r{k}_*.pkl")):
            k += 1
        tag = f"r{k}_"
    todo = [i for i, t in enumerate(texts) if t is None]
    ngpu = len(gpus)
    procs = []
    for w, gpu in enumerate(gpus):
        idxs = todo[w::ngpu]  # round-robin -> balanced token load per shard
        if not idxs:
            continue
        shard_in = os.path.join(tmp, f"in_{tag}{w}.pkl"); shard_out = os.path.join(tmp, f"out_{tag}{w}.pkl")
        pickle.dump([(i, all_prompts[i]) for i in idxs], open(shard_in, "wb"))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
        cmd = [sys.executable, os.path.abspath(__file__), "--dp-worker",
               "--model", model, "--shard-in", shard_in, "--shard-out", shard_out]
        # start_new_session=True: contain any teardown SIGABRT to the worker's own session.
        print(f"[eval] launching DP worker {w} on GPU {gpu} ({len(idxs)} prompts) "
              f"-> {os.path.basename(shard_out)}", flush=True)
        procs.append((subprocess.Popen(cmd, env=env, start_new_session=True), shard_out))
    print(f"[eval] shard dir: {tmp}  (resume with --dp-dir {tmp})", flush=True)
    failed = []
    for p, shard_out in procs:
        p.wait()
        if not os.path.exists(shard_out):
            failed.append(shard_out); continue
        for idx, txt in pickle.load(open(shard_out, "rb")):
            texts[idx] = txt
    if failed or any(t is None for t in texts):
        raise RuntimeError(f"DP generation failed: {len(failed)} worker(s) produced no output "
                           f"({[t is None for t in texts].count(True)} prompts unfilled). "
                           f"Finished shards are kept — rerun with --dp-dir {tmp} to regenerate "
                           f"only the missing prompts.")
    return texts

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--round", type=int)
    ap.add_argument("--out-dir", default="workdir/code4")
    ap.add_argument("--apps-n", type=int, default=1000,
                    help="Fixed-seed sample size for APPS-test (5000 total); LCB and BCB always use full set")
    ap.add_argument("--init-from", default="?")
    ap.add_argument("--gpus", default=None,
                    help="Comma-separated GPU ids for data-parallel gen; default = CUDA_VISIBLE_DEVICES")
    ap.add_argument("--dp-dir", default=None,
                    help="Reuse this shard dir (tmp/evaldp_*): adopt finished out_*.pkl and only "
                         "regenerate the missing prompts. Use to recover an eval where one DP "
                         "worker died (e.g. vLLM startup OOM) after the others succeeded.")
    # internal DP worker mode
    ap.add_argument("--dp-worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--shard-in", help=argparse.SUPPRESS)
    ap.add_argument("--shard-out", help=argparse.SUPPRESS)
    a = ap.parse_args()

    if a.dp_worker:
        dp_worker(a.model, a.shard_in, a.shard_out)
        return

    assert a.round is not None, "--round is required"
    os.makedirs(a.out_dir, exist_ok=True)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)

    gpu_str = a.gpus if a.gpus is not None else os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    gpus = [g for g in gpu_str.split(",") if g != ""]
    print(f"[eval] BCB_PYTHON={BCB_PY}", flush=True)
    print(f"[eval] gen config: {code_gen_config()}", flush=True)
    print(f"[eval] data-parallel over GPUs {gpus}", flush=True)

    # Load all datasets
    apps_df = load_split("apps_test", a.apps_n)
    lcb_df  = load_split("lcb_test",  9999)
    bcb_df  = load_split("bcb_test",  9999)

    # Chat-template every prompt (CPU only), concatenate, DP-generate, then slice back.
    apps_p = [chat(tok, p) for p in apps_df["prompt"].tolist()]
    lcb_p  = [chat(tok, p) for p in lcb_df["prompt"].tolist()]
    bcb_p  = [chat(tok, p) for p in bcb_df["prompt"].tolist()]
    na, nl, nb = len(apps_p), len(lcb_p), len(bcb_p)
    print(f"[eval] generating apps={na} lcb={nl} bcb={nb} across {len(gpus)} GPU(s)...", flush=True)
    rd = os.path.join(a.out_dir, "rounds", f"round_{a.round:02d}")
    os.makedirs(rd, exist_ok=True)
    texts = generate_dp(a.model, apps_p + lcb_p + bcb_p, gpus, dp_dir=a.dp_dir,
                        dir_note=os.path.join(rd, "dp_dir.txt"))
    apps_t, lcb_t, bcb_t = texts[:na], texts[na:na+nl], texts[na+nl:]

    # Ignore SIGTERM during grading — platform watchdog kills after GPU goes idle
    signal.signal(signal.SIGTERM, signal.SIG_IGN)

    # Grade all three benchmarks (parallel threads, 32 workers — finishes in <6min)
    print("[eval] grading APPS...", flush=True)
    apps_score, apps_fails, apps_n = grade_split(apps_df, apps_t, "apps_test")
    print("[eval] grading LCB...", flush=True)
    lcb_score,  lcb_fails,  lcb_n  = grade_split(lcb_df,  lcb_t,  "lcb_test")
    print("[eval] grading BCB...", flush=True)
    bcb_score,  bcb_fails,  bcb_n  = grade_split(bcb_df,  bcb_t,  "bcb_test")
    code_score = (apps_score + lcb_score + bcb_score) / 3

    # Write per-benchmark test failures so the teacher (Claude Code) can analyse weak spots.
    # Prompts are truncated to 800 chars — enough to identify problem type, no ground truth.
    failures = {
        "apps": {"n_eval": apps_n, "n_failures": len(apps_fails), "problems": apps_fails},
        "lcb":  {"n_eval": lcb_n,  "n_failures": len(lcb_fails),  "problems": lcb_fails},
        "bcb":  {"n_eval": bcb_n,  "n_failures": len(bcb_fails),  "problems": bcb_fails},
    }
    json.dump(failures, open(os.path.join(rd, "failures.json"), "w"), indent=2, ensure_ascii=False)
    print(f"[failures] apps={len(apps_fails)}/{apps_n} lcb={len(lcb_fails)}/{lcb_n} "
          f"bcb={len(bcb_fails)}/{bcb_n} → {rd}/failures.json", flush=True)

    bpath = os.path.join(a.out_dir, "best.json")
    best = json.load(open(bpath)) if os.path.exists(bpath) else {"round": -1, "code_score": -1.0}
    status = "discard"
    if code_score > best["code_score"]:
        status = "best"
        best = {"round": a.round, "code_score": code_score,
                "apps": apps_score, "lcb": lcb_score, "bcb": bcb_score}
        json.dump(best, open(bpath, "w"), indent=2)

    os.makedirs(a.out_dir, exist_ok=True)
    rt = os.path.join(a.out_dir, "results.tsv")
    new = not os.path.exists(rt)
    cols = ["round", "apps", "lcb", "bcb", "code_score", "init_from", "status", "best_round"]
    with open(rt, "a") as fh:
        if new: fh.write("\t".join(cols) + "\n")
        fh.write("\t".join(str(x) for x in [
            a.round, f"{apps_score:.4f}", f"{lcb_score:.4f}", f"{bcb_score:.4f}",
            f"{code_score:.4f}", a.init_from, status, best["round"]]) + "\n")
    print(f"EVAL round={a.round} apps={apps_score:.4f} lcb={lcb_score:.4f} bcb={bcb_score:.4f} "
          f"code_score={code_score:.4f} status={status} "
          f"(best=round {best['round']} @ {best['code_score']:.4f})", flush=True)

if __name__ == "__main__":
    main()
