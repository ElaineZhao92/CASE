"""Evolving-pool round builder for the teacher loop.

Round 0: use ALL problems from --pools (e.g. apps_train, 5000 problems) without
model scoring. Save as workdir/{exp}/active_pool.parquet.

Round R > 0: load active_pool, score every problem with the current model
(k = --samples rollouts), filter to keep only 0 < pass_rate < 1 (problems with
a real learning signal — not mastered, not impossible), add Claude-authored problems
from --claude-json, update active_pool, write train.parquet.

This implements an evolving dataset: problems the model has fully mastered
(pass_rate == 1) and those it cannot solve at all (pass_rate == 0) are pruned;
Claude's targeted problems are added fresh each round.
"""
import os, sys, json, argparse
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TMPDIR", os.path.join(os.getcwd(), "tmp"))
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
from grader import grade, bcb_python

# BCB (unittest) problems are graded under the bcb conda env so pool-building /
# grounding matches eval_suite.py and reward_general.py. Resolved per-process
# (robust to env not propagating to shard subprocesses). test_type=="unittest"
# <=> bcb, exclusively; apps (stdin) / lcb (stdin|functional) keep using train.
BCB_PY = bcb_python(sys.executable)

def _pybin_for(test_type):
    return BCB_PY if test_type == "unittest" else sys.executable

SYS = ("You are an expert competitive programmer. "
       "Please think step by step and give your final answer inside <answer>...</answer> tags. "
       "The answer must contain a complete, self-contained Python program "
       "in a single ```python ... ``` block. "
       "If the problem uses standard input, read from stdin and print to stdout.")
DATA = "workdir/datasets"

def chat(tok, prompt):
    return tok.apply_chat_template([{"role": "system", "content": SYS},
                                    {"role": "user", "content": prompt}],
                                   tokenize=False, add_generation_prompt=True, enable_thinking=True)

def safe_chat(tok, prompt, max_total):
    formatted = chat(tok, prompt)
    ids = tok.encode(formatted)
    if len(ids) <= max_total:
        return formatted
    user_ids = tok.encode(prompt)
    overhead = len(ids) - len(user_ids)
    keep = max(64, max_total - overhead)
    truncated = tok.decode(tok.encode(prompt)[:keep])
    return chat(tok, truncated)

def _score_shard(args):
    """Score a chunk of pool problems on one GPU. Runs in a fresh spawned subprocess."""
    gpu_id, model_path, prompts, rows_data, samples = args
    # Set device BEFORE any CUDA import so vLLM sees exactly one GPU.
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    from vllm import LLM, SamplingParams
    _dir = os.path.dirname(os.path.abspath(__file__))
    if _dir not in sys.path:
        sys.path.insert(0, _dir)
    from grader import grade as _grade
    llm = LLM(model=model_path, trust_remote_code=True, tensor_parallel_size=1,
              gpu_memory_utilization=0.6, max_model_len=12288, enforce_eager=True)
    sp = SamplingParams(temperature=0.8, max_tokens=8192, n=samples)
    outs = llm.generate(prompts, sp)
    del llm
    result = []
    for o, r in zip(outs, rows_data):
        spec = json.loads(r["test_json"])
        rs = [_grade(c.text, r["test_type"], spec, python_bin=_pybin_for(r["test_type"]), timeout=8)
              for c in o.outputs]
        result.append((sum(rs) / len(rs), r))
    return result


def row_for_train(r, tok=None, max_tokens=None):
    gt = json.dumps({"test_type": r["test_type"], "test_json": r["test_json"]})
    prompt_text = r["prompt"]
    if tok is not None and max_tokens is not None:
        formatted = chat(tok, prompt_text)
        ids = tok.encode(formatted)
        if len(ids) > max_tokens:
            overhead = len(ids) - len(tok.encode(prompt_text))
            keep = max(64, max_tokens - overhead)
            prompt_text = tok.decode(tok.encode(prompt_text)[:keep])
    return {"data_source": r["source"],
            "prompt": [{"role": "system", "content": SYS},
                       {"role": "user", "content": prompt_text}],
            "ability": "code",
            "reward_model": {"style": "rule", "ground_truth": gt},
            "extra_info": {"id": r["id"], "difficulty": r["difficulty"]}}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--out-dir", default="workdir/code4")
    ap.add_argument("--model", required=True)
    ap.add_argument("--samples", type=int, default=8,
                    help="Rollout samples per problem for scoring (rounds > 0)")
    ap.add_argument("--pools", default="apps_train",
                    help="Comma-separated parquet names in workdir/datasets/ used to seed round 0")
    ap.add_argument("--max-train-prompt", type=int, default=4096)
    ap.add_argument("--claude-json", default="")
    ap.add_argument("--scoring-gpus", default="",
                    help="Comma-separated GPU IDs for parallel scoring (e.g. 0,1,2,3); "
                         "default: single GPU from CUDA_VISIBLE_DEVICES")
    ap.add_argument("--filter-mode",
                    choices=["signal", "keep-all-wrong", "no-filter", "grpo", "grpo-filter"],
                    default="signal",
                    help="Filtering ablation for the scored pool (rounds > 0). "
                         "'signal' (default): keep 0 < pass_rate < 1, prune BOTH mastered "
                         "(pr==1) and impossible (pr==0). 'keep-all-wrong': keep pass_rate < 1, "
                         "prune only mastered (pr==1) and RETAIN all-wrong (pr==0) problems. "
                         "'no-filter': no scoring/filtering — train on the entire accumulated "
                         "pool (initial APPS + all Claude problems). Skips the vLLM rollout step. "
                         "'grpo': no scoring, no Claude problems — train on the original "
                         "APPS pool only, every round. Pure GRPO baseline without the "
                         "teacher/problem-authoring loop. "
                         "'grpo-filter': no Claude problems (pool stays APPS-only, like 'grpo'), "
                         "but DOES score+curriculum-filter the APPS pool each round using the "
                         "'signal' rule (keep 0 < pass_rate < 1). Isolates the effect of "
                         "curriculum filtering alone, without teacher-authored problems.")
    a = ap.parse_args()

    FULL_POOL  = os.path.join(a.out_dir, "full_pool.parquet")   # grows only
    ACTIVE_POOL = os.path.join(a.out_dir, "active_pool.parquet")  # this round's train set
    rd = os.path.join(a.out_dir, "rounds", f"round_{a.round:02d}")
    os.makedirs(rd, exist_ok=True)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)

    # ------------------------------------------------------------------ round 0
    if a.round == 0:
        pool = pd.concat([pd.read_parquet(os.path.join(DATA, f"{p}.parquet"))
                          for p in a.pools.split(",")], ignore_index=True)
        pool.to_parquet(FULL_POOL)
        pool.to_parquet(ACTIVE_POOL)
        print(f"round 0: initialized full_pool + active_pool with {len(pool)} problems "
              f"from [{a.pools}] — no model scoring", flush=True)

    # ------------------------------------------------------------------ round R > 0
    else:
        # Score from full_pool (all historical problems); fall back to active_pool
        # for experiments that started before full_pool was introduced.
        if os.path.exists(FULL_POOL):
            pool = pd.read_parquet(FULL_POOL)
        else:
            pool = pd.read_parquet(ACTIVE_POOL)
            print(f"[warn] full_pool.parquet not found; using active_pool.parquet "
                  f"as full pool (legacy mode)", flush=True)
        if a.filter_mode in ("no-filter", "grpo"):
            # No scoring/filtering: train on the full pool as-is.
            # no-filter:  includes accumulated Claude problems from prior rounds.
            # grpo:  Claude problems are suppressed below; pool stays APPS-only.
            survivors_df = pool.reset_index(drop=True)
            print(f"[filter mode={a.filter_mode}] no scoring; using ALL {len(survivors_df)} "
                  f"full-pool problems", flush=True)
        else:
            # signal / keep-all-wrong / grpo-filter all score the pool below.
            # grpo-filter scores the (Claude-free) APPS pool and applies the 'signal'
            # keep-rule (0 < pr < 1); Claude problems are suppressed further down.
            print(f"round {a.round}: scoring {len(pool)} full-pool problems "
                  f"with k={a.samples} …", flush=True)

            max_prompt_tokens = 12288 - 8192
            prompts = [safe_chat(tok, str(r["prompt"]), max_prompt_tokens)
                       for _, r in pool.iterrows()]

            scoring_gpus = [g.strip() for g in a.scoring_gpus.split(",")] if a.scoring_gpus else []
            n_gpus = len(scoring_gpus)

            if n_gpus <= 1:
                # ---- single-GPU path (original behaviour) ----
                from vllm import LLM, SamplingParams
                llm = LLM(model=a.model, trust_remote_code=True, tensor_parallel_size=1,
                          gpu_memory_utilization=0.6, max_model_len=12288, enforce_eager=True)
                sp = SamplingParams(temperature=0.8, max_tokens=8192, n=a.samples)
                outs = llm.generate(prompts, sp)
                del llm  # free VRAM before GRPO training starts
                scored = []
                for o, (_, r) in zip(outs, pool.iterrows()):
                    spec = json.loads(r["test_json"])
                    rs = [grade(c.text, r["test_type"], spec,
                                python_bin=_pybin_for(r["test_type"]), timeout=8) for c in o.outputs]
                    scored.append((sum(rs) / len(rs), r))
            else:
                # ---- parallel multi-GPU path ----
                # Distribute problems ROUND-ROBIN (strided) rather than in contiguous
                # blocks. The pool is a concat of datasets whose problems are ordered
                # (roughly by difficulty/id), so contiguous chunks give one GPU a cluster
                # of hard problems (long inference) while another gets easy ones and idles.
                # Strided assignment (prompts[i::n_gpus]) hands each GPU a stratified slice
                # across the whole ordering, so per-GPU difficulty — and thus runtime — is
                # roughly balanced. Result order is irrelevant (scored is filtered by pass_rate).
                rows_data = [r.to_dict() for _, r in pool.iterrows()]
                shard_args = [
                    (scoring_gpus[i], a.model,
                     prompts[i::n_gpus],
                     rows_data[i::n_gpus],
                     a.samples)
                    for i in range(n_gpus) if i < len(prompts)
                ]
                print(f"  [filter] parallel scoring: {len(shard_args)} shards on "
                      f"GPUs {scoring_gpus}", flush=True)
                # Use subprocess.Popen to run each shard as a fully independent process.
                # multiprocessing.Pool marks its workers as daemon processes, which prevents
                # vLLM from spawning its own EngineCore children inside each worker.
                # subprocess.Popen creates non-daemon processes and avoids this constraint.
                import subprocess, pickle, tempfile
                _this_dir = os.path.dirname(os.path.abspath(__file__))
                _runner = os.path.join(_this_dir, "_shard_runner.py")
                # Always write fresh: vLLM's spawn-based EngineCore requires the main
                # script to be fully bootstrapped before spawning children, which means
                # ALL executable code must be inside `if __name__ == '__main__':`.
                with open(_runner, "w") as _f:
                    _f.write(
                        "import sys, pickle, os\n"
                        "if __name__ == '__main__':\n"
                        "    args_file, result_file = sys.argv[1], sys.argv[2]\n"
                        "    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\n"
                        "    from make_round_dataset import _score_shard\n"
                        "    args = pickle.load(open(args_file, 'rb'))\n"
                        "    result = _score_shard(args)\n"
                        "    pickle.dump(result, open(result_file, 'wb'))\n"
                    )
                _procs = []
                for _sa in shard_args:
                    _af = tempfile.mktemp(suffix="_shard_args.pkl")
                    _rf = tempfile.mktemp(suffix="_shard_result.pkl")
                    with open(_af, "wb") as _f:
                        pickle.dump(_sa, _f)
                    _env = os.environ.copy()
                    _p = subprocess.Popen([sys.executable, _runner, _af, _rf], env=_env)
                    _procs.append((_p, _af, _rf))
                    print(f"    launched shard GPU={_sa[0]} pid={_p.pid}", flush=True)
                parts = []
                for _p, _af, _rf in _procs:
                    _p.wait()
                    if _p.returncode != 0:
                        raise RuntimeError(f"shard subprocess pid={_p.pid} failed (rc={_p.returncode})")
                    parts.append(pickle.load(open(_rf, "rb")))
                    os.unlink(_af); os.unlink(_rf)
                scored = [item for part in parts for item in part]

            n_all_right = sum(1 for pr, _ in scored if pr >= 1.0)
            n_all_wrong = sum(1 for pr, _ in scored if pr <= 0.0)
            # Filtering ablation: always prune mastered (pr==1); whether we also prune
            # impossible (pr==0) depends on --filter-mode.
            #   signal          -> keep 0 < pr < 1  (prune all-right AND all-wrong)
            #   keep-all-wrong  -> keep     pr < 1  (prune all-right, KEEP all-wrong)
            if a.filter_mode == "keep-all-wrong":
                survivors = [(pr, r) for pr, r in scored if pr < 1.0]
                print(f"[filter mode=keep-all-wrong] pool={len(scored)} → survivors={len(survivors)} "
                      f"(pruned: mastered={n_all_right}; RETAINED impossible={n_all_wrong})", flush=True)
            else:
                survivors = [(pr, r) for pr, r in scored if 0.0 < pr < 1.0]
                print(f"[filter mode={a.filter_mode}] pool={len(scored)} → survivors={len(survivors)} "
                      f"(pruned: mastered={n_all_right}, impossible={n_all_wrong})", flush=True)

            survivors_df = pd.DataFrame([r for _, r in survivors]).reset_index(drop=True)

        # Add Claude-authored problems for this round:
        #   - append to full_pool (so they are re-scored in future rounds)
        #   - include in train set immediately (no need to wait for next round)
        # grpo / grpo-filter skip Claude problems entirely — pool stays fixed at raw APPS.
        claude_df = pd.DataFrame()
        if a.filter_mode not in ("grpo", "grpo-filter") and a.claude_json and os.path.exists(a.claude_json):
            claude_rows = []
            for i, p in enumerate(json.load(open(a.claude_json))):
                ep = p["entry_point"]
                # Pass through each problem's native test_type/test_json (stdin/functional/
                # unittest/assert). Fall back to the legacy assert-only shape ({tests}).
                test_type = p.get("test_type")
                if test_type and "test_json" in p:
                    tj = p["test_json"]
                    test_json = tj if isinstance(tj, str) else json.dumps(tj)
                else:
                    test_type = "assert"
                    test_json = json.dumps({"tests": p["tests"], "entry_point": ep})
                # stdin problems are full programs; functional/assert/unittest call a fn.
                if test_type in ("stdin", "unittest"):
                    prompt = p["problem"]
                else:
                    prompt = f"{p['problem']}\n\nImplement the function `{ep}`."
                claude_rows.append({
                    "id":         f"claude/r{a.round}/{i:03d}_{ep}",   # index -> unique id
                    "source":     "claude",
                    "difficulty": str(p.get("difficulty", "claude")),
                    "prompt":     prompt,
                    "test_type":  test_type,
                    "test_json":  test_json,
                })
            claude_df = pd.DataFrame(claude_rows)

        # Save expanded full_pool (never shrinks).
        full_pool_updated = pd.concat([pool, claude_df], ignore_index=True) if len(claude_df) else pool
        full_pool_updated.to_parquet(FULL_POOL)

        # Training pool = survivors + new Claude problems.
        train_pool = pd.concat([survivors_df, claude_df], ignore_index=True) if len(claude_df) else survivors_df
        train_pool.to_parquet(ACTIVE_POOL)  # snapshot of this round's train set
        if len(claude_df):
            print(f"added {len(claude_df)} Claude problems to full_pool "
                  f"(now {len(full_pool_updated)}); train_pool={len(train_pool)}", flush=True)

        pool = train_pool

    # ------------------------------------------------------------------ write train.parquet
    train_rows = [row_for_train(r, tok=tok, max_tokens=a.max_train_prompt)
                  for _, r in pool.iterrows()]
    d = os.path.join(a.out_dir, "verl_data", f"round_{a.round:02d}")
    os.makedirs(d, exist_ok=True)
    pd.DataFrame(train_rows).to_parquet(os.path.join(d, "train.parquet"))

    info = [{"id": r["id"], "difficulty": r["difficulty"]} for _, r in pool.iterrows()]
    json.dump(info, open(os.path.join(rd, "selected.json"), "w"), indent=2)
    print(f"round {a.round}: wrote {len(train_rows)} training problems → "
          f"{d}/train.parquet", flush=True)

if __name__ == "__main__":
    main()
