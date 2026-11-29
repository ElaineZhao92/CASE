"""Evaluate a LOCAL model on the same benchmarks as eval_api.py.

Datasets / prompts / graders are imported verbatim from eval_api.py — the only
thing swapped is generation: concurrent HTTP calls become one offline vLLM
engine running the weights on this box. Whatever is registered in that file's
BENCHMARKS is runnable here without further wiring:

  code  apps, lcb, bcb,               (parquet in workdir/datasets/)
        codecontest                    (workdir/datasets/code_contests/)
  math  gsm8k, math500,               (math500/aime/hmmt fall back to a
        aime24, aime25,                HuggingFace download when the matching
        hmmt25, hmmt26                 parquet is not in workdir/datasets/)
  finance finreason

CodeContests is the odd one: it is graded stdin/stdout like APPS but ships a
median of 203 test cases per problem, so eval_api.load_codecontest grades a
20-case subset by default and takes three env knobs (CODECONTEST_SPLIT,
CODECONTEST_MAX_TESTS, CODECONTEST_TIMEOUT) the argparse interface has no room
for. 20 cases x 10s each is also a lot of sandboxed subprocesses per problem —
raise --grade-workers (32 is what the standalone eval_codecontest.py uses)
unless the box is busy. See eval_codecontest.py for what the numbers mean; in
particular the harness ceiling is ~0.81, not 1.0.

The script is model-family agnostic: gpt-oss (20b / 120b), Llama-3.1-Instruct,
Llama-4-Scout, the Qwen3.5 students and any other local checkpoint all go
through the same path. Four things are detected per checkpoint — the harmony
channel format, whether the chat template opens a reasoning block (see below),
whether the checkpoint carries a vision tower, and how much VRAM its weights
need (see `plan_gpu_mem`).

Extras that only make sense locally:
  * several benchmarks per engine load (`--benchmark apps,lcb,gsm8k` or `all`),
    so the 2-4 min model load is paid once;
  * reasoning-aware decoding, so the grader never sees the scratchpad;
  * per-request token budgets, so an over-long prompt is reported instead of
    aborting the whole run.

Separating reasoning from the answer
  The server-side API (eval_api.py) returns only the final answer in
  `message.content`; offline we get the raw completion and must do that
  ourselves. Otherwise the grader sees reasoning and answer glued together, and
  since it extracts the *first* <answer> (gsm8k) it happily scores a draft
  solution from the scratchpad. Two formats show up:

  harmony (gpt-oss)  the reply is split into named channels
      <|channel|>analysis<|message|>...reasoning...<|end|>
      <|start|>assistant<|channel|>final<|message|>...answer...<|return|>
  so we decode with skip_special_tokens=False and keep the last `final` channel.

  <think> (Qwen3.5, and any template that opens one)  the template ends the
  prompt with a bare `<think>`, so the completion *starts inside* the block and
  only the closing `</think>` is emitted. The answer is whatever follows the
  last one; no closing tag means the budget ran out mid-thought (scored 0, and
  counted separately as `no_final_answer`).

  Models without either — Llama-3.1/4-Instruct, base checkpoints — are
  untouched: the whole completion is the answer.

Multimodal checkpoints (Llama-4)
  Llama-4-Scout is a `Llama4ForConditionalGeneration`, so vLLM loads it as a
  vision-language model and by default reserves encoder-cache VRAM for up to
  999 images per prompt. Every benchmark here is text-only, so the image limit
  is pinned to 0 — the vision tower still loads, but nothing is reserved for
  inputs we never send.

Usage:
  P=path_to_python_env

  # gpt-oss-20b on one GPU, all code benchmarks, 200 problems each
  GPU=4 $P src/eval/eval_local.py \
      --model workdir/verl_data/gpt-oss-20b \
      --benchmark apps,lcb,bcb --n 200 --out-dir workdir/eval_local/gpt-oss-20b

  # single benchmark, explicit output file
  $P src/eval/eval_local.py --model workdir/verl_data/gpt-oss-20b \
      --benchmark gsm8k --n 500 --gpu 4 --out results/gsm8k_gptoss_20b.json

  # gpt-oss-120b: 61 GiB of mxfp4 weights, so either 2-way tensor parallel ...
  $P src/eval/eval_local.py --model workdir/verl_data/gpt-oss-120b \
      --benchmark all --gpu 4,5 --out-dir workdir/eval_local/gpt-oss-120b
  # ... or a whole 80GB card to itself (the 0.55 default leaves no room)
  $P src/eval/eval_local.py --model workdir/verl_data/gpt-oss-120b \
      --benchmark apps --gpu 4 --gpu-mem 0.95 --max-num-seqs 16

  # Llama-3.1-8B-Instruct — no reasoning block, nothing to configure
  $P src/eval/eval_local.py \
      --model workdir/verl_data/Meta-Llama-3.1-8B-Instruct \
      --benchmark apps,gsm8k --n 200 --gpu 0

  # Qwen3.5 student (or workdir/code2/best_model) — <think> is stripped for us
  $P src/eval/eval_local.py --model workdir/verl_data/Qwen3.5-9B \
      --benchmark apps --n 200 --gpu 0

  # CodeContests — all 276 valid+test problems, 20 cases each
  $P src/eval/eval_local.py --model workdir/code1/best_model \
      --benchmark codecontest --gpu 0 --grade-workers 32 \
      --max-tokens 28672 --out results/codecontest_code1.json
  # ... or the test split only, every test case, 60 problems
  CODECONTEST_SPLIT=test CODECONTEST_MAX_TESTS=0 \
  $P src/eval/eval_local.py --model workdir/code1/best_model \
      --benchmark codecontest --n 60 --gpu 0 --grade-workers 32

  # math benchmarks: all 500 MATH-500 problems, then the two AIME sets.
  # These reason for a long time — give them the full 28k budget so the score
  # is not capped by truncation (see no_final_answer in the summary line).
  $P src/eval/eval_local.py --model workdir/code1/best_model \
      --benchmark math500,aime24,aime25 --max-tokens 28672 --gpu 0 \
      --out-dir workdir/eval_local/code1-math

  # Llama-4-Scout — 203 GiB of bf16 weights, so it needs the whole box.
  # tp comes from --gpu (8 cards -> 26 GiB of weights each); --gpu-mem is
  # raised automatically to hold them, and the run aborts up front with the
  # numbers if the other GPUs are busy.
  $P src/eval/eval_local.py \
      --model workdir/verl_data/Llama-4-Scout-17B-16E-Instruct \
      --benchmark apps,lcb,bcb --n 200 --gpu 0,1,2,3,4,5,6,7 \
      --out-dir workdir/eval_local/llama4-scout
"""
import os, sys, re, json, time, argparse

os.environ.setdefault("TMPDIR", os.path.join(os.getcwd(), "tmp"))
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0")
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "verl"))
from utils import write_results
from eval_api import BENCHMARKS, Progress  # same data, prompts and graders

# gpt-oss ships a 131k context and Llama-4 advertises 10.5M positions; the rest
# of the repo evaluates at 24k/32k, and sizing the KV cache for the advertised
# window would leave no room for anything else.
DEFAULT_MAX_MODEL_LEN = 32768

# A KV cache smaller than this makes the engine load pointless — it would
# thrash on preemption long before the batch finishes. Used as the floor when
# working out whether a checkpoint fits at all.
MIN_KV_GIB = 8


# ---------------------------------------------------------------------------
# Model flavour detection
# ---------------------------------------------------------------------------
def read_config(model_path):
    p = os.path.join(model_path, "config.json")
    if not os.path.exists(p):
        return {}
    with open(p) as f:
        return json.load(f)


def text_config(cfg):
    """The language-model hyper-params. VLMs (Llama-4) nest them one level down."""
    return cfg.get("text_config", cfg)


def is_harmony(cfg):
    """True for gpt-oss checkpoints, which speak the harmony channel format."""
    return cfg.get("model_type", "") == "gpt_oss" or any(
        a.startswith("GptOss") for a in cfg.get("architectures", []))


def is_llama4(cfg):
    """True for Llama-4 (Scout / Maverick), which want their own sampling defaults."""
    return cfg.get("model_type", "") == "llama4" or any(
        a.startswith("Llama4") for a in cfg.get("architectures", []))


def is_multimodal(cfg):
    """True when vLLM will load a vision tower we have no use for."""
    return bool(cfg.get("vision_config"))


# ---------------------------------------------------------------------------
# Reasoning post-processing
# ---------------------------------------------------------------------------
# The final answer lives between `<|channel|>final<|message|>` and whichever
# terminator comes first (<|return|> normally, <|end|> when another turn was
# started, end-of-text when the budget ran out mid-answer).
_FINAL_RE = re.compile(
    r"<\|channel\|>final<\|message\|>(.*?)(?=<\|return\|>|<\|end\|>|<\|start\|>|$)",
    re.DOTALL)
_ANALYSIS_RE = re.compile(
    r"<\|channel\|>analysis<\|message\|>(.*?)(?=<\|end\|>|<\|start\|>|$)", re.DOTALL)
_SPECIAL_RE = re.compile(r"<\|[a-z_]+\|>")


def split_harmony(text):
    """-> (final_answer, analysis). Either may be '' if the model never got there."""
    finals = _FINAL_RE.findall(text)
    analyses = _ANALYSIS_RE.findall(text)
    final = _SPECIAL_RE.sub("", finals[-1]).strip() if finals else ""
    analysis = analyses[-1].strip() if analyses else ""
    if not finals and not analyses:
        # No channel markers at all (e.g. a template change) — treat the whole
        # completion as the answer rather than silently scoring it 0.
        final = _SPECIAL_RE.sub("", text).strip()
    return final, analysis


def split_think(text, opened):
    """-> final answer for a `<think>`-style template.

    `opened` says whether the *prompt* ended inside a reasoning block, which is
    what Qwen3.5 does: the completion then carries no opening tag, so a missing
    `</think>` means the model was still thinking when the budget ran out — an
    empty answer, not a completion we should hand to the grader whole. When the
    prompt did not open a block (Llama and friends) the text is the answer.
    """
    if "</think>" in text:
        return text.rsplit("</think>", 1)[1].strip()
    return "" if opened else text


# ---------------------------------------------------------------------------
# Engine + generation
# ---------------------------------------------------------------------------
def checkpoint_bytes(model_path):
    """Size of the weight shards on disk ~= the VRAM they occupy once loaded.

    Exact for the bf16 checkpoints here and close enough for the quantised ones
    (gpt-oss mxfp4 keeps its on-disk layout). Only used to raise a floor, and
    the result is always clamped against free VRAM afterwards.
    """
    return sum(os.path.getsize(os.path.join(model_path, f))
               for f in os.listdir(model_path)
               if f.endswith(".safetensors") or f.endswith(".bin"))


def plan_gpu_mem(requested, model_path, tp, headroom=0.06):
    """Pick a gpu_memory_utilization that fits both the free VRAM and the weights.

    Two failure modes, one from each direction:

    too high  The box is shared, so a fixed fraction that worked yesterday makes
      vLLM abort today with "Free memory ... is less than desired GPU memory
      utilization". Utilization is measured against TOTAL VRAM, so the ceiling
      is (free / total) on the tightest visible device. `headroom` is
      deliberately generous: vLLM's startup check only compares the fraction
      against free memory, but the sampler warm-up then allocates transient
      buffers on top of the KV budget it just reserved. Clamping to the exact
      free fraction passes the check and OOMs a minute later.

    too low  The 0.55 default suits a 9B student. Llama-4-Scout is 203 GiB, so
      even a tp=8 shard is 26 GiB and gpt-oss-120b does not fit a card at all;
      vLLM would spend minutes loading before dying on the KV cache. So the
      request is raised to whatever the shard plus MIN_KV_GIB actually needs,
      and if that exceeds the ceiling we say so now, with the numbers.
    """
    try:
        import torch
        devs = [torch.cuda.mem_get_info(i) for i in range(torch.cuda.device_count())]
    except Exception as e:  # noqa: BLE001 — no CUDA/driver: let vLLM report it
        print(f"  [warn] could not probe free VRAM ({e}); using --gpu-mem as given",
              flush=True)
        return requested
    if not devs:
        return requested

    free_frac = min(free / total for free, total in devs)
    smallest = min(total for _, total in devs)
    ceiling = free_frac - headroom

    weights = checkpoint_bytes(model_path)
    shard = weights / max(tp, 1)
    needed = (shard + MIN_KV_GIB * 2 ** 30) / smallest

    # The weights check first: on a busy box both trip, and its message is the
    # one that says how much is needed and how much is actually free.
    if needed > ceiling:
        raise SystemExit(
            f"{weights / 2 ** 30:.0f} GiB of weights over tp={tp} is "
            f"{shard / 2 ** 30:.0f} GiB per GPU; with a {MIN_KV_GIB} GiB KV cache "
            f"that needs {needed:.0%} of each card but only {free_frac:.0%} is free "
            f"on the busiest visible one. Spread over more GPUs (--gpu 0,1,...) "
            f"or wait for the jobs holding that memory.")
    if ceiling <= 0.05:
        raise SystemExit(f"Not enough free VRAM on the selected GPU(s) "
                         f"(free fraction {free_frac:.2f}). Pick another --gpu.")

    final = int(min(max(requested, needed), ceiling) * 100) / 100  # never round up
    if final > requested:
        print(f"  [local] weights are {shard / 2 ** 30:.0f} GiB per GPU -> raising "
              f"--gpu-mem {requested} to {final:.2f}", flush=True)
    elif final < requested:
        print(f"  [local] only {free_frac:.0%} of VRAM is free -> lowering "
              f"--gpu-mem {requested} to {final:.2f}", flush=True)
    return final


def load_engine(a, cfg):
    """Build the vLLM engine. tensor_parallel_size follows CUDA_VISIBLE_DEVICES."""
    if a.gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    tp = a.tp or (len([g for g in visible.split(",") if g != ""]) if visible else 1)

    # The KV heads are sharded across ranks, so a tp that does not divide them
    # dies deep inside engine start-up with a shape error. Llama-4-Scout has 8,
    # i.e. tp must be 1, 2, 4 or 8 — say so before the weights are touched.
    kv_heads = text_config(cfg).get("num_key_value_heads")
    if kv_heads and kv_heads % tp:
        raise SystemExit(f"tensor_parallel_size={tp} does not divide "
                         f"num_key_value_heads={kv_heads}. Pick a --gpu list whose "
                         f"length divides {kv_heads}, or set --tp explicitly.")

    from vllm import LLM
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    gpu_mem = (a.gpu_mem if a.no_fit_gpu_mem
               else plan_gpu_mem(a.gpu_mem, a.model, tp))

    extra = {}
    if is_multimodal(cfg):
        # Every benchmark here is text-only. Left at the default (999 items per
        # prompt) vLLM sizes its encoder cache and its profiling run for image
        # and video inputs we never send. Naming a modality the checkpoint does
        # not have is harmless, so both go to 0.
        extra["limit_mm_per_prompt"] = {"image": 0, "video": 0}

    print(f"[local] loading {a.model}  tp={tp}  gpus={visible or 'all'}  "
          f"max_model_len={a.max_model_len}  gpu_mem={gpu_mem}"
          + ("  (text-only: images disabled)" if extra else ""), flush=True)
    t0 = time.time()
    llm = LLM(model=a.model, trust_remote_code=True,
              tensor_parallel_size=tp,
              gpu_memory_utilization=gpu_mem,
              max_model_len=a.max_model_len,
              max_num_seqs=a.max_num_seqs,
              enforce_eager=not a.cuda_graph,
              **extra)
    print(f"[local] engine ready in {time.time() - t0:.0f}s", flush=True)
    return llm, tok


def render(tok, messages, harmony, reasoning_effort):
    """Chat template -> token ids. Kwargs differ per family, so degrade gracefully."""
    extra = {"reasoning_effort": reasoning_effort} if harmony else {"enable_thinking": True}
    try:
        text = tok.apply_chat_template(messages, tokenize=False,
                                       add_generation_prompt=True, **extra)
    except (TypeError, ValueError):  # template does not accept the kwarg
        text = tok.apply_chat_template(messages, tokenize=False,
                                       add_generation_prompt=True)
    # The template already emits every control token; adding BOS on top would
    # desynchronise the harmony header.
    return text, tok(text, add_special_tokens=False)["input_ids"]


def generate(llm, tok, items, a, harmony):
    """Run one benchmark's prompts. Returns (answers, raw_completions, n_skipped)."""
    from vllm import SamplingParams

    prompts, sps, kept = [], [], []
    opened = []  # per kept item: did the template leave a <think> block open?
    skipped = 0
    reserve = 8  # a few tokens of slack for the generation header
    for i, it in enumerate(items):
        text, ids = render(tok, it["messages"], harmony, a.reasoning_effort)
        budget = a.max_model_len - len(ids) - reserve
        if budget < a.min_gen_tokens:
            skipped += 1
            print(f"  [warn] item {i} prompt is {len(ids)} tokens, leaves only "
                  f"{budget} to generate — skipped (scored 0)", flush=True)
            continue
        opened.append(text.rstrip().endswith("<think>"))
        prompts.append({"prompt_token_ids": ids})
        sps.append(SamplingParams(
            temperature=a.temperature, top_p=a.top_p, top_k=a.top_k,
            max_tokens=min(a.max_tokens, budget),
            # harmony channels are special tokens; we need them to find <|final|>
            skip_special_tokens=not harmony))
        kept.append(i)

    print(f"  generating {len(prompts)} completions "
          f"(temperature={a.temperature}, max_tokens={a.max_tokens})", flush=True)
    t0 = time.time()
    outs = llm.generate(prompts, sps)
    print(f"  generation took {time.time() - t0:.0f}s", flush=True)

    answers = [""] * len(items)
    raws = [""] * len(items)
    for idx, o, was_open in zip(kept, outs, opened):
        raw = o.outputs[0].text
        raws[idx] = raw
        answers[idx] = (split_harmony(raw)[0] if harmony
                        else split_think(raw, was_open))
    return answers, raws, skipped


# ---------------------------------------------------------------------------
def run_benchmark(name, llm, tok, a, harmony):
    print(f"\n=== [{name}] loading data ...", flush=True)
    items, grade_fn = BENCHMARKS[name](a.n)
    print(f"[{name}] {len(items)} problems | model={a.model}", flush=True)

    answers, raws, skipped = generate(llm, tok, items, a, harmony)

    print(f"[{name}] grading ...", flush=True)
    from concurrent.futures import ThreadPoolExecutor
    metas = [it["meta"] for it in items]
    gprog = Progress(len(items), "graded")

    def _graded(tm):
        text, meta = tm
        r = grade_fn(text, meta) if text else False
        gprog.tick()
        return r

    with ThreadPoolExecutor(max_workers=a.grade_workers) as ex:
        results = list(ex.map(_graded, zip(answers, metas)))

    correct = sum(results)
    acc = correct / max(len(items), 1)
    empties = sum(1 for t in answers if not t)
    # Reasoning but no final channel / no closing </think> = ran out of budget
    # while thinking. Worth separating from a genuinely empty completion.
    truncated = sum(1 for ans, raw in zip(answers, raws) if raw and not ans)
    print(f"{name.upper()}  model={os.path.basename(a.model.rstrip('/'))}  "
          f"n={len(items)}  correct={correct}  acc={acc:.4f}  "
          f"(empty={empties}, no_final_answer={truncated}, skipped={skipped})",
          flush=True)

    payload = {"benchmark": name, "model": a.model, "endpoint": "local-vllm",
               "n": len(items), "correct": correct, "accuracy": acc,
               "empty_responses": empties, "no_final_answer": truncated,
               "skipped_too_long": skipped,
               "sampling": {"temperature": a.temperature, "top_p": a.top_p,
                            "top_k": a.top_k, "max_tokens": a.max_tokens,
                            "max_model_len": a.max_model_len,
                            "reasoning_effort": a.reasoning_effort if harmony else None},
               "records": [
                   {**{k: v for k, v in m.items() if k not in ("test_json", "prompt")},
                    "correct": bool(r), "pred_tail": (t or "")[-200:],
                    "raw_tail": (raw or "")[-200:]}
                   for m, r, t, raw in zip(metas, results, answers, raws)]}
    return acc, payload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Local checkpoint directory")
    ap.add_argument("--benchmark", required=True,
                    help=f"One, a comma-separated list, or 'all'. "
                         f"Choices: {', '.join(BENCHMARKS)}")
    ap.add_argument("--n", type=int, default=None, help="Max problems (default: all)")
    ap.add_argument("--out", default="", help="Output JSON (single benchmark only)")
    ap.add_argument("--out-dir", default="",
                    help="Write <out-dir>/<benchmark>.json for every benchmark")
    # engine
    ap.add_argument("--gpu", default=os.environ.get("GPU", ""),
                    help="CUDA_VISIBLE_DEVICES, e.g. '4' or '4,5'")
    ap.add_argument("--tp", type=int, default=0, help="Override tensor_parallel_size")
    ap.add_argument("--gpu-mem", type=float, default=0.55,
                    help="gpu_memory_utilization (fraction of TOTAL VRAM). Lowered "
                         "automatically when other processes hold that much already.")
    ap.add_argument("--no-fit-gpu-mem", action="store_true",
                    help="Pass --gpu-mem to vLLM verbatim (no free-VRAM clamp)")
    ap.add_argument("--max-model-len", type=int, default=DEFAULT_MAX_MODEL_LEN)
    ap.add_argument("--max-num-seqs", type=int, default=128,
                    help="Concurrent sequences. vLLM's default (1024) wastes VRAM "
                         "on sampler buffers we never use at this batch size.")
    ap.add_argument("--cuda-graph", action="store_true",
                    help="Capture CUDA graphs (faster, more VRAM). Default: eager.")
    # sampling
    ap.add_argument("--max-tokens", type=int, default=20480)
    ap.add_argument("--temperature", type=float, default=None,
                    help="Default: 1.0 for gpt-oss (vendor recommendation), else 0.6")
    ap.add_argument("--top-p", type=float, default=None,
                    help="Default: 1.0 for gpt-oss, else 0.95")
    ap.add_argument("--top-k", type=int, default=None,
                    help="Default: -1 (off) for gpt-oss, else 20")
    ap.add_argument("--reasoning-effort", default="medium",
                    choices=["low", "medium", "high"],
                    help="gpt-oss harmony thinking budget")
    ap.add_argument("--min-gen-tokens", type=int, default=512,
                    help="Skip a problem when less than this is left to generate")
    ap.add_argument("--grade-workers", type=int, default=16)
    a = ap.parse_args()

    a.model = os.path.abspath(a.model)
    if not os.path.isdir(a.model):
        raise SystemExit(f"Model directory not found: {a.model}")

    names = list(BENCHMARKS) if a.benchmark == "all" else [
        b.strip() for b in a.benchmark.split(",") if b.strip()]
    unknown = [b for b in names if b not in BENCHMARKS]
    if unknown:
        raise SystemExit(f"Unknown benchmark(s): {', '.join(unknown)}. "
                         f"Choices: {', '.join(BENCHMARKS)}, all")
    if a.out and len(names) > 1:
        raise SystemExit("--out takes a single benchmark; use --out-dir for several.")

    cfg = read_config(a.model)
    harmony = is_harmony(cfg)
    llama4 = is_llama4(cfg)
    # gpt-oss is tuned for unmodified sampling; Llama-4 ships 0.6/0.9 and no
    # top-k in its generation_config.json; the Qwen students want the
    # repo-standard 0.6/0.95/20 so numbers stay comparable to the other scripts.
    if a.temperature is None:
        a.temperature = 1.0 if harmony else 0.6
    if a.top_p is None:
        a.top_p = 1.0 if harmony else (0.9 if llama4 else 0.95)
    if a.top_k is None:
        a.top_k = -1 if (harmony or llama4) else 20
    print(f"[local] {os.path.basename(a.model)}  arch={cfg.get('model_type', '?')}  "
          f"harmony={harmony}  multimodal={is_multimodal(cfg)}"
          + (f"  reasoning_effort={a.reasoning_effort}" if harmony else ""), flush=True)

    llm, tok = load_engine(a, cfg)

    summary, failed = {}, {}
    for name in names:
        # One benchmark that cannot load its data must not throw away an engine
        # load the others are still going to use. The math sets download from
        # HuggingFace when their parquet is absent, so this catches transport
        # errors too, not just a missing file.
        try:
            acc, payload = run_benchmark(name, llm, tok, a, harmony)
        except (SystemExit, Exception) as e:  # noqa: BLE001 — keep the engine alive
            failed[name] = str(e) or e.__class__.__name__
            print(f"[{name}] SKIPPED — {failed[name]}", flush=True)
            continue
        summary[name] = acc
        out = a.out or (os.path.join(a.out_dir, f"{name}.json") if a.out_dir else "")
        if out:
            write_results(out, payload)

    if len(names) > 1:
        print("\n=== summary ===")
        for name, acc in summary.items():
            print(f"  {name:8s} {acc:.4f}")
        for name, err in failed.items():
            print(f"  {name:8s} SKIPPED ({err})")
    if not summary:
        raise SystemExit("No benchmark produced a result.")
    return summary


if __name__ == "__main__":
    main()
