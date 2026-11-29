"""Shared utilities for standalone evaluation scripts."""
import os, re, json, sys

# ---------------------------------------------------------------------------
# Code-benchmark generation config (APPS / LCB / BCB).
#
# MUST stay in sync with src/verl/eval_suite.py, the in-loop validation
# harness that produces results.tsv. If these drift, the standalone test numbers
# are not comparable to the per-round validation numbers used to pick best_round.
# (They did drift once: eval_lcb.py ran at 4096 max_tokens with thinking off,
# which truncated 42% of LCB answers and cost ~12 accuracy points.)
#
# Each value is env-overridable, e.g. EVAL_MAX_TOKENS=8192 to reproduce the
# training rollout budget instead.
# ---------------------------------------------------------------------------
CODE_SYS = ("You are an expert competitive programmer. "
            "Please think step by step and give your final answer inside <answer>...</answer> tags. "
            "The answer must contain a complete, self-contained Python program "
            "in a single ```python ... ``` block. "
            "If the problem uses standard input, read from stdin and print to stdout.")

CODE_MAX_MODEL_LEN   = int(os.environ.get("EVAL_MAX_MODEL_LEN", 32768))
CODE_MAX_TOKENS      = int(os.environ.get("EVAL_MAX_TOKENS", 28672))
CODE_TEMPERATURE     = float(os.environ.get("EVAL_TEMPERATURE", 0.6))
CODE_TOP_P           = float(os.environ.get("EVAL_TOP_P", 0.95))
CODE_TOP_K           = int(os.environ.get("EVAL_TOP_K", 20))
CODE_ENABLE_THINKING = os.environ.get("EVAL_ENABLE_THINKING", "1").lower() not in ("0", "false", "no")

# Fraction of TOTAL VRAM vLLM may claim. Lower it when the card is shared with
# another job, e.g. EVAL_GPU_MEM=0.75.
GPU_MEM_UTIL = float(os.environ.get("EVAL_GPU_MEM", 0.9))


def code_sampling_params():
    """SamplingParams matching eval_suite.py's dp_worker."""
    from vllm import SamplingParams
    return SamplingParams(temperature=CODE_TEMPERATURE, top_p=CODE_TOP_P,
                          top_k=CODE_TOP_K, max_tokens=CODE_MAX_TOKENS)


def code_gen_config():
    """Serialisable copy of the above, recorded into every result JSON."""
    return {"max_model_len": CODE_MAX_MODEL_LEN, "max_tokens": CODE_MAX_TOKENS,
            "temperature": CODE_TEMPERATURE, "top_p": CODE_TOP_P, "top_k": CODE_TOP_K,
            "enable_thinking": CODE_ENABLE_THINKING}


def print_code_gen_config(tag):
    c = code_gen_config()
    print(f"[{tag}] gen config: max_model_len={c['max_model_len']} max_tokens={c['max_tokens']} "
          f"temperature={c['temperature']} top_p={c['top_p']} top_k={c['top_k']} "
          f"enable_thinking={c['enable_thinking']}", flush=True)


def load_vllm(model_path, gpu=None, max_model_len=16384, gpu_mem=None, tp=None):
    gpu_mem = GPU_MEM_UTIL if gpu_mem is None else gpu_mem
    if gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    # auto-detect tp from GPU count if not specified
    if tp is None:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        tp = len(visible.split(",")) if visible and visible != "" else 1
    os.environ.setdefault("TMPDIR", os.path.join(os.getcwd(), "tmp"))
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")
    from vllm import LLM
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    llm = LLM(model=model_path, trust_remote_code=True,
              tensor_parallel_size=tp,
              gpu_memory_utilization=gpu_mem,
              max_model_len=max_model_len,
              enforce_eager=True)
    return llm, tok


def make_prompt(tok, problem, thinking=True, system=None):
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": problem})
    return tok.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=thinking
    )


def extract_boxed(text):
    """Return content of last \\boxed{...} in text."""
    # handle nested braces
    results = []
    for m in re.finditer(r'\\boxed\{', text):
        start = m.end()
        depth = 1
        i = start
        while i < len(text) and depth > 0:
            if text[i] == '{':
                depth += 1
            elif text[i] == '}':
                depth -= 1
            i += 1
        if depth == 0:
            results.append(text[start:i - 1].strip())
    return results[-1] if results else None


def extract_last_number(text):
    """Extract the last integer or decimal from text."""
    text = text.replace(',', '')
    nums = re.findall(r'-?\d+\.?\d*', text)
    return nums[-1] if nums else None


def normalize_num(s):
    if s is None:
        return None
    s = str(s).strip()
    try:
        f = float(s)
        return str(int(f)) if f == int(f) else str(round(f, 6))
    except (ValueError, OverflowError):
        return s.lower()


def num_equal(pred, gold, tol=1e-4):
    try:
        return abs(float(pred) - float(gold)) <= tol
    except (TypeError, ValueError):
        return str(pred).strip() == str(gold).strip()


def write_results(path, payload):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"Results written → {path}")
