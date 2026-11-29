"""Evaluate an API model (e.g. Gemini) on the local benchmarks.

Same datasets / prompts / graders as the vLLM scripts (eval_apps.py, eval_bcb.py,
eval_gsm8k.py, eval_aime.py) — only generation is swapped from a local vLLM engine
to concurrent calls against an OpenAI-compatible API endpoint.

By default everything is routed through the OpenRouter aggregator in .env
(INTERNAL_OPENROUTER_*), which fronts OpenAI / Google / Anthropic / DeepSeek /
Qwen behind one OpenAI-compatible endpoint. Bare model names are namespaced
automatically (`gpt-5` -> `openai/gpt-5`); pass a `vendor/model` id to be exact.

Usage:
  # APPS on Gemini, via the aggregator
  python eval_api.py --benchmark apps --model gemini-2.5-pro --n 200 \
      --out results/apps_gemini.json

  # Other vendors / benchmarks — same route, no extra config
  python eval_api.py --benchmark lcb    --model openai/gpt-5
  python eval_api.py --benchmark bcb    --model gemini-2.5-flash
  python eval_api.py --benchmark gsm8k  --model deepseek/deepseek-r1 --n 500
  python eval_api.py --benchmark aime25 --model anthropic/claude-sonnet-4.5

  # CodeContests (276 valid+test problems, stdin/stdout graded like APPS).
  # Three knobs the argparse interface has no room for, because the registry
  # hands every loader nothing but an `n` — see load_codecontest:
  #   CODECONTEST_SPLIT      valid, test or both      (default: valid,test)
  #   CODECONTEST_MAX_TESTS  cases graded per problem (default: 20, 0 = all)
  #   CODECONTEST_TIMEOUT    seconds per case         (default: 10)
  python eval_api.py --benchmark codecontest --model openai/gpt-5 \
      --out results/codecontest_gpt5.json
  CODECONTEST_SPLIT=test CODECONTEST_MAX_TESTS=50 \
  python eval_api.py --benchmark codecontest --model gemini-2.5-pro --n 60
  # Read the score against eval_codecontest.py's caveats: exact stdout matching
  # marks "print any valid answer" problems wrong, and replaying the dataset's
  # own reference solutions through this grader only recovers ~0.81, so the
  # number is a lower bound, not a pass@1 on the real judge.

  # Bare `claude-*` ids are Bedrock ids and go to the aws-claude relay instead
  python eval_api.py --benchmark apps --model claude-opus-5

  # Force a specific route (bypasses the aggregator)
  python eval_api.py --benchmark apps --model gpt-4o --provider openai

  # Every run checkpoints (partial results + rolling accuracy) to --out as it
  # goes, and Ctrl-C saves what's done so far instead of losing it. To re-grade
  # the saved `response` fields later — no API calls — without re-running:
  python eval_api.py --regrade results/apps_gemini.json
"""
import os, sys, re, json, time, random, argparse, threading
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "verl"))
from grader import grade as code_grade, bcb_python

DATA = "workdir/datasets"

# Shared system prompt for code benchmarks (identical to eval_apps.py / eval_bcb.py).
CODE_SYS = ("You are an expert competitive programmer. "
            "Please think step by step and give your final answer inside <answer>...</answer> tags. "
            "The answer must contain a complete, self-contained Python program "
            "in a single ```python ... ``` block. "
            "If the problem uses standard input, read from stdin and print to stdout.")


# ---------------------------------------------------------------------------
# .env loading + client construction
# ---------------------------------------------------------------------------
def load_env():
    """Load .env from the repo root (cwd, then this file's ../..)."""
    try:
        from dotenv import load_dotenv
        for p in (os.path.join(os.getcwd(), ".env"),
                  os.path.abspath(os.path.join(HERE, "..", "..", ".env"))):
            if os.path.exists(p):
                load_dotenv(p)
                return
    except ImportError:
        pass  # rely on already-exported env vars


# Provider auto-detection by model-name prefix. `base_env`/`key_env` are the
# .env variable names to read; `default_base` is used only when base_env is unset;
# `openai_suffix` is appended when the resolved base lacks the OpenAI-compat path.
# An empty `prefixes` matches every model name (catch-all); `namespaced` marks an
# aggregator that wants `vendor/model` ids. Entries whose credentials are absent
# are skipped, so the list doubles as a preference order: the aggregator wins when
# it is configured, and the direct vendor APIs are the fallback when it is not.
# `--provider <name>` forces one entry regardless of order.
PROVIDERS = [
    # Bare `claude-*` are AWS Bedrock ids, only served by the aws-claude relay.
    # (OpenRouter spells the same models `anthropic/claude-...`, which has a "/"
    # and therefore falls through to the aggregator below.)
    {"name": "aws-claude", "prefixes": ("claude",),
     "base_env": "INTERNAL_ANTHROPIC_API_BASE", "key_env": "INTERNAL_ANTHROPIC_API_KEY",
     "openai_suffix": "/v1"},
    # Moonshot / Kimi direct route. OpenAI-compatible at /v1/chat/completions; the
    # base in .env already ends in /v1. Listed before the aggregator so a bare
    # `kimi-*` id uses this vendor key rather than needing `moonshotai/` namespacing.
    {"name": "moonshot", "prefixes": ("kimi",),
     "base_env": "KIMI_API_BASE", "key_env": "KIMI_API_KEY",
     "default_base": "https://api.moonshot.ai/v1"},
    # OpenRouter aggregator: fronts every vendor behind one OpenAI-compatible
    # endpoint, so it handles any other model name.
    {"name": "openrouter", "prefixes": (), "namespaced": True,
     "base_env": "INTERNAL_OPENROUTER_API_BASE", "key_env": "INTERNAL_OPENROUTER_API_KEY"},
    {"name": "google", "prefixes": ("gemini", "models/gemini"),
     "base_env": "GOOGLE_API_BASE", "key_env": "GOOGLE_API_KEY",
     "default_base": "https://generativelanguage.googleapis.com",
     "openai_suffix": "/v1beta/openai"},
    {"name": "openai", "prefixes": ("gpt", "o1", "o3", "o4", "chatgpt"),
     "base_env": "OPENAI_API_BASE", "key_env": "OPENAI_API_KEY",
     "default_base": "https://api.openai.com/v1"},
    {"name": "anthropic", "prefixes": ("claude",),
     "base_env": "ANTHROPIC_API_BASE", "key_env": "ANTHROPIC_API_KEY",
     "default_base": "https://api.anthropic.com/v1"},
    {"name": "deepseek", "prefixes": ("deepseek",),
     "base_env": "DEEPSEEK_API_BASE", "key_env": "DEEPSEEK_API_KEY",
     "default_base": "https://api.deepseek.com"},
]


# Vendor namespace an aggregator expects in front of a bare model name.
# Longest prefix wins, so a short prefix never shadows a more specific one.
NAMESPACES = (("gemini", "google"), ("gpt", "openai"), ("chatgpt", "openai"),
              ("o1", "openai"), ("o3", "openai"), ("o4", "openai"),
              ("claude", "anthropic"), ("deepseek", "deepseek"),
              ("qwen", "qwen"), ("grok", "x-ai"), ("llama", "meta-llama"),
              ("mistral", "mistralai"), ("kimi", "moonshotai"), ("glm", "z-ai"))


def _configured(prov):
    """True when this entry has both a usable base_url and a key in the env."""
    return bool((os.environ.get(prov["base_env"]) or prov.get("default_base"))
                and os.environ.get(prov["key_env"]))


def resolve_model(model, prov):
    """Prefix a bare model name with its vendor namespace for an aggregator."""
    if not prov.get("namespaced") or "/" in model:
        return model
    m = model.lower()
    hits = [(pref, ns) for pref, ns in NAMESPACES if m.startswith(pref)]
    if not hits:
        raise SystemExit(
            f"Cannot namespace '{model}' for {prov['name']}. Pass a fully "
            f"qualified id instead (e.g. 'openai/{model}'), or add its prefix "
            f"to NAMESPACES.")
    return max(hits, key=lambda h: len(h[0]))[1] + "/" + model


def detect_provider(model, force=""):
    """Resolve a PROVIDERS entry: by explicit name if given, else by model prefix."""
    if force:
        for p in PROVIDERS:
            if p["name"] == force:
                return p
        raise SystemExit(f"Unknown provider '{force}'. Choices: "
                         f"{', '.join(p['name'] for p in PROVIDERS)}")
    m = model.lower()
    for p in PROVIDERS:
        if p["prefixes"] and not any(m.startswith(pref) for pref in p["prefixes"]):
            continue
        if _configured(p):
            return p
    return None


def make_client(model, force="", timeout=600.0):
    """Pick a provider from the model name; read base_url/key strictly from env.

    Returns (client, model_id) — the id may gain a `vendor/` prefix for an
    aggregator, so callers must use the returned one for the API calls.
    """
    from openai import OpenAI
    prov = detect_provider(model, force)
    if not prov:
        raise SystemExit(f"No configured provider serves model '{model}'. Set one "
                         f"provider's *_API_BASE / *_API_KEY pair in .env (the "
                         f"aggregator, INTERNAL_OPENROUTER_*, covers every vendor).")

    base_url = os.environ.get(prov["base_env"], "") or prov.get("default_base", "")
    api_key = os.environ.get(prov["key_env"], "")
    if not base_url or not api_key:
        raise SystemExit(f"Missing credentials for model '{model}'. "
                         f"Set {prov['base_env']} + {prov['key_env']} in .env.")

    base_url = base_url.rstrip("/")
    # Providers with a native (non-OpenAI) surface expose an OpenAI-compat path.
    suffix = prov.get("openai_suffix")
    if suffix and suffix not in base_url:
        base_url = base_url + suffix
    model_id = resolve_model(model, prov)
    extra = f"  model={model_id}" if model_id != model else ""
    print(f"[api] provider={prov['name']}  base_url={base_url}{extra}", flush=True)
    return OpenAI(base_url=base_url, api_key=api_key, timeout=timeout,
                  max_retries=0), model_id


# ---------------------------------------------------------------------------
# Benchmark registry
#   Each loader returns (items, grade_fn) where
#     items: list of {"messages": [...], "meta": {...}}
#     grade_fn(text, meta) -> bool
# ---------------------------------------------------------------------------
def _code_items(parquet, n, python_bin, timeout):
    import pandas as pd
    df = pd.read_parquet(os.path.join(DATA, parquet))
    if n and len(df) > n:
        df = df.sample(n, random_state=12345).reset_index(drop=True)
    items = []
    for _, row in df.iterrows():
        items.append({
            "messages": [{"role": "system", "content": CODE_SYS},
                         {"role": "user", "content": row["prompt"]}],
            "meta": {"id": row["id"], "source": row["source"],
                     "difficulty": row["difficulty"], "prompt": row["prompt"],
                     "test_type": row["test_type"], "test_json": row["test_json"]},
        })

    def grade_fn(text, meta):
        return bool(code_grade(text, meta["test_type"], json.loads(meta["test_json"]),
                               python_bin=python_bin, timeout=timeout))
    return items, grade_fn


def load_apps(n):
    return _code_items("apps_test.parquet", n, sys.executable, 10)


def load_lcb(n):
    return _code_items("lcb_test.parquet", n, sys.executable, 10)


def load_bcb(n):
    py = bcb_python(sys.executable)
    print(f"[bcb] BCB_PYTHON={py}", flush=True)
    return _code_items("bcb_test.parquet", n, py, 15)


def load_codecontest(n):
    """DeepMind CodeContests (valid+test), graded stdin/stdout like APPS/LCB.

    Unlike the parquet benchmarks the test cases are far too big to carry in
    `meta` — 276 problems x 20 cases is ~6 MB, and one problem alone is 1.5 MB —
    so they stay in a closure keyed by problem id and the record only keeps the
    metadata. The map is always built from the FULL dataset, never from the
    `n`-subsample, so `--regrade` (which calls this loader with n=1 just to get
    the closure) can still grade every saved record.

    Env overrides, since the registry only hands loaders an `n`:
      CODECONTEST_SPLIT      valid, test or both      (default: valid,test)
      CODECONTEST_MAX_TESTS  cases graded per problem (default: 20, 0 = all)
      CODECONTEST_TIMEOUT    seconds per case         (default: 10)
    """
    import eval_codecontest as CC
    splits = [s.strip() for s in
              os.environ.get("CODECONTEST_SPLIT", "valid,test").split(",") if s.strip()]
    max_tests = int(os.environ.get("CODECONTEST_MAX_TESTS", 20))
    timeout = int(os.environ.get("CODECONTEST_TIMEOUT", 10))

    all_rows, n_raw, n_inter = CC.load_data(CC.DEFAULT_DATA, splits, max_tests)
    tests = {r["id"]: (r["inputs"], r["outputs"]) for r in all_rows}
    rows = CC.subsample(all_rows, n)
    print(f"[codecontest] {len(rows)}/{len(tests)} problems from {n_raw} raw rows "
          f"[{','.join(splits)}]  dropped_interactive={n_inter}  "
          f"max_tests={max_tests}  timeout={timeout}s", flush=True)

    items = [{"messages": [{"role": "system", "content": CODE_SYS},
                           {"role": "user", "content": r["description"] + CC.PROMPT_SUFFIX}],
              "meta": {"id": r["id"], "split": r["split"], "source": r["source"],
                       "difficulty": r["difficulty"], "cf_rating": r["cf_rating"],
                       "rating_bucket": r["rating_bucket"],
                       "multi_answer": r["multi_answer"], "n_tests": r["n_tests"]}}
             for r in rows]

    def grade_fn(text, meta):
        t = tests.get(meta["id"])
        if t is None:  # only reachable if the snapshot changed under a --regrade
            print(f"  [warn] no test cases for {meta['id']} — scored 0", flush=True)
            return False
        ins, outs = t
        return bool(code_grade(text, "stdin", {"inputs": ins, "outputs": outs},
                               python_bin=sys.executable, timeout=timeout))
    return items, grade_fn


def load_gsm8k(n):
    import eval_gsm8k as G
    data = G.load_data(None, n)
    items = [{"messages": [{"role": "system", "content": G.SYSTEM_PROMPT},
                           {"role": "user", "content": ex["problem"]}],
             "meta": {"answer": ex["answer"]}} for ex in data]
    return items, lambda text, meta: bool(G.grade(text, meta["answer"]))


def _load_aime(year):
    import eval_aime as A
    data = A.load_data(None, year)
    # AIME prompts already embed the answer-format instructions; no system prompt.
    items = [{"messages": [{"role": "user", "content": ex["problem"]}],
              "meta": {"answer": ex["answer"]}} for ex in data]
    return items, lambda text, meta: bool(A.grade(text, meta["answer"]))


def _load_math500(n):
    import eval_math500 as M
    local = os.path.join(DATA, "math500.parquet")
    data = M.load_data(local if os.path.exists(local) else None, n)
    items = [{"messages": [{"role": "system", "content": M.SYSTEM},
                           {"role": "user", "content": ex["problem"]}],
              "meta": {"answer": ex["answer"], "subject": ex["subject"],
                       "level": ex["level"]}} for ex in data]
    return items, lambda text, meta: bool(M.grade(text, meta["answer"]))


def _load_hmmt(year):
    import eval_hmmt as H
    local = os.path.join(DATA, f"hmmt{year}.parquet")
    data = H.load_data(local if os.path.exists(local) else None, year)
    items = [{"messages": [{"role": "system", "content": H.SYSTEM},
                           {"role": "user", "content": ex["problem"]}],
              "meta": {"answer": ex["answer"]}} for ex in data]
    return items, lambda text, meta: bool(H.grade(text, meta["answer"]))


def load_finreason(n):
    # CoT mode only (\boxed{} answer, no code execution) -- matches the other
    # API loaders here, which all evaluate a single text completion per item.
    # --mode pot from the standalone script is a vLLM-only path, not exposed here.
    import eval_finreason as F
    data = F.load_data(None, F.LEVELS, n, None)
    items = [{"messages": [{"role": "system", "content": F.SYS_COT},
                           {"role": "user", "content": F.build_user_prompt(ex)}],
              "meta": {"question_id": ex["question_id"], "level": ex["level"],
                       "subset": ex["subset"], "source": ex["source"],
                       "question": ex["question"], "ground_truth": ex["ground_truth"]}}
             for ex in data]

    def grade_fn(text, meta):
        gold = meta["ground_truth"]
        pred, _ = F.extract_cot(text, isinstance(gold, bool))
        return bool(F.grade(pred, gold, meta["question"]))
    return items, grade_fn


BENCHMARKS = {
    "apps":   load_apps,
    "lcb":    load_lcb,
    "bcb":    load_bcb,
    "codecontest": load_codecontest,
    "gsm8k":  load_gsm8k,
    "math500": _load_math500,
    "aime24": lambda n: _load_aime(2024),
    "aime25": lambda n: _load_aime(2025),
    "hmmt25": lambda n: _load_hmmt(2025),
    "hmmt26": lambda n: _load_hmmt(2026),
    "finreason": load_finreason,
}


# ---------------------------------------------------------------------------
# Progress helper: thread-safe tqdm progress bar, one tick per completed item.
# ---------------------------------------------------------------------------
class Progress:
    def __init__(self, n, label):
        self.bar = tqdm(total=n, desc=label, unit="it", dynamic_ncols=True)
        self.lock = threading.Lock()

    def tick(self, extra=""):
        with self.lock:
            self.bar.update(1)
            if extra:
                self.bar.set_postfix_str(extra.strip())

    def write(self, msg):
        self.bar.write(msg)

    def close(self):
        self.bar.close()


# ---------------------------------------------------------------------------
# Parameter quirks
#   Newer OpenAI reasoning models (GPT-5 / o-series) reject `max_tokens` (they
#   want `max_completion_tokens`) and only accept the default `temperature`.
#   Older snapshots cap the completion budget below ours (gpt-4o-2024-05-13 at
#   4096, gpt-4o-2024-08-06 at 16384); there we drop the parameter entirely and
#   let the model run to its own maximum, which is what our budget was asking
#   for anyway.
#   Rather than maintain a model-name table that goes stale, we learn the quirk
#   from the 400 and retry. The flags are shared across worker threads, so each
#   quirk costs at most one wasted call for the whole run.
# ---------------------------------------------------------------------------
_QUIRKS = {"max_completion_tokens": False, "no_temperature": False,
           "no_max_tokens": False}
_QLOCK = threading.Lock()

# "... supports at most 16384 completion tokens, whereas you provided 20480"
_CAP_RE = re.compile(r"at most \d+ completion tokens")

# The parameter name may be quoted, and the quote style varies by provider:
# 'temperature' (OpenAI) vs `temperature` (Bedrock, via the internal relay) vs
# bare `invalid temperature:` (Moonshot / Kimi).
_TEMP_RE = re.compile(r"['\"`]?temperature['\"`:]?")
# ... and so does the complaint: "Unsupported value: 'temperature' does not
# support 0.6" (OpenAI) vs "`temperature` is deprecated for this model" (Bedrock)
# vs "invalid temperature: only 1 is allowed for this model" (Moonshot / Kimi).
_TEMP_REJECTIONS = ("unsupported value", "unsupported_value", "does not support",
                    "is deprecated", "not supported", "only 1 is allowed",
                    "invalid temperature")


def build_kwargs(model, messages, max_tokens, temperature, reasoning_effort):
    with _QLOCK:
        use_mct, no_temp = _QUIRKS["max_completion_tokens"], _QUIRKS["no_temperature"]
        no_max = _QUIRKS["no_max_tokens"]
    kwargs = dict(model=model, messages=messages)
    if not no_max:
        kwargs["max_completion_tokens" if use_mct else "max_tokens"] = max_tokens
    if not no_temp:
        kwargs["temperature"] = temperature
    if reasoning_effort:
        kwargs["reasoning_effort"] = reasoning_effort
    return kwargs


def note_quirk(err, write=print):
    """Record a parameter-support 400. Returns True if the retry should differ."""
    msg = str(err)
    adapted = False
    with _QLOCK:
        if _CAP_RE.search(msg) and not _QUIRKS["no_max_tokens"]:
            _QUIRKS["no_max_tokens"] = adapted = True
            write("  [api] model caps the completion budget below ours -> "
                  "omitting the token limit (model maximum)")
        elif "max_completion_tokens" in msg and not _QUIRKS["max_completion_tokens"]:
            _QUIRKS["max_completion_tokens"] = adapted = True
            write("  [api] model rejects 'max_tokens' -> using "
                  "'max_completion_tokens'")
        if _TEMP_RE.search(msg) and not _QUIRKS["no_temperature"] and any(
                p in msg.lower() for p in _TEMP_REJECTIONS):
            _QUIRKS["no_temperature"] = adapted = True
            write("  [api] model rejects a custom 'temperature' -> omitting it "
                  "(provider default)")
    return adapted


# ---------------------------------------------------------------------------
# Checkpointing: grade each item the moment it's generated and periodically
# flush partial results to `out_path` (atomically, via tmp+rename). A run
# interrupted or killed at any point — deliberately or not — still leaves a
# usable, up-to-date results file instead of losing everything.
# ---------------------------------------------------------------------------
def _record_fields(meta, correct, text):
    # `test_json` is kept (unlike `prompt`) so a saved record carries everything
    # `grade_fn` needs — `--regrade` reconstructs `meta` straight from this dict.
    return {**{k: v for k, v in meta.items() if k != "prompt"},
            "correct": bool(correct), "response": text or ""}


class Checkpoint:
    def __init__(self, out_path, benchmark, model, metas, every_n=10, every_sec=30):
        self.out_path = out_path
        self.benchmark, self.model, self.metas = benchmark, model, metas
        self.every_n, self.every_sec = every_n, every_sec
        self.lock = threading.Lock()
        self.texts = [None] * len(metas)
        self.correct = [None] * len(metas)
        self.n_done = 0
        self._last_n, self._last_t = 0, time.time()

    def running_accuracy(self):
        with self.lock:
            graded = [c for c in self.correct if c is not None]
        return (sum(graded) / len(graded)) if graded else 0.0

    def record(self, idx, text, correct):
        with self.lock:
            self.texts[idx], self.correct[idx] = text, correct
            self.n_done += 1
            due = (self.n_done - self._last_n >= self.every_n or
                   time.time() - self._last_t >= self.every_sec)
            if self.out_path and due:
                self._flush_locked(final=False)

    def flush(self, final=False):
        with self.lock:
            self._flush_locked(final=final)

    def _flush_locked(self, final):
        graded = [c for c in self.correct if c is not None]
        n_correct = sum(graded)
        acc = (n_correct / len(graded)) if graded else 0.0
        payload = {
            "benchmark": self.benchmark, "model": self.model, "endpoint": "api",
            "n": len(self.metas), "n_done": self.n_done,
            "partial": not final and self.n_done < len(self.metas),
            "correct": n_correct, "accuracy": acc,
            "records": [_record_fields(m, c, t) for m, c, t in
                        zip(self.metas, self.correct, self.texts) if c is not None],
        }
        if self.out_path:
            os.makedirs(os.path.dirname(self.out_path) or ".", exist_ok=True)
            tmp = self.out_path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(payload, f, indent=2, ensure_ascii=False)
            os.replace(tmp, self.out_path)
        self._last_n, self._last_t = self.n_done, time.time()
        return payload


# ---------------------------------------------------------------------------
# Generation + grading, pipelined per item: as soon as an item's completion
# comes back it's graded immediately, so the progress bar and the checkpoint
# both reflect a real, up-to-date running accuracy rather than one final
# number computed after every item has generated.
# ---------------------------------------------------------------------------
def run_eval(client, model, items, grade_fn, max_tokens, temperature,
             reasoning_effort, workers, max_retries, ckpt):
    n = len(items)
    prog = Progress(n, "done")
    fails = [0]
    flock = threading.Lock()

    def gen_one(idx):
        last_err = None
        attempt = 0
        # `attempt` advances only on genuine failures; adapting to a parameter
        # quirk retries immediately without consuming a retry or backing off.
        while attempt <= max_retries:
            # rebuilt each try so a quirk another thread just learned applies here
            kwargs = build_kwargs(model, items[idx]["messages"], max_tokens,
                                  temperature, reasoning_effort)
            try:
                resp = client.chat.completions.create(**kwargs)
                return resp.choices[0].message.content or ""
            except Exception as e:  # noqa: BLE001 — retry on any API/transport error
                last_err = e
                if note_quirk(e, write=prog.write):
                    continue
                attempt += 1
                if attempt <= max_retries:
                    # jitter avoids every timed-out thread retrying in lockstep
                    # and re-hitting the same rate limit at once
                    time.sleep(min(2 ** attempt, 30) + random.uniform(0, 2))
        with flock:
            fails[0] += 1
        prog.write(f"  [warn] item {idx} failed after retries: {last_err}")
        return ""

    def process(idx):
        text = gen_one(idx)
        try:
            correct = bool(grade_fn(text, items[idx]["meta"]))
        except Exception as e:  # noqa: BLE001 — a judge crash shouldn't kill the run
            prog.write(f"  [warn] item {idx} grading error: {e}")
            correct = False
        ckpt.record(idx, text, correct)
        extra = f"acc={ckpt.running_accuracy():.3f}"
        if fails[0]:
            extra += f" failed={fails[0]}"
        prog.tick(extra=extra)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(process, i) for i in range(n)]
        try:
            for fut in futures:
                fut.result()
        except KeyboardInterrupt:
            prog.write("\n[api] interrupted — abandoning pending calls, "
                       "saving what's completed so far ...")
            ex.shutdown(wait=False, cancel_futures=True)
            prog.close()
            ckpt.flush(final=False)
            print(f"[{ckpt.benchmark}] saved {ckpt.n_done}/{n} items "
                  f"(acc={ckpt.running_accuracy():.4f}) -> {ckpt.out_path}",
                  flush=True)
            os._exit(130)  # skip the interpreter's blocking thread-join on exit
    prog.close()


# ---------------------------------------------------------------------------
def regrade(path, benchmark="", workers=16):
    """Re-run grading against the `response` text already saved in `path`,
    without calling the API again. Works on a finished results file or on a
    `partial: true` checkpoint left behind by a crashed / interrupted run —
    either way it only touches what's already in `records`."""
    with open(path) as f:
        data = json.load(f)
    benchmark = benchmark or data.get("benchmark", "")
    if benchmark not in BENCHMARKS:
        raise SystemExit(f"--regrade needs a valid --benchmark (file says "
                         f"'{data.get('benchmark')}'); pass --benchmark explicitly.")
    records = data.get("records", [])
    if not records:
        raise SystemExit(f"{path} has no saved records to regrade.")
    print(f"[regrade] {path}: benchmark={benchmark}  {len(records)} saved "
          f"responses", flush=True)
    _, grade_fn = BENCHMARKS[benchmark](1)  # only need the grade_fn closure

    prog = Progress(len(records), "regraded")

    def _one(r):
        meta = {k: v for k, v in r.items() if k not in ("correct", "response")}
        try:
            c = bool(grade_fn(r.get("response", ""), meta))
        except Exception as e:  # noqa: BLE001 — a judge crash shouldn't kill the run
            prog.write(f"  [warn] regrade error on id={meta.get('id')}: {e}")
            c = False
        prog.tick()
        return c

    with ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(_one, records))
    prog.close()

    for r, c in zip(records, results):
        r["correct"] = c
    correct = sum(results)
    data["correct"] = correct
    data["accuracy"] = correct / max(len(records), 1)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"[regrade] correct={correct}/{len(records)}  acc={data['accuracy']:.4f}  "
          f"-> {path}", flush=True)
    return data["accuracy"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", default="", choices=[*BENCHMARKS, ""])
    ap.add_argument("--model", default="", help="API model id, e.g. gemini-2.5-pro")
    ap.add_argument("--regrade", default="",
                    help="Skip generation: re-grade the `response` fields already "
                         "saved in this results/checkpoint json (no API calls). "
                         "--benchmark is read from the file unless overridden.")
    ap.add_argument("--grade-workers", type=int, default=16,
                    help="Thread count for --regrade (grading only, no API calls)")
    ap.add_argument("--provider", default="",
                    help="Force a PROVIDERS entry (default: relay, the catch-all). "
                         "Use e.g. 'openai' to bypass the relay and call the vendor.")
    ap.add_argument("--n", type=int, default=None, help="Max problems (default: all)")
    ap.add_argument("--out", default="")
    ap.add_argument("--workers", type=int, default=8, help="Concurrent API calls")
    ap.add_argument("--max-retries", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=600.0,
                    help="Per-request timeout in seconds (raise for slow "
                         "reasoning models like kimi-k3 under load)")
    ap.add_argument("--max-tokens", type=int, default=20480)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--reasoning-effort", default="",
                    help="Thinking budget: none|low|medium|high (Gemini 2.5 / o-series)")
    a = ap.parse_args()

    if a.regrade:
        return regrade(a.regrade, a.benchmark, a.grade_workers)
    if not a.benchmark or not a.model:
        ap.error("--benchmark and --model are required (unless --regrade is given)")

    load_env()
    client, model_id = make_client(a.model, a.provider, a.timeout)

    if not a.out:
        ts = time.strftime("%Y%m%d_%H%M%S")
        safe_model = re.sub(r"[^A-Za-z0-9_.-]+", "_", model_id)
        a.out = os.path.join("results", f"{a.benchmark}_{safe_model}_{ts}.json")
        print(f"[api] no --out given -> checkpointing to {a.out}", flush=True)

    print(f"[{a.benchmark}] loading data ...", flush=True)
    items, grade_fn = BENCHMARKS[a.benchmark](a.n)
    print(f"[{a.benchmark}] {len(items)} problems | model={model_id} "
          f"| workers={a.workers}", flush=True)

    metas = [it["meta"] for it in items]
    ckpt = Checkpoint(a.out, a.benchmark, model_id, metas)

    print(f"[{a.benchmark}] generating + grading via API ...", flush=True)
    run_eval(client, model_id, items, grade_fn, a.max_tokens, a.temperature,
             a.reasoning_effort or None, a.workers, a.max_retries, ckpt)

    correct = sum(1 for c in ckpt.correct if c)
    acc = correct / max(len(items), 1)
    empties = sum(1 for t in ckpt.texts if not t)
    print(f"{a.benchmark.upper()}  model={model_id}  n={len(items)}  "
          f"correct={correct}  acc={acc:.4f}  (empty_responses={empties})")

    ckpt.flush(final=True)
    print(f"Results written → {a.out}", flush=True)
    return acc


if __name__ == "__main__":
    main()
