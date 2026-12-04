"""OpenAI-API backend — the second flavour of the isolated problem-authoring worker.

WHY THIS EXISTS
---------------
`claude_code_agent.py` runs the authoring worker through `claude-agent-sdk` (the Claude
Code CLI → the native Anthropic `/v1/messages` surface). This module is a drop-in
VARIANT that runs the SAME authoring task against an OpenAI endpoint (api.openai.com, the
OpenRouter relay in `.env`, a vLLM server, …) so the problems can be authored by
GPT/Gemini/DeepSeek/… instead of Claude.

The task prompt is shared verbatim: both backends call
`claude_code_agent.build_author_task(...)`. Only the agent runtime differs — there is no
Claude Code harness here, so this file implements the minimal agent loop itself:

    model(tools=[read_file, write_file, bash])  ->  execute  ->  feed back

Those three tools are enough for the authoring procedure (read the reports/examples,
write `batch.json`, append to `problems.draft.jsonl`, run `verify.py`). The bash tool is
unrestricted, exactly like the `bypassPermissions` mode the Claude backend uses; run this
worker only on inputs you trust.

TWO API SURFACES (`api="auto"`, the default — you rarely need to think about this)
---------------------------------------------------------------------------------
`/v1/chat/completions` works for most models, but the gpt-5.6-* reasoning models (the
default `gpt-5.6-sol` among them) refuse function tools there — the endpoint says "use
/v1/responses or set reasoning_effort to 'none'", and giving up reasoning is the last
thing you want in a problem author. So the loop runs on either surface: it starts on chat
and switches to responses the moment the endpoint asks for it, on turn 1, before any
history exists. Pin one explicitly with `api="chat"` / `api="responses"` if needed.

CONDA ENV
---------
Run under an env that has the `openai` package (`train` has it — the `claude_sdk` env is
only needed for the Claude backend). Verification still shells out to the `train` python
via `--verify-python` / `VERIFY_PYTHON`, same as the Claude backend.

CREDENTIALS (from the repo-root `.env`; base + key always read from the SAME pair)
---------------------------------------------------------------------------------
    OPENAI_AGENT_API_BASE / OPENAI_AGENT_API_KEY            # explicit override, wins
    INTERNAL_OPENROUTER_API_BASE / INTERNAL_OPENROUTER_API_KEY   # the aggregator relay
    OPENAI_API_BASE (or OPENAI_BASE_URL) / OPENAI_API_KEY   # direct api.openai.com

The OpenRouter relay namespaces its ids (`openai/gpt-5`, `google/gemini-2.5-pro`); a bare
model name is namespaced automatically, mirroring `src/eval/eval_api.py`.

USAGE
-----
    # Through the shared CLI (identical flags to the Claude backend, plus --backend):
    python claude_code_agent.py author --backend openai --model gpt-5.6-sol \
        --reports  <apps_errors.md> <lcb_errors.md> <bcb_errors.md> \
        --examples <examples.md> \
        --out      workdir/<EXP>/rounds/round_YY \
        --counts 53 40 107

    # Or invoke this file directly (--backend openai is implied):
    python openai_agent.py author --model gpt-5.6-sol --reports A L B --out DIR --per-benchmark 10
    python openai_agent.py run --task "..." --cwd <dir>
    python openai_agent.py author ... --dry-run     # prompt + redacted config, no API call

Requires `pip install openai` (>=1.0).
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import time
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from claude_code_agent import DEFAULT_ENV, load_dotenv  # noqa: E402  (shared with the Claude backend)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
logger = logging.getLogger("openai_agent")

DEFAULT_MODEL = "gpt-5.6-sol"

# Vendor namespace an aggregator expects in front of a bare model name (longest prefix
# wins). Kept in sync with src/eval/eval_api.py — duplicated rather than imported
# because eval_api pulls in the graders and the whole eval dependency stack.
NAMESPACES = (("gemini", "google"), ("gpt", "openai"), ("chatgpt", "openai"),
              ("o1", "openai"), ("o3", "openai"), ("o4", "openai"),
              ("claude", "anthropic"), ("deepseek", "deepseek"),
              ("qwen", "qwen"), ("grok", "x-ai"), ("llama", "meta-llama"),
              ("mistral", "mistralai"), ("kimi", "moonshotai"), ("glm", "z-ai"))

# base_env / key_env are the .env names; `namespaced` marks an aggregator that wants
# `vendor/model` ids. First fully-configured entry wins, so the list is a preference order:
# an explicitly-set direct OpenAI key beats the shared aggregator relay (which fronts many
# vendors but is the flakier route — a banned/expired relay key would otherwise shadow a
# perfectly good OPENAI_API_KEY). `--model vendor/x` still forces aggregator-style ids.
ROUTES = [
    {"name": "openai-agent", "base_env": "OPENAI_AGENT_API_BASE", "key_env": "OPENAI_AGENT_API_KEY"},
    {"name": "openai", "base_env": "OPENAI_API_BASE", "key_env": "OPENAI_API_KEY",
     "alt_base_env": "OPENAI_BASE_URL", "default_base": "https://api.openai.com/v1"},
    {"name": "openrouter", "base_env": "INTERNAL_OPENROUTER_API_BASE",
     "key_env": "INTERNAL_OPENROUTER_API_KEY", "namespaced": True},
]

MAX_TOOL_OUTPUT = 20000   # chars of a single tool result fed back to the model
BASH_TIMEOUT = 1800       # default per-command timeout (verify.py over ~200 problems is slow)


# ---------------------------------------------------------------------------
# Route / model resolution
# ---------------------------------------------------------------------------

def resolve_route(model_name: str, env_path: str = DEFAULT_ENV) -> Dict[str, Any]:
    """Return {name, base_url, api_key, model} for the first configured OpenAI route.

    Base and key always come from the same pair, so a half-configured name can never
    mix one relay's URL with another's key. Bare model names are namespaced for
    aggregator routes (`gpt-5` -> `openai/gpt-5`).
    """
    load_dotenv(env_path)
    for route in ROUTES:
        key = os.environ.get(route["key_env"])
        base = (os.environ.get(route["base_env"])
                or (os.environ.get(route["alt_base_env"]) if route.get("alt_base_env") else None)
                or route.get("default_base"))
        if key and base:
            return {"name": route["name"], "base_url": base.rstrip("/"), "api_key": key,
                    "model": _namespace_model(model_name, route.get("namespaced", False))}
    return {}


def _namespace_model(model: str, namespaced: bool) -> str:
    if not namespaced or "/" in model:
        return model
    m = model.lower()
    hits = [(pref, ns) for pref, ns in NAMESPACES if m.startswith(pref)]
    if not hits:
        return model  # unknown vendor: send as-is and let the relay decide
    return f"{max(hits, key=lambda h: len(h[0]))[1]}/{model}"


def redacted_route(route: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(route)
    k = out.get("api_key")
    if k:
        out["api_key"] = (k[:6] + "…" + k[-4:]) if len(k) > 12 else "set"
    return out


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

TOOLS = [
    {"type": "function", "function": {
        "name": "read_file",
        "description": "Read a UTF-8 text file from disk. Use this for every input file "
                       "named in the task (error reports, examples template).",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "Absolute path, or relative to the working directory."},
            "offset": {"type": "integer", "description": "1-indexed first line to read (default 1)."},
            "limit": {"type": "integer", "description": "Max number of lines to read (default: whole file)."},
        }, "required": ["path"]},
    }},
    {"type": "function", "function": {
        "name": "write_file",
        "description": "Write (create or overwrite) a text file. Parent directories are created. "
                       "Use this to write the batch JSON file.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"},
            "content": {"type": "string"},
        }, "required": ["path", "content"]},
    }},
    {"type": "function", "function": {
        "name": "bash",
        "description": "Run a shell command in the working directory and return its "
                       "stdout/stderr/exit code. Use for appending batches to the draft and "
                       "for running the verify script.",
        "parameters": {"type": "object", "properties": {
            "command": {"type": "string"},
            "timeout_sec": {"type": "integer", "description": f"Default {BASH_TIMEOUT}."},
        }, "required": ["command"]},
    }},
]


def _truncate(text: str, limit: int = MAX_TOOL_OUTPUT) -> str:
    if len(text) <= limit:
        return text
    head, tail = text[: limit // 2], text[-limit // 2:]
    return f"{head}\n\n... [{len(text) - limit} chars truncated] ...\n\n{tail}"


def _exec_tool(name: str, args: Dict[str, Any], cwd: str) -> str:
    """Execute one tool call and return the string fed back to the model."""
    try:
        if name == "read_file":
            path = os.path.join(cwd, args["path"]) if not os.path.isabs(args["path"]) else args["path"]
            with open(path, errors="replace") as f:
                lines = f.readlines()
            offset = max(1, int(args.get("offset") or 1))
            limit = args.get("limit")
            chunk = lines[offset - 1:] if not limit else lines[offset - 1: offset - 1 + int(limit)]
            return _truncate("".join(chunk)) or "(empty file)"

        if name == "write_file":
            path = os.path.join(cwd, args["path"]) if not os.path.isabs(args["path"]) else args["path"]
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            content = args.get("content") or ""
            with open(path, "w") as f:
                f.write(content)
            return f"wrote {len(content)} chars to {path}"

        if name == "bash":
            timeout = int(args.get("timeout_sec") or BASH_TIMEOUT)
            proc = subprocess.run(args["command"], shell=True, cwd=cwd, timeout=timeout,
                                  capture_output=True, text=True, errors="replace")
            parts = [f"exit_code: {proc.returncode}"]
            if proc.stdout:
                parts.append(f"stdout:\n{proc.stdout}")
            if proc.stderr:
                parts.append(f"stderr:\n{proc.stderr}")
            return _truncate("\n".join(parts))

        return f"error: unknown tool {name!r}"
    except KeyError as exc:
        return f"error: missing required argument {exc}"
    except subprocess.TimeoutExpired:
        return f"error: command timed out after {args.get('timeout_sec') or BASH_TIMEOUT}s"
    except Exception as exc:  # noqa: BLE001 — tool errors are model-visible, not fatal
        return f"error: {type(exc).__name__}: {exc}"


SYSTEM_PROMPT = """You are an autonomous coding agent working on a local machine.

You have three tools: `read_file`, `write_file`, and `bash` (runs in the working directory).
Where the task says "the Read tool", use `read_file`. Whenever the task shows a shell command,
run it with `bash` and check its exit code and output before moving on.

Work independently to completion: do not ask the user questions, do not stop to report
partial progress, and do not describe what you are about to do instead of doing it. Keep
plain-text messages short — put the real work in tool calls. Every file you produce must be
written to disk with `write_file` or `bash`, never pasted into a message.

Reply with plain text only when the whole task is finished; that final message is your
report and ends the run."""


# ---------------------------------------------------------------------------
# Conversation drivers — one per API surface
# ---------------------------------------------------------------------------
# Two OpenAI surfaces can serve a tool-using agent, and which one a model accepts is not
# a matter of taste: the gpt-5.6-* reasoning models reject function tools on
# /v1/chat/completions outright ("use /v1/responses or set reasoning_effort to 'none'"),
# and dropping reasoning is exactly what you do not want in a problem author. So the loop
# below is written against a tiny driver interface — send() / add_tool_result() / add_user()
# — with one implementation per surface, and `api="auto"` starts on chat and switches to
# responses the moment the endpoint asks for it (only ever on turn 1, before any history).

class _ToolCall(NamedTuple):
    id: str
    name: str
    arguments: str


class _NeedsResponsesAPI(Exception):
    """Raised when the endpoint says this model needs /v1/responses for function tools."""


# Same three tools, flattened into the Responses API's shape.
RESPONSES_TOOLS = [{"type": "function", "name": t["function"]["name"],
                    "description": t["function"]["description"],
                    "parameters": t["function"]["parameters"]} for t in TOOLS]


class _ChatConversation:
    """/v1/chat/completions driver (the widely-compatible surface)."""

    api = "chat"

    def __init__(self, client: Any, model: str, system: str, prompt: str):
        self.client, self.model = client, model
        self.messages: List[Dict[str, Any]] = [{"role": "system", "content": system},
                                               {"role": "user", "content": prompt}]

    def send(self) -> Tuple[str, List[_ToolCall], Tuple[int, int]]:
        resp = self.client.chat.completions.create(
            model=self.model, messages=self.messages, tools=TOOLS, tool_choice="auto")
        if not resp.choices:
            raise RuntimeError("empty response (no choices)")
        msg = resp.choices[0].message
        calls = [_ToolCall(c.id, c.function.name, c.function.arguments or "{}")
                 for c in (msg.tool_calls or [])]
        text = msg.content or ""
        # The assistant turn must be echoed back verbatim — tool results reference its ids.
        # `tool_calls` is omitted (not null) when there are none: OpenAI tolerates a null,
        # but stricter compatible servers (Moonshot among them) reject it.
        turn: Dict[str, Any] = {"role": "assistant", "content": text}
        if calls:
            turn["tool_calls"] = [{"id": c.id, "type": "function",
                                   "function": {"name": c.name, "arguments": c.arguments}}
                                  for c in calls]
        self.messages.append(turn)
        u = getattr(resp, "usage", None)
        return text, calls, ((getattr(u, "prompt_tokens", 0) or 0) if u else 0,
                             (getattr(u, "completion_tokens", 0) or 0) if u else 0)

    def add_tool_result(self, call: _ToolCall, output: str) -> None:
        self.messages.append({"role": "tool", "tool_call_id": call.id, "content": output})

    def add_user(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})


class _ResponsesConversation:
    """/v1/responses driver — required by gpt-5.6-*, and it keeps the reasoning state.

    Runs stateless (`store=False`), so every output item the model produced — including the
    reasoning items — is fed back verbatim in the next request; that is what preserves the
    chain of thought across tool calls.
    """

    api = "responses"

    def __init__(self, client: Any, model: str, system: str, prompt: str):
        self.client, self.model, self.system = client, model, system
        self.input: List[Dict[str, Any]] = [{"role": "user", "content": prompt}]

    def send(self) -> Tuple[str, List[_ToolCall], Tuple[int, int]]:
        resp = self.client.responses.create(
            model=self.model, instructions=self.system, input=self.input,
            tools=RESPONSES_TOOLS, tool_choice="auto", store=False)
        self.input += [item.model_dump(exclude_none=True) for item in resp.output]
        calls = [_ToolCall(item.call_id, item.name, item.arguments or "{}")
                 for item in resp.output if getattr(item, "type", None) == "function_call"]
        u = getattr(resp, "usage", None)
        return (resp.output_text or "", calls,
                ((getattr(u, "input_tokens", 0) or 0) if u else 0,
                 (getattr(u, "output_tokens", 0) or 0) if u else 0))

    def add_tool_result(self, call: _ToolCall, output: str) -> None:
        self.input.append({"type": "function_call_output", "call_id": call.id, "output": output})

    def add_user(self, text: str) -> None:
        self.input.append({"role": "user", "content": text})


def _new_conversation(api: str, client: Any, model: str, prompt: str):
    cls = _ResponsesConversation if api == "responses" else _ChatConversation
    return cls(client, model, SYSTEM_PROMPT, prompt)


# ---------------------------------------------------------------------------
# Agent loop
# ---------------------------------------------------------------------------

def run_agent(
    task: str,
    cwd: str,
    model_name: str = DEFAULT_MODEL,
    files: Optional[List[str]] = None,
    max_turns: int = 110,
    timeout: Optional[int] = 3600,
    env_path: str = DEFAULT_ENV,
    completion_check_path: Optional[str] = None,
    api: str = "auto",
    route: Optional[Dict[str, Any]] = None,
    label: str = "OpenAIAgent",
    trace_prefix: str = "openai_agent",
) -> Tuple[bool, str]:
    """Run the task to completion against an OpenAI-compatible endpoint.

    Mirrors `claude_code_agent.run_agent`'s signature and return value — (success,
    final_text) — so the backends are interchangeable.

    `completion_check_path`: if given and the model produces a final answer while that
    file still does not exist, it is nudged to keep working (at most twice). Non-harness
    models otherwise like to declare victory a step early.

    `api`: "auto" (start on chat.completions, switch to responses if the endpoint requires
    it for function tools), or "chat" / "responses" to pin one surface.

    `route` / `label` / `trace_prefix`: sibling backends that speak the same wire protocol
    (see [kimi_agent.py](kimi_agent.py)) reuse this loop by resolving their OWN credentials
    and passing the route in; the two strings only affect log lines and the trace filename.
    """
    try:
        from openai import OpenAI
    except ImportError:
        return False, "openai is not installed. Run: pip install openai"

    route = route or resolve_route(model_name, env_path)
    if not route:
        return False, (f"No OpenAI-compatible credentials found. Set one of "
                       f"OPENAI_AGENT_API_* / INTERNAL_OPENROUTER_API_* / OPENAI_API_* "
                       f"(base + key from the same pair) in {env_path}.")

    cwd = os.path.abspath(cwd)
    os.makedirs(cwd, exist_ok=True)
    logger.info(f"🤖 {label} starting in {cwd} (route={route['name']}, model={route['model']})")

    prompt = (
        f"{task}\n\n"
        f"Working directory: {cwd}\n"
        f"Save all generated files under this working directory (or the explicit output "
        f"paths named in the task). Do NOT write to /tmp or your home directory."
    )
    if files:
        abs_files = [os.path.abspath(f) for f in files if os.path.isfile(f)]
        if abs_files:
            prompt += "\n\nAvailable files:\n" + "\n".join(abs_files)

    # Per-request HTTP timeout. Long apps/stdin authoring turns on kimi-k3 routinely exceed
    # 600s and were being killed mid-generation ("APITimeoutError: Request timed out"), so the
    # shard died with nothing drafted. Configurable via AGENT_HTTP_TIMEOUT; default unchanged
    # at 600s so the openai backend behaves exactly as before.
    _http_timeout = float(os.environ.get("AGENT_HTTP_TIMEOUT", "600"))
    client = OpenAI(base_url=route["base_url"], api_key=route["api_key"],
                    timeout=_http_timeout, max_retries=0)
    conv = _new_conversation("chat" if api == "auto" else api, client, route["model"], prompt)

    trace: List[Dict[str, Any]] = [{"type": "user", "content": prompt}]
    usage_total = {"input_tokens": 0, "output_tokens": 0}
    t_start = time.time()
    deadline = t_start + timeout if timeout else None
    nudges_left = 2
    result_text = ""

    for turn in range(1, max_turns + 1):
        if deadline and time.time() > deadline:
            _write_trace(trace, task, route["model"], time.time() - t_start, cwd, usage_total,
                         trace_prefix)
            return False, f"{label} timed out after {timeout}s"

        try:
            text, tool_calls, (n_in, n_out) = _send(conv)
        except _NeedsResponsesAPI:
            # Only reachable on turn 1 (the endpoint rejects the request outright), so no
            # history is lost by rebuilding the conversation on the other surface.
            logger.info(f"↪ {route['model']} needs /v1/responses for function tools — switching")
            conv = _new_conversation("responses", client, route["model"], prompt)
            try:
                text, tool_calls, (n_in, n_out) = _send(conv)
            except Exception as exc:  # noqa: BLE001
                _write_trace(trace, task, route["model"], time.time() - t_start, cwd,
                             usage_total, trace_prefix)
                return False, f"{label} failed on /v1/responses: {exc}"
        except Exception as exc:  # noqa: BLE001
            _write_trace(trace, task, route["model"], time.time() - t_start, cwd, usage_total,
                         trace_prefix)
            return False, f"{label} failed: {exc}"

        usage_total["input_tokens"] += n_in
        usage_total["output_tokens"] += n_out
        trace.append({"type": "assistant", "text": text,
                      "tool_calls": [{"name": c.name, "arguments": c.arguments}
                                     for c in tool_calls]})

        if not tool_calls:
            result_text = text
            if (completion_check_path and not os.path.exists(completion_check_path)
                    and nudges_left > 0):
                nudges_left -= 1
                logger.info(f"↻ final answer but {completion_check_path} missing — nudging "
                            f"({nudges_left} nudge(s) left)")
                conv.add_user(
                    f"{completion_check_path} does not exist yet, so the task is not "
                    f"finished. Continue working — author/append the remaining problems "
                    f"and run the verify command — then report.")
                trace.append({"type": "nudge", "path": completion_check_path})
                continue
            logger.info(f"✅ done in {turn} turns ({len(result_text)} chars, "
                        f"{usage_total['output_tokens']} output tokens)")
            _write_trace(trace, task, route["model"], time.time() - t_start, cwd, usage_total,
                         trace_prefix)
            return True, result_text

        for call in tool_calls:
            try:
                args = json.loads(call.arguments or "{}")
            except json.JSONDecodeError as exc:
                out = f"error: arguments were not valid JSON ({exc}). Re-issue the call."
            else:
                preview = args.get("command") or args.get("path") or ""
                logger.info(f"  [{turn}] {call.name} {str(preview)[:120]}")
                out = _exec_tool(call.name, args, cwd)
            trace.append({"type": "tool_result", "name": call.name, "output": out[:4000]})
            conv.add_tool_result(call, out)

    _write_trace(trace, task, route["model"], time.time() - t_start, cwd, usage_total,
                 trace_prefix)
    return False, f"{label} hit the {max_turns}-turn limit without a final answer"


# The endpoint's way of saying "this model does tools only on /v1/responses".
_RESPONSES_HINT = "/v1/responses"


def _send(conv, max_retries: int = 3) -> Tuple[str, List[_ToolCall], Tuple[int, int]]:
    """One model call with retries. Raises _NeedsResponsesAPI to trigger the API switch."""
    last_exc: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        try:
            return conv.send()
        except Exception as exc:  # noqa: BLE001
            if conv.api == "chat" and _RESPONSES_HINT in str(exc):
                raise _NeedsResponsesAPI(str(exc)) from exc
            last_exc = exc
            logger.error(f"❌ API error (attempt {attempt}/{max_retries}): "
                         f"{type(exc).__name__}: {exc}")
            if attempt < max_retries:
                time.sleep(2 * attempt)
    raise last_exc if last_exc else RuntimeError("send failed with no exception")


def _write_trace(trace, task, model, elapsed_sec, workdir, usage, prefix="openai_agent") -> None:
    """Write the full message trace to <workdir>/<prefix>_trace_<ts>.json."""
    if not trace:
        return
    payload = {"model": model, "elapsed_sec": round(elapsed_sec, 2), "task_preview": task,
               "usage": usage, "n_messages": len(trace), "messages": trace}
    path = os.path.join(workdir, f"{prefix}_trace_{time.strftime('%Y%m%d_%H%M%S')}.json")
    try:
        with open(path, "w") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
    except OSError:
        pass


if __name__ == "__main__":
    # Thin passthrough: the CLI lives in claude_code_agent.py (shared flags for both
    # backends); running this file directly just pins --backend openai.
    import claude_code_agent

    if "--backend" not in sys.argv:
        sys.argv[1:1] = ["--backend", "openai"]
    sys.exit(claude_code_agent.main())
