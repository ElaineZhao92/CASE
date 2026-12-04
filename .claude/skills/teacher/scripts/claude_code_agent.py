"""Isolated problem-authoring worker — Claude Code SDK backend + OpenAI-API variant.

TWO SEPARATE MODULES (do not conflate them)
-------------------------------------------
  * Claude Code AGENT (the orchestrator) = the `teacher` skill loop driven by the main
    CLI + monitor. It sees everything — failures.json, results.tsv — analyses failures into
    sanitised error reports (Fn 1), launches THIS worker, and launches GRPO training.

  * Claude Code SDK (THIS FILE) = an isolated authoring worker the agent spawns via
    `claude-agent-sdk` (→ AWS Claude API). It is intentionally walled off: its ONLY inputs
    are the parameters the agent passes — the three sanitised error-report paths, the
    examples-template path, and the per-benchmark count. It authors + self-verifies the
    problems in its OWN context and writes `claude_problems.json`; only a short summary
    returns to the agent.


THREE BACKENDS FOR THAT WORKER (`--backend`)
--------------------------------------------
  * `claude-code` (default, THIS FILE) — `claude-agent-sdk` → the Claude Code CLI, which
    speaks the NATIVE Anthropic `/v1/messages` surface. Needs the `claude_sdk` env.

  * `openai` ([openai_agent.py](openai_agent.py)) — the same authoring task run against an
    OpenAI endpoint (api.openai.com, the OpenRouter relay, a local vLLM server), with a
    small built-in agent loop over read_file/write_file/bash. It drives whichever surface
    the model accepts for tools — `/v1/chat/completions`, or `/v1/responses` for the
    gpt-5.6-* reasoning models. Needs only `pip install openai` (present in `train`).

  * `kimi` ([kimi_agent.py](kimi_agent.py)) — Kimi/Moonshot, whose API is OpenAI-compatible;
    it reuses the loop above with its own `KIMI_API_*` credentials and model ids. Same env
    (`train`) as the openai backend.

Why a second module and not just another entry in the credential chain below: the CLI
protocol is Anthropic-native, so pointing ANTHROPIC_BASE_URL at an OpenAI-compatible relay
does not make GPT usable — the relay has no `/v1/messages`, and the aws-claude relay that
does serves Claude ids only (`gpt-5` → 404). Only the wire protocol differs, though: both
backends share `build_author_task()` below, so the prompt, the draft/batch files, and the
final `verify.py` pass are identical. (If you ever get an Anthropic-compatible gateway that
fronts GPT — litellm's `/v1/messages`, say — then the one-line route swap DOES work: point
INTERNAL_ANTHROPIC_API_* at it and pass `--model`, no new backend needed.)


CONDA ENVIRONMENTS (IMPORTANT — two different envs)
---------------------------------------------------
The `claude-agent-sdk` is installed ONLY in the `claude_sdk` conda env (kept separate
from `train` because the SDK conflicts with the training/eval packages). So:

  * RUN THIS SCRIPT with the `claude_sdk` python, e.g.
        conda run -n claude_sdk python claude_code_agent.py author ...
    (or use the absolute interpreter `.../envs/claude_sdk/bin/python`).

  * The inner `verify.py` step exec's each reference solution IN-PROCESS, so it
    must run under an env that has the problem dependencies (numpy/pandas/… for bcb) and
    that matches the real training grader. `claude_sdk` has none of those — `train` does.
    This script therefore points the agent at the `train` python for verification. Override
    with `--verify-python` or `VERIFY_PYTHON` in `.env`; the default auto-derives the
    sibling `train` env from the running interpreter.

CREDENTIALS
-----------
Read from a `.env` file at the repo root (never hard-coded, `.env` is git-ignored).
The first pair that is set wins; both names in a pair must come from the same relay:

    AWS_CLAUDE_API_BASE / AWS_CLAUDE_API_KEY                  # preferred
    INTERNAL_ANTHROPIC_API_BASE / INTERNAL_ANTHROPIC_API_KEY  # the aws-claude relay
    ANTHROPIC_BASE_URL / ANTHROPIC_API_KEY                    # direct api.anthropic.com

The chosen base/key are mapped onto ANTHROPIC_BASE_URL / ANTHROPIC_API_KEY for the
CLI subprocess. Optionally:

    VERIFY_PYTHON=...            # python used for verify.py (train env)

USAGE
-----
    # Authoring entrypoint the agent invokes (run under claude_sdk). Inputs = the three
    # sanitised report paths (apps lcb bcb order), examples template, output dir, count:
    conda run -n claude_sdk python claude_code_agent.py author \
        --reports  <apps_errors.md> <lcb_errors.md> <bcb_errors.md> \
        --examples <examples.md> \
        --out      workdir/<EXP>/rounds/round_YY \
        --per-benchmark 10            # or: --counts 53 40 107

    # Same authoring run through an API variant (run under `train`, no claude_sdk):
    conda run -n train python claude_code_agent.py author --backend openai --model gpt-5.6-sol \
        --reports  <apps_errors.md> <lcb_errors.md> <bcb_errors.md> \
        --examples <examples.md> \
        --out      workdir/<EXP>/rounds/round_YY \
        --counts 53 40 107

    # ... or with Kimi as the teacher (--backend kimi, KIMI_API_* creds):
    conda run -n train python claude_code_agent.py author --backend kimi --model kimi-k3 \
        --reports A L B --examples <examples.md> --out <round_YY> --counts 53 40 107

    # Free-form task:
    conda run -n claude_sdk python claude_code_agent.py run --task "..." --cwd <dir>

    # Compose + print the prompt/env without calling the API (no SDK needed):
    python3 claude_code_agent.py author --reports A L B --out DIR --per-benchmark 10 --dry-run

Requires (for non-dry-run): the `claude_sdk` env (`pip install claude-agent-sdk`, which
bundles the `claude` CLI).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
logger = logging.getLogger("claude_code_agent")

# This file: <repo>/.claude/skills/teacher/scripts/claude_code_agent.py
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SKILL_DIR = os.path.dirname(SCRIPT_DIR)                 # .../skills/teacher
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", "..", ".."))
DEFAULT_ENV = os.path.join(REPO_ROOT, ".env")

# Common HTTP status codes the Claude Code CLI reports via api_error_status.
_HTTP_STATUS_HINT = {
    400: "bad request", 401: "unauthorized", 403: "forbidden", 404: "not found",
    408: "request timeout", 429: "rate limited", 500: "server error",
    502: "bad gateway", 503: "service unavailable", 504: "gateway timeout",
    529: "overloaded",
}


# ---------------------------------------------------------------------------
# .env loading + credential / model resolution
# ---------------------------------------------------------------------------

def load_dotenv(path: str = DEFAULT_ENV) -> Dict[str, str]:
    """Dependency-free .env parser. Loads KEY=VALUE lines into os.environ.

    Does not overwrite variables already present in the environment (so an explicit
    export still wins). Ignores blank lines, `# comments`, and an optional leading
    `export `. Strips matching surrounding single/double quotes from the value.
    """
    loaded: Dict[str, str] = {}
    if not os.path.isfile(path):
        return loaded
    with open(path) as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export "):]
            key, _, val = line.partition("=")
            key, val = key.strip(), val.strip()
            if (len(val) >= 2) and val[0] == val[-1] and val[0] in ("'", '"'):
                val = val[1:-1]
            loaded[key] = val
            os.environ.setdefault(key, val)
    return loaded


def build_cli_env(model_name: str, env_path: str = DEFAULT_ENV) -> Tuple[Dict[str, str], str]:
    """Return (subprocess_env, model) for the Claude Code CLI.

    Credentials come from the environment (populated from `.env`), tried in order:
    AWS_CLAUDE_* -> INTERNAL_ANTHROPIC_* -> ANTHROPIC_*. They are mapped onto the
    ANTHROPIC_* vars the CLI subprocess expects. Base and key are read from the
    SAME pair, so a half-configured name never mixes one relay's URL with
    another's key.

    Note the CLI speaks the native Anthropic surface (/v1/messages), not the
    OpenAI-compatible one src/eval/eval_api.py uses — INTERNAL_ANTHROPIC_*
    serves both, but INTERNAL_OPENROUTER_* is deliberately NOT in this chain: it
    namespaces its ids (`anthropic/claude-...`) and is not a drop-in for the CLI.
    """
    load_dotenv(env_path)

    # Bedrock (behind the AWS Claude proxy) rejects the anthropic-beta header flags
    # Claude Code sends by default (e.g. context-1m); disable them.
    env: Dict[str, str] = {
        "IS_SANDBOX": "1",
        "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS": "1",
    }

    key = base = None
    for prefix in ("AWS_CLAUDE", "INTERNAL_ANTHROPIC", "ANTHROPIC"):
        k = (os.environ.get(f"{prefix}_API_KEY")
             or (os.environ.get("ANTHROPIC_AUTH_TOKEN") if prefix == "ANTHROPIC" else None))
        if k:
            key = k
            base = (os.environ.get(f"{prefix}_API_BASE")
                    or (os.environ.get("ANTHROPIC_BASE_URL") if prefix == "ANTHROPIC" else None))
            break

    if key:
        env["ANTHROPIC_API_KEY"] = key
    if base:
        base = base.rstrip("/")
        if base.endswith("/v1"):
            base = base[:-3]
        env["ANTHROPIC_BASE_URL"] = base

    return env, model_name


def _describe_cli_error(exc: Exception, result_msg: Any) -> str:
    """Turn the SDK's misleading 'error result: success' into an actionable message."""
    status = getattr(result_msg, "api_error_status", None) if result_msg is not None else None
    if status is not None:
        return f"Claude Code API error: HTTP {status} ({_HTTP_STATUS_HINT.get(status, 'API error')})"
    return str(exc)


# ---------------------------------------------------------------------------
# Core agent runner (standalone — no framework dependency)
# ---------------------------------------------------------------------------

async def run_agent(
    task: str,
    cwd: str,
    model_name: str = "claude-opus-5",
    files: Optional[List[str]] = None,
    max_turns: int = 110,
    timeout: Optional[int] = 3600,
    env_path: str = DEFAULT_ENV,
) -> Tuple[bool, str]:
    """Run one Claude Code agent query to completion. Returns (success, final_text)."""
    try:
        from claude_agent_sdk import (
            ClaudeAgentOptions,
            CLINotFoundError,
            ResultMessage,
            query,
        )
    except ImportError:
        return False, "claude-agent-sdk is not installed. Run: pip install claude-agent-sdk"

    cwd = os.path.abspath(cwd)
    os.makedirs(cwd, exist_ok=True)
    logger.info(f"🤖 ClaudeCodeAgent starting in {cwd}")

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

    env, model = build_cli_env(model_name, env_path)
    if "ANTHROPIC_API_KEY" not in env:
        return False, (f"No API key found. Set one of AWS_CLAUDE_API_KEY / "
                       f"INTERNAL_ANTHROPIC_API_KEY / ANTHROPIC_API_KEY (with the "
                       f"matching *_API_BASE) in {env_path}.")

    options = ClaudeAgentOptions(
        cwd=cwd,
        permission_mode="bypassPermissions",
        max_turns=max_turns,
        model=model,
        env=env,
    )

    trace: List[Dict[str, Any]] = []
    result_text = ""
    t_start = time.time()
    max_retries = 2
    succeeded = timed_out = False
    last_error_detail = "unknown error"

    for attempt in range(1, max_retries + 2):
        trace, result_text, last_result_msg = [], "", None
        try:
            async with asyncio.timeout(timeout):
                async for message in query(prompt=prompt, options=options):
                    trace.append(_serialize_message(message))
                    if isinstance(message, ResultMessage):
                        last_result_msg = message
                        result_text = message.result or ""
            succeeded = True
            break
        except CLINotFoundError:
            _write_trace(trace, task, model, time.time() - t_start, cwd)
            return False, "Claude Code CLI not found. Install it with: pip install claude-agent-sdk"
        except (asyncio.TimeoutError, TimeoutError):
            timed_out = True
            last_error_detail = f"timed out after {timeout}s"
            logger.error(f"⏱️ timed out after {timeout}s — aborting (no retry)")
            break
        except Exception as exc:  # noqa: BLE001
            last_error_detail = _describe_cli_error(exc, last_result_msg)
            logger.error(f"❌ error (attempt {attempt}/{max_retries + 1}): {last_error_detail}")
            if attempt <= max_retries:
                await asyncio.sleep(2 * attempt)

    _write_trace(trace, task, model, time.time() - t_start, cwd)

    if timed_out:
        return False, f"ClaudeCodeAgent timed out after {timeout}s"
    if not succeeded:
        return False, f"ClaudeCodeAgent failed after {max_retries + 1} attempts: {last_error_detail}"

    logger.info(f"✅ done ({len(result_text)} chars)")
    return True, result_text


# ---------------------------------------------------------------------------
# Fn 2 — authoring task
# ---------------------------------------------------------------------------

BENCHES = ("apps", "lcb", "bcb")


def default_verify_python() -> str:
    """Best-effort path to the `train` env python for the in-process verify step.

    The script runs under `claude_sdk` (which lacks numpy/pandas), but verify.py
    exec's reference solutions in-process and must match the training grader, which runs
    under `train`. Derive the sibling `train` interpreter from the running one; fall back to
    `python3` if that path doesn't exist.
    """
    exe = sys.executable or "python3"
    if "/envs/train/" in exe:
        return exe          # already the right env (the API backends run under train)
    if "/envs/claude_sdk/" in exe:
        cand = exe.replace("/envs/claude_sdk/", "/envs/train/")
        if os.path.exists(cand):
            return cand
    return "python3"


def resolve_verify_python(cli_arg: Optional[str]) -> str:
    return cli_arg or os.environ.get("VERIFY_PYTHON") or default_verify_python()


def build_author_task(reports: Dict[str, str], examples: str, out_dir: str,
                      counts: Dict[str, int], verify_python: str = "python3") -> str:
    """Compose the authoring instruction for the isolated SDK worker.

    Inputs are ONLY the (already sanitised) per-benchmark error reports + the examples
    template + the per-benchmark counts. The worker never receives failures.json and is
    explicitly told not to look for raw test data — analysis (Fn 1) is the orchestrator's job.
    """
    out_dir = os.path.abspath(out_dir)
    examples = os.path.abspath(examples)
    verify = os.path.join(SCRIPT_DIR, "verify.py")
    out_json = os.path.join(out_dir, "claude_problems.json")
    draft = os.path.join(out_dir, "problems.draft.jsonl")
    batch_json = os.path.join(out_dir, "batch.json")
    target = sum(counts[b] for b in BENCHES)
    budget_line = ", ".join(f"{b}={counts[b]}" for b in BENCHES)
    type_hint = {"apps": 'stdin', "lcb": 'stdin or functional', "bcb": 'unittest'}

    report_lines = "\n".join(
        f"- {b} error report (author EXACTLY {counts[b]} problems, test_type {type_hint[b]}): "
        f"{os.path.abspath(reports[b])}"
        for b in BENCHES
    )

    return f"""# Role

You are an ISOLATED problem-authoring worker for a teacher-guided curriculum GRPO loop. Work \
autonomously and finish only once the verified problems are written to disk.

You are sandboxed by design. Your ONLY inputs are the files listed under Inputs below. Do NOT \
read, search, glob, or open any other project file. In particular, do NOT look for the raw \
evaluation results, failures, or test datasets. The error reports are already sanitised to \
category level: drill those CATEGORIES, never an individual test item.

## Inputs (read with the Read tool; use these paths verbatim)

{report_lines}
- Authoring template (per-type dict shapes, required fields): {examples}
- Verify + write script: {verify}

## Output files

- Draft (you append to this): `{draft}`
  JSON Lines, ONE problem object per line. Every problem you author goes here.
- Final verified set (the verify step writes this, not you): `{out_json}`

## Authoring rules

1. Each problem targets a SPECIFIC pitfall named in a report, not a broad topic, and must NOT \
reuse any held-out test prompt.
2. Use each benchmark's NATIVE test form (this must match the real test distribution):
   - `apps`: `test_type` `"stdin"`, a full program reading stdin and printing stdout.
   - `lcb`: `test_type` `"stdin"` (Codeforces style) or `"functional"` (LeetCode style).
   - `bcb`: `test_type` `"unittest"`, a real `unittest.TestCase` named `TestCases` with several \
methods (type checks via `assertIsInstance`, value checks, edge cases, error paths via \
`assertRaises`); seed any randomness; entry_point `task_func`. Never collapse bcb into a \
single assert.
3. Every problem includes: `test_type`, `entry_point`, `problem`, `solutions` (a complete \
reference solution), `difficulty` (easy|medium|hard), a 1 to 2 sentence \
`question_design_reasoning`, and ONE test source. For `stdin` and `functional` give `inputs` \
only (the verifier auto-grounds outputs by running your reference solution). For `unittest` \
give `test` (the TestCase source). Exact per-type shapes are in {examples}.
4. No template-cloning, no duplicates, no ambiguous specs, one entry_point per problem.
5. **HARD ANTI-TEMPLATE RULE (non-negotiable).** Author every problem as a STANDALONE item,
   conceived on its own. You are FORBIDDEN to:
   - write any `gen_*.py` / `build_*.py` / generator script that batch-instantiates problems via
     an `add(...)`/loop/`PROBS` list — build each problem object directly and independently;
   - organise authoring as "one script/section per report cluster, then enumerate N variants of it";
   - emit two problems that share the same I/O shape + answer type + solution skeleton with only
     parameters/nouns swapped (e.g. several "read n (and k) → print one number mod 1e9+7" counting
     problems). That is a MOLD and is the exact failure this rule exists to stop.
   Within a single report pitfall, consecutive problems MUST differ on at least two of:
   {{input format/shape, output/answer type, narrative domain, core algorithm, size regime}}.
   A report cluster is a *diagnosis*, NOT a template to enumerate — turn each pitfall into a few
   genuinely different tasks, not parameter-swapped clones. Prefer breadth of distinct shapes over
   hitting the exact count; if you cannot make a problem meaningfully different, author fewer.

## Procedure: author in SMALL BATCHES of at most 10 problems

Emitting all {target} problems in one response risks truncation, timeouts, and quality drop. \
So author in small batches and append each batch to the draft as you go.

1. Start fresh by removing any stale draft from a previous run:
   ```
   rm -f {draft}
   ```
2. Pick one benchmark and one specific, still-uncovered pitfall from its report. Keep a \
running coverage list in your head of every (benchmark, pitfall, entry_point) you have \
authored, so you never repeat a problem and you spread the budget across ALL the distinct \
categories in each report.
3. Write a batch file `{batch_json}`: a JSON array of AT MOST 10 problem objects for that one \
benchmark (single `test_type`). AUTHOR these objects BY HAND as literal JSON — do NOT write a \
Python `gen_*.py`/`build_*.py` generator or any `add()`/loop that emits them (that path produces \
molds; see rule 5). Overwrite it each batch; it is scratch.
4. Append the batch to the draft, one object per line:
   ```
   python3 -c "import json; [print(json.dumps(o, ensure_ascii=False)) for o in json.load(open('{batch_json}'))]" >> {draft}
   ```
5. Repeat steps 2 to 4 until each benchmark reaches its budget ({budget_line}). Target total \
about {target}.

## Verify and finalize (run ONCE, at the very end)

Run the verify script on the full draft. This python is the `train` env with numpy/pandas, \
matching the training grader, so do NOT substitute `python3`:

```
{verify_python} {verify} {draft} --out {out_dir}
```

It grounds and self-verifies every drafted problem through the real grader, keeps only those \
scoring 1.0, drops the rest and any duplicates, and writes the survivors (each with its \
`test_type` and `test_json`) to {out_json}. If too many were dropped, append more batches to \
the draft and re-run this command.

## Finish

Reply with ONLY a short summary (do NOT paste the problems): how many passed verify, the \
per-benchmark counts, and confirm the path {out_json}."""


# ---------------------------------------------------------------------------
# Trace helpers
# ---------------------------------------------------------------------------

def _serialize_message(message: Any) -> Dict[str, Any]:
    """Convert an SDK message to a JSON-serializable dict."""
    try:
        from claude_agent_sdk import (
            AssistantMessage, ResultMessage, SystemMessage, TaskNotificationMessage,
            TaskProgressMessage, TaskStartedMessage, TextBlock, ThinkingBlock,
            ToolResultBlock, ToolUseBlock, UserMessage,
        )
    except ImportError:
        return {"type": type(message).__name__, "raw": str(message)}

    if isinstance(message, AssistantMessage):
        content = []
        for block in (message.content or []):
            if isinstance(block, TextBlock):
                content.append({"type": "text", "text": block.text})
            elif isinstance(block, ThinkingBlock):
                content.append({"type": "thinking", "thinking": block.thinking})
            elif isinstance(block, ToolUseBlock):
                content.append({"type": "tool_use", "id": block.id, "name": block.name,
                                "input": block.input})
            else:
                content.append({"type": type(block).__name__, "raw": str(block)})
        return {"type": "assistant", "content": content}

    if isinstance(message, UserMessage):
        content = []
        for block in (message.content or []):
            if isinstance(block, ToolResultBlock):
                content.append({"type": "tool_result", "tool_use_id": block.tool_use_id,
                                "content": block.content, "is_error": block.is_error})
            else:
                content.append({"type": type(block).__name__, "raw": str(block)})
        return {"type": "user", "content": content}

    if isinstance(message, ResultMessage):
        return {
            "type": "result", "result": message.result, "stop_reason": message.stop_reason,
            "usage": {
                "input_tokens": getattr(message.usage, "input_tokens", None),
                "output_tokens": getattr(message.usage, "output_tokens", None),
                "cache_read_input_tokens": getattr(message.usage, "cache_read_input_tokens", None),
                "cache_creation_input_tokens": getattr(message.usage, "cache_creation_input_tokens", None),
            } if message.usage else None,
        }

    if isinstance(message, TaskStartedMessage):
        return {"type": "task_started", "task_id": message.task_id,
                "description": message.description, "uuid": message.uuid,
                "session_id": message.session_id, "tool_use_id": message.tool_use_id,
                "task_type": message.task_type}
    if isinstance(message, TaskProgressMessage):
        return {"type": "task_progress", "subtype": getattr(message, "subtype", None),
                "data": getattr(message, "data", None)}
    if isinstance(message, TaskNotificationMessage):
        return {"type": "task_notification", "subtype": getattr(message, "subtype", None),
                "data": getattr(message, "data", None)}
    if isinstance(message, SystemMessage):
        return {"type": "system", "subtype": message.subtype,
                "data": getattr(message, "data", None)}
    return {"type": type(message).__name__, "raw": str(message)}


def _write_trace(trace, task, model, elapsed_sec, workdir) -> None:
    """Write the full message trace to <workdir>/claude_code_trace_<ts>.json."""
    if not trace:
        return
    payload = {"model": model, "elapsed_sec": round(elapsed_sec, 2), "task_preview": task,
               "n_messages": len(trace), "messages": trace}
    trace_path = os.path.join(workdir, f"claude_code_trace_{time.strftime('%Y%m%d_%H%M%S')}.json")
    try:
        with open(trace_path, "w") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
    except OSError:
        pass


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _redacted_env(env: Dict[str, str]) -> Dict[str, str]:
    out = dict(env)
    if out.get("ANTHROPIC_API_KEY"):
        k = out["ANTHROPIC_API_KEY"]
        out["ANTHROPIC_API_KEY"] = (k[:6] + "…" + k[-4:]) if len(k) > 12 else "set"
    return out


DEFAULT_MODELS = {"claude-code": "claude-opus-5", "openai": "gpt-5.6-sol",
                  "kimi": "kimi-k3"}
# The API backends that share the OpenAI wire protocol: backend name -> module name. Both
# expose the same resolve_route/redacted_route/run_agent surface, so they dispatch alike.
API_BACKENDS = {"openai": "openai_agent", "kimi": "kimi_agent"}
# backend/model default to None so an unset flag can fall through to AUTHOR_AGENT_BACKEND /
# AUTHOR_AGENT_MODEL — the pair `run_round_mix.sh` writes to workdir/<EXP>/teacher.env, so
# `set -a; . teacher.env; set +a` pins the whole experiment's teacher without a flag.
GLOBAL_DEFAULTS = {"backend": None, "model": None, "env": DEFAULT_ENV,
                   "max_turns": 110, "timeout": 3600, "dry_run": False, "verify_python": None}


def main() -> int:
    # The global flags live in a parent parser with SUPPRESS defaults, so they work both
    # BEFORE and AFTER the subcommand (`author ... --dry-run` too) and the subparser copy
    # never clobbers a value that was given ahead of the subcommand.
    common = argparse.ArgumentParser(add_help=False, argument_default=argparse.SUPPRESS)
    common.add_argument("--backend", choices=("claude-code", "openai", "kimi"),
                        help="agent runtime: claude-code (claude-agent-sdk → Anthropic "
                             "/v1/messages, needs the claude_sdk env), openai "
                             "(OpenAI-compatible /v1/chat/completions, needs `openai`), or "
                             "kimi (Moonshot, same protocol, KIMI_API_* creds). "
                             "Default: $AUTHOR_AGENT_BACKEND, else claude-code")
    common.add_argument("--model", help=f"default per backend: {DEFAULT_MODELS}")
    common.add_argument("--env", help="path to .env (default: repo root)")
    common.add_argument("--max-turns", type=int)
    common.add_argument("--timeout", type=int)
    common.add_argument("--dry-run", action="store_true",
                        help="compose and print the prompt + (redacted) creds, then exit — "
                             "no API call")
    common.add_argument("--verify-python",
                        help="python for the inner verify.py (default: train env; "
                             "or set VERIFY_PYTHON in .env)")

    ap = argparse.ArgumentParser(
        parents=[common],
        description="Standalone local authoring agent (Claude Code SDK or OpenAI API)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pa = sub.add_parser("author", parents=[common],
                        help="Author + self-verify problems from sanitised error reports "
                             "(isolated worker — no access to failures.json)")
    pa.add_argument("--reports", nargs=3, required=True, metavar=("APPS", "LCB", "BCB"),
                    help="the three sanitised error-report paths, in apps lcb bcb order")
    pa.add_argument("--out", required=True, help="output dir (round_YY) for claude_problems.json")
    pa.add_argument("--examples", default=os.path.join(SKILL_DIR, "examples", "examples.md"),
                    help="authoring template file (default: the skill's examples.md)")
    pa.add_argument("--per-benchmark", type=int, default=None,
                    help="author EXACTLY this many problems per benchmark")
    pa.add_argument("--counts", nargs=3, type=int, default=None, metavar=("APPS", "LCB", "BCB"),
                    help="explicit per-benchmark counts (apps lcb bcb); overrides --per-benchmark")

    pr = sub.add_parser("run", parents=[common], help="run a free-form task")
    pr.add_argument("--task", required=True)
    pr.add_argument("--cwd", default=SCRIPT_DIR)

    a = ap.parse_args()
    for key, val in GLOBAL_DEFAULTS.items():   # SUPPRESS means unset flags are absent
        if not hasattr(a, key):
            setattr(a, key, val)
    load_dotenv(a.env)  # so VERIFY_PYTHON (and creds) are available below
    a.backend = a.backend or os.environ.get("AUTHOR_AGENT_BACKEND") or "claude-code"
    if a.backend not in DEFAULT_MODELS:
        ap.error(f"unknown backend {a.backend!r} (from AUTHOR_AGENT_BACKEND); "
                 f"expected one of {sorted(DEFAULT_MODELS)}")
    model = a.model or os.environ.get("AUTHOR_AGENT_MODEL") or DEFAULT_MODELS[a.backend]
    check_path = None

    if a.cmd == "author":
        if a.counts:
            counts = dict(zip(BENCHES, a.counts))
        elif a.per_benchmark is not None:
            counts = {b: a.per_benchmark for b in BENCHES}
        else:
            ap.error("author needs --per-benchmark N or --counts APPS LCB BCB")
        missing = [r for r in a.reports if not os.path.isfile(r)]
        if missing:
            ap.error(f"error report(s) not found: {missing} — run Fn 1 (analysis) first")
        os.makedirs(a.out, exist_ok=True)
        verify_python = resolve_verify_python(a.verify_python)
        reports = dict(zip(BENCHES, [os.path.abspath(r) for r in a.reports]))
        task = build_author_task(reports, a.examples, a.out, counts, verify_python)
        cwd = SCRIPT_DIR  # run where verify.py lives
        check_path = os.path.join(os.path.abspath(a.out), "claude_problems.json")
    else:
        task = a.task
        cwd = a.cwd

    if a.backend in API_BACKENDS:
        import importlib

        backend = importlib.import_module(API_BACKENDS[a.backend])

        if a.dry_run:
            route = backend.resolve_route(model, a.env)
            print(f"=== backend ===\n{a.backend}")
            print("\n=== route (redacted) ===\n" + json.dumps(
                backend.redacted_route(route) or {"error": "no credentials configured"},
                indent=2))
            print("\n=== task prompt ===\n" + task)
            return 0
        success, text = backend.run_agent(
            task=task, cwd=cwd, model_name=model, max_turns=a.max_turns,
            timeout=a.timeout, env_path=a.env, completion_check_path=check_path,
        )
        print(text)
        return 0 if success else 1

    if a.dry_run:
        env, model = build_cli_env(model, a.env)
        print("=== backend ===\nclaude-code")
        print("\n=== model ===\n" + model)
        print("\n=== cli env (redacted) ===\n" + json.dumps(_redacted_env(env), indent=2))
        print("\n=== task prompt ===\n" + task)
        return 0

    success, text = asyncio.run(run_agent(
        task=task, cwd=cwd, model_name=model,
        max_turns=a.max_turns, timeout=a.timeout, env_path=a.env,
    ))
    print(text)
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
