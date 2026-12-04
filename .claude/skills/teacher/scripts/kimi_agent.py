"""Kimi (Moonshot) backend — the third flavour of the isolated problem-authoring worker.

WHY THIS EXISTS
---------------
`claude_code_agent.py` authors problems through the Claude Code SDK and
[openai_agent.py](openai_agent.py) runs the SAME task against an OpenAI endpoint. This
module is the Kimi/Moonshot variant: identical task, identical draft/verify pipeline, only
the model behind it changes — so a round can be authored by Kimi K3 instead of Claude or
GPT, and the three teachers stay comparable.

Moonshot's API is OpenAI-compatible (`/v1/chat/completions` with function tools), so the
agent loop itself is NOT duplicated here: this file resolves its own credentials and hands
the route to `openai_agent.run_agent`, which then logs and traces under the Kimi name. What
is genuinely Kimi-specific lives here — the `KIMI_*` credential chain, the default model,
and the `models` helper below.

Note there is no `/v1/responses` on Moonshot, so the loop is pinned to `/v1/chat/completions`
(`api="chat"`); the auto-switch that the gpt-5.6-* models need never fires.

CREDENTIALS (from the repo-root `.env`; base + key always read from the SAME pair)
---------------------------------------------------------------------------------
    KIMI_AGENT_API_BASE / KIMI_AGENT_API_KEY        # explicit override, wins
    KIMI_API_BASE / KIMI_API_KEY                    # the normal pair
    MOONSHOT_API_BASE / MOONSHOT_API_KEY            # vendor-named alias

`https://api.moonshot.ai` is the international endpoint (the repo's key authenticates there;
it is the default when no base is set) and `https://api.moonshot.cn` the mainland one. Keys
are NOT interchangeable between the two — a mismatch is a flat 401 — which is why the base
always comes from the same pair as the key.

MODEL IDS
---------
The exact Moonshot id changes with each release (as of 2026-08 the endpoint serves
`kimi-k3`, `kimi-k2.7-code`, `kimi-k2.6`, …), so DEFAULT_MODEL is only a starting point —
ask the endpoint what it actually serves:

    conda run -n train python kimi_agent.py models

and pin the answer with `--model` (or `AUTHOR_AGENT_MODEL` / `TEACHER_MODEL` at launch).

CONDA ENV
---------
Run under `train` — it has the `openai` package, which is all this backend needs (the
`claude_sdk` env is only for the Claude Code backend). Verification still shells out to the
`train` python via `--verify-python` / `VERIFY_PYTHON`, same as the other backends.

USAGE
-----
    # Through the shared CLI (identical flags to the other backends, plus --backend):
    conda run -n train python claude_code_agent.py author --backend kimi --model kimi-k3 \
        --reports  <apps_errors.md> <lcb_errors.md> <bcb_errors.md> \
        --examples <examples.md> \
        --out      workdir/<EXP>/rounds/round_YY \
        --counts 53 40 107

    # Or invoke this file directly (--backend kimi is implied):
    python kimi_agent.py author --reports A L B --out DIR --per-benchmark 10
    python kimi_agent.py author ... --dry-run     # prompt + redacted config, no API call
    python kimi_agent.py models                   # list the ids this key can call

Requires `pip install openai` (>=1.0).
"""

from __future__ import annotations

import json
import logging
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import openai_agent  # noqa: E402  (the shared agent loop)
from claude_code_agent import DEFAULT_ENV, load_dotenv  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
logger = logging.getLogger("kimi_agent")

# Confirmed live on 2026-08-05; re-check with `python kimi_agent.py models` and override
# with --model, since Moonshot renames/retires ids across releases.
DEFAULT_MODEL = "kimi-k3"

DEFAULT_BASE = "https://api.moonshot.ai/v1"   # international; mainland is api.moonshot.cn/v1

# First fully-configured pair wins, so this list is a preference order. Base and key are
# always taken from the SAME entry — a .cn key against the .ai base is an auth failure.
ROUTES = [
    {"name": "kimi-agent", "base_env": "KIMI_AGENT_API_BASE", "key_env": "KIMI_AGENT_API_KEY"},
    {"name": "kimi", "base_env": "KIMI_API_BASE", "key_env": "KIMI_API_KEY",
     "default_base": DEFAULT_BASE},
    {"name": "moonshot", "base_env": "MOONSHOT_API_BASE", "key_env": "MOONSHOT_API_KEY",
     "alt_base_env": "MOONSHOT_BASE_URL", "default_base": DEFAULT_BASE},
]


# ---------------------------------------------------------------------------
# Route resolution
# ---------------------------------------------------------------------------

def resolve_route(model_name: str = DEFAULT_MODEL, env_path: str = DEFAULT_ENV) -> Dict[str, Any]:
    """Return {name, base_url, api_key, model} for the first configured Kimi route.

    Model ids are passed through as typed: Moonshot serves its own models only, so there
    is no vendor namespacing to do (unlike the aggregator routes in `openai_agent`).
    """
    load_dotenv(env_path)
    for route in ROUTES:
        key = os.environ.get(route["key_env"])
        base = (os.environ.get(route["base_env"])
                or (os.environ.get(route["alt_base_env"]) if route.get("alt_base_env") else None)
                or route.get("default_base"))
        if key and base:
            return {"name": route["name"], "base_url": base.rstrip("/"), "api_key": key,
                    "model": model_name}
    return {}


def redacted_route(route: Dict[str, Any]) -> Dict[str, Any]:
    return openai_agent.redacted_route(route)


def _no_creds(env_path: str) -> str:
    return (f"No Kimi credentials found. Set KIMI_API_BASE + KIMI_API_KEY (or "
            f"KIMI_AGENT_API_* / MOONSHOT_API_*, base + key from the same pair) in {env_path}.")


# ---------------------------------------------------------------------------
# Agent loop (delegated) + model listing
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
    api: str = "chat",
) -> Tuple[bool, str]:
    """Run the authoring task against Moonshot. Same (success, final_text) contract as the
    Claude and OpenAI backends, so all three are interchangeable."""
    route = resolve_route(model_name, env_path)
    if not route:
        return False, _no_creds(env_path)
    return openai_agent.run_agent(
        task=task, cwd=cwd, model_name=model_name, files=files, max_turns=max_turns,
        timeout=timeout, env_path=env_path, completion_check_path=completion_check_path,
        api=api, route=route, label="KimiAgent", trace_prefix="kimi_agent",
    )


def list_models(env_path: str = DEFAULT_ENV) -> Tuple[bool, List[str]]:
    """Ask the endpoint which model ids this key can call (the ids move between releases)."""
    route = resolve_route(DEFAULT_MODEL, env_path)
    if not route:
        logger.error(_no_creds(env_path))
        return False, []
    try:
        from openai import OpenAI
    except ImportError:
        logger.error("openai is not installed. Run: pip install openai")
        return False, []
    try:
        client = OpenAI(base_url=route["base_url"], api_key=route["api_key"], timeout=60.0)
        return True, sorted(m.id for m in client.models.list().data)
    except Exception as exc:  # noqa: BLE001 — a bad key/base is the common case here
        logger.error(f"{route['base_url']}/models failed: {type(exc).__name__}: {exc}")
        return False, []


if __name__ == "__main__":
    # `models` is handled here; everything else is a passthrough to the shared CLI in
    # claude_code_agent.py (same flags for all backends) with --backend kimi pinned.
    if len(sys.argv) > 1 and sys.argv[1] == "models":
        env = sys.argv[3] if len(sys.argv) > 3 and sys.argv[2] == "--env" else DEFAULT_ENV
        ok, ids = list_models(env)
        print(json.dumps(ids, indent=2) if ok else "")
        sys.exit(0 if ok else 1)

    import claude_code_agent

    if "--backend" not in sys.argv:
        sys.argv[1:1] = ["--backend", "kimi"]
    sys.exit(claude_code_agent.main())
