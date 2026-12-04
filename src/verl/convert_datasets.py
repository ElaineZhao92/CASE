"""One-time: convert APPS / LiveCodeBench / BigCodeBench into a UNIFIED
local parquet schema, so the training+eval pipeline never depends on the (now
unsupported) datasets loading-scripts. Run with a side env
(datasets==2.21, supports trust_remote_code scripts).

Unified row schema (one problem per row):
  id, source, difficulty, prompt, test_type, test_json
  test_type ∈ {stdin, functional, unittest}
  test_json = JSON of:
    stdin/functional: {"fn_name": <opt>, "inputs": [...], "outputs": [...]}
    unittest:         {"test": "<unittest code>", "entry_point": "..."}

Outputs under workdir/datasets/:
  apps_train.parquet, apps_test.parquet,
  lcb_test.parquet, bcb_test.parquet
Test cases per problem are capped (CASES) for grading speed.
"""
import json, os, re, argparse, base64, zlib, pickle
import pandas as pd

OUT = "workdir/datasets"; os.makedirs(OUT, exist_ok=True)
CASES = 12  # cap io pairs per problem

def write(rows, name):
    pd.DataFrame(rows).to_parquet(os.path.join(OUT, name))
    print(f"wrote {name}: {len(rows)} problems", flush=True)

def apps_like(ex, source):
    """APPS schema: question, input_output(json), difficulty, starter_code."""
    io_raw = ex.get("input_output") or ""
    if not io_raw:
        return None
    try:
        io = json.loads(io_raw)
    except Exception:
        return None
    ins, outs = io.get("inputs") or [], io.get("outputs") or []
    if not ins or not outs:
        return None
    fn = io.get("fn_name")
    spec = {"fn_name": fn, "inputs": ins[:CASES], "outputs": outs[:CASES]}
    prompt = ex["question"]
    if ex.get("starter_code"):
        prompt += "\n\n# Starter code:\n" + ex["starter_code"]
    return {"id": f"{source}_{ex.get('problem_id', ex.get('id',''))}", "source": source,
            "difficulty": str(ex.get("difficulty", "")),
            "prompt": prompt, "test_type": "functional" if fn else "stdin",
            "test_json": json.dumps(spec)}

def conv_apps():
    """Load APPS from local JSONL files (workdir/datasets/apps_{split}.jsonl)."""
    for split in ["train", "test"]:
        path = os.path.join(OUT, f"apps_{split}.jsonl")
        rows = []
        with open(path) as f:
            for line in f:
                try:
                    ex = json.loads(line)
                except Exception:
                    continue
                r = apps_like(ex, "apps")
                if r:
                    rows.append(r)
        write(rows, f"apps_{split}.parquet")

def _decode_private(encoded: str):
    """Decode private_test_cases: base64 -> zlib -> pickle -> json.loads -> list."""
    raw = base64.b64decode(encoded)
    return json.loads(pickle.loads(zlib.decompress(raw)))


def _fmt_pub_examples(pub_cases, test_type):
    """Format public test cases as human-readable examples to append to prompt."""
    lines = []
    for i, c in enumerate(pub_cases):
        if c.get("testtype") != test_type:
            continue
        lines.append(f"\nExample Input {i + 1}:\n{c['input']}\nExample Output {i + 1}:\n{c['output']}")
    return "\n".join(lines)


def conv_lcb(json_path=None):
    """Convert LCB problems to unified parquet.

    When json_path is given, loads from a local JSON file (lcb_code_generation_lite_v5.json).
    Prompt  = question_content + formatted public_test_cases examples.
    test_json = decoded private_test_cases (base64->zlib->pickle->json), grader format.
    Handles both stdin and functional test types.
    Falls back to HuggingFace Hub when json_path is absent.
    """
    if json_path and os.path.exists(json_path):
        problems = json.load(open(json_path))
        print(f"[lcb] loading {len(problems)} problems from {json_path}", flush=True)
    else:
        ds = load_dataset("livecodebench/code_generation_lite", split="test",
                          trust_remote_code=True, version_tag="release_v6")
        problems = list(ds)
        print(f"[lcb] loaded {len(problems)} problems from HuggingFace", flush=True)

    rows, skipped = [], 0
    for ex in problems:
        try:
            pub = json.loads(ex["public_test_cases"]) if isinstance(ex["public_test_cases"], str) \
                  else ex["public_test_cases"]
            priv = _decode_private(ex["private_test_cases"])
        except Exception:
            skipped += 1
            continue

        if not priv:
            skipped += 1
            continue

        test_type = priv[0].get("testtype", "stdin")
        priv = [c for c in priv if c.get("testtype") == test_type][:CASES]

        if test_type == "stdin":
            spec = {"fn_name": None,
                    "inputs":  [c["input"]  for c in priv],
                    "outputs": [c["output"] for c in priv]}
        elif test_type == "functional":
            m = re.search(r"def (\w+)\(", ex.get("starter_code", ""))
            fn_name = m.group(1) if m else "solve"
            try:
                # Each line in input is one argument (multi-arg problems use newline separation)
                spec = {"fn_name": fn_name,
                        "inputs":  [[json.loads(ln) for ln in c["input"].strip().split("\n")]
                                    for c in priv],
                        "outputs": [json.loads(c["output"]) for c in priv]}
            except Exception:
                skipped += 1
                continue
        else:
            skipped += 1
            continue

        # Prompt: question content + public examples (examples already in stdin content,
        # but functional content omits them so always append for uniformity)
        prompt = ex["question_content"]
        pub_examples = _fmt_pub_examples(pub, test_type)
        if pub_examples:
            prompt += "\n" + pub_examples
        if test_type == "functional" and ex.get("starter_code"):
            fn_name = spec["fn_name"]
            prompt += f"\n\nImplement the function `{fn_name}`."

        rows.append({"id": f"lcb_{ex.get('question_id', '')}",
                     "source": "lcb",
                     "difficulty": str(ex.get("difficulty", "")),
                     "prompt": prompt,
                     "test_type": test_type,
                     "test_json": json.dumps(spec)})

    print(f"[lcb] converted={len(rows)} skipped={skipped}", flush=True)
    write(rows, "lcb_test.parquet")

def conv_bcb():
    from datasets import load_dataset
    ds = load_dataset("bigcode/bigcodebench", split="v0.1.4")
    rows = []
    for ex in ds:
        spec = {"test": ex["test"], "entry_point": ex["entry_point"]}
        rows.append({"id": ex["task_id"], "source": "bcb", "difficulty": "",
                     "prompt": ex["instruct_prompt"], "test_type": "unittest",
                     "test_json": json.dumps(spec)})
    write(rows, "bcb_test.parquet")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=["apps", "lcb", "bcb"])
    ap.add_argument("--lcb-json", default="",
                    help="Path to local lcb_code_generation_lite_v6.json; "
                         "skips HuggingFace download when provided")
    a = ap.parse_args()
    if "apps" in a.only: conv_apps()
    if "lcb" in a.only: conv_lcb(json_path=a.lcb_json or None)
    if "bcb" in a.only: conv_bcb()
    print("CONVERT_DONE", flush=True)
