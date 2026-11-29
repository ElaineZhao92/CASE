"""Smoke test: load Qwen3.5-9B as a causal LM, apply chat template, generate.
De-risks the foundation before building the full training loop.
"""
import os, time, sys
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3.5-9B"
t0 = time.time()
tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
print("tokenizer ok, pad:", tok.pad_token_id, "eos:", tok.eos_token_id, flush=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL, torch_dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True)
print(f"model loaded in {time.time()-t0:.1f}s  type={type(model).__name__}", flush=True)
print("n_params(M):", sum(p.numel() for p in model.parameters())/1e6, flush=True)

msgs = [
    {"role": "system", "content": "You are an expert Python programmer. Put the final solution in a ```python``` block."},
    {"role": "user", "content": "Write a function `add(a,b)` returning a+b."},
]
try:
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
except TypeError:
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
print("=== PROMPT (last 300 chars) ===\n", prompt[-300:], flush=True)
enc = tok(prompt, return_tensors="pt").to("cuda:0")
t1 = time.time()
with torch.no_grad():
    out = model.generate(**enc, max_new_tokens=128, do_sample=True, temperature=0.7,
                         pad_token_id=tok.eos_token_id)
gen = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
dt = time.time()-t1
ntok = out.shape[1]-enc["input_ids"].shape[1]
print(f"=== GEN ({ntok} tok in {dt:.1f}s = {ntok/dt:.1f} tok/s) ===\n{gen}", flush=True)
print("SMOKE_OK", flush=True)
