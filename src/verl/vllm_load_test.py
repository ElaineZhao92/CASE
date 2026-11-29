import os
os.environ.setdefault("HF_HUB_OFFLINE","1"); os.environ.setdefault("TRANSFORMERS_OFFLINE","1")
from vllm import LLM, SamplingParams

def main():
    mp=open("workdir/verl_data/model_path.txt").read().strip()
    print("loading", mp, flush=True)
    llm=LLM(model=mp, trust_remote_code=True, tensor_parallel_size=1,
            gpu_memory_utilization=0.5, max_model_len=2048, enforce_eager=True)
    sp=SamplingParams(temperature=0.7, max_tokens=128)
    msgs=[{"role":"system","content":"You are an expert Python programmer. Put the final solution in a ```python``` block."},
          {"role":"user","content":"Write a function add(a,b) returning a+b."}]
    out=llm.chat([msgs], sp)
    print("=== GEN ===\n", out[0].outputs[0].text, flush=True)
    print("VLLM_LOAD_OK", flush=True)

if __name__ == "__main__":
    main()
