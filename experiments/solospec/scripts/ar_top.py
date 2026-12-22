"""Read greedy top-5 probabilities from the native verifier for the extra prompts."""
import os
import json
from pathlib import Path
from vllm import LLM, SamplingParams

llm = LLM(model=os.environ.get("SOLOSPEC_MODEL", "/models/Qwen3.8-27B"), dtype="bfloat16", enforce_eager=True, max_num_seqs=1,
          max_model_len=512, max_num_batched_tokens=512, gpu_memory_utilization=0.89,
          enable_prefix_caching=False, async_scheduling=False, language_model_only=True,seed=42,
          disable_log_stats=True)
ref=json.loads(Path("results/extra_ar.json").read_text())
try:
    prompt=ref["prompts"][-1]
    out=llm.generate([prompt],SamplingParams(temperature=0,max_tokens=24,ignore_eos=True,logprobs=5),use_tqdm=False)[0].outputs[0]
    diag=dict(tokens=list(out.token_ids),lp=[{int(k):float(t.logprob) for k,t in step.items()} for step in out.logprobs])
    Path("results/top5_ar.json").write_text(json.dumps(diag))
    print('AR',diag['tokens'],diag['lp'][11])
    assert diag['tokens']==ref['samples'][-1]['output']
finally:
    llm.llm_engine.engine_core.shutdown()
