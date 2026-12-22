"""One-process FIA experiment, same V2 plugin, K=3 and reference token IDs."""
import os
import json
from pathlib import Path
import time
from unittest.mock import patch

import torch
import torch_npu
from vllm import LLM, SamplingParams
from vllm_ascend.worker.v2.spec_decode.solospec.native_speculator import register
from vllm_ascend.worker.v2.spec_decode.solospec.native_packed import NativePackedWorker, POLICIES

def fia_attention(self, i, a, q, k, v):
    n = self.layout.length
    q=q.reshape(n,a.num_heads,a.head_dim).contiguous()
    k,v=[x.reshape(n,a.num_kv_heads,a.head_dim).contiguous() for x in (k,v)]
    if i in self.cache:
        k,v=[torch.cat((old,new)) for old,new in zip(self.cache[i],(k,v))]
    self.staged[i]=("kv",k,v)
    output,_=torch_npu.npu_fused_infer_attention_score(
        query=q.transpose(0,1).unsqueeze(0).contiguous(),
        key=k.transpose(0,1).unsqueeze(0).contiguous(),
        value=v.transpose(0,1).unsqueeze(0).contiguous(),num_heads=a.num_heads,num_key_value_heads=a.num_kv_heads,
        input_layout="BNSD",
        atten_mask=self.blocked[None,None].contiguous(),scale=a.head_dim**-0.5,sparse_mode=0,
        pre_tokens=2147483647,next_tokens=2147483647)
    return output.squeeze(0).transpose(0,1).reshape(n,-1)

def main():
    register()
    llm=LLM(model=os.environ.get("SOLOSPEC_MODEL", "/models/Qwen3.8-27B"),dtype="bfloat16",enforce_eager=True,max_num_seqs=1,
            max_model_len=512,max_num_batched_tokens=512,gpu_memory_utilization=0.89,
            enable_prefix_caching=False,async_scheduling=False,language_model_only=True,
            seed=42,disable_log_stats=True,speculative_config=dict(method="solospec",num_speculative_tokens=3,enforce_eager=True))
    engine=llm.llm_engine
    runner=engine.model_executor.driver_worker.model_runner
    plugin=runner.speculator
    records=[]
    times=[]
    original=engine.step
    def timed(*a,**kw):
        r=original(*a,**kw)
        times.append(time.perf_counter())
        return r
    try:
        engine.step=timed
        with patch.object(NativePackedWorker,'attention',fia_attention),plugin.bind(runner.model,str(Path("weights/two_pass").absolute())):
            for label in ["extra","k3"]:
                ref=json.loads(Path("results",label+"_ar.json").read_text())
                for j in reversed(range(len(ref["prompts"]))):
                    gold=next(r for r in ref["samples"] if r["prompt_index"]==j)
                    for policy in (["no_v_on","mix_on","paper","isolated","no_v_off"] if label=="extra" and j==7 else ["no_v_on","mix_on","isolated"]):
                        plugin.worker.policy=POLICIES[policy]
                        check=label=="extra" and j==7
                        times.clear()
                        r=llm.generate([ref["prompts"][j]],SamplingParams(temperature=0,max_tokens=len(gold["output"]),
                                      ignore_eos=True,logprobs=5 if check else None),use_tqdm=False)[0]
                        torch.npu.synchronize()
                        out=r.outputs[0]
                        tokens=list(out.token_ids)
                        assert list(r.prompt_token_ids)==gold["ids"]
                        lp=None if not check else {int(k):float(v.logprob) for k,v in out.logprobs[11].items()}
                        row=dict(label=label,j=j,mode=policy,same=tokens==gold["output"],tokens=tokens,top=lp,
                                 steps=len(times)-1,sec=times[-1]-times[0],trace=plugin.stats)
                        records.append(row)
                        print(label,j,policy,row["same"],row["steps"],round(row["sec"],3),lp,flush=True)
                        Path("results/fia_probe.json").write_text(json.dumps(records,indent=2))
    finally:
        engine.step=original
        engine.engine_core.shutdown()
    assert all(r["same"] for r in records),"FIA exactness mismatch"
if __name__=="__main__":main()
