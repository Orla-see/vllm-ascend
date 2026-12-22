"""Single request, engine.step timing for AR / MTP / SoloSpec. Run with scripts/env.sh."""
import os
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import time
import torch
from vllm import LLM, SamplingParams
from vllm_ascend.worker.v2.spec_decode.solospec.native_speculator import register, SoloSpeculator
from vllm_ascend.worker.v2.spec_decode.solospec.native_packed import POLICIES

PROMPTS = ["1, 2, 3, 4, 5,", "The capital of France is", "def fibonacci(n):\n    "]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["ar","mtp","solo"])
    parser.add_argument("--policies", nargs="+", choices=list(POLICIES), default=list(POLICIES))
    parser.add_argument("--split",action="store_true")
    parser.add_argument("--repeat",type=int,default=5)
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--label",default="k3")
    parser.add_argument("--prompts",type=Path)
    parser.add_argument("--util",type=float,default=0.89)
    args=parser.parse_args()
    prompts=json.loads(Path("runtime/holdout.json").read_text())[::-1]+PROMPTS
    if args.mode=='solo':
        from vllm_ascend.worker.v2.spec_decode.solospec.device_state import DeviceWorker as GraphWorker
        class StateWorker(GraphWorker):
            temperature=1.
            def finish(self,n):
                props=super().finish(n)
                ids,p=self.distribution
                if self.temperature==0:
                    self.distribution=(ids[:,:1],torch.ones_like(p[:,:1]))
                elif self.temperature!=1:
                    self.distribution=(ids,(p.log()/self.temperature).softmax(-1))
                return props
        args.policies=["draft","sharp","soft","hard"]
    assert args.repeat>0 and 4<=args.tokens<=256 and prompts and args.label.replace("_","").isalnum()
    base=Path("results")
    dest=base/f"{args.label}_{args.mode}.json"
    if dest.exists():raise FileExistsError(dest)
    ref=None if args.mode=="ar" else json.loads((base/"state_ar.json").read_text())["samples"]
    spec=None
    if args.mode!="ar":
        if args.mode=="solo":register()
        spec=dict(method="solospec" if args.mode=="solo" else "mtp",num_speculative_tokens=3,enforce_eager=True)
    llm=LLM(model=os.environ.get("SOLOSPEC_MODEL", "/models/Qwen3.8-27B"),dtype="bfloat16",enforce_eager=True,max_num_seqs=1,
            max_model_len=512,max_num_batched_tokens=512,gpu_memory_utilization=args.util,
            enable_prefix_caching=False,async_scheduling=False,language_model_only=True,seed=42,
            disable_log_stats=True,speculative_config=spec)
    engine=llm.llm_engine
    old=engine.step
    times=[]
    samples=[]
    def timed(*a,**kw):
        result=old(*a,**kw)
        times.append(time.perf_counter())
        return result
    try:
        engine.step=timed
        ctx=nullcontext()
        modes=[args.mode]
        if args.mode=="solo":
            runner=engine.model_executor.driver_worker.model_runner
            plugin=runner.speculator
            assert isinstance(plugin,SoloSpeculator),type(plugin)
            modes=args.policies
            ctx=plugin.bind(runner.model,str(Path("weights/two_pass").absolute()),policy="no_v_on",worker_cls=StateWorker)
        with ctx as bound:
            if bound is not None:print('FUSED GDN LAYERS',len(bound.worker.fusion),flush=True)
            if bound is not None:
                bound.worker.policy=POLICIES['no_v_on']
                # Exercise the same GDN kernels eagerly before capture.
                bound.worker.partition='prefill'
                sample=llm.generate([prompts[0]],SamplingParams(temperature=0,max_tokens=12,ignore_eos=True),use_tqdm=False)[0].outputs[0]
                print("EAGER",sample.token_ids,flush=True)
                bound.worker.enable_graph=True
            for rep in range(-1,args.repeat):
                for j,prompt in enumerate(prompts[:1] if rep==-1 else prompts):
                    rot=(rep+j)%len(modes)
                    for mode in modes[rot:]+modes[:rot]:
                        if bound is not None:
                            bound.worker.policy=POLICIES['no_v_on']
                            bound.worker.strategy="draft"
                            bound.worker.temperature={"draft":1.0,"sharp":0.5,"soft":1.5,"hard":0.0}[mode]
                        times.clear()
                        result=llm.generate([prompt], SamplingParams(temperature=0,max_tokens=args.tokens,ignore_eos=True),
                                            use_tqdm=False)[0]
                        torch.npu.synchronize()
                        ids=list(result.prompt_token_ids)
                        output=list(result.outputs[0].token_ids)
                        assert len(output)==args.tokens and len(times)>1
                        trace=list(bound.stats) if bound is not None else []
                        if bound is not None:
                            assert len(trace)==len(times) and trace[0][0] and not any(x[0] for x in trace[1:])
                        gold=ref if ref is not None else samples
                        cmp=next((s for s in gold if s["prompt_index"]==j),None)
                        equal=(cmp is None and ref is None) or (cmp['ids']==ids and cmp['output']==output)
                        if not equal:print("DIVERGE",mode,j,output,cmp['output'],flush=True)
                        row=dict(equal=equal,mode=mode,prompt_index=j,rep=rep,ids=ids,output=output,steps=len(times)-1,
                                 sec=times[-1]-times[0],trace=trace)
                        print(mode,j,rep,row["steps"],round(row["sec"],4),trace,flush=True)
                        if rep>=0:samples.append(row)
                        if not equal:raise ValueError("graph correctness gate")
                if rep==-1:print("FIRST WARMUP DONE")
            if bound is not None:
                bound.worker.strategy="draft"
                print("GRAPHS",len(bound.worker.graphs),flush=True)
        summary={}
        for mode in modes:
            rows=[r for r in samples if r["mode"]==mode]
            seconds=sum(r["sec"] for r in rows)
            steps=sum(r["steps"] for r in rows)
            tokens=len(rows)*(args.tokens-1)
            summary[mode]=dict(matches=sum(r["equal"] for r in rows),requests=len(rows),tokens=tokens,steps=steps,al=tokens/steps,ms_step=1000*seconds/steps,tokens_s=tokens/seconds)
        dest.write_text(json.dumps(dict(summary=summary,samples=samples,prompts=prompts,paired=not args.split),indent=2))
        print("SUMMARY",summary,flush=True)
    finally:
        engine.step=old
        engine.engine_core.shutdown()
if __name__=="__main__":main()
