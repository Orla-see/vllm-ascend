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
        from vllm_ascend.worker.v2.spec_decode.solospec import native_speculator as ns
        from vllm_ascend.worker.v2.spec_decode.solospec.fast_state import FastWorker as StateWorker
        ns.NativePackedWorker=StateWorker
        args.policies=["draft","hybrid","verifier","none"]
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
            ctx=plugin.bind(runner.model,str(Path("weights/two_pass").absolute()),paired=not args.split)
        with ctx as bound:
            if bound is not None:print('FUSED GDN LAYERS',len(bound.worker.fusion),flush=True)
            if bound is not None:
                bound.worker.policy=POLICIES['no_v_on']
                for part in ('none','prefill','all'):
                    bound.worker.partition=part
                    sample=llm.generate([prompts[3]],SamplingParams(temperature=0,max_tokens=10,ignore_eos=True,logprobs=5),use_tqdm=False)[0].outputs[0]
                    print('CHECK',part,sample.token_ids,{k:v.logprob for k,v in sample.logprobs[5].items()})
                bound.worker.partition='prefill'
            for rep in range(-1,1):
                for j,prompt in enumerate(prompts[:1] if rep==-1 else prompts):
                    rot=(rep+j)%len(modes)
                    for mode in modes[rot:]+modes[:rot]:
                        if bound is not None:
                            bound.worker.policy=POLICIES['no_v_on']
                            bound.worker.strategy=mode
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
                if rep==-1:print("FIRST WARMUP DONE")
            if bound is not None:
                bound.worker.strategy="draft"
                from state_probe import probe,breakdown
                probe(llm,bound,prompts,ref,base/f'{args.label}_hidden.json')
                breakdown(llm,bound,prompts,base/f'{args.label}_events.json')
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
