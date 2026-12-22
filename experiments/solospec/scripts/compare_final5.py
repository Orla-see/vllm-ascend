"""One engine. Compare fixed K5 workers against fresh prompts and frozen AR IDs."""
import os
import sys,time,json
from pathlib import Path
import torch
from vllm import LLM,SamplingParams
from vllm_ascend.worker.v2.spec_decode.solospec.wide_speculator import register
from vllm_ascend.worker.v2.spec_decode.solospec.tile_state5 import TileWorker


def main(label):
    dest=Path('results')/(label+'_solo.json')
    if dest.exists():raise FileExistsError(dest)
    ar=json.loads(Path("results/state_ar.json").read_text())
    prompts=ar['prompts']
    register()
    spec=dict(method="solospec",num_speculative_tokens=5,enforce_eager=True)
    llm=LLM(model=os.environ.get("SOLOSPEC_MODEL", "/models/Qwen3.8-27B"),dtype="bfloat16",enforce_eager=True,max_num_seqs=1,
            max_model_len=512,max_num_batched_tokens=512,gpu_memory_utilization=.89,
            enable_prefix_caching=False,async_scheduling=False,language_model_only=True,seed=42,
            disable_log_stats=True,speculative_config=spec)
    engine=llm.llm_engine
    runner=engine.model_executor.driver_worker.model_runner
    old=engine.step
    times=[]
    rows=[]
    summary={}
    def timed(*a,**kw):
        out=old(*a,**kw)
        times.append(time.perf_counter())
        return out
    def run(j,count):
        times.clear()
        out=llm.generate([prompts[j]],SamplingParams(temperature=0,max_tokens=count,ignore_eos=True),use_tqdm=False)[0]
        torch.npu.synchronize()
        ids=list(out.outputs[0].token_ids)
        assert list(out.prompt_token_ids)==ar["samples"][j]["ids"]
        assert ids==ar["samples"][j]["output"][:count],(j,ids)
        w=runner.speculator.worker
        stats=runner.speculator.stats
        w.events=torch.stack([t[2] for t in stats]).cpu().tolist()
        trace=[(p,v,v if p else event[0]) for (p,v,_),event in zip(stats,w.events)]
        assert len(trace)==len(times)
        return dict(prompt_index=j,output=ids,trace=trace,steps=len(times)-1,sec=times[-1]-times[0])
    try:
        engine.step=timed
        for job,cls,modes in [('final5',TileWorker,['near','sharper','softer'])]:
            with runner.speculator.bind(runner.model,str(Path('weights/two_pass').absolute()),policy='no_v_on',worker_cls=cls) as plugin:
                w=plugin.worker
                w.mode='near'
                run(0,12)
                w.probe=False
                from collections import defaultdict
                errors=defaultdict(int)
                for (_,key,size),v in w.measurements.items():
                    errors[key,size]+=int(v)
                print('TILES',dict(errors),flush=True)
                for (key,size),err in errors.items():
                    if not err:
                        w.tiles[key]=max(w.tiles[key],size)
                print('CHOICE',w.tiles,flush=True)
                run(0,24)
                w.enable_graph=True
                for mode in modes:
                    w.mode=mode
                    run(0,24)
                assert len(w.graphs)==48
                print("READY",job,len(w.graphs))
                for rep in range(2):
                    for j in range(len(prompts)):
                        for mode in modes[::(-1 if (rep+j)%2 else 1)]:
                            w.mode=mode
                            w.events=[]
                            r=run(j,24)
                            rows.append(dict(rep=rep,mode=mode,events=w.events,**r))
                            print(mode,rep,j,r["steps"],round(1000*r["sec"]/r["steps"],3))
                for mode in modes:
                    v=[r for r in rows if r['mode']==mode]
                    sec=sum(r['sec'] for r in v)
                    n=sum(r['steps'] for r in v)
                    tokens=sum(len(r['output'])-1 for r in v)
                    summary[mode]=dict(matches=len(v),tokens=tokens,steps=n,al=tokens/n,ms=1000*sec/n,tps=tokens/sec)
                dest.write_text(json.dumps(dict(summary=summary,samples=rows,tiles=w.tiles),indent=1))
                print('SUMMARY',summary)
            del w
    finally:
        engine.step=old
        engine.engine_core.shutdown()
if __name__=='__main__':main(sys.argv[1])
