"""One engine. Compare fixed K5 workers against fresh prompts and frozen AR IDs."""
import os

import sys, time, json
from pathlib import Path
import torch
from vllm import LLM, SamplingParams
from vllm_ascend.worker.v2.spec_decode.solospec.wide_speculator import register
from vllm_ascend.worker.v2.spec_decode.solospec.select7 import SelectWorker as ProjectWorker
from config7 import VERIFY, PRIMARY
def main(label,job):
    dest = Path("results") / (label + "_" + job + ".json")
    if dest.exists(): raise FileExistsError(dest)
    reps=2
    ar=json.loads(Path("results/state_ar.json").read_text())
    assert job=="confirm"
    config={m:VERIFY[m] for m in (PRIMARY,"short","adj2")}
    held=json.loads(Path("results/p7hold_ar.json").read_text())
    dev=len(ar["prompts"])
    ar={"prompts":ar["prompts"]+held["prompts"],"samples":ar["samples"][:dev]+held["samples"]}
    prompts = ar["prompts"]
    ProjectWorker.aligned=True
    register()
    spec = dict(method="solospec", num_speculative_tokens=5, enforce_eager=True)
    llm = LLM(
        model=os.environ.get("SOLOSPEC_MODEL", "/models/Qwen3.8-27B"),
        dtype="bfloat16",
        enforce_eager=True,
        max_num_seqs=1,
        max_model_len=512,
        max_num_batched_tokens=512,
        gpu_memory_utilization=0.89,
        enable_prefix_caching=False,
        async_scheduling=False,
        language_model_only=True,
        seed=42,
        disable_log_stats=True,
        speculative_config=spec,
    )
    engine = llm.llm_engine
    runner = engine.model_executor.driver_worker.model_runner
    old = engine.step
    times = []
    rows = []
    summary = {}

    def timed(*a, **kw):
        out = old(*a, **kw)
        times.append(time.perf_counter())
        return out

    def run(j, count):
        times.clear()
        out = llm.generate(
            [prompts[j]], SamplingParams(temperature=0, max_tokens=count, ignore_eos=True), use_tqdm=False
        )[0]
        torch.npu.synchronize()
        ids = list(out.outputs[0].token_ids)
        assert list(out.prompt_token_ids) == ar["samples"][j]["ids"]
        if ids != ar["samples"][j]["output"][:count]:
            print("MISMATCH",j,ids)
        w = runner.speculator.worker
        stats = runner.speculator.stats
        w.events = torch.stack([t[2] for t in stats]).cpu().tolist()
        trace = [(p, v, v if p else event[0]) for (p, v, _), event in zip(stats, w.events)]
        counts = [t[2] for t in trace[1:]]
        assert sum(counts[:-1]) < count - 1 <= sum(counts) and all(1 <= n <= 6 for n in counts)
        assert len(trace) == len(times)
        return dict(
            prompt_index=j, output=ids, counts=counts, trace=trace, steps=len(times) - 1, sec=times[-1] - times[0]
        )

    try:
        engine.step = timed
        with runner.speculator.bind(runner.model,str(Path("weights/two_pass").absolute()),policy="no_v_on",worker_cls=ProjectWorker) as plugin:
            w=plugin.worker
            reject={}
            probes={}
            def flush():
                dest.write_text(json.dumps(dict(summary=summary,samples=rows,job=job,config=config,probes=probes,reject=reject),indent=1))
            def test(mode,j,length):
                try:
                    return run(j,length)
                except AssertionError as e:
                    reject[mode]=[j,str(e)]
                    print("REJECT",mode,j,str(e)[:130])
            w.configure(0,0)
            run(0,12)
            preprobe={}
            for key in sorted(w.enabled):
                vals=[v for (_,k),v in w.diffs.items() if k==key]
                errors=sum(torch.stack(vals).cpu().tolist())
                preprobe[key]=[len(vals),errors]
                if errors:
                    w.enabled.remove(key)
            print("ALIGN",preprobe, sorted(w.enabled))
            probes["alignment"]=preprobe
            assert sum(v[0] for v in preprobe.values())==176
            if any(v[1] for v in preprobe.values()):
                w.configure(0,0)
                run(0,12)
                assert not any(torch.stack(list(w.diffs.values())).cpu().tolist())
            w.probe=False
            w.enable_graph=True
            run(0,24)
            assert len(w.graphs)==48
            for mode,params in config.items():
                w.align_up=mode!="no_align_up"
                w.configure(*params)
                w.probe=True
                test(mode,0,12)
                diff=torch.stack(list(w.diffs.values())).cpu().tolist()
                probes[mode]=[len(diff),sum(diff)]
                print("PROBE",mode,len(diff),sum(diff))
                if len(diff)<64 or any(diff):reject[mode]=["probe",sum(diff)]
                w.probe=False
            flush()
            print("READY",job)
            for rep in range(reps):
                for j in range(len(prompts)):
                    order=list(config)
                    off=(3*j)%len(order)
                    order=order[off:]+order[:off]
                    for mode in order[::(-1 if (rep+j)%2 else 1)]:
                        if mode in reject: continue
                        w.align_up=mode!="no_align_up"
                        w.configure(*config[mode])
                        r=test(mode,j,24)
                        if r is None:continue
                        rows.append(dict(rep=rep,mode=mode,events=w.events,**r))
                        print(mode,rep,j,r["steps"],round(1000*r["sec"]/r["steps"],3))
                    flush()
            for mode in config:
                if mode in reject:continue
                v=[r for r in rows if r["mode"]==mode]
                assert len(v)==len(prompts)*reps
                sec=sum(r["sec"] for r in v)
                ns=[n for r in v for n in r["counts"]]
                n=len(ns)
                tokens=len(v)*23
                summary[mode]=dict(first=sum(q>1 for q in ns)/n, hit=(sum(ns)-n)/(5*n),matches=len(v),tokens=tokens,steps=n,al=tokens/n,ms=1000*sec/n,tps=tokens/sec)
                print("SUMMARY",mode,summary[mode])
            flush()
            for group in [label+"_solo",label+"_valid"]:
                valid=group.endswith("valid")
                split=[dict(r,prompt_index=r["prompt_index"]-(dev if valid else 0)) for r in rows if (r["prompt_index"]>=dev)==valid]
                path=Path("results",group+".json")
                with path.open("x") as fp:
                    json.dump(dict(samples=split,config=config,probes=probes,reject=reject,source=dest.name),fp,indent=1)
    finally:
        engine.step=old
        engine.engine_core.shutdown()
if __name__=="__main__":
    main(*sys.argv[1:])
