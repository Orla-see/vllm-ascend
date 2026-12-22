"""Same-trajectory readouts and separate wall-time decomposition for the eager path."""
from collections import defaultdict
import time
from pathlib import Path
import json
import torch
from vllm import SamplingParams

def probe(llm,bound,prompts,ref,path):
    w=bound.worker
    readouts={}
    traces=[]
    saved=w.finish
    def hook(i):
        def sample(module,args,result):
            # Qwen decoder returns the post-MLP activation and the residual.
            x,r=result
            y=w.net.norm(x[-7:].clone(),r[-7:].clone())[0]
            readouts[i]=y
        return sample
    layers=len(w.net.layers)
    indices=[layers-9,layers-5,layers-3,layers-2]
    handles=[w.net.layers[i].register_forward_hook(hook(i)) for i in indices]
    def read(count):
        readouts[layers-1]=w.draft_hidden
        logits=w.model.compute_logits(torch.cat([readouts[i] for i in indices+[layers-1]]))
        logits[:,w.mask_id]=-torch.inf
        predictions=logits.argmax(-1).reshape(len(indices)+1,7).tolist()
        skip=1 if w.layout.prompt else count
        proposal=saved(count)
        traces.append(dict(skip=skip,predictions=predictions,proposal=proposal[0].tolist()))
        return proposal
    w.finish=read
    rows=[]
    try:
        for j,prompt in enumerate(prompts):
            traces.clear()
            result=llm.generate([prompt],SamplingParams(temperature=0,max_tokens=24,ignore_eos=True),use_tqdm=False)[0]
            output=list(result.outputs[0].token_ids)
            expected=next(s['output'] for s in ref if s['prompt_index']==j)
            offset=0
            for t in traces:
                offset+=t["skip"]
                t['next']=expected[offset:offset+3]
            rows.append(dict(prompt_index=j,equal=output==expected,traces=list(traces)))
            print("READOUT",j,output==expected,len(traces))
    finally:
        w.finish=saved
        for h in handles:h.remove()
    Path(path).write_text(json.dumps(dict(layers=[i+1 for i in indices+[layers-1]],rows=rows),indent=2))

def breakdown(llm,bound,prompts,path):
    # Diagnostic run only. Sample a rotating subset of layers, avoiding
    # per-layer synchronizations. Inclusive times can overlap.
    w=bound.worker
    events=[]
    originals=[]
    def wrap(obj,key,name,layer=False):
        saved=getattr(obj,key)
        originals.append((obj,key,saved))
        def sub(*args,**kw):
            if (key!='begin' and w.layout.prompt) or (layer and (args[0]//4)%8!=w.calls%8):
                return saved(*args,**kw)
            start,end=torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)
            t=time.perf_counter()
            start.record()
            result=saved(*args,**kw)
            end.record()
            if not w.layout.prompt:
                events.append((name,start,end,1000*(time.perf_counter()-t)))
            return result
        setattr(obj,key,sub)
    for method in ('begin','finish','gdn','draft','attention'):
        wrap(w,method,method,method not in ('begin','finish'))
    wrap(w.adapter,'project','lora',True)
    # PackedWorker binds attention/gdn as partials on context entry.
    from functools import partial
    for i,blk in enumerate(w.net.layers):
        if hasattr(blk,"linear_attn"):
            a=blk.linear_attn
            obj,fn=a,partial(w.gdn,i,a)
        else:
            a=blk.self_attn
            obj,fn=a.attn,partial(w.attention,i,a)
        originals.append((obj,'forward',obj.forward))
        obj.forward=fn
    records=defaultdict(list)
    try:
        for prompt in prompts:
            events.clear()
            llm.generate([prompt],SamplingParams(temperature=0,max_tokens=24,ignore_eos=True),use_tqdm=False)
            torch.npu.synchronize()
            for name,a,b,cpu in events:
                records[name].append([a.elapsed_time(b),cpu])
    finally:
        for obj,key,fn in reversed(originals):
            setattr(obj,key,fn)
    Path(path).write_text(json.dumps(records,indent=1))
    print("EVENTS", {k:(len(v),sum(x[0] for x in v)/len(v),sum(x[1] for x in v)/len(v)) for k,v in records.items()})
