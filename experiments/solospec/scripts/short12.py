import os
import time,json,sys,torch,contextlib
from pathlib import Path
from fixed10 import suite
from vllm import LLM,SamplingParams
from vllm.sampling_params import RequestOutputKind
job,label=sys.argv[1:]
if Path("results",label+".json").exists(): raise FileExistsError(label)
spec=None
if job=='chain':
    from vllm_ascend.worker.v2.spec_decode.solospec.batch12 import register,Worker
    register()
    spec=dict(method='solo12',num_speculative_tokens=10,enforce_eager=True)
if job=='ds':
    spec=dict(method='dspark',model=str(Path("weights/dspark").absolute()),num_speculative_tokens=5,enforce_eager=True)
p,_=suite()
from fixed10 import D,wrap
g=json.loads((D/'manifests/gsm8k-1024.json').read_text())
for j in range(1,9):p[j]=wrap("Question: "+g['records'][j-1]['question']+"\nAnswer:")
llm=LLM(model=os.environ.get("SOLOSPEC_MODEL", "/models/Qwen3.8-27B"),dtype="bfloat16",enforce_eager=True,max_num_seqs=4,num_gpu_blocks_override={'ds':82,'chain':138}.get(job),max_model_len=2048,max_num_batched_tokens=2048,gpu_memory_utilization=0.964 if job=='chain' else 0.94,enable_prefix_caching=False,async_scheduling=False,language_model_only=True,seed=42,disable_log_stats=True,speculative_config=spec)
e=llm.llm_engine
r=e.model_executor.driver_worker.model_runner
old=e.step
orig=r.sample
counts=[]
def capture_sample(*a,**kw):
    out=orig(*a,**kw)
    counts.append((r.order,out[1].clone()))
    return out
r.sample=capture_sample
prep=r.prepare_inputs
def capture(*a,**kw):
    b=prep(*a,**kw)
    r.order=list(b.req_ids)
    if not log:print('START_BATCH',r.order,b.num_scheduled_tokens,flush=True)
    if job=='chain': r.speculator.order=r.order
    return b
r.prepare_inputs=capture
def step(*a,**kw):
    out=old(*a,**kw)
    ts.append(time.perf_counter())
    log.append([len(r.order),[len(o.outputs[0].token_ids) for o in out if o.outputs]])
    return out
e.step=step
rows=[]
gold=json.loads(Path('results/p10f_ar.json').read_text())['samples']
def run(js,n):
    global ts,log
    ts=[];log=[];counts.clear()
    out=llm.generate([p[j] for j in js],SamplingParams(temperature=0,max_tokens=n,ignore_eos=True,output_kind=RequestOutputKind.CUMULATIVE),use_tqdm=False)
    ids=[list(o.outputs[0].token_ids) for o in out]
    assert all(len(x)==n for x in ids) and len(ids)==len(js)
    diff=[next((t for t,(a,b) in enumerate(zip(x,gold[j]['output'])) if a!=b),None) for x,j in zip(ids,js)]
    diff=[d if j==0 else 'new' for d,j in zip(diff,js)]
    assert len(counts)==len(log)
    progress={}
    for z,(keys,amount) in enumerate(counts):
        raw=amount.reshape(-1).tolist()
        for key,t in zip(keys,raw):progress[key]=min(n,progress.get(key,0)+t)
        log[z]=[len(keys),[progress[k] for k in keys],raw]
    assert len(progress)==len(js) and min(progress.values())==n,progress
    assert log[0][0]==len(js),log[0]
    last=max(i for i,(b,*_) in enumerate(log) if b==len(js))
    assert all(b==len(js) for b,*_ in log[:last+1]) and len(log[last][1])==len(js),log
    sec=ts[last]-ts[0]
    tokens=sum(log[last][1])-sum(log[0][1])
    print('RESULT',js,n,diff,last,tokens,round(sec,4),round(tokens/sec,2),log[:2],log[last])
    return dict(js=js,inputs=[list(o.prompt_token_ids) for o in out],n=n,output=ids,diff=diff,steps=last,tokens=tokens,sec=sec,log=log,full_sec=ts[-1]-ts[0])
try:
    with (r.speculator.bind(r.model,str(Path('weights/two_pass').absolute()),policy='no_v_on',worker_cls=Worker) if job=='chain' else contextlib.nullcontext()):
        run([0]*4,16)
        for js in [[0]*4,[3,5,6,8],[0],[3],[5],[6],[8]]:
            rows.append(run(js,128))
            Path('results/'+label+'.json').write_text(json.dumps(rows))
finally:
    e.engine_core.shutdown()
