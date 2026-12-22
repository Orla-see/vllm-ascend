import torch, json, sys
from pathlib import Path

torch.manual_seed(42)
d = "npu:0"


def bench(fn):
    fn()
    torch.npu.synchronize()
    gr = torch.npu.NPUGraph()
    with torch.npu.graph(gr):
        for _ in range(12):
            _out = fn()
    gr.replay()
    torch.npu.synchronize()
    start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
    start.record()
    for _ in range(12):
        gr.replay()
    end.record()
    torch.npu.synchronize()
    return start.elapsed_time(end) * 1000 / 144


data = {}
import torch.nn.functional as F


for name,k,n in [("up",5120,34816),("down",17408,5120),("gin",5120,16384),("gout",6144,5120),("o",8192,5120)]:
    x=torch.randn(18,k,dtype=torch.bfloat16,device=d)
    w=torch.randn(n,k,dtype=torch.bfloat16,device=d)
    ref=x[:6]@w.T
    wt=w.T.contiguous()
    alg={
        "split":lambda:torch.cat((x[:6]@w.T,x[6:]@w.T)),
        "reverse":lambda:(w@x.T).T.contiguous(),
        "native":lambda:x@w.T,
        "row15":lambda:x[:15]@w.T,
        "row16":lambda:x[:16]@w.T,
        "wt":lambda:x@wt,
        "wt_rev":lambda:(wt.T@x.T).T.contiguous(),
        "grp2":lambda:torch.cat([x@a.T for a in w.chunk(2)],-1),
        "grp4":lambda:torch.cat([x@a.T for a in w.chunk(4)],-1),
        "pad20":lambda:F.pad(x,(0,0,0,2))@w.T,
        "pad24":lambda:F.pad(x,(0,0,0,6))@w.T,
        "pad32":lambda:F.pad(x,(0,0,0,14))@w.T,
        "pad48":lambda:F.pad(x,(0,0,0,30))@w.T,
        "pad64":lambda:F.pad(x,(0,0,0,46))@w.T,
    }
    res={}
    for a,fn in alg.items():
        diff=int((fn()[:6]!=ref).sum())
        res[a]=[diff,round(bench(fn),2) if diff==0 else None]
    print("MM",name,res)
    data[name]=res
Path("results/"+sys.argv[1]+"_mm.json").write_text(json.dumps(data))
