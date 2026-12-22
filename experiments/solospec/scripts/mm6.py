import torch,torch_npu,json,sys
from pathlib import Path
torch.manual_seed(42)
d="npu:0"
def bench(fn):
    fn()
    torch.npu.synchronize()
    gr=torch.npu.NPUGraph()
    with torch.npu.graph(gr):
        for _ in range(12):_out=fn()
    gr.replay()
    torch.npu.synchronize()
    start,end=torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)
    start.record()
    for _ in range(12):gr.replay()
    end.record()
    torch.npu.synchronize()
    return start.elapsed_time(end)*1000/144
data={}
import torch.nn.functional as F
for name,k,n in [('up',5120,34816),('gin',5120,16384),('gout',6144,5120)]:
    x=torch.randn(18,k,dtype=torch.bfloat16,device=d)
    w=torch.randn(n,k,dtype=torch.bfloat16,device=d)
    ref=x[:6]@w.T
    def split():return torch.cat((x[:6]@w.T,x[6:]@w.T))
    alg={'split':split,'current':lambda:(w@x.T).T.contiguous(),
         'contig':lambda:(w@x.T.contiguous()).T.contiguous(),
         'padded':lambda:(w@F.pad(x,(0,0,0,14)).T).T[:18].contiguous(),
         'padct':lambda:(w@F.pad(x,(0,0,0,14)).T.contiguous()).T[:18].contiguous(),
         'pad48':lambda:(w@F.pad(x,(0,0,0,30)).T).T[:18].contiguous(),
         'pad64':lambda:(w@F.pad(x,(0,0,0,46)).T).T[:18].contiguous()}
    res={}
    for a,fn in alg.items():
        diff=int((fn()[:6]!=ref).sum())
        res[a]=[diff,round(bench(fn),2) if diff==0 else None]
    print("MM",name,res)
    data[name]=res
Path('results/'+sys.argv[1]+'_mm.json').write_text(json.dumps(data))
