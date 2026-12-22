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
for name,k,n in [('down',17408,5120),('up',5120,34816),('gin',5120,16384),('gout',6144,5120),('ba',5120,96),('qkv',5120,14336)]:
    x=torch.randn(18,k,dtype=torch.bfloat16,device=d)
    w=torch.randn(n,k,dtype=torch.bfloat16,device=d)
    ref=x[:6]@w.T
    def split():return torch.cat((x[:6]@w.T,x[6:]@w.T))
    alg={'joint':lambda:x@w.T,'split':split,'transpose':lambda:(w@x.T).T.contiguous(),
         'tiled2':lambda:torch.cat([x@a.T for a in w.chunk(2)],1),
         'tiled4':lambda:torch.cat([x@a.T for a in w.chunk(4)],1),
         'tiled8':lambda:torch.cat([x@a.T for a in w.chunk(8)],1)}
    res={}
    for a,fn in alg.items():
        diff=int((fn()[:6]!=ref).sum())
        res[a]=[diff,round(bench(fn),2) if diff==0 or a=='joint' else None]
        if a=='split' and res['joint'][0]==0:break
    print("MM",name,res)
    data[name]=res
Path('results/'+sys.argv[1]+'_mm.json').write_text(json.dumps(data))
