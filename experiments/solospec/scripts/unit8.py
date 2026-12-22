import json,sys,random
import torch
from pathlib import Path
from vllm_ascend.worker.v2.spec_decode.solospec.gram8 import assist
from vllm_ascend.worker.v2.spec_decode.solospec.pages8 import pack
torch.manual_seed(3)
rng=random.Random(8)
def dev(a):
    return torch.tensor(a,dtype=torch.int32,device="npu")
table=[3,0,2,1]
data=[torch.randn(4,128,4,256,dtype=torch.bfloat16) for _ in range(2)]
cur=[torch.randn(18,4,256,dtype=torch.bfloat16) for _ in range(2)]
inputs=[x.npu() for x in cur+data]
edges=[1,51,127,128,129,255,256,257,383,384,487]
for p in edges:
    out=pack(*inputs,dev([table]),dev([p]))
    for got,cache,rows in zip(out,data,cur):
        ref=torch.cat((cache[table].reshape(-1,1024)[:p],rows[[0]+list(range(6,18))].reshape(-1,1024)))
        assert torch.equal(got.cpu()[0,:p+13],ref)
print("PAGES",len(edges))
cases=0
for mode in range(1,6):
    for n in range(1,7):
        for miss in [0,1]:
            for depth in range(7):
                p=rng.choice([21,128,262,484])
                a=[rng.randrange(32) for i in range(p+1)]
                if depth:a[4:4+depth]=a[-depth:]
                old=a[p-n+1:p]+[505]*(6-n)
                hist=dev(a[:p-n+1]+[-1]*(512-p+n-1))
                top=list(range(88))
                raw=top[24:64:8]
                out,e=assist(hist,dev(old),dev([a[p]]),dev([p]),dev([n,3,miss]),dev(raw),dev(top),mode)
                assert hist[:p+1].cpu().tolist()==a
                l,j=max((t,i) for i in range(p) for t in range(7) if i+1>=t and a[i+1-t:i+1]==a[p+1-t:])
                src=a[j+1]
                support=src in top[24:32]
                take=[0,miss and l>=2,miss and (l>=2 or (l==1 and support)),5 if l>=4 else miss and (l>=2 or (l==1 and support)),5 if l>=3 else miss and l>=1 and support,miss and l>=1][mode]
                take=min(int(take),p-j)
                ref=a[j+1:j+take+1]+raw[take:]
                assert out.cpu().tolist()==ref,(e,ref)
                assert e.cpu().tolist()==[n,3,miss,l,take,raw[0],ref[0],src,a[p],int(support),p]
                cases+=1
    print("PASS",mode,cases)
Path("results",sys.argv[1]+"_unit.json").write_text(json.dumps(dict(gram=cases,pages=edges)))
