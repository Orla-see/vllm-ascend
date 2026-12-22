"""Compare the real 103 NPU selector with an independent CPU oracle on synthetic cases."""
from pathlib import Path
import sys,json
import torch
from vllm_ascend.worker.v2.spec_decode.solospec.select7 import select,RULES
MASK=997
def expected(ids,n,pending,rule):
    order=[n,n-1,n+1]
    if rule in ("far","far_reset"): order+=[n-2,n+2]
    if rule=="keep2" and ids[n-1,1]==pending:
        order=[n]
    order=[v for v in order if 1<=v<=6]
    ix=next((v for v in order if ids[v-1,0]==pending),None)
    if ix is None and rule=="adj2":
        ix=next((v for v in order if ids[v-1,1]==pending),None)
    k=ix or n
    missed=(k==n and int(ids[k-1,0])!=pending)
    rows=[]
    for r in range(11):
        valid=(k+r<11 and (r<5 or rule!="short"))
        if missed:
            if rule in ("far_reset","reset") or (rule=="reject_reset" and n==1) or (rule=="clear2" and r<2):
                valid=False
        rows.append(k+r if valid else None)
    return k,missed,rows

def main(label):
    dest=Path("results",label+"_check.json")
    if dest.exists():raise FileExistsError(dest)
    ids=torch.arange(88,dtype=torch.int64).reshape(11,8)
    z=torch.linspace(3.,-3.,8).expand(11,-1).contiguous()
    target=z.softmax(1)
    idx=ids.npu()
    logits=z.npu()
    stats={}
    for rid,rule in enumerate(RULES):
        stats[rule]=0
        for n in range(1,7):
            for pending in [991]+[int(ids[i,j]) for i in range(6) for j in range(2)]:
                q=torch.tensor([n,pending,13],dtype=torch.int32,device="npu")
                out=select(logits,idx,q[:1],q[1:2],q[2:],0,MASK,rid)
                y,e,pos,m,(carry,prob)=out
                k,missed,rows=expected(ids,n,pending,rule)
                assert e.cpu().tolist()==[n,k,int(missed)]
                assert torch.equal(y.cpu().flatten(),ids[k:k+5,0])
                assert pos.cpu().tolist()==[13+n+t for t in list(range(6))+list(range(12))]
                mask=torch.ones(12,64,dtype=torch.bool)
                mask[0,:13+n]=False
                mask[0,14+n]=False
                mask[1:,:26+n]=False
                mask[1:,14+n]=True
                assert torch.equal(m.cpu().view(12,64),mask)
                c,p=carry.cpu(),prob.cpu()
                for r,v in enumerate(rows):
                    if v is None:
                        assert c[r].tolist()==[MASK]*8 and p[r].tolist()==[1.]+[0.]*7
                    else:
                        assert torch.equal(c[r],ids[v]) and torch.allclose(p[r],target[v],atol=2e-5)
                stats[rule]+=1
        print("PASS",rule,stats[rule])
    dest.write_text(json.dumps(stats))
if __name__=="__main__":
    main(sys.argv[1])
