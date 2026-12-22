"""Check exact re-use, fresh offsets, mask, soft carry and positions on NPU."""
import torch,torch_npu
from vllm_ascend.worker.v2.spec_decode.solospec.reuse_io import stitch
from vllm_ascend.worker.v2.spec_decode.solospec.native_packed import NativeLayout,POLICIES
dev='npu:0'
def main():
    cases=0
    for first in [6,3]:
        for local in [False,True]:
            for prompt in [0,7]:
                for n in ([1] if prompt else range(1,7)):
                    for match in [1,2,9]:
                        old=torch.arange(101,106,device=dev).view(1,5)
                        start=1 if prompt else first
                        ids=torch.arange(start,12,device=dev)[:,None].expand(-1,8).contiguous()
                        z=torch.arange(8,device=dev,dtype=torch.float32)[None].expand(len(ids),-1).contiguous()
                        count=torch.tensor([n],device=dev,dtype=torch.int32)
                        pend=torch.tensor([[match]],device=dev)
                        prev=torch.tensor([35],device=dev)
                        p,e,pos,m,(idx,prob)=stitch(z,ids,count,pend,old,prev,prompt,248063,first,local)
                        k=2 if prompt and match==2 else n
                        want=[i if i>=start else 100+i for i in range(k+1,k+6)]
                        reused=0 if prompt else max(0,first-n-1)
                        assert p.tolist()==[want] and e.tolist()==[n,k,reused,*want],(p,e,want)
                        x=prompt or 35+n
                        off=1 if local else first
                        assert pos.tolist()==[x+i for i in [0,1,2,3,4,5,0,*range(off,off+12-first)]]
                        exp=[j if j<=11 else 248063 for j in range(k+first,k+12)]
                        assert idx[:,0].tolist()==exp
                        assert bool(torch.allclose(prob.sum(1),torch.ones(len(idx),device=dev)))
                        layout=NativeLayout(6,POLICIES['no_v_on'],False,13-first)
                        mask=~layout.visible(x,dev)[6:]
                        ref=torch.cat([mask[:,:x+1],mask[:,x+6:],mask.new_ones((13-first,64-x-14+first))],-1)
                        assert torch.equal(m[0,0],ref)
                        cases+=1
    print('REUSE CHECK OK',cases)
if __name__=='__main__':main()
