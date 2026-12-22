import torch,torch_npu
from vllm_ascend.worker.v2.spec_decode.solospec.wide_io import select,top8
from vllm_ascend.worker.v2.spec_decode.solospec.native_packed import NativeLayout,POLICIES
def offset(rule,n,ids,pending):
    for try_n in (n,n-1,n+1):
        if 1<=try_n<=6 and ids[try_n-1]==pending:return try_n
    return n
from vllm_ascend.worker.v2.spec_decode.solospec.wide_merge import merge,partial
def check():
    torch.manual_seed(100)
    dev="npu:0"
    data=torch.randn((11,248320),device=dev)
    data[:,248063]=50.
    v,idx=top8(data,248063)
    assert not (idx==248063).any()
    ids=idx[:,0].tolist()
    parts=partial(data,248063)
    cases=0
    for prompt in (0,15):
        for n in ([1] if prompt else range(1,7)):
            for pending in ids[:6]+[-1]:
                for shift in (False,True):
                    cnt=torch.tensor([n],device=dev,dtype=torch.int32)
                    p=torch.tensor([[pending]],device=dev)
                    prev=torch.tensor([45],device=dev)
                    y,e,pos,m,(a,b)=select(v,idx,cnt,p,prev,prompt,248063,shift)
                    yh,eh,ph,mh,(ah,bh)=merge(*parts,cnt,p,prev,prompt,248063,shift)
                    for u,z in zip((y,e,pos,m,a,b),(yh,eh,ph,mh,ah,bh)):
                        torch.testing.assert_close(u,z,atol=2e-6,rtol=1e-5)
                    k=offset('near',n,ids,pending)
                    assert e.tolist()==[n,k],(e,n,k)
                    assert y.tolist()==[ids[k:k+5]],(y,ids,k)
                    start=k if shift else n
                    assert torch.equal(a[:11-start],idx[start:])
                    assert (a[11-start:]==248063).all()
                    assert (b[11-start:,0]==1).all() and (b[11-start:,1:]==0).all()
                    torch.testing.assert_close(b[:11-start],v[start:].softmax(-1),atol=2e-6,rtol=1e-5)
                    layout=NativeLayout(6,POLICIES['no_v_on'],False,12)
                    prefix=prompt or 45+n
                    assert torch.equal(pos,layout.positions(prefix,dev))
                    mask=~layout.visible(prefix,dev)[6:]
                    ref=torch.cat([mask[:,:prefix+1],mask[:,prefix+6:],mask.new_ones((12,51-prefix))],dim=-1)
                    assert torch.equal(m[0,0],ref),(m,ref)
                    cases+=1
    print('DEVICE CHECK OK',cases)
if __name__=='__main__':check()
