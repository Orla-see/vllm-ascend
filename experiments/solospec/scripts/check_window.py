import torch,torch_npu
from vllm_ascend.worker.v2.spec_decode.solospec.window_io import select,top8
from vllm_ascend.worker.v2.spec_decode.solospec.native_packed import NativeLayout,POLICIES
from vllm_ascend.worker.v2.spec_decode.solospec.anchor_state import offset
def check():
    torch.manual_seed(100)
    dev="npu:0"
    data=torch.randn((7,248320),device=dev)
    data[:,248063]=50.
    v,idx=top8(data,248063)
    assert not (idx==248063).any()
    ids=idx[:,0].tolist()
    cases=0
    for prompt in (0,15):
        for n in ([1] if prompt else range(1,5)):
            for pending in ids[:4]+[-1]:
                for shift in (False,True):
                    cnt=torch.tensor([n],device=dev,dtype=torch.int32)
                    p=torch.tensor([[pending]],device=dev)
                    prev=torch.tensor([51],device=dev)
                    y,e,pos,m,(a,b)=select(v,idx,cnt,p,prev,prompt,248063,shift)
                    k=offset('near',n,ids,pending)
                    assert e.tolist()==[n,k],(e,n,k)
                    assert y.tolist()==[ids[k:k+3]],(y,ids,k)
                    start=k if shift else n
                    assert torch.equal(a[:7-start],idx[start:])
                    assert (a[7-start:]==248063).all()
                    assert (b[7-start:,0]==1).all() and (b[7-start:,1:]==0).all()
                    torch.testing.assert_close(b[:7-start],v[start:].softmax(-1),atol=2e-6,rtol=1e-5)
                    layout=NativeLayout(4,POLICIES['no_v_on'],False)
                    prefix=prompt or 51+n
                    assert torch.equal(pos,layout.positions(prefix,dev))
                    mask=~layout.visible(prefix,dev)[4:]
                    ref=torch.cat([mask[:,:prefix+1],mask[:,prefix+4:],mask.new_ones((8,55-prefix))],dim=-1)
                    assert torch.equal(m[0,0],ref),(m,ref)
                    cases+=1
    print('DEVICE CHECK OK',cases)
if __name__=='__main__':check()
