"""Bit-exact scratch IO, including padded state strides and strided K/V."""
import torch
from vllm_ascend.worker.v2.spec_decode.solospec.lane_io import seed,pack
d='npu:0'
torch.manual_seed(42)
def rand(*shape):return torch.randn(*shape,device=d,dtype=torch.bfloat16)
def ids(*a):return torch.tensor(a,device=d,dtype=torch.int32)
c=rand(6,8,10240)[:,:6]
h=torch.randn(6,56,128,128,device=d)[:,:48]
ck,cv=[rand(4,256,4,256)[:,:128] for _ in range(2)]
k,v=rand(12,2048).chunk(2,dim=-1)
cols=[2,4,3,1]
for a in range(1,5):
    cs,hs=seed(c,h,ids(2),ids(*cols)[None],ids(a))
    assert torch.equal(cs[0,:3],c[2,a-1:a+2])
    assert torch.equal(hs[0],h[cols[a-1]])
    print('seed',a,'OK')
for p in (1,7,16,31,39,54,55):
    ko,vo=pack(k,v,ck,cv,ids(2*128+p))
    for t,o,cache in [(k,ko,ck),(v,vo,cv)]:
        ref=torch.cat((cache[2,:p].reshape(p,-1),t[:1],t[4:]))
        assert torch.equal(ref,o[0,:p+9])
    print('K/V',p,'OK')
torch.npu.synchronize()
