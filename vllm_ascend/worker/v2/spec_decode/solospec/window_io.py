"""Fixed K=3 device selector. No scalar or index from the NPU reaches Python."""
import torch
from vllm.triton_utils import triton,tl

@triton.jit
def _select(Values,Ids,Count,Pending,Prev,Pos,Mask,Proposal,Event,Carry,Prob,
            PROMPT:tl.constexpr,MASK_ID:tl.constexpr,SHIFT:tl.constexpr):
    row=tl.program_id(0)
    if PROMPT>0:
        n=1
        prefix=PROMPT
    else:
        n=tl.load(Count).to(tl.int32)
        prefix=tl.load(Prev).to(tl.int32)+n
    pending=tl.load(Pending).to(tl.int32)
    here=tl.load(Ids+(n-1)*8).to(tl.int32)
    left=tl.load(Ids+tl.maximum(0,n-2)*8).to(tl.int32)
    right=tl.load(Ids+n*8).to(tl.int32)
    k=tl.where(here==pending,n,tl.where((n>1)&(left==pending),n-1,tl.where((n<4)&(right==pending),n+1,n)))
    if row==7:
        tl.store(Event,n)
        tl.store(Event+1,k)
        i=tl.arange(0,16)
        tl.store(Pos+i,prefix+tl.where(i<4,i,i-4),mask=i<12)
        b=tl.arange(0,8)
        token=tl.load(Ids+(k+b)*8,mask=b<3,other=0)
        tl.store(Proposal+b,token,mask=b<3)
    else:
        src=row+n
        if SHIFT:
            src=row+k
        j=tl.arange(0,8)
        ix=tl.load(Ids+src*8+j,mask=src<7,other=MASK_ID)
        z=tl.load(Values+src*8+j,mask=src<7,other=0.).to(tl.float32)
        e=tl.exp(z-tl.max(z,0))
        p=e/tl.sum(e,0)
        tl.store(Carry+row*8+j,ix)
        tl.store(Prob+row*8+j,tl.where(src<7,p,tl.where(j==0,1.,0.)))
    c=tl.arange(0,64)
    blocked=tl.where(row==0,(c>=prefix)&(c!=prefix+1),(c>=prefix+9)|(c==prefix+1))
    tl.store(Mask+row*64+c,blocked)

def select(values,idx,count,pending,prev,prompt,mask_id,shift=False):
    assert values.shape==idx.shape==(7,8) and values.is_contiguous() and idx.is_contiguous()
    assert count.numel()==pending.numel()==1
    pos=idx.new_empty(12,dtype=torch.long)
    mask=idx.new_empty((1,1,8,64),dtype=torch.bool)
    proposal=idx.new_empty((1,3),dtype=torch.long)
    event=idx.new_empty(2,dtype=torch.int32)
    carry=idx.new_empty((7,8),dtype=torch.long)
    prob=values.new_empty((7,8),dtype=torch.float32)
    _select[(8,)](values,idx,count,pending,prev,pos,mask,proposal,event,carry,prob,prompt,mask_id,shift)
    return proposal,event,pos,mask,(carry,prob)

def top8(scores,mask_id):
    x=scores.float()
    x[:,mask_id]=-torch.inf
    return x.topk(8,dim=-1)
