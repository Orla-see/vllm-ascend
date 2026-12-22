"""Parallel vocabulary partition and fused top-8 merge + dynamic K3 window."""
import torch
from vllm.triton_utils import triton,tl

@triton.jit
def _winner(Values,Ids,row,WIDTH:tl.constexpr):
    part=tl.arange(0,8)
    off=row*64+part*8
    x=tl.load(Values+off).to(tl.float32)
    first=tl.min(tl.where(x==tl.max(x,0),part,8),0)
    return tl.load(Ids+row*64+first*8).to(tl.int32)+first*WIDTH

@triton.jit
def _merge(Values,Ids,Count,Pending,Prev,Pos,Mask,Proposal,Event,Carry,Prob,
            PROMPT:tl.constexpr,MASK_ID:tl.constexpr,SHIFT:tl.constexpr,WIDTH:tl.constexpr):
    row=tl.program_id(0)
    if PROMPT>0:
        n=1
        prefix=PROMPT
    else:
        n=tl.load(Count).to(tl.int32)
        prefix=tl.load(Prev).to(tl.int32)+n
    pending=tl.load(Pending).to(tl.int32)
    here=_winner(Values,Ids,n-1,WIDTH)
    left=_winner(Values,Ids,tl.maximum(0,n-2),WIDTH)
    right=_winner(Values,Ids,n,WIDTH)
    k=tl.where(here==pending,n,tl.where((n>1)&(left==pending),n-1,tl.where((n<4)&(right==pending),n+1,n)))
    if row==7:
        tl.store(Event,n)
        tl.store(Event+1,k)
        i=tl.arange(0,16)
        tl.store(Pos+i,prefix+tl.where(i<4,i,i-4),mask=i<12)
        for i in tl.static_range(3):
            tl.store(Proposal+i,_winner(Values,Ids,k+i,WIDTH))
    else:
        src=row+n
        if SHIFT:
            src=row+k
        safe=tl.minimum(src,6)
        t=tl.arange(0,64)
        j=tl.arange(0,8)
        x=tl.load(Values+safe*64+t).to(tl.float32)
        ix=tl.full((8,),MASK_ID,tl.int32)
        z=tl.full((8,),0.,tl.float32)
        for i in tl.static_range(8):
            best=tl.max(x,0)
            rank=tl.min(tl.where(x==best,t,64),0)
            id_i=tl.load(Ids+safe*64+rank).to(tl.int32)+(rank//8)*WIDTH
            ix=tl.where((j==i)&(src<7),id_i,ix)
            z=tl.where(j==i,best,z)
            x=tl.where(t==rank,-float("inf"),x)
        e=tl.exp(z-tl.max(z,0))
        p=e/tl.sum(e,0)
        tl.store(Carry+row*8+j,ix)
        tl.store(Prob+row*8+j,tl.where(src<7,p,tl.where(j==0,1.,0.)))
    c=tl.arange(0,64)
    blocked=tl.where(row==0,(c>=prefix)&(c!=prefix+1),(c>=prefix+9)|(c==prefix+1))
    tl.store(Mask+row*64+c,blocked)

def merge(values,idx,count,pending,prev,prompt,mask_id,shift=False):
    assert values.shape==idx.shape==(7,8,8) and values.is_contiguous() and idx.is_contiguous()
    assert count.numel()==pending.numel()==1
    pos=idx.new_empty(12,dtype=torch.long)
    mask=idx.new_empty((1,1,8,64),dtype=torch.bool)
    proposal=idx.new_empty((1,3),dtype=torch.long)
    event=idx.new_empty(2,dtype=torch.int32)
    carry=idx.new_empty((7,8),dtype=torch.long)
    prob=values.new_empty((7,8),dtype=torch.float32)
    _merge[(8,)](values,idx,count,pending,prev,pos,mask,proposal,event,carry,prob,prompt,mask_id,shift,31040)
    return proposal,event,pos,mask,(carry,prob)

def partial(scores,mask_id):
    assert scores.shape==(7,248320)
    x=scores.float()
    x[:,mask_id]=-torch.inf
    return x.view(7,8,31040).topk(8,dim=-1)

@triton.jit
def _embed(Weight,Tokens,Carry,Prob,Out,H:tl.constexpr,T:tl.constexpr):
    pid=tl.program_id(0)
    row=pid//(H//T)
    col=pid%(H//T)*T+tl.arange(0,T)
    if row<5:
        token=tl.load(Tokens+row%4).to(tl.int32)
        tl.store(Out+row*H+col,tl.load(Weight+token*H+col))
    else:
        total=tl.full((T,),0.,tl.float32)
        for i in tl.static_range(8):
            off=(row-5)*8+i
            token=tl.load(Carry+off).to(tl.int32)
            p=tl.load(Prob+off).to(tl.bfloat16).to(tl.float32)
            x=tl.load(Weight+token*H+col).to(tl.float32)
            total=total+(x*p).to(tl.bfloat16).to(tl.float32)
        tl.store(Out+row*H+col,total.to(tl.bfloat16))

def embed(weight,tokens,carry,prob):
    assert weight.is_contiguous() and weight.dtype==torch.bfloat16 and weight.shape[1]==5120
    assert tokens.is_contiguous() and tokens.numel()==4
    out=weight.new_empty((12,5120))
    _embed[(60,)](weight,tokens,carry,prob,out,5120,1024)
    return out
