"""Reuse verified-input candidates as proposals only. Offsets are relative to old P."""
import torch
from vllm.triton_utils import triton,tl

@triton.jit
def _stitch(Values,Ids,Count,Pending,Old,Prev,Pos,Mask,Proposal,Event,Carry,Prob,
            PROMPT:tl.constexpr,MASK_ID:tl.constexpr,FIRST:tl.constexpr,LOCAL:tl.constexpr):
    row=tl.program_id(0)
    if PROMPT>0:
        n=1
        prefix=PROMPT
        # Match the 18-row warm start including the adjacent anchor heuristic.
        pending=tl.load(Pending).to(tl.int32)
        here=tl.load(Ids).to(tl.int32)
        right=tl.load(Ids+8).to(tl.int32)
        k=tl.where((here!=pending)&(right==pending),2,1)
        src=row+k+FIRST-1
    else:
        n=tl.load(Count).to(tl.int32)
        prefix=tl.load(Prev).to(tl.int32)+n
        k=n
        src=row+n
    if row==(12-FIRST):
        tl.store(Event,n)
        tl.store(Event+1,k)
        i=tl.arange(0,16)
        # [P,V1..V5,P',Dfirst..D11]. Position gaps do not advance KV or GDN.
        delta=tl.where(i<6,i,tl.where(i==6,0,i-7+FIRST))
        if LOCAL:
            delta=tl.where(i<6,i,i-6)
        tl.store(Pos+i,prefix+delta,mask=i<(19-FIRST))
        b=tl.arange(0,8)
        if PROMPT>0:
            token=tl.load(Ids+(k+b)*8,mask=b<5,other=0)
            tl.store(Event+2,0)
        else:
            target=n+1+b
            keep=target<FIRST
            prior=tl.load(Old+target-1,mask=(b<5)&keep,other=0)
            fresh=tl.load(Ids+(target-FIRST)*8,mask=(b<5)&(~keep),other=0)
            token=tl.where(keep,prior,fresh)
            tl.store(Event+2,tl.maximum(FIRST-n-1,0))
        tl.store(Proposal+b,token,mask=b<5)
        tl.store(Event+3+b,token,mask=b<5)
    else:
        j=tl.arange(0,8)
        if PROMPT>0:
            valid=src<11
        else:
            valid=src<(12-FIRST)
        ix=tl.load(Ids+src*8+j,mask=valid,other=MASK_ID)
        z=tl.load(Values+src*8+j,mask=valid,other=0.).to(tl.float32)
        e=tl.exp(z-tl.max(z,0))
        p=e/tl.sum(e,0)
        tl.store(Carry+row*8+j,ix)
        tl.store(Prob+row*8+j,tl.where(valid,p,tl.where(j==0,1.,0.)))
    c=tl.arange(0,64)
    blocked=tl.where(row==0,(c>=prefix)&(c!=prefix+1),(c>=prefix+(14-FIRST))|(c==prefix+1))
    tl.store(Mask+row*64+c,blocked)

def stitch(values,idx,count,pending,old,prev,prompt,mask_id,first,local=False):
    assert 3<=first<=6 and values.is_contiguous() and idx.is_contiguous()
    assert values.shape==idx.shape==((11 if prompt else 12-first),8)
    assert count.numel()==pending.numel()==1 and (prompt or old.numel()==5)
    pos=idx.new_empty(19-first,dtype=torch.long)
    mask=idx.new_empty((1,1,13-first,64),dtype=torch.bool)
    proposal=idx.new_empty((1,5),dtype=torch.long)
    event=idx.new_empty(8,dtype=torch.int32)
    carry=idx.new_empty((12-first,8),dtype=torch.long)
    prob=values.new_empty((12-first,8),dtype=torch.float32)
    _stitch[(13-first,)](values,idx,count,pending,old,prev,pos,mask,proposal,event,carry,prob,prompt,mask_id,first,local)
    return proposal,event,pos,mask,(carry,prob)

@triton.jit
def _pack(K,V,CK,CV,SLOT,KO,VO, KS:tl.constexpr,VS:tl.constexpr,SK:tl.constexpr,SV:tl.constexpr,ROWS:tl.constexpr):
    r=tl.program_id(0)
    slot=tl.load(SLOT).to(tl.int64)
    page=slot//128
    prefix=(slot%128).to(tl.int32)
    j=tl.arange(0,1024)
    if r<prefix:
        k=tl.load(CK+page*KS+r*1024+j)
        v=tl.load(CV+page*VS+r*1024+j)
        tl.store(KO+r*1024+j,k)
        tl.store(VO+r*1024+j,v)
    else:
        # P, P', Dfirst..D11. Never load V1..5. Repeat P into masked padding.
        t=r-prefix
        src=tl.where((t>=1)&(t<=ROWS),t+5,0)
        kt=tl.load(K+src*SK+j)
        vt=tl.load(V+src*SV+j)
        tl.store(KO+r*1024+j,kt)
        tl.store(VO+r*1024+j,vt)

def pack(k,v,ck,cv,slot):
    assert ck.shape[1:]==cv.shape[1:]==(128,4,256) and ck[0].is_contiguous() and cv[0].is_contiguous()
    assert k.shape[0]==v.shape[0]and 13<=len(k)<=16 and k[0].numel()==v[0].numel()==1024
    assert k[0].is_contiguous() and v[0].is_contiguous()
    ko=k.new_empty((1,64,1024))
    vo=v.new_empty((1,64,1024))
    _pack[(64,)](k,v,ck,cv,slot,ko,vo,ck.stride(0),cv.stride(0),k.stride(0),v.stride(0),len(k)-6,num_warps=8)
    return ko,vo

@triton.jit
def _embed(Weight,Tokens,Carry,Prob,Out,H:tl.constexpr,T:tl.constexpr):
    pid=tl.program_id(0)
    row=pid//(H//T)
    col=pid%(H//T)*T+tl.arange(0,T)
    if row<7:
        token=tl.load(Tokens+row%6).to(tl.int32)
        tl.store(Out+row*H+col,tl.load(Weight+token*H+col))
    else:
        total=tl.full((T,),0.,tl.float32)
        for i in tl.static_range(8):
            off=(row-7)*8+i
            token=tl.load(Carry+off).to(tl.int32)
            p=tl.load(Prob+off).to(tl.bfloat16).to(tl.float32)
            x=tl.load(Weight+token*H+col).to(tl.float32)
            total=total+(x*p).to(tl.bfloat16).to(tl.float32)
        tl.store(Out+row*H+col,total.to(tl.bfloat16))

def embed(weight,tokens,carry,prob):
    assert weight.is_contiguous() and weight.dtype==torch.bfloat16 and weight.shape[1]==5120
    assert tokens.is_contiguous() and tokens.numel()==6
    out=weight.new_empty((7+len(carry),5120))
    _embed[(len(out)*5,)](weight,tokens,carry,prob,out,5120,1024)
    return out
