"""History is private to one request. Only verifier-committed IDs and new P enter it."""
import torch
from vllm.triton_utils import triton,tl

@triton.jit
def _advance(H, Old, Pending, Pos, Event):
    p=tl.load(Pos).to(tl.int32)
    n=tl.load(Event).to(tl.int32)
    j=tl.arange(0,8)
    a=tl.load(Old+j,mask=j<5,other=0).to(tl.int32)
    tl.store(H+p-n+1+j,a,mask=j<n-1)
    tl.store(H+p,tl.load(Pending).to(tl.int32))

@triton.jit
def _match(H, Pos, E, Raw, Top, Values, Scores, Out, Debug, STRIDE:tl.constexpr, MODE:tl.constexpr):
    p=tl.load(Pos).to(tl.int32)
    j=tl.arange(0,512)
    equal=j<p
    length=tl.full((512,),0,tl.int32)
    for t in tl.static_range(6):
        other=tl.load(H+j-t,mask=(j>=t)&(j<p),other=-2).to(tl.int32)
        actual=tl.load(H+tl.maximum(p-t,0)).to(tl.int32)
        equal=equal & (j>=t) & (other==actual)
        length=length+equal.to(tl.int32)
    # Longest suffix first. Ties take the most recent match.
    score=tl.max(length*1024+tl.where(j<p,j,0),0)
    l=score//1024
    end=score%1024
    n=tl.load(E).to(tl.int32)
    k=tl.load(E+1).to(tl.int32)
    miss=tl.load(E+2).to(tl.int32)
    pending=tl.load(H+p).to(tl.int32)
    orig=tl.load(Raw).to(tl.int32)
    src=tl.load(H+end+1).to(tl.int32)
    b=tl.arange(0,8)
    top=tl.load(Top+8*k+b).to(tl.int32)
    in8=tl.max((top==src).to(tl.int32),0)
    old=tl.load(Raw+b,mask=b<5,other=0).to(tl.int32)
    cp=tl.load(H+end+1+b,mask=(end+1+b)<=p,other=0).to(tl.int32)
    # Compare the pending token to the best logit in each nearby row.
    # Do not change the verifier's position, event or soft carry.
    left=tl.maximum(1,k-1)
    right=tl.minimum(6,k+1)
    a=tl.load(Scores+(left-1)*STRIDE+pending).to(tl.float32)-tl.load(Values+(left-1)*8)
    c=tl.load(Scores+(k-1)*STRIDE+pending).to(tl.float32)-tl.load(Values+(k-1)*8)
    d=tl.load(Scores+(right-1)*STRIDE+pending).to(tl.float32)-tl.load(Values+(right-1)*8)
    best=tl.where(a>d,left,right)
    gain=tl.maximum(a,d)-c
    move=(miss==1)&(gain>2.0)
    if MODE==7:
        move=(miss==1)&(gain>0.5)
    if MODE==8:
        move=(miss==1)&(gain>1.0)&(tl.maximum(a,d)>-3.0)
    if MODE==9:
        move=(miss==1)&(gain>1.0)
    anchor=tl.where(move,best,k)
    shifted=tl.load(Top+(anchor+b)*8,mask=b<5,other=0).to(tl.int32)
    q=tl.load(Top+anchor*8).to(tl.int32)
    # Restrict history to proposals supported by local model scores.
    take=tl.where((miss==1)&(l>=2)&(in8==1)&(anchor==k),1,0)
    if MODE==9:
        take=tl.where((l>=4)&(src==q),tl.minimum(5,p-end),take)
    if MODE==10:
        take=tl.where((miss==1)&(l>=2)&(in8==1),1,0)
        anchor=k
        shifted=old
        q=orig
    new=tl.where(b<take,cp,shifted)
    tl.store(Debug+11,anchor)
    tl.store(Debug+12,(gain*100).to(tl.int32))
    tl.store(Out+b,new,mask=b<5)
    tl.store(Debug,n)
    tl.store(Debug+1,k)
    tl.store(Debug+2,miss)
    tl.store(Debug+3,l)
    tl.store(Debug+4,take)
    tl.store(Debug+5,orig)
    tl.store(Debug+6,tl.where(take>0,src,q))
    tl.store(Debug+7,src)
    tl.store(Debug+8,pending)
    tl.store(Debug+9,in8)
    tl.store(Debug+10,p)

def assist(hist,old,pending,pos,event,raw,ids,values,scores,mode):
    _advance[(1,)](hist,old,pending,pos,event)
    out=torch.empty_like(raw)
    debug=event.new_empty(13)
    _match[(1,)](hist,pos,event,raw,ids,values,scores,out,debug,scores.stride(0),mode)
    return out,debug
