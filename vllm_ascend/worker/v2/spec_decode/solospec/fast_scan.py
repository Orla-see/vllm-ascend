"""Precompute shared GDN normalization and gates for the eight draft rows."""
import torch
from vllm.triton_utils import triton,tl

@triton.jit
def _prepare(M,BA,LOG,D,QK,BG):
    pid=tl.program_id(0)
    if pid<32:
        j=pid*8+tl.arange(0,8)
        t=j//32
        head=j%32
        col=tl.arange(0,128)
        a=tl.load(M+t[:,None]*10240+head[:,None]*128+col[None,:]).to(tl.float32)
        scale=tl.rsqrt(tl.sum(a*a,1)+1e-6)
        tl.store(QK+j[:,None]*128+col[None,:],a*scale[:,None])
    else:
        step=pid-32
        h=tl.arange(0,64)
        logval=tl.load(LOG+h,mask=h<48,other=0.).to(tl.float32)
        bias=tl.load(D+h,mask=h<48,other=0.).to(tl.float32)
        b=tl.load(BA+step*96+h,mask=h<48,other=0.).to(tl.float32)
        gate=tl.load(BA+step*96+h+48,mask=h<48,other=0.).to(tl.float32)+bias
        decay=tl.exp(-tl.exp(logval)*(tl.maximum(gate,0.)+tl.log(1.+tl.exp(-tl.abs(gate)))))
        tl.store(BG+step*128+h,tl.sigmoid(b))
        tl.store(BG+step*128+h+64,decay)

@triton.jit
def _fast(M,BG,H,SI,N,QK,OUT, HS:tl.constexpr, BV:tl.constexpr):
    pid=tl.program_id(0)
    head=pid//(128//BV)
    row=pid%(128//BV)*BV+tl.arange(0,BV)
    col=tl.arange(0,128)
    index=tl.load(N).to(tl.int32)-1
    si=tl.load(SI+index).to(tl.int64)
    init=H+si*HS+head*16384
    state=tl.load(init+row[:,None]*128+col[None,:]).to(tl.float32)
    for t in range(8):
        offset=t*4096+(head//3)*128
        q=tl.load(QK+offset+col)
        k=tl.load(QK+offset+2048+col)
        v=tl.load(M+t*10240+4096+head*128+row).to(tl.float32)
        beta=tl.load(BG+t*128+head)
        g=tl.load(BG+t*128+64+head)
        state=state*g
        err=(v-tl.sum(state*k[None,:],1))*beta
        state=state+err[:,None]*k[None,:]
        y=tl.sum(state*q[None,:],1)*0.08838834764831845
        tl.store(OUT+t*6144+head*128+row,y.to(tl.bfloat16))

def fast(mixed,ba,h,si,n,alog,dt,bv=64):
    assert mixed.shape==(8,10240) and ba.shape==(8,96)
    assert mixed.is_contiguous() and ba.is_contiguous() and h[0].is_contiguous()
    assert h.shape[1:]==(48,128,128) and si.shape==(1,4) and si.stride(-1)==1
    out=mixed.new_empty((8,48,128))
    qk=out.new_empty((8,4096),dtype=torch.float32)
    bg=out.new_empty((8,128),dtype=torch.float32)
    _prepare[(40,)](mixed,ba,alog,dt,qk,bg)
    _fast[(48*128//bv,)](mixed,bg,h,si,n,qk,out,h.stride(0),bv,num_warps=8)
    return out
