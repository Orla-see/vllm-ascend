"""Draft-only scan. Native state stays read-only, no recurrent checkpoints."""
import torch
from vllm.triton_utils import tl,triton

@triton.jit
def _scan(M,BA,H,SI,N,LOG,D,OUT, HS:tl.constexpr, BV:tl.constexpr):
    pid=tl.program_id(0)
    head=pid//(128//BV)
    row=pid%(128//BV)*BV+tl.arange(0,BV)
    col=tl.arange(0,128)
    index=tl.load(N).to(tl.int32)-1
    si=tl.load(SI+index).to(tl.int64)
    init=H+si*HS+head*16384
    state=tl.load(init+row[:,None]*128+col[None,:]).to(tl.float32)
    decay=tl.exp(tl.load(LOG+head).to(tl.float32))
    bias=tl.load(D+head).to(tl.float32)
    for t in range(8):
        offset=t*10240+(head//3)*128
        q=tl.load(M+offset+col).to(tl.float32)
        k=tl.load(M+offset+2048+col).to(tl.float32)
        v=tl.load(M+t*10240+4096+head*128+row).to(tl.float32)
        q=q*tl.rsqrt(tl.sum(q*q,0)+1e-6)
        k=k*tl.rsqrt(tl.sum(k*k,0)+1e-6)
        beta=tl.sigmoid(tl.load(BA+t*96+head).to(tl.float32))
        gate=tl.load(BA+t*96+head+48).to(tl.float32)+bias
        g=tl.exp(-decay*(tl.maximum(gate,0.0)+tl.log(1.0+tl.exp(-tl.abs(gate)))))
        state=state*g
        err=(v-tl.sum(state*k[None,:],1))*beta
        state=state+err[:,None]*k[None,:]
        y=tl.sum(state*q[None,:],1)*0.08838834764831845
        tl.store(OUT+t*6144+head*128+row,y.to(tl.bfloat16))

@triton.jit
def _conv(C,CI,N,CO,CS:tl.constexpr):
    pid=tl.program_id(0)
    idx=tl.load(N).to(tl.int32)-1
    c=tl.load(CI).to(tl.int64)
    offsets=pid*1024+tl.arange(0,1024)
    tl.store(CO+offsets,tl.load(C+c*CS+idx*10240+offsets))

def scan(mixed,ba,h,si,n,alog,dt,bv=32):
    assert mixed.shape==(8,10240) and ba.shape==(8,96)
    assert mixed.is_contiguous() and ba.is_contiguous() and h[0].is_contiguous()
    assert h.shape[1:]==(48,128,128) and si.shape==(1,4) and si.stride(-1)==1
    out=mixed.new_empty((8,48,128))
    _scan[(48*128//bv,)](mixed,ba,h,si,n,alog,dt,out,h.stride(0),bv,num_warps=8)
    return out

def fetch_conv(c,ci,n):
    assert c.shape[1:]==(6,10240) and c[0].is_contiguous()
    out=c.new_empty((1,10,10240))
    _conv[(30,)](c,ci,n,out,c.stride(0),num_warps=8)
    return out
