"""TP1 BF16 K=3 scratch IO for a single short Qwen3.8-27B request."""
import torch
from vllm.triton_utils import triton,tl

@triton.jit
def _seed(C,H,CI,SI,N,CO,HO, CS:tl.constexpr, HS:tl.constexpr, TILE:tl.constexpr):
    pid=tl.program_id(0)
    # 48 heads * 128 * 128 FP32 state. Separate tasks for three convolution rows.
    prev=tl.load(N).to(tl.int32)-1
    if pid < 786432//TILE:
        si=tl.load(SI+prev).to(tl.int64)
        col=pid*TILE+tl.arange(0,TILE)
        val=tl.load(H+si*HS+col)
        tl.store(HO+col,val)
    else:
        ci=tl.load(CI).to(tl.int64)
        off=(pid-786432//TILE)*2048+tl.arange(0,2048)
        valc=tl.load(C+ci*CS+prev*10240+off)
        tl.store(CO+off,valc)

def seed(c,h,ci,si,accepted):
    assert c.shape[1:]==(6,10240) and h.shape[1:]==(48,128,128)
    assert c[0].is_contiguous() and h[0].is_contiguous()
    assert si.shape==(1,4) and si.stride(-1)==1 and accepted.numel()==1
    cs=c.new_empty((1,10,10240))
    hs=h.new_empty((8,48,128,128))
    _seed[(96+15,)](c,h,ci,si,accepted,cs,hs,c.stride(0),h.stride(0),8192,num_warps=8)
    return cs,hs

@triton.jit
def _pack(K,V,CK,CV,SLOT,KO,VO, KS:tl.constexpr,VS:tl.constexpr,SK:tl.constexpr,SV:tl.constexpr):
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
        # P, P', D1..D7. Never load V1..3. Repeat P into masked padding.
        t=r-prefix
        src=tl.where((t>=1)&(t<=8),t+3,0)
        kt=tl.load(K+src*SK+j)
        vt=tl.load(V+src*SV+j)
        tl.store(KO+r*1024+j,kt)
        tl.store(VO+r*1024+j,vt)

def pack(k,v,ck,cv,slot):
    assert ck.shape[1:]==cv.shape[1:]==(128,4,256) and ck[0].is_contiguous() and cv[0].is_contiguous()
    assert k.shape[0]==v.shape[0]==12 and k[0].numel()==v[0].numel()==1024
    assert k[0].is_contiguous() and v[0].is_contiguous()
    ko=k.new_empty((1,64,1024))
    vo=v.new_empty((1,64,1024))
    _pack[(64,)](k,v,ck,cv,slot,ko,vo,ck.stride(0),cv.stride(0),k.stride(0),v.stride(0),num_warps=8)
    return ko,vo
