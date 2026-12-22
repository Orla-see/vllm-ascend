"""Read a three-row window and directly evaluate the eight draft convolutions."""
from vllm.triton_utils import triton,tl

@triton.jit
def _conv8(C,CI,N,X,W,Y,SC:tl.constexpr,SX:tl.constexpr,TILE:tl.constexpr):
    pid=tl.program_id(0)
    t=pid//(10240//TILE)
    off=pid%(10240//TILE)*TILE+tl.arange(0,TILE)
    prev=tl.load(N).to(tl.int32)-1
    ci=tl.load(CI).to(tl.int64)
    hist=C+ci*SC+prev*10240
    res=tl.full((TILE,),0.,tl.float32)
    for j in tl.static_range(4):
        u=t+j-3
        if u<0:
            lane=tl.load(hist+(u+3)*10240+off)
        else:
            lane=tl.load(X+u*SX+off)
        wt=tl.load(W+j*10240+off)
        res=res+lane.to(tl.float32)*wt.to(tl.float32)
    tl.store(Y+t*10240+off,(res*tl.sigmoid(res)).to(tl.bfloat16))

def conv8(c,ci,n,x,w):
    assert c.shape[1:]==(6,10240) and c[0].is_contiguous()
    assert w.shape==(4,10240) and w.is_contiguous()
    assert x.shape==(8,16384) and x.stride(1)==1
    out=x.new_empty((8,10240))
    _conv8[(80,)](c,ci,n,x,w,out,c.stride(0),x.stride(0),1024,num_warps=8)
    return out
