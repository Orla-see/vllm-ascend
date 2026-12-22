"""Logical KV rows are gathered through the target's block table."""
from vllm.triton_utils import triton,tl

@triton.jit
def _pack(K, V, CK, CV, TABLE, POS, KO, VO, KS: tl.constexpr, VS: tl.constexpr, SK: tl.constexpr, SV: tl.constexpr):
    r = tl.program_id(0)
    prefix = tl.load(POS).to(tl.int32)
    j = tl.arange(0, 1024)
    if r < prefix:
        page = tl.load(TABLE + r//128).to(tl.int64)
        k = tl.load(CK + page * KS + (r%128) * 1024 + j)
        v = tl.load(CV + page * VS + (r%128) * 1024 + j)
        tl.store(KO + r * 1024 + j, k)
        tl.store(VO + r * 1024 + j, v)
    else:
        # P, P', D1..D11. Never load V1..5. Repeat P into masked padding.
        t = r - prefix
        src = tl.where((t >= 1) & (t <= 12), t + 5, 0)
        kt = tl.load(K + src * SK + j)
        vt = tl.load(V + src * SV + j)
        tl.store(KO + r * 1024 + j, kt)
        tl.store(VO + r * 1024 + j, vt)


def pack(k, v, ck, cv, table,pos):
    assert table.ndim==2 and table.stride(1)==1
    assert ck.shape[1:] == cv.shape[1:] == (128, 4, 256) and ck[0].is_contiguous() and cv[0].is_contiguous()
    assert k.shape[0] == v.shape[0] == 18 and k[0].numel() == v[0].numel() == 1024
    assert k[0].is_contiguous() and v[0].is_contiguous()
    ko = k.new_empty((1, 512, 1024))
    vo = v.new_empty((1, 512, 1024))
    _pack[(512,)](k, v, ck, cv, table,pos, ko, vo, ck.stride(0), cv.stride(0), k.stride(0), v.stride(0), num_warps=8)
    return ko, vo
