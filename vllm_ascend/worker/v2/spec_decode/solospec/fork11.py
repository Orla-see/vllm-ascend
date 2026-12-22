"""TP1, BS=1. Device-only sibling checkpoint selection. Row 10 is a child of row 0."""

from vllm.triton_utils import triton, tl


@triton.jit
def kv_fork(K, V, Slots, Take, KS: tl.constexpr, VS: tl.constexpr, SWAP: tl.constexpr):
    # Temporary exchange of two speculative entries, or permanent B->A if selected.
    use = tl.load(Take)
    if (use != 0) | SWAP:
        i = tl.load(Slots + 1).to(tl.int64)
        j = tl.load(Slots + 10).to(tl.int64)
        c = tl.arange(0, 1024)
        ka = K + (i // 128) * KS + (i % 128) * 1024 + c
        kb = K + (j // 128) * KS + (j % 128) * 1024 + c
        va = V + (i // 128) * VS + (i % 128) * 1024 + c
        vb = V + (j // 128) * VS + (j % 128) * 1024 + c
        oldk = tl.load(ka)
        oldv = tl.load(va)
        bk = tl.load(kb)
        bv = tl.load(vb)
        tl.store(ka, bk)
        tl.store(va, bv)
        if SWAP:
            tl.store(kb, oldk)
            tl.store(vb, oldv)


@triton.jit
def gdn_commit(C, H, CI, SI, Side, Take, CS: tl.constexpr, HS: tl.constexpr):
    # The native 11-row convolution stores [old-2, old-1, P, A1, ..., A9, B].
    if tl.load(Take) != 0:
        pid = tl.program_id(0)
        if pid < 192:
            slot = tl.load(SI + 1).to(tl.int64)
            ix = pid * 4096 + tl.arange(0, 4096)
            tl.store(H + slot * HS + ix, tl.load(Side + ix))
        else:
            ci = tl.load(CI).to(tl.int64)
            cx = (pid - 192) * 1024 + tl.arange(0, 1024)
            tl.store(C + ci * CS + 30720 + cx, tl.load(C + ci * CS + 122880 + cx))
