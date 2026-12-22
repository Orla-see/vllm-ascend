"""Fixed K10 front end for the draft-only GDN scan. No verifier writes."""

import torch
from vllm.triton_utils import triton, tl


@triton.jit
def _fast(M, BG, H, SI, N, QK, OUT, HS: tl.constexpr, BV: tl.constexpr):
    pid = tl.program_id(0)
    head = pid // (128 // BV)
    row = pid % (128 // BV) * BV + tl.arange(0, BV)
    col = tl.arange(0, 128)
    index = tl.load(N).to(tl.int32) - 1
    si = tl.load(SI + index).to(tl.int64)
    init = H + si * HS + head * 16384
    state = tl.load(init + row[:, None] * 128 + col[None, :]).to(tl.float32)
    for t in range(22):
        offset = t * 4096 + (head // 3) * 128
        q = tl.load(QK + offset + col)
        k = tl.load(QK + offset + 2048 + col)
        v = tl.load(M + t * 10240 + 4096 + head * 128 + row).to(tl.float32)
        beta = tl.load(BG + t * 128 + head)
        g = tl.load(BG + t * 128 + 64 + head)
        state = state * g
        err = (v - tl.sum(state * k[None, :], 1)) * beta
        state = state + err[:, None] * k[None, :]
        y = tl.sum(state * q[None, :], 1) * 0.08838834764831845
        tl.store(OUT + t * 6144 + head * 128 + row, y.to(tl.bfloat16))


@triton.jit
def _front(C, CI, N, X, W, Y, BA, LOG, D, QK, BG, SC: tl.constexpr, SX: tl.constexpr, TILE: tl.constexpr):
    pid = tl.program_id(0)
    if pid < 220:
        t = pid // (10240 // TILE)
        off = pid % (10240 // TILE) * TILE + tl.arange(0, TILE)
        prev = tl.load(N).to(tl.int32) - 1
        ci = tl.load(CI).to(tl.int64)
        hist = C + ci * SC + prev * 10240
        res = tl.full((TILE,), 0.0, tl.float32)
        for j in tl.static_range(4):
            u = t + j - 3
            if u < 0:
                lane = tl.load(hist + (u + 3) * 10240 + off)
            else:
                lane = tl.load(X + u * SX + off)
            wt = tl.load(W + j * 10240 + off)
            res = res + lane.to(tl.float32) * wt.to(tl.float32)
        act = (res * tl.sigmoid(res)).to(tl.bfloat16)
        if pid % 10 < 4:
            q = tl.reshape(act, (8, 128)).to(tl.float32)
            scale = tl.rsqrt(tl.sum(q * q, 1) + 1e-6)
            tl.store(QK + t * 4096 + off, tl.reshape(q * scale[:, None], (1024,)))
        else:
            tl.store(Y + t * 10240 + off, act)
    else:
        step = pid - 220
        h = tl.arange(0, 64)
        logval = tl.load(LOG + h, mask=h < 48, other=0.0).to(tl.float32)
        bias = tl.load(D + h, mask=h < 48, other=0.0).to(tl.float32)
        b = tl.load(BA + step * 96 + h, mask=h < 48, other=0.0).to(tl.float32)
        gate = tl.load(BA + step * 96 + h + 48, mask=h < 48, other=0.0).to(tl.float32) + bias
        decay = tl.exp(-tl.exp(logval) * (tl.maximum(gate, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(gate)))))
        tl.store(BG + step * 128 + h, tl.sigmoid(b))
        tl.store(BG + step * 128 + h + 64, decay)


def front_scan(c, ci, n, x, w, ba, h, si, num, alog, dt):
    assert c.shape[1:] == (13, 10240) and c[0].is_contiguous()
    assert w.shape == (4, 10240) and w.is_contiguous()
    assert x.shape == (22, 16384) and x.stride(1) == 1 and ba.shape == (22, 96)
    assert ba.is_contiguous() and h[0].is_contiguous() and h.shape[1:] == (48, 128, 128)
    assert si.shape == (1, 11) and si.stride(-1) == 1
    mixed = x.new_empty((22, 10240))
    out = x.new_empty((22, 48, 128))
    qk = out.new_empty((22, 4096), dtype=torch.float32)
    bg = out.new_empty((22, 128), dtype=torch.float32)
    _front[(242,)](c, ci, n, x, w, mixed, ba, alog, dt, qk, bg, c.stride(0), x.stride(0), 1024, num_warps=8)
    _fast[(96,)](mixed, bg, h, si, num, qk, out, h.stride(0), 64, num_warps=8)
    return out
