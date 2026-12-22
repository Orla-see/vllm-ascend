"""Fixed K=10 device selector. No scalar or index from the NPU reaches Python."""

import torch
from vllm.triton_utils import triton, tl


@triton.jit
def _select(
    Values,
    Ids,
    Count,
    Pending,
    Prev,
    Pos,
    Mask,
    Proposal,
    Event,
    Carry,
    Prob,
    PROMPT: tl.constexpr,
    MASK_ID: tl.constexpr,
    RULE: tl.constexpr,
    WIDTH: tl.constexpr,
):
    row = tl.program_id(0)
    if PROMPT > 0:
        n = 1
        prefix = PROMPT
    else:
        n = tl.load(Count).to(tl.int32)
        prefix = tl.load(Prev).to(tl.int32) + n
    pending = tl.load(Pending).to(tl.int32)
    here = tl.load(Ids + (n - 1) * 8).to(tl.int32)
    left = tl.load(Ids + tl.maximum(0, n - 2) * 8).to(tl.int32)
    right = tl.load(Ids + n * 8).to(tl.int32)
    k = tl.where(
        here == pending,
        n,
        tl.where((n > 1) & (left == pending), n - 1, tl.where((n < 11) & (right == pending), n + 1, n)),
    )
    missed = (here != pending) & (k == n)
    if row == 21:
        tl.store(Event, n)
        tl.store(Event + 1, k)
        tl.store(Event + 2, missed.to(tl.int32))
        i = tl.arange(0, 64)
        tl.store(Pos + i, prefix + tl.where(i < 11, i, i - 11), mask=i < 33)
        b = tl.arange(0, 16)
        token = tl.load(Ids + (k + b) * 8, mask=b < 10, other=0)
        tl.store(Proposal + b, token, mask=b < 10)
    else:
        src = row + k
        if (RULE == 8) | (RULE == 11) | (RULE == 12):
            src = tl.where((n == 1) & missed, 21, src)
        if RULE == 9:
            src = tl.where((row >= 10) | ((n == 1) & missed), 21, src)
        if RULE == 10:
            src = tl.where((row >= 5) | ((n == 1) & missed), 21, src)
        j = tl.arange(0, 8)
        ix = tl.load(Ids + src * 8 + j, mask=src < 21, other=MASK_ID)
        z = tl.load(Values + src * 8 + j, mask=src < 21, other=0.0).to(tl.float32)
        if RULE == 11:
            z = tl.where(row >= 5, z * 1.35, z)
        if RULE == 12:
            z = tl.where(row >= 5, z * 0.7, z)
        e = tl.exp(z - tl.max(z, 0))
        p = e / tl.sum(e, 0)
        tl.store(Carry + row * 8 + j, ix)
        tl.store(Prob + row * 8 + j, tl.where(src < 21, p, tl.where(j == 0, 1.0, 0.0)))
    c = tl.arange(0, WIDTH)
    blocked = tl.where(row == 0, (c >= prefix) & (c != prefix + 1), (c >= prefix + 23) | (c == prefix + 1))
    tl.store(Mask + row * WIDTH + c, blocked)


def select(values, idx, count, pending, prev, prompt, mask_id, rule=0, width=2048):
    assert values.shape == idx.shape == (21, 8) and values.is_contiguous() and idx.is_contiguous()
    assert count.numel() == pending.numel() == 1
    pos = idx.new_empty(33, dtype=torch.long)
    mask = idx.new_empty((1, 1, 22, width), dtype=torch.bool)
    proposal = idx.new_empty((1, 10), dtype=torch.long)
    event = idx.new_empty(3, dtype=torch.int32)
    carry = idx.new_empty((21, 8), dtype=torch.long)
    prob = values.new_empty((21, 8), dtype=torch.float32)
    _select[(22,)](
        values, idx, count, pending, prev, pos, mask, proposal, event, carry, prob, prompt, mask_id, rule, width
    )
    return proposal, event, pos, mask, (carry, prob)


@triton.jit
def _embed(Weight, Tokens, Carry, Prob, Out, H: tl.constexpr, T: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // (H // T)
    col = pid % (H // T) * T + tl.arange(0, T)
    if row < 12:
        token = tl.load(Tokens + row % 11).to(tl.int32)
        tl.store(Out + row * H + col, tl.load(Weight + token * H + col))
    else:
        total = tl.full((T,), 0.0, tl.float32)
        for i in tl.static_range(8):
            off = (row - 12) * 8 + i
            token = tl.load(Carry + off).to(tl.int32)
            p = tl.load(Prob + off).to(tl.bfloat16).to(tl.float32)
            x = tl.load(Weight + token * H + col).to(tl.float32)
            total = total + (x * p).to(tl.bfloat16).to(tl.float32)
        tl.store(Out + row * H + col, total.to(tl.bfloat16))


def embed(weight, tokens, carry, prob):
    assert weight.is_contiguous() and weight.dtype == torch.bfloat16 and weight.shape[1] == 5120
    assert tokens.is_contiguous() and tokens.numel() == 11
    out = weight.new_empty((33, 5120))
    _embed[(165,)](weight, tokens, carry, prob, out, 5120, 1024)
    return out


@triton.jit
def _pack(
    K, V, CK, CV, TABLE, POS, KO, VO, KS: tl.constexpr, VS: tl.constexpr, SK: tl.constexpr, SV: tl.constexpr
):
    r = tl.program_id(0)
    prefix = tl.load(POS).to(tl.int32)
    j = tl.arange(0, 1024)
    if r < prefix:
        page = tl.load(TABLE + r // 128).to(tl.int64)
        k = tl.load(CK + page * KS + (r % 128) * 1024 + j)
        v = tl.load(CV + page * VS + (r % 128) * 1024 + j)
        tl.store(KO + r * 1024 + j, k)
        tl.store(VO + r * 1024 + j, v)
    else:
        # P, P', D1..D21. Never load V1..10. Repeat P into masked padding.
        t = r - prefix
        src = tl.where((t >= 1) & (t <= 22), t + 10, 0)
        kt = tl.load(K + src * SK + j)
        vt = tl.load(V + src * SV + j)
        tl.store(KO + r * 1024 + j, kt)
        tl.store(VO + r * 1024 + j, vt)


def pack(k, v, ck, cv, table, pos):
    assert table.ndim == 2 and table.stride(1) == 1
    assert ck.shape[1:] == cv.shape[1:] == (128, 4, 256) and ck[0].is_contiguous() and cv[0].is_contiguous()
    assert k.shape[0] == v.shape[0] == 33 and k[0].numel() == v[0].numel() == 1024
    assert k[0].is_contiguous() and v[0].is_contiguous()
    ko = k.new_empty((1, 2048, 1024))
    vo = v.new_empty((1, 2048, 1024))
    _pack[(2048,)](
        k, v, ck, cv, table, pos, ko, vo, ck.stride(0), cv.stride(0), k.stride(0), v.stride(0), num_warps=8
    )
    return ko, vo
