"""Fixed K=5 device selector. No scalar or index from the NPU reaches Python."""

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
        tl.where((n > 1) & (left == pending), n - 1, tl.where((n < 6) & (right == pending), n + 1, n)),
    )
    # k indexes a possible anchor, not the amount the verifier commits.
    # D1..D11 must leave five candidate rows after k.
    if (RULE == 1) | (RULE == 6):
        far_l = tl.load(Ids + tl.maximum(0,n-3)*8).to(tl.int32)
        far_r = tl.load(Ids + (n+1)*8).to(tl.int32)
        k = tl.where((here!=pending)&(k==n),
            tl.where((n>2)&(far_l==pending),n-2,tl.where((n<=4)&(far_r==pending),n+2,n)), k)
    if RULE == 2:
        second = tl.load(Ids + (n-1)*8+1).to(tl.int32)
        k = tl.where(second==pending,n,k)
    if RULE == 7:
        rank_l=tl.load(Ids + tl.maximum(0,n-2)*8 + 1).to(tl.int32)
        rank_r=tl.load(Ids + n*8 + 1).to(tl.int32)
        rank_c=tl.load(Ids + (n-1)*8 + 1).to(tl.int32)
        k=tl.where((here!=pending)&(k==n)&(rank_c!=pending),
             tl.where((n>1)&(rank_l==pending),n-1,tl.where((n<6)&(rank_r==pending),n+1,n)),k)
    missed=(here!=pending)&(k==n)
    if row == 11:
        tl.store(Event, n)
        tl.store(Event + 1, k)
        tl.store(Event + 2, missed.to(tl.int32))
        i = tl.arange(0, 32)
        tl.store(Pos + i, prefix + tl.where(i < 6, i, i - 6), mask=i < 18)
        b = tl.arange(0, 8)
        token = tl.load(Ids + (k + b) * 8, mask=b < 5, other=0)
        tl.store(Proposal + b, token, mask=b < 5)
    else:
        src = row + k
        if (RULE == 3) | (RULE == 6):
            src = tl.where(missed, 11, src)
        if RULE == 4:
            src = tl.where(missed & (row < 2),11,src)
        if RULE == 5:
            src = tl.where(row>=5,11,src)
        if RULE == 8:
            src = tl.where((n==1)&missed,11,src)
        j = tl.arange(0, 8)
        ix = tl.load(Ids + src * 8 + j, mask=src < 11, other=MASK_ID)
        z = tl.load(Values + src * 8 + j, mask=src < 11, other=0.0).to(tl.float32)
        e = tl.exp(z - tl.max(z, 0))
        p = e / tl.sum(e, 0)
        tl.store(Carry + row * 8 + j, ix)
        tl.store(Prob + row * 8 + j, tl.where(src < 11, p, tl.where(j == 0, 1.0, 0.0)))
    c = tl.arange(0, 64)
    blocked = tl.where(row == 0, (c >= prefix) & (c != prefix + 1), (c >= prefix + 13) | (c == prefix + 1))
    tl.store(Mask + row * 64 + c, blocked)


def select(values, idx, count, pending, prev, prompt, mask_id, rule=0):
    assert values.shape == idx.shape == (11, 8) and values.is_contiguous() and idx.is_contiguous()
    assert count.numel() == pending.numel() == 1
    pos = idx.new_empty(18, dtype=torch.long)
    mask = idx.new_empty((1, 1, 12, 64), dtype=torch.bool)
    proposal = idx.new_empty((1, 5), dtype=torch.long)
    event = idx.new_empty(3, dtype=torch.int32)
    carry = idx.new_empty((11, 8), dtype=torch.long)
    prob = values.new_empty((11, 8), dtype=torch.float32)
    _select[(12,)](
        values, idx, count, pending, prev, pos, mask, proposal, event, carry, prob, prompt, mask_id, rule
    )
    return proposal, event, pos, mask, (carry, prob)



from .project7 import ProjectWorker
from .wide_io import top8
RULES=("near","far","keep2","reset","clear2","short","far_reset","adj2","reject_reset")
class SelectWorker(ProjectWorker):
    def finish_device(self, count, pending):
        if self.cache or self.staged or self.finished_layers != len(self.net.layers):
            raise RuntimeError("unexpected private state or missing layers")
        prompt = self.layout.verify if self.layout.prompt else 0
        prev = count if prompt else self.nextpos
        values, ids = top8(self.scores, self.mask_id)
        proposal, event, self.nextpos, self.dmask, self.distribution = select(
            values, ids, count, pending, prev, prompt, self.mask_id, 0 if prompt else RULES.index(self.mode)
        )
        self.draft_hidden = None
        self.scores = None
        return proposal, event
