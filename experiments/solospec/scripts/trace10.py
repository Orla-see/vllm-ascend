"""Out of benchmark, compare target block outputs to AR on the exact same accepted rows."""

import torch
from pathlib import Path
from contextlib import ExitStack
from unittest.mock import patch
from functools import partial
import json


def trace(model, run, times, label, serial=False):
    layers = getattr(model, "language_model", model).model.layers
    blocks = {}
    scores = {}

    def stage(i, mod, inp, y):
        t = len(times)
        if not t or (serial and t not in (1, 135)):
            return
        out = y[0] if isinstance(y, tuple) else y
        blocks[t, i] = out[:11].detach().clone()

    prev = model.compute_logits

    def lm(x, *a, **kw):
        y = prev(x, *a, **kw)
        if len(times):
            scores[len(times)] = torch.topk(y[:11].float(), 4, dim=-1)
        return y

    with ExitStack() as stack:
        for i, b in enumerate(layers):
            stack.callback(b.register_forward_hook(partial(stage, i)).remove)
        stack.enter_context(patch.object(model, "compute_logits", lm))
        row = run()
    data = {}
    cursor = 1
    for t, n in enumerate(row.get("counts", [1] * 143), 1):
        for pos in (1, 135):
            if cursor <= pos < cursor + n:
                idx = pos - cursor
                data[pos] = dict(
                    layers=torch.stack([blocks[t, i][idx] for i in range(len(layers))]).cpu(),
                    top=[q[idx].cpu().tolist() for q in scores[t]],
                    step=t,
                    row=idx,
                )
        cursor += n
    ref = Path("runtime/p10s_serial.pt")
    if serial:
        torch.save(data, ref)
    gold = data if serial else torch.load(ref, map_location="cpu", weights_only=True)
    info = {}
    for pos, d in data.items():
        v = d.pop("layers").float()
        diff = (v - gold[pos]["layers"].float()).abs() if not serial else torch.zeros_like(v)
        info[pos] = dict(**d, count=(diff != 0).sum(-1).tolist(), mx=diff.amax(-1).tolist())
        print("TRACE", pos, d, info[pos]["count"][:8])
    Path("results", label + "_trace.json").write_text(json.dumps(info))

    return sum(sum(v["count"]) for v in info.values())
