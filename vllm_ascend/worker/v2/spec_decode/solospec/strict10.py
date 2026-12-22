"""Probe against single-row projections including the LM head."""

import torch
from torch.nn.functional import pad as pad_rows
from .ten10 import TenWorker
from .wide_state import WideWorker


class SerialWorker(TenWorker):
    lm_route = None
    batch_queries = False

    def install_query_probe(self, impl):
        from vllm_ascend.attention.attention_v1 import AscendAttentionState
        from copy import copy
        from unittest.mock import patch

        old = impl.forward_fused_infer_attention

        def attn(query, key, value, attn_metadata, output, kv_cache=None):
            m = attn_metadata
            if self.batch_queries and not self.layout.prompt and m.num_actual_tokens == 11:
                # Cache writes remain native. Each of 11 one-query views ends at its own token.
                s = m.seq_lens_list[0]
                assert isinstance(s, int) and s >= 11
                if not hasattr(self, "query_views"):
                    self.query_views = {}
                if id(m) not in self.query_views:
                    q = copy(m)
                    q.attn_state = AscendAttentionState.DecodeOnly
                    q.actual_seq_lengths_q = list(range(1, 12))
                    q.seq_lens_list = list(range(s - 10, s + 1))
                    q.block_tables = m.block_tables[:1].expand(11, -1).contiguous()
                    q.max_query_len = 1
                    q.num_decodes = 11
                    self.query_views[id(m)] = q
                m = self.query_views[id(m)]
            return old(query, key, value, m, output, kv_cache)

        self.stack.enter_context(patch.object(impl, "forward_fused_infer_attention", attn))

    def begin(self, *a, **kw):
        self.query_views = {}
        return super().begin(*a, **kw)

    def __enter__(self):
        WideWorker.__enter__(self)
        self.tiles = {}
        self.checks = {}
        self.calibrate = True
        self.plan = {}
        for i, blk in enumerate(self.net.layers):
            layers = {"up": blk.mlp.gate_up_proj, "down": blk.mlp.down_proj}
            if hasattr(blk, "linear_attn"):
                a = blk.linear_attn
                layers.update(gin=a.in_proj_qkvz, ba=a.in_proj_ba, gout=a.out_proj)
            else:
                a = blk.self_attn
                if hasattr(a.attn.impl, "forward_fused_infer_attention"):
                    self.install_query_probe(a.attn.impl)
                layers.update(qkv=a.qkv_proj, o=a.o_proj)
            for key, mod in layers.items():

                def forward(x, fn=mod.forward, name=key, layer=i, module=mod):
                    if self.layout.prompt:
                        return fn(x)
                    assert len(x) == 33
                    route = self.plan.get(name, 0)
                    if name in ("up", "down") and self.mode == "split":
                        route = 0
                    if self.calibrate and (layer, name) not in self.checks:
                        ref = torch.cat([fn(v)[0] for v in x[:11].split(1)])
                        test = {
                            6: (torch.cat([fn(v)[0] for v in x[:11].split(6)]) != ref).sum(),
                            11: (fn(x[:11])[0] != ref).sum(),
                        }
                        for pad in (33, 48, 64):
                            arg = x if pad == 33 else torch.nn.functional.pad(x, (0, 0, 0, pad - 33))
                            test[pad] = (fn(arg)[0][:11] != ref).sum()
                        self.checks[layer, name] = test
                    if route in (1, 6):
                        y, b = fn(x[:route])
                        return torch.cat(
                            [y] + [fn(v)[0] for v in x[route:11].split(route)] + [fn(x[11:])[0]]
                        ), b
                    if route == 0:
                        y, b = fn(x[:11])
                        return torch.cat((y, fn(x[11:])[0])), b
                    if route == 33:
                        return fn(x)
                    size = (route, x.shape[1])
                    if size not in self.tiles:
                        self.tiles[size] = x.new_zeros(size)
                    t = self.tiles[size]
                    t[:33].copy_(x)
                    y, b = fn(t)
                    return y[:33], b

                self.replace_forward(mod, forward)
        return self

    def joint_logits(self, x, *args, **kw):
        if self.draft_hidden is None:
            return self.compute(x, *args, **kw)
        assert self.scores is None
        full = torch.cat((x, self.draft_hidden))

        def fn(z):
            return self.compute(z, *args, **kw)

        count = len(x)
        if self.lm_route is None and not self.layout.prompt:
            ref = torch.cat([fn(t) for t in x.split(1)])
            vals = {}
            for n in (32, 33, 48, 64, 11):
                z = fn(pad_rows(full, (0, 0, 0, n - len(full))) if n >= 32 else x)[:count]
                vals[n] = int((ref != z).sum())
            self.lm_route = next((n for n, v in vals.items() if v == 0), 1)
            print("LM_SERIAL", vals, self.lm_route)
        if self.layout.prompt or self.lm_route <= 11:
            self.scores = fn(self.draft_hidden)
            return (
                fn(x) if self.layout.prompt or self.lm_route == 11 else torch.cat([fn(t) for t in x.split(1)])
            )
        logits = fn(
            pad_rows(full, (0, 0, 0, self.lm_route - len(full))) if self.lm_route != len(full) else full
        )
        self.scores = logits[count : len(full)]
        return logits[:count]

    def choose(self):

        self.calibrate = False
        for key in sorted(set(k for _, k in self.checks)):
            vals = {
                pad: sum(torch.stack([v[pad] for (_, k), v in self.checks.items() if k == key]).cpu().tolist())
                for pad in (33, 48, 64, 11, 6)
            }
            self.plan[key] = next((p for p, d in vals.items() if d == 0 and p > 11), 0)
            if not self.plan[key] and vals[11]:
                self.plan[key] = 6 if not vals[6] else 1
            print("PROBE", key, vals, self.plan[key])
        assert len(self.checks) == 64 * 4 + 48
