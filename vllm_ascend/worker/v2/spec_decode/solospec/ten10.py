"""K=10: 11 verification rows and 22 private draft rows."""

import torch
import torch_npu
from vllm.forward_context import get_forward_context
from fla_npu.ops.ascendc import recurrent_gated_delta_rule
from .native_packed import NativeLayout, POLICIES, convolve
from .fast_state import scratch_meta
from .wide_state import WideWorker
from .wide_io import top8
from .io10 import select, pack, embed
from .scan10 import front_scan
from .fast_state import FastWorker
from .graph_state import freeze, inputs
from contextlib import ExitStack
from unittest.mock import patch


class TenWorker(WideWorker):
    mode = "full"
    width = 2048
    rule = 8
    hook = None

    def __enter__(self):
        super().__enter__()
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
                        ref = fn(x[:11])[0]
                        test = {}
                        for pad in (33, 48, 64):
                            arg = x if pad == 33 else torch.nn.functional.pad(x, (0, 0, 0, pad - 33))
                            test[pad] = (fn(arg)[0][:11] != ref).sum()
                        self.checks[layer, name] = test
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
        out = super().joint_logits(x, *args, **kw)
        if (
            self.calibrate
            and self.draft_hidden is not None
            and not self.layout.prompt
            and not hasattr(self, "lmcheck")
        ):
            ref = self.compute(x, *args, **kw)
            self.lmcheck = ((ref != out).sum(), (ref.argmax(-1) != out.argmax(-1)).sum())
        return out

    def choose(self):
        print("LM_CHECK", [int(t) for t in self.lmcheck])
        self.calibrate = False
        for key in sorted(set(k for _, k in self.checks)):
            vals = {
                pad: sum(torch.stack([v[pad] for (_, k), v in self.checks.items() if k == key]).cpu().tolist())
                for pad in (33, 48, 64)
            }
            self.plan[key] = next((p for p, d in vals.items() if d == 0), 0)
            print("PROBE", key, vals, self.plan[key])
        assert len(self.checks) == 64 * 4 + 48

    def begin(self, ids, prompt, embeddings=None):
        if self.policy != POLICIES["no_v_on"] or self.draft_hidden is not None or self.staged:
            raise RuntimeError("invalid draft policy or stale rows")
        self.copied = {}
        self.pages = {}
        self.indices = {}
        self.finished_layers = 0
        self.calls += 1
        v = len(embeddings) if embeddings is not None else len(ids)
        self.layout = NativeLayout(v, self.policy, prompt, draft=22)
        if prompt:
            if self.prefix != 0 or not 1 <= v <= 1800:
                raise ValueError("short unsplit prompt only")
            base = self.net.embed_tokens(ids) if embeddings is None else embeddings
            masks = torch.full((21,), self.mask_id, device=self.device, dtype=torch.long)
            x = torch.cat((base, base[-1:], self.net.embed_tokens(masks)))
            self.blocked = ~self.layout.visible(0, self.device)
            return x, self.layout.positions(0, self.device)
        if v != 11:
            raise ValueError("expected P plus ten candidates")
        idx, prob = self.distribution
        if embeddings is None:
            return embed(self.net.embed_tokens.weight, ids, idx, prob), self.nextpos
        soft = self.net.embed_tokens(idx.flatten()).view(21, 8, -1)
        draft = (soft * prob.to(soft.dtype)[:, :, None]).sum(1)
        return torch.cat((embeddings, embeddings[:1], draft)), self.nextpos

    def draft(self, i, a, qkvz, ba, conv, initial):
        if not self.layout.prompt:
            y = front_scan(*conv, qkvz, self.weights[i], ba, *initial, a.A_log, self.fusion[i]["dt_bias"])
            return a.norm(y.view(-1, 128), qkvz[:, 10240:].reshape(-1, 128)).reshape(22, -1)
        qkv, z = qkvz.split((10240, 6144), dim=-1)
        mixed = convolve(torch.cat((conv, qkv)), a.conv1d.weight[:, 0, :].T)
        q, k, v = mixed.split((a.key_dim, a.key_dim, a.value_dim), dim=-1)
        b, g = a.split_ba(ba)
        # Private GDN replay. Keep final 22 rows in the last chunk.
        step = 16
        total = len(qkvz)
        first = (total - 22) % step
        start = 0
        while start < total:
            size = total - start if total - start <= 37 else (first if start == 0 and first else step)
            sl = slice(start, start + size)
            lengths, slots, accepted = scratch_meta(size, qkv.device)
            buf = initial.new_empty((size, *initial.shape))
            buf[0].copy_(initial)
            y = recurrent_gated_delta_rule(
                *(t[sl].reshape(size, -1, 128).contiguous() for t in (q, k, v)),
                buf,
                g=g[sl].contiguous(),
                beta=b[sl].contiguous(),
                scale=128**-0.5,
                actual_seq_lengths=lengths,
                ssm_state_indices=slots,
                num_accepted_tokens=accepted,
                **self.fusion[i],
            )
            initial = buf[-1]
            start += size
        return a.norm(y[-22:].reshape(-1, 128), z[-22:].reshape(-1, 128)).reshape(22, -1)

    def attention(self, i, a, q, k, v):
        if self.width == 64:
            return super().attention(i, a, q, k, v)
        att = a.attn
        m = get_forward_context().attn_metadata[att.layer_name]
        s = self.layout.verify
        assert m.num_actual_tokens == s and not att.impl.use_bnsd_kv_cache
        out = self.native[i](q[:s], k[:s], v[:s])
        if self.layout.prompt:
            key = k.reshape(1, len(k), -1).contiguous()
            value = v.reshape(1, len(v), -1).contiguous()
            mask = self.blocked[None, None, s:].contiguous()
        else:
            key, value = pack(k, v, *att.kv_cache, m.block_tables, self.nextpos)
            mask = self.dmask
        d, _ = torch_npu.npu_fused_infer_attention_score(
            query=q[s:].reshape(1, 22, -1).contiguous(),
            key=key,
            value=value,
            num_heads=a.num_heads,
            num_key_value_heads=a.num_kv_heads,
            input_layout="BSH",
            atten_mask=mask,
            scale=a.head_dim**-0.5,
            sparse_mode=0,
            pre_tokens=2147483647,
            next_tokens=2147483647,
        )
        self.finished_layers += 1
        return torch.cat((out, d.reshape(22, -1)))

    def finish_device(self, count, pending):
        if self.cache or self.staged or self.finished_layers != len(self.net.layers):
            raise RuntimeError("private state or missing layers")
        prompt = self.layout.verify if self.layout.prompt else 0
        prev = count if prompt else self.nextpos
        values, ids = top8(self.scores, self.mask_id)
        raw, event, self.nextpos, self.dmask, self.distribution = select(
            values, ids, count, pending, prev, prompt, self.mask_id, 0 if prompt else self.rule, self.width
        )
        if self.hook is not None:
            raw, event = self.hook(self, raw, event, values, ids, pending, prompt)
        self.draft_hidden = None
        self.scores = None
        return raw, event

    def gdn(self, i, a, hidden_states):
        if self.layout.prompt or not self.enable_graph:
            return FastWorker.gdn(self, i, a, hidden_states)
        if self.layout.verify != 11 or getattr(a, "use_gdn_recoverssm", False):
            raise RuntimeError("graph requires fixed K=10, standard GDN")
        d = get_forward_context().attn_metadata
        m = d[a.prefix]
        assert m.num_spec_decodes == 1 and not m.num_prefills and not m.num_decodes and m.checkpoint is None
        if i not in self.graphs:
            shared = self.copied.setdefault(id(m), None)
            if shared is None:
                shared = freeze(m)
                self.copied[id(m)] = shared
            x = hidden_states.clone()
            graph = torch.npu.NPUGraph()
            d[a.prefix] = shared
            try:
                with ExitStack() as stack:
                    stack.enter_context(patch("gc.collect", lambda: None))
                    stack.enter_context(patch("torch.npu.empty_cache", lambda: None))
                    with torch.npu.graph(graph, pool=self.pool):
                        result = FastWorker.gdn(self, i, a, x)
            finally:
                d[a.prefix] = m
            self.graphs[i] = (graph, x, shared, result, tuple(t.data_ptr() for t in a.kv_cache))
            graph.replay()
            return result
        graph, x, shared, result, cache = self.graphs[i]
        assert cache == tuple(t.data_ptr() for t in a.kv_cache)
        if id(shared) not in self.copied:
            for dst, src in zip(inputs(shared), inputs(m)):
                assert dst.shape == src.shape and dst.dtype == src.dtype
                dst.copy_(src)
            self.copied[id(shared)] = id(m)
        if self.copied[id(shared)] != id(m):
            raise RuntimeError("metadata sharing changed")
        x.copy_(hidden_states)
        graph.replay()
        self.finished_layers += 1
        return result
