"""TP1, eager Qwen3.8 reference on a vLLM-Ascend worker. No scheduler KV mutations."""

from contextlib import ExitStack
from functools import partial

import torch
import torch.nn.functional as F

from .schedule import Layout


def reference_scan(q, k, v, g, beta, initial):
    """FP32 GDN recurrence with a checkpoint at every verifier position."""
    state = initial.float()
    out, history = [], []
    repeat = v.shape[1] // k.shape[1]
    q, k = [z.float().repeat_interleave(repeat, dim=1) for z in (q, k)]
    for t in range(len(q)):
        state = state * g[t].float().exp()[:, None, None]
        key = k[t].unsqueeze(-1)
        err = v[t].float() - (state @ key).squeeze(-1)
        state = state + (beta[t].float()[:, None] * err).unsqueeze(-1) * key.transpose(-1, -2)
        out.append((state @ q[t].unsqueeze(-1)).squeeze(-1) * q.shape[-1] ** -0.5)
        history.append(state)
    return torch.stack(out).to(v.dtype), torch.stack(history)


def scan(q, k, v, g, beta, initial):
    from fla_npu.ops.ascendc import recurrent_gated_delta_rule

    # Explicit, private state rows, indexed from the prefix copy in slot zero.
    n = len(q)
    buf = initial.new_empty((n, *initial.shape))
    buf[0].copy_(initial)
    slots = torch.arange(n, dtype=torch.int32, device=v.device)
    out = recurrent_gated_delta_rule(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        buf,
        g=g.contiguous(),
        beta=beta.contiguous(),
        scale=k.shape[-1] ** -0.5,
        actual_seq_lengths=torch.tensor([0, n], dtype=torch.int32, device=v.device),
        ssm_state_indices=slots,
        num_accepted_tokens=torch.ones(1, dtype=torch.int32, device=v.device),
    )
    return out, buf


class PackedWorker:
    """Use only in a single, synchronous apply_model callback. Never serve concurrent requests."""

    mask_id = 248063

    def __init__(self, model, adapter=None, scan_fn=scan):
        self.model = getattr(model, "language_model", model)
        self.net = self.model.model
        self.device = self.net.embed_tokens.weight.device
        self.adapter = adapter
        self.scan_fn = scan_fn
        self.reset()

    def reset(self):
        self.cache = {}
        self.staged = {}
        self.prefix = self.calls = 0
        self.prefilling = False

    def replace_forward(self, module, func):
        if "forward" in vars(module):
            self.stack.callback(setattr, module, "forward", module.forward)
        else:
            self.stack.callback(delattr, module, "forward")
        module.forward = func

    def __enter__(self):
        self.stack = ExitStack()
        try:
            for i, block in enumerate(self.net.layers):
                if hasattr(block, "linear_attn"):
                    a = block.linear_attn
                    if a.tp_size != 1 or a.gqa_interleaved_layout:
                        raise ValueError("Only Qwen3.8 TP1 separate head layout is implemented")
                    self.replace_forward(a, partial(self.gdn, i, a))
                else:
                    a = block.self_attn
                    self.replace_forward(a.attn, partial(self.attention, i, a))
                    self.stack.callback(a.qkv_proj.register_forward_hook(partial(self.lora, i, "qkv", a)).remove)
                    self.stack.callback(a.o_proj.register_forward_hook(partial(self.lora, i, "o_proj", a)).remove)
            return self
        except BaseException:
            self.stack.close()
            raise

    def __exit__(self, *_):
        self.stack.close()

    def lora(self, i, name, a, mod, args, result):
        if self.adapter is not None and self.layout.draft:
            y = result[0] if isinstance(result, tuple) else result
            if name == "qkv":
                self.adapter.qkv(i, a, args[0], y, self.layout.lora_start)
            else:
                self.adapter.project(i, name, args[0], y, self.layout.lora_start)

    def attention(self, i, a, q, k, v):
        n = self.layout.length
        q = q.reshape(n, a.num_heads, a.head_dim).transpose(0, 1)
        k, v = [x.reshape(n, a.num_kv_heads, a.head_dim) for x in (k, v)]
        if i in self.cache:
            k, v = [torch.cat((prev, x)) for prev, x in zip(self.cache[i], (k, v))]
        if self.layout.verify:
            self.staged[i] = ("kv", k, v)
        k, v = [x.transpose(0, 1).repeat_interleave(a.num_heads // a.num_kv_heads, dim=0) for x in (k, v)]
        logits = (q @ k.transpose(-1, -2)).float() * a.head_dim**-0.5
        probs = logits.masked_fill(self.blocked, -torch.inf).softmax(-1).to(v.dtype)
        return (probs @ v).transpose(0, 1).reshape(n, -1)

    def gdn(self, i, a, hidden_states):
        x = hidden_states
        qkvz = a.in_proj_qkvz(x)[0]
        ba = a.in_proj_ba(x)[0]
        b, gate = a.split_ba(ba)
        qkv, z = qkvz.split([2 * a.key_dim + a.value_dim, a.value_dim], dim=-1)
        g = -a.A_log.float().exp() * F.softplus(gate.float() + a.dt_bias.float())
        beta = b.float().sigmoid().to(x.dtype)
        filt = a.conv1d.weight[:, 0, :].T
        span = len(filt) - 1
        if i in self.cache:
            conv, initial = self.cache[i]
        else:
            conv = x.new_zeros((span, qkv.shape[1]))
            initial = x.new_zeros((a.num_v_heads, a.head_v_dim, a.head_k_dim), dtype=torch.float32)
        outputs = []
        for begin, end in ((0, self.layout.verify), (self.layout.verify, len(x))):
            if end == begin:
                continue
            lane = torch.cat((conv, qkv[begin:end]))
            rows = end - begin
            mixed = sum(lane[j : j + rows].float() * filt[j].float() for j in range(span + 1))
            q, k, v = F.silu(mixed).to(x.dtype).split([a.key_dim, a.key_dim, a.value_dim], dim=-1)
            q, k = [F.normalize(t.reshape(rows, -1, a.head_k_dim).float(), dim=-1).to(x.dtype) for t in (q, k)]
            v = v.reshape(rows, -1, a.head_v_dim)
            out, history = self.scan_fn(q, k, v, g[begin:end], beta[begin:end], initial)
            if self.layout.verify and begin == 0:
                if self.prefilling:
                    self.staged[i] = ("prefix", lane[-span:].clone(), history[-1].clone())
                else:
                    self.staged[i] = ("gdn", lane, history)
            outputs.append(out)
        core = torch.cat(outputs, 0)
        normed = a.norm(core.reshape(-1, a.head_v_dim), z.reshape(-1, a.head_v_dim)).reshape(len(x), -1)
        y = a.out_proj(normed)[0]
        if self.adapter is not None and self.layout.draft:
            y = self.adapter.project(i, "out_proj", normed, y, self.layout.lora_start)
        return y

    def forward(self, ids, layout, state=None):
        if self.staged:
            raise RuntimeError("Uncommitted verifier")
        self.layout = layout
        tokens = list(ids[: layout.verify])
        if layout.draft:
            tokens += [ids[0]] + [self.mask_id] * (layout.draft - 1)
        if len(tokens) != layout.length:
            raise ValueError("layout mismatch")
        x = self.net.embed_tokens(torch.tensor(tokens, device=self.device, dtype=torch.long))
        if state is not None:
            indices, weights = state
            soft = self.net.embed_tokens(indices.flatten()).reshape(*indices.shape, -1)
            start = layout.verify + 1
            x[start : start + len(indices)] = (soft * weights.to(x.dtype).unsqueeze(-1)).sum(1)
        self.blocked = ~layout.visible(self.prefix, self.device)
        pos = layout.positions(self.prefix, self.device)
        self.calls += 1
        h = self.model(input_ids=None, positions=pos, inputs_embeds=x)
        return self.model.compute_logits(h)

    def commit(self, count):
        if not 1 <= count <= self.layout.verify or len(self.staged) != len(self.net.layers):
            raise RuntimeError("Incomplete commit")
        new_cache = {}
        for i, (kind, a, b) in self.staged.items():
            if kind == "prefix":
                if count != self.layout.verify:
                    raise ValueError("Cannot roll back a prefill")
                new_cache[i] = a, b
            elif kind == "kv":
                new_cache[i] = a[: self.prefix + count].clone(), b[: self.prefix + count].clone()
            else:
                span = len(a) - self.layout.verify
                new_cache[i] = a[count : count + span].clone(), b[count - 1].clone()
        self.cache = new_cache
        self.prefix += count
        self.staged.clear()

    def prefill(self, ids):
        self.reset()
        self.prefilling = True
        try:
            for begin in range(0, len(ids), 16):
                chunk = ids[begin : begin + 16]
                logits = self.forward(chunk, Layout(len(chunk)))
                self.commit(len(chunk))
        finally:
            self.prefilling = False
        return int(logits[-1].argmax())
