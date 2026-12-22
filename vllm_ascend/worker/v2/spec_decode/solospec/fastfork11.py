"""Single root-state gather and graph replay of conditional sibling commits."""

from contextlib import ExitStack
from unittest.mock import patch
import torch
from vllm.triton_utils import triton, tl
from vllm.forward_context import get_forward_context
from vllm_ascend.attention.gdn import _get_packed_conv_weights, fla_fused_gdn_prepare
from fla_npu.ops.ascendc import causal_conv1d_update, recurrent_gated_delta_rule
from .tree11 import TreeWorker
from .fast_state import FastWorker, scratch_meta
from .graph_state import inputs
from .fork11 import gdn_commit


@triton.jit
def root_copy(C, H, CI, SI, Hist, Side, CS: tl.constexpr, HS: tl.constexpr):
    pid = tl.program_id(0)
    if pid < 192:
        p = tl.load(SI).to(tl.int64)
        s = pid * 4096 + tl.arange(0, 4096)
        tl.store(Side + s, tl.load(H + p * HS + s))
    else:
        t = tl.load(CI).to(tl.int64)
        c = (pid - 192) * 1024 + tl.arange(0, 1024)
        tl.store(Hist + c, tl.load(C + t * CS + c))


class FastFork(TreeWorker):
    def core(self, i, a, x):
        if self.layout.prompt:
            return FastWorker.gdn(self, i, a, x)
        m = get_forward_context().attn_metadata[a.prefix]
        qkvz = a.in_proj_qkvz(x)[0]
        ba = a.in_proj_ba(x)[0]
        conv, ssm = self.seed(a, m)
        draft = self.draft(i, a, qkvz[11:], ba[11:], conv, ssm)
        mixed, z, b, g, core = fla_fused_gdn_prepare(qkvz[:11], ba[:11], 10240, 48, 128)
        torch.ops.vllm.qwen_gdn_attention_core_norm_with_output(mixed, b, g, z, core, a.prefix, False)
        # Re-evaluate the sibling on the post-root checkpoint, never consume the A9 state.
        c, h = a.kv_cache
        si, ci, *_ = inputs(m)
        if i not in self.side:
            self.side[i] = torch.empty_like(h[:1])
        buf = self.side[i]
        hist = torch.empty_like(c[:1])
        root_copy[(222,)](c, h, ci, si, hist, buf, c.stride(0), h.stride(0))
        lengths, slots, accepted = scratch_meta(1, x.device)
        other = qkvz[10:11, :10240].contiguous()
        vals = causal_conv1d_update(
            other,
            hist,
            _get_packed_conv_weights(a),
            bias=None,
            activation="silu",
            conv_state_indices=slots,
            num_accepted_tokens=accepted,
            query_start_loc=lengths,
            max_query_len=1,
            null_block_id=None,
            out=torch.empty_like(other),
        )
        q, k, v = vals.split((2048, 2048, 6144), dim=-1)
        beta, gate = a.split_ba(ba[10:11])
        y = recurrent_gated_delta_rule(
            *(u.view(1, -1, 128).contiguous() for u in (q, k, v)),
            buf,
            g=gate.contiguous(),
            beta=beta.contiguous(),
            scale=128**-0.5,
            actual_seq_lengths=lengths,
            ssm_state_indices=slots,
            num_accepted_tokens=accepted,
            **self.fusion[i],
        )
        a.norm.forward_oot(y, z[10:11], out=core[10:11])
        if self.audit:
            self.probes.append(("gdn", (core[1] != core[10]).sum()))
            self.probes.append(("state", (buf != h.index_select(0, si[0, 1:2].long())).sum()))
            his = c.index_select(0, ci.reshape(-1)[:1].long())
            self.probes.append(("conv", (his[:, 3] != his[:, 12]).sum()))
        normed = torch.cat((core.view(11, -1), draft))
        y = a.out_proj(normed)[0]
        self.finished_layers += 1
        return self.adapter.project(i, "out_proj", normed, y, 11)

    def commit_sibling(self):
        if not self.enable_graph:
            return super().commit_sibling()
        assert len(self.nodes) == 48 and len(self.kvs) == 16
        # MRV2 supplies the same physical slot map across layers in one cache group.
        groups = {}
        by_layer = []
        for k, v, slots in self.kvs:
            token = slots.data_ptr()
            if token not in groups:
                groups[token] = (len(groups), slots)
            by_layer.append(groups[token][0])
        if self.commit_graph is None:
            self.groups = by_layer
            self.slot_bufs = [x.clone() for _, x in groups.values()]
            self.layout_ptrs = [(k.data_ptr(), v.data_ptr()) for k, v, _ in self.kvs]
            self.commit_graph = torch.npu.NPUGraph()
            with ExitStack() as stack:
                stack.enter_context(patch("gc.collect", lambda: None))
                stack.enter_context(patch("torch.npu.empty_cache", lambda: None))
                with torch.npu.graph(self.commit_graph):
                    for i, block in enumerate(self.net.layers):
                        if not hasattr(block, "linear_attn"):
                            continue
                        c, h = block.linear_attn.kv_cache
                        si, ci, *_ = inputs(self.graphs[i][2])
                        gdn_commit[(202,)](c, h, ci, si, self.side[i], self.take, c.stride(0), h.stride(0))
                    for j, (k, v, _) in zip(self.groups, self.kvs):
                        self.exchange(k, v, self.slot_bufs[j], False)
            print("COMMIT_CAPTURE", len(self.groups), len(self.slot_bufs))
        else:
            assert self.groups == by_layer and self.layout_ptrs == [
                (k.data_ptr(), v.data_ptr()) for k, v, _ in self.kvs
            ]
            for j, x in groups.values():
                self.slot_bufs[j].copy_(x)
        self.commit_graph.replay()
