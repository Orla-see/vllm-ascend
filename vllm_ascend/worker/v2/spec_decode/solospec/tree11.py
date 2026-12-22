"""OnePass TP1 9+1 tree. Keep both children speculative until the target picks one."""

from contextlib import ExitStack
from copy import copy
from unittest.mock import patch
import torch
from fla_npu.ops.ascendc import causal_conv1d_update, recurrent_gated_delta_rule
from vllm.forward_context import get_forward_context
from vllm_ascend.attention.gdn import _get_packed_conv_weights, fla_fused_gdn_prepare
from .aligned10 import AlignedWorker
from .graph_state import inputs, freeze
from .fast_state import scratch_meta, FastWorker
from .fork11 import kv_fork, gdn_commit


class TreeWorker(AlignedWorker):
    duplicate = False
    audit = False
    reverse = False

    def __enter__(self):
        super().__enter__()
        self.side = {}
        self.probes = []
        self.take = torch.zeros(1, dtype=torch.int32, device=self.device)
        self.main_slots = {}
        self.hits = []
        self.commit_graph = None
        return self

    def begin(self, ids, prompt, embeddings=None):
        self.kvs = []
        self.nodes = []
        if prompt:
            self.hits = []
        return super().begin(ids, prompt, embeddings)

    def exchange(self, k, v, slots, swap):
        kv_fork[(1,)](k, v, slots, self.take, k.stride(0), v.stride(0), swap)

    def install_query_probe(self, impl):
        old = impl.forward_fused_infer_attention

        def attn(query, key, value, attn_metadata, output, kv_cache=None):
            m = attn_metadata
            if self.layout.prompt:
                return old(query, key, value, m, output, kv_cache)
            assert m.num_actual_tokens == 11 and m.slot_mapping.numel() == 11

            def segment(lo, end, seq, buf):
                view = copy(m)
                view.num_actual_tokens = view.num_decode_tokens = view.max_query_len = end - lo
                view.actual_seq_lengths_q = [end - lo]
                view.seq_lens_list = [seq]
                old(
                    query[lo:end],
                    key[lo:end] if key is not None else None,
                    value[lo:end] if value is not None else None,
                    view,
                    buf,
                    kv_cache,
                )

            s = m.seq_lens_list[0]
            segment(0, 6, s - 5, output[:6])
            segment(4, 10, s - 1, output[4:10])
            # Last query in a six-query read sees prefix+P+B. Earlier outputs are discarded.
            k, v = kv_cache
            assert k.shape[1:] == v.shape[1:] == (128, 4, 256)
            slots = m.slot_mapping
            self.kvs.append((k, v, slots))
            temp = torch.empty_like(output[:6])
            self.exchange(k, v, slots, True)
            try:
                segment(5, 11, s - 9, temp)
                output[10].copy_(temp[-1])
            finally:
                self.exchange(k, v, slots, True)
            if self.audit:
                self.probes.append(("attention", (output[1] != output[10]).sum()))
            return output

        self.stack.enter_context(patch.object(impl, "forward_fused_infer_attention", attn))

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
        buf.copy_(h.index_select(0, si[0, :1].long()))
        hist = c.index_select(0, ci.reshape(-1)[:1].long())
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

    def joint_logits(self, x, *a, **kw):
        logits = super().joint_logits(x, *a, **kw)
        if not self.layout.prompt:
            self.branch_next = logits[10].argmax().reshape(1)
            if self.audit:
                self.probes.append(("logits", (logits[1] != logits[10]).sum()))
        return logits

    def commit_sibling(self):
        assert len(self.nodes) == 48 and len(self.kvs) == 16, (len(self.nodes), len(self.kvs))
        for c, h, ci, si, buf in self.nodes:
            gdn_commit[(202,)](c, h, ci, si, buf, self.take, c.stride(0), h.stride(0))
        for k, v, slots in self.kvs:
            self.exchange(k, v, slots, False)

    def sample_wrapper(self, original):
        def sample(hidden_states, input_batch, grammar_output):
            result = original(hidden_states, input_batch, grammar_output)
            if self.layout.prompt:
                return result
            out, n, rejected = result
            tokens = out.sampled_token_ids
            assert tokens.shape == (1, 11) and n.numel() == 1 and rejected.numel() == 1, (
                tokens.shape,
                n,
                rejected,
            )
            # Match root to B only after A failed. The next verifier token comes from B's own logits.
            hit = (n.reshape(1) == 1) & (tokens[0, :1] == self.alt)
            self.take.copy_(hit)
            self.hits.append(
                torch.cat(
                    (
                        hit.int(),
                        n.reshape(1).int(),
                        self.first.int(),
                        self.alt.int(),
                        self.branch_next.int(),
                        self.tenth.int(),
                    )
                )
            )
            tokens[0, 1:2].copy_(torch.where(hit, self.branch_next.to(tokens.dtype), tokens[0, 1:2]))
            # If A1..A9 were accepted, row 10 is not a tenth child, even if its ID happens to match.
            tokens[0, 10:11].fill_(-1)
            n.copy_(torch.where(hit.view_as(n), 2, n.clamp_max(10)))
            rejected.copy_((11 - n).view_as(rejected))
            self.commit_sibling()
            return result

        return sample

    def finish_device(self, count, pending):
        def fork(w, raw, event, values, ids, pending, prompt):
            second = ids.index_select(0, event[1:2].long())[0, 1:2].long()
            proposal = raw.clone()
            if self.reverse:
                proposal[0, 0] = second[0]
            proposal[0, 9] = raw[0, 0] if self.duplicate or self.reverse else second[0]
            self.tenth = raw[0, 9:10].clone()
            self.first = proposal[0, :1].clone()
            self.alt = proposal[0, 9:10].clone()
            self.nextpos[10].copy_(self.nextpos[1])
            return proposal, event

        self.hook = fork
        return super().finish_device(count, pending)

    def gdn(self, i, a, hidden_states):
        if not self.layout.prompt:
            m = get_forward_context().attn_metadata[a.prefix]
            si, ci, *_ = inputs(m)
            if i not in self.side:
                self.side[i] = torch.empty_like(a.kv_cache[1][:1])
            self.nodes.append((*a.kv_cache, ci, si, self.side[i]))
        return self.graph_gdn(i, a, hidden_states)

    def graph_gdn(self, i, a, hidden_states):
        if self.layout.prompt or not self.enable_graph:
            return self.core(i, a, hidden_states)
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
                        result = self.core(i, a, x)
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
