"""Single-stream eager packed execution. The engine owns sampling, not the private lane caches."""
from dataclasses import dataclass
from functools import lru_cache

import torch
import torch.nn.functional as F

from .backend import PackedWorker
from .schedule import Layout, carry


@dataclass(frozen=True)
class Policy:
    root_lora: bool = False
    read_v: bool = True
    isolated: bool = False


POLICIES = {
    "paper": Policy(),
    "mix_on": Policy(True),
    "no_v_off": Policy(False, False),
    "no_v_on": Policy(True, False),
    "isolated": Policy(True, False, True),
}


@dataclass(frozen=True)
class NativeLayout:
    verify: int
    policy: Policy
    prompt: bool
    draft: int = 8  # duplicated root and seven rows for K=3

    @property
    def length(self):
        return self.verify + self.draft

    @property
    def lora_start(self):
        return self.verify + int(not self.policy.root_lora)

    def visible(self, prefix, device):
        v = self.verify
        n = self.length
        # In prefill the final prompt token is P. Earlier prompt tokens are
        # regular prefix, including for the duplicated GDN root P'.
        prior = v - 1 if self.prompt else 0
        tail = Layout(v - prior, self.draft, self.policy.isolated).visible(prefix + prior, device)
        if not self.policy.read_v and not self.policy.isolated and not self.prompt:
            tail[v + 1:, prefix + 1:prefix + v] = False
        if prior:
            lead = torch.ones(prior, n, dtype=torch.bool, device=device).tril()
            tail = torch.cat([lead, tail], dim=0)
        return tail

    def positions(self, prefix, device):
        root = self.verify - 1 if self.prompt else 0
        return torch.cat((torch.arange(self.verify, device=device),
                          torch.arange(self.draft, device=device) + root)) + prefix


@lru_cache(maxsize=24)
def metadata(v, d, device):
    # Two sequences in TND order, distinct scratch slots. Both begin at
    # the same committed state, never at the other's terminal checkpoint.
    # FLA expects [initial offset, verifier LENGTH, draft LENGTH], not cumulative ends.
    lengths = torch.tensor([0, v, d], device=device, dtype=torch.int32)
    slots = torch.arange(v+d, device=device, dtype=torch.int32)
    accepted = torch.ones(2, device=device, dtype=torch.int32)
    rows = torch.cat((torch.arange(v, device=device), torch.arange(d, device=device)+v+3))
    return lengths, slots, accepted, rows


def convolve(lane, filt):
    rows = len(lane) - 3
    if len(filt) != 4:
        raise ValueError("Qwen3.8 requires kernel size 4")
    return F.silu(sum(lane[j:j+rows].float() * filt[j].float() for j in range(4))).to(lane.dtype)


def paired_scan(q,k,v,g,beta,initial,split,meta,op=None,fusion=None):
    if op is None:
        from fla_npu.ops.ascendc import recurrent_gated_delta_rule as op
    lengths, slots, accepted, _ = meta
    checkpoints = initial.new_empty((len(q), *initial.shape))
    checkpoints[0].copy_(initial)
    checkpoints[split].copy_(initial)
    out = op(q.contiguous(), k.contiguous(), v.contiguous(), checkpoints,
             g=g.contiguous(), beta=beta.contiguous(), scale=k.shape[-1]**-0.5,
             actual_seq_lengths=lengths, ssm_state_indices=slots, num_accepted_tokens=accepted, **(fusion or {}))
    return out, checkpoints[:split]


class NativePackedWorker(PackedWorker):
    """Attach to one MRV2 target, only under the explicit benchmark context."""

    def __init__(self, model, adapter, policy, paired=True):
        self.policy = POLICIES[policy]
        self.paired = paired
        self.fusion = {}
        if paired and getattr(getattr(model, 'language_model', model).model.embed_tokens.weight.device, 'type', '') == 'npu':
            from vllm_ascend.attention.gdn import _supports_fused_recurrent_gdn
            if _supports_fused_recurrent_gdn():
                for i,blk in enumerate(getattr(model, 'language_model',model).model.layers):
                    layer=getattr(blk, 'linear_attn', None)
                    if (layer is not None and layer.A_log.dtype == torch.float32 and layer.head_k_dim == layer.head_v_dim == 128):
                        self.fusion[i]=dict(A_log=layer.A_log,dt_bias=layer.dt_bias.float(),use_qk_l2norm_in_kernel=True,
                                           use_gate_in_kernel=True,use_beta_sigmoid_in_kernel=True)
        super().__init__(model, adapter)

    def reset(self):
        super().reset()
        self.distribution = None
        self.draft_hidden = None

    def begin(self, ids, prompt, embeddings=None):
        if self.staged or self.draft_hidden is not None:
            raise RuntimeError("previous step was not consumed")
        v = len(embeddings) if embeddings is not None else ids.numel()
        if not (1 <= v <= (16 if prompt else 4)) or (prompt and self.prefix):
            raise ValueError("expected unsplit short prompt, then one pending token and up to three drafts")
        self.layout = layout = NativeLayout(v, self.policy, prompt)
        if embeddings is None:
            root = ids[-1:] if prompt else ids[:1]
            tokens = torch.cat((ids, root, ids.new_full((7,), self.mask_id)))
            x = self.net.embed_tokens(tokens)
        else:
            root = embeddings[-1:] if prompt else embeddings[:1]
            masks = torch.full((7,), self.mask_id, device=self.device, dtype=torch.long)
            x = torch.cat((embeddings, root, self.net.embed_tokens(masks)))
        if self.distribution is not None:
            idx, prob = self.distribution
            soft = self.net.embed_tokens(idx.flatten()).reshape(*idx.shape, -1)
            x[v+1:v+1+len(idx)] = (soft * prob.to(x.dtype).unsqueeze(-1)).sum(1)
        self.blocked = ~layout.visible(self.prefix, self.device)
        self.calls += 1
        return x, layout.positions(self.prefix, self.device)

    def split_hidden(self, h):
        v = self.layout.verify
        if h.ndim != 2 or h.shape[0] != self.layout.length:
            raise ValueError("unexpected target output")
        self.draft_hidden = h[v+1:]
        return h[:v]

    def finish(self, committed):
        layout = self.layout
        if self.draft_hidden is None or not 1 <= committed <= layout.verify:
            raise ValueError("invalid accepted prefix")
        # Prefill commits all prompt rows. D1 predicts the sampled pending token,
        # hence only D1 must be skipped, regardless of prompt length.
        skip = 1 if layout.prompt else committed
        self.commit(committed)
        rows = self.model.compute_logits(self.draft_hidden[skip:])
        self.draft_hidden = None
        self.distribution = carry(rows, 7, self.mask_id, k=8)
        return self.distribution[0][:3, 0].reshape(1, 3).contiguous()

    def gdn(self, i, a, hidden_states):
        x = hidden_states
        split = self.layout.verify
        qkvz = a.in_proj_qkvz(x)[0]
        b, gate = a.split_ba(a.in_proj_ba(x)[0])
        qkv, z = qkvz.split([2*a.key_dim+a.value_dim, a.value_dim], dim=-1)
        fusion = None if self.layout.prompt or x.dtype != torch.bfloat16 else self.fusion.get(i)
        if fusion:
            g, beta = gate, b
        else:
            g = -a.A_log.float().exp() * F.softplus(gate.float()+a.dt_bias.float())
            beta = b.float().sigmoid().to(x.dtype)
        filt = a.conv1d.weight[:,0,:].T
        if i in self.cache:
            conv, initial = self.cache[i]
        else:
            conv = x.new_zeros((3, qkv.shape[1]))
            initial = x.new_zeros((a.num_v_heads,a.head_v_dim,a.head_k_dim),dtype=torch.float32)

        def unpack(mixed):
            q, k, v = mixed.split([a.key_dim, a.key_dim, a.value_dim],dim=-1)
            q,k = [t.reshape(len(mixed),-1,a.head_k_dim) for t in (q,k)]
            if not fusion:
                q,k = [F.normalize(t.float(),dim=-1).to(x.dtype) for t in (q,k)]
            return q,k,v.reshape(len(mixed),-1,a.head_v_dim)

        if self.layout.prompt or not self.paired:
            lane = torch.cat((conv, qkv[:split]))
            h, hist = self.scan_fn(*unpack(convolve(lane, filt)), g[:split], beta[:split], initial)
            if self.layout.prompt and split > 1:
                conv = lane[split-1:split+2]
                initial = hist[split-2]
            tail = torch.cat((conv,qkv[split:]))
            draft,_ = self.scan_fn(*unpack(convolve(tail,filt)),g[split:],beta[split:],initial)
            core = torch.cat((h,draft))
        else:
            meta = metadata(split,len(x)-split,x.device)
            both = torch.cat((conv,qkv[:split],conv,qkv[split:]))
            lane = both[:split+3]
            mixed = convolve(both, filt).index_select(0,meta[-1])
            core,hist = paired_scan(*unpack(mixed),g,beta,initial,split,meta,fusion=fusion)
        self.staged[i] = ("gdn",lane,hist)
        normed = a.norm(core.reshape(-1,a.head_v_dim),z.reshape(-1,a.head_v_dim)).reshape(len(x),-1)
        y = a.out_proj(normed)[0]
        return self.adapter.project(i,"out_proj",normed,y,self.layout.lora_start)
