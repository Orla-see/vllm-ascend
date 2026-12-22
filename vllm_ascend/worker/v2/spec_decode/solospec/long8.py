"""Experimental 18-row OnePass with paged draft attention and gated suffix assistance."""
import torch
import torch_npu
from vllm.forward_context import get_forward_context
from fla_npu.ops.ascendc import recurrent_gated_delta_rule
from .native_packed import NativeLayout,POLICIES,convolve
from .fast_state import scratch_meta
from .project7 import ProjectWorker
from .wide_io import embed,top8
from .select8 import select
from .gram8 import assist
from .pages8 import pack

MODES=("base","pair","top","mixed","copy","single")

class LongWorker(ProjectWorker):
    aligned=True
    mode="base"
    width=512
    def begin(self, ids, prompt, embeddings=None):
        if self.policy != POLICIES["no_v_on"] or self.draft_hidden is not None or self.staged:
            raise RuntimeError("invalid draft policy or stale rows")
        self.copied = {}
        self.pages = {}
        self.indices = {}
        self.finished_layers = 0
        self.calls += 1
        v = len(embeddings) if embeddings is not None else len(ids)
        self.layout = NativeLayout(v, self.policy, prompt, draft=12)
        if prompt:
            if self.prefix != 0 or not 1 <= v <= 360:
                raise ValueError("short unsplit prompt only")
            if self.mode!="base":
                self.hist=torch.empty(512,dtype=torch.int32,device=self.device)
                src=ids if ids is not None else torch.tensor(self.prompt_ids,device=self.device,dtype=torch.int32)
                self.hist[:v].copy_(src.view(-1))
            base = self.net.embed_tokens(ids) if embeddings is None else embeddings
            masks = torch.full((11,), self.mask_id, device=self.device, dtype=torch.long)
            x = torch.cat((base, base[-1:], self.net.embed_tokens(masks)))
            self.blocked = ~self.layout.visible(0, self.device)
            return x, self.layout.positions(0, self.device)
        if v != 6:
            raise ValueError("expected P plus five candidates")
        idx, prob = self.distribution
        if embeddings is None:
            return embed(self.net.embed_tokens.weight, ids, idx, prob), self.nextpos
        soft = self.net.embed_tokens(idx.flatten()).view(11, 8, -1)
        draft = (soft * prob.to(soft.dtype)[:, :, None]).sum(1)
        return torch.cat((embeddings, embeddings[:1], draft)), self.nextpos


    def draft(self,i,a,qkvz,ba,conv,initial):
        if not self.layout.prompt or len(qkvz)<=28:
            return super().draft(i,a,qkvz,ba,conv,initial)
        qkv,z=qkvz.split((10240,6144),dim=-1)
        mixed=convolve(torch.cat((conv,qkv)),a.conv1d.weight[:,0,:].T)
        q,k,v=mixed.split((a.key_dim,a.key_dim,a.value_dim),dim=-1)
        b,g=a.split_ba(ba)
        # Private GDN replay. Keep final twelve rows in the last chunk.
        step=16
        total=len(qkvz)
        first=(total-12)%step
        start=0
        while start<total:
            size=total-start if total-start<=27 else (first if start==0 and first else step)
            sl=slice(start,start+size)
            lengths,slots,accepted=scratch_meta(size,qkv.device)
            buf=initial.new_empty((size,*initial.shape))
            buf[0].copy_(initial)
            y=recurrent_gated_delta_rule(
                *(t[sl].reshape(size,-1,128).contiguous() for t in (q,k,v)),buf,
                g=g[sl].contiguous(),beta=b[sl].contiguous(),scale=128**-0.5,
                actual_seq_lengths=lengths,ssm_state_indices=slots,num_accepted_tokens=accepted,**self.fusion[i])
            initial=buf[-1]
            start+=size
        return a.norm(y[-12:].reshape(-1,128),z[-12:].reshape(-1,128)).reshape(12,-1)

    def attention(self, i, a, q, k, v):
        if self.width==64:
            return super().attention(i,a,q,k,v)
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
            key, value = pack(k, v, *att.kv_cache, m.block_tables,self.nextpos)
            mask = self.dmask
        d, _ = torch_npu.npu_fused_infer_attention_score(
            query=q[s:].reshape(1, 12, -1).contiguous(),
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
        return torch.cat((out, d.reshape(12, -1)))


    def finish_device(self,count,pending):
        if self.cache or self.staged or self.finished_layers!=len(self.net.layers):
            raise RuntimeError("private state or missing layers")
        prompt=self.layout.verify if self.layout.prompt else 0
        prev=count if prompt else self.nextpos
        values,ids=top8(self.scores,self.mask_id)
        raw,event,self.nextpos,self.dmask,self.distribution=select(values,ids,count,pending,prev,prompt,self.mask_id,0 if prompt else 8,self.width)
        if self.mode!="base":
            raw,event=assist(self.hist,raw if prompt else self.old,pending,self.nextpos,event,raw,ids,MODES.index(self.mode))
            self.old=raw
        self.draft_hidden=None
        self.scores=None
        return raw,event
