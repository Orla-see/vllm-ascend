"""TP1 eager K=3. The scheduler owns all persistent verifier state.
Draft rows share input and output projections, but never enter the cache.
"""
from functools import lru_cache
import torch
import torch_npu
from fla_npu.ops.ascendc import recurrent_gated_delta_rule
from vllm.forward_context import get_forward_context
from .native_packed import NativePackedWorker, convolve, POLICIES

@lru_cache(maxsize=32)
def scratch_meta(n,device):
    return (torch.tensor([0,n],device=device,dtype=torch.int32),
            torch.arange(n,device=device,dtype=torch.int32),
            torch.ones(1,device=device,dtype=torch.int32))

class StateWorker(NativePackedWorker):
    def __enter__(self):
        self.native = {i:blk.self_attn.attn.forward for i,blk in enumerate(self.net.layers)
                       if not hasattr(blk,'linear_attn')}
        self.seen=set()
        return super().__enter__()

    def begin(self,ids,prompt,embeddings=None):
        if self.policy!=POLICIES['no_v_on']:
            raise ValueError('Requires P-prime LoRA and D without V')
        self.pages={}
        self.indices={}
        self.finished_layers=0
        return super().begin(ids,prompt,embeddings)

    def commit(self,count):
        if self.cache or self.staged or self.finished_layers!=len(self.net.layers):
            raise RuntimeError('unexpected private state or missing layers')
        self.prefix+=count
        self.prev=1 if self.layout.prompt else count

    def attention(self,i,a,q,k,v):
        att=a.attn
        m=get_forward_context().attn_metadata[att.layer_name]
        s=self.layout.verify
        assert m.num_actual_tokens==s
        out=self.native[i](q[:s],k[:s],v[:s])
        cache=att.kv_cache
        if ('kv',self.layout.prompt) not in self.seen:
            print("KV",s,cache[0].shape,cache[0].stride(),m.slot_mapping[:s],getattr(att.impl,'use_bnsd_kv_cache',None),flush=True)
            self.seen.add(('kv',self.layout.prompt))
        def keys(t,c):
            t=t.view(self.layout.length,a.num_kv_heads,a.head_dim)
            if self.prefix==0:
                return t
            assert not att.impl.use_bnsd_kv_cache and c.ndim==4 and c.shape[2:]==t.shape[1:],c.shape
            if id(m) not in self.pages:
                end=int(m.slot_mapping[0])
                if end%c.shape[1]!=self.prefix or end<0:
                    raise ValueError('short single-page requests only')
                self.pages[id(m)]=end//c.shape[1]
            return torch.cat((c[self.pages[id(m)],:self.prefix],t))
        key,value=keys(k,cache[0]),keys(v,cache[1])
        def bnsd(t):
            return t.transpose(0,1).unsqueeze(0).contiguous()
        d,_=torch_npu.npu_fused_infer_attention_score(
            query=bnsd(q[s:].view(-1,a.num_heads,a.head_dim)),
            key=bnsd(key),value=bnsd(value),num_heads=a.num_heads,num_key_value_heads=a.num_kv_heads,
            input_layout="BNSD",atten_mask=self.blocked[None,None,s:].contiguous(),
            scale=a.head_dim**-0.5,sparse_mode=0,pre_tokens=2147483647,next_tokens=2147483647)
        self.finished_layers+=1
        return torch.cat((out,d.squeeze(0).transpose(0,1).reshape(8,-1)))

    def seed(self,a,m):
        conv,ssm=a.kv_cache
        if ('gdn',self.layout.prompt) not in self.seen:
            print("GDN",a.prefix,conv.shape,conv.stride(),ssm.shape,ssm.stride(),ssm.dtype,
                getattr(a,'use_packed_gdn',None),m.num_spec_decodes,m.spec_state_indices_tensor,flush=True)
            self.seen.add(('gdn',self.layout.prompt))
        if self.layout.prompt:
            return conv.new_zeros((3,conv.shape[-1])),ssm.new_zeros(ssm.shape[1:])
        if not m.num_spec_decodes or getattr(a,'use_gdn_recoverssm',False):
            raise ValueError('requires speculative decode with native state slots')
        if id(m) not in self.indices:
            cm=m.spec_decode_metadata.spec_causal_conv1d
            accepted=int(cm.num_accepted_tokens[0])
            if accepted!=self.prev:
                raise ValueError(('scheduler mismatch',accepted,self.prev))
            self.indices[id(m)]=(int(cm.cache_indices.flatten()[0]),int(m.spec_state_indices_tensor[0,accepted-1]))
        ci,si=self.indices[id(m)]
        assert 0<ci<len(conv) and 0<si<len(ssm)
        return conv[ci,self.prev-1:self.prev+2],ssm[si]

    def draft(self,i,a,qkvz,ba,conv,initial):
        n=len(qkvz)
        qkv,z=qkvz.split((2*a.key_dim+a.value_dim,a.value_dim),dim=-1)
        mixed=convolve(torch.cat((conv,qkv)),a.conv1d.weight[:,0,:].T)
        q,k,v=mixed.split((a.key_dim,a.key_dim,a.value_dim),dim=-1)
        b,g=a.split_ba(ba)
        lengths,slots,accepted=scratch_meta(n,qkv.device)
        buf=initial.new_empty((n,*initial.shape))
        buf[0].copy_(initial)
        y=recurrent_gated_delta_rule(
            *(t.reshape(n,-1,128).contiguous() for t in (q,k,v)),buf,
            g=g.contiguous(),beta=b.contiguous(),scale=128**-0.5,
            actual_seq_lengths=lengths,ssm_state_indices=slots,num_accepted_tokens=accepted,**self.fusion[i])
        return a.norm(y[-8:].reshape(-1,128),z[-8:].reshape(-1,128)).reshape(8,-1)

    def gdn(self,i,a,hidden_states):
        x=hidden_states
        s=self.layout.verify
        m=get_forward_context().attn_metadata[a.prefix]
        assert m.num_actual_tokens==s and i in self.fusion
        qkvz=a.in_proj_qkvz(x)[0]
        ba=a.in_proj_ba(x)[0]
        conv,ssm=self.seed(a,m)
        if self.layout.prompt and s>1:
            # Replay the prompt up to P on scratch only, then consume P' and D.
            dq,db=(torch.cat((t[:s-1],t[s:])) for t in (qkvz,ba))
        else:
            dq,db=qkvz[s:],ba[s:]
        draft=self.draft(i,a,dq,db,conv,ssm)
        core=x.new_empty((s,a.num_v_heads,a.head_v_dim))
        torch.ops.vllm.qwen_gdn_packed_attention_core_norm_with_output(
            qkvz[:s],ba[:s],core,a.prefix,False)
        normed=torch.cat((core.view(s,-1),draft))
        y=a.out_proj(normed)[0]
        self.finished_layers+=1
        return self.adapter.project(i,"out_proj",normed,y,s)
