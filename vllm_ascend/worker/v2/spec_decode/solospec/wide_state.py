"""Fixed K=5 experimental short-request worker. P' LoRA on, D cannot see V."""
from contextlib import ExitStack
from unittest.mock import patch
import torch
import torch_npu
from vllm.forward_context import get_forward_context
from fla_npu.ops.ascendc import recurrent_gated_delta_rule
from .native_packed import NativeLayout,POLICIES,convolve
from .graph_state import inputs,freeze
from .fast_state import FastWorker,scratch_meta
from .fused_state import FusedWorker
from .wide_io import select,top8,pack,embed
from .wide_scan import front_scan

class WideWorker(FusedWorker):
    mode='near'
    def begin(self,ids,prompt,embeddings=None):
        if self.policy!=POLICIES['no_v_on'] or self.draft_hidden is not None or self.staged:
            raise RuntimeError("invalid draft policy or stale rows")
        self.copied={}
        self.pages={}
        self.indices={}
        self.finished_layers=0
        self.calls+=1
        v=len(embeddings) if embeddings is not None else len(ids)
        self.layout=NativeLayout(v,self.policy,prompt,draft=12)
        if prompt:
            if self.prefix!=0 or not 1<=v<=16:
                raise ValueError("short unsplit prompt only")
            base=self.net.embed_tokens(ids) if embeddings is None else embeddings
            masks=torch.full((11,),self.mask_id,device=self.device,dtype=torch.long)
            x=torch.cat((base,base[-1:],self.net.embed_tokens(masks)))
            self.blocked=~self.layout.visible(0,self.device)
            return x,self.layout.positions(0,self.device)
        if v!=6:raise ValueError("expected P plus five candidates")
        idx,prob=self.distribution
        if embeddings is None:
            return embed(self.net.embed_tokens.weight,ids,idx,prob),self.nextpos
        soft=self.net.embed_tokens(idx.flatten()).view(11,8,-1)
        draft=(soft*prob.to(soft.dtype)[:,:,None]).sum(1)
        return torch.cat((embeddings,embeddings[:1],draft)),self.nextpos

    def seed(self,a,m):
        if self.layout.prompt:
            c,h=a.kv_cache
            return c.new_zeros((3,c.shape[-1])),h.new_zeros(h.shape[1:])
        return super().seed(a,m)

    def draft(self,i,a,qkvz,ba,conv,initial):
        if not self.layout.prompt:
            y=front_scan(*conv,qkvz,self.weights[i],ba,*initial,a.A_log,self.fusion[i]['dt_bias'])
            return a.norm(y.view(-1,128),qkvz[:,10240:].reshape(-1,128)).reshape(12,-1)
        n=len(qkvz)
        qkv,z=qkvz.split((10240,6144),dim=-1)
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
        return a.norm(y[-12:].reshape(-1,128),z[-12:].reshape(-1,128)).reshape(12,-1)


    def attention(self,i,a,q,k,v):
        att=a.attn
        m=get_forward_context().attn_metadata[att.layer_name]
        s=self.layout.verify
        assert m.num_actual_tokens==s and not att.impl.use_bnsd_kv_cache
        out=self.native[i](q[:s],k[:s],v[:s])
        if self.layout.prompt:
            key=k.reshape(1,len(k),-1).contiguous()
            value=v.reshape(1,len(v),-1).contiguous()
            mask=self.blocked[None,None,s:].contiguous()
        else:
            key,value=pack(k,v,*att.kv_cache,m.slot_mapping)
            mask=self.dmask
        d,_=torch_npu.npu_fused_infer_attention_score(query=q[s:].reshape(1,12,-1).contiguous(),
            key=key,value=value,num_heads=a.num_heads,num_key_value_heads=a.num_kv_heads,
            input_layout="BSH",atten_mask=mask,scale=a.head_dim**-0.5,sparse_mode=0,
            pre_tokens=2147483647,next_tokens=2147483647)
        self.finished_layers+=1
        return torch.cat((out,d.reshape(12,-1)))

    def gdn(self,i,a,hidden_states):
        if self.layout.prompt or not self.enable_graph:
            return FastWorker.gdn(self,i,a,hidden_states)
        if self.layout.verify!=6 or getattr(a,'use_gdn_recoverssm',False):
            raise RuntimeError('graph requires fixed K=5, standard GDN')
        d=get_forward_context().attn_metadata
        m=d[a.prefix]
        assert m.num_spec_decodes==1 and not m.num_prefills and not m.num_decodes and m.checkpoint is None
        if i not in self.graphs:
            shared=self.copied.setdefault(id(m),None)
            if shared is None:
                shared=freeze(m)
                self.copied[id(m)]=shared
            x=hidden_states.clone()
            graph=torch.npu.NPUGraph()
            d[a.prefix]=shared
            try:
                with ExitStack() as stack:
                    stack.enter_context(patch("gc.collect",lambda:None))
                    stack.enter_context(patch("torch.npu.empty_cache",lambda:None))
                    with torch.npu.graph(graph,pool=self.pool):
                        result=FastWorker.gdn(self,i,a,x)
            finally:
                d[a.prefix]=m
            self.graphs[i]=(graph,x,shared,result,tuple(t.data_ptr() for t in a.kv_cache))
            graph.replay()
            return result
        graph,x,shared,result,cache=self.graphs[i]
        assert cache==tuple(t.data_ptr() for t in a.kv_cache)
        if id(shared) not in self.copied:
            for dst,src in zip(inputs(shared),inputs(m)):
                assert dst.shape==src.shape and dst.dtype==src.dtype
                dst.copy_(src)
            self.copied[id(shared)]=id(m)
        if self.copied[id(shared)]!=id(m):
            raise RuntimeError('metadata sharing changed')
        x.copy_(hidden_states)
        graph.replay()
        self.finished_layers+=1
        return result

    def finish_device(self,count,pending):
        if self.cache or self.staged or self.finished_layers!=len(self.net.layers):
            raise RuntimeError('unexpected private state or missing layers')
        prompt=self.layout.verify if self.layout.prompt else 0
        prev=count if prompt else self.nextpos
        values,ids=top8(self.scores,self.mask_id)
        proposal,event,self.nextpos,self.dmask,self.distribution=select(
            values,ids,count,pending,prev,prompt,self.mask_id,self.mode=='near')
        self.draft_hidden=None
        self.scores=None
        return proposal,event
