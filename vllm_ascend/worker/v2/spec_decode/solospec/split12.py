from .graph_state import freeze
from contextlib import ExitStack
from unittest.mock import patch
"""Experimental homogeneous prefills and decode batches, greedy TP1, K10."""
import torch, torch_npu
from .spec10 import SoloSpeculator,SpeculatorConfig,register_speculative_method
from .ten10 import TenWorker
from .wide_state import WideWorker
from .native_packed import NativeLayout
from .io10 import embed,select,pack
from .wide_io import top8
from .graph_state import inputs
from vllm.forward_context import get_forward_context
from vllm_ascend.attention.gdn import fla_fused_gdn_prepare

class Config(SpeculatorConfig):
    speculator_class=__name__+".Batch"
def register():
    register_speculative_method("solo12", Config)
class Batch(SoloSpeculator):
    def __init__(self,vllm_config,device):
        self.device=device
        self.worker=None
        self.active={}
        self.ready=False
        self.stats=[]
        assert vllm_config.scheduler_config.max_num_seqs==4 and vllm_config.parallel_config.world_size==1
    def add_request(self, req_index,new_req_data):
        r=new_req_data
        assert not r.num_computed_tokens and r.sampling_params.temperature==0 and len(r.prompt_token_ids)+r.sampling_params.max_tokens<=2016
        self.active[r.req_id]=len(r.prompt_token_ids)
    def on_requests_finished(self,finished_req_ids):
        for key in finished_req_ids:
            self.active.pop(key,None)
            if self.worker: self.worker.states.pop(key,None)
    def _pre(self,model,args,kw):
        w=self.worker
        w.keys=list(self.order)
        w.ns=[self.active[k] if k not in w.states else 11 for k in w.keys]
        prompt=w.keys[0] not in w.states
        assert all((k not in w.states)==prompt for k in w.keys)
        x,pos=w.make(kw.get('input_ids'),kw.get('inputs_embeds'),prompt)
        return args,dict(kw,input_ids=None,positions=pos,inputs_embeds=x)
    def propose(self,input_batch,attn_metadata,slot_mappings,last_hidden_states,aux_hidden_states,num_sampled,num_rejected,last_sampled,next_prefill_tokens,temperature,seeds,dp_sync_state=None,dummy_run=False,skip_attn_for_dummy_run=False,mm_inputs=None,is_profile=False,num_speculative_tokens=None):
        if dummy_run or is_profile:return torch.zeros((input_batch.num_reqs,10),device=self.device,dtype=torch.long)
        w=self.worker
        assert self.ready and w.keys==list(input_batch.req_ids)
        self.ready=False
        vals,ids=top8(w.scores,self.worker.mask_id)
        w.scores=w.draft_hidden=None
        rows=[]
        for j,k in enumerate(w.keys):
            sl=slice(21*j,21*j+21)
            n=num_sampled.reshape(-1)[j:j+1]
            slot=int(input_batch.idx_mapping_np[j]); pend=last_sampled.reshape(-1)[slot:slot+1]
            prev=n if w.layout.prompt else w.states[k][0]
            raw,event,pos,mask,dist=select(vals[sl],ids[sl],n,pend,prev,w.ns[j] if w.layout.prompt else 0,w.mask_id,0 if w.layout.prompt else 8)
            w.states[k]=(pos,mask,dist)
            rows.append(raw)
        return torch.cat(rows)
class Worker(TenWorker):
    def __enter__(self):
        WideWorker.__enter__(self)
        self.states={}
        # Retain batch order. Split verifier and draft to isolate GEMM tiling.
        for block in self.net.layers:
            ops=[block.mlp.gate_up_proj,block.mlp.down_proj]
            if hasattr(block,"linear_attn"):
                a=block.linear_attn
                ops.extend([a.in_proj_qkvz,a.in_proj_ba,a.out_proj])
            else:
                a=block.self_attn
                ops.extend([a.qkv_proj,a.o_proj])
            for op in ops:
                def proj(x,fn=op.forward):
                    if self.layout.prompt:return fn(x)
                    s=self.layout.verify
                    y,b=fn(x[:s])
                    return torch.cat((y,fn(x[s:])[0])),b
                self.replace_forward(op,proj)
        for norm in [n for layer in self.net.layers for n in (layer.input_layernorm,layer.post_attention_layernorm)]+[self.net.norm]:
            def forward(x,residual=None,fn=norm.forward):
                n=self.layout.verify
                if residual is None:return torch.cat((fn(x[:n]),fn(x[n:])))
                p,r=fn(x[:n],residual[:n])
                q,t=fn(x[n:],residual[n:])
                return torch.cat((p,q)),torch.cat((r,t))
            self.replace_forward(norm,forward)

        from copy import copy
        from unittest.mock import patch
        for block in self.net.layers:
            if hasattr(block,"linear_attn"):
                continue
            impl=block.self_attn.attn.impl
            def six(query,key,value,attn_metadata,output,kv_cache=None,old=impl.forward_fused_infer_attention):
                m=attn_metadata
                if self.layout.prompt:return old(query,key,value,m,output,kv_cache)
                b=len(self.keys)
                assert len(m.seq_lens_list)==b and m.num_actual_tokens==11*b
                for lo in (0,5):
                    view=copy(m)
                    view.num_actual_tokens=view.num_decode_tokens=6*b
                    view.max_query_len=6
                    view.actual_seq_lengths_q=list(range(6,6*b+1,6))
                    view.seq_lens_list=[n-(5-lo) for n in m.seq_lens_list]
                    def rows(t):
                        return t.view(b,11,*t.shape[1:])[:,lo:lo+6]
                    x=rows(query).reshape(b*6,*query.shape[1:]).contiguous()
                    z=output.new_empty((6*b,*output.shape[1:]))
                    old(x,key,value,view,z,kv_cache)
                    rows(output).copy_(z.view_as(rows(output)))
                return output
            self.stack.enter_context(patch.object(impl,"forward_fused_infer_attention",six))

        return self
    def make(self,ids,emb,prompt):
        self.copied={}
        s=sum(self.ns)
        b=len(self.keys)
        self.layout=NativeLayout(s,self.policy,prompt,draft=22*b)
        self.spans=[]
        self.masks=[]
        assert len(emb if emb is not None else ids)==s
        if prompt:
            emb=self.net.embed_tokens(ids) if emb is None else emb
            maskemb=self.net.embed_tokens(torch.full((21,),self.mask_id,device=self.device,dtype=torch.long))
        parts=[];pos=[];start=0
        for key,n in zip(self.keys,self.ns):
            sl=slice(start,start+n)
            self.spans.append(sl)
            if prompt:
                l=NativeLayout(n,self.policy,True,draft=22)
                x=torch.cat([emb[sl],emb[start+n-1:start+n],maskemb])
                p=l.positions(0,self.device)
                self.masks.append((~l.visible(0,self.device))[None,None,n:].contiguous())
            else:
                p,m,d=self.states[key]
                self.masks.append(m)
                if emb is None:x=embed(self.net.embed_tokens.weight,ids[sl].contiguous(),*d)
                else:
                    soft=self.net.embed_tokens(d[0].flatten()).view(21,8,-1)
                    x=torch.cat([emb[sl],emb[start:start+1],(soft*d[1].to(soft.dtype)[:,:,None]).sum(1)])
            parts.append(x);pos.append(p);start+=n
        def join(xs):return torch.cat([x[:n] for x,n in zip(xs,self.ns)]+[x[n:] for x,n in zip(xs,self.ns)])
        return join(parts),join(pos)
    def split_hidden(self,h):
        s=self.layout.verify
        self.draft_hidden=h[s:].reshape(-1,22,h.shape[-1])[:,1:].reshape(-1,h.shape[-1])
        return h[:s]
    def joint_logits(self,x,*a,**kw):
        if self.draft_hidden is not None:self.scores=self.compute(self.draft_hidden,*a,**kw)
        if not self.layout.prompt:return torch.cat([self.compute(t,*a,**kw) for t in x.split(11)])
        return self.compute(x,*a,**kw)
    def core(self,i,a,hidden_states):
        m=get_forward_context().attn_metadata[a.prefix]
        s=self.layout.verify
        x=a.in_proj_qkvz(hidden_states)[0]
        ba=a.in_proj_ba(hidden_states)[0]
        if not self.layout.prompt:si,ci,num,*_=inputs(m)
        c,h=a.kv_cache
        pieces=[]
        for j,sl in enumerate(self.spans):
            d=slice(s+j*22,s+j*22+22)
            if self.layout.prompt:
                def get(t):return torch.cat([t[sl.start:sl.stop-1],t[d]])
                y=self.draft(i,a,get(x),get(ba),c.new_zeros((3,c.shape[-1])),h.new_zeros(h.shape[1:]))
            else:
                v=slice(j,j+1)
                y=self.draft(i,a,x[d],ba[d],(c,ci[v],num[v]),(h,si[v],num[v]))
            pieces.append(y)
        mixed,z,b,g,core=fla_fused_gdn_prepare(x[:s],ba[:s],10240,48,128)
        torch.ops.vllm.qwen_gdn_attention_core_norm_with_output(mixed,b,g,z,core,a.prefix,False)
        normed=torch.cat([core.view(s,-1)]+pieces)
        return self.adapter.project(i,'out_proj',normed,a.out_proj(normed)[0],s)
    def attention(self,i,a,q,k,v):
        s=self.layout.verify
        att=a.attn
        meta=get_forward_context().attn_metadata[att.layer_name]
        out=[self.native[i](q[:s],k[:s],v[:s])]
        for j,sl in enumerate(self.spans):
            d=slice(s+j*22,s+j*22+22)
            def join(t):return torch.cat((t[sl],t[d]))
            if self.layout.prompt:
                key,value=[join(t).reshape(1,self.ns[j]+22,-1) for t in (k,v)]
            else:
                key,value=pack(join(k),join(v),*att.kv_cache,meta.block_tables[j:j+1],self.states[self.keys[j]][0])
            y,_=torch_npu.npu_fused_infer_attention_score(query=q[d].reshape(1,22,-1).contiguous(),key=key,value=value,num_heads=a.num_heads,num_key_value_heads=a.num_kv_heads,input_layout='BSH',atten_mask=self.masks[j],scale=a.head_dim**-0.5,sparse_mode=0,pre_tokens=2147483647,next_tokens=2147483647)
            out.append(y.reshape(22,-1))
        return torch.cat(out)

    def gdn(self, i, a, hidden_states):
        if self.layout.prompt or len(self.keys) not in (1,4):
            return self.core(i, a, hidden_states)
        if self.layout.verify != 11*len(self.keys) or getattr(a, "use_gdn_recoverssm", False):
            raise RuntimeError("graph requires fixed K=10, standard GDN")
        d = get_forward_context().attn_metadata
        m = d[a.prefix]
        assert m.num_spec_decodes == len(self.keys) and not m.num_prefills and not m.num_decodes and m.checkpoint is None
        if (i,len(self.keys)) not in self.graphs:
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
            self.graphs[i,len(self.keys)] = (graph, x, shared, result, tuple(t.data_ptr() for t in a.kv_cache))
            graph.replay()
            return result
        graph, x, shared, result, cache = self.graphs[i,len(self.keys)]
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

        return result
