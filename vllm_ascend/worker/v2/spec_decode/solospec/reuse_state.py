"""K5 compact proposal windows. Only verification can commit real state."""
import torch
import torch_npu
from vllm.forward_context import get_forward_context
from .wide_state import WideWorker
from .wide_io import top8
from .reuse_scan import front_scan
from .reuse_io import embed,pack,stitch
from .native_packed import NativeLayout,POLICIES

class ReuseWorker(WideWorker):
    first=6
    mode='reuse'
    def begin(self,ids,prompt,embeddings=None):
        if prompt:
            self.old=None
            return super().begin(ids,prompt,embeddings)
        if self.policy!=POLICIES['no_v_on'] or self.draft_hidden is not None or self.staged:
            raise RuntimeError('stale draft or invalid policy')
        self.copied={}
        self.pages={}
        self.indices={}
        self.finished_layers=0
        self.calls+=1
        v=len(embeddings) if embeddings is not None else len(ids)
        if v!=6:raise ValueError('expected fixed K=5')
        self.layout=NativeLayout(v,self.policy,False,draft=13-self.first)
        idx,prob=self.distribution
        if embeddings is None:
            return embed(self.net.embed_tokens.weight,ids,idx,prob),self.nextpos
        soft=self.net.embed_tokens(idx.flatten()).view(len(idx),8,-1)
        draft=(soft*prob.to(soft.dtype)[:,:,None]).sum(1)
        return torch.cat((embeddings,embeddings[:1],draft)),self.nextpos

    def draft(self,i,a,qkvz,ba,conv,initial):
        if self.layout.prompt:return super().draft(i,a,qkvz,ba,conv,initial)
        y=front_scan(*conv,qkvz,self.weights[i],ba,*initial,a.A_log,self.fusion[i]['dt_bias'])
        return a.norm(y.view(-1,128),qkvz[:,10240:].reshape(-1,128)).reshape(len(qkvz),-1)

    def attention(self,i,a,q,k,v):
        if self.layout.prompt:return super().attention(i,a,q,k,v)
        att=a.attn
        m=get_forward_context().attn_metadata[att.layer_name]
        s=self.layout.verify
        assert m.num_actual_tokens==s and not att.impl.use_bnsd_kv_cache
        out=self.native[i](q[:s],k[:s],v[:s])
        key,value=pack(k,v,*att.kv_cache,m.slot_mapping)
        d,_=torch_npu.npu_fused_infer_attention_score(query=q[s:].reshape(1,self.layout.draft,-1).contiguous(),
            key=key,value=value,num_heads=a.num_heads,num_key_value_heads=a.num_kv_heads,
            input_layout="BSH",atten_mask=self.dmask,scale=a.head_dim**-0.5,sparse_mode=0,
            pre_tokens=2147483647,next_tokens=2147483647)
        self.finished_layers+=1
        return torch.cat((out,d.reshape(self.layout.draft,-1)))

    def finish_device(self,count,pending):
        if self.cache or self.staged or self.finished_layers!=len(self.net.layers):
            raise RuntimeError('unexpected private state or missing layers')
        prompt=self.layout.verify if self.layout.prompt else 0
        prev=count if prompt else self.nextpos
        values,ids=top8(self.scores,self.mask_id)
        proposal,event,self.nextpos,self.dmask,self.distribution=stitch(
            values,ids,count,pending,ids if prompt else self.old,prev,prompt,self.mask_id,self.first,self.mode=='local')
        self.old=proposal
        self.draft_hidden=None
        self.scores=None
        return proposal,event

class BridgeWorker(ReuseWorker):
    first=3
