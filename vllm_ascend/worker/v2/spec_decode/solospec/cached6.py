"""Re-use only D-branch K/V from past steps. V1..V5 never reach draft attention."""
import torch
import torch_npu
from vllm.forward_context import get_forward_context
from .wide_io import pack
from .history6 import HistoryWorker

class CachedWorker(HistoryWorker):
    def __enter__(self):
        super().__enter__()
        self.prior={}
        self.col=torch.arange(64,device=self.device)
        return self
    def begin(self,ids,prompt,embeddings=None):
        x,pos=super().begin(ids,prompt,embeddings)
        if not prompt:
            self.hist_ix=self.rows+self.skip
            prefix=pos[:1]
            blocked=(self.col>=prefix+13)|(self.col==prefix+1)
            self.dmask[0,0,1:]=blocked
        return x,pos
    def attention(self,i,a,q,k,v):
        if self.layout.prompt:
            out=super().attention(i,a,q,k,v)
            self.prior[i]=(k[-11:].clone(),v[-11:].clone())
            return out
        att=a.attn
        m=get_forward_context().attn_metadata[att.layer_name]
        assert m.num_actual_tokens==6 and not att.impl.use_bnsd_kv_cache
        out=self.native[i](q[:6],k[:6],v[:6])
        def restore(t,old):
            return torch.cat((t[:7],old.index_select(0,self.hist_ix),t[7:]))
        k0,v0=self.prior[i]
        longk,longv=restore(k,k0),restore(v,v0)
        self.prior[i]=longk[-11:],longv[-11:]
        key,value=pack(longk,longv,*att.kv_cache,m.slot_mapping)
        d,_=torch_npu.npu_fused_infer_attention_score(query=q[6:].reshape(1,7,-1).contiguous(),
            key=key,value=value,num_heads=a.num_heads,num_key_value_heads=a.num_kv_heads,
            input_layout='BSH',atten_mask=self.dmask,scale=a.head_dim**-0.5,sparse_mode=0,
            pre_tokens=2147483647,next_tokens=2147483647)
        self.finished_layers+=1
        return torch.cat((out,d.reshape(7,-1)))
