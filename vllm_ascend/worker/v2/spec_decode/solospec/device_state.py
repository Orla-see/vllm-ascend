"""Read a short request's native KV page without synchronizing slot IDs to Python."""
import torch
import torch_npu
from vllm.forward_context import get_forward_context
from vllm_ascend.ops.triton.mamba.state_index import gather_ssm_states
from .graph_state import GraphWorker

class DeviceWorker(GraphWorker):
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
            if self.prefix+s>c.shape[1]:
                raise ValueError("one physical page per short request")
            if id(m) not in self.pages:
                self.pages[id(m)]=torch.div(m.slot_mapping[:1],c.shape[1],rounding_mode="floor")
            page=gather_ssm_states(c,self.pages[id(m)],self.valid)[0]
            return torch.cat((page[:self.prefix],t))
        key,value=keys(k,cache[0]),keys(v,cache[1])
        def bsh(t):
            return t.reshape(1,len(t),-1).contiguous()
        d,_=torch_npu.npu_fused_infer_attention_score(
            query=bsh(q[s:].view(-1,a.num_heads,a.head_dim)),
            key=bsh(key),value=bsh(value),num_heads=a.num_heads,num_key_value_heads=a.num_kv_heads,
            input_layout="BSH",atten_mask=self.blocked[None,None,s:].contiguous(),
            scale=a.head_dim**-0.5,sparse_mode=0,pre_tokens=2147483647,next_tokens=2147483647)
        self.finished_layers+=1
        return torch.cat((out,d.reshape(8,-1)))
