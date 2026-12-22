"""Decode-only scratch assembly for the short fixed K=3 path."""
import torch
import torch_npu
from fla_npu.ops.ascendc import causal_conv1d_update,recurrent_gated_delta_rule
from vllm.forward_context import get_forward_context
from vllm_ascend.attention.gdn import _get_packed_conv_weights
from .device_state import DeviceWorker
from .fast_state import scratch_meta
from .graph_state import inputs
from .lane_io import pack,seed

class DirectWorker(DeviceWorker):
    use_seed=True
    use_pack=True
    def begin(self,ids,prompt,embeddings=None):
        x,pos=super().begin(ids,prompt,embeddings)
        if self.use_pack and not prompt:
            s=self.layout.verify
            if self.prefix>55 or s!=4:raise ValueError('short K3 only')
            mask=self.blocked[s:]
            self.dmask=torch.cat([mask[:,:self.prefix+1],mask[:,self.prefix+s:],
                                  mask.new_ones((8,55-self.prefix))],dim=-1)[None,None]
        return x,pos

    def seed(self,a,m):
        if self.layout.prompt or not self.use_seed:
            return super().seed(a,m)
        ids,ci,n,_,_=inputs(m)
        return seed(*a.kv_cache,ci,ids,n)

    def draft(self,i,a,qkvz,ba,conv,initial):
        if self.layout.prompt or not self.use_seed:
            return super().draft(i,a,qkvz,ba,conv,initial)
        qkv,z=qkvz.split((2*a.key_dim+a.value_dim,a.value_dim),dim=-1)
        lengths,slots,accepted=scratch_meta(8,qkv.device)
        qkv=qkv.contiguous()
        mixed=causal_conv1d_update(qkv,conv,_get_packed_conv_weights(a),bias=None,activation="silu",
                  conv_state_indices=slots[:1],num_accepted_tokens=accepted,query_start_loc=lengths,
                  max_query_len=8,null_block_id=None,out=torch.empty_like(qkv))
        q,k,v=mixed.split((a.key_dim,a.key_dim,a.value_dim),dim=-1)
        b,g=a.split_ba(ba)
        y=recurrent_gated_delta_rule(
            *(t.reshape(8,-1,128).contiguous() for t in (q,k,v)),initial,
            g=g.contiguous(),beta=b.contiguous(),scale=128**-0.5,
            actual_seq_lengths=lengths,ssm_state_indices=slots,num_accepted_tokens=accepted,**self.fusion[i])
        return a.norm(y.reshape(-1,128),z.reshape(-1,128)).reshape(8,-1)

    def attention(self,i,a,q,k,v):
        if self.layout.prompt or not self.use_pack:
            return super().attention(i,a,q,k,v)
        att=a.attn
        m=get_forward_context().attn_metadata[att.layer_name]
        assert m.num_actual_tokens==4 and not att.impl.use_bnsd_kv_cache
        out=self.native[i](q[:4],k[:4],v[:4])
        ck,cv=att.kv_cache
        key,value=pack(k,v,ck,cv,m.slot_mapping)
        d,_=torch_npu.npu_fused_infer_attention_score(query=q[4:].reshape(1,8,-1).contiguous(),
            key=key,value=value,num_heads=a.num_heads,num_key_value_heads=a.num_kv_heads,
            input_layout="BSH",atten_mask=self.dmask,scale=a.head_dim**-0.5,sparse_mode=0,
            pre_tokens=2147483647,next_tokens=2147483647)
        self.finished_layers+=1
        return torch.cat((out,d.reshape(8,-1)))
