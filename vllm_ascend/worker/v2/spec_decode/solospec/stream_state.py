"""Read-only branch state and shared LM head. Verification stays native."""
from unittest.mock import patch
import torch
from fla_npu.ops.ascendc import causal_conv1d_update
from vllm_ascend.attention.gdn import _get_packed_conv_weights
from .fast_state import scratch_meta
from .direct_state import DirectWorker
from .graph_state import inputs
from .readonly_gdn import fetch_conv,scan
from .schedule import carry

class StreamWorker(DirectWorker):
    use_pack=True
    join=True
    scan_bv=64
    collect=False
    def __init__(self,model,*args,**kwargs):
        self.root=model
        self.scores=None
        self.records=[]
        super().__init__(model,*args,**kwargs)

    def __enter__(self):
        super().__enter__()
        self.compute=self.root.compute_logits
        self.stack.enter_context(patch.object(self.root,"compute_logits",self.joint_logits))
        return self

    def joint_logits(self,x,*args,**kw):
        if self.draft_hidden is None or not self.join:
            return self.compute(x,*args,**kw)
        assert self.scores is None
        logits=self.compute(torch.cat([x,self.draft_hidden]),*args,**kw)
        self.scores=logits[len(x):]
        return logits[:len(x)]

    def finish(self,committed):
        if not self.join:
            return super().finish(committed)
        assert self.scores is not None
        skip=1 if self.layout.prompt else committed
        self.commit(committed)
        self.draft_hidden=None
        if self.collect:
            self.records.append((skip,self.scores.topk(5,-1)))
        self.distribution=carry(self.scores[skip:],7,self.mask_id,k=8)
        self.scores=None
        return self.distribution[0][:3,0].reshape(1,3).contiguous()

    def seed(self,a,m):
        if self.layout.prompt:return super().seed(a,m)
        ids,ci,n,_,_=inputs(m)
        c,h=a.kv_cache
        return fetch_conv(c,ci,n),(h,ids,n)

    def draft(self,i,a,qkvz,ba,conv,initial):
        if self.layout.prompt:return super().draft(i,a,qkvz,ba,conv,initial)
        qkv,z=qkvz.split((10240,6144),dim=-1)
        lengths,slots,accepted=scratch_meta(8,qkv.device)
        qkv=qkv.contiguous()
        mixed=causal_conv1d_update(qkv,conv,_get_packed_conv_weights(a),bias=None,activation="silu",
                  conv_state_indices=slots[:1],num_accepted_tokens=accepted,query_start_loc=lengths,
                  max_query_len=8,null_block_id=None,out=torch.empty_like(qkv))
        y=scan(mixed,ba,*initial,a.A_log,self.fusion[i]['dt_bias'],self.scan_bv)
        return a.norm(y.view(-1,128),z.reshape(-1,128)).reshape(8,-1)
