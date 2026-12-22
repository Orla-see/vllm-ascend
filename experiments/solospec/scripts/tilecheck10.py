"""Check independent causes of long-prefill drift. Never feed gold tokens to the model."""
from vllm_ascend.worker.v2.spec_decode.solospec.norm10 import NormalizedWorker
from vllm_ascend.worker.v2.spec_decode.solospec.strict10 import SerialWorker
import torch
from pathlib import Path
import json
class ProbeWorker(NormalizedWorker):
    def install_query_probe(self,impl):
        SerialWorker.install_query_probe(self,impl)
        from unittest.mock import patch
        from copy import copy
        old=impl.forward_fused_infer_attention
        def grouped(query,key,value,attn_metadata,output,kv_cache=None):
            m=attn_metadata
            if self.layout.prompt or "group" not in self.variant or m.num_actual_tokens!=11:
                return old(query,key,value,m,output,kv_cache)
            step=int(self.variant.split("_")[-1])
            segments=[(i,min(11,i+step)) for i in range(0,11,step)]
            if step==12:segments=[(0,6),(5,11)]
            if step==13:segments=[(0,5),(5,11)]
            for a,b in segments:
                q=copy(m)
                if b-a==1:
                    from vllm_ascend.attention.attention_v1 import AscendAttentionState
                    q.attn_state=AscendAttentionState.DecodeOnly
                q.num_actual_tokens=q.num_decode_tokens=q.max_query_len=b-a
                q.actual_seq_lengths_q=[b-a]
                q.seq_lens_list=[m.seq_lens_list[0]-11+b]
                old(query[a:b],key[a:b] if key is not None else None,value[a:b] if value is not None else None,q,output[a:b],kv_cache)
            return output
        self.stack.enter_context(patch.object(impl,"forward_fused_infer_attention",grouped))
    variant="standard"
    def __enter__(self):
        super().__enter__()
        for b in self.net.layers:
            if hasattr(b,"self_attn") and hasattr(b.self_attn,"_project_qkv_gate"):
                a=b.self_attn
                fn=a._project_qkv_gate
                def project(qkv,positions,fn=fn):
                    if "qk" not in self.variant:return fn(qkv,positions)
                    n=self.layout.verify
                    l=fn(qkv[:n],positions[...,:n])
                    r=fn(qkv[n:],positions[...,n:])
                    return tuple(torch.cat([v,u]) if v is not None else None for v,u in zip(l,r))
                self.stack.enter_context(__import__("unittest.mock",fromlist=["patch"]).patch.object(a,"_project_qkv_gate",project))
            if hasattr(b.mlp,"act_fn"):
                def activate(x,fn=b.mlp.act_fn.forward):
                    n=self.layout.verify
                    if "act" in self.variant:return torch.cat([fn(x[:n]),fn(x[n:])])
                    return fn(x)
                self.replace_forward(b.mlp.act_fn,activate)
        return self

def inspect_long(w,run,prompts,label):
    refs=json.loads(Path("results/p10f_ar.json").read_text())["samples"]
    cases=[]
    for variant in ("group_12","group_13","group_4","group_8","group_3","group_2","group_1"):
        w.variant=variant
        w.batch_queries="batch" in variant
        diffs=[]
        for i,n in ((2,12),(6,72)):
            z=run(prompts[i],n)
            diff=next((k+1 for k,(u,v) in enumerate(zip(z["output"],refs[i]["output"])) if u!=v),None)
            diffs.append(diff)
        cases.append(dict(variant=variant,diff=diffs))
        Path("results",label+"_longcheck.json").write_text(json.dumps(cases))
        print("LONG_TEST",variant,diffs)
        if not any(diffs):return True
    return False
