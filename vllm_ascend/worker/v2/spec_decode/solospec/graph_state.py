"""Experimental GDN-only ACL graphs for fixed [P V1..3 P' D1..7]."""
from copy import copy
from contextlib import ExitStack
from unittest.mock import patch
import torch
from vllm.forward_context import get_forward_context
from vllm_ascend.ops.triton.mamba.state_index import gather_ssm_states
from .fast_state import FastWorker

def shallow(src,**changes):
    obj=copy(src)
    for k,v in changes.items():
        object.__setattr__(obj,k,v)
    return obj

def inputs(meta):
    spec=meta.spec_decode_metadata
    cm=spec.spec_causal_conv1d
    return (meta.spec_state_indices_tensor,cm.cache_indices,cm.num_accepted_tokens,
            cm.query_start_loc,spec.actual_seq_lengths)

def freeze(meta):
    ids,ci,accepted,loc,lengths=(t.clone() for t in inputs(meta))
    spec=meta.spec_decode_metadata
    cm=shallow(spec.spec_causal_conv1d,query_start_loc=loc,num_accepted_tokens=accepted,cache_indices=ci)
    return shallow(meta,spec_state_indices_tensor=ids,
                   spec_decode_metadata=shallow(spec,spec_causal_conv1d=cm,actual_seq_lengths=lengths))

class GraphWorker(FastWorker):
    def __enter__(self):
        self.graphs={}
        self.enable_graph=False
        self.pool=torch.npu.graph_pool_handle()
        self.valid=torch.ones(1,device=self.device,dtype=torch.bool)
        self.offset=torch.arange(3,device=self.device,dtype=torch.int32)
        return super().__enter__()

    def begin(self,ids,prompt,embeddings=None):
        self.copied={}
        return super().begin(ids,prompt,embeddings)

    def seed(self,a,m):
        if self.layout.prompt:
            return super().seed(a,m)
        conv,ssm=a.kv_cache
        ids,ci,accepted,_,_=inputs(m)
        index=(accepted[:1]-1).to(torch.int32)
        slot=ids[0].index_select(0,index)
        c=gather_ssm_states(conv,ci.view(-1)[:1],self.valid)
        h=gather_ssm_states(ssm,slot,self.valid)
        return c[0].index_select(0,index+self.offset),h[0]

    def gdn(self,i,a,hidden_states):
        if self.layout.prompt or not self.enable_graph:
            return super().gdn(i,a,hidden_states)
        if self.layout.verify!=4 or getattr(a,'use_gdn_recoverssm',False):
            raise RuntimeError('graph requires fixed K=3, standard GDN')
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
                        result=super().gdn(i,a,x)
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
