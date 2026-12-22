from contextlib import ExitStack
from unittest.mock import patch
from functools import partial
from vllm.forward_context import get_forward_context
from vllm_ascend.worker.v2.spec_decode.solospec.graph_state import freeze,inputs
import torch

class Control:
    def __init__(self,model):
        self.model=model
        self.graphs={}
        self.pool=torch.npu.graph_pool_handle()
        self.active=False

    def __enter__(self):
        self.stack=ExitStack()
        layers=getattr(self.model,'language_model',self.model).model.layers
        self.stack.callback(self.model.register_forward_pre_hook(self.begin).remove)
        for i,blk in enumerate(layers):
            if hasattr(blk,'linear_attn'):
                a=blk.linear_attn
                self.stack.enter_context(patch.object(a,'forward',partial(self.run,i,a,a.forward)))
        return self

    def begin(self,*args):
        self.copied={}

    def __exit__(self,*args):
        self.stack.close()

    def run(self,i,a,fn,hidden_states):
        if not self.active or len(hidden_states)!=6:
            return fn(hidden_states)
        if not get_forward_context().attn_metadata[a.prefix].num_spec_decodes:
            return fn(hidden_states)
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
                        result=fn(x)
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
        return result
