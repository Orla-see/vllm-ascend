"""Three consecutive GDN decoder layers per graph. Native full attention remains eager."""
from contextlib import ExitStack
from functools import partial
from unittest.mock import patch
import torch
from vllm.forward_context import get_forward_context
from .graph_state import freeze,inputs
from .device_state import DeviceWorker
from .fast_state import FastWorker

class GroupWorker(DeviceWorker):
    gdn=FastWorker.gdn

    def __enter__(self):
        super().__enter__()
        self.groups={}
        try:
            for i in range(0,len(self.net.layers),4):
                group=[self.net.layers[j] for j in range(i,i+3)]
                layers=[blk.linear_attn for blk in group]
                self.groups[i]=(layers,[blk.forward for blk in group])
                for j,blk in enumerate(group):
                    self.replace_forward(blk,partial(self.block,i,j))
        except BaseException:
            self.stack.close()
            raise
        return self

    def block(self,i,j,hidden_states,residual=None,positions=None,**kwargs):
        layers,ops=self.groups[i]
        if self.layout.prompt or not self.enable_graph:
            return ops[j](hidden_states=hidden_states,residual=residual,positions=positions,**kwargs)
        if j:
            return hidden_states,residual
        if self.layout.verify!=4 or any(getattr(a,'use_gdn_recoverssm',False) for a in layers):
            raise ValueError("requires fixed K=3 with native slots")
        metadata=get_forward_context().attn_metadata
        ms=[metadata[a.prefix] for a in layers]
        ptr=tuple(t.data_ptr() for a in layers for t in a.kv_cache)
        for m in ms:
            assert m.num_spec_decodes==1 and not m.num_prefills and not m.num_decodes and m.checkpoint is None
        if i not in self.graphs:
            frozen=[]
            for m in ms:
                if id(m) not in self.copied:
                    self.copied[id(m)]=freeze(m)
                frozen.append(self.copied[id(m)])
            x=hidden_states.clone()
            r=residual.clone() if residual is not None else None
            graph=torch.npu.NPUGraph()
            try:
                for a,m in zip(layers,frozen):
                    metadata[a.prefix]=m
                with ExitStack() as stack:
                    stack.enter_context(patch('gc.collect',lambda:None))
                    stack.enter_context(patch('torch.npu.empty_cache',lambda:None))
                    with torch.npu.graph(graph,pool=self.pool):
                        h,z=x,r
                        for op in ops:
                            h,z=op(hidden_states=h,residual=z,positions=positions,**kwargs)
            finally:
                for a,m in zip(layers,ms):
                    metadata[a.prefix]=m
            self.graphs[i]=(graph,x,r,frozen,h,z,ptr)
        else:
            graph,x,r,frozen,h,z,cache=self.graphs[i]
            assert ptr==cache and (r is None)==(residual is None)
            for shared,m in zip(frozen,ms):
                if id(shared) not in self.copied:
                    for dst,src in zip(inputs(shared),inputs(m)):
                        assert dst.shape==src.shape and dst.dtype==src.dtype
                        dst.copy_(src)
                    self.copied[id(shared)]=id(m)
                assert self.copied[id(shared)]==id(m)
            x.copy_(hidden_states)
            if r is not None:r.copy_(residual)
            self.finished_layers+=3
        graph.replay()
        return h,z
