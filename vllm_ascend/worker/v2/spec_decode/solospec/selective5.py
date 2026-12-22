"""Identify shape-sensitive projections with direct, data-local comparisons."""
import torch
from .wide_opt import WideOptWorker

class SelectiveWorker(WideOptWorker):
    def __enter__(self):
        super().__enter__()
        self.separate=set()
        self.probe=True
        self.diffs={}
        for i,blk in enumerate(self.net.layers):
            layers={'up':blk.mlp.gate_up_proj,'down':blk.mlp.down_proj}
            if hasattr(blk,'linear_attn'):
                a=blk.linear_attn
                layers.update(gin=a.in_proj_qkvz,ba=a.in_proj_ba,gout=a.out_proj)
            else:
                a=blk.self_attn
                layers.update(qkv=a.qkv_proj,o=a.o_proj)
            for label,mod in layers.items():
                def forward(x,fn=mod.forward,key=label,layer=i):
                    if self.layout.prompt:return fn(x)
                    test=self.probe and layer<8 and (layer,key) not in self.diffs
                    if not test and key not in self.separate:return fn(x)
                    assert x.shape[0]==18
                    y,b=fn(x[:6])
                    if test:
                        whole=fn(x)
                        self.diffs[layer,key]=(whole[0][:6]!=y).to(torch.int32).sum()
                        if key not in self.separate:return whole
                    return torch.cat((y,fn(x[6:])[0])),b
                self.replace_forward(mod,forward)
        return self
