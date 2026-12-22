"""Identify shape-sensitive projections with direct, data-local comparisons."""
import torch
from .wide_opt import WideOptWorker

class TailWorker(WideOptWorker):
    compress=frozenset({'up'})
    start=0
    until=64
    def __enter__(self):
        super().__enter__()
        self.separate={'gout','o'}
        self.transposed={'up','gin'}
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
                def forward(x,fn=mod.forward,key=label,layer=i,module=mod):
                    if self.layout.prompt:return fn(x)
                    if key in self.compress and self.start<=layer<self.until:
                        # Only D9..D11 take a proxy update. Each keeps its own residual.
                        y,b=fn(x[:15])
                        if self.probe and (layer,key) not in self.diffs:
                            self.diffs[layer,key]=(y[:6]!=fn(x[:6])[0]).sum()
                        return torch.cat((y,y[-1:].expand(3,-1))),b
                    if key in self.transposed:
                        w=module.weight
                        assert w.shape[1]==x.shape[1]==5120 and getattr(module,'bias',None) is None
                        y=torch.mm(w,x.T).T.contiguous()
                        if self.probe and (layer,key) not in self.diffs:
                            self.diffs[layer,key]=(y[:6]!=fn(x[:6])[0]).sum()
                        return y,None
                    if key not in self.separate:
                        return fn(x)
                    y,b=fn(x[:6])
                    return torch.cat((y,fn(x[6:])[0])),b
                self.replace_forward(mod,forward)
        return self

class FirstHalf(TailWorker):
    until=32
class SecondHalf(TailWorker):
    start=32
class Middle(TailWorker):
    start=16
    until=48
