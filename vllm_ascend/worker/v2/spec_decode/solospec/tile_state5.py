"""Identify shape-sensitive projections with direct, data-local comparisons."""
import torch
from .wide_opt import WideOptWorker

class TileWorker(WideOptWorker):
    def __enter__(self):
        super().__enter__()
        self.separate={'gin','gout','o','up'}
        self.tiles={key:0 for key in self.separate}
        self.measurements={}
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
                    if key not in self.separate:return fn(x)
                    assert x.shape[0]==18
                    weight=module.weight
                    def tiled(size):
                        return torch.cat([torch.nn.functional.linear(x,w) for w in weight.split(size,0)],1)
                    if self.tiles[key]:
                        return tiled(self.tiles[key]),None
                    y,b=fn(x[:6])
                    if self.probe and layer<8 and (layer,key) not in self.diffs:
                        self.diffs[layer,key]=(fn(x)[0][:6]!=y).sum()
                        if weight.shape==(y.shape[1],x.shape[1]) and getattr(module,'bias',None) is None:
                            choices={'up':[17408,12288,8704,8192,6144,4352],'gin':[8192,6144,4096,2048],
                                     'gout':[2560,2048,1280],'o':[2560,2048,1280]}[key]
                            for sz in choices:
                                z=tiled(sz)
                                self.measurements[layer,key,sz]=(z[:6]!=y).sum()
                        if layer in (0,3):print('WEIGHT',key,weight.shape,weight.stride(),x.shape,y.shape)
                    return torch.cat((y,fn(x[6:])[0])),b
                self.replace_forward(mod,forward)
        return self
