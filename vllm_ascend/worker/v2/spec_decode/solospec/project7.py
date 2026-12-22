"""18 logical rows. Optional shared tail and padded native projection on TP1."""

import torch
from .wide_opt import WideOptWorker


class ProjectWorker(WideOptWorker):
    aligned=False
    align_up=True
    stage = "out"
    mode = "near"
    def configure(self, start, until, stage="out", policy="near"):
        assert 0 <= start <= until <= 64 and stage in ("out","act","up")
        self.start, self.until, self.stage, self.mode = start, until, stage, policy
        self.diffs = {}
    start = 0
    until = 64

    def __enter__(self):
        super().__enter__()
        self.tiles={}
        self.enabled={"up","gin","gout","o"} if self.aligned else set()
        self.separate = {"gout", "o"}
        self.transposed = {"up", "gin"}
        self.probe = True
        self.diffs = {}
        for i, blk in enumerate(self.net.layers):
            layers = {"up": blk.mlp.gate_up_proj, "down": blk.mlp.down_proj}
            if hasattr(blk, "linear_attn"):
                a = blk.linear_attn
                layers.update(gin=a.in_proj_qkvz, ba=a.in_proj_ba, gout=a.out_proj)
            else:
                a = blk.self_attn
                layers.update(qkv=a.qkv_proj, o=a.o_proj)
            for label, mod in layers.items():

                def forward(x, fn=mod.forward, key=label, layer=i, module=mod):
                    if self.layout.prompt:
                        return fn(x)
                    if self.start <= layer < self.until and key in ('up','down'):
                        # Only D9..D11 take a proxy update. Each keeps its own residual.
                        if key == 'down' and self.stage == 'up':
                            return fn(x)
                        if key == 'down' and self.stage == 'act':
                            return fn(torch.cat((x,x[-1:].expand(3,-1))))
                        y,b = fn(x[:15])
                        if self.probe and (layer, key) not in self.diffs:
                            self.diffs[layer, key] = (y[:6] != fn(x[:6])[0]).sum()
                        if key == "down" or self.stage=="up":
                            return torch.cat((y, y[-1:].expand(3, -1))), b
                        return y,b
                    if key in self.enabled and (key!="up" or self.align_up):
                        # Fixed single-stream graph replay. Only the projection reads 32 rows.
                        # Scratch is not used for persistent state, attention or draft selection.
                        assert x.ndim==2 and len(x)==18 and getattr(module,"bias",None) is None
                        width=x.shape[1]
                        if width not in self.tiles:
                            self.tiles[width]=x.new_zeros((32,width))
                        tile=self.tiles[width]
                        tile[:18].copy_(x)
                        y=torch.mm(tile,module.weight.T)[:18]
                        if self.probe and (layer,key) not in self.diffs:
                            self.diffs[layer,key]=(y[:6]!=fn(x[:6])[0]).sum()
                        return y,None
                    if key in self.transposed:
                        w = module.weight
                        assert w.shape[1] == x.shape[1] == 5120 and getattr(module, "bias", None) is None
                        y = torch.mm(w, x.T).T.contiguous()
                        if self.probe and (layer, key) not in self.diffs:
                            self.diffs[layer, key] = (y[:6] != fn(x[:6])[0]).sum()
                        return y, None
                    if key not in self.separate:
                        return fn(x)
                    y, b = fn(x[:6])
                    return torch.cat((y, fn(x[6:])[0])), b

                self.replace_forward(mod, forward)
        return self
