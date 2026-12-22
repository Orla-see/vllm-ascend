"""Controlled scalar applied only to draft-only LoRA B. No changes to model weights."""
from torch.nn.functional import linear
from .tune_state import TuneWorker

class GainWorker(TuneWorker):
    def __enter__(self):
        super().__enter__()
        adapter=self.adapter
        self.scaled={k:(a,b*adapter.scale) for k,(a,b) in adapter.factors.items()}
        def apply(i,name,x,y,start):
            a,b=self.scaled[i,name]
            y[start:].add_(linear(linear(x[start:],a),b))
            return y
        adapter.project=apply
        self.current=1.
        return self
    def gain(self,factor):
        if factor==self.current:return
        if not .80<=factor<=1.2:raise ValueError('unsupported scale')
        for k,(_,b) in self.adapter.factors.items():
            self.scaled[k][1].copy_(b*(self.adapter.scale*factor))
        self.current=factor
