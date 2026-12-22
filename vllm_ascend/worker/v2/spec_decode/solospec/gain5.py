"""Adjust only the draft factor, preserving each graph's parameter pointers."""
from torch.nn.functional import linear
from .trans_state5 import TransposeWorker

class GainFiveWorker(TransposeWorker):
    def __enter__(self):
        super().__enter__()
        adapter=self.adapter
        self.scaled={k:(a,b*adapter.scale) for k,(a,b) in adapter.factors.items()}
        def project(i,name,x,y,start):
            a,b=self.scaled[i,name]
            y[start:].add_(linear(linear(x[start:],a),b))
            return y
        adapter.project=project
        self.current=1.
        return self
    def gain(self,factor):
        if factor==self.current:return
        if factor not in (1.0,0.95,1.10):
            raise ValueError('unexpected draft strength')
        for key,(_,b) in self.adapter.factors.items():
            self.scaled[key][1].copy_(b*(self.adapter.scale*factor))
        self.current=factor
