"""Retain 13 live rows. Reconstruct five missing recurrent inputs using draft-only layer scratch."""
import torch
from .reuse_state import ReuseWorker,BridgeWorker
from .trans_state5 import TransposeWorker
from .wide_scan import front_scan

class SafeBridgeWorker(BridgeWorker,TransposeWorker):
    mode='reuse'

class HistoryWorker(ReuseWorker):
    def __enter__(self):
        super().__enter__()
        self.history={}
        self.rows=torch.arange(5,dtype=torch.int32,device=self.device)
        self.skip=torch.ones(1,dtype=torch.int32,device=self.device)
        return self

    def finish_device(self,count,pending):
        proposal,event=super().finish_device(count,pending)
        self.skip.copy_(event[:1])
        return proposal,event

    def draft(self,i,a,qkvz,ba,conv,initial):
        if self.layout.prompt:
            # Keep stable pointers for graph replay, overwrite every request.
            if i not in self.history:
                self.history[i]=(torch.empty_like(qkvz[-11:]),torch.empty_like(ba[-11:]))
            last_x,last_b=self.history[i]
            last_x.copy_(qkvz[-11:])
            last_b.copy_(ba[-11:])
            return super().draft(i,a,qkvz,ba,conv,initial)
        last_x,last_b=self.history[i]
        ix=self.rows+self.skip
        x=torch.cat([qkvz[:1],last_x.index_select(0,ix),qkvz[1:]])
        b=torch.cat([ba[:1],last_b.index_select(0,ix),ba[1:]])
        last_x.copy_(x[1:])
        last_b.copy_(b[1:])
        y=front_scan(*conv,x,self.weights[i],b,*initial,a.A_log,self.fusion[i]['dt_bias'])
        live=torch.cat((y[:1],y[6:]))
        return a.norm(live.view(-1,128),qkvz[:,10240:].reshape(-1,128)).reshape(7,-1)
