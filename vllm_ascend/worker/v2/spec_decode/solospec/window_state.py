"""Opt-in short decode using the device window and native KV / GDN metadata."""
import torch
from .fused_state import FusedWorker
from .native_packed import NativeLayout
from .window_io import top8,select

class WindowWorker(FusedWorker):
    mode='proposal'
    def begin(self,ids,prompt,embeddings=None):
        if prompt:
            return super().begin(ids,prompt,embeddings)
        self.copied={}
        self.pages={}
        self.indices={}
        self.finished_layers=0
        self.calls+=1
        self.layout=NativeLayout(4,self.policy,False)
        if self.draft_hidden is not None or self.staged or (len(ids) if embeddings is None else len(embeddings))!=4:
            raise ValueError('expected 4 verifier rows and completed previous step')
        idx,prob=self.distribution
        soft=self.net.embed_tokens(idx.flatten()).view(7,8,-1)
        draft=(soft*prob.to(soft.dtype)[:,:,None]).sum(1)
        base=self.net.embed_tokens(ids) if embeddings is None else embeddings
        return torch.cat((base,base[:1],draft)),self.nextpos

    def finish_device(self,count,pending):
        if self.cache or self.staged or self.finished_layers!=len(self.net.layers):
            raise RuntimeError('unexpected private state or missing layers')
        prompt=self.layout.verify if self.layout.prompt else 0
        prev=count if prompt else self.nextpos
        values,ids=top8(self.scores,self.mask_id)
        proposal,event,self.nextpos,self.dmask,self.distribution=select(
            values,ids,count,pending,prev,prompt,self.mask_id,self.mode=='near')
        self.draft_hidden=None
        self.scores=None
        return proposal,event
