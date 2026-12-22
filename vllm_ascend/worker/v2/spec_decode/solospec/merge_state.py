"""Opt-in short decode using the device window and native KV / GDN metadata."""
import torch
from .fused_state import FusedWorker
from .native_packed import NativeLayout
from .window_io import top8,select

from .merge_io import merge,partial,embed
from .fast_scan import fast
from .conv_io import conv8

class MergeWorker(FusedWorker):
    mode='merged'
    def draft(self,i,a,qkvz,ba,conv,initial):
        if self.layout.prompt:
            return super().draft(i,a,qkvz,ba,conv,initial)
        mixed=conv8(*conv,qkvz,self.weights[i])
        y=fast(mixed,ba,*initial,a.A_log,self.fusion[i]['dt_bias'])
        return a.norm(y.view(-1,128),qkvz[:,10240:].reshape(-1,128)).reshape(8,-1)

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
        if embeddings is None:
            return embed(self.net.embed_tokens.weight,ids,idx,prob),self.nextpos
        soft=self.net.embed_tokens(idx.flatten()).view(7,8,-1)
        draft=(soft*prob.to(soft.dtype)[:,:,None]).sum(1)
        base=self.net.embed_tokens(ids) if embeddings is None else embeddings
        return torch.cat((base,base[:1],draft)),self.nextpos

    def finish_device(self,count,pending):
        if self.cache or self.staged or self.finished_layers!=len(self.net.layers):
            raise RuntimeError('unexpected private state or missing layers')
        prompt=self.layout.verify if self.layout.prompt else 0
        prev=count if prompt else self.nextpos
        if self.mode=='merged':
            values,ids=partial(self.scores,self.mask_id)
            choose=merge
        else:
            values,ids=top8(self.scores,self.mask_id)
            choose=select
        proposal,event,self.nextpos,self.dmask,self.distribution=choose(
            values,ids,count,pending,prev,prompt,self.mask_id,self.mode!='proposal')
        self.draft_hidden=None
        self.scores=None
        return proposal,event
