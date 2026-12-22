"""K3 optimization experiments. Same D attention exclusion for all modes."""
import torch
from torch.nn.functional import linear
from .stream_state import StreamWorker
from .anchor_state import offset

class TuneWorker(StreamWorker):
    mode='near'
    def __enter__(self):
        super().__enter__()
        adapter=self.adapter
        assert adapter.scale==2 and adapter.rank==128
        scaled={k:(a,b*adapter.scale) for k,(a,b) in adapter.factors.items()}
        def project(i,name,x,y,start):
            a,b=scaled[i,name]
            y[start:].add_(linear(linear(x[start:],a),b))
            return y
        adapter.project=project
        self.events=[]
        return self

    def begin(self,ids,prompt,embeddings=None):
        x,pos=super().begin(ids,prompt,embeddings)
        v=self.layout.verify
        if self.mode in ('bidir','self'):
            m=self.blocked[v:] if prompt else self.dmask[0,0]
            root=v-1 if prompt else self.prefix
            # P' may read D. Neither P' nor D may see V.
            m[0,root+2:root+9]=False
            if self.mode=='self':
                m[1:,root]=True
                m[1:,root+1]=False
        return x,pos

    def finish(self,committed):
        assert self.scores is not None
        n=1 if self.layout.prompt else committed
        self.commit(committed)
        self.draft_hidden=None
        scores=self.scores.float()
        scores[:,self.mask_id]=-torch.inf
        values,idx=scores.topk(8,dim=-1)
        p=self.pending.view(-1)[:1]
        assert self.pending.numel()==1
        k=n
        if self.mode!='fixed':
            seq=torch.cat((p,idx[:4,0])).tolist()
            k=offset('near',n,seq[1:],seq[0])
        self.events.append((n,k))
        end=k+3 if self.mode=='short' else 7
        source=n if self.mode=='proposal' else k
        self.distribution=(idx[source:end],values[source:end].softmax(-1))
        self.scores=None
        return idx[k:k+3,0].reshape(1,3).contiguous()
