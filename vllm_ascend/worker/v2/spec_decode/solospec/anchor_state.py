"""Optional content alignment only for draft rows. Never shift KV/SSM commit."""
from .stream_state import StreamWorker
from .schedule import carry

def offset(rule,n,ids,pending):
    if rule=="fixed" or ids[n-1]==pending:
        return n
    if n>1 and ids[n-2]==pending:
        return n-1
    if rule=="near" and n<4 and ids[n]==pending:
        return n+1
    return n

class AnchorWorker(StreamWorker):
    rule="fixed"
    use_pack=False
    def reset(self):
        super().reset()
        self.offsets=[]
        self.verified=None

    def joint_logits(self,x,*args,**kw):
        self.verified=super().joint_logits(x,*args,**kw)
        return self.verified

    def finish(self,committed):
        import torch
        assert self.scores is not None and self.verified is not None
        n=1 if self.layout.prompt else committed
        self.commit(committed)
        self.draft_hidden=None
        k=n
        if self.rule!="fixed" and (n>1 or self.rule=='near'):
            p=self.verified[n-1].argmax().view(1)
            ids=torch.cat((p,self.scores[:4].argmax(dim=-1))).tolist()
            k=offset(self.rule,n,ids[1:],ids[0])
        self.verified=None
        if hasattr(self,'events'):self.events.append((n,k))
        self.distribution=carry(self.scores[k:],7,self.mask_id,k=8)
        self.scores=None
        return self.distribution[0][:3,0].reshape(1,3).contiguous()
