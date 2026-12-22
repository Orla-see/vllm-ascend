"""K=5 alternate device reductions and soft carry ablations."""
from .wide_state import WideWorker
from .wide_merge import partial,merge
from .wide_io import top8,select
class WideOptWorker(WideWorker):
    mode='merged'
    def finish_device(self,count,pending):
        if self.mode in ('near','proposal'):
            return super().finish_device(count,pending)
        if self.cache or self.staged or self.finished_layers!=len(self.net.layers):
            raise RuntimeError('unexpected private state or missing layers')
        prompt=self.layout.verify if self.layout.prompt else 0
        prev=count if prompt else self.nextpos
        if self.mode=='merged':
            values,ids=partial(self.scores,self.mask_id)
            choose=merge
        else:
            values,ids=top8(self.scores,self.mask_id)
            values.mul_({'sharper':1.25,'softer':.8}[self.mode])
            choose=select
        proposal,event,self.nextpos,self.dmask,self.distribution=choose(
            values,ids,count,pending,prev,prompt,self.mask_id,True)
        self.draft_hidden=None
        self.scores=None
        return proposal,event
