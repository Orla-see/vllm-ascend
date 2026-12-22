"""K3 draft path with fused conv + normalization and optional soft carry scaling."""
from .front_scan import front_scan
from .merge_state import MergeWorker
from .window_io import select,top8

class FrontWorker(MergeWorker):
    mode="near"
    def __enter__(self):
        super().__enter__()
        # Suppress the one-time debug prints of device tensors in prefill.
        self.seen.update({('kv',True),('gdn',True)})
        return self

    def draft(self,i,a,qkvz,ba,conv,initial):
        if self.layout.prompt:
            return super().draft(i,a,qkvz,ba,conv,initial)
        y=front_scan(*conv,qkvz,self.weights[i],ba,*initial,a.A_log,self.fusion[i]['dt_bias'])
        return a.norm(y.view(-1,128),qkvz[:,10240:].reshape(-1,128)).reshape(8,-1)

    def finish_device(self,count,pending):
        if self.mode in ('near','merged'):
            return super().finish_device(count,pending)
        if self.cache or self.staged or self.finished_layers!=len(self.net.layers):
            raise RuntimeError('unexpected private state or missing layers')
        prompt=self.layout.verify if self.layout.prompt else 0
        prev=count if prompt else self.nextpos
        values,ids=top8(self.scores,self.mask_id)
        # Only the soft embedding carry uses this temperature. Greedy sampling is unchanged.
        values.mul_({'sharper':1.25,'softer':.8}[self.mode])
        proposal,event,self.nextpos,self.dmask,self.distribution=select(
            values,ids,count,pending,prev,prompt,self.mask_id,True)
        self.draft_hidden=None
        self.scores=None
        return proposal,event
