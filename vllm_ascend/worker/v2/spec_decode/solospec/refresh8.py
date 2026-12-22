"""Selective invalidation. Compare on the same 18 rows without n-gram override."""
from .long8 import LongWorker as BaseWorker
from .wide_io import top8
from .carry8 import select
MODES={"base":8,"two":9,"allmiss":3,"either":10,"tail":11,"trim":12,"soft":13}

class LongWorker(BaseWorker):
    def begin(self,ids,prompt,embeddings=None):
        # No history lookup in this ablation.
        mode=self.mode
        try:
            self.mode="base"
            return super().begin(ids,prompt,embeddings)
        finally:
            self.mode=mode
    def finish_device(self,count,pending):
        if self.cache or self.staged or self.finished_layers!=len(self.net.layers):
            raise RuntimeError("private state or missing layers")
        prompt=self.layout.verify if self.layout.prompt else 0
        prev=count if prompt else self.nextpos
        values,ids=top8(self.scores,self.mask_id)
        raw,event,self.nextpos,self.dmask,self.distribution=select(values,ids,count,pending,prev,prompt,self.mask_id,0 if prompt else MODES[self.mode],self.width)
        self.draft_hidden=None
        self.scores=None
        return raw,event
