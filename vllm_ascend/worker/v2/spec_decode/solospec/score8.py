"""Score-aware realignment, hard candidates only."""
from .long8 import LongWorker as BaseWorker
from .wide_io import top8
from .select8 import select
from .rank8 import assist
MODES=("base","pair","top","mixed","copy","single","gap2","gap05","close","blend","safe")

class LongWorker(BaseWorker):
    def finish_device(self,count,pending):
        if self.cache or self.staged or self.finished_layers!=len(self.net.layers):
            raise RuntimeError("private state or missing layers")
        prompt=self.layout.verify if self.layout.prompt else 0
        prev=count if prompt else self.nextpos
        values,ids=top8(self.scores,self.mask_id)
        raw,event,self.nextpos,self.dmask,self.distribution=select(values,ids,count,pending,prev,prompt,self.mask_id,0 if prompt else 8,self.width)
        if self.mode!="base":
            raw,event=assist(self.hist,raw if prompt else self.old,pending,self.nextpos,event,raw,ids,values,self.scores,MODES.index(self.mode))
            self.old=raw
        self.draft_hidden=None
        self.scores=None
        return raw,event
