"""Eliminate draft convolution scratch and all draft history writes."""
from .tune_state import TuneWorker
from .graph_state import inputs
from .conv_io import conv8
from .readonly_gdn import scan
class FusedWorker(TuneWorker):
    def __enter__(self):
        super().__enter__()
        self.weights={i:b.linear_attn.conv1d.weight[:,0,:].T.contiguous()
            for i,b in enumerate(self.net.layers) if hasattr(b,'linear_attn')}
        return self

    def seed(self,a,m):
        if self.layout.prompt:return super().seed(a,m)
        ids,ci,n,_,_=inputs(m)
        c,h=a.kv_cache
        return (c,ci,n),(h,ids,n)

    def draft(self,i,a,qkvz,ba,conv,initial):
        if self.layout.prompt:return super().draft(i,a,qkvz,ba,conv,initial)
        mixed=conv8(*conv,qkvz,self.weights[i])
        y=scan(mixed,ba,*initial,a.A_log,self.fusion[i]['dt_bias'],self.scan_bv)
        return a.norm(y.view(-1,128),qkvz[:,10240:].reshape(-1,128)).reshape(8,-1)
