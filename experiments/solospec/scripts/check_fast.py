import sys,torch,json
from pathlib import Path
from vllm_ascend.worker.v2.spec_decode.solospec.readonly_gdn import scan,fetch_conv
from vllm_ascend.worker.v2.spec_decode.solospec.fast_scan import fast
from vllm_ascend.worker.v2.spec_decode.solospec.lane_io import seed
from fla_npu.ops.ascendc import recurrent_gated_delta_rule as fla
from vllm_ascend.worker.v2.spec_decode.solospec.backend import reference_scan
import torch.nn.functional as F
d='npu:0'
torch.manual_seed(42)
def rand(*shape):return torch.randn(*shape,device=d,dtype=torch.bfloat16)
def ids(*a):return torch.tensor(a,device=d,dtype=torch.int32)
c=rand(6,8,10240)[:,:6]
h=torch.randn(6,56,128,128,device=d)[:,:48]
orig=h.clone()
si=ids(2,4,3,1)[None]
ci=ids(2)
m=rand(8,10240)
ba=rand(8,96)
log=torch.randn(48,device=d)
dt=torch.randn(48,device=d)
q,k,v=[x.view(8,-1,128) for x in m.split([2048,2048,6144],-1)]
b,g=ba.chunk(2,-1)
lengths=ids(0,8)
one=ids(1)
slots=torch.arange(8,device=d,dtype=torch.int32)
n=ids(2)
def base():
    cs,hs=seed(c,h,ci,si,n)
    return fla(q.contiguous(),k.contiguous(),v.contiguous(),hs,g=g.contiguous(),beta=b.contiguous(),
           scale=128**-0.5,actual_seq_lengths=lengths,ssm_state_indices=slots,num_accepted_tokens=one,
           A_log=log,dt_bias=dt,use_qk_l2norm_in_kernel=True,use_gate_in_kernel=True,use_beta_sigmoid_in_kernel=True)
def bench(fn):
    fn()
    torch.npu.synchronize()
    gr=torch.npu.NPUGraph()
    with torch.npu.graph(gr):
        for _ in range(20):out=fn()
    gr.replay()
    torch.npu.synchronize()
    start,end=torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)
    start.record()
    for _ in range(30):gr.replay()
    end.record()
    torch.npu.synchronize()
    return start.elapsed_time(end)*1000/600
results={'base_us':bench(lambda:scan(m,ba,h,si,n,log,dt,64))}
print(results)
for width in (64,128):
    def triton():
        return fast(m,ba,h,si,n,log,dt,width)
    try:
        rows=[]
        for count,idx in enumerate([2,4,3,1],1):
            n.fill_(count)
            cv=fetch_conv(c,ci,n)
            assert torch.equal(cv[0,:3],c[2,count-1:count+2])
            out=triton().float()
            ref=scan(m,ba,h,si,n,log,dt,64).float()
            assert torch.equal(orig,h)
            rel=float((ref-out).norm()/ref.norm())
            cos=float(F.cosine_similarity(out.flatten(),ref.flatten(),dim=0))
            print("COMPARE",width,count,rel,cos)
            assert rel<0.001 and cos>0.999
            rows.append([rel,cos])
        results[str(width)]={'us':bench(triton),'rows':rows}
        print("TIME",width,results[str(width)]['us'])
    except Exception as exc:
        print('FAIL',width,str(exc)[:1300])
Path('results/'+sys.argv[1]+'_scan.json').write_text(json.dumps(results))
print("SUMMARY",results)
