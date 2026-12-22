import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
import torch
from torch import nn
from vllm_ascend.worker.v2.spec_decode.solospec.backend import reference_scan
from vllm_ascend.worker.v2.spec_decode.solospec.native_packed import (
    NativeLayout, NativePackedWorker, POLICIES, metadata, paired_scan, convolve
)
from vllm_ascend.worker.v2.spec_decode.solospec.schedule import Layout
from vllm_ascend.worker.v2.spec_decode.solospec.native_speculator import register, SoloSpeculator
from vllm_ascend.worker.v2.spec_decode import init_speculator
from vllm.config import SpeculativeConfig


def fake_scan(q,k,v,buf,g,beta,scale,actual_seq_lengths,ssm_state_indices,num_accepted_tokens):
    lens=actual_seq_lengths.cumsum(0).tolist()
    assert lens[0]==0 and lens[-1]==len(q) and lens[2]-lens[1]==8
    assert len(lens)==3 and num_accepted_tokens.tolist()==[1,1]
    assert ssm_state_indices.tolist()==list(range(len(q)))
    outputs=[]
    for a,b in zip(lens,lens[1:]):
        o,h=reference_scan(q[a:b],k[a:b],v[a:b],g[a:b],beta[a:b],buf[a].clone())
        buf[a:b].copy_(h)
        outputs.append(o)
    return torch.cat(outputs)


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.model=NS(embed_tokens=nn.Embedding(48,48),layers=[])
        self.model.embed_tokens.weight.data.copy_(torch.eye(48))
    def forward(self,input_ids,positions,inputs_embeds=None):
        assert input_ids is None and len(positions)==len(inputs_embeds)
        # Toy rows predict positions, making any incorrect carry offset visible.
        return torch.eye(48)[positions]
    def compute_logits(self,h):
        return 100*h


class TestNative(unittest.TestCase):
    def test_visibility(self):
        for v in range(1,5):
            for p in range(5):
                for name,iso in [('paper',False),('isolated',True)]:
                    l=NativeLayout(v,POLICIES[name],False)
                    ref=Layout(v,8,iso)
                    self.assertTrue(torch.equal(l.visible(p,'cpu'),ref.visible(p,'cpu')))
                    self.assertEqual(l.lora_start,ref.lora_start)
                for root in [True,False]:
                    mix=NativeLayout(v,POLICIES['mix_on' if root else 'paper'],False)
                    drop=NativeLayout(v,POLICIES['no_v_on' if root else 'no_v_off'],False)
                    mask=mix.visible(p,'cpu')
                    mask[v+1:,p+1:p+v]=False
                    self.assertTrue(torch.equal(mask,drop.visible(p,'cpu')))
                    self.assertEqual(mix.lora_start,v+int(not root))
        for n in (1,2,3,7,16):
            for policy in POLICIES.values():
                l=NativeLayout(n,policy,True)
                m=l.visible(0,'cpu')
                self.assertTrue(torch.equal(m[n-1:],NativeLayout(1,policy,False).visible(n-1,'cpu')))
                self.assertTrue(torch.equal(l.positions(0,'cpu')[n-1:],NativeLayout(1,policy,False).positions(n-1,'cpu')))
                self.assertTrue(torch.equal(m[:n,:n],torch.ones(n,n,dtype=torch.bool).tril()))
                self.assertFalse(m[:n,n:].any())

    def test_pair(self):
        torch.manual_seed(42)
        for v in range(1,5):
            d=8
            meta=metadata(v,d,torch.device("cpu"))
            a,b,c,f=[torch.randn(n,6) for n in (3,v,d,4)]
            z=convolve(torch.cat((a,b,a,c)),f).index_select(0,meta[-1])
            expected_conv = torch.cat((convolve(torch.cat((a,b)),f),convolve(torch.cat((a,c)),f)))
            print("paired convolution max abs", float((z-expected_conv).abs().max()))
            torch.testing.assert_close(z, expected_conv, rtol=1e-6, atol=1e-7)
            args=[torch.randn(v+d,h,3) for h in [1,1,2]]+[torch.randn(v+d,2) for _ in range(2)]
            init=torch.randn(2,3,3)
            out,hist=paired_scan(*args,init,v,meta,op=fake_scan)
            left,expected=reference_scan(*(x[:v] for x in args),init)
            right,_=reference_scan(*(x[v:] for x in args),init)
            self.assertTrue(torch.equal(hist,expected))
            self.assertTrue(torch.equal(out,torch.cat([left,right])))

    def test_engine_contract(self):
        register()
        spec=SpeculativeConfig(method="solospec",num_speculative_tokens=3,enforce_eager=True)
        cfg=NS(speculative_config=spec,compilation_config=NS(),
               scheduler_config=NS(max_num_seqs=1,async_scheduling=False),parallel_config=NS(world_size=1),
               model_config=NS(enforce_eager=True),cache_config=NS(enable_prefix_caching=False))
        plugin=init_speculator(cfg,torch.device("cpu"))
        self.assertIsInstance(plugin,SoloSpeculator)
        model=Model()
        req=NS(req_id='t',num_computed_tokens=0,mm_features=[],sampling_params=NS(temperature=0),
               prompt_token_ids=[3,4,5],prefill_token_ids=[3,4,5])
        def propose(n):
            return plugin.propose(NS(num_reqs=1),None,None,None,None,torch.tensor([n]),None,None,None,None,None)
        with patch('vllm_ascend.worker.v2.spec_decode.solospec.native_speculator.Adapter',return_value=object()):
            with plugin.bind(model,'unused'):
                plugin.worker.mask_id=47
                for _ in range(2):
                    plugin.add_request(0,req)
                    for ids,n,gold in [([3,4,5],1,[4,5,6]),([6,4,5,6],1,[5,6,7]),
                                       ([7,5,6,7],2,[7,8,9]),([8,7,8,9],4,[11,12,13])]:
                        h=model(input_ids=torch.tensor(ids),positions=torch.arange(len(ids)))
                        self.assertEqual(len(h),len(ids))
                        self.assertEqual(propose(n).tolist(),[gold])
                    self.assertEqual(plugin.worker.prefix,10)
                    plugin.on_requests_finished({'t'})
                    self.assertEqual(plugin.worker.prefix,0)
        self.assertFalse(model._forward_pre_hooks or model._forward_hooks)

    def test_prompt_gdn(self):
        torch.manual_seed(22)
        def lin(n):
            layer = nn.Linear(4,n,bias=False)
            return lambda x: (layer(x),)
        a=NS(in_proj_qkvz=lin(16), in_proj_ba=lin(4), split_ba=lambda x:x.chunk(2,-1),
             key_dim=4,value_dim=4,A_log=torch.zeros(2),dt_bias=torch.zeros(2),
             conv1d=NS(weight=torch.randn(12,1,4)),num_v_heads=2,head_v_dim=2,head_k_dim=2,
             norm=lambda t,z:t*torch.sigmoid(z),out_proj=lin(4))
        w=NativePackedWorker(Model(),NS(project=lambda i,name,x,y,start:y),"paper",paired=False)
        w.scan_fn=reference_scan
        for n in [1,2,4,14]:
            w.reset()
            w.layout=NativeLayout(n,POLICIES["paper"],True)
            x=torch.randn(n+8,4)
            x[n]=x[n-1]
            y=w.gdn(0,a,x)
            self.assertTrue(torch.allclose(y[n],y[n-1],atol=1e-6))
            _,lane,h=w.staged[0]
            w.cache[0]=(lane[n:n+3],h[n-1])
            w.layout=NativeLayout(4,POLICIES["paper"],False)
            x=torch.randn(12,4)
            x[4]=x[0]
            y=w.gdn(0,a,x)
            self.assertTrue(torch.allclose(y[4],y[0],atol=1e-6))
            x[5:]+=15
            self.assertTrue(torch.equal(y[:4],w.gdn(0,a,x)[:4]))

if __name__=="__main__":unittest.main()
