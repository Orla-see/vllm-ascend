"""CPU unit tests for native prefix selection and draft alignment."""
from types import SimpleNamespace as NS
from unittest import TestCase
import torch
from vllm_ascend.worker.v2.spec_decode.solospec.native_packed import NativeLayout,POLICIES
from vllm_ascend.worker.v2.spec_decode.solospec.fast_state import FastWorker
from vllm_ascend.worker.v2.spec_decode.solospec.graph_state import freeze,inputs

def meta(n):
    cm=NS(cache_indices=torch.tensor([2]),num_accepted_tokens=torch.tensor([n]),query_start_loc=torch.tensor([0,4]))
    return NS(num_spec_decodes=1,spec_state_indices_tensor=torch.tensor([[2,5,1,3]]),
              spec_decode_metadata=NS(spec_causal_conv1d=cm,actual_seq_lengths=torch.tensor([0,4])))

class TestState(TestCase):
    def worker(self):
        w=object.__new__(FastWorker)
        w.layout=NativeLayout(4,POLICIES["no_v_on"],False)
        w.model=NS(compute_logits=lambda x:x*100)
        w.net=NS(layers=[])
        w.reset()
        w.finished_layers=0
        w.mask_id=31
        w.seen={('gdn',False)}
        w.indices={}
        return w

    def test_checkpoint(self):
        c=torch.arange(6*6*2).view(6,6,2)
        h=torch.arange(6*8).view(6,2,2,2)
        for n in range(1,5):
            w=self.worker()
            w.prev=n
            cv,ss=w.seed(NS(kv_cache=(c,h)),meta(n))
            self.assertTrue(torch.equal(cv,c[2,n-1:n+2]))
            self.assertTrue(torch.equal(ss,h[[2,5,1,3][n-1]]))
            w.indices.clear()
            with self.assertRaises(ValueError):
                w.seed(NS(kv_cache=(c,h)),meta(n%4+1))

    def test_positions(self):
        for n in range(1,5):
            for mode in ('none','draft','hybrid','verifier'):
                w=self.worker()
                w.strategy=mode
                w.split_hidden(torch.eye(32)[:12])
                self.assertEqual(w.finish(n).tolist(),[[n+5,n+6,n+7]])
                self.assertEqual(w.prefix,n)
                self.assertFalse(w.cache or w.staged)
                if mode in ('hybrid','verifier') and n<4:
                    self.assertEqual(w.distribution[0][:4-n,0].tolist(),list(range(n,4)))

    def test_static_graph_inputs(self):
        live=meta(2)
        snap=freeze(live)
        for a,b in zip(inputs(snap),inputs(live)):
            self.assertNotEqual(a.data_ptr(),b.data_ptr())
            self.assertTrue(torch.equal(a,b))
            b.zero_()
            self.assertFalse(torch.equal(a,b))
