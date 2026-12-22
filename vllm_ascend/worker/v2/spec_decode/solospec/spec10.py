"""Explicit opt-in to the Ascend MRV2 custom speculator interface, eager TP1 only."""

from contextlib import contextmanager
import torch
from vllm.v1.worker.gpu.spec_decode.speculator import BaseSpeculator
from vllm.v1.worker.gpu.spec_decode.speculator_config import (
    SpeculatorConfig,
    register_speculative_method,
    get_custom_speculator_config_class,
)
from .adapter import Adapter
from .native_packed import NativePackedWorker


class SoloSpecConfig(SpeculatorConfig):
    speculator_class = __name__ + ".SoloSpeculator"


def register():
    prev = get_custom_speculator_config_class("solo10")
    if prev is None:
        register_speculative_method("solo10", SoloSpecConfig)
    elif prev is not SoloSpecConfig:
        raise ValueError("solospec is already registered to a different implementation")


class SoloSpeculator(BaseSpeculator):
    def __init__(self, vllm_config, device):
        self.device = device
        self.worker = None
        self.active = None
        self.stats = []
        self.ready = False
        sc = vllm_config.scheduler_config
        if (
            not vllm_config.model_config.enforce_eager
            or vllm_config.parallel_config.world_size != 1
            or sc.max_num_seqs != 1
            or sc.async_scheduling
            or vllm_config.cache_config.enable_prefix_caching
            or vllm_config.speculative_config.num_speculative_tokens != 10
        ):
            raise ValueError(
                "SoloSpec prototype requires eager TP1/PP1, synchronous single request, no prefix cache, K=10"
            )

    def init_cudagraph_manager(self, cudagraph_mode):
        pass

    def capture(self):
        raise RuntimeError("SoloSpec benchmark is eager only")

    @contextmanager
    def bind(self, model, adapter_dir, policy="paper", paired=True, *, worker_cls=None):
        if self.worker is not None:
            raise RuntimeError("worker already bound")
        lm = getattr(model, "language_model", model)
        weight = lm.model.embed_tokens.weight
        adapter = Adapter(adapter_dir, lm.model.layers, weight.device, weight.dtype)
        cls = NativePackedWorker if worker_cls is None else worker_cls
        with cls(model, adapter, policy, paired) as worker:
            self.worker = worker
            try:
                worker.stack.callback(model.register_forward_pre_hook(self._pre, with_kwargs=True).remove)
                worker.stack.callback(model.register_forward_hook(self._post).remove)
                yield self
            finally:
                self.worker = self.active = None
                self.ready = False

    def add_request(self, req_index, new_req_data):
        r = new_req_data
        if self.worker is None:
            raise RuntimeError("use bind() around generate()")
        if (
            self.active is not None
            or r.num_computed_tokens
            or r.mm_features
            or r.sampling_params is None
            or r.sampling_params.temperature != 0
            or not r.prompt_token_ids
            or r.prefill_token_ids != r.prompt_token_ids
            or len(r.prompt_token_ids) > 1800
        ):
            raise ValueError("requires a fresh greedy text request with 1..1800 prompt tokens")
        if hasattr(self.worker, "finish_device") and (
            r.sampling_params.max_tokens is None
            or len(r.prompt_token_ids) + r.sampling_params.max_tokens > 2016
        ):
            raise ValueError("device window requires prompt + output <= 2016")
        if not hasattr(self.worker, "finish_device"):
            raise ValueError("WideWorker required")
        self.active = r.req_id
        self.prompt_len = len(r.prompt_token_ids)
        self.worker.reset()
        self.worker.prompt_ids = r.prompt_token_ids
        self.ready = False
        self.stats = []

    def on_requests_finished(self, finished_req_ids):
        if self.active in finished_req_ids:
            self.active = None
            self.worker.reset()
            self.ready = False

    def _pre(self, model, args, kw):
        if self.active is None or args or self.ready or kw.get("intermediate_tensors") is not None:
            raise RuntimeError("unexpected concurrent, replayed or pipelined forward")
        ids = kw.get("input_ids")
        emb = kw.get("inputs_embeds")
        if (emb is None and (ids is None or ids.ndim != 1)) or (emb is not None and emb.ndim != 2):
            raise ValueError("expected flat text input_ids or embedded text rows")
        prompt = self.worker.calls == 0
        n = len(emb) if emb is not None else len(ids)
        if prompt and n != self.prompt_len:
            raise ValueError("split or padded prompt")
        x, pos = self.worker.begin(ids, prompt, emb)
        return args, dict(kw, input_ids=None, positions=pos, inputs_embeds=x)

    def _post(self, model, args, hidden):
        result = self.worker.split_hidden(hidden)
        self.ready = True
        return result

    def propose(
        self,
        input_batch,
        attn_metadata,
        slot_mappings,
        last_hidden_states,
        aux_hidden_states,
        num_sampled,
        num_rejected,
        last_sampled,
        next_prefill_tokens,
        temperature,
        seeds,
        dp_sync_state=None,
        dummy_run=False,
        skip_attn_for_dummy_run=False,
        mm_inputs=None,
        is_profile=False,
        num_speculative_tokens=None,
    ):
        if dummy_run or is_profile:
            return torch.zeros((input_batch.num_reqs, 10), device=self.device, dtype=torch.long)
        if not self.ready or input_batch.num_reqs != 1 or self.active is None:
            raise RuntimeError("missing packed target forward")
        layout = self.worker.layout
        # MRV2 keeps the final sample pending. For each accepted candidate
        # plus the pending input, commit one row from the verifier only.
        if hasattr(self.worker, "finish_device"):
            proposal, event = self.worker.finish_device(num_sampled, last_sampled)
            self.stats.append((layout.prompt, layout.verify, event))
            self.ready = False
            return proposal
        raise RuntimeError("missing device selector")
