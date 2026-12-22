"""Qwen3.8-27B TP1 K10: 33 logical rows, split normalization, two six-query reads."""

from copy import copy
from unittest.mock import patch
from .norm10 import NormalizedWorker


class AlignedWorker(NormalizedWorker):
    def install_query_probe(self, impl):
        # Only replace the attention calculation. The native caller has already updated KV.
        old = impl.forward_fused_infer_attention

        def attend(query, key, value, attn_metadata, output, kv_cache=None):
            m = attn_metadata
            if self.layout.prompt:
                return old(query, key, value, m, output, kv_cache)
            if m.num_actual_tokens != 11 or len(m.seq_lens_list) != 1:
                raise RuntimeError("Expected one verification request with P and 10 draft tokens")
            # Each call uses the same full block table with a different causal end.
            # Query index 5 is recomputed. Its second result replaces the first in-place.
            for lo in (0, 5):
                end = lo + 6
                view = copy(m)
                view.num_actual_tokens = view.num_decode_tokens = view.max_query_len = 6
                view.actual_seq_lengths_q = [6]
                view.seq_lens_list = [m.seq_lens_list[0] - (11 - end)]
                old(
                    query[lo:end],
                    key[lo:end] if key is not None else None,
                    value[lo:end] if value is not None else None,
                    view,
                    output[lo:end],
                    kv_cache,
                )
            return output

        self.stack.enter_context(patch.object(impl, "forward_fused_infer_attention", attend))
