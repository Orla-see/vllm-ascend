"""Fixed K10 runner. The verifier and private lane normalize their own rows."""

import torch
from .strict10 import SerialWorker


class NormalizedWorker(SerialWorker):
    def install_query_probe(self, impl):
        # Keep the native verifier attention unchanged.
        pass

    def __enter__(self):
        super().__enter__()
        norms = [
            n for layer in self.net.layers for n in (layer.input_layernorm, layer.post_attention_layernorm)
        ]
        norms.append(self.net.norm)
        for norm in norms:

            def forward(x, residual=None, fn=norm.forward):
                n = self.layout.verify
                assert len(x) == n + 22
                if residual is None:
                    return torch.cat((fn(x[:n]), fn(x[n:])))
                left, lr = fn(x[:n], residual[:n])
                right, rr = fn(x[n:], residual[n:])
                return torch.cat((left, right)), torch.cat((lr, rr))

            self.replace_forward(norm, forward)
        return self
