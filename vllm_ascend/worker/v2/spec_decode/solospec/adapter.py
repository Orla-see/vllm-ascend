"""PEFT factors for Qwen3.8. Validate module coverage before any model mutation."""

import json
import re
from pathlib import Path

import torch.nn.functional as F
from safetensors.torch import load_file


class Adapter:
    def __init__(self, root, layers, device, dtype):
        root = Path(root)
        cfg = json.loads((root / "adapter_config.json").read_text())
        self.rank = int(cfg["r"])
        if self.rank < 1 or any(cfg.get(k) for k in ("use_rslora", "use_dora", "rank_pattern", "alpha_pattern")):
            raise ValueError("Expected uniform, conventional LoRA factors")
        self.scale = cfg["lora_alpha"] / self.rank
        modules = set(cfg["target_modules"])
        extra = {"q_proj", "k_proj", "v_proj"}
        base = {"o_proj", "out_proj"}
        if modules != base and modules != base | extra:
            raise ValueError(f"Unsupported target modules {modules}")
        expected = {}
        for i, block in enumerate(layers):
            if hasattr(block, "linear_attn"):
                attn = block.linear_attn
                expected[i, "out_proj"] = (attn.value_dim, attn.out_proj.weight.shape[0])
            else:
                attn = block.self_attn
                hidden = attn.o_proj.weight.shape[0]
                expected[i, "o_proj"] = (attn.q_size, hidden)
                if modules & extra:
                    for name in extra:
                        out = 2 * attn.q_size if name == "q_proj" else attn.kv_size
                        expected[i, name] = (hidden, out)
        raw = load_file(str(root / "adapter_model.safetensors"))
        tensors = {}
        for name, value in raw.items():
            match = re.search(
                r"(?:^|\.)layers\.(\d+)\.(?:linear_attn|self_attn)\.(\w+)\.lora_([AB])(?:\.default)?\.weight$", name
            )
            if match is None:
                raise ValueError(name)
            layer, target, side = match.groups()
            key = int(layer), target, side
            if key in tensors or key[:2] not in expected:
                raise ValueError(f"Unknown or duplicate {key}")
            tensors[key] = value
        self.factors = {}
        for (i, name), (n_in, n_out) in expected.items():
            a, b = tensors[i, name, "A"], tensors[i, name, "B"]
            if a.shape != (self.rank, n_in) or b.shape != (n_out, self.rank):
                raise ValueError(f"Incompatible factor shapes: {i}, {name}, {a.shape}, {b.shape}")
            self.factors[i, name] = (a.to(device=device, dtype=dtype), b.to(device=device, dtype=dtype))

    def project(self, i, name, x, y, start):
        if start == len(x) or (i, name) not in self.factors:
            return y
        a, b = self.factors[i, name]
        delta = F.linear(F.linear(x[start:], a), b)
        y[start:] = y[start:] + self.scale * delta
        return y

    def qkv(self, i, layer, x, y, start):
        if (i, "q_proj") in self.factors and start < len(x):
            parts = y.split([2 * layer.q_size, layer.kv_size, layer.kv_size], -1)
            for name, part in zip(("q_proj", "k_proj", "v_proj"), parts):
                self.project(i, name, x, part, start)
        return y
