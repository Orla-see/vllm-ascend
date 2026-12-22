"""Run as python -m unittest discover -s tests on the Ascend checkout or the exported folder."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import torch
from safetensors.torch import save_file

try:
    from solospec.adapter import Adapter
    from solospec.schedule import Layout, decode, select
except ImportError:
    from vllm_ascend.worker.v2.spec_decode.solospec.adapter import Adapter
    from vllm_ascend.worker.v2.spec_decode.solospec.schedule import Layout, decode, select


class Fake:
    mask_id = 31
    calls = 0

    def __init__(self, bad):
        self.bad = bad
        self.seen = []

    def forward(self, ids, layout, state):
        self.calls += 1
        self.seen.append(ids)
        result = torch.zeros(layout.length, 32)
        for j in range(layout.verify):
            result[j, (ids[j] + 1) % 30] = 10
        for j in range(1, layout.draft):
            result[layout.verify + j, (ids[0] + j + int(self.bad)) % 30] = 10
        return result

    def commit(self, c):
        assert c > 0


class TestSolo(unittest.TestCase):
    def test_visibility(self):
        layout = Layout(3, 4)
        self.assertEqual(layout.positions(5, "cpu").tolist(), [5, 6, 7, 5, 6, 7, 8])
        mask = layout.visible(2, "cpu")
        self.assertTrue(mask[:, :2].all())
        self.assertEqual(
            mask[:, 2:].int().tolist(),
            [
                [1, 0, 0, 0, 0, 0, 0],
                [1, 1, 0, 0, 0, 0, 0],
                [1, 1, 1, 0, 0, 0, 0],
                [0, 0, 0, 1, 0, 0, 0],
                *([[1, 1, 1, 0, 1, 1, 1]] * 3),
            ],
        )
        isolated = Layout(3, 4, True)
        self.assertEqual(isolated.lora_start, 3)
        self.assertFalse(isolated.visible(0, "cpu")[3:, :3].any())
        self.assertTrue(isolated.visible(0, "cpu")[3:, 3:].all())
        self.assertTrue(Layout(0, 4).visible(0, "cpu").all())
        self.assertTrue(Layout(1, 8).visible(0, "cpu")[2:, 0].all())

    def test_acceptance(self):
        for a in range(4):
            proposals = [1, 2, 3]
            heads = proposals[:a] + [9] * (4 - a)
            self.assertEqual(select(proposals, heads, 10, ()), (proposals[:a] + [9], a, None))
        self.assertEqual(select([1, 2, 3], [1, 2, 3, 4], 3, {2}), ([1, 2], 3, "stop"))
        self.assertEqual(select([1, 2, 3], [1, 2, 3, 4], 2, ()), ([1, 2], 3, "length"))

    def test_realign(self):
        for mode in ("ar", "one", "two", "isolated"):
            for bad in (False, True):
                m = Fake(bad)
                output, trace = decode(m, 0, 17, mode)
                self.assertEqual(output, list(range(1, 18)))
                self.assertEqual(m.calls, (2 if mode == "two" else 1) * len(trace))
                if mode == "one" and not bad:
                    self.assertEqual(m.seen[:3], [[0], [1, 2, 3, 4], [5, 6, 7, 8]])
                self.assertEqual(decode(Fake(bad), 0, 15, mode, stops={6})[0], list(range(1, 7)))

    def test_rank336(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            shapes = dict(q_proj=(6, 8), k_proj=(6, 2), v_proj=(6, 2), o_proj=(4, 6), out_proj=(8, 6))
            weights = {}
            for name, (ni, no) in shapes.items():
                prefix = "layers.1.linear_attn." if name == "out_proj" else "layers.0.self_attn."
                for side, shape in (("A", (336, ni)), ("B", (no, 336))):
                    weights[prefix + name + ".lora_" + side + ".weight"] = torch.ones(shape)
            save_file(weights, str(p / "adapter_model.safetensors"))
            (p / "adapter_config.json").write_text(json.dumps(dict(r=336, lora_alpha=336, target_modules=list(shapes))))
            layers = [
                NS(self_attn=NS(q_size=4, kv_size=2, o_proj=NS(weight=torch.ones(6, 4)))),
                NS(linear_attn=NS(value_dim=8, out_proj=NS(weight=torch.ones(6, 8)))),
            ]
            peft = Adapter(p, layers, "cpu", torch.float32)
            y = peft.qkv(0, layers[0].self_attn, torch.ones(5, 6), torch.zeros(5, 12), 3)
            self.assertTrue((y[:3] == 0).all())
            self.assertTrue((y[3:] == 6 * 336).all())


if __name__ == "__main__":
    unittest.main()
