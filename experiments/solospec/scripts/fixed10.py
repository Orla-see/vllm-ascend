import json
from pathlib import Path

D = Path("datasets/phase9")


def wrap(p):
    return "<|im_start|>user\n" + p + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def useful(ids):
    return next((j for j, t in enumerate(ids) if t in (248044, 248046)), len(ids))


def suite(reference=False):
    c = json.loads((D / "manifests/chitu_request.json").read_text())
    g = json.loads((D / "manifests/gsm8k-1024.json").read_text())
    return [wrap(c["prompt"])] + [wrap(g["prefix"] + r["question"]) for r in g["records"][:8]], (
        [1024] + [128] * 8
        if reference
        else [useful(r["output"]) for r in json.loads(Path("results/p10f_ar.json").read_text())["samples"]]
    )


def train_prompts():
    t = [json.loads(s) for s in (D / "gsm8k/train.jsonl").read_text().splitlines()]
    held = {json.loads(s)["question"].strip() for s in (D / "gsm8k/test.jsonl").read_text().splitlines()}
    return [
        wrap("Question: " + x["question"].strip() + "\nAnswer:")
        for x in t[100:200]
        if x["question"].strip() not in held
    ]
