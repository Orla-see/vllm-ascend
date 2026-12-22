import json
from pathlib import Path
D=Path("datasets/phase9")
def suite():
    c=json.loads((D/"manifests/chitu_request.json").read_text())
    g=json.loads((D/"manifests/gsm8k-1024.json").read_text())
    return [c["prompt"]]+[g["prefix"]+r["question"] for r in g["records"][:8]],[1024]+[128]*8
def train_prompts():
    t=[json.loads(s) for s in (D/"gsm8k/train.jsonl").read_text().splitlines()]
    held={json.loads(s)["question"].strip() for s in (D/"gsm8k/test.jsonl").read_text().splitlines()}
    return ["Question: "+x["question"].strip()+"\nAnswer:" for x in t[100:200] if x["question"].strip() not in held]
