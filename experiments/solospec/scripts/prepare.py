import json
from pathlib import Path
from fixed10 import D
def load(name,n):
    with (D/'gsm8k'/(name+'.jsonl')).open(encoding='utf8') as f:
        return [json.loads(next(f)) for _ in range(n)]
def prompt(q):
    return "Question: "+q["question"].strip()+"\nAnswer:"
def save(name,data):
    out=D/'manifests'/name
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
for path in ['runtime','results','weights','logs']:
    Path(path).mkdir(exist_ok=True)
prefix=''.join(prompt(q)+' '+q['answer'].strip()+'\n\n' for q in load('train',7))
save('gsm8k-1024.json',dict(prefix=prefix,records=[dict(question=prompt(q),test_index=i) for i,q in enumerate(load('test',8))]))
save('chitu_request.json',{'id': 'chitu-recitation', 'prompt': '请完整背诵《滕王阁序》《出师表》《岳阳楼记》《兰亭集序》全文，每篇标明标题和作者。', 'tokens': 33, 'max_new_tokens': 4096, 'source': 'https://github.com/thu-pacman/chitu/blob/public-main/docs/zh/LOW_LATENCY_INFER_ON_950.md', 'sha256': 'de00752c3b7e7afb826c14bd6bacf80e292a8334d76b15daacb17accef17a0a3'})
