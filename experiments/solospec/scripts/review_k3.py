"""Recompute metrics from the engine samples; independent of model runtime."""
import json
import sys
from pathlib import Path

label = sys.argv[1] if len(sys.argv)>1 else "k3"
base = Path("results")
records={}
for method in ("ar","mtp","solo"):
    obj=json.loads((base/f"{label}_{method}.json").read_text())
    for row in obj["samples"]:
        records.setdefault(row["mode"],[]).append(row)
ref={(r["rep"],r["prompt_index"]):r for r in records["ar"]}
def aggregate(rows):
    steps=sum(r["steps"] for r in rows)
    time=sum(r["sec"] for r in rows)
    tokens=sum(len(r["output"])-1 for r in rows)
    return tokens/time,tokens/steps,1000*time/steps,steps
ar=aggregate(records["ar"])[0]
mtp=aggregate(records["mtp"])[0]
print("| 路径 | tok/s | 相对 AR | 相对 MTP | 每步提交 | ms/步 | 解码步数 | 三条提示的步数（每轮） |")
print("|---|---:|---:|---:|---:|---:|---:|---|")
for mode, rows in records.items():
    assert len(rows)==len(ref) and {(r["rep"],r["prompt_index"]) for r in rows}==set(ref)
    for r in rows:
        gold=ref[(r["rep"],r["prompt_index"])]
        assert r["ids"]==gold["ids"] and r["output"]==gold["output"] and r["steps"]>0
        if mode not in ("ar","mtp"):
            trace=r["trace"]
            assert len(trace)==1+r["steps"] and trace[0]==[True,len(r["ids"]),len(r["ids"])]
            assert all(not p and 1<=n<=v<=4 for p,v,n in trace[1:])
            assert sum(x[2] for x in trace[1:])>=len(r["output"])-1
    speed,al,ms,n=aggregate(rows)
    profile=" / ".join(",".join(map(str,sorted({r["steps"] for r in rows if r["prompt_index"]==j})))
                    for j in sorted({r["prompt_index"] for r in rows}))
    print(f"| {mode} | {speed:.2f} | {speed/ar:.2f}× | {speed/mtp:.2f}× | {al:.2f} | {ms:.2f} | {n} | {profile} |")
