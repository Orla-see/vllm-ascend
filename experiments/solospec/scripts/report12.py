from pathlib import Path
import csv,json,sys
root=Path(__file__).resolve().parents[1]/'results'
def read(name):
    return json.loads((root/(name+'.json')).read_text())
ar=read(sys.argv[1])
rows=[]
for label in sys.argv[1:]:
    data=read(label)
    if len(data)==7:
        for indices in [[0],[1],[0,1]]:
            batch=sum(data[i]["full_sec"] for i in indices)
            serial=sum(4*data[2]["full_sec"] if i==0 else sum(t['full_sec'] for t in data[3:]) for i in indices)
            ref=sum(ar[i]["full_sec"] for i in indices)
            print('TOTAL',label,indices,'tps,BS1,scale,AR',*(round(z,3) for z in (508*len(indices)/batch,508*len(indices)/serial,serial/batch,ref/batch)))
    for i,x in enumerate(data):
        keys=x["js"]
        b=len(keys)
        assert keys==ar[i]["js"] and x["n"]==128
        if 'inputs' in x:assert x['inputs']==ar[i]['inputs']
        diffs=[next((j+1 for j,(a,c) in enumerate(zip(y,z)) if a!=c),0) for y,z in zip(x["output"],ar[i]["output"])]
        assert all(len(y)==128 for y in x["output"])
        log=x["log"]
        steps=x['steps']
        assert len(log)>steps and all(row[0]==b for row in log[:steps+1])
        n=127*b
        full=n/x["full_sec"]
        tokens=n if label.startswith('ar') else x["tokens"]
        top=tokens/x["sec"]
        k=0 if label.startswith('ar') else 5 if label.startswith("ds") else 10
        acc=None
        if k:
            assert all(len(t[2])==b and 1<=min(t[2])<=max(t[2])<=k+1 for t in log[1:steps+1])
            acc=100*sum(sum(t[2])-b for t in log[1:steps+1])/(steps*b*k)
        result=dict(label=label,bs=b,inputs=str(keys),first_mismatch=str(diffs),steps=steps,ms=1000*x["sec"]/steps,accept_pct=acc,al=tokens/steps/b,steady_tps=top,per_req=top/b,full_tps=full,speedup=ar[i]["full_sec"]/x["full_sec"],total_ms=x["full_sec"]*1000)
        print(*(round(y,3) if isinstance(y,float) else y for y in result.values()))
        rows.append(result)
with (root/"bs4.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
