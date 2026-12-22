"""Same-prompt comparisons. Only include requests matching the entire AR prefix."""

from audit10 import read, metrics, audit, root
from collections import defaultdict
import json


def build(key):
    gold = read("p10f_ar")["samples"]
    one = [r for r in read(key)["samples"] if not r["mode"].startswith("dev")]
    ds = read("p10c_dspark")["samples"]
    ar = read("p10s_ar")["samples"]
    for r in ar:
        r.update(mode="ar", counts=[1] * r["steps"])
    assert len(one) == 27 and len(ar) == 9 and len(ds) == 18
    by = defaultdict(list)
    for r in one + ds + ar:
        k = {"ar": 0, "dspark": 5}.get(r["mode"], 10)
        audit(r, k, gold)
        by[r["mode"]].append(r)
    good = set(range(9))
    for name, rows in by.items():
        assert sorted(r["prompt_index"] for r in rows) == sorted(
            list(range(9)) * (2 if name == "dspark" else 1)
        )
        good -= {r["prompt_index"] for r in rows if not r["match"]}

    def stats(ids):
        def sub(m):
            return [r for r in by[m] if r["prompt_index"] in ids]

        result = {}
        for m in by:
            rs = sub(m)
            x = metrics(rs, {"ar": 0, "dspark": 5}.get(m, 10))
            changes = [v for r in rs for v in r.get("changes", [])]
            x.update(changes=len(changes), fixed=sum(v[2] for v in changes), broken=sum(v[1] for v in changes))
            result[m] = x
        for m, x in result.items():
            x.update(vs_ar=x["tps"] / result["ar"]["tps"], vs_ds=x["tps"] / result["dspark"]["tps"])
        return result

    single = {i: stats([i]) for i in sorted(good)}
    groups = {}
    for name, ids in [("all", good), ("gsm", good - {0}), ("chitu", good & {0})]:
        if not ids:
            continue
        scores = stats(ids)
        for m, x in scores.items():
            x["wins"] = sum(single[i][m]["vs_ds"] > 1 for i in ids)
            x["required_al"] = scores["dspark"]["tps"] * x["ms"] / 1000
        groups[name] = scores
    print(key, sorted(good))
    for name, values in groups.items():
        for m, x in values.items():
            print(name, m, *[x[k] for k in ("steps", "ms", "al", "tps", "tail_pct", "miss_pct", "wins")])
    return dict(selected=sorted(good), groups=groups, single=single)


if __name__ == "__main__":
    rows = {
        f: build(f)
        for f in ["p10h_train", "p10r_eval", "p10z_eval", "p10w_eval", "p10g_eval", "p10t_eval"]
        if (root / (f + ".json")).exists()
    }
    (root / "paired10.json").write_text(json.dumps(rows, indent=1))
