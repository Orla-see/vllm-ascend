"""Separate same-prefix decisions from differences in the forward schedule."""

from pathlib import Path

root = Path(__file__).resolve().parents[1] / "results"


def read(name):
    return json.loads((root / (name + ".json")).read_text())


import json, sys
from collections import Counter


def decisions(row):
    pos = 1
    pairs = {}
    for j, n in enumerate(row["counts"]):
        pairs[pos] = (n, row["events"][j][2], row.get("hits", [])[j] if row.get("hits") else None)
        pos += n
    return pairs


def main(label):
    chain = read("p11c_chain")["samples"]
    tree = read(label + "_tree")["samples"]
    verified = read("p10s_ar")["samples"]
    per = []
    for r in tree:
        i = r["prompt_index"]
        c = next(z for z in chain if z["prompt_index"] == i and z["rep"] == r["rep"])
        assert r["output"] == c["output"] == verified[i]["output"]
        a, b = decisions(c), decisions(r)
        both = sorted(a.keys() & b.keys())
        summary = Counter()
        for j in both:
            p, miss, _ = a[j]
            q, off, (branch, n, primary, alt, bonus, ten) = b[j]
            summary.update(
                common=1,
                chain=int(p > 1),
                tree=int(q > 1),
                both_missed=int(p == 1 and q == 1),
                main=int(q > 1 and not branch),
                branch=branch,
                recovered=int(p == 1 and q > 1),
                recovered_alt=int(p == 1 and branch == 1),
                loss=int(p > 1 and q == 1),
                advance_chain=min(p, len(c["output"]) - j),
                advance_tree=min(q, len(c["output"]) - j),
                both_off=int(miss and off),
                chain_off_hit=int(miss and off and p > 1),
                tree_off_hit=int(miss and off and q > 1),
            )
        per.append(dict(rep=r["rep"], i=i, summary=dict(summary)))
    stats = {}
    for rep in (0, 1):
        for name, indices in (("all", range(9)), ("chitu", [0]), ("gsm", range(1, 9))):
            s = Counter()
            for r in per:
                if r["rep"] == rep and r["i"] in indices:
                    s.update(r["summary"])
            stats[f"{name}/{rep}"] = dict(s)
            if rep == 0:
                print(name, dict(s))
    (root / (label + "_overlap.json")).write_text(json.dumps(dict(summary=stats, requests=per), indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
