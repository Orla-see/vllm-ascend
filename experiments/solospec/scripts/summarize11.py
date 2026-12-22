"""Both variants must independently match AR. Repeated measurements reuse prompts."""

from compare11 import main, read, root
from overlap11 import main as compare_prefixes
import csv, sys


def summarize(extra="p11f"):
    stats = {}
    for label in ("p11b", extra):
        if not label:
            continue
        main(label)
        compare_prefixes(label)
        stats[label] = read(label + "_metrics")
        q = read(label + "_tree")["calibration"]
        assert q["dup"] and all(d[1] == 0 for d in q["dup"].values())
        assert q["reverse"]["output"] == read("p11s_ar")["samples"][0]["output"][:96]
        print(label, "reverse checks", sum(h[0] for h in q["reverse"]["hits"]))
    if extra:
        orig = read("p11b_tree")["samples"]
        new = read(extra + "_tree")["samples"]
        assert len(orig) == len(new) == 18
        for u, v in zip(orig, new):
            for key in ("rep", "prompt_index", "output", "counts", "hits", "events"):
                assert u[key] == v[key], (key, u["prompt_index"])
    table = stats["p11b"]
    lines = []
    for key, group in table.items():
        typ, rep = key.split("/")
        if extra:
            group["optimized"] = stats[extra][key]["tree"]
        for name, x in group.items():
            assert x["equal"] == x["requests"], (key, name)
            lines.append(dict(dataset=typ, round=rep, method=name, **x))
    with (root / "summary11.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(lines[0]))
        w.writeheader()
        w.writerows(lines)
    import json

    (root / "summary11.json").write_text(json.dumps(table, indent=1))
    for name in group:
        print(
            name,
            "wins",
            sum(table[f"{j}/both"][name]["vs_chain"] > 1 for j in range(9)),
            sum(table[f"{j}/both"][name]["vs_ds"] > 1 for j in range(9)),
        )


if __name__ == "__main__":
    summarize(*sys.argv[1:])
