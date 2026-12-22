"""Prompt-level validation of AR equivalence, actual acceptance, effective AL and tail reach."""

import json, csv, itertools
from pathlib import Path
from collections import defaultdict

root = Path(__file__).resolve().parents[1] / "results"


def read(file):
    return json.loads((root / (file + ".json")).read_text())


def useful(ids):
    return next((j for j, t in enumerate(ids) if t in (248044, 248046)), len(ids))


def metrics(rows, k):
    ids = [v for r in rows for v in r["counts"]]
    steps = len(ids)
    time = sum(r["sec"] for r in rows)
    tokens = sum(len(r["output"]) - 1 for r in rows)
    tail = sum(max(0, v - 6) for v in ids)
    reached = sum(v >= 6 for v in ids)
    pairs = [(e, v) for r in rows if "events" in r for e, v in zip(r["events"][:-1], r["counts"]) if e[2]]
    mh = sum(v >= 2 for e, v in pairs)
    coverage = [
        r["output"][pos] in e[5:]
        for r in rows
        if "events" in r
        for e, pos in zip(r["events"][:-1], itertools.accumulate([1] + r["counts"]))
        if len(e) > 3 and e[2]
    ]
    return dict(
        covered=sum(coverage) if coverage else None,
        requests=len(rows),
        ar=sum(r.get("match", False) for r in rows),
        tokens=tokens,
        steps=steps,
        sec=round(time, 6),
        tps=round(tokens / time, 3),
        ms=round(time * 1000 / steps, 4),
        al=round(tokens / steps, 4),
        first=round(sum(v > 1 for v in ids) * 100 / steps, 2),
        accept=round((sum(ids) - steps) * 100 / (k * steps), 2) if k else None,
        miss=len(pairs),
        mh=mh,
        miss_pct=round(mh * 100 / len(pairs), 2) if pairs else None,
        tail=tail if k == 10 else None,
        reach=reached if k == 10 else None,
        tail_pct=round(100 * tail / (5 * reached), 2) if k == 10 and reached else None,
        full=sum(v == k + 1 for v in ids),
        **{f"D{i}": sum(v > i for v in ids) if k >= i else None for i in range(1, 11)},
    )


def audit(r, k, ar):
    gold = ar[r["prompt_index"]]
    assert r["ids"] == gold["ids"]
    output = r["output"]
    n = useful(gold["output"])
    assert len(output) == n
    r["first_diff"] = next((i + 1 for i, (x, y) in enumerate(zip(output, gold["output"])) if x != y), None)
    r["match"] = r["first_diff"] is None
    ns = r["counts"]
    assert len(ns) == r["steps"] and sum(ns[:-1]) < n - 1 <= sum(ns) and all(1 <= s <= k + 1 for s in ns)
    if k == 10:
        es = r["events"]
        assert len(es) == len(ns) + 1 and [e[0] for e in es[1:]] == ns and all(1 <= e[1] <= 11 for e in es)
        changes = []
        pos = 1
        for e, s in zip(es, ns):
            if len(e) > 3:
                assert (e[4] == output[pos]) == (s > 1) and e[3] == e[5] and e[4] in e[5:]
                assert e[2] or e[3] == e[4]
                if e[3] != e[4]:
                    changes.append((pos, e[3] == output[pos], e[4] == output[pos]))
            pos += s
        r["changes"] = changes


def main():
    ar = read("p10f_ar")["samples"]
    assert len(ar) == 9
    groups = defaultdict(list)
    aggregate = defaultdict(list)
    lines = []
    for path in sorted(root.glob("*.json")):
        if path.stem not in (
            "p10h_train",
            "p10r_eval",
            "p10z_eval",
            "p10w_eval",
            "p10g_eval",
            "p10t_eval",
            "p10v_confirm",
            "p10c_dspark",
            "p10s_ar",
        ):
            continue
        for r in read(path.stem)["samples"]:
            if path.stem == "p10s_ar":
                r.update(mode="ar", counts=[1] * r["steps"])
            m = r["mode"]
            if m.startswith("dev"):
                continue
            k = {"dspark": 5, "ar": 0}.get(m, 10)
            audit(r, k, ar)
            name = path.stem + "-" + str(r.get("rep", 0))
            j = r["prompt_index"]
            groups[name, m].append(r)
            aggregate[
                {
                    "p10h_train": "initial-",
                    "p10r_eval": "strict-",
                    "p10z_eval": "norm-",
                    "p10w_eval": "fast-",
                    "p10g_eval": "query-",
                    "p10t_eval": "tile-",
                    "p10v_confirm": "confirm-",
                }.get(path.stem, "")
                + m
            ].append(r)
            lines.append(
                dict(
                    run=name,
                    mode=m,
                    group=j,
                    diff=r["first_diff"],
                    changes=len(r.get("changes", [])),
                    **metrics([r], k),
                )
            )
    result = {}
    for (name, m), rs in list(groups.items()) + [(("total", m), rs) for m, rs in aggregate.items()]:
        for typ, sub in [
            ("all", rs),
            ("chitu", [r for r in rs if r["prompt_index"] == 0]),
            ("gsm", [r for r in rs if r["prompt_index"] > 0]),
        ]:
            if not sub:
                continue
            s = metrics(sub, {"dspark": 5, "ar": 0}.get(m, 10))
            changes = [x for r in sub for x in r.get("changes", [])]
            s.update(changes=len(changes), fixed=sum(v[2] for v in changes), broken=sum(v[1] for v in changes))
            lines.append(dict(run=name, mode=m, group=typ, diff=None, **s))
            result[name + "/" + m + "/" + typ] = s
            if name == "total" or typ == "all":
                print(
                    name,
                    m,
                    typ,
                    *[
                        s[i]
                        for i in [
                            "ar",
                            "requests",
                            "steps",
                            "tps",
                            "ms",
                            "first",
                            "miss",
                            "mh",
                            "tail",
                            "reach",
                            "changes",
                            "fixed",
                            "broken",
                        ]
                    ],
                )
    for row in lines:
        key = (
            "chitu"
            if row["group"] == "chitu"
            else "gsm"
            if row["group"] == "gsm"
            else "all"
            if row["group"] == "all"
            else None
        )
        for target in ("ar", "dspark"):
            ctrl = result.get(f"total/{target}/{key}")
            row["vs_" + target] = None
            if (
                ctrl
                and ctrl["ar"] == ctrl["requests"]
                and row["ar"] == row["requests"]
                and key
                and ctrl["requests"] % {"chitu": 1, "gsm": 8, "all": 9}[key] == 0
                and row["requests"] % {"chitu": 1, "gsm": 8, "all": 9}[key] == 0
            ):
                row["vs_" + target] = round(row["tps"] / ctrl["tps"], 5)
        if row["diff"]:
            print("DIFF", row["run"], row["mode"], row["group"], row["diff"])
    with (root / "metrics10.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(lines[-1]))
        w.writeheader()
        w.writerows(lines)
    (root / "summary10.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
