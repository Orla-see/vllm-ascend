"""Per-request and grouped results for fixed 33-row 9+1 verification. No inference."""

import csv, json, sys
from pathlib import Path

root = Path(__file__).resolve().parents[1] / "results"


def read(name):
    return json.loads((root / (name + ".json")).read_text(encoding="utf-8"))


gold = read("p11s_ar")["samples"]


def check(r, m):
    g = gold[r["prompt_index"]]
    assert r["ids"] == g["ids"] and len(r["output"]) == len(g["output"])
    r["diff"] = next((j + 1 for j, (x, y) in enumerate(zip(r["output"], g["output"])) if x != y), None)
    if m == "ar":
        r.update(counts=[1] * r["steps"])
        return
    ns = r["counts"]
    assert len(ns) == r["steps"] and sum(ns[:-1]) < len(g["output"]) - 1 <= sum(ns)
    assert all(1 <= n <= {"tree": 10, "chain": 11, "dspark": 6}[m] for n in ns)
    if m == "dspark":
        return
    assert [e[0] for e in r["events"][1:]] == ns
    if m == "chain":
        return
    assert len(r["hits"]) == len(ns)
    cursor = 1
    r["tail_loss"] = r["verified_side"] = r["tail_opportunities"] = 0
    for (side, prev, a, b, bonus, tenth), n in zip(r["hits"], ns):
        truth = r["output"][cursor]
        assert a != b and side == (truth == b) and (prev > 1) == (truth == a)
        assert n == 2 if side else n == min(prev, 10)
        if side and cursor + 1 < len(r["output"]):
            assert r["output"][cursor + 1] == bonus
            r["verified_side"] += 1
        if n == 10 and cursor + 9 < len(r["output"]):
            r["tail_opportunities"] += 1
            r["tail_loss"] += int(r["output"][cursor + 9] == tenth)
        cursor += n


def calc(rs, m):
    sec = sum(r["sec"] for r in rs)
    num = sum(len(r["output"]) - 1 for r in rs)
    counts = [v for r in rs for v in r["counts"]]
    steps = len(counts)
    side = sum(h[0] for r in rs for h in r.get("hits", []))
    first = sum(v > 1 for v in counts)
    off = [
        (v, r["hits"][i][0] if m == "tree" else 0)
        for r in rs
        if "events" in r
        for i, v in enumerate(r["counts"])
        if r["events"][i][2]
    ]
    k = {"chain": 10, "tree": 10, "dspark": 5, "ar": 0}[m]
    return dict(
        requests=len(rs),
        equal=sum(r["diff"] is None for r in rs),
        tokens=num,
        steps=steps,
        sec=sec,
        ms=1000 * sec / steps,
        al=num / steps,
        tps=num / sec,
        primary=first - side,
        side=side,
        first=first,
        first_pct=100 * first / steps if k else None,
        accepted=sum(counts) - steps,
        accept_pct=100 * (sum(counts) - steps) / (k * steps) if k else None,
        unaligned=len(off),
        unaligned_first=sum(v > 1 for v, _ in off),
        unaligned_b=sum(b for v, b in off),
        unaligned_pct=100 * sum(v > 1 for v, _ in off) / len(off) if off else None,
        reached9=sum(n >= 10 for n in counts),
        passed10=sum(n >= 11 for n in counts),
        side_followed=sum(r.get("verified_side", 0) for r in rs),
        available10=sum(r.get("tail_opportunities", 0) for r in rs),
        lost10=sum(r.get("tail_loss", 0) for r in rs),
    )


def main(t="p11b"):
    data = {
        "ar": gold,
        "dspark": read("p11d_dspark")["samples"],
        "chain": read("p11c_chain")["samples"],
        "tree": read(t + "_tree")["samples"],
    }
    for m, rs in data.items():
        for r in rs:
            check(r, m)
        reps = [0] if m == "ar" else [0, 1]
        for rep in reps:
            assert sorted(r["prompt_index"] for r in rs if r.get("rep", 0) == rep) == list(range(9))
        if m != "ar":
            z = sorted(rs, key=lambda x: (x["rep"], x["prompt_index"]))
            print("repeat", m, sum(a["counts"] == b["counts"] for a, b in zip(z[:9], z[9:])))
    table = {}
    lines = []
    for label, ids in [("all", range(9)), ("chitu", [0]), ("gsm", range(1, 9))] + [
        (str(i), [i]) for i in range(9)
    ]:
        for rep in ["both", 0, 1]:
            group = {}
            valid = True
            for m, rs in data.items():
                sub = [
                    r
                    for r in rs
                    if r["prompt_index"] in ids and (m == "ar" or rep == "both" or r["rep"] == rep)
                ]
                x = calc(sub, m)
                if x["equal"] != x["requests"]:
                    valid = False
                group[m] = x
            for m, x in group.items():
                x.update(
                    vs_ar=x["tps"] / group["ar"]["tps"] if valid else None,
                    vs_chain=x["tps"] / group["chain"]["tps"] if valid else None,
                    vs_ds=x["tps"] / group["dspark"]["tps"] if valid else None,
                )
                lines.append(dict(group=label, rep=rep, mode=m, **x))
                if rep == "both" and label in ("all", "chitu", "gsm"):
                    print(
                        label,
                        m,
                        *[
                            round(x[k] or 0, 3)
                            for k in (
                                "equal",
                                "steps",
                                "ms",
                                "al",
                                "tps",
                                "first_pct",
                                "accept_pct",
                                "unaligned_pct",
                                "side",
                                "lost10",
                                "vs_chain",
                            )
                        ],
                    )
            table[label + "/" + str(rep)] = group
    out = root / (t + "_metrics")
    out.with_suffix(".json").write_text(json.dumps(table, indent=1))
    with out.with_suffix(".csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(lines[0]))
        writer.writeheader()
        writer.writerows(lines)
    for m, rs in data.items():
        for r in rs:
            if r["diff"]:
                print("DIFF", m, r.get("rep"), r["prompt_index"], r["diff"])


if __name__ == "__main__":
    main(*sys.argv[1:])
