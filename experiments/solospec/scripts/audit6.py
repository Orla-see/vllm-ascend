"""Validate timing, AR output IDs, relative offsets and prefix acceptance."""

from pathlib import Path
import csv, json, math

root = Path(__file__).resolve().parents[1] / "results"


def load(name):
    return json.loads((root / (name + ".json")).read_text(encoding="utf8"))


gold = load("state_ar")


def analyze(rows, k):
    steps = sum(r["steps"] for r in rows)
    tokens = sum(len(r["output"]) - 1 for r in rows)
    seconds = sum(r["sec"] for r in rows)
    accepted = 0
    bysrc = {name: [0, 0, 0] for name in ["initial", "reuse", "fresh"]}
    hist = [0] * (k + 1)
    for r in rows:
        assert r["output"] == gold["samples"][r["prompt_index"]]["output"]
        counts = r["counts"]
        assert len(counts) == r["steps"] and all(1 <= n <= k + 1 for n in counts)
        assert sum(counts[:-1]) < 23 <= sum(counts)
        ev = r.get("events", [])
        if ev:
            assert len(ev) == len(counts) + 1 and [e[0] for e in ev[1:]] == counts
        cursor = 1
        for i, n in enumerate(counts):
            a = n - 1
            hist[a] += 1
            accepted += a
            if ev and len(ev[i]) == 8:
                kept = ev[i][2]
                if i:
                    assert ev[i][3 : 3 + kept] == ev[i - 1][3 + ev[i][0] : 3 + ev[i][0] + kept] or kept == 0
                visible = min(24 - cursor, a)
                assert ev[i][3 : 3 + visible] == r["output"][cursor : cursor + visible]
                if cursor + a < 24 and a < k:
                    assert ev[i][3 + a] != r["output"][cursor + a]
                for b in range(k):
                    name = "initial" if not i else ("reuse" if b < kept else "fresh")
                    slot = bysrc[name]
                    slot[0] += int(b < a)
                    slot[1] += 1
                    slot[2] += int(b <= a)
            cursor += n
    return dict(
        requests=len(rows),
        k=k,
        steps=steps,
        tokens=tokens,
        accepted=accepted,
        offered=steps * k,
        hit=accepted / (steps * k),
        first=1 - hist[0] / steps,
        all=hist[k] / steps,
        al=tokens / steps,
        ms=1000 * seconds / steps,
        tps=tokens / seconds,
        hist=hist,
        sources={s: v for s, v in bysrc.items() if v[1]},
    )


summary = {}
details = []
for path in sorted(root.glob("p6*.json")):
    if path.stem.endswith("_mm"):
        continue
    data = load(path.stem)
    if data.get("diff"):
        assert len(data["diff"]) >= 112 and not any(data["diff"])
    for mode in dict.fromkeys(r["mode"] for r in data["samples"]):
        rows = [r for r in data["samples"] if r["mode"] == mode]
        assert len(rows) == 22 and len({(r["rep"], r["prompt_index"]) for r in rows}) == 22
        metrics = analyze(rows, 3 if mode == "mtp" else 5)
        base = data["summary"].get(mode, data["summary"])
        for col in ["steps", "ms", "tps", "hit"]:
            assert math.isclose(base[col], metrics[col])
        if metrics["sources"]:
            assert sum(x[0] for x in metrics["sources"].values()) == metrics["accepted"]
            assert sum(x[1] for x in metrics["sources"].values()) == metrics["offered"]
        assert math.isclose(metrics["al"] * 1000 / metrics["ms"], metrics["tps"])
        key = path.stem + "/" + mode
        summary[key] = metrics
        print(
            key,
            metrics["steps"],
            round(metrics["hit"], 4),
            round(metrics["ms"], 3),
            round(metrics["tps"], 3),
            metrics["sources"],
        )
        for j, prompt in enumerate(gold["prompts"]):
            m = analyze([r for r in rows if r["prompt_index"] == j], metrics["k"])
            details.append(
                dict(
                    experiment=key,
                    prompt_index=j,
                    prompt=prompt,
                    **{
                        col: m[col]
                        for col in [
                            "k",
                            "steps",
                            "tokens",
                            "accepted",
                            "offered",
                            "hit",
                            "first",
                            "all",
                            "al",
                            "ms",
                            "tps",
                        ]
                    },
                )
            )
(root / "metrics.json").write_text(json.dumps(summary, indent=1))
with (root / "by_prompt.csv").open("w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=details[0].keys())
    w.writeheader()
    w.writerows(details)
