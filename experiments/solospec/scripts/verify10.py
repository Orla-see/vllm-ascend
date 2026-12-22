"""Cross-run audit; forbid dropping any prompt from the primary speedup."""

from audit10 import read, metrics, audit, root
import json


def main():
    refs = read("p10f_ar")["samples"]
    sources = {
        "dspark": read("p10c_dspark")["samples"],
        "ar": read("p10s_ar")["samples"],
        "probe": [r for r in read("p10t_eval")["samples"] if r["mode"] == "base"],
        "fixed": read("p10v_confirm")["samples"],
    }
    for key, rows in sources.items():
        assert sorted(r["prompt_index"] for r in rows) == sorted(list(range(9)) * (2 if key == "dspark" else 1))
        for r in rows:
            if key == "ar":
                r.update(counts=[1] * r["steps"])
            audit(r, {"ar": 0, "dspark": 5}.get(key, 10), refs)
            assert r["match"], (key, r["prompt_index"], r["first_diff"])
    sources["both"] = sources["probe"] + sources["fixed"]

    def evaluate(ids):
        stats = {}
        for k, rows in sources.items():
            sub = [r for r in rows if r["prompt_index"] in ids]
            stats[k] = metrics(sub, {"ar": 0, "dspark": 5}.get(k, 10))
        for s in stats.values():
            for ref in ("dspark", "ar"):
                d = stats[ref]
                s["vs_" + ref] = (s["tokens"] / s["sec"]) / (d["tokens"] / d["sec"])
        return stats

    results = {str(i): evaluate([i]) for i in range(9)}
    for label, ids in [("all", range(9)), ("gsm", range(1, 9)), ("chitu", [0])]:
        group = evaluate(ids)
        for k, s in group.items():
            s["wins"] = sum(results[str(i)][k]["vs_dspark"] > 1 for i in ids)
            print(label, k, *[s[f] for f in ["tps", "ms", "al", "steps", "wins", "vs_dspark", "vs_ar"]])
        results[label] = group
    (root / "verified10.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
