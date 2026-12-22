"""Offline-only diagnostics. All source rows were already emitted by the benchmark."""

from pathlib import Path
import json

root = Path(__file__).resolve().parents[1] / "results"
results = {}
for name, first in [("p6a_r13", 6), ("p6d_history", 6), ("p6f_cached", 6), ("p6f_r16", 3)]:
    if not (root / (name + ".json")).exists():
        continue
    for mode in ("reuse", "local"):
        rows = [r for r in json.loads((root / (name + ".json")).read_text())["samples"] if r["mode"] == mode]
        if not rows:
            continue
        lags = [0] * first
        total = oldhit = oldtotal = 0
        age = {}
        first_on_reject = [0, 0, 0]
        for r in rows:
            ids = r["output"]
            cursor = 0
            ages = [0] * 5
            for i, event in enumerate(r["events"][1:-1], 1):
                n, _, kept = event[:3]
                assert kept == max(0, first - n - 1)
                if n == 1 and first == 6 and cursor + 6 < len(ids):
                    first_on_reject[0] += 1
                    first_on_reject[1] += int(ids[cursor + 6] == event[7])
                    first_on_reject[2] += int(ids[cursor + 1] == event[7])
                ages = [v + 1 for v in ages[n : n + kept]] + [0] * (5 - kept)
                for j, t in enumerate(event[3:]):
                    gold = cursor + n + 1 + j
                    if gold >= len(ids):
                        continue
                    a = age.setdefault(ages[j], [0, 0])
                    a[1] += 1
                    a[0] += int(ids[gold] == t)
                    if j < kept:
                        oldtotal += 1
                        oldhit += int(ids[gold] == t)
                    else:
                        total += 1
                        for lag in range(first):
                            lags[lag] += int(ids[gold - lag] == t)
                cursor += n
        results[name + "/" + mode] = dict(
            new_observed=total,
            matches_at_minus_offset=lags,
            old=[oldhit, oldtotal],
            by_age=age,
            first_on_reject=first_on_reject,
        )
print(results)
(root / "position_check.json").write_text(json.dumps(results, indent=1))
