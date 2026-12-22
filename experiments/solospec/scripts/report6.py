"""Create the comparison tables from independently checked JSONs."""

from pathlib import Path
import json, csv

base = Path(__file__).resolve().parents[1]
root = base / "results"
stats = json.loads((root / "metrics.json").read_text())
labels = {
    "p6a_mtp/mtp": "MTP",
    "p6a_dspark/dspark": "DSpark",
    "p6a_r18/near": "One-Pass 18 行",
    "p6a_r13/reuse": "13 行复用，追加 6 枚",
    "p6a_r13/local": "13 行连续 RoPE",
    "p6d_history/reuse": "13 行补草稿 GDN 历史",
    "p6f_cached/reuse": "13 行再补草稿 KV",
    "p6f_r16/reuse": "16 行分开投影",
    "p6e_outs/near": "18 行共享输出投影",
    "p6e_mlp/near": "18 行全层共享上投影",
    "p6e_early/near": "18 行前半层共享上投影",
    "p6g_dspark/dspark": "DSpark 复测",
    "p6g_early/near": "18 行前半层共享复测",
    "p6g_late/near": "18 行后半层共享上投影",
    "p6g_mid/near": "18 行中段共享上投影",
}
header = ["方案", "K", "步数", "接受草稿 / 提出", "接收率", "首枚命中", "有效 AL", "ms/步", "tok/s"]
rows = []
for key, label in labels.items():
    if key not in stats:
        continue
    s = stats[key]
    rows.append(
        [
            label,
            s["k"],
            s["steps"],
            f"{s['accepted']} / {s['offered']}",
            f"{s['hit']:.2%}",
            f"{s['first']:.2%}",
            f"{s['al']:.3f}",
            f"{s['ms']:.2f}",
            f"{s['tps']:.2f}",
        ]
    )
assert len(rows) == len(stats)
with (root / "compare.csv").open("w", encoding="utf-8-sig", newline="") as f:
    csv.writer(f).writerows([header] + rows)


def table(rows):
    return "\n".join(
        "| " + " | ".join(map(str, r)) + " |" for r in [header, ["---"] + ["---:"] * (len(header) - 1)] + rows
    )


(root / "table.md").write_text(table(rows), encoding="utf8")
if "p6g_early/near" in stats:
    for keys in [("p6a_dspark/dspark", "p6g_dspark/dspark"), ("p6e_early/near", "p6g_early/near")]:
        x, y = (stats[n] for n in keys)
        t = (x["tokens"] + y["tokens"]) / (x["tokens"] / x["tps"] + y["tokens"] / y["tps"])
        print(keys, t)
print(table(rows))
