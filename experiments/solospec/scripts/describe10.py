"""Emit measured group and position tables only after the AR checks."""

from audit10 import read


def tables(key="p10t_eval"):
    values = read("paired10")[key]
    labels = {
        "ar": "逐枚 AR",
        "dspark": "DSpark K=5",
        "base": "K=10 基础",
        "tuned": "K=10 后段调权",
        "head": "调权 + 首枚头",
    }
    lines = []
    for key, group in values["groups"].items():
        if key != "all" and group == values["groups"].get("all"):
            continue
        lines.extend(
            [
                "",
                "### " + dict(all="合并", gsm="GSM8K", chitu="赤兔")[key],
                "",
                "| 方案 | 请求 | 步数 | ms/步 | 有效枚/步 | token/s | 相对 AR | 相对 DSpark |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for m, label in labels.items():
            s = group[m]
            lines.append(
                f"| {label} | {s['requests']} | {s['steps']} | {s['ms']:.3f} | {s['al']:.3f} | {s['tps']:.2f} | {s['vs_ar']:.3f}× | {s['vs_ds']:.3f}× |"
            )
        lines.extend(
            [
                "",
                "| 方案 | 首枚通过率 | 前五全过的步数 | 后五通过数 / 条件槽位 | 后五条件通过率 | 锚点未对齐时首枚命中 |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for m in ("base", "tuned", "head"):
            s = group[m]
            lines.append(
                f"| {labels[m]} | {s['first']:.2f}% | {s['reach']}/{s['steps']} | {s['tail']}/{5 * s['reach']} | {s['tail_pct']}% | {s['mh']}/{s['miss']} |"
            )
    lines.extend(
        [
            "",
            "### 单条请求的解码速度",
            "",
            "单位为 token/s。赤兔标作 0，GSM8K 按测试集顺序从 1 编号。",
            "",
            "| 编号 | AR | DSpark | 基础 | 后段调权 | 加头 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for i, scores in values["single"].items():
        lines.append("| " + i + " | " + " | ".join(f"{scores[m]['tps']:.2f}" for m in labels) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    print(tables())
