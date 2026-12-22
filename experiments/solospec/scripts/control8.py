"""MRV2 native controls. Save num_sampled after each step, transfer after timing."""
import os

import sys, time, json
from pathlib import Path
from unittest.mock import patch
import torch
from vllm import LLM, SamplingParams


def main(label, kind):
    if kind == "ar":
        k = 0
        spec = None
    elif kind == "mtp":
        from mtp_control import Control

        k = 3
        spec = dict(method="mtp", num_speculative_tokens=k, enforce_eager=True)
    else:
        from mtp_control5 import Control

        assert kind == "dspark"
        k = 5
        spec = dict(
            method="dspark",
            model=str(Path("weights/dspark").absolute()),
            num_speculative_tokens=k,
            enforce_eager=True,
        )
    dest = Path("results") / (label + "_" + kind + ".json")
    if dest.exists():
        raise FileExistsError(dest)
    if kind == "ar":
        prompts=[
           "解释潮汐形成的原因，并说明月球对潮汐的影响。",
           "Explain how a compiler turns a program into machine code.",
           "def merge_sorted_lists(left, right):\n    ",
           "1, 2, 3, 4, 5, 6, 7, 8,",
           "请根据以下会议记录总结主要风险和下一步行动。\n"+"\n".join(f"第{i}周：平台团队完成了接口联调，新增{i+2}项测试。客户反馈网络波动影响同步，仍需完善异常告警。" for i in range(1,9))+"\n会议总结：",
           "Summarize the following field notes and suggest two ways to improve the experiment.\n"+"\n".join(f"On day {i}, observers recorded {i+9} birds in the north meadow and {20-i} near the river. A light breeze made it difficult to identify smaller birds from the path." for i in range(1,8))+"\nSummary:",
           "# Continue the tests for the remaining integer inputs.\n"+"".join(f"def test_square_{i}():\n    assert square({i}) == {i*i}\n\n" for i in range(12))+"def test_square_12():\n    ",
           "Continue the log using the same format.\n"+"".join(f"Record {i:03d} | region: east | stage: validation | result: passed\n" for i in range(1,17))+"Record",
        ]
    else:
        ar = json.loads(Path("results/p8_ar.json").read_text())
        prompts = ar["prompts"]
    llm = LLM(
        model=os.environ.get("SOLOSPEC_MODEL", "/models/Qwen3.8-27B"),
        dtype="bfloat16",
        enforce_eager=True,
        max_num_seqs=1,
        max_model_len=512,
        max_num_batched_tokens=512,
        gpu_memory_utilization=0.94 if k == 5 else 0.89,
        enable_prefix_caching=False,
        async_scheduling=False,
        language_model_only=True,
        seed=42,
        disable_log_stats=True,
        speculative_config=spec,
    )
    engine = llm.llm_engine
    if kind == "ar":
        try:
            samples = []
            for j, p in enumerate(prompts):
                out = llm.generate(
                    [p], SamplingParams(temperature=0, max_tokens=128, ignore_eos=True), use_tqdm=False
                )[0]
                ids = list(out.prompt_token_ids)
                output = list(out.outputs[0].token_ids)
                assert len(ids) <= 360 and len(output) == 128
                samples.append(dict(prompt_index=j, ids=ids, output=output))
                print("AR", j, len(ids))
            dest.write_text(json.dumps(dict(samples=samples, prompts=prompts), indent=1))
        finally:
            engine.engine_core.shutdown()
        return
    runner = engine.model_executor.driver_worker.model_runner
    old = engine.step
    orig = runner.speculator.propose
    times = []
    counts = []
    rows = []

    def timed(*a, **kw):
        out = old(*a, **kw)
        times.append(time.perf_counter())
        return out

    def logged(*a, **kw):
        n = kw["num_sampled"] if "num_sampled" in kw else a[5]
        counts.append(n.flatten()[:1].clone())
        return orig(*a, **kw)

    def run(j, count):
        times.clear()
        counts.clear()
        out = llm.generate(
            [prompts[j]], SamplingParams(temperature=0, max_tokens=count, ignore_eos=True), use_tqdm=False
        )[0]
        torch.npu.synchronize()
        ids = list(out.outputs[0].token_ids)
        assert list(out.prompt_token_ids) == ar["samples"][j]["ids"]
        if ids != ar["samples"][j]["output"][:count]:
            print("MISMATCH", j, ids)
        ns = torch.cat(counts).cpu().tolist()
        assert len(ns) == len(times) and ns[0] == 1 and all(1 <= n <= k + 1 for n in ns), ns
        assert sum(ns[:-1]) < count <= sum(ns), ns
        return dict(prompt_index=j, output=ids, counts=ns[1:], steps=len(times) - 1, sec=times[-1] - times[0])

    try:
        with (
            patch.object(engine, "step", timed),
            patch.object(runner.speculator, "propose", logged),
            Control(runner.model) as c,
        ):
            run(0, 12)
            c.active = True
            run(0, 24)
            assert len(c.graphs) == 48
            for rep in range(1):
                for j in range(len(prompts)):
                    r = run(j, 128)
                    rows.append(dict(rep=rep, mode=kind, **r))
                    dest.write_text(json.dumps(dict(samples=rows)))
                    print(kind, rep, j, r["steps"], round(1000 * r["sec"] / r["steps"], 3))
            ns = [n for r in rows for n in r["counts"]]
            sec = sum(r["sec"] for r in rows)
            summary = dict(
                k=k,
                steps=len(ns),
                tps=len(rows) * 127 / sec,
                ms=sec * 1000 / len(ns),
                hit=(sum(ns) - len(ns)) / (len(ns) * k),
            )
            dest.write_text(json.dumps(dict(summary=summary, samples=rows), indent=1))
            print("SUMMARY", summary)
    finally:
        engine.engine_core.shutdown()


if __name__ == "__main__":
    main(*sys.argv[1:])
