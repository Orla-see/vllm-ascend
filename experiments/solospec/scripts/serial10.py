"""MRV2 native controls. Save num_sampled after each step, transfer after timing."""
import os

import sys, time, json
from pathlib import Path
from unittest.mock import patch
import torch
from vllm import LLM, SamplingParams


def main(label, kind):
    assert kind == "ar"
    k = 0
    spec = None
    dest = Path("results") / (label + "_" + kind + ".json")
    if dest.exists():
        raise FileExistsError(dest)
    from fixed10 import suite

    prompts, lens = suite()
    llm = LLM(
        model=os.environ.get("SOLOSPEC_MODEL", "/models/Qwen3.8-27B"),
        dtype="bfloat16",
        enforce_eager=True,
        max_num_seqs=1,
        max_model_len=2048,
        max_num_batched_tokens=2048,
        gpu_memory_utilization=0.94 if k == 5 else 0.89,
        enable_prefix_caching=False,
        async_scheduling=False,
        language_model_only=True,
        seed=42,
        disable_log_stats=True,
        speculative_config=spec,
    )
    engine = llm.llm_engine
    times = []
    old = engine.step

    def timed(*a, **kw):
        r = old(*a, **kw)
        times.append(time.perf_counter())
        return r

    def run(j, n):
        times.clear()
        out = llm.generate(
            [prompts[j]], SamplingParams(temperature=0, max_tokens=n, ignore_eos=True), use_tqdm=False
        )[0]
        torch.npu.synchronize()
        assert len(times) == n and len(out.outputs[0].token_ids) == n
        return dict(
            prompt_index=j,
            ids=list(out.prompt_token_ids),
            output=list(out.outputs[0].token_ids),
            sec=times[-1] - times[0],
            steps=n - 1,
        )

    try:
        with patch.object(engine, "step", timed):
            run(0, 24)
            from trace10 import trace

            try:
                trace(
                    engine.model_executor.driver_worker.model_runner.model,
                    lambda: run(0, 144),
                    times,
                    label,
                    True,
                )
            except Exception as exc:
                print("TRACE_FAIL", repr(exc))
            rows = []
            ref = json.loads(Path("results/p10f_ar.json").read_text())["samples"]
            for j, n in enumerate(lens):
                r = run(j, n)
                rows.append(r)
                assert r["output"] == ref[j]["output"][:n] and r["ids"] == ref[j]["ids"]
                print("AR", j, n, (n - 1) / r["sec"])
                dest.write_text(json.dumps(dict(samples=rows)))
    finally:
        engine.engine_core.shutdown()


if __name__ == "__main__":
    main(*sys.argv[1:])
