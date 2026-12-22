"""MRV2 single-request greedy K=10 runner, after initialization all selection on device."""
import os

import json, sys, time
from pathlib import Path
import torch
from vllm import LLM, SamplingParams
from vllm_ascend.worker.v2.spec_decode.solospec.spec10 import register
from vllm_ascend.worker.v2.spec_decode.solospec.ten10 import TenWorker
from fixed10 import suite, train_prompts


def main(label, job):
    dest = Path("results", label + "_" + job + ".json")
    if dest.exists():
        raise FileExistsError(dest)
    prompts, lens = suite()
    register()
    cls = TenWorker
    if job == "eval":
        from vllm_ascend.worker.v2.spec_decode.solospec.strict10 import SerialWorker

        cls = SerialWorker
    llm = LLM(
        model=os.environ.get("SOLOSPEC_MODEL", "/models/Qwen3.8-27B"),
        dtype="bfloat16",
        enforce_eager=True,
        max_num_seqs=1,
        max_model_len=2048,
        max_num_batched_tokens=2048,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=False,
        async_scheduling=False,
        language_model_only=True,
        seed=42,
        disable_log_stats=True,
        speculative_config=dict(method="solo10", num_speculative_tokens=10, enforce_eager=True),
    )
    engine = llm.llm_engine
    runner = engine.model_executor.driver_worker.model_runner
    old = engine.step
    times = []
    rows = []
    plan_check = {}

    def timed(*a, **kw):
        r = old(*a, **kw)
        times.append(time.perf_counter())
        return r

    def run(p, num):
        times.clear()
        begin = time.perf_counter()
        o = llm.generate([p], SamplingParams(temperature=0, max_tokens=num, ignore_eos=True), use_tqdm=False)[0]
        torch.npu.synchronize()
        ids = list(o.outputs[0].token_ids)
        events = torch.stack([s[2] for s in runner.speculator.stats]).cpu().tolist()
        counts = [v[0] for v in events[1:]]
        assert len(ids) == num and len(events) == len(times)
        assert all(1 <= v <= 11 for v in counts) and sum(counts[:-1]) < num - 1 <= sum(counts)
        return dict(
            output=ids,
            ids=list(o.prompt_token_ids),
            events=events,
            counts=counts,
            sec=times[-1] - times[0],
            steps=len(counts),
            ttft=times[0] - begin,
        )

    try:
        engine.step = timed
        with runner.speculator.bind(
            runner.model, str(Path("weights/two_pass").absolute()), policy="no_v_on", worker_cls=cls
        ) as plugin:
            w = plugin.worker
            print("START", job)
            ref = run(prompts[0], 24)
            w.choose()
            check = run(prompts[0], 24)
            assert ref["output"] == check["output"], (ref, check)
            w.enable_graph = True
            cap = run(prompts[0], 24)
            assert len(w.graphs) == 48 and cap["output"] == ref["output"]
            print("READY", w.plan, cap["counts"])
            if job == "eval":
                from trace10 import trace

                try:
                    diff = trace(runner.model, lambda: run(prompts[0], 144), times, label)
                    if diff:
                        w.batch_queries = True
                        alt = trace(runner.model, lambda: run(prompts[0], 144), times, label + "_batch")
                        w.batch_queries = alt < diff
                        print("QUERY_PROBE", diff, alt, w.batch_queries)
                except Exception as exc:
                    print("TRACE_FAIL", repr(exc))
                    w.batch_queries = False
                plan_check.update(lm_route=w.lm_route, batch_queries=w.batch_queries)

            def record(mode, j, p, num):
                r = run(p, num)
                rows.append(dict(mode=mode, prompt_index=j, **r))
                dest.write_text(json.dumps(dict(plan=w.plan, calibration=plan_check, samples=rows)))
                print(
                    "ROW",
                    mode,
                    j,
                    len(r["ids"]),
                    num,
                    r["steps"],
                    round(1000 * r["sec"] / r["steps"], 3),
                    round((num - 1) / r["sec"], 2),
                )
                return r

            if job == "train":
                # Compare MLP splitting and calibrated 33/48 projections on the same prefix.
                for kind in ("split", "full", "full", "split"):
                    w.mode = kind
                    z = run(prompts[0], 128)
                    plan_check.setdefault(kind, []).append(z)
                    print("MLP", kind, z["steps"], 1000 * z["sec"] / z["steps"])
                w.mode = "full"
            if job == "smoke":
                w.mode = "split"
                record("split", 0, prompts[0], 96)
                w.mode = "full"
                for j, p in enumerate(prompts):
                    record("base", j, p, lens[j])
            elif job == "sweep":
                for j, p in enumerate(train_prompts()[50:54]):
                    for m, rule in [("full", 8), ("trim10", 9), ("trim5", 10), ("plain", 0)]:
                        w.rule = rule
                        record(m, j, p, 96)
            else:
                from fit10 import task

                task(w, run, record, job)
    finally:
        engine.step = old
        engine.engine_core.shutdown()


if __name__ == "__main__":
    main(*sys.argv[1:])
