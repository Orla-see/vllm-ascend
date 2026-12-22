"""MRV2 single-request greedy K=10 runner, after initialization all selection on device."""
import os

import json, sys, time
from pathlib import Path
import torch
from vllm import LLM, SamplingParams
from vllm_ascend.worker.v2.spec_decode.solospec.spec10 import register
from fixed10 import suite


def main(label, job):
    dest = Path("results", label + "_" + job + ".json")
    if dest.exists():
        raise FileExistsError(dest)
    prompts, lens = suite()
    register()
    from vllm_ascend.worker.v2.spec_decode.solospec.aligned10 import AlignedWorker
    from vllm_ascend.worker.v2.spec_decode.solospec.fastfork11 import FastFork as TreeWorker

    cls = TreeWorker if job == "tree" else AlignedWorker
    gold = json.loads(Path("results/p10f_ar.json").read_text())["samples"]

    def diff(r, j):
        assert r["ids"] == gold[j]["ids"]
        return next((i + 1 for i, (u, v) in enumerate(zip(r["output"], gold[j]["output"])) if u != v), None)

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
        hits = torch.stack(w.hits).cpu().tolist() if job == "tree" else []
        return dict(
            hits=hits,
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
            if job == "tree":
                from unittest.mock import patch

                w.stack.enter_context(patch.object(runner, "sample", w.sample_wrapper(runner.sample)))
                w.duplicate = w.audit = True
                assert diff(run(prompts[0], 5), 0) is None
                audit = {}
                for k, v in w.probes:
                    audit.setdefault(k, []).append(v)
                plan_check["dup"] = {k: [len(v), int(torch.stack(v).sum())] for k, v in audit.items()}
                print("DUP", plan_check)
                print("BY_LAYER", {k: torch.stack(v).cpu().tolist()[:48] for k, v in audit.items()})
                w.duplicate = w.audit = False
            ref = run(prompts[0], 24)
            w.choose()
            check = run(prompts[0], 24)
            assert ref["output"] == check["output"], (ref, check)
            w.enable_graph = True
            cap = run(prompts[0], 24)
            assert len(w.graphs) == 48 and cap["output"] == ref["output"]
            print("READY", w.plan, cap["counts"])
            plan_check.update(
                lm_route=w.lm_route,
                split_norm=True,
                attention=([[0, 6], [4, 10], [5, 11]] if job == "tree" else [[0, 6], [5, 11]]),
            )

            def record(mode, j, p, num):
                r = run(p, num)
                rows.append(dict(mode=mode, rep=rep, prompt_index=j, diff=diff(r, j), **r))
                dest.write_text(json.dumps(dict(plan=w.plan, calibration=plan_check, samples=rows)))
                print(
                    "ROW",
                    mode,
                    rep,
                    j,
                    diff(r, j),
                    sum(h[0] for h in r["hits"]),
                    len(r["ids"]),
                    num,
                    r["steps"],
                    round(1000 * r["sec"] / r["steps"], 3),
                    round((num - 1) / r["sec"], 2),
                )
                return r

            if job == "tree":
                w.reverse = True
                reverse = run(prompts[0], 96)
                w.reverse = False
                plan_check["reverse"] = reverse
                print("REVERSE", diff(reverse, 0), sum(h[0] for h in reverse["hits"]), reverse["steps"])
                if (
                    diff(reverse, 0) is not None
                    or not any(h[0] for h in reverse["hits"])
                    or any(v[1] for v in plan_check["dup"].values())
                ):
                    Path("results", label + "_debug.json").write_text(json.dumps(plan_check))
                    raise RuntimeError("duplicate or reverse path disagreement")
                run(prompts[0], 24)
            for rep in range(2):
                for j in range(9) if rep == 0 else reversed(range(9)):
                    record(job, j, prompts[j], lens[j])
    finally:
        engine.step = old
        engine.engine_core.shutdown()


if __name__ == "__main__":
    main(*sys.argv[1:])
