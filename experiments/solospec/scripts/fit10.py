"""Collect verifier-supervised K10 examples from GSM8K train only; fit a residual rank-64 head."""

import torch, json, sys
from torch import nn
from torch.nn import functional as F
from pathlib import Path
from fixed10 import suite, train_prompts, useful


def feats(w, event, values, ids, pending, prompt):
    # Index 0 of draft_hidden is D1. Only the current P and verifier-accepted prefix are known.
    k = event[1:2].long()
    ix = event[:1].long() - 1
    v = w.target_rows[-1:] if prompt else w.target_rows.index_select(0, ix)
    d = w.draft_hidden.index_select(0, k)
    c = ids.index_select(0, k).view(8).long()
    logit = values.index_select(0, k).view(1, 8)
    token_ids = torch.cat((pending.reshape(1).long(), c))
    embeds = w.net.embed_tokens.weight.index_select(0, token_ids)
    return torch.cat((v, d, embeds)), c, logit


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Linear(15360, 64, bias=False)
        self.key = nn.Linear(64, 5120, bias=False)
        nn.init.zeros_(self.key.weight)

    def forward(self, z):
        z = F.normalize(z.float(), dim=-1).to(self.query.weight.dtype) * 71.554175
        q = F.silu(self.query(z[:, :3].flatten(1)))
        u = self.key(q)
        return torch.bmm(z[:, 3:], u.unsqueeze(-1)).squeeze(-1).float() / 8


def fit(data, meta):
    torch.manual_seed(101)
    torch.set_num_threads(4)
    # Materialize independent normal CPU tensors after generate() has exited.
    z, logits, y, mask, valid = [torch.cat(t, dim=0).clone() for t in zip(*data)]
    m = Head().float()
    opt = torch.optim.AdamW(m.parameters(), lr=0.00035, weight_decay=0.02)
    active = y >= 0
    tr = (~valid) & active
    assert tr.sum() > 10 and (valid & active).sum() > 0
    meta.update(
        train=int((~valid).sum()),
        dev=int(valid.sum()),
        train_miss=int((~valid & mask).sum()),
        train_covered=int(tr.sum()),
        dev_miss=int((valid & mask).sum()),
    )
    print("FIT DATA", meta)
    best = None
    curve = []
    for epoch in range(5):
        m.train()
        order = torch.where(tr)[0]
        order = order[torch.randperm(len(order))]
        losses = []
        for i in order.split(32):
            pred = m(z[i])
            weights = 1 + 3 * mask[i].float()
            loss = (
                weights * F.cross_entropy(logits[i] + pred, y[i], reduction="none")
            ).mean() + 0.03 * pred.square().mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        m.eval()
        with torch.no_grad():
            test = valid & mask & active
            if test.sum() < 3:
                test = valid & active
            score = m(z[test])
            before = F.cross_entropy(logits[test], y[test]).item()
            for alpha in (0.25, 0.5, 1.0):
                adj = logits[test] + alpha * score
                loss = F.cross_entropy(adj, y[test]).item()
                info = dict(
                    epoch=epoch,
                    alpha=alpha,
                    loss=loss,
                    base_loss=before,
                    train_loss=sum(losses) / len(losses),
                    covered=int(test.sum()),
                    correct=int((adj.argmax(1) == y[test]).sum()),
                    raw=int((y[test] == 0).sum()),
                )
                curve.append(info)
                if best is None or loss < best[0]["loss"]:
                    best = info, {k: v.detach().clone() for k, v in m.state_dict().items()}
        print("FIT", epoch, best[0])
    meta.update(best=best[0], curve=curve)
    return best[1]


def task(w, run, record, job, reverse=None):
    label = sys.argv[1]
    prompts, lens = suite()
    pool = train_prompts()
    model_dir = Path("weights/phase10")
    model_dir.mkdir(exist_ok=True)
    if job == "train":
        path = model_dir / (label + ".pt")
        assert not path.exists()
        # Select carry depth on a disjoint development set by step count, then tail hits.
        dev = {}
        for j, p in enumerate(pool[50:54]):
            for rule in [8, 9, 10, 0, 11, 12] if j % 2 == 0 else [12, 11, 0, 10, 9, 8]:
                w.rule = rule
                r = record("dev" + str(rule), j, p, 96)
                cursor = 1
                for n in r["counts"]:
                    if cursor >= useful(r["output"]):
                        break
                    dev.setdefault(rule, []).append(n)
                    cursor += n
        w.rule = min(dev, key=lambda rule: (len(dev[rule]), -sum(max(n - 6, 0) for n in dev[rule]), rule != 8))
        print("SELECT", w.rule)
        data = []
        collected = []

        def grab(w, raw, event, values, ids, pending, prompt):
            collected.append(feats(w, event, values, ids, pending, prompt))
            return raw, event

        w.hook = grab
        for j, p in enumerate(pool[:32]):
            collected.clear()
            r = run(p, 96)
            ex = collected[:-1]
            z = torch.stack([t[0] for t in ex]).cpu()
            ids = torch.stack([t[1] for t in ex]).cpu()
            vals = torch.cat([t[2] for t in ex]).cpu()
            ix = 1
            labels = []
            for step, n in enumerate(r["counts"]):
                gold = r["output"][ix]
                c = ids[step].tolist()
                y = c.index(gold) if gold in c else -1
                assert (y == 0) == (n > 1)
                labels.append(y)
                ix += n
            keep = 0
            cursor = 1
            for n in r["counts"]:
                if cursor >= useful(r["output"]):
                    break
                cursor += n
                keep += 1
            if keep:
                data.append(
                    (
                        z[:keep].clone(),
                        vals[:keep].float(),
                        torch.tensor(labels[:keep]),
                        torch.tensor([bool(e[2]) for e in r["events"][:keep]]),
                        torch.full((keep,), j >= 24, dtype=torch.bool),
                    )
                )
            print("COLLECT", j, len(ex), keep)
        w.hook = None
        meta = dict(rule=w.rule, split=[24, 8])
        torch.save(data, Path("runtime", label + "_features.pt"))
        with torch.inference_mode(False), torch.enable_grad():
            state = fit(data, meta)
        torch.save(dict(state=state, rule=w.rule, alpha=meta["best"]["alpha"]), path)
        Path("results", label + "_fit.json").write_text(json.dumps(meta, indent=2))
    else:
        path = model_dir / "p10h.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    head = Head()
    head.load_state_dict(checkpoint["state"])
    head = head.to(device=w.device, dtype=torch.bfloat16).eval()
    alpha = checkpoint["alpha"]
    print("HEAD_READY", alpha, checkpoint["rule"])

    def apply(w, raw, event, values, ids, pending, prompt):
        z, c, s = feats(w, event, values, ids, pending, prompt)
        idx = (s + alpha * head(z.unsqueeze(0))).argmax(1)
        alt = c.index_select(0, idx)
        chosen = torch.where(event[2:3].bool(), alt, raw[0, :1])
        info = torch.cat((event, raw[0, :1].int(), chosen.int(), c.int()))
        return torch.cat((chosen, raw[0, 1:])).view(1, 10), info

    # Replay the device hook on one real decode step. This probe is outside timed requests.
    class Snap:
        pass

    snap = Snap()
    snap.net = w.net

    def probe(w, raw, event, values, ids, pending, prompt):
        if not prompt and not hasattr(snap, "args"):
            snap.target_rows = w.target_rows.clone()
            snap.draft_hidden = w.draft_hidden.clone()
            snap.args = [v.clone() for v in (raw, event, values, ids, pending)]
        return raw, event

    w.hook = probe
    run(prompts[0], 24)
    w.hook = None
    probes = []
    with torch.inference_mode():
        for _ in range(10):
            apply(snap, *snap.args, 0)
        torch.npu.synchronize()
        for _ in range(5):
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            start.record()
            for _ in range(100):
                apply(snap, *snap.args, 0)
            end.record()
            torch.npu.synchronize()
            probes.append(start.elapsed_time(end) / 100)
    print("HEAD_COST", probes)
    Path("results", label + "_cost.json").write_text(json.dumps(probes))

    def select(m):
        w.rule = 8 if m == "base" else checkpoint["rule"]
        w.hook = apply if m == "head" else None

    modes = ["base", "head"] if checkpoint["rule"] == 8 else ["base", "tuned", "head"]
    for m in modes:
        select(m)
        run(prompts[0], 24)
    for j, p in enumerate(prompts):
        for m in modes[:: 1 if (j + ((job == "eval") if reverse is None else reverse)) % 2 == 0 else -1]:
            select(m)
            record(m, j, p, lens[j])
