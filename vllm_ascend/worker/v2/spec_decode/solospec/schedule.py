"""Single-request greedy SoloSpec. All returned token IDs come from the verifier."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Layout:
    verify: int
    draft: int = 0  # includes the pending copy if packed

    isolated: bool = False

    @property
    def length(self):
        return self.verify + self.draft

    @property
    def lora_start(self):
        return self.verify + int(bool(self.verify and self.draft and not self.isolated))

    def positions(self, prefix, device):
        return torch.cat([torch.arange(n, device=device) for n in (self.verify, self.draft)]) + prefix

    def visible(self, prefix, device):
        v, n = self.verify, self.length
        tail = torch.ones((n, n), device=device, dtype=torch.bool)
        if v:
            tail[:v, :v] = torch.ones((v, v), device=device, dtype=torch.bool).tril()
            tail[:v, v:] = False
        if self.draft and v and self.isolated:
            tail[v:, :v] = False
        elif self.draft and v:
            tail[v, :] = False
            tail[v, v] = True
            tail[v + 1 :, v] = False
        return torch.cat((torch.ones((n, prefix), device=device, dtype=torch.bool), tail), 1)


def select(proposed, target, remaining, stops):
    # target[i] predicts token i+1. Return the matched prefix and a correction or bonus.
    if len(target) != 1 + len(proposed) or remaining < 1:
        raise ValueError("invalid verifier dimensions")
    matched = 0
    while matched < len(proposed) and proposed[matched] == target[matched]:
        matched += 1
    ids = target[: min(remaining, matched + 1)]
    for i, token in enumerate(ids):
        if token in stops:
            return ids[: i + 1], matched, "stop"
    return ids, matched, "length" if len(ids) == remaining else None


def carry(rows, count, mask_id, k=8):
    # Distributions are draft-only. Never modify verifier logits in place.
    if not count or not rows.shape[0]:
        return None
    x = rows[:count].float().clone()
    x[:, mask_id] = -torch.inf
    values, indices = x.topk(k, dim=-1)
    return indices, values.softmax(-1)


def decode(model, pending, limit, mode, width=3, depth=7, stops=()):
    """Emit up to limit NEW tokens after pending. Caller already emitted pending."""
    if mode not in ("ar", "two", "one", "isolated") or width < 1 or depth < 2 * width + 1:
        raise ValueError("invalid mode or insufficient draft rows")
    packed = mode in ("one", "isolated")
    state, proposal, output, trace = None, [], [], []
    while len(output) < limit and pending not in stops:
        before = model.calls
        if mode == "two":
            draft = model.forward([pending], Layout(0, width + 1), state)[1:]
            draft[:, model.mask_id] = -torch.inf
            proposal = draft.argmax(-1).tolist()
        v = 1 + len(proposal)
        layout = Layout(v, depth + 1 if packed else 0, mode == "isolated")
        scores = model.forward([pending] + proposal, layout, state if packed else None)
        targets = scores[:v].argmax(-1).tolist()
        emitted, matched, reason = select(proposal, targets, limit - len(output), stops)
        count = len(emitted)
        model.commit(count)
        output.extend(emitted)
        trace.append(
            dict(
                pending=pending,
                proposed=proposal,
                target=targets,
                accepted=min(matched, count),
                emitted=emitted,
                reason=reason,
                calls=model.calls - before,
                verify=v,
                draft=layout.draft or (width + 1 if mode == "two" else 0),
            )
        )
        if reason:
            break
        pending = emitted[-1]
        if packed:
            # D1 corresponds to index 0. Skip all committed positions, including old P.
            state = carry(scores[v + 1 + count :], depth, model.mask_id)
            proposal = state[0][:width, 0].tolist()
        elif mode == "two":
            state = carry(scores[count : v - 1], width, model.mask_id)
    return output, trace
