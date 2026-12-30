"""Disambiguate draft names and test how the four streams condition the MTP name."""

import json

import torch

from forecast_draft import cache
from forecast_lens import ID, SC, URL, T
from forecast_rollout import draft_step, predict
from readouts import TRACE, WORDS, rows, save


def replay_variants(buf):
    info = []
    edits = []
    for d in range(1, 5):
        h = rows("model.layers.39.output", [T - d])[0]
        for name, donor in [("zero", None), ("match", 27641), ("search", 27656), ("url", 29777)]:
            # Only matching if positions for swaps. The preceding tokens differ in syntax.
            if d > 1 and donor is not None:
                continue
            v = rows("model.layers.39.output", [donor - d])[0] if donor else torch.zeros_like(h)
            for b in range(-1, 4):
                x = h.clone()
                if b == -1:
                    if donor is not None:
                        continue
                else:
                    x[b] = v[b]
                info.append((d, name, b))
                edits.append(x)
    result = []
    for d in range(1, 5):
        jobs = [i for i, x in enumerate(info) if x[0] == d]
        h = torch.stack([edits[i] for i in jobs])
        past = []
        for t in range(T - d, T):
            h, o, _, keys, p = draft_step(
                h, torch.full((len(jobs),), t), [TRACE.ids[t + 1]] * len(jobs), buf, past
            )
        scores = predict(o)
        for i, j in enumerate(jobs):
            s = scores[i]
            pr = s.softmax(0)
            _, name, b = info[j]
            result.append(
                dict(
                    steps=d,
                    donor=name,
                    branch=b,
                    gap=float(s[URL] - s[SC]),
                    p_url=float(pr[URL]),
                    p_SC=float(pr[SC]),
                    p_cap=float(pr[ID["URL"]]),
                    best=WORDS[s.argmax()],
                    match_mass=float((p[i] * (keys[i] == 27642)).sum(-1).mean()),
                    url_mass=float((p[i] * (keys[i] == 27613)).sum(-1).mean()),
                )
            )
    save("forecast-branches.csv", result)


def extensions(buf):
    data = []
    for d in range(1, 5):
        h = rows("model.layers.39.output", [T - d])
        past = []
        for t in range(T - d, T):
            h, o, _, _, _ = draft_step(h, torch.tensor([t]), [TRACE.ids[t + 1]], buf, past)
        cand = [ID["URL"], URL, SC]
        pr = predict(o)[0].softmax(0)
        h = h.expand(3, -1, -1)
        past = [tuple(e.expand(3, *e.shape[1:]) for e in z) for z in past]
        known = cand
        ids = [cand]
        probs = []
        for t in range(T, T + 5):
            h, o, _, _, _ = draft_step(h, torch.full((3,), t), known, buf, past)
            s = predict(o).softmax(1)
            known = s.argmax(1).tolist()
            ids.append(known)
            probs.append(s.max(1).values.tolist())
        for j, c in enumerate(cand):
            pieces = [WORDS[z[j]] for z in ids]
            data.append(
                dict(
                    steps=d,
                    first=WORDS[c],
                    prob=float(pr[c]),
                    continuation="".join(pieces),
                    tokens=json.dumps(pieces),
                    probabilities=json.dumps([round(z[j], 4) for z in probs]),
                )
            )
    save("forecast-extensions.csv", data)


if __name__ == "__main__":
    buf = cache(T + 12)
    replay_variants(buf)
    extensions(buf)
