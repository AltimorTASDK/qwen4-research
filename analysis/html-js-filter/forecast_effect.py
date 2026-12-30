"""Apply the preselected late-name mask at the following shared token.

Only L35 attention, the L39 query path and the final mixer are edited.
Use the patched pre-mixer streams to run a conditional MTP extension.
"""

import json

import torch

from forecast_draft import cache, rotate
from forecast_gate import attend, gather, load, projections
from forecast_lens import ID, SC, URL
from forecast_rollout import draft_step, predict
from readouts import TRACE, WORDS, rows, save
from revision_queries import mix


def run():
    (proposal,) = [r for r in load("forecast-proposals.csv") if r["proposal"]]
    t = int(proposal["t"]) + 1
    assert TRACE.ids[t] == 696
    qs = torch.tensor([t])
    h, iq, ik, q, g, inj, k, v, w = projections(35, qs)
    keys, kk, val, logits = gather(qs, iq, ik, q, k, v)
    p = logits.softmax(-1)
    copies = [int(j) for j in proposal["copy_keys"].split()]
    top = max(copies, key=lambda j: float(p[:, :, keys[0] == j].sum()))
    cases = [("unmodified", [], 1.0)]
    for keep in [0.5, 0.25, 0.1, 0.05, 0.025, 0.01, 0]:
        cases.append(("strongest", [top], keep))
    cases.extend([("other", [j for j in copies if j != top], 0.0), ("all_matches", copies, 0.0)])
    variants = []
    for _, selected, keep in cases:
        adjusted = logits.clone()
        if selected:
            mask = torch.isin(keys, torch.tensor(selected))[0]
            adjusted[:, :, mask] += torch.tensor(keep).log()
        variants.append(adjusted.softmax(-1))
    prob = torch.cat(variants)
    z = attend(prob, val.expand(len(cases), -1, -1, -1), g, inj, w)
    change = z - z[0]
    h, iq, ik, q, g, inj, k, v, w = projections(39, qs)
    keys, kk, val, logits = gather(qs, iq, ik, q, k, v)
    u, ai = mix(h + change, "layers.39.attn_hyper_connection")
    raw, g = (u @ w("q_proj").T).view(-1, 16, 512).chunk(2, -1)
    raw = raw * (raw.square().mean(-1, keepdim=True) + 1e-6).rsqrt() * (1 + w("q_norm"))
    query = rotate(raw, qs.expand(len(cases)))
    d = query - query[:1]
    dp = torch.cat([d[:, 8 * i : 8 * i + 8] @ kk[:, :, i].transpose(1, 2) for i in range(2)], 1) / 16
    y = attend((logits + dp).softmax(-1), val.expand(len(cases), -1, -1, -1), g.sigmoid(), ai, w)
    final = rows("model.layers.39.output", [t])
    patched = final + change + y - y[0]
    shift = mix(patched, "hyper_connection_mixer") - mix(final, "hyper_connection_mixer")
    scores = predict(rows("model.final_norm.output", [t]) + shift)
    chosen = scores.argmax(1)
    prob = scores.softmax(1)
    buf = cache(t + 10)
    past = []
    known = chosen.tolist()
    pred = [known]
    pr = []
    for u in range(t, t + 8):
        patched, o, _, _, _ = draft_step(patched, torch.full((len(cases),), u), known, buf, past)
        s = predict(o).softmax(1)
        known = s.argmax(1).tolist()
        pred.append(known)
        pr.append(s.max(1).values.tolist())
    records = []
    for i, (label, selected, keep) in enumerate(cases):
        tokens = [WORDS[step[i]] for step in pred]
        records.append(
            dict(
                q=t,
                case=label,
                keys=" ".join(map(str, selected)),
                weight=keep,
                best=tokens[0],
                p_url=float(prob[i, URL]),
                p_SC=float(prob[i, SC]),
                p_cap=float(prob[i, ID["URL"]]),
                gap=float(scores[i, URL] - scores[i, SC]),
                draft="_" + "".join(tokens),
                confidence=json.dumps([round(x[i], 4) for x in pr]),
            )
        )
    save("forecast-effect.csv", records)
    print([(r["weight"], r["best"], round(r["gap"], 3)) for r in records])


if __name__ == "__main__":
    run()
