"""Global query weight changes fitted without the target symbols.

Use name-matched examples of definitions vs calls to estimate the role direction
in each KV group. Remove or reverse query projection on this direction globally.
"""

import re
from collections import defaultdict

import torch
import torch.nn.functional as F

from address import finish, state
from forecast_draft import a, bf, cache, fuse, mix, rms, rotate
from forecast_lens import ID, SC, URL, T
from readouts import TRACE, WORDS, rows, save, text


def train():
    symbols = defaultdict(lambda: defaultdict(list))
    for t, x in enumerate(TRACE.ids):
        if x != 696 or t < 28000:
            continue
        before = WORDS[TRACE.ids[t - 1]].strip()
        match = re.match(r" _([A-Za-z_0-9]+)\(", text(t, t + 14))
        if (
            before in ["def", "if"]
            and match
            and not any(s in match[1].lower() for s in ["url", "scheme"])
        ):
            symbols[match[1]][before].append(t)
    train_names = {k: r for k, r in symbols.items() if "def" in r and "if" in r}
    print(list(train_names), flush=True)
    ts = [j for r in train_names.values() for pos in r.values() for j in pos]
    h = rows("model.layers.39.output", ts)
    x = mix(fuse(h, [TRACE.ids[j + 1] for j in ts]), "layers.0.attn_hyper_connection")[0]
    k = rms(bf(x @ a("k_proj").T).view(-1, 2, 256), a("k_norm"))
    diffs = []
    for r in train_names.values():
        call, decl = [k[[ts.index(j) for j in r[s]]].mean(0) for s in ["if", "def"]]
        diffs.append(call - decl)
    return torch.stack(diffs).mean(0), ts


def get_weights(delta):
    # Q and gate are interleaved per head. Only edit Q.
    weight = a("q_proj").view(16, 512, 2048)[:, :256]
    yield "base", 0, weight
    role = delta.repeat_interleave(8, 0) * (1 + a("q_norm"))
    role[:, :64] = 0
    role = F.normalize(role, dim=-1)
    proj = role[:, :, None] * (role[:, :, None] * weight).sum(1, keepdim=True)
    for scale in [0.5, 1, 1.5, 2, 3, 4]:
        yield "role", scale, weight - scale * proj
    gen = torch.Generator().manual_seed(5843)
    for i in range(6):
        vec = torch.randn((16, 256), generator=gen)
        vec[:, :64] = 0
        vec = F.normalize(vec, dim=-1)
        p = vec[:, :, None] * (vec[:, :, None] * weight).sum(1, keepdim=True)
        yield "random", i, weight - p * (proj.norm() / p.norm())
    for i in [0.0, 0.5, 1.5, 2]:
        w = weight.clone()
        w[:, :64] *= i
        yield "rotary", i, w


def evaluate(t, st, weights):
    y = torch.stack([torch.mv(w.flatten(0, 1), st["x"][0]).view(16, 256) for name, i, w in weights])
    q = rms(bf(y), a("q_norm"))
    qr = rotate(q, st["idx"].expand(len(y)))
    logits = torch.einsum("bhd,hnd->bhn", qr, st["k"]) / 16
    logits[0] = st["logits"][0]
    scores = finish(st, logits)
    records = []
    for (label, scale, w), s, z in zip(weights, scores, logits):
        p = s.softmax(0)
        att = z.softmax(1).mean(0)
        records.append(
            dict(
                t=t,
                edit=label,
                strength=scale,
                best=WORDS[s.argmax()],
                p=float(p.max()),
                url=float(p[URL]),
                SC=float(p[SC]),
                cap=float(p[ID["URL"]]),
                gap=float(s[URL] - s[SC]),
                prev=float(p[scores[0].argmax()]),
                relative=float((w - weights[0][2]).norm() / weights[0][2].norm()),
                att_url=float(att[st["ix"] == 27612].sum()),
                att_SC=float(att[st["ix"] == 27641].sum()),
            )
        )
    return records


def run():
    delta, used = train()
    weights = list(get_weights(delta))
    buf = cache(T + 1)
    results = evaluate(T, state(buf, T, 1), weights)
    save("address-weights.csv", results)
    print([(r["edit"], r["strength"], r["best"], round(r["gap"], 3)) for r in results], flush=True)
    torch.save(dict(delta=delta, used=used), "address-role.pt")


if __name__ == "__main__":
    run()
