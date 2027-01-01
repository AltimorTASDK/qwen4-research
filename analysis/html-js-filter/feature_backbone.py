"""Find case contrasts on the backbone in other words. Test at the actual name query."""

import collections
import random
import re

import torch

from address import S, T, U
from attention import bf
from forecast_draft import rms, rotate
from forecast_gate import gather, load, projections
from forecast_lens import ID, SC, URL
from forecast_rollout import HEAD, predict
from readouts import TRACE, WORDS, rows, save
from revision_queries import mix
from tail_experts import batch_expert, collect, router
from weights import weight


def dataset():
    src = collections.defaultdict(list)
    for i, y in enumerate(TRACE.ids):
        w = WORDS[y]
        if re.fullmatch(" ?[A-Za-z]{2,12}", w) and w.lower().strip() not in ("url", "sc"):
            src[w].append(i)
    names = sorted(n for n in src if n.islower() and n.upper() in src)
    random.Random(2517).shuffle(names)
    return names, src


def probe():
    names, src = dataset()
    names = names[:400]
    print("words", len(names), flush=True)
    indices = [[src[k][:4] for k in [n, n.upper()]] for n in names]
    pos = sorted(i for pair in indices for form in pair for i in form)
    # Group per replay shard to avoid repeated decompression.
    blocks = collections.defaultdict(list)
    for i in pos:
        blocks[i // 512].append(i)
    vp = weight("model.language_model.layers.39.self_attn.v_proj.weight").float()
    values = {}
    for j, indices0 in blocks.items():
        base = j * 512
        x = TRACE.read_site("model.layers.39.self_attn.input", base, max(indices0) + 1)[0]
        y = bf(x[torch.tensor(indices0) - base].float() @ vp.T)
        values.update(zip(indices0, y))

    def avg(t):
        return torch.stack([values[i] for i in t]).mean(0)

    dif = torch.stack([avg(lo) - avg(up) for lo, up in indices])
    train, test = dif.chunk(2)
    order = train.mean(0).abs().argsort(descending=True)
    data = []
    for i in order.tolist():
        data.append(
            dict(
                group=i // 256,
                channel=i % 256,
                train=float(train[:, i].mean()),
                test=float(test[:, i].mean()),
                same=int((test[:, i] * train[:, i].mean() > 0).sum()),
                n=len(test),
            )
        )
    print(data[:4], flush=True)
    save("feature-main-case.csv", data)
    return train.mean(0), order


def run():
    direction, order = probe()
    qs = torch.tensor([T])
    h, iq, ik, q, g, inj, k, v, w = projections(39, qs)
    idx, _, val, logits = gather(qs, iq, ik, q, k, v)
    p = logits.softmax(-1)
    m = idx[0] == S + 1
    H = torch.cat([p[:, 8 * i : 8 * i + 8] @ val[:, :, i] for i in [0, 1]], 1)[0]
    du = (v[U + 1] - v[S + 1]).float()
    ds = direction.view(2, 256)
    changes = []

    def add(label, z):
        changes.append((label, H + p[0, :, m] * z.repeat_interleave(8, 0)))

    add("base", torch.zeros_like(du))
    add("swap", du)
    add("case", ds)
    for j in range(16):
        single = torch.zeros(512)
        single[order[j]] = 1
        mask = single.view(2, 256)
        add(f"single_{j + 1}", du * mask)
    for n in [2, 4, 8, 16, 32, 64, 128]:
        mask = torch.zeros(512)
        mask[order[:n]] = 1
        mask = mask.view(2, 256)
        add(f"top_{n}", du * mask)
        add(f"rest_{n}", du * (1 - mask))
        add(f"case_{n}", ds * mask)
    # Reconstruct the protected Q change. Attribute its effect through gated V reads.
    patch = torch.load("address-protected.pt", map_location="cpu", weights_only=True)
    x = rows("model.layers.39.self_attn.input", [T])
    chosen = [1, 2, 3, 7, 8, 10, 14]
    R = w("q_proj").view(16, 512, 2048)[:, :256].clone()
    R[chosen] = bf(R[chosen] + 9 * patch["write"]["fixed"][chosen, :, None] * patch["read"])
    q2 = rotate(rms(bf(x @ R.reshape(-1, 2048).T).view(1, 16, 256), w("q_norm")), qs)
    q2[:, [i for i in range(16) if i not in chosen]] = q[:, [i for i in range(16) if i not in chosen]]
    _, _, _, edited = gather(qs, iq, ik, q2, k, v)
    p2 = edited.softmax(-1)
    E = torch.cat([p2[:, 8 * i : 8 * i + 8] @ val[:, :, i] for i in [0, 1]], 1)[0]
    changes.append(("edit", E))
    W = w("o_proj")
    orig = h + ((H * g).flatten(1) @ W.T)[:, None] * inj[:, :, None]
    x0 = mix(orig, "layers.39.mlp_hyper_connection")[0]
    ref = rows("model.layers.39.mlp.input", [T])
    print("cosine", float(torch.cosine_similarity(x0, ref)), flush=True)
    assert float(torch.cosine_similarity(x0, ref)) > 0.999
    final = rows("model.layers.39.output", [T])
    true = rows("model.final_norm.output", [T])

    def forward(Y):
        mid = h + (Y.flatten(1) @ W.T)[:, None] * inj[:, :, None]
        u, alpha = mix(mid, "layers.39.mlp_hyper_connection")
        u = ref + (u - x0)
        route, shared = router(39, u)
        ids = (route.sum(0) > 0).nonzero().flatten().tolist()
        expert = batch_expert(39, u, ids + ["shared"], collect({39: ids}, shard=4))
        write = (expert[:, :-1] * route[:, ids, None]).sum(1) + expert[:, -1] * shared
        comp = mid + write[:, None] * alpha[:, :, None]
        y = mix(final + (comp - comp[:1].detach()), "hyper_connection_mixer")
        return true + (y - y[:1].detach())

    path = torch.cat([H[None], H + ((torch.arange(96) + 0.5) / 96)[:, None, None] * (E - H)]) * g
    path.requires_grad_()
    gap = forward(path) @ (HEAD[URL].float() - HEAD[SC].float())
    grad = torch.autograd.grad(gap.sum(), path)[0][1:].mean(0)
    ig = grad * g[0] * (E - H)
    ranked = ig.abs().flatten().argsort(descending=True)
    labels = []
    for j, c in enumerate(ranked[:32]):
        i, b = divmod(int(c), 256)
        z = torch.zeros_like(H)
        z[i, b] = E[i, b] - H[i, b]
        labels.append(
            dict(
                rank=j + 1,
                head=i,
                channel=b,
                ig=float(ig[i, b]),
                gate=float(g[0, i, b]),
                base=float(H[i, b]),
                edit=float(E[i, b]),
                helper=float(v[U + 1, i // 8, b]),
                regex=float(v[S + 1, i // 8, b]),
                via_helper=float((p2 - p)[0, i, idx[0] == U + 1] * v[U + 1, i // 8, b]),
                via_regex=float((p2 - p)[0, i, m] * v[S + 1, i // 8, b]),
            )
        )
        changes.extend([(f"only_{j + 1}", H + z), (f"except_{j + 1}", E - z)])
    for n in [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]:
        z = torch.zeros_like(H)
        z.view(-1)[ranked[:n]] = (E - H).view(-1)[ranked[:n]]
        changes.extend([(f"edit_top_{n}", H + z), (f"edit_rest_{n}", E - z)])
    randoms = []
    generator = torch.Generator().manual_seed(319)
    for n in [16, 32, 64]:
        ids = ranked[:n]
        for j in range(64):
            sel = ids // 256 * 256 + torch.rand(16, 256, generator=generator).argsort(1).flatten()[ids]
            z = torch.zeros_like(H)
            z.view(-1)[sel] = (E - H).view(-1)[sel]
            randoms.append(H + z)
    probes = []
    for h0, c in [(3, 186), (10, 87), (10, 114), (8, 79), (3, 45)]:
        z = torch.zeros_like(H)
        z[h0, c] = E[h0, c] - H[h0, c]
        changes.append((f"h{h0}c{c}", H + z))
    print("total ig", float(ig.sum()), "layer", float(ig.abs().sum()), flush=True)
    y = forward(torch.stack([x for _, x in changes] + randoms) * g)
    scores = predict(y[: len(changes)])
    null = (y[len(changes) :] @ (HEAD[URL].float() - HEAD[SC].float())).view(3, -1)
    save(
        "feature-main-null.csv",
        [
            dict(
                n=n,
                q05=float(v.quantile(0.05)),
                q50=float(v.median()),
                q95=float(v.quantile(0.95)),
                best=float(v.max()),
            )
            for n, v in zip([16, 32, 64], null)
        ],
    )
    words = [r["name"] for r in load("feature-case.csv") if r["edit"] == "pair"]
    lo = [ID[n] for n in words]
    hi = [ID[n.upper()] for n in words]
    import string

    eligible = torch.tensor([len(t) >= 2 and all(c in string.ascii_letters for c in t) for t in WORDS])
    by_letter = {}
    for i in eligible.nonzero().flatten().tolist():
        word = WORDS[i]
        if word.lower() in ("url", "sc"):
            continue
        form = (
            "lower"
            if word.islower()
            else "upper"
            if word.isupper()
            else "title"
            if word.istitle()
            else None
        )
        if form:
            by_letter.setdefault((word[0].lower(), form), []).append(i)
    letters = []
    for (label, _), s in zip(changes, scores):
        if not label.startswith("h"):
            continue
        d = s - scores[0]
        for (c, kind), t in sorted(by_letter.items()):
            letters.append(
                dict(
                    edit=label,
                    initial=c,
                    form=kind,
                    n=len(t),
                    mean=float(d[t].mean()),
                    median=float(d[t].median()),
                )
            )
        rank = d.masked_fill(~eligible, -torch.inf).argsort(descending=True).argsort() + 1
        probes.append(
            dict(
                edit=label,
                url=float(d[URL]),
                URL=float(d[ID["URL"]]),
                SC=float(d[SC]),
                sc=float(d[ID["sc"]]),
                mean_lower=float(d[lo].mean()),
                mean_upper=float(d[hi].mean()),
                url_rank=int(rank[URL]),
                URL_rank=int(rank[ID["URL"]]),
                n=int(eligible.sum()),
                top=" ".join(WORDS[i] for i in rank.argsort()[:10]),
            )
        )
    save("feature-main-probes.csv", probes)
    save("feature-letters-out.csv", letters)
    data = []
    for j, (label, _) in enumerate(changes):
        s = scores[j]
        prob = s.softmax(0)
        item = dict(
            edit=label,
            best=WORDS[int(s.argmax())],
            p_url=float(prob[URL]),
            p_SC=float(prob[SC]),
            p_caps=float(prob[ID["URL"]]),
            gap=float(s[URL] - s[SC]),
        )
        data.append(item)
    save("feature-main.csv", data)
    tab = {r["edit"]: r["gap"] for r in data}
    for j, row in enumerate(labels):
        row.update(
            alone=tab[f"only_{j + 1}"] - tab["base"],
            leave_out=tab["edit"] - tab[f"except_{j + 1}"],
            total_ig=float(ig.sum()),
        )
    save("feature-main-edit.csv", labels)
    print(data[:3])


if __name__ == "__main__":
    run()
