"""Decompose the first/second check key contrast into native DeltaNet writes."""

import torch

from address import D, S, U, finish, project, state
from delta import delta
from forecast_draft import cache
from forecast_lens import ID, SC, URL, T
from readouts import TRACE, WORDS, rows, save
from revision_queries import mix

LAYERS = (25, 29, 33)


def collect():
    blocks = {}
    for layer in LAYERS:
        h = rows(f"model.layers.{layer - 1}.output", [S, D])
        _, inj = mix(h, f"layers.{layer}.attn_hyper_connection")
        res = delta(layer, [S, D], {}, return_values=True)
        y = res["y"]
        scale = (y.square().mean(-1, keepdim=True) + 1e-6).rsqrt() * res["norm"] * res["z"]
        vals = (scale * y).flatten(1)
        assert torch.allclose(vals @ res["out"].T, res["write"], atol=1e-4, rtol=1e-4)
        blocks[layer] = (res, inj, vals, scale)
        print("loaded", layer, res["start"], flush=True)
    return blocks


def run():
    st = state(cache(T + 1), T, 1)
    mask = st["ix"] == S
    other = st["logits"][0, :, ~mask].logsumexp(1)

    def score(x):
        key = project(x, [SC] * len(x), torch.full((len(x),), S))
        return (key * st["qr"]).sum(-1) / 16

    def mass(x):
        return (score(x) - other).sigmoid().mean(1)

    h0, h1 = rows("model.layers.39.output", [S, D])
    path = (h1 + ((torch.arange(128) + 0.5) / 128)[:, None, None] * (h0 - h1)).requires_grad_()
    grad = torch.autograd.grad(mass(path).sum(), path)[0].mean(0)
    assert abs(float((grad * (h0 - h1)).sum() - (mass(h0[None]) - mass(h1[None])))) < 0.001
    blocks = collect()
    attr = []
    amps = []
    weights = []
    for layer, (res, inj, vals, scale) in blocks.items():
        amp = inj[:, :, None] * vals[:, None]
        amps.append(amp[0] - amp[1])
        weights.append(res["out"])
        attr.append((grad @ res["out"]) * amps[-1])
    attr = torch.cat(attr, -1)
    amp = torch.cat(amps, -1)
    W = torch.cat(weights, -1)
    ig = attr.sum(0)
    order = ig.abs().argsort(descending=True)

    def identify(i):
        return LAYERS[i // 4096], (i // 128) % 32, i % 128

    def write(ids):
        return amp[:, ids] @ W[:, ids].T

    def evaluate(x):
        return mass(x).tolist()

    print("top", [(identify(i), round(float(ig[i]), 6)) for i in order[:12].tolist()], flush=True)
    data = []
    terms = []
    for group, step in [("channel", 1), ("head", 128)]:
        agg = ig.view(-1, step).sum(1)
        ids = agg.abs().argsort(descending=True)[:96]
        idx = ids[:, None] * step + torch.arange(step)
        updates = torch.stack([write(ix) for ix in idx])
        minus = evaluate(h0 - updates)
        plus = evaluate(h1 + updates)
        for j, ii in enumerate(idx):
            layer, hd, c = identify(int(ii[0]))
            item = dict(
                unit=group,
                layer=layer,
                head=hd,
                channel=c if step == 1 else "",
                ig=float(agg[ids[j]]),
                **{f"s{k}": float(g) for k, g in enumerate(attr[:, ii].sum(1))},
                mass_remove=minus[j],
                mass_add=plus[j],
            )
            if step == 1:
                res, inj, vals, scale = blocks[layer]
                item.update(
                    first=float(vals[0, hd * 128 + c]),
                    second=float(vals[1, hd * 128 + c]),
                    gate_first=float(res["z"][0, hd, c]),
                    gate_second=float(res["z"][1, hd, c]),
                )
                if j < 16:
                    start = res["start"]
                    vec = res["coeff"][:, start:, hd] * res["v"][None, :, hd, c] * scale[:, hd, c, None]
                    assert torch.allclose(vec.sum(1), vals[:, hd * 128 + c], atol=1e-4)
                    mul = inj @ (grad @ res["out"][:, hd * 128 + c])
                    src = vec[0] * mul[0] - vec[1] * mul[1]
                    assert abs(float(src.sum() - agg[ids[j]])) < 1e-5
                    for t in src.abs().argsort(descending=True)[:10].tolist():
                        terms.append(
                            dict(
                                layer=layer,
                                head=hd,
                                channel=c,
                                pos=t + start,
                                token=repr(WORDS[TRACE.ids[t + start]]),
                                first=float(vec[0, t]),
                                second=float(vec[1, t]),
                                ig=float(src[t]),
                            )
                        )
            data.append(item)
    save("feature-source.csv", data)
    save("feature-inputs.csv", terms)
    labels = ["base", "donor", "all_writes", "complement"]
    xs = [h0, h1, h0 - write(order), h1 + write(order)]
    gen = torch.Generator().manual_seed(17)
    control = []
    for n in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048):
        sel = order[:n]
        change = write(sel)
        labels.extend([f"minus_{n}", f"plus_{n}"])
        xs.extend([h0 - change, h1 + change])
        ids = sel // 128 * 128
        # Permute within each head to preserve the number of channels taken per head.
        null = []
        for _ in range(128):
            ix = torch.rand(len(LAYERS) * 32, 128, generator=gen).argsort(1).flatten()[sel] + ids
            null.append(write(ix))
        m = mass(h0 - torch.stack(null))
        control.append(
            dict(
                n=n,
                ig=float(ig[sel].sum()),
                mass=float(mass((h0 - change)[None])),
                null05=float(m.quantile(0.05)),
                null50=float(m.median()),
                null95=float(m.quantile(0.95)),
            )
        )
    save("feature-null.csv", control)
    logits = st["logits"].expand(len(xs), -1, -1).clone()
    logits[:, :, mask] = score(torch.stack(xs))[:, :, None]
    # Original (batched-cache) key for an unmodified reference.
    logits = torch.cat([st["logits"], logits])
    labels.insert(0, "cached")
    z = finish(st, logits)
    data = []
    for label, att, s in zip(labels, logits.softmax(-1).mean(1), z):
        p = s.softmax(0)
        data.append(
            dict(
                edit=label,
                mass=float(att[mask]),
                helper=float(att[st["ix"] == U]),
                best=WORDS[int(s.argmax())],
                p_url=float(p[URL]),
                p_SC=float(p[SC]),
                p_caps=float(p[ID["URL"]]),
                gap=float(s[URL] - s[SC]),
            )
        )
    save("feature-key.csv", data)
    print(data[:3])


if __name__ == "__main__":
    run()
