"""Attribute the hidden-state part of a source key via integrated gradients."""

import torch

from address import D, S, U, project, state
from delta import delta
from forecast_draft import cache
from forecast_lens import SC, T
from readouts import rows, save
from revision_queries import mix
from weights import QSA, initialize


def run():
    st = state(cache(T + 1), T, 1)
    # Hold the SC embedding, position and all competing keys constant.
    denom = st["logits"][0, :, st["ix"] != S].logsumexp(1)

    def mass(x):
        key = project(x, [SC] * len(x), torch.full((len(x),), S))
        score = (key * st["qr"]).sum(-1) / 16
        return (score - denom).sigmoid().mean(1)

    allh = torch.stack([rows(f"model.layers.{layer}.output", [S, U, D]) for layer in range(40)])
    records = []
    layers = []
    sources = [S, U, D]
    parts = {}
    for layer in (25, 29, 33):
        h = allh[layer - 1]
        _, ai = mix(h, f"layers.{layer}.attn_hyper_connection")
        result = delta(
            layer,
            sources,
            {
                "def": (U - 1, U + 6),
                "flat": (27620, S - 1),
                "if": (S - 1, S + 1),
                "regex": (S + 1, D - 1),
                "next": (D - 1, D + 1),
            },
        )
        att = result["write"][:, None] * ai[:, :, None]
        predicted, mi = mix(h + att, f"layers.{layer}.mlp_hyper_connection")
        obs = rows(f"model.layers.{layer}.mlp.input", sources)
        cos = float(torch.cosine_similarity(predicted, obs).min())
        rem = allh[layer] - h - att
        moe = (rem * mi[:, :, None]).sum(1) / mi.square().sum(1, keepdim=True)
        err = float((rem - moe[:, None] * mi[:, :, None]).norm() / rem.norm())
        parts[layer] = (
            dict(
                attention=att,
                ffn=rem,
                **{name: val[:, None] * ai[:, :, None] for name, val in result["masked"].items()},
            ),
            cos,
            err,
        )
    for i, other in [(1, U), (2, D)]:
        gaps = allh[:, 0] - allh[:, i]
        dif = torch.diff(gaps, dim=0, prepend=torch.zeros_like(gaps[:1]))
        h = allh[-1, 0]
        n = 128
        # The casts to BF16 have a straight-through derivative. Compare
        # integrated attribution to the observed finite difference below.
        path = (allh[-1, i] + ((torch.arange(n) + 0.5) / n)[:, None, None] * gaps[-1]).requires_grad_()
        grad = torch.autograd.grad(mass(path).sum(), path)[0].mean(0)
        contributions = (grad * dif).sum(-1)
        for layer, (updates, cos, err) in parts.items():
            for k, r in updates.items():
                c = r[0] - r[i]
                layers.append(
                    dict(
                        donor=other,
                        layer=layer,
                        component=k,
                        ig=float((grad * c).sum()),
                        drop=float(mass(h[None]) - mass((h - c)[None])),
                        cos=cos,
                        fit_error=err,
                    )
                )
        base = float(mass(h[None]))
        alt = float(mass(allh[-1, i, None]))
        print(other, base, alt, float(contributions.sum()), flush=True)
        remove = mass(h - dif)
        single = mass(allh[-1, i] + dif)
        for layer, v in enumerate(contributions):
            records.append(
                dict(
                    donor=other,
                    layer=layer,
                    **{f"s{j}": float(x) for j, x in enumerate(v)},
                    sum=float(v.sum()),
                    drop=base - float(remove[layer]),
                    add=float(single[layer]) - alt,
                    base=base,
                    alt=alt,
                )
            )
    save("address-origin.csv", records)
    save("address-writes.csv", layers)


if __name__ == "__main__":
    initialize(QSA + [25, 29, 33, 36, 37, 38], include_head=False, routers=range(35, 40))
    run()
