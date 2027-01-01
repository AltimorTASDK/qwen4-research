"""Resolve L22 contributions to a controlled full-versus-first input readout in L23."""

import numpy as np
import torch

from delta import delta
from readouts import TRACE, WORDS, lineno, rows, save
from revision_queries import mix
from role_replay import D, S, T, contexts, sites
from weights import QSA, ROOT


def run():
    anchors = sites()
    omit = [j for j, t in enumerate(anchors) if t not in [T, S, D]]
    X = contexts()[QSA.index(23)]
    raw = {k: torch.tensor(v).float()[QSA.index(23)] for k, v in np.load(ROOT / "role-axes.npz").items()}
    v1, v2 = raw["wrap"], raw["ordinal"]
    raw["orthogonal"] = v1 - ((v1 * v2).sum(-1, keepdim=True) / v2.square().sum(-1, keepdim=True)) * v2
    positions = [t + p for p in [-1, 0] for t in [T, S, D]]
    res = delta(22, positions, {}, return_values=True)
    start = res["start"]
    h = rows("model.layers.21.output", positions)
    _, inj = mix(h, "layers.22.attn_hyper_connection")
    y = res["y"]
    scale = (y.square().mean(-1, keepdim=True) + 1e-6).rsqrt() * res["norm"] * res["z"]
    W = res["out"]
    val = (scale * y).flatten(1)
    assert torch.allclose(val @ W.T, res["write"], rtol=1e-4, atol=1e-4)
    real = rows("model.layers.22.output", positions)
    rest = real - h - res["write"][:, None] * inj[:, :, None]
    pred = mix(h + res["write"][:, None] * inj[:, :, None], "layers.22.mlp_hyper_connection")[0]
    cos = torch.cosine_similarity(pred, rows("model.layers.22.mlp.input", positions)).min()
    assert float(cos) > 0.999
    components = []
    sources = []
    spans = []
    for b, p in [(0, -1), (3, 0)]:
        sub = slice(b, b + 3)
        contrast = torch.tensor([1.0, -0.5, -0.5])
        top = real[b]
        base = real[b + 1 : b + 3].mean(0)
        for axis in ("wrap", "orthogonal", "explicit"):
            v = raw[axis][p + 3]
            std = (X[omit, p + 3] @ v).std()

            def read(H):
                return mix(H, "layers.23.attn_hyper_connection")[0] @ v / std

            path = (
                base + ((torch.arange(128) + 0.5) / 128)[:, None, None] * (top - base)
            ).requires_grad_()
            grad = torch.autograd.grad(read(path).sum(), path)[0].mean(0)
            amp = (inj[sub, :, None] * val[sub, None, :] * contrast[:, None, None]).sum(0)
            attr = (grad @ W) * amp
            total = attr.sum(0)
            moe = (rest[sub] * contrast[:, None, None]).sum(0)

            def unit(tag, key, update, ig):
                components.append(
                    dict(
                        step=p,
                        axis=axis,
                        part=tag,
                        number=key,
                        ig=float(ig.sum()),
                        s1=float(ig[1]),
                        remove=float(read(top[None]) - read((top - update)[None])),
                        cosine=float(cos),
                    )
                )

            unit("mlp_rem", "-", moe, (moe * grad).sum(-1))
            unit("attention", "-", amp @ W.T, attr.sum(1))
            for hd in range(32):
                ids = slice(hd * 128, (hd + 1) * 128)
                unit("head", hd, amp[:, ids] @ W[:, ids].T, attr[:, ids].sum(1))
            for ch in total.abs().argsort(descending=True)[:10].tolist():
                unit("channel", f"{ch // 128}.{ch % 128}", amp[:, ch, None] * W[:, ch], attr[:, ch])
            if axis != "orthogonal":
                continue
            # Per-position projection at fixed normalization. Contributions sum exactly to attention IG.
            w = ((inj[sub] @ grad) @ W).view(3, 32, 128) * scale[sub]
            time = torch.einsum("nhd,thd->nth", w, res["v"]) * res["coeff"][sub, start:]
            time = (time * contrast[:, None, None]).sum(0)
            assert torch.allclose(time.sum(0), total.view(32, 128).sum(-1), atol=0.0001)
            for hd in [-1, *total.view(32, 128).sum(-1).abs().argsort(descending=True)[:4].tolist()]:
                ts = time.sum(-1) if hd < 0 else time[:, hd]
                for j in ts.abs().argsort(descending=True)[:25].tolist():
                    i = start + j
                    sources.append(
                        dict(
                            step=p,
                            head=hd,
                            t=i,
                            line=lineno(i),
                            token=repr(WORDS[TRACE.ids[i]]),
                            ig=float(ts[j]),
                        )
                    )
            for label, a, z in [
                ("history", 0, 24743),
                ("A", 24743, 24760),
                ("BC", 24760, 24810),
                ("between", 24810, 27611),
                ("header", 27611, 27640),
                ("regex", 27640, 27671),
                ("extra_rule", 27671, 27737),
                ("tail", 27737, 27757),
                ("nl_indent", 27757, 27759),
                ("if", 27759, 27760),
                ("underscore", 27760, 27761),
            ]:
                ix = slice(max(0, a - start), max(0, z - start))
                part = torch.einsum(
                    "th,thd->hd",
                    res["coeff"][b, a:z]
                    if a >= start
                    else res["coeff"][b, max(start, a) : max(start, z)],
                    res["v"][ix],
                )
                yy = y[b] - part
                gated = (
                    yy * (yy.square().mean(-1, keepdim=True) + 1e-6).rsqrt() * res["norm"] * res["z"][b]
                )
                shift = inj[b, :, None] * (W @ (val[b] - gated.flatten()))
                spans.append(
                    dict(
                        step=p,
                        span=label,
                        ig=float(time[ix].sum()),
                        drop=float(read(top[None]) - read((top - shift)[None])),
                    )
                )
    save("role-delta.csv", components)
    save("role-sources.csv", sources)
    save("role-spans.csv", spans)


if __name__ == "__main__":
    run()
