"""Approximate layer 22 expert contributions to the first-orthogonal readout."""

import numpy as np
import torch
import torch.nn.functional as F

from delta import delta
from readouts import rows, save
from revision_queries import mix
from role_replay import D, S, T, contexts, sites
from tail_experts import collect, dequant, prefix, router
from weights import QSA, ROOT, weight


def run():
    ix = sites()
    outside = [i for i, t in enumerate(ix) if t not in [S, D, T]]
    x = contexts()[QSA.index(23)]
    arr = np.load(ROOT / "role-axes.npz")
    first = torch.from_numpy(arr["wrap"][5]).float()
    second = torch.from_numpy(arr["ordinal"][5]).float()
    v = first - ((first * second).sum(-1, keepdim=True) / second.square().sum(-1, keepdim=True)) * second
    ts = [t + p for p in [-1, 0] for t in (T, S, D)]
    inp = rows("model.layers.22.mlp.input", ts)
    pre = rows("model.layers.21.output", ts)
    end = rows("model.layers.22.output", ts)
    _, ai = mix(pre, "layers.22.attn_hyper_connection")
    mid = pre + ai[:, :, None] * delta(22, ts, {})["write"][:, None]
    _, inj = mix(mid, "layers.22.mlp_hyper_connection")
    route, shared = router(22, inp)
    ids = (route.sum(0) > 0).nonzero().flatten().tolist()
    tensor = collect({22: ids})
    items = []
    features = []
    for b, p in [(0, -1), (3, 0)]:
        triplet = slice(b, b + 3)
        vec = v[p + 3]
        vec = vec / (x[outside, p + 3] @ vec).std()

        def read(z):
            return mix(z, "layers.23.attn_hyper_connection")[0] @ vec

        base = end[b + 1 : b + 3].mean(0)
        path = (
            base + ((torch.arange(128) + 0.5) / 128)[:, None, None] * (end[b] - base)
        ).requires_grad_()
        grad = torch.autograd.grad(read(path).sum(), path)[0].mean(0)
        og = read(end[b : b + 1])
        est = torch.zeros_like(end[triplet])
        indices = (route[triplet].sum(0) > 0).nonzero().flatten().tolist() + ["shared"]
        summary = []
        terms = []
        for e in indices:

            def mat(name):
                if e == "shared":
                    return weight(prefix(22) + "shared_expert." + name + "_proj.weight").float()
                return dequant(tensor, prefix(22) + f"experts.{e}." + name + "_proj")

            x0 = inp[triplet]
            r = shared[triplet, 0] if e == "shared" else route[triplet, e]
            act = F.silu(x0 @ mat("gate").T) * (x0 @ mat("up").T)
            down = mat("down")
            amps = act[:, None] * inj[triplet, :, None] * r[:, None, None]
            write = amps @ down.T
            est += write
            dif = amps[0] - amps[1:].mean(0)
            values = ((grad @ down) * dif).sum(0)
            shift = write[0] - write[1:].mean(0)
            summary.append(
                dict(
                    step=p,
                    expert=e,
                    target=float(r[0]),
                    first=float(r[1]),
                    second=float(r[2]),
                    ig=float(values.sum()),
                    drop=float(og - read(end[b : b + 1] - shift)),
                )
            )
            for ch in values.abs().argsort(descending=True)[:10].tolist():
                part = dif[:, ch, None] * down[:, ch]
                terms.append(
                    dict(
                        step=p,
                        expert=e,
                        neuron=ch,
                        ig=float(values[ch]),
                        drop=float(og - read(end[b : b + 1] - part)),
                        target=float(act[0, ch]),
                        first=float(act[1, ch]),
                        second=float(act[2, ch]),
                    )
                )
        actual = end[triplet] - mid[triplet]
        cosine = float(torch.cosine_similarity(est.flatten(1), actual.flatten(1)).min())
        error = float((est - actual).norm() / actual.norm())
        total = float(((actual[0] - actual[1:].mean(0)) * grad).sum())
        for rec in summary:
            rec.update(min_cos=cosine, relative_error=error, observed=total)
        items += sorted(summary, key=lambda r: -abs(r["ig"]))
        features += sorted(terms, key=lambda r: -abs(r["ig"]))[:32]
        print(p, cosine, error, total, sum(r["ig"] for r in summary))
    save("role-experts.csv", items)
    save("role-neurons.csv", features)


if __name__ == "__main__":
    run()
