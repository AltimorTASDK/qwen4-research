"""Trace a wording contrast in layer-23 attention input through earlier stream writes."""

import numpy as np
import torch

from readouts import rows, save
from revision_queries import mix
from role_replay import D, S, T, contexts, sites
from weights import QSA, ROOT


def run():
    records = []
    block = []
    X = contexts()
    raw = {k: torch.tensor(v).float() for k, v in np.load(ROOT / "role-axes.npz").items()}
    v1, v2 = raw["wrap"], raw["ordinal"]
    # Remove components parallel to the first/second lexical contrast.
    raw["wrap_minus_ordinal"] = v1 - v2
    raw["wrap_orthogonal"] = (
        v1 - ((v1 * v2).sum(-1, keepdim=True) / v2.square().sum(-1, keepdim=True).clamp_min(1e-12)) * v2
    )
    raw["recursive_minus_full"] = raw["explicit"] - raw["wrap"]
    ix = sites()
    outside = [i for i, t in enumerate(ix) if t not in [T, S, D]]
    for layer in (19, 23, 27, 31, 35, 39):
        j = QSA.index(layer)
        for p in [-1, 0]:
            loc = [T + p, S + p, D + p]
            resid = (
                torch.stack([rows(f"model.layers.{n}.output", loc) for n in range(layer)])
                if layer == 23
                else None
            )
            for key, vec in raw.items():
                target = vec[j, p + 3]
                score = X[j, :, p + 3] @ target
                std = score[outside].std()
                z = (score - score[outside].mean()) / std
                rec = dict(
                    layer=layer,
                    offset=p,
                    axis=key,
                    target=float(z[ix.index(T)]),
                    first=float(z[ix.index(S)]),
                    second=float(z[ix.index(D)]),
                    rank=1 + int((z > z[ix.index(T)]).sum()),
                )
                records.append(rec)
                if layer != 23 or key not in ("wrap", "wrap_orthogonal", "explicit"):
                    continue
                gap = resid[:, 0] - resid[:, 1:].mean(1)
                base = resid[-1, 1:].mean(0)

                def read(x):
                    return (mix(x, "layers.23.attn_hyper_connection")[0] @ target) / std

                line = (
                    base + ((torch.arange(128) + 0.5) / 128)[:, None, None] * gap[-1]
                ).requires_grad_()
                grad = torch.autograd.grad(read(line).sum(), line)[0].mean(0)
                increments = torch.diff(gap, dim=0, prepend=torch.zeros_like(gap[:1]))
                attr = (grad * increments).sum(-1)
                top = resid[-1, 0]
                score0 = read(top[None])
                total = score0 - read(base[None])
                drops = score0 - read(top - increments)
                assert abs(float(total) - float(attr.sum())) < 0.01
                for n, u in enumerate(attr):
                    block.append(
                        dict(
                            offset=p,
                            axis=key,
                            layer=n,
                            **{f"s{k}": float(w) for k, w in enumerate(u)},
                            ig=float(u.sum()),
                            drop=float(drops[n]),
                            total=float(total),
                        )
                    )
    save("role-contrasts.csv", records)
    save("role-origin.csv", block)


if __name__ == "__main__":
    run()
