"""Factorial role, wording and wrapper directions from two training families only."""

import csv
import itertools
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from role_live import QSA, TASKS, idx
from role_trace import pair

DIR = Path("/dev/shm/scan")
torch.set_num_threads(4)


@lru_cache(None)
def load(i):
    return torch.load(DIR / f"d{i}.pt", map_location="cpu", mmap=True, weights_only=True)


def contrast(tag, m):
    if tag == "words":
        return [idx(*m, s) for s in ("prefix", "suffix")]
    if tag == "combine":
        return [idx(*m, s) for s in ("first", "both")]
    if tag == "reuse":
        return [idx(*m, s) for s in ("first", "selfcall")]
    if tag == "far":
        return [idx(*m, s, where="far") for s in ["prefix", "suffix"][:: 1 - 2 * m[-1]]]
    if tag == "recurfar":
        return [idx(*m, s, where="far") for s in ("first", "recursive")]
    return pair(tag, m)


def cases(families):
    return list(itertools.product(families, [0, 1], [0, 1], [0, 1]))


def delta(tag, m, k):
    i, j = contrast(tag, m)
    return load(j)[k].float() - load(i)[k].float()


def table(name, rs):
    with open("role-" + name + ".csv", "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rs[0]))
        w.writeheader()
        w.writerows(rs)


def run():
    train = cases(range(2))
    test = cases(range(2, 4))
    vecs = {}
    groups = {
        "semantic": ["semantic", "abstract", "ordinal", "far", "wrap"],
        "ordinal": ["semantic", "abstract", "ordinal", "far"],
        "wrap": ["wrap", "explicit", "combine", "reuse", "remote", "recurfar", "semantic"],
        "explicit": ["wrap", "explicit", "combine", "reuse", "remote", "recurfar", "semantic"],
        "words": ["words", "semantic", "abstract", "ordinal"],
    }
    records = []
    for axis, targets in groups.items():
        print(axis, flush=True)
        for k in ["q", "x", "h", "att"]:
            v = sum(delta(axis, m, k) for m in train) / len(train)
            if k in ["att", "q"]:
                torch.save(v, DIR / (axis + "-" + k + ".pt"))
            if k == "x":
                vecs[axis] = v.numpy().astype("float16")
            # Input h at i is layer i-1 output. Record only completed blocks.
            if k == "h":
                v = v[1:]
                layers = list(range(39))
            elif k == "x":
                v = v.unsqueeze(2)
                layers = QSA
            else:
                continue
            for target in targets:
                data = torch.stack([delta(target, m, k) for m in test])
                data = data[:, 1:] if k == "h" else data.unsqueeze(3)
                dot = (data * v).sum(-1)
                proj = dot / v.square().sum(-1).clamp_min(1e-12)
                cos = dot / (data.norm(dim=-1) * v.norm(dim=-1)).clamp_min(1e-12)
                for n, layer in enumerate(layers):
                    for p in range(4):
                        for s in range(v.shape[2]):
                            if not v[n, p, s].norm() > 1e-5:
                                continue
                            q = proj[:, n, p, s]
                            records.append(
                                dict(
                                    axis=axis,
                                    test=target,
                                    site=k,
                                    layer=layer,
                                    stream=s if k == "h" else "-",
                                    step=p - 3,
                                    n=len(q),
                                    correct=int((q > 0).sum()),
                                    projection=round(float(q.mean()), 5),
                                    cosine=round(float(cos[:, n, p, s].mean()), 5),
                                    norm=round(float(v[n, p, s].norm()), 4),
                                )
                            )
    table("decode", records)
    np.savez_compressed("role-axes.npz", **vecs)


def attention():
    # Compare changes in actual causal attention to source groups. Each sequence fits the sparse budget.
    records = []
    for tag in ["semantic", "binding", "ordinal", "wrap", "explicit", "syntax", "abstract", "far"]:
        ms = cases(range(2) if tag == "syntax" else range(2, 4))
        visits = []
        for m in ms:
            pairvisits = []
            for i in contrast(tag, m):
                r = TASKS[i]
                e = load(i)["edge"]
                n = e.shape[-1]
                s = e.masked_fill(
                    torch.arange(n)[None, None, None, :] > torch.arange(n - 4, n)[None, :, None, None],
                    -torch.inf,
                )
                p = s.softmax(-1)
                # Link repeated names to the matching definition, even when definition order is reversed.
                d1, d2, h, a, b = r["src"]
                if m[2]:
                    d1, d2 = d2, d1
                word = [
                    u
                    for u, v in enumerate(r["ids"])
                    if v in (1118, 2018, 2400, 8978, 19900, 29812, 11690, 10029)
                ]
                selector = word[-1] if word and tag != "syntax" else 0
                values = []
                for t in (h, a, b, d1, d2):
                    values.extend([p[..., t], p[..., t + 1]])
                values.append(p[..., selector] if selector else torch.zeros_like(p[..., 0]))
                pairvisits.append(torch.stack(values, -1))
            visits.append(torch.stack(pairvisits))
        a, b = torch.stack(visits).mean(0).unbind()
        for j, layer in enumerate(QSA):
            for step in [2, 3]:
                for hd in range(16):
                    row = dict(tag=tag, layer=layer, step=step - 3, head=hd)
                    for name, t in [("base", a), ("change", b - a)]:
                        for field, val in zip(
                            ["u", "h", "a_", "a", "b_", "b", "da_", "da", "db_", "db", "cue"],
                            t[j, step, hd],
                        ):
                            row[name + "_" + field] = round(float(val), 6)
                    records.append(row)
    table("edges", records)


if __name__ == "__main__":
    run()
    attention()
