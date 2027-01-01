"""Evaluate role axes learned on synthetic code at the saved underscore and earlier tokens."""

import sys

import numpy as np
import torch

from readouts import CACHE, TRACE, WORDS, lineno, save
from weights import QSA, ROOT

T = 27760
S = 27641
D = 27656
U = 27612


def sites():
    return [i for i in range(4, len(TRACE.ids) - 1) if TRACE.ids[i - 1 : i + 1] == [413, 696]]


def contexts():
    path = CACHE / "role-sites.pt"
    if not path.exists():
        data = []
        for layer in QSA:
            name = f"model.layers.{layer}.self_attn.input"
            data.append(
                torch.stack([TRACE.read_site(name, i - 3, i + 1)[0].bfloat16() for i in sites()])
            )
            print(layer, len(data[-1]), flush=True)
        torch.save(torch.stack(data), path)
    return torch.load(path, weights_only=True).float()


def probe():
    arr = np.load(ROOT / "role-axes.npz")
    x = contexts()
    ix = sites()
    results = []
    omit = [j for j, t in enumerate(ix) if t not in (T, S, D)]
    for label in arr.files:
        vec = torch.from_numpy(arr[label]).float()
        scores = torch.einsum("lntd,ltd->lnt", x, vec)
        for j, layer in enumerate(QSA):
            for d in range(4):
                s = scores[j, :, d]
                m = s[omit].mean()
                dev = s[omit].std()
                if dev == 0:
                    continue
                amp = vec[j, d].square().sum()
                results.append(
                    dict(
                        axis=label,
                        layer=layer,
                        offset=d - 3,
                        token=repr(WORDS[TRACE.ids[T - 3 + d]]),
                        norm=float(amp.sqrt()),
                        target_z=float((s[ix.index(T)] - m) / dev),
                        first_z=float((s[ix.index(S)] - m) / dev),
                        second_z=float((s[ix.index(D)] - m) / dev),
                        rank=int((s > s[ix.index(T)]).sum()) + 1,
                        sd_per_unit=float(dev / amp),
                        best_line=lineno(ix[int(s.argmax())]),
                    )
                )
    save("role-natural.csv", results)


if __name__ == "__main__":
    if "cache" in sys.argv:
        contexts()
    else:
        probe()
