"""Matched letter-case substitutions. Reserve all 37 pilot names and their case variants."""

import random
import re

import torch

from address import S, T, state
from feature_draft import out
from feature_lexical import replacement
from forecast_draft import bf, cache
from forecast_gate import load
from forecast_lens import ID, SC, URL
from forecast_rollout import HEAD
from readouts import rows, save


def run():
    pilot = {r["name"].lower() for r in load("feature-names.csv")}
    options = sorted(
        w
        for w in ID
        if w not in pilot and re.fullmatch("[a-z]{2,10}", w) and w.upper() in ID and w.title() in ID
    )
    names = random.Random(25).sample(options, min(256, len(options)))
    ids = torch.tensor([[ID[w], ID[w.upper()], ID[w.title()]] for w in names])
    st = state(cache(T + 2), T, 1)
    p = st["logits"][0].softmax(-1)
    ix = st["ix"] == S
    base = (p[:, None] @ st["v"]).squeeze(1)
    g = st["g"][0].sigmoid()
    h = rows("model.layers.39.output", [S])
    v = replacement(h, ids.flatten().tolist()).view(len(ids), 3, 2, 256)
    diff = v[:, 0, 1] - v[:, 1, 1]
    data = []
    for c in diff.abs().mean(0).argsort(descending=True).tolist():
        data.append(
            dict(
                channel=c,
                lower=float(v[:, 0, 1, c].mean()),
                upper=float(v[:, 1, 1, c].mean()),
                title=float(v[:, 2, 1, c].mean()),
                mean_abs=float(diff[:, c].abs().mean()),
                mean=float(diff[:, c].mean()),
                positive=int((diff[:, c] > 0).sum()),
                n=len(ids),
            )
        )
    save("feature-case-axes.csv", data)

    def intervene(mask):
        d = (v[:, :, 1] - st["v"][8, ix]) * mask
        heads = base.repeat(len(ids) * 3, 1, 1)
        heads[:, 8:] += p[8:, ix] * d.flatten(0, 1)[:, None]
        return torch.cat([out(st, H) for H in bf(heads * g).split(128)]).view(len(ids), 3, -1)

    selected = torch.zeros(256)
    selected[[192, 149]] = 1
    w = HEAD[ids[:, 0]].float() - HEAD[ids[:, 1]].float()
    target = HEAD[URL].float() - HEAD[SC].float()
    records = []
    for label, mask in [
        ("pair", selected),
        ("rest", 1 - selected),
        ("group", torch.ones_like(selected)),
    ]:
        z = intervene(mask)
        change = z[:, 0] - z[:, 1]
        case = change @ w.T
        for j, name in enumerate(names):
            records.append(
                dict(
                    edit=label,
                    name=name,
                    d192=float(diff[j, 192]),
                    d149=float(diff[j, 149]),
                    d_url_SC=float(change[j] @ target),
                    own=float(case[j, j]),
                    other=float((case[j].sum() - case[j, j]) / (len(ids) - 1)),
                    **{k: float(y @ target) for k, y in zip(["lower", "upper", "title"], z[j])},
                )
            )
    save("feature-case.csv", records)
    print(len(options), len(names), data[:3])


if __name__ == "__main__":
    run()
