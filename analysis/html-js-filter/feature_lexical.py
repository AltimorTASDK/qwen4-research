"""Test whether the shared value channels convey name spelling at fixed addresses."""

import torch

from address import S, state
from feature_draft import out, report
from feature_prompts import TRIPLES
from forecast_draft import a, bf, cache, fuse, mix
from forecast_lens import ID, SC, URL, T, sites
from forecast_rollout import HEAD
from readouts import TRACE, WORDS, rows, save


def replacement(h, tokens):
    x = mix(fuse(h, tokens), "layers.0.attn_hyper_connection")[0]
    return bf(x @ a("v_proj").T).view(-1, 2, 256)


def run():
    anchors = sites()
    buf = cache(max(anchors) + 1)
    st = state(buf, T, 1)
    ix = st["ix"] == S
    p = st["logits"][0].softmax(-1)
    base = (p[:, None] @ st["v"]).squeeze(1)
    g = st["g"][0].sigmoid()
    names = sorted(
        set(TRACE.ids[t + 1] for t in anchors)
        | {ID[n] for triple in TRIPLES for n in triple.split()}
        | {ID["URL"]}
    )
    h = rows("model.layers.39.output", [S])
    vals = replacement(h, names)
    delta = p[:, ix] * (vals.repeat_interleave(8, 1) - st["v"][:, ix].squeeze(1))
    # A group change modifies both heads 10 and 14 and all six siblings.
    masks = {}
    for k, heads, channels in [
        ("base", [], []),
        ("all", range(16), range(256)),
        ("group", range(8, 16), range(256)),
        ("pair", range(8, 16), [192, 149]),
        ("rest", range(8, 16), [192, 149]),
        ("192", range(8, 16), [192]),
        ("149", range(8, 16), [149]),
        ("two_heads", [10, 14], [192, 149]),
        ("other_heads", [8, 9, 11, 12, 13, 15], [192, 149]),
    ]:
        mask = torch.zeros_like(base)
        for j in heads:
            mask[j, list(channels)] = 1
        masks[k] = 1 - mask if k == "rest" else mask
    HS = torch.cat([bf((base + mask * delta) * g) for mask in masks.values()])
    Y = out(st, HS)
    scores = (Y @ HEAD[names].float().T).view(len(masks), len(names), -1)
    labels = []
    data = []
    for j, key in enumerate(masks):
        i = names.index(URL)
        labels.append(dict(edit=key))
        for r, word in enumerate(names):
            dif = scores[j, r] - scores[0, r]
            data.append(
                dict(
                    edit=key,
                    name=WORDS[word],
                    id=word,
                    v192=float(vals[r, 1, 192]),
                    v149=float(vals[r, 1, 149]),
                    d_name_SC=float(dif[r] - dif[names.index(SC)]),
                    d_url_SC=float(dif[i] - dif[names.index(SC)]),
                )
            )
    save("feature-names.csv", data)
    report("kv", labels, Y.view(len(masks), len(names), -1)[:, names.index(URL)])
    # Direct value changes at all real sites. The following name is the only varying input within each pair.
    data = []
    states = rows("model.layers.39.output", anchors)
    for i in range(0, len(anchors), 16):
        x = states[i : i + 16]
        v = replacement(x.repeat_interleave(len(names), 0), names * len(x)).view(
            len(x), len(names), 2, 256
        )
        for j, t in enumerate(anchors[i : i + 16]):
            ranks = v[j, :, 1].argsort(0, descending=True).argsort(0) + 1
            for c in [192, 149]:
                data.append(
                    dict(
                        token=t,
                        actual=WORDS[TRACE.ids[t + 1]],
                        channel=c,
                        observed=float(buf[1][t, 1, c]),
                        url=float(v[j, names.index(URL), 1, c]),
                        SC=float(v[j, names.index(SC), 1, c]),
                        rank_url=int(ranks[names.index(URL), c]),
                        rank_SC=int(ranks[names.index(SC), c]),
                        max_name=WORDS[names[v[j, :, 1, c].argmax()]],
                        min_name=WORDS[names[v[j, :, 1, c].argmin()]],
                    )
                )
    save("feature-sites.csv", data)
    print(len(names), len(anchors), flush=True)


if __name__ == "__main__":
    run()
