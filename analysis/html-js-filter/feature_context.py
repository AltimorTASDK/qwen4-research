"""Profile L39 V channels on natural positions outside the fitted prefix."""

from collections import Counter

import torch

from attention import bf
from forecast_lens import ID, URL, sites
from readouts import TRACE, WORDS, save
from weights import weight


def run():
    features = [(0, 1), (1, 87), (1, 114), (0, 186), (0, 45), (1, 79), (1, 179)]
    W = weight("model.language_model.layers.39.self_attn.v_proj.weight").float()[
        [g * 256 + c for g, c in features]
    ]
    pieces = []
    for a in range(0, len(TRACE.ids), 4096):
        x = TRACE.read_site("model.layers.39.self_attn.input", a, min(len(TRACE.ids), a + 4096))[
            0
        ].float()
        pieces.append(bf(x @ W.T))
    y = torch.cat(pieces)
    torch.save(y, ".cache/feature-reads.pt")
    allids = torch.tensor(TRACE.ids)
    keep = torch.arange(len(y)) >= 28000
    calls = torch.tensor([i + 1 for i in sites() if i >= 28000])
    records = []
    tests = []

    def auc(pos, neg):
        a = pos[:, None] - neg[None]
        return float(((a < 0).float() + 0.5 * (a == 0).float()).mean())

    for k, (g, c) in enumerate(features):
        vec = y[:, k]
        if c == 186:
            labels = (allids == URL) | (allids == ID["URL"])
            for kind, pool in [("suffix", keep.nonzero().flatten()), ("calls", calls)]:
                pos = vec[pool[labels[pool]]]
                other = pool[~labels[pool]]
                neg = vec[other]
                tests.append(
                    dict(
                        sample=kind,
                        n_pos=len(pos),
                        n_neg=len(neg),
                        auc=auc(pos, neg),
                        pos_min=float(pos.min()),
                        pos_max=float(pos.max()),
                        neg_min=float(neg.min()),
                        overlaps=int((neg <= pos.max()).sum()),
                        top_neg=" ".join(
                            repr(WORDS[i])
                            for i, _ in Counter(allids[other[neg.argsort()[:100]]].tolist()).most_common(
                                8
                            )
                        ),
                    )
                )
        for group, ix in [
            ("suffix", keep.nonzero().flatten()),
            ("calls", calls),
            ("calls_url", calls[allids[calls] == URL]),
            ("calls_other", calls[allids[calls] != URL]),
            *[
                (word, (keep & (allids == ID[word])).nonzero().flatten())
                for word in ("url", "URL", "SC", "scheme", "event", "is")
            ],
        ]:
            if not len(ix):
                continue
            v = vec[ix]

            def names(high):
                ids = allids[ix[v.argsort(descending=high)[:50]]].tolist()
                return " ".join(f"{repr(WORDS[t])}={n}" for t, n in Counter(ids).most_common(6))

            records.append(
                dict(
                    group=g,
                    channel=c,
                    subset=group,
                    n=len(ix),
                    mean=float(v.mean()),
                    std=float(v.std(unbiased=False)),
                    q05=float(v.quantile(0.05)),
                    q95=float(v.quantile(0.95)),
                    low=names(False),
                    high=names(True),
                )
            )
    save("feature-context.csv", records)
    save("feature-selectivity.csv", tests)


if __name__ == "__main__":
    run()
