"""R-lens trajectory vs calibrated positions in the same saved chat."""

import json

import torch

from readouts import TRACE, VOC, WORDS, lineno, maps, rows, save, text

T = 27760
URL, SC = 1050, 3423
ID = {word: i for i, word in enumerate(WORDS)}
UG = [ID[w] for w in ("url", " url", "URL", "_url", "Url") if w in ID]
SG = [ID[w] for w in ("SC", "HEME", "SCHEME", "scheme", "Scheme", "_SCHEME") if w in ID]


def sites():
    return [t for t in range(1, len(TRACE.ids) - 1) if TRACE.ids[t - 1] == 413 and TRACE.ids[t] == 696]


def prefix(t):
    return dict(
        token=t,
        line=lineno(t),
        actual=WORDS[TRACE.ids[t + 1]],
        context=text(t - 5, t + 9).replace("\n", " "),
    )


def run():
    head = VOC.tensor("lm_head.weight")
    R = maps()
    primary = list(range(T - 15, T + 1))
    controls = sites()
    ts = sorted(set(primary + [t - j for t in controls for j in range(6)]))
    ids = torch.tensor([ts.index(t) for t in primary])
    js = torch.tensor([ts.index(t - j) for t in controls for j in range(6)])
    samples = []
    details = []
    lex = [URL, SC, *UG, *SG]
    for layer in range(39):
        if layer < 15:
            v = rows(f"model.layers.{layer}.output", primary)
            h = v @ R[layer].T
        else:
            v = rows(f"model.layers.{layer}.output", ts)
            allh = v[:, 2] @ R[layer].T
            h = v[ids] @ R[layer].T
            assert torch.allclose(h[:, 2], allh[ids], atol=2e-4)
            sc = allh[js] @ head[lex].float().T
            ug = sc[:, 2 : 2 + len(UG)].mean(-1)
            sg = sc[:, 2 + len(UG) :].mean(-1)
            formatted = [prefix(t) for t in controls]
            for i, (s, u, g) in enumerate(zip(sc, ug, sg)):
                samples.append(
                    dict(
                        **formatted[i // 6],
                        offset=-(i % 6),
                        layer=layer,
                        url=float(s[0]),
                        SC=float(s[1]),
                        gap=float(s[0] - s[1]),
                        family=float(u - g),
                    )
                )
        details.extend((layer, t, b, z) for t, branch in zip(primary, h) for b, z in enumerate(branch))
        if layer % 5 == 0:
            print(layer, flush=True)
    save("forecast-controls.csv", samples)
    for t, z in zip(primary, rows("model.final_norm.output", primary)):
        details.append((40, t, -1, z))
    records = []
    for j in range(0, len(details), 180):
        part = details[j : j + 180]
        z = torch.stack([d[3] for d in part])
        scores = torch.cat([z @ w.float().T for w in head.split(16384)], 1)
        ranks = [
            (scores > scores[:, k, None]).sum(1) + 1
            for k in [URL, SC, ID["scheme"], ID["Scheme"], ID["URL"]]
        ]
        top = scores.topk(6).indices
        for i, (layer, t, b, _) in enumerate(part):
            s = scores[i]
            prob = s.softmax(0) if layer == 40 else None
            records.append(
                dict(
                    t=t,
                    token=json.dumps(text(t, t + 1)),
                    layer=layer if layer != 40 else "final",
                    branch=b,
                    url=float(s[URL]),
                    SC=float(s[SC]),
                    gap=float(s[URL] - s[SC]),
                    family=float(s[UG].mean() - s[SG].mean()),
                    url_rank=int(ranks[0][i]),
                    SC_rank=int(ranks[1][i]),
                    scheme_rank=int(ranks[2][i]),
                    cap_scheme_rank=int(ranks[3][i]),
                    cap_URL_rank=int(ranks[4][i]),
                    p_url=float(prob[URL]) if layer == 40 else "",
                    p_SC=float(prob[SC]) if layer == 40 else "",
                    p_next=float(prob[TRACE.ids[t + 1]]) if layer == 40 else "",
                    top=json.dumps([WORDS[k] for k in top[i]], ensure_ascii=False),
                )
            )
    save("forecast-lens.csv", records)


if __name__ == "__main__":
    run()
