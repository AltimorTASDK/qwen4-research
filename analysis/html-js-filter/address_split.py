"""Give late heads the earlier helper-versus-regex odds, keeping their total mass fixed."""

import torch

from address import S, U, finish, state
from forecast_draft import cache
from forecast_lens import ID, SC, URL, T
from readouts import WORDS, save


def run():
    buf = cache(T + 2)
    st = state(buf, T, 1)
    early = state(buf, T, 3)
    cols = [int((st["ix"] == s).nonzero()[0]) for s in [U, S]]
    pair = st["k"][:, cols]
    assert torch.equal(pair, early["k"][:, [int((early["ix"] == s).nonzero()[0]) for s in [U, S]]])
    base = st["logits"][0]
    old = base[:, cols]
    orig = old.logsumexp(-1, keepdim=True)
    dq = early["qr"][0] - st["qr"][0]
    cases = [("base", "all", base)]
    for part, sl in [("both", slice(None)), ("rotary", slice(64)), ("fixed", slice(64, None))]:
        new = old + torch.einsum("hd,hkd->hk", dq[:, sl], pair[:, :, sl]) / 16
        z = base.clone()
        z[:, cols] = new.log_softmax(-1) + orig
        assert torch.allclose(z.softmax(1)[:, cols].sum(1), base.softmax(1)[:, cols].sum(1), atol=1e-5)
        cases.append((part, "all", z))
        for heads in [[11, 12]] + [[i] for i in range(16)]:
            partial = base.clone()
            partial[heads] = z[heads]
            cases.append((part, ",".join(map(str, heads)), partial))
    results = []
    scores = finish(st, torch.stack([z for _, _, z in cases]))
    for (part, heads, z), s in zip(cases, scores):
        p = s.softmax(0)
        mass = z.softmax(-1).mean(0)
        results.append(
            dict(
                part=part,
                heads=heads,
                best=WORDS[s.argmax()],
                p_url=float(p[URL]),
                p_cap=float(p[ID["URL"]]),
                p_SC=float(p[SC]),
                gap=float(s[URL] - s[SC]),
                m_url=float(mass[cols[0]]),
                m_SC=float(mass[cols[1]]),
            )
        )
    save("address-split.csv", results)


if __name__ == "__main__":
    run()
