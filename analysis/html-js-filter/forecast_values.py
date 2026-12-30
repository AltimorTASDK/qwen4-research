"""Change only the next embedding in one historical MTP K/V, fixing retrieval groups."""

import torch

from forecast_draft import cache, fuse, kv, mix
from forecast_lens import ID, SC, URL, T
from forecast_rollout import draft_step, predict
from readouts import TRACE, WORDS, rows, save


def run():
    buf = cache(T + 1)
    records = []
    for d in [1, 3]:
        past = []
        h = rows("model.layers.39.output", [T - d])
        for t in range(T - d, T - 1):
            h, *_ = draft_step(h, torch.tensor([t]), [TRACE.ids[t + 1]], buf, past)
        jobs = []
        for source in (27641, 27612, 27656):
            h0 = rows("model.layers.39.output", [source])
            original_k, original_v = [v[source].clone() for v in buf[:2]]
            try:
                for token in ["SC", "url", "event", "has", "norm"]:
                    z = fuse(h0, [ID[token]])
                    x = mix(z, "layers.0.attn_hyper_connection")[0]
                    k, v, _ = kv(x, torch.tensor([source]))
                    if ID[token] == TRACE.ids[source + 1]:
                        assert torch.allclose(original_k.float(), k[0], atol=0.03, rtol=0.05)
                        assert torch.allclose(original_v.float(), v[0], atol=0.03, rtol=0.05)
                    for mode in ["K", "V", "KV"]:
                        buf[0][source] = k[0] if "K" in mode else original_k
                        buf[1][source] = v[0] if "V" in mode else original_v
                        _, o, _, indices, p = draft_step(
                            h, torch.tensor([T - 1]), [696], buf, past.copy()
                        )
                        jobs.append(
                            (source, token, mode, o, float((p * (indices == source)).sum(2).mean()))
                        )
            finally:
                buf[0][source] = original_k
                buf[1][source] = original_v
        scores = predict(torch.cat([j[3] for j in jobs]))
        for (source, token, mode, _, mass), s in zip(jobs, scores):
            p = s.softmax(0)
            records.append(
                dict(
                    steps=d,
                    key=source,
                    was=WORDS[TRACE.ids[source + 1]],
                    replacement=token,
                    mode=mode,
                    mass=mass,
                    best=WORDS[p.argmax()],
                    p_replacement=float(p[ID[token]]),
                    p_url=float(p[URL]),
                    p_cap=float(p[ID["URL"]]),
                    p_SC=float(p[SC]),
                )
            )
    save("forecast-values.csv", records)


if __name__ == "__main__":
    run()
