"""Run each diagnostic MTP weight edit everywhere, with unchanged prefix K/V."""

import torch

from forecast_draft import a, bf, cache, fuse, mix
from forecast_gate import load
from forecast_rollout import draft_step, predict
from readouts import TRACE, WORDS, rows, save


def run():
    patch = torch.load("address-patch.pt", weights_only=True)
    wt = a("q_proj").view(16, 512, -1)[:, :256]
    base = wt.clone()
    variants = {"base": base}
    for label, scale in [("fixed", 2), ("position", 2), ("all", 2), ("transport", 2)]:
        variants[label] = bf(base + scale * patch["q_delta"][label][:, :, None] * patch["read"])
    # Remove components shared with legitimate preceding calls using only
    # two earlier occurrences with exactly the same operator and chosen name.
    xs = mix(
        fuse(rows("model.layers.39.output", [27640, 27655, 27759]), [696] * 3),
        "layers.0.attn_hyper_connection",
    )[0]
    q = torch.linalg.qr(xs[:2].T).Q
    r = xs[2] - q @ (q.T @ xs[2])
    r = r / (r @ xs[2])
    torch.save(dict(read=r, write=2 * patch["q_delta"]["fixed"]), "address-local.pt")
    variants["contrast"] = bf(base + 2 * patch["q_delta"]["fixed"][:, :, None] * r)
    print("relative change", float((variants["contrast"] - base).norm() / base.norm()), flush=True)
    scan = load("forecast-scan.csv")
    proposed = [int(r["t"]) for r in scan if r["proposes_under"] == "1"]
    non = [int(r["t"]) for r in scan if r["proposes_under"] == "0" and int(r["t"]) > 2048][::26]
    buf = cache(max(proposed + non) + 2)
    records = []
    try:
        for name, group in [("under", proposed), ("other", non)]:
            for off in range(0, len(group), 18):
                ts = group[off : off + 18]
                h = rows("model.layers.39.output", ts)
                follow = [696 if name == "under" else TRACE.ids[t + 1] for t in ts]
                for edit, w in variants.items():
                    wt.copy_(w)
                    _, z, *_ = draft_step(h, torch.tensor(ts), follow, buf, [])
                    scores = predict(z)
                    logp = scores.log_softmax(-1)
                    if edit == "base":
                        ref = logp
                    kl = (ref.exp() * (ref - logp)).sum(1)
                    for i, t in enumerate(ts):
                        gold = TRACE.ids[t + 2]
                        records.append(
                            dict(
                                t=t,
                                group=name,
                                follow=WORDS[follow[i]],
                                observed=int(TRACE.ids[t + 1] == follow[i]),
                                gold=WORDS[gold],
                                edit=edit,
                                best=WORDS[scores[i].argmax()],
                                p=float(logp[i].max().exp()),
                                unchanged=int(scores[i].argmax() == ref[i].argmax()),
                                kl=float(kl[i]),
                                p_gold=float(logp[i, gold].exp()),
                            )
                        )
                print(name, off, flush=True)
    finally:
        wt.copy_(base)
    save("address-controls.csv", records)


if __name__ == "__main__":
    run()
