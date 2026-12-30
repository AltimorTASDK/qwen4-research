"""Separate the matched prefix from the name embedding and compare the real model's keys."""

import torch

from address import D, S, U, finish, project, state
from forecast_draft import bf, cache, rms, rotate
from forecast_lens import ID, SC, URL, T
from readouts import TRACE, WORDS, rows, save
from weights import weight


def run():
    st = state(cache(T + 1), T, 1)
    selected = [U, S, D, 27535, 27591, 24905, 24161, 27599]
    h = rows("model.layers.39.output", selected)
    cases = []
    for i, pos in enumerate(selected):
        for bits in [15] if i == 1 else range(1, 16):
            cases.append(
                (i, bits, torch.stack([h[i, j] if bits & (1 << j) else h[1, j] for j in range(4)]))
            )
    keys = project(torch.stack([c[2] for c in cases]), [SC] * len(cases), torch.full((len(cases),), S))
    z = st["logits"].expand(len(keys), -1, -1).clone()
    z[:, :, st["ix"] == S] = (keys * st["qr"]).sum(2, keepdim=True) / 16
    scores = finish(st, z)
    records = []
    for (i, bits, _), s, logits in zip(cases, scores, z):
        p = s.softmax(0)
        records.append(
            dict(
                donor=selected[i],
                before=WORDS[TRACE.ids[selected[i] - 1]],
                streams="".join(str(j) for j in range(4) if bits & (1 << j)),
                best=WORDS[s.argmax()],
                p_SC=float(p[SC]),
                p_url=float(p[URL]),
                p_cap=float(p[ID["URL"]]),
                mass=float(logits.softmax(1)[:, st["ix"] == S].mean()),
            )
        )
    save("address-streams.csv", records)

    history = []
    for layer in range(40):
        h = rows(f"model.layers.{layer}.output", [U, S, D])
        for left, r in [(U, S), (S, D)]:
            i, j = [selected.index(p) for p in (left, r)]
            for branch in range(4):
                cs = torch.cosine_similarity(h[i, branch], h[j, branch], dim=0)
                history.append(dict(layer=layer, stream=branch, left=left, right=r, cos=float(cs)))
    save("address-history.csv", history)
    result = []
    # Compare same-prefix and actual name rows in the main network. No change
    # to other keys in this pairwise log-odds diagnostic.
    for layer in range(3, 40, 4):

        def w(k):
            return weight(f"model.language_model.layers.{layer}.self_attn.{k}.weight").float()

        for qpos in [T - 1, T]:
            x = rows(f"model.layers.{layer}.self_attn.input", [qpos])
            q = bf(x @ w("q_proj").T).view(1, 16, 512)[:, :, :256]
            qr = rotate(rms(q, w("q_norm")), torch.tensor([qpos]))
            for off in [0, 1]:
                src = torch.tensor([U + off, S + off, D + off])
                v = rows(f"model.layers.{layer}.self_attn.input", src.tolist())
                key = rms(bf(v @ w("k_proj").T).view(-1, 2, 256), w("k_norm"))
                for name, idx in [
                    ("base", src),
                    ("swap", src[[1, 0, 2]]),
                    ("equal", src[[1, 1, 1]]),
                    ("swap_regex", src[[0, 2, 1]]),
                ]:
                    k = rotate(key, idx).repeat_interleave(8, 1)
                    dots = qr * k / 16
                    for head in range(16):
                        result.append(
                            dict(
                                layer=layer,
                                q=qpos,
                                offset=off,
                                edit=name,
                                head=head,
                                url=float(dots[0, head].sum()),
                                SC=float(dots[1, head].sum()),
                                other=float(dots[2, head].sum()),
                                delta=float((dots[1, head] - dots[0, head]).sum()),
                                rotary=float((dots[1, head] - dots[0, head])[:64].sum()),
                            )
                        )
    save("address-backbone.csv", result)


if __name__ == "__main__":
    run()
