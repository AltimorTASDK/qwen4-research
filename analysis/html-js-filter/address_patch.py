"""Diagnostic rank-one edits to Q in the MTP layer. Never write to model files."""

import torch

from address import S, U, finish, state
from forecast_draft import a, bf, cache, rms, rotate
from forecast_lens import ID, SC, URL, T
from readouts import WORDS, save


def design(buf):
    late = state(buf, T, 1)
    early = state(buf, T, 3)
    x = late["x"][0]
    W = a("q_proj").view(16, 512, -1)[:, :256]
    raw = W @ x
    raw0 = W @ early["x"][0]
    # Edit only the query rows. Scale the update to match the original
    # unnormalized query's per-head RMS in the transport direction.
    transport = raw0 * raw.norm(dim=1, keepdim=True) / raw0.norm(dim=1, keepdim=True) - raw
    diff = (late["k"][:, late["ix"] == U] - late["k"][:, late["ix"] == S])[:, 0]
    # Linearize q_norm via tangent projection, then set the first-order
    # gain of the url vs SC key pair to one score unit per head.
    c = late["idx"].item()

    def edit(part):
        grad = diff.clone()
        if part == "fixed":
            grad[:, :64] = 0
        elif part == "position":
            grad[:, 64:] = 0
        if part != "fixed":
            from forecast_draft import COS, SIN

            g = grad[:, :64]
            grad[:, :64] = g * COS[c] - torch.cat([-g[:, 32:], g[:, :32]], 1) * SIN[c]
        grad = grad * (1 + a("q_norm")) / 16
        grad -= raw * (grad * raw).sum(1, keepdim=True) / raw.square().sum(1, keepdim=True)
        grad /= raw.square().mean(1, keepdim=True).sqrt()
        return grad / grad.square().sum(1, keepdim=True)

    factors = {"transport": transport, **{name: edit(name) for name in ["fixed", "position", "all"]}}
    torch.save(dict(q_delta=factors, read=x / x.square().sum()), "address-patch.pt")
    return factors, x / x.square().sum()


def run():
    buf = cache(T + 1)
    factors, read = design(buf)
    W = a("q_proj").view(16, 512, -1)[:, :256]
    cases = [("base", 0, torch.zeros_like(W[:, :, 0]))]
    for name, v in factors.items():
        for scale in [0.5, 1, 1.5, 2, 3, 4, 6]:
            cases.append((name, scale, scale * v))
    results = []
    for d in [1, 2, 3, 4]:
        st = state(buf, T, d)
        # Materialize the updated weight and round it to checkpoint precision.
        y = torch.stack([(bf(W + v[:, :, None] * read) @ st["x"][0]) for name, scale, v in cases])
        q = rms(bf(y), a("q_norm"))
        qr = rotate(q, st["idx"].expand(len(q)))
        logits = torch.einsum("bhd,hnd->bhn", qr, st["k"]) / 16
        logits[0] = st["logits"][0]
        out = finish(st, logits)
        for (name, scale, v), s, z in zip(cases, out, logits):
            p = s.softmax(0)
            m = z.softmax(-1).mean(0)
            results.append(
                dict(
                    steps=d,
                    edit=name,
                    scale=scale,
                    norm=float((bf(W + v[:, :, None] * read) - W).norm() / W.norm()),
                    best=WORDS[s.argmax()],
                    p_url=float(p[URL]),
                    p_SC=float(p[SC]),
                    p_cap=float(p[ID["URL"]]),
                    gap=float(s[URL] - s[SC]),
                    att_url=float(m[st["ix"] == U]),
                    att_SC=float(m[st["ix"] == S]),
                )
            )
    save("address-patch.csv", results)


if __name__ == "__main__":
    run()
