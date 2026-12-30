"""Orthogonalize the layer-39 edit against the two earlier if-underscore queries."""

import torch

from readouts import rows
from weights import weight


def run():
    p = torch.load("address-main-39.pt", weights_only=True)
    x = rows("model.layers.39.self_attn.input", [27641, 27656, 27760])
    q = torch.linalg.qr(x[:2].T).Q
    r = x[-1] - q @ (q.T @ x[-1])
    read = r / (r @ x[-1])
    write = p["write"]["fixed"]
    edit = torch.tensor([0, 1, 1, 1, 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 1, 0])[:, None] * write
    w = (
        weight("model.language_model.layers.39.self_attn.q_proj.weight")
        .float()
        .view(16, 512, 2048)[:, :256]
    )
    for key, inp in [("base", p["read"]), ("contrast", read)]:
        print(
            key,
            "gain",
            x @ inp,
            "relative at scale 6",
            float(((w + 6 * edit[:, :, None] * inp).bfloat16().float() - w).norm() / w.norm()),
        )
    torch.save(dict(read=read, write=dict(fixed=write)), "address-protected.pt")


if __name__ == "__main__":
    run()
