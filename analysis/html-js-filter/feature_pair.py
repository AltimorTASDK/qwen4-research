"""Compute raw MTP log-odds between earlier calls from instrumented pre-mixer rows."""

import csv
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open


def run():
    torch.set_num_threads(6)
    folder = Path("/root/model")
    index = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]

    def w(k):
        key = ("model.language_model.embed_tokens" if k == "emb" else "mtp." + k) + ".weight"
        with safe_open(folder / index[key], framework="pt", device="cpu") as f:
            return f.get_tensor(key)

    def bf(x):
        return x.bfloat16().float()

    def rms(x, k):
        return bf(
            x * (x.square().mean(-1, keepdim=True) + 1e-6).rsqrt() * (1 + w(k).float().view(x.shape[1:]))
        )

    def rope(x, pos):
        theta = pos[:, None] * (1e7 ** (-torch.arange(0, 64, 2).float() / 64))
        theta = theta.repeat(1, 2)[:, None]
        u, v, o = x.split([32, 32, 192], -1)
        return torch.cat([bf(x[..., :64] * theta.cos() + torch.cat([-v, u], -1) * theta.sin()), o], -1)

    rows = list(csv.DictReader(open("feature-live.csv")))
    tasks = json.loads(Path("feature-prompts.json").read_text())
    assert len(rows) == 7 * len(tasks)
    h = torch.stack(
        [torch.load(f"features-{i}.pt", weights_only=True) for i in range(len(rows))]
    ).float()
    toks = torch.tensor([[int(r["first"]), int(r["second"]), 696] for r in rows])
    idx = torch.tensor([r["positions"] for r in tasks]).repeat_interleave(7, 0)
    idx[:, -1] -= 1
    e = w("emb")
    raw = h.reshape(-1, 8192)
    hidden = bf(rms(raw, "pre_fc_norm_hidden").view(-1, 4, 2048) @ w("fc_hidden").float().T)

    def project(t):
        embed = bf(rms(e[t.flatten()].float(), "pre_fc_norm_embedding") @ w("fc_embedding").float().T)
        m = "layers.0.attn_hyper_connection."
        u = rms(bf(embed[:, None] + hidden), m + "hc_norm").flatten(1)
        gate = (
            F.silu(u @ w(m + "input_mix_weight_down").float().T / 4)
            @ w(m + "input_mix_weight_up").float().T
        ).sigmoid()
        x = bf((u * gate).view(-1, 4, 2048).mean(1))
        a = "layers.0.self_attn."
        q = bf(x[2::3] @ w(a + "q_proj").float().T).view(-1, 16, 512)[:, :, :256]
        q = rope(rms(q.flatten(0, 1), a + "q_norm").view(-1, 16, 256), idx[:, 2])
        k = bf(x @ w(a + "k_proj").float().T).view(-1, 2, 256)
        k = rope(rms(k.flatten(0, 1), a + "k_norm").view(-1, 2, 256), idx.flatten()).view(-1, 3, 2, 256)
        return ((k[:, 0] - k[:, 1]).repeat_interleave(8, 1) * q).sum(-1) / 16

    real = project(toks)
    matched = toks.clone()
    matched[:, :2] = 3423
    both = project(matched)
    for i, r in enumerate(rows):
        for tag, x in [("raw", real), ("same", both)]:
            r[tag] = float(x[i].mean())
            for h in [5, 10, 11, 12, 14]:
                r[f"{tag}{h}"] = float(x[i, h])
    with open("feature-test.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print("done", len(rows))


if __name__ == "__main__":
    run()
