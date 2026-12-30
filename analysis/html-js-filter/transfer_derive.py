"""Compute the diagnostic last-layer edit directly from live GPU prefill states."""

import json
from pathlib import Path

import torch
from safetensors import safe_open


def derive():
    path = Path("/root/model")
    index = json.loads((path / "model.safetensors.index.json").read_bytes())["weight_map"]

    def load(name):
        key = f"model.language_model.layers.39.{name}.weight"
        with safe_open(path / index[key], framework="pt", device="cpu") as f:
            return f.get_tensor(key).float()

    def w(name):
        return load("attn_hyper_connection." + name)

    h = torch.stack(
        [
            torch.load(f"row-{i}.pt", map_location="cpu", weights_only=True).float()
            for i in (27613, 27642, 27760)
        ]
    )
    u = (
        h * (h.square().mean(dim=-1, keepdim=True) + 1e-6).rsqrt() * (1 + w("hc_norm").reshape(4, 2048))
    ).flatten(1)
    gate = (
        torch.nn.functional.silu(u @ w("input_mix_weight_down").T / 4) @ w("input_mix_weight_up").T
    ).sigmoid()
    x = ((gate * u).view(-1, 4, 2048).mean(1)).bfloat16().float()
    k = (x[:2] @ load("self_attn.k_proj").T).bfloat16().float().view(2, 2, 256)
    k = (
        (k * (k.square().mean(-1, keepdim=True) + 1e-6).rsqrt() * (1 + load("self_attn.k_norm")))
        .bfloat16()
        .float()
    )
    diff = (k[0] - k[1]).repeat_interleave(8, 0)
    diff[:, :64] = 0
    q = load("self_attn.q_proj").view(16, 512, 2048)[:, :256] @ x[-1]
    grad = diff * (1 + load("self_attn.q_norm")) / 16
    grad -= q * (q * grad).sum(1, keepdim=True) / q.square().sum(1, keepdim=True)
    grad /= q.square().mean(1, keepdim=True).sqrt()
    update = grad / grad.square().sum(1, keepdim=True)
    torch.save(dict(write=dict(fixed=update), read=x[-1] / x[-1].square().sum()), "address-main-39.pt")


if __name__ == "__main__":
    derive()
