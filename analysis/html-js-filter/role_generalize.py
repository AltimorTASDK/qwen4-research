"""Estimate routed responses of replay-selected units to cue changes in short programs."""

import csv

import torch
import torch.nn.functional as F
from safetensors import safe_open

from role_axes import cases, load
from role_live import idx


def run():
    torch.set_num_threads(4)
    rows = []
    with safe_open("/root/model/model-00003-of-00004.safetensors", framework="pt") as shard:

        def w(key):
            return shard.get_tensor("model.language_model.layers.22." + key)

        def mix(x, name):
            def wt(k):
                return w(name + "_hyper_connection." + k + ".weight").float()

            norm = x * (x.square().mean(-1, keepdim=True) + 1e-6).rsqrt()
            u = (norm * (1 + wt("hc_norm").view(4, -1))).flatten(-2)
            gate = (
                F.silu(u @ wt("input_mix_weight_down").T / 4) @ wt("input_mix_weight_up").T
            ).sigmoid()
            return (gate * u).view(*x.shape).mean(-2), 2 * (
                u @ wt("block_inject_weight").T / 4
            ).sigmoid()

        samples = [
            idx(*m, cue, where=where)
            for m in cases(range(4))
            for where in ("near", "far")
            for cue in (
                [
                    "prefix",
                    "suffix",
                    "first",
                    "second",
                    "full",
                    "recursive",
                    "both",
                    "same",
                    "none",
                    "selfcall",
                ]
                if where == "near"
                else ["prefix", "suffix", "first", "second", "full", "recursive"]
            )
        ]
        h = torch.stack([load(i)["h"][22, -2:].float() for i in samples])
        out = torch.stack([load(i)["att"][22, -2:].float() for i in samples])
        after = torch.stack([load(i)["h"][23, -2:].float() for i in samples])
        att = out @ w("linear_attn.out_proj.weight").float().T
        mid = h + mix(h, "attn")[1].unsqueeze(-1) * att.unsqueeze(-2)
        inp, inj = mix(mid, "mlp")
        chosen = (inp @ w("mlp.gate.weight").float().T).topk(8)
        level = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])
        for e, units in [(113, [404, 78, 457]), (172, [314]), (57, [114])]:

            def mat(proj):
                key = f"mlp.experts.{e}.{proj}_proj.weight"
                a = w(key)
                return level[torch.stack([a & 15, a >> 4], -1).flatten(-2).long()] * (
                    w(key + "_scale").float() * w(key + "_scale_2")
                ).repeat_interleave(16, -1)

            r = ((chosen.indices == e) * chosen.values.softmax(-1)).sum(-1)
            act = F.silu(inp @ mat("gate").T) * (inp @ mat("up").T)
            down = mat("down")
            expert = (act @ down.T) * r[..., None]
            # Compare actual MLP write to this expert on each stream.
            actual = after - mid
            for k, i in enumerate(samples):
                for pos in [0, 1]:
                    d = dict(
                        id=i,
                        step=pos - 1,
                        expert=e,
                        route=round(float(r[k, pos]), 6),
                        inj=round(float(inj[k, pos, 1]), 5),
                        alignment=round(
                            float(F.cosine_similarity(expert[k, pos], actual[k, pos, 1], dim=0)), 5
                        ),
                    )
                    for j, ch in enumerate([404, 78, 457] if e == 113 else units + [None, None]):
                        d[f"unit{j}"] = ch
                        d[f"act{j}"] = round(float(act[k, pos, ch]), 6) if ch is not None else ""
                    rows.append(d)
    with open("role-units.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print("done", len(rows))


if __name__ == "__main__":
    run()
