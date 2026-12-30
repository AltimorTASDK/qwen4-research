"""Let an intervention on sparse reads change subsequent queries at the same token.

No key, value, index, linear-attention or MoE update is regenerated. Compare
the baseline-anchored query changes with the direct paths in revision_paths.
"""

import torch
import torch.nn.functional as F

import attention as att
from readouts import TRACE, VOC, WORDS, maps, rows, save
from revision_paths import CASES
from weights import QSA, initialize, weight


def mix(x, name):
    def w(k):
        return weight(f"model.language_model.{name}.{k}.weight").float()

    norm = x * (x.square().mean(-1, keepdim=True) + 1e-6).rsqrt()
    u = (norm * (1 + w("hc_norm").view(4, -1))).flatten(-2)
    gate = (F.silu(u @ w("input_mix_weight_down").T / 4) @ w("input_mix_weight_up").T).sigmoid()
    z = (gate * u).view(*x.shape).mean(-2)
    if name == "hyper_connection_mixer":
        return z
    return z, 2 * (u @ w("block_inject_weight").T / 4).sigmoid()


def run():
    qs = [27750, 27760, 27129, 34030]
    n = att.N = max(qs) + 1
    att.POS = torch.tensor(qs)
    angles = torch.outer(torch.arange(n), 1e7 ** (-torch.arange(0, 64, 2).float() / 64)).repeat(1, 2)
    att.COS, att.SIN = angles.cos(), angles.sin()
    W = VOC.tensor("lm_head.weight")
    R = maps(True)
    ref = rows("model.layers.39.output", qs)
    states = {}
    records = []
    for j, q in enumerate(qs):
        spans = dict(baseline=(0, 0), **CASES[q][2])
        states[q] = [
            (label, a, b, start, until)
            for label, (a, b) in spans.items()
            for start, until in (
                [(3, 39)] if label == "baseline" else [(3, 23), (3, 31), (3, 39)] + [(layer, layer) for layer in QSA]
            )
        ]
    changes = {q: torch.zeros(len(states[q]), 4, 2048) for q in qs}
    for layer in QSA:

        def w(k):
            return weight(f"model.language_model.layers.{layer}.self_attn.{k}.weight").float()

        x = TRACE.read_site(f"model.layers.{layer}.self_attn.input", 0, n)[0].float()
        obj = att.attention(layer, x, R, W)
        h = rows(f"model.layers.{layer - 1}.output", qs)
        for j, q in enumerate(qs):
            info = states[q]
            keys = obj["indices"][j]
            k = att.rope(att.rms(att.bf(x[keys] @ w("k_proj").T).view(-1, 2, 256), w("k_norm")), keys)
            v = att.bf(x[keys] @ w("v_proj").T).view(-1, 2, 256)
            u, inject = mix(h[j] + changes[q], f"layers.{layer}.attn_hyper_connection")
            query, g = (u @ w("q_proj").T).view(-1, 16, 512).chunk(2, -1)
            query = query * (query.square().mean(-1, keepdim=True) + 1e-6).rsqrt() * (1 + w("q_norm"))
            # Rotate float change, anchoring every row to the original sparse distribution.
            dq = query - query[:1]
            a, b, c = dq.split([32, 32, 192], -1)
            dq = torch.cat([dq[..., :64] * att.COS[q] + torch.cat([-b, a], -1) * att.SIN[q], c], -1)
            mask = torch.stack(
                [(keys >= lo) & (keys < hi) & (start <= layer <= until) for _, lo, hi, start, until in info]
            )
            probs = []
            parts = []
            for group in range(2):
                s = slice(group * 8, group * 8 + 8)
                score = obj["p"][j, s].log() + dq[:, s] @ k[:, group].T / 16
                p = score.masked_fill(mask[:, None], -torch.inf).softmax(-1)
                probs.append(p)
                parts.append((p @ v[:, group]) * g[:, s].sigmoid())
            z = (torch.cat(parts, 1).flatten(1) @ w("o_proj").T)[:, None, :] * inject[:, :, None]
            changes[q] = changes[q] + (z - z[:1])
            assert changes[q].isfinite().all()
            probs = torch.cat(probs, 1)

            def mass(t):
                return probs[:, :, keys == t].sum(-1).mean(1)

            sc, url = mass(27642), mass(27613)
            plus, minus, _ = CASES[q]
            d = W[WORDS.index(plus)].float() - W[WORDS.index(minus)].float()
            gap = mix(ref[j] + changes[q], "hyper_connection_mixer") @ d
            for i, (label, lo, hi, start, until) in enumerate(info):
                if layer < start:
                    continue
                records.append(
                    dict(
                        q=q,
                        span=label,
                        mask_from=start,
                        mask_through=until,
                        layer=layer,
                        plus=plus,
                        minus=minus,
                        support=float(gap[0] - gap[i]),
                        gap=float(gap[i]),
                        match_mass=float(sc[i]) if q == 27760 else "",
                        def_mass=float(url[i]) if q == 27760 else "",
                    )
                )
        print(layer, flush=True)
    save("revision-queries.csv", records)


if __name__ == "__main__":
    initialize(QSA, include_head=False)
    run()
