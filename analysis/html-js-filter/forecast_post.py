"""Sensitivity of the L35 intervention to downstream writes at the same position.

Keep the archived branch additions as the base. Recompute changes through the
intervening recurrent layers and the MoE blocks with dequantized expert weights.
"""

import torch
import torch.nn.functional as F

from attention import bf
from delta import unit
from forecast_draft import rotate
from forecast_gate import attend, gather, load, projections
from forecast_lens import SC, URL, T
from forecast_rollout import predict
from readouts import TRACE, WORDS, rows, save
from revision_queries import mix
from tail_experts import batch_expert, collect, router
from weights import QSA, initialize, weight


def recurrent(layer, x):
    def w(name):
        return weight(f"model.language_model.layers.{layer}.linear_attn.{name}").float()

    prefix = TRACE.read_site(f"model.layers.{layer}.linear_attn.input", 0, T)[0].float()

    def terms(u):
        beta = bf(u @ w("in_proj_b.weight").T).sigmoid()
        a = bf(u @ w("in_proj_a.weight").T)
        decay = -w("A_log").exp() * F.softplus(a + w("dt_bias"))
        return beta, decay

    b, logs = terms(prefix)
    count = int((logs.flip(0).cumsum(0).amax(1) > -28).sum()) + 1
    start = max(0, T - count)
    filt = w("conv1d.weight").view(8192, 4)
    mat = w("in_proj_qkv.weight")
    projected = bf(F.pad(prefix[max(0, start - 3) :], (0, 0, max(0, 3 - start), 0)) @ mat.T)
    past = bf(F.silu(sum(projected[i : len(projected) - 3 + i] * filt[:, i] for i in range(4))))
    now = bf(F.silu(sum(projected[-3 + i] * filt[:, i] for i in range(3)) + bf(x @ mat.T) * filt[:, 3]))

    def split(u):
        q, k, v = u.split([2048, 2048, 4096], -1)
        q = unit(q.reshape(-1, 16, 128)).repeat_interleave(2, 1) / (128**0.5)
        k = unit(k.reshape(-1, 16, 128)).repeat_interleave(2, 1)
        return q, k, v.reshape(-1, 32, 128)

    _, pk, pv = split(past)
    q, k, v = split(now)
    beta, decay = terms(x)
    c = beta * (q * k).sum(-1)
    total = c[:, :, None] * v
    r = (q - k * c[:, :, None]) * decay.exp()[:, :, None]
    decay = logs.exp()
    for j in range(T - 1, start - 1, -1):
        key = pk[j - start]
        c = b[j] * (r * key).sum(-1)
        total += c[:, :, None] * pv[j - start]
        r = (r - key * c[:, :, None]) * decay[j, :, None]
    gate = bf(x @ w("in_proj_z.weight").T).sigmoid().reshape(-1, 32, 128)
    z = total * (total.square().mean(-1, keepdim=True) + 1e-6).rsqrt() * w("norm.weight") * gate
    return z.flatten(1) @ w("out_proj.weight").T


def sparse(layer, h, cases):
    qs = torch.tensor([T])
    _, iq, ik, q, g, inj, k, v, w = projections(layer, qs)
    idx, kk, values, logits = gather(qs, iq, ik, q, k, v)
    u, ai = mix(h, f"layers.{layer}.attn_hyper_connection")
    raw, gt = (u @ w("q_proj").T).view(-1, 16, 512).chunk(2, -1)
    raw = raw * (raw.square().mean(-1, keepdim=True) + 1e-6).rsqrt() * (1 + w("q_norm"))
    qr = rotate(raw, qs.expand(len(h)))
    d = qr - qr[:1]
    dp = torch.cat([d[:, 8 * i : 8 * i + 8] @ kk[:, :, i].transpose(1, 2) for i in range(2)], 1) / 16
    adjusted = logits + dp
    for i, (_, keep, key, layers) in enumerate(cases):
        if layer in layers:
            adjusted[i, :, idx[0] == key] += torch.tensor(keep).log()
    gates = g + gt.sigmoid() - gt[:1].sigmoid()
    return attend(adjusted.softmax(-1), values.expand(len(h), -1, -1, -1), gates, ai, w)


def run():
    (proposal,) = [r for r in load("forecast-proposals.csv") if r["proposal"]]
    assert int(proposal["t"]) + 1 == T
    key, other = map(int, proposal["copy_keys"].split())
    names = [
        ("base", 1.0, key, []),
        ("half", 0.5, key, [35]),
        ("tenth", 0.1, key, [35]),
        ("mask", 0.0, key, [35]),
        ("other", 0.0, other, [35]),
        ("both_layers", 0.0, key, [35, 39]),
        ("last_only", 0.0, key, [39]),
    ]
    cases = names + names
    delta = torch.zeros(len(cases), 4, 2048)
    final = rows("model.layers.39.output", [T])
    true = rows("model.final_norm.output", [T])
    base = mix(final, "hyper_connection_mixer")
    records = []
    for layer in range(35, 40):
        site = f"model.layers.{layer}"
        h = rows(f"model.layers.{layer - 1}.output", [T]) + delta
        ref = rows(site + ".output", [T])
        if layer in QSA:
            update = sparse(layer, h, cases)
        else:
            x, inj = mix(h, f"layers.{layer}.attn_hyper_connection")
            x = rows(site + ".linear_attn.input", [T]) + x - x[:1]
            update = recurrent(layer, x)[:, None] * inj[:, :, None]
        mid = h + update
        u, inj = mix(mid, f"layers.{layer}.mlp_hyper_connection")
        observed = rows(site + ".mlp.input", [T])
        cos = float(F.cosine_similarity(u[:1], observed))
        u = observed + (u - u[:1])
        route, shared = router(layer, u)
        ids = (route.sum(0) > 0).nonzero().flatten().tolist()
        expert = batch_expert(layer, u, ids + ["shared"], collect({layer: ids}, shard=4))
        changed = ((route[0] > 0) & (route == 0)).sum(1)
        route[: len(names)] = route[0].clone()
        write = (expert[:, :-1] * route[:, ids, None]).sum(1) + expert[:, -1] * shared
        inferred = ((ref - mid[:1]) * inj[:1, :, None]).sum(1) / inj[:1].square().sum(1, keepdim=True)
        mc = float(F.cosine_similarity(write[:1], inferred))
        err = float((write[:1] - inferred).norm() / inferred.norm())
        computed = mid + write[:, None] * inj[:, :, None]
        delta = computed - computed[:1]
        scores = predict(true + mix(final + delta, "hyper_connection_mixer") - base)
        for j, (name, keep, key0, _) in enumerate(cases):
            p = scores[j].softmax(0)
            records.append(
                dict(
                    layer=layer,
                    case=name,
                    route="fixed" if j < len(names) else "reselect",
                    best=WORDS[int(p.argmax())],
                    p_SC=float(p[SC]),
                    p_url=float(p[URL]),
                    gap=float(scores[j, URL] - scores[j, SC]),
                    router_diff=int(changed[j]),
                    mlp_input_cos=cos,
                    moe_cos=mc,
                    moe_relative_error=err,
                )
            )
        print(layer, cos, mc, err, [round(x["gap"], 2) for x in records[-len(cases) :]], flush=True)
    save("forecast-post.csv", records)


if __name__ == "__main__":
    initialize(QSA + [36, 37, 38], include_head=False, routers=range(35, 40))
    run()
