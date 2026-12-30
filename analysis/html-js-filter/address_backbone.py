"""Compare content and rotary Q changes at the shared underscore through late writes."""

import torch

from attention import bf
from forecast_draft import COS, SIN, rotate
from forecast_gate import attend, gather, projections
from forecast_lens import SC, URL, T
from forecast_post import recurrent
from forecast_rollout import predict
from readouts import WORDS, rows, save
from revision_queries import mix
from tail_experts import batch_expert, collect, router
from weights import QSA, initialize


def sparse(layer, h, cases):
    qs = torch.tensor([T])
    _, iq, ik, q, g, inj, k, v, w = projections(layer, qs)
    idx, kk, values, logits = gather(qs, iq, ik, q, k, v)
    x = rows(f"model.layers.{layer}.self_attn.input", [T])[0]
    u, ai = mix(h, f"layers.{layer}.attn_hyper_connection")
    u = x + (u - u[:1])
    W = w("q_proj").view(16, 512, -1)
    R = W[:, :256]
    r = R @ x
    read = x / x.square().sum()
    diff = (k[27613] - k[27642]).float().repeat_interleave(8, 0)
    grad = diff.clone()
    grad[:, :64] = diff[:, :64] * COS[T] - torch.cat([-diff[:, 32:64], diff[:, :32]], 1) * SIN[T]
    grad *= 1 + w("q_norm")
    grad /= 16
    write = {}
    for label in ["fixed", "rotary", "all"]:
        a = grad.clone()
        if label == "fixed":
            a[:, :64] = 0
        if label == "rotary":
            a[:, 64:] = 0
        a -= r * (a * r).sum(1, keepdim=True) / r.square().sum(1, keepdim=True)
        a /= r.square().mean(1, keepdim=True).sqrt()
        write[label] = a / a.square().sum(1, keepdim=True)
    torch.save(dict(read=read, write=write), f"address-main-{layer}.pt")
    raw = []
    norm = []
    for i, (label, scale, layers) in enumerate(cases):
        ww = R
        if layer in layers:
            if label.startswith("heads:"):
                heads = set(map(int, label.split(":")[1].split(",")))
                update = write["fixed"] * torch.tensor([j in heads for j in range(16)])[:, None]
            else:
                update = write[label]
            ww = bf(R + scale * update[:, :, None] * read)
        raw.append(ww @ u[i])
        norm.append(float((ww - R).norm() / R.norm()))
    raw = torch.stack(raw)
    raw = raw * (raw.square().mean(-1, keepdim=True) + 1e-6).rsqrt() * (1 + w("q_norm"))
    qr = rotate(raw, qs.expand(len(h)))
    d = qr - qr[:1]
    dp = torch.cat([d[:, 8 * i : 8 * i + 8] @ kk[:, :, i].transpose(1, 2) for i in range(2)], 1) / 16
    p = (logits + dp).softmax(-1)
    gt = torch.einsum("ij,haj->iha", u, W[:, 256:]).sigmoid()
    gates = g + gt - gt[:1]
    return (
        attend(p, values.expand(len(h), -1, -1, -1), gates, ai, w),
        norm,
        p.mean(1)[:, idx[0] == 27613].sum(-1),
        p.mean(1)[:, idx[0] == 27642].sum(-1),
    )


def run(last=False, groups=None):
    cases = [("base", 0, [])]
    for kind in ["fixed", "rotary", "all"]:
        for ll in [[39]] if last else [[35], [39], [35, 39]]:
            cases.extend(
                (kind, scale, ll)
                for scale in (
                    [4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0, 16.0] if last else [1.0, 2.0, 3.0, 4.0]
                )
            )
    if groups:
        cases = [cases[0]] + [
            ("heads:" + ",".join(map(str, group)), scale, [39])
            for group in groups
            for scale in [3.0, 6.0, 9.0, 12.0]
        ]
        last = True
    delta = torch.zeros(len(cases), 4, 2048)
    final = rows("model.layers.39.output", [T])
    true = rows("model.final_norm.output", [T])
    base = mix(final, "hyper_connection_mixer")
    records = []
    for layer in range(39 if last else 35, 40):
        site = f"model.layers.{layer}"
        h = rows(f"model.layers.{layer - 1}.output", [T]) + delta
        if layer in QSA:
            update, norm, um, sm = sparse(layer, h, cases)
        else:
            x, inj = mix(h, f"layers.{layer}.attn_hyper_connection")
            x = rows(site + ".linear_attn.input", [T]) + x - x[:1]
            update = recurrent(layer, x)[:, None] * inj[:, :, None]
        mid = h + update
        u, inj = mix(mid, f"layers.{layer}.mlp_hyper_connection")
        observed = rows(site + ".mlp.input", [T])
        u = observed + (u - u[:1])
        route, shared = router(layer, u)
        ids = (route.sum(0) > 0).nonzero().flatten().tolist()
        expert = batch_expert(layer, u, ids + ["shared"], collect({layer: ids}, shard=4))
        write = (expert[:, :-1] * route[:, ids, None]).sum(1) + expert[:, -1] * shared
        computed = mid + write[:, None] * inj[:, :, None]
        delta = computed - computed[:1]
        scores = predict(true + mix(final + delta, "hyper_connection_mixer") - base)
        for j, (label, scale, layers) in enumerate(cases):
            p = scores[j].softmax(0)
            records.append(
                dict(
                    layer=layer,
                    edit=label,
                    scale=scale,
                    layers=" ".join(map(str, layers)),
                    best=WORDS[int(p.argmax())],
                    p_SC=float(p[SC]),
                    p_url=float(p[URL]),
                    gap=float(scores[j, URL] - scores[j, SC]),
                    norm=norm[j] if layer in QSA else "",
                    m_url=float(um[j]) if layer in QSA else "",
                    m_SC=float(sm[j]) if layer in QSA else "",
                )
            )
        print(layer, max(x["gap"] for x in records[-len(cases) :]), flush=True)
    save(
        ("address-headwise.csv" if len(groups) == 16 else "address-group.csv")
        if groups
        else ("address-last.csv" if last else "address-main.csv"),
        records,
    )
    return records


def headwise():
    records = run(groups=[[j] for j in range(16)])
    sets = []
    for level in [0, 0.1, 0.25]:
        group = [
            int(r["edit"][6:])
            for r in records
            if r["scale"] == 6 and r["gap"] - records[0]["gap"] > level
        ]
        if group and group not in sets:
            sets.append(group)
    run(groups=sets)


if __name__ == "__main__":
    initialize(QSA + [36, 37, 38], include_head=False, routers=range(35, 40))
    run()
    run(True)
    headwise()
