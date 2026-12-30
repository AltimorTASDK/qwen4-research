"""Offline test of a prefix-copy intervention with and without a forecast disagreement gate."""

import csv
from collections import defaultdict

import torch
import torch.nn.functional as F

from attention import bf, rms
from forecast_draft import rotate
from forecast_holdout import holdout
from forecast_lens import sites
from forecast_rollout import predict
from readouts import ROOT, TRACE, WORDS, lineno, rows, save
from revision_queries import mix
from weights import weight


def load(name):
    with (ROOT / name).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def projections(layer, qs):
    def w(k):
        return weight(f"model.language_model.layers.{layer}.self_attn.{k}.weight").float()

    h = rows(f"model.layers.{layer - 1}.output", qs.tolist())
    x = TRACE.read_site(f"model.layers.{layer}.self_attn.input", 0, int(qs.max()) + 1)[0]
    idx = w("indexer.index_qk_proj")
    query = bf(x[qs].float() @ idx[:512].T).view(-1, 4, 128)
    iq = rotate(rms(query, w("indexer.q_layernorm")), qs)
    ik = []
    for start in range(0, len(x) // 4 * 4, 4096):
        groups = bf(x[start : min(start + 4096, len(x) // 4 * 4)].float() @ idx[512:].T).view(-1, 4, 128)
        pos = start + 4 * torch.arange(len(groups))
        ik.append(rotate(rms(bf(groups.mean(1)), w("indexer.k_layernorm"))[:, None], pos)[:, 0])
    ik = torch.cat(ik)
    q, g = bf(x[qs].float() @ w("q_proj").T).view(-1, 16, 512).chunk(2, -1)
    q = rotate(rms(q, w("q_norm")), qs)
    _, inj = mix(h, f"layers.{layer}.attn_hyper_connection")
    k = []
    v = []
    for start in range(0, len(x), 4096):
        u = x[start : start + 4096].float()
        k.append(
            rotate(
                rms(bf(u @ w("k_proj").T).view(-1, 2, 256), w("k_norm")), start + torch.arange(len(u))
            ).bfloat16()
        )
        v.append(bf(u @ w("v_proj").T).view(-1, 2, 256).bfloat16())
    return h, iq, ik, q, g.sigmoid(), inj, torch.cat(k), torch.cat(v), w


def gather(qs, iq, ik, q, k, v):
    n = (qs + 1) // 4
    scores = (iq @ ik.T).relu().sum(1)
    scores.masked_fill_(torch.arange(len(ik)) >= n[:, None], -torch.inf)
    full = (4 * scores.topk(512).indices[:, :, None] + torch.arange(4)).flatten(1)
    keys = torch.cat([full, n[:, None] * 4 + torch.arange(3)], 1)
    valid = keys <= qs[:, None]
    keys = keys.masked_fill(~valid, 0)
    kk = k[keys].float()
    values = v[keys].float()
    logits = torch.cat([q[:, 8 * i : 8 * i + 8] @ kk[:, :, i].transpose(1, 2) for i in range(2)], 1) / 16
    return keys, kk, values, logits.masked_fill(~valid[:, None], -torch.inf)


def attend(prob, val, gate, inj, w):
    z = torch.cat([prob[:, 8 * i : 8 * i + 8] @ val[:, :, i] for i in range(2)], 1) * gate
    return (z.flatten(1) @ w("o_proj").T)[:, None, :] * inj[:, :, None]


def run(layer, qs, winner, change=None):
    h, iq, ik, q, gate, inj, k, v, w = projections(layer, qs)
    ref = rows(f"model.layers.{layer}.mlp.input", qs.tolist())
    ids = torch.tensor(TRACE.ids)
    results = []
    info = []
    checks = []
    for s in range(0, len(qs), 16):
        sub = slice(s, s + 16)
        pos = qs[sub]
        keys, kk, val, logits = gather(pos, iq[sub], ik, q[sub], k, v)
        p = logits.softmax(-1)
        add = attend(p, val, gate[sub], inj[sub], w)
        y, _ = mix(bf(h[sub] + add), f"layers.{layer}.mlp_hyper_connection")
        checks.extend(F.cosine_similarity(y, ref[sub], dim=1).tolist())
        if layer == 35:
            hit = (
                (keys >= 2)
                & (keys < pos[:, None])
                & (ids[keys] == winner[sub, None])
                & (ids[keys - 1] == ids[pos[:, None]])
                & (ids[keys - 2] == ids[pos[:, None] - 1])
            )
            mass = p.mean(1) * hit
            valmax, idx = mass.max(-1)
            chosen = keys.gather(1, idx[:, None])[:, 0]
            chosen[valmax == 0] = -1
            mask = keys == chosen[:, None]
            newp = logits.masked_fill(mask[:, None], -torch.inf).softmax(-1)
            edited = attend(newp, val, gate[sub], inj[sub], w)
            results.append(edited - add)
            for c, m in zip(chosen.tolist(), valmax.tolist()):
                info.append(dict(masked=c, mass=m))
        else:
            # Compute only the score, gate, and injection changes at L39.
            h2 = torch.cat([h[sub], h[sub] + change[sub]])
            u, ai = mix(h2, f"layers.{layer}.attn_hyper_connection")
            raw, g = (u @ w("q_proj").T).view(-1, 16, 512).chunk(2, -1)
            raw = raw * (raw.square().mean(-1, keepdim=True) + 1e-6).rsqrt() * (1 + w("q_norm"))
            q0, q1 = rotate(raw, pos.repeat(2)).chunk(2)
            d = q1 - q0
            dp = (
                torch.cat([d[:, 8 * i : 8 * i + 8] @ kk[:, :, i].transpose(1, 2) for i in range(2)], 1)
                / 16
            )
            newp = (logits + dp).softmax(-1)
            z0, z1 = attend(torch.cat([p, newp]), val.repeat(2, 1, 1, 1), g.sigmoid(), ai, w).chunk(2)
            results.append(z1 - z0)
    print(layer, min(checks), flush=True)
    return torch.cat(results), info, checks


def main():
    qs = torch.tensor(sorted(sites() + holdout()))
    drafts = defaultdict(dict)
    for name in ["forecast-mtp.csv", "forecast-holdout.csv"]:
        for r in load(name):
            drafts[int(r["token"])][int(r["steps"])] = r
    lens = {
        int(r["token"]): float(r["gap"])
        for r in load("forecast-controls.csv")
        if r["layer"] == "38" and r["offset"] == "-1"
    }
    baseline = predict(rows("model.final_norm.output", qs.tolist()))
    best = baseline.argmax(1)
    change, info, c35 = run(35, qs, best)
    later, _, c39 = run(39, qs, best, change)
    final = rows("model.layers.39.output", qs.tolist())
    movement = mix(final + change + later, "hyper_connection_mixer") - mix(
        final, "hyper_connection_mixer"
    )
    after = baseline + predict(movement)
    records = []
    for j, t in enumerate(qs.tolist()):
        a, b, c, d = [drafts[t][n] for n in range(1, 5)]
        before = WORDS[best[j]]
        proposed = WORDS[after[j].argmax()]
        # No recorded future token enters the gate. The path check stops at t.
        aligned = c["branch_correct"] == "1" and d["branch_correct"] == "1"
        early = c["best"].casefold()
        conflict = aligned and early == d["best"].casefold() and early != before.casefold()
        active = conflict and info[j]["masked"] >= 0
        gated = proposed if active and proposed.casefold() == early else before
        records.append(
            dict(
                token=t,
                line=lineno(t),
                operator=WORDS[TRACE.ids[t - 1]],
                gold=WORDS[TRACE.ids[t + 1]],
                base=before,
                base_p=float(baseline[j].softmax(0).max()),
                late=a["best"],
                early3=c["best"],
                early4=d["best"],
                aligned=int(aligned),
                conflict=int(conflict),
                **info[j],
                intervention=proposed,
                intervention_p=float(after[j].softmax(0).max()),
                active=int(active),
                gated=gated,
                cos35=c35[j],
                cos39=c39[j],
                lens=lens.get(t, ""),
            )
        )
    save("forecast-gate.csv", records)
    for x in records:
        if x["conflict"] or x["base"] != x["intervention"]:
            print(x["token"], x["gold"], x["base"], x["intervention"], x["active"], x["gated"])


if __name__ == "__main__":
    main()
