"""Where the long replay closes its guard and what happens under transplanted role directions."""

import numpy as np
import torch

from attention import bf, rms, rope
from readouts import TRACE, VOC, WORDS, lineno, rows, save
from revision_queries import mix
from role_replay import D, S, T, U
from tail_experts import batch_expert, collect, router
from weights import QSA, ROOT, weight

ID = {w: i for i, w in enumerate(WORDS)}
HEAD = VOC.tensor("lm_head.weight")


def scores(x):
    return torch.cat([x @ w.float().T for w in HEAD.split(16384)], 1)


def decision():
    ts = [27647, 27653, 27664, 27670, 27759, 27760, 27766, 27767, 27771, 27772, 27773]
    data = []
    for t, z in zip(ts, scores(rows("model.final_norm.output", ts))):
        p = z.softmax(0)
        cand = list(
            dict.fromkeys(
                z.topk(5).indices.tolist()
                + [TRACE.ids[t + 1]]
                + (
                    [ID[s] for s in [" if", " return", "   ", "       ", "           "]]
                    if t in (27653, 27670, 27772, 27773)
                    else []
                )
                + ([ID[s] for s in ["):", ")", ")\n"] if s in ID] if t in (27647, 27664, 27766) else [])
                + ([ID[s] for s in ["url", "SC", "URL"]] if t == 27760 else [])
            )
        )
        for token in cand:
            data.append(
                dict(
                    line=lineno(t),
                    t=t,
                    position=repr(WORDS[TRACE.ids[t]]),
                    token=repr(WORDS[token]),
                    id=token,
                    actual=int(token == TRACE.ids[t + 1]),
                    rank=int((z > z[token]).sum()) + 1,
                    prob=float(p[token]),
                )
            )
    save("role-closures.csv", data)


def transfer():
    # Change the query only. Sparse selection, K, V and gates use the original state.
    axes = np.load(ROOT / "role-axes.npz")
    targets = [S, D, T]
    detail = []
    for j, layer in enumerate(QSA):

        def w(k):
            return weight(f"model.language_model.layers.{layer}.self_attn.{k}.weight").float()

        x = rows(f"model.layers.{layer}.self_attn.input", [U + 1, S + 1, D + 1, T])
        key = rope(
            rms(bf(x[:3] @ w("k_proj").T).view(-1, 2, 256), w("k_norm")),
            torch.tensor([U + 1, S + 1, D + 1]),
        )
        key = key.repeat_interleave(8, 1)
        R = w("q_proj").view(16, 512, 2048)[:, :256].reshape(4096, 2048)
        labels = ["base", *axes.files]
        y = torch.stack(
            [torch.zeros(2048)] + [torch.from_numpy(axes[k][j, -1]).float() for k in axes.files]
        )
        q = rope(rms(bf((x[-1] + y) @ R.T).view(-1, 16, 256), w("q_norm")), torch.full((len(y),), T))
        dot = torch.einsum("ahd,bhd->abh", q, key) / 16
        for k, v in zip(labels, dot):
            for hd in range(16):
                detail.append(
                    dict(
                        layer=layer,
                        axis=k,
                        head=hd,
                        helper=float(v[0, hd]),
                        first=float(v[1, hd]),
                        second=float(v[2, hd]),
                        delta_helper=float((v[0] - v[1] - dot[0, 0] + dot[0, 1])[hd]),
                        delta_second=float((v[2] - v[1] - dot[0, 2] + dot[0, 1])[hd]),
                    )
                )
    save("role-original-reads.csv", detail)
    assert layer == 39
    W = w("q_proj").view(16, 512, 2048)
    records = []
    for t in targets:
        name = "model.layers.39"
        X = TRACE.read_site(name + ".self_attn.input", 0, t + 1)[0].float()
        h = rows("model.layers.38.output", [t])
        _, inj = mix(h, "layers.39.attn_hyper_connection")
        idx = w("indexer.index_qk_proj")
        g = (t + 1) // 4
        iq = rope(
            rms(bf(X[t : t + 1] @ idx[:512].T).view(1, 4, 128), w("indexer.q_layernorm")),
            torch.tensor([t]),
        )
        ik = bf(X[: g * 4] @ idx[512:].T).view(g, 4, 128)
        ik = rope(rms(bf(ik.mean(1)), w("indexer.k_layernorm"))[:, None], torch.arange(g) * 4)[:, 0]
        pool = (iq @ ik.T).relu().sum(1)
        sel = pool[0].topk(512).indices
        ix = torch.cat([(4 * sel[:, None] + torch.arange(4)).flatten(), torch.arange(4 * g, t + 1)])
        k = rope(rms(bf(X[ix] @ w("k_proj").T).view(-1, 2, 256), w("k_norm")), ix)
        v = bf(X[ix] @ w("v_proj").T).view(-1, 2, 256)
        gate = bf((X[t] @ W[:, 256:].reshape(4096, 2048).T)).view(16, 256).sigmoid()
        labels = [("base", 0)]
        vec = [X[t]]
        for label in axes.files:
            for scale in [-1.0, 1.0, 2.0]:
                labels.append((label, scale))
                vec.append(X[t] + scale * torch.from_numpy(axes[label][-1, -1]).float())
        raw = bf(torch.stack(vec) @ W[:, :256].reshape(4096, 2048).T).view(-1, 16, 256)
        qr = rope(rms(raw, w("q_norm")), torch.full((len(labels),), t))
        p = torch.cat([qr[:, v0 * 8 : v0 * 8 + 8] @ k[:, v0].T / 16 for v0 in [0, 1]], 1).softmax(-1)
        values = torch.cat([p[:, v0 * 8 : v0 * 8 + 8] @ v[:, v0] for v0 in [0, 1]], 1)
        mid = h + ((values * gate).flatten(1) @ w("o_proj").T)[:, None] * inj[:, :, None]
        u, alpha = mix(mid, "layers.39.mlp_hyper_connection")
        ref = rows(name + ".mlp.input", [t])
        cos = float(torch.cosine_similarity(u[:1], ref))
        assert cos > 0.999
        u = ref + u - u[:1]
        route, shared = router(39, u)
        ids = (route.sum(0) > 0).nonzero().flatten().tolist()
        expert = batch_expert(39, u, ids + ["shared"], collect({39: ids}, shard=4))
        write = (expert[:, :-1] * route[:, ids, None]).sum(1) + expert[:, -1] * shared
        comp = mid + write[:, None] * alpha[:, :, None]
        final = rows("model.layers.39.output", [t])
        true = rows("model.final_norm.output", [t])
        out = mix(final + (comp - comp[:1]), "hyper_connection_mixer")
        z = scores(true + (out - out[:1]))
        for a, (label, scale) in enumerate(labels):
            probs = z[a].softmax(0)
            mass = p[a].mean(0)
            records.append(
                dict(
                    t=t,
                    axis=label,
                    scale=scale,
                    cosine=cos,
                    best=WORDS[int(z[a].argmax())],
                    m_helper=float(mass[ix == U + 1].sum()),
                    m_first=float(mass[ix == S + 1].sum()),
                    gap=float(z[a, ID["url"]] - z[a, ID["SC"]]),
                    p_url=float(probs[ID["url"]]),
                    p_SC=float(probs[ID["SC"]]),
                )
            )
        print(t, cos, flush=True)
    save("role-transfer.csv", records)


if __name__ == "__main__":
    decision()
    transfer()
