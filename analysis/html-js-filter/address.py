"""Decompose auxiliary attention between two sources before the same predicted name."""

import torch

from forecast_draft import a, bf, cache, expert, fuse, kv, mix, rms, rotate
from forecast_lens import ID, SC, URL, T
from forecast_rollout import draft_step, predict
from readouts import TRACE, WORDS, rows, save

U = 27612
S = 27641
D = 27656


def state(buf, t, d):
    h = rows("model.layers.39.output", [t - d])
    past = []
    for j in range(t - d, t - 1):
        h, *_ = draft_step(h, torch.tensor([j]), [TRACE.ids[j + 1]], buf, past)
    capture = {}
    idx = torch.tensor([t - 1])
    _, out, _, pos, p = draft_step(h, idx, [696], buf, past, capture=capture)
    x, _ = mix(capture["fused"], "layers.0.attn_hyper_connection")
    raw, g = bf(x @ a("q_proj").T).view(1, 16, 512).chunk(2, -1)
    q = rms(raw, a("q_norm"))
    valid = pos[0] > 0
    # Position zero can also be padding. Keep it only if probability is nonzero.
    valid |= p[0].sum(0) > 0
    ix = pos[0, valid]
    k, v = [arr[ix].float() for arr in buf[:2]]
    for j, (kk, vv, _) in enumerate(past):
        hit = ix == (t - d + j)
        if hit.any():
            k[hit] = kk
            v[hit] = vv
    k = k.repeat_interleave(8, 1).transpose(0, 1)
    v = v.repeat_interleave(8, 1).transpose(0, 1)
    qr = rotate(q, idx)
    logits = torch.einsum("bhd,hnd->bhn", qr, k) / 16
    assert torch.allclose(logits.softmax(-1), p[:, :, valid], atol=1e-5)
    return dict(x=x, idx=idx, q=q, qr=qr, g=g, k=k, v=v, ix=ix, logits=logits, **capture)


def finish(st, logits):
    heads = bf((logits.softmax(-1).transpose(0, 1) @ st["v"]).transpose(0, 1) * st["g"].sigmoid())
    z = bf(st["fused"] + bf(heads.flatten(1) @ a("o_proj").T)[:, None] * st["inject"][:, :, None])
    u, inj = mix(z, "layers.0.mlp_hyper_connection")
    z = bf(z + expert(u)[:, None] * inj[:, :, None])
    out = mix(z, "hyper_connection_mixer")
    return predict(out)


def project(h, token, idx):
    x = mix(fuse(h, token), "layers.0.attn_hyper_connection")[0]
    return kv(x, idx)[0].repeat_interleave(8, 1)


def run():
    buf = cache(T + 2)
    reads = []
    result = []
    h = rows("model.layers.39.output", [U, S, D])
    for d in [1, 2, 3, 4]:
        st = state(buf, T, d)
        ix = st["ix"]
        base = st["logits"][0]
        prob = base.softmax(1)
        variants = []
        labels = []

        def patch(name, positions, states, tokens):
            edit = base.clone()
            score = (project(h[states], tokens, torch.tensor(positions)) * st["qr"]).sum(-1) / 16
            for i, key in enumerate([U, S, D]):
                edit[:, ix == key] = score[i, :, None]
            variants.append(edit)
            labels.append(name)

        variants.append(base)
        labels.append("base")
        toks = [URL, SC, SC]
        patch("rebuild", [U, S, D], [0, 1, 2], toks)
        patch("swap_pos", [S, U, D], [0, 1, 2], toks)
        patch("swap_state", [U, S, D], [1, 0, 2], toks)
        patch("swap_name", [U, S, D], [0, 1, 2], [SC, URL, SC])
        patch("swap_content", [U, S, D], [1, 0, 2], [SC, URL, SC])
        patch("swap_regex_pos", [U, D, S], [0, 1, 2], toks)
        patch("swap_regex_state", [U, S, D], [0, 2, 1], toks)
        patch("equal_pos", [S, S, S], [0, 1, 2], toks)
        patch("same_def_state", [U, S, D], [0, 0, 0], toks)
        patch("same_call_state", [U, S, D], [1, 1, 1], toks)
        patch("same_url", [U, S, D], [0, 1, 2], [URL] * 3)
        patch("same_SC", [U, S, D], [0, 1, 2], [SC] * 3)
        for shift in [-64, -32, -16, -8, -4, -2, -1, 1, 2, 4, 8, 16, 32, 64]:
            patch(f"shift_{shift}", [U + shift, S + shift, D + shift], [0, 1, 2], toks)
        qr = st["qr"][0]
        for head in range(16):
            for source in [U, S, D]:
                j = int((ix == source).nonzero()[0])
                dots = qr[head] * st["k"][head, j] / 16
                reads.append(
                    dict(
                        steps=d,
                        head=head,
                        source=source,
                        p=float(prob[head, j]),
                        logit=float(base[head, j]),
                        rotary=float(dots[:64].sum()),
                        fixed=float(dots[64:].sum()),
                        gate=float(st["g"][0, head].sigmoid().mean()),
                    )
                )
        for label, scale in [("off", 0), ("half", 0.5), ("amplify", 1.5)]:
            variants.append(
                base + (scale - 1) * torch.einsum("hd,hnd->hn", qr[:, :64], st["k"][:, :, :64]) / 16
            )
            labels.append("rotary_" + label)
        scores = finish(st, torch.stack(variants))
        for s, label, z in zip(scores, labels, variants):
            p = s.softmax(0)
            m = z.softmax(-1).mean(0)
            result.append(
                dict(
                    steps=d,
                    edit=label,
                    best=WORDS[s.argmax()],
                    p_url=float(p[URL]),
                    p_SC=float(p[SC]),
                    p_cap=float(p[ID["URL"]]),
                    gap=float(s[URL] - s[SC]),
                    m_url=float(m[ix == U]),
                    m_SC=float(m[ix == S]),
                    m_other=float(m[ix == D]),
                )
            )
    save("address-heads.csv", reads)
    save("address-edits.csv", result)


if __name__ == "__main__":
    run()
