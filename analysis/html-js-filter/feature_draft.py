"""Last MTP step at the proposed underscore. Quantify Q, gate and value paths separately."""

import torch

from address import S, U, state
from forecast_draft import a, bf, cache, expert, fuse, kv, mix
from forecast_lens import ID, SC, URL, T
from forecast_rollout import HEAD, predict
from readouts import WORDS, rows, save


def out(st, H):
    z = bf(st["fused"] + bf(H.reshape(-1, 4096) @ a("o_proj").T)[:, None] * st["inject"][:, :, None])
    u, inj = mix(z, "layers.0.mlp_hyper_connection")
    return mix(bf(z + expert(u)[:, None] * inj[:, :, None]), "hyper_connection_mixer")


def report(prefix, labels, Y):
    data = []
    for lab, s in zip(labels, predict(Y)):
        p = s.softmax(0)
        data.append(
            dict(
                **lab,
                best=WORDS[int(s.argmax())],
                p_url=float(p[URL]),
                p_SC=float(p[SC]),
                p_caps=float(p[ID["URL"]]),
                gap=float(s[URL] - s[SC]),
            )
        )
    save(f"feature-{prefix}.csv", data)
    return data


def avg(st):
    return (st["logits"][0].softmax(1)[:, None] @ st["v"]).squeeze(1)


def queries(st, early):
    qr = st["qr"][0]
    diff = early["qr"][0] - qr
    K = st["k"]
    ix = st["ix"]
    contrast = (K[:, ix == S] - K[:, ix == U]).squeeze(1) / 16

    def terms(x):
        z = x * contrast
        return torch.cat([z[:, :32] + z[:, 32:64], z[:, 64:]], 1)

    late = terms(qr)
    before = terms(early["qr"][0])
    shift = late - before
    assert torch.allclose(shift.sum(1), (diff * (-contrast)).sum(1), atol=1e-5)
    assert (early["k"][:, early["ix"] == S] == K[:, ix == S]).all() and (
        early["k"][:, early["ix"] == U] == K[:, ix == U]
    ).all()

    def expand(x):
        return torch.cat([x[:, :32], x], 1)

    logs = []
    labels = []
    edits = []

    def add(name, n, mask):
        mask = expand(mask)
        scores = (((qr + mask * diff)[:, None] @ K.transpose(1, 2)) / 16).squeeze(1)
        p = scores.softmax(-1)
        H = bf((p[:, None] @ st["v"]).squeeze(1) * st["g"][0].sigmoid())
        labels.append(
            dict(edit=name, n=n, mass=float(p[:, ix == S].mean()), helper=float(p[:, ix == U].mean()))
        )
        edits.append(H)

    blank = torch.zeros_like(shift)
    add("base", 0, blank)
    add("all", shift.numel(), blank + 1)
    for h in [11, 12, None]:
        part = shift.clone()
        if h is not None:
            part[torch.arange(16) != h] = 0
        order = part.abs().flatten().argsort(descending=True)
        prefix = "global" if h is None else f"H{h}"
        for r, i in enumerate(order[:64].tolist()):
            hd, c = divmod(i, 224)
            if h is None or r < 12:
                logs.append(
                    dict(
                        scope=prefix,
                        rank=r + 1,
                        head=hd,
                        axis=c if c < 32 else c + 32,
                        paired=c + 32 if c < 32 else "",
                        early=float(before[hd, c]),
                        late=float(late[hd, c]),
                        shift=float(shift[hd, c]),
                    )
                )
            if r < 12:
                mask = blank.clone()
                mask.view(-1)[i] = 1
                add(f"{prefix}_single", r + 1, mask)
        for n in (2, 4, 8, 16, 32, 64, 128, 224, 512, 1024):
            if h is not None and n > 224:
                continue
            mask = blank.clone()
            mask.view(-1)[order[:n]] = 1
            add(f"{prefix}_top", n, mask)
    save("feature-query.csv", logs)
    report("qswap", labels, out(st, torch.stack(edits)))


def run():
    buf = cache(T + 2)
    st = state(buf, T, 1)
    early = state(buf, T, 3)
    queries(st, early)
    H = st["heads"][0]
    base = avg(st)
    g = st["g"][0].sigmoid()
    ix = st["ix"] == S
    # Different matrix reduction orders can cross a rounding boundary.
    assert (bf(base * g) - H).norm() < 0.001 * H.norm()
    H = bf(base * g)
    v_url = kv(
        mix(fuse(rows("model.layers.39.output", [S]), [URL]), "layers.0.attn_hyper_connection")[0],
        torch.tensor([S]),
    )[1][0].repeat_interleave(8, 0)
    p = st["logits"][0].softmax(-1)
    masked = st["logits"][0].masked_fill(ix, -torch.inf).softmax(-1)
    raw = avg(early)
    gate = early["g"][0].sigmoid()
    targets = dict(
        horizon=early["heads"][0],
        gate=bf(base * gate),
        read=bf(raw * g),
        block=bf((masked[:, None] @ st["v"]).squeeze(1) * g),
        spell=bf((base + p[:, ix] * (v_url - st["v"][:, ix].squeeze(1))) * g),
    )
    w = HEAD[[URL, SC]].float()

    def gap(H):
        return out(st, H) @ (w[0] - w[1])

    summaries = []
    data = []
    labels = []
    edits = []
    rand = []
    gen = torch.Generator().manual_seed(524)
    for name, target in targets.items():
        change = target - H
        path = (H + ((torch.arange(96) + 0.5) / 96)[:, None, None] * change).requires_grad_()
        grad = torch.autograd.grad(gap(path).sum(), path)[0].mean(0)
        ig = grad * change
        order = ig.abs().flatten().argsort(descending=True)
        step = order[:64]

        def patch(idx):
            z = torch.zeros_like(H)
            z.view(-1)[idx] = change.view(-1)[idx]
            return z

        def add(edit, n, z):
            labels.append(dict(path=name, edit=edit, n=n))
            edits.append(z)

        add("base", 0, H)
        add("full", 4096, target)
        for n in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]:
            sel = order[:n]
            z = patch(sel)
            add("top", n, H + z)
            add("rest", n, target - z)
            if n in [8, 32, 128, 512]:
                # Random subsets matching exact per-head counts.
                samples = []
                for _ in range(64):
                    ids = sel // 256 * 256 + torch.rand(16, 256, generator=gen).argsort(1).flatten()[sel]
                    samples.append(H + patch(ids))
                scores = gap(torch.stack(samples))
                rand.append(
                    dict(
                        path=name,
                        n=n,
                        q05=float(scores.quantile(0.05)),
                        q50=float(scores.median()),
                        q95=float(scores.quantile(0.95)),
                    )
                )
        trials = torch.stack([patch(i) for i in step])
        effects = gap(torch.cat([H[None], H + trials, target[None], target - trials]))
        diff = float(effects[65] - effects[0])
        summaries.append(
            dict(
                path=name,
                gap_change=diff,
                ig=float(ig.sum()),
                abs_ig=float(ig.abs().sum()),
                **{f"H{i}": float(x) for i, x in enumerate(ig.sum(1))},
            )
        )
        for j, k in enumerate(step.tolist()):
            h, c = divmod(k, 256)
            data.append(
                dict(
                    path=name,
                    rank=j + 1,
                    head=h,
                    channel=c,
                    ig=float(ig[h, c]),
                    alone=float(effects[j + 1] - effects[0]),
                    leave_out=float(effects[65] - effects[66 + j]),
                    late=float(H[h, c]),
                    donor=float(target[h, c]),
                    late_gate=float(g[h, c]),
                    early_gate=float(gate[h, c]),
                    late_read=float(base[h, c]),
                    early_read=float(raw[h, c]),
                )
            )
        print(name, diff, float(ig.sum()), data[-64], flush=True)
    save("feature-path.csv", summaries)
    save("feature-value.csv", data)
    save("feature-random.csv", rand)
    result = report("patch", labels, out(st, torch.stack(edits)))
    assert abs(result[0]["p_SC"] - 0.882) < 0.01


if __name__ == "__main__":
    run()
