"""Conditional lookahead. Regenerate every draft row after the starting state."""

import json

import torch

from forecast_draft import a, bf, cache, expert, fuse, kv, mix, pool, rms, rotate
from forecast_lens import SC, URL, T, sites
from readouts import TRACE, VOC, WORDS, lineno, rows, save, text

HEAD = VOC.tensor("lm_head.weight")


def predict(z):
    return torch.cat([z @ part.float().T for part in HEAD.split(16384)], -1)


def draft_step(h, idx, known, buf, past, selection=None, offset=0, block=None, capture=None):
    # past is a list of newly generated K/V, including the first row built from h_start.
    z = fuse(h, known)
    x, inject = mix(z, "layers.0.attn_hyper_connection")
    k, v, ik = kv(x, idx + offset)
    past.append((k, v, ik))
    key, value, raw, pooled = buf
    start = idx - len(past) + 1
    b = len(idx)
    batch = torch.arange(b)
    n = (idx + 1) // 4
    q, g = bf(x @ a("q_proj").T).view(b, 16, 512).chunk(2, -1)
    q = rotate(rms(q, a("q_norm")), idx + offset)
    iq = bf(x @ a("indexer.index_qk_proj")[:512].T).view(b, 4, 128)
    iq = rotate(rms(iq, a("indexer.q_layernorm")), idx + offset)
    if selection is None:
        # Original pool values prior to start are causal. Rebuild every
        # complete quartet that touches a changed row, including boundary groups.
        top = int(n.max())
        scores = (iq @ pooled[:top].T).relu().sum(1)
        for off in range((len(past) + 6) // 4):
            which = start // 4 + off
            use = which < n
            if not use.any():
                continue
            indices = 4 * which[use, None] + torch.arange(4)
            u = raw[indices].float()
            for j, (_, _, new) in enumerate(past):
                match = indices == (start[use, None] + j)
                u[match] = new[use][match.any(-1)]
            ip = pool(u, indices[:, 0] + offset)
            scores[batch[use], which[use]] = (iq[use] @ ip[:, :, None]).relu().sum((1, 2))
        scores.masked_fill_(torch.arange(top) >= n[:, None], -torch.inf)
        selection = scores.topk(512).indices
    full = (selection[:, :, None] * 4 + torch.arange(4)).flatten(1)
    pos = torch.cat([full, 4 * n[:, None] + torch.arange(3)], 1)
    valid = pos <= idx[:, None]
    if block is not None:
        valid &= ~torch.isin(pos, torch.tensor(block))
    pos = pos.masked_fill(~valid, 0)
    k = key[pos].float()
    v = value[pos].float()
    for j, (newk, newv, _) in enumerate(past):
        match = pos == (start[:, None] + j)
        k[match] = newk[match.any(-1)]
        v[match] = newv[match.any(-1)]
    pieces = []
    probs = []
    for j in range(2):
        s = slice(8 * j, 8 * j + 8)
        logits = q[:, s] @ k[:, :, j].transpose(1, 2) / 16
        p = logits.masked_fill(~valid[:, None], -torch.inf).softmax(-1)
        probs.append(p)
        pieces.append(p @ v[:, :, j])
    heads = bf(torch.cat(pieces, 1) * g.sigmoid())
    y = bf(heads.flatten(1) @ a("o_proj").T)
    if capture is not None:
        capture.update(fused=z, heads=heads, inject=inject, write=y[:, None] * inject[:, :, None])
    z = bf(z + y[:, None] * inject[:, :, None])
    x, inj = mix(z, "layers.0.mlp_hyper_connection")
    z = bf(z + expert(x)[:, None] * inj[:, :, None])
    return z, mix(z, "hyper_connection_mixer"), selection, pos, torch.cat(probs, 1)


def run_paths(buf, requests, offset=0, reuse=False, block=None, pending=None):
    records = []
    for size in sorted(set(d for _, d in requests)):
        targets = [t for t, d in requests if d == size]
        for j in range(0, len(targets), 24):
            ts = targets[j : j + 24]
            start = torch.tensor(ts) - size
            h = rows("model.layers.39.output", start.tolist())
            past = []
            selection = None
            outputs = []
            reads = []
            for k in range(size):
                idx = start + k
                known = [TRACE.ids[i + 1] for i in idx.tolist()]
                if pending is not None and k == size - 1:
                    known = [pending] * len(known)
                h, out, selection, keys, p = draft_step(
                    h, idx, known, buf, past, selection if reuse else None, offset, block
                )
                outputs.append(out)
                reads.append(
                    [(p * (keys[:, None] == i)).sum(-1).mean(-1) for i in (27613, 27642, 27657)]
                )
            labs = [TRACE.ids[t + 1] for t in ts]
            scores = predict(torch.cat(outputs)).view(size, len(ts), -1)
            best = scores.argmax(-1)
            for i, t in enumerate(ts):
                preds = best[:, i].tolist()
                lab = TRACE.ids[int(start[i]) + 2 : t + 2]
                if pending is not None and size > 1:
                    lab = lab[:-2] + [pending, lab[-1]]
                row = scores[-1, i]
                prob = row.softmax(0)
                records.append(
                    dict(
                        token=t,
                        line=lineno(t),
                        start=int(start[i]),
                        steps=size,
                        prefix=text(int(start[i]) - 2, int(start[i]) + 1).replace("\n", "\\n"),
                        supplied=WORDS[
                            pending
                            if pending is not None and size == 1
                            else TRACE.ids[int(start[i]) + 1]
                        ],
                        branch_correct=int(preds[:-1] == lab[:-1]),
                        draft=json.dumps([WORDS[k] for k in preds], ensure_ascii=False),
                        gold=WORDS[labs[i]],
                        best=WORDS[preds[-1]],
                        best_prob=float(prob.max()),
                        p_actual=float(prob[labs[i]]),
                        url_rank=int((row > row[URL]).sum()) + 1,
                        SC_rank=int((row > row[SC]).sum()) + 1,
                        p_url=float(prob[URL]),
                        p_SC=float(prob[SC]),
                        gap=float(row[URL] - row[SC]),
                        def_mass=float(reads[-1][0][i]),
                        match_mass=float(reads[-1][1][i]),
                        search_mass=float(reads[-1][2][i]),
                    )
                )
    return records


def main():
    ts = sites()
    check = sorted(
        (set(range(27737, T)) | set(range(27639, 27647)) | set(range(T + 1, T + 8))) - set(ts)
    )
    buf = cache(max(ts) + 1)
    jobs = [(t, d) for d in range(1, 6) for t in ts] + [(i, 1) for i in check]
    result = run_paths(buf, jobs)
    save("forecast-mtp.csv", result)
    for r in result:
        if r["token"] == T:
            print(r, flush=True)
    print("controls", len(ts), flush=True)
    extras = []
    for name, block in [
        ("no_match", [27642]),
        ("no_def", [27613]),
        ("no_search", [27657]),
        ("no_A", list(range(24743, 24760))),
        ("no_BC", list(range(24760, 24810))),
        ("reuse", None),
    ]:
        changed = run_paths(buf, [(T, d) for d in range(1, 6)], reuse=name == "reuse", block=block)
        extras.extend(dict(edit=name, **r) for r in changed)
    save("forecast-mtp-edits.csv", extras)


if __name__ == "__main__":
    main()
